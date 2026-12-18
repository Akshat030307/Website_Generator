"""Local web app for the sitegen agent team. Run `uv run sitegen-web`, then open http://127.0.0.1:8765.

Binds to 127.0.0.1 only: it holds your systeme.io keys and saved sign-ins, and can publish to your accounts.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .. import accounts, orchestrator
from ..agents import ALL_AGENTS, BY_KEY, Job
from ..agents.base import JOBS_DIR
from ..agents.models import ImageSet, PageContent, SEOPlan
from ..config import settings
from ..render import preview_document
from ..systeme import SystemeError

STATIC = Path(__file__).parent / "static"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="sitegen", docs_url=None, redoc_url=None)

RUNNING: set[str] = set()                 # job ids with agents running
SIGNIN: dict[str, dict] = {}              # account id -> {status, messages}
EDITABLE = {"seo": SEOPlan, "writer": PageContent, "images": ImageSet}


def _job(job_id: str) -> Job:
    try:
        return Job.load(job_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


def _background(job_id: str, fn, *args) -> None:
    if job_id in RUNNING:
        raise HTTPException(409, "Agents are already working on this page; wait for them to finish.")
    RUNNING.add(job_id)

    async def go():
        try:
            await asyncio.to_thread(fn, *args)
        finally:
            RUNNING.discard(job_id)

    asyncio.get_running_loop().create_task(go())


# ------------------------------------------------------------------ status
def _llm_check(provider: str) -> tuple[bool, str]:
    """Is the AI model usable? Returns (ok, what to do if not)."""
    import httpx2

    model = settings.llm_model
    if provider == "anthropic":
        ok = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or settings.llm_api_key
                  or (Path.home() / ".config" / "anthropic").exists())
        return ok, "Missing: ANTHROPIC_API_KEY, or set LLM_PROVIDER for another model"
    if provider == "groq":
        return bool(settings.llm_api_key or os.getenv("GROQ_API_KEY")), "Missing: LLM_API_KEY (your Groq key)"
    if provider == "local":
        base = (settings.llm_base_url or "http://127.0.0.1:8081/v1").rstrip("/").removesuffix("/v1")
        try:
            return httpx2.get(base + "/health", timeout=2).status_code == 200, "Local model is still loading. Try again in a few seconds"
        except Exception:
            return False, "Local model not running. Start it with: scripts/local-llm.sh"
    if provider == "ollama":
        if not model:
            return False, "Set LLM_MODEL to an Ollama model, e.g. gemma4:e2b-it-qat"
        base = (settings.llm_base_url or "http://127.0.0.1:11434").rstrip("/").removesuffix("/v1")
        try:
            names = {m["name"] for m in httpx2.get(base + "/api/tags", timeout=3).json().get("models", [])}
        except Exception:
            return False, "Ollama isn't running. Start the Ollama app (or run: ollama serve)"
        pulled = model in names or f"{model}:latest" in names
        return pulled, "" if pulled else f"Model not downloaded yet. Run: ollama pull {model}"
    ok = bool(model and (settings.llm_api_key or os.getenv("OPENAI_API_KEY") or settings.llm_base_url))
    return ok, "Missing: LLM_MODEL plus LLM_API_KEY or LLM_BASE_URL"


@app.get("/api/status")
def status():
    provider = settings.llm_provider
    ok, problem = _llm_check(provider)
    default_model = {"anthropic": "claude-opus-5-5", "groq": "openai/gpt-oss-120b"}.get(provider)
    return {
        "llm": {"provider": provider, "model": settings.llm_model or default_model, "key_found": ok,
                "problem": "" if ok else problem},
        "tools": settings.tool_keys(),
        "agents": [a.describe() | {"uses_llm": a.uses_llm} for a in ALL_AGENTS],
    }


# ------------------------------------------------------------------ accounts
@app.get("/api/accounts")
def list_accounts():
    return [a.public() | {"signin": SIGNIN.get(a.id)} for a in accounts.list_accounts()]


class NewAccount(BaseModel):
    label: str = ""
    mcp_key: str


@app.post("/api/accounts")
async def add_account(body: NewAccount):
    if len(body.mcp_key.strip()) < 20:
        raise HTTPException(400, "That doesn't look like an MCP key. Create one in systeme.io: Settings, then MCP & API keys.")
    try:
        acc = await accounts.add(body.label, body.mcp_key)
    except (SystemeError, Exception) as e:
        raise HTTPException(400, f"systeme.io didn't accept that key: {str(e)[:300]}")
    return acc.public()


@app.delete("/api/accounts/{account_id}")
def delete_account(account_id: str):
    accounts.remove(account_id)
    return {"ok": True}


@app.post("/api/accounts/{account_id}/sign-in")
async def sign_in(account_id: str):
    try:
        accounts.get(account_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    if SIGNIN.get(account_id, {}).get("status") == "running":
        raise HTTPException(409, "A sign-in window is already open for this account.")
    state = SIGNIN[account_id] = {"status": "running", "messages": []}

    async def go():
        try:
            await accounts.sign_in(account_id, log=state["messages"].append)
            state["status"] = "done"
        except Exception as e:
            state["status"] = "failed"
            state["messages"].append(str(e)[:400])

    asyncio.get_running_loop().create_task(go())
    return state


# ------------------------------------------------------------------ jobs
@app.get("/api/jobs")
def list_jobs():
    out = []
    for d in sorted(JOBS_DIR.iterdir(), reverse=True):
        if (d / "job.json").exists():
            j = Job(d).data
            out.append({"id": j["id"], "product": j["product"], "account_id": j["account_id"],
                        "deployed": (d / "deploy.json").exists(), "running": j["id"] in RUNNING,
                        "agents": {k: v.get("status") for k, v in j["agents"].items()}})
    return out[:100]


class NewJob(BaseModel):
    product: str
    affiliate_link: str
    account_id: str
    locale: str = "en"
    notes: str = ""


@app.post("/api/jobs")
async def create_job(body: NewJob):
    if len(body.product.strip()) < 2:
        raise HTTPException(400, "Enter the product name.")
    if not re.match(r"^https?://\S+$", body.affiliate_link.strip()):
        raise HTTPException(400, "Enter your affiliate link as a full address starting with https://")
    try:
        accounts.get(body.account_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    job = Job.create(body.product, body.affiliate_link, body.account_id, body.locale, body.notes)
    _background(job.dir.name, orchestrator.run_build, job)
    return {"id": job.dir.name}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _job(job_id)
    data = job.data
    data["running"] = job_id in RUNNING
    data["outputs"] = {a.key: job.load_output(a.key) for a in ALL_AGENTS if job.has(a.key)}
    return data


@app.post("/api/jobs/{job_id}/agents/{key}/run")
async def rerun(job_id: str, key: str, continue_after: bool = True):
    job = _job(job_id)
    if key not in BY_KEY or key == "deploy":
        raise HTTPException(400, "Unknown agent")
    if continue_after:
        _background(job_id, orchestrator.run_build, job, key)
    else:
        _background(job_id, orchestrator.run_agent, job, key)
    return {"ok": True}


@app.put("/api/jobs/{job_id}/outputs/{key}")
def edit_output(job_id: str, key: str, value: dict = Body(...)):
    job = _job(job_id)
    if key not in EDITABLE:
        raise HTTPException(400, f"'{key}' can't be edited here")
    try:
        obj = EDITABLE[key].model_validate(value)
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:8]))
    job.save(key, obj)
    job.log(key, "Edited by hand")
    return {"ok": True}


@app.get("/api/jobs/{job_id}/preview", response_class=HTMLResponse)
def preview(job_id: str):
    job = _job(job_id)
    if not job.has("writer"):
        return HTMLResponse("<p style='font:16px system-ui;padding:24px'>The preview appears once the writer has finished.</p>")
    content = job.load_output("writer", PageContent)
    images = job.load_output("images", ImageSet) if job.has("images") else None
    return HTMLResponse(preview_document(content, images, job.data["affiliate_link"]))


class DeployBody(BaseModel):
    confirm: bool = False


@app.post("/api/jobs/{job_id}/deploy")
async def deploy(job_id: str, body: DeployBody):
    job = _job(job_id)
    if not body.confirm:
        raise HTTPException(400, "Tick the confirmation box: deploying creates a funnel in your systeme.io account.")
    if not job.has("writer"):
        raise HTTPException(400, "The page isn't written yet.")
    _background(job_id, orchestrator.run_agent, job, "deploy")
    return {"ok": True}


# ------------------------------------------------------------------ page
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def _clear_interrupted() -> None:
    """Agents still marked running belong to a previous app process that was closed mid-run."""
    if not JOBS_DIR.exists():
        return
    for d in JOBS_DIR.iterdir():
        if not (d / "job.json").exists():
            continue
        job = Job(d)
        stale = [k for k, v in job.data["agents"].items() if v.get("status") == "running"]
        for key in stale:
            job.set_agent(key, status="failed", error="Stopped because sitegen was closed. Click Run again.")
            job.log(key, "Stopped because sitegen was closed. Click Run again to continue.")


def main() -> None:
    import webbrowser

    _clear_interrupted()

    import uvicorn

    port = int(os.getenv("SITEGEN_PORT", "8765"))
    url = f"http://127.0.0.1:{port}"
    print(f"sitegen is running at {url}  (Ctrl+C to stop)")
    if not os.getenv("SITEGEN_NO_BROWSER"):
        webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
