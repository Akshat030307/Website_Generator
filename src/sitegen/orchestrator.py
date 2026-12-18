"""Runs the agent team for a job: the build agents in order, then Deploy once the page is approved."""

from __future__ import annotations

import time
import traceback

from .agents import BUILD_PIPELINE, BY_KEY, Job
from .llm import LLMError
from .tools import ToolError


def run_agent(job: Job, key: str) -> bool:
    """Run one agent synchronously. Returns True on success. Status and errors go into job.json."""
    cls = BY_KEY[key]
    missing = [n for n in cls.needs if not job.has(n)]
    if missing:
        job.set_agent(key, status="blocked", error=f"Needs {', '.join(missing)} first")
        return False
    job.set_agent(key, status="running", started=time.time(), finished=None, error=None)
    try:
        cls(job).run()
        job.set_agent(key, status="done", finished=time.time())
        return True
    except (LLMError, ToolError, ValueError, RuntimeError) as e:
        job.set_agent(key, status="failed", finished=time.time(), error=str(e)[:1500])
        job.log(key, f"Failed: {e}")
    except Exception as e:
        job.set_agent(key, status="failed", finished=time.time(), error=f"{type(e).__name__}: {e}"[:1500])
        job.log(key, traceback.format_exc(limit=3))
    return False


def run_build(job: Job, start_at: str | None = None) -> None:
    """Run the build agents in order (optionally from one agent onward), stopping at the first failure."""
    keys = [a.key for a in BUILD_PIPELINE]
    if start_at:
        keys = keys[keys.index(start_at):]
    for k in keys:
        job.set_agent(k, status="waiting")
    for k in keys:
        if not run_agent(job, k):
            for rest in keys[keys.index(k) + 1:]:
                job.set_agent(rest, status="waiting")
            return
    job.log("team", "Page ready for your review. Check the preview, then deploy.")
