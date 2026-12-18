"""systeme.io accounts: one per product (each gets its own <name>.systeme.io subdomain).

Stored locally in data/accounts.json (git-ignored). Each account has an MCP key and, after the
user signs in once in a real browser window, a saved browser session in data/sessions/<id>.json.
No passwords are stored.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from .config import settings
from .systeme import SystemeMCP

ACCOUNTS_FILE = settings.data_dir / "accounts.json"
SESSIONS_DIR = settings.data_dir / "sessions"
LOGIN_URL = "https://systeme.io/dashboard"


class Account(BaseModel):
    id: str
    label: str
    mcp_key: str
    subdomain: str | None = None
    added_at: str

    def session_path(self) -> Path:
        return SESSIONS_DIR / f"{self.id}.json"

    def public(self) -> dict:
        p = self.session_path()
        return {
            "id": self.id,
            "label": self.label,
            "subdomain": self.subdomain,
            "key_hint": f"…{self.mcp_key[-4:]}",
            "signed_in": p.exists(),
            "session_saved_at": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="minutes") if p.exists() else None,
        }


def _load() -> list[Account]:
    if not ACCOUNTS_FILE.exists():
        # First run: seed with the key from .env so the existing account just works.
        if settings.systeme_mcp_key:
            return [Account(id="default", label="Default account", mcp_key=settings.systeme_mcp_key,
                            added_at=datetime.now().isoformat(timespec="minutes"))]
        return []
    return [Account(**a) for a in json.loads(ACCOUNTS_FILE.read_text())]


def _store(accounts: list[Account]) -> None:
    ACCOUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps([a.model_dump() for a in accounts], indent=2))
    ACCOUNTS_FILE.chmod(0o600)


def list_accounts() -> list[Account]:
    return _load()


def get(account_id: str) -> Account:
    for a in _load():
        if a.id == account_id:
            return a
    raise ValueError(f"No systeme.io account '{account_id}'. Add it on the Accounts page.")


async def add(label: str, mcp_key: str) -> Account:
    """Check the key against the MCP server, read the account's subdomain, and save it."""
    mcp_key = mcp_key.strip()
    async with SystemeMCP(key=mcp_key) as s:
        domains = await s.call("get_domains")
    sub = next((d["name"] for d in domains.get("items", []) if d.get("default")), None)
    acc_id = re.sub(r"[^a-z0-9]+", "-", (sub or label).split(".")[0].lower()).strip("-") or "account"
    accounts = [a for a in _load() if a.id != acc_id]
    acc = Account(id=acc_id, label=label.strip() or sub or acc_id, mcp_key=mcp_key, subdomain=sub,
                  added_at=datetime.now().isoformat(timespec="minutes"))
    _store(accounts + [acc])
    return acc


def remove(account_id: str) -> None:
    _store([a for a in _load() if a.id != account_id])
    get_session = SESSIONS_DIR / f"{account_id}.json"
    get_session.unlink(missing_ok=True)


async def sign_in(account_id: str, log=print, timeout_s: int = 300) -> None:
    """Open a visible browser at the systeme.io login, wait for the user to sign in, save the session."""
    from playwright.async_api import async_playwright

    acc = get(account_id)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=False)
        context = await browser.new_context(viewport={"width": 1280, "height": 860})
        page = await context.new_page()
        await page.goto(LOGIN_URL)
        log(f"A browser window opened. Sign in to the systeme.io account for {acc.subdomain or acc.label}.")
        deadline = timeout_s * 1000
        waited = 0
        while waited < deadline:
            url = page.url
            if "/dashboard" in url and "login" not in url:
                break
            await page.wait_for_timeout(1000)
            waited += 1000
        else:
            await browser.close()
            raise RuntimeError("Sign-in timed out after 5 minutes; nothing was saved.")
        await page.wait_for_timeout(2000)
        await context.storage_state(path=str(acc.session_path()))
        acc.session_path().chmod(0o600)
        await browser.close()
    log("Signed in. The session is saved on this computer for the deployment agent.")
