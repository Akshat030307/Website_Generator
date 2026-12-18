"""Tool adapters the agents call. Each raises ToolError when its key is missing or the API fails."""

from __future__ import annotations


class ToolError(RuntimeError):
    pass


def require(key: str | None, name: str, env: str) -> str:
    if not key:
        raise ToolError(f"{name} key missing: add {env} to .env and restart.")
    return key
