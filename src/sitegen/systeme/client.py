"""Thin async client for the systeme.io MCP server (https://mcp.systeme.io/mcp).

Usage:
    async with SystemeMCP() as sio:
        domains = await sio.call("get_domains")
"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from ..config import settings

# Tools that delete data or send messages. call() refuses them unless allow_destructive=True.
DESTRUCTIVE_PREFIXES = ("delete_", "remove_", "send_")


class SystemeError(RuntimeError):
    pass


class SystemeMCP:
    def __init__(self, url: str | None = None, key: str | None = None):
        self.url = url or settings.systeme_mcp_url
        self.key = key or settings.require_systeme_key()
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.server_instructions: str | None = None

    async def __aenter__(self) -> "SystemeMCP":
        self._stack = AsyncExitStack()
        # Key goes in a header, not the URL, so it stays out of logs.
        http = await self._stack.enter_async_context(create_mcp_http_client(headers={"X-MCP-Key": self.key}))
        read, write = await self._stack.enter_async_context(
            streamable_http_client(self.url, http_client=http, max_sse_event_size=None)
        )
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        init = await self.session.initialize()
        self.server_instructions = getattr(init, "instructions", None)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stack:
            await self._stack.aclose()

    async def list_tools(self) -> list[Any]:
        assert self.session
        result = await self.session.list_tools()
        return list(result.tools)

    async def call(self, name: str, arguments: dict | None = None, *, allow_destructive: bool = False) -> Any:
        """Call a tool and return its result: parsed JSON when the text is JSON, else the raw text."""
        assert self.session
        if name.startswith(DESTRUCTIVE_PREFIXES) and not allow_destructive:
            raise SystemeError(f"Refusing to call '{name}' without allow_destructive=True.")
        result = await self.session.call_tool(name, arguments or {})
        if getattr(result, "structuredContent", None):
            payload: Any = result.structuredContent
        else:
            text = "\n".join(getattr(c, "text", "") for c in getattr(result, "content", []) or [])
            try:
                payload = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                payload = text
        if getattr(result, "isError", False):
            raise SystemeError(f"{name} failed: {payload}")
        # Validation failures come back as RFC 7807 problem documents, not as isError.
        if isinstance(payload, dict) and "rfc7807" in str(payload.get("type", "")):
            raise SystemeError(f"{name}: {payload.get('title')}: {payload.get('detail')}")
        # Several systeme.io tools wrap their answer as {"result": ...}
        if isinstance(payload, dict) and set(payload) == {"result"}:
            inner = payload["result"]
            if isinstance(inner, str):
                try:
                    return json.loads(inner)
                except json.JSONDecodeError:
                    return inner
            return inner
        return payload
