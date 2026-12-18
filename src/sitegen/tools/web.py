"""Web research through Tavily: search with page text, and extract text from known URLs."""

from __future__ import annotations

from typing import Any

from ..config import settings
from . import ToolError, require


def _client():
    from tavily import TavilyClient

    return TavilyClient(api_key=require(settings.tavily_key, "Tavily", "TAVILY_API_KEY"))


def search(query: str, *, max_results: int = 5, raw_chars: int = 6000, **kw: Any) -> list[dict]:
    """Return [{title, url, content (snippet), raw (page text, truncated)}]."""
    try:
        res = _client().search(
            query, search_depth="advanced", max_results=max_results,
            include_raw_content="markdown" if raw_chars else False, **kw
        )
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"Tavily search failed for '{query}': {e}") from e
    return [
        {
            "title": r.get("title"),
            "url": r.get("url"),
            "content": r.get("content"),
            "raw": (r.get("raw_content") or "")[:raw_chars],
        }
        for r in res.get("results", [])
    ]


def extract(urls: list[str], *, raw_chars: int = 12000) -> list[dict]:
    """Return [{url, raw}] for each URL Tavily could read."""
    if not urls:
        return []
    try:
        res = _client().extract(urls=urls[:20], extract_depth="advanced", format="markdown")
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"Tavily extract failed: {e}") from e
    return [{"url": r.get("url"), "raw": (r.get("raw_content") or "")[:raw_chars]} for r in res.get("results", [])]
