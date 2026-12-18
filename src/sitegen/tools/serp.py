"""Google results through Serper.dev: organic results, People Also Ask, related searches, images, autocomplete."""

from __future__ import annotations

from typing import Any

import httpx2

from ..config import settings
from . import ToolError, require

BASE = "https://google.serper.dev"


def _post(endpoint: str, payload: dict[str, Any]) -> dict:
    key = require(settings.serper_key, "Serper", "SERPER_API_KEY")
    try:
        r = httpx2.post(f"{BASE}/{endpoint}", json=payload, headers={"X-API-KEY": key}, timeout=30)
        r.raise_for_status()
        return r.json()
    except httpx2.HTTPStatusError as e:
        raise ToolError(f"Serper {endpoint} returned {e.response.status_code}: {e.response.text[:200]}") from e
    except httpx2.HTTPError as e:
        raise ToolError(f"Serper {endpoint} failed: {e}") from e


def google(query: str, *, gl: str = "us", hl: str = "en", num: int = 10) -> dict:
    """Return {organic: [{title, link, snippet}], people_also_ask: [question], related: [query]}."""
    d = _post("search", {"q": query, "gl": gl, "hl": hl, "num": num})
    return {
        "organic": [{"title": o.get("title"), "link": o.get("link"), "snippet": o.get("snippet")} for o in d.get("organic", [])],
        "people_also_ask": [p.get("question") for p in d.get("peopleAlsoAsk", []) if p.get("question")],
        "related": [r.get("query") for r in d.get("relatedSearches", []) if r.get("query")],
    }


def autocomplete(query: str, *, gl: str = "us", hl: str = "en") -> list[str]:
    d = _post("autocomplete", {"q": query, "gl": gl, "hl": hl})
    return [s.get("value") for s in d.get("suggestions", []) if s.get("value")]


def images(query: str, *, num: int = 20, gl: str = "us") -> list[dict]:
    """Return [{url, width, height, title, page (where it was found), domain}]."""
    d = _post("images", {"q": query, "num": num, "gl": gl})
    return [
        {
            "url": i.get("imageUrl"),
            "width": i.get("imageWidth"),
            "height": i.get("imageHeight"),
            "title": i.get("title"),
            "page": i.get("link"),
            "domain": i.get("domain") or i.get("source"),
        }
        for i in d.get("images", [])
        if i.get("imageUrl")
    ]
