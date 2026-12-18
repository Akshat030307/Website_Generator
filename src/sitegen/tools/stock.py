"""Free stock photos: Pexels and Unsplash. Both allow commercial use; both ask for credit and allow hotlinking."""

from __future__ import annotations

import httpx2

from ..config import settings
from . import ToolError


def pexels(query: str, *, per_page: int = 8) -> list[dict]:
    if not settings.pexels_key:
        return []
    try:
        r = httpx2.get(
            "https://api.pexels.com/v1/search",
            params={"query": query, "per_page": per_page, "orientation": "landscape"},
            headers={"Authorization": settings.pexels_key},
            timeout=30,
        )
        r.raise_for_status()
    except httpx2.HTTPError as e:
        raise ToolError(f"Pexels search failed: {e}") from e
    return [
        {
            "url": p["src"]["large"],
            "width": p.get("width"),
            "height": p.get("height"),
            "alt": p.get("alt"),
            "page": p.get("url"),
            "credit": f"Photo by {p.get('photographer')} on Pexels",
            "license": "Pexels license (free for commercial use)",
            "provider": "pexels",
        }
        for p in r.json().get("photos", [])
    ]


def unsplash(query: str, *, per_page: int = 8) -> list[dict]:
    if not settings.unsplash_key:
        return []
    try:
        r = httpx2.get(
            "https://api.unsplash.com/search/photos",
            params={"query": query, "per_page": per_page, "orientation": "landscape"},
            headers={"Authorization": f"Client-ID {settings.unsplash_key}"},
            timeout=30,
        )
        r.raise_for_status()
    except httpx2.HTTPError as e:
        raise ToolError(f"Unsplash search failed: {e}") from e
    return [
        {
            "url": p["urls"]["regular"],
            "width": p.get("width"),
            "height": p.get("height"),
            "alt": p.get("alt_description"),
            "page": p["links"]["html"],
            "credit": f"Photo by {p['user']['name']} on Unsplash",
            "license": "Unsplash license (free for commercial use)",
            "provider": "unsplash",
            "download_location": p["links"].get("download_location"),
        }
        for p in r.json().get("results", [])
    ]


def unsplash_mark_used(download_location: str | None) -> None:
    """Unsplash's API terms ask apps to ping download_location when a photo is used."""
    if download_location and settings.unsplash_key:
        try:
            httpx2.get(download_location, headers={"Authorization": f"Client-ID {settings.unsplash_key}"}, timeout=15)
        except httpx2.HTTPError:
            pass


def search(query: str, per_page: int = 8) -> list[dict]:
    return pexels(query, per_page=per_page) + unsplash(query, per_page=per_page)
