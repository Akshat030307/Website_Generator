"""Images agent: finds a picture for every image slot the writer asked for, and records where it came from."""

from __future__ import annotations

from urllib.parse import urlparse

import httpx2

from ..tools import ToolError, serp, stock
from .base import Agent
from .models import ChosenImage, ImageSet, PageContent, ResearchDossier

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140 Safari/537.36"}


def _host(url: str | None) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.") if url else ""


def _squash(text: str | None) -> str:
    """Lowercase letters and digits only, so 'ProDentim', 'pro-dentim' and 'prodentim' all match."""
    return "".join(c for c in (text or "").lower() if c.isalnum())


def _loads(url: str) -> bool:
    """True if the URL answers with an image (some hosts block hotlinking)."""
    try:
        with httpx2.stream("GET", url, headers=UA, timeout=15, follow_redirects=True) as r:
            return r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
    except httpx2.HTTPError:
        return False


class ImagesAgent(Agent):
    key = "images"
    title = "Images"
    role = "Finds product shots through Google Images and lifestyle or ingredient photos on Unsplash, and checks each one loads."
    tools = ["Serper (Google Images)", "Unsplash"]
    needs = ["research", "writer"]
    uses_llm = False

    def run(self) -> ImageSet:
        content = self.job.load_output("writer", PageContent)
        dossier = self.job.load_output("research", ResearchDossier)
        official = _host(dossier.official_url)
        product = self.inputs["product"]
        chosen, missing, used = [], [], set()

        for slot in content.image_slots:
            pick = None
            try:
                if slot.kind == "product":
                    # Search by the product's name and only accept images that are clearly of it.
                    pick = self._google(f"{product} bottle", official, used, must_mention=product)
                else:
                    pick = self._stock(slot.search_query, used) or self._google(slot.search_query, official, used)
            except ToolError as e:
                if "key missing" in str(e):
                    raise
                self.log(f"{slot.slot}: search failed ({e})")
            if pick:
                pick.update(slot=slot.slot, alt=slot.description)
                chosen.append(ChosenImage(**pick))
                used.add(pick["url"])
                self.log(f"{slot.slot}: {pick['provider']} image from {_host(pick.get('source_page')) or 'unknown site'}")
                if pick["provider"] == "unsplash":
                    stock.unsplash_mark_used(pick.pop("download_location", None))
            else:
                missing.append(slot.slot)
                self.log(f"{slot.slot}: nothing suitable found")

        result = ImageSet(images=chosen, missing=missing)
        self.job.save(self.key, result)
        return result

    def _stock(self, query: str, used: set) -> dict | None:
        for p in stock.search(query, per_page=6):
            if p["url"] not in used and _loads(p["url"]):
                return {k: p[k] for k in ("url", "width", "height", "credit", "license", "provider")} | {
                    "source_page": p["page"], "download_location": p.get("download_location")}
        return None

    def _google(self, query: str, official_host: str, used: set, must_mention: str | None = None) -> dict | None:
        results = [r for r in serp.images(query, num=20) if r["url"] not in used and (r.get("width") or 0) >= 400]
        if must_mention:
            name = _squash(must_mention)
            results = [r for r in results if name in _squash(f"{r.get('title')} {r.get('page')} {r['url']}")]
        # Prefer the vendor's own images, then large images.
        results.sort(key=lambda r: (_host(r["page"]) != official_host and _host(r["url"]) != official_host, -(r.get("width") or 0)))
        for r in results[:8]:
            if _loads(r["url"]):
                own = official_host and official_host in (_host(r["page"]), _host(r["url"]))
                return {
                    "url": r["url"], "width": r.get("width"), "height": r.get("height"), "source_page": r["page"],
                    "credit": None if own else f"Image: {r.get('domain') or _host(r['page'])}",
                    "license": "Vendor's own image" if own else "Found via Google Images; rights belong to the owner",
                    "provider": "google",
                }
        return None
