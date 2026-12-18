"""Deployment agent: builds the approved page in the product's systeme.io account and checks the live result.

What the MCP can do (verified on a probe page): create a funnel and page, add Sections with Headline and Text
elements, and set their content as HTML. Text HTML keeps links, inline styles, images by URL and JSON-LD.
What it can't do: set the page's SEO title, meta description, social image or URL path. Those come back as a
checklist until browser automation (using the account's saved session) is built.
"""

from __future__ import annotations

import asyncio
import re

import httpx2

from .. import accounts
from ..render import FONT, build_blocks
from ..systeme import SystemeMCP
from .base import Agent
from .models import DeployResult, ImageSet, PageContent

HEADLINE_SIZES = {1: (40, 30), 2: (30, 24), 3: (24, 20)}


class DeployAgent(Agent):
    key = "deploy"
    title = "Deploy"
    role = "Creates the funnel and page in the product's systeme.io account, builds every section, and checks the live page."
    tools = ["systeme.io MCP", "Playwright (saved sign-in) for SEO settings: next to build"]
    needs = ["writer", "images"]
    uses_llm = False

    def run(self) -> DeployResult:
        return asyncio.run(self._run())

    async def _run(self) -> DeployResult:
        d = self.inputs
        account = accounts.get(d["account_id"])
        content = self.job.load_output("writer", PageContent)
        images = self.job.load_output("images", ImageSet) if self.job.has("images") else None
        blocks = build_blocks(content, images, d["affiliate_link"])

        async with SystemeMCP(key=account.mcp_key) as s:
            funnel = await s.call("create_funnel", {"data": {"name": f"{d['product']} review", "locale": d.get("locale") or "en"}})
            step = await s.call("create_funnel_step", {"funnelId": funnel["id"], "data": {
                "name": f"{d['product']} review", "type": "sales_page", "locale": d.get("locale") or "en"}})
            page_id = step["pageId"]
            self.log(f"Created funnel and page in {account.subdomain or account.label}")

            added = await build_page(s, page_id, blocks, self.log)

        page_url = step["url"]
        verification = await asyncio.to_thread(_verify, page_url, d["affiliate_link"])
        self.log(f"Live check: {verification['affiliate_links']} affiliate links, "
                 f"{verification['images']} images, title tag {'set' if verification['title'] else 'not set yet'}")

        product_img = next((i.url for i in (images.images if images else []) if i.slot == "product"), "")
        signed_in = account.session_path().exists()
        result = DeployResult(
            account=account.subdomain or account.label,
            funnel_id=funnel["id"], step_id=step["id"], page_id=page_id, page_url=page_url,
            dashboard_url=f"https://systeme.io/dashboard/funnels/{funnel['id']}",
            elements_added=added,
            seo_checklist={
                "Page title": content.title_tag,
                "Meta description": content.meta_description,
                "URL path": content.slug,
                "Social image": product_img,
            },
            still_to_do=[
                "Set the page's SEO title, meta description and social image (page settings in the systeme.io editor)",
                f"Change the page URL path to /{content.slug}",
            ] + ([] if signed_in else ["Sign in to this account on the Accounts page so these steps can be automated"]),
            verification=verification,
        )
        self.job.save(self.key, result)
        return result


async def build_page(s: SystemeMCP, page_id: int, blocks, log=print) -> int:
    """Append one Section (Headline + Text) per block to the page. Returns the number of elements filled."""
    entities = (await s.call("get_page_editable_content", {"pageId": page_id}))["entities"]
    body = next(e for e in entities if e["type"] == "Body")
    known = {e["id"] for e in entities}
    offset = len(body.get("childIds", []))
    added = 0

    async def act(actions):
        nonlocal known
        res = await s.call("update_page_content", {"pageId": page_id, "actions": actions})
        ents = res["entities"]
        new = [e for e in ents if e["id"] not in known]
        known |= {e["id"] for e in ents}
        return new

    for i, b in enumerate(blocks):
        new = await act([{"type": "add_library_element", "payload": {
            "libraryElementType": "LibrarySection", "parentId": body["id"], "position": offset + i}}])
        column = next(e for e in new if e["type"] == "Column")
        adds = []
        if b.heading and b.level:
            adds.append({"type": "add_library_element", "payload": {
                "libraryElementType": "LibraryHeadline", "parentId": column["id"], "position": 0}})
        adds.append({"type": "add_library_element", "payload": {
            "libraryElementType": "LibraryText", "parentId": column["id"], "position": len(adds)}})
        new = await act(adds)

        updates = []
        for e in new:
            if e["type"] == "Headline" and b.heading:
                size, mobile = HEADLINE_SIZES.get(b.level, (30, 24))
                tag = f"h{b.level}"
                updates.append({"type": "update_entity", "payload": {"entityId": e["id"], "entityType": "Headline",
                    "updatedProperties": {"content": f'<{tag} style="font-family:{FONT};font-weight:700">{_esc(b.heading)}</{tag}>', "fontSize": size,
                                          "mobileFontSize": mobile, "lineHeight": int(size * 1.25),
                                          "mobileLineHeight": int(mobile * 1.25)}}})
            elif e["type"] == "Text":
                updates.append({"type": "update_entity", "payload": {"entityId": e["id"], "entityType": "Text",
                    "updatedProperties": {"content": b.body_html}}})
        await act(updates)
        added += len(updates)
        log(f"Built section {i + 1}/{len(blocks)}: {b.heading or b.key}")
    return added


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _verify(url: str, affiliate_link: str) -> dict:
    try:
        html = httpx2.get(url, timeout=30, follow_redirects=True).text
    except httpx2.HTTPError as e:
        return {"reachable": False, "error": str(e), "affiliate_links": 0, "images": 0, "title": None}
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.S)
    return {
        "reachable": True,
        "affiliate_links": len({m.start() for form in {affiliate_link, affiliate_link.replace("&", "&amp;")}
                                for m in re.finditer(re.escape(f'href="{form}"'), html)}),
        "images": len(re.findall(r"<img\b", html)),
        "title": title.group(1).strip() if title and title.group(1).strip() else None,
        "faq_schema": "FAQPage" in html,
    }
