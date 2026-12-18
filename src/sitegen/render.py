"""Turn PageContent + images + affiliate link into page blocks.

The same blocks feed the local preview and the systeme.io deployment, so what you approve is what ships.
Each block becomes one systeme.io Section holding a Headline element and a Text element (HTML).
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from html.parser import HTMLParser

from .agents.models import ImageSet, PageContent

ALLOWED = {"p", "h3", "h4", "ul", "ol", "li", "strong", "em", "b", "i", "table", "thead", "tbody", "tr", "th", "td", "a", "br", "small"}


class _Sanitizer(HTMLParser):
    """Keep only allowed tags; links keep href only (http/https) and get safe rel attributes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "iframe", "object"):
            self.skip += 1
            return
        if tag not in ALLOWED or self.skip:
            return
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if not href.startswith(("http://", "https://")):
                return self.out.append("<a>")
            return self.out.append(f'<a href="{html.escape(href, quote=True)}" target="_blank" rel="nofollow noopener">')
        self.out.append(f"<{tag}>")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "iframe", "object"):
            self.skip = max(0, self.skip - 1)
            return
        if tag in ALLOWED and not self.skip and tag != "br":
            self.out.append(f"</{tag}>")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(html.escape(data, quote=False))


def sanitize(fragment: str) -> str:
    s = _Sanitizer()
    s.feed(fragment)
    s.close()
    return "".join(s.out)


FONT = "-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
BODY_STYLE = f"text-align:left;font-family:{FONT};font-size:18px;line-height:1.7;color:#1d2330;max-width:760px;margin:0 auto"


@dataclass
class Block:
    key: str
    heading: str | None
    level: int
    body_html: str


def cta_html(label: str, link: str, color: str) -> str:
    return (
        f'<p style="text-align:center"><a href="{html.escape(link, quote=True)}" target="_blank" rel="nofollow sponsored noopener" '
        f'style="display:inline-block;background:{html.escape(color)};color:#ffffff;padding:16px 36px;border-radius:8px;'
        f'font-weight:700;font-size:19px;text-decoration:none">{html.escape(label)}</a></p>'
    )


def image_html(img) -> str:
    credit = f'<br><small>{html.escape(img.credit)}</small>' if img.credit else ""
    return (f'<p style="text-align:center"><img src="{html.escape(img.url, quote=True)}" alt="{html.escape(img.alt, quote=True)}" '
            f'loading="lazy" style="width:100%;max-width:720px;height:auto;border-radius:10px">{credit}</p>')


def build_blocks(content: PageContent, images: ImageSet | None, affiliate_link: str) -> list[Block]:
    by_slot = {i.slot: i for i in (images.images if images else [])}
    color = content.accent_color if content.accent_color.startswith("#") else "#C62828"
    blocks: list[Block] = []
    for s in content.sections:
        parts = []
        if s.image_slot and s.image_slot in by_slot:
            parts.append(image_html(by_slot[s.image_slot]))
        parts.append(sanitize(s.html))
        if s.cta_label:
            parts.append(cta_html(s.cta_label, affiliate_link, color))
        blocks.append(Block(s.key, s.heading, s.level, "".join(parts)))

    if content.faqs:
        faq_html = "".join(f'<h3 style="font-size:21px;line-height:1.35;margin:26px 0 6px">{html.escape(f.question)}</h3>'
                           f"<p>{html.escape(f.answer)}</p>" for f in content.faqs)
        ld = {
            "@context": "https://schema.org", "@type": "FAQPage",
            "mainEntity": [{"@type": "Question", "name": f.question,
                            "acceptedAnswer": {"@type": "Answer", "text": f.answer}} for f in content.faqs],
        }
        faq_html += f'<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False).replace("</", "<\\/")}</script>'
        blocks.append(Block("faq", "Frequently asked questions", 2, faq_html))

    footer = f"<p><strong>Affiliate disclosure:</strong> {html.escape(content.disclosure)}</p>"
    footer += "".join(f"<p><small>{html.escape(d)}</small></p>" for d in content.disclaimers)
    blocks.append(Block("footer", None, 0, f'<div style="font-size:14px;color:#5a6478">{footer}</div>'))
    # Every block's body is wrapped so systeme.io's centred serif default becomes a readable article column.
    for b in blocks:
        b.body_html = f'<div style="{BODY_STYLE}">{b.body_html}</div>'
    return blocks


PREVIEW_CSS = """
body{margin:0;font:17px/1.65 'Open Sans',system-ui,sans-serif;color:#1d2330;background:#fff}
section{padding:40px 20px;border-bottom:1px solid #eef0f4} section:nth-child(even){background:#f7f9fc}
.wrap{max-width:860px;margin:0 auto} h1{font-size:40px;line-height:1.2} h2{font-size:30px;line-height:1.25}
table{border-collapse:collapse;width:100%} td,th{border:1px solid #d8dde6;padding:8px;text-align:left}
.seo{background:#16203A;color:#fff;padding:14px 20px;font:14px/1.5 system-ui}
.seo b{color:#9fb3ff}
"""


def preview_document(content: PageContent, images: ImageSet | None, affiliate_link: str) -> str:
    blocks = build_blocks(content, images, affiliate_link)
    sections = []
    for b in blocks:
        head = f"<h{b.level}>{html.escape(b.heading)}</h{b.level}>" if b.heading and b.level else ""
        sections.append(f'<section><div class="wrap">{head}{b.body_html}</div></section>')
    seo = (f'<div class="seo"><b>Preview.</b> Title: {html.escape(content.title_tag)} &nbsp; '
           f'<b>URL:</b> /{html.escape(content.slug)}</div>')
    return (f"<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{html.escape(content.title_tag)}</title><meta name=\"description\" content=\"{html.escape(content.meta_description, quote=True)}\">"
            f"<style>{PREVIEW_CSS}</style></head><body>{seo}{''.join(sections)}</body></html>")
