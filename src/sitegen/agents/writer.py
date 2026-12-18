"""Writer agent: writes the page, section by section, from the dossier and the SEO plan."""

from __future__ import annotations

import json
import re

from .base import RULES, Agent
from .models import FAQ, ComplianceReport, ImageSlot, Issue, PageContent, PageSection, ResearchDossier, SEOPlan

SYSTEM = f"""You write long-form affiliate review pages in the style of a careful, plain-spoken consumer guide.
Follow the SEO plan's outline, headings and keywords; write every section's body as clean HTML.
- Sections: use the outline's keys, headings and levels. The first section is the hero: its heading is the h1,
  its html is a 2-3 sentence intro that includes the affiliate disclosure in one short line.
- Body HTML may use only: p, h3, ul, ol, li, strong, em, table, tr, th, td, a. Short paragraphs (2-4 sentences).
  Link to sources with <a href="..."> where a fact needs support. No inline styles, scripts or images.
- Put a cta_label (e.g. "Check the current price", "See today's price on the official site") after the hero,
  after the benefits or how-it-works section, after pricing, and after the verdict. Never "Click here".
- image_slots: 3-6 pictures that carry meaning: the product itself (kind "product"), key ingredients
  ("ingredient"), the person or outcome ("lifestyle"). Reference them from sections via image_slot.
- faqs: answer every question from the SEO plan, 2-4 sentences each, from the dossier only. If the dossier can't
  answer one, drop it.
- Write in the language the operator asked for. Keyword use must read naturally.
{RULES}"""

REVISE_SYSTEM = f"""You revise an affiliate review page so it passes a compliance review. Apply every must_fix issue
exactly; apply suggestions where they help. Keep everything else unchanged. Return the full corrected page.
{RULES}"""


# ---- section-by-section mode, for models with a small per-request limit ----
FRAME_SYSTEM = f"""You plan the frame of an affiliate review page before its sections are written: the CTA accent
colour, the affiliate disclosure, the footer disclaimers, the pictures, and which sections get a picture or a
call-to-action button. image_slots: 3-6 pictures that carry meaning (product, key ingredients, lifestyle).
Put a cta_label ("Check the current price", "See today's price on the official site"; never "Click here")
after the hero, after benefits or how-it-works, after pricing and after the verdict.
{RULES}"""

SECTION_SYSTEM = f"""You write sections of a long-form affiliate review page, in the voice of a careful,
plain-spoken consumer guide. Write only the sections asked for, as clean body HTML (no heading: it is added
separately). Allowed tags: p, h3, ul, ol, li, strong, em, table, tr, th, td, a. Short paragraphs of 2-4
sentences. Link sources with <a href="..."> where a fact needs support. No inline styles, scripts or images.
Length: the hero section is a 2-3 sentence intro (50-90 words) that includes the affiliate disclosure in one
short line. Every other section is 180-300 words of useful, specific detail from the research.
Do not repeat the section heading in the HTML.
Use only the research given. Keywords must read naturally.
{RULES}"""

FAQ_SYSTEM = f"""You answer FAQ questions for an affiliate review page, 2-4 sentences each, from the research only.
Drop any question the research cannot answer.
{RULES}"""

FRAME_SCHEMA = {
    "type": "object",
    "properties": {
        "accent_color": {"type": "string"},
        "disclosure": {"type": "string"},
        "disclaimers": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "image_slots": {"type": "array", "items": ImageSlot.model_json_schema(), "maxItems": 6},
        "sections": {"type": "array", "items": {"type": "object", "properties": {
            "key": {"type": "string"}, "image_slot": {"type": ["string", "null"]}, "cta_label": {"type": ["string", "null"]}},
            "required": ["key"]}, "maxItems": 14},
    },
    "required": ["accent_color", "disclosure", "disclaimers", "image_slots", "sections"],
}

SECTIONS_SCHEMA = {"type": "object", "properties": {"sections": {"type": "array", "items": {"type": "object", "properties": {
    "key": {"type": "string"}, "html": {"type": "string"}}, "required": ["key", "html"]}, "maxItems": 3}}, "required": ["sections"]}

FAQS_SCHEMA = {"type": "object", "properties": {"faqs": {"type": "array", "items": FAQ.model_json_schema(), "maxItems": 8}}, "required": ["faqs"]}

# Which dossier fields a section needs, by words in its key, heading or purpose.
_TOPICS = [
    (("ingredient", "formula", "component", "feature", "inside"), ["ingredients_or_features", "studies"]),
    (("work", "mechanism", "science", "study", "studies", "research", "evidence", "clinical"), ["how_it_works", "studies"]),
    (("benefit", "result", "help"), ["benefits_claimed"]),
    (("use", "dosage", "take", "direction"), ["usage"]),
    (("price", "pricing", "cost", "buy", "order", "guarantee", "refund", "package"), ["pricing", "guarantee"]),
    (("side", "safe", "safety", "caution", "risk", "careful", "avoid", "who should"), ["side_effects_and_cautions", "audience"]),
    (("review", "customer", "feedback", "testimonial", "user", "people say"), ["customer_quotes"]),
    (("who", "for whom", "audience"), ["audience", "side_effects_and_cautions"]),
]
_OVERVIEW = ["ingredients_or_features", "benefits_claimed", "pricing", "guarantee", "side_effects_and_cautions", "open_questions"]
_ALWAYS = ["product_name", "official_url", "vendor", "category", "product_type", "summary", "risky_claims"]


def dossier_for(dossier: ResearchDossier, text: str, room: int) -> str:
    """The parts of the dossier a section about `text` needs, as JSON of at most `room` characters."""
    text = text.lower()
    fields: list[str] = []
    for words, names in _TOPICS:
        if any(w in text for w in words):
            fields += [n for n in names if n not in fields]
    if not fields:
        fields = _OVERVIEW
    data = dossier.model_dump(include=set(_ALWAYS + fields))
    out = json.dumps(data, ensure_ascii=False)
    while len(out) > room:  # shorten the longest list until it fits
        lists = [k for k, v in data.items() if isinstance(v, list) and v]
        if not lists:
            return out[:room]
        k = max(lists, key=lambda k: len(json.dumps(data[k])))
        data[k] = data[k][: max(0, int(len(data[k]) * 0.8))] if len(data[k]) > 1 else []
        out = json.dumps(data, ensure_ascii=False)
    return out


def _strip_heading(html: str) -> str:
    """Drop a heading the model repeated at the top of a section body (the page adds the heading itself)."""
    return re.sub(r"^\s*<h[1-6][^>]*>.*?</h[1-6]>\s*", "", html, count=1, flags=re.S | re.I)


def _groups(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


class WriterAgent(Agent):
    key = "writer"
    title = "Writer"
    role = "Writes every section, the FAQ and the disclaimers from the research and the SEO plan."
    tools = []
    needs = ["research", "seo"]

    def run(self) -> PageContent:
        dossier = self.job.load_output("research", ResearchDossier)
        seo = self.job.load_output("seo", SEOPlan)
        notes = self.inputs.get("notes") or "none"
        if self.compact:
            result = self._write_in_parts(dossier, seo, notes)
        else:
            result = self._write_whole(dossier, seo, notes)
        self.job.save(self.key, result)
        words = sum(len(s.html.split()) for s in result.sections) + sum(len(f.answer.split()) for f in result.faqs)
        self.log(f"Wrote {len(result.sections)} sections, {len(result.faqs)} FAQs, about {words} words")
        return result

    def _write_whole(self, dossier: ResearchDossier, seo: SEOPlan, notes: str) -> PageContent:
        self.log("Writing the page (this takes a few minutes)")
        content = self.llm.complete_json(
            SYSTEM,
            f"Language: {self.inputs.get('locale') or 'en'}\nOperator notes: {notes}\n\n"
            f"SEO plan:\n{seo.model_dump_json(indent=1)}\n\nResearch dossier:\n{dossier.model_dump_json(indent=1)}\n\n"
            "Write the PageContent. Copy title_tag, meta_description and slug from the SEO plan.",
            PageContent.model_json_schema(),
            max_tokens=64_000,
        )
        return PageContent.model_validate(content)

    def _write_in_parts(self, dossier: ResearchDossier, seo: SEOPlan, notes: str) -> PageContent:
        lang = self.inputs.get("locale") or "en"
        outline = seo.outline
        self.log(f"The model takes small requests, so writing {len(outline)} sections in parts (a few minutes per part)")

        # 1. Frame: colour, disclosure, disclaimers, pictures, where pictures and buttons go.
        plan_text = json.dumps([{"key": o.key, "heading": o.heading, "purpose": o.purpose} for o in outline], ensure_ascii=False)
        head = f"Language: {lang}\nOperator notes: {notes}\n\nSections:\n{plan_text}\n\n"
        brief = dossier_for(dossier, "overview", self.room(FRAME_SYSTEM, head, schema=FRAME_SCHEMA))
        frame = self.llm.complete_json(FRAME_SYSTEM, head + f"Research:\n{brief}\n\nPlan the frame.", FRAME_SCHEMA, max_tokens=8_000)
        placements = {p["key"]: p for p in frame.get("sections", [])}
        self.log(f"Planned the frame: {len(frame['image_slots'])} pictures")

        # 2. Sections, a few per request, each with only the research it needs.
        headings = "\n".join(f"- {o.heading}" for o in outline)
        html: dict[str, str] = {}
        def write(group: list) -> None:
            asks = json.dumps([o.model_dump() for o in group], ensure_ascii=False)
            head = (f"Language: {lang}\nOperator notes: {notes}\nAffiliate disclosure (use in the hero): {frame['disclosure']}\n"
                    f"Primary keyword: {seo.primary_keyword}\n\nThe whole page, for flow:\n{headings}\n\n"
                    f"Write these {len(group)} section(s), one entry each with its key. "
                    f"Each is 180-300 words (the hero 50-90):\n{asks}\n\n")
            topic = " ".join(f"{o.key} {o.heading} {o.purpose}" for o in group)
            research = dossier_for(dossier, topic, self.room(SECTION_SYSTEM, head, schema=SECTIONS_SCHEMA))
            got = self.llm.complete_json(SECTION_SYSTEM, head + f"Research:\n{research}", SECTIONS_SCHEMA, max_tokens=12_000)
            for item in got["sections"]:
                if item.get("html"):
                    html[item["key"]] = _strip_heading(item["html"])

        for group in _groups(outline, 2):
            write(group)
            for o in group:  # small models sometimes answer only one of two: ask once more for the one missing
                if not html.get(o.key):
                    write([o])
            self.log(f"Wrote: {', '.join(o.heading for o in group)}")

        # 3. FAQ, in batches.
        faqs: list[FAQ] = []
        for batch in _groups(seo.faq_questions, 6):
            head = f"Language: {lang}\n\nQuestions:\n" + "\n".join(f"- {q}" for q in batch) + "\n\n"
            research = dossier_for(dossier, " ".join(batch), self.room(FAQ_SYSTEM, head, schema=FAQS_SCHEMA))
            got = self.llm.complete_json(FAQ_SYSTEM, head + f"Research:\n{research}", FAQS_SCHEMA, max_tokens=8_000)
            faqs += [FAQ.model_validate(f) for f in got["faqs"]]
        self.log(f"Answered {len(faqs)} of {len(seo.faq_questions)} FAQ questions")

        slots = {i["slot"] for i in frame["image_slots"]}
        sections = []
        for o in outline:
            if not html.get(o.key):
                self.log(f"No text came back for '{o.heading}'; left out")
                continue
            place = placements.get(o.key, {})
            sections.append(PageSection(key=o.key, heading=o.heading, level=o.level, html=html[o.key],
                                        image_slot=place.get("image_slot") if place.get("image_slot") in slots else None,
                                        cta_label=place.get("cta_label")))
        return PageContent(title_tag=seo.title_tag, meta_description=seo.meta_description, slug=seo.slug,
                           accent_color=frame["accent_color"], sections=sections, faqs=faqs,
                           disclosure=frame["disclosure"], disclaimers=frame["disclaimers"],
                           image_slots=[ImageSlot.model_validate(i) for i in frame["image_slots"]])

    def revise_sections(self, content: PageContent, issues: list[Issue], dossier: ResearchDossier) -> PageContent:
        """Rewrite only the sections with must-fix issues, one request per section (small-limit models)."""
        by_key = {s.key: s for s in content.sections}
        faqs = list(content.faqs)
        faq_issues = [i for i in issues if i.section_key == "faq"]
        if faq_issues and faqs:
            fixes = json.dumps([i.model_dump() for i in faq_issues], ensure_ascii=False)
            fixed: list[FAQ] = []
            for batch in _groups(faqs, 8):
                head = (f"Fix these FAQ answers so they pass a compliance review. Apply every must_fix that concerns them; "
                        f"keep the rest unchanged; drop a question only if it can't be answered honestly.\nIssues:\n{fixes}\n\n"
                        f"FAQ:\n{json.dumps([f.model_dump() for f in batch], ensure_ascii=False)}\n\n")
                research = dossier_for(dossier, head, self.room(FAQ_SYSTEM, head, schema=FAQS_SCHEMA))
                got = self.llm.complete_json(FAQ_SYSTEM, head + f"Research:\n{research}", FAQS_SCHEMA, max_tokens=8_000)
                fixed += [FAQ.model_validate(f) for f in got["faqs"]]
            faqs = fixed
        for key in dict.fromkeys(i.section_key for i in issues):
            sec = by_key.get(key)
            if sec is None:
                continue
            fixes = json.dumps([i.model_dump() for i in issues if i.section_key == key], ensure_ascii=False)
            head = (f"Fix this section so it passes a compliance review. Apply every must_fix exactly and keep the rest.\n"
                    f"Issues:\n{fixes}\n\nSection (key {sec.key}, heading '{sec.heading}'):\n{sec.html}\n\n")
            research = dossier_for(dossier, f"{sec.key} {sec.heading}", self.room(SECTION_SYSTEM, head, schema=SECTIONS_SCHEMA))
            got = self.llm.complete_json(SECTION_SYSTEM, head + f"Research:\n{research}", SECTIONS_SCHEMA, max_tokens=12_000)
            new = next((x["html"] for x in got["sections"] if x.get("html")), None)
            if new:
                by_key[key] = sec.model_copy(update={"html": _strip_heading(new)})
        return content.model_copy(update={"sections": [by_key[s.key] for s in content.sections], "faqs": faqs})

    def revise(self, content: PageContent, report: ComplianceReport, dossier: ResearchDossier) -> PageContent:
        revised = self.llm.complete_json(
            REVISE_SYSTEM,
            f"Compliance issues:\n{report.model_dump_json(indent=1)}\n\nResearch dossier:\n{dossier.model_dump_json()}\n\n"
            f"Current page:\n{content.model_dump_json(indent=1)}",
            PageContent.model_json_schema(),
            max_tokens=64_000,
        )
        return PageContent.model_validate(revised)
