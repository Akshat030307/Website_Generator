"""SEO agent: studies what ranks for the product on Google and plans keywords, title, meta, slug and outline."""

from __future__ import annotations

import json

from ..tools import ToolError, serp
from .base import Agent
from .models import OutlineItem, ResearchDossier, SEOPlan

SYSTEM = """You are an SEO strategist for affiliate product review pages. From the Google results, People Also Ask
questions, related searches and autocomplete suggestions, plan one page that answers what searchers want.
- primary_keyword: usually '<product> review' or '<product> reviews'; pick by what the results show.
- title_tag 50-60 chars, meta_description 140-155 chars, both honest: no 'official', no fake urgency.
- slug: short, lowercase, hyphenated, includes the product name.
- outline: hero (level 1, the h1) first, then level-2 sections in a sensible reading order covering: what it is,
  ingredients/features, how it works, benefits (as claims), who it is for, who should be careful, pricing and
  guarantee, real customer feedback (only if the dossier has quotes), what science says, pros and cons,
  final verdict. Adapt to the product; skip sections the dossier can't support.
- faq_questions: 8-12, taken from People Also Ask and autocomplete where possible.
Use only the topics the research dossier can support."""


class SEOAgent(Agent):
    key = "seo"
    title = "SEO"
    role = "Studies what ranks on Google for the product and plans keywords, title, meta description, URL and outline."
    tools = ["Serper (Google results, People Also Ask, autocomplete)"]
    needs = ["research"]

    def run(self) -> SEOPlan:
        product = self.inputs["product"]
        dossier = self.job.load_output("research", ResearchDossier)
        gl = "us"
        hl = self.inputs.get("locale") or "en"

        serps = {}
        for q in [f"{product} review", f"{product} ingredients", f"does {product} work", f"{product} side effects"]:
            try:
                serps[q] = serp.google(q, gl=gl, hl=hl)
                self.log(f"Google results for: {q}")
            except ToolError as e:
                if "key missing" in str(e):
                    raise
                self.log(f"Skipped '{q}': {e}")
        suggestions = []
        try:
            suggestions = serp.autocomplete(product, gl=gl, hl=hl)
        except ToolError as e:
            self.log(f"Autocomplete skipped: {e}")

        # Titles, snippets and questions are all the planner needs from Google.
        digest = {q: {"top_results": [{"title": o["title"], "url": o["link"], "snippet": o["snippet"]} for o in d["organic"][:8]],
                      "people_also_ask": d["people_also_ask"], "related_searches": d["related"]}
                  for q, d in serps.items()}
        support = dossier.model_dump(include={"product_name", "category", "product_type", "summary", "audience",
                                              "ingredients_or_features", "benefits_claimed", "pricing", "guarantee",
                                              "side_effects_and_cautions", "open_questions"})
        support["customer_quotes_available"] = len(dossier.customer_quotes)
        support["studies_available"] = len(dossier.studies)
        head = f"Product: {product}\nLanguage: {hl}\n\nAutocomplete: {json.dumps(suggestions)}\n\n"
        schema = SEOPlan.model_json_schema()
        room = self.room(SYSTEM, head, schema=schema, cap=100_000)
        google = json.dumps(digest, ensure_ascii=False)[: int(room * 0.55)]
        facts = json.dumps(support, ensure_ascii=False)[: room - len(google)]
        plan = self.llm.complete_json(
            SYSTEM,
            f"{head}Google data (JSON):\n{google}\n\nResearch dossier (what we can support):\n{facts}",
            schema,
            max_tokens=16_000,
        )
        result = SEOPlan.model_validate(plan)
        # The page needs exactly one h1: a short hero intro first, everything else level 2 or 3.
        for o in result.outline:
            if o.level == 1:
                o.level = 2
        hero = next((o for o in result.outline if o.key == "hero"), None)
        if hero:
            result.outline.remove(hero)
        del result.outline[11:]  # room for the hero within the 12-section limit
        result.outline.insert(0, OutlineItem(key="hero", heading=result.h1, level=1,
                                             purpose="2-3 sentence intro: what this review covers, with the affiliate disclosure",
                                             keywords=[result.primary_keyword]))
        self.job.save(self.key, result)
        self.log(f"Keyword '{result.primary_keyword}', {len(result.outline)} sections, {len(result.faq_questions)} FAQs, slug /{result.slug}")
        return result
