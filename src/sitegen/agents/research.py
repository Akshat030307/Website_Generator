"""Research agent: runs a fixed set of web searches about the product and writes a sourced fact dossier.

Simple on purpose: 12 searches, the search snippets go to the model in one request, and PubMed studies
are looked up afterwards for the ingredients the dossier names.
"""

from __future__ import annotations

import json

from ..tools import ToolError, pubmed, web
from .base import RULES, Agent
from .models import ResearchDossier, Study

QUERIES = [
    "{p} review",
    "{p} official website",
    "{p} ingredients",
    "{p} how does it work",
    "{p} price",
    "{p} refund policy guarantee",
    "{p} side effects",
    "{p} how to use dosage",
    "{p} reviews reddit",
    "{p} trustpilot reviews",
    "{p} complaints",
    "{p} legit or scam",
]

SYSTEM = f"""You are a careful product researcher. From the search results given, write a research dossier.
- Every fact lists the URL(s) it came from. If something isn't in the results, leave it out.
- Phrase marketing statements as claims ("The maker says..."). List exaggerated or medical claims under risky_claims.
- customer_quotes: only verbatim text from the results, with its URL. Never paraphrase into a quote.
- ingredient_names: the plain names of the main active ingredients (e.g. "Lactobacillus reuteri"), for a study search.
- official_url: the vendor's own site, if any result comes from it or names it.
- Leave studies empty; they are added separately.
- Keep it short: a few strong facts per list, no repeats.
{RULES}"""


class ResearchAgent(Agent):
    key = "research"
    title = "Research"
    role = "Runs 12 web searches about the product (official site, ingredients, price, refunds, side effects, reviews) and writes a sourced fact dossier."
    tools = ["Tavily web search", "PubMed"]

    def run(self) -> ResearchDossier:
        product = self.inputs["product"]
        notes = self.inputs.get("notes") or "none"

        results: dict[str, dict] = {}
        for q in (t.format(p=product) for t in QUERIES):
            try:
                for r in web.search(q, max_results=3, raw_chars=0):
                    if r["url"] and r["url"] not in results:
                        results[r["url"]] = {"title": r["title"], "url": r["url"], "snippet": r["content"]}
            except ToolError as e:
                if "key missing" in str(e):
                    raise
                self.log(f"Search failed, skipped: {e}")
        if not results:
            raise RuntimeError("No search results; check the product name spelling.")
        self.log(f"Ran {len(QUERIES)} searches, {len(results)} results")

        head = f"Product: {product}\nOperator notes: {notes}\n\nSearch results (JSON):\n"
        schema = ResearchDossier.model_json_schema()
        found = json.dumps(list(results.values()), ensure_ascii=False)[: self.room(SYSTEM, head, schema=schema, cap=60_000)]
        data = self.llm.complete_json(SYSTEM, head + found + "\n\nWrite the ResearchDossier.", schema, max_tokens=8_000)
        dossier = ResearchDossier.model_validate(data)

        studies: list[Study] = []
        for name in dossier.ingredient_names[:4]:
            try:
                for s in pubmed.search(f"{name}[Title/Abstract] AND (randomized controlled trial[pt] OR review[pt])", max_results=2):
                    studies.append(Study(title=s["title"], url=s["url"], journal=s.get("journal"), year=s.get("year"), ingredient=name,
                                         relevance=f"Looked at {name} on its own, not at {product}."))
            except ToolError:
                pass
        dossier.studies = studies

        self.job.save(self.key, dossier)
        self.log(f"Dossier: {len(dossier.ingredients_or_features)} ingredients/features, {len(dossier.customer_quotes)} real quotes, "
                 f"{len(studies)} studies, {len(dossier.open_questions)} open questions")
        return dossier
