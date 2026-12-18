"""Runs the whole build team with a stand-in LLM and stand-in tools: checks the plumbing, not the writing.

    uv run pytest -q
"""

from __future__ import annotations

import json

import pytest

from sitegen import orchestrator
from sitegen.agents import Job, base
from sitegen.agents import images as images_mod
from sitegen.llm.base import LLM
from sitegen.render import build_blocks, preview_document, sanitize

AFF = "https://example.com/aff?tid=1"
SRC = "https://example.com/source"

DOSSIER = {
    "product_name": "Example Chews", "official_url": "https://example-chews.test", "vendor": "Example Co",
    "category": "oral probiotic supplement", "product_type": "physical",
    "summary": "Example Chews is a chewable probiotic sold online.", "audience": ["adults"],
    "ingredient_names": ["Lactobacillus reuteri"],
    "ingredients_or_features": [{"claim": "Contains L. reuteri", "sources": [SRC]}],
    "how_it_works": [{"claim": "The maker says it supports oral bacteria balance", "sources": [SRC]}],
    "benefits_claimed": [{"claim": "The maker says it supports fresh breath", "sources": [SRC]}],
    "pricing": [{"claim": "One bottle is listed at $69", "sources": [SRC]}],
    "guarantee": {"claim": "60-day refund policy per the official site", "sources": [SRC]},
    "customer_quotes": [], "studies": [], "risky_claims": ["cures gum disease"], "open_questions": ["Current label"],
}
SEO = {
    "primary_keyword": "example chews review", "secondary_keywords": ["example chews ingredients"],
    "search_intent": "evaluate before buying", "title_tag": "Example Chews Review: Ingredients, Price and Facts",
    "meta_description": "An independent look at Example Chews: what is in it, what the maker claims, pricing, the refund policy, and who should be careful.",
    "slug": "example-chews-review", "h1": "Example Chews review",
    "outline": [{"key": "hero", "heading": "Example Chews review", "level": 1, "purpose": "intro"},
                {"key": "what-is", "heading": "What is Example Chews?", "level": 2, "purpose": "explain"}],
    "faq_questions": ["Is Example Chews safe?"],
}
PAGE = {
    "title_tag": SEO["title_tag"], "meta_description": SEO["meta_description"], "slug": SEO["slug"], "accent_color": "#1E7D4F",
    "sections": [
        {"key": "hero", "heading": "Example Chews review", "level": 1,
         "html": "<p>An independent review. <em>We may earn a commission.</em></p><script>alert(1)</script>",
         "image_slot": "product", "cta_label": "Check the current price"},
        {"key": "what-is", "heading": "What is Example Chews?", "level": 2,
         "html": '<p>A chewable probiotic, <a href="https://example.com/source" onclick="x()">per the maker</a>.</p>',
         "image_slot": "lifestyle", "cta_label": None},
    ],
    "faqs": [{"question": "Is Example Chews safe?", "answer": "Ask your doctor first."}],
    "disclosure": "We earn a commission if you buy through our links.",
    "disclaimers": ["These statements have not been evaluated by the FDA."],
    "image_slots": [{"slot": "product", "kind": "product", "description": "Example Chews bottle", "search_query": "example chews bottle"},
                    {"slot": "lifestyle", "kind": "lifestyle", "description": "Person smiling", "search_query": "smiling adult"}],
}


class StubLLM(LLM):
    provider, model = "stub", "stub"

    def __init__(self):
        self.compliance_calls = 0

    def complete(self, system, prompt, *, max_tokens=0):
        if "careful product researcher" in system:
            return json.dumps(DOSSIER)
        if "SEO strategist" in system:
            return json.dumps(SEO)
        if "compliance editor" in system:
            self.compliance_calls += 1
            issues = [] if self.compliance_calls > 1 else [
                {"section_key": "hero", "severity": "must_fix", "problem": "Disclosure too vague", "fix": "Say commission plainly"}]
            return json.dumps({"passed": not issues, "issues": issues})
        if "long-form affiliate review" in system or "revise an affiliate review" in system:
            return json.dumps(PAGE)
        raise AssertionError(f"unexpected prompt: {system[:80]}")


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "JOBS_DIR", tmp_path)
    llm = StubLLM()
    monkeypatch.setattr(base, "get_llm", lambda: llm)
    from sitegen.tools import pubmed, serp, stock, web
    monkeypatch.setattr(web, "search", lambda q, **k: [{"title": q, "url": f"{SRC}/{len(q)}", "content": "x", "raw": "text"}])
    monkeypatch.setattr(pubmed, "search", lambda t, **k: [])
    monkeypatch.setattr(serp, "google", lambda q, **k: {"organic": [], "people_also_ask": ["Is it safe?"], "related": []})
    monkeypatch.setattr(serp, "autocomplete", lambda q, **k: [f"{q} reviews"])
    monkeypatch.setattr(serp, "images", lambda q, **k: [{"url": "https://shop.example/other-brand.jpg", "width": 3000, "height": 3000,
                                                          "title": "Other Brand Oral Probiotics", "page": "https://shop.example/p/1", "domain": "shop.example"},
                                                         {"url": "https://example-chews.test/bottle.png", "width": 800, "height": 800,
                                                          "title": "bottle", "page": "https://example-chews.test/", "domain": "example-chews.test"}])
    monkeypatch.setattr(stock, "search", lambda q, per_page=8: [{"url": "https://images.example/p.jpg", "width": 1200, "height": 800,
        "page": "https://pexels.example/p", "credit": "Photo by A on Pexels", "license": "Pexels license", "provider": "pexels"}])
    monkeypatch.setattr(images_mod, "_loads", lambda url: True)
    return Job.create("Example Chews", AFF, "default"), llm


def test_build_team_end_to_end(job):
    j, llm = job
    orchestrator.run_build(j)
    status = {k: v["status"] for k, v in j.data["agents"].items()}
    assert status == {k: "done" for k in ["research", "seo", "writer", "compliance", "images"]}, j.data["agents"]

    report = j.load_output("compliance")
    assert report["revised"] and report["passed"] and llm.compliance_calls == 2

    imgs = j.load_output("images")
    assert {i["slot"]: i["provider"] for i in imgs["images"]} == {"product": "google", "lifestyle": "pexels"}
    assert imgs["images"][0]["license"] == "Vendor's own image"
    assert imgs["images"][0]["url"] == "https://example-chews.test/bottle.png"   # not the bigger other-brand image


def test_render_is_safe_and_complete(job):
    j, _ = job
    orchestrator.run_build(j)
    from sitegen.agents.models import ImageSet, PageContent
    content, images = j.load_output("writer", PageContent), j.load_output("images", ImageSet)
    blocks = build_blocks(content, images, AFF)
    html = "".join(b.body_html for b in blocks)
    assert "<script>alert" not in html and "onclick" not in html          # writer HTML sanitized
    assert html.count(AFF) == 1                                            # one CTA in this fixture
    assert 'rel="nofollow sponsored noopener"' in html
    assert '"@type": "FAQPage"' in html                                   # FAQ schema present
    assert "We earn a commission" in blocks[-1].body_html                  # footer disclosure
    doc = preview_document(content, images, AFF)
    assert "<title>Example Chews Review" in doc


def test_sanitize_keeps_only_safe_markup():
    out = sanitize('<p style="x">Hi <a href="javascript:alert(1)">bad</a> <a href="https://ok.test">ok</a></p><iframe src=x></iframe><img src=x onerror=y>')
    assert out == '<p>Hi <a>bad</a> <a href="https://ok.test" target="_blank" rel="nofollow noopener">ok</a></p>'


class SmallLLM(StubLLM):
    """Like Groq's free tier: every request must stay under a few thousand input tokens."""

    BUDGET = 6400

    def __init__(self):
        super().__init__()
        self.biggest = 0
        self.calls: list[str] = []

    def input_budget(self):
        return self.BUDGET

    def complete(self, system, prompt, *, max_tokens=0):
        from sitegen.llm.base import est_tokens
        self.biggest = max(self.biggest, est_tokens(system + prompt))
        self.calls.append(system[:30])
        if "plan the frame" in system:
            return json.dumps({k: PAGE[k] for k in ("accent_color", "disclosure", "disclaimers", "image_slots")}
                              | {"sections": [{"key": s["key"], "image_slot": s["image_slot"], "cta_label": s["cta_label"]} for s in PAGE["sections"]]})
        if "write sections" in system:
            keys = [k for k in ("hero", "what-is") if f'"key": "{k}"' in prompt][:1]  # like gemma4: answers one of two
            return json.dumps({"sections": [{"key": k, "html": f"<p>{k} text. We may earn a commission.</p>"} for k in keys]})
        if "answer FAQ" in system:
            return json.dumps({"faqs": PAGE["faqs"]})
        return super().complete(system, prompt, max_tokens=max_tokens)


def test_small_limit_model_splits_the_work(tmp_path, monkeypatch, job):
    j, _ = job
    small = SmallLLM()
    monkeypatch.setattr(base, "get_llm", lambda: small)
    from sitegen.tools import web
    snippet = "lorem ipsum dolor " * 300            # long snippets: 12 searches x 3 results won't fit in one request
    monkeypatch.setattr(web, "search", lambda q, **k: [{"title": q, "url": f"{SRC}/{len(q)}/{i}", "content": snippet, "raw": ""}
                                                        for i in range(3)])
    orchestrator.run_build(j)
    status = {k: v["status"] for k, v in j.data["agents"].items()}
    assert status == {k: "done" for k in ["research", "seo", "writer", "compliance", "images"]}, j.data["agents"]
    assert small.biggest <= SmallLLM.BUDGET, small.biggest                      # no request over the limit
    assert sum(c.startswith("You are a careful product res") for c in small.calls) == 1  # research: one request
    page = j.load_output("writer")
    assert [s["key"] for s in page["sections"]] == ["hero", "what-is"]
    report = j.load_output("compliance")
    assert report["revised"] and report["passed"]


def test_seo_keeps_the_outline_within_its_limit(job, monkeypatch):
    """A model that fills all 12 outline slots still leaves room for the hero section."""
    j, llm = job
    full = dict(SEO, outline=[{"key": f"s{i}", "heading": f"Section {i}", "level": 2, "purpose": "x"} for i in range(12)])
    original = llm.complete
    monkeypatch.setattr(llm, "complete", lambda system, prompt, **k: json.dumps(full) if "SEO strategist" in system else original(system, prompt, **k))
    orchestrator.run_agent(j, "research")
    orchestrator.run_agent(j, "seo")
    from sitegen.agents.models import SEOPlan
    plan = j.load_output("seo", SEOPlan)                   # must validate when the writer loads it
    assert len(plan.outline) == 12 and plan.outline[0].key == "hero" and plan.outline[0].level == 1


def test_fda_approved_claims_are_removed_from_supplement_notes():
    from sitegen.agents.models import ResearchDossier
    from sitegen.agents.research import drop_fda_approval
    notes = dict(DOSSIER, summary="A chewable probiotic. It is made in a GMP-certified facility and is FDA approved.",
                 risky_claims=["FDA approved"],
                 benefits_claimed=[{"claim": "It is approved by the FDA", "sources": [SRC]}, {"claim": "Fresh breath", "sources": [SRC]}],
                 side_effects_and_cautions=[{"claim": "It is not FDA approved", "sources": [SRC]}])
    out = drop_fda_approval(ResearchDossier.model_validate(notes))
    assert out.summary == "A chewable probiotic. It is made in a GMP-certified facility."
    assert [f.claim for f in out.benefits_claimed] == ["Fresh breath"]
    assert len(out.side_effects_and_cautions) == 1 and out.risky_claims == ["FDA approved"]
