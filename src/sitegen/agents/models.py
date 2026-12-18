"""What each agent hands to the next. Every field an LLM fills is validated against these models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- research
class Fact(BaseModel):
    claim: str = Field(max_length=400, description="One fact or vendor claim, phrased neutrally ('The maker says...')")
    sources: list[str] = Field(max_length=4, description="URLs this fact came from")


class Study(BaseModel):
    title: str
    url: str
    journal: str | None = None
    year: str | None = None
    ingredient: str | None = None
    relevance: str = Field(description="One sentence: what the study looked at, and that it tested the ingredient, not this product")


class CustomerQuote(BaseModel):
    quote: str = Field(max_length=500, description="Verbatim text from a public review or the vendor page")
    author: str | None = None
    source_url: str


class ResearchDossier(BaseModel):
    product_name: str
    official_url: str | None = Field(None, description="The vendor's own site, if found")
    vendor: str | None = None
    category: str = Field(description="e.g. 'oral probiotic supplement', 'online course'")
    product_type: Literal["physical", "digital", "unknown"]
    summary: str = Field(max_length=900, description="3-5 neutral sentences: what it is, form, who sells it")
    audience: list[str] = Field(max_length=6)
    ingredient_names: list[str] = Field(max_length=8, description="Plain names of the main active ingredients, e.g. 'Lactobacillus reuteri'. Empty only if it has none")
    ingredients_or_features: list[Fact] = Field(max_length=10)
    how_it_works: list[Fact] = Field(max_length=6)
    benefits_claimed: list[Fact] = Field(max_length=8)
    usage: list[Fact] = Field(default_factory=list, max_length=4)
    pricing: list[Fact] = Field(default_factory=list, max_length=6)
    guarantee: Fact | None = None
    side_effects_and_cautions: list[Fact] = Field(default_factory=list, max_length=6)
    customer_quotes: list[CustomerQuote] = Field(default_factory=list, max_length=6)
    studies: list[Study] = Field(default_factory=list, max_length=10)
    risky_claims: list[str] = Field(default_factory=list, max_length=8, description="Vendor claims that must not be repeated as fact")
    open_questions: list[str] = Field(default_factory=list, max_length=6, description="Things the research could not confirm")


# ---------------------------------------------------------------- seo
class OutlineItem(BaseModel):
    key: str = Field(description="Short id, e.g. 'what-is', 'ingredients'")
    heading: str
    level: Literal[1, 2, 3]
    purpose: str
    keywords: list[str] = Field(default_factory=list, max_length=6)


class SEOPlan(BaseModel):
    primary_keyword: str
    secondary_keywords: list[str] = Field(max_length=10)
    search_intent: str
    title_tag: str = Field(description="50-60 characters, primary keyword first")
    meta_description: str = Field(description="140-155 characters, honest, includes the primary keyword")
    slug: str = Field(description="lowercase-hyphenated URL path")
    h1: str
    outline: list[OutlineItem] = Field(max_length=12, description="Page sections in order, the first being the hero with the h1")
    faq_questions: list[str] = Field(max_length=12, description="8-12 questions searchers actually ask")
    competitor_notes: list[str] = Field(default_factory=list, max_length=6)


# ---------------------------------------------------------------- writer
class ImageSlot(BaseModel):
    slot: str = Field(description="Short id referenced by sections, e.g. 'product', 'ingredients'")
    kind: Literal["product", "lifestyle", "ingredient", "concept"]
    description: str = Field(description="What the picture shows; used as alt text")
    search_query: str


class PageSection(BaseModel):
    key: str
    heading: str
    level: Literal[1, 2, 3]
    html: str = Field(description="Body HTML: p, h3, ul, ol, li, strong, em, table/tr/th/td, a. No scripts, no inline styles.")
    image_slot: str | None = Field(None, description="Show this image slot under the heading")
    cta_label: str | None = Field(None, description="Button label after this section, e.g. 'Check the current price'")


class FAQ(BaseModel):
    question: str
    answer: str


class PageContent(BaseModel):
    title_tag: str
    meta_description: str
    slug: str
    accent_color: str = Field(description="CTA button color as #RRGGBB, chosen to suit the product")
    sections: list[PageSection] = Field(max_length=14)
    faqs: list[FAQ] = Field(max_length=12)
    disclosure: str = Field(description="Affiliate disclosure sentence(s) shown near the top and in the footer")
    disclaimers: list[str] = Field(max_length=4, description="Footer disclaimers: FDA/medical or earnings, by category")
    image_slots: list[ImageSlot] = Field(max_length=6)


# ---------------------------------------------------------------- compliance
class Issue(BaseModel):
    section_key: str
    severity: Literal["must_fix", "suggestion"]
    problem: str
    fix: str


class ComplianceReport(BaseModel):
    passed: bool
    issues: list[Issue]
    revised: bool = False


# ---------------------------------------------------------------- images
class ChosenImage(BaseModel):
    slot: str
    url: str
    alt: str
    width: int | None = None
    height: int | None = None
    source_page: str | None = None
    credit: str | None = None
    license: str
    provider: str


class ImageSet(BaseModel):
    images: list[ChosenImage]
    missing: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- deploy
class DeployResult(BaseModel):
    account: str
    funnel_id: int
    step_id: int
    page_id: int
    page_url: str
    dashboard_url: str
    elements_added: int
    seo_checklist: dict[str, str]
    still_to_do: list[str]
    verification: dict[str, object] = Field(default_factory=dict)
