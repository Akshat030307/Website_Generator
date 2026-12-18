"""Compliance agent: fact-checks the page against the dossier and the house rules, and has the writer fix it."""

from __future__ import annotations

import json

from .base import RULES, Agent
from .models import ComplianceReport, Issue, PageContent, ResearchDossier
from .writer import WriterAgent, dossier_for

SYSTEM = f"""You are the compliance editor for affiliate review pages. Check the page against the research
dossier and the rules below. Flag as must_fix: any fact not supported by the dossier, any vendor claim stated as
fact, any item from risky_claims, disease or cure language, invented testimonials/names/ratings/numbers, invented
prices, discounts or urgency, any claim to be the official site, a missing affiliate disclosure, or missing
category disclaimers. Flag weaker wording or SEO issues as suggestion. passed is true only with no must_fix.
Telling readers to ask a doctor or pharmacist is a safe disclaimer, not medical advice: don't flag it.
{RULES}
FTC: the disclosure must be clear and near the top, not only in the footer."""


def _reply_schema() -> dict:
    """The report schema for one model reply: at most 10 issues per reply, so a small model can't loop."""
    schema = ComplianceReport.model_json_schema()
    schema["properties"]["issues"]["maxItems"] = 10
    return schema


class ComplianceAgent(Agent):
    key = "compliance"
    title = "Compliance check"
    role = "Fact-checks every claim against the research, checks disclosures and disclaimers, and sends fixes back to the writer."
    tools = []
    needs = ["research", "writer"]

    def run(self) -> ComplianceReport:
        dossier = self.job.load_output("research", ResearchDossier)
        content = self.job.load_output("writer", PageContent)
        report = self._review(content, dossier)
        must = [i for i in report.issues if i.severity == "must_fix"]
        self.log(f"Found {len(must)} must-fix issues and {len(report.issues) - len(must)} suggestions")

        if must:
            self.log("Sending the fixes back to the writer")
            writer = WriterAgent(self.job, self.llm)
            if self.compact:
                content = writer.revise_sections(content, must, dossier)
                self.job.save("writer", content)
                # Only sections and the FAQ are rewritten; page-wide issues stay listed for you to review.
                fixed = {i.section_key for i in must} & ({s.key for s in content.sections} | {"faq"})
                # Re-check only the rewritten sections; keep the other findings.
                second = self._review(content, dossier, only=fixed)
                second.issues = [i for i in report.issues if i.section_key not in fixed] + second.issues
                second.passed = not any(i.severity == "must_fix" for i in second.issues)
            else:
                content = writer.revise(content, report, dossier)
                self.job.save("writer", content)
                second = self._review(content, dossier)
            second.revised = True
            report = second
            left = [i for i in report.issues if i.severity == "must_fix"]
            self.log("Revised page passes" if not left else f"{len(left)} must-fix issues remain; review them before deploying")
        self.job.save(self.key, report)
        return report

    def _review(self, content: PageContent, dossier: ResearchDossier, only: set[str] | None = None) -> ComplianceReport:
        if self.compact:
            return self._review_in_parts(content, dossier, only)
        data = self.llm.complete_json(
            SYSTEM,
            f"Research dossier:\n{dossier.model_dump_json()}\n\nPage:\n{content.model_dump_json(indent=1)}",
            _reply_schema(),
        )
        report = ComplianceReport.model_validate(data)
        report.passed = not any(i.severity == "must_fix" for i in report.issues)
        return report

    def _review_in_parts(self, content: PageContent, dossier: ResearchDossier, only: set[str] | None) -> ComplianceReport:
        """Small-limit models: check two sections per request, against the research those sections need."""
        schema = _reply_schema()
        sections = [s for s in content.sections if only is None or s.key in only]
        issues: list[Issue] = []
        for n, i in enumerate(range(0, len(sections), 2)):
            group = sections[i:i + 2]
            page_bits = ""
            if n == 0 and only is None:
                page_bits = (f"Page-wide items (section_key 'page'):\nTitle: {content.title_tag}\nMeta: {content.meta_description}\n"
                             f"Disclosure: {content.disclosure}\nDisclaimers: {json.dumps(content.disclaimers)}\n\n")
            body = json.dumps([s.model_dump(include={"key", "heading", "html", "cta_label"}) for s in group], ensure_ascii=False)
            head = (f"{page_bits}Note: the affiliate disclosure is shown in the hero and the footer, and the disclaimers in the "
                    f"footer, for the whole page. Don't flag them as missing from these sections. Check only what these "
                    f"sections say.\n\nSections to check:\n{body}\n\n")
            research = dossier_for(dossier, " ".join(f"{s.key} {s.heading}" for s in group), self.room(SYSTEM, head, schema=schema))
            data = self.llm.complete_json(SYSTEM, head + f"Research dossier (relevant parts):\n{research}", schema)
            issues += ComplianceReport.model_validate(data).issues
        if (only is None or "faq" in only) and content.faqs:
            for start in range(0, len(content.faqs), 8):
                body = json.dumps([f.model_dump() for f in content.faqs[start:start + 8]], ensure_ascii=False)
                head = ("Note: the affiliate disclosure and disclaimers are shown elsewhere on the page; don't flag them here. "
                        f"Check only what these answers say.\n\nFAQ answers to check (section_key 'faq'):\n{body}\n\n")
                research = dossier_for(dossier, body, self.room(SYSTEM, head, schema=schema))
                data = self.llm.complete_json(SYSTEM, head + f"Research dossier (relevant parts):\n{research}", schema)
                issues += ComplianceReport.model_validate(data).issues
        return ComplianceReport(passed=not any(i.severity == "must_fix" for i in issues), issues=issues)
