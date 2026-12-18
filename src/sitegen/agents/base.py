"""Agent base class and the Job that agents read from and write to.

A Job is one product page. It lives in output/jobs/<id>/: job.json (inputs, per-agent status, log)
plus one JSON file per agent output. Agents can be re-run one at a time.
"""

from __future__ import annotations

import json
import re
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from ..config import settings
from ..llm import LLM, get_llm
from ..llm.base import est_tokens

JOBS_DIR = settings.output_dir / "jobs"


class Job:
    _lock = threading.Lock()

    def __init__(self, job_dir: Path):
        self.dir = job_dir

    # ------------------------------------------------------------ create / load
    @classmethod
    def create(cls, product: str, affiliate_link: str, account_id: str, locale: str = "en", notes: str = "") -> "Job":
        slug = re.sub(r"[^a-z0-9]+", "-", product.lower()).strip("-")[:50] or "product"
        d = JOBS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
        d.mkdir(parents=True, exist_ok=True)
        job = cls(d)
        job._write({
            "id": d.name, "product": product.strip(), "affiliate_link": affiliate_link.strip(),
            "account_id": account_id, "locale": locale, "notes": notes.strip(),
            "created": datetime.now().isoformat(timespec="seconds"), "agents": {}, "log": [],
        })
        return job

    @classmethod
    def load(cls, job_id: str) -> "Job":
        if not re.match(r"^[A-Za-z0-9._-]{1,120}$", job_id) or not (JOBS_DIR / job_id / "job.json").exists():
            raise ValueError(f"No job '{job_id}'")
        return cls(JOBS_DIR / job_id)

    # ------------------------------------------------------------ state
    def _write(self, data: dict) -> None:
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        tmp.replace(self.dir / "job.json")

    @property
    def data(self) -> dict:
        return json.loads((self.dir / "job.json").read_text())

    def update(self, fn) -> None:
        with self._lock:
            d = self.data
            fn(d)
            self._write(d)

    def set_agent(self, key: str, **fields: Any) -> None:
        self.update(lambda d: d["agents"].setdefault(key, {}).update(fields))

    def log(self, agent: str, msg: str) -> None:
        self.update(lambda d: d["log"].append({"t": time.strftime("%H:%M:%S"), "agent": agent, "msg": str(msg)}))

    # ------------------------------------------------------------ outputs
    def save(self, name: str, obj: Any) -> None:
        text = obj.model_dump_json(indent=2) if isinstance(obj, BaseModel) else json.dumps(obj, indent=2, ensure_ascii=False)
        (self.dir / f"{name}.json").write_text(text)

    def has(self, name: str) -> bool:
        return (self.dir / f"{name}.json").exists()

    def load_output(self, name: str, model: type[BaseModel] | None = None) -> Any:
        p = self.dir / f"{name}.json"
        if not p.exists():
            raise ValueError(f"'{name}' isn't ready yet; run that agent first.")
        return model.model_validate_json(p.read_text()) if model else json.loads(p.read_text())


class Agent(ABC):
    key: ClassVar[str]
    title: ClassVar[str]
    role: ClassVar[str]
    tools: ClassVar[list[str]] = []
    needs: ClassVar[list[str]] = []      # outputs of earlier agents this one reads
    uses_llm: ClassVar[bool] = True

    def __init__(self, job: Job, llm: LLM | None = None):
        self.job = job
        self._llm = llm

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    @property
    def inputs(self) -> dict:
        return self.job.data

    def log(self, msg: str) -> None:
        self.job.log(self.key, msg)

    @property
    def compact(self) -> bool:
        """True when the model's per-request limit is small and work has to be split."""
        return self.llm.input_budget() is not None

    def room(self, *fixed: str, schema: dict | None = None, cap: int = 180_000) -> int:
        """Characters left for variable material in one request, after the fixed text and the JSON schema."""
        budget = self.llm.input_budget()
        if budget is None:
            return cap
        used = sum(est_tokens(f) for f in fixed) + (est_tokens(json.dumps(schema)) if schema else 0) + 250
        return max(1_500, min(cap, (budget - used) * 3))

    @abstractmethod
    def run(self) -> BaseModel:
        """Do the work, save the output with self.job.save(self.key, ...), and return it."""

    @classmethod
    def describe(cls) -> dict:
        return {"key": cls.key, "title": cls.title, "role": cls.role, "tools": cls.tools, "needs": cls.needs}


RULES = """House rules for every page (non-negotiable):
- This is an independent review written by an affiliate. Never call the page the official website, never
  write as the vendor, and never invent support emails, phone numbers or refund processes.
- Use only facts from the research dossier. Phrase vendor claims as claims ("the maker says", "according to
  the official site"). Never present anything in risky_claims as fact. No disease, cure or guaranteed-result claims.
- Testimonials: only verbatim customer_quotes from the dossier, credited and linked to their source. Never
  invent names, ratings, review counts or results. If there are none, leave reviews out.
- Prices and guarantees only as the dossier states them. No invented discounts, countdowns or scarcity.
- Write as the reviewer to the reader ("we found", "we could not confirm"). Never mention "the dossier", "the
  research" or "the sources" as such, and never put words in the maker's mouth that the research doesn't show.
- The FDA does not approve dietary supplements. Never write that a supplement is "FDA approved" or that its maker
  says so; leave it out. If a question asks about it, answer: "No. The FDA does not approve dietary supplements."
- Every page carries an affiliate disclosure near the top and in the footer, plus the disclaimers its category
  needs (FDA/medical for supplements, earnings for money products).
"""
