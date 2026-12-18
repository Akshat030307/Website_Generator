"""The agent team, in the order they run. Deploy only runs when you approve the page."""

from .base import Agent, Job
from .compliance import ComplianceAgent
from .deploy import DeployAgent
from .images import ImagesAgent
from .research import ResearchAgent
from .seo import SEOAgent
from .writer import WriterAgent

BUILD_PIPELINE: list[type[Agent]] = [ResearchAgent, SEOAgent, WriterAgent, ComplianceAgent, ImagesAgent]
ALL_AGENTS: list[type[Agent]] = BUILD_PIPELINE + [DeployAgent]
BY_KEY = {a.key: a for a in ALL_AGENTS}

__all__ = ["Agent", "Job", "BUILD_PIPELINE", "ALL_AGENTS", "BY_KEY"]
