"""Settings, read from the environment and the project's .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value.strip().strip('"').strip("'") if value else default


@dataclass(frozen=True)
class Settings:
    # systeme.io MCP (the default account; more accounts live in data/accounts.json)
    systeme_mcp_url: str = field(default_factory=lambda: _env("SYSTEME_IO_MCP_URL", "https://mcp.systeme.io/mcp"))
    systeme_mcp_key: str | None = field(default_factory=lambda: _env("SYSTEME_IO_MCP"))

    # LLM: provider is "anthropic" or "openai" (any OpenAI-compatible endpoint)
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "local"))
    llm_model: str | None = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_base_url: str | None = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_api_key: str | None = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_effort: str = field(default_factory=lambda: _env("LLM_EFFORT", "high"))

    # Agent tools
    tavily_key: str | None = field(default_factory=lambda: _env("TAVILY_API_KEY"))
    serper_key: str | None = field(default_factory=lambda: _env("SERPER_API_KEY"))
    pexels_key: str | None = field(default_factory=lambda: _env("PEXELS_API_KEY"))
    unsplash_key: str | None = field(default_factory=lambda: _env("UNSPLASH_ACCESS_KEY"))

    # Folders
    output_dir: Path = field(default_factory=lambda: Path(_env("SITEGEN_OUTPUT_DIR", str(PROJECT_ROOT / "output"))))
    data_dir: Path = field(default_factory=lambda: Path(_env("SITEGEN_DATA_DIR", str(PROJECT_ROOT / "data"))))

    def require_systeme_key(self) -> str:
        if not self.systeme_mcp_key:
            raise RuntimeError("SYSTEME_IO_MCP is not set. Add your systeme.io MCP key to .env or on the Accounts page.")
        return self.systeme_mcp_key

    def tool_keys(self) -> dict[str, bool]:
        return {
            "Tavily (research)": bool(self.tavily_key),
            "Serper (Google results + images)": bool(self.serper_key),
            "Unsplash (stock photos)": bool(self.unsplash_key),
        }


settings = Settings()
