"""Pick an LLM by provider name. To add one: write an LLM subclass and add it to PROVIDERS."""

from __future__ import annotations

from ..config import settings
from .base import LLM, LLMError

PROVIDERS = {
    "anthropic": "sitegen.llm.anthropic_llm:AnthropicLLM",
    "openai": "sitegen.llm.openai_llm:OpenAICompatLLM",
    "groq": "sitegen.llm.openai_llm:GroqLLM",
    "local": "sitegen.llm.openai_llm:LocalLLM",
    "ollama": "sitegen.llm.ollama_llm:OllamaLLM",
}


def get_llm(provider: str | None = None, model: str | None = None) -> LLM:
    import importlib

    name = (provider or settings.llm_provider).lower()
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
    module, cls = PROVIDERS[name].split(":")
    klass = getattr(importlib.import_module(module), cls)
    return klass(
        model=model or settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        effort=settings.llm_effort,
    )


__all__ = ["LLM", "LLMError", "get_llm", "PROVIDERS"]
