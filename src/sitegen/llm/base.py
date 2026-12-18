"""Provider-neutral LLM interface. Add a provider by subclassing LLM and registering it in __init__.py."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

import jsonschema


class LLMError(RuntimeError):
    pass


def est_tokens(text: str) -> int:
    """Rough token count. Errs high (JSON and HTML tokenize at about 3 characters per token)."""
    return len(text) // 3 + 1


class LLM(ABC):
    provider: str
    model: str

    def input_budget(self) -> int | None:
        """The most input tokens one request may carry, or None when it is effectively unlimited.

        Agents use this to split work (section-by-section writing, batched reading) on small-limit models.
        """
        return None

    @abstractmethod
    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        """Return the model's text reply to one user prompt."""

    def complete_json(
        self,
        system: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
        *,
        retries: int = 2,
        max_tokens: int = 32_000,
    ) -> Any:
        """Ask for JSON, parse it, and validate it against `schema`.

        Works with any provider: on a parse or validation error the error is sent back
        and the model gets another try. Providers with native structured output can override.
        """
        instructions = (
            "\n\nReply with one JSON value only: no prose, no markdown fences."
            + (f"\nIt must validate against this JSON Schema:\n{json.dumps(schema)}" if schema else "")
        )
        attempt_prompt = prompt + instructions
        budget = self.input_budget()
        # On small-limit models the rejected reply can only be quoted as far as the budget allows.
        quote_chars = 20_000 if budget is None else max(0, min(20_000, (budget - est_tokens(system + attempt_prompt) - 300) * 3))
        last_error = ""
        for _ in range(retries + 1):
            text = self.complete(system, attempt_prompt, max_tokens=max_tokens)
            try:
                value = extract_json(text)
                if schema:
                    jsonschema.validate(value, schema)
                return value
            except (ValueError, jsonschema.ValidationError) as e:
                last_error = _short_error(e)
                attempt_prompt = (
                    prompt + instructions
                    + f"\n\nYour previous reply was rejected: {last_error}\nPrevious reply:\n{text[:quote_chars]}\n"
                    "Send the corrected JSON."
                )
        raise LLMError(f"{self.provider}/{self.model} did not return valid JSON: {last_error}")


def extract_json(text: str) -> Any:
    """Parse JSON from a reply, tolerating ``` fences, prose, or a model's <think>...</think> block around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        if start < 0:
            raise ValueError("no JSON found in reply")
        end = max(text.rfind("}"), text.rfind("]"))
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}") from e


def _short_error(e: Exception) -> str:
    if isinstance(e, jsonschema.ValidationError):
        path = "/".join(str(p) for p in e.absolute_path) or "(root)"
        return f"schema error at {path}: {e.message[:500]}"
    return str(e)[:500]
