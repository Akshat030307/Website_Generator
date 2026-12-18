"""Claude via the official Anthropic SDK."""

from __future__ import annotations

import anthropic

from .base import LLM, LLMError

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicLLM(LLM):
    provider = "anthropic"

    def __init__(self, model: str | None = None, api_key: str | None = None, effort: str = "high", **_):
        self.model = model or DEFAULT_MODEL
        self.effort = effort
        # No key given: the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        try:
            # Streaming avoids HTTP timeouts on long page-design outputs.
            # Adaptive thinking is the default on current models; effort sets its depth.
            # Server-side fallbacks retry on another model if a request is declined.
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                message = stream.get_final_message()
        except TypeError as e:
            if "authentication" not in str(e).lower():
                raise
            raise LLMError("No Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY in .env.") from e
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic auth failed: run `ant auth login` or set ANTHROPIC_API_KEY.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit hit after retries; try again later.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API.") from e

        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise LLMError(f"Model declined the request ({getattr(details, 'category', None)}).")
        if message.stop_reason == "max_tokens":
            raise LLMError(f"Reply hit max_tokens={max_tokens}; raise it.")
        return "".join(b.text for b in message.content if b.type == "text")
