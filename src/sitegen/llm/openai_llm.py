"""Any OpenAI-compatible chat endpoint: OpenAI, OpenRouter, Groq, Together, DeepSeek, Ollama, vLLM, LM Studio...

Set LLM_BASE_URL to point at a non-OpenAI server, e.g.
    OpenRouter: https://openrouter.ai/api/v1
    Ollama:     http://localhost:11434/v1
"""

from __future__ import annotations

import os

import openai

from .base import LLM, LLMError


class OpenAICompatLLM(LLM):
    provider = "openai"

    def input_budget(self) -> int | None:
        """Set LLM_CONTEXT (the model's context size) for small local models, so agents split their work."""
        override = os.getenv("LLM_MAX_INPUT_TOKENS")
        if override:
            return int(override)
        ctx = os.getenv("LLM_CONTEXT")
        return int(int(ctx) * 0.55) if ctx else None

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, **_):
        if not model:
            raise LLMError("Set LLM_MODEL (or --model) for the openai provider.")
        self.model = model
        key = api_key or os.getenv("OPENAI_API_KEY") or ("ollama" if base_url and "localhost" in base_url else None)
        self.client = openai.OpenAI(api_key=key, base_url=base_url)

    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            )
        except openai.APIError as e:
            raise LLMError(f"{self.model} request failed: {e}") from e
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError(f"Reply hit max_tokens={max_tokens}; raise it.")
        return choice.message.content or ""


class GroqLLM(OpenAICompatLLM):
    """Groq's OpenAI-compatible API. Key: LLM_API_KEY or GROQ_API_KEY.

    Groq refuses any request larger than the account's tokens-per-minute limit (8,000 on the free tier),
    so input_budget() reports that limit and the agents split their work to fit. Rate-limit waits (429)
    are retried automatically using Groq's retry-after header. LLM_MAX_INPUT_TOKENS overrides the budget.
    """

    provider = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "openai/gpt-oss-120b"
    MAX_OUTPUT = 65_536  # gpt-oss on Groq; other Groq models allow less
    UNLIMITED_FROM = 60_000  # TPM at or above this: treat as no practical limit
    _tpm: dict[str, int] = {}  # model -> tokens-per-minute limit, shared across agents in this process

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None,
                 effort: str | None = None, **_):
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise LLMError("Set LLM_API_KEY (or GROQ_API_KEY) to your Groq key.")
        self.model = model or self.DEFAULT_MODEL
        self.client = openai.OpenAI(api_key=key, base_url=base_url or self.BASE_URL, max_retries=10, timeout=600)
        self.effort = effort or "high"

    # -------------------------------------------------------------- limits
    def _note_limits(self, headers) -> None:
        try:
            self._tpm[self.model] = int(headers.get("x-ratelimit-limit-tokens"))
        except (TypeError, ValueError):
            pass

    def input_budget(self) -> int | None:
        override = os.getenv("LLM_MAX_INPUT_TOKENS")
        if override:
            return int(override) or None
        if self.model not in self._tpm:
            try:  # one tiny request to read the account's limit
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model, max_completion_tokens=16, messages=[{"role": "user", "content": "ok"}])
                self._note_limits(raw.headers)
            except openai.APIError as e:
                raise LLMError(f"Groq {self.model} request failed: {e}") from e
        tpm = self._tpm.get(self.model)
        if tpm is None or tpm >= self.UNLIMITED_FROM:
            return None
        return int(tpm * 0.8)  # headroom for the token estimate

    # -------------------------------------------------------------- calls
    def _reasoning(self) -> dict:
        if "gpt-oss" not in self.model:
            return {}
        level = {"low": "low", "medium": "medium"}.get(self.effort, "high")
        if level == "high" and self.input_budget() is not None:
            level = "medium"  # reasoning tokens count against a small per-minute limit
        return {"reasoning_effort": level}

    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        out = min(max_tokens, self.MAX_OUTPUT)
        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=self.model,
                max_completion_tokens=out,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                **self._reasoning(),
            )
        except openai.APIStatusError as e:
            if e.status_code == 413:
                raise LLMError(f"Groq refused a request as too large for this account's per-minute limit "
                               f"({self._tpm.get(self.model, '?')} tokens). {e.message}") from e
            raise LLMError(f"Groq {self.model} request failed: {e}") from e
        except openai.APIError as e:
            raise LLMError(f"Groq {self.model} request failed: {e}") from e
        self._note_limits(raw.headers)
        resp = raw.parse()
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError(f"Groq reply hit the output limit ({out} tokens).")
        return choice.message.content or ""


class LocalLLM(OpenAICompatLLM):
    """A model on this computer behind llama.cpp's llama-server (OpenAI-compatible).

    Defaults to http://127.0.0.1:8081/v1 (override with LLM_BASE_URL). The context size is read from the
    server, and JSON replies are constrained to the schema by llama.cpp's grammar, which keeps small
    models on track. Agents split their work to fit the context (input_budget).
    """

    provider = "local"
    BASE_URL = "http://127.0.0.1:8081/v1"
    INPUT_SHARE = 0.55  # of the context, for the prompt; the rest is left for the reply

    def __init__(self, model: str | None = None, api_key: str | None = None, base_url: str | None = None, **_):
        self.base_url = (base_url or self.BASE_URL).rstrip("/")
        # LLM_API_KEY may belong to a cloud provider; a local server needs no key, so none is sent.
        self.client = openai.OpenAI(api_key=os.getenv("LOCAL_LLM_API_KEY") or "local", base_url=self.base_url,
                                    max_retries=2, timeout=1800)
        self._n_ctx: int | None = None
        self._schema: dict | None = None
        try:
            self.model = model or self.client.models.list().data[0].id
        except (openai.APIError, IndexError) as e:
            raise LLMError(f"No local model server at {self.base_url}. Start it with: scripts/local-llm.sh") from e

    def n_ctx(self) -> int:
        if self._n_ctx is None:
            import httpx2

            try:
                props = httpx2.get(self.base_url.removesuffix("/v1") + "/props", timeout=10).json()
                self._n_ctx = int(props["default_generation_settings"]["n_ctx"])
            except Exception:
                self._n_ctx = int(os.getenv("LLM_CONTEXT", "8192"))
        return self._n_ctx

    def input_budget(self) -> int | None:
        override = os.getenv("LLM_MAX_INPUT_TOKENS")
        return int(override) if override else int(self.n_ctx() * self.INPUT_SHARE)

    def _wait_until_up(self, seconds: int = 180) -> bool:
        import time

        import httpx2

        health = self.base_url.removesuffix("/v1") + "/health"
        deadline = time.time() + seconds
        while time.time() < deadline:
            try:
                if httpx2.get(health, timeout=3).status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(3)
        return False

    def complete_json(self, system, prompt, schema=None, **kw):
        self._schema = schema
        try:
            return super().complete_json(system, prompt, schema, **kw)
        finally:
            self._schema = None

    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        from .base import est_tokens

        room = self.n_ctx() - est_tokens(system + prompt) - 64
        if room < 512:
            raise LLMError(f"The prompt is too long for the local model's {self.n_ctx()}-token context.")
        extra = {}
        if self._schema is not None:
            extra["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": self._schema}}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        try:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, max_tokens=min(max_tokens, room), messages=messages, **extra)
            except (openai.APIConnectionError, openai.InternalServerError) as e:
                # The server may be restarting (the container restarts itself) or still loading the model
                # (503): wait until /health says it's ready, then retry once.
                if isinstance(e, openai.InternalServerError) and e.status_code != 503:
                    raise
                if not self._wait_until_up():
                    raise
                resp = self.client.chat.completions.create(
                    model=self.model, max_tokens=min(max_tokens, room), messages=messages, **extra)
        except openai.BadRequestError:
            if not extra:
                raise
            # The schema could not be turned into a grammar: fall back to plain JSON mode.
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=min(max_tokens, room), messages=messages, response_format={"type": "json_object"})
        except openai.APIConnectionError as e:
            raise LLMError(f"The local model server at {self.base_url} is not answering. "
                           "Start it with: scripts/local-llm.sh") from e
        except openai.APIError as e:
            raise LLMError(f"Local model request failed: {e}") from e
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("The local model's reply ran out of room in its context.")
        return choice.message.content or ""
