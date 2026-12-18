"""Any model served by Ollama (gemma4:e2b-it-qat, qwen3.5:4b, llama3.2, ...), through Ollama's native API.

The native API is used instead of Ollama's OpenAI-compatible one because only the native API lets us
- set the context window (num_ctx). Otherwise Ollama uses a small default and silently cuts long prompts,
- turn thinking off for models that think by default (think: false),
- constrain the reply to the agent's JSON schema (format).

Settings: LLM_MODEL (required, e.g. gemma4:e2b-it-qat), LLM_BASE_URL (default http://127.0.0.1:11434),
LLM_CONTEXT (context window in tokens, default 16384, capped at the model's maximum).
"""

from __future__ import annotations

import os
import time

import httpx2

from .base import LLM, LLMError, est_tokens


class OllamaLLM(LLM):
    provider = "ollama"
    BASE_URL = "http://127.0.0.1:11434"
    DEFAULT_CONTEXT = 16_384
    INPUT_SHARE = 0.55  # of the context, for the prompt; the rest is left for the reply
    # Ollama keeps old prompts in RAM (qwen3.5:4b: about 240 MB each, up to 8 GB). Unloading the model now and
    # then frees that; loading it again takes a few seconds.
    UNLOAD_EVERY = 8
    _requests = 0  # shared by all instances: each agent has its own

    def __init__(self, model: str | None = None, base_url: str | None = None, **_):
        if not model:
            raise LLMError("Set LLM_MODEL to an Ollama model, e.g. LLM_MODEL=gemma4:e2b-it-qat")
        self.model = model
        self.base_url = (base_url or self.BASE_URL).rstrip("/").removesuffix("/v1")
        self._n_ctx: int | None = None
        self._schema: dict | None = None
        self._think_flag = True  # send think: false; dropped if this Ollama rejects the field

    # -------------------------------------------------------------- server and model
    def _post(self, path: str, body: dict, timeout: float) -> httpx2.Response:
        try:
            return httpx2.post(self.base_url + path, json=body, timeout=timeout)
        except httpx2.HTTPError as e:
            if not self._wait_until_up():
                raise LLMError(f"Ollama is not answering at {self.base_url}. Start the Ollama app (or run 'ollama serve').") from e
            return httpx2.post(self.base_url + path, json=body, timeout=timeout)

    def _wait_until_up(self, seconds: int = 60) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline:
            try:
                if httpx2.get(self.base_url + "/api/version", timeout=3).status_code == 200:
                    return True
            except httpx2.HTTPError:
                pass
            time.sleep(2)
        return False

    def n_ctx(self) -> int:
        if self._n_ctx is None:
            wanted = int(os.getenv("LLM_CONTEXT") or self.DEFAULT_CONTEXT)
            r = self._post("/api/show", {"model": self.model}, timeout=30)
            if r.status_code == 404:
                raise LLMError(f"Ollama doesn't have the model '{self.model}'. Download it with: ollama pull {self.model}")
            info = r.json().get("model_info", {}) if r.status_code == 200 else {}
            limit = next((int(v) for k, v in info.items() if k.endswith(".context_length")), wanted)
            self._n_ctx = min(wanted, limit)
        return self._n_ctx

    def input_budget(self) -> int | None:
        override = os.getenv("LLM_MAX_INPUT_TOKENS")
        return int(override) if override else int(self.n_ctx() * self.INPUT_SHARE)

    # -------------------------------------------------------------- calls
    def complete_json(self, system, prompt, schema=None, **kw):
        self._schema = schema
        try:
            return super().complete_json(system, prompt, schema, **kw)
        finally:
            self._schema = None

    def complete(self, system: str, prompt: str, *, max_tokens: int = 32_000) -> str:
        n_ctx = self.n_ctx()
        room = n_ctx - est_tokens(system + prompt) - 64
        if room < 512:
            raise LLMError(f"The prompt is too long for {self.model}'s {n_ctx}-token context. Raise LLM_CONTEXT.")
        OllamaLLM._requests += 1
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_ctx": n_ctx, "num_predict": min(max_tokens, room)},
            "keep_alive": 0 if OllamaLLM._requests % self.UNLOAD_EVERY == 0 else "15m",
        }
        if self._think_flag:
            body["think"] = False
        if self._schema is not None:
            body["format"] = self._schema
        r = self._post("/api/chat", body, timeout=1800)

        if r.status_code == 400 and "think" in r.text.lower() and self._think_flag:
            # An Ollama too old for the think field, or a model that refuses it: try without.
            self._think_flag = False
            body.pop("think", None)
            r = self._post("/api/chat", body, timeout=1800)
        if r.status_code in (400, 500) and "format" in body and "schema" in r.text.lower():
            # This Ollama couldn't turn the schema into a grammar: fall back to plain JSON mode.
            body["format"] = "json"
            r = self._post("/api/chat", body, timeout=1800)
        if r.status_code == 500 and ("EOF" in r.text or "terminated" in r.text):
            # The model's process died (usually out of memory). Ollama starts a fresh one for the next request.
            r = self._post("/api/chat", body, timeout=1800)
        if r.status_code == 404:
            raise LLMError(f"Ollama doesn't have the model '{self.model}'. Download it with: ollama pull {self.model}")
        if r.status_code != 200:
            raise LLMError(f"Ollama request failed ({r.status_code}): {r.text[:300]}")

        data = r.json()
        if data.get("done_reason") == "length":
            raise LLMError(f"{self.model}'s reply ran out of room in its {n_ctx}-token context.")
        return (data.get("message") or {}).get("content") or ""
