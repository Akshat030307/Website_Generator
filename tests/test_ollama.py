"""The Ollama adapter against a fake Ollama server: what it sends, and how it copes with refusals."""

from __future__ import annotations

import json

import pytest

from sitegen.llm import ollama_llm
from sitegen.llm.base import LLMError


class FakeResponse:
    def __init__(self, status: int, data: dict | None = None, text: str = ""):
        self.status_code, self._data = status, data or {}
        self.text = text or json.dumps(self._data)

    def json(self):
        return self._data


class FakeOllama:
    """Records /api/chat bodies. Options: reject the think field, reject schemas, missing model."""

    def __init__(self, reject_think=False, reject_schema=False, missing=False, context_length=131072):
        self.reject_think, self.reject_schema, self.missing = reject_think, reject_schema, missing
        self.context_length, self.chats = context_length, []

    def post(self, url, json=None, timeout=None):
        if url.endswith("/api/show"):
            if self.missing:
                return FakeResponse(404, {"error": f"model '{json['model']}' not found"})
            return FakeResponse(200, {"model_info": {"gemma4.context_length": self.context_length}})
        self.chats.append(dict(json))
        if self.reject_think and "think" in json:
            return FakeResponse(400, {"error": '"gemma4" does not support thinking'})
        if self.reject_schema and isinstance(json.get("format"), dict):
            return FakeResponse(500, {"error": "failed to convert json schema to grammar"})
        return FakeResponse(200, {"message": {"content": '{"ok": true}'}, "done_reason": "stop"})


@pytest.fixture
def fake(monkeypatch):
    def make(**kw):
        server = FakeOllama(**kw)
        monkeypatch.setattr(ollama_llm.httpx2, "post", server.post)
        monkeypatch.delenv("LLM_CONTEXT", raising=False)
        monkeypatch.delenv("LLM_MAX_INPUT_TOKENS", raising=False)
        return server
    return make


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def test_sends_context_no_thinking_and_schema(fake):
    server = fake()
    llm = ollama_llm.OllamaLLM(model="gemma4:e2b-it-qat", base_url="http://127.0.0.1:11434/v1")
    assert llm.complete_json("sys", "prompt", SCHEMA) == {"ok": True}
    body = server.chats[0]
    assert body["options"]["num_ctx"] == 16384          # default, below the model's 131072 maximum
    assert body["think"] is False and body["stream"] is False
    assert body["format"] == SCHEMA
    assert llm.input_budget() == int(16384 * 0.55)       # small-context mode: agents split their work


def test_context_is_capped_at_the_model_maximum(fake, monkeypatch):
    fake(context_length=8192)
    monkeypatch.setenv("LLM_CONTEXT", "32768")
    assert ollama_llm.OllamaLLM(model="small").n_ctx() == 8192


def test_retries_without_think_when_refused(fake):
    server = fake(reject_think=True)
    llm = ollama_llm.OllamaLLM(model="gemma4:e2b-it-qat")
    assert llm.complete("sys", "prompt") == '{"ok": true}'
    assert "think" in server.chats[0] and "think" not in server.chats[1]
    llm.complete("sys", "again")
    assert "think" not in server.chats[2]                # remembered for later calls


def test_falls_back_to_plain_json_when_schema_refused(fake):
    server = fake(reject_schema=True)
    llm = ollama_llm.OllamaLLM(model="gemma4:e2b-it-qat")
    assert llm.complete_json("sys", "prompt", SCHEMA) == {"ok": True}
    assert server.chats[-1]["format"] == "json"


def test_missing_model_says_how_to_pull_it(fake):
    fake(missing=True)
    with pytest.raises(LLMError, match="ollama pull qwen3.5:4b"):
        ollama_llm.OllamaLLM(model="qwen3.5:4b").complete("sys", "prompt")


def test_unloads_the_model_now_and_then_to_free_ram(fake, monkeypatch):
    server = fake()
    monkeypatch.setattr(ollama_llm.OllamaLLM, "_requests", 0)
    for _ in range(9):                                     # a new instance each time, like the agents
        ollama_llm.OllamaLLM(model="qwen3.5:4b").complete("sys", "prompt")
    assert [i for i, c in enumerate(server.chats, 1) if c["keep_alive"] == 0] == [8]


def test_retries_once_when_the_model_process_dies(fake, monkeypatch):
    server = fake()
    replies = [FakeResponse(500, {"error": "an error was encountered while running the model: unexpected EOF"})]
    monkeypatch.setattr(ollama_llm.httpx2, "post", lambda url, **k: replies.pop() if url.endswith("/api/chat") and replies else server.post(url, **k))
    assert ollama_llm.OllamaLLM(model="qwen3.5:4b").complete("sys", "prompt") == '{"ok": true}'
