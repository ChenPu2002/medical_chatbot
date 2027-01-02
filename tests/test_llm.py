"""Tests for the lazy OpenAI-compatible LLM client."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from chatdoctor.llm import LLMClient, LLMError


class _FakeCompletions:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def test_llm_client_raises_friendly_error_without_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = LLMClient(api_key="")
    assert client.is_configured() is False
    with pytest.raises(LLMError, match="OPENAI_API_KEY is not set"):
        client.complete([{"role": "user", "content": "hello"}])


def test_llm_client_forwards_messages_and_model():
    fake_completions = _FakeCompletions("Please monitor your fever and hydrate.")
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    client = LLMClient(model="gpt-4o-mini", max_tokens=500, client=fake_sdk)
    assert client.is_configured() is True

    result = client.complete([{"role": "user", "content": "I have a fever"}])
    assert result == "Please monitor your fever and hydrate."
    assert len(fake_completions.calls) == 1
    assert fake_completions.calls[0]["model"] == "gpt-4o-mini"
    assert fake_completions.calls[0]["max_tokens"] == 500
