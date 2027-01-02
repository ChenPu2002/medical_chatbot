"""Tests for multi-provider LLMClient (DeepSeek, OpenAI, Custom) and .env persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chatdoctor.llm import LLMClient, LLMError, resolve_provider_id, save_env_settings


class _FakeCompletions:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def test_resolve_provider_auto_detects_deepseek(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert resolve_provider_id() == "openai"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-placeholder")
    assert resolve_provider_id() == "deepseek"
    assert resolve_provider_id("openai") == "openai"


def test_deepseek_defaults_and_lazy_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

    client = LLMClient(provider="deepseek")
    assert client.provider_id == "deepseek"
    assert client.provider_label == "DeepSeek"
    assert client.model == "deepseek-chat"
    assert client.base_url == "https://api.deepseek.com"
    assert client.is_configured() is False

    with pytest.raises(LLMError, match="DEEPSEEK_API_KEY is not set"):
        client.complete([{"role": "user", "content": "hello"}])


def test_llm_client_configure_hot_reloads_provider():
    fake_completions = _FakeCompletions("Please monitor your fever and hydrate.")
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    client = LLMClient(provider="deepseek", model="deepseek-chat", client=fake_sdk)
    assert client.provider_label == "DeepSeek"
    result = client.complete([{"role": "user", "content": "I have a fever"}])
    assert result == "Please monitor your fever and hydrate."
    assert fake_completions.calls[0]["model"] == "deepseek-chat"

    client.configure(
        provider="openai",
        api_key="sk-placeholder",
        base_url="https://example.invalid/v1",
        model="gpt-4o-mini",
    )
    assert client.provider_id == "openai"
    assert client.model == "gpt-4o-mini"
    assert client.base_url == "https://example.invalid/v1"


def test_save_env_settings_updates_existing_and_appends_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nLLM_PROVIDER=openai\nOTHER=1\n", encoding="utf-8")

    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    save_env_settings(
        {"LLM_PROVIDER": "deepseek", "DEEPSEEK_MODEL": "deepseek-chat"},
        env_path=env_file,
    )
    content = env_file.read_text(encoding="utf-8")
    assert "# comment" in content
    assert "LLM_PROVIDER=deepseek" in content
    assert "DEEPSEEK_MODEL=deepseek-chat" in content
    assert "OTHER=1" in content
