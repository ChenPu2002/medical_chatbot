"""Multi-provider OpenAI-compatible LLM client (DeepSeek, OpenAI, Custom).

Supports zero-friction DeepSeek usage via ``DEEPSEEK_API_KEY`` as well as
standard OpenAI and arbitrary OpenAI-compatible gateways via ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv

from chatdoctor.paths import project_root

load_dotenv(project_root() / ".env")


@dataclass(frozen=True)
class ProviderPreset:
    """Configuration defaults for a supported LLM provider."""

    id: str
    label: str
    default_base_url: str
    default_model: str
    suggested_models: tuple[str, ...]
    key_env: str
    model_env: str
    base_url_env: str


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        id="deepseek",
        label="DeepSeek",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        suggested_models=("deepseek-chat", "deepseek-reasoner"),
        key_env="DEEPSEEK_API_KEY",
        model_env="DEEPSEEK_MODEL",
        base_url_env="DEEPSEEK_BASE_URL",
    ),
    "openai": ProviderPreset(
        id="openai",
        label="OpenAI",
        default_base_url="",
        default_model="gpt-4o-mini",
        suggested_models=("gpt-4o-mini", "gpt-4o"),
        key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        base_url_env="OPENAI_BASE_URL",
    ),
    "custom": ProviderPreset(
        id="custom",
        label="Custom",
        default_base_url="",
        default_model="gpt-4o-mini",
        suggested_models=("deepseek-chat", "gpt-4o-mini"),
        key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        base_url_env="OPENAI_BASE_URL",
    ),
}

DEFAULT_MODEL = "gpt-4o-mini"


class LLMError(RuntimeError):
    """User-facing error raised when an LLM API call cannot complete."""


def resolve_provider_id(explicit: str | None = None) -> str:
    """Resolve the active provider ID from explicit choice or environment.

    Auto-detection prioritizes DeepSeek whenever ``DEEPSEEK_API_KEY`` is set
    (or ``OPENAI_BASE_URL`` points to ``deepseek``), otherwise defaults to OpenAI.
    """
    candidate = (explicit or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if candidate in PROVIDER_PRESETS:
        return candidate
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        return "deepseek"
    if "deepseek" in os.getenv("OPENAI_BASE_URL", "").lower():
        return "deepseek"
    return "openai"


def save_env_settings(updates: dict[str, str], env_path: Path | None = None) -> Path:
    """Persist non-empty key/value settings into the local git-ignored ``.env`` file."""
    target = env_path or (project_root() / ".env")
    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    remaining = {k: v for k, v in updates.items() if v is not None}
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in remaining:
            val = remaining.pop(key)
            if val != "":
                new_lines.append(f"{key}={val}")
        else:
            new_lines.append(line)

    for key, val in remaining.items():
        if val != "":
            new_lines.append(f"{key}={val}")

    target.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    for key, val in updates.items():
        if val:
            os.environ[key] = val
    return target


class LLMClient:
    """Lazy-initialized multi-provider client supporting DeepSeek, OpenAI, and custom endpoints."""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int = 800,
        temperature: float = 0.5,
        client: Any = None,
    ) -> None:
        self._provider = provider
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client

    @property
    def provider_id(self) -> str:
        """Return resolved provider key (``deepseek``, ``openai``, or ``custom``)."""
        return resolve_provider_id(self._provider)

    @property
    def preset(self) -> ProviderPreset:
        """Return the ``ProviderPreset`` for the active provider."""
        return PROVIDER_PRESETS[self.provider_id]

    @property
    def provider_label(self) -> str:
        """Return human-readable provider label (e.g. ``DeepSeek`` or ``OpenAI``)."""
        return self.preset.label

    @property
    def model(self) -> str:
        """Resolve the active model name."""
        if self._model:
            return self._model
        preset = self.preset
        env_model = os.getenv(preset.model_env, "").strip()
        if env_model:
            return env_model
        if preset.id != "openai":
            fallback = os.getenv("OPENAI_MODEL", "").strip()
            if fallback and preset.id == "custom":
                return fallback
        return preset.default_model

    @property
    def base_url(self) -> str:
        """Resolve the active base URL (empty string means SDK default)."""
        if self._base_url is not None:
            return self._base_url.strip()
        preset = self.preset
        env_url = os.getenv(preset.base_url_env, "").strip()
        if env_url:
            return env_url
        return preset.default_base_url

    @property
    def api_key(self) -> str:
        """Resolve the active API key from override or provider environment variables."""
        if self._api_key is not None:
            return self._api_key.strip()
        preset = self.preset
        primary = os.getenv(preset.key_env, "").strip()
        if primary:
            return primary
        # Allow OPENAI_API_KEY fallback when pointing OPENAI_BASE_URL at DeepSeek.
        if preset.id == "deepseek":
            return os.getenv("OPENAI_API_KEY", "").strip()
        return ""

    def configure(
        self,
        *,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
    ) -> None:
        """Hot-reload client configuration (e.g. from the GUI Settings dialog)."""
        self._provider = provider
        self._api_key = api_key.strip()
        self._base_url = base_url.strip()
        self._model = model.strip() or PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["openai"]).default_model
        self._client = None

    def is_configured(self) -> bool:
        """Return True if an injected client or non-empty API key is available."""
        if self._client is not None:
            return True
        return bool(self.api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        key = self.api_key
        if not key:
            preset = self.preset
            raise LLMError(
                f"{preset.key_env} is not set for {preset.label}. "
                "Open Settings in the top bar (or add it to your .env file), "
                "or switch to Local Check mode which runs fully offline."
            )

        kwargs: dict[str, Any] = {"api_key": key}
        url = self.base_url
        if url:
            kwargs["base_url"] = url

        self._client = openai.OpenAI(**kwargs)
        return self._client

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Send chat ``messages`` and return the assistant's reply text."""
        client = self._get_client()
        try:
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except openai.AuthenticationError as exc:
            raise LLMError(
                f"{self.provider_label} authentication failed. "
                f"Please verify your API key in Settings or .env."
            ) from exc
        except openai.RateLimitError as exc:
            raise LLMError(
                f"{self.provider_label} rate limit or balance quota exceeded. "
                "Please check your account billing or retry shortly."
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMError(
                f"Could not reach {self.provider_label} endpoint ({self.base_url or 'default'}). "
                "Check your network connection or update the Base URL in Settings."
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"API request failed ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMError(f"Unexpected API error: {exc}") from exc

        choices = getattr(completion, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise LLMError("The model returned an empty response. Please try again.")

        return str(choices[0].message.content).strip()
