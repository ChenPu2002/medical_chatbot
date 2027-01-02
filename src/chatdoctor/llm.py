"""OpenAI-compatible chat completion client with lazy initialization."""

from __future__ import annotations

import os
from typing import Any

import openai
from dotenv import load_dotenv

load_dotenv(".env")

DEFAULT_MODEL = "gpt-4o-mini"


class LLMError(RuntimeError):
    """User-facing error raised when an LLM API call cannot complete."""


class LLMClient:
    """Thin, lazy-initialized wrapper around ``openai.OpenAI``.

    Supports ``OPENAI_API_KEY``, ``OPENAI_MODEL``, and optional
    ``OPENAI_BASE_URL`` for OpenAI-compatible gateways or local models.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int = 800,
        temperature: float = 0.5,
        client: Any = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client

    @property
    def model(self) -> str:
        """Resolve the active model name."""
        return self._model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL

    def is_configured(self) -> bool:
        """Return True if an API key (or injected client / custom base URL) is present."""
        if self._client is not None:
            return True
        key = self._api_key if self._api_key is not None else os.getenv("OPENAI_API_KEY", "")
        return bool(key.strip())

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._api_key if self._api_key is not None else os.getenv("OPENAI_API_KEY", "").strip()
        base_url = self._base_url if self._base_url is not None else os.getenv("OPENAI_BASE_URL", "").strip()

        if not api_key:
            raise LLMError(
                "OPENAI_API_KEY is not set. Add it to your .env file (or switch to "
                "Local Check mode, which runs completely offline)."
            )

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url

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
                "API authentication failed. Please verify OPENAI_API_KEY in your .env file."
            ) from exc
        except openai.RateLimitError as exc:
            raise LLMError(
                "API rate limit or quota exceeded. Please check your account billing or retry shortly."
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMError(
                "Could not reach the API endpoint. Check your network connection or set "
                "OPENAI_BASE_URL to an accessible OpenAI-compatible provider."
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"API request failed ({exc.status_code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMError(f"Unexpected API error: {exc}") from exc

        choices = getattr(completion, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise LLMError("The model returned an empty response. Please try again.")

        return str(choices[0].message.content).strip()
