"""Layer 6 — Pluggable LLM client.

The rest of Layer 6 (chain.py) depends only on the `LLMClient` protocol:
a single `complete(messages) -> str` method. Swapping providers (DeepSeek →
Ollama → OpenAI) means changing `LLM_PROVIDER` in `.env`, nothing else.

DeepSeek and Ollama are both OpenAI-API-compatible, so they reuse the `openai`
SDK with a different base_url. `openai` is imported lazily inside each client
so this module stays cheap to import (and unit tests that mock the client need
no real SDK or network).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings
from observability.logger import get_layer_logger

logger = get_layer_logger("layer6_llm")


class LLMClient(Protocol):
    """Minimal contract every provider client must satisfy."""

    def complete(self, messages: list[dict]) -> str:
        """Send chat messages, return the raw assistant text (expected JSON)."""
        ...


class _OpenAICompatibleClient:
    """Shared implementation for any OpenAI-compatible endpoint (DeepSeek, Ollama, OpenAI)."""

    def __init__(
        self,
        api_key: str,
        base_url: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        use_json_mode: bool,
    ) -> None:
        from openai import OpenAI  # lazy — keep module import light

        self._client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._use_json_mode = use_json_mode

    def complete(self, messages: list[dict]) -> str:
        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


def get_llm_client(settings: Settings) -> LLMClient:
    """Build the LLM client for the configured provider.

    Reads `settings.llm_provider`:
        "deepseek" → DeepSeek API (api_key + base_url from .env)
        "ollama"   → local Ollama OpenAI-compatible endpoint (no key)
        "openai"   → OpenAI API
    """
    provider = settings.llm_provider.lower()
    logger.info("Building LLM client: provider=%s model=%s", provider, settings.chat_model)

    if provider == "deepseek":
        return _OpenAICompatibleClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.chat_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            use_json_mode=True,
        )
    if provider == "ollama":
        return _OpenAICompatibleClient(
            api_key="ollama",
            base_url=settings.ollama_base_url.rstrip("/") + "/v1",
            model=settings.chat_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            use_json_mode=False,  # Ollama JSON-mode support varies by model
        )
    if provider == "openai":
        return _OpenAICompatibleClient(
            api_key=settings.openai_api_key,
            base_url=None,
            model=settings.chat_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            use_json_mode=True,
        )
    raise ValueError(f"Unknown llm_provider: {settings.llm_provider!r}")