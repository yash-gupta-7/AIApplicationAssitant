"""Tests for the pluggable OpenAI/Anthropic LLM client factory.

No live network calls: ``get_llm_client`` is exercised only for the class
it returns based on ``Settings.LLM_PROVIDER`` (monkeypatched), never by
calling ``.complete()`` against a real endpoint.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.llm.anthropic_client import AnthropicClient
from app.llm.client import get_llm_client
from app.llm.openai_client import OpenAIClient


def test_get_llm_client_returns_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_settings = Settings(LLM_PROVIDER="openai", LLM_API_KEY="sk-test")
    client = get_llm_client(openai_settings)
    assert isinstance(client, OpenAIClient)

    anthropic_settings = Settings(LLM_PROVIDER="anthropic", LLM_API_KEY="sk-test")
    client = get_llm_client(anthropic_settings)
    assert isinstance(client, AnthropicClient)


def test_get_llm_client_threads_settings_api_key_not_global_singleton() -> None:
    """Regression test: the ``settings`` passed into the factory must be the
    one whose ``LLM_API_KEY`` ends up on the constructed client -- not the
    process-wide ``app.config.settings`` singleton. Uses a distinct,
    obviously-not-global key so a silent fallback to the singleton would
    fail this assertion.
    """
    openai_settings = Settings(
        LLM_PROVIDER="openai", LLM_API_KEY="sk-distinct-test-key-openai"
    )
    openai_client = get_llm_client(openai_settings)
    assert isinstance(openai_client, OpenAIClient)
    assert openai_client.api_key == "sk-distinct-test-key-openai"

    anthropic_settings = Settings(
        LLM_PROVIDER="anthropic", LLM_API_KEY="sk-distinct-test-key-anthropic"
    )
    anthropic_client = get_llm_client(anthropic_settings)
    assert isinstance(anthropic_client, AnthropicClient)
    assert anthropic_client.api_key == "sk-distinct-test-key-anthropic"


def test_get_llm_client_rejects_unknown_provider() -> None:
    bad_settings = Settings(LLM_PROVIDER="not-a-real-provider", LLM_API_KEY="sk-test")
    with pytest.raises(ValueError):
        get_llm_client(bad_settings)
