"""Tests for the pluggable OpenAI/Anthropic/Groq/OpenRouter LLM client factory.

No live network calls: ``get_llm_client`` is exercised only for the class
it returns based on ``Settings.LLM_PROVIDER`` (monkeypatched), never by
calling ``.complete()`` against a real endpoint.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.llm.anthropic_client import AnthropicClient
from app.llm.client import get_llm_client, strip_markdown_json_fence
from app.llm.groq_client import GroqClient
from app.llm.openai_client import OpenAIClient
from app.llm.openrouter_client import OpenRouterClient


def test_get_llm_client_returns_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_settings = Settings(LLM_PROVIDER="openai", LLM_API_KEY="sk-test")
    client = get_llm_client(openai_settings)
    assert isinstance(client, OpenAIClient)

    anthropic_settings = Settings(LLM_PROVIDER="anthropic", LLM_API_KEY="sk-test")
    client = get_llm_client(anthropic_settings)
    assert isinstance(client, AnthropicClient)

    groq_settings = Settings(LLM_PROVIDER="groq", LLM_API_KEY="gsk-test")
    client = get_llm_client(groq_settings)
    assert isinstance(client, GroqClient)

    openrouter_settings = Settings(LLM_PROVIDER="openrouter", LLM_API_KEY="sk-or-test")
    client = get_llm_client(openrouter_settings)
    assert isinstance(client, OpenRouterClient)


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

    groq_settings = Settings(LLM_PROVIDER="groq", LLM_API_KEY="gsk-distinct-test-key")
    groq_client = get_llm_client(groq_settings)
    assert isinstance(groq_client, GroqClient)
    assert groq_client.api_key == "gsk-distinct-test-key"

    openrouter_settings = Settings(
        LLM_PROVIDER="openrouter", LLM_API_KEY="sk-or-distinct-test-key"
    )
    openrouter_client = get_llm_client(openrouter_settings)
    assert isinstance(openrouter_client, OpenRouterClient)
    assert openrouter_client.api_key == "sk-or-distinct-test-key"


def test_get_llm_client_rejects_unknown_provider() -> None:
    bad_settings = Settings(LLM_PROVIDER="not-a-real-provider", LLM_API_KEY="sk-test")
    with pytest.raises(ValueError):
        get_llm_client(bad_settings)


def test_groq_client_points_at_groqs_openai_compatible_endpoint() -> None:
    """Groq has no dedicated SDK here -- it reuses the ``openai`` package
    pointed at Groq's own base URL. Regression test: without an explicit
    ``base_url``, the underlying SDK would silently talk to OpenAI's real
    API instead of Groq's.
    """
    client = GroqClient(api_key="gsk-test")
    assert str(client._client.base_url).rstrip("/") == "https://api.groq.com/openai/v1"


def test_openrouter_client_points_at_openrouters_openai_compatible_endpoint() -> None:
    """Same regression class as the Groq test above: without an explicit
    ``base_url``, the underlying SDK would silently talk to OpenAI's real
    API instead of OpenRouter's.
    """
    client = OpenRouterClient(api_key="sk-or-test")
    assert str(client._client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"


class TestStripMarkdownJsonFence:
    """Regression tests for the real bug this helper fixes: Claude (via
    OpenRouter) wraps JSON responses in a markdown code fence even when
    the system prompt says "respond with ONLY a JSON object", breaking
    every strict JSON-parsing call site downstream.
    """

    def test_unfenced_response_is_unchanged(self) -> None:
        assert strip_markdown_json_fence('{"a": 1}') == '{"a": 1}'

    def test_fenced_with_json_language_tag_is_stripped(self) -> None:
        fenced = '```json\n{"a": 1}\n```'
        assert strip_markdown_json_fence(fenced) == '{"a": 1}'

    def test_fenced_with_no_language_tag_is_stripped(self) -> None:
        fenced = '```\n{"a": 1}\n```'
        assert strip_markdown_json_fence(fenced) == '{"a": 1}'

    def test_surrounding_whitespace_is_trimmed(self) -> None:
        fenced = '  \n```json\n{"a": 1}\n```\n  '
        assert strip_markdown_json_fence(fenced) == '{"a": 1}'
