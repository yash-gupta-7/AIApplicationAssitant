"""Shared ``LLMClient`` protocol.

This is a forward-declaration only: it defines the interface that any LLM
provider integration must satisfy so that consumers (e.g. ``app.jd.analyzer``,
built in Task 12) can be written and tested today against a fake, without
depending on a concrete provider. The real implementation (calling out to
Anthropic/OpenAI) lands in a later phase and simply needs to satisfy this
``Protocol`` -- no changes to consumers should be required at that point.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.config import Settings


class LLMClient(Protocol):
    """Minimal chat-completion interface used by LLM-backed features.

    Implementations send ``system`` and ``user`` prompts to an LLM and
    return the raw text of the model's response (e.g. a JSON string that
    the caller will parse). ``max_tokens`` caps the length of the response.
    """

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        ...


def strip_markdown_json_fence(text: str) -> str:
    """Strip a wrapping markdown code fence (```json ... ``` or ``` ... ```)
    from an LLM response, if present, so JSON-parsing callers aren't broken
    by it.

    Found via live testing: some models (Claude in particular) wrap JSON
    responses in a markdown fence even when the system prompt explicitly
    says "respond with ONLY a JSON object and no other text" -- every
    caller here that expects strict, directly-parseable JSON
    (``app.jd.analyzer.analyze_jd``, ``app.llm.block_editor.edit_block``)
    must apply this before parsing. A response with no fence is returned
    unchanged (``.strip()`` only).
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    first_newline = stripped.find("\n")
    if first_newline != -1:
        stripped = stripped[first_newline + 1 :]
    if stripped.endswith("```"):
        stripped = stripped[:-3]
    return stripped.strip()


def get_llm_client(settings: "Settings") -> LLMClient:
    """Construct the concrete ``LLMClient`` for ``settings.LLM_PROVIDER``.

    Mirrors the factory-less gating pattern used by
    ``app.embeddings.client.OpenAIEmbeddingClient`` (Task 13): each provider
    SDK is imported lazily inside its client's ``__init__``, so neither the
    ``openai`` nor ``anthropic`` package needs to be installed unless the
    corresponding provider is actually selected.
    """
    if settings.LLM_PROVIDER == "openai":
        from app.llm.openai_client import OpenAIClient

        return OpenAIClient(api_key=settings.LLM_API_KEY)
    if settings.LLM_PROVIDER == "anthropic":
        from app.llm.anthropic_client import AnthropicClient

        return AnthropicClient(api_key=settings.LLM_API_KEY)
    if settings.LLM_PROVIDER == "groq":
        from app.llm.groq_client import GroqClient

        return GroqClient(api_key=settings.LLM_API_KEY)
    if settings.LLM_PROVIDER == "openrouter":
        from app.llm.openrouter_client import OpenRouterClient

        return OpenRouterClient(api_key=settings.LLM_API_KEY)

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER!r}")
