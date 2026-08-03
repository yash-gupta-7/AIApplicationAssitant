"""Shared ``EmbeddingClient`` protocol, plus a concrete OpenAI-backed
implementation.

Mirrors the pattern established for ``LLMClient`` in ``app.llm.client``
(Task 12): the protocol is the interface consumers (e.g.
``app.ranking.section_ranker``) are written and tested against, using a
fake test double, with no dependency on a concrete provider. This module
additionally provides ``OpenAIEmbeddingClient``, a real implementation
gated behind ``Settings.LLM_PROVIDER``, but it is never exercised against
the live OpenAI API in tests -- only its structural correctness (request
shape) matters here.
"""

from __future__ import annotations

from typing import Protocol

from app.config import settings


class EmbeddingClient(Protocol):
    """Minimal text-embedding interface used by embedding-backed features.

    Implementations take a batch of input strings and return one embedding
    vector (a list of floats) per input string, in the same order.
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class EmbeddingClientError(Exception):
    """Raised when an embedding provider is misconfigured or unsupported."""


class OpenAIEmbeddingClient:
    """``EmbeddingClient`` implementation backed by the OpenAI embeddings API.

    Only constructed when ``Settings.LLM_PROVIDER == "openai"`` (mirroring
    how the Anthropic/OpenAI split is expected to be handled for
    ``LLMClient`` in Phase 4). The OpenAI SDK is imported lazily inside
    ``__init__`` so importing this module never requires the ``openai``
    package to be installed unless this class is actually instantiated.
    """

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        if settings.LLM_PROVIDER != "openai":
            raise EmbeddingClientError(
                "OpenAIEmbeddingClient requires Settings.LLM_PROVIDER == "
                f"'openai', got {settings.LLM_PROVIDER!r}"
            )
        from openai import OpenAI  # local import: optional dependency at runtime only

        self._model = model
        self._client = OpenAI(api_key=settings.LLM_API_KEY)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


class OpenRouterEmbeddingClient:
    """``EmbeddingClient`` implementation backed by OpenRouter's
    OpenAI-compatible embeddings endpoint.

    Only constructed when ``Settings.LLM_PROVIDER == "openrouter"``. Unlike
    Groq/Anthropic (no embeddings API at all, handled by
    ``get_embedding_client_dependency`` returning ``None``), OpenRouter does
    proxy an embeddings endpoint, so section ranking works normally under
    this provider rather than being skipped.
    """

    def __init__(self, model: str = "openai/text-embedding-3-small") -> None:
        if settings.LLM_PROVIDER != "openrouter":
            raise EmbeddingClientError(
                "OpenRouterEmbeddingClient requires Settings.LLM_PROVIDER == "
                f"'openrouter', got {settings.LLM_PROVIDER!r}"
            )
        from openai import OpenAI  # local import: optional dependency at runtime only

        self._model = model
        self._client = OpenAI(
            api_key=settings.LLM_API_KEY, base_url="https://openrouter.ai/api/v1"
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]
