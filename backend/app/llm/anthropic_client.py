"""Anthropic-backed implementation of :class:`app.llm.client.LLMClient`."""

from __future__ import annotations

from app.config import settings


class AnthropicClient:
    """``LLMClient`` implementation backed by the Anthropic Messages API.

    Mirrors ``OpenAIEmbeddingClient`` in ``app.embeddings.client`` (Task 13):
    the Anthropic SDK is imported lazily inside ``__init__`` so importing
    this module never requires the ``anthropic`` package to be installed
    unless this class is actually instantiated.
    """

    def __init__(self, model: str = "claude-sonnet-5") -> None:
        import anthropic  # local import: optional dependency at runtime only

        self._model = model
        self._client = anthropic.Anthropic(api_key=settings.LLM_API_KEY)

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        )
