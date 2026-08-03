"""Groq-backed implementation of :class:`app.llm.client.LLMClient`.

Groq exposes an OpenAI-compatible Chat Completions API, so this reuses the
``openai`` SDK pointed at Groq's base URL rather than pulling in a separate
client library. Groq has no embeddings API -- section ranking (which needs
embeddings) is skipped gracefully when no embeddings-capable provider is
configured; see ``app.pipeline.routes.get_embedding_client_dependency``.
"""

from __future__ import annotations

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqClient:
    """``LLMClient`` implementation backed by Groq's OpenAI-compatible API.

    Mirrors ``OpenAIClient``: the ``openai`` SDK is imported lazily inside
    ``__init__`` so importing this module never requires it to be installed
    unless this class is actually instantiated.
    """

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile") -> None:
        from openai import OpenAI  # local import: optional dependency at runtime only

        self.api_key = api_key
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=_GROQ_BASE_URL)

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""
