"""OpenAI-backed implementation of :class:`app.llm.client.LLMClient`."""

from __future__ import annotations

from app.config import settings


class OpenAIClient:
    """``LLMClient`` implementation backed by the OpenAI Chat Completions API.

    Mirrors ``OpenAIEmbeddingClient`` in ``app.embeddings.client`` (Task 13):
    the OpenAI SDK is imported lazily inside ``__init__`` so importing this
    module never requires the ``openai`` package to be installed unless this
    class is actually instantiated.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI  # local import: optional dependency at runtime only

        self._model = model
        self._client = OpenAI(api_key=settings.LLM_API_KEY)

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
