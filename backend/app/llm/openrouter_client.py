"""OpenRouter-backed implementation of :class:`app.llm.client.LLMClient`.

OpenRouter exposes an OpenAI-compatible Chat Completions API (proxying to
many underlying providers/models behind one API key), so this reuses the
``openai`` SDK pointed at OpenRouter's base URL rather than a separate
client library -- same approach as ``app.llm.groq_client.GroqClient``.
"""

from __future__ import annotations

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Anthropic's Claude models are unusually reliable at strict instruction-
# following ("only rephrase existing content, never invent") -- exactly the
# property this app's fabrication guardrail depends on the model itself
# respecting, since the validator can only catch what actually gets
# generated. Haiku is the fast/cheap tier of that same instruction-following
# quality, not a distinct one.
_DEFAULT_MODEL = "anthropic/claude-haiku-4.5"


class OpenRouterClient:
    """``LLMClient`` implementation backed by OpenRouter's OpenAI-compatible
    API.

    Mirrors ``OpenAIClient``/``GroqClient``: the ``openai`` SDK is imported
    lazily inside ``__init__`` so importing this module never requires it
    to be installed unless this class is actually instantiated.
    """

    def __init__(self, api_key: str, model: str = _DEFAULT_MODEL) -> None:
        from openai import OpenAI  # local import: optional dependency at runtime only

        self.api_key = api_key
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=_OPENROUTER_BASE_URL)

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
