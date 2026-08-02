"""Shared ``LLMClient`` protocol.

This is a forward-declaration only: it defines the interface that any LLM
provider integration must satisfy so that consumers (e.g. ``app.jd.analyzer``,
built in Task 12) can be written and tested today against a fake, without
depending on a concrete provider. The real implementation (calling out to
Anthropic/OpenAI) lands in a later phase and simply needs to satisfy this
``Protocol`` -- no changes to consumers should be required at that point.
"""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Minimal chat-completion interface used by LLM-backed features.

    Implementations send ``system`` and ``user`` prompts to an LLM and
    return the raw text of the model's response (e.g. a JSON string that
    the caller will parse). ``max_tokens`` caps the length of the response.
    """

    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        ...
