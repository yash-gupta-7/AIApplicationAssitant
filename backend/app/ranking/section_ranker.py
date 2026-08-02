"""Rank resume sections by relevance to a job description.

Builds one representative text string per resume section (its blocks'
text, concatenated) and one representative text string for the job
description (its skills, technologies, and responsibilities, concatenated),
embeds all of them in a single batch call via an ``EmbeddingClient``, and
sorts sections descending by cosine similarity between the section's
embedding and the JD's embedding.

Cosine similarity is implemented directly in plain Python (dot product /
product of norms) -- the vectors involved here are small (embedding
dimensionality), so pulling in numpy just for this would be unjustified
weight for no real benefit.
"""

from __future__ import annotations

import math

from pydantic import BaseModel

from app.embeddings.client import EmbeddingClient
from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON


class RankedSection(BaseModel):
    """A resume section's name paired with its relevance score against a JD."""

    section_name: str
    relevance_score: float


def _jd_text(jd: JDAnalysis) -> str:
    return " ".join([*jd.skills, *jd.technologies, *jd.responsibilities])


def _section_text(section) -> str:  # noqa: ANN001 -- ResumeSection, avoiding import cycle noise
    return " ".join(block.text for block in section.blocks)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    Returns ``0.0`` for a zero vector (e.g. an empty resume section with no
    text blocks) rather than raising a division-by-zero error -- a section
    with no representative text has no meaningful relevance to the JD, so
    treating it as least-relevant is the sensible default.
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_sections(resume: ResumeJSON, jd: JDAnalysis, embed: EmbeddingClient) -> list[RankedSection]:
    """Rank ``resume``'s sections by cosine similarity to ``jd``, descending."""
    jd_text = _jd_text(jd)
    section_texts = [_section_text(section) for section in resume.sections]

    vectors = embed.embed([jd_text, *section_texts])
    jd_vector, section_vectors = vectors[0], vectors[1:]

    ranked = [
        RankedSection(
            section_name=section.name,
            relevance_score=_cosine_similarity(jd_vector, section_vector),
        )
        for section, section_vector in zip(resume.sections, section_vectors)
    ]
    ranked.sort(key=lambda r: r.relevance_score, reverse=True)
    return ranked
