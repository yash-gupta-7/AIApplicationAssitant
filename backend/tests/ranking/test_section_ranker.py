"""Tests for ranking resume sections by relevance to a job description.

Uses a ``FakeEmbeddingClient`` test double that satisfies the
``EmbeddingClient`` protocol and returns hand-picked vectors -- no real
embeddings API is called here. The real provider implementation
(``OpenAIEmbeddingClient``) is exercised structurally only, never against a
live API, matching the pattern established for ``LLMClient``/``FakeLLMClient``
in Task 12.
"""

from __future__ import annotations

from app.jd.analyzer import JDAnalysis
from app.latex.json_model import ResumeJSON, ResumeSection, TextBlock
from app.ranking.section_ranker import RankedSection, rank_sections


class FakeEmbeddingClient:
    """Test double for ``EmbeddingClient``. Maps each input text to a
    hand-picked vector via an exact-match lookup table, so tests can control
    similarity results precisely without depending on a real embeddings API.
    """

    def __init__(self, vectors_by_text: dict[str, list[float]]) -> None:
        self._vectors_by_text = vectors_by_text
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vectors_by_text[text] for text in texts]


def _resume_json(sections: list[ResumeSection]) -> ResumeJSON:
    return ResumeJSON(contact={}, sections=sections, raw_tex="")


def _section(name: str, texts: list[str]) -> ResumeSection:
    blocks = [
        TextBlock(id=f"{name}[{i}]", kind="bullet", text=text, latex_span=(0, len(text)))
        for i, text in enumerate(texts)
    ]
    return ResumeSection(name=name, blocks=blocks)


JD = JDAnalysis(
    skills=["Python", "Kubernetes"],
    technologies=["Docker"],
    responsibilities=["lead backend platform work"],
    seniority="Senior",
    ats_keywords=["Python", "Kubernetes"],
)

JD_TEXT = "Python Kubernetes Docker lead backend platform work"


def test_rank_sections_orders_by_similarity() -> None:
    experience_text = "Led backend platform team using Python and Kubernetes"
    education_text = "B.S. in Music Composition"

    resume = _resume_json(
        [
            _section("Education", [education_text]),
            _section("Experience", [experience_text]),
        ]
    )

    # JD vector and Experience vector point in nearly the same direction
    # (high cosine similarity); Education is orthogonal (similarity 0).
    vectors = {
        JD_TEXT: [1.0, 0.0],
        experience_text: [0.9, 0.1],
        education_text: [0.0, 1.0],
    }
    embed = FakeEmbeddingClient(vectors)

    ranked = rank_sections(resume, JD, embed)

    assert [r.section_name for r in ranked] == ["Experience", "Education"]
    assert all(isinstance(r, RankedSection) for r in ranked)
    experience_score = next(r.relevance_score for r in ranked if r.section_name == "Experience")
    education_score = next(r.relevance_score for r in ranked if r.section_name == "Education")
    assert experience_score > education_score
    assert education_score == 0.0


def test_rank_sections_empty_section_gets_zero_relevance_not_crash() -> None:
    resume = _resume_json(
        [
            _section("Skills", []),  # no text blocks -> empty section text
            _section("Experience", ["Built distributed systems in Python"]),
        ]
    )

    vectors = {
        JD_TEXT: [1.0, 0.0],
        "": [0.0, 0.0],
        "Built distributed systems in Python": [1.0, 0.0],
    }
    embed = FakeEmbeddingClient(vectors)

    ranked = rank_sections(resume, JD, embed)

    skills_score = next(r.relevance_score for r in ranked if r.section_name == "Skills")
    assert skills_score == 0.0
    assert ranked[0].section_name == "Experience"
