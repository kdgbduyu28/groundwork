"""Shared retrieval data types.

Kept dependency-free (no psycopg, no fastembed) so the pure fusion logic and its
tests can import them without pulling in the database or ONNX runtime.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    """One chunk that survived retrieval, carrying everything a citation needs.

    `rrf_score` is the fused rank score from the hybrid arms; `rerank_score` is
    the cross-encoder score and is None when the reranker is disabled. `score`
    is whichever one actually determined the final ordering.
    """

    chunk_id: int
    content: str
    heading_path: list[str]
    anchor: str | None
    url: str
    title: str
    rrf_score: float
    rerank_score: float | None = None

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.rrf_score

    @property
    def citation_url(self) -> str:
        """Deep link to the source section, when the chunk knows its anchor."""
        return f"{self.url}#{self.anchor}" if self.anchor else self.url


@dataclass
class RetrievalResult:
    """Final ranked chunks plus the arm-by-arm diagnostics the evals report on."""

    chunks: list[RetrievedChunk]
    dense_count: int
    lexical_count: int
    fused_count: int
    reranked: bool
