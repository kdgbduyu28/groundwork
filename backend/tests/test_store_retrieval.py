"""Store + hybrid retrieval against real Postgres.

Everything runs inside one transaction that is rolled back, so this is safe to
run against a populated dev database: nothing written (or pruned) here is ever
committed. Embeddings and the cross-encoder are stubbed — what's under test is
the SQL: both arms, the heading-weighted lexical index, RRF, and pruning.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import psycopg
import pytest

from groundwork.config import Settings
from groundwork.ingest.chunk import Chunk
from groundwork.ingest.store import connect, prune_documents, replace_chunks, upsert_document
from groundwork.retrieval import HybridRetriever

DIM = 768
# Nonsense tokens so the lexical arm can't match real corpus chunks.
TOKEN = "zqxfrobnicator"


def _unit(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


class FakeEmbedder:
    """Every query embeds to basis vector 0 — the 'dense' chunk below."""

    def load(self) -> None: ...

    def embed_query(self, texts: list[str]) -> list[np.ndarray]:
        return [_unit(0) for _ in texts]


class FakeReranker:
    """Scores by whether the (trail-prefixed) text mentions 'Reranked'."""

    def __init__(self) -> None:
        self.docs: list[str] = []

    def load(self) -> None: ...

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.docs = documents
        return [1.0 if "Reranked" in d else 0.0 for d in documents]


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    c = connect(db_url)
    try:
        yield c
    finally:
        c.rollback()
        c.close()


def _chunk(i: int, content: str, path: list[str]) -> Chunk:
    return Chunk(chunk_index=i, content=content, heading_path=path, anchor=None, token_count=5)


@pytest.fixture
def seeded(conn: psycopg.Connection) -> psycopg.Connection:
    with conn.cursor() as cur:
        doc_id, changed = upsert_document(cur, "https://test.invalid/page", "Test Page", "h1")
        assert changed
        chunks = [
            _chunk(0, "Dense neighbour, no keywords.", ["Test Page"]),
            _chunk(1, f"Body mentions {TOKEN} once.", ["Test Page", "Other"]),
            _chunk(2, "Body never says the word.", ["Test Page", TOKEN.capitalize()]),
        ]
        # Chunks 1 and 2 sit far from the query vector, so only lexical finds them.
        replace_chunks(cur, doc_id, chunks, [_unit(0), _unit(5), _unit(9)], ["a", "b", "c"])
    return conn


def test_upsert_skips_unchanged_hash(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        first, changed = upsert_document(cur, "https://test.invalid/x", "X", "same")
        again, changed_again = upsert_document(cur, "https://test.invalid/x", "X", "same")
    assert changed and not changed_again and first == again


def test_heading_match_outranks_body_mention(seeded: psycopg.Connection) -> None:
    settings = Settings(anthropic_api_key="test", use_reranker=False)
    retriever = HybridRetriever(settings, FakeEmbedder(), FakeReranker())  # type: ignore[arg-type]
    result = retriever.retrieve(seeded, [TOKEN])
    contents = [c.content for c in result.chunks]
    # Both lexical hits are found, and the one *titled* with the token ranks
    # above the one that merely mentions it (weight A vs B).
    assert contents.index("Body never says the word.") < contents.index(
        f"Body mentions {TOKEN} once."
    )
    assert result.lexical_count >= 2


def test_dense_only_ablation_skips_lexical(seeded: psycopg.Connection) -> None:
    settings = Settings(anthropic_api_key="test", use_reranker=False, use_sparse_arm=False)
    retriever = HybridRetriever(settings, FakeEmbedder(), FakeReranker())  # type: ignore[arg-type]
    result = retriever.retrieve(seeded, [TOKEN])
    assert result.lexical_count == 0
    assert result.chunks[0].content == "Dense neighbour, no keywords."


def test_reranker_sees_heading_trail_and_decides_order(seeded: psycopg.Connection) -> None:
    with seeded.cursor() as cur:
        doc_id, _ = upsert_document(cur, "https://test.invalid/rr", "RR", "h")
        replace_chunks(
            cur, doc_id, [_chunk(0, f"{TOKEN} plain", ["RR", "Reranked"])], [_unit(7)], ["d"]
        )
    reranker = FakeReranker()
    settings = Settings(anthropic_api_key="test")
    retriever = HybridRetriever(settings, FakeEmbedder(), reranker)  # type: ignore[arg-type]
    result = retriever.retrieve(seeded, [TOKEN], rerank_query="the question")
    assert result.reranked
    assert result.chunks[0].content == f"{TOKEN} plain"  # promoted by its heading
    assert any(d.startswith("RR > Reranked\n\n") for d in reranker.docs)


def test_prune_removes_pages_missing_from_catalog(seeded: psycopg.Connection) -> None:
    with seeded.cursor() as cur:
        cur.execute("SELECT url FROM documents WHERE url NOT LIKE 'https://test.invalid/%%'")
        keep = [r[0] for r in cur.fetchall()]
        removed = prune_documents(cur, keep)
        cur.execute("SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id "
                    "WHERE d.url LIKE 'https://test.invalid/%%'")  # fmt: skip
        row = cur.fetchone()
    assert removed == 1
    assert row is not None and row[0] == 0  # chunks cascade
