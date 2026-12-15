"""Hybrid retrieval: dense + lexical arms, RRF fusion, cross-encoder rerank.

The shape of the pipeline, and why each piece is here:

    queries ─┬─► dense arm  (pgvector HNSW / cosine) ──┐
             └─► lexical arm (Postgres FTS / ts_rank) ─┴─► RRF fuse ─► rerank ─► top-k

Two arms because dense and lexical fail in opposite directions — dense is strong
on paraphrase and weak on exact identifiers, lexical the reverse (see README).
Multiple `queries` because the agent's expand node hands us the original plus
rewrites; every arm runs against every variant and RRF fuses the lot, so a chunk
that any variant surfaces gets its due.

Each arm is capped at `retrieval_candidates`, the fused shortlist is reranked,
and the top `rerank_top_k` is what the generator sees. The `use_sparse_arm` and
`use_reranker` switches exist so the eval harness can ablate each stage and put a
number on what it's worth.

Retrieval is CPU/DB-bound and synchronous; the caller owns the connection so the
agent can retrieve inside its existing pool rather than opening one per turn.
"""

from __future__ import annotations

from typing import Any

import psycopg

from groundwork.config import Settings
from groundwork.ingest.chunk import with_trail
from groundwork.ingest.embed import Embedder
from groundwork.retrieval.fusion import reciprocal_rank_fusion
from groundwork.retrieval.reranker import Reranker
from groundwork.retrieval.types import RetrievalResult, RetrievedChunk

# Both arms return the same projection so a row maps straight onto RetrievedChunk.
_SELECT = """
    SELECT c.id, c.content, c.heading_path, c.anchor, d.url, d.title
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
"""

_DENSE_SQL = f"""
    {_SELECT}
    WHERE c.dense_embedding IS NOT NULL
    ORDER BY c.dense_embedding <=> %(vec)s
    LIMIT %(limit)s
"""

# websearch_to_tsquery does the safe parsing (never raises on arbitrary input,
# handles quoted phrases and stemming) but ANDs every term — too strict for an
# arm whose job is recall: a natural-language question rarely has all its content
# words in one chunk. Relaxing the '&' operators to '|' turns it into OR, so the
# arm surfaces any chunk mentioning a rare identifier and lets ts_rank (which
# still rewards matching more terms) and the reranker sort out precision.
_LEXICAL_SQL = f"""
    WITH q AS (
        SELECT replace(websearch_to_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
    )
    {_SELECT}
    CROSS JOIN q
    WHERE c.tsv @@ q.tsq
    ORDER BY ts_rank(c.tsv, q.tsq) DESC
    LIMIT %(limit)s
"""


# HNSW is approximate: it explores `ef_search` candidates (pgvector default 40)
# and returns the best of those. Asking for LIMIT 40 from a 40-wide search
# silently returns fewer/worse neighbours, so widen it well past the limit.
_EF_SEARCH_SQL = "SELECT set_config('hnsw.ef_search', %s, false)"


class HybridRetriever:
    """Runs the hybrid pipeline. Models load lazily on first retrieval."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder or Embedder(settings.dense_model, settings.model_cache_dir)
        self._reranker = reranker or Reranker(settings.rerank_model, settings.model_cache_dir)

    def warmup(self) -> None:
        """Load the ONNX models now rather than on the first request."""
        self._embedder.load()
        if self._settings.use_reranker:
            self._reranker.load()

    def retrieve(
        self, conn: psycopg.Connection, queries: list[str], rerank_query: str | None = None
    ) -> RetrievalResult:
        """Retrieve for one or more query variants.

        The reranker scores every candidate against a single string:
        `rerank_query` if given, else `queries[0]` — so the caller should pass
        the user's question there and treat the variants as recall aids.
        """
        if not queries:
            raise ValueError("retrieve() needs at least one query")

        settings = self._settings
        registry: dict[int, RetrievedChunk] = {}
        ranked_lists: list[list[int]] = []
        dense_count = 0
        lexical_count = 0

        query_vecs = self._embedder.embed_query(queries)
        with conn.cursor() as cur:
            cur.execute(_EF_SEARCH_SQL, (str(max(100, 2 * settings.retrieval_candidates)),))
            for query, vec in zip(queries, query_vecs, strict=True):
                dense_ids = self._run_arm(
                    cur, _DENSE_SQL, {"vec": vec, "limit": settings.retrieval_candidates}, registry
                )
                ranked_lists.append(dense_ids)
                dense_count += len(dense_ids)

                if settings.use_sparse_arm:
                    lexical_ids = self._run_arm(
                        cur,
                        _LEXICAL_SQL,
                        {"q": query, "limit": settings.retrieval_candidates},
                        registry,
                    )
                    ranked_lists.append(lexical_ids)
                    lexical_count += len(lexical_ids)

        fused = reciprocal_rank_fusion(ranked_lists, settings.rrf_k)
        for chunk_id, rrf_score in fused:
            registry[chunk_id].rrf_score = rrf_score

        # Shortlist the fused ranking before the (relatively expensive) reranker.
        shortlist = [registry[cid] for cid, _ in fused[: settings.retrieval_candidates]]

        if settings.use_reranker and shortlist:
            # Score the same trail-prefixed text the dense arm embedded: a chunk
            # whose body never restates its topic still reads as on-topic.
            scores = self._reranker.rerank(
                rerank_query or queries[0],
                [with_trail(c.heading_path, c.content) for c in shortlist],
            )
            for chunk, score in zip(shortlist, scores, strict=True):
                chunk.rerank_score = float(score)
            shortlist.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            reranked = True
        else:
            reranked = False

        return RetrievalResult(
            chunks=shortlist[: settings.rerank_top_k],
            dense_count=dense_count,
            lexical_count=lexical_count,
            fused_count=len(fused),
            reranked=reranked,
        )

    @staticmethod
    def _run_arm(
        cur: psycopg.Cursor,
        sql: str,
        params: dict[str, Any],
        registry: dict[int, RetrievedChunk],
    ) -> list[int]:
        """Execute one arm, register any new chunks, return its ranked ID list."""
        cur.execute(sql, params)
        ids: list[int] = []
        for chunk_id, content, heading_path, anchor, url, title in cur.fetchall():
            cid = int(chunk_id)
            ids.append(cid)
            if cid not in registry:
                registry[cid] = RetrievedChunk(
                    chunk_id=cid,
                    content=content,
                    heading_path=list(heading_path or []),
                    anchor=anchor,
                    url=url,
                    title=title,
                    rrf_score=0.0,
                )
        return ids
