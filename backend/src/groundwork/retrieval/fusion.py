"""Reciprocal Rank Fusion.

RRF combines several ranked lists into one without needing their scores to be
comparable — which is exactly the problem here: pgvector cosine distance and
Postgres `ts_rank` live on entirely different scales, and there are several
lists to merge (dense and lexical arms, once per expanded query variant). RRF
only looks at an item's *rank* within each list, so it sidesteps score
normalisation entirely.

Each list contributes `1 / (k + rank)` to an item's total. `k` (default 60,
from the original Cormack et al. paper) damps the influence of the very top
ranks so that agreement across lists matters more than being #1 in any single
one. Pure and side-effect free so it can be unit-tested without a database.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]], k: int
) -> list[tuple[int, float]]:
    """Fuse ranked ID lists into one, highest fused score first.

    Args:
        ranked_lists: each an ordered sequence of chunk IDs, best first. Lists
            may overlap and need not be the same length; empty lists are fine.
        k: the RRF damping constant.

    Returns:
        (chunk_id, fused_score) pairs sorted by descending score. Ties break by
        ascending chunk_id so the ordering is deterministic.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
