"""Retrieval and cost metrics. Pure functions, so they're unit-tested directly.

Relevance is page-level (see evals/golden.yaml): a retrieved chunk counts as a
hit when it comes from one of the question's labeled pages, whatever section.

* ``hit@k`` — did any of the top-k chunks come from a relevant page? This is
  the question the generator cares about: was the answer in front of it at all.
* ``MRR`` — mean over questions of 1/rank of the first relevant chunk (0 when
  none is retrieved). Rewards putting the answer *first*, which is what the
  reranker is for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from statistics import mean
from typing import Any

# $/million tokens (input, output). Cache pricing is ignored: the agent's prompts
# are per-question and too short to hit the cacheable minimum.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def page_of(url: str, prefix: str) -> str:
    """'https://…/oss/python/langgraph/persistence#x' → 'langgraph/persistence'."""
    return url.split("#", 1)[0].removeprefix(prefix).strip("/")


def first_hit_rank(retrieved_pages: Sequence[str], relevant: Set[str]) -> int | None:
    """1-based rank of the first chunk from a relevant page, or None."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant:
            return rank
    return None


def hit_at_k(ranks: Sequence[int | None], k: int) -> float:
    return mean(1.0 if r is not None and r <= k else 0.0 for r in ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    return mean(1.0 / r if r else 0.0 for r in ranks) if ranks else 0.0


def cost_usd(usage_by_model: Mapping[str, Mapping[str, Any]]) -> float:
    """Dollar cost of a run from langchain's per-model usage metadata."""
    total = 0.0
    for model, usage in usage_by_model.items():
        price_in, price_out = PRICES.get(model, (0.0, 0.0))
        total += usage.get("input_tokens", 0) * price_in / 1e6
        total += usage.get("output_tokens", 0) * price_out / 1e6
    return total
