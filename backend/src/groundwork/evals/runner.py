"""Run the golden set under one configuration and score it.

Two kinds of run, because they cost very different amounts:

* **Retrieval-only** — the question goes straight into `HybridRetriever`, no
  LLM anywhere. Free and deterministic; this is what scores the dense arm, the
  lexical arm and the reranker.
* **Agent** — the full graph, triage to finalize, with Claude. Scores what the
  LLM stages add on top (query rewriting, the CRAG retry), plus answer
  faithfulness, which an independent judge grades claim by claim, and cost.

Every config is a set of `Settings` overrides, so each row of the ablation
table is exactly one flag flipped relative to the row above it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from groundwork.agent import build_agent, initial_state
from groundwork.agent.models import chat_model
from groundwork.agent.state import Source, format_sources
from groundwork.config import Settings
from groundwork.evals.dataset import GoldenItem
from groundwork.evals.metrics import cost_usd, first_hit_rank, hit_at_k, mrr, page_of
from groundwork.ingest.embed import Embedder
from groundwork.ingest.store import connect
from groundwork.retrieval import HybridRetriever
from groundwork.retrieval.reranker import Reranker


@dataclass(frozen=True)
class EvalConfig:
    name: str
    overrides: dict[str, Any]
    agent: bool  # False = retrieval-only, no LLM


# The ablation ladder. Each row adds one component to the row above.
ABLATION: list[EvalConfig] = [
    EvalConfig(
        "dense only",
        {"use_sparse_arm": False, "use_reranker": False},
        agent=False,
    ),
    EvalConfig("+ lexical arm (RRF hybrid)", {"use_reranker": False}, agent=False),
    EvalConfig("+ cross-encoder rerank", {}, agent=False),
    EvalConfig(
        "+ query rewriting (agent)",
        {"use_crag_loop": False},
        agent=True,
    ),
    EvalConfig("+ CRAG retry loop (full agent)", {}, agent=True),
]
DEFAULT = ABLATION[-1]
RETRIEVAL_DEFAULT = ABLATION[2]


@dataclass
class ItemResult:
    id: str
    route_expected: str
    route: str | None = None
    rank: int | None = None
    answer: str | None = None
    verified: bool | None = None
    faithfulness: float | None = None
    unsupported: list[str] = field(default_factory=list)
    retrieval_attempts: int = 0
    generations: int = 0
    seconds: float = 0.0
    cost: float = 0.0
    error: str | None = None


@dataclass
class ConfigResult:
    config: EvalConfig
    k: int
    items: list[ItemResult]

    def _retrieve_items(self) -> list[ItemResult]:
        return [i for i in self.items if i.route_expected == "retrieve" and not i.error]

    def summary(self) -> dict[str, Any]:
        ret = self._retrieve_items()
        ranks = [i.rank for i in ret]
        out: dict[str, Any] = {
            "config": self.config.name,
            "agent": self.config.agent,
            "k": self.k,
            "n": len(ret),
            "hit_at_k": round(hit_at_k(ranks, self.k), 3),
            "mrr": round(mrr(ranks), 3),
            "median_seconds": round(median(i.seconds for i in ret), 2) if ret else None,
            "errors": sum(1 for i in self.items if i.error),
        }
        if self.config.agent:
            judged = [i.faithfulness for i in ret if i.faithfulness is not None]
            routed = [i for i in self.items if not i.error]
            out |= {
                "faithfulness": round(mean(judged), 3) if judged else None,
                "verified_rate": round(mean(1.0 if i.verified else 0.0 for i in ret), 3)
                if ret
                else None,
                "triage_accuracy": round(
                    mean(1.0 if i.route == i.route_expected else 0.0 for i in routed), 3
                )
                if routed
                else None,
                "retry_rate": round(mean(1.0 if i.retrieval_attempts > 1 else 0.0 for i in ret), 3)
                if ret
                else None,
                "cost_per_question": round(mean(i.cost for i in self.items), 4)
                if self.items
                else None,
            }
        return out


# --- Judge ---------------------------------------------------------------------

JUDGE_SYSTEM = """\
You grade the faithfulness of an answer to its sources. You are independent of \
the system that wrote it. Break the answer into its factual claims (skip \
greetings, hedges, and statements that the sources don't cover something). For \
each claim, decide whether the numbered context chunks support it — judge \
meaning, not wording. A claim that is true in general but not supported by \
these chunks is unsupported.\
"""

JUDGE_USER = """\
Question: {question}

Numbered context:
{context}

Answer:
{answer}\
"""


class JudgedClaim(BaseModel):
    claim: str
    supported: bool


class FaithfulnessJudgement(BaseModel):
    claims: list[JudgedClaim] = Field(default_factory=list)


def make_judge(settings: Settings) -> Callable[[str, list[Source], str], tuple[float, list[str]]]:
    model = chat_model(
        settings, settings.judge_model, settings.judge_effort, 8192
    ).with_structured_output(FaithfulnessJudgement, method="json_schema")

    def judge(question: str, chunks: list[Source], answer: str) -> tuple[float, list[str]]:
        user = JUDGE_USER.format(question=question, context=format_sources(chunks), answer=answer)
        verdict = model.invoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(user)])
        assert isinstance(verdict, FaithfulnessJudgement)
        if not verdict.claims:
            return 1.0, []
        unsupported = [c.claim for c in verdict.claims if not c.supported]
        return 1 - len(unsupported) / len(verdict.claims), unsupported

    return judge


# --- Runs ----------------------------------------------------------------------


class Evaluator:
    """Holds the expensive shared pieces (ONNX models) across configs."""

    def __init__(self, base: Settings) -> None:
        self.base = base
        self.embedder = Embedder(base.dense_model, base.model_cache_dir)
        self.reranker = Reranker(base.rerank_model, base.model_cache_dir)

    def settings_for(self, config: EvalConfig) -> Settings:
        return self.base.model_copy(update=config.overrides)

    def run(
        self,
        config: EvalConfig,
        items: list[GoldenItem],
        *,
        workers: int = 4,
        on_item: Callable[[ItemResult], None] | None = None,
    ) -> ConfigResult:
        settings = self.settings_for(config)
        retriever = HybridRetriever(settings, self.embedder, self.reranker)
        if config.agent:
            run_one = self._agent_runner(settings, retriever)
        else:
            items = [i for i in items if i.route == "retrieve"]
            run_one = self._retrieval_runner(settings, retriever)

        def wrapped(item: GoldenItem) -> ItemResult:
            start = time.perf_counter()
            try:
                result = run_one(item)
            except Exception as exc:  # one bad item shouldn't sink the sweep
                result = ItemResult(item.id, item.route, error=f"{type(exc).__name__}: {exc}")
            result.seconds = time.perf_counter() - start
            if on_item:
                on_item(result)
            return result

        # Retrieval-only runs are CPU-bound in ONNX, which already uses every
        # core; threads only help the agent, which mostly waits on the API.
        with ThreadPoolExecutor(max_workers=workers if config.agent else 1) as pool:
            results = list(pool.map(wrapped, items))
        return ConfigResult(config, settings.rerank_top_k, results)

    def _retrieval_runner(
        self, settings: Settings, retriever: HybridRetriever
    ) -> Callable[[GoldenItem], ItemResult]:
        prefix = settings.corpus_url_prefix

        def run_one(item: GoldenItem) -> ItemResult:
            with connect(settings.database_url) as conn:
                result = retriever.retrieve(conn, [item.question])
            pages = [page_of(c.url, prefix) for c in result.chunks]
            return ItemResult(
                item.id, item.route, route="retrieve", rank=first_hit_rank(pages, item.relevant)
            )

        return run_one

    def _agent_runner(
        self, settings: Settings, retriever: HybridRetriever
    ) -> Callable[[GoldenItem], ItemResult]:
        graph = build_agent(settings, retriever=retriever)  # no checkpointer: one-shot turns
        judge = make_judge(settings)
        prefix = settings.corpus_url_prefix

        def run_one(item: GoldenItem) -> ItemResult:
            usage = UsageMetadataCallbackHandler()
            state = graph.invoke(initial_state(item.question), {"callbacks": [usage]})
            result = ItemResult(
                item.id,
                item.route,
                route=state.get("route"),
                answer=state.get("answer"),
                retrieval_attempts=state.get("retrieval_attempts", 0),
                generations=state.get("generations", 0),
            )
            if state.get("route") == "retrieve":
                chunks: list[Source] = state.get("chunks") or []
                pages = [page_of(c["url"], prefix) for c in chunks]
                result.rank = first_hit_rank(pages, item.relevant)
                result.verified = bool(state.get("verify_supported"))
                if item.route == "retrieve" and result.answer:
                    result.faithfulness, result.unsupported = judge(
                        state["question"], chunks, result.answer
                    )
            # The judge's calls aren't on this handler: this is what the agent
            # itself costs per question, not what the evaluation costs.
            result.cost = cost_usd(usage.usage_metadata)
            return result

        return run_one
