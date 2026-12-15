"""Assemble the LangGraph agent.

    START → triage ─direct/refuse──────────────────────────────────────► END
              │ retrieve (standalone question + first query rewrites)
              ▼
           retrieve → grade ─sufficient──► generate → verify ─ok──► finalize → END
              ▲         │ insufficient (retry)  ▲        │ unsupported (regen)
              └─ expand ┘                       └────────┘

Both cycles are bounded in `config.py` (`max_retrieval_attempts`,
`max_regenerations`); `nodes.route_after_grade` / `route_after_verify` enforce
the bounds. The compiled graph takes a checkpointer so a conversation survives
across turns and process restarts, keyed by `thread_id`.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from groundwork.agent import nodes
from groundwork.agent.models import build_models
from groundwork.agent.state import AgentState
from groundwork.config import Settings
from groundwork.retrieval import HybridRetriever


def build_agent(
    settings: Settings,
    checkpointer: Any | None = None,
    *,
    retriever: HybridRetriever | None = None,
    connect: nodes.Connect | None = None,
    models: dict[str, Any] | None = None,
) -> Any:
    """Build and compile the agent graph. Models load lazily on first call.

    Returns a compiled LangGraph runnable (typed loosely to avoid pinning the
    library's generic arity). `checkpointer` is a LangGraph ``BaseCheckpointSaver``.
    `retriever`, `connect` and `models` are injectable so the API can share one
    warmed-up retriever and a connection pool, and tests can script the models.
    """
    deps = nodes.Deps(
        settings=settings,
        retriever=retriever or HybridRetriever(settings),
        models=models or build_models(settings),
        connect=connect,
    )

    builder = StateGraph(AgentState)
    builder.add_node("triage", partial(nodes.triage_node, deps=deps))
    builder.add_node("expand", partial(nodes.expand_node, deps=deps))
    builder.add_node("retrieve", partial(nodes.retrieve_node, deps=deps))
    builder.add_node("grade", partial(nodes.grade_node, deps=deps))
    builder.add_node("generate", partial(nodes.generate_node, deps=deps))
    builder.add_node("verify", partial(nodes.verify_node, deps=deps))
    builder.add_node("finalize", nodes.finalize_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage", nodes.route_after_triage, {"retrieve": "retrieve", END: END}
    )
    builder.add_edge("expand", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        partial(nodes.route_after_grade, deps=deps),
        {"expand": "expand", "generate": "generate"},
    )
    builder.add_edge("generate", "verify")
    builder.add_conditional_edges(
        "verify",
        partial(nodes.route_after_verify, deps=deps),
        {"generate": "generate", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
