"""Graph nodes and the pure routing functions between them.

Nodes are closures over a `Deps` bundle (settings + retriever + the per-node
models), wired up in `graph.py`. The routing functions take only state (plus, for
the two cycle decisions, `deps` for the bounds) and are side-effect free — the
CRAG retry loop and the regeneration loop are decided here, so they're unit
tested directly without touching an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END

from groundwork.agent import prompts
from groundwork.agent.state import AgentState, format_sources, to_source
from groundwork.config import Settings
from groundwork.ingest.store import connect
from groundwork.retrieval import HybridRetriever


@dataclass
class Deps:
    """Everything the nodes need, built once and closed over per node."""

    settings: Settings
    retriever: HybridRetriever
    models: dict[str, Any]


def _text(message: Any) -> str:
    """Extract answer text from a model reply.

    With adaptive thinking on, `content` is a list of blocks (thinking + text)
    rather than a plain string; we want only the text.
    """
    content = message.content
    if isinstance(content, str):
        return content
    parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    return "".join(parts)


# --- Nodes ------------------------------------------------------------------


def triage_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Classify the message; answer directly for greetings / out-of-scope."""
    decision = deps.models["triage"].invoke(
        [SystemMessage(prompts.TRIAGE_SYSTEM), *state["messages"]]
    )
    update: dict[str, Any] = {"route": decision.route}
    if decision.route in ("direct", "refuse"):
        update["answer"] = decision.response
        update["messages"] = [AIMessage(decision.response)]
    return update


def expand_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Rewrite the question into query variants (skipped if expansion is off)."""
    question = state["question"]
    if not deps.settings.use_query_expansion:
        return {"queries": [question]}

    n = deps.settings.query_expansions
    user = prompts.EXPAND_USER.format(
        question=question, feedback=state.get("grade_feedback") or "none", n=n
    )
    result = deps.models["expand"].invoke(
        [SystemMessage(prompts.EXPAND_SYSTEM), HumanMessage(user)]
    )
    return {"queries": [question, *result.queries[:n]]}


def retrieve_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Run hybrid retrieval for the current query set."""
    queries = state["queries"] or [state["question"]]
    with connect(deps.settings.database_url) as conn:
        result = deps.retriever.retrieve(conn, queries)
    return {
        "chunks": [to_source(c) for c in result.chunks],
        "retrieval_attempts": state["retrieval_attempts"] + 1,
    }


def grade_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Decide whether the retrieved chunks can answer the question (CRAG grader)."""
    user = prompts.GRADE_USER.format(
        question=state["question"], context=format_sources(state["chunks"])
    )
    decision = deps.models["grade"].invoke(
        [SystemMessage(prompts.GRADE_SYSTEM), HumanMessage(user)]
    )
    return {
        "grade_sufficient": decision.sufficient,
        "grade_feedback": None if decision.sufficient else decision.feedback,
    }


def generate_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Draft a grounded, cited answer from the retrieved chunks."""
    note = (
        prompts.REGEN_NOTE.format(feedback=state["verify_feedback"])
        if state.get("verify_feedback")
        else ""
    )
    user = prompts.GENERATE_USER.format(
        question=state["question"], context=format_sources(state["chunks"]), note=note
    )
    # Prior turns give multi-turn context; the final human turn is replaced by
    # the context-augmented one so the model always sees the chunks inline.
    prior = state["messages"][:-1]
    reply = deps.models["generate"].invoke(
        [SystemMessage(prompts.GENERATE_SYSTEM), *prior, HumanMessage(user)]
    )
    return {"answer": _text(reply), "generations": state["generations"] + 1}


def verify_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Check each claim in the draft against the chunk it cites."""
    user = prompts.VERIFY_USER.format(
        context=format_sources(state["chunks"]), answer=state["answer"] or ""
    )
    result = deps.models["verify"].invoke(
        [SystemMessage(prompts.VERIFY_SYSTEM), HumanMessage(user)]
    )
    return {
        "verify_supported": result.supported,
        "verify_feedback": None if result.supported else "; ".join(result.unsupported_claims),
    }


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Commit the verified answer to the conversation history (one per turn)."""
    return {"messages": [AIMessage(state["answer"] or "")]}


# --- Routing (pure, unit-tested) --------------------------------------------


def route_after_triage(state: AgentState) -> str:
    """direct/refuse answers are done; retrieve questions enter the pipeline."""
    return "expand" if state["route"] == "retrieve" else END


def route_after_grade(state: AgentState, *, deps: Deps) -> str:
    """Sufficient → generate. Otherwise loop back to expand while budget remains."""
    if state["grade_sufficient"]:
        return "generate"
    if (
        deps.settings.use_crag_loop
        and state["retrieval_attempts"] < deps.settings.max_retrieval_attempts
    ):
        return "expand"
    return "generate"  # exhausted retries — answer with what we have (it will caveat)


def route_after_verify(state: AgentState, *, deps: Deps) -> str:
    """Grounded → finalize. Unsupported → regenerate while budget remains."""
    if state["verify_supported"]:
        return "finalize"
    if state["generations"] <= deps.settings.max_regenerations:
        return "generate"
    return "finalize"
