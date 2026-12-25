"""Graph nodes and the pure routing functions between them.

Nodes are closures over a `Deps` bundle (settings + retriever + the per-node
models + a database connection factory), wired up in `graph.py`. The routing
functions take only state (plus, for the two cycle decisions, `deps` for the
bounds) and are side-effect free — the CRAG retry loop and the regeneration
loop are decided here, so they're unit tested directly without touching an LLM.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import psycopg
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END

from groundwork.agent import prompts
from groundwork.agent.state import AgentState, to_citation, to_source
from groundwork.agent.untrusted import (
    MAX_ANSWER_CHARS,
    MAX_NOTE_CHARS,
    MAX_QUERY_CHARS,
    MAX_QUESTION_CHARS,
    fence,
    render_passages,
    sanitize_answer,
)
from groundwork.config import Settings
from groundwork.ingest.store import connect
from groundwork.retrieval import HybridRetriever

Connect = Callable[[], AbstractContextManager[psycopg.Connection]]

# `[3]` / `[2][3]` markers in a past answer point at *that* turn's numbered
# chunks. Left in the history, they'd read as citations of this turn's chunks.
_CITATION_RE = re.compile(r"\s*\[\d+\]")

NO_ANSWER = "I wasn't able to put together an answer to that from the docs."


@dataclass
class Deps:
    """Everything the nodes need, built once and closed over per node.

    `connect` hands out a retrieval connection: a fresh one per call by default
    (CLI, evals), a pooled one when the API passes its pool's `connection`.
    """

    settings: Settings
    retriever: HybridRetriever
    models: dict[str, Any]
    connect: Connect | None = None

    def connection(self) -> AbstractContextManager[psycopg.Connection]:
        return self.connect() if self.connect else connect(self.settings.database_url)


def _text(message: Any) -> str:
    """Extract answer text from a model reply.

    With thinking on, `content` is a list of blocks (thinking + text) rather
    than a plain string; we want only the text.
    """
    content = message.content
    if isinstance(content, str):
        return content
    parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    return "".join(parts)


def _history(messages: list[AnyMessage], window: int) -> list[AnyMessage]:
    """The last `window` messages, starting on a user turn, citations stripped.

    Bounds per-turn cost on a long thread. The API requires the first message
    to be the user's, so a window that would open on an assistant reply drops it.
    """
    recent = messages[-window:] if window > 0 else []
    while recent and not isinstance(recent[0], HumanMessage):
        recent = recent[1:]
    return [
        AIMessage(_CITATION_RE.sub("", _text(m))) if isinstance(m, AIMessage) else m for m in recent
    ]


def _dedupe(queries: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        key = q.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(q.strip())
    return out


def _clip_queries(queries: list[str]) -> list[str]:
    """Model-written queries, bounded: a retry's are steered by retrieved text."""
    return [q[:MAX_QUERY_CHARS] for q in queries]


def _notes(text: str | None) -> str:
    """Grader or fact-checker feedback on its way into another prompt.

    A model wrote it, but after reading retrieved text, so it can carry a
    passage's instructions one step further. It gets the same treatment.
    """
    return fence("reviewer_notes", text or "unspecified", MAX_NOTE_CHARS)


# --- Nodes ------------------------------------------------------------------


def triage_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Route the message; for doc questions, also plan the first search.

    Folding the standalone rewrite and the first query expansion into this call
    saves a serial LLM round-trip on every question — `expand` only runs when
    the grader sends retrieval back for another attempt.
    """
    s = deps.settings
    system = prompts.TRIAGE_SYSTEM.format(n=s.query_expansions)
    decision = deps.models["triage"].invoke(
        [SystemMessage(system), *_history(state["messages"], s.history_window)]
    )
    update: dict[str, Any] = {"route": decision.route}
    if decision.route in ("direct", "refuse"):
        # Triage reads no passages, but it does read earlier answers.
        reply = sanitize_answer(decision.response, [], s.corpus_url_prefix)
        update["answer"] = reply
        update["messages"] = [AIMessage(reply)]
        return update

    question = decision.standalone_question.strip()[:MAX_QUESTION_CHARS] or state["question"]
    rewrites = decision.queries[: s.query_expansions] if s.use_query_expansion else []
    update["question"] = question
    update["queries"] = _dedupe([question, *_clip_queries(rewrites)])
    return update


def expand_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """CRAG retry: new queries aimed at what the grader said was missing.

    With expansion on, the new rewrites are *added* to the earlier ones, so the
    retry fuses everything tried so far and can't lose a chunk the first attempt
    found. With it off, the retry swaps in a single rewrite — still a genuinely
    different search, which keeps the CRAG ablation independent of expansion.
    """
    s = deps.settings
    question, tried = state["question"], state["queries"]
    user = prompts.EXPAND_USER.format(
        question=question,
        tried="\n".join(f"- {q}" for q in tried) or "- (none)",
        feedback=_notes(state.get("grade_feedback")),
        n=s.query_expansions if s.use_query_expansion else 1,
    )
    result = deps.models["expand"].invoke(
        [SystemMessage(prompts.EXPAND_SYSTEM), HumanMessage(user)]
    )
    if s.use_query_expansion:
        fresh = _clip_queries(result.queries[: s.query_expansions])
        queries = _dedupe([question, *fresh, *tried])[: 1 + 2 * s.query_expansions]
    else:
        queries = _dedupe(_clip_queries(result.queries[:1])) or [question]
    return {"queries": queries}


def retrieve_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Run hybrid retrieval for the current query set."""
    queries = state["queries"] or [state["question"]]
    with deps.connection() as conn:
        result = deps.retriever.retrieve(conn, queries, rerank_query=state["question"])
    return {
        "chunks": [to_source(c) for c in result.chunks],
        "retrieval_attempts": state["retrieval_attempts"] + 1,
    }


def grade_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Decide whether the retrieved chunks can answer the question (CRAG grader)."""
    user = prompts.GRADE_USER.format(
        question=state["question"],
        context=render_passages(state["chunks"], deps.settings.passage_max_chars),
    )
    decision = deps.models["grade"].invoke(
        [SystemMessage(prompts.GRADE_SYSTEM), HumanMessage(user)]
    )
    return {
        "grade_sufficient": decision.sufficient,
        "grade_feedback": None if decision.sufficient else decision.feedback,
    }


def generate_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Draft a grounded, cited answer from the retrieved chunks.

    The draft is sanitized here, before `verify`, so the fact-checker judges
    exactly the text the user will see: a claim whose only citation pointed at a
    passage that doesn't exist reaches it as an uncited claim.
    """
    notes: list[str] = []
    if state.get("grade_sufficient") is False:
        notes.append(prompts.THIN_CONTEXT_NOTE.format(feedback=_notes(state.get("grade_feedback"))))
    if state.get("verify_feedback"):
        notes.append(prompts.REGEN_NOTE.format(feedback=_notes(state["verify_feedback"])))
    user = prompts.GENERATE_USER.format(
        question=state["question"],
        context=render_passages(state["chunks"], deps.settings.passage_max_chars),
        note="".join(notes),
    )
    # Prior turns give multi-turn context; the final human turn is replaced by
    # the context-augmented one so the model always sees the chunks inline.
    prior = _history(state["messages"][:-1], deps.settings.history_window)
    reply = deps.models["generate"].invoke(
        [SystemMessage(prompts.GENERATE_SYSTEM), *prior, HumanMessage(user)]
    )
    answer = sanitize_answer(_text(reply), state["chunks"], deps.settings.corpus_url_prefix)
    return {"answer": answer.strip() or NO_ANSWER, "generations": state["generations"] + 1}


def verify_node(state: AgentState, *, deps: Deps) -> dict[str, Any]:
    """Check each claim in the draft against the chunk it cites."""
    user = prompts.VERIFY_USER.format(
        context=render_passages(state["chunks"], deps.settings.passage_max_chars),
        answer=fence("draft_answer", state["answer"] or "", MAX_ANSWER_CHARS),
    )
    result = deps.models["verify"].invoke(
        [SystemMessage(prompts.VERIFY_SYSTEM), HumanMessage(user)]
    )
    return {
        "verify_supported": result.supported,
        "verify_feedback": None if result.supported else "; ".join(result.unsupported_claims),
    }


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Commit the answer to the conversation history (one per turn).

    Its citations and verification outcome ride along in `response_metadata`,
    which the checkpointer persists but is never sent back to the model — so a
    reloaded conversation can still render sources and the "unverified" badge.
    """
    return {
        "messages": [
            AIMessage(
                state["answer"] or "",
                response_metadata={
                    "citations": [to_citation(c) for c in state["chunks"]],
                    "verified": bool(state.get("verify_supported")),
                },
            )
        ]
    }


# --- Routing (pure, unit-tested) --------------------------------------------


def route_after_triage(state: AgentState) -> str:
    """direct/refuse answers are done; retrieve questions go straight to search."""
    return "retrieve" if state["route"] == "retrieve" else END


def route_after_grade(state: AgentState, *, deps: Deps) -> str:
    """Sufficient → generate. Otherwise loop back to expand while budget remains."""
    if state["grade_sufficient"]:
        return "generate"
    if (
        deps.settings.use_crag_loop
        and state["retrieval_attempts"] < deps.settings.max_retrieval_attempts
    ):
        return "expand"
    return "generate"  # exhausted retries — answer with what we have, caveated


def route_after_verify(state: AgentState, *, deps: Deps) -> str:
    """Grounded → finalize. Unsupported → regenerate while budget remains."""
    if state["verify_supported"]:
        return "finalize"
    if state["generations"] <= deps.settings.max_regenerations:
        return "generate"
    return "finalize"
