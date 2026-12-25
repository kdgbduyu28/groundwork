"""The agent's shared state, and the source-chunk shape it carries.

Retrieved chunks are stored in state as plain ``Source`` dicts, not as the
``RetrievedChunk`` dataclass. State is checkpointed to Postgres after every
super-step, and the checkpoint serializer handles JSON-native values cleanly —
keeping the retrieval payload as dicts sidesteps any dataclass round-trip
question and keeps a resumed conversation byte-for-byte reproducible.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from groundwork.retrieval.types import RetrievedChunk

Route = Literal["retrieve", "direct", "refuse"]


class Source(TypedDict):
    """A retrieved chunk as the agent carries it: citation-ready and serializable."""

    chunk_id: int
    content: str
    title: str
    url: str
    anchor: str | None
    heading_path: list[str]
    citation_url: str
    score: float


class Citation(TypedDict):
    """What a finished answer keeps about each source: enough to render and
    link the ``[n]`` markers when a conversation is reloaded, without the text."""

    title: str
    heading_path: list[str]
    citation_url: str


class AgentState(TypedDict):
    """State threaded through the graph and persisted per conversation.

    ``messages`` accumulates across turns (that's what makes the agent
    multi-turn); everything else is per-turn scratch that the caller resets on
    each invocation and the nodes overwrite as they run.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    # The user's message as typed, until triage replaces it with a standalone
    # rewrite ("what about the async one?" → "How do I use AsyncPostgresSaver?")
    # that every later node searches, grades and answers against.
    question: str
    # triage
    route: Route | None
    # expansion + retrieval
    queries: list[str]
    chunks: list[Source]
    retrieval_attempts: int
    grade_feedback: str | None
    grade_sufficient: bool | None
    # generation + verification
    answer: str | None
    generations: int
    verify_feedback: str | None
    verify_supported: bool | None


def initial_state(question: str) -> dict[str, Any]:
    """A fresh per-turn input: the new question plus reset scratch fields.

    The caller passes this to the graph each turn; the checkpointer supplies the
    persisted ``messages`` history, and ``add_messages`` merges the new question
    in. Every other field is overwritten here so a follow-up turn never inherits
    the previous turn's chunks, route, or counters.
    """
    return {
        "messages": [HumanMessage(question)],
        "question": question,
        "route": None,
        "queries": [],
        "chunks": [],
        "retrieval_attempts": 0,
        "grade_feedback": None,
        "grade_sufficient": None,
        "answer": None,
        "generations": 0,
        "verify_feedback": None,
        "verify_supported": None,
    }


def to_source(chunk: RetrievedChunk) -> Source:
    """Project a retriever result down to the serializable state shape."""
    return Source(
        chunk_id=chunk.chunk_id,
        content=chunk.content,
        title=chunk.title,
        url=chunk.url,
        anchor=chunk.anchor,
        heading_path=chunk.heading_path,
        citation_url=chunk.citation_url,
        score=chunk.score,
    )


def to_citation(source: Source) -> Citation:
    return Citation(
        title=source["title"],
        heading_path=source["heading_path"],
        citation_url=source["citation_url"],
    )


def format_sources(sources: list[Source]) -> str:
    """Render chunks as a plain numbered context block.

    Used by the eval judge, whose input stays as it is so scores remain
    comparable. The agent's own prompts use ``untrusted.render_passages``, which
    numbers the chunks the same way but delimits them.

    The heading trail already starts with the page's H1, so it doubles as the
    title; the bare title is only the fallback for a chunk with no headings.
    """
    blocks: list[str] = []
    for i, s in enumerate(sources, start=1):
        trail = " > ".join(s["heading_path"]) or s["title"]
        blocks.append(f"[{i}] {trail}\n{s['content']}")
    return "\n\n".join(blocks) if blocks else "(no chunks retrieved)"
