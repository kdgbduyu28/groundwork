"""The agent end to end, with scripted models and a fake retriever.

No API key, no database: every model is a stub that replays canned decisions
and records what it was sent, and the graph runs over an in-memory
checkpointer. This exercises what the pure routing tests can't — that state
flows correctly through both cycles, across turns, and into the history.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from groundwork.agent import build_agent, initial_state
from groundwork.agent.models import ExpandedQueries, GradeDecision, TriageDecision, VerifyResult
from groundwork.agent.nodes import _history
from groundwork.config import Settings
from groundwork.retrieval.types import RetrievalResult, RetrievedChunk


class Scripted:
    """A model stub: returns the scripted replies in order, records each input."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append(messages)
        return self.replies.pop(0)


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str | None]] = []

    def retrieve(
        self, conn: Any, queries: list[str], rerank_query: str | None = None
    ) -> RetrievalResult:
        self.calls.append((queries, rerank_query))
        n = len(self.calls)
        chunk = RetrievedChunk(
            chunk_id=n,
            content=f"chunk from attempt {n}",
            heading_path=["Persistence", "Checkpointers"],
            anchor="checkpointers",
            url="https://docs.langchain.com/oss/python/langgraph/persistence",
            title="Persistence",
            rrf_score=0.1,
        )
        return RetrievalResult(
            [chunk], dense_count=1, lexical_count=0, fused_count=1, reranked=False
        )


def _agent(models: dict[str, Any], **overrides: Any) -> tuple[Any, FakeRetriever]:
    retriever = FakeRetriever()
    graph = build_agent(
        Settings(anthropic_api_key="test", **overrides),
        InMemorySaver(),
        retriever=retriever,  # type: ignore[arg-type]
        connect=lambda: nullcontext(None),  # type: ignore[arg-type,return-value]
        models=models,
    )
    return graph, retriever


def _run(graph: Any, question: str, thread: str = "t") -> tuple[dict[str, Any], list[str]]:
    config = {"configurable": {"thread_id": thread}}
    trace = [n for u in graph.stream(initial_state(question), config) for n in u]
    return graph.get_state(config).values, trace


def _msg(text: str) -> AIMessage:
    return AIMessage(text)


def test_happy_path_uses_triage_queries_and_skips_expand() -> None:
    models = {
        "triage": Scripted(
            TriageDecision(
                route="retrieve",
                standalone_question="How do checkpointers work?",
                queries=["checkpointer persistence", "BaseCheckpointSaver"],
            )
        ),
        "expand": Scripted(),
        "grade": Scripted(GradeDecision(sufficient=True)),
        "generate": Scripted(_msg("They persist state [1].")),
        "verify": Scripted(VerifyResult(supported=True)),
    }
    graph, retriever = _agent(models)
    state, trace = _run(graph, "how do checkpointers work")

    assert trace == ["triage", "retrieve", "grade", "generate", "verify", "finalize"]
    queries, rerank_query = retriever.calls[0]
    assert queries == [
        "How do checkpointers work?",
        "checkpointer persistence",
        "BaseCheckpointSaver",
    ]
    assert rerank_query == "How do checkpointers work?"
    final = state["messages"][-1]
    assert final.content == "They persist state [1]."
    assert final.response_metadata["verified"] is True
    assert final.response_metadata["citations"][0]["citation_url"].endswith("#checkpointers")


def test_crag_retry_accumulates_queries_and_caveats_when_exhausted() -> None:
    models = {
        "triage": Scripted(
            TriageDecision(route="retrieve", standalone_question="Q", queries=["a"])
        ),
        "expand": Scripted(ExpandedQueries(queries=["b", "c"])),
        "grade": Scripted(
            GradeDecision(sufficient=False, feedback="no API details"),
            GradeDecision(sufficient=False, feedback="still thin"),
        ),
        "generate": Scripted(_msg("Partial answer [1].")),
        "verify": Scripted(VerifyResult(supported=True)),
    }
    graph, retriever = _agent(models)
    _, trace = _run(graph, "q")

    assert trace == [
        "triage", "retrieve", "grade", "expand", "retrieve", "grade",
        "generate", "verify", "finalize",
    ]  # fmt: skip
    # The retry keeps the first attempt's queries alongside the new ones.
    assert retriever.calls[1][0] == ["Q", "b", "c", "a"]
    # The grader's feedback reaches the expand prompt...
    assert "no API details" in models["expand"].calls[0][-1].content
    # ...and, with retries exhausted, generate is told the context is thin.
    assert "still thin" in models["generate"].calls[0][-1].content


def test_crag_retry_without_expansion_swaps_in_one_rewrite() -> None:
    models = {
        "triage": Scripted(
            TriageDecision(route="retrieve", standalone_question="Q", queries=["a"])
        ),
        "expand": Scripted(ExpandedQueries(queries=["b"])),
        "grade": Scripted(
            GradeDecision(sufficient=False, feedback="x"), GradeDecision(sufficient=True)
        ),
        "generate": Scripted(_msg("A [1].")),
        "verify": Scripted(VerifyResult(supported=True)),
    }
    graph, retriever = _agent(models, use_query_expansion=False)
    _run(graph, "q")
    assert retriever.calls[0][0] == ["Q"]  # triage's rewrites ignored
    assert retriever.calls[1] == (["b"], "Q")  # a different search, still reranked on Q


def test_unsupported_draft_is_regenerated_once_then_marked_unverified() -> None:
    models = {
        "triage": Scripted(TriageDecision(route="retrieve", standalone_question="Q")),
        "expand": Scripted(),
        "grade": Scripted(GradeDecision(sufficient=True)),
        "generate": Scripted(_msg("Draft one [1]."), _msg("Draft two [1].")),
        "verify": Scripted(
            VerifyResult(supported=False, unsupported_claims=["claim X"]),
            VerifyResult(supported=False, unsupported_claims=["claim Y"]),
        ),
    }
    graph, _ = _agent(models)
    state, trace = _run(graph, "q")

    assert trace.count("generate") == 2
    assert "claim X" in models["generate"].calls[1][-1].content
    final = state["messages"][-1]
    assert final.content == "Draft two [1]."
    assert final.response_metadata["verified"] is False


def test_direct_route_answers_without_retrieval() -> None:
    models = {"triage": Scripted(TriageDecision(route="direct", response="Hi!"))}
    graph, retriever = _agent(models)
    state, trace = _run(graph, "hello")
    assert trace == ["triage"]
    assert retriever.calls == []
    assert state["messages"][-1].content == "Hi!"


def test_follow_up_turn_sees_history_without_stale_citations() -> None:
    def turn_models(standalone: str, answer: str) -> dict[str, Any]:
        return {
            "triage": Scripted(TriageDecision(route="retrieve", standalone_question=standalone)),
            "expand": Scripted(),
            "grade": Scripted(GradeDecision(sufficient=True)),
            "generate": Scripted(_msg(answer)),
            "verify": Scripted(VerifyResult(supported=True)),
        }

    models = turn_models("What is a checkpointer?", "It saves state [1].")
    graph, _ = _agent(models)  # the graph holds this same dict, so it can be re-scripted
    _run(graph, "what is a checkpointer?", thread="conv")

    second = turn_models("Does AsyncPostgresSaver support async?", "Yes [1].")
    models.update(second)
    state, _ = _run(graph, "does the postgres one do async?", thread="conv")

    triage_input = second["triage"].calls[0]
    assert [type(m) for m in triage_input[1:]] == [HumanMessage, AIMessage, HumanMessage]
    assert triage_input[2].content == "It saves state."  # [1] stripped from the old answer
    assert state["question"] == "Does AsyncPostgresSaver support async?"
    assert len(state["messages"]) == 4


def test_history_window_always_opens_on_a_user_turn() -> None:
    msgs = [HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2"), AIMessage("a2 [3]")]
    window = _history(msgs, 3)  # would start on "a1"
    assert [m.content for m in window] == ["q2", "a2"]
