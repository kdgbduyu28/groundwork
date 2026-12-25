"""API tests.

Two layers: the SSE translation in `_event_stream` is tested against a scripted
fake graph (deterministic, no network, no key), and a TestClient smoke exercises
the real lifespan — both pools, async checkpointer, graph build — against the
live DB (skipped when it's down; see conftest).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from groundwork.api.cancel import StopSwitch, TurnStopped
from groundwork.api.limits import MAX_BODY_BYTES
from groundwork.api.main import _event_stream, _message_text, app
from groundwork.api.schemas import ChatRequest, sse


class _FakeGraph:
    """A graph whose `astream` replays a scripted sequence of (mode, data) items."""

    def __init__(self, script: list[tuple[str, Any]]) -> None:
        self._script = script

    def astream(self, *args: Any, **kwargs: Any) -> Any:
        async def gen() -> Any:
            for item in self._script:
                yield item

        return gen()


class _BoomGraph:
    def astream(self, *args: Any, **kwargs: Any) -> Any:
        async def gen() -> Any:
            raise RuntimeError("secret dsn in here")
            yield  # unreachable, makes this an async generator

        return gen()


def _task(name: str, tid: str, result: dict[str, Any] | None = None) -> tuple[str, Any]:
    """A `tasks`-mode item: a start (no result given) or a finish."""
    if result is None:
        return ("tasks", {"id": tid, "name": name, "input": {}, "triggers": ()})
    return ("tasks", {"id": tid, "name": name, "error": None, "result": result, "interrupts": []})


def _events(graph: Any) -> list[tuple[str, dict[str, Any]]]:
    async def run() -> list[str]:
        return [frame async for frame in _event_stream(graph, "q", "thread-1")]

    parsed = []
    for frame in asyncio.run(run()):
        head, data = frame.strip().split("\n")
        parsed.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def _gen_chunk(content: Any) -> tuple[str, Any]:
    return ("messages", (SimpleNamespace(content=content), {"langgraph_node": "generate"}))


def test_sse_frame_format() -> None:
    assert sse("token", {"text": "hi"}) == 'event: token\ndata: {"text": "hi"}\n\n'


def test_message_text_handles_str_and_blocks() -> None:
    assert _message_text(SimpleNamespace(content="plain")) == "plain"
    blocks = [{"type": "thinking", "thinking": "…"}, {"type": "text", "text": "answer"}]
    assert _message_text(SimpleNamespace(content=blocks)) == "answer"


def test_event_stream_translates_a_full_turn() -> None:
    source = {"citation_url": "u#a", "title": "t"}
    script = [
        _task("triage", "1"),
        _task("triage", "1", {"route": "retrieve", "question": "Q?", "queries": ["Q?", "q2"]}),
        _task("retrieve", "2"),
        _task("retrieve", "2", {"chunks": [source], "retrieval_attempts": 1}),
        _task("grade", "3"),
        _task("grade", "3", {"grade_sufficient": True, "grade_feedback": None}),
        _task("generate", "4"),
        _gen_chunk([{"type": "thinking", "thinking": "Considering…"}]),
        _gen_chunk([{"type": "text", "text": "Hel"}]),
        _gen_chunk("lo"),
        # a chunk from another node must not leak into the answer stream
        ("messages", (SimpleNamespace(content="SKIP"), {"langgraph_node": "grade"})),
        _task("generate", "4", {"answer": "Hello", "generations": 1}),
        _task("verify", "5"),
        _task("verify", "5", {"verify_supported": True, "verify_feedback": None}),
        _task("finalize", "6"),
        _task("finalize", "6", {"messages": []}),
    ]
    events = _events(_FakeGraph(script))
    kinds = [k for k, _ in events]
    by_kind = {k: d for k, d in events}

    assert events[0] == ("meta", {"thread_id": "thread-1"})
    assert by_kind["route"] == {"route": "retrieve", "question": "Q?", "queries": ["Q?", "q2"]}
    assert by_kind["sources"] == {"sources": [source], "attempt": 1}
    assert by_kind["grade"] == {"sufficient": True, "feedback": None}
    assert by_kind["thinking"] == {"text": "Considering…"}
    assert [d["text"] for k, d in events if k == "token"] == ["Hel", "lo"]
    assert by_kind["answer"] == {"answer": "Hello"}
    assert by_kind["verify"] == {"supported": True, "feedback": None}
    assert kinds.count("node_start") == kinds.count("node_end") == 6
    assert all(isinstance(d["ms"], int) for k, d in events if k == "node_end")
    assert events[-1] == ("done", {"thread_id": "thread-1", "route": "retrieve", "verified": True})
    assert "SKIP" not in json.dumps(events)


def test_event_stream_reports_errors_without_leaking_them() -> None:
    events = _events(_BoomGraph())
    assert events[-1][0] == "error"
    assert "secret" not in events[-1][1]["message"]
    assert "done" not in [k for k, _ in events]  # the stream ends on the error


def test_failed_node_does_not_leak_its_error() -> None:
    failed = ("tasks", {"id": "1", "name": "retrieve", "error": "secret dsn", "result": None})
    events = _events(_FakeGraph([_task("retrieve", "1"), failed]))
    assert next(d for k, d in events if k == "node_end")["error"] == "failed"
    assert "secret" not in json.dumps(events)


class _HangingGraph:
    """Starts one node, then never finishes. Records when it is torn down."""

    def __init__(self) -> None:
        self.closed = asyncio.Event()
        self.config: dict[str, Any] = {}

    def astream(self, _input: Any, config: dict[str, Any], **kwargs: Any) -> Any:
        self.config = config

        async def gen() -> Any:
            try:
                yield _task("triage", "1")
                await asyncio.Event().wait()
            finally:
                self.closed.set()

        return gen()


def test_closing_the_stream_stops_the_turn_and_frees_the_thread() -> None:
    async def run() -> None:
        graph = _HangingGraph()
        stream = _event_stream(graph, "q", "thread-stop")
        assert (await anext(stream)).startswith("event: meta")
        assert (await anext(stream)).startswith("event: node_start")
        await stream.aclose()

        await asyncio.wait_for(graph.closed.wait(), 5)
        with pytest.raises(TurnStopped):  # a model call in flight is told, too
            graph.config["callbacks"][0].on_llm_new_token("x")

        # The conversation isn't left locked for the next question.
        again = _event_stream(_FakeGraph([]), "q", "thread-stop", timeout=5)
        assert "event: done" in "".join([frame async for frame in again])

    asyncio.run(run())


def test_cancelling_the_request_stops_the_turn() -> None:
    async def run() -> None:
        graph = _HangingGraph()
        seen: list[str] = []

        async def consume() -> None:
            async for frame in _event_stream(graph, "q", "thread-cancel"):
                seen.append(frame)

        task = asyncio.create_task(consume())
        while len(seen) < 2:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(graph.closed.wait(), 5)
        assert not any("event: error" in frame for frame in seen)

    asyncio.run(run())


def test_a_quiet_turn_sends_pings_then_times_out() -> None:
    async def run() -> list[str]:
        graph = _HangingGraph()
        stream = _event_stream(graph, "q", "thread-slow", timeout=0.3, heartbeat=0.05)
        frames = [frame async for frame in stream]
        await asyncio.wait_for(graph.closed.wait(), 5)
        return frames

    frames = asyncio.run(run())
    assert ": ping\n\n" in frames
    assert frames[-1].startswith("event: error")
    assert "too long" in frames[-1]


def test_stop_switch_ends_a_model_call() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage("one two three four")] * 2))
    switch = StopSwitch()
    received = []
    with pytest.raises(TurnStopped):
        for chunk in model.stream("q", config={"callbacks": [switch]}):
            received.append(chunk)
            switch.stop()
    assert len(received) == 1
    with pytest.raises(TurnStopped):  # and no further call starts
        model.invoke("q", config={"callbacks": [switch]})


def test_question_is_trimmed_and_control_characters_dropped() -> None:
    assert ChatRequest(question="  how\x00 does\r\nit work? \n").question == "how does\nit work?"
    for blank in ("", "   \n", "\x00"):
        with pytest.raises(ValidationError):
            ChatRequest(question=blank)


def test_requests_are_refused_before_reaching_the_agent() -> None:
    # No lifespan: there is no graph or database for these to reach.
    client = TestClient(app)
    oversized = b'{"question": "' + b"x" * MAX_BODY_BYTES + b'"}'
    json_type = {"content-type": "application/json"}

    assert client.post("/chat", content=oversized, headers=json_type).status_code == 413
    chunked = client.post("/chat", content=iter([oversized]), headers=json_type)
    assert chunked.status_code == 413  # no content-length to go by
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    assert client.get("/history/not%20an%20id").status_code == 422


@pytest.fixture
def client(db_url: str) -> Any:
    with TestClient(app) as c:
        yield c


def test_health_reports_db_and_key(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["database"] is True
    assert isinstance(body["chunks"], int)
    assert body["api_key"] is True  # the dummy key from conftest
    assert body["models"] == "lazy"  # warmup is off in tests


def test_chat_validates_input(client: TestClient) -> None:
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/chat", json={"question": "q", "thread_id": "../etc"}).status_code == 422


def test_history_of_unknown_thread_is_empty(client: TestClient) -> None:
    body = client.get("/history/no-such-thread-xyz").json()
    assert body == {"thread_id": "no-such-thread-xyz", "messages": []}


def test_spend_guard_windows_and_daily_cap() -> None:
    from groundwork.api.limits import SpendGuard

    now = [0.0]
    guard = SpendGuard(per_minute=2, per_day=3, clock=lambda: now[0], today=lambda: "d1")
    assert guard.check("a") is None
    assert guard.check("a") is None
    assert guard.check("a") is not None  # third in the same minute
    assert guard.check("b") is None  # other clients unaffected; day total now 3
    now[0] = 61.0
    assert guard.check("a") is not None  # window reset, but the daily cap is spent
    rolled = SpendGuard(per_minute=0, per_day=1, today=lambda: "d2")
    assert rolled.check("a") is None and rolled.check("a") is not None


def test_spend_guard_off_by_default() -> None:
    from groundwork.api.limits import SpendGuard

    guard = SpendGuard(per_minute=0, per_day=0)
    assert all(guard.check("a") is None for _ in range(100))
