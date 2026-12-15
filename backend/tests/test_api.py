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

from groundwork.api.main import _event_stream, _message_text, app
from groundwork.api.schemas import sse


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
