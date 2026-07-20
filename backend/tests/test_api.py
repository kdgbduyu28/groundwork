"""API tests.

Two layers: the SSE translation in `_event_stream` is tested against a scripted
fake graph (deterministic, no network, no key), and a TestClient smoke exercises
the real lifespan — pool, async checkpointer, graph build — against the live DB.

A dummy key is set before importing the app so `build_agent` (which constructs
ChatAnthropic clients) succeeds at startup; no request here actually calls Claude.
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")

from fastapi.testclient import TestClient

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
            raise RuntimeError("boom")
            yield  # unreachable, makes this an async generator

        return gen()


def _collect(graph: Any) -> str:
    async def run() -> list[str]:
        return [frame async for frame in _event_stream(graph, ChatRequest(question="q"))]

    return "".join(asyncio.run(run()))


def test_sse_frame_format() -> None:
    assert sse("token", {"text": "hi"}) == 'event: token\ndata: {"text": "hi"}\n\n'


def test_message_text_handles_str_and_blocks() -> None:
    assert _message_text(SimpleNamespace(content="plain")) == "plain"
    blocks = [{"type": "thinking", "thinking": "…"}, {"type": "text", "text": "answer"}]
    assert _message_text(SimpleNamespace(content=blocks)) == "answer"


def test_event_stream_translates_graph_events() -> None:
    script = [
        ("updates", {"triage": {"route": "retrieve"}}),
        ("updates", {"retrieve": {"chunks": [{"citation_url": "u", "title": "t"}]}}),
        ("messages", (SimpleNamespace(content="Hel"), {"langgraph_node": "generate"})),
        ("messages", (SimpleNamespace(content="lo"), {"langgraph_node": "generate"})),
        # a chunk from another node must not leak into the answer stream
        ("messages", (SimpleNamespace(content="SKIP"), {"langgraph_node": "grade"})),
        ("updates", {"generate": {"answer": "Hello"}}),
        ("updates", {"finalize": {}}),
    ]
    text = _collect(_FakeGraph(script))

    assert "event: route" in text and '"route": "retrieve"' in text
    assert "event: sources" in text and '"citation_url": "u"' in text
    assert text.count("event: token") == 2  # Hel, lo — not the grade chunk
    assert "SKIP" not in text
    assert "event: answer" in text and '"answer": "Hello"' in text
    assert text.count("event: node") == 4  # triage, retrieve, generate, finalize
    assert text.rstrip().endswith("event: done\ndata: {}")


def test_event_stream_reports_errors() -> None:
    text = _collect(_BoomGraph())
    assert "event: error" in text and "boom" in text
    assert "event: done" not in text  # the stream ends on the error


def test_health_reports_db_and_key() -> None:
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["ok"] is True
    assert body["database"] is True
    assert isinstance(body["chunks"], int)
    assert body["api_key"] is True  # the dummy key set above


def test_chat_rejects_empty_question() -> None:
    with TestClient(app) as client:
        assert client.post("/chat", json={"question": ""}).status_code == 422


def test_history_of_unknown_thread_is_empty() -> None:
    with TestClient(app) as client:
        body = client.get("/history/no-such-thread-xyz").json()
    assert body == {"thread_id": "no-such-thread-xyz", "messages": []}
