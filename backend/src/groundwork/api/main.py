"""FastAPI surface for the agent: one streaming chat endpoint, plus health and
history.

The agent runs as a compiled LangGraph graph over an async Postgres checkpointer.
Two connection pools are opened once in the lifespan and shared across
requests: an async one for the checkpointer (autocommit, dict rows — what
langgraph requires) and a sync one for retrieval, which runs inside the graph's
worker threads with the pgvector adapters registered on each connection.

``POST /chat`` streams the run as Server-Sent Events (wire format in
``schemas``) so the frontend can animate the graph trace live and render the
answer token-by-token; ``GET /history/{thread_id}`` replays a conversation from
the checkpointer, citations included, so a reloaded page can rehydrate.

Sync graph nodes (they call ``ChatAnthropic.invoke`` and psycopg synchronously)
run fine under ``astream`` — LangGraph executes them in a worker thread and
awaits the async checkpointer between super-steps.

A turn ends early when the browser goes away or the time limit passes: the graph
task is cancelled, so no further node starts, and a `StopSwitch` ends the model
call already in flight.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
import weakref
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import psycopg
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool
from starlette.types import Receive, Scope, Send

from groundwork.agent import build_agent, initial_state
from groundwork.agent.models import build_models
from groundwork.api.cancel import StopSwitch
from groundwork.api.limits import BodyLimit, SpendGuard
from groundwork.api.schemas import THREAD_ID_PATTERN, ChatRequest, sse
from groundwork.config import get_settings
from groundwork.retrieval import HybridRetriever

log = logging.getLogger("groundwork.api")


def _blocks_text(content: Any, block_type: str, key: str) -> str:
    """Concatenate one kind of content block (text, thinking) from a message."""
    if isinstance(content, str):
        return content if block_type == "text" else ""
    return "".join(
        b.get(key, "") for b in content if isinstance(b, dict) and b.get("type") == block_type
    )


def _message_text(message: Any) -> str:
    """Answer text from a message or streamed chunk (thinking blocks dropped)."""
    return _blocks_text(message.content, "text", "text")


def _configure_retrieval_conn(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.commit()  # the type lookup opened a transaction; the pool wants it idle


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open both pools, build the graph once, warm the models; tear down on exit."""
    settings = get_settings()
    checkpoint_pool = AsyncConnectionPool(
        settings.database_url,
        max_size=10,
        open=False,
        # langgraph's Postgres checkpointer requires autocommit + dict rows and
        # does its own statement management, so prepared statements are disabled.
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    retrieval_pool = ConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=8,
        open=False,
        configure=_configure_retrieval_conn,
    )
    await checkpoint_pool.open()
    retrieval_pool.open(wait=False)
    # The dict-row factory is set at runtime via kwargs; the pool's generic type
    # param can't reflect that, so the saver's dict-connection expectation needs
    # a nudge past the type checker.
    saver = AsyncPostgresSaver(checkpoint_pool)  # type: ignore[arg-type]
    await saver.setup()  # idempotent; creates the checkpoint tables if absent

    retriever = HybridRetriever(settings)
    app.state.settings = settings
    app.state.guard = SpendGuard(settings.rate_limit_per_minute, settings.daily_question_cap)
    app.state.pool = checkpoint_pool
    app.state.graph = build_agent(
        settings,
        saver,
        retriever=retriever,
        connect=retrieval_pool.connection,
        models=build_models(settings, timeout=settings.turn_timeout_seconds),
    )
    # Loading the ONNX models takes seconds (minutes on a first download); do it
    # now, off the event loop, so the first question doesn't pay for it. Health
    # stays answerable meanwhile, and reports when the models are ready.
    app.state.warmup = (
        asyncio.create_task(asyncio.to_thread(retriever.warmup)) if settings.warmup_models else None
    )
    try:
        yield
    finally:
        retrieval_pool.close()
        await checkpoint_pool.close()


app = FastAPI(
    title="Groundwork", summary="Citation-verified RAG over the LangGraph docs.", lifespan=lifespan
)
app.add_middleware(BodyLimit)
app.add_middleware(  # added last, so it is outermost: refusals carry CORS headers too
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _warmup_state(task: asyncio.Task[None] | None) -> str:
    if task is None:
        return "lazy"
    if not task.done():
        return "loading"
    return "failed" if task.exception() else "ready"


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Config + database reachability, for load balancers and the frontend."""
    state = request.app.state
    try:
        async with state.pool.connection(timeout=5) as conn:
            cur = await conn.execute("SELECT count(*) AS n FROM chunks")
            row = await cur.fetchone()
        probe: dict[str, Any] = {"database": True, "chunks": int(row["n"]) if row else 0}
    except Exception:  # health reports, never raises
        log.warning("health check: database unreachable", exc_info=True)
        probe = {"database": False}
    return {
        "ok": probe["database"],
        "api_key": bool(state.settings.anthropic_api_key),
        "models": _warmup_state(state.warmup),
        **probe,
    }


# One turn at a time per conversation: two concurrent runs on a thread would
# interleave their checkpoint writes. Weak values, so idle threads cost nothing.
_thread_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


def _thread_lock(thread_id: str) -> asyncio.Lock:
    lock = _thread_locks.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _thread_locks[thread_id] = lock
    return lock


def _domain_events(node: str, result: dict[str, Any], attempt: int) -> list[str]:
    """What a finished node's state update means to the UI, as SSE frames."""
    frames: list[str] = []
    if node == "triage":
        frames.append(
            sse(
                "route",
                {
                    "route": result.get("route"),
                    "question": result.get("question"),
                    "queries": result.get("queries", []),
                },
            )
        )
        if result.get("answer"):
            frames.append(sse("answer", {"answer": result["answer"]}))
    elif node == "retrieve":
        frames.append(sse("sources", {"sources": result.get("chunks", []), "attempt": attempt}))
    elif node == "grade":
        frames.append(
            sse(
                "grade",
                {
                    "sufficient": result.get("grade_sufficient"),
                    "feedback": result.get("grade_feedback"),
                },
            )
        )
    elif node == "generate" and result.get("answer"):
        frames.append(sse("answer", {"answer": result["answer"]}))
    elif node == "verify":
        frames.append(
            sse(
                "verify",
                {
                    "supported": result.get("verify_supported"),
                    "feedback": result.get("verify_feedback"),
                },
            )
        )
    return frames


class _TurnTimeout(Exception):  # noqa: N818
    """The turn used up its time limit."""


@dataclass
class _End:
    """Last item of a turn: how the graph run finished."""

    error: Exception | None = None


# Tasks still running or unwinding. asyncio itself only keeps weak references.
_producers: set[asyncio.Task[None]] = set()


async def _run_graph(
    graph: Any, question: str, config: dict[str, Any], lock: asyncio.Lock, out: asyncio.Queue[Any]
) -> None:
    """Run one turn, putting the graph's stream items on `out`, then an `_End`.

    Runs in its own task and holds the thread lock itself, so the lock is only
    released once a cancelled run has really finished unwinding.
    """
    try:
        async with lock:
            stream = graph.astream(
                initial_state(question), config, stream_mode=["tasks", "messages"]
            )
            async with aclosing(stream):
                async for item in stream:
                    await out.put(item)
    except Exception as exc:
        await out.put(_End(exc))
    else:
        await out.put(_End())


async def _turn_items(
    graph: Any, question: str, thread_id: str, *, timeout: float, heartbeat: float
) -> AsyncGenerator[Any]:
    """The turn's ``(mode, data)`` items as they arrive, or None after `heartbeat`
    quiet seconds. Closing this generator, for any reason, stops the turn."""
    switch = StopSwitch()
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [switch]}
    out: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    producer = asyncio.create_task(
        _run_graph(graph, question, config, _thread_lock(thread_id), out)
    )
    _producers.add(producer)
    producer.add_done_callback(_producers.discard)
    clock = asyncio.get_running_loop().time
    deadline = clock() + timeout
    try:
        while True:
            remaining = deadline - clock()
            if remaining <= 0:
                raise _TurnTimeout
            try:
                item = await asyncio.wait_for(out.get(), min(heartbeat, remaining))
            except TimeoutError:
                yield None
                continue
            if isinstance(item, _End):
                if item.error:
                    raise item.error
                return
            yield item
    finally:
        # No awaits here: this also runs while the request is being cancelled.
        switch.stop()
        producer.cancel()


async def _event_stream(
    graph: Any,
    question: str,
    thread_id: str,
    *,
    timeout: float = 180.0,
    heartbeat: float = 15.0,
) -> AsyncGenerator[str]:
    """Translate the graph's async event stream into SSE frames.

    ``tasks`` mode yields each node's start (``input`` key) and finish
    (``result`` key) — the finish carries the node's state update, so it drives
    both the trace timing and the domain events. ``messages`` mode yields the
    ``generate`` node's tokens as they stream.
    """
    yield sse("meta", {"thread_id": thread_id})
    started: dict[str, float] = {}
    route: str | None = None
    verified = False
    attempts = 0
    try:
        turn = _turn_items(graph, question, thread_id, timeout=timeout, heartbeat=heartbeat)
        async with aclosing(turn):
            async for item in turn:
                if item is None:
                    yield ": ping\n\n"
                    continue
                mode, data = item
                if mode == "messages":
                    chunk, meta = data
                    if meta.get("langgraph_node") != "generate":
                        continue
                    thinking = _blocks_text(chunk.content, "thinking", "thinking")
                    if thinking:
                        yield sse("thinking", {"text": thinking})
                    text = _message_text(chunk)
                    if text:
                        yield sse("token", {"text": text})
                    continue

                node, task_id = data["name"], data["id"]
                if "input" in data:  # task started
                    started[task_id] = time.perf_counter()
                    yield sse("node_start", {"node": node, "id": task_id})
                    continue

                ms = round((time.perf_counter() - started.pop(task_id, time.perf_counter())) * 1000)
                # The reason can hold a DSN or a provider's reply; the log has it.
                error = "failed" if data.get("error") else None
                yield sse("node_end", {"node": node, "id": task_id, "ms": ms, "error": error})
                result = data.get("result") or {}
                if not isinstance(result, dict):
                    continue
                if node == "triage":
                    route = result.get("route")
                elif node == "retrieve":
                    attempts += 1
                elif node == "verify":
                    verified = bool(result.get("verify_supported"))
                for frame in _domain_events(node, result, attempts):
                    yield frame
        yield sse("done", {"thread_id": thread_id, "route": route, "verified": verified})
    except _TurnTimeout:
        log.warning("chat turn timed out after %.0fs (thread %s)", timeout, thread_id)
        yield sse("error", {"message": "That took too long, so it was stopped. Please retry."})
    except Exception:  # surface failures to the client, then end the stream
        log.exception("chat turn failed (thread %s)", thread_id)
        yield sse("error", {"message": "The agent hit an error answering that. Please retry."})


class _TurnResponse(StreamingResponse):
    """Closes its generator when the response ends, however it ends.

    On a disconnect Starlette either cancels the response or fails the next send,
    depending on the server. The second leaves the generator suspended at a
    `yield` until it is garbage collected, with the turn still running.
    """

    def __init__(self, turn: AsyncGenerator[str], **kwargs: Any) -> None:
        super().__init__(turn, **kwargs)
        self._turn = turn

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self._turn):
            await super().__call__(scope, receive, send)


@app.post("/chat")
async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
    """Stream one agent turn as Server-Sent Events."""
    # Behind a proxy, run uvicorn with --proxy-headers so this is the visitor,
    # not the load balancer (the Dockerfile does).
    client = request.client.host if request.client else "unknown"
    refused = request.app.state.guard.check(client)
    if refused:
        raise HTTPException(status_code=429, detail=refused)
    thread_id = body.thread_id or uuid.uuid4().hex
    settings = request.app.state.settings
    return _TurnResponse(
        _event_stream(
            request.app.state.graph,
            body.question,
            thread_id,
            timeout=settings.turn_timeout_seconds,
            heartbeat=settings.stream_heartbeat_seconds,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history/{thread_id}")
async def history(
    request: Request, thread_id: Annotated[str, Path(pattern=THREAD_ID_PATTERN)]
) -> dict[str, Any]:
    """Replay a conversation from the checkpointer as role/content turns.

    Assistant turns carry the ``citations`` and ``verified`` flag the finalize
    node stored, so the UI can re-render sources for every past answer.
    """
    graph = request.app.state.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = snapshot.values.get("messages", []) if snapshot.values else []
    turns: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append({"role": "user", "content": _message_text(m)})
        elif isinstance(m, AIMessage):
            meta = m.response_metadata or {}
            turns.append(
                {
                    "role": "assistant",
                    "content": _message_text(m),
                    "citations": meta.get("citations", []),
                    "verified": meta.get("verified"),
                }
            )
    return {"thread_id": thread_id, "messages": turns}
