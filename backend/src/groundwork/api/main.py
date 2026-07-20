"""FastAPI surface for the agent: one streaming chat endpoint, plus health and
history.

The agent runs as a compiled LangGraph graph over an async Postgres checkpointer
backed by a connection pool (opened once in the lifespan, shared across
requests). ``POST /chat`` streams the run as Server-Sent Events so the frontend
can render the graph trace live and the answer token-by-token; ``GET
/history/{thread_id}`` replays a conversation from the checkpointer so a
reloaded page can rehydrate.

Sync graph nodes (they call ``ChatAnthropic.invoke`` and psycopg synchronously)
run fine under ``astream`` — LangGraph executes them in a worker thread and
awaits the async checkpointer between super-steps.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from groundwork.agent import build_agent, initial_state
from groundwork.api.schemas import ChatRequest, sse
from groundwork.config import Settings, get_settings


def _message_text(message: Any) -> str:
    """Answer text from a message or streamed chunk (thinking blocks dropped)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the checkpointer pool and build the graph once, tear down on exit."""
    settings = get_settings()
    pool = AsyncConnectionPool(
        settings.database_url,
        max_size=10,
        open=False,
        # langgraph's Postgres checkpointer requires autocommit + dict rows and
        # does its own statement management, so prepared statements are disabled.
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    await pool.open()
    # The dict-row factory is set at runtime via kwargs; the pool's generic type
    # param can't reflect that, so the saver's dict-connection expectation needs
    # a nudge past the type checker.
    saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    await saver.setup()  # idempotent; creates the checkpoint tables if absent

    app.state.settings = settings
    app.state.graph = build_agent(settings, saver)
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(
    title="Groundwork", summary="Citation-verified RAG over the LangGraph docs.", lifespan=lifespan
)


def _add_cors(app: FastAPI, settings: Settings) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


_add_cors(app, get_settings())


@app.get("/health")
async def health() -> dict[str, Any]:
    """Config + database reachability, for load balancers and the dev frontend."""
    settings: Settings = app.state.settings if hasattr(app.state, "settings") else get_settings()

    def _db_probe() -> dict[str, Any]:
        try:
            with (
                psycopg.connect(settings.database_url, connect_timeout=5) as conn,
                conn.cursor() as cur,
            ):
                cur.execute("SELECT count(*) FROM chunks")
                row = cur.fetchone()
                return {"database": True, "chunks": int(row[0]) if row else 0}
        except Exception as exc:  # health reports, never raises
            return {"database": False, "error": str(exc)}

    probe = await asyncio.to_thread(_db_probe)
    return {"ok": probe["database"], "api_key": bool(settings.anthropic_api_key), **probe}


async def _event_stream(graph: Any, req: ChatRequest) -> AsyncIterator[str]:
    """Translate the graph's async event stream into SSE frames."""
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        async for mode, data in graph.astream(
            initial_state(req.question), config, stream_mode=["updates", "messages"]
        ):
            if mode == "messages":
                chunk, meta = data
                if meta.get("langgraph_node") == "generate":
                    text = _message_text(chunk)
                    if text:
                        yield sse("token", {"text": text})
            else:  # "updates" — one node's partial state
                for node, update in data.items():
                    yield sse("node", {"node": node})
                    if update.get("route"):
                        yield sse("route", {"route": update["route"]})
                    if update.get("chunks"):
                        yield sse("sources", {"sources": update["chunks"]})
                    if update.get("answer"):
                        yield sse("answer", {"answer": update["answer"]})
        yield sse("done", {})
    except Exception as exc:  # surface failures to the client, then end the stream
        yield sse("error", {"message": str(exc)})


@app.post("/chat")
async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
    """Stream one agent turn as Server-Sent Events."""
    graph = request.app.state.graph
    return StreamingResponse(
        _event_stream(graph, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history/{thread_id}")
async def history(request: Request, thread_id: str) -> dict[str, Any]:
    """Replay a conversation from the checkpointer as role/content turns."""
    graph = request.app.state.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = snapshot.values.get("messages", []) if snapshot.values else []
    turns = [
        {
            "role": "user" if isinstance(m, HumanMessage) else "assistant",
            "content": _message_text(m),
        }
        for m in messages
        if isinstance(m, (HumanMessage, AIMessage))
    ]
    return {"thread_id": thread_id, "messages": turns}
