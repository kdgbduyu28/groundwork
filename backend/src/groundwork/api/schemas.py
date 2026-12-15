"""Request models and the SSE wire format.

The chat endpoint speaks Server-Sent Events. Each event is one line-oriented
frame — ``event: <type>`` then ``data: <json>``. In the order a turn emits them:

``meta``        ``{thread_id}`` — first frame; the id to send back for a follow-up
``node_start``  ``{node, id}`` — a graph node began (drives the live trace)
``node_end``    ``{node, id, ms, error}`` — it finished
``route``       ``{route, question, queries}`` — triage's decision and search plan
``sources``     ``{sources, attempt}`` — the chunks retrieval returned
``grade``       ``{sufficient, feedback}`` — the CRAG grader's verdict
``thinking``    ``{text}`` — summarized reasoning while ``generate`` drafts
``token``       ``{text}`` — answer text as ``generate`` streams it; a new
                ``node_start`` for ``generate`` means a regeneration, so clear it
``answer``      ``{answer}`` — the complete draft (authoritative over tokens)
``verify``      ``{supported, feedback}`` — the fact-check verdict
``done``        ``{thread_id, route, verified}`` — the turn is committed
``error``       ``{message}`` — the turn failed; the stream ends here
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

# Bounds what one request can make the agent read and spend.
MAX_QUESTION_CHARS = 2000


class ChatRequest(BaseModel):
    """One user turn. Omit ``thread_id`` to start a conversation; the server
    generates one and returns it in the ``meta`` event."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
