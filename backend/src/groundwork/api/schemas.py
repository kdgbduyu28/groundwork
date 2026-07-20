"""Request models and the SSE wire format.

The chat endpoint speaks Server-Sent Events. Each event is one line-oriented
frame — ``event: <type>`` then ``data: <json>`` — so the frontend can drive a
live graph trace off the ``node`` events and render the answer from ``token``
(streamed) with the terminal ``answer`` event as the authoritative full text.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """One user turn. Reuse ``thread_id`` to continue a conversation."""

    question: str = Field(min_length=1)
    thread_id: str = "web"


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
