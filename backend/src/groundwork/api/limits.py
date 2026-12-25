"""Spend guards for a public deployment, and a cap on request size.

Every question costs real money (several Claude calls), so a public demo needs
a ceiling. Two, both in-memory — right for the single-instance deploy this
targets, and reset on restart:

* a per-client sliding window (questions per minute), against one visitor
  hammering the endpoint;
* a global daily cap, against the bill as a whole.

Both default to off (0) so local development is unaffected.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_WINDOW_SECONDS = 60.0
_MAX_TRACKED_CLIENTS = 10_000

# A 2,000-character question fits even if every character is JSON-escaped.
MAX_BODY_BYTES = 32 * 1024


class SpendGuard:
    def __init__(
        self,
        per_minute: int,
        per_day: int,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], str] = lambda: datetime.now(UTC).strftime("%Y-%m-%d"),
    ) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self._clock = clock
        self._today_fn = today
        self._lock = threading.Lock()
        self._recent: dict[str, deque[float]] = {}
        self._day = ""
        self._count = 0

    def check(self, client: str) -> str | None:
        """Record one question from `client`; return why it's refused, or None."""
        now, today = self._clock(), self._today_fn()
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self.per_day and self._count >= self.per_day:
                return "The demo has hit its daily question limit. Try again tomorrow."
            if self.per_minute:
                if len(self._recent) >= _MAX_TRACKED_CLIENTS:
                    self._forget_idle(now)
                window = self._recent.setdefault(client, deque())
                while window and now - window[0] >= _WINDOW_SECONDS:
                    window.popleft()
                if len(window) >= self.per_minute:
                    return "Too many questions — try again in a minute."
                window.append(now)
            self._count += 1
            return None

    def _forget_idle(self, now: float) -> None:
        """Drop clients with nothing in the current window, so memory stays flat."""
        idle = [k for k, w in self._recent.items() if not w or now - w[-1] >= _WINDOW_SECONDS]
        for key in idle:
            del self._recent[key]


class BodyLimit:
    """Refuse an oversized request body without reading it all into memory.

    Field limits on the request model only apply once the whole body has been
    received and parsed, which is too late to protect the process.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if not declared.isdigit() or int(declared) > self.max_bytes:
            response = JSONResponse({"detail": "Request body too large."}, status_code=413)
            await response(scope, receive, send)
            return

        # A chunked body declares no length, so count what actually arrives.
        received = 0

        async def counted() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                raise HTTPException(status_code=413, detail="Request body too large.")
            return message

        await self.app(scope, counted, send)
