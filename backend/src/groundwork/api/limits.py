"""Spend guards for a public deployment.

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

_WINDOW_SECONDS = 60.0
_MAX_TRACKED_CLIENTS = 10_000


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
