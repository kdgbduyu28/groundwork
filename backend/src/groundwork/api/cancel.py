"""Stopping a turn that nobody is waiting for any more.

The graph's nodes are synchronous and run in worker threads, and cancelling the
asyncio task that awaits a thread does not stop the thread: a drafting call
would carry on, and be billed, to its last token. Callbacks run inside that
thread, so one that raises is a way to end the call from within.
"""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


class TurnStopped(Exception):  # noqa: N818 — a signal, not a failure
    """Raised inside a model call whose turn has been cancelled."""


class StopSwitch(BaseCallbackHandler):
    """Ends the turn's model calls once `stop()` has been called: before the next
    one starts, or at the next streamed chunk of the current one."""

    # LangChain logs and swallows a handler's exceptions unless this is set.
    raise_error = True

    def __init__(self) -> None:
        super().__init__()
        self._stopped = threading.Event()

    def stop(self) -> None:
        self._stopped.set()

    def _check(self) -> None:
        if self._stopped.is_set():
            raise TurnStopped

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self._check()

    def on_llm_new_token(self, *args: Any, **kwargs: Any) -> None:
        self._check()
