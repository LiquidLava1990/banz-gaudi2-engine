"""Hold: end a round of long prompt chats together once every chat has written for a while. Stdlib only.

Long prompts read one after the other (the server reads each 40K prompt in turn), so a fixed answer length never has
all chats writing at the same moment: the first chats would be done before the last one starts. Every chat of a hold
round asks for a long answer; the client closes all streams once the last chat has written for hold_s, and the speed is
taken over that stretch (see banz_curve_stats). The hold passes every event on to the hang guard.
"""
from __future__ import annotations

import threading

from banz_chat_client import Hooks


class Hold:
    """Hooks for one round of `count` chats; done(now) tells a stream to close."""

    def __init__(self, inner: Hooks, count: int, hold_s: float) -> None:
        self._inner, self._count, self._hold_s = inner, count, hold_s
        self._lock = threading.Lock()
        self._firsts: dict[str, float] = {}
        self._gone: set[str] = set()

    def begin(self, key: str) -> None:
        self._inner.begin(key)

    def token(self, key: str, at: float) -> None:
        with self._lock:
            self._firsts.setdefault(key, at)
        self._inner.token(key, at)

    def end(self, key: str) -> None:
        with self._lock:
            if key not in self._firsts:
                self._gone.add(key)  # ended without a token: it cannot hold the others back
        self._inner.end(key)

    def done(self, now: float) -> bool:
        """True when every chat that can write has a first token and the last one is hold_s old."""
        with self._lock:
            if not self._firsts or len(self._firsts) + len(self._gone) < self._count:
                return False
            return now - max(self._firsts.values()) >= self._hold_s
