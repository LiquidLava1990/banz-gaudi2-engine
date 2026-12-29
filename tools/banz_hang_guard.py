"""Hang guard. A hang is: no token from any chat for hang_s although /health says ok.

The guard then cuts every open stream at once (Abort) and records the verdict. It never restarts, kills or touches the
server in any way: the only things it sends are GET /health probes. A chat that is silent for stall_s while others
still write is a stall: it is recorded, and the soak fails on it, but the run goes on.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from dataclasses import dataclass
from typing import Callable

from banz_chat_client import Abort
from banz_curve_model import dig


@dataclass(frozen=True)
class GuardConfig:
    stall_s: float
    hang_s: float
    first_token_timeout_s: float
    probe_every_s: float
    poll_s: float

    @classmethod
    def from_rules(cls, rules: dict, stall_s: float | None = None, hang_s: float | None = None) -> GuardConfig:
        hang = dig(rules, "hang")
        return cls(stall_s=hang["stall_s"] if stall_s is None else stall_s,
                   hang_s=hang["hang_s"] if hang_s is None else hang_s,
                   first_token_timeout_s=hang["first_token_timeout_s"], probe_every_s=hang["probe_every_s"],
                   poll_s=hang["poll_s"])


@dataclass
class Stall:
    """One chat that went quiet. `since` is the time of its last token; log_offset is where the runner log stood."""
    key: str
    kind: str
    since: float
    opened_at_s: float
    silent_s: float
    health_ok: bool | None = None
    closed: bool = False
    log_offset: int | None = None

    def to_dict(self) -> dict:
        return {"chat": self.key, "kind": self.kind, "opened_at_s": round(self.opened_at_s, 2),
                "silent_s": round(self.silent_s, 2), "health_ok": self.health_ok, "closed": self.closed}


@dataclass(frozen=True)
class Verdict:
    kind: str  # HANG (health ok) or DOWN (health not ok)
    silent_s: float
    at_s: float
    chats: int
    health_ok: bool
    log_offset: int | None

    @property
    def message(self) -> str:
        if self.health_ok:
            head = f"HANG: no token from any chat for {self.silent_s:.1f} s while /health says ok"
        else:
            head = f"DOWN: no token from any chat for {self.silent_s:.1f} s and /health does not say ok"
        return f"{head} ({self.chats} chats open). Stopped at once; nothing was restarted."

    def to_dict(self) -> dict:
        return {"kind": self.kind, "silent_s": round(self.silent_s, 2), "at_s": round(self.at_s, 2),
                "chats": self.chats, "health_ok": self.health_ok, "message": self.message}


class HangGuard:
    """Listens to the chats (begin, token, end), polls the silence, and stops the run on a hang."""

    def __init__(self, cfg: GuardConfig, health: Callable[[], bool], abort: Abort,
                 mark: Callable[[], int] | None = None, periodic_probe: bool = False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.abort, self.stalls, self.verdict = cfg, abort, [], None
        self.probes_ok = self.probes_failed = 0
        self._health, self._mark, self._clock, self._periodic = health, mark, clock, periodic_probe
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._decoding: set[str] = set()
        self._open: dict[str, Stall] = {}
        self._last_any: float | None = None
        self._seen_any: float | None = None
        self._log_mark: int | None = None
        self._t0 = clock()
        self._next_probe = self._t0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def configure(self, hang_s: float | None = None, first_token_timeout_s: float | None = None) -> None:
        """Other limits for the next stretch (a 262K prompt reads for minutes before its first token)."""
        changes = {k: v for k, v in (("hang_s", hang_s), ("first_token_timeout_s", first_token_timeout_s)) if v is not None}
        with self._lock:
            self.cfg = dataclasses.replace(self.cfg, **changes)

    def begin(self, key: str) -> None:
        now = self._clock()
        with self._lock:
            if not self._last:
                self._last_any = now
            self._last[key] = now

    def token(self, key: str, at: float) -> None:
        with self._lock:
            self._last[key] = at
            self._decoding.add(key)
            self._last_any = at
            self._close_stall(key, at)

    def end(self, key: str) -> None:
        with self._lock:
            self._close_stall(key, self._clock())
            self._last.pop(key, None)
            self._decoding.discard(key)

    def _close_stall(self, key: str, at: float) -> None:
        stall = self._open.pop(key, None)
        if stall is not None:
            stall.closed, stall.silent_s = True, at - stall.since

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="hang-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        now = self._clock()
        with self._lock:
            for stall in self._open.values():
                stall.silent_s = now - stall.since

    def _run(self) -> None:
        while not self._stop.wait(self.cfg.poll_s):
            if self._check():
                return

    def _check(self) -> bool:
        now = self._clock()
        with self._lock:
            last, decoding, last_any, hang_s = dict(self._last), set(self._decoding), self._last_any, self.cfg.hang_s
        self._remember_log_mark(last_any)
        self._periodic_probe(now)
        if not last or last_any is None:
            return False
        if now - last_any > hang_s:
            self._conclude(now, now - last_any, len(last))
            return True
        self._scan_stalls(now, last, decoding)
        return False

    def _remember_log_mark(self, last_any: float | None) -> None:
        if last_any != self._seen_any and self._mark is not None:
            self._seen_any, self._log_mark = last_any, self._mark()

    def _periodic_probe(self, now: float) -> None:
        if self._periodic and now >= self._next_probe:
            self._next_probe = now + self.cfg.probe_every_s
            self._probe()

    def _probe(self) -> bool:
        ok = bool(self._health())
        if ok:
            self.probes_ok += 1
        else:
            self.probes_failed += 1
        return ok

    def _scan_stalls(self, now: float, last: dict[str, float], decoding: set[str]) -> None:
        for key, since in last.items():
            kind = "decode" if key in decoding else "first_token"
            limit = self.cfg.stall_s if kind == "decode" else self.cfg.first_token_timeout_s
            if now - since > limit:
                self._open_stall(Stall(key, kind, since, now - self._t0, now - since, log_offset=self._log_mark))

    def _open_stall(self, stall: Stall) -> None:
        with self._lock:
            if stall.key in self._open or stall.key not in self._last:
                return
            self._open[stall.key] = stall
            self.stalls.append(stall)
        stall.health_ok = self._probe()

    def _conclude(self, now: float, silent: float, chats: int) -> None:
        ok = self._probe()
        self.verdict = Verdict("HANG" if ok else "DOWN", silent, now - self._t0, chats, ok, self._log_mark)
        self.abort.trigger()
        self._stop.set()
