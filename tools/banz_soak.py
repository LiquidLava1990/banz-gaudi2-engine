"""Soak: rounds of 2 to 32 chats for minutes, some chats leave early, the hang guard watches. Read only for the runner."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

from banz_chat_client import ChatResult
from banz_curve_logs import bad_lines
from banz_curve_mixes import Mix
from banz_curve_session import Session, run_round

SOAK_SCHEMA = "banz.soak/1"
KEEP = 20  # errors and log lines kept in soak.json
LOG_LINES = 40


@dataclass
class SoakState:
    rounds: int = 0
    chats: int = 0
    cancelled: int = 0
    tokens: int = 0
    offset: int = 0
    http_errors: list[str] = field(default_factory=list)
    log_hits: list[str] = field(default_factory=list)

    def add(self, results: list[ChatResult]) -> None:
        self.rounds += 1
        for r in results:
            self.chats += 1
            self.tokens += r.usage_tokens or len(r.pieces)
            if r.status == "cancelled":
                self.cancelled += 1
            elif r.status == "error":
                self.http_errors.append(f"{r.key}: {r.error}")


def soak_round(sess: Session, mix: Mix, count: int, state: SoakState, cancel_share: float, patterns: list[str]) -> None:
    state.add(run_round(sess, mix, count, f"s{state.rounds}", cancel_share))
    if sess.cursor is not None:
        end = sess.cursor.size()
        state.log_hits += bad_lines(sess.cursor.read_from(state.offset, end), patterns)
        state.offset = end


def soak_loop(sess: Session, mix: Mix, counts: list[int], minutes: float, cancel_share: float, state: SoakState) -> None:
    deadline = time.monotonic() + minutes * 60.0
    patterns = sess.rules["soak"]["bad_log_patterns"]
    state.offset = sess.cursor.size() if sess.cursor else 0
    for count in itertools.cycle(counts):
        if time.monotonic() >= deadline or sess.guard.verdict:
            return
        soak_round(sess, mix, count, state, cancel_share, patterns)


def soak_verdict(state: SoakState, sess: Session) -> str:
    if sess.guard.verdict:
        return sess.guard.verdict.kind
    failed = state.http_errors or state.log_hits or sess.guard.stalls or sess.guard.probes_failed
    return "FAIL" if failed else "PASS"


def _log_lines(sess: Session, offset: int | None) -> list[str]:
    if sess.cursor is None or offset is None:
        return []
    return sess.cursor.read_from(offset)[:LOG_LINES]


def soak_doc(state: SoakState, sess: Session, meta: dict) -> dict:
    guard = sess.guard
    first = None
    if guard.stalls:
        first = {**guard.stalls[0].to_dict(), "log_lines": _log_lines(sess, guard.stalls[0].log_offset)}
    hang = None
    if guard.verdict:
        hang = {**guard.verdict.to_dict(), "log_lines": _log_lines(sess, guard.verdict.log_offset)}
    return {"schema": SOAK_SCHEMA, **meta, "verdict": soak_verdict(state, sess), "rounds": state.rounds,
            "chats": state.chats, "cancelled_chats": state.cancelled, "tokens": state.tokens,
            "http_errors": state.http_errors[:KEEP], "log_hits": state.log_hits[:KEEP],
            "stalls": [s.to_dict() for s in guard.stalls], "first_stall": first, "probes_ok": guard.probes_ok,
            "probes_failed": guard.probes_failed, "hang": hang}


def soak_lines(doc: dict) -> list[str]:
    """What the run prints: the verdict first, then the reasons."""
    if doc["hang"]:
        return [doc["hang"]["message"]]
    lines = [f"SOAK {doc['verdict']}: {doc['rounds']} rounds, {doc['chats']} chats ({doc['cancelled_chats']} left early), "
             f"{doc['tokens']} tokens, health probes ok {doc['probes_ok']} failed {doc['probes_failed']}"]
    lines += [f"HTTP error: {e}" for e in doc["http_errors"]] + [f"log: {h}" for h in doc["log_hits"]]
    lines += [f"stall: chat {s['chat']} silent {s['silent_s']} s, /health ok {s['health_ok']}" for s in doc["stalls"]]
    return lines
