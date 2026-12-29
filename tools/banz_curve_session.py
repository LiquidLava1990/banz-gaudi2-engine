"""One run against one server: rounds of concurrent chats, the log slice and metrics of a count. Stdlib only."""
from __future__ import annotations

import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from banz_chat_client import Abort, ChatResult, StreamOptions, get_text, stream_chat
from banz_curve_hold import Hold
from banz_curve_logs import (LogCursor, LogFormat, Step, accepted_share, dominant_group, group_steps, parse_fallback,
                             parse_steps)
from banz_curve_mixes import Mix, Prompts, request_body, warm_mix
from banz_curve_model import CountRow
from banz_curve_stats import summarize_rounds
from banz_hang_guard import HangGuard

PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9.]+(?:[eE][-+]?\d+)?)")


@dataclass
class Session:
    base: str
    model: str
    rules: dict
    abort: Abort
    guard: HangGuard
    fmt: LogFormat
    prompts: Prompts
    cursor: LogCursor | None = None
    metrics_url: str | None = None
    repeats: int = 3
    warmup: int = 1
    min_window_s: float = 2.0
    rng: random.Random = field(default_factory=lambda: random.Random(1))
    fallback_floor: int = 0


@dataclass
class Outcome:
    row: CountRow
    steps: list[Step]


def run_round(sess: Session, mix: Mix, count: int, tag: str, cancel_share: float = 0.0) -> list[ChatResult]:
    """`count` chats at once. A share of them leaves early (the client closes the stream) when cancel_share > 0."""
    jobs = []
    hold = Hold(sess.guard, count, mix.hold_s) if mix.hold_s else None
    with ThreadPoolExecutor(max_workers=count) as pool:
        for chat in range(count):
            body = request_body(sess.model, sess.prompts.text(mix, tag, chat), mix)
            leave = sess.rng.randint(2, max(2, min(8, mix.max_tokens - 1))) if sess.rng.random() < cancel_share else None
            options = StreamOptions(hold or sess.guard, leave, stop=hold.done if hold else None)
            jobs.append(pool.submit(stream_chat, sess.base, body, f"{tag}.{chat}", sess.abort, options))
        return [job.result() for job in jobs]


def scrape(url: str | None) -> dict[str, float] | None:
    """Prometheus text of a metrics url as {name: value summed over labels}, or None."""
    text = get_text(url) if url else None
    if text is None:
        return None
    totals: dict[str, float] = {}
    for line in text.splitlines():
        found = PROM_LINE.match(line.strip())
        if found:
            totals[found.group(1)] = totals.get(found.group(1), 0.0) + float(found.group(2))
    return totals


def metric_total(metrics: dict[str, float] | None, pattern: str) -> float | None:
    if metrics is None:
        return None
    values = [v for name, v in metrics.items() if re.search(pattern, name)]
    return sum(values) if values else None


def metric_delta(before: dict | None, after: dict | None, pattern: str) -> float | None:
    low, high = metric_total(before, pattern), metric_total(after, pattern)
    return None if low is None or high is None else high - low


def _metric_acceptance(sess: Session, before: dict | None, after: dict | None) -> float | None:
    names = sess.rules["metrics"]
    kept, tried = metric_delta(before, after, names["accepted_name"]), metric_delta(before, after, names["drafted_name"])
    return kept / tried if kept is not None and tried else None


def _fallback_rise(sess: Session, lines: list[str], before: dict | None, after: dict | None) -> int:
    """Rise of the fallback and off path counters during the count: from the log and from the metrics."""
    top = parse_fallback(lines, sess.fmt)
    from_log = max(0, top - sess.fallback_floor)
    sess.fallback_floor = max(sess.fallback_floor, top)
    from_metrics = metric_delta(before, after, sess.rules["metrics"]["fallback_name"]) or 0
    return int(max(from_log, from_metrics))


def _step_fields(sess: Session, row: CountRow, steps: list[Step]) -> None:
    steps_rules = sess.rules["steps"]
    top = dominant_group(group_steps(steps, 1, steps_rules["max_bucket"], sess.fmt.rows_per_chat))
    if top is not None:
        row.step_ms, row.step_source, row.rows, row.bucket, row.padded_share = top.ms, "log", top.rows, top.bucket, top.padded_share
    elif row.per_chat_tps:
        row.step_ms, row.step_source = 1000.0 / row.per_chat_tps, "client"


def build_outcome(sess: Session, mix: Mix, count: int, rounds: list[list[ChatResult]], lines: list[str],
                  metrics: tuple[dict | None, dict | None]) -> Outcome:
    stats = summarize_rounds(rounds, sess.min_window_s)
    steps = parse_steps(lines, sess.fmt)
    row = CountRow(count=count, mix=mix.name, aggregate_tps=stats.aggregate_tps, per_chat_tps=stats.per_chat_tps,
                   slowest_chat_tps=stats.slowest_chat_tps, p99_gap_ms=stats.p99_gap_ms,
                   median_gap_ms=stats.median_gap_ms, speed_basis=stats.basis,
                   errors=sum(r.status == "error" for one in rounds for r in one))
    _step_fields(sess, row, steps)
    row.fallback = _fallback_rise(sess, lines, *metrics)
    share = accepted_share(lines, sess.fmt)
    row.accepted_share = share if share is not None else _metric_acceptance(sess, *metrics)
    return Outcome(row, steps)


def measure_count(sess: Session, mix: Mix, count: int) -> Outcome:
    """Warm up, then `repeats` rounds. The runner log between start and end gives the steps of this count."""
    for turn in range(sess.warmup):
        run_round(sess, warm_mix(mix), count, f"w{turn}")
    offset = sess.cursor.size() if sess.cursor else 0
    before = scrape(sess.metrics_url)
    rounds = []
    for turn in range(sess.repeats):
        rounds.append(run_round(sess, mix, count, f"r{turn}"))
        if sess.guard.verdict:
            break
    lines = sess.cursor.read_from(offset) if sess.cursor else []
    return build_outcome(sess, mix, count, rounds, lines, (before, scrape(sess.metrics_url)))
