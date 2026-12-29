"""Runner log readers: steps (bucket, rows, ms), fallback counters, draft acceptance, bad lines. Read only."""
from __future__ import annotations

import pathlib
import re
import statistics
from dataclasses import dataclass
from typing import Iterable, Iterator

from banz_curve_model import RulesError, StepGroup, dig, solid


@dataclass(frozen=True)
class LogFormat:
    """The line shapes of one runner family; the patterns live in gates/curve_rules.json."""
    name: str
    rows_per_chat: int | None
    step: re.Pattern | None
    drafts: re.Pattern | None
    fallbacks: tuple[re.Pattern, ...]


@dataclass(frozen=True)
class Step:
    bucket: int | None
    rows: int
    ms: float
    chats: int | None


def _compile(pattern: str | None) -> re.Pattern | None:
    return re.compile(pattern) if pattern else None


def load_format(rules: dict, name: str) -> LogFormat:
    known = dig(rules, "log_formats")
    if name not in known:
        raise RulesError(f"unknown log format {name!r}: known are {', '.join(known)}")
    spec = known[name]
    return LogFormat(name=name, rows_per_chat=spec.get("rows_per_chat"), step=_compile(spec.get("step")),
                     drafts=_compile(spec.get("drafts")),
                     fallbacks=tuple(re.compile(p) for p in spec.get("fallbacks") or []))


def read_lines(path: str | pathlib.Path) -> Iterator[str]:
    """Lines of a log without loading it whole; broken bytes are replaced, never an error."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            yield line.rstrip("\n")


def _step_from(match: re.Match) -> Step:
    found = match.groupdict()
    ms = float(found["ms"]) if found.get("ms") else float(found["us"]) / 1000.0
    return Step(bucket=int(found["bucket"]) if found.get("bucket") else None, rows=int(found["rows"]), ms=ms,
                chats=int(found["chats"]) if found.get("chats") else None)


def parse_steps(lines: Iterable[str], fmt: LogFormat) -> list[Step]:
    if fmt.step is None:
        return []
    return [_step_from(m) for m in (fmt.step.search(line) for line in lines) if m]


def parse_fallback(lines: Iterable[str], fmt: LogFormat) -> int:
    """Highest fallback or off path counter value in the lines (the counters only go up)."""
    best = 0
    for line in lines:
        for pattern in fmt.fallbacks:
            found = pattern.search(line)
            if found:
                best = max(best, int(found.group("n")))
    return best


def accepted_share(lines: Iterable[str], fmt: LogFormat) -> float | None:
    """Share of drafted tokens kept between the first and the last draft count in the lines."""
    if fmt.drafts is None:
        return None
    seen = [(int(m["accepted"]), int(m["drafted"])) for m in (fmt.drafts.search(line) for line in lines) if m]
    if len(seen) < 2 or seen[-1][1] == seen[0][1]:
        return None
    return (seen[-1][0] - seen[0][0]) / (seen[-1][1] - seen[0][1])


def bad_lines(lines: Iterable[str], patterns: Iterable[str]) -> list[str]:
    wanted = tuple(patterns)
    return [line for line in lines if any(p in line for p in wanted)]


def group_steps(steps: Iterable[Step], min_n: int, max_bucket: int, rows_per_chat: int | None) -> list[StepGroup]:
    """Median step ms for each (bucket, rows); groups under min_n steps and prompt sized buckets are left out."""
    found: dict[tuple[int | None, int], list[Step]] = {}
    for step in steps:
        if step.bucket is None or step.bucket <= max_bucket:
            found.setdefault((step.bucket, step.rows), []).append(step)
    groups = [_group(key, same, rows_per_chat) for key, same in found.items()]
    return sorted(solid(groups, min_n), key=lambda g: (g.rows, g.bucket or 0))


def _group(key: tuple[int | None, int], same: list[Step], rows_per_chat: int | None) -> StepGroup:
    bucket, rows = key
    chats = same[0].chats
    if chats is None and rows_per_chat and rows % rows_per_chat == 0:
        chats = rows // rows_per_chat
    return StepGroup(bucket=bucket, rows=rows, n=len(same), ms=statistics.median(s.ms for s in same), chats=chats)


def dominant_group(groups: list[StepGroup]) -> StepGroup | None:
    """The group with the most steps; on a tie the one with more rows."""
    return max(groups, key=lambda g: (g.n, g.rows), default=None)


class LogCursor:
    """A position in a runner log that is still being written. Only reads."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def read_from(self, offset: int, end: int | None = None) -> list[str]:
        """Lines between two sizes of the log (to the end when `end` is None)."""
        try:
            with open(self.path, "rb") as handle:
                handle.seek(offset)
                data = handle.read() if end is None else handle.read(max(0, end - offset))
        except OSError:
            return []
        return data.decode("utf-8", errors="replace").splitlines()
