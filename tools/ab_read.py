#!/usr/bin/env python3
"""Read the [CORE_AB] lines of one start (engine/include/banz/core/ab_turns.hpp): what each switch does to a step.

  python3 -I tools/ab_read.py RUNNER_LOG [--rows 6,12,24,48,72,96] [--each]

Per switch, for decode steps, whole cycles (begin to begin, drafting included) and prompt pieces, by row count
(--rows: upper ends of the groups; --each: also every single row count):
  pairs    a block of one arm with the nearest block of the other arm at the SAME row count (a prompt
           piece: also the same place in its prompt), at most 8 blocks apart
  a, b     median ms of the paired blocks (kept: words a chat keeps a check, more is better)
  diff     middle of the pairs' b against a (signed rank), percent (minus: b is faster); what the other switches do is
           taken out first (they follow other rows of the table, so each is measured on the same steps)
  band     what swapping a and b inside the pairs gives by chance, for all the lines of the report together
           (5 percent for one false word in the whole report). |diff| above it: DIFFERS. Below: no difference seen,
           and the band says how large one could still hide.
Stdlib only.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import sys

HEAD = re.compile(r"\[INFO\] BANZ_CORE_AB: (\S+) take turns")
LINE = re.compile(r"\[CORE_AB\] block=(\d+) arm=([ab]+) at=\d+ steps=\d+ pieces=\d+ left=\d+ cells=(\S*)(?: kept=(\S+))?")
REACH = 8       # blocks between the two of a pair, at most
MIN_PAIRS = 8   # fewer: no word
KINDS = (("step", "s", 1), ("cycle", "s", 2), ("piece", "p", 1), ("kept", "k", 1))


def parse(text):
    """The switches and the blocks of the last start in the text: [(block, arm, {(kind, rows, tag): (n, ms, cycle)})]."""
    names, blocks = [], []
    for line in text.splitlines():
        if m := HEAD.search(line):
            names, blocks = m.group(1).split(";"), []
        elif m := LINE.search(line):
            cells = {}
            for part in filter(None, m.group(3).split(",")):
                size, n, ms, cyc = part.split(":")
                rows, _, tag = size[1:].partition("@")
                cells[size[0], int(rows), int(tag or 0)] = (int(n), float(ms), float(cyc))
            for part in filter(None, (m.group(4) or "").split(",")):
                rows, checks, words = map(int, part.split(":"))
                cells["k", rows, 0] = (checks, words / checks if checks else 0.0, 0.0)
            blocks.append((int(m.group(1)), m.group(2), cells))
    return names, blocks


def series(blocks, letter, field):
    """(rows, tag) -> [(block, arm, weight, log ms)] of one kind; blocks without a time left out."""
    out = {}
    for no, arm, cells in blocks:
        for (kind, rows, tag), cell in cells.items():
            if kind == letter and cell[0] > 0 and cell[field] > 0.0:
                out.setdefault((rows, tag), []).append((no, arm, cell[0], math.log(cell[field])))
    return out


def pairs_of(obs, j, effects):
    """Pairs (weight, b minus a in log, a, b) of switch j at one row count, the other switches' effects taken out."""
    out, wait = [], []
    for no, arm, n, y in obs:
        y -= sum(e for k, e in enumerate(effects) if k != j and arm[k] == "b")
        wait = [w for w in wait if no - w[0] <= REACH]
        if wait and wait[-1][1] != arm[j]:
            _, _, n0, y0 = wait.pop()
            a, b = (y0, y) if arm[j] == "b" else (y, y0)
            out.append((2.0 * n * n0 / (n + n0), b - a, a, b))
        else:
            wait.append((no, arm[j], n, y))
    return out


def lean(items, shift):
    """How far the pairs lean to one side of `shift`, in spreads of what swapping a and b inside the pairs gives: the
    signed rank sum with weights (rank: the weight of all pairs no further from `shift`). Falls as `shift` grows; the
    spread is that of all swaps together, so no draw is needed and a large difference does not widen it."""
    total = spread = below = 0.0
    for off, w in sorted(((d - shift, w) for d, w in items), key=lambda x: abs(x[0])):
        below += w
        total += math.copysign(w * below, off) if off else 0.0
        spread += (w * below) ** 2
    return total / math.sqrt(spread)


def crossing(items, level):
    """The shift where lean falls through `level`."""
    low, high = min(d for d, _ in items) - 1e-9, max(d for d, _ in items) + 1e-9
    for _ in range(30):
        mid = (low + high) / 2.0
        low, high = (mid, high) if lean(items, mid) > level else (low, mid)
    return (low + high) / 2.0


def band_of(items, z):
    """Half the width (the larger half) of the differences that z spreads of chance do not rule out; None when the
    pairs are too few for that."""
    low, high = min(d for d, _ in items) - 1e-9, max(d for d, _ in items) + 1e-9
    if lean(items, low) <= z or lean(items, high) >= -z:
        return None
    middle = crossing(items, 0.0)
    return max(middle - crossing(items, z), crossing(items, -z) - middle)


def effects_of(by_rows, count):
    """Every switch's effect in log, each with the others taken out (a few rounds settle it)."""
    effects = [0.0] * count
    for _ in range(4 if count > 1 else 1):
        for j in range(count):
            got = [(d, w) for obs in by_rows.values() for w, d, _, _ in pairs_of(obs, j, effects)]
            effects[j] = crossing(got, 0.0) if got else 0.0
    return effects


def measure(by_rows, count):
    """Per switch (pairs, median a ms, median b ms, effect, [(difference, weight)]), None under MIN_PAIRS pairs."""
    effects, out = effects_of(by_rows, count), []
    for j in range(count):
        pairs = [p for obs in by_rows.values() for p in pairs_of(obs, j, effects)]
        if len(pairs) < MIN_PAIRS:
            out.append(None)
            continue
        a, b = (math.exp(statistics.median(p[i] for p in pairs)) for i in (2, 3))
        out.append((len(pairs), a, b, effects[j], [(d, w) for w, d, _, _ in pairs]))
    return out


def group_rows(by_rows, ends, each):
    """(label, {(rows, tag): obs}) by group end, then every row count alone when asked."""
    out = []
    spans = [(lo, hi) for lo, hi in zip([0, *ends], [*ends, 10**9])]
    if each:
        spans += [(r - 1, r) for r in sorted({r for r, _ in by_rows})]
    for low, high in spans:
        part = {k: o for k, o in by_rows.items() if low < k[0] <= high}
        if part:
            first, last = min(part)[0], max(part)[0]
            out.append((f"{first}" if first == last else f"{first}-{last}", part))
    return out


def analyse(names, blocks, ends, each=False):
    """[(switch, kind, label, pairs, a, b, diff percent, band percent, differs)]"""
    raw = []
    for kind, letter, field in KINDS:
        for label, part in group_rows(series(blocks, letter, field), ends, each):
            for name, got in zip(names, measure(part, len(names))):
                if got is not None:
                    raw.append((name, kind, label, *got))
    if not raw:
        return []
    z = statistics.NormalDist().inv_cdf(1.0 - 0.05 / 2.0 / len(raw))
    pct = lambda x: 100.0 * (math.exp(x) - 1.0)
    bands = [band_of(r[7], z) for r in raw]
    return [(*r[:6], pct(r[6]), pct(band), abs(r[6]) > band) for r, band in zip(raw, bands) if band is not None]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log")
    ap.add_argument("--rows", default="6,12,24,48,72,96")
    ap.add_argument("--each", action="store_true")
    o = ap.parse_args(argv)
    with open(o.log, errors="replace") as f:
        names, blocks = parse(f.read())
    if not names or not blocks:
        print("no [CORE_AB] lines: the switches did not take turns in this log")
        return 1
    print(f"{len(blocks)} blocks, {len({b[1] for b in blocks})} arms met")
    rows = analyse(names, blocks, [int(x) for x in o.rows.split(",")], o.each)
    for name in names:
        print(name)
        for _, kind, label, n, a, b, diff, band, differs in (r for r in rows if r[0] == name):
            word = "DIFFERS" if differs else "no difference seen"
            unit = "words a check" if kind == "kept" else "ms"
            print(f"  {kind:5} rows {label:>9}: {n:4} pairs, a {a:8.3f} b {b:8.3f} {unit}, diff {diff:+6.2f} % band {band:5.2f} %  {word}")
    print(f"not listed: a row count with under {MIN_PAIRS} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
