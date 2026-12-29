"""Readers of the result files the tuner's clients write, into one speed form and one answers form.

Speed: {"counts": {chats: {"tps": float, "ttft_s": float or None}}, "errors": [...], "source": path}
  - phase curve: {"phases": [{"chats", "tps", "ttft_median_s"} or {"chats", "error"}]}        (speed client)
  - rows: [{"context", "chats", "round", "tps", "first_token_s"}], median of the rounds at one context  (core client)
  - banz.curve/1: {"curves": {mix: {"rows": [{"count", "aggregate_tps", "ttft_s"?}]}}}        (gate kit curve.json)
Answers: {case: passed} from a long gate summary.json ({"cases": [{"case", "pass"}]}).
"""
from __future__ import annotations

import json
import pathlib
import statistics

CURVE_MIX_ORDER = ("short_greedy", "short_sampled")


def from_phases(data: dict) -> tuple[dict, list[str]]:
    counts, errors = {}, []
    for phase in data.get("phases", []):
        chats = int(phase["chats"])
        if "error" in phase:
            errors.append(f"{chats} chats: {phase['error']}")
            continue
        counts[chats] = {"tps": float(phase["tps"]), "ttft_s": phase.get("ttft_median_s")}
    return counts, errors


def from_rows(rows: list[dict], context: int | None) -> tuple[dict, list[str]]:
    contexts = sorted({int(r["context"]) for r in rows if "context" in r})
    want = context if context is not None else (contexts[0] if contexts else None)
    groups: dict[int, list[dict]] = {}
    for row in rows:
        if want is None or int(row.get("context", want)) == want:
            groups.setdefault(int(row["chats"]), []).append(row)
    counts = {}
    for chats, group in sorted(groups.items()):
        firsts = [float(r["first_token_s"]) for r in group if r.get("first_token_s") is not None]
        counts[chats] = {"tps": statistics.median(float(r["tps"]) for r in group),
                         "ttft_s": statistics.median(firsts) if firsts else None}
    return counts, []


def from_curve(data: dict) -> tuple[dict, list[str]]:
    curves = data.get("curves", {})
    mix = next((m for m in CURVE_MIX_ORDER if m in curves), next(iter(curves), None))
    counts = {}
    for row in curves.get(mix, {}).get("rows", []) if mix else []:
        if row.get("aggregate_tps") is not None:
            counts[int(row["count"])] = {"tps": float(row["aggregate_tps"]), "ttft_s": row.get("ttft_s")}
    return counts, []


def read_speed(path: pathlib.Path, context: int | None = None) -> dict:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        counts, errors = from_rows(data, context)
    elif "phases" in data:
        counts, errors = from_phases(data)
    elif str(data.get("schema", "")).startswith("banz.curve/"):
        counts, errors = from_curve(data)
    else:
        raise ValueError(f"{path}: not a speed result this tuner knows")
    return {"counts": counts, "errors": errors, "source": str(path)}


def read_long(path: pathlib.Path) -> dict[str, bool]:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "cases" not in data:
        raise ValueError(f"{path}: no cases, not a long gate summary")
    return {str(c["case"]): bool(c["pass"]) for c in data["cases"]}
