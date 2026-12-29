"""Judge of the forge tuner: a switch against the base runs around it, and the answers of the final set.

A speed run is {"counts": {chats: {"tps": all chats tok/s, "ttft_s": first token median or None}}}. Limits come from
gates/tune_rules.json (see its note). Stdlib only.
"""
from __future__ import annotations

import json
import pathlib
import statistics

RULE_KEYS = ("min_noise_pct", "noise_factor", "min_gain_pct", "count_loss_pct", "ttft_min_noise_pct", "ttft_limit_pct")


def load_rules(path: pathlib.Path) -> dict:
    rules = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in RULE_KEYS if k not in rules]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    return rules


def values_at(runs: list[dict], count: int, key: str) -> list[float]:
    out = []
    for run in runs:
        point = run["counts"].get(count)
        if point is not None and point.get(key) is not None:
            out.append(float(point[key]))
    return out


def spread_pct(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return 100.0 * (max(values) - min(values)) / statistics.mean(values)


def change_pct(on: list[float], base: list[float]) -> float:
    return 100.0 * (statistics.mean(on) / statistics.mean(base) - 1.0)


def measured_counts(base_runs: list[dict], on_runs: list[dict], counts: list[int]) -> list[int]:
    return [c for c in counts if values_at(base_runs, c, "tps") and len(values_at(on_runs, c, "tps")) == len(on_runs)]


def ttft_change(base_runs: list[dict], on_runs: list[dict], counts: list[int], rules: dict) -> tuple[float, float]:
    """Median first token change over the counts, and the limit it must stay under (noise plus the rule)."""
    changes, noises = [], []
    for c in counts:
        base, on = values_at(base_runs, c, "ttft_s"), values_at(on_runs, c, "ttft_s")
        if base and on and statistics.mean(base) > 0:
            changes.append(change_pct(on, base))
            noises.append(spread_pct(base))
    if not changes:
        return 0.0, float("inf")
    noise = max(statistics.median(noises), rules["ttft_min_noise_pct"])
    return statistics.median(changes), noise + rules["ttft_limit_pct"]


def judge_candidate(base_runs: list[dict], on_runs: list[dict], counts: list[int], rules: dict,
                    noise_floor_pct: float = 0.0) -> dict:
    """win, no gain, loss (a count worse than its noise allows), slower first token, or not measured.
    noise_floor_pct: the least noise to assume, for a single base run whose own spread says nothing."""
    have = measured_counts(base_runs, on_runs, counts) if base_runs and on_runs else []
    missing = [c for c in counts if c not in have]
    out = {"verdict": "not measured", "gain_pct": 0.0, "noise_pct": 0.0, "per_count_pct": {}, "worse_counts": [],
           "ttft_change_pct": 0.0, "missing_counts": missing, "incomplete": bool(missing), "runs": len(on_runs)}
    if not have:
        return out
    per_count = {c: change_pct(values_at(on_runs, c, "tps"), values_at(base_runs, c, "tps")) for c in have}
    floor = max(rules["min_noise_pct"], noise_floor_pct)
    noise_at = {c: max(spread_pct(values_at(base_runs, c, "tps")), floor) for c in have}
    gain = statistics.mean(per_count.values())
    noise = statistics.mean(noise_at.values())
    worse = [c for c in have if per_count[c] < -(noise_at[c] + rules["count_loss_pct"])]
    ttft, ttft_limit = ttft_change(base_runs, on_runs, have, rules)
    out.update(gain_pct=round(gain, 2), noise_pct=round(noise, 2), worse_counts=worse, ttft_change_pct=round(ttft, 2),
               per_count_pct={c: round(v, 2) for c, v in per_count.items()})
    if worse:
        out["verdict"] = "loss"
    elif ttft > ttft_limit:
        out["verdict"] = "slower first token"
    elif gain > rules["noise_factor"] * noise and gain >= rules["min_gain_pct"]:
        out["verdict"] = "win"
    else:
        out["verdict"] = "no gain"
    return out


def accuracy_regressions(base: dict[str, bool], final: dict[str, bool]) -> list[str]:
    """Cases the base answered right and the final set did not (a missing case counts as wrong)."""
    return sorted(case for case, ok in base.items() if ok and not final.get(case, False))


def speed_summary(base_runs: list[dict], run: dict, counts: list[int]) -> dict:
    """Gain of one run against the mean of all base runs: per count, min, max and mean."""
    per_count = {}
    for c in counts:
        base, on = values_at(base_runs, c, "tps"), values_at([run], c, "tps")
        if base and on:
            per_count[c] = round(change_pct(on, base), 2)
    if not per_count:
        return {"per_count_pct": {}, "min_pct": None, "max_pct": None, "mean_pct": None}
    vals = list(per_count.values())
    return {"per_count_pct": per_count, "min_pct": min(vals), "max_pct": max(vals),
            "mean_pct": round(statistics.mean(vals), 2)}
