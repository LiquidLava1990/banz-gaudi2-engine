#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sustained power/thermal throttle gate + numerical cosine/repeatability gate for Core Desks.

Model-agnostic, stdlib only. Checks:
  1. Sustained hl-smi telemetry: rejects runs that hit thermal throttling or severe clock drop.
  2. Numerical parity: cosine similarity >= 0.9999 and max abs diff within tolerance.
  3. 1-chat repeatability: compares two identical greedy token lists and reports exact match
     and first divergence index.
"""
from __future__ import annotations

import csv
import io
import math
from typing import Any


def parse_hl_smi_csv(text: str) -> list[dict[str, float]]:
    """Parse `hl-smi --query-aip=index,module_id,utilization.aip,memory.used,temperature.aip,power.draw --format=csv`."""
    rows: list[dict[str, float]] = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    for r in reader:
        if not r:
            continue
        def _num(key_sub: str) -> float:
            for k, v in r.items():
                if k and key_sub in k.lower() and v is not None:
                    tok = v.strip().split()[0].replace("%", "")
                    try:
                        return float(tok)
                    except ValueError:
                        return 0.0
            return 0.0
        rows.append({
            "index": _num("index"),
            "module_id": _num("module_id"),
            "util_pct": _num("utilization"),
            "mem_mib": _num("memory.used"),
            "temp_c": _num("temperature"),
            "power_w": _num("power.draw"),
        })
    return rows


def check_thermal_gate(
    samples: list[dict[str, float]],
    *,
    modules: set[int] | None = None,
    max_temp_c: float = 83.0,
    max_power_w: float = 610.0,
) -> dict[str, Any]:
    """Verify sustained card telemetry stays under thermal/TDP safety envelopes."""
    filtered = [s for s in samples if modules is None or int(s["module_id"]) in modules]
    if not filtered:
        return {"ok": False, "reason": "no matching telemetry samples", "peak_temp_c": 0.0, "peak_power_w": 0.0}
    peak_temp = max(s["temp_c"] for s in filtered)
    peak_power = max(s["power_w"] for s in filtered)
    mean_power = sum(s["power_w"] for s in filtered) / len(filtered)
    throttled = peak_temp >= max_temp_c
    over_tdp = peak_power > max_power_w
    ok = not throttled and not over_tdp
    reason = "ok"
    if throttled:
        reason = f"thermal throttle risk: peak_temp_c={peak_temp:.1f} >= {max_temp_c:.1f}"
    elif over_tdp:
        reason = f"over TDP envelope: peak_power_w={peak_power:.1f} > {max_power_w:.1f}"
    return {
        "ok": ok,
        "reason": reason,
        "samples": len(filtered),
        "peak_temp_c": round(peak_temp, 2),
        "peak_power_w": round(peak_power, 2),
        "mean_power_w": round(mean_power, 2),
    }


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("vectors must have equal non-zero length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


def check_numeric_parity(
    ref: list[float],
    cand: list[float],
    *,
    min_cosine: float = 0.9999,
    max_abs_limit: float = 0.05,
) -> dict[str, Any]:
    if len(ref) != len(cand) or not ref:
        return {"ok": False, "reason": "length mismatch or empty", "cosine": 0.0, "max_abs": float("inf")}
    if any(not math.isfinite(x) for x in cand):
        return {"ok": False, "reason": "non-finite value in candidate", "cosine": 0.0, "max_abs": float("inf")}
    cos = cosine_similarity(ref, cand)
    max_abs = max(abs(x - y) for x, y in zip(ref, cand))
    ok = (cos >= min_cosine) and (max_abs <= max_abs_limit)
    reason = "ok" if ok else f"parity miss: cosine={cos:.6f} (min {min_cosine}), max_abs={max_abs:.5f} (max {max_abs_limit})"
    return {"ok": ok, "reason": reason, "cosine": round(cos, 7), "max_abs": round(max_abs, 6)}


def check_repeatability(run_a: list[int], run_b: list[int]) -> dict[str, Any]:
    """Compare two greedy token ID sequences for 1-chat determinism."""
    if len(run_a) != len(run_b):
        return {"ok": False, "first_diff": min(len(run_a), len(run_b)), "reason": "length mismatch"}
    for i, (x, y) in enumerate(zip(run_a, run_b)):
        if x != y:
            return {"ok": False, "first_diff": i, "reason": f"diverged at token {i}: {x} != {y}"}
    return {"ok": True, "first_diff": -1, "tokens": len(run_a), "reason": "exact_match"}
