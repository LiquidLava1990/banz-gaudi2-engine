#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Gate 0 simulator hook for Forge/Foundry candidate ranking and pruning.

Loads gaudi2_stack_sim.py (v3) and gaudi2_regime_policy_mc_v3.json on host CPU
to rank promising candidates first and prune clear policy-rejected losers before
card trials. Strictly fail-open if either file is absent or cannot be loaded.
Stdlib only, zero card access, zero writes.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import pathlib
from typing import Any

DEFAULT_SIM_PATH = pathlib.Path(
    "/opt/banz-work"
)
DEFAULT_POLICY_PATH = pathlib.Path(
    "/opt/banz-work"
)

# Conservative explicit mapping from policy/simulator keywords to switch names.
_LEVER_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("I_a", ("fused_row_quant", "post_norm_quant")),
    ("I_b", ("qkv_rope_fused", "qkv_rope")),
    ("I_c", ("fp8_pv", "fp8_v_gather")),
    ("I_d", ("edma_async_sram", "edma_sram")),
    ("I_e", ("rot_layout", "rot_offload")),
    ("I_f", ("roce_ksob", "inchain_slot")),
    ("I_g", ("moe_oncard_route", "moe_route_oncard")),
    ("I_h", ("zero_host_arc", "arc_multi_step")),
    ("I_i", ("kv_unpack_fp4_fast", "mxfp4_unpack_fast")),
    ("O_j", ("4bit_dense", "mxfp4_dense")),
    ("O_k", ("kv_quant", "kv_fp4", "kv_page_fp4")),
    ("O_l", ("spec_tree", "spec_tree_oncard")),
    ("O_m", ("tight_step_buckets", "prefill_chunk_isolate")),
    ("O_n", ("async_host_pipe", "host_pipeline")),
)


def sim_gate0_enabled(cli_flag: bool = False) -> bool:
    if cli_flag:
        return True
    raw = os.environ.get("BANZ_FORGE_SIM_GATE0", "").strip().lower()
    return raw in ("1", "true", "on", "yes")


def resolve_paths(
    sim_path: pathlib.Path | str | None = None,
    policy_path: pathlib.Path | str | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    env_sim = os.environ.get("BANZ_SIM_GATE0_SIM_PATH", "").strip()
    env_pol = os.environ.get("BANZ_SIM_GATE0_POLICY_PATH", "").strip()
    sp = pathlib.Path(sim_path) if sim_path else (pathlib.Path(env_sim) if env_sim else DEFAULT_SIM_PATH)
    pp = pathlib.Path(policy_path) if policy_path else (pathlib.Path(env_pol) if env_pol else DEFAULT_POLICY_PATH)
    return sp, pp


def _load_sim_sweeps(sim_path: pathlib.Path) -> tuple[dict[str, dict[str, Any]], str | None]:
    if not sim_path.is_file():
        return {}, f"simulator file absent: {sim_path}"
    try:
        spec = importlib.util.spec_from_file_location("banz_gaudi2_stack_sim_gate0", str(sim_path))
        if spec is None or spec.loader is None:
            return {}, f"cannot create import spec for {sim_path}"
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        sweeps = mod.run_lever_sweeps()
    except Exception as exc:  # fail-open on optional simulator
        return {}, f"simulator load failed: {type(exc).__name__}: {exc}"
    by_id: dict[str, dict[str, Any]] = {}
    for bucket in ("inside_core", "outside_core"):
        for row in sweeps.get(bucket) or []:
            lid = str(row.get("id", "")).strip()
            if lid:
                by_id[lid] = dict(row)
    return by_id, None


def _load_policy(policy_path: pathlib.Path) -> tuple[dict[str, Any] | None, str | None]:
    if not policy_path.is_file():
        return None, f"policy file absent: {policy_path}"
    try:
        doc = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:  # fail-open on optional policy
        return None, f"policy parse failed: {type(exc).__name__}: {exc}"
    if not isinstance(doc, dict) or not isinstance(doc.get("rules"), list):
        return None, f"invalid policy schema in {policy_path}"
    return doc, None


def _match_lever_id(cand: dict[str, Any]) -> str | None:
    explicit = str(cand.get("lever_id", "")).strip()
    if explicit:
        return explicit
    hay = " ".join(
        str(cand.get(k, "")) for k in ("name", "reason", "lever")
    ).lower()
    for lid, tokens in _LEVER_KEYWORDS:
        if any(tok in hay for tok in tokens):
            return lid
    return None


def _policy_kill_reason(cand: dict[str, Any], policy: dict[str, Any] | None) -> str | None:
    if not policy:
        return None
    name_l = str(cand.get("name", "")).lower()
    reason_l = str(cand.get("reason", "")).lower()
    hay = f"{name_l} {reason_l}"
    for rule in policy.get("rules") or []:
        rid = str(rule.get("id", "policy_rule"))
        lever = str(rule.get("lever", "")).lower()
        action = str(rule.get("action", "")).upper()
        if not ("NO-GO" in action or "KILL" in action):
            continue
        if lever and (lever in hay or (lever == "moe_route_oncard_scalar" and "moe_oncard_route" in hay)):
            return f"{rid}: policy action forbids candidate ({rule.get('action', '')})"
    return None


def build_default_report(
    sim_path: pathlib.Path | str | None = None,
    policy_path: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Summarize simulator v3 lever ranking and policy kill rules (fail-open)."""
    sp, pp = resolve_paths(sim_path, policy_path)
    by_id, sim_err = _load_sim_sweeps(sp)
    policy, pol_err = _load_policy(pp)
    if sim_err and pol_err:
        return {
            "status": "skipped_missing",
            "sim_path": str(sp),
            "policy_path": str(pp),
            "reasons": [sim_err, pol_err],
            "top_levers": [],
            "policy_rule_count": 0,
            "policy_kill_rules": [],
        }
    ranked = sorted(
        by_id.values(),
        key=lambda r: float(r.get("avg_ms_saved_step", 0.0)),
        reverse=True,
    )
    top_levers = [
        {
            "id": r["id"],
            "name": r["name"],
            "bucket": r.get("bucket", ""),
            "avg_ms_saved_step": float(r.get("avg_ms_saved_step", 0.0)),
        }
        for r in ranked[:8]
    ]
    rules = (policy or {}).get("rules") or []
    kill_rules = [
        str(r.get("id", ""))
        for r in rules
        if "NO-GO" in str(r.get("action", "")).upper() or "KILL" in str(r.get("action", "")).upper()
    ]
    reasons = [x for x in (sim_err, pol_err) if x]
    return {
        "status": "ok" if not reasons else "partial",
        "sim_path": str(sp),
        "policy_path": str(pp),
        "reasons": reasons,
        "lever_count": len(by_id),
        "top_levers": top_levers,
        "policy_schema": (policy or {}).get("schema_version", ""),
        "policy_rule_count": len(rules),
        "policy_kill_rules": kill_rules,
    }


def rank_and_prune_candidates(
    candidates: list[dict[str, Any]],
    *,
    sim_path: pathlib.Path | str | None = None,
    policy_path: pathlib.Path | str | None = None,
    min_ms_saved: float = 0.0,
) -> dict[str, Any]:
    """Rank candidates by Simulator v3 gain and prune explicit losers.

    Fail-open: if simulator and policy files are both missing, returns all
    candidates unchanged in original order with status='skipped_missing'.
    Unmodeled candidates are kept with score=None so nothing is silently dropped.
    """
    sp, pp = resolve_paths(sim_path, policy_path)
    by_id, sim_err = _load_sim_sweeps(sp)
    policy, pol_err = _load_policy(pp)
    if sim_err and pol_err:
        return {
            "status": "skipped_missing",
            "sim_path": str(sp),
            "policy_path": str(pp),
            "reasons": [sim_err, pol_err],
            "kept": list(candidates),
            "pruned": [],
            "scores": {},
        }

    kept_rows: list[tuple[int, float, int, dict[str, Any]]] = []
    pruned: list[dict[str, str]] = []
    scores: dict[str, dict[str, Any]] = {}

    for idx, cand in enumerate(candidates):
        cname = str(cand.get("name", f"cand_{idx}"))
        kill_why = _policy_kill_reason(cand, policy)
        if kill_why:
            pruned.append({"name": cname, "reason": kill_why})
            scores[cname] = {"status": "pruned_policy", "reason": kill_why}
            continue
        lid = _match_lever_id(cand)
        sim_row = by_id.get(lid) if lid else None
        if sim_row is not None:
            ms_saved = float(sim_row.get("avg_ms_saved_step", 0.0))
            if ms_saved < min_ms_saved:
                why = f"sim_v3 {lid} ({sim_row.get('name', '')}) avg_ms_saved_step={ms_saved:.3f} < {min_ms_saved:.3f}"
                pruned.append({"name": cname, "reason": why})
                scores[cname] = {"status": "pruned_sim", "lever_id": lid, "avg_ms_saved_step": ms_saved, "reason": why}
                continue
            scores[cname] = {"status": "kept_sim", "lever_id": lid, "avg_ms_saved_step": ms_saved}
            # Modeled positive/neutral levers rank ahead of unmodeled candidates.
            kept_rows.append((0, -ms_saved, idx, cand))
        else:
            exp = cand.get("expected_pct")
            exp_val = float(exp) if isinstance(exp, (int, float)) else 0.0
            scores[cname] = {"status": "kept_unmodeled", "lever_id": lid, "avg_ms_saved_step": None}
            kept_rows.append((1, -exp_val, idx, cand))

    kept_rows.sort(key=lambda t: (t[0], t[1], t[2]))
    reasons = [x for x in (sim_err, pol_err) if x]
    return {
        "status": "ok" if not reasons else "partial",
        "sim_path": str(sp),
        "policy_path": str(pp),
        "reasons": reasons,
        "kept": [t[3] for t in kept_rows],
        "pruned": pruned,
        "scores": scores,
    }
