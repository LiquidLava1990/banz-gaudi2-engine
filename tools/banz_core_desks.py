# SPDX-License-Identifier: Apache-2.0
"""Unified 4-Gate Orchestrator for all 8 Core Silicon Engine Desks.

Runs Gate 0 (Real-Floor filter), Surrogate Silicon Simulation Search (CPU),
Gate 2 (steady-control card verification), and Gate 3 (auto Done Rule).
Model-free and stdlib only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import sys
from typing import Any

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
DESK_DIR = TOOLS_DIR / "desk"
REPO_ROOT = TOOLS_DIR.parent
if str(DESK_DIR) not in sys.path:
    sys.path.insert(0, str(DESK_DIR))

import sim_surrogate as sim  # noqa: E402

DEFAULT_REGISTRY = DESK_DIR / "desk_registry.json"


def load_registry(path: pathlib.Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def gate0_pass(baseline_ms: float, pred_gain_ms: float, step_ms: float) -> bool:
    """Drop ideas under 3% engine gain AND under 0.5 ms whole-step gain."""
    _ = step_ms
    eng_pct = (pred_gain_ms / baseline_ms * 100.0) if baseline_ms > 1e-6 else 0.0
    return eng_pct >= 3.0 or pred_gain_ms >= 0.5


def gate2_steady_ok(rows: list[dict[str, Any]], max_drift_pct: float = 0.5) -> tuple[bool, float]:
    """Require first/last control bracket and drift <= max_drift_pct."""
    done = [r for r in rows if r.get("state") in ("timed", "ratio")]
    if len(done) < 2:
        return False, 100.0
    if done[0].get("form") != done[-1].get("form"):
        return False, 100.0
    ctrls = [float(r.get("control", 0.0)) for r in done if float(r.get("control", 0.0)) > 0.0]
    if len(ctrls) < 2:
        return False, 100.0
    spread = 100.0 * (max(ctrls) - min(ctrls)) / min(ctrls)
    return spread <= max_drift_pct, spread


def gate3_is_done(
    measured_ms: float, real_floor_ms: float, window_gains_pct: list[float]
) -> tuple[bool, str]:
    """Stop a Desk automatically near real floor or after 2 flat windows."""
    if real_floor_ms > 0.0 and measured_ms <= 1.15 * real_floor_ms:
        return True, "within_15pct_real_floor"
    if len(window_gains_pct) >= 2 and all(g < 1.0 for g in window_gains_pct[-2:]):
        return True, "two_flat_windows"
    return False, "headroom_open"


def _desk_baseline_from_floor(desk: dict[str, Any], floor_doc: dict[str, Any] | None) -> tuple[float, float, float]:
    default_base = float(desk.get("default_baseline_ms", 10.0))
    default_floor = float(desk.get("default_floor_ms", 2.0))
    if not floor_doc:
        return default_base, default_floor, 56.6
    boards = floor_doc.get("boards") or []
    target_board = next((b for b in boards if b.get("label") == "decode_48_rows"), boards[0] if boards else None)
    if not target_board:
        return default_base, default_floor, 56.6
    step_ms = float(target_board.get("prof_median_ms") or target_board.get("step_path_ms") or 56.6)
    match_name = str(desk.get("floor_engine_match", "")).lower()
    if match_name:
        for eng in target_board.get("engines") or []:
            if match_name in str(eng.get("engine", "")).lower():
                return float(eng["measured_ms"]), float(eng["physical_floor_ms"]), step_ms
    return default_base, default_floor, step_ms


def _load_surrogate(desk_id: str, table_path: pathlib.Path, baseline_ms: float, floor_ms: float) -> sim.SurrogateModel:
    model = sim.SurrogateModel()
    if not table_path.exists():
        return model
    for raw in table_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("state") in ("timed", "ratio") and isinstance(rec.get("ms"), (int, float)):
            form = rec.get("form") or {}
            phys = sim.predict_physics_us(desk_id, form, baseline_ms=baseline_ms, floor_ms=floor_ms)
            model.add_observation(form, measured_us=float(rec["ms"]) * 1e3, physics_us=phys)
    model.fit()
    return model


def _run_one_desk(
    desk: dict[str, Any],
    floor_doc: dict[str, Any] | None,
    out_dir: pathlib.Path,
    budget: int,
    top_k: int,
) -> dict[str, Any]:
    desk_id = desk["id"]
    mpath = REPO_ROOT / desk["method"]
    mconf = json.loads(mpath.read_text(encoding="utf-8"))
    base_ms, floor_ms, step_ms = _desk_baseline_from_floor(desk, floor_doc)
    d_out = out_dir / desk_id
    d_out.mkdir(parents=True, exist_ok=True)
    table_path = d_out / "desk_table.jsonl"
    sur = _load_surrogate(desk_id, table_path, base_ms, floor_ms)
    ranked = sim.search_candidates(desk_id, mconf, sur, base_ms, floor_ms, budget=budget, top_k=top_k)
    passed = [r for r in ranked if gate0_pass(base_ms, r["pred_gain_ms"], step_ms)]
    done, reason = gate3_is_done(base_ms, floor_ms, [])
    manifest = {
        "desk_id": desk_id,
        "name": desk["name"],
        "kind": desk["kind"],
        "card_slots": desk["card_slots"],
        "baseline_ms": round(base_ms, 3),
        "real_floor_ms": round(floor_ms, 3),
        "headroom_ms": round(max(0.0, base_ms - floor_ms), 3),
        "evaluated": budget,
        "gate0_passed": len(passed),
        "done": done,
        "status": "DONE" if done else ("SIM_READY" if passed else "BELOW_GATE0"),
        "done_reason": reason,
        "top_candidate": passed[0] if passed else (ranked[0] if ranked else None),
        "candidates": passed if passed else ranked[:3],
    }
    (d_out / "top_candidates.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (d_out / "card_manifest.json").write_text(
        json.dumps({"desk_id": desk_id, "kind": desk["kind"], "forms": [c["form"] for c in manifest["candidates"]]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def render_desk_board(results: list[dict[str, Any]]) -> str:
    lines = [
        "# 8-Desk Core Engine Board (Gate 0 + Surrogate Silicon Simulation)",
        "",
        "| Desk | Kind | Cards | Base ms | Real Floor ms | Headroom ms | Best Sim ms | Pred Gain % | Gate0 | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(results, key=lambda x: x["headroom_ms"], reverse=True):
        top = r.get("top_candidate") or {}
        best_ms = f"{top.get('pred_ms', r['baseline_ms']):.2f}"
        gain_pct = f"{top.get('pred_gain_pct', 0.0):.1f}"
        lines.append(
            f"| {r['name']} | `{r['kind']}` | {r['card_slots']} | {r['baseline_ms']:.2f} | "
            f"{r['real_floor_ms']:.2f} | {r['headroom_ms']:.2f} | {best_ms} | {gain_pct} | {r['gate0_passed']} | {r['status']} |"
        )
    return "\n".join(lines)


def _cmd_judge(args: argparse.Namespace, reg: dict[str, Any]) -> int:
    desk = next((d for d in reg["desks"] if d["id"] == args.desk), None)
    if desk is None:
        raise SystemExit(f"unknown desk {args.desk!r}")
    rows = [json.loads(ln) for ln in args.table.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ok, spread = gate2_steady_ok(rows)
    print(json.dumps({"desk": args.desk, "steady_ok": ok, "drift_pct": round(spread, 3), "rows": len(rows)}, indent=2))
    return 0 if ok else 5


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified 4-Gate Orchestrator for all 8 Core Desks")
    p.add_argument("--registry", type=pathlib.Path, default=DEFAULT_REGISTRY)
    p.add_argument("--list", action="store_true")
    p.add_argument("--run-sim", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--judge-card", action="store_true")
    p.add_argument("--desk", default="all")
    p.add_argument("--budget", type=int, default=500)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--floor-json", type=pathlib.Path, default=None)
    p.add_argument("--table", type=pathlib.Path, default=None)
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("desks"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = load_registry(args.registry)
    if args.judge_card:
        if not args.table:
            raise SystemExit("--judge-card requires --table")
        return _cmd_judge(args, reg)
    if args.list:
        for d in reg["desks"]:
            print(f"{d['id']:20s} {d['kind']:12s} {d['card_slots']:10s} {d['name']}")
        return 0
    if args.status:
        items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.out_dir.glob("*/top_candidates.json"))]
        print(render_desk_board(items))
        return 0
    if args.run_sim:
        selected = reg["desks"] if args.desk == "all" else [d for d in reg["desks"] if d["id"] == args.desk]
        if not selected:
            raise SystemExit(f"unknown desk {args.desk!r}")
        floor_doc = json.loads(args.floor_json.read_text(encoding="utf-8")) if args.floor_json else None
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=min(8, len(selected))) as pool:
            results = list(pool.map(lambda d: _run_one_desk(d, floor_doc, args.out_dir, args.budget, args.top), selected))
        board_md = render_desk_board(results)
        (args.out_dir / "desk_board.json").write_text(json.dumps({"desks": results}, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "DESK_BOARD.md").write_text(board_md + "\n", encoding="utf-8")
        print(board_md)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
