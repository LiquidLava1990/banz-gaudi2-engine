"""curve.json (the cost table the shape planner reads), curve.md, soak.json and kv.json writers. Stdlib only.

curve.json, schema banz.curve/1:
  targets  {counts, max_chats, weights, missing_counts, complete}   the counts the owner wants fast, weighted equally
  curves   {mix: {rows, steps, fit}}      rows: one per chat count; steps: median step ms for each (bucket, rows);
                                          fit: step ms = fixed_ms + per_row_ms x rows over steps, or null
  findings, gaps, verdict (PASS, HOLES, INCOMPLETE, HANG, DOWN), hang;
  targets.missing_counts lists the counts from 1 up to the layout max that were not measured (verdict INCOMPLETE)
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

from banz_curve_model import CURVE_SCHEMA, CountRow, Finding, StepGroup
from banz_curve_rules import CurveEval


@dataclass
class MixCurve:
    rows: list[CountRow]
    groups: list[StepGroup]
    result: CurveEval = field(default_factory=CurveEval)


def step_entry(group: StepGroup) -> dict:
    share = group.padded_share
    return {"bucket": group.bucket, "rows": group.rows, "n": group.n, "ms": round(group.ms, 2), "chats": group.chats,
            "padded_share": None if share is None else round(share, 4)}


def mix_doc(curve: MixCurve) -> dict:
    return {"rows": [r.to_dict() for r in curve.rows], "steps": [step_entry(g) for g in curve.groups],
            "fit": curve.result.fit}


def make_targets(counts: list[int], top: int | None) -> dict:
    """The counts asked for and the counts from 1 up to the top that nobody asked for (each must be a point of the curve)."""
    asked = sorted(c for c in counts if top is None or c <= top)
    ceiling = top if top is not None else (asked[-1] if asked else 0)
    missing = [c for c in range(1, ceiling + 1) if c not in asked]
    return {"counts": asked, "max_chats": top, "weights": "equal", "missing_counts": missing, "complete": not missing}


def verdict_of(curves: dict[str, MixCurve], hang: dict | None, targets: dict) -> str:
    if hang:
        return hang["kind"]
    if any(r.holes for c in curves.values() for r in c.rows):
        return "HOLES"
    return "PASS" if targets["complete"] else "INCOMPLETE"


def curve_doc(meta: dict, targets: dict, rules: dict, curves: dict[str, MixCurve], hang: dict | None) -> dict:
    findings: list[Finding] = [f for c in curves.values() for f in c.result.findings]
    return {"schema": CURVE_SCHEMA, **meta, "targets": targets,
            "rules": {"holes": rules["holes"], "gap": rules["gap"], "steps": rules["steps"]},
            "curves": {name: mix_doc(c) for name, c in curves.items()},
            "findings": [f.to_dict() for f in findings],
            "gaps": [g for c in curves.values() for g in c.result.gaps],
            "verdict": verdict_of(curves, hang, targets),
            "holes": sum(1 for c in curves.values() for r in c.rows if r.holes), "hang": hang}


def _num(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _row_line(row: dict) -> str:
    share = "-" if row["padded_share"] is None else f"{row['padded_share']:.0%}"
    cells = [row["count"], _num(row["aggregate_tps"]), _num(row["per_chat_tps"]), _num(row["p99_gap_ms"], 0),
             _num(row["step_ms"]), row["rows"] if row["rows"] is not None else "-",
             row["bucket"] if row["bucket"] is not None else "-", share, row["fallback"],
             "-" if row["accepted_share"] is None else f"{row['accepted_share']:.0%}",
             ", ".join(row["holes"]) or ("beyond target" if row["beyond_target"] else "")]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def render_md(doc: dict) -> str:
    out = [f"# Curve gate: {doc['layout']} {doc['mode']}, verdict {doc['verdict']}", ""]
    for mix, body in doc["curves"].items():
        out += [f"## {mix}", "", "| count | aggregate tok/s | per chat tok/s | p99 gap ms | step ms | rows | bucket | "
                "padded | fallback | accepted | holes |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        out += [_row_line(r) for r in body["rows"]]
        fit = body["fit"]
        out += ["", "step ms = " + (f"{fit['fixed_ms']} + {fit['per_row_ms']} x rows (rms {fit['rms_ms']} ms)" if fit
                                    else "no fit (fewer than 3 row counts)"), ""]
    missing = doc["targets"]["missing_counts"]
    if missing:
        out += [f"**Counts not measured: {', '.join(str(c) for c in missing)}. Every count from 1 up must be a point of the curve.**", ""]
    out += ["## Findings", ""] + [f"- {f['rule']} ({f['mix']}) {f['text']}" for f in doc["findings"]]
    out += [f"- {g['text']} ({g['mix']})" for g in doc["gaps"]]
    if doc.get("hang"):
        out += ["", f"**{doc['hang']['message']}**"]
    return "\n".join(out) + "\n"


def write_curve(out_dir: str | pathlib.Path, doc: dict) -> None:
    folder = pathlib.Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "curve.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (folder / "curve.md").write_text(render_md(doc), encoding="utf-8")


def write_doc(out_dir: str | pathlib.Path, name: str, doc: dict) -> None:
    """soak.json or kv.json."""
    folder = pathlib.Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(doc, indent=1), encoding="utf-8")
