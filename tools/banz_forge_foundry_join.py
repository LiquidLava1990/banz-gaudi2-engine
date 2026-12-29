#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Join Banz Forge settings tuning to the Foundry step optimizer.

Given a model topology / live serving profile, this tool:
  1. Computes the canonical deduplicated `--steps` list (decode row counts, rounded mixed
     prompt+draft buckets, and prompt prefill pieces) independent of chat split.
  2. Builds the exact `banz_step_player --foundry` invocation (dry-run or card-framed).
  3. Optionally builds the end-to-end 4-stage onboarding pipeline spec chaining
     Forge settings tune -> 8 Core Desks floor gate -> Foundry step optimizer ->
     Form recipe validation/copy (dry-run by default; refuses live mode without explicit card).
  4. Copies verified `best.<step>.txt` form files into the model's release `forms/` directory,
     refusing any file that lacks the `foundry 1` header or drops a launch.

Model agnostic, stdlib only, zero card access on its own.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import banz_sim_gate0 as sim_gate0  # noqa: E402


def bucket_rows(rows: int, bucket: int) -> int:
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if bucket <= 1:
        return rows
    return ((rows + bucket - 1) // bucket) * bucket


def canonical_steps(
    decode_rows: list[int],
    mixed_rows: list[int] | None = None,
    prefill_depths: list[int] | None = None,
    row_bucket: int = 16,
    piece_rows: int = 256,
) -> list[str]:
    """Return deduplicated `--steps` tokens covering decode, mixed, and prefill steps."""
    if row_bucket < 0 or row_bucket > 4096:
        raise ValueError(f"row_bucket out of range: {row_bucket}")
    seen: list[str] = []
    decode_seen: set[int] = set()
    for r in decode_rows:
        if r <= 0:
            raise ValueError(f"decode row count must be positive: {r}")
        if r not in decode_seen:
            decode_seen.add(r)
            seen.append(str(r))
    for r in mixed_rows or []:
        br = bucket_rows(r, row_bucket)
        if br not in decode_seen:
            decode_seen.add(br)
            seen.append(str(br))
    for depth in prefill_depths or []:
        if depth <= 0:
            raise ValueError(f"prefill depth must be positive: {depth}")
        tok = f"p{depth}"
        if tok not in seen:
            seen.append(tok)
    if piece_rows <= 0:
        raise ValueError(f"piece_rows must be positive: {piece_rows}")
    return seen


def validate_form_text(text: str) -> tuple[bool, str]:
    """Reject malformed or fault-injected step form files before release staging."""
    if not text.startswith("foundry 1\n"):
        return False, "missing 'foundry 1' header"
    for line in text.splitlines():
        if line.startswith("record ") and "drop " in line:
            return False, f"planted drop rule in record: {line}"
        if line.startswith("says ") and "drop " in line:
            return False, f"planted drop rule in says: {line}"
    if "\ngroup " not in text and "\njob " not in text:
        return False, "no job or group entries"
    return True, "ok"


def inspect_forms_dir(foundry_dir: pathlib.Path) -> dict[str, Any]:
    """Validate `best.*.txt` form files in foundry_dir without copying them."""
    if not foundry_dir.is_dir():
        return {
            "status": "missing",
            "accepted": [],
            "rejected": {},
            "count": 0,
            "reason": f"foundry_dir not found: {foundry_dir}",
        }
    accepted: list[str] = []
    rejected: dict[str, str] = {}
    for path in sorted(foundry_dir.glob("best.*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        ok, why = validate_form_text(text)
        if not ok:
            rejected[path.name] = why
            continue
        accepted.append(path.name)
    if not accepted and not rejected:
        return {
            "status": "missing",
            "accepted": [],
            "rejected": {},
            "count": 0,
            "reason": f"no best.*.txt form files in {foundry_dir}",
        }
    if rejected:
        return {
            "status": "invalid",
            "accepted": accepted,
            "rejected": rejected,
            "count": len(accepted),
            "reason": f"rejected {len(rejected)} invalid form file(s)",
        }
    return {
        "status": "valid",
        "accepted": accepted,
        "rejected": {},
        "count": len(accepted),
        "reason": None,
    }


def build_foundry_cmd(
    *,
    player_bin: str,
    spec_path: str,
    pack_dir: str,
    elfs_dir: str,
    tokens_path: str,
    foundry_dir: str,
    steps: list[str],
    piece_rows: int = 256,
    seconds: int = 300,
    runs: int = 20,
    dry: bool = True,
    key: str = "forge_join",
    builds: str = "",
) -> list[str]:
    if not steps:
        raise ValueError("steps list must not be empty")
    cmd = [
        player_bin,
        "--spec", spec_path,
        "--pack", pack_dir,
        "--elfs", elfs_dir,
        "--tokens", tokens_path,
        "--steps", ",".join(steps),
        "--rows", str(piece_rows),
        "--runs", str(runs),
        "--seconds", str(seconds),
        "--foundry", foundry_dir,
        "--key", key,
    ]
    if builds:
        cmd.extend(["--builds", builds])
    if dry:
        cmd.append("--dry")
    return cmd


def build_onboarding_pipeline(
    *,
    model_id: str,
    stage_dir: str,
    out_dir: pathlib.Path,
    steps: list[str],
    port: int = 8080,
    piece_rows: int = 256,
    player_bin: str = "banz_step_player",
    spec_path: str = "spec.json",
    pack_dir: str = "pack",
    elfs_dir: str = "elfs",
    tokens_path: str = "tokens.bin",
    seconds: int = 300,
    runs: int = 20,
    desk_budget: int = 500,
    floor_json: pathlib.Path | None = None,
    with_core_desks: bool = True,
    live: bool = False,
    card: int | None = None,
    core_desks_passed: bool | None = None,
    promote_from: pathlib.Path | None = None,
    release_forms_dir: pathlib.Path | None = None,
    strict_checks: bool = False,
    use_sim_gate0: bool = False,
    sim_path: pathlib.Path | None = None,
    policy_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build the ordered 4-stage onboarding pipeline spec (dry-run by default).

    Stages:
      1. Forge settings tune (`tools/banz_forge_tune.py`)
      2. 8 Core Desks floor gate (`tools/banz_core_desks.py`)
      3. Foundry step optimizer (`banz_step_player --foundry`)
      4. Form recipe validation/copy (`promote_forms`)

    Live execution requires an explicit non-negative `card` index so cards are
    never accessed silently.
    """
    if not model_id.strip():
        raise ValueError("model_id must not be empty")
    if not stage_dir.strip():
        raise ValueError("stage_dir must not be empty")
    if port <= 0 or port > 65535:
        raise ValueError(f"port out of range: {port}")
    if desk_budget <= 0:
        raise ValueError(f"desk_budget must be positive: {desk_budget}")
    if not steps:
        raise ValueError("steps list must not be empty")
    if live and card is None:
        raise ValueError("live onboarding pipeline requires explicit card index")
    if card is not None and card < 0:
        raise ValueError(f"card index must be non-negative: {card}")

    dry = not live
    tune_dir = out_dir / "tune"
    desks_dir = out_dir / "desks"
    foundry_dir = out_dir / "foundry"
    target_forms_dir = release_forms_dir or (out_dir / "forms")

    forge_cmd = [
        "python3", "-I", "tools/banz_forge_tune.py",
        "--model", model_id,
        "--stage", stage_dir,
        "--port", str(port),
        "--out", str(tune_dir),
    ]
    if card is not None:
        forge_cmd.extend(["--card", str(card)])
    if use_sim_gate0:
        forge_cmd.append("--sim-gate0")
        if sim_path is not None:
            forge_cmd.extend(["--sim-path", str(sim_path)])
        if policy_path is not None:
            forge_cmd.extend(["--policy-path", str(policy_path)])
    if dry:
        forge_cmd.append("--dry-run")
    else:
        forge_cmd.append("--write-card-script")

    desks_cmd = [
        "python3", "-I", "tools/banz_core_desks.py",
        "--run-sim",
        "--desk", "all",
        "--budget", str(desk_budget),
        "--out-dir", str(desks_dir),
    ]
    if floor_json is not None:
        desks_cmd.extend(["--floor-json", str(floor_json)])

    foundry_cmd = build_foundry_cmd(
        player_bin=player_bin,
        spec_path=spec_path,
        pack_dir=pack_dir,
        elfs_dir=elfs_dir,
        tokens_path=tokens_path,
        foundry_dir=str(foundry_dir),
        steps=steps,
        piece_rows=piece_rows,
        seconds=seconds,
        runs=runs,
        dry=dry,
        key=f"forge_{model_id}",
    )

    if not with_core_desks:
        gate_status = "skipped"
    elif core_desks_passed is True:
        gate_status = "passed"
    elif core_desks_passed is False:
        gate_status = "failed"
    else:
        gate_status = "pending"

    if promote_from is not None:
        form_check = inspect_forms_dir(promote_from)
        form_status = str(form_check["status"])
    else:
        form_check = {"status": "pending", "accepted": [], "rejected": {}, "count": 0, "reason": None}
        form_status = "pending"

    rejection_reason: str | None = None
    if gate_status == "failed":
        rejection_reason = "8 Core Desks floor gate failed"
    elif form_status in ("missing", "invalid"):
        rejection_reason = str(form_check["reason"])

    if strict_checks and rejection_reason is not None:
        raise ValueError(rejection_reason)

    blocked = rejection_reason is not None
    stages = [
        {
            "index": 1,
            "id": "forge_tune",
            "name": "Forge settings tune",
            "enabled": True,
            "dry_run": dry,
            "uses_card": bool(live),
            "cmd": forge_cmd,
            "outputs": [str(tune_dir / "tune.md")],
        },
        {
            "index": 2,
            "id": "core_desks_gate",
            "name": "8 Core Desks floor gate",
            "enabled": bool(with_core_desks),
            "dry_run": True,
            "uses_card": False,
            "status": gate_status,
            "cmd": desks_cmd if with_core_desks else [],
            "outputs": [str(desks_dir)] if with_core_desks else [],
        },
        {
            "index": 3,
            "id": "foundry_optimize",
            "name": "Foundry step optimizer",
            "enabled": gate_status != "failed",
            "dry_run": dry,
            "uses_card": bool(live) and gate_status != "failed",
            "cmd": foundry_cmd,
            "outputs": [str(foundry_dir)],
        },
        {
            "index": 4,
            "id": "form_validate_copy",
            "name": "Form recipe validation and copy",
            "enabled": not blocked,
            "dry_run": True,
            "uses_card": False,
            "status": form_status,
            "source_dir": str(promote_from) if promote_from is not None else str(foundry_dir),
            "target_dir": str(target_forms_dir),
            "cmd": [],
            "outputs": [str(target_forms_dir)],
            "form_check": form_check,
        },
    ]

    gate0_report = (
        sim_gate0.build_default_report(sim_path=sim_path, policy_path=policy_path)
        if use_sim_gate0
        else None
    )
    return {
        "schema": "banz_onboarding_pipeline_v1",
        "model_id": model_id,
        "dry_run": dry,
        "live": bool(live),
        "card": card,
        "with_core_desks": bool(with_core_desks),
        "steps": list(steps),
        "step_count": len(steps),
        "gate_status": gate_status,
        "form_status": form_status,
        "ready_for_promote": not blocked and (form_status == "valid"),
        "rejection_reason": rejection_reason,
        "sim_gate0": gate0_report,
        "stages": stages,
    }


def promote_forms(foundry_dir: pathlib.Path, release_forms_dir: pathlib.Path) -> dict[str, Any]:
    """Copy validated `best.*.txt` form files into release_forms_dir."""
    if not foundry_dir.is_dir():
        raise FileNotFoundError(f"foundry_dir not found: {foundry_dir}")
    release_forms_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[str] = []
    rejected: dict[str, str] = {}
    for path in sorted(foundry_dir.glob("best.*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        ok, why = validate_form_text(text)
        if not ok:
            rejected[path.name] = why
            continue
        shutil.copy2(path, release_forms_dir / path.name)
        accepted.append(path.name)
    builds_src = foundry_dir / "builds"
    if builds_src.is_dir():
        builds_dst = release_forms_dir / "builds"
        if builds_dst.exists():
            shutil.rmtree(builds_dst)
        shutil.copytree(builds_src, builds_dst)
    return {"accepted": accepted, "rejected": rejected, "count": len(accepted)}


def write_join_manifest(
    out_dir: pathlib.Path,
    *,
    model_id: str,
    steps: list[str],
    row_bucket: int,
    piece_rows: int,
    foundry_cmd: list[str],
    release_forms_dir: str,
    pipeline: dict[str, Any] | None = None,
) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "banz_forge_foundry_join_v1",
        "model_id": model_id,
        "steps": steps,
        "step_count": len(steps),
        "env_recommended": {
            "BANZ_CORE_DECODER_STEP_FORMS": release_forms_dir,
            "BANZ_CORE_DECODER_STEP_FORMS_BY_ROWS": "1",
            "BANZ_CORE_DECODER_STEP_ROW_BUCKET": str(row_bucket),
        },
        "piece_rows": piece_rows,
        "foundry_cmd": foundry_cmd,
    }
    if pipeline is not None:
        manifest["pipeline"] = pipeline
    path = out_dir / "foundry_plan.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def _parse_int_csv(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default="generic_model")
    p.add_argument("--stage-dir", default="stage")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--card", type=int, default=None, help="explicit card index required when --live is set")
    p.add_argument("--decode-rows", default="1,4,8,12,16,24,32,48,64")
    p.add_argument("--mixed-rows", default="")
    p.add_argument("--mixed-range", default="182:233", help="inclusive start:end range for mixed prompt+draft rows")
    p.add_argument("--prefill-depths", default="4096,14000")
    p.add_argument("--row-bucket", type=int, default=16)
    p.add_argument("--piece-rows", type=int, default=256)
    p.add_argument("--player-bin", default="banz_step_player")
    p.add_argument("--spec", default="spec.json")
    p.add_argument("--pack", default="pack")
    p.add_argument("--elfs", default="elfs")
    p.add_argument("--tokens", default="tokens.bin")
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--desk-budget", type=int, default=500)
    p.add_argument("--floor-json", type=pathlib.Path, default=None)
    p.add_argument(
        "--with-core-desks",
        action="store_true",
        help="emit the 4-stage onboarding pipeline spec including the 8 Core Desks floor gate",
    )
    p.add_argument("--live", action="store_true", help="omit --dry from emitted foundry command (requires --card)")
    p.add_argument("--out-dir", required=True, type=pathlib.Path)
    p.add_argument("--promote-from", type=pathlib.Path, default=None)
    p.add_argument("--release-forms-dir", type=pathlib.Path, default=None)
    p.add_argument("--sim-gate0", action="store_true", help="enable Simulator v3 Gate 0 ranking/pruning hook (or BANZ_FORGE_SIM_GATE0=1)")
    p.add_argument("--sim-path", type=pathlib.Path, default=None, help="override path to gaudi2_stack_sim.py")
    p.add_argument("--policy-path", type=pathlib.Path, default=None, help="override path to gaudi2_regime_policy_mc_v3.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mixed = _parse_int_csv(args.mixed_rows)
    if args.mixed_range:
        lo_s, hi_s = args.mixed_range.split(":", 1)
        lo, hi = int(lo_s), int(hi_s)
        if hi < lo or lo <= 0:
            raise ValueError(f"invalid mixed_range: {args.mixed_range}")
        mixed.extend(range(lo, hi + 1))
    steps = canonical_steps(
        _parse_int_csv(args.decode_rows),
        mixed,
        _parse_int_csv(args.prefill_depths),
        row_bucket=args.row_bucket,
        piece_rows=args.piece_rows,
    )
    release_dir = args.release_forms_dir or (args.out_dir / "forms")
    pipeline: dict[str, Any] | None = None
    if args.with_core_desks:
        pipeline = build_onboarding_pipeline(
            model_id=args.model_id,
            stage_dir=args.stage_dir,
            out_dir=args.out_dir,
            steps=steps,
            port=args.port,
            piece_rows=args.piece_rows,
            player_bin=args.player_bin,
            spec_path=args.spec,
            pack_dir=args.pack,
            elfs_dir=args.elfs,
            tokens_path=args.tokens,
            seconds=args.seconds,
            runs=args.runs,
            desk_budget=args.desk_budget,
            floor_json=args.floor_json,
            with_core_desks=True,
            live=args.live,
            card=args.card,
            promote_from=args.promote_from,
            release_forms_dir=release_dir,
            strict_checks=False,
            use_sim_gate0=sim_gate0.sim_gate0_enabled(args.sim_gate0),
            sim_path=args.sim_path,
            policy_path=args.policy_path,
        )
        cmd = list(pipeline["stages"][2]["cmd"])
    else:
        cmd = build_foundry_cmd(
            player_bin=args.player_bin,
            spec_path=args.spec,
            pack_dir=args.pack,
            elfs_dir=args.elfs,
            tokens_path=args.tokens,
            foundry_dir=str(args.out_dir / "foundry"),
            steps=steps,
            piece_rows=args.piece_rows,
            seconds=args.seconds,
            runs=args.runs,
            dry=not args.live,
            key=f"forge_{args.model_id}",
        )
    manifest = write_join_manifest(
        args.out_dir,
        model_id=args.model_id,
        steps=steps,
        row_bucket=args.row_bucket,
        piece_rows=args.piece_rows,
        foundry_cmd=cmd,
        release_forms_dir=str(release_dir),
        pipeline=pipeline,
    )
    result: dict[str, Any] = {"manifest": str(manifest), "steps": steps, "step_count": len(steps)}
    if pipeline is not None:
        result["pipeline"] = pipeline
    if args.promote_from is not None:
        result["promoted"] = promote_forms(args.promote_from, release_dir)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
