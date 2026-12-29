#!/usr/bin/env python3
"""Forge tuner: banz_forge.py tune --model M --stage DIR --port N [--layout L] [--card C] [--out DIR] ...

Starts from the model's live release (levers/releases.json) and tries every register candidate for the model and
layout (levers/register.json, state candidate) one at a time as base, on, base, on, each run the chat count curve of
the layout (all chats tok/s and first token). A switch is kept only when it wins over the noise of its own base runs
(gates/tune_rules.json). Then all winners together: the curve, and the long answer cases at 8 chats and at 1 chat,
where no case may do worse than the base. Writes profile.json, profile.env and tune.md into --out. Stops at the first
hang (exit 3); live comes back through the card frame of the queue script.
An adapter with STRATEGY "groups" (every arm a long boot) measures all candidates as one group first and leaves one
part out an arm only where the group's gain does not add up (banz_forge_tune_groups.py).

Modes: --dry-run --recorded INDEX answers from recorded results, no card. --write-card-script writes card_run.sh and
prints the queue command, starts nothing. --in-frame runs on the card, only inside the queue script's frame.
Model specifics live in tools/forge_tune_adapters/<model>.py. Exit: 0 pass or nothing gained, 1 fail or incomplete,
2 bad input, 3 hang. Stdlib only; run with python3 -I.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import shlex
import sys
import time
from types import ModuleType
from typing import Callable

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banz_forge_tune_groups as groups  # noqa: E402
import banz_forge_tune_judge as judge  # noqa: E402
import banz_forge_tune_runners as runners  # noqa: E402
import banz_sim_gate0 as sim_gate0  # noqa: E402
import lever_register as reg  # noqa: E402

# A package beside this file (stdlib only, like every module here); loaded as banz_forge.py loads banz_forge_layouts.
forge_tune_adapters = importlib.import_module("forge_tune_adapters")

TREE = HERE.parent
SCHEMA = "banz.tune_profile/1"
EXIT = {"PASS": 0, "NO GAIN": 0, "NO CANDIDATES": 0, "FAIL": 1, "INCOMPLETE": 1, "HANG": 3}


def skip_reason(entry: dict, status: dict, base: dict[str, str], kernel_ok: Callable[[str], bool],
                others: frozenset[str] = frozenset(), taken: dict[str, str] | None = None) -> str:
    """Why a candidate cannot be tried. others: candidates of the same group (they meet needs); taken: the switches
    the group already sets (they count for may-not-combine like the base)."""
    name, value = entry["name"], status["value"]
    if base.get(name) == value:
        return f"already live at {value}"
    for kernel in entry["needs"]["kernels"]:
        if not kernel_ok(kernel):
            return f"kernel {kernel} missing in the stage"
    with_set = status.get("with", {})
    for need, spec in entry["needs"]["switches"].items():
        if need not in base and need not in with_set and need not in others:
            return f"needs {need}={spec} (not in the base)"
    pool = {**base, **(taken or {})}
    for clash in entry["conflicts"]:
        other, _, other_value = str(clash).partition("=")
        if other in pool and (not other_value or pool[other] == other_value):
            return f"may not combine with {clash}"
    return ""


def plan_pass(entries: list[tuple[dict, dict]], base: dict[str, str], kernel_ok: Callable[[str], bool],
              others: frozenset[str], fixed: frozenset[str]) -> dict:
    plan: dict = {"try": [], "skipped": {}}
    taken: dict[str, str] = {}
    owner = {k: e["name"] for e, s in entries if e["name"] in others for k in s.get("with", {})}
    for entry, status in entries:
        why = "hard set in the live wrapper: an arm cannot change it" if entry["name"] in fixed else ""
        why = why or (f"set with {owner[entry['name']]} in the group" if entry["name"] in owner else "")
        why = why or skip_reason(entry, status, base, kernel_ok, others, taken if others else None)
        if why:
            plan["skipped"][entry["name"]] = why
            continue
        changes = {entry["name"]: status["value"], **status.get("with", {})}
        taken.update(changes)
        plan["try"].append({"name": entry["name"], "value": status["value"], "changes": changes,
                            "reason": status.get("reason", ""), "web": status.get("web", []),
                            "expected_pct": status.get("expected_pct"), "needs": sorted(entry["needs"]["switches"])})
    return plan


def plan_candidates(register: dict, model: str, layout: str, base: dict[str, str], kernel_ok: Callable[[str], bool],
                    group: bool = False, fixed: frozenset[str] = frozenset()) -> dict:
    """Candidates to try, each with the switches it sets, and the skipped ones with the reason. In a group a need may be
    met by another candidate that stays in the group; passes repeat until no candidate drops out."""
    entries = [(e, e["status"][model]) for e in reg.candidates(register, model, layout)]
    others = frozenset(e["name"] for e, _ in entries) if group else frozenset()
    plan = plan_pass(entries, base, kernel_ok, others, frozenset(fixed))
    for _ in range(len(entries) if group else 0):  # each pass can only drop candidates whose need left the group
        kept = frozenset(c["name"] for c in plan["try"])
        if kept == others:
            break
        others = kept
        plan = plan_pass(entries, base, kernel_ok, others, frozenset(fixed))
    return plan


def schedule(cands: list[dict]) -> list[dict]:
    arms = []
    for i, cand in enumerate(cands):
        for k in (1, 2):
            arms.append({"tag": f"base_{2 * i + k}", "changes": {}, "role": "base", "cand": cand["name"]})
            arms.append({"tag": f"{cand['name']}_{k}", "changes": cand["changes"], "role": "on", "cand": cand["name"]})
    return arms


class Session:
    """One tune session: candidates, then the final set; outputs written whatever the end."""

    def __init__(self, cfg: dict, rules: dict, runner: runners.Runner) -> None:
        self.cfg, self.rules, self.runner = cfg, rules, runner
        self.base_acc: dict | None = cfg.get("base_accuracy")
        self.base_runs: list[dict] = []
        self.arms: list[dict] = []
        self.verdicts: dict[str, dict] = {}
        self.final: dict | None = None
        self.notes: list[str] = []
        self.hang = ""
        self.spent = 0
        self.cands: list[dict] = []
        self.group: dict | None = None
        self.grouped = cfg.get("strategy", "single") == "groups"

    def long_steps(self) -> list[tuple]:
        return [("long", chats) for chats in self.cfg["accuracy_chats"]]

    def cost(self, steps: list[tuple]) -> int:
        return self.cfg["arm_s"] + self.cfg["long_s"] * sum(1 for s in steps if s[0] == "long")

    def fixed_cost(self) -> int:
        """The final set (curve and long cases) plus the base long cases when none were given."""
        fixed = self.cost([("speed",), *self.long_steps()])
        return fixed + (0 if self.base_acc else self.cost(self.long_steps()) - self.cfg["arm_s"])

    def fit_budget(self, cands: list[dict]) -> list[dict]:
        """Candidates that fit the card time budget with the final set (None: no budget, a dry run)."""
        estimate = self.fixed_cost() + 4 * self.cfg["arm_s"] * len(cands)
        self.notes.append(f"card time of this plan: about {round(estimate / 60)} min (ESTIMATE)")
        if self.cfg["budget_s"] is None:
            return cands
        room = self.cfg["budget_s"] - self.fixed_cost()
        n = max(0, min(len(cands), room // (4 * self.cfg["arm_s"]))) if room > 0 else 0
        for cand in cands[n:]:
            self.verdicts[cand["name"]] = {"verdict": "not tried: time budget", "incomplete": True}
        return cands[:n]

    def run_one(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict:
        start = time.monotonic()
        result = self.runner.run_arm(tag, changes, steps)
        self.spent += self.cost(steps)
        speed = result.get("speed")
        self.arms.append({"tag": tag, "changes": changes, "steps": [list(s) for s in steps],
                          "wall_s": round(time.monotonic() - start, 1), "speed": speed,
                          "long": {str(k): v for k, v in result.get("long", {}).items()}})
        return result

    def base_steps(self) -> list[tuple]:
        if self.base_acc is None and not self.base_runs:
            return [("speed",), *self.long_steps()]
        return [("speed",)]

    def take_base(self, result: dict) -> dict | None:
        """A base arm's result: its long cases become the base answers, its curve joins the base runs."""
        if result.get("long"):
            self.base_acc = {k: v for k, v in result["long"].items() if v is not None} or None
        speed = result.get("speed")
        if speed is not None:
            self.base_runs.append(speed)
        return speed

    def try_candidates(self, cands: list[dict]) -> list[dict]:
        """One at a time: base, on, base, on for each; the winners."""
        runs: dict[str, dict[str, list]] = {c["name"]: {"base": [], "on": []} for c in cands}
        for arm in schedule(cands):
            steps = self.base_steps() if arm["role"] == "base" else [("speed",)]
            result = self.run_one(arm["tag"], arm["changes"], steps)
            speed = self.take_base(result) if arm["role"] == "base" else result.get("speed")
            if speed is not None:
                runs[arm["cand"]][arm["role"]].append(speed)
        for cand in cands:
            got = runs[cand["name"]]
            self.verdicts[cand["name"]] = judge.judge_candidate(got["base"], got["on"], self.cfg["counts"], self.rules)
        return [c for c in cands if self.verdicts[c["name"]]["verdict"] == "win"]

    def run_final(self, winners: list[dict]) -> None:
        changes: dict[str, str] = {}
        for cand in winners:
            changes.update(cand["changes"])
        result = self.run_one("final", changes, [("speed",), *self.long_steps()])
        final: dict = {"changes": changes, "accuracy": {}, "worse_cases": {}}
        speed = result.get("speed")
        final["speed"] = judge.speed_summary(self.base_runs, speed, self.cfg["counts"]) if speed else None
        for chats in self.cfg["accuracy_chats"]:
            got, base = result["long"].get(chats), (self.base_acc or {}).get(chats)
            if got is None or base is None:
                final["accuracy"][str(chats)] = "not checked"
                continue
            worse = judge.accuracy_regressions(base, got)
            final["worse_cases"][str(chats)] = worse
            final["accuracy"][str(chats)] = f"{sum(got.values())} of {len(got)}, {len(worse)} worse than base"
        self.final = final

    def end_verdict(self, cut: bool) -> str:
        if self.hang:
            return "HANG"
        if self.final is None:
            return "INCOMPLETE" if cut or any(v.get("incomplete") for v in self.verdicts.values()) else "NO GAIN"
        if any(self.final["worse_cases"].values()):
            return "FAIL"
        if "not checked" in self.final["accuracy"].values() or cut:
            return "INCOMPLETE"
        return "INCOMPLETE" if any(v.get("incomplete") for v in self.verdicts.values()) else "PASS"

    def run(self, cands: list[dict]) -> int:
        self.cands = list(cands)
        if not cands:
            self.notes.append(nothing_to_try(self.cfg))
            return self.finish("NO CANDIDATES", [])
        kept = groups.fit(self, cands) if self.grouped else self.fit_budget(cands)
        cut = len(kept) < len(cands)
        winners: list[dict] = []
        try:
            if kept:
                winners = groups.run_groups(self, kept) if self.grouped else self.try_candidates(kept)
                if winners:
                    self.run_final(winners)
        except runners.ArmHang as err:
            self.hang = str(err)
        except runners.ArmFailed as err:
            self.notes.append(f"stopped: {err}")
            cut = True
        finally:
            close = getattr(self.runner, "close", None)  # a session runner brings live back here, in every case
            if close is not None:
                close()
        reused = getattr(self.runner, "reused", 0)
        if reused:
            self.notes.append(f"{reused} recorded result(s) used a second time: they add no noise of their own")
        return self.finish(self.end_verdict(cut), winners)

    def finish(self, verdict: str, winners: list[dict]) -> int:
        write_outputs(self, verdict, winners if verdict == "PASS" else [])
        return EXIT[verdict]


def profile_switches(session: Session, winners: list[dict]) -> dict:
    out = {}
    for cand in winners:
        v = session.verdicts[cand["name"]]
        why = v.get("why") or f"win: +{v['gain_pct']} percent over a base noise of {v['noise_pct']} percent"
        for name, value in cand["changes"].items():
            own = name == cand["name"]
            out[name] = {"value": value, "from": cand["name"], "web": cand["web"] if own else [],
                         "reason": f"{why}; {cand['reason']}" if own else f"set with {cand['name']}",
                         "gain_pct": v["gain_pct"], "noise_pct": v["noise_pct"],
                         "per_count_pct": v["per_count_pct"], "ttft_change_pct": v["ttft_change_pct"]}
    return out


def kept_off(session: Session, winners: list[dict]) -> dict:
    won = {c["name"] for c in winners}
    out = {}
    for name, v in session.verdicts.items():
        if name in won:
            continue
        nums = f" (gain {v.get('gain_pct', 0)} percent, noise {v.get('noise_pct', 0)} percent"
        nums += f", worse at {v['worse_counts']})" if v.get("worse_counts") else ")"
        out[name] = v["verdict"] + (nums if "gain_pct" in v else "")
    return out


def table_rows(session: Session) -> list[str]:
    rows = ["| switch | value | verdict | gain % | noise % | first token % | counts worse | counts missing |",
            "|---|---|---|---|---|---|---|---|"]
    for cand in session.cands:
        v = session.verdicts.get(cand["name"], {"verdict": "not run"})
        rows.append(f"| {cand['name']} | {cand['value']} | {v['verdict']} | {v.get('gain_pct', '')} | "
                    f"{v.get('noise_pct', '')} | {v.get('ttft_change_pct', '')} | "
                    f"{','.join(map(str, v.get('worse_counts', [])))} | "
                    f"{','.join(map(str, v.get('missing_counts', [])))} |")
    grp = session.group
    if grp:
        rows.append(f"| all candidates | group | {grp['verdict']}, expected {grp['expected_pct']}, "
                    f"{'adds up' if grp['adds_up'] else 'does not add up'} | {grp['gain_pct']} | {grp['noise_pct']} | "
                    f"{grp['ttft_change_pct']} | {','.join(map(str, grp['worse_counts']))} | "
                    f"{','.join(map(str, grp['missing_counts']))} |")
    final = session.final
    if final:
        sp = final["speed"] or {}
        acc = "; ".join(f"{k} chats {v}" for k, v in final["accuracy"].items())
        rows.append(f"| all winners | {len(final['changes'])} switches | final | {sp.get('min_pct')} to "
                    f"{sp.get('max_pct')} | | | answers: {acc} | |")
    return rows


def write_outputs(session: Session, verdict: str, winners: list[dict]) -> None:
    cfg = session.cfg
    out = pathlib.Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    switches = profile_switches(session, winners)
    profile = {"schema": SCHEMA, "model": cfg["model"], "layout": cfg["layout"], "stage": str(cfg["stage"]),
               "base_release": cfg["base_name"], "dry_run": bool(cfg.get("dry_run")), "verdict": verdict,
               "hang": session.hang, "counts": cfg["counts"], "switches": switches,
               "kept_off": kept_off(session, winners), "skipped": cfg.get("skipped", {}), "final": session.final,
               "strategy": cfg.get("strategy", "single"), "group": session.group,
               "notes": session.notes + cfg.get("notes", []), "arms": session.arms}
    (out / "profile.json").write_text(json.dumps(profile, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    env = "".join(f"{k}={v['value']}\n" for k, v in sorted(switches.items()))
    (out / "profile.env").write_text(env, encoding="utf-8")
    head = [f"# Forge tune: {cfg['model']} {cfg['layout']}, stage {cfg['stage']}, base {cfg['base_name']}", "",
            f"Verdict: {verdict}. Dry run: {'yes' if cfg.get('dry_run') else 'no'}. Counts: {cfg['counts']}."
            + (f" Hang: {session.hang}" if session.hang else ""), ""]
    skipped = [f"- skipped {k}: {v}" for k, v in sorted(cfg.get("skipped", {}).items())]
    notes = [f"- {n}" for n in profile["notes"]]
    text = "\n".join(head + table_rows(session) + [""] + skipped + notes) + "\n"
    (out / "tune.md").write_text(text, encoding="utf-8")


def base_profile(root: pathlib.Path, model: str) -> tuple[str, dict[str, str]]:
    live = [r for r in reg.load_releases(root) if r["model"] == model and r["state"] == "live"]
    if len(live) != 1:
        raise ValueError(f"{len(live)} live releases for {model} in levers/releases.json, need exactly one")
    return live[0]["name"], dict(live[0]["switches"])


def parse_base_accuracy(text: str) -> dict[int, dict[str, bool]]:
    """8=PATH,1=PATH: long gate summaries of the base profile on this stage."""
    import banz_forge_tune_results as results
    out = {}
    for part in filter(None, text.split(",")):
        chats, _, path = part.partition("=")
        out[int(chats)] = results.read_long(pathlib.Path(path))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="banz_forge.py tune", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="adapter name in tools/forge_tune_adapters")
    p.add_argument("--stage", required=True, type=pathlib.Path, help="staged engine build to tune")
    p.add_argument("--port", required=True, type=int, help="port of the test engine")
    p.add_argument("--layout", default=None)
    p.add_argument("--card", type=int, default=None, help="card frame of the queue script")
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--only", default="", help="comma list: try only these candidates")
    p.add_argument("--budget-min", type=float, default=30.0)
    p.add_argument("--base-accuracy", default="", help="8=PATH,1=PATH long gate summaries of the base on this stage")
    p.add_argument("--register", type=pathlib.Path, default=TREE)
    p.add_argument("--rules", type=pathlib.Path, default=TREE / "gates" / "tune_rules.json")
    p.add_argument("--no-kernel-check", action="store_true")
    p.add_argument("--with-foundry", action="store_true", help="emit Foundry --steps handoff manifest after settings tuning (off by default)")
    p.add_argument("--sim-gate0", action="store_true", help="rank/prune candidates via Simulator v3 Gate 0 (or BANZ_FORGE_SIM_GATE0=1)")
    p.add_argument("--sim-path", type=pathlib.Path, default=None, help="override path to gaudi2_stack_sim.py")
    p.add_argument("--policy-path", type=pathlib.Path, default=None, help="override path to gaudi2_regime_policy_mc_v3.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--write-card-script", action="store_true")
    mode.add_argument("--in-frame", action="store_true")
    p.add_argument("--recorded", type=pathlib.Path, default=None, help="index of recorded results (dry run)")
    return p


def session_config(args: argparse.Namespace, adapter: ModuleType) -> dict:
    layout = args.layout or adapter.DEFAULT_LAYOUT
    base_name, base = base_profile(args.register, adapter.NAME)
    overlay = adapter.base_overlay()
    notes = [f"base: {base_name} plus the arm's own base settings {overlay}"] if overlay else []
    base.update(overlay)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or TREE.parent / "forge_tune" / f"{adapter.NAME}_{layout}_{stamp}"
    return {"model": adapter.NAME, "layout": layout, "counts": adapter.counts(layout), "stage": args.stage,
            "accuracy_chats": list(adapter.ACCURACY_CHATS), "base": base, "base_name": base_name,
            "budget_s": None if args.dry_run else int(args.budget_min * 60), "arm_s": adapter.ARM_S,
            "long_s": adapter.LONG_S, "out": out, "port": args.port, "card": args.card, "dry_run": args.dry_run,
            "strategy": adapter.STRATEGY, "notes": notes}


def make_plan(args: argparse.Namespace, adapter: ModuleType, cfg: dict) -> list[dict]:
    register = reg.load_register(args.register)
    kernel_ok = (lambda k: True) if args.no_kernel_check else (lambda k: adapter.kernel_exists(args.stage, k))
    plan = plan_candidates(register, cfg["model"], cfg["layout"], cfg["base"], kernel_ok,
                           group=cfg["strategy"] == "groups", fixed=frozenset(adapter.fixed_switches()))
    only = [n for n in args.only.split(",") if n]
    tries = [c for c in plan["try"] if not only or c["name"] in only]
    cfg["skipped"] = plan["skipped"]
    if sim_gate0.sim_gate0_enabled(args.sim_gate0):
        gate0 = sim_gate0.rank_and_prune_candidates(
            tries,
            sim_path=args.sim_path,
            policy_path=args.policy_path,
        )
        cfg["sim_gate0"] = {
            "status": gate0["status"],
            "kept": len(gate0["kept"]),
            "pruned": len(gate0["pruned"]),
            "reasons": gate0["reasons"],
        }
        for p_item in gate0["pruned"]:
            cfg["skipped"][p_item["name"]] = f"sim_gate0 pruned: {p_item['reason']}"
        tries = gate0["kept"]
        print(f"sim_gate0: status={gate0['status']} kept={len(tries)} pruned={len(gate0['pruned'])}")
    return tries


def nothing_to_try(cfg: dict) -> str:
    """The plain line of an empty plan: the run ends well and no arm boots."""
    skipped = cfg.get("skipped", {})
    live = skipped and all(why.startswith("already live") for why in skipped.values())
    why = "every candidate is live already" if live else "no candidate is left"
    return (f"Nothing to try for {cfg['model']} {cfg['layout']} on base {cfg['base_name']}: {why} ({len(skipped)} "
            "skipped, reasons below); no arm booted.")


def write_card_script(args: argparse.Namespace, adapter: ModuleType, cfg: dict) -> int:
    if args.card is None and adapter.NEEDS_CARD:
        print("--write-card-script needs --card")
        return 2
    if cfg.get("nothing_to_try"):
        print(f"{nothing_to_try(cfg)} So no card script written: a card run would take live down for nothing.")
        return 0
    out = pathlib.Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    argv = ["python3", "-I", str(HERE / "banz_forge_tune.py"), "--model", cfg["model"], "--layout", cfg["layout"],
            "--stage", str(args.stage), "--port", str(args.port), "--out", str(out),
            "--budget-min", str(args.budget_min), "--register", str(args.register), "--rules", str(args.rules)]
    for flag, value in (("--card", args.card), ("--only", args.only), ("--base-accuracy", args.base_accuracy)):
        argv += [flag, str(value)] if value not in (None, "") else []
    argv += ["--no-kernel-check"] if args.no_kernel_check else []
    script = out / "card_run.sh"
    script.write_text("#!/usr/bin/env bash\n"
                      f"# Written by banz_forge.py tune {time.strftime('%Y-%m-%d %H:%M')}: {cfg['model']} "
                      f"{cfg['layout']}, card {args.card}; the frame below brings live back in every case.\n"
                      "set -uo pipefail\n"
                      + adapter.card_script(args.card, f"{' '.join(shlex.quote(a) for a in argv)} --in-frame", out),
                      encoding="utf-8")
    script.chmod(0o755)
    print(f"card script: {script}\nqueue it with:\n  {adapter.queue_command(args.card, script, out / 'queue.out')}")
    return 0


def make_runner(args: argparse.Namespace, adapter: ModuleType, cfg: dict) -> runners.Runner:
    if args.dry_run:
        if args.recorded is None:
            raise ValueError("--dry-run needs --recorded INDEX")
        runner = runners.RecordedRunner(args.recorded)
        cfg["notes"].append(f"dry run on recorded results {args.recorded}: {runner.notes}".rstrip(": "))
        return runner
    problem = adapter.frame_problem(args.card)
    if problem:
        raise ValueError(f"{problem}; card runs go only through their frame: --write-card-script, then queue "
                         "card_run.sh")
    return adapter.card_runner(cfg)


def print_plan(cfg: dict, tries: list[dict]) -> None:
    print(f"tune {cfg['model']} {cfg['layout']}: base {cfg['base_name']}, counts {cfg['counts']}, "
          f"{len(tries)} to try, {len(cfg['skipped'])} skipped; out {cfg['out']}")
    for cand in tries:
        print(f"  try {cand['name']}: {cand['changes']}")
    for name, why in sorted(cfg["skipped"].items()):
        print(f"  skip {name}: {why}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        adapter = forge_tune_adapters.load(args.model)
        cfg = session_config(args, adapter)
        tries = make_plan(args, adapter, cfg)
        cfg["nothing_to_try"] = not tries
        print_plan(cfg, tries)
        if args.write_card_script:
            return write_card_script(args, adapter, cfg)
        if args.base_accuracy:
            cfg["base_accuracy"] = parse_base_accuracy(args.base_accuracy)
        runner = make_runner(args, adapter, cfg) if tries else None  # an empty plan needs no card and no frame
        code = Session(cfg, judge.load_rules(args.rules), runner).run(tries)
    except (OSError, ValueError, KeyError, NotImplementedError) as err:
        print(f"tune: {type(err).__name__}: {err}")
        return 2
    print((pathlib.Path(cfg["out"]) / "tune.md").read_text(encoding="utf-8"))
    if args.with_foundry and code == 0:
        import banz_forge_foundry_join as ff_join
        steps = ff_join.canonical_steps([1, 4, 8, 12, 16, 24, 32, 48, 64], list(range(182, 234)), [4096, 14000])
        f_out = pathlib.Path(cfg["out"]) / "foundry_handoff"
        cmd = ff_join.build_foundry_cmd(player_bin="banz_step_player", spec_path="spec.json", pack_dir="pack",
                                        elfs_dir="elfs", tokens_path="tokens.bin", foundry_dir=str(f_out / "foundry"),
                                        steps=steps, dry=True, key=f"tune_{cfg['model']}")
        mp = ff_join.write_join_manifest(f_out, model_id=cfg["model"], steps=steps, row_bucket=16, piece_rows=256,
                                         foundry_cmd=cmd, release_forms_dir=str(f_out / "forms"))
        print(f"foundry handoff manifest: {mp}")
    return code


if __name__ == "__main__":
    sys.exit(main())
