"""Tests of the automatic tuner (banz_forge.py tune). Run: python3 -I tools/test_banz_forge_tune.py
A fake runner stands in for the card: planted wins, losses, noise and a hang. Recorded result files of the three client
formats are written as fixtures. Scratch goes under BANZ_TEST_SCRATCH, else <tree parent>/_scratch_forge (never /tmp).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banz_forge_tune as tune  # noqa: E402
import banz_forge_tune_judge as judge  # noqa: E402
import banz_forge_tune_results as results  # noqa: E402
import banz_forge_tune_runners as runners  # noqa: E402
import forge_tune_adapters  # noqa: E402

TREE = HERE.parent
SCRATCH = pathlib.Path(os.environ.get("BANZ_TEST_SCRATCH") or TREE.parent / "_scratch_forge")
RULES = judge.load_rules(TREE / "gates" / "tune_rules.json")
COUNTS = list(range(1, 9))
LOUD = "live stop failed, live left down for a person"  # the line a person greps for after a failed stop
GENERIC = ("banz_forge_tune.py", "banz_forge_tune_groups.py", "banz_forge_tune_judge.py",
           "banz_forge_tune_results.py", "banz_forge_tune_runners.py")
MODEL_WORDS = re.compile(r"(?i)(qwen|dsv4|deepseek|glm)")


def curve(scale: float, ttft: float = 0.5, counts: list[int] | None = None) -> dict:
    return {"counts": {c: {"tps": 100.0 * c * scale, "ttft_s": ttft} for c in (counts or COUNTS)}}


def entry(name: str, state: str, value: str, **more: object) -> dict:
    status = {"state": state, "value": value, "reason": "r", "web": []}
    status.update(more.pop("status_more", {}))
    base = {"name": name, "kind": "speed", "values": [], "default": "0", "layouts": ["TP1"],
            "needs": {"kernels": [], "spec": [], "firmware": "", "switches": {}}, "conflicts": [], "text": "same",
            "status": {"m": status}, "web": [], "read_at": [], "reads": 1, "judged": "hand"}
    base.update(more)
    return base


class FakeRunner:
    """Speed scale per switch set; a hang at a given arm number; every call recorded."""

    def __init__(self, gains: dict[str, float], hang_at: int = 0, wobble: float = 0.005,
                 long_fail: tuple[str, ...] = ()) -> None:
        self.gains, self.hang_at, self.wobble, self.long_fail = gains, hang_at, wobble, long_fail
        self.calls: list[tuple[str, dict, tuple]] = []

    def run_arm(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict:
        self.calls.append((tag, dict(changes), tuple(steps)))
        if self.hang_at and len(self.calls) == self.hang_at:
            raise runners.ArmHang(f"{tag}: no token for 30 s")
        scale = 1.0 + (self.wobble if len(self.calls) % 2 else -self.wobble)
        for name in changes:
            scale *= 1.0 + self.gains.get(name, 0.0)
        out: dict = {"speed": None, "long": {}}
        for step in steps:
            if step[0] == "speed":
                out["speed"] = curve(scale)
            else:
                cases = {f"case{i}": True for i in range(36)}
                for case in self.long_fail if changes else ():
                    cases[case] = False
                out["long"][step[1]] = cases
        return out


class JudgeTests(unittest.TestCase):
    def test_clear_win_over_noise(self) -> None:
        verdict = judge.judge_candidate([curve(1.0), curve(1.01)], [curve(1.2), curve(1.21)], COUNTS, RULES)
        self.assertEqual(verdict["verdict"], "win")
        self.assertAlmostEqual(verdict["gain_pct"], 19.9, delta=0.2)
        self.assertAlmostEqual(verdict["noise_pct"], 1.0, delta=0.1)
        self.assertEqual(verdict["missing_counts"], [])

    def test_gain_inside_noise_is_no_gain(self) -> None:
        verdict = judge.judge_candidate([curve(1.0), curve(1.06)], [curve(1.04), curve(1.05)], COUNTS, RULES)
        self.assertEqual(verdict["verdict"], "no gain")

    def test_one_count_worse_is_a_loss(self) -> None:
        on = curve(1.2)
        on["counts"][5]["tps"] = 100.0 * 5 * 0.8
        verdict = judge.judge_candidate([curve(1.0), curve(1.0)], [on, on], COUNTS, RULES)
        self.assertEqual(verdict["verdict"], "loss")
        self.assertEqual(verdict["worse_counts"], [5])

    def test_slower_first_token_is_refused(self) -> None:
        verdict = judge.judge_candidate([curve(1.0), curve(1.0)], [curve(1.2, 0.9), curve(1.2, 0.9)], COUNTS, RULES)
        self.assertEqual(verdict["verdict"], "slower first token")

    def test_missing_counts_are_named(self) -> None:
        part = [1, 2, 4, 8]
        verdict = judge.judge_candidate([curve(1.0, counts=part)] * 2, [curve(1.2, counts=part)] * 2, COUNTS, RULES)
        self.assertEqual(verdict["missing_counts"], [3, 5, 6, 7])
        self.assertTrue(verdict["incomplete"])

    def test_accuracy_no_case_worse(self) -> None:
        base = {"a": True, "b": False, "c": True}
        self.assertEqual(judge.accuracy_regressions(base, {"a": True, "b": True, "c": True}), [])
        self.assertEqual(judge.accuracy_regressions(base, {"a": False, "b": False, "c": True}), ["a"])
        self.assertEqual(judge.accuracy_regressions(base, {"a": True, "b": False}), ["c"])  # a missing case is worse


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.register = {"levers": [
            entry("BANZ_LIVE", "candidate", "1"),
            entry("BANZ_GOOD", "candidate", "exact", needs={"kernels": ["k_good"], "spec": [], "firmware": "",
                                                              "switches": {}}),
            entry("BANZ_NOKERNEL", "candidate", "1", needs={"kernels": ["k_absent"], "spec": [], "firmware": "",
                                                            "switches": {}}),
            entry("BANZ_COMPANION", "candidate", "x", needs={"kernels": [], "spec": [], "firmware": "",
                                                            "switches": {"BANZ_LOAD": "on"}}),
            entry("BANZ_LOAD", "candidate", "on", status_more={"with": {"BANZ_COMPANION": "x"}}),
            entry("BANZ_BAD", "wrong", "1"),
            entry("BANZ_CLASH", "candidate", "1", conflicts=["BANZ_LIVE=1"]),
        ]}

    def test_candidates_are_filtered_with_reasons(self) -> None:
        plan = tune.plan_candidates(self.register, "m", "TP1", {"BANZ_LIVE": "1"}, lambda k: k == "k_good")
        self.assertEqual([c["name"] for c in plan["try"]], ["BANZ_GOOD", "BANZ_LOAD"])
        self.assertEqual(plan["try"][1]["changes"], {"BANZ_LOAD": "on", "BANZ_COMPANION": "x"})
        skipped = plan["skipped"]
        self.assertIn("already live", skipped["BANZ_LIVE"])
        self.assertIn("k_absent", skipped["BANZ_NOKERNEL"])
        self.assertIn("BANZ_LOAD", skipped["BANZ_COMPANION"])
        self.assertIn("BANZ_LIVE=1", skipped["BANZ_CLASH"])
        self.assertNotIn("BANZ_BAD", skipped)  # only candidates are considered at all

    def test_schedule_is_base_on_base_on(self) -> None:
        tags = [a["tag"] for a in tune.schedule([{"name": "BANZ_A", "changes": {"BANZ_A": "1"}}])]
        self.assertEqual(tags, ["base_1", "BANZ_A_1", "base_2", "BANZ_A_2"])


class FlowTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.out = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        self.cands = [{"name": "BANZ_FAST", "value": "1", "changes": {"BANZ_FAST": "1"}, "reason": "r", "web": []},
                      {"name": "BANZ_SAME", "value": "1", "changes": {"BANZ_SAME": "1"}, "reason": "r", "web": []},
                      {"name": "BANZ_MORE", "value": "2", "changes": {"BANZ_MORE": "2", "BANZ_MORE_SKIP": "k"},
                       "reason": "r", "web": []}]

    def tearDown(self) -> None:
        shutil.rmtree(self.out, ignore_errors=True)

    def session(self, runner: FakeRunner, **more: object) -> tune.Session:
        cfg = {"model": "m", "layout": "TP1", "counts": COUNTS, "accuracy_chats": [8, 1], "base": {"BANZ_LIVE": "1"},
               "base_name": "rel1", "stage": "/stage", "budget_s": 3600, "arm_s": 60, "long_s": 400, "out": self.out}
        cfg.update(more)
        return tune.Session(cfg, RULES, runner)

    def test_winners_found_then_checked_together(self) -> None:
        runner = FakeRunner({"BANZ_FAST": 0.25, "BANZ_MORE": 0.05, "BANZ_SAME": 0.0})
        code = self.session(runner).run(self.cands)
        self.assertEqual(code, 0)
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(profile["switches"]), ["BANZ_FAST", "BANZ_MORE", "BANZ_MORE_SKIP"])
        self.assertEqual(profile["switches"]["BANZ_FAST"]["value"], "1")
        self.assertGreater(profile["switches"]["BANZ_FAST"]["gain_pct"], 20)
        self.assertIn("no gain", profile["kept_off"]["BANZ_SAME"])
        self.assertEqual(profile["verdict"], "PASS")
        final = runner.calls[-1]
        self.assertEqual(final[1], {"BANZ_FAST": "1", "BANZ_MORE": "2", "BANZ_MORE_SKIP": "k"})
        self.assertEqual(final[2], (("speed",), ("long", 8), ("long", 1)))
        self.assertEqual(profile["final"]["accuracy"]["8"], "36 of 36, 0 worse than base")
        table = (self.out / "tune.md").read_text(encoding="utf-8")
        self.assertIn("| BANZ_FAST | 1 | win |", table)

    def test_final_set_worse_on_a_case_fails(self) -> None:
        runner = FakeRunner({"BANZ_FAST": 0.25}, long_fail=("case7",))
        code = self.session(runner).run(self.cands[:1])
        self.assertEqual(code, 1)
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["verdict"], "FAIL")
        self.assertIn("case7", json.dumps(profile["final"]))
        self.assertEqual(profile["switches"], {})  # nothing goes in that did not pass the answers

    def test_stops_at_the_first_hang(self) -> None:
        runner = FakeRunner({"BANZ_FAST": 0.25}, hang_at=3)
        code = self.session(runner).run(self.cands)
        self.assertEqual(code, 3)
        self.assertEqual(len(runner.calls), 3)
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["verdict"], "HANG")
        self.assertIn("no token", profile["hang"])

    def test_budget_stops_new_arms(self) -> None:
        runner = FakeRunner({"BANZ_FAST": 0.25})
        code = self.session(runner, budget_s=300, arm_s=60).run(self.cands)
        self.assertEqual(code, 1)
        self.assertLessEqual(len(runner.calls), 5)
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["verdict"], "INCOMPLETE")

    def test_given_base_accuracy_is_used(self) -> None:
        runner = FakeRunner({"BANZ_FAST": 0.25})
        base_acc = {8: {f"case{i}": True for i in range(36)}, 1: {f"case{i}": True for i in range(36)}}
        self.session(runner, base_accuracy=base_acc).run(self.cands[:1])
        self.assertFalse(any(step[0] == "long" for call in runner.calls[:-1] for step in call[2]))


class ClosingRunner(FakeRunner):
    def __init__(self, *args: object, **kw: object) -> None:
        super().__init__(*args, **kw)
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class GroupTests(FlowTests):
    """Groups first: base, all on, base, all on; one part left out an arm only where the gain does not add up."""

    def group_cands(self, expected: dict[str, float]) -> list[dict]:
        return [{"name": n, "value": "1", "changes": {n: "1"}, "reason": "r", "web": [], "expected_pct": e}
                for n, e in expected.items()]

    def test_group_that_adds_up_needs_no_leave_one_out(self) -> None:
        runner = FakeRunner({"BANZ_A": 0.20, "BANZ_C": 0.0})
        code = self.session(runner, strategy="groups").run(self.group_cands({"BANZ_A": 5.0, "BANZ_C": 1.0}))
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in runner.calls], ["base_1", "group_1", "base_2", "group_2", "final"])
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(profile["switches"]), ["BANZ_A", "BANZ_C"])
        self.assertIn("not proven alone", profile["switches"]["BANZ_C"]["reason"])

    def test_group_short_of_its_parts_leaves_one_out(self) -> None:
        runner = FakeRunner({"BANZ_A": 0.20, "BANZ_B": -0.10, "BANZ_C": 0.0}, wobble=0.002)
        cands = self.group_cands({"BANZ_A": 20.0, "BANZ_B": 10.0, "BANZ_C": 5.0})
        code = self.session(runner, strategy="groups").run(cands)
        self.assertEqual(code, 0)
        tags = [c[0] for c in runner.calls]
        self.assertEqual(tags[4:], ["without_BANZ_A", "without_BANZ_B", "without_BANZ_C", "final"])
        self.assertEqual(runner.calls[-1][1], {"BANZ_A": "1"})
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertIn("faster without", profile["kept_off"]["BANZ_B"])
        self.assertIn("nothing measurable", profile["kept_off"]["BANZ_C"])
        self.assertIn("removing it costs", profile["switches"]["BANZ_A"]["reason"])

    def test_budget_limits_leave_one_out_and_says_so(self) -> None:
        runner = FakeRunner({"BANZ_A": 0.20, "BANZ_B": -0.10, "BANZ_C": 0.0})
        cands = self.group_cands({"BANZ_A": 20.0, "BANZ_B": 10.0, "BANZ_C": 5.0})
        base_acc = {8: {f"case{i}": True for i in range(36)}, 1: {f"case{i}": True for i in range(36)}}
        self.session(runner, strategy="groups", budget_s=60 * 4 + 860 + 60, base_accuracy=base_acc).run(cands)
        self.assertEqual([c[0] for c in runner.calls][4:], ["without_BANZ_A", "final"])
        self.assertEqual(runner.calls[-1][1], {"BANZ_A": "1"})  # parts never left out stay out of the final set
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertIn("time budget", profile["kept_off"]["BANZ_B"])
        self.assertEqual(profile["verdict"], "INCOMPLETE")

    def test_nothing_left_is_no_gain_without_a_final_arm(self) -> None:
        runner = FakeRunner({"BANZ_B": -0.10, "BANZ_C": 0.0})
        code = self.session(runner, strategy="groups").run(self.group_cands({"BANZ_B": 3.0, "BANZ_C": 3.0}))
        self.assertEqual(code, 0)
        self.assertNotIn("final", [c[0] for c in runner.calls])
        profile = json.loads((self.out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["verdict"], "NO GAIN")

    def test_runner_is_closed_even_after_a_hang(self) -> None:
        runner = ClosingRunner({"BANZ_A": 0.2}, hang_at=2)
        self.assertEqual(self.session(runner, strategy="groups").run(self.group_cands({"BANZ_A": 1.0})), 3)
        self.assertEqual(runner.closed, 1)

    def test_plan_for_groups_admits_needs_met_by_another_candidate_and_skips_fixed(self) -> None:
        register = {"levers": [
            entry("BANZ_HOT", "candidate", "16", status_more={"with": {"BANZ_HOT_MIN": "0"}}),
            entry("BANZ_IL", "candidate", "1", needs={"kernels": [], "spec": [], "firmware": "",
                                                      "switches": {"BANZ_HOT": "16"}}),
            entry("BANZ_HOT_MIN", "candidate", "0", needs={"kernels": [], "spec": [], "firmware": "",
                                                           "switches": {"BANZ_HOT": "16"}}),
            entry("BANZ_FIXED", "candidate", "6"),
            entry("BANZ_CLASH2", "candidate", "1", conflicts=["BANZ_HOT"])]}
        single = tune.plan_candidates(register, "m", "TP1", {}, lambda k: True)
        self.assertIn("BANZ_IL", single["skipped"])
        grouped = tune.plan_candidates(register, "m", "TP1", {}, lambda k: True, group=True,
                                       fixed=frozenset({"BANZ_FIXED"}))
        self.assertEqual([c["name"] for c in grouped["try"]], ["BANZ_HOT", "BANZ_IL"])
        self.assertIn("hard set", grouped["skipped"]["BANZ_FIXED"])
        self.assertIn("may not combine", grouped["skipped"]["BANZ_CLASH2"])
        self.assertIn("set with BANZ_HOT", grouped["skipped"]["BANZ_HOT_MIN"])  # no leave one out arm of its own


class ResultFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.dir = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name: str, data: object) -> pathlib.Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_phase_curve_format(self) -> None:
        path = self.write("s.json", {"context": 4000, "phases": [
            {"chats": 1, "tps": 200.0, "ttft_median_s": 0.5}, {"chats": 2, "error": "a chat wrote nothing"}]})
        got = results.read_speed(path)
        self.assertEqual(got["counts"], {1: {"tps": 200.0, "ttft_s": 0.5}})
        self.assertEqual(got["errors"], ["2 chats: a chat wrote nothing"])

    def test_rows_format_takes_median_of_rounds_at_one_context(self) -> None:
        rows = [{"context": 4000, "chats": 2, "round": r, "tps": t, "first_token_s": 0.5} for r, t in
                ((1, 300.0), (2, 310.0), (3, 900.0))]
        rows.append({"context": 40000, "chats": 2, "round": 1, "tps": 50.0, "first_token_s": 6.0})
        got = results.read_speed(self.write("r.json", rows), context=4000)
        self.assertEqual(got["counts"], {2: {"tps": 310.0, "ttft_s": 0.5}})

    def test_curve_gate_format(self) -> None:
        data = {"schema": "banz.curve/1", "curves": {"short_greedy": {"rows": [
            {"count": 1, "aggregate_tps": 90.0, "ttft_s": 0.4}, {"count": 2, "aggregate_tps": 170.0}]}}}
        got = results.read_speed(self.write("curve.json", data))
        self.assertEqual(got["counts"][1], {"tps": 90.0, "ttft_s": 0.4})
        self.assertIsNone(got["counts"][2]["ttft_s"])

    def test_long_gate_summary(self) -> None:
        path = self.write("c/summary.json", {"chats": 8, "passed": 1, "n": 2, "errors": 0,
                                             "cases": [{"case": "a", "pass": True}, {"case": "b", "pass": False}]})
        self.assertEqual(results.read_long(path), {"a": True, "b": False})


class RecordedRunnerTests(ResultFormatTests):
    def test_recorded_arms_in_order_then_reused(self) -> None:
        a = self.write("a.json", {"phases": [{"chats": 1, "tps": 1.0, "ttft_median_s": 0.1}]})
        b = self.write("b.json", {"phases": [{"chats": 1, "tps": 2.0, "ttft_median_s": 0.1}]})
        index = self.write("index.json", {"arms": [{"changes": {}, "speed": [str(a), str(b)]}]})
        runner = runners.RecordedRunner(index)
        seen = [runner.run_arm(f"t{i}", {}, [("speed",)])["speed"]["counts"][1]["tps"] for i in range(3)]
        self.assertEqual(seen, [1.0, 2.0, 1.0])
        self.assertEqual(runner.reused, 1)
        self.assertIsNone(runner.run_arm("x", {"BANZ_NOT_RECORDED": "1"}, [("speed",)])["speed"])


class AdapterTests(unittest.TestCase):
    def test_adapters_load_by_name_and_know_their_counts(self) -> None:
        one = forge_tune_adapters.load("qwen4")
        four = forge_tune_adapters.load("dsv41")
        self.assertEqual(one.counts("TP1"), list(range(1, 9)))
        self.assertEqual(four.counts("TP4"), [1, 2, 3, 4, 5, 6, 8, 12, 16])  # the gate plan counts of four cards
        with self.assertRaises(ValueError):
            forge_tune_adapters.load("no_such_model")

    def test_kernel_check_reads_the_stage(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        stage = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        try:
            one = forge_tune_adapters.load("qwen4")
            (stage / one.KERNEL_DIR).mkdir()
            (stage / one.KERNEL_DIR / "k1.o").write_bytes(b"x")
            self.assertTrue(one.kernel_exists(stage, "k1"))
            self.assertFalse(one.kernel_exists(stage, "k2"))
        finally:
            shutil.rmtree(stage, ignore_errors=True)


class FourCardTests(unittest.TestCase):
    """The four card adapter: groups, the gate plan counts, the session lock frame, the harness runner."""

    def setUp(self) -> None:
        self.ds = forge_tune_adapters.load("dsv41")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.work = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        self.record = self.work / "dsv41_stop_failed"  # the lasting record of a failed stop, here per test
        env = mock.patch.dict(os.environ, {"FORGE_DSV41_STOP_RECORD": str(self.record)})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)

    def test_strategy_counts_and_frame(self) -> None:
        plan = json.loads((TREE / "gates" / "curve_rules.json").read_text(encoding="utf-8"))["layouts"]
        self.assertEqual(self.ds.STRATEGY, "groups")
        self.assertEqual(forge_tune_adapters.load("qwen4").STRATEGY, "single")
        self.assertEqual(self.ds.counts("EP4"), plan["EP4"]["plan_counts"])
        self.assertNotEqual(self.ds.frame_problem(None), "")  # not started through its card script
        script = self.ds.card_script(None, "python3 -I tune.py --in-frame", pathlib.Path("/o"))
        for word in ("flock", "session.lock", "--in-frame", "FORGE_FRAME="):
            self.assertIn(word, script)
        self.assertIn("card5_live_down.sh",
                      forge_tune_adapters.load("qwen4").card_script(5, "x --in-frame", pathlib.Path("/o")))

    def test_card_script_restores_after_the_tuner_dies_inside_the_lock(self) -> None:
        script = self.ds.card_script(None, "python3 -I tune.py --in-frame", pathlib.Path("/o"))
        self.assertNotIn("exec flock -n '/opt/banz-work' env", script)
        body = script[script.index("FORGE_FRAME="):]
        self.assertLess(body.index("--in-frame"), body.index("--restore-if-marked"))  # after the tuner, in the lock
        self.assertIn("/o/arms", body)

    def test_hard_set_switches_of_the_live_wrapper(self) -> None:
        text = 'export BANZ_A="1"\nBANZ_B="${BANZ_B:-2}"\n# BANZ_C=3\nexport BANZ_D=4\n'
        self.assertEqual(self.ds.hard_set(text), {"BANZ_A", "BANZ_D"})

    def harness_runner(self, log_text: str, client_code: int = 0) -> tuple:
        import forge_tune_adapters.dsv41_card as card
        calls: list = []

        class Harness:
            ARM_PORT = 18295
            LIVE = "live"

            def run_arm(self, spec: dict, work: pathlib.Path, tag: str) -> None:
                arms = json.loads((work / "extra_arms.json").read_text(encoding="utf-8"))
                calls.append((tag, arms[tag]["env"]))
                (work / f"runner_{tag}.log").write_text(log_text, encoding="utf-8")
                Harness.bench(work, tag)

            def restore_live(self) -> None:
                calls.append(("restore", {}))

        class Log:
            @staticmethod
            def hang_line(text: str) -> str:
                return "HANG seen" if "HANG" in text else ""

            @staticmethod
            def switch_faults(text: str, env: dict) -> list:
                return []

        def client(argv: list[str], out: pathlib.Path) -> int:
            phases = [{"context": 4000, "chats": c, "round": 1, "tps": 10.0 * c, "first_token_s": 1.0} for c in (1, 2)]
            out.write_text(json.dumps(phases), encoding="utf-8")
            return client_code

        runner = card.HarnessRunner(Harness(), Log(), {"env": {"BANZ_BASE": "1"}, "args": {}}, {}, self.work,
                                    stage=pathlib.Path("/st"), counts=[1, 2], client=client, long_client=client)
        Harness.bench = staticmethod(runner.bench)
        return runner, calls

    def test_harness_runner_boots_with_base_stage_and_changes(self) -> None:
        runner, calls = self.harness_runner("all fine")
        got = runner.run_arm("group_1", {"BANZ_X": "1"}, [("speed",)])
        self.assertEqual(got["speed"]["counts"][2]["tps"], 20.0)
        env = calls[0][1]
        self.assertEqual((env["BANZ_BASE"], env["BANZ_X"]), ("1", "1"))
        self.assertEqual(env["RUNNER_BIN"], "/st/bin/banz_dsv41_runner")
        runner.close()
        self.assertEqual([c[0] for c in calls].count("restore"), 0)  # this runner never stopped live

    def session(self, arm_running: bool = False, live_running: bool = True, stop: str = "ok",
                arm_appears: bool = False) -> tuple:
        """A runner whose first arm goes through begin_session on a fake harness that keeps real state: a stop takes
        live down, restore brings it up. stop: "ok", "fails" (live keeps running: D state), "fails_down" (live goes
        down but the card frees its memory too late: the stop times out), "signal" (live goes down, then a signal lands
        before begin_session returns). arm_appears: a foreign arm starts while the first arm runs."""
        import forge_tune_adapters.dsv41_card as card
        events: list[str] = []
        state = {"arm": arm_running, "live": live_running}
        spec = {"Config": {"Env": ["RUNNER_BIN=/mnt/x/releases/rel9/runner/banz_dsv41_runner"]},
                "HostConfig": {"Binds": []}}

        class Harness:
            ARM_NAME, LIVE, ARM_PORT = "arm", "live", 18295

            def is_running(self, name: str) -> bool:
                return state[name]

            def run(self, cmd: list[str], check: bool = True) -> str:
                return json.dumps([spec])

            def stop_fully(self, name: str) -> None:
                events.append(f"stop {name}")
                if stop == "fails":
                    raise RuntimeError("live still holds cards 0 to 3")
                state[name] = False
                if stop == "fails_down":
                    raise RuntimeError("live still holds cards 0 to 3 after 150s")
                if stop == "keyerror":  # a hung card vanished from hl-smi inside cards_empty
                    raise KeyError("module_id")
                if stop == "signal":
                    raise SystemExit("stopped by signal 15")

            def run_arm(self, spec: dict, work: pathlib.Path, tag: str) -> None:
                events.append(f"arm {tag}")  # never benches: the arm did not come up
                state["arm"] = state["arm"] or arm_appears

            def restore_live(self) -> None:
                events.append("restore")
                state["live"] = True

        harness = Harness()
        runner = card.HarnessRunner(harness, type("Log", (), {"hang_line": staticmethod(lambda t: "")}),
                                    {"env": {}, "args": {}}, {}, self.work, stage=pathlib.Path("/st"), counts=[1])
        runner.begin = lambda: card.begin_session(harness, "rel9", runner.mark_live_stopped)
        return runner, events

    def run_session(self, runner: object) -> str:
        """Runs the first arm and closes as the tuner does; returns what was printed."""
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            try:
                runner.run_arm("base_1", {}, [("speed",)])
            except (runners.ArmFailed, RuntimeError, SystemExit):
                pass
            finally:
                runner.close()
        return text.getvalue()

    def test_refused_by_a_foreign_arm_leaves_the_cards_alone(self) -> None:
        runner, events = self.session(arm_running=True)
        self.run_session(runner)
        self.assertEqual(events, [])  # no stop, no restore: the other session keeps its arm

    def test_refused_with_live_down_leaves_live_down(self) -> None:
        runner, events = self.session(live_running=False)
        self.run_session(runner)
        self.assertEqual(events, [])

    def test_failure_after_live_stopped_brings_live_back_once(self) -> None:
        runner, events = self.session()
        self.run_session(runner)
        runner.close()
        self.assertEqual(events, ["stop live", "arm base_1", "restore"])
        self.assertFalse((self.work / "live_stopped").exists())

    def test_sigterm_during_the_stop_leaves_live_down(self) -> None:
        runner, events = self.session(stop="signal")
        printed = self.run_session(runner)
        self.assertEqual(events, ["stop live"])
        self.assertEqual(printed.count(LOUD), 1, printed)
        self.assertIn("stop_failed: interrupted during the stop", self.record.read_text(encoding="utf-8"))

    def test_stop_raising_keyerror_leaves_live_down(self) -> None:
        runner, events = self.session(stop="keyerror")
        printed = self.run_session(runner)
        self.assertEqual(events, ["stop live"])
        self.assertEqual(printed.count(LOUD), 1, printed)
        self.assertIn("stop_failed: KeyError: 'module_id'", self.record.read_text(encoding="utf-8"))

    def test_stop_that_times_out_leaves_live_down_and_says_so(self) -> None:
        runner, events = self.session(stop="fails_down")  # the memory frees later: live must not start on that card
        printed = self.run_session(runner)
        self.assertEqual(events, ["stop live"])
        self.assertEqual(printed.count(LOUD), 1, printed)
        self.assertFalse((self.work / "live_stopped").exists())  # close() said it; card_run.sh has nothing left
        self.assertTrue(self.record.is_file())  # the record stays for a person

    def test_next_session_refuses_on_a_failed_stop_record(self) -> None:
        self.record.write_text("2026-12-23 12:50:00 stop_failed: KeyError: 'module_id'\n", encoding="utf-8")
        runner, events = self.session()
        with self.assertRaises(runners.ArmFailed) as err:
            runner.begin()
        self.assertEqual(events, [])  # nothing stopped, nothing started
        self.assertIn(f"rm {shlex.quote(str(self.record))}", str(err.exception))  # the exact command to clear it
        self.assertIn("KeyError", str(err.exception))

    def test_stop_that_fails_with_live_hung_running_says_so(self) -> None:
        runner, events = self.session(stop="fails")  # live still "running" but not reacting (D state)
        printed = self.run_session(runner)
        self.assertEqual(events, ["stop live"])
        self.assertEqual(printed.count(LOUD), 1, printed)

    def test_stop_failure_reason_goes_into_the_marker(self) -> None:
        runner, _ = self.session(stop="fails_down")
        with self.assertRaises(runners.ArmFailed):
            runner.begin()
        self.assertEqual((self.work / "live_stopped").read_text(encoding="utf-8").strip(),
                         "stop_failed: RuntimeError: live still holds cards 0 to 3 after 150s")

    def test_marker_says_stop_started_before_the_stop(self) -> None:
        runner, _ = self.session()
        seen: list[str] = []
        stop = runner.harness.stop_fully
        runner.harness.stop_fully = lambda name: (seen.append((self.work / "live_stopped").read_text(
            encoding="utf-8").strip()), stop(name))
        runner.begin()
        self.assertEqual(seen, ["stop_started"])
        self.assertEqual((self.work / "live_stopped").read_text(encoding="utf-8").strip(), "stopped")

    def test_foreign_arm_at_close_is_never_touched(self) -> None:
        runner, events = self.session(arm_appears=True)
        self.run_session(runner)
        self.assertEqual(events, ["stop live", "arm base_1"])  # restore_live would remove that arm

    def restore_harness(self, live_up: bool, arm_up: bool, events: list[str]) -> object:
        class Harness:
            ARM_NAME, LIVE = "arm", "live"

            def is_running(self, name: str) -> bool:
                return arm_up if name == "arm" else live_up

            def restore_live(self) -> None:
                events.append("restore")
        return Harness()

    def test_restore_if_marked_after_a_killed_tuner(self) -> None:
        import forge_tune_adapters.dsv41_card as card
        events: list[str] = []
        marker = self.work / "live_stopped"
        self.assertFalse(card.restore_if_marked(self.restore_harness(False, False, events), self.work))  # not ours
        for live_up, arm_up, restored in ((False, False, True), (True, False, False), (False, True, False)):
            marker.write_text("stopped\n", encoding="utf-8")
            with self.subTest(live_up=live_up, arm_up=arm_up):
                got = card.restore_if_marked(self.restore_harness(live_up, arm_up, events), self.work)
                self.assertEqual(got, restored)
                self.assertFalse(marker.exists())  # the marker goes in every case
        self.assertEqual(events, ["restore"])  # live up: nothing to do; a foreign arm: never touched

    def test_restore_if_marked_leaves_a_failed_stop_down(self) -> None:
        import forge_tune_adapters.dsv41_card as card
        events: list[str] = []
        marker = self.work / "live_stopped"
        for live_up in (False, True):
            marker.write_text("stop_failed: live still holds cards 0 to 3 after 150s\n", encoding="utf-8")
            text = io.StringIO()
            with self.subTest(live_up=live_up), contextlib.redirect_stdout(text):
                self.assertFalse(card.restore_if_marked(self.restore_harness(live_up, False, events), self.work))
            self.assertEqual(text.getvalue().count(LOUD), 1)
            self.assertFalse(marker.exists())
        self.assertEqual(events, [])
        self.assertTrue(self.record.is_file())

    def test_stop_record_sits_beside_the_shared_lock_in_every_checkout(self) -> None:
        import importlib.util
        import forge_tune_adapters.dsv41_card as card
        self.assertIs(self.ds.LOCK, card.LOCK)  # one setting for the lock and the record
        seen = []
        for clone in ("clone_a", "clone_b"):  # two checkouts of the same tree
            copy = self.work / clone / "tools" / "forge_tune_adapters" / "dsv41_card.py"
            copy.parent.mkdir(parents=True)
            shutil.copy(HERE / "forge_tune_adapters" / "dsv41_card.py", copy)
            spec = importlib.util.spec_from_file_location(f"dsv41_card_{clone}", copy)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FORGE_DSV41_STOP_RECORD", None)
                seen.append(module.stop_record())
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0].parent, card.LOCK.parent)
        self.assertNotIn(str(self.work), str(seen[0]))

    def test_loud_line_comes_before_the_record(self) -> None:
        import forge_tune_adapters.dsv41_card as card
        text = io.StringIO()
        with mock.patch.object(card, "keep_record", side_effect=OSError("No space left on device")), \
                contextlib.redirect_stdout(text):
            self.assertFalse(card.settle(self.restore_harness(False, False, []), "stop_failed: KeyError: 'x'"))
        self.assertIn(LOUD, text.getvalue())  # a full disk does not swallow the line
        self.assertIn("No space left on device", text.getvalue())

    def test_sigkill_during_the_stop_counts_as_a_failed_stop(self) -> None:
        import forge_tune_adapters.dsv41_card as card
        events: list[str] = []
        (self.work / "live_stopped").write_text("stop_started\n", encoding="utf-8")  # the tuner died mid stop
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertFalse(card.restore_if_marked(self.restore_harness(False, False, events), self.work))
        self.assertEqual((events, text.getvalue().count(LOUD)), ([], 1))
        self.assertIn("stop_started", self.record.read_text(encoding="utf-8"))

    def test_harness_runner_hang_and_fault(self) -> None:
        runner, _ = self.harness_runner("x HANG y")
        with self.assertRaises(runners.ArmHang):
            runner.run_arm("base_1", {}, [("speed",)])
        runner, _ = self.harness_runner("fine", client_code=1)
        with self.assertRaises(runners.ArmFailed):
            runner.run_arm("base_1", {}, [("speed",)])


class ScriptTimeoutTests(unittest.TestCase):
    """An arm script past its limit: the whole process group gets SIGTERM, its EXIT trap runs, the container check
    follows; the limit comes from the arm's own limits."""

    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.dir = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_timeout_terms_the_group_and_runs_the_trap(self) -> None:
        trap, child = self.dir / "trap_ran", self.dir / "child.pid"
        script = self.dir / "arm.sh"
        script.write_text("CHILD=\nterm() { [ -n \"$CHILD\" ] && kill -TERM \"$CHILD\"; exit 143; }\ntrap term TERM\n"
                          f"trap 'echo 1 > \"{trap}\"' EXIT\nsleep 60 & CHILD=$!; echo $CHILD > \"{child}\"; "
                          "wait \"$CHILD\"\n", encoding="utf-8")
        checked: list[str] = []
        runner = runners.ScriptRunner(lambda tag, steps, changes: ["bash", str(script)], lambda t: self.dir / "s",
                                      lambda t, c: self.dir / "l", self.dir / "arms.log", timeout_s=lambda steps: 1,
                                      kill_grace_s=10, gone=lambda tag: checked.append(tag) or "")
        with self.assertRaises(runners.ArmHang) as err:
            runner.run_arm("t1", {}, [("speed",)])
        self.assertTrue(trap.is_file(), "the arm's EXIT trap did not run")
        self.assertEqual(checked, ["t1"])
        pid = int(child.read_text(encoding="utf-8"))
        self.assertFalse(pathlib.Path(f"/proc/{pid}").exists(), "the client outlived the arm")
        self.assertIn("past 1 s", str(err.exception))

    def test_container_left_after_the_kill_is_named(self) -> None:
        script = self.dir / "arm.sh"
        script.write_text("sleep 60 & wait $!\n", encoding="utf-8")
        runner = runners.ScriptRunner(lambda tag, steps, changes: ["bash", str(script)], lambda t: self.dir / "s",
                                      lambda t, c: self.dir / "l", self.dir / "arms.log", timeout_s=lambda steps: 1,
                                      kill_grace_s=5, gone=lambda tag: "speed4-card5-test still runs")
        with self.assertRaises(runners.ArmHang) as err:
            runner.run_arm("t1", {}, [("speed",)])
        self.assertIn("speed4-card5-test still runs", str(err.exception))

    def test_qwen4_limit_is_the_sum_of_the_arm_limits(self) -> None:
        one = forge_tune_adapters.load("qwen4")
        steps = [("speed",), ("long", 8), ("long", 1)]
        own = one.BOOT_S + one.STEP_S["speed"] + 2 * one.STEP_S["long"] + one.STOP_S + one.CHECK_S
        self.assertEqual(one.arm_limit_s(steps), own)
        self.assertGreater(one.arm_limit_s(steps), 300 + 900 + 900 + 4 * 150)  # never under the clients' own limits
        argv = one.card_runner({"card": 5, "port": 1, "stage": "/s", "out": "/o", "base_name": "r"}).command(
            "t", steps, {})
        self.assertIn(f"FORGE_SPEED_S={one.STEP_S['speed']}", argv)
        self.assertIn(f"FORGE_LONG_S={one.STEP_S['long']}", argv)


class ArmScriptTests(unittest.TestCase):
    def test_arm_script_kills_its_client_on_term_and_takes_limits_from_the_tuner(self) -> None:
        text = (HERE / "forge_tune_adapters" / "qwen4_arm.sh").read_text(encoding="utf-8")
        self.assertIn("trap term TERM", text)
        self.assertIn('wait "${CHILD}"', text)
        for name in ("FORGE_SPEED_S", "FORGE_LONG_S"):
            self.assertIn("${" + name + ":?", text)
        self.assertNotIn("timeout 300", text)
        self.assertNotIn("timeout 900", text)

    def test_existing_wrapper_copy_is_checked_again(self) -> None:
        text = (HERE / "forge_tune_adapters" / "qwen4_arm.sh").read_text(encoding="utf-8")
        self.assertNotIn('[ -f "${WRAP}" ] && return 0', text)  # an old copy is diffed against today's wrapper too

    def test_arm_script_parses_and_has_a_no_card_mode(self) -> None:
        import subprocess
        script = HERE / "forge_tune_adapters" / "qwen4_arm.sh"
        done = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        text = script.read_text(encoding="utf-8")
        self.assertIn('FORGE_ARM_DRY:-0}" = 1', text)
        self.assertLess(text.index("FORGE_ARM_DRY"), text.index('boot "${TAG}"'))  # nothing boots in the dry mode

    def test_arm_checks_live_version_and_mounts_before_boot(self) -> None:
        text = (HERE / "forge_tune_adapters" / "qwen4_arm.sh").read_text(encoding="utf-8")
        for check in ("check_release || exit 1", 'check_named_paths "$@" || exit 1'):
            self.assertIn(check, text)
            self.assertLess(text.index(check), text.index("FORGE_ARM_DRY:-0"))  # the dry mode runs them too

    def test_card_command_names_the_base_release(self) -> None:
        one = forge_tune_adapters.load("qwen4")
        runner = one.card_runner({"card": 5, "port": 18297, "stage": "/s", "out": "/o", "base_name": "rel9"})
        argv = runner.command("t", [("speed",)], {"BANZ_A": "1"})
        self.assertEqual(argv[:2], ["env", "FORGE_BASE_RELEASE=rel9"])
        self.assertEqual(argv[-1], "BANZ_A=1")


class GuardTests(unittest.TestCase):
    def test_no_model_names_outside_the_adapters(self) -> None:
        for name in GENERIC:
            text = (HERE / name).read_text(encoding="utf-8")
            self.assertIsNone(MODEL_WORDS.search(text), f"{name} names a model")

    def test_forge_cli_has_tune(self) -> None:
        import banz_forge
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            banz_forge.main(["tune", "--help"])
        self.assertIn("--stage", out.getvalue())


class CliTests(ResultFormatTests):
    def candidate_tree(self, name: str, value: str) -> pathlib.Path:
        """The real register and releases with one switch back to a Qwen4 candidate not in live (live moves on)."""
        root = self.dir / "tree"
        (root / "levers").mkdir(parents=True)
        register = json.loads((TREE / "levers" / "register.json").read_text(encoding="utf-8"))
        for entry in register["levers"]:
            if entry["name"] == name:
                entry["status"]["qwen4"] = {**entry["status"]["qwen4"], "state": "candidate", "value": value}
        releases = json.loads((TREE / "levers" / "releases.json").read_text(encoding="utf-8"))
        for rel in releases["releases"]:
            if rel["model"] == "qwen4":
                rel["switches"].pop(name, None)
        for file, data in (("register.json", register), ("releases.json", releases)):
            (root / "levers" / file).write_text(json.dumps(data), encoding="utf-8")
        return root

    def all_live_tree(self) -> pathlib.Path:
        """The real register with the live Qwen4 release carrying every candidate's value (as on 12-23 with q6b)."""
        root = self.dir / "live_tree"
        (root / "levers").mkdir(parents=True)
        register = json.loads((TREE / "levers" / "register.json").read_text(encoding="utf-8"))
        releases = json.loads((TREE / "levers" / "releases.json").read_text(encoding="utf-8"))
        live = next(r for r in releases["releases"] if r["model"] == "qwen4" and r["state"] == "live")
        for entry in register["levers"]:
            status = entry["status"].get("qwen4", {})
            if status.get("state") == "candidate":
                live["switches"][entry["name"]] = status["value"]
        for file, data in (("register.json", register), ("releases.json", releases)):
            (root / "levers" / file).write_text(json.dumps(data), encoding="utf-8")
        return root

    def test_nothing_to_try_says_so_and_ends_well_without_an_arm(self) -> None:
        out = self.dir / "none"
        argv = ["--model", "qwen4", "--layout", "TP1", "--stage", str(self.dir), "--port", "18297", "--out", str(out),
                "--card", "5", "--in-frame", "--no-kernel-check", "--register", str(self.all_live_tree())]
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = tune.main(argv)  # outside the frame: a runner would refuse, so none may be made
        self.assertEqual(code, 0, text.getvalue())
        report = (out / "tune.md").read_text(encoding="utf-8")
        self.assertIn("Nothing to try", report)
        self.assertIn("every candidate is live already", report)
        self.assertIn("no arm booted", report)
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual((profile["verdict"], profile["arms"]), ("NO CANDIDATES", []))

    def test_nothing_to_try_writes_no_card_script(self) -> None:
        out = self.dir / "none_card"
        argv = ["--model", "qwen4", "--layout", "TP1", "--stage", str(self.dir), "--port", "18297", "--out", str(out),
                "--card", "5", "--write-card-script", "--no-kernel-check", "--register", str(self.all_live_tree())]
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = tune.main(argv)
        self.assertEqual(code, 0)
        self.assertFalse((out / "card_run.sh").exists())  # its frame would take live down for nothing
        self.assertIn("no card script written", text.getvalue())

    def test_dry_run_on_recorded_results(self) -> None:
        def speed(name: str, scale: float) -> str:
            phases = [{"chats": c, "tps": 100.0 * c * scale, "ttft_median_s": 0.5} for c in COUNTS]
            return str(self.write(name, {"phases": phases}))
        cases = [{"case": f"c{i}", "pass": True} for i in range(36)]
        acc = str(self.write("acc/summary.json", {"chats": 8, "passed": 36, "n": 36, "errors": 0, "cases": cases}))
        index = self.write("index.json", {"arms": [
            {"changes": {}, "speed": [speed("b1.json", 1.0), speed("b2.json", 1.01)],
             "long": {"8": [acc], "1": [acc]}},
            {"changes": {"BANZ_ATTN_GATHER": "exact"}, "speed": [speed("g1.json", 1.1), speed("g2.json", 1.11)]},
            {"changes": {"BANZ_ATTN_GATHER": "exact"}, "speed": [speed("g1.json", 1.1)], "long": {"8": [acc], "1": [acc]}},
        ]})
        out = self.dir / "out"
        argv = ["--model", "qwen4", "--layout", "TP1", "--stage", str(self.dir), "--port", "18297", "--out", str(out),
                "--dry-run", "--recorded", str(index), "--only", "BANZ_ATTN_GATHER", "--no-kernel-check",
                "--register", str(self.candidate_tree("BANZ_ATTN_GATHER", "exact"))]
        with contextlib.redirect_stdout(io.StringIO()):
            code = tune.main(argv)
        self.assertEqual(code, 0, (out / "tune.md").read_text(encoding="utf-8"))
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["switches"]["BANZ_ATTN_GATHER"]["value"], "exact")
        self.assertTrue(profile["dry_run"])

    def test_card_script_is_written_not_started(self) -> None:
        out = self.dir / "card"
        argv = ["--model", "qwen4", "--layout", "TP1", "--stage", str(self.dir), "--port", "18297", "--out", str(out),
                "--card", "5", "--write-card-script", "--only", "BANZ_ATTN_GATHER", "--no-kernel-check",
                "--register", str(self.candidate_tree("BANZ_ATTN_GATHER", "exact"))]
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = tune.main(argv)
        self.assertEqual(code, 0)
        script = (out / "card_run.sh").read_text(encoding="utf-8")
        self.assertIn("--in-frame", script)
        self.assertIn("queue_card5.sh", text.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=1)
