#!/usr/bin/env python3
"""Tests of gaudi2_ds_conc_sim_v5.py. Stdlib only: python3 test_sim_v5.py [-v]. The last line gives the counts."""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gaudi2_ds_conc_sim_v5 as sim  # noqa: E402

DEFAULTS = sim.read_lanes(None)
FEW = (1, 4, 8)


def scratch_root() -> pathlib.Path:
    """The wt_ds52 folder beside or above this file; this folder where there is none."""
    return next((p / "wt_ds52" for p in HERE.parents if (p / "wt_ds52").is_dir()), HERE)


def full_lanes(go: bool = False) -> Dict[str, Dict[str, Any]]:
    """A GREEN JSON for every lane, with the keys the lanes are told to write."""
    green = {"status": "GREEN", "tests_passed": 5, "tests_failed": 0}
    lanes: Dict[str, Dict[str, Any]] = {
        "L01": {"slab_cap_mib": 200.0, "pinned_hot_mib": 148.0, "peak_hbm_shared_mib": 178.0, "forbidden_host_spills": 0},
        "L02": {"attn_ms_saved_b48_est": 1.1, "attn_ms_saved_b24_est": 0.7, "nan_inf_count": 0, "sram_overlap_count": 0},
        "L03": {"kv_quant": 0, "mtp_max_slots": 16, "async_host_pipe": 1, "tight_buckets": 1, "mme_attn_fp8": 1},
        "L04": {"byte_exact_failures": 0, "template_mem_mib": 6.0},
        "L05": {"max_decode_bucket": 64, "sram_collision_count": 0},
        "L06": {"parity_mismatches": 0, "doorbells_before_step": 40, "doorbells_after_flattened": 1},
        "L07": {"parity_mismatches": 0, "linear_accept_baseline": 2.0},
        "L08": {"go_for_mme_lowering": go, "estimated_fixed_accept": 4.6 if go else 1.2, "breakeven_accept": 4.0},
    }
    for b, fresh in ((16, 1.7), (24, 2.2), (48, 4.1), (64, 4.3), (96, 5.8)):
        lanes["L04"].update({f"fresh_ms_b{b}": fresh, f"patch_ms_b{b}": round(0.15 * fresh, 3)})
    for b, ms in ((6, 0.02), (24, 0.06), (48, 0.10), (64, 0.14)):
        lanes["L05"][f"roce_ms_saved_b{b}_est"] = ms
        lanes["L06"][f"launch_ms_saved_b{b}_est"] = 4 * ms
    for c in sim.CHATS:
        lanes["L07"].update({f"branched_accept_{c}c": 2.3, f"verify_rows_{c}c": 6.0})
    return {name: {"lane": name, **green, **values} for name, values in lanes.items()}


class SimTest(unittest.TestCase):
    def setUp(self) -> None:
        hold = tempfile.TemporaryDirectory(prefix="sim_v5_test_", dir=scratch_root())
        self.addCleanup(hold.cleanup)
        self.folder = pathlib.Path(hold.name)

    def write(self, lanes: Dict[str, Any]) -> pathlib.Path:
        for name, values in lanes.items():
            text = values if isinstance(values, str) else json.dumps(values)
            (self.folder / f"{name}.json").write_text(text, encoding="utf-8")
        return self.folder

    def lanes(self, lanes: Dict[str, Any]) -> Dict[str, sim.Lane]:
        return sim.read_lanes(self.write(lanes))

    def run_cli(self, *extra: str) -> Tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sim.run(["--out-dir", str(self.folder), *extra])
        return code, out.getvalue() + err.getvalue()


def speed(stack: sim.Stack, chats: int, lanes: Optional[Dict[str, sim.Lane]] = None, **more: Any) -> Dict[str, Any]:
    return sim.simulate(stack, lanes or DEFAULTS, chats, 4096, **more)


class Calibration(SimTest):
    def test_steady_error_is_within_the_limit(self) -> None:
        rows = sim.steady_calibration()
        self.assertEqual([r["bucket"] for r in rows], [6, 16, 24, 48, 64])
        self.assertLessEqual(sim.max_abs_error(rows), 6.0)

    def test_steps_and_scale_are_those_of_v4(self) -> None:
        self.assertAlmostEqual(sim.SCALE, 0.8353, places=4)
        v4 = {6: 15.80, 16: 27.21, 24: 32.29, 48: 43.54, 64: 48.86}
        for r in sim.steady_calibration():
            self.assertAlmostEqual(r["predicted_ms"], v4[r["bucket"]], delta=0.006)

    def test_wall_numbers_stay_near_the_w48_receipt(self) -> None:
        rows = sim.wall_calibration(DEFAULTS)
        self.assertEqual(len(rows), 7)
        self.assertLessEqual(sim.max_abs_error(rows), 9.82, "worse than v4 was")

    def test_lane_values_never_move_the_calibration(self) -> None:
        plain, full = sim.build_report(), sim.build_report(self.write(full_lanes(go=True)))
        self.assertEqual(plain["steady_calibration"], full["steady_calibration"])
        self.assertEqual(plain["cumulative"]["0_live_ds51"], full["cumulative"]["0_live_ds51"])


class Baseline(SimTest):
    def test_live_drafts_at_every_chat_count_and_pads_no_full_step(self) -> None:
        for c in sim.CHATS:
            r = speed(sim.LIVE, c)
            self.assertTrue(r["drafting"])
            self.assertEqual(r["rows_bucket"], 6 * c)

    def test_free_hbm_reads_bytes_as_gib(self) -> None:
        self.assertAlmostEqual(sim.LIVE_FREE_HBM_GIB, 6.765, places=3)

    def test_pipe_and_slot_cap_change_nothing_live_does_not_have(self) -> None:
        iso = sim.isolated_stacks(DEFAULTS)
        for name in ("L03_async_host_pipe", "L03_mtp_slots"):
            for c in sim.CHATS:
                self.assertEqual(speed(iso[name], c)["step_ms"], speed(sim.LIVE, c)["step_ms"])

    def test_drafting_stops_above_the_slot_cap(self) -> None:
        r = speed(replace(sim.LIVE, mtp_slots=8), 12)
        self.assertFalse(r["drafting"])
        self.assertLess(r["steady_tps"], speed(sim.LIVE, 12)["steady_tps"])

    def test_tight_ladder_is_the_one_the_card_logged(self) -> None:
        self.assertEqual(sorted(set(sim.TIGHT_LADDER) - set(sim.LIVE_LADDER)), [28, 36, 40, 44, 56, 80, 88, 112])

    def test_tight_buckets_gain_nothing_at_4_chats_and_a_little_at_8(self) -> None:
        self.assertEqual(sim.drain_gain(4, 4096, 6.0, True), 1.0)
        self.assertGreater(sim.drain_gain(8, 4096, 6.0, True), 1.0)
        self.assertLess(sim.drain_gain(8, 4096, 6.0, True), 1.03)


class Phase1Switches(SimTest):
    def test_the_set_passes_the_runner_check(self) -> None:
        self.assertEqual(sim.PHASE1_SWITCHES, {
            "BANZ_DSV41_MME_ATTN_FP8": 1, "BANZ_DSV41_MME_IDX": 1, "BANZ_CORE_TIGHT_STEP_BUCKETS": 1,
            "BANZ_CORE_ASYNC_HOST_PIPE": 1, "BANZ_DSV41_MTP_MAX_SLOTS": 16, "BANZ_DSV41_KV_QUANT": 0})
        sim.check_kv_quant(0, 1, 1)
        sim.check_kv_quant(1, 0, 0)

    def test_fp4_kv_with_a_bf16_reader_is_refused(self) -> None:
        for fp8, idx in ((1, 0), (0, 1), (1, 1)):
            with self.assertRaises(ValueError):
                sim.check_kv_quant(1, fp8, idx)


class Ingest(SimTest):
    def test_no_folder_means_marked_defaults(self) -> None:
        for folder in (None, self.folder / "absent", self.folder):
            report = sim.build_report(folder)
            self.assertTrue(report["pass"], report["violations"])
            for name, lane in report["lanes"].items():
                self.assertEqual(lane["source"], "default")
                self.assertTrue(lane["defaulted_keys"], name)

    def test_partial_folder_mixes_lanes_and_defaults(self) -> None:
        full = full_lanes()
        report = sim.build_report(self.write({n: full[n] for n in ("L01", "L04")}))
        self.assertTrue(report["pass"], report["violations"])
        sources = {n: x["source"] for n, x in report["lanes"].items()}
        self.assertEqual([n for n, s in sources.items() if s == "lane JSON"], ["L01", "L04"])
        self.assertEqual(report["lanes"]["L04"]["defaulted_keys"], [])
        self.assertEqual(report["hbm_shared"]["pinned_hot_mib"], 148.0)

    def test_full_folder_without_go_leaves_dspine2_out(self) -> None:
        report = sim.build_report(self.write(full_lanes(go=False)))
        self.assertTrue(report["pass"], report["violations"])
        self.assertTrue(all(x["defaulted_keys"] == [] for x in report["lanes"].values()), report["lanes"])
        self.assertEqual(report["recommended_stack"], "5_plus_L07_tree")
        self.assertFalse(report["lanes"]["L08"]["lever_on"])

    def test_full_folder_with_go_takes_dspine2_in(self) -> None:
        report = sim.build_report(self.write(full_lanes(go=True)))
        self.assertTrue(report["pass"], report["violations"])
        self.assertEqual(report["recommended_stack"], "6_plus_L08_dspine2")
        self.assertTrue(report["dspine2_in_recommended"])
        self.assertIn("6_plus_L08_dspine2", {b["stack"] for b in report["band_16c"]})
        self.assertGreater(sim.at(report["cumulative"]["6_plus_L08_dspine2"], 4)["wall_tps"],
                           sim.at(report["cumulative"]["5_plus_L07_tree"], 4)["wall_tps"])

    def test_go_needs_a_true_boolean_and_a_green_lane(self) -> None:
        for change in ({"go_for_mme_lowering": "true"}, {"go_for_mme_lowering": 1}, {"status": "BLOCKED"}, {"tests_failed": 1}):
            lane = {**full_lanes(go=True)["L08"], **change}
            self.assertFalse(sim.dspine2_go(self.lanes({"L08": lane})), change)

    def test_a_red_lane_loses_its_lever(self) -> None:
        full = full_lanes()
        cases = {"L04": {"byte_exact_failures": 2}, "L05": {"sram_collision_count": 1}, "L06": {"status": "BLOCKED"},
                 "L07": {"parity_mismatches": 1}}
        for name, change in cases.items():
            lanes = self.lanes({**full, name: {**full[name], **change}})
            stacks = sim.isolated_stacks(lanes)
            mine = next(s for k, s in stacks.items() if k.startswith(name))
            self.assertEqual(mine, sim.LIVE, name)

    def test_a_red_slab_lane_takes_tight_and_fp8_out(self) -> None:
        full = full_lanes()
        lanes = self.lanes({**full, "L01": {**full["L01"], "forbidden_host_spills": 3}})
        p1 = sim.phase1_stack(lanes)
        self.assertFalse(p1.tight or p1.fp8_attn)

    def test_broken_files_turn_the_lever_off(self) -> None:
        for text in ("{", "[]", "3", '{"lane": "L05", "status": "GREEN"}'):
            lane = self.lanes({"L04": text})["L04"]
            self.assertFalse(lane.ok, text)
            self.assertTrue(lane.notes)

    def test_bad_values_fall_back_to_the_default(self) -> None:
        lane = {**full_lanes()["L07"], "branched_accept_4c": "2.9", "branched_accept_8c": float("nan"), "verify_rows_8c": -4}
        lanes = self.lanes({"L07": lane})
        self.assertEqual(sim.drafts_of(replace(sim.LIVE, tree=True), 4, lanes)[1], 1.0 + sim.TREE_ACCEPT_DEFAULT)
        self.assertEqual(sim.drafts_of(replace(sim.LIVE, tree=True), 8, lanes)[:2], (6.0, 1.0 + sim.TREE_ACCEPT_DEFAULT))
        self.assertEqual(lanes["L07"].defaulted, ["branched_accept_4c", "verify_rows_8c", "branched_accept_8c"])


class Levers(SimTest):
    def test_fp8_attention_is_not_credited_below_its_row_gate(self) -> None:
        lanes = self.lanes(full_lanes())
        stack = replace(sim.LIVE, fp8_attn=True)
        for c in sim.CHATS:
            self.assertEqual(speed(stack, c, lanes)["saved_ms"]["L02"], 0.0)
        self.assertAlmostEqual(speed(stack, 8, lanes, fp8_min_rows=16)["saved_ms"]["L02"], 1.1)
        report = sim.build_report(self.folder)
        self.assertTrue(any("not credited" in n for n in report["lanes"]["L02"]["notes"]))

    def test_cm_patch_needs_a_compact_step(self) -> None:
        stack = replace(sim.LIVE, cm_patch=True)
        self.assertEqual(speed(stack, 1)["saved_ms"]["L04"], 0.0)
        self.assertGreater(speed(stack, 4)["saved_ms"]["L04"], 0.0)

    def test_cm_patch_never_saves_more_than_the_build_or_the_lane_ms(self) -> None:
        full = full_lanes()
        for fresh, patch in ((40.0, 0.0), (0.5, 0.1)):
            lane = {**full["L04"], "fresh_ms_b48": fresh, "patch_ms_b48": patch}
            r = speed(replace(sim.LIVE, cm_patch=True), 8, self.lanes({"L04": lane}))
            build = sim.live_step(48, 4096, 48).parts["cm_chain_build"]
            self.assertLessEqual(r["saved_ms"]["L04"], min(build, fresh - patch) + 1e-9)

    def test_a_missing_patch_time_is_no_full_cut(self) -> None:
        lane = {k: v for k, v in full_lanes()["L04"].items() if not k.startswith("patch_ms")}
        r = speed(replace(sim.LIVE, cm_patch=True), 8, self.lanes({"L04": lane}))
        build = sim.live_step(48, 4096, 48).parts["cm_chain_build"]
        self.assertAlmostEqual(r["saved_ms"]["L04"], sim.CM_PATCH_DEFAULT_CUT * build)

    def test_sram_sums_and_the_flat_chain_stop_at_64_rows(self) -> None:
        lanes = self.lanes(full_lanes())
        stack = replace(sim.LIVE, sram_exchange=True, flat_chain=True)
        for c in sim.CHATS:
            saved = speed(stack, c, lanes)["saved_ms"]
            self.assertEqual((saved["L05"] > 0.0, saved["L06"] > 0.0), (c <= 8, c <= 8), c)

    def test_huge_claims_are_capped_by_the_part_they_shorten(self) -> None:
        full = full_lanes()
        for b in (6, 24, 48, 64):
            full["L05"][f"roce_ms_saved_b{b}_est"] = full["L06"][f"launch_ms_saved_b{b}_est"] = 500.0
        r = speed(replace(sim.LIVE, sram_exchange=True, flat_chain=True), 8, self.lanes(full))
        parts = sim.live_step(48, 4096, 48).parts
        self.assertLess(r["saved_ms"]["L05"], parts["exchange"])
        self.assertLess(r["saved_ms"]["L06"], parts["launch"])
        self.assertGreater(r["step_ms"], r["floor_ms"])

    def test_a_negative_saving_makes_the_step_longer(self) -> None:
        full = full_lanes()
        full["L05"].update({f"roce_ms_saved_b{b}_est": -0.5 for b in (6, 24, 48, 64)})
        r = speed(replace(sim.LIVE, sram_exchange=True), 4, self.lanes(full))
        self.assertGreater(r["step_ms"], speed(sim.LIVE, 4)["step_ms"])

    def test_a_wider_tree_pays_for_its_rows(self) -> None:
        full = full_lanes()
        full["L07"].update({"verify_rows_1c": 8.0, "branched_accept_1c": 2.0})
        report = sim.build_report(self.write(full))
        tree, linear = (sim.at(report["cumulative"][k], 1) for k in ("5_plus_L07_tree", "4_plus_L06_flat_chain"))
        self.assertEqual(tree["rows_bucket"], 8)
        self.assertLess(tree["steady_tps"], linear["steady_tps"])
        self.assertTrue(any("slower" in n and "1c" in n for n in report["lanes"]["L07"]["notes"]))

    def test_isolated_savings_add_up_to_the_stack(self) -> None:
        report = sim.build_report()
        for c in sim.CHATS:
            one = sum(sum(sim.at(report["isolated"][k], c)["saved_ms"].values())
                      for k in ("L04_cm_patch", "L05_sram_roce", "L06_flat_chain"))
            stack = sum(sim.at(report["cumulative"]["4_plus_L06_flat_chain"], c)["saved_ms"].values())
            self.assertAlmostEqual(one, stack, places=9)


class Monotonic(SimTest):
    def check(self, report: Dict[str, Any]) -> None:
        cum = report["cumulative"]
        names = list(cum)
        for ctx in sim.CONTEXTS:
            for c in sim.CHATS:
                steps = [sim.at(cum[n], c, ctx)["step_ms"] for n in names[1:5]]
                self.assertEqual(steps, sorted(steps, reverse=True), f"{ctx} {c}")
            for c in FEW:
                for key in ("steady_tps", "wall_tps"):
                    self.assertGreaterEqual(sim.at(cum[names[5]], c, ctx)[key], sim.at(cum[names[4]], c, ctx)[key])

    def test_phase2_is_no_slower_than_phase1_and_phase3a_no_slower_than_phase2(self) -> None:
        self.check(sim.build_report())

    def test_the_same_with_full_lane_values(self) -> None:
        self.check(sim.build_report(self.write(full_lanes())))

    def test_the_matrix_has_every_stack_lever_context_and_chat_count(self) -> None:
        report = sim.build_report()
        self.assertEqual((len(report["cumulative"]), len(report["isolated"])), (7, 9))
        for rows in (*report["cumulative"].values(), *report["isolated"].values()):
            self.assertEqual({(r["ctx"], r["chats"]) for r in rows}, {(x, c) for x in sim.CONTEXTS for c in sim.CHATS})

    def test_more_experts_slow_16_chats_down(self) -> None:
        for b in sim.build_report()["band_16c"]:
            walls = [b[k]["wall_tps"] for k in ("optimistic", "act_e_48", "act_e_55")]
            self.assertEqual(walls, sorted(walls, reverse=True))
            self.assertLess(walls[2], walls[0])


class Guards(SimTest):
    def setUp(self) -> None:
        super().setUp()
        self.rows = [speed(sim.LIVE, c) for c in sim.CHATS]

    def trips(self, word: str, *, err: float = 5.0, slab: float = 180.0, lanes: Optional[Dict[str, sim.Lane]] = None,
              **row: Any) -> None:
        rows = [*self.rows[:-1], {**self.rows[-1], **row}]
        bad = sim.check_guards(err, slab, rows, lanes or DEFAULTS)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn(word, bad[0])

    def test_good_inputs_pass(self) -> None:
        self.assertEqual(sim.check_guards(6.0, 200.0, self.rows, DEFAULTS), [])

    def test_calibration_error(self) -> None:
        self.trips("calibration", err=6.01)
        self.trips("calibration", err=math.nan)

    def test_hbm_shared(self) -> None:
        self.trips("hbm_shared", slab=250.0)
        self.trips("hbm_shared", slab=math.nan)

    def test_free_hbm(self) -> None:
        self.trips("free HBM", free_hbm_gib=2.0)

    def test_power(self) -> None:
        self.trips("power", power_w=610.0)
        self.trips("power", power_w=math.nan)

    def test_steps_that_no_step_can_have(self) -> None:
        for ms in (0.0, -1.0, math.nan, math.inf):
            self.trips("step_ms", step_ms=ms)
        self.trips("wall_tps", wall_tps=math.inf)

    def test_closed_levers(self) -> None:
        for name in sim.CLOSED_LEVERS:
            self.trips("closed lever", saved_ms={**self.rows[-1]["saved_ms"], name: 0.01})
        self.trips("closed lever", saved_ms={})

    def test_a_lane_that_claims_a_closed_lever(self) -> None:
        self.trips("L05 claims", lanes=self.lanes({"L05": {**full_lanes()["L05"], "i_d_ms_saved": 0.4}}))

    def test_no_rows_at_all_is_a_failure(self) -> None:
        self.assertGreaterEqual(len(sim.check_guards(5.0, 180.0, [], DEFAULTS)), 2)

    def test_closed_levers_are_zero_in_every_simulated_row(self) -> None:
        report = sim.build_report(self.write(full_lanes(go=True)))
        for rows in (*report["cumulative"].values(), *report["isolated"].values()):
            for r in rows:
                self.assertEqual([r["saved_ms"][n] for n in sim.CLOSED_LEVERS], [0.0, 0.0])


class SlabBudget(SimTest):
    def test_default_budget(self) -> None:
        slab = sim.slab_budget(DEFAULTS)
        self.assertEqual((slab["pinned_hot_mib"], slab["peak_mib"], slab["headroom_mib"]), (152.0, 184.0, 16.0))

    def test_templates_count_unless_they_live_in_host_memory(self) -> None:
        l04 = {**full_lanes()["L04"], "template_mem_mib": 40.0}
        self.assertEqual(sim.slab_budget(self.lanes({"L04": l04}))["peak_mib"], 224.0)
        self.assertEqual(sim.slab_budget(self.lanes({"L04": {**l04, "template_region": "host"}}))["peak_mib"], 184.0)


class CommandLine(SimTest):
    def test_a_good_run_exits_0_and_writes_both_reports(self) -> None:
        code, text = self.run_cli()
        self.assertEqual(code, 0, text)
        report = json.loads((self.folder / "ds_conc_sim_v5_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["pass"])
        md = (self.folder / "ds_conc_sim_v5_report.md").read_text(encoding="utf-8")
        for dash in (chr(0x2014), chr(0x2013)):
            self.assertNotIn(dash, md)

    def test_a_lane_over_the_slab_cap_exits_1(self) -> None:
        self.write({"L01": {**full_lanes()["L01"], "peak_hbm_shared_mib": 250.0}})
        code, text = self.run_cli("--metrics-dir", str(self.folder))
        self.assertEqual(code, 1)
        self.assertIn("GUARD FAILED: hbm_shared 250.0 MiB", text)

    def test_lane_metrics_have_every_key_and_no_false_green(self) -> None:
        out = self.folder / "L09.json"
        code, _ = self.run_cli("--l09-out", str(out), "--tests-passed", "9")
        got = json.loads(out.read_text(encoding="utf-8"))
        keys = ("lane status calib_max_abs_err_pct calib_pass hbm_shared_peak_mib min_free_hbm_gib max_power_w p1_4k_4c_wall "
                "p1_4k_8c_wall p2_4k_4c_wall p2_4k_8c_wall p3a_4k_4c_wall p3a_4k_8c_wall p3a_4k_12c_wall p3a_4k_16c_wall_opt "
                "p3a_4k_16c_wall_cons tests_passed tests_failed").split()
        self.assertEqual((code, list(got), got["status"]), (0, keys, "GREEN"))
        report = sim.build_report()
        self.assertEqual(sim.lane_metrics(report, 9, 1)["status"], "BLOCKED")
        self.assertEqual(sim.lane_metrics(report, 0, 0)["status"], "BLOCKED")


if __name__ == "__main__":
    outcome = unittest.main(exit=False, argv=sys.argv).result
    failed = len({t.id() for t, _ in (*outcome.failures, *outcome.errors)})
    print(f"TESTS passed={outcome.testsRun - failed} failed={failed}")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
