#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/banz_forge_foundry_join.py (Desk 8 Forge -> Foundry join)."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import banz_forge_foundry_join as join  # noqa: E402
import banz_sim_gate0 as sim_gate0  # noqa: E402


class TestForgeFoundryJoin(unittest.TestCase):
    def test_bucket_rows_and_mixed_collapse(self) -> None:
        self.assertEqual(join.bucket_rows(182, 16), 192)
        self.assertEqual(join.bucket_rows(192, 16), 192)
        self.assertEqual(join.bucket_rows(233, 16), 240)
        steps = join.canonical_steps(
            decode_rows=[1, 4, 8, 12, 16, 24, 32, 48, 64],
            mixed_rows=list(range(182, 234)),
            prefill_depths=[4096, 14000],
            row_bucket=16,
        )
        # 9 decode + 4 mixed buckets (192, 208, 224, 240) + 2 prefill = 15 total
        self.assertEqual(len(steps), 15)
        self.assertIn("192", steps)
        self.assertIn("240", steps)
        self.assertIn("p4096", steps)
        self.assertNotIn("182", steps)

    def test_build_cmd_dry_and_live(self) -> None:
        cmd_dry = join.build_foundry_cmd(
            player_bin="banz_step_player",
            spec_path="s.json",
            pack_dir="p",
            elfs_dir="e",
            tokens_path="t.bin",
            foundry_dir="f",
            steps=["12", "48", "p4096"],
            dry=True,
        )
        self.assertIn("--dry", cmd_dry)
        self.assertIn("12,48,p4096", cmd_dry)
        cmd_live = join.build_foundry_cmd(
            player_bin="banz_step_player",
            spec_path="s.json",
            pack_dir="p",
            elfs_dir="e",
            tokens_path="t.bin",
            foundry_dir="f",
            steps=["48"],
            dry=False,
        )
        self.assertNotIn("--dry", cmd_live)

    def test_promote_forms_validates_and_rejects_planted_faults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "foundry"
            dst = pathlib.Path(td) / "release_forms"
            src.mkdir()
            (src / "best.48.txt").write_text(
                "foundry 1\nrecord same\nsays room 2\njob whole | x\ngroup 0\n",
                encoding="utf-8",
            )
            (src / "best.bad_hdr.txt").write_text("garbage 0\ngroup 0\n", encoding="utf-8")
            (src / "best.drop.txt").write_text(
                "foundry 1\nrecord drop rms_norm\njob whole | x\ngroup 0\n",
                encoding="utf-8",
            )
            res = join.promote_forms(src, dst)
            self.assertEqual(res["accepted"], ["best.48.txt"])
            self.assertEqual(sorted(res["rejected"].keys()), ["best.bad_hdr.txt", "best.drop.txt"])
            self.assertTrue((dst / "best.48.txt").is_file())
            self.assertFalse((dst / "best.drop.txt").exists())

    def test_rejects_empty_steps(self) -> None:
        with self.assertRaises(ValueError):
            join.build_foundry_cmd(
                player_bin="p", spec_path="s", pack_dir="p", elfs_dir="e",
                tokens_path="t", foundry_dir="f", steps=[],
            )

    def test_onboarding_pipeline_order_and_dry_run_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "onboard"
            pipe = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["12", "48", "p4096"],
                with_core_desks=True,
                live=False,
            )
            self.assertTrue(pipe["dry_run"])
            self.assertFalse(pipe["live"])
            self.assertIsNone(pipe["card"])
            self.assertEqual(
                [s["id"] for s in pipe["stages"]],
                ["forge_tune", "core_desks_gate", "foundry_optimize", "form_validate_copy"],
            )
            self.assertEqual([s["index"] for s in pipe["stages"]], [1, 2, 3, 4])
            self.assertTrue(all(not s["uses_card"] for s in pipe["stages"]))
            self.assertIn("--dry-run", pipe["stages"][0]["cmd"])
            self.assertIn("tools/banz_core_desks.py", pipe["stages"][1]["cmd"])
            self.assertIn("--dry", pipe["stages"][2]["cmd"])
            self.assertEqual(pipe["gate_status"], "pending")
            self.assertFalse(pipe["ready_for_promote"])

    def test_onboarding_pipeline_live_requires_explicit_card(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "onboard"
            with self.assertRaises(ValueError):
                join.build_onboarding_pipeline(
                    model_id="sample_model",
                    stage_dir="stage_dir",
                    out_dir=out,
                    steps=["48"],
                    live=True,
                    card=None,
                )
            pipe = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["48"],
                live=True,
                card=5,
            )
            self.assertFalse(pipe["dry_run"])
            self.assertEqual(pipe["card"], 5)
            self.assertIn("--card", pipe["stages"][0]["cmd"])
            self.assertIn("--write-card-script", pipe["stages"][0]["cmd"])
            self.assertFalse(pipe["stages"][1]["uses_card"])
            self.assertNotIn("--dry", pipe["stages"][2]["cmd"])

    def test_onboarding_pipeline_rejects_gate_failure_and_missing_or_bad_forms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "onboard"
            failed = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["48"],
                with_core_desks=True,
                core_desks_passed=False,
            )
            self.assertEqual(failed["gate_status"], "failed")
            self.assertFalse(failed["ready_for_promote"])
            self.assertFalse(failed["stages"][2]["enabled"])
            self.assertFalse(failed["stages"][3]["enabled"])
            self.assertIn("gate failed", failed["rejection_reason"])

            with self.assertRaises(ValueError):
                join.build_onboarding_pipeline(
                    model_id="sample_model",
                    stage_dir="stage_dir",
                    out_dir=out,
                    steps=["48"],
                    with_core_desks=True,
                    core_desks_passed=False,
                    strict_checks=True,
                )

            missing_forms = out / "does_not_exist"
            miss = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["48"],
                core_desks_passed=True,
                promote_from=missing_forms,
            )
            self.assertEqual(miss["form_status"], "missing")
            self.assertFalse(miss["ready_for_promote"])
            self.assertFalse(miss["stages"][3]["enabled"])

            empty_forms = out / "empty_forms"
            empty_forms.mkdir(parents=True)
            empty = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["48"],
                core_desks_passed=True,
                promote_from=empty_forms,
            )
            self.assertEqual(empty["form_status"], "missing")
            self.assertFalse(empty["ready_for_promote"])

            bad_forms = out / "bad_forms"
            bad_forms.mkdir(parents=True)
            (bad_forms / "best.48.txt").write_text(
                "foundry 1\nrecord drop rms_norm\njob whole | x\ngroup 0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                join.build_onboarding_pipeline(
                    model_id="sample_model",
                    stage_dir="stage_dir",
                    out_dir=out,
                    steps=["48"],
                    core_desks_passed=True,
                    promote_from=bad_forms,
                    strict_checks=True,
                )

            good_forms = out / "good_forms"
            good_forms.mkdir(parents=True)
            (good_forms / "best.48.txt").write_text(
                "foundry 1\nrecord same\nsays room 2\njob whole | x\ngroup 0\n",
                encoding="utf-8",
            )
            ok = join.build_onboarding_pipeline(
                model_id="sample_model",
                stage_dir="stage_dir",
                out_dir=out,
                steps=["48"],
                core_desks_passed=True,
                promote_from=good_forms,
            )
            self.assertEqual(ok["form_status"], "valid")
            self.assertTrue(ok["ready_for_promote"])
            self.assertIsNone(ok["rejection_reason"])

    def test_cli_with_core_desks_emits_manifest_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "cli_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = join.main([
                    "--model-id", "demo_model",
                    "--stage-dir", "demo_stage",
                    "--port", "8123",
                    "--with-core-desks",
                    "--out-dir", str(out),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertIn("pipeline", payload)
            manifest = json.loads((out / "foundry_plan.json").read_text(encoding="utf-8"))
            self.assertIn("pipeline", manifest)
            self.assertEqual(
                [s["id"] for s in manifest["pipeline"]["stages"]],
                ["forge_tune", "core_desks_gate", "foundry_optimize", "form_validate_copy"],
            )
            self.assertTrue(manifest["pipeline"]["dry_run"])
            self.assertIn("--dry", manifest["foundry_cmd"])

            with self.assertRaises(ValueError):
                join.main([
                    "--model-id", "demo_model",
                    "--with-core-desks",
                    "--live",
                    "--out-dir", str(out),
                ])



    def test_sim_gate0_fail_open_when_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            miss_sim = pathlib.Path(td) / "no_sim.py"
            miss_pol = pathlib.Path(td) / "no_pol.json"
            cands = [{"name": "BANZ_CORE_A"}, {"name": "BANZ_CORE_B"}]
            res = sim_gate0.rank_and_prune_candidates(
                cands, sim_path=miss_sim, policy_path=miss_pol
            )
            self.assertEqual(res["status"], "skipped_missing")
            self.assertEqual(res["kept"], cands)
            self.assertEqual(res["pruned"], [])

    def test_sim_gate0_ranks_and_prunes_with_v3_sim_and_policy(self) -> None:
        sim_p = sim_gate0.DEFAULT_SIM_PATH
        pol_p = sim_gate0.DEFAULT_POLICY_PATH
        if not (sim_p.is_file() and pol_p.is_file()):
            self.skipTest("host simulator v3 files not present")
        cands = [
            {"name": "BANZ_CORE_UNKNOWN_OPT", "expected_pct": 1.0},
            {"name": "BANZ_CORE_MOE_ONCARD_ROUTE", "reason": "moe_route_oncard_scalar"},
            {"name": "BANZ_CORE_EDMA_ASYNC_SRAM"},
            {"name": "BANZ_CORE_SPEC_TREE_ONCARD"},
        ]
        res = sim_gate0.rank_and_prune_candidates(cands, sim_path=sim_p, policy_path=pol_p)
        self.assertEqual(res["status"], "ok")
        kept_names = [c["name"] for c in res["kept"]]
        pruned_names = [p["name"] for p in res["pruned"]]
        self.assertIn("BANZ_CORE_MOE_ONCARD_ROUTE", pruned_names)
        self.assertNotIn("BANZ_CORE_MOE_ONCARD_ROUTE", kept_names)
        self.assertIn("BANZ_CORE_UNKNOWN_OPT", kept_names)
        self.assertEqual(kept_names[-1], "BANZ_CORE_UNKNOWN_OPT")

    def test_sim_gate0_env_and_pipeline_cli(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "sim_cli"
            prev = os.environ.get("BANZ_FORGE_SIM_GATE0")
            try:
                os.environ["BANZ_FORGE_SIM_GATE0"] = "1"
                self.assertTrue(sim_gate0.sim_gate0_enabled(False))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = join.main([
                        "--model-id", "demo_model",
                        "--stage-dir", "demo_stage",
                        "--with-core-desks",
                        "--out-dir", str(out),
                    ])
                self.assertEqual(rc, 0)
                manifest = json.loads((out / "foundry_plan.json").read_text(encoding="utf-8"))
                self.assertIn("--sim-gate0", manifest["pipeline"]["stages"][0]["cmd"])
                self.assertIsNotNone(manifest["pipeline"]["sim_gate0"])
                self.assertIn(manifest["pipeline"]["sim_gate0"]["status"], ("ok", "partial", "skipped_missing"))
            finally:
                if prev is None:
                    os.environ.pop("BANZ_FORGE_SIM_GATE0", None)
                else:
                    os.environ["BANZ_FORGE_SIM_GATE0"] = prev

if __name__ == "__main__":
    unittest.main()
