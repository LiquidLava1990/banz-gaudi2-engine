#!/usr/bin/env python3
"""Unit tests for tools/forge_tune_adapters/muse_glimmer.py.
Run: python3 -I tools/test_forge_tune_muse_glimmer.py
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banz_forge_tune as tune  # noqa: E402
import forge_tune_adapters  # noqa: E402

TREE = HERE.parent
MODEL_ID = "muse-glimmer-1.5-30b"
TMP_ROOT = pathlib.Path(
    os.environ.get("BANZ_TEST_SCRATCH")
    or "/opt/banz-work"
)


def make_reg_tree(root: pathlib.Path, switches: dict[str, str], with_candidate: bool = False) -> pathlib.Path:
    levers_dir = root / "levers"
    levers_dir.mkdir(parents=True, exist_ok=True)
    releases = {
        "releases": [
            {
                "model": MODEL_ID,
                "name": "mg6-abl-20261226",
                "sources": ["/opt/banz-f1/release/mg.env"],
                "state": "live",
                "switches": dict(switches),
            }
        ]
    }
    levers = []
    if with_candidate:
        levers.append(
            {
                "name": "BANZ_CORE_DECODER_CARD_PICK",
                "kind": "speed",
                "values": ["0", "1"],
                "default": "0",
                "layouts": ["TP1"],
                "needs": {"kernels": ["banz_dsv4_argmax_part_f32"], "spec": [], "firmware": "", "switches": {}},
                "conflicts": [],
                "text": "same",
                "status": {
                    MODEL_ID: {"state": "candidate", "value": "1", "reason": "test candidate", "web": []}
                },
                "web": [],
                "read_at": [],
                "reads": 1,
                "judged": "hand",
            }
        )
    register = {"schema": "banz.levers/1", "levers": levers}
    (levers_dir / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    (levers_dir / "register.json").write_text(json.dumps(register), encoding="utf-8")
    return root


class MuseGlimmerAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.work = pathlib.Path(tempfile.mkdtemp(dir=TMP_ROOT))
        self.adapter = forge_tune_adapters.load(MODEL_ID)

    def tearDown(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)

    def test_load_by_id_and_alias(self) -> None:
        by_alias = forge_tune_adapters.load("muse_glimmer")
        self.assertIs(self.adapter, by_alias)
        self.assertIn("muse_glimmer", forge_tune_adapters.known())
        self.assertEqual(self.adapter.NAME, MODEL_ID)
        self.assertEqual(self.adapter.STRATEGY, "single")
        self.assertTrue(self.adapter.NEEDS_CARD)
        self.assertEqual(self.adapter.DEFAULT_LAYOUT, "TP1")
        self.assertEqual(self.adapter.KERNEL_DIR, "tpc_elfs")

    def test_counts_and_layouts(self) -> None:
        self.assertEqual(self.adapter.counts("TP1"), list(range(1, 17)))
        with self.assertRaises(ValueError):
            self.adapter.counts("TP4")

    def test_kernel_exists_matches_mg6_stage(self) -> None:
        stage = self.work / "stage"
        (stage / "tpc_elfs").mkdir(parents=True)
        (stage / "tpc_elfs" / "banz_piece_attn_bf16.o").write_bytes(b"obj")
        self.assertTrue(self.adapter.kernel_exists(stage, "banz_piece_attn_bf16"))
        self.assertFalse(self.adapter.kernel_exists(stage, "missing_kernel"))
        if self.adapter.RELEASE_DIR.is_dir():
            self.assertTrue(self.adapter.kernel_exists(self.adapter.RELEASE_DIR, "banz_piece_attn_bf16"))
            self.assertTrue(self.adapter.kernel_exists(self.adapter.RELEASE_DIR, "banz_dsv4_argmax_part_f32"))

    def test_refuses_modules_0_to_3_and_invalid_cards(self) -> None:
        for bad in (0, 1, 2, 3, -1, 8, None, True):
            if bad is not None:
                with self.assertRaises(ValueError):
                    self.adapter.lock_path(bad)
                with self.assertRaises(ValueError):
                    self.adapter.frame_name(bad)
                with self.assertRaises(ValueError):
                    self.adapter.card_script(bad, "echo hi", self.work / "out")
                with self.assertRaises(ValueError):
                    self.adapter.queue_command(bad, self.work / "s.sh", self.work / "q.log")
                with self.assertRaises(ValueError):
                    self.adapter.card_runner(
                        {"card": bad, "port": 18265, "stage": self.work, "out": self.work, "base_name": "mg6"}
                    )
            self.assertNotEqual(self.adapter.frame_problem(bad), "")

    def test_allowed_cards_4_to_7_frame_and_locks(self) -> None:
        for card in (4, 5, 6, 7):
            lp = self.adapter.lock_path(card)
            self.assertEqual(lp.name, f"card{card}.lock")
            script = self.adapter.card_script(card, "python3 -I tune.py --in-frame", self.work / "out")
            self.assertIn("flock -n", script)
            self.assertIn(f"card{card}.lock", script)
            self.assertIn(f"FORGE_FRAME={self.adapter.frame_name(card)}", script)
            with mock.patch.dict(os.environ, {"FORGE_FRAME": self.adapter.frame_name(card)}, clear=False):
                self.assertEqual(self.adapter.frame_problem(card), "")
            with mock.patch.dict(os.environ, {"FORGE_FRAME": "wrong"}, clear=False):
                self.assertNotEqual(self.adapter.frame_problem(card), "")
            self.assertIn("setsid nohup bash", self.adapter.queue_command(card, self.work / "s.sh", self.work / "q.log"))

    def test_session_config_and_make_plan(self) -> None:
        base_env = self.adapter.base_overlay() if self.adapter.MG_ENV.is_file() else {}
        base_env_without_pick = {k: v for k, v in base_env.items() if k != "BANZ_CORE_DECODER_CARD_PICK"}
        reg_tree = make_reg_tree(self.work / "reg", base_env_without_pick, with_candidate=True)
        stage = self.work / "stage"
        (stage / "tpc_elfs").mkdir(parents=True)
        (stage / "tpc_elfs" / "banz_dsv4_argmax_part_f32.o").write_bytes(b"obj")
        args = tune.build_parser().parse_args([
            "--model", MODEL_ID,
            "--stage", str(stage),
            "--port", "18265",
            "--card", "5",
            "--out", str(self.work / "out"),
            "--register", str(reg_tree),
            "--dry-run",
        ])
        cfg = tune.session_config(args, self.adapter)
        self.assertEqual(cfg["model"], MODEL_ID)
        self.assertEqual(cfg["layout"], "TP1")
        self.assertEqual(cfg["counts"], list(range(1, 17)))
        self.assertEqual(cfg["base_name"], "mg6-abl-20261226")
        self.assertEqual(cfg["strategy"], "single")

        # When mg.env already contains BANZ_CORE_DECODER_CARD_PICK=1, make_plan skips it as already live.
        if "BANZ_CORE_DECODER_CARD_PICK" in base_env:
            tries_live = tune.make_plan(args, self.adapter, cfg)
            self.assertEqual(tries_live, [])
            self.assertIn("already live", cfg["skipped"]["BANZ_CORE_DECODER_CARD_PICK"])

        # With base cleared of that switch, make_plan schedules it (since kernel exists in stage).
        cfg2 = dict(cfg)
        cfg2["base"] = {}
        tries = tune.make_plan(args, self.adapter, cfg2)
        self.assertEqual([t["name"] for t in tries], ["BANZ_CORE_DECODER_CARD_PICK"])

    def test_dry_run_exits_zero_with_mg6_release_tree(self) -> None:
        base_env = self.adapter.base_overlay() if self.adapter.MG_ENV.is_file() else {}
        reg_tree = make_reg_tree(self.work / "reg_dry", base_env, with_candidate=False)
        out_dir = self.work / "dry_out"
        stage = self.adapter.RELEASE_DIR if self.adapter.RELEASE_DIR.is_dir() else self.work
        code = tune.main([
            "--model", MODEL_ID,
            "--stage", str(stage),
            "--port", "18265",
            "--out", str(out_dir),
            "--register", str(reg_tree),
            "--dry-run",
        ])
        self.assertEqual(code, 0)
        profile = json.loads((out_dir / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["model"], MODEL_ID)
        self.assertEqual(profile["base_release"], "mg6-abl-20261226")
        self.assertEqual(profile["verdict"], "NO CANDIDATES")
        self.assertTrue(profile["dry_run"])

    def test_release_info_matches_mg6(self) -> None:
        if not (self.adapter.MG_CONF.is_file() and self.adapter.MG_SPEC.is_file()):
            self.skipTest("mg6 release not present")
        info = self.adapter.release_info()
        self.assertEqual(info["model_id"], MODEL_ID)
        self.assertEqual(info["modules"], [4, 5, 6, 7])
        self.assertEqual(info["ports"], [18264, 18265, 18266, 18267])
        self.assertEqual(info["router_port"], 18276)
        self.assertEqual(info["context"], 262144)
        self.assertEqual(info["chats"], 16)

    def test_adapter_source_never_mentions_restricted_modules(self) -> None:
        src = (HERE / "forge_tune_adapters" / "muse_glimmer.py").read_text(encoding="utf-8")
        self.assertNotIn("0,1,2,3", src)
        self.assertNotIn("0-3", src)
        self.assertNotIn("Modules 0", src)
        self.assertNotIn("modules 0", src)
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)


    def test_card_runner_wires_mg_arm_and_card6_env(self) -> None:
        import subprocess
        arm_sh = HERE / "mg_arm.sh"
        self.assertTrue(arm_sh.is_file())
        self.assertEqual(self.adapter.ARM_SCRIPT, arm_sh)
        src = arm_sh.read_text(encoding="utf-8")
        self.assertNotIn("0,1,2,3", src)
        self.assertNotIn("0-3", src)
        self.assertNotIn("Modules 0", src)
        self.assertNotIn("modules 0", src)
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)
        self.assertNotIn("mg_runner.sh", (HERE / "forge_tune_adapters" / "muse_glimmer.py").read_text(encoding="utf-8"))
        for card in (4, 5, 6, 7):
            runner = self.adapter.card_runner(
                {"card": card, "port": 18260 + card, "stage": self.work, "out": self.work / "arms", "base_name": "mg6-abl-20261226"}
            )
            argv = runner.command("t0", [("speed",)], {})
            self.assertIn(str(arm_sh), argv)
            if self.adapter.RELEASE_DIR.is_dir():
                proc = subprocess.run(
                    ["env", "FORGE_ARM_DRY=1", *argv[1:]],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
                if card == 6:
                    self.assertIn("BANZ_OWNER_RELEASE_CARD6=1", proc.stdout)
                else:
                    self.assertNotIn("BANZ_OWNER_RELEASE_CARD6=1", proc.stdout)
        # Refuse disallowed module numbers and locked overrides in mg_arm.sh
        for bad in (0, 1, 2, 3, 8):
            proc = subprocess.run(
                ["env", "FORGE_ARM_DRY=1", "FORGE_BASE_RELEASE=mg6-abl-20261226", "bash", str(arm_sh),
                 str(bad), "18265", str(self.work), str(self.work / "bad"), "tbad", "speed:262144:256"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
        proc_lock = subprocess.run(
            ["env", "FORGE_ARM_DRY=1", "FORGE_BASE_RELEASE=mg6-abl-20261226", "bash", str(arm_sh),
             "5", "18265", str(self.work), str(self.work / "bad"), "tlock", "speed:262144:256",
             "BANZ_ALLOWED_MODULES=4"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_lock.returncode, 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
