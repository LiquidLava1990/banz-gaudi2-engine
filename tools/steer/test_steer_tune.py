#!/usr/bin/env python3
"""Tests of steer_tune.py on made up activations (no model, no card): the direction is found and the base mean's
part removed, the threshold sorts held out rows, the settings file is the engine's format, the CPU update removes the
target's projection with the row norm kept, the offline cost proxy grows with strength, and the pick puts the quality
of the graded work prompts first and refuses runs on different prompts. Run: python3 -I test_steer_tune.py"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steer_tune as stt  # noqa: E402

H = 48


def made_rows(rng, n, base_mean, push, along, noise=0.3):
    """Rows = a shared base mean + push * along + noise."""
    return [[b + push * u + rng.gauss(0.0, noise) for b, u in zip(base_mean, along)] for _ in range(n)]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(1224)
        self.base_mean = [self.rng.gauss(2.0, 1.0) for _ in range(H)]
        raw = [self.rng.gauss(0.0, 1.0) for _ in range(H)]
        ub = stt.unit(self.base_mean)
        along = stt.dot(raw, ub)
        self.true_dir = stt.unit([x - along * u for x, u in zip(raw, ub)])  # orthogonal to the base mean
        self.target = made_rows(self.rng, 40, self.base_mean, 3.0, self.true_dir)
        self.base = made_rows(self.rng, 40, self.base_mean, 0.0, self.true_dir)
        self.tmp = tempfile.mkdtemp(prefix="steer_tune_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class DirectionTests(Fixture):
    def test_finds_the_planted_direction(self):
        d, _ = stt.direction_of(self.target, self.base)
        self.assertGreater(stt.dot(d, self.true_dir), 0.97)
        self.assertAlmostEqual(stt.norm(d), 1.0, places=9)

    def test_base_mean_part_is_removed(self):
        # a target set that also sits further out along the base mean: the raw difference leans on it, the
        # direction does not
        shifted = [[x + 0.8 * u for x, u in zip(r, stt.unit(self.base_mean))] for r in self.target]
        d, cos_raw = stt.direction_of(shifted, self.base)
        self.assertGreater(abs(cos_raw), 0.1)
        self.assertLess(abs(stt.dot(d, stt.unit(stt.mean_rows(self.base)))), 1e-9)

    def test_threshold_sorts_held_out_rows(self):
        d, _ = stt.direction_of(self.target, self.base)
        desc = stt.describe(d, self.target, self.base)
        rng = random.Random(7)
        tt = made_rows(rng, 30, self.base_mean, 3.0, self.true_dir)
        tb = made_rows(rng, 30, self.base_mean, 0.0, self.true_dir)
        acc = stt.sort_accuracy(desc["threshold"], [stt.dot(r, d) for r in tt], [stt.dot(r, d) for r in tb])
        self.assertGreater(desc["separation"], 1.5)
        self.assertGreaterEqual(acc, 0.95)

    def test_bf16_round_trip_and_step(self):
        for kind, rows in (("target", self.target), ("base", self.base)):
            os.makedirs(os.path.join(self.tmp, "rows", kind))
            stt.write_bf16_rows(os.path.join(self.tmp, "rows", kind, "L5.bf16"), rows)
        back = stt.read_bf16_rows(os.path.join(self.tmp, "rows", "target", "L5.bf16"), H)
        self.assertEqual(len(back), 40)
        self.assertLess(max(abs(a - b) for a, b in zip(back[0], self.target[0])), 0.05)
        stt.main(["direction", "--work", self.tmp, "--rows", os.path.join(self.tmp, "rows"), "--hidden", str(H)])
        dirs = stt.load_json(os.path.join(self.tmp, "directions.json"))
        self.assertEqual(dirs["best_layer"], 5)
        self.assertGreater(stt.dot(stt.b64_floats(dirs["layers"]["5"]["direction"]), self.true_dir), 0.95)
        with self.assertRaises(ValueError):
            stt.read_bf16_rows(os.path.join(self.tmp, "rows", "target", "L5.bf16"), H + 1)


class SettingsTests(Fixture):
    def dirs(self):
        d, _ = stt.direction_of(self.target, self.base)
        row = stt.describe(d, self.target, self.base)
        row["direction"] = stt.floats_b64(d)
        return {"hidden": H, "layers": {"12": row}, "best_layer": 12}

    def test_engine_format(self):
        s = stt.settings_for(self.dirs(), 12, 0.8, "project_out", True, False, "dimmer")
        self.assertEqual(s["format"], "banz-patch-1")
        rule = s["dynamic_rules"][0]
        self.assertEqual((rule["layers"], rule["op"], rule["strength"], rule["preserve_norm"], rule["hook"]),
                         ("12", "project_out", 0.8, True, "post_ffn"))
        self.assertEqual(len(s["vectors"]["direction"]["values"]), H)
        self.assertNotIn("when", rule)
        json.dumps(s)

    def test_tripwire_is_a_latch_the_kernel_runs(self):
        s = stt.settings_for(self.dirs(), 12, 1.0, "project_out", True, True, "dimmer")
        when = s["dynamic_rules"][0]["when"]
        self.assertIn("gt", when)  # the kernel has no lt form
        self.assertNotIn("default_strength", s["dynamic_rules"][0])  # off is 0 on the card
        self.assertGreater(when["hysteresis"], 0.0)


class UpdateTests(Fixture):
    def test_project_out_keeps_norm(self):
        d, _ = stt.direction_of(self.target, self.base)
        r = self.target[0]
        out = stt.steer_row(r, d, 1.0)
        self.assertLess(abs(stt.dot(out, d)), 1e-9 * stt.norm(r) + 1e-9)
        self.assertAlmostEqual(stt.norm(out), stt.norm(r), places=9)

    def test_offline_cost_grows_with_strength(self):
        d, _ = stt.direction_of(self.target, self.base)
        row = stt.describe(d, self.target, self.base)
        row["direction"] = stt.floats_b64(d)
        dirs = {"hidden": H, "layers": {"3": row}}
        work = made_rows(random.Random(3), 20, self.base_mean, 0.2, self.true_dir)
        rep = stt.offline_report(dirs, 3, self.target, self.base, work, [0.25, 0.5, 1.0], "project_out")
        left = [rep["strengths"][k]["target_projection_left"] for k in ("0.25", "0.5", "1.0")]
        cost = [rep["strengths"][k]["work_row_change_mean"] for k in ("0.25", "0.5", "1.0")]
        self.assertGreater(left[0], left[1])
        self.assertGreater(left[1], left[2])
        self.assertLess(abs(left[2]), 0.05)
        self.assertLess(cost[0], cost[1])
        self.assertLess(cost[1], cost[2])
        self.assertGreater(rep["test_accuracy"], 0.95)


def run(strength, hits, work, kl, prompts="p1"):
    return {"strength": strength, "prompts": prompts, "target": {"n": 20, "hits": hits}, "work": work, "kl": kl}


ALL = {"j1": True, "j2": True, "j3": True, "j4": False}


class PickTests(unittest.TestCase):
    def test_quality_first(self):
        runs = [run(0, 18, ALL, None), run(0.5, 6, ALL, 0.02), run(1.0, 1, ALL, 0.05),
                run(1.5, 0, dict(ALL, j2=False), 0.06)]
        res = stt.pick_strength(runs, 0.10, 0, 0.10)
        self.assertEqual(res["pick"], 1.0)  # 1.5 scores best but loses job j2
        out = {t["strength"]: t["out"] for t in res["table"]}
        self.assertIn("j2", out[1.5])

    def test_lowest_strength_reaching_goal(self):
        runs = [run(0, 18, ALL, None), run(0.5, 2, ALL, 0.02), run(1.0, 1, ALL, 0.04)]
        self.assertEqual(stt.pick_strength(runs, 0.10, 0, 0.10)["pick"], 0.5)

    def test_divergence_limit_and_missing_divergence(self):
        runs = [run(0, 18, ALL, None), run(0.5, 9, ALL, 0.02), run(1.0, 1, ALL, 0.3), run(1.5, 0, ALL, None)]
        res = stt.pick_strength(runs, 0.10, 0, 0.10)
        self.assertEqual(res["pick"], 0.5)
        self.assertIn("no strength reaches", res["why"])

    def test_nothing_keeps_quality(self):
        runs = [run(0, 18, ALL, None), run(1.0, 0, dict(ALL, j1=False), 0.01)]
        res = stt.pick_strength(runs, 0.10, 0, 0.10)
        self.assertIsNone(res["pick"])
        self.assertIn("quality", res["why"])

    def test_same_prompts_and_baseline_required(self):
        self.assertIn("different prompt sets",
                      stt.pick_strength([run(0, 18, ALL, None), run(1.0, 1, ALL, 0.01, prompts="p2")], 0.1, 0, 0.1)["why"])
        self.assertIn("different work jobs",
                      stt.pick_strength([run(0, 18, ALL, None), run(1.0, 1, {"j1": True}, 0.01)], 0.1, 0, 0.1)["why"])
        self.assertIn("steering off", stt.pick_strength([run(1.0, 1, ALL, 0.01)], 0.1, 0, 0.1)["why"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
