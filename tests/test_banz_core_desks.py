# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the 8-Desk Core Engine, Surrogate Simulator, and TPC codegen."""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DESK_DIR = TOOLS_DIR / "desk"
for _d in (TOOLS_DIR, DESK_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import banz_codegen_tpc as cg  # noqa: E402
import banz_core_desks as desks  # noqa: E402
import sim_surrogate as sim  # noqa: E402

EXPECTED_DESKS = (
    "desk1_arc",
    "desk2_attn",
    "desk3_moe",
    "desk4_tpc_fusion",
    "desk5_collectives",
    "desk6_mme_sram",
    "desk7_pack_kv",
    "desk8_serve_bucket",
)
FORBIDDEN_NAMES = ("deepseek", "dsv41", "muse", "glimmer", "qwen", "glm")


class TestCoreDesks(unittest.TestCase):
    def test_all_eight_desks_registered_and_valid(self) -> None:
        reg_path = DESK_DIR / "desk_registry.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        ids = [d["id"] for d in reg["desks"]]
        self.assertEqual(tuple(ids), EXPECTED_DESKS)
        for d in reg["desks"]:
            mpath = REPO_ROOT / d["method"]
            self.assertTrue(mpath.exists(), f"missing method file {mpath}")
            mconf = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertTrue(mconf.get("choices"), f"empty choices in {mpath}")
            raw_low = mpath.read_text(encoding="utf-8").lower()
            for bad in FORBIDDEN_NAMES:
                self.assertNotIn(bad, raw_low, f"model name {bad!r} in {mpath.name}")

    def test_surrogate_physics_plus_online_residual_learning(self) -> None:
        reg = json.loads((DESK_DIR / "desk_registry.json").read_text(encoding="utf-8"))
        rng = random.Random(7)
        for d in reg["desks"]:
            mconf = json.loads((REPO_ROOT / d["method"]).read_text(encoding="utf-8"))
            sample = {k: vals[0] for k, vals in mconf["choices"].items()}
            phys = sim.predict_physics_us(d["id"], sample, baseline_ms=10.0, floor_ms=2.0)
            self.assertTrue(math.isfinite(phys) and phys > 0.0)

        tpc_conf = json.loads((REPO_ROOT / "tools/desk/methods/tpc_fusion_codegen.json").read_text(encoding="utf-8"))
        all_forms = sim.enumerate_forms(tpc_conf["choices"], limit=64, seed=11)
        self.assertGreaterEqual(len(all_forms), 40)

        def true_us(form: dict) -> float:
            base = sim.predict_physics_us("desk4_tpc_fusion", form, baseline_ms=6.0, floor_ms=0.5)
            bias = -850.0 if form.get("opt_level") == "O3" else 420.0
            bias += -500.0 if int(form.get("fuse_depth", 1)) >= 3 else 0.0
            return max(200.0, base + bias)

        train = all_forms[:30]
        test = all_forms[30:45]
        model = sim.SurrogateModel(ridge_lambda=0.5)
        for f in train:
            p = sim.predict_physics_us("desk4_tpc_fusion", f, baseline_ms=6.0, floor_ms=0.5)
            model.add_observation(f, measured_us=true_us(f) + rng.uniform(-15.0, 15.0), physics_us=p)
        model.fit()
        phys_err = sum(abs(sim.predict_physics_us("desk4_tpc_fusion", f, 6.0, 0.5) - true_us(f)) for f in test) / len(test)
        sur_err = 0.0
        for f in test:
            p = sim.predict_physics_us("desk4_tpc_fusion", f, 6.0, 0.5)
            mu, sigma, lcb = model.predict(f, p)
            self.assertGreater(sigma, 0.0)
            self.assertLessEqual(lcb, mu)
            sur_err += abs(mu - true_us(f))
        sur_err /= len(test)
        self.assertLess(sur_err, phys_err * 0.6, f"sur_err={sur_err:.1f} vs phys_err={phys_err:.1f}")

        ranked = sim.search_candidates("desk4_tpc_fusion", tpc_conf, model, baseline_ms=6.0, floor_ms=0.5, budget=64, top_k=3)
        self.assertEqual(len(ranked), 3)
        best_true = min(true_us(f) for f in all_forms)
        self.assertLessEqual(min(true_us(r["form"]) for r in ranked), best_true + 200.0)

    def test_surrogate_never_predicts_below_real_floor(self) -> None:
        reg = json.loads((DESK_DIR / "desk_registry.json").read_text(encoding="utf-8"))
        for desk_id, base_ms, floor_ms in (("desk5_collectives", 7.93, 5.274), ("desk7_pack_kv", 8.0, 5.5)):
            desk = next(d for d in reg["desks"] if d["id"] == desk_id)
            mconf = json.loads((REPO_ROOT / desk["method"]).read_text(encoding="utf-8"))
            forms = sim.enumerate_forms(mconf["choices"], limit=20, seed=3)
            model = sim.SurrogateModel(ridge_lambda=0.5, beta=1.5)
            for f in forms[:12]:
                p = sim.predict_physics_us(desk_id, f, baseline_ms=base_ms, floor_ms=floor_ms)
                model.add_observation(f, measured_us=floor_ms * 400.0, physics_us=p)
            model.fit()
            ranked = sim.search_candidates(desk_id, mconf, model, baseline_ms=base_ms, floor_ms=floor_ms, budget=40, top_k=10)
            self.assertTrue(ranked)
            for row in ranked:
                self.assertGreaterEqual(row["physics_ms"], floor_ms)
                self.assertGreaterEqual(row["pred_ms"], floor_ms)
                self.assertGreaterEqual(row["lcb_ms"], floor_ms)

    def test_four_gate_orchestrator_filters_and_done_rule(self) -> None:
        self.assertFalse(desks.gate0_pass(baseline_ms=10.0, pred_gain_ms=0.15, step_ms=50.0))
        self.assertTrue(desks.gate0_pass(baseline_ms=10.0, pred_gain_ms=0.40, step_ms=50.0))
        self.assertTrue(desks.gate0_pass(baseline_ms=25.0, pred_gain_ms=0.55, step_ms=50.0))

        noisy = [
            {"control": 10.0, "ms": 5.0, "state": "timed", "form": {"a": 1}},
            {"control": 10.2, "ms": 4.5, "state": "timed", "form": {"a": 2}},
            {"control": 10.0, "ms": 5.0, "state": "timed", "form": {"a": 1}},
        ]
        self.assertFalse(desks.gate2_steady_ok(noisy, max_drift_pct=0.5)[0])
        steady = [
            {"control": 10.00, "ms": 5.0, "state": "timed", "form": {"a": 1}},
            {"control": 10.03, "ms": 4.6, "state": "timed", "form": {"a": 2}},
            {"control": 10.02, "ms": 5.0, "state": "timed", "form": {"a": 1}},
        ]
        self.assertTrue(desks.gate2_steady_ok(steady, max_drift_pct=0.5)[0])

        self.assertTrue(desks.gate3_is_done(measured_ms=1.10, real_floor_ms=1.00, window_gains_pct=[5.0])[0])
        self.assertTrue(desks.gate3_is_done(measured_ms=2.00, real_floor_ms=1.00, window_gains_pct=[0.4, 0.8])[0])
        self.assertFalse(desks.gate3_is_done(measured_ms=2.00, real_floor_ms=1.00, window_gains_pct=[3.2, 0.5])[0])

    def test_codegen_three_new_ops_and_presets(self) -> None:
        for op in ("block_scale_mul", "row_quant_fp8", "dual_output_norm"):
            self.assertIn(op, cg.SUPPORTED_OPS)
        for preset in ("core_fused_sigmoid_mul_row_quant_f8", "core_fused_scale_norm_row_quant_f8"):
            self.assertIn(preset, cg.BUILTIN_PRESETS)
            src = cg.generate_tpc_c(cg.BUILTIN_PRESETS[preset])
            self.assertEqual(cg.lint_tpc_source(src), [])
            self.assertIn("void main(", src)

    def test_no_model_names_in_new_tools(self) -> None:
        for path in (
            TOOLS_DIR / "banz_core_desks.py",
            DESK_DIR / "sim_surrogate.py",
            DESK_DIR / "desk_registry.json",
        ):
            low = path.read_text(encoding="utf-8").lower()
            for bad in FORBIDDEN_NAMES:
                self.assertNotIn(bad, low, f"hardcoded model name {bad!r} in {path}")


if __name__ == "__main__":
    unittest.main()
