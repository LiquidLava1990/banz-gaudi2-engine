# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/banz_core_floor_board.py."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_core_floor_board as fb  # noqa: E402


SYNTHETIC_MOE_SPEC = {
    "model_id": "synth-moe",
    "hf_reference": {
        "quantization": "fp8_e4m3_block32_dynamic_act_experts_fp4_e2m1_ue8m0",
    },
    "architecture": {
        "hidden_size": 4096,
        "num_hidden_layers": 2,
        "vocab_size": 32000,
    },
    "dimensions": {
        "attention": {
            "kind": "MLA_DSA",
            "num_attention_heads": 32,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 448,
            "qk_rope_head_dim": 64,
            "v_head_dim": 512,
            "sparse_indexer": {
                "enabled": True,
                "num_heads": 16,
                "head_dim": 128,
                "topk_tokens": 512,
            },
        },
        "ffn": {
            "dense_intermediate_size": 2048,
            "moe": {
                "enabled": True,
                "n_routed_experts": 64,
                "n_shared_experts": 1,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": 2048,
                "shared_intermediate_size": 2048,
                "expert_weight_dtype": "FP4_E2M1",
            },
        },
        "residual": {
            "kind": "mHC",
            "hc_mult": 4,
        },
    },
    "layer_schedule": {
        "sliding_attention_layers": [],
        "sparse_attention_layers": [0, 1],
    },
}

REC44_FIXTURE = """\
rec44 table, rec44b: 100 full batch steps loaded; best matrix rate seen 129 TMAC/s (D)
| job (path / floor / gap, ms a step) | 6 rows | 12 rows | 24 rows | 48 rows | 72 rows | 96 rows | gap, all |
|---|---|---|---|---|---|---|---|
| wait expert list+pack > expert list+pack (new chain) |  | 2.00 / 0.00 / 2.00 | 3.00 / 0.00 / 3.00 | 5.00 / 0.00 / 5.00 | 4.00 / 0.00 / 4.00 | 8.00 / 0.00 / 8.00 | 22.00 |
| expert unpack | 6.00 / 6.00 / 0.00 | 7.00 / 7.00 / 0.00 | 11.00 / 11.00 / 0.00 | 18.00 / 18.00 / 0.00 | 21.00 / 21.00 / 0.00 | 25.00 / 25.00 / 0.00 | 0.00 |
| expert matrix | 1.30 / 1.00 / 0.30 | 1.80 / 0.50 / 1.30 | 2.80 / 0.90 / 1.90 | 3.60 / 1.50 / 2.10 | 4.50 / 2.00 / 2.50 | 5.00 / 2.50 / 2.50 | 10.60 |
| mHC+norms | 2.70 / 1.60 / 1.10 | 4.00 / 3.30 / 0.70 | 4.40 / 3.70 / 0.70 | 5.40 / 4.60 / 0.80 | 5.30 / 4.60 / 0.70 | 5.40 / 4.80 / 0.60 | 4.60 |
| host: order beyond the card span | 0.50 / 0.00 / 0.50 | 2.20 / 0.00 / 2.20 | 3.40 / 0.00 / 3.40 | 3.90 / 0.00 / 3.90 | 2.50 / 0.00 / 2.50 | 2.80 / 0.00 / 2.80 | 15.30 |
| sum on the path | 10.50 | 17.00 | 24.60 | 35.90 | 37.30 | 46.20 | |
| [PROF_SL] tot, median (M) | 10.20 | 16.50 | 23.00 | 32.00 | 35.00 | 43.00 | |
"""

REC45_FIXTURE = """\
# Prompt table
**Whole prompt in seconds, sorted by gap**
| job or wait | path / floor / gap |
|---|---|
| WAIT first tiles, for the host: key list | 0.288 / 0.000 / 0.288 |
| attention tiles (gather, score, softmax, sum) | 1.124 / 0.913 / 0.211 |
| experts: load (unpack) | 0.610 / 0.610 / 0.000 |
| norms, mixes, casts | 0.574 / 0.574 / 0.000 |
| **all** | 2.596 / 2.097 / 0.499 |
"""

FOUNDRY_TIME_FIXTURE = """\
job | 2 times | 10.000 ms | 50.0 percent | matrix/ffn_gu32
job | 2 times | 1.000 ms | 5.0 percent | banz_block_scale_bf16/attn_o_proj_scale
job | 2 times | 1.200 ms | 6.0 percent | banz_norm_add_norm_bf16/pre_ffn_norm
job | 2 times | 0.400 ms | 2.0 percent | banz_row_quant_plain_bf16/ffn_in8
wait | 2 times | 0.008 ms | 0.0 percent | nobody: no memory asks for it
beside | 1 times | -0.100 ms | -0.5 percent | the other engine at the same time
unknown | -0.500 ms | -2.5 percent | the step less all lines above
step | 20.000 ms
group 0 | at 0.0 us | wait 0.0 | jobs 10.0 | matrix/ffn_gu32 | waits for starts the step
group 1 | at 10.0 us | wait 4.0 | jobs 500.0 | banz_block_scale_bf16/attn_o_proj_scale | waits for memory of matrix/ffn_gu32
group 2 | at 514.0 us | wait 4.0 | jobs 600.0 | banz_norm_add_norm_bf16/pre_ffn_norm | waits for memory of banz_block_scale_bf16/attn_o_proj_scale
group 3 | at 1118.0 us | wait 4.0 | jobs 200.0 | banz_row_quant_plain_bf16/ffn_in8 | waits for memory of banz_norm_add_norm_bf16/pre_ffn_norm
group 4 | at 1322.0 us | wait 4.0 | jobs 5000.0 | matrix/ffn_gu32 | waits for nobody: no memory asks for it
group 5 | at 6326.0 us | wait 4.0 | jobs 500.0 | banz_block_scale_bf16/attn_o_proj_scale | waits for memory of matrix/ffn_gu32
group 6 | at 6830.0 us | wait 4.0 | jobs 600.0 | banz_norm_add_norm_bf16/pre_ffn_norm | waits for memory of banz_block_scale_bf16/attn_o_proj_scale
group 7 | at 7434.0 us | wait 4.0 | jobs 200.0 | banz_row_quant_plain_bf16/ffn_in8 | waits for nobody: no memory asks for it
"""


SYNTHETIC_DENSE_SPEC = {
    "model_id": "synth-dense",
    "hf_reference": {
        "quantization": "fp8_dense_per_nblk128",
    },
    "architecture": {
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "vocab_size": 64000,
    },
    "dimensions": {
        "attention": {
            "kind": "Causal",
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "attention_output_gate": True,
            "sparse_indexer": {"enabled": False},
        },
        "ffn": {
            "dense_intermediate_size": 12288,
            "moe": {"enabled": False},
        },
        "residual": {"kind": "Std", "hc_mult": 1},
    },
    "layer_schedule": {
        "attention_layers": [0, 1, 2, 3],
        "sliding_attention_layers": [0, 1, 2],
        "sparse_attention_layers": [],
    },
}

SYNTHETIC_HYBRID_MOE_SPEC = {
    "model_id": "synth-hybrid-moe",
    "hf_reference": {
        "quantization": "fp8_e4m3_experts_block128_bf16_dense",
    },
    "architecture": {
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "vocab_size": 64000,
    },
    "dimensions": {
        "attention": {
            "kind": "SparseGQA",
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "sparse_indexer": {"enabled": True, "head_dim": 128, "topk_tokens": 2048, "kpool": 4},
        },
        "recurrent": {
            "enabled": True,
            "kind": "GDN",
            "num_heads": 32,
            "num_key_heads": 16,
            "head_dim": 128,
            "value_head_dim": 128,
            "state_dtype": "FP32",
        },
        "ffn": {
            "dense_intermediate_size": 2048,
            "moe": {
                "enabled": True,
                "n_routed_experts": 64,
                "n_shared_experts": 1,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": 512,
                "shared_intermediate_size": 512,
                "expert_weight_dtype": "F8_E4M3",
            },
        },
        "residual": {"kind": "mHC", "hc_mult": 4},
    },
    "layer_schedule": {
        "attention_layers": [3],
        "sparse_attention_layers": [3],
        "recurrent_layers": [0, 1, 2],
    },
}


class TestCoreFloorBoard(unittest.TestCase):
    def test_real_mechanics_vs_theoretical(self) -> None:
        mech = fb.RealGaudi2Mechanics()
        self.assertAlmostEqual(mech.mme_hbm_gbps, 1329.0, places=1)
        self.assertAlmostEqual(mech.mme_sustained_tmac_s, 146.0, places=1)
        self.assertAlmostEqual(mech.tpc_act_gbps, 1800.0, places=1)
        theo = fb.compute_spec_floors(SYNTHETIC_MOE_SPEC, rows=48, tp=4, context_len=14000)
        real = fb.compute_real_floors(SYNTHETIC_MOE_SPEC, rows=48, tp=4, context_len=14000, mech=mech)
        for key in ("moe_unpack_matrix", "dense_mme", "attention_kv", "tpc_norms_epilogues", "arc_dispatch_host", "roce_wire"):
            self.assertGreater(
                real[key]["real_floor_ms"],
                theo[key]["physical_floor_ms"],
                f"real floor should exceed ideal theoretical floor for {key}",
            )
        self.assertGreater(real["arc_dispatch_host"]["real_floor_ms"], 0.1)
        self.assertGreater(real["moe_unpack_matrix"]["stat_skew_ms"], 0.0)

    def test_exchange_cost_tp1_tp2_tp4_tp8(self) -> None:
        mech = fb.RealGaudi2Mechanics()
        self.assertEqual(fb.exchange_cost_us(491520, ways=1, in_chain=False, mech=mech), 0.0)
        tp4_host = fb.exchange_cost_us(491520, ways=4, in_chain=False, mech=mech)
        tp4_chain = fb.exchange_cost_us(491520, ways=4, in_chain=True, mech=mech)
        tp8_chain = fb.exchange_cost_us(491520, ways=8, in_chain=True, mech=mech)
        self.assertGreaterEqual(tp4_host, 38.0)
        self.assertLessEqual(tp4_host, 48.0)
        self.assertAlmostEqual(tp4_host - tp4_chain, 9.0, places=1)
        self.assertGreater(tp8_chain, tp4_chain)

    def test_recurrent_gdn_state_floor(self) -> None:
        mech = fb.RealGaudi2Mechanics()
        real = fb.compute_real_floors(SYNTHETIC_HYBRID_MOE_SPEC, rows=16, tp=1, context_len=4096, chats=4, mech=mech)
        self.assertGreater(real["attention_kv"]["recurrent_state_bytes"], 0.0)
        self.assertEqual(real["roce_wire"]["real_floor_ms"], 0.0)
        self.assertEqual(real["moe_unpack_matrix"]["stat_skew_ms"], 0.0)

    def test_six_cell_topology_matrix(self) -> None:
        matrix = fb.build_six_cell_matrix(
            dense_spec=SYNTHETIC_DENSE_SPEC,
            tp1_moe_spec=SYNTHETIC_HYBRID_MOE_SPEC,
            multi_moe_spec=SYNTHETIC_MOE_SPEC,
            rows=48,
            context_len=14000,
        )
        self.assertEqual(len(matrix["cells"]), 6)
        by_id = {c["id"]: c for c in matrix["cells"]}
        for cid in ("tp1_dense", "tp4_dense", "tp8_dense", "tp1_moe", "tp4_moe", "tp8_moe"):
            self.assertIn(cid, by_id)
        self.assertEqual(by_id["tp1_dense"]["collectives_ms"], 0.0)
        self.assertEqual(by_id["tp1_moe"]["stat_skew_ms"], 0.0)
        self.assertGreater(by_id["tp8_dense"]["collectives_ms"], by_id["tp4_dense"]["collectives_ms"])
        self.assertGreater(by_id["tp8_moe"]["collectives_ms"], by_id["tp4_moe"]["collectives_ms"])
        self.assertGreater(by_id["tp8_moe"]["stat_skew_ms"], 0.0)

    def test_hbm_and_mme_floor_math(self) -> None:
        hw = fb.Gaudi2Hardware()
        floors = fb.compute_spec_floors(
            SYNTHETIC_MOE_SPEC, rows=48, tp=4, context_len=14000, hw=hw
        )
        moe = floors["moe_unpack_matrix"]
        # 2 layers, n=64, k=4, rows=48 -> expected active distinct experts per layer
        p_miss = (1.0 - 4.0 / 64.0) ** 48
        e_active_total = 64.0 * (1.0 - p_miss)
        e_per_card = e_active_total / 4.0
        # Each expert has 3 * hidden * moe_inter params = 3 * 4096 * 2048
        # FP4 weights = 0.5 B/param + 1/32 scale B/param (ue8m0 per 32 elems)
        params_per_expert = 3 * 4096 * 2048
        bytes_per_expert = params_per_expert * (0.5 + 1.0 / 32.0)
        expected_weight_bytes = 2 * e_per_card * bytes_per_expert
        expected_hbm_ms = expected_weight_bytes / (hw.hbm_bw_tb_s * 1e12) * 1e3
        expected_flops = 2.0 * (2 * 48 * 4 / 4.0) * (3 * 4096 * 2048)
        expected_mme_ms = expected_flops / (hw.mme_fp8_tflops * 1e12) * 1e3
        expected_floor_ms = max(expected_hbm_ms, expected_mme_ms)

        self.assertAlmostEqual(moe["weight_bytes"], expected_weight_bytes, delta=expected_weight_bytes * 1e-4)
        self.assertAlmostEqual(moe["hbm_floor_ms"], expected_hbm_ms, delta=1e-4)
        self.assertAlmostEqual(moe["mme_floor_ms"], expected_mme_ms, delta=1e-4)
        self.assertAlmostEqual(moe["physical_floor_ms"], expected_floor_ms, delta=1e-4)

    def test_parse_rec44_decode_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "report.txt"
            path.write_text(REC44_FIXTURE, encoding="utf-8")
            parsed = fb.parse_rec44_report(path)
        self.assertEqual(parsed["row_counts"], [6, 12, 24, 48, 72, 96])
        self.assertAlmostEqual(parsed["path_totals"][48], 35.90, places=2)
        self.assertAlmostEqual(parsed["prof_medians"][48], 32.00, places=2)
        unpack = parsed["rows"]["expert unpack"][48]
        self.assertEqual(unpack, {"path": 18.0, "floor": 18.0, "gap": 0.0})
        col_sum = sum(parsed["rows"][name][48]["path"] for name in parsed["rows"])
        self.assertAlmostEqual(col_sum, parsed["path_totals"][48], places=2)

    def test_parse_rec45_prompt_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "TABLE_40K.md"
            path.write_text(REC45_FIXTURE, encoding="utf-8")
            parsed = fb.parse_rec45_prompt(path)
        self.assertAlmostEqual(parsed["total_ms"], 2596.0, places=1)
        self.assertAlmostEqual(parsed["rows"]["attention tiles (gather, score, softmax, sum)"]["path_ms"], 1124.0, places=1)
        self.assertAlmostEqual(parsed["rows"]["experts: load (unpack)"]["gap_ms"], 0.0, places=1)
        row_sum = sum(v["path_ms"] for v in parsed["rows"].values())
        self.assertAlmostEqual(row_sum, parsed["total_ms"], places=1)

    def test_parse_foundry_time_file_and_fusion_chains(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "time.48.txt"
            path.write_text(FOUNDRY_TIME_FIXTURE, encoding="utf-8")
            parsed = fb.parse_foundry_time(path)
        self.assertAlmostEqual(parsed["step_ms"], 20.0, places=3)
        self.assertAlmostEqual(parsed["unknown_ms"], -0.5, places=3)
        self.assertEqual(parsed["waits_for_nobody_count"], 2)
        self.assertAlmostEqual(parsed["waits_for_nobody_ms"], 0.008, places=4)
        self.assertTrue(len(parsed["fusion_chains"]) >= 1)
        top = parsed["fusion_chains"][0]
        self.assertEqual(top["occurrences"], 2)
        self.assertEqual(
            top["pattern"],
            [
                "banz_block_scale_bf16/attn_o_proj_scale",
                "banz_norm_add_norm_bf16/pre_ffn_norm",
                "banz_row_quant_plain_bf16/ffn_in8",
            ],
        )
        self.assertAlmostEqual(top["total_jobs_ms"], 2.600, places=3)
        self.assertFalse(top["all_ops_in_codegen"])

    def test_blind_spot_unmasking(self) -> None:
        row = fb.make_engine_row(
            engine="MoE Unpack & Matrix",
            measured_ms=18.0,
            reported_floor_ms=18.0,
            reported_gap_ms=0.0,
            physical_floor_ms=4.5,
            observed_floor_ms=None,
            desk="MoE + Skew Desk",
        )
        self.assertTrue(row["blind_spot"])
        self.assertAlmostEqual(row["true_gap_ms"], 13.5, places=2)
        self.assertAlmostEqual(row["efficiency_pct"], 25.0, places=1)

    def test_piece_rows_and_layer_pieces_floors(self) -> None:
        parsed = {
            "name": "time.p4096.txt",
            "step_ms": 90.0,
            "unknown_ms": 0.0,
            "jobs": [{"name": "matrix/ffn_gu32", "ms": 40.0, "times": 2, "pct": 44.4}],
            "waits_for_nobody_count": 0,
            "waits_for_nobody_ms": 0.0,
            "fusion_chains": [],
        }
        board = fb.build_foundry_board(SYNTHETIC_MOE_SPEC, parsed, tp=1, context_len=4096, piece_rows=256)
        self.assertEqual(board["rows"], 256)
        self.assertEqual(board["context_len"], 4096)
        rec45 = {"total_ms": 1000.0, "rows": {"SUM behind attention": {"path_ms": 200.0, "floor_ms": 150.0, "gap_ms": 50.0}}}
        pboard = fb.build_rec45_board(SYNTHETIC_MOE_SPEC, rec45, tp=4, context_len=40000, layer_pieces=444)
        self.assertEqual(pboard["layer_pieces"], 444)
        wire = next(e for e in pboard["engines"] if e["engine"] == "Multi-Card Skew & Collectives")
        self.assertLess(wire["physical_floor_ms"], 500.0)

    def test_efficiency_never_exceeds_100_pct(self) -> None:
        row = fb.make_engine_row(
            engine="Attention, KV & Key Search",
            measured_ms=1.00,
            reported_floor_ms=0.90,
            reported_gap_ms=0.10,
            physical_floor_ms=1.25,
            observed_floor_ms=0.80,
            desk="Attention + Search Desk",
        )
        self.assertEqual(row["efficiency_pct"], 100.0)
        self.assertEqual(row["true_gap_ms"], 0.0)
        self.assertFalse(row["blind_spot"])

    def test_wave6_7_calibration_present(self) -> None:
        for desk_id in (
            "desk2_attn",
            "desk4_tpc_fusion",
            "desk5_collectives",
            "desk6_mme_sram",
            "desk8_serve_bucket",
        ):
            self.assertIn(desk_id, fb.WAVE6_7_CALIBRATION)
        md = fb.render_markdown({"model_id": "synth", "tp": 1, "context_len": 4096, "boards": []})
        self.assertIn("Wave 6-7 Silicon Calibration Notes", md)
        self.assertIn("887.23", md)
        self.assertIn("65536", md)
        self.assertIn("25.891", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

    def test_no_model_names_in_tool(self) -> None:
        tool_path = TOOLS_DIR / "banz_core_floor_board.py"
        text = tool_path.read_text(encoding="utf-8").lower()
        for forbidden in ("deepseek", "dsv41", "muse", "glimmer", "qwen", "glm"):
            self.assertNotIn(forbidden, text, f"hardcoded model name {forbidden!r} found")


if __name__ == "__main__":
    unittest.main()
