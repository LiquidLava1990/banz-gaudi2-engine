# SPDX-License-Identifier: Apache-2.0
"""Model-free Core Silicon Floor Board analyzer for Gaudi 2.

Computes physical hardware floor times (HBM2E bandwidth, MME compute,
RoCEv2 wire, fused vector pass) from any model spec JSON, parses step
and prompt recordings, unmasks blind spots where reported floor equals
measured time, and detects adjacent fusible vector-op chains against
banz_codegen_tpc.py SUPPORTED_OPS. Stdlib only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import pathlib
import re
from typing import Any

SUPPORTED_CODEGEN_OPS = frozenset({
    "residual_add",
    "hc_post_inject",
    "rms_norm",
    "scale",
    "silu",
    "sigmoid",
    "mul",
    "add",
    "bias_add",
    "cast_bf16_f32",
})

_NON_VECTOR_PREFIXES = (
    "matrix/",
    "banz_grouped_mme_",
    "banz_piece_attn_",
    "banz_mme_dsa_softmax_",
    "banz_mme_prefill_",
    "embedding_lookup_",
    "banz_dsv4_argmax_",
    "argmax_",
)

_KERNEL_OP_MAP: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("norm_add_norm", ("residual_add", "rms_norm"), ("dual_output_norm",)),
    ("residual_add_rms_norm", ("residual_add", "rms_norm"), ()),
    ("rms_norm", ("rms_norm",), ()),
    ("sigmoid_mul", ("sigmoid", "mul"), ()),
    ("block_scale", ("scale",), ("block_scale_mul",)),
    ("row_quant", (), ("row_quant_fp8",)),
    ("swiglu_f8quant", ("silu", "mul"), ("swiglu_clamp", "row_quant_fp8")),
    ("rope_tail", (), ("rope_rotate",)),
    ("ring_kv_write", (), ("kv_cache_write_fp4",)),
    ("hc_post", ("hc_post_inject",), ()),
    ("hc_pre", (), ("hc_pre_mix",)),
    ("sinkhorn", (), ("sinkhorn_iters",)),
)

_JOB_LINE_RE = re.compile(
    r"^job\s*\|\s*(\d+)\s+times\s*\|\s*([-\d.]+)\s+ms\s*\|\s*([-\d.]+)\s+percent\s*\|\s*(.+)$"
)
_WAIT_LINE_RE = re.compile(
    r"^wait\s*\|\s*(\d+)\s+times\s*\|\s*([-\d.]+)\s+ms\s*\|\s*([-\d.]+)\s+percent\s*\|\s*(.+)$"
)
_BESIDE_RE = re.compile(r"^beside\s*\|\s*(\d+)\s+times\s*\|\s*([-\d.]+)\s+ms")
_UNKNOWN_RE = re.compile(r"^unknown\s*\|\s*([-\d.]+)\s+ms")
_STEP_RE = re.compile(r"^step\s*\|\s*([-\d.]+)\s+ms")
_GROUP_RE = re.compile(
    r"^group\s+(\d+)\s*\|\s*at\s+([-\d.]+)\s+us\s*\|\s*wait\s+([-\d.]+)\s*\|\s*jobs\s+([-\d.]+)\s*\|\s*(.+?)\s*\|\s*waits for\s+(.+)$"
)
_BC_HDR_RE = re.compile(
    r"^==\s*(.+?):\s*(\d+)\s+orders,\s*host's order\s+([-\d.]+),\s*card span\s+([-\d.]+),\s*between chains\s+([-\d.]+)\s+ms"
)


@dataclass(frozen=True)
class Gaudi2Hardware:
    """Ideal datasheet physical ceilings for one Gaudi 2 accelerator card."""

    hbm_bw_tb_s: float = 2.45
    hbm_eff_tb_s: float = 2.10
    mme_fp8_tflops: float = 865.0
    mme_bf16_tflops: float = 432.0
    observed_mme_tmac_s: float = 146.0
    tpc_count: int = 24
    sram_mb: float = 48.0
    roce_wire_gb_s: float = 150.0


@dataclass(frozen=True)
class RealGaudi2Mechanics:
    """Measured Gaudi 2 silicon mechanics (thermal, launch, exchange, skew)."""

    mme_hbm_gbps: float = 1329.0
    hbm_stream_gbps: float = 2100.0
    mme_sram_gbps: float = 2625.0
    tpc_act_gbps: float = 1800.0
    tpc_weight_gbps_24: float = 1000.0
    edma_gbps: float = 1048.6
    mme_sustained_tmac_s: float = 146.0
    mme_fix_hbm_us: float = 1.5
    mme_fix_sram_us: float = 0.9
    op9_fix_us: float = 3.0
    tpc_dispatch_us: float = 2.2
    tpc_compute_base_us: float = 1.04
    barrier_us: float = 1.08
    local_fence_us: float = 0.25
    handoff_us: float = 1.3
    host_step_us: float = 120.0
    chain_change_us: float = 3.0
    link_gb_per_s: float = 11.18
    doorbell_us: float = 0.30
    flight_us: float = 6.5
    reduce_fixed_us: float = 5.2
    reduce_gb_per_s: float = 1000.0
    consumer_wake_us: float = 1.6
    links_total: int = 21
    single_link_below_bytes: int = 65536
    scatter_gather_min_bytes: int = 262144
    tpc_nominal: int = 24
    tpc_binned_multi: int = 23
    tpc_sram_reduce_gbps: float = 511.1
    attn_weigh_v3_gbps: float = 590.9
    efuse_skew_weigh_pct: float = 0.38
    efuse_skew_sm_rq_pct: float = 4.0


WAVE6_7_CALIBRATION: dict[str, dict[str, object]] = {
    "desk2_attn": {
        "card": "Card 4",
        "kernel": "weigh v3 (1 launch, 1,024 x 102,400)",
        "measured_us": 887.23,
        "base_us": 6217.8,
        "speedup_x": 7.01,
        "bw_gbps": 590.9,
    },
    "desk4_tpc_fusion": {
        "cards": "Cards 5 & 6",
        "sigmoid_mul_rq_speedup_x": "4.26x-10.74x",
        "scale_norm_rq_fp8_exact_pct": "96.69%-96.93%",
        "compiler_flag_win": "-O2 30/30 over -O3",
        "card6_efuse_skew": "+0.38% (weigh v2) / +4.0% (12-row SM_RQ)",
    },
    "desk5_collectives": {
        "cards": "4-card Mods 4-7 & Card 4 SRAM",
        "three_link_threshold_bytes": 65536,
        "tp4_960kib_sg_us": "104.0 -> 65.5 (-30.1 us net vs 1-hop flip)",
        "sram_bf16_reduce": "44/44 0-bit exact (1.12x-1.21x, up to 511.1 GB/s)",
    },
    "desk6_mme_sram": {
        "card": "Card 4",
        "dual_output": "Cout0 SRAM + Cout1 HBM bit-exact (15.20 vs 14.14 us, +1.07 us for 2 MiB)",
        "hbm_coloring": "0.84%-1.39% spread (1-2 MiB best)",
    },
    "desk8_serve_bucket": {
        "card": "Card 7",
        "foundry_12r_ms": "26.741 -> 25.891 (-3.18%)",
        "mixed_buckets_192_208_224_240_ms": 98.14,
    },
}


_SKEW_Z_MAX = {1: 0.0, 2: 0.56, 4: 1.03, 8: 1.42}


def exchange_cost_us(
    wire_bytes: float,
    ways: int,
    in_chain: bool = True,
    mech: RealGaudi2Mechanics | None = None,
) -> float:
    """Calibrated single-exchange latency in us matching exchange_cost.cpp."""
    mech = mech or RealGaudi2Mechanics()
    if ways <= 1 or wire_bytes <= 0.0:
        return 0.0
    sg = ways >= 3 and wire_bytes >= float(mech.scatter_gather_min_bytes)
    hops = 2.0 if sg else 1.0
    part = wire_bytes / float(ways) if sg else wire_bytes
    read_bytes = wire_bytes if sg else wire_bytes * float(ways)
    max_links = max(1, min(3, mech.links_total // max(1, ways - 1)))
    links = 1 if part < float(mech.single_link_below_bytes) else max_links
    wire_us = hops * part / (float(links) * mech.link_gb_per_s * 1e3)
    db_us = hops * float(ways - 1) * float(links) * mech.doorbell_us
    ch_us = 0.0 if in_chain else (hops + 1.0) * mech.chain_change_us
    flight_us = hops * mech.flight_us
    red_us = mech.reduce_fixed_us + read_bytes / (mech.reduce_gb_per_s * 1e3)
    return wire_us + db_us + ch_us + flight_us + red_us + mech.consumer_wake_us


def _layer_counts(spec: dict[str, Any], layers_active: int | None) -> tuple[int, int, int, int]:
    total = int((spec.get("architecture") or {}).get("num_hidden_layers", 0))
    layers = int(layers_active if layers_active is not None else total)
    sched = spec.get("layer_schedule") or {}
    rec_cfg = (spec.get("dimensions") or {}).get("recurrent") or {}
    rec_list = sched.get("recurrent_layers") or []
    attn_list = sched.get("attention_layers") or []
    if rec_cfg.get("enabled") and rec_list:
        scale = float(layers) / float(max(1, total))
        n_rec = int(round(len(rec_list) * scale))
        n_attn = max(0, layers - n_rec)
    else:
        n_rec = 0
        n_attn = layers if not attn_list else min(layers, len(attn_list))
    n_slide = min(n_attn, len(sched.get("sliding_attention_layers") or []))
    n_sparse = min(n_attn - n_slide, len(sched.get("sparse_attention_layers") or []))
    return layers, n_rec, n_attn, n_sparse


def _real_moe_floor(
    spec: dict[str, Any], rows: int, tp: int, layers: int, mech: RealGaudi2Mechanics
) -> dict[str, float]:
    hidden = float((spec.get("architecture") or {}).get("hidden_size", 0))
    moe = ((spec.get("dimensions") or {}).get("ffn") or {}).get("moe") or {}
    if not moe.get("enabled"):
        return {
            "compute_floor_ms": 0.0,
            "stat_skew_ms": 0.0,
            "dispatch_floor_ms": 0.0,
            "real_floor_ms": 0.0,
            "active_experts_per_layer": 0.0,
        }
    n_exp = int(moe.get("n_routed_experts", 0))
    k_tok = int(moe.get("num_experts_per_tok", 0))
    inter = float(moe.get("moe_intermediate_size", 0))
    bpp = _bytes_per_param(str(moe.get("expert_weight_dtype", "")), "")
    e_act = _expected_active_experts(n_exp, k_tok, rows)
    e_per_card = max(1.0, e_act / float(max(1, tp)))
    params_per_expert = 3.0 * hidden * inter
    weight_bytes = layers * (e_act / float(tp)) * params_per_expert * bpp
    macs = layers * (rows * k_tok / float(tp)) * params_per_expert
    hbm_rate = mech.hbm_stream_gbps if bpp < 0.75 else mech.mme_hbm_gbps
    hbm_ms = (weight_bytes / (hbm_rate * 1e9)) * 1e3
    mme_ms = (macs / (mech.mme_sustained_tmac_s * 1e12)) * 1e3
    compute_ms = max(hbm_ms, mme_ms)
    waves = max(1.0, e_act / 8.0) if (rows >= 12 and bpp >= 0.75) else 1.0
    dispatch_ms = layers * (mech.tpc_dispatch_us + mech.op9_fix_us * waves + mech.handoff_us) / 1e3
    z = _SKEW_Z_MAX.get(tp, 1.03 if tp > 1 else 0.0)
    skew_ms = compute_ms * (z / (e_per_card ** 0.5)) if tp > 1 else 0.0
    return {
        "active_experts_per_layer": e_act,
        "compute_floor_ms": compute_ms,
        "dispatch_floor_ms": dispatch_ms,
        "stat_skew_ms": skew_ms,
        "real_floor_ms": compute_ms + dispatch_ms + skew_ms,
    }


def _real_dense_floor(
    spec: dict[str, Any], rows: int, tp: int, layers: int, mech: RealGaudi2Mechanics, logit_rows: int
) -> dict[str, float]:
    quant = str((spec.get("hf_reference") or {}).get("quantization", "")).lower()
    moe_on = bool((((spec.get("dimensions") or {}).get("ffn") or {}).get("moe") or {}).get("enabled"))
    bpp = 2.0 if (moe_on and "bf16_dense" in quant) else _bytes_per_param("", quant)
    attn_p, ffn_p, head_p = _dense_layer_params(spec, tp)
    body_params = layers * (attn_p + ffn_p)
    weight_bytes = (body_params + head_p) * bpp
    macs = body_params * rows + head_p * logit_rows
    hbm_ms = (weight_bytes / (mech.mme_hbm_gbps * 1e9)) * 1e3
    mme_ms = (macs / (mech.mme_sustained_tmac_s * 1e12)) * 1e3
    ops_per_layer = 5.0 if moe_on else 6.0
    fix_ms = (layers * ops_per_layer + 1.0) * mech.mme_fix_hbm_us / 1e3
    return {
        "hbm_floor_ms": hbm_ms,
        "mme_floor_ms": mme_ms,
        "fix_floor_ms": fix_ms,
        "real_floor_ms": max(hbm_ms, mme_ms) + fix_ms,
    }


def _real_attn_rec_floor(
    spec: dict[str, Any], rows: int, tp: int, context_len: int, layers_active: int | None, chats: int, mech: RealGaudi2Mechanics
) -> dict[str, float]:
    _, n_rec, n_attn, n_sparse = _layer_counts(spec, layers_active)
    attn = (spec.get("dimensions") or {}).get("attention") or {}
    rec = (spec.get("dimensions") or {}).get("recurrent") or {}
    sched = spec.get("layer_schedule") or {}
    n_slide = min(n_attn, len(sched.get("sliding_attention_layers") or []))
    idx_cfg = attn.get("sparse_indexer") or {}
    bpe = _kv_bytes_per_elem(spec)
    if attn.get("latent_kv"):
        kv_tok_b = (float(attn.get("kv_lora_rank", 0)) + float(attn.get("qk_rope_head_dim", 0))) * bpe
        n_q_h = float(attn.get("num_attention_heads", 0)) / float(tp)
        hd = float(attn.get("kv_lora_rank", attn.get("head_dim", 0)))
    else:
        kv_tok_b = 2.0 * max(1.0, float(attn.get("num_key_value_heads", 0)) / float(tp)) * float(attn.get("head_dim", 0)) * bpe
        n_q_h = float(attn.get("num_attention_heads", 0)) / float(tp)
        hd = float(attn.get("head_dim", 0))
    win = int(attn.get("sliding_window_size", context_len) or context_len)
    topk = int(idx_cfg.get("topk_tokens", context_len) or context_len)
    kpool = max(1, int(idx_cfg.get("kpool", 1) or 1))
    idx_dim = float(idx_cfg.get("head_dim", 0))
    kv_bytes = idx_bytes = macs = 0.0
    for i in range(n_attn):
        if i < n_slide:
            eff_ctx = min(context_len, win)
        elif i < n_slide + n_sparse and idx_cfg.get("enabled"):
            eff_ctx = min(context_len, topk)
            idx_bytes += chats * (context_len / float(kpool)) * idx_dim
        else:
            eff_ctx = context_len
        kv_bytes += chats * eff_ctx * kv_tok_b
        macs += 2.0 * rows * eff_ctx * n_q_h * hd
    rec_bytes = 0.0
    if n_rec > 0 and rec.get("enabled"):
        r_heads = float(rec.get("num_heads", 0)) / float(tp)
        r_hd = float(rec.get("head_dim", 0))
        r_vd = float(rec.get("value_head_dim", r_hd))
        r_bpe = 4.0 if "fp32" in str(rec.get("state_dtype", "")).lower() else 2.0
        rec_bytes = n_rec * chats * r_heads * r_hd * r_vd * r_bpe * 2.0
    total_bytes = kv_bytes + idx_bytes + rec_bytes
    tpc_derate = float(mech.tpc_nominal) / float(mech.tpc_binned_multi if tp > 1 else mech.tpc_nominal)
    bw_ms = (total_bytes / (mech.tpc_act_gbps * 1e9)) * 1e3 * tpc_derate
    mme_ms = (macs / (mech.mme_sustained_tmac_s * 1e12)) * 1e3
    min_ops = n_attn * 3.0 + n_sparse * 2.0 + n_rec * 2.0
    mech_ms = min_ops * (mech.tpc_dispatch_us + mech.barrier_us + mech.handoff_us * 0.5) * tpc_derate / 1e3
    return {
        "kv_bytes": kv_bytes,
        "indexer_bytes": idx_bytes,
        "recurrent_state_bytes": rec_bytes,
        "bw_floor_ms": bw_ms,
        "mme_floor_ms": mme_ms,
        "dispatch_floor_ms": mech_ms,
        "real_floor_ms": max(bw_ms, mme_ms) + mech_ms,
    }


def compute_real_floors(
    spec: dict[str, Any],
    rows: int,
    tp: int,
    context_len: int,
    mech: RealGaudi2Mechanics | None = None,
    layers_active: int | None = None,
    chats: int | None = None,
    logit_rows: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute realistic Gaudi 2 floors with thermal, launch, exchange, and skew."""
    mech = mech or RealGaudi2Mechanics()
    arch = spec.get("architecture") or {}
    layers = int(layers_active if layers_active is not None else arch.get("num_hidden_layers", 0))
    eff_chats = int(chats if chats is not None else max(1, rows // 6 if rows >= 6 else rows))
    eff_logit_rows = int(logit_rows if logit_rows is not None else rows)
    hidden = float(arch.get("hidden_size", 0))
    hc_mult = float(((spec.get("dimensions") or {}).get("residual") or {}).get("hc_mult", 1) or 1)
    tpc_derate = float(mech.tpc_nominal) / float(mech.tpc_binned_multi if tp > 1 else mech.tpc_nominal)
    vec_bytes = 2.0 * layers * rows * hidden * hc_mult * 4.0
    vec_bw_ms = (vec_bytes / (mech.tpc_act_gbps * 1e9)) * 1e3 * tpc_derate
    vec_mech_ms = 2.0 * layers * (mech.tpc_dispatch_us + mech.barrier_us + mech.tpc_compute_base_us) * tpc_derate / 1e3
    wire_bytes = rows * hidden * 2.0
    exch_ms = (2.0 * layers * exchange_cost_us(wire_bytes, tp, in_chain=True, mech=mech)) / 1e3
    arc_ms = (mech.host_step_us + 2.0 * layers * mech.local_fence_us) / 1e3
    return {
        "moe_unpack_matrix": _real_moe_floor(spec, rows, tp, layers, mech),
        "dense_mme": _real_dense_floor(spec, rows, tp, layers, mech, eff_logit_rows),
        "attention_kv": _real_attn_rec_floor(spec, rows, tp, context_len, layers_active, eff_chats, mech),
        "tpc_norms_epilogues": {"bw_floor_ms": vec_bw_ms, "dispatch_floor_ms": vec_mech_ms, "real_floor_ms": vec_bw_ms + vec_mech_ms},
        "roce_wire": {"wire_bytes": wire_bytes, "real_floor_ms": exch_ms},
        "arc_dispatch_host": {"real_floor_ms": arc_ms},
        "foundry_wait_order": {"real_floor_ms": 0.0},
    }


def _bytes_per_param(dtype_hint: str, quant_hint: str) -> float:
    low = f"{dtype_hint} {quant_hint}".lower()
    if "fp4" in low or "e2m1" in low:
        return 0.5 + (1.0 / 32.0)
    if "fp8" in low or "e4m3" in low:
        return 1.0
    return 2.0


def _kv_bytes_per_elem(spec: dict[str, Any]) -> float:
    defaults = spec.get("defaults") or spec.get("runtime_defaults") or {}
    kv_mode = str(defaults.get("kv_mode", "")).lower()
    if "int4" in kv_mode or "fp4" in kv_mode or "4bit" in kv_mode:
        return 0.5 + (1.0 / 32.0)
    if "fp8" in kv_mode or "8bit" in kv_mode:
        return 1.0
    return 2.0


def _hbm_ms(nbytes: float, bw_tb_s: float) -> float:
    return (nbytes / (bw_tb_s * 1e12)) * 1e3


def _mme_ms(flops: float, tflops: float) -> float:
    return (flops / (tflops * 1e12)) * 1e3


def _expected_active_experts(n_total: int, k_per_tok: int, rows: int) -> float:
    if n_total <= 0 or k_per_tok <= 0 or rows <= 0:
        return 0.0
    p_hit = min(1.0, float(k_per_tok) / float(n_total))
    return float(n_total) * (1.0 - (1.0 - p_hit) ** rows)


def _moe_floor(
    spec: dict[str, Any], rows: int, tp: int, layers: int, hw: Gaudi2Hardware
) -> dict[str, float]:
    arch = spec.get("architecture", {})
    hidden = int(arch.get("hidden_size", 0))
    moe = (spec.get("dimensions", {}).get("ffn", {}) or {}).get("moe", {}) or {}
    if not moe.get("enabled"):
        return {"weight_bytes": 0.0, "hbm_floor_ms": 0.0, "mme_floor_ms": 0.0, "physical_floor_ms": 0.0, "eff_hbm_ms": 0.0}
    n_exp = int(moe.get("n_routed_experts", 0))
    k_tok = int(moe.get("num_experts_per_tok", 0))
    inter = int(moe.get("moe_intermediate_size", 0))
    bpp = _bytes_per_param(str(moe.get("expert_weight_dtype", "")), "")
    e_active_per_layer = _expected_active_experts(n_exp, k_tok, rows)
    params_per_expert = 3.0 * hidden * inter
    weight_bytes = layers * (e_active_per_layer / tp) * params_per_expert * bpp
    flops = 2.0 * layers * (rows * k_tok / float(tp)) * params_per_expert
    hbm_ms = _hbm_ms(weight_bytes, hw.hbm_bw_tb_s)
    eff_ms = _hbm_ms(weight_bytes, hw.hbm_eff_tb_s)
    mme_ms = _mme_ms(flops, hw.mme_fp8_tflops)
    return {
        "active_experts_per_layer": e_active_per_layer,
        "weight_bytes": weight_bytes,
        "hbm_floor_ms": hbm_ms,
        "eff_hbm_ms": eff_ms,
        "mme_floor_ms": mme_ms,
        "physical_floor_ms": max(hbm_ms, mme_ms),
    }


def _dense_layer_params(spec: dict[str, Any], tp: int) -> tuple[float, float, float]:
    arch = spec.get("architecture", {})
    hidden = float(arch.get("hidden_size", 0))
    attn = spec.get("dimensions", {}).get("attention", {}) or {}
    ffn = spec.get("dimensions", {}).get("ffn", {}) or {}
    moe = ffn.get("moe", {}) or {}
    n_q = float(attn.get("num_attention_heads", 0))
    n_kv = float(attn.get("num_key_value_heads", 0))
    hd = float(attn.get("head_dim", 0))
    if attn.get("latent_kv"):
        q_lora = float(attn.get("q_lora_rank", 0))
        kv_lora = float(attn.get("kv_lora_rank", 0))
        qk_nope = float(attn.get("qk_nope_head_dim", 0))
        qk_rope = float(attn.get("qk_rope_head_dim", 0))
        v_hd = float(attn.get("v_head_dim", hd))
        o_lora = float(attn.get("o_lora_rank", 0))
        attn_p = (
            hidden * q_lora
            + q_lora * n_q * (qk_nope + qk_rope) / tp
            + hidden * (kv_lora + qk_rope)
            + kv_lora * n_q * (qk_nope + v_hd) / tp
            + (n_q * v_hd * o_lora / tp + o_lora * hidden if o_lora > 0 else n_q * v_hd * hidden / tp)
        )
    else:
        gate_mult = 2.0 if attn.get("attention_output_gate") else 1.0
        attn_p = (
            hidden * n_q * hd * gate_mult / tp
            + 2.0 * hidden * n_kv * hd / tp
            + n_q * hd * hidden / tp
        )
    if moe.get("enabled"):
        sh_n = float(moe.get("n_shared_experts", 0))
        sh_i = float(moe.get("shared_intermediate_size", ffn.get("dense_intermediate_size", 0)))
        ffn_p = 3.0 * sh_n * hidden * sh_i / tp
    else:
        ffn_p = 3.0 * hidden * float(ffn.get("dense_intermediate_size", 0)) / tp
    head_p = hidden * float(arch.get("vocab_size", 0)) / tp
    return attn_p, ffn_p, head_p


def _dense_floor(
    spec: dict[str, Any], rows: int, tp: int, layers: int, hw: Gaudi2Hardware, logit_rows: int
) -> dict[str, float]:
    quant = str((spec.get("hf_reference") or {}).get("quantization", ""))
    bpp = _bytes_per_param("", quant)
    attn_p, ffn_p, head_p = _dense_layer_params(spec, tp)
    body_params = layers * (attn_p + ffn_p)
    weight_bytes = (body_params + head_p) * bpp
    flops = 2.0 * (body_params * rows + head_p * logit_rows)
    hbm_ms = _hbm_ms(weight_bytes, hw.hbm_bw_tb_s)
    mme_ms = _mme_ms(flops, hw.mme_fp8_tflops if bpp <= 1.05 else hw.mme_bf16_tflops)
    return {
        "weight_bytes": weight_bytes,
        "hbm_floor_ms": hbm_ms,
        "eff_hbm_ms": _hbm_ms(weight_bytes, hw.hbm_eff_tb_s),
        "mme_floor_ms": mme_ms,
        "physical_floor_ms": max(hbm_ms, mme_ms),
    }


def _attention_kv_floor(
    spec: dict[str, Any], rows: int, tp: int, context_len: int, layers: int, hw: Gaudi2Hardware, chats: int
) -> dict[str, float]:
    attn = spec.get("dimensions", {}).get("attention", {}) or {}
    sched = spec.get("layer_schedule", {}) or {}
    sliding_ids = set(sched.get("sliding_attention_layers") or [])
    sparse_ids = set(sched.get("sparse_attention_layers") or [])
    idx_cfg = attn.get("sparse_indexer") or {}
    bpe = _kv_bytes_per_elem(spec)
    if attn.get("latent_kv"):
        kv_tok_bytes = (float(attn.get("kv_lora_rank", 0)) + float(attn.get("qk_rope_head_dim", 0))) * bpe
        n_q_heads = float(attn.get("num_attention_heads", 0)) / tp
        head_dim = float(attn.get("kv_lora_rank", attn.get("head_dim", 0)))
    else:
        kv_tok_bytes = 2.0 * max(1.0, float(attn.get("num_key_value_heads", 0)) / tp) * float(attn.get("head_dim", 0)) * bpe
        n_q_heads = float(attn.get("num_attention_heads", 0)) / tp
        head_dim = float(attn.get("head_dim", 0))
    win = int(attn.get("sliding_window_size", context_len) or context_len)
    topk = int(idx_cfg.get("topk_tokens", context_len) or context_len)
    kpool = max(1, int(idx_cfg.get("kpool", 1) or 1))
    idx_dim = float(idx_cfg.get("head_dim", 0))
    total_kv_bytes = 0.0
    total_idx_bytes = 0.0
    total_flops = 0.0
    for li in range(layers):
        if li in sliding_ids:
            eff_ctx = min(context_len, win)
        elif li in sparse_ids and idx_cfg.get("enabled"):
            eff_ctx = min(context_len, topk)
            total_idx_bytes += chats * (context_len / float(kpool)) * idx_dim * 1.0
        else:
            eff_ctx = context_len
        total_kv_bytes += chats * eff_ctx * kv_tok_bytes
        total_flops += 4.0 * rows * eff_ctx * n_q_heads * head_dim
    total_bytes = total_kv_bytes + total_idx_bytes
    hbm_ms = _hbm_ms(total_bytes, hw.hbm_bw_tb_s)
    mme_ms = _mme_ms(total_flops, hw.mme_bf16_tflops)
    return {
        "kv_bytes": total_kv_bytes,
        "indexer_bytes": total_idx_bytes,
        "hbm_floor_ms": hbm_ms,
        "eff_hbm_ms": _hbm_ms(total_bytes, hw.hbm_eff_tb_s),
        "mme_floor_ms": mme_ms,
        "physical_floor_ms": max(hbm_ms, mme_ms),
    }


def _vector_and_wire_floors(
    spec: dict[str, Any], rows: int, tp: int, layers: int, hw: Gaudi2Hardware
) -> tuple[dict[str, float], dict[str, float]]:
    hidden = float((spec.get("architecture") or {}).get("hidden_size", 0))
    hc_mult = float(((spec.get("dimensions") or {}).get("residual") or {}).get("hc_mult", 1) or 1)
    # Minimum 1 fused read+write pass per residual boundary (attn + ffn = 2 boundaries/layer)
    fused_bytes = 2.0 * layers * rows * hidden * hc_mult * 2.0 * 2.0
    vec_hbm_ms = _hbm_ms(fused_bytes, hw.hbm_bw_tb_s)
    vec = {
        "fused_bytes": fused_bytes,
        "hbm_floor_ms": vec_hbm_ms,
        "eff_hbm_ms": _hbm_ms(fused_bytes, hw.hbm_eff_tb_s),
        "physical_floor_ms": vec_hbm_ms,
    }
    if tp <= 1:
        wire_ms = 0.0
        wire_bytes = 0.0
    else:
        msg_bytes = rows * hidden * 2.0
        wire_bytes = 2.0 * layers * 2.0 * ((tp - 1.0) / tp) * msg_bytes
        wire_ms = (wire_bytes / (hw.roce_wire_gb_s * 1e9)) * 1e3
    wire = {
        "wire_bytes": wire_bytes,
        "physical_floor_ms": wire_ms,
    }
    return vec, wire


def compute_spec_floors(
    spec: dict[str, Any],
    rows: int,
    tp: int,
    context_len: int,
    hw: Gaudi2Hardware | None = None,
    layers_active: int | None = None,
    chats: int | None = None,
    logit_rows: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-engine Gaudi 2 physical floors from any model spec JSON."""
    hw = hw or Gaudi2Hardware()
    arch = spec.get("architecture", {})
    layers = int(layers_active if layers_active is not None else arch.get("num_hidden_layers", 0))
    eff_chats = int(chats if chats is not None else max(1, rows // 6 if rows >= 6 else rows))
    eff_logit_rows = int(logit_rows if logit_rows is not None else rows)
    vec, wire = _vector_and_wire_floors(spec, rows, tp, layers, hw)
    return {
        "moe_unpack_matrix": _moe_floor(spec, rows, tp, layers, hw),
        "dense_mme": _dense_floor(spec, rows, tp, layers, hw, eff_logit_rows),
        "attention_kv": _attention_kv_floor(spec, rows, tp, context_len, layers, hw, eff_chats),
        "tpc_norms_epilogues": vec,
        "roce_wire": wire,
        "arc_dispatch_host": {"physical_floor_ms": 0.0},
        "foundry_wait_order": {"physical_floor_ms": 0.0},
    }


def _parse_triple(cell: str) -> dict[str, float] | None:
    text = cell.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split("/")]
    if len(parts) != 3:
        return None
    return {"path": float(parts[0]), "floor": float(parts[1]), "gap": float(parts[2])}


def parse_rec44_report(path: pathlib.Path) -> dict[str, Any]:
    """Parse a decode step recording report into per-row-count dicts."""
    row_counts: list[int] = []
    rows: dict[str, dict[int, dict[str, float]]] = {}
    path_totals: dict[int, float] = {}
    prof_medians: dict[int, float] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if not row_counts and "path / floor / gap" in cols[0]:
            row_counts = [int(m.group(1)) for c in cols[1:] if (m := re.match(r"^(\d+)\s+rows$", c))]
            continue
        if not row_counts or set(cols[0]) <= {"-", " "}:
            continue
        label = cols[0]
        if label == "sum on the path":
            for rc, val in zip(row_counts, cols[1:]):
                if val:
                    path_totals[rc] = float(val)
            continue
        if label.startswith("[PROF_SL]"):
            for rc, val in zip(row_counts, cols[1:]):
                if val:
                    prof_medians[rc] = float(val)
            continue
        parsed_cols: dict[int, dict[str, float]] = {}
        for rc, val in zip(row_counts, cols[1:]):
            triple = _parse_triple(val)
            if triple is not None:
                parsed_cols[rc] = triple
        if parsed_cols:
            rows[label] = parsed_cols
    return {
        "row_counts": row_counts,
        "rows": rows,
        "path_totals": path_totals,
        "prof_medians": prof_medians,
    }


def parse_rec45_prompt(path: pathlib.Path) -> dict[str, Any]:
    """Parse a whole-prompt seconds table into milliseconds."""
    in_section = False
    rows: dict[str, dict[str, float]] = {}
    total_ms = 0.0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if "Whole prompt in seconds" in line:
            in_section = True
            continue
        if not in_section:
            continue
        if not line:
            if rows:
                break
            continue
        if not line.startswith("|") or "job or wait" in line or line.startswith("|---"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 2:
            continue
        triple = _parse_triple(cols[1])
        if triple is None:
            continue
        entry = {
            "path_ms": triple["path"] * 1e3,
            "floor_ms": triple["floor"] * 1e3,
            "gap_ms": triple["gap"] * 1e3,
        }
        if cols[0].strip("*") == "all":
            total_ms = entry["path_ms"]
        else:
            rows[cols[0]] = entry
    return {"total_ms": total_ms, "rows": rows}


def parse_between_chains(path: pathlib.Path) -> dict[str, Any]:
    """Parse a BETWEEN_CHAINS.md summary into per-bucket cause totals."""
    sections: dict[str, dict[str, Any]] = {}
    cur_key = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = _BC_HDR_RE.match(line)
        if m:
            cur_key = m.group(1).strip()
            sections[cur_key] = {
                "orders": int(m.group(2)),
                "host_order_ms": float(m.group(3)),
                "card_span_ms": float(m.group(4)),
                "between_ms": float(m.group(5)),
                "places": {},
            }
            continue
        if not cur_key:
            continue
        if line.startswith("sum "):
            nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", line)]
            if len(nums) >= 7:
                sections[cur_key]["causes_ms"] = {
                    "all": nums[0],
                    "other_cards": nums[1],
                    "sum_wire_idle": nums[2],
                    "host_works": nums[3],
                    "host_asleep": nums[4],
                    "chain_start": nums[5],
                    "unknown": nums[6],
                }
            continue
        pm = re.match(
            r"^(.+?)\s{2,}(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)$",
            line,
        )
        if pm:
            sections[cur_key]["places"][pm.group(1).strip()] = {
                "times": float(pm.group(2)),
                "all": float(pm.group(3)),
                "other_cards": float(pm.group(4)),
                "sum_wire_idle": float(pm.group(5)),
                "host_works": float(pm.group(6)),
                "host_asleep": float(pm.group(7)),
                "chain_start": float(pm.group(8)),
                "unknown": float(pm.group(9)),
            }
    return sections


def _is_fusible_vector_op(op_name: str) -> bool:
    if not op_name:
        return False
    return not any(op_name.startswith(p) for p in _NON_VECTOR_PREFIXES)


def _classify_codegen_ops(pattern: list[str]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for name in pattern:
        matched = False
        for key, supported, needed in _KERNEL_OP_MAP:
            if key in name:
                matched = True
                for op in supported:
                    if op not in SUPPORTED_CODEGEN_OPS and op not in missing:
                        missing.append(op)
                for op in needed:
                    if op not in missing:
                        missing.append(op)
                break
        if not matched:
            base = name.split("/")[0]
            if base not in missing:
                missing.append(base)
    return len(missing) == 0, missing


def _detect_fusion_chains(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for g in groups:
        jobs = [j.strip() for j in g["jobs"].split(",") if j.strip()]
        if len(jobs) == 1 and _is_fusible_vector_op(jobs[0]):
            cur.append({"op": jobs[0], "wait_us": g["wait_us"], "jobs_us": g["jobs_us"]})
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
    if len(cur) >= 2:
        runs.append(cur)
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for run in runs:
        key = tuple(item["op"] for item in run)
        rec = grouped.setdefault(
            key, {"pattern": list(key), "occurrences": 0, "total_jobs_us": 0.0, "inner_wait_us": 0.0}
        )
        rec["occurrences"] += 1
        rec["total_jobs_us"] += sum(item["jobs_us"] for item in run)
        rec["inner_wait_us"] += sum(item["wait_us"] for item in run[1:])
    out: list[dict[str, Any]] = []
    for rec in grouped.values():
        all_ok, missing = _classify_codegen_ops(rec["pattern"])
        out.append({
            "pattern": rec["pattern"],
            "occurrences": rec["occurrences"],
            "total_jobs_ms": rec["total_jobs_us"] / 1e3,
            "inner_wait_ms": rec["inner_wait_us"] / 1e3,
            "all_ops_in_codegen": all_ok,
            "missing_codegen_ops": missing,
        })
    out.sort(key=lambda r: r["total_jobs_ms"], reverse=True)
    return out


def parse_foundry_time(path: pathlib.Path) -> dict[str, Any]:
    """Parse a player time.<step>.txt file with jobs, waits, and fusible chains."""
    jobs: list[dict[str, Any]] = []
    waits: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    step_ms = 0.0
    unknown_ms = 0.0
    beside_ms = 0.0
    nobody_count = 0
    nobody_ms = 0.0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if m := _JOB_LINE_RE.match(line):
            jobs.append({"times": int(m.group(1)), "ms": float(m.group(2)), "pct": float(m.group(3)), "name": m.group(4)})
        elif m := _WAIT_LINE_RE.match(line):
            cnt, ms, reason = int(m.group(1)), float(m.group(2)), m.group(4)
            waits.append({"times": cnt, "ms": ms, "pct": float(m.group(3)), "reason": reason})
            if reason.startswith("nobody"):
                nobody_count += cnt
                nobody_ms += ms
        elif m := _BESIDE_RE.match(line):
            beside_ms = float(m.group(2))
        elif m := _UNKNOWN_RE.match(line):
            unknown_ms = float(m.group(1))
        elif m := _STEP_RE.match(line):
            step_ms = float(m.group(1))
        elif m := _GROUP_RE.match(line):
            groups.append({
                "idx": int(m.group(1)),
                "at_us": float(m.group(2)),
                "wait_us": float(m.group(3)),
                "jobs_us": float(m.group(4)),
                "jobs": m.group(5),
                "wait_reason": m.group(6),
            })
    return {
        "name": path.name,
        "step_ms": step_ms,
        "beside_ms": beside_ms,
        "unknown_ms": unknown_ms,
        "jobs": jobs,
        "waits": waits,
        "waits_for_nobody_count": nobody_count,
        "waits_for_nobody_ms": nobody_ms,
        "fusion_chains": _detect_fusion_chains(groups),
    }


def make_engine_row(
    engine: str,
    measured_ms: float,
    reported_floor_ms: float,
    reported_gap_ms: float,
    physical_floor_ms: float,
    observed_floor_ms: float | None,
    desk: str,
) -> dict[str, Any]:
    """Build one ranked Core Engine row with blind-spot unmasking."""
    eff_floor = physical_floor_ms
    true_gap = max(0.0, measured_ms - eff_floor)
    eff_pct = min(100.0, (eff_floor / measured_ms) * 100.0) if measured_ms > 1e-6 else 100.0
    blind_spot = (
        reported_gap_ms <= 0.05
        and measured_ms > 0.25
        and eff_floor > 0.0
        and measured_ms > 1.5 * eff_floor
    ) or (
        reported_floor_ms >= 0.99 * measured_ms
        and measured_ms > 0.25
        and true_gap > 0.25
    )
    return {
        "engine": engine,
        "measured_ms": round(measured_ms, 3),
        "reported_floor_ms": round(reported_floor_ms, 3),
        "reported_gap_ms": round(reported_gap_ms, 3),
        "physical_floor_ms": round(eff_floor, 3),
        "observed_floor_ms": round(observed_floor_ms, 3) if observed_floor_ms is not None else None,
        "true_gap_ms": round(true_gap, 3),
        "efficiency_pct": round(eff_pct, 1),
        "blind_spot": bool(blind_spot),
        "desk": desk,
    }


def _sum_rec44(rec44: dict[str, Any], rc: int, names: set[str]) -> tuple[float, float, float]:
    p = f = g = 0.0
    for name, by_rc in rec44["rows"].items():
        if name in names and rc in by_rc:
            p += by_rc[rc]["path"]
            f += by_rc[rc]["floor"]
            g += by_rc[rc]["gap"]
    return p, f, g


def build_rec44_board(
    spec: dict[str, Any], rec44: dict[str, Any], bc: dict[str, Any] | None, rc: int, tp: int, context_len: int
) -> dict[str, Any]:
    """Assemble the calibrated real-mechanics Core Floor Board for one decode bucket."""
    chats = max(1, rc // 6)
    theo = compute_spec_floors(spec, rows=rc, tp=tp, context_len=context_len, chats=chats, logit_rows=chats)
    real = compute_real_floors(spec, rows=rc, tp=tp, context_len=context_len, chats=chats, logit_rows=chats)
    moe_p, moe_f, moe_g = _sum_rec44(rec44, rc, {"expert unpack", "expert list+pack", "expert matrix", "router"})
    den_p, den_f, den_g = _sum_rec44(rec44, rc, {"attn inputs", "attn out", "shared expert", "head+copies"})
    att_p, att_f, att_g = _sum_rec44(rec44, rc, {"attention", "key scoring", "key pick", "key lists", "key inputs"})
    vec_p, vec_f, vec_g = _sum_rec44(rec44, rc, {"mHC+norms"})
    all_wait_p = sum(
        by_rc[rc]["path"]
        for name, by_rc in rec44["rows"].items()
        if rc in by_rc and (name.startswith("wait ") or name.startswith("host:"))
    )
    bc_key = f"{rc} rows"
    exch_floor = real["roce_wire"]["real_floor_ms"]
    if bc and bc_key in bc and "causes_ms" in bc[bc_key]:
        c = bc[bc_key]["causes_ms"]
        skew_ms = c.get("other_cards", 0.0)
        sum_ms = c.get("sum_wire_idle", 0.0)
        wire_meas = sum_ms if sum_ms > 0.0 else exch_floor
        arc_host_ms = max(0.0, all_wait_p - skew_ms - wire_meas)
    else:
        skew_ms = real["moe_unpack_matrix"]["stat_skew_ms"]
        wire_meas = exch_floor
        arc_host_ms = max(0.0, all_wait_p - skew_ms - wire_meas)
    moe_rf = real["moe_unpack_matrix"]["compute_floor_ms"] + real["moe_unpack_matrix"]["dispatch_floor_ms"]
    entries = [
        make_engine_row("MoE Unpack, Pack & Matrix", moe_p, moe_f, moe_g, moe_rf, theo["moe_unpack_matrix"]["physical_floor_ms"], "MoE + Skew Desk"),
        make_engine_row("Dense Matrix & Shared Expert", den_p, den_f, den_g, real["dense_mme"]["real_floor_ms"], theo["dense_mme"]["physical_floor_ms"], "MME + SRAM Desk"),
        make_engine_row("Attention, KV & Key Search", att_p, att_f, att_g, real["attention_kv"]["real_floor_ms"], theo["attention_kv"]["physical_floor_ms"], "Attention + Search Desk"),
        make_engine_row("TPC Norms, Mixes & Epilogues", vec_p, vec_f, vec_g, real["tpc_norms_epilogues"]["real_floor_ms"], theo["tpc_norms_epilogues"]["physical_floor_ms"], "TPC Fusion Codegen"),
        make_engine_row("ARC Dispatch, Chains & Host", arc_host_ms, 0.0, arc_host_ms, real["arc_dispatch_host"]["real_floor_ms"], 0.0, "Unified ARC Bytecode"),
        make_engine_row("Multi-Card Skew & Collectives", skew_ms + wire_meas, exch_floor, max(0.0, skew_ms + wire_meas - exch_floor), exch_floor + real["moe_unpack_matrix"]["stat_skew_ms"], theo["roce_wire"]["physical_floor_ms"], "Collective Overlap Desk"),
    ]
    entries.sort(key=lambda r: r["true_gap_ms"], reverse=True)
    return {
        "label": f"decode_{rc}_rows",
        "rows": rc,
        "chats": chats,
        "step_path_ms": rec44["path_totals"].get(rc, 0.0),
        "prof_median_ms": rec44["prof_medians"].get(rc, 0.0),
        "all_wait_and_host_ms": round(all_wait_p, 3),
        "real_step_floor_ms": round(sum(e["physical_floor_ms"] for e in entries), 2),
        "engines": entries,
    }


def build_rec45_board(
    spec: dict[str, Any], rec45: dict[str, Any], tp: int, context_len: int, layer_pieces: int = 444
) -> dict[str, Any]:
    """Assemble the calibrated real-mechanics Core Floor Board for a 40K prompt."""
    pieces = 20
    scale = float(layer_pieces)
    per_layer_theo = compute_spec_floors(
        spec, rows=2048, tp=tp, context_len=context_len // 2, layers_active=1, chats=1, logit_rows=0
    )
    per_layer_real = compute_real_floors(
        spec, rows=2048, tp=tp, context_len=context_len // 2, layers_active=1, chats=1, logit_rows=0
    )
    def grp_sum(prefixes: tuple[str, ...]) -> tuple[float, float, float]:
        p = f = g = 0.0
        for k, v in rec45["rows"].items():
            if any(k.startswith(pref) for pref in prefixes):
                p += v["path_ms"]
                f += v["floor_ms"]
                g += v["gap_ms"]
        return p, f, g

    moe_p, moe_f, moe_g = grp_sum(("experts:",))
    den_p, den_f, den_g = grp_sum(("attention in and out", "shared expert"))
    att_p, att_f, att_g = grp_sum(("attention tiles", "key search:"))
    vec_p, vec_f, vec_g = grp_sum(("norms, mixes, casts",))
    sum_p, sum_f, sum_g = grp_sum(("SUM ",))
    arc_p, arc_f, arc_g = grp_sum(("WAIT ", "HOST ", "WAITS ", "in chain,"))
    moe_rf = (per_layer_real["moe_unpack_matrix"]["compute_floor_ms"] + per_layer_real["moe_unpack_matrix"]["dispatch_floor_ms"]) * scale
    entries = [
        make_engine_row("MoE Unpack, Pack & Matrix", moe_p, moe_f, moe_g, moe_rf, per_layer_theo["moe_unpack_matrix"]["physical_floor_ms"] * scale, "MoE + Skew Desk"),
        make_engine_row("Attention, KV & Key Search", att_p, att_f, att_g, per_layer_real["attention_kv"]["real_floor_ms"] * scale, per_layer_theo["attention_kv"]["physical_floor_ms"] * scale, "Attention + Search Desk"),
        make_engine_row("ARC Dispatch, Chains & Host", arc_p, arc_f, arc_g, per_layer_real["arc_dispatch_host"]["real_floor_ms"] * pieces, 0.0, "Unified ARC Bytecode"),
        make_engine_row("TPC Norms, Mixes & Epilogues", vec_p, vec_f, vec_g, per_layer_real["tpc_norms_epilogues"]["real_floor_ms"] * scale, per_layer_theo["tpc_norms_epilogues"]["physical_floor_ms"] * scale, "TPC Fusion Codegen"),
        make_engine_row("Dense Matrix & Shared Expert", den_p, den_f, den_g, per_layer_real["dense_mme"]["real_floor_ms"] * scale, per_layer_theo["dense_mme"]["physical_floor_ms"] * scale, "MME + SRAM Desk"),
        make_engine_row("Multi-Card Skew & Collectives", sum_p, sum_f, sum_g, per_layer_real["roce_wire"]["real_floor_ms"] * scale, per_layer_theo["roce_wire"]["physical_floor_ms"] * scale, "Collective Overlap Desk"),
    ]
    entries.sort(key=lambda r: r["true_gap_ms"], reverse=True)
    return {
        "label": "prompt_40k_20_pieces",
        "layer_pieces": layer_pieces,
        "total_ms": round(rec45["total_ms"], 1),
        "real_step_floor_ms": round(sum(e["physical_floor_ms"] for e in entries), 1),
        "engines": entries,
    }


def _classify_foundry_job(name: str) -> str:
    if name.startswith("matrix/ffn") or name.startswith("matrix/q") or name.startswith("matrix/k") or name.startswith("matrix/v") or name.startswith("matrix/gate") or name.startswith("matrix/attn_out") or name.startswith("matrix/step.logits"):
        return "dense_mme"
    if name.startswith(("banz_grouped_mme_", "banz_piece_attn_", "banz_mme_dsa_softmax_", "matrix/chip", "banz_ring_kv_write")):
        return "attention_kv"
    if name.startswith(("embedding_lookup_", "banz_dsv4_argmax_")):
        return "other"
    return "tpc_norms_epilogues"


def build_foundry_board(
    spec: dict[str, Any], parsed: dict[str, Any], tp: int, context_len: int, piece_rows: int = 256
) -> dict[str, Any]:
    """Assemble the calibrated real-mechanics Core Floor Board for time.<step>.txt."""
    m = re.search(r"time\.(p?)(\d+)\.txt", parsed["name"])
    is_piece = bool(m and m.group(1) == "p")
    num = int(m.group(2)) if m else 48
    rows = piece_rows if is_piece else num
    ctx = num if is_piece else context_len
    chats = 1 if is_piece else max(1, rows // 4)
    logit_rows = 1 if is_piece else rows
    theo = compute_spec_floors(spec, rows=rows, tp=tp, context_len=ctx, chats=chats, logit_rows=logit_rows)
    real = compute_real_floors(spec, rows=rows, tp=tp, context_len=ctx, chats=chats, logit_rows=logit_rows)
    sums = {"dense_mme": 0.0, "attention_kv": 0.0, "tpc_norms_epilogues": 0.0, "other": 0.0}
    for j in parsed["jobs"]:
        sums[_classify_foundry_job(j["name"])] += j["ms"]
    entries = [
        make_engine_row("Dense Matrix & LM Head", sums["dense_mme"], sums["dense_mme"], 0.0, real["dense_mme"]["real_floor_ms"], theo["dense_mme"]["physical_floor_ms"], "MME + SRAM Desk"),
        make_engine_row("Attention & KV Cache", sums["attention_kv"], sums["attention_kv"], 0.0, real["attention_kv"]["real_floor_ms"], theo["attention_kv"]["physical_floor_ms"], "Attention + Search Desk"),
        make_engine_row("TPC Norms, Mixes & Epilogues", sums["tpc_norms_epilogues"], sums["tpc_norms_epilogues"], 0.0, real["tpc_norms_epilogues"]["real_floor_ms"], theo["tpc_norms_epilogues"]["physical_floor_ms"], "TPC Fusion Codegen"),
        make_engine_row("Launch Order & Waits (Foundry v1)", parsed["waits_for_nobody_ms"], 0.0, parsed["waits_for_nobody_ms"], real["arc_dispatch_host"]["real_floor_ms"], 0.0, "Foundry v1 Scheduler"),
    ]
    entries.sort(key=lambda r: r["true_gap_ms"], reverse=True)
    return {
        "label": parsed["name"],
        "rows": rows,
        "context_len": ctx,
        "is_piece": is_piece,
        "step_ms": parsed["step_ms"],
        "unknown_ms": parsed["unknown_ms"],
        "waits_for_nobody_count": parsed["waits_for_nobody_count"],
        "waits_for_nobody_ms": round(parsed["waits_for_nobody_ms"], 3),
        "engines": entries,
        "fusion_chains": parsed["fusion_chains"][:10],
    }


def _cell_limiter(parts: dict[str, float]) -> str:
    top_k = max(parts, key=lambda k: parts[k])
    labels = {
        "moe": "MoE Unpack & Matrix",
        "dense": "Dense Matrix HBM/MME",
        "attn": "Attention/KV/Recurrent",
        "vec": "TPC Norms & Epilogues",
        "collectives": "RoCEv2 Collectives",
        "skew": "MoE Statistical Skew",
        "dispatch": "ARC & Host Dispatch",
    }
    return labels.get(top_k, top_k)


def build_six_cell_matrix(
    dense_spec: dict[str, Any],
    tp1_moe_spec: dict[str, Any],
    multi_moe_spec: dict[str, Any],
    rows: int = 48,
    context_len: int = 14000,
    measured: dict[str, float] | None = None,
    mech: RealGaudi2Mechanics | None = None,
) -> dict[str, Any]:
    """Compute the 6-cell real-mechanics matrix: TP1/TP4/TP8 x Dense/MoE."""
    mech = mech or RealGaudi2Mechanics()
    measured = measured or {}
    specs = [
        ("tp1_dense", "1-Card Dense", dense_spec, 1, "single-card", 4),
        ("tp4_dense", "4-Card Dense", dense_spec, 4, "TP4 RoCEv2", 4),
        ("tp8_dense", "8-Card Dense", dense_spec, 8, "TP8 RoCEv2", 4),
        ("tp1_moe", "1-Card MoE", tp1_moe_spec, 1, "single-card", 6),
        ("tp4_moe", "4-Card MoE", multi_moe_spec, 4, "TP4 RoCEv2", 6),
        ("tp8_moe", "8-Card MoE", multi_moe_spec, 8, "TP8 vs EP8 note", 6),
    ]
    cells: list[dict[str, Any]] = []
    for cid, label, sp, tp, mode, rows_per_chat in specs:
        chats = max(1, rows // rows_per_chat)
        rf = compute_real_floors(sp, rows=rows, tp=tp, context_len=context_len, mech=mech, chats=chats, logit_rows=chats)
        parts = {
            "moe": rf["moe_unpack_matrix"]["compute_floor_ms"] + rf["moe_unpack_matrix"]["dispatch_floor_ms"],
            "skew": rf["moe_unpack_matrix"]["stat_skew_ms"],
            "dense": rf["dense_mme"]["real_floor_ms"],
            "attn": rf["attention_kv"]["real_floor_ms"],
            "vec": rf["tpc_norms_epilogues"]["real_floor_ms"],
            "collectives": rf["roce_wire"]["real_floor_ms"],
            "dispatch": rf["arc_dispatch_host"]["real_floor_ms"],
        }
        total = sum(parts.values())
        meas = measured.get(cid)
        cells.append({
            "id": cid,
            "label": label,
            "mode": mode,
            "tp": tp,
            "rows": rows,
            "context_len": context_len,
            "model_id": sp.get("model_id", ""),
            "real_floor_ms": round(total, 2),
            "measured_ms": round(meas, 2) if meas is not None else None,
            "achievable_gap_ms": round(max(0.0, meas - total), 2) if meas is not None else None,
            "collectives_ms": round(parts["collectives"], 3),
            "stat_skew_ms": round(parts["skew"], 3),
            "moe_ms": round(parts["moe"], 2),
            "dense_ms": round(parts["dense"], 2),
            "attn_ms": round(parts["attn"], 2),
            "vec_ms": round(parts["vec"], 2),
            "dispatch_ms": round(parts["dispatch"], 2),
            "limiter": _cell_limiter(parts),
            "status": "MEASURED" if meas is not None else "OPEN",
        })
    return {
        "rows": rows,
        "context_len": context_len,
        "note": "EP8 replaces TP8 2-hop AllReduce on MoE experts with token dispatch/combine; test EP8 once ARC bytecode lands.",
        "cells": cells,
    }


def render_matrix_markdown(matrix: dict[str, Any]) -> str:
    """Render the 6-cell Core Topology Matrix in plain Markdown."""
    lines = [
        f"# 6-Cell Core Topology Matrix ({matrix['rows']} rows, ctx {matrix['context_len']}, Real Gaudi 2 Mechanics)",
        "",
        "| Topology | Real Floor ms (D) | Measured ms (M) | Gap ms | Dominant Limiter | Collectives ms | Stat Skew ms | Status |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for c in matrix["cells"]:
        meas = f"{c['measured_ms']:.2f}" if c["measured_ms"] is not None else "n/a"
        gap = f"{c['achievable_gap_ms']:.2f}" if c["achievable_gap_ms"] is not None else "open"
        lines.append(
            f"| {c['label']} ({c['model_id']}) | {c['real_floor_ms']:.2f} | {meas} | {gap} | "
            f"{c['limiter']} | {c['collectives_ms']:.2f} | {c['stat_skew_ms']:.2f} | {c['status']} |"
        )
    lines.append("")
    lines.append(f"Note: {matrix['note']}")
    lines.extend(_render_calibration_lines())
    return "\n".join(lines)


def _render_calibration_lines() -> list[str]:
    d2 = WAVE6_7_CALIBRATION["desk2_attn"]
    d4 = WAVE6_7_CALIBRATION["desk4_tpc_fusion"]
    d5 = WAVE6_7_CALIBRATION["desk5_collectives"]
    d6 = WAVE6_7_CALIBRATION["desk6_mme_sram"]
    d8 = WAVE6_7_CALIBRATION["desk8_serve_bucket"]
    return [
        "",
        "## Wave 6-7 Silicon Calibration Notes",
        f"- Desk 2 ({d2['card']}): {d2['kernel']} {d2['measured_us']} us ({d2['bw_gbps']} GB/s, {d2['speedup_x']}x vs {d2['base_us']} us base).",
        f"- Desk 4 ({d4['cards']}): sigmoid_mul+rq {d4['sigmoid_mul_rq_speedup_x']}, scale_norm+rq full FP64 parity {d4['scale_norm_rq_fp8_exact_pct']} exact FP8, {d4['compiler_flag_win']}, Card 6 eFuse skew {d4['card6_efuse_skew']}.",
        f"- Desk 5 ({d5['cards']}): 3-link threshold {d5['three_link_threshold_bytes']} B, TP4 960 KiB SG {d5['tp4_960kib_sg_us']}; SRAM BF16 reduce {d5['sram_bf16_reduce']}.",
        f"- Desk 6 ({d6['card']}): dual-output {d6['dual_output']}; HBM coloring {d6['hbm_coloring']}.",
        f"- Desk 8 ({d8['card']}): Foundry 12r {d8['foundry_12r_ms']} ms; mixed buckets 192/208/224/240 flat at {d8['mixed_buckets_192_208_224_240_ms']} ms.",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, plain-name Markdown Floor Board (real silicon mechanics)."""
    lines = [
        f"# Core Silicon Floor Board: {report['model_id']} (TP{report['tp']}, ctx {report['context_len']})",
        "",
        "Marks: M measured, D derived from real Gaudi 2 mechanics (1329 GB/s MME HBM, 146 TMAC/s sustained, 1800 GB/s TPC, calibrated RoCEv2 + dispatch/barrier/skew).",
        "",
    ]
    for board in report["boards"]:
        extra = f"step {board.get('step_path_ms', board.get('step_ms', board.get('total_ms', 0.0))):.2f} ms"
        if "prof_median_ms" in board and board["prof_median_ms"]:
            extra += f", live median {board['prof_median_ms']:.2f} ms"
        if board.get("real_step_floor_ms"):
            extra += f", real floor {board['real_step_floor_ms']:.2f} ms"
        lines.append(f"## {board['label']} ({extra})")
        lines.append("| Core Engine | Measured ms (M) | Real Floor ms (D) | Achievable Gap ms | Real Eff % | Blind Spot | Desk |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for r in board["engines"]:
            bs = "YES" if r["blind_spot"] else "no"
            lines.append(
                f"| {r['engine']} | {r['measured_ms']:.2f} | {r['physical_floor_ms']:.2f} | "
                f"{r['true_gap_ms']:.2f} | {r['efficiency_pct']:.1f} | {bs} | {r['desk']} |"
            )
        if board.get("fusion_chains"):
            lines.append("")
            lines.append("### Top Auto-Fusible Vector Chains")
            lines.append("| Pattern | Count | Jobs ms (M) | Inner Wait ms (E) | Missing Codegen Ops |")
            lines.append("|---|---:|---:|---:|---|")
            for fc in board["fusion_chains"][:6]:
                pat = " -> ".join(fc["pattern"])
                miss = ", ".join(fc["missing_codegen_ops"]) if fc["missing_codegen_ops"] else "READY"
                lines.append(f"| `{pat}` | {fc['occurrences']} | {fc['total_jobs_ms']:.3f} | {fc['inner_wait_ms']:.3f} | {miss} |")
        lines.append("")
    lines.extend(_render_calibration_lines())
    return "\n".join(lines)


def _parse_measured(items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Model-free Gaudi 2 Core Silicon Floor Board (Real Mechanics)")
    p.add_argument("--spec", type=pathlib.Path, default=None)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--context", type=int, default=14000)
    p.add_argument("--piece-rows", type=int, default=256)
    p.add_argument("--prompt-layer-pieces", type=int, default=444)
    p.add_argument("--rec44", type=pathlib.Path, default=None)
    p.add_argument("--rec45", type=pathlib.Path, default=None)
    p.add_argument("--between-chains", type=pathlib.Path, default=None)
    p.add_argument("--foundry-time", action="append", type=pathlib.Path, default=[])
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--dense-spec", type=pathlib.Path, default=None)
    p.add_argument("--tp1-moe-spec", type=pathlib.Path, default=None)
    p.add_argument("--moe-spec", type=pathlib.Path, default=None)
    p.add_argument("--matrix-rows", type=int, default=48)
    p.add_argument("--matrix-context", type=int, default=14000)
    p.add_argument("--measured", action="append", default=[])
    p.add_argument("--out-json", type=pathlib.Path, default=None)
    p.add_argument("--out-md", type=pathlib.Path, default=None)
    return p


def _write_outputs(payload: dict[str, Any], md: str, out_json: pathlib.Path | None, out_md: pathlib.Path | None) -> None:
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md + "\n", encoding="utf-8")
    if not out_md:
        print(md)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.matrix:
        if not (args.dense_spec and args.tp1_moe_spec and args.moe_spec):
            raise SystemExit("--matrix requires --dense-spec, --tp1-moe-spec, and --moe-spec")
        matrix = build_six_cell_matrix(
            dense_spec=json.loads(args.dense_spec.read_text(encoding="utf-8")),
            tp1_moe_spec=json.loads(args.tp1_moe_spec.read_text(encoding="utf-8")),
            multi_moe_spec=json.loads(args.moe_spec.read_text(encoding="utf-8")),
            rows=args.matrix_rows,
            context_len=args.matrix_context,
            measured=_parse_measured(args.measured),
        )
        _write_outputs(matrix, render_matrix_markdown(matrix), args.out_json, args.out_md)
        return 0
    if not args.spec:
        raise SystemExit("--spec is required unless --matrix is set")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    boards: list[dict[str, Any]] = []
    bc = parse_between_chains(args.between_chains) if args.between_chains else None
    if args.rec44:
        rec44 = parse_rec44_report(args.rec44)
        for rc in (6, 48, 96):
            if rc in rec44["row_counts"]:
                boards.append(build_rec44_board(spec, rec44, bc, rc, args.tp, args.context))
    if args.rec45:
        rec45 = parse_rec45_prompt(args.rec45)
        boards.append(build_rec45_board(spec, rec45, args.tp, 40000, args.prompt_layer_pieces))
    for ft_path in args.foundry_time:
        boards.append(build_foundry_board(spec, parse_foundry_time(ft_path), args.tp, args.context, args.piece_rows))
    report = {"model_id": spec.get("model_id", args.spec.stem), "tp": args.tp, "context_len": args.context, "calibration": WAVE6_7_CALIBRATION, "boards": boards}
    _write_outputs(report, render_markdown(report), args.out_json, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
