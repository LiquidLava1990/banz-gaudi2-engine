# SPDX-License-Identifier: Apache-2.0
"""Self-calibrating surrogate silicon simulation model for all 8 Core Desks.

Combines calibrated Gaudi 2 real-mechanics physics priors with an online
Bayesian ridge residual model learned from real simulator or card timings.
Evaluates thousands of candidates per second on CPU and ranks the top
candidates by lower confidence bound (LCB = mu - beta * sigma). Stdlib only.
"""
from __future__ import annotations

import itertools
import math
import pathlib
import random
import sys
from typing import Any

TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from banz_core_floor_board import RealGaudi2Mechanics, exchange_cost_us  # noqa: E402


def _desk1_arc_us(form: dict[str, Any], base_us: float, floor_us: float, mech: RealGaudi2Mechanics) -> float:
    chain_merge = float(form.get("chain_merge_pct", 50)) / 100.0
    inchain_cb = 1.0 if form.get("inchain_roce", False) else 0.0
    wave_loop = 1.0 if form.get("wave_loop", False) else 0.0
    skip_zero = 1.0 if form.get("skip_empty", False) else 0.0
    headroom = max(0.0, base_us - floor_us)
    cut_frac = min(0.92, 0.45 * chain_merge + 0.18 * inchain_cb + 0.16 * wave_loop + 0.10 * skip_zero)
    return max(floor_us, base_us - headroom * cut_frac + (0.0 if inchain_cb else mech.chain_change_us * 4.0))


def _desk2_attn_us(form: dict[str, Any], base_us: float, floor_us: float, _mech: RealGaudi2Mechanics) -> float:
    br = int(form.get("bundle_rows", 16))
    bk = int(form.get("bundle_keys", 8))
    splits = int(form.get("kv_splits", 3))
    vec_w = int(form.get("pick_vec_width", 128))
    sram_sm = 1.0 if form.get("sram_softmax", True) else 0.0
    headroom = max(0.0, base_us - floor_us)
    tile_eff = 0.28 if (br == 16 and bk == 8) else (0.25 if (br == 8 and bk == 16) else (0.18 if br == 32 else 0.08))
    split_eff = 0.12 if splits in (3, 4) else (0.06 if splits == 6 else 0.0)
    vec_eff = 0.08 if vec_w >= 256 else (0.04 if vec_w >= 128 else 0.0)
    return max(floor_us, base_us - headroom * min(0.85, tile_eff + split_eff + vec_eff + 0.08 * sram_sm))


def _desk3_moe_us(form: dict[str, Any], base_us: float, floor_us: float, _mech: RealGaudi2Mechanics) -> float:
    copies = int(form.get("hot_copies_per_layer", 8))
    tall_first = 1.0 if form.get("tall_first_pack", True) else 0.0
    dual_mme = 1.0 if form.get("even_odd_2mme", True) else 0.0
    stream_unp = 1.0 if form.get("stream_unpack", True) else 0.0
    headroom = max(0.0, base_us - floor_us)
    copy_gain = min(0.24, copies * 0.015)
    cut = min(0.82, copy_gain + 0.18 * tall_first + 0.20 * dual_mme + 0.16 * stream_unp)
    return max(floor_us, base_us - headroom * cut)


def _desk4_tpc_us(form: dict[str, Any], base_us: float, floor_us: float, mech: RealGaudi2Mechanics) -> float:
    fuse_depth = int(form.get("fuse_depth", 2))
    boxes = max(1, int(form.get("tpc_boxes", 24)))
    vlm_elems = int(form.get("vlm_cache_elems", 4096))
    opt = str(form.get("opt_level", "O2"))
    unroll = int(form.get("unroll", 2))
    headroom = max(0.0, base_us - floor_us)
    ops_saved = max(0, fuse_depth - 1)
    launch_save = ops_saved * 40.0 * (mech.tpc_dispatch_us + mech.barrier_us)
    box_factor = 1.0 if boxes >= 24 else (1.0 + (24 - boxes) * 0.018)
    spill_penalty = 350.0 if vlm_elems > 8192 else 0.0
    opt_save = 0.06 if opt == "O3" else 0.0
    unroll_save = 0.03 if unroll in (2, 4) else 0.0
    gain = min(0.88 * headroom, launch_save + headroom * (0.14 * ops_saved + opt_save + unroll_save))
    return max(floor_us, (base_us - gain) * box_factor + spill_penalty)


def _desk5_net_us(form: dict[str, Any], base_us: float, floor_us: float, mech: RealGaudi2Mechanics) -> float:
    ways = int(form.get("tp_ways", 4))
    wire_bytes = float(form.get("wire_bytes", 491520))
    in_chain = bool(form.get("inchain_doorbell", True))
    overlap = float(form.get("overlap_pct", 50)) / 100.0
    ep_mode = 1.0 if form.get("ep_dispatch", False) else 0.0
    one_call = exchange_cost_us(wire_bytes, ways, in_chain=in_chain, mech=mech)
    est = one_call * 80.0 * (1.0 - 0.35 * overlap - 0.12 * ep_mode)
    return max(floor_us, min(base_us * 1.15, est))


def _desk6_mme_us(form: dict[str, Any], base_us: float, floor_us: float, mech: RealGaudi2Mechanics) -> float:
    tile_m = int(form.get("tile_m", 128))
    pin_mib = float(form.get("sram_pin_mib", 16))
    split2 = 1.0 if form.get("even_odd_split", True) else 0.0
    edma_win = 1.0 if form.get("edma_tpc_window", False) else 0.0
    headroom = max(0.0, base_us - floor_us)
    sram_frac = min(0.45, pin_mib / 48.0)
    bw_bonus = (1.0 - mech.mme_hbm_gbps / mech.mme_sram_gbps) * sram_frac * 0.45
    tile_bonus = 0.14 if tile_m in (128, 256) else 0.04
    overflow_pen = 600.0 if pin_mib > 40.0 else 0.0
    return max(floor_us, base_us - headroom * min(0.80, bw_bonus + tile_bonus + 0.12 * split2 + 0.08 * edma_win) + overflow_pen)


def _desk7_pack_us(form: dict[str, Any], base_us: float, floor_us: float, _mech: RealGaudi2Mechanics) -> float:
    kv_bits = int(form.get("kv_bits", 4))
    w_layout = str(form.get("weight_layout", "channel_lu"))
    blk = int(form.get("scale_block", 128))
    single_pass = 1.0 if form.get("single_pass_quant", True) else 0.0
    headroom = max(0.0, base_us - floor_us)
    kv_gain = 0.14 if kv_bits == 3 else (0.08 if kv_bits == 4 else -0.10)
    lay_gain = 0.12 if w_layout == "channel_lu" else 0.03
    blk_gain = 0.05 if blk == 128 else 0.02
    return max(floor_us, base_us - headroom * min(0.75, max(-0.2, kv_gain + lay_gain + blk_gain + 0.08 * single_pass)))


def _desk8_serve_us(form: dict[str, Any], base_us: float, floor_us: float, _mech: RealGaudi2Mechanics) -> float:
    bucket_grid = str(form.get("bucket_grid", "fine"))
    draft_k = int(form.get("draft_k", 5))
    walk_w = int(form.get("walk_width", 256))
    admit = str(form.get("admit_order", "shortest_first"))
    headroom = max(0.0, base_us - floor_us)
    grid_gain = 0.28 if bucket_grid == "fine" else (0.18 if bucket_grid == "medium" else 0.05)
    draft_gain = 0.12 if draft_k in (5, 6) else 0.05
    walk_gain = 0.08 if walk_w >= 256 else 0.02
    adm_gain = 0.10 if admit == "shortest_first" else 0.0
    return max(floor_us, base_us - headroom * min(0.80, grid_gain + draft_gain + walk_gain + adm_gain))


_PHYSICS_FN = {
    "desk1_arc": _desk1_arc_us,
    "desk2_attn": _desk2_attn_us,
    "desk3_moe": _desk3_moe_us,
    "desk4_tpc_fusion": _desk4_tpc_us,
    "desk5_collectives": _desk5_net_us,
    "desk6_mme_sram": _desk6_mme_us,
    "desk7_pack_kv": _desk7_pack_us,
    "desk8_serve_bucket": _desk8_serve_us,
}


def predict_physics_us(
    desk_id: str,
    form: dict[str, Any],
    baseline_ms: float,
    floor_ms: float,
    mech: RealGaudi2Mechanics | None = None,
) -> float:
    """Return physics-predicted latency in microseconds for any Desk candidate."""
    mech = mech or RealGaudi2Mechanics()
    fn = _PHYSICS_FN.get(desk_id)
    if fn is None:
        raise KeyError(f"unknown desk_id {desk_id!r}")
    base_us = max(1.0, float(baseline_ms) * 1e3)
    floor_us = max(1.0, min(base_us, float(floor_ms) * 1e3))
    return float(fn(form, base_us, floor_us, mech))


def _invert_matrix(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(aug[r][i]))
        aug[i], aug[piv] = aug[piv], aug[i]
        div = aug[i][i] if abs(aug[i][i]) > 1e-12 else 1e-12
        aug[i] = [v / div for v in aug[i]]
        for r in range(n):
            if r != i:
                fac = aug[r][i]
                if fac != 0.0:
                    aug[r] = [aug[r][c] - fac * aug[i][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SurrogateModel:
    """Online Bayesian ridge learner over physics residuals (mu, sigma, LCB)."""

    def __init__(self, ridge_lambda: float = 1.0, beta: float = 1.0, noise_floor_us: float = 25.0) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.beta = float(beta)
        self.noise_floor_us = float(noise_floor_us)
        self._obs: list[tuple[dict[str, Any], float]] = []
        self._keys: list[str] = []
        self._num_scale: dict[str, float] = {}
        self._w: list[float] = []
        self._a_inv: list[list[float]] = []
        self._noise_scale = self.noise_floor_us

    def add_observation(self, form: dict[str, Any], measured_us: float, physics_us: float) -> None:
        self._obs.append((dict(form), float(measured_us) - float(physics_us)))

    def _build_schema(self) -> None:
        keys: set[str] = set()
        num_max: dict[str, float] = {}
        for form, _ in self._obs:
            for k, v in form.items():
                if isinstance(v, bool):
                    keys.add(f"b:{k}")
                elif isinstance(v, (int, float)):
                    fk = f"n:{k}"
                    keys.add(fk)
                    num_max[fk] = max(num_max.get(fk, 1.0), abs(float(v)))
                else:
                    keys.add(f"s:{k}={v}")
        self._keys = sorted(keys)
        self._num_scale = num_max

    def _encode(self, form: dict[str, Any]) -> list[float]:
        vec = [1.0]
        for fk in self._keys:
            kind, rest = fk.split(":", 1)
            if kind == "b":
                vec.append(1.0 if bool(form.get(rest, False)) else 0.0)
            elif kind == "n":
                val = form.get(rest, 0.0)
                num = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0
                vec.append(num / self._num_scale.get(fk, 1.0))
            else:
                k, expected = rest.split("=", 1)
                vec.append(1.0 if str(form.get(k, "")) == expected else 0.0)
        return vec

    def fit(self) -> None:
        if not self._obs:
            return
        self._build_schema()
        xs = [self._encode(f) for f, _ in self._obs]
        ys = [r for _, r in self._obs]
        d = len(xs[0])
        a = [[self.ridge_lambda if i == j else 0.0 for j in range(d)] for i in range(d)]
        b = [0.0] * d
        for x, y in zip(xs, ys):
            for i in range(d):
                b[i] += x[i] * y
                xi = x[i]
                for j in range(d):
                    a[i][j] += xi * x[j]
        self._a_inv = _invert_matrix(a)
        self._w = _mat_vec(self._a_inv, b)
        rss = sum((y - _dot(x, self._w)) ** 2 for x, y in zip(xs, ys))
        dof = max(1, len(ys) - min(d, len(ys)))
        self._noise_scale = max(self.noise_floor_us, math.sqrt(rss / dof))

    def predict(self, form: dict[str, Any], physics_us: float, floor_us: float = 1.0) -> tuple[float, float, float]:
        min_us = max(1.0, float(floor_us))
        clamped_phys = max(min_us, float(physics_us))
        if not self._w:
            sigma = max(self.noise_floor_us, 0.08 * clamped_phys)
            return clamped_phys, sigma, max(min_us, clamped_phys - self.beta * sigma)
        x = self._encode(form)
        mu = max(min_us, clamped_phys + _dot(x, self._w))
        var = max(0.0, _dot(x, _mat_vec(self._a_inv, x)))
        sigma = max(self.noise_floor_us * 0.25, self._noise_scale * math.sqrt(1.0 + var))
        lcb = max(min_us, mu - self.beta * sigma)
        return mu, sigma, lcb


def enumerate_forms(choices: dict[str, list[Any]], limit: int = 500, seed: int = 1) -> list[dict[str, Any]]:
    """Generate up to `limit` unique candidate dicts from a method choice grid."""
    keys = sorted(choices.keys())
    lists = [choices[k] for k in keys]
    total = 1
    for vals in lists:
        total *= max(1, len(vals))
    if total <= limit:
        return [dict(zip(keys, combo)) for combo in itertools.product(*lists)]
    rng = random.Random(seed)
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    attempts = 0
    while len(out) < limit and attempts < limit * 8:
        attempts += 1
        combo = tuple(rng.choice(vals) for vals in lists)
        if combo not in seen:
            seen.add(combo)
            out.append(dict(zip(keys, combo)))
    return out


def search_candidates(
    desk_id: str,
    method_conf: dict[str, Any],
    surrogate: SurrogateModel | None,
    baseline_ms: float,
    floor_ms: float,
    budget: int = 500,
    top_k: int = 10,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Evaluate up to `budget` forms via physics + surrogate LCB and return top_k."""
    model = surrogate or SurrogateModel()
    forms = enumerate_forms(method_conf["choices"], limit=budget, seed=seed)
    base_us = max(1.0, float(baseline_ms) * 1e3)
    floor_us = max(1.0, min(base_us, float(floor_ms) * 1e3))
    scored: list[dict[str, Any]] = []
    for form in forms:
        phys_us = predict_physics_us(desk_id, form, baseline_ms=baseline_ms, floor_ms=floor_ms)
        mu, sigma, lcb = model.predict(form, phys_us, floor_us=floor_us)
        gain_ms = (base_us - mu) / 1e3
        gain_pct = ((base_us - mu) / base_us) * 100.0
        scored.append({
            "form": form,
            "physics_ms": round(phys_us / 1e3, 3),
            "pred_ms": round(mu / 1e3, 3),
            "sigma_ms": round(sigma / 1e3, 3),
            "lcb_ms": round(lcb / 1e3, 3),
            "pred_gain_ms": round(gain_ms, 3),
            "pred_gain_pct": round(gain_pct, 2),
        })
    scored.sort(key=lambda r: (r["lcb_ms"], r["pred_ms"], r["physics_ms"]))
    return scored[:top_k]
