#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash TP4/EP4 concurrency simulator v5: piecewise lever ablation (CPU only, reads files only).

The step model and its one global scale are those of v4 (fit to a1.log, buckets 6, 16, 24, 48 and 64). New in v5:
  - every lever is a bounded saving on one named part of the calibrated step, so each can run alone or stacked
  - --metrics-dir reads L01.json .. L08.json; a missing file or key falls back to a marked conservative default
  - the baseline runs the switches live ds51 really has (see LIVE_SWITCH_FACTS), not the ones v4 assumed
  - hard guards (calibration, hbm_shared, free HBM, power, finite steps, closed levers) make the exit code non-zero

A default is a measurement or a bound derived from one. A lane JSON is an offline estimate, and is marked as such.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

GIB = float(1 << 30)
CONTEXTS = (4096, 14336, 40960)
CHATS = (1, 4, 8, 12, 16)
LANES = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08")

# Hardware anchors (as v4)
HBM_MME_EFF_GBPS = 1329.0
HBM_FLOOR_GBPS = 1800.0
FP8_PEAK_TMACS = 292.0
UNPACK_GBPS = 1454.0 * (17.0 / 49.0)
ROCE_WIRE_RTT_US = 2.6
ROCE_MESH_GBPS = 112.5
ARC_SUBMIT_US = 8.61               # desk1_arc fit: fixed cost of one submit
ARC_SLOPE_US = 1.092               # desk1_arc fit: cost of one more chained step

# Model dimensions (deepseek_v4_1_flash_1214.json, as v4)
LAYERS = 40
SUMS_PER_STEP = 2 * LAYERS
HIDDEN = 5120
TOP_K_EXPERTS = 6
MOE_I = 2304
EXPERTS_LOCAL = 96
EXPERT_BYTES = 3.0 * HIDDEN * MOE_I * (17.0 / 32.0)
DENSE_FP8_BYTES = 2_565_000_000.0
DIRECT_DECODE_MAX_ROWS = 6

# DSpine2-b8 sidecar (dspine2_manifest.json, as v4; arena from the W48 s3 runner log)
D2_STAGES = 3
D2_TOP_K = 3
D2_EXPERTS_LOCAL = 32
D2_ROUTED_STAGE_BYTES = 611_790_000.0 - 8_847_360.0 - 1_310_720.0
D2_EXPERT_BYTES = D2_ROUTED_STAGE_BYTES / D2_EXPERTS_LOCAL
D2_DENSE_BYTES = 3.0 * (39_900_000.0 + 8_847_360.0 + 1_310_720.0 + 3_940_000.0) + 176_040_000.0
D2_HBM_BYTES = 2_116_685_824.0 + 19_639_552.0

# Step anchors of ds_shadow_logs_w27_abba/a1.log (as v4): total ms, active experts, compact expert chain build ms
A1_STEADY: Dict[int, Tuple[float, float, float]] = {
    6: (16.78, 4.2, 0.00), 16: (26.86, 10.2, 1.68), 24: (30.64, 14.7, 2.37), 48: (43.84, 24.5, 4.11), 64: (48.77, 26.2, 4.28),
}
# W48_FINAL_LIVE_RECEIPT.md, live ds51: context, chats, total tok/s
W48_LIVE = ((4096, 1, 147.5), (4096, 4, 202.3), (4096, 8, 368.9), (14336, 1, 111.5), (14336, 4, 185.6), (40960, 1, 70.0),
            (40960, 2, 118.1))
MTP_ACCEPT_LIVE = 2.00             # a1.log: 1343 accepted over 670 verifies
MTP_ROWS = 6.0                     # one pending token and five drafts
PREFILL_S_1C = {4096: 0.62, 14336: 2.01, 40960: 4.49}
MEAN_OUT_TOKS = {1: 500.0, 2: 1200.0, 4: 1700.0, 8: 2200.0, 12: 2400.0, 16: 2500.0}
WALL_EFF = {1: 0.96, 2: 0.78, 4: 0.62, 8: 0.76, 12: 0.74, 16: 0.72}  # 12 and 16 chats: never measured on this model
OVERLAP = 0.24                     # part of unpack and exchange time hidden behind other card work

# Row buckets of live ds51 (BANZ_DSV41_BUCKETS) and the eight rungs BANZ_CORE_TIGHT_STEP_BUCKETS=1 adds (b2_tight.log)
LIVE_LADDER = (1, 6, 8, 16, 24, 32, 48, 64, 72, 96, 128, 256, 512, 1024, 2048)
TIGHT_LADDER = tuple(sorted(LIVE_LADDER + (28, 36, 40, 44, 56, 80, 88, 112)))
HOT_PINNED = (6, 12, 18, 24, 30, 36, 42, 48)

# Memory
SLAB_CAP_MIB = 200.0
BUCKET_EST_MIB = 16.0              # kTightBucketEstChainBytes
FP8_CHAINS_MIB = 24.0
LIVE_FREE_HBM_GIB = 7_263_899_648.0 / GIB  # 6.77 GiB; v4 read these bytes as 7.26 GiB
FP8_ATTN_HBM_GIB = 0.35

# Guard limits
MAX_CALIB_ERR_PCT = 6.0
MIN_FREE_HBM_GIB = 4.0
MAX_POWER_W = 580.0

# Defaults for a missing lane value: a measurement, or a bound derived from one
FP8_ATTN_MIN_ROWS = 256            # MmeAttnFp8Choice::select; card logs show fp8=0 at every bucket up to 128 rows
FP8_ATTN_MAX_CUT = 0.32            # v4's cut of the attention part, kept as the most a lane value may claim
CM_PATCH_DEFAULT_CUT = 0.40        # half of the 80 % that lane L04 must prove
SEGMENTS_DIRECT = 14               # a1.log: single_chain_ar=on b=6 segments=14 inchain_ars=80
SEGMENTS_COMPACT = LAYERS
FLAT_CHAIN_MAX_ROWS = 64           # the largest bucket L06 reports
TREE_ACCEPT_DEFAULT = 2.10         # adaptive six row trees over a 2.00 linear baseline: 2.00 to 2.21 by draft spread
TREE_FIXED_MS = 0.35
TREE_MS_PER_CHAT = 0.025
D2_ACCEPT_MEASURED = 0.062         # W48: 15 accepted over 242 checks
ACT_E_CONSERVATIVE = (48.0, 55.0)
CLOSED_LEVERS = ("I_d", "I_g")     # EDMA output projection, scalar expert routing on the card

LIVE_SWITCH_FACTS = (
    "BANZ_CORE_ASYNC_HOST_PIPE=1 and BANZ_DSV41_MTP_MAX_SLOTS=24 already run in live ds51 (ds51_start.sh, container env), "
    "so Phase 1 gains nothing from either. v4 took the pipe as off and the cap as 8, and so ran 12 and 16 chats without drafts.",
    "BANZ_DSV41_MTP_MAX_SLOTS=16 is below the live 24, and drafting stops above the cap (banz_dsv41_mtp.hpp): no change up to "
    "16 chats, a loss at 17 to 24.",
    "The host pipe reports prep_hits=0 and prep_misses=0 (DS_HOST_BREAKDOWN). The steps of the W27 arms with it on and off "
    "differ by noise only.",
    "MME_ATTN_FP8 needs rows >= 256, so no decode bucket (6 to 96 rows) runs it. It can only change prefill.",
    "The coherent FP8 attention arms of W48 (s2b, p1) had a 23 and 31 % longer 5K TTFT than BF16. The faster arm had c1=''.",
    "With tight buckets the planned rungs are 28, 36, 40, 44, 56, 80, 88 and 112. Pinned 12, 18, 30 and 42 are no rungs, and "
    "the 72 and 96 row steps of 12 and 16 chats are not pinned.",
    "The direct decode of 6 rows already runs as 14 chain segments with all 80 sums inside, so L06 has little to "
    "remove at 1 chat.",
    "The SRAM arm of the RoCE A/B (ksob_sram_ab_gate2/probe.1) stopped before its first result: I_f has no card number.",
)
# 5K TTFT for 4K, and the 1 chat TTFT for 14K and 40K, of the last coherent FP8 QK arm (s2b) over its BF16 arm
FP8_PREFILL_MEASURED = {4096: 735.0 / 596.8, 14336: 2.59 / 2.13, 40960: 5.80 / 4.47}


# Lane metrics --------------------------------------------------------------------------------------------------------

@dataclass
class Lane:
    """One lane's JSON: `ok` says its lever may be credited, `defaulted` lists the keys a default stood in for."""
    name: str
    values: Dict[str, Any] = field(default_factory=dict)
    source: str = "default"
    ok: bool = True
    notes: List[str] = field(default_factory=list)
    defaulted: List[str] = field(default_factory=list)

    def reject(self, why: str) -> None:
        self.ok = False
        self.notes.append(why)

    def num(self, key: str, default: float, low: float = -math.inf, high: float = math.inf) -> float:
        """The lane's number, or the default (marked) when it is absent, no finite number or out of range."""
        raw = self.values.get(key)
        if is_number(raw) and low <= float(raw) <= high:
            return float(raw)
        if raw is not None:
            note = f"{key}={raw!r} is not a number in [{low:g}, {high:g}]: default used"
            if note not in self.notes:
                self.notes.append(note)
        if key not in self.defaulted:
            self.defaulted.append(key)
        return default

    def has(self, *keys: str) -> bool:
        return all(is_number(self.values.get(k)) for k in keys)


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


# Counters a lane reports as 0 when its change is safe. Any other value takes the lever out.
MUST_BE_ZERO = ("tests_failed", "forbidden_host_spills", "nan_inf_count", "sram_overlap_count", "byte_exact_failures",
                "sram_collision_count", "parity_mismatches")


def read_lane(name: str, folder: Optional[pathlib.Path]) -> Lane:
    lane = Lane(name)
    path = folder / f"{name}.json" if folder is not None else None
    if path is None or not path.is_file():
        lane.notes.append("no JSON: conservative defaults")
        return lane
    lane.source = "lane JSON"
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        lane.reject(f"unreadable JSON ({e}): lever off")
        return lane
    if not isinstance(values, dict) or values.get("lane") != name:
        lane.reject("not this lane's JSON object: lever off")
        return lane
    lane.values = values
    if values.get("status") != "GREEN":
        lane.reject(f"status={values.get('status')!r}: lever off")
    for key in MUST_BE_ZERO:
        if values.get(key, 0) != 0:
            lane.reject(f"{key}={values[key]!r}: lever off")
    return lane


def read_lanes(folder: Optional[pathlib.Path]) -> Dict[str, Lane]:
    return {name: read_lane(name, folder) for name in LANES}


def by_rows(points: Sequence[Tuple[float, float]], rows: float) -> float:
    """Straight line between (rows, value) points, flat outside them."""
    if rows <= points[0][0]:
        return points[0][1]
    for (r0, v0), (r1, v1) in zip(points, points[1:]):
        if rows <= r1:
            return v0 + (v1 - v0) * (rows - r0) / (r1 - r0)
    return points[-1][1]


# Step model (v4's parts, each scaled to calibrated ms) ---------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    rows: int
    act_e: float
    floor_ms: float
    parts: Dict[str, float]

    @property
    def total_ms(self) -> float:
        return sum(self.parts.values())


def active_experts(eff_rows: float, drafting: bool = True) -> float:
    pool, knee = (36.0, 42.0) if drafting else (54.0, 26.0)
    return pool * (1.0 - math.exp(-eff_rows / knee))


def sum_bytes(rows: float) -> float:
    return rows * HIDDEN * 2.0


def exchange_ms(rows: float) -> float:
    return SUMS_PER_STEP * (18.0 + 2.2 * sum_bytes(rows) / 1e5) / 1e3


def wire_floor_ms(rows: float) -> float:
    return SUMS_PER_STEP * (ROCE_WIRE_RTT_US + sum_bytes(rows) / (ROCE_MESH_GBPS * 1e3)) / 1e3


def context_scale(ctx: int) -> float:
    return min(1.55, max(1.0, 1.0 + 0.032 * (ctx / 4096.0 - 1.0)))


def raw_step(rows: int, ctx: int, eff_rows: float, act_e: Optional[float] = None, drafting: bool = True) -> Step:
    """One decode step of `rows` launch rows, `eff_rows` of them real, before the global scale."""
    experts = active_experts(eff_rows, drafting) if act_e is None else act_e
    expert_bytes = LAYERS * experts * EXPERT_BYTES
    active = DENSE_FP8_BYTES + expert_bytes
    macs = rows * (DENSE_FP8_BYTES + LAYERS * (TOP_K_EXPERTS / 4.0) * 3.0 * HIDDEN * MOE_I)
    compact = rows > DIRECT_DECODE_MAX_ROWS
    unpack = expert_bytes / (UNPACK_GBPS * 1e6) * 0.34
    exchange = exchange_ms(rows)
    parts = {
        "weights_mme": max(active / (HBM_MME_EFF_GBPS * 0.89 * 1e6), macs / (FP8_PEAK_TMACS * 0.48 * 1e9)),
        "mxfp4_unpack": unpack,
        "attention": 3.92 * ((rows / 6.0) ** 0.34) * context_scale(ctx),
        "exchange": exchange,
        "cm_route": 0.90 + 0.004 * rows if compact else 0.0,
        "cm_chain_build": 1.05 + 0.056 * rows if compact else 0.0,
        "cm_fixed": 1.90 if compact else 0.0,
        "launch": (1520.0 + 12.0 * rows) * 0.00105 + 1.80,
        "draft": 2.80 * (1.0 + 0.025 * max(0.0, rows / 6.0 - 1.0)) if drafting else 0.0,
        "host": 0.38 + 0.017 * rows,
        "overlap": -OVERLAP * (unpack + exchange),
    }
    floor = max(active / (HBM_FLOOR_GBPS * 1e6), macs / (FP8_PEAK_TMACS * 1e9)) + wire_floor_ms(rows)
    return Step(rows, experts, floor, parts)


def fit_scale() -> float:
    """The one constant: geometric mean of measured over raw at the a1.log buckets."""
    logs = [math.log(ms / raw_step(b, 4096, b).total_ms) for b, (ms, _, _) in A1_STEADY.items()]
    return math.exp(sum(logs) / len(logs))


SCALE = fit_scale()


def live_step(rows: int, ctx: int, eff_rows: float, act_e: Optional[float] = None, drafting: bool = True) -> Step:
    """The calibrated step of live ds51."""
    raw = raw_step(rows, ctx, eff_rows, act_e, drafting)
    return replace(raw, parts={k: v * SCALE for k, v in raw.parts.items()})


# Levers: ms one lever takes off a calibrated step --------------------------------------------------------------------

@dataclass(frozen=True)
class Stack:
    """Which levers run. The defaults are live ds51."""
    tight: bool = False
    fp8_attn: bool = False
    mtp_slots: int = 24
    cm_patch: bool = False
    sram_exchange: bool = False
    flat_chain: bool = False
    tree: bool = False
    dspine2: bool = False


def check_kv_quant(kv_quant: int, fp8_attn: int, mme_idx: int) -> None:
    """The runner's check_kv_quant: FP4 KV pages refuse every reader that takes stored rows as BF16."""
    if kv_quant and (fp8_attn or mme_idx):
        raise ValueError("BANZ_DSV41_KV_QUANT=1 needs BANZ_DSV41_MME_ATTN_FP8 and BANZ_DSV41_MME_IDX off")


PHASE1_SWITCHES = {
    "BANZ_DSV41_MME_ATTN_FP8": 1, "BANZ_DSV41_MME_IDX": 1, "BANZ_CORE_TIGHT_STEP_BUCKETS": 1,
    "BANZ_CORE_ASYNC_HOST_PIPE": 1, "BANZ_DSV41_MTP_MAX_SLOTS": 16, "BANZ_DSV41_KV_QUANT": 0,
}


def fp8_attention_saved(step: Step, lanes: Dict[str, Lane], min_rows: int) -> float:
    """L02 on a decode step: nothing below the row gate, whatever the lane estimates there."""
    if step.rows < min_rows:
        return 0.0
    lane = lanes["L02"]
    points = [(24.0, lane.num("attn_ms_saved_b24_est", 0.0)), (48.0, lane.num("attn_ms_saved_b48_est", 0.0))]
    return min(by_rows(points, step.rows), FP8_ATTN_MAX_CUT * step.parts["attention"])


def cm_patch_saved(step: Step, lanes: Dict[str, Lane]) -> float:
    """L04: the measured cut of the build, on the build time of the calibrated step, never above the ms measured."""
    build = step.parts["cm_chain_build"]
    if build <= 0.0:
        return 0.0
    points = []
    for b in (16, 24, 48, 64, 96):
        fresh, patch = (lanes["L04"].num(f"{kind}_ms_b{b}", math.nan, 0.0) for kind in ("fresh", "patch"))
        if fresh > 0.0 and patch >= 0.0:  # false for a missing one
            points.append((float(b), fresh, patch))
    if not points:
        return CM_PATCH_DEFAULT_CUT * build
    cut = by_rows([(b, 1.0 - patch / fresh) for b, fresh, patch in points], step.rows)
    saved_ms = by_rows([(b, fresh - patch) for b, fresh, patch in points], step.rows)
    return min(cut * build, saved_ms)


def bounce_ms(rows: float) -> float:
    """The HBM write and read of every sum that SRAM slots leave out."""
    return SUMS_PER_STEP * 2.0 * sum_bytes(rows) / (HBM_MME_EFF_GBPS * 1e6)


def sram_exchange_saved(step: Step, lanes: Dict[str, Lane]) -> float:
    """L05: only up to its largest bucket; past it every sum falls back to the HBM ring."""
    lane = lanes["L05"]
    if step.rows > lane.num("max_decode_bucket", 64.0, 1.0, 2048.0):
        return 0.0
    points = [(float(b), lane.num(f"roce_ms_saved_b{b}_est", bounce_ms(b))) for b in (6, 24, 48, 64)]
    most = max(0.0, step.parts["exchange"] - wire_floor_ms(step.rows))
    return min(by_rows(points, step.rows), most) * (1.0 - OVERLAP)


def flat_chain_saved(step: Step, lanes: Dict[str, Lane]) -> float:
    """L06: by default the submits it removes, each at the measured submit cost. Nothing past its largest bucket."""
    if step.rows > FLAT_CHAIN_MAX_ROWS:
        return 0.0
    lane, points = lanes["L06"], []
    for b in (6, 24, 48, 64):
        segments = SEGMENTS_DIRECT if b <= DIRECT_DECODE_MAX_ROWS else SEGMENTS_COMPACT
        points.append((float(b), lane.num(f"launch_ms_saved_b{b}_est", (segments - 1) * ARC_SUBMIT_US / 1e3)))
    if DIRECT_DECODE_MAX_ROWS < step.rows < 24:
        points = points[1:]
    least = SCALE * ((ARC_SUBMIT_US + LAYERS * ARC_SLOPE_US) / 1e3 + 0.30)
    return min(by_rows(points, step.rows), max(0.0, step.parts["launch"] - least))


def step_savings(step: Step, stack: Stack, lanes: Dict[str, Lane], fp8_min_rows: int) -> Dict[str, float]:
    """The ms every lever of `stack` takes off. The closed levers stay in the list, at zero."""
    saved = {name: 0.0 for name in CLOSED_LEVERS}
    saved["L02"] = fp8_attention_saved(step, lanes, fp8_min_rows) if stack.fp8_attn else 0.0
    saved["L03_pipe"] = 0.0  # live ds51 has it on, so its effect is in the calibrated wall numbers already
    saved["L04"] = cm_patch_saved(step, lanes) if stack.cm_patch else 0.0
    saved["L05"] = sram_exchange_saved(step, lanes) if stack.sram_exchange else 0.0
    saved["L06"] = flat_chain_saved(step, lanes) if stack.flat_chain else 0.0
    return saved


def dspine2_draft_ms(chats: int) -> float:
    """MME and RoCE time of the three stage sidecar (v4's model, without the SRAM and ARC credits)."""
    rows = chats * 8.0
    miss = (1.0 - D2_TOP_K / 128.0) ** max(1.0, rows * 0.55)
    expert_bytes = D2_STAGES * D2_EXPERTS_LOCAL * (1.0 - miss) * D2_EXPERT_BYTES
    active = D2_DENSE_BYTES + expert_bytes
    macs = rows * (D2_DENSE_BYTES + D2_STAGES * (D2_TOP_K / 4.0) * D2_ROUTED_STAGE_BYTES / 32.0)
    mme = max(active / (HBM_MME_EFF_GBPS * 0.88 * 1e6), macs / (FP8_PEAK_TMACS * 0.50 * 1e9))
    unpack = expert_bytes / (UNPACK_GBPS * 1e6) * 0.35
    exchange = 7.0 * (18.0 + 2.2 * sum_bytes(rows) / 1e5) / 1e3
    return mme + unpack + exchange + 0.55 * (rows / 8.0) ** 0.40 + 0.42 + 0.015 * rows + 0.72


# One operating point -------------------------------------------------------------------------------------------------

def rung(rows: float, ladder: Sequence[int]) -> int:
    return next((r for r in ladder if r >= rows - 1e-9), ladder[-1])


def drafts_of(stack: Stack, chats: int, lanes: Dict[str, Lane]) -> Tuple[float, float, bool]:
    """Rows a chat, tokens a step and chat, and whether the built-in drafter runs."""
    if stack.dspine2:
        return 9.0, 1.0 + lanes["L08"].num("estimated_fixed_accept", D2_ACCEPT_MEASURED, 0.0, 8.0), True
    if chats > stack.mtp_slots:
        return 1.0, 1.0, False
    if stack.tree:
        lane = lanes["L07"]
        return (lane.num(f"verify_rows_{chats}c", MTP_ROWS, 1.0, 16.0),
                1.0 + lane.num(f"branched_accept_{chats}c", TREE_ACCEPT_DEFAULT, 0.0, 15.0), True)
    return MTP_ROWS, 1.0 + MTP_ACCEPT_LIVE, True


def drain_gain(chats: int, ctx: int, rows_per_chat: float, tight: bool) -> float:
    """How much shorter the steps get on the tight ladder while a batch drains from `chats` chats to one."""
    if not tight:
        return 1.0

    def time_on(ladder: Sequence[int]) -> float:
        return sum(live_step(rung(k * rows_per_chat, ladder), ctx, k * rows_per_chat).total_ms for k in range(1, chats + 1))

    return time_on(LIVE_LADDER) / time_on(TIGHT_LADDER)


def power_w(floor_ms: float, step_ms: float) -> float:
    return 80.0 + 505.0 * min(1.0, floor_ms / step_ms * (0.85 + 0.35 * 0.35))


def free_hbm_gib(stack: Stack) -> float:
    used = (FP8_ATTN_HBM_GIB if stack.fp8_attn else 0.0) + (D2_HBM_BYTES / GIB if stack.dspine2 else 0.0)
    return LIVE_FREE_HBM_GIB - used


def simulate(stack: Stack, lanes: Dict[str, Lane], chats: int, ctx: int, *, act_e: Optional[float] = None,
             fp8_min_rows: int = FP8_ATTN_MIN_ROWS, prefill_factor: float = 1.0) -> Dict[str, Any]:
    """Step ms, steady tok/s and real-work-llm-bench wall tok/s of one stack at one concurrency and context."""
    rows_per_chat, tokens, drafting = drafts_of(stack, chats, lanes)
    eff_rows = chats * rows_per_chat
    step = live_step(rung(eff_rows, TIGHT_LADDER if stack.tight else LIVE_LADDER), ctx, eff_rows, act_e, drafting)
    saved = step_savings(step, stack, lanes, fp8_min_rows)
    extra = 0.0
    if stack.dspine2:
        extra = dspine2_draft_ms(chats) - step.parts["draft"]
    elif stack.tree and drafting:
        extra = TREE_FIXED_MS + TREE_MS_PER_CHAT * chats
    step_ms = max(step.floor_ms, step.total_ms - sum(saved.values()) + extra)
    steady = 1000.0 * chats * tokens / step_ms

    wall_eff = min(0.96, WALL_EFF[chats] * drain_gain(chats, ctx, rows_per_chat, stack.tight and drafting))
    prefill_s = PREFILL_S_1C[ctx] * chats ** 0.86 * prefill_factor
    stall_s = 0.0 if chats < 4 else (0.60 if chats == 4 else 0.36)  # first use of a bucket; live evicts none, so it stays
    out = MEAN_OUT_TOKS[chats] * chats
    wall = out / (prefill_s + out / (steady * wall_eff) + stall_s)
    return {
        "ctx": ctx, "chats": chats, "rows_bucket": step.rows, "act_e": step.act_e, "drafting": drafting,
        "tokens_per_step": tokens, "step_ms": step_ms, "floor_ms": step.floor_ms, "saved_ms": saved, "extra_ms": extra,
        "steady_tps": steady, "wall_tps": wall, "power_w": power_w(step.floor_ms, step_ms),
        "free_hbm_gib": free_hbm_gib(stack),
    }


# Scenarios -----------------------------------------------------------------------------------------------------------

LIVE = Stack()


def phase1_stack(lanes: Dict[str, Lane]) -> Stack:
    """L01, L02 and L03. Tight buckets and FP8 chains spill without the L01 slab, so both need that lane."""
    slab = lanes["L01"].ok
    slots = int(lanes["L03"].num("mtp_max_slots", 16.0, 1.0, 24.0)) if lanes["L03"].ok else LIVE.mtp_slots
    return Stack(tight=slab and lanes["L03"].ok, fp8_attn=slab and lanes["L02"].ok, mtp_slots=slots)


def dspine2_go(lanes: Dict[str, Lane]) -> bool:
    return lanes["L08"].ok and lanes["L08"].values.get("go_for_mme_lowering") is True


def cumulative_stacks(lanes: Dict[str, Lane]) -> Dict[str, Stack]:
    p1 = phase1_stack(lanes)
    l04 = replace(p1, cm_patch=lanes["L04"].ok)
    l05 = replace(l04, sram_exchange=lanes["L05"].ok)
    l06 = replace(l05, flat_chain=lanes["L06"].ok)
    l07 = replace(l06, tree=lanes["L07"].ok)
    return {"0_live_ds51": LIVE, "1_phase1_L01_L02_L03": p1, "2_plus_L04_cm_patch": l04, "3_plus_L05_sram_roce": l05,
            "4_plus_L06_flat_chain": l06, "5_plus_L07_tree": l07, "6_plus_L08_dspine2": replace(l06, dspine2=True)}


PHASE_KEYS = {"live": "0_live_ds51", "p1": "1_phase1_L01_L02_L03", "p2": "4_plus_L06_flat_chain", "p3a": "5_plus_L07_tree",
              "p3b": "6_plus_L08_dspine2"}


def isolated_stacks(lanes: Dict[str, Lane]) -> Dict[str, Stack]:
    p1 = phase1_stack(lanes)
    return {
        "L01_L03_tight_buckets": replace(LIVE, tight=p1.tight),
        "L02_fp8_attention": replace(LIVE, fp8_attn=p1.fp8_attn),
        "L03_async_host_pipe": LIVE,  # already on in live
        "L03_mtp_slots": replace(LIVE, mtp_slots=p1.mtp_slots),
        "L04_cm_patch": replace(LIVE, cm_patch=lanes["L04"].ok),
        "L05_sram_roce": replace(LIVE, sram_exchange=lanes["L05"].ok),
        "L06_flat_chain": replace(LIVE, flat_chain=lanes["L06"].ok),
        "L07_tree": replace(LIVE, tree=lanes["L07"].ok),
        "L08_dspine2": replace(LIVE, dspine2=True),
    }


Rows = List[Dict[str, Any]]


def matrix(stacks: Dict[str, Stack], lanes: Dict[str, Lane], fp8_min_rows: int) -> Dict[str, Rows]:
    return {name: [simulate(s, lanes, c, ctx, fp8_min_rows=fp8_min_rows) for ctx in CONTEXTS for c in CHATS]
            for name, s in stacks.items()}


def at(rows: Rows, chats: int, ctx: int = 4096) -> Dict[str, Any]:
    return next(r for r in rows if r["chats"] == chats and r["ctx"] == ctx)


def diversity_band(stacks: Dict[str, Stack], lanes: Dict[str, Lane], fp8_min_rows: int) -> List[Dict[str, Any]]:
    """16 chats with the expert spread of a1.log against 16 unrelated chats (48 to 55 of 96 experts a layer and card)."""
    band = []
    for name, stack in stacks.items():
        for ctx in CONTEXTS:
            runs = {"optimistic": simulate(stack, lanes, 16, ctx, fp8_min_rows=fp8_min_rows)}
            for act_e in ACT_E_CONSERVATIVE:
                runs[f"act_e_{act_e:.0f}"] = simulate(stack, lanes, 16, ctx, act_e=act_e, fp8_min_rows=fp8_min_rows)
            band.append({"stack": name, "ctx": ctx, **runs})
    return band


def fp8_prefill_risk(lanes: Dict[str, Lane]) -> Rows:
    """Phase 1 if the repaired FP8 attention still costs the prefill time its last coherent card run cost."""
    p1 = phase1_stack(lanes)
    factor = FP8_PREFILL_MEASURED if p1.fp8_attn else {ctx: 1.0 for ctx in CONTEXTS}
    return [simulate(p1, lanes, c, ctx, prefill_factor=factor[ctx]) for ctx in CONTEXTS for c in CHATS]


def breakeven_accept(cumulative: Dict[str, Rows]) -> List[Dict[str, float]]:
    """Accepted DSpine2 drafts a verify that would match Phase 3A at 4K."""
    out = []
    for c in CHATS:
        p3a, p3b = at(cumulative[PHASE_KEYS["p3a"]], c), at(cumulative[PHASE_KEYS["p3b"]], c)
        out.append({"chats": c, "draft_ms": dspine2_draft_ms(c), "step_ms": p3b["step_ms"],
                    "breakeven_accept": p3a["steady_tps"] * p3b["step_ms"] / (1000.0 * c) - 1.0})
    return out


# Calibration, memory and guards --------------------------------------------------------------------------------------

def steady_calibration() -> List[Dict[str, float]]:
    rows = []
    for b, (measured, act_e, chain_ms) in A1_STEADY.items():
        step = live_step(b, 4096, b)
        rows.append({"bucket": b, "measured_ms": measured, "predicted_ms": step.total_ms,
                     "error_pct": 100.0 * (step.total_ms / measured - 1.0), "act_e_measured": act_e, "act_e_model": step.act_e,
                     "cm_chain_measured_ms": chain_ms, "cm_chain_model_ms": step.parts["cm_chain_build"]})
    return rows


def wall_calibration(lanes: Dict[str, Lane]) -> List[Dict[str, float]]:
    rows = []
    for ctx, chats, measured in W48_LIVE:
        predicted = simulate(LIVE, lanes, chats, ctx)["wall_tps"]
        rows.append({"ctx": ctx, "chats": chats, "measured_tps": measured, "predicted_tps": predicted,
                     "error_pct": 100.0 * (predicted / measured - 1.0)})
    return rows


def max_abs_error(rows: Sequence[Dict[str, float]]) -> float:
    return max(abs(r["error_pct"]) for r in rows)


def slab_budget(lanes: Dict[str, Lane]) -> Dict[str, Any]:
    """hbm_shared at its fullest: pinned decode buckets, a decode bucket above 48 rows and a prefill bucket at once."""
    l01, l04 = lanes["L01"], lanes["L04"]
    pinned = l01.num("pinned_hot_mib", len(HOT_PINNED) * BUCKET_EST_MIB + FP8_CHAINS_MIB, 0.0)
    cold = 2.0 * BUCKET_EST_MIB
    templates = l04.num("template_mem_mib", 0.0, 0.0) if l04.ok else 0.0
    in_slab = templates if l04.values.get("template_region", "hbm_shared") == "hbm_shared" else 0.0
    peak = max(l01.num("peak_hbm_shared_mib", 0.0, 0.0), pinned + cold) + in_slab
    return {"cap_mib": SLAB_CAP_MIB, "pinned_hot_mib": pinned, "cold_working_set_mib": cold, "l04_templates_mib": templates,
            "l04_templates_in_slab_mib": in_slab, "peak_mib": peak, "headroom_mib": SLAB_CAP_MIB - peak}


def bad_steps(rows: Rows) -> List[str]:
    """Every point with a step, speed or saving that no real step can have."""
    bad = []
    for r in rows:
        where = f"{r['ctx'] // 1024}K {r['chats']}c"
        for key in ("step_ms", "steady_tps", "wall_tps"):
            if not (math.isfinite(r[key]) and r[key] > 0.0):
                bad.append(f"{key}={r[key]} at {where}")
        if not all(math.isfinite(v) for v in r["saved_ms"].values()):
            bad.append(f"a saving is not finite at {where}")
    return bad


def check_guards(calib_err_pct: float, hbm_shared_mib: float, rows: Rows, lanes: Dict[str, Lane]) -> List[str]:
    """Every violated hard limit, in words. Written so that a NaN fails each of them."""
    bad = []
    if not calib_err_pct <= MAX_CALIB_ERR_PCT:
        bad.append(f"steady calibration error {calib_err_pct:.2f} % is over {MAX_CALIB_ERR_PCT} %")
    if not hbm_shared_mib <= SLAB_CAP_MIB:
        bad.append(f"hbm_shared {hbm_shared_mib:.1f} MiB is over {SLAB_CAP_MIB} MiB (L04 templates count unless L04.json has "
                   "template_region=host)")
    free = min((r["free_hbm_gib"] for r in rows), default=math.nan)
    if not free >= MIN_FREE_HBM_GIB:
        bad.append(f"free HBM {free:.2f} GiB a card is under {MIN_FREE_HBM_GIB} GiB")
    power = max((r["power_w"] for r in rows), default=math.nan)
    if not power <= MAX_POWER_W or any(math.isnan(r["power_w"]) for r in rows):
        bad.append(f"power {power:.1f} W is over {MAX_POWER_W} W")
    bad += bad_steps(rows)
    if any(r["saved_ms"].get(name) != 0.0 for r in rows for name in CLOSED_LEVERS):
        bad.append("a closed lever (I_d, I_g) saves time")
    for lane in lanes.values():
        claims = [k for k, v in lane.values.items() if k.lower().startswith(("i_d", "i_g")) and v != 0]
        if claims:
            bad.append(f"{lane.name} claims a closed lever: {', '.join(claims)}")
    return bad


# Report --------------------------------------------------------------------------------------------------------------

def lane_notes(lanes: Dict[str, Lane], cumulative: Dict[str, Rows], fp8_min_rows: int) -> None:
    """Notes on lane values that change no decode step, or that cost speed."""
    l02 = lanes["L02"]
    if l02.has("attn_ms_saved_b48_est") and l02.values["attn_ms_saved_b48_est"] > 0 and fp8_min_rows > 96:
        l02.notes.append(f"attention estimates not credited: FP8 attention needs {fp8_min_rows} rows, decode has at most 96 "
                         "(--fp8-min-rows once the gate is lower)")
    p2, p3a = cumulative[PHASE_KEYS["p2"]], cumulative[PHASE_KEYS["p3a"]]
    slower = [f"{c}c" for c in CHATS if at(p3a, c)["steady_tps"] < at(p2, c)["steady_tps"]]
    if slower:
        lanes["L07"].notes.append(f"the tree is slower than linear drafts at {', '.join(slower)} (4K)")
    if not dspine2_go(lanes):
        lanes["L08"].notes.append("go_for_mme_lowering is not true: out of the recommended stack")


def build_report(folder: Optional[pathlib.Path] = None, fp8_min_rows: int = FP8_ATTN_MIN_ROWS) -> Dict[str, Any]:
    check_kv_quant(PHASE1_SWITCHES["BANZ_DSV41_KV_QUANT"], PHASE1_SWITCHES["BANZ_DSV41_MME_ATTN_FP8"],
                   PHASE1_SWITCHES["BANZ_DSV41_MME_IDX"])
    lanes = read_lanes(folder)
    stacks = cumulative_stacks(lanes)
    cumulative = matrix(stacks, lanes, fp8_min_rows)
    isolated = matrix(isolated_stacks(lanes), lanes, fp8_min_rows)
    go = dspine2_go(lanes)
    recommended = PHASE_KEYS["p3b"] if go else PHASE_KEYS["p3a"]
    band_keys = [PHASE_KEYS[k] for k in ("live", "p1", "p2", "p3a")] + ([PHASE_KEYS["p3b"]] if go else [])
    band = diversity_band({k: stacks[k] for k in band_keys}, lanes, fp8_min_rows)
    risk = fp8_prefill_risk(lanes)
    steady, wall, slab = steady_calibration(), wall_calibration(lanes), slab_budget(lanes)
    points = [r for rows in (*cumulative.values(), *isolated.values(), risk) for r in rows]
    points += [r for b in band for k, r in b.items() if isinstance(r, dict)]
    lane_notes(lanes, cumulative, fp8_min_rows)
    violations = check_guards(max_abs_error(steady), slab["peak_mib"], points, lanes)
    return {
        "simulator": "gaudi2_ds_conc_sim_v5", "scale": SCALE, "fp8_attention_min_rows": fp8_min_rows,
        "phase1_switches": PHASE1_SWITCHES, "live_switch_facts": list(LIVE_SWITCH_FACTS),
        "steady_calibration": steady, "steady_max_abs_err_pct": max_abs_error(steady),
        "wall_calibration": wall, "wall_max_abs_err_pct": max_abs_error(wall),
        "lanes": {n: {"source": x.source, "lever_on": x.ok if n != "L08" else go, "defaulted_keys": x.defaulted, "notes": x.notes}
                  for n, x in lanes.items()},
        "hbm_shared": slab, "cumulative": cumulative, "isolated": isolated, "recommended_stack": recommended,
        "dspine2_in_recommended": go, "dspine2_breakeven": breakeven_accept(cumulative), "band_16c": band,
        "phase1_if_fp8_prefill_as_measured": risk,
        "safety": {"max_power_w": max(r["power_w"] for r in points), "min_free_hbm_gib": min(r["free_hbm_gib"] for r in points)},
        "violations": violations, "pass": not violations,
    }


def lane_metrics(report: Dict[str, Any], passed: int, failed: int) -> Dict[str, Any]:
    """L09.json."""
    def wall(phase: str, chats: int) -> float:
        return round(at(report["cumulative"][PHASE_KEYS[phase]], chats)["wall_tps"], 1)

    band = next(b for b in report["band_16c"] if b["stack"] == PHASE_KEYS["p3a"] and b["ctx"] == 4096)
    return {
        "lane": "L09", "status": "GREEN" if report["pass"] and failed == 0 and passed > 0 else "BLOCKED",
        "calib_max_abs_err_pct": round(report["steady_max_abs_err_pct"], 2),
        "calib_pass": report["steady_max_abs_err_pct"] <= MAX_CALIB_ERR_PCT,
        "hbm_shared_peak_mib": round(report["hbm_shared"]["peak_mib"], 1),
        "min_free_hbm_gib": round(report["safety"]["min_free_hbm_gib"], 2),
        "max_power_w": round(report["safety"]["max_power_w"], 1),
        "p1_4k_4c_wall": wall("p1", 4), "p1_4k_8c_wall": wall("p1", 8),
        "p2_4k_4c_wall": wall("p2", 4), "p2_4k_8c_wall": wall("p2", 8),
        "p3a_4k_4c_wall": wall("p3a", 4), "p3a_4k_8c_wall": wall("p3a", 8), "p3a_4k_12c_wall": wall("p3a", 12),
        "p3a_4k_16c_wall_opt": round(band["optimistic"]["wall_tps"], 1),
        "p3a_4k_16c_wall_cons": round(band[f"act_e_{ACT_E_CONSERVATIVE[-1]:.0f}"]["wall_tps"], 1),
        "tests_passed": passed, "tests_failed": failed,
    }


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|" + " ---: |" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def speeds(r: Dict[str, Any]) -> str:
    return f"{r['steady_tps']:.0f} / {r['wall_tps']:.0f}"


def md_calibration(report: Dict[str, Any]) -> List[str]:
    steady = [[str(r["bucket"]), f"{r['measured_ms']:.2f}", f"{r['predicted_ms']:.2f}", f"{r['error_pct']:+.2f} %"]
              for r in report["steady_calibration"]]
    wall = [[f"{r['ctx'] // 1024}K", str(r["chats"]), f"{r['measured_tps']:.1f}", f"{r['predicted_tps']:.1f}",
             f"{r['error_pct']:+.2f} %"] for r in report["wall_calibration"]]
    return ["## 1. Calibration", "",
            "One constant scales every step. Nothing was tuned for v5: the wall errors moved from v4 because two chats now run "
            "in the 16 row bucket live has, not in 24.", "",
            f"Steady steps against a1.log: max {report['steady_max_abs_err_pct']:.2f} % (hard limit {MAX_CALIB_ERR_PCT} %).", "",
            *table(("Bucket", "Measured ms", "Model ms", "Error"), steady),
            f"Wall tok/s against the W48 live receipt: max {report['wall_max_abs_err_pct']:.2f} %. This one is reported, not a "
            "guard. Nothing at 12 or 16 chats was ever measured, so those columns are extrapolated.", "",
            *table(("Ctx", "Chats", "Measured", "Model", "Error"), wall)]


def md_cumulative(report: Dict[str, Any]) -> List[str]:
    head = ("Stack", *(f"{c}c" for c in CHATS))
    out = ["## 3. Cumulative stack (steady / wall tok/s)", "",
           "Row 6 replaces the tree of row 5 with the DSpine2 drafter; it is not added on top of it.", ""]
    for ctx in CONTEXTS:
        rows = [[name, *(speeds(at(rs, c, ctx)) for c in CHATS)] for name, rs in report["cumulative"].items()]
        out += [f"### {ctx // 1024}K", "", *table(head, rows)]
    steps = [[name, *(f"{at(rs, c)['step_ms']:.2f}" for c in CHATS)] for name, rs in report["cumulative"].items()]
    return out + ["### Step ms at 4K", "", *table(head, steps)]


def md_isolated(report: Dict[str, Any]) -> List[str]:
    live = report["cumulative"][PHASE_KEYS["live"]]
    out = ["## 4. Each lever alone on live ds51 (change of step ms / change of wall tok/s in %)", ""]
    for ctx in CONTEXTS:
        rows = []
        for name, rs in report["isolated"].items():
            cells = [name]
            for c in CHATS:
                base, one = at(live, c, ctx), at(rs, c, ctx)
                cells.append(f"{one['step_ms'] - base['step_ms']:+.2f} / {100 * (one['wall_tps'] / base['wall_tps'] - 1):+.1f}")
            rows.append(cells)
        out += [f"### {ctx // 1024}K", "", *table(("Lever", *(f"{c}c" for c in CHATS)), rows)]
    return out


def md_band(report: Dict[str, Any]) -> List[str]:
    rows = [[b["stack"], f"{b['ctx'] // 1024}K", speeds(b["optimistic"]),
             *(speeds(b[f"act_e_{a:.0f}"]) for a in ACT_E_CONSERVATIVE)] for b in report["band_16c"]]
    act = report["band_16c"][0]["optimistic"]["act_e"]
    return ["## 5. 16 chats by expert spread (steady / wall tok/s)", "",
            f"Optimistic: the spread saturates as in a1.log ({act:.1f} of {EXPERTS_LOCAL} experts a layer and card). "
            "Conservative: unrelated chats, 48 to 55.", "",
            *table(("Stack", "Ctx", f"Optimistic ({act:.0f})", *(f"Conservative ({a:.0f})" for a in ACT_E_CONSERVATIVE)), rows)]


def md_lanes(report: Dict[str, Any]) -> List[str]:
    rows = [[n, x["source"], "on" if x["lever_on"] else "OFF", ", ".join(x["defaulted_keys"]) or "none",
             "; ".join(x["notes"]) or "none"] for n, x in report["lanes"].items()]
    return ["## 6. Lane inputs", "", "A lane JSON holds offline estimates. None of its numbers was measured on a card.", "",
            *table(("Lane", "Source", "Lever", "Keys on default", "Notes"), rows)]


def md_risks(report: Dict[str, Any]) -> List[str]:
    p1, risk = report["cumulative"][PHASE_KEYS["p1"]], report["phase1_if_fp8_prefill_as_measured"]
    cells = [[f"{ctx // 1024}K", *(f"{at(p1, c, ctx)['wall_tps']:.0f} -> {at(risk, c, ctx)['wall_tps']:.0f}" for c in CHATS)]
             for ctx in CONTEXTS]
    d2 = [[f"{r['chats']}c", f"{r['draft_ms']:.2f}", f"{r['step_ms']:.2f}", f"{r['breakeven_accept']:.2f}"]
          for r in report["dspine2_breakeven"]]
    return ["## 7. Phase 1 wall tok/s if FP8 prefill stays as slow as its last coherent card run", "",
            *table(("Ctx", *(f"{c}c" for c in CHATS)), cells),
            "## 8. DSpine2: accepted drafts a verify needed to match Phase 3A at 4K", "",
            f"Measured in W48: {D2_ACCEPT_MEASURED}. In the recommended stack: "
            f"{'yes' if report['dspine2_in_recommended'] else 'no'}.", "",
            *table(("Chats", "Draft ms", "Step ms", "Break-even accept"), d2)]


def render_md(report: Dict[str, Any]) -> str:
    slab, safe = report["hbm_shared"], report["safety"]
    lines = ["# DeepSeek-V4.1-Flash TP4 concurrency simulator v5", "",
             f"- Guards: **{'PASS' if report['pass'] else 'FAIL'}**",
             *(f"  - VIOLATION: {v}" for v in report["violations"]),
             f"- Recommended stack: `{report['recommended_stack']}`",
             f"- Max power {safe['max_power_w']:.1f} W (limit {MAX_POWER_W:.0f}), free HBM {safe['min_free_hbm_gib']:.2f} GiB "
             f"a card (limit {MIN_FREE_HBM_GIB:.0f})",
             f"- hbm_shared peak {slab['peak_mib']:.1f} of {slab['cap_mib']:.0f} MiB: {slab['pinned_hot_mib']:.1f} pinned, "
             f"{slab['cold_working_set_mib']:.1f} cold, {slab['l04_templates_in_slab_mib']:.1f} L04 templates", "",
             *md_calibration(report), "## 2. What live ds51 and the card logs say", "",
             *(f"- {fact}" for fact in report["live_switch_facts"]), "",
             *md_cumulative(report), *md_isolated(report), *md_band(report), *md_lanes(report), *md_risks(report)]
    return "\n".join(lines).rstrip() + "\n"


V4_NAMES = {"live": "live_ds51", "p1": "phase1_lru_fp8_kv_host", "p2": "phase2_cm_ecb_roce_arc",
            "p3a": "phase3a_branched_mtp_tree"}


def md_against_v4(report: Dict[str, Any], v4_json: pathlib.Path) -> List[str]:
    """v4's 4K wall tok/s beside these, when its report is there."""
    try:
        old = json.loads(v4_json.read_text(encoding="utf-8"))["scenarios_4k_14k_40k"]
        new = report["cumulative"]
        rows = [[phase, *(f"{at(old[name], c)['wall_tps']:.0f} -> {at(new[PHASE_KEYS[phase]], c)['wall_tps']:.0f}"
                          for c in CHATS)] for phase, name in V4_NAMES.items()]
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return []
    return ["## 9. 4K wall tok/s: v4 -> v5", "",
            "v4 is higher for these reasons: FP8 attention credited on decode steps that never run it, FP4 KV pages that this "
            "switch set refuses, tight buckets as 7 to 16 % wall speed (the card showed none at 4 chats), 1.26 times the tokens "
            "from a tree of about the same rows, and launch time cut by more than the submits it removes cost. At 12 and 16 "
            "chats v4 also starts from a live baseline without drafts, which is too low.", "",
            *table(("Phase", *(f"{c}c" for c in CHATS)), rows)]


def rounded(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    return [rounded(x) for x in v] if isinstance(v, (list, tuple)) else v


def desks_dir() -> Optional[pathlib.Path]:
    """The desks folder beside or above this file, where the reports of the other simulators are."""
    return next((p / "desks" for p in pathlib.Path(__file__).resolve().parents if (p / "desks").is_dir()), None)


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Piecewise concurrency simulator v5. Exits 1 when a guard fails.")
    p.add_argument("--metrics-dir", type=pathlib.Path, help="folder with L01.json .. L08.json; without it all lanes use defaults")
    p.add_argument("--out-dir", type=pathlib.Path, default=desks_dir(), help="where ds_conc_sim_v5_report.{json,md} go")
    p.add_argument("--fp8-min-rows", type=int, default=FP8_ATTN_MIN_ROWS, help="row gate of FP8 attention in mme_attn.hpp")
    p.add_argument("--l09-out", type=pathlib.Path, help="also write this lane's metrics JSON")
    p.add_argument("--tests-passed", type=int, default=0, help="for --l09-out")
    p.add_argument("--tests-failed", type=int, default=0, help="for --l09-out")
    return p.parse_args(argv)


def write_json(path: pathlib.Path, value: Any) -> None:
    path.write_text(json.dumps(rounded(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(argv: Optional[Sequence[str]] = None, say: Callable[[str], Any] = print) -> int:
    args = parse_args(argv)
    if args.metrics_dir is not None and not args.metrics_dir.is_dir():
        say(f"note: {args.metrics_dir} is no folder, every lane is on its defaults")
    report = build_report(args.metrics_dir, args.fp8_min_rows)
    text = render_md(report)
    if args.out_dir is not None:
        text += "\n".join(["", *md_against_v4(report, args.out_dir / "ds_conc_sim_v4_report.json")]).rstrip("\n") + "\n"
    say(text)
    if args.out_dir is not None:
        write_json(args.out_dir / "ds_conc_sim_v5_report.json", report)
        (args.out_dir / "ds_conc_sim_v5_report.md").write_text(text, encoding="utf-8")
    if args.l09_out is not None:
        write_json(args.l09_out, lane_metrics(report, args.tests_passed, args.tests_failed))
    say(f"GUARDS={'PASS' if report['pass'] else 'FAIL'} STEADY_ERR={report['steady_max_abs_err_pct']:.2f}% "
        f"WALL_ERR={report['wall_max_abs_err_pct']:.2f}% RECOMMENDED={report['recommended_stack']}")
    for v in report["violations"]:
        print(f"GUARD FAILED: {v}", file=sys.stderr)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
