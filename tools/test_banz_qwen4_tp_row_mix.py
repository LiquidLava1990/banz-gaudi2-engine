"""Hook points of the 4 card Qwen4 runner's prompt hc mixes on the core row mix of a sum, lane q4mix 12-24.

The hc post and the next pre mix of every prompt sum are the same work on every card (about 42 ms of a 2,048 row
piece on 4 cards, q4p1 other 91.45 to 49.01 ms with the op run). With BANZ_CORE_SUM_ROW_MIX (off unless 1 or on) the
deterministic sum's reduce hook mixes each card's own rows between the reduce-scatter and all-gather halves, so the
gather carries mixed rows: every card mixes a quarter, no exchange is added. The stream stays whole until PLE (layer 1)
has read it; a sum that leaves the hook fails closed on every rank.
"""
from __future__ import annotations

from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
RUNNER = (TOOLS_DIR / "banz_qwen4_tp_runner.cpp").read_text(encoding="utf-8", errors="replace")


def body(start: str, end: str) -> str:
    begin = RUNNER.find(start)
    assert begin >= 0, f"{start!r} not found in banz_qwen4_tp_runner.cpp"
    stop = RUNNER.find(end, begin)
    assert stop > begin, f"{end!r} not found after {start!r}"
    return RUNNER[begin:stop]


PREFILL = body("bool forward_prefill(const std::vector<int32_t>& tokens,", "// [P6-33] Zero tiny")
HOOK = body("comm.roce_coll->set_deterministic_reduce_hook(", "/*self_copy_fn=*/{}")
PLAN = body("bool row_mix_plan(uint32_t T) noexcept {", "\n    }\n")
MIX = body("bool row_mix_rows(const banz::DeterministicReduceDesc& d, std::string* err) noexcept {", "\n    }\n")
SUM = body("bool row_mix_sum(uint32_t T, const HcWeights& pre, uint64_t post_gamma, bool cinj) noexcept {", "\n    }\n")


def test_switch_read_once_from_the_core() -> None:
    assert '#include "banz/core/sum_row_mix.hpp"' in RUNNER
    assert RUNNER.count("row_mix_on = banz::core::sum_row_mix_on();") == 1


def test_reduce_hook_mixes_only_when_armed_after_the_reduce() -> None:
    red = HOOK.find('rk.sync_tpc(tp_p, "roce_det_red")')
    mix = HOOK.find("if (rk.row_mix_site.armed && !rk.row_mix_rows(desc, rerr)) return false;")
    assert red >= 0 and mix > red, "the mix runs after the reduce kernel, inside the hook, only when armed"


def test_plan_takes_the_sum_own_cut_and_path() -> None:
    assert "comm->det_hook_route(" in PLAN, "only a sum through the deterministic reduce hook"
    assert "banz::resolve_deterministic_ar_algo(" in PLAN and "FullMeshScatterGather" in PLAN, \
        "a full mesh sum reduces every row on every card: no split"
    assert "rx_slot_bytes()" in PLAN, "one chunk only"
    assert "banz::compute_deterministic_ar_shards(" in PLAN and "banz::core::plan_row_mix(" in PLAN
    assert "effective_m_bucket(p.spans[k].rows) != p.spans[k].rows" in PLAN, "MME rows exactly a card's rows"


def test_mix_mirrors_the_whole_piece_launches() -> None:
    order = ["p_hc_post_norm_fused(s.post_gamma, h)", "p_hc_post(h)", "p_grouped_rmsnorm(h.h, s.pre->hc_norm",
             "s.pre->w_down, h.hc_dn", "p_hc_silu(h)", "s.pre->w_up, h.hc_up", "p_hc_gmean(h)", "s.pre->w_inj, h.inj"]
    at = [MIX.find(x) for x in order]
    assert all(a >= 0 for a in at), dict(zip(order, at))
    assert at == sorted(at), "post, norm, down, silu, up, gated mean, inject: the do_hc_pre order"
    assert "banz::core::shard_rows(d.global_elem_offset, d.numel, kHidden)" in MIX
    assert "hc_rows_at(sp.first, sp.rows, d.dst_hbm_va)" in MIX, "mixed rows go to the sum output: the gather carries them"


def test_sum_fails_closed_and_takes_the_gathered_rows() -> None:
    assert "banz::core::row_mix_covered(" in SUM
    assert "copy_dev_bf16_sync(s_mixed, s_sub_out" in SUM
    assert SUM.find("row_mix_site.armed = false;") > SUM.find("do_allreduce_sub_out(T, &timers)")


def test_layer_loop_sites() -> None:
    assert "const bool pf_row_mix = T > 1u && !(hook && hook->active) && row_mix_plan(T);" in PREFILL
    assert "const bool mix_here = pf_row_mix && l >= kPleLayerIdx;" in PREFILL, "the stream is whole until PLE read it"
    assert PREFILL.count("row_mix_sum(T, lw.mlp_hc,") == 2, "both attention part sums (linear and full attention)"
    assert "if (!pf_pre_done && !do_hc_pre(lw.attn_hc, true, pf_ndone)) return false;" in PREFILL
    assert "if (!mix_here && !do_hc_pre(lw.mlp_hc, true, pf_mnd)) return false;" in PREFILL
    assert "const HcWeights& next = last ? final_hc : layers[l + 1u].attn_hc;" in PREFILL
    assert "if (pf_pre_done) {" in PREFILL and "last_va = s_mixed + uint64_t(T - 1u) * kHidden * 2ULL;" in PREFILL


def test_bench_reports_the_mix_and_checks_gathered_rows() -> None:
    assert '\\"row_mix_ms\\":%.2f,\\"row_mix_sums\\":%u,' in RUNNER
    assert "verify_ranks_bit_exact(tag.c_str(), check_rows, ranks[0]->timers.pf_row_mix_sums > 0u)" in RUNNER, \
        "a row split piece compares the gathered mixed rows, not the row split stream"
