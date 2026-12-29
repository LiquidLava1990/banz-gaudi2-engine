"""Hook points of the 4 card Qwen4 runner's prompt pieces on the core template rule, lane q4prompt 12-24.

Card session q4b1 (12-24 5:09 PM) read every 2,048 row prompt piece on the vector units, each fallback printed once:
"[P3-MOE-MME] ... missing gate_up MME template M=128" (the expert template bank read only the pack cache) and
"[P5-FLASH-ATTN] ... no cached BF16 flash tile fits SRAM window" (the 4 card pack holds no flash tile of 4 query heads
a key head). The runner now (1) lets the expert bank build through the core rule (BANZ_CORE_MME_BUILD_ON_MISS),
(2) fills the flash tile picker's cache through core fill_flash_tiles at start, and (3) notes every prompt fallback in
a core RefusalLog (one line per reason and layer, then counted), so no fallback is silent or printed once only.
"""
from __future__ import annotations

import re
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
RUNNER = (TOOLS_DIR / "banz_qwen4_tp_runner.cpp").read_text(encoding="utf-8", errors="replace")


def body(start: str, end: str) -> str:
    begin = RUNNER.find(start)
    assert begin >= 0, f"{start!r} not found in banz_qwen4_tp_runner.cpp"
    stop = RUNNER.find(end, begin)
    assert stop > begin, f"{end!r} not found after {start!r}"
    return RUNNER[begin:stop]


START = body("(void)moe_mme_ctx.init(card, p3_mme_moe_cache_path", "prefix_cache.configure_from_env();")
PREFILL = body("bool forward_prefill(const std::vector<int32_t>& tokens,", "// [P6-33] Zero tiny")


def test_expert_bank_builds_through_the_core_rule() -> None:
    assert "moe_mme_ctx.bank.build_on_miss = banz::core::mme::build_on_miss_from_env();" in START


def test_flash_tiles_filled_through_the_core_rule() -> None:
    assert START.find("fill_prompt_flash_tiles();") > START.find("flash_attn_ctx.init(flash_cp"), "fill after init"
    fill = body("void fill_prompt_flash_tiles()", "bool sync_mme(")
    assert "banz::core::attention::fill_flash_tiles(" in fill
    assert "flash_attn_ctx.extra_cache" in fill
    assert "flash_attn_ctx.has_extra_cache = true" in fill
    assert "banz::core::mme::build_on_miss_from_env()" in fill
    assert "[FLASH-TILES]" in fill, "rank 0 prints what the fill kept, copied, built and left missing"


def test_prompt_moe_fallback_is_counted() -> None:
    assert "banz::core::RefusalLog" in RUNNER
    assert "note_prompt_moe_refusal(l)" in PREFILL, "a prompt piece's expert fallback is noted per layer"


def test_prompt_attention_fallback_is_counted() -> None:
    assert "prompt_attn_refusals.note(" in PREFILL, "a prompt piece's attention fallback is noted per layer"


def test_flash_context_keeps_its_reason() -> None:
    helpers = (TOOLS_DIR / "banz_qwen4_p3_helpers.hpp").read_text(encoding="utf-8", errors="replace")
    assert re.search(r"auto warn_fc = \[&\]\(const std::string& why\) -> bool \{\s*last_refusal = why;", helpers), \
        "the flash context keeps the reason of every refusal, not the first only"


def _between(text: str, start: str, end: str) -> str:
    begin = text.find(start)
    assert begin >= 0, f"{start!r} not found"
    stop = text.find(end, begin)
    assert stop > begin, f"{end!r} not found after {start!r}"
    return text[begin:stop]


def test_op_run_switch_is_read_once_and_off_by_default() -> None:
    assert "banz/core/chain/op_run.hpp" in RUNNER
    assert "prompt_ops_on = banz::core::chain::op_run_from_env();" in START


def test_sync_launches_join_an_open_run() -> None:
    tpc = body("bool sync_tpc(const ge::TpcLaunchParams& p, const char* nm) {", "bool load_tpc_elfs(")
    mme = body("bool sync_mme(uint32_t m, uint32_t k, uint32_t n,", "bool sync_tpc(")
    assert "prompt_ops.open()" in tpc and "prompt_ops.add_tpc(p, prompt_ops_send, &err)" in tpc
    assert "prompt_ops.open()" in mme and "prompt_ops.add_mme(tmpl, a, b, c, prompt_ops_send, &err)" in mme


def test_runs_close_before_every_host_step() -> None:
    assert "PromptOpRunGuard op_run_guard{prompt_ops};" in PREFILL, "a failed piece drops its run (no stale ops)"
    gdn = _between(PREFILL, "if (!lw.is_qsa) {", "bool ran_wy = false;")
    assert "begin_prompt_ops" not in gdn
    assert "if (!end_prompt_ops(\"gdn_pre\")) return false;\n                // [P6-04] Parallel WY" in gdn, \
        "closed right before the WY context"
    qsa = _between(PREFILL, "const uint32_t qs = banz::qwen4::kLayerMix.index(l);", "uint64_t pf_idx_va = 0ULL;")
    assert "if (!end_prompt_ops(\"qsa_pre\")) return false;" in qsa, "closed before the indexer and attention"
    router = _between(PREFILL, "if (!mix_here && !do_hc_pre(lw.mlp_hc, true, pf_mnd)) return false;", "const double t_pf_moe0")
    assert "if (!end_prompt_ops(\"router\")) return false;" in router, "closed before the router read and experts"
    shared = _between(PREFILL, "lw.sh_gate_up, s_sh_gu", "            const bool can_pf_fn = (l + 1u != kPleLayerIdx)")
    assert "if (!end_prompt_ops(\"shared\")) return false;" in shared, "closed before the exchange"
    assert PREFILL.count("begin_prompt_ops(T, hook);") == 4, "after the embed, the attention exchange, the experts, " \
                                                             "and the expert exchange"
    tail = _between(PREFILL, "for (uint32_t l = 0; l < kNumLayers; ++l) {", "if (compute_logits) {")
    assert "if (!end_prompt_ops(\"layers\")) return false;" in tail, "closed after the last layer"
