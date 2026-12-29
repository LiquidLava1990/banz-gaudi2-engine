"""Hook points of the 4 card Qwen4 runner's prompt linear attention on the core chunk scan cache pick, lane q4gdn 12-24.

Card session q4p1 (12-24 6:48 PM ET) read every 2,048 row prompt piece's 30 linear attention layers with the one row
at a time recurrence (phases wy_gdn 812 ms, "wy_layers":0, no refusal line): the WY split asked only the main pack
cache (mme_tp4.bzf1, no batched template), the batched chunk templates sit in the pack's mme_tp4_p3.bzf1 that nothing
loaded, and the context's own try (which reads its extra cache) was never reached. With BANZ_CORE_PROMPT_SCAN_CACHE
(off unless 1 or on) the runner loads the pack's second cache into the WY context when no --mme-wy-cache is given and
splits against the cache the context runs with; every prompt piece that falls back is a counted [REFUSAL] line.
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


START = body("(void)moe_mme_ctx.init(card, p3_mme_moe_cache_path", "prefix_cache.configure_from_env();")
PREFILL = body("bool forward_prefill(const std::vector<int32_t>& tokens,", "// [P6-33] Zero tiny")


def test_switch_is_read_once_at_start() -> None:
    assert "banz/core/attention/chunk_scan_cache.hpp" in RUNNER
    assert "prompt_scan_cache_on = banz::core::attention::scan_cache_from_env();" in START
    assert START.find("prompt_scan_cache_on = ") < START.find("(void)wy_ctx.init(prompt_scan_cache_path(pack_dir)"), \
        "the switch is read before the WY context loads its cache"


def test_pack_second_cache_is_the_default_when_on() -> None:
    path = body("std::string prompt_scan_cache_path(const std::string& pack_dir) const {", "}\n")
    assert "if (!prompt_scan_cache_on || !p3_mme_wy_cache_path.empty()) return p3_mme_wy_cache_path;" in path, \
        "off, or a cache named on the command line: the old path"
    assert '"/mme_tp" + std::to_string(geom.tp_size) + "_p3.bzf1"' in path


def test_rank0_prints_what_the_scan_cache_holds() -> None:
    assert START.find("report_prompt_scan_cache(pack_dir);") > START.find("(void)wy_ctx.init("), "after the load"
    report = body("void report_prompt_scan_cache(const std::string& pack_dir) const {", "\n    }\n")
    assert "[SCAN-CACHE]" in report and "geom.rank != 0u" in report
    assert "banz::core::attention::pick_scan_cache(" in report


def test_split_reads_the_cache_the_context_runs_with() -> None:
    cache = body("const ge::MmeDescriptorCache& prompt_scan_split_cache() const {", "}\n")
    assert "prompt_scan_cache_on && wy_ctx.has_extra_cache ? wy_ctx.extra_cache : mme_cache" in cache
    assert "banz_qwen4_p3::split_qwen4_wy_tail(prompt_scan_split_cache(), T," in PREFILL


def test_every_prompt_scan_fallback_is_counted() -> None:
    assert 'banz::core::RefusalLog                prompt_scan_refusals{"prompt chunk scan"};' in RUNNER
    gdn = body("bool ran_wy = false;", "if (levers.fused_gdn_norm_sig && has_hc_pre_fused) {")
    assert "if (!ran_wy) note_prompt_scan_refusal(T, wy_split.use_wy, l);" in gdn
    note = body("void note_prompt_scan_refusal(uint32_t T, bool split_took, uint32_t l) {", "\n    }\n")
    assert "prompt_scan_refusals.note(" in note
    assert "T < levers.wy_min_t" in note, "pieces under the scan's floor take the recurrence by design, no line"


def test_other_phase_splits_out_the_hc_mixes() -> None:
    """q4p1: "other" 91 ms a piece with no split; the hc mixes (pre and post, every layer twice) are timed apart."""
    assert "double pf_hc_ms" in RUNNER
    pre = body("auto do_hc_pre = [&](const HcWeights& hc, bool cinj, bool ndone = false) -> bool {", "return true;")
    assert "const PhaseClock hc_clock{timers.pf_hc_ms};" in pre
    for tag in ("hc_post_na", "hc_post_a", "hc_post_nm", "hc_post_m"):
        at = PREFILL.find(f'"{tag}")) return false;')
        assert at > 0, tag
        line_start = PREFILL.rfind("\n", 0, at)
        assert "const PhaseClock hc_post_clock{timers.pf_hc_ms};" in PREFILL[line_start - 200:at], tag
    assert '\\"other_hc_ms\\":%.2f' in RUNNER and "r0.timers.pf_hc_ms" in RUNNER
