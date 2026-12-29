"""Hook points of the 4 card Qwen4 runner on the common TPC code upload (banz/tpc_code_upload.hpp), lane q4boot 12-24.

Card session kq1b (12-24 4:11 PM) ran banz_qwen4_tp_runner with live's BANZ_TPC_CODE_LOAD=32wait: every decode and
verify chain was refused ("no loader noted a TPC text for this card: its kernels were placed without the common code
upload") because load_tpc_elfs wrote its own HBM arena. The one card runner (reload_tpc_elfs) and DeepSeek's registry
already place their texts through ge::upload_tpc_code_arena; the 4 card loader must too, and every rank thread must be
bound to its own card (ge::TpcCodeOwnerScope, as DeepSeek's rank_loop) so its chains read that card's texts.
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


LOADER = body("bool load_tpc_elfs(", "bool probe_pdma_bf16_add_single(")
WORKERS = body("    void start_crew() {", "    bool all_ranks_w_up_t_ready()")


def test_loader_places_texts_through_the_common_upload() -> None:
    assert "ge::upload_tpc_code_arena(" in LOADER
    assert "ge::tpc_code_upload_setting_from_env()" in LOADER
    assert re.search(r"pad_steps\s*=\s*\*/\s*true", LOADER), "switch off must keep the one zero padded 256 B image"


def test_loader_writes_no_arena_of_its_own() -> None:
    assert "card.alloc_hbm(code_total" not in LOADER
    assert "h2d(code_arena.dev_va" not in LOADER


def test_kernels_point_at_the_placed_texts() -> None:
    assert ".text_va[i]" in LOADER, "each kernel's address must be the text address the upload placed"


def test_every_rank_thread_is_bound_to_its_card() -> None:
    assert WORKERS.count("ge::TpcCodeOwnerScope") >= 2, "rank 0 (main thread) and each worker need the binding"
