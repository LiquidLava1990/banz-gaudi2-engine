"""Wiring of the common gather attention kernels into the Qwen4 runner: BANZ_ATTN_GATHER picks one ahead of the live
split-KV build, off by default, and the runner starts no launch with it that the kernel does not cover."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as forge  # noqa: E402
import banz_launch_abi as abi  # noqa: E402

ROOT = TOOLS_DIR.parent
KERNEL_DIR = ROOT / "kernels" / "src"
RUNNER = (TOOLS_DIR / "banz_qwen4_runner.cpp").read_text(encoding="utf-8", errors="replace")
LAYOUTS = (ROOT / "engine" / "src" / "kernel_arg_layouts.inc").read_text(encoding="utf-8", errors="replace")
LIVE = "banz_qwen4_splitkv_int4_bf16"
KERNELS = ("banz_attn_gather_int4_bf16", "banz_attn_gather_block_int4_bf16")


def layout_args(name: str) -> str:
    match = re.search(r'\{"' + name + r'",\s*"[^"]*",\s*"[^"]*",\s*"([^"]*)"\}', LAYOUTS)
    assert match, f"{name} has no row in kernel_arg_layouts.inc; run banz_gen_kernel_layouts"
    return match.group(1)


@pytest.mark.parametrize("name", KERNELS)
def test_layout_row_matches_live(name: str) -> None:
    assert layout_args(name) == layout_args(LIVE)


@pytest.mark.parametrize("name", KERNELS)
def test_forge_lists_kernel_as_a_runner_variant(name: str) -> None:
    parent, description = forge.RUNNER_VARIANT_KERNELS[f"{name}.c"]
    assert parent == f"{LIVE}.c"
    assert "BANZ_ATTN_GATHER" in description


def test_signature_is_the_live_one() -> None:
    live, gather = (abi.kernel_signature(n, [KERNEL_DIR]) for n in (LIVE, KERNELS[0]))
    assert live is not None and gather is not None
    assert (gather.tensors, gather.scalars) == (live.tensors, live.scalars)


def test_loader_runs_before_every_split_kv_build() -> None:
    call = RUNNER.index("load_attn_gather();")
    first = RUNNER.index('"banz_qwen4_splitkv_int4_pipe_bf16.o"')
    assert call < first, "add_opt keeps the first ELF found"
    assert RUNNER.count("attn_gather_form_from_env()") == 1


def test_every_user_of_the_slot_asks_the_launch_rules() -> None:
    assert "kb.splitkv_int4           = attn_gather_fits() ? to_ke(k_splitkv_int4_24tpc)" in RUNNER
    step = RUNNER.split("const bool use_splitkv_int4_24tpc =", 1)[1].split(";", 1)[0]
    assert "attn_gather_fits()" in step
