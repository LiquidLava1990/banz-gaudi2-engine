"""Qwen4 scheduled kernel builds (speed4 kernels lane, 2026-12-22). Each is a runner variant of a live kernel with
the same launch ABI and output bytes (TPC simulator proof in the lane RESULT): it includes the live kernel and runs
the live body for every mode and layout it does not schedule. The runner loads it into the live slot only when its
default-off flag is on, ahead of the live build, which stays the fallback; with the flag off the runner never opens
the new ELF.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as forge  # noqa: E402
import banz_launch_abi as abi  # noqa: E402

ROOT = TOOLS_DIR.parent
KERNEL_DIR = ROOT / "kernels" / "src"
RUNNER = TOOLS_DIR / "banz_qwen4_runner.cpp"
LAYOUTS = ROOT / "engine" / "src" / "kernel_arg_layouts.inc"
VARIANT_LOADER = "auto add_variant_if = [&](const char* flag,"


@dataclass(frozen=True)
class PipeKernel:
    live: str
    pipe: str
    slot: str
    flag: str
    signature: tuple[int, int]
    live_main: str


PIPES = [
    PipeKernel("banz_qwen4_splitkv_int4_bf16", "banz_qwen4_splitkv_int4_pipe_bf16", "k_splitkv_int4_24tpc",
               "BANZ_QWEN4_SKV_PIPE", (12, 7), "q4skv_live_main"),
    PipeKernel("banz_qwen4_qsa_sparse_idx_bf16", "banz_qwen4_qsa_sparse_idx_pipe_bf16", "k_qsa_sparse_idx",
               "BANZ_QWEN4_IDX_PIPE", (13, 9), "qsa_live_main"),
]


def runner_lines() -> list[str]:
    return RUNNER.read_text(encoding="utf-8", errors="replace").splitlines()


def statement_from(lines: list[str], i: int) -> str:
    """The C++ statement that starts on line i (a call may wrap over a few lines)."""
    text = ""
    for line in lines[i:i + 4]:
        text += " " + line
        if ";" in line:
            break
    return text.split(";", 1)[0]


def slot_load_lines(lines: list[str], slot: str, stem: str) -> list[int]:
    """Line indexes of the statements that load <stem>.o into <slot>."""
    return [i for i, line in enumerate(lines)
            if f"&{slot}," in line and f'"{stem}.o"' in statement_from(lines, i)]


def layout_args(name: str) -> str:
    text = LAYOUTS.read_text(encoding="utf-8", errors="replace")
    match = re.search(r'\{"' + re.escape(name) + r'",\s*"[^"]*",\s*"[^"]*",\s*"([^"]*)"\}', text)
    assert match, f"{name} has no row in {LAYOUTS.name}; run banz_gen_kernel_layouts"
    return match.group(1)


@pytest.mark.parametrize("k", PIPES, ids=[p.pipe for p in PIPES])
def test_pipe_kernel_takes_the_live_signature(k: PipeKernel) -> None:
    live = abi.kernel_signature(k.live, [KERNEL_DIR])
    pipe = abi.kernel_signature(k.pipe, [KERNEL_DIR])
    assert live is not None and pipe is not None
    assert (pipe.tensors, pipe.scalars) == (live.tensors, live.scalars) == k.signature


@pytest.mark.parametrize("k", PIPES, ids=[p.pipe for p in PIPES])
def test_runner_loads_pipe_only_behind_its_flag_and_before_live(k: PipeKernel) -> None:
    lines = runner_lines()
    pipe_at, live_at = slot_load_lines(lines, k.slot, k.pipe), slot_load_lines(lines, k.slot, k.live)
    assert len(pipe_at) == 1, "the scheduled build is loaded in exactly one place"
    assert len(live_at) == 1, "the live build stays loaded as the fallback"
    call = " ".join(lines[pipe_at[0]].split())
    assert call.startswith(f'add_variant_if("{k.flag}", &{k.slot}, "{k.pipe}.o"'), "loaded only through its flag"
    assert pipe_at[0] < live_at[0], "add_opt keeps the first ELF found, so the flag-on load must come first"


def test_variant_loader_is_default_off() -> None:
    text = RUNNER.read_text(encoding="utf-8", errors="replace")
    assert text.count(VARIANT_LOADER) == 1
    body = text.split(VARIANT_LOADER, 1)[1].split("};", 1)[0]
    assert "if (banz_qwen4_p3::read_bool_env_flag(flag, false)) add_opt_multi(dst, \"\", fname, nm, fl);" in body


@pytest.mark.parametrize("k", PIPES, ids=[p.pipe for p in PIPES])
def test_layout_row_matches_live(k: PipeKernel) -> None:
    assert layout_args(k.pipe) == layout_args(k.live)


@pytest.mark.parametrize("k", PIPES, ids=[p.pipe for p in PIPES])
def test_pipe_kernel_falls_back_to_the_live_body(k: PipeKernel) -> None:
    src = (KERNEL_DIR / f"{k.pipe}.c").read_text(encoding="utf-8", errors="replace")
    assert f'#include "{k.live}.c"' in src
    assert f"#define main {k.live_main}" in src
    assert f"{k.live_main}(" in src.split("void main(", 1)[1], "other modes and layouts run the live body"


@pytest.mark.parametrize("k", PIPES, ids=[p.pipe for p in PIPES])
def test_forge_lists_pipe_as_a_runner_variant_of_live(k: PipeKernel) -> None:
    parent, description = forge.RUNNER_VARIANT_KERNELS[f"{k.pipe}.c"]
    assert parent == f"{k.live}.c"
    assert k.flag in description
