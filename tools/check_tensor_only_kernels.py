#!/usr/bin/env python3
"""Tensor only kernels: which TPC kernel sources touch card memory only through their tensors.

  check_tensor_only_kernels.py [--root TREE] [--runner FILE]   exit 1 when an entry of the runner's kTensorOnlyKernels
                                                               list has no source in kernels/src or fails the scan
  check_tensor_only_kernels.py [--root TREE] --scan            print every kernels/src source that passes

A kernel passes when, comments removed, every global load or store takes gen_addr(...) on a kernel tensor directly,
no __global__ pointer is declared or cast (no raw address from a scalar argument, no pointer walk), and no tensor
address is read or swapped (set_addr, get_addr, tensor address calls). Tensor loads and stores (ld_tnsr, st_tnsr)
stay inside their tensor's shape. The step chain's dependency order trusts the footprint of a passing kernel only;
every other launch waits on everything before it. Stdlib only; run with python3 -I.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

RUNNER = "tools/banz_qwen4_tp_runner.cpp"
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
GLOBAL_ACCESS = re.compile(r"\b\w*_(?:ld|st)_g\s*\(")
ADDRESS_CALLS = re.compile(r"\b(?:set_addr|get_addr|\w*tensor_addr\w*)\s*\(")
LIST = re.compile(r"kTensorOnlyKernels\[\]\s*=\s*\{(.*?)\};", re.S)


def problems(source: str) -> list:
    """Why a kernel source is not tensor only; empty when it is."""
    text = COMMENT.sub(" ", source)
    found = []
    if "__global__" in text:
        found.append("declares or casts a __global__ pointer")
    if ADDRESS_CALLS.search(text):
        found.append("reads or swaps a tensor address")
    for m in GLOBAL_ACCESS.finditer(text):
        if not text[m.end():].lstrip().startswith("gen_addr("):
            line = text.count("\n", 0, m.start()) + 1
            found.append(f"global access without gen_addr at line {line}")
    return found


def source_of(root: pathlib.Path, name: str) -> pathlib.Path:
    return root / "kernels" / "src" / f"{name}.c"


def check_list(root: pathlib.Path, names: list) -> list:
    bad = []
    for name in names:
        src = source_of(root, name)
        if not src.is_file():
            bad.append(f"{name}: no source in kernels/src")
            continue
        why = problems(src.read_text(encoding="utf-8", errors="replace"))
        if why:
            bad.append(f"{name}: {'; '.join(why)}")
    return bad


def runner_list(text: str) -> list:
    m = LIST.search(text)
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def main(argv: list) -> int:
    p = argparse.ArgumentParser(prog="check_tensor_only_kernels.py")
    p.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    p.add_argument("--runner", default=RUNNER)
    p.add_argument("--scan", action="store_true")
    a = p.parse_args(argv)
    if a.scan:
        for src in sorted((a.root / "kernels" / "src").glob("*.c")):
            if not problems(src.read_text(encoding="utf-8", errors="replace")):
                print(src.stem)
        return 0
    names = runner_list((a.root / a.runner).read_text(encoding="utf-8"))
    bad = check_list(a.root, names)
    for b in bad:
        print(f"NOT TENSOR ONLY: {b}")
    print(f"{len(names)} listed kernels, {len(bad)} problem(s)")
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
