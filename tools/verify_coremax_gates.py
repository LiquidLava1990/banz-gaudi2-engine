#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-command CPU gate runner for CoreMAX."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import time
from typing import NamedTuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DESK_DIR = TOOLS_DIR / "desk"
GUARDS_INCLUDES = REPO_ROOT / "guards" / "core_tools_includes.txt"

_RAN_TESTS_RE = re.compile(r"Ran\s+(\d+)\s+test")


class GateResult(NamedTuple):
    name: str
    passed: bool
    elapsed_s: float
    detail: str


def _suite_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = f"{TOOLS_DIR}{os.pathsep}{DESK_DIR}"
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{extra}{os.pathsep}{prev}" if prev else extra
    return env


def _last_summary_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if not lines:
        return "no output"
    m = _RAN_TESTS_RE.search(output)
    if m:
        status = lines[-1]
        return f"{m.group(1)} tests ({status})"
    return lines[-1][:110]


def _run_cmd(name: str, cmd: list[str], use_suite_env: bool = False) -> GateResult:
    t0 = time.monotonic()
    env = _suite_env() if use_suite_env else dict(os.environ)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    ok = proc.returncode == 0
    detail = _last_summary_line(combined) if ok else f"rc={proc.returncode}: {_last_summary_line(combined)}"
    return GateResult(name=name, passed=ok, elapsed_s=elapsed, detail=detail)


def _check_core_tools_includes() -> GateResult:
    t0 = time.monotonic()
    if not GUARDS_INCLUDES.is_file():
        return GateResult(
            name="guards/core_tools_includes.txt",
            passed=False,
            elapsed_s=time.monotonic() - t0,
            detail="missing guard file",
        )
    active = [
        ln.strip()
        for ln in GUARDS_INCLUDES.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    elapsed = time.monotonic() - t0
    if active:
        return GateResult(
            name="guards/core_tools_includes.txt",
            passed=False,
            elapsed_s=elapsed,
            detail=f"{len(active)} active line(s) remaining",
        )
    return GateResult(
        name="guards/core_tools_includes.txt",
        passed=True,
        elapsed_s=elapsed,
        detail="0 active lines",
    )


def run_all_gates() -> list[GateResult]:
    py = sys.executable
    gates: list[GateResult] = [
        _run_cmd("tools/lever_register.py check", [py, "-I", str(TOOLS_DIR / "lever_register.py"), "check"]),
        _run_cmd("tools/check_model_names.py", [py, "-I", str(TOOLS_DIR / "check_model_names.py")]),
        _check_core_tools_includes(),
        _run_cmd(
            "tools/test_lever_register.py",
            [py, "-m", "unittest", "tools/test_lever_register.py"],
            use_suite_env=True,
        ),
        _run_cmd(
            "tools/test_check_model_names.py",
            [py, "-m", "unittest", "tools/test_check_model_names.py"],
            use_suite_env=True,
        ),
    ]
    for rel in (
        "tests/test_banz_core_floor_board.py",
        "tests/test_banz_core_desks.py",
        "tests/test_banz_forge_foundry_join.py",
        "tests/test_banz_codegen_spans.py",
        "tests/test_silicon_gates.py",
    ):
        gates.append(
            _run_cmd(
                rel,
                [py, "-m", "unittest", rel],
                use_suite_env=True,
            )
        )
    return gates


def format_summary(results: list[GateResult]) -> str:
    name_w = max(len("Gate"), max(len(r.name) for r in results))
    lines = [
        f"{'Gate':<{name_w}}  Status  Time    Detail",
        f"{'-' * name_w}  ------  ------  ------",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"{r.name:<{name_w}}  {status:<6}  {r.elapsed_s:5.2f}s  {r.detail}")
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    total_s = sum(r.elapsed_s for r in results)
    overall = "PASS" if passed == total else "FAIL"
    lines.append(f"{'-' * name_w}  ------  ------  ------")
    lines.append(f"{'TOTAL':<{name_w}}  {overall:<6}  {total_s:5.2f}s  {passed}/{total} gates passed")
    return "\n".join(lines)


def main() -> int:
    results = run_all_gates()
    print(format_summary(results))
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
