# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/banz_unused_parts.py: kernel files no loader names and proven switches no release sets."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_unused_parts as up  # noqa: E402

LOADER = '''// banz_merge_v16 is mentioned in a comment only
static const char* kSoftmax = "banz_softmax";
static const char* kQuad = "banz_softmax_quad";  // gated by BANZ_SOFT4
const char* v = std::getenv("BANZ_SOFT4");
const char* w = std::getenv("BANZ_SLOW_PART");
const char* x = std::getenv("BANZ_ON_ALREADY");
const char* y = std::getenv("BANZ_NO_PROOF");
'''
WEB = (
    "| Id | Finding | Status | Source |\n"
    "| `GW_SOFT4` | BANZ_SOFT4: softmax 4 heads, 30 ms less a piece | SIM EXACT, ESTIMATE | a.md |\r\n"
    "| `GW_SLOW_1` | BANZ_SLOW_PART: 3 ms less | MEASURED | b.md |\r\n"
    "| `GW_SLOW_2` | BANZ_SLOW_PART again on cards | NO GAIN, MEASURED | b.md |\r\n"
    "| `GW_ON` | BANZ_ON_ALREADY: 5 percent faster | MEASURED | c.md |\r\n"
    "| `GW_NOPROOF` | BANZ_NO_PROOF: 9 ms less | idea only | d.md |\r\n"
    "| `GW_UNREAD` | BANZ_NOT_READ: 9 ms less | MEASURED | e.md |\r\n"
)


def _tree(tmp: Path, release: str = "BANZ_ON_ALREADY=1\n") -> dict:
    src = tmp / "src"
    (src / "tools").mkdir(parents=True)
    (src / "tools" / "loader.hpp").write_text(LOADER, encoding="utf-8")
    (src / "tools" / "test_loader.cpp").write_text('const char* t = "banz_only_in_test";\n', encoding="utf-8")
    kern = tmp / "stage" / "tpc_elfs_ds"
    kern.mkdir(parents=True)
    for name in ("banz_softmax", "banz_softmax_quad", "banz_merge", "banz_merge_v16", "banz_only_in_test",
                 "banz_by_path", "banz_by_variant"):
        (kern / f"{name}.o").write_bytes(b"\x7fELF")
    (src / "tools" / "loader2.cpp").write_text('const char* m = "banz_merge";\n', encoding="utf-8")
    rel = tmp / "rc.env"
    rel.write_text(release + 'export BANZ_X_ELF="${BANZ_X_ELF:-/r/tpc/banz_by_path.o}"\n'
                   "BANZ_TPC_VARIANTS=banz_merge:banz_by_variant\n", encoding="utf-8")
    web = tmp / "web.md"
    web.write_bytes(WEB.encode("utf-8"))
    return {"src": src, "kern": kern, "rel": rel, "web": web}


def _lines(t: dict) -> list:
    return up.report(t["src"], [t["kern"]], [t["rel"]], t["web"])


def test_kernel_no_loader_names_is_listed_with_its_base(tmp_path: Path) -> None:
    lines = _lines(_tree(tmp_path))
    assert "kernel tpc_elfs_ds banz_merge_v16 (newer than banz_merge)" in lines


def test_kernel_named_only_in_a_test_is_listed(tmp_path: Path) -> None:
    assert "kernel tpc_elfs_ds banz_only_in_test" in _lines(_tree(tmp_path))


def test_kernel_named_by_loader_path_or_variant_is_not_listed(tmp_path: Path) -> None:
    names = {line.split()[2] for line in _lines(_tree(tmp_path)) if line.startswith("kernel ")}
    assert names == {"banz_merge_v16", "banz_only_in_test"}


def test_switch_with_gain_row_and_no_release_is_listed(tmp_path: Path) -> None:
    assert "switch BANZ_SOFT4 GW_SOFT4" in _lines(_tree(tmp_path))


def test_switch_set_to_off_counts_as_unset(tmp_path: Path) -> None:
    lines = _lines(_tree(tmp_path, release="BANZ_ON_ALREADY=0\n"))
    assert "switch BANZ_ON_ALREADY GW_ON" in lines


def test_switch_set_on_newest_negative_unread_or_unproven_is_not_listed(tmp_path: Path) -> None:
    names = {line.split()[1] for line in _lines(_tree(tmp_path)) if line.startswith("switch ")}
    assert names == {"BANZ_SOFT4"}


def test_env_values_take_the_default_of_a_shell_fallback(tmp_path: Path) -> None:
    rel = tmp_path / "a.env"
    rel.write_text('export BANZ_A="${BANZ_A:-7}"\nBANZ_B=x # note\n# BANZ_C=1\n', encoding="utf-8")
    assert up.read_env([rel]) == {"BANZ_A": "7", "BANZ_B": "x"}


def test_judged_names_are_left_out(tmp_path: Path) -> None:
    t = _tree(tmp_path)
    judged = tmp_path / "judged.txt"
    judged.write_text("# name reason\nbanz_only_in_test test kernel\nBANZ_SOFT4 measured slower on cards\n",
                      encoding="utf-8")
    assert up.read_judged(judged) == {"banz_only_in_test", "BANZ_SOFT4"}
    lines = up.report(t["src"], [t["kern"]], [t["rel"]], t["web"], up.read_judged(judged))
    assert lines == ["kernel tpc_elfs_ds banz_merge_v16 (newer than banz_merge)"]


def test_main_exits_1_on_findings_and_0_when_clean(tmp_path: Path, capsys) -> None:
    t = _tree(tmp_path)
    args = ["--src", str(t["src"]), "--kernels", str(t["kern"]), "--release", str(t["rel"]), "--web", str(t["web"])]
    assert up.main(args) == 1
    assert "switch BANZ_SOFT4 GW_SOFT4" in capsys.readouterr().out
    for f in t["kern"].iterdir():
        f.unlink()
    t["web"].write_bytes(b"| Id | Finding | Status | Source |\n")
    assert up.main(args) == 0
