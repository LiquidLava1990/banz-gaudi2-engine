"""`banz_unified_runner --engine-compile-json`: the engine compile front (ModelGraphSpec + LayerGraph::compile) as one
JSON document per spec, the entry point the forge `run` and the per-model plan-compile tests call (plan dsv41-tp4 4a,
E2). Exit 0 compile passed, 1 compile gate failed (JSON still printed), 2 spec unreadable or usage."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

import unified_runner_bin

TOOLS_DIR = Path(__file__).resolve().parent
MODELS_DIR = TOOLS_DIR.parent / "models"
RUNNER_BIN = unified_runner_bin.find(TOOLS_DIR.parent)
SCRATCH_DIR = Path(os.environ.get("BANZ_TEST_SCRATCH", "/opt/banz-work"))


def test_the_build_makes_the_runner_in_its_build_folder_with_the_runner_flags() -> None:
    """The spec runner is what the forge starts for a model without its own runner (banz_forge._unified_runner_cmd_args)
    and what banz_card_gap reads. It is built in the build folder (two build folders never share one binary, a read
    only tree builds) with the flags of the other runners."""
    cmake = (TOOLS_DIR.parent / "CMakeLists.txt").read_text(encoding="utf-8")
    block = cmake[cmake.index("add_executable(banz_unified_runner tools/banz_unified_runner.cpp)"):]
    block = block[:block.index("\n\n")]
    assert "RUNTIME_OUTPUT_DIRECTORY" not in block and "CMAKE_CURRENT_SOURCE_DIR" not in block
    assert "-O2 -march=native -Wall -Wextra -Werror" in block and "-Wno-maybe-uninitialized" in block


def test_tests_find_the_runner_in_the_build_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    import unified_runner_bin
    monkeypatch.delenv("BANZ_UNIFIED_RUNNER_BIN", raising=False)
    assert not unified_runner_bin.find(tmp_path).is_file()  # nothing built: a path that names where to build
    for folder in ("linux-x86_64", "debug"):
        (tmp_path / "build" / folder).mkdir(parents=True)
        (tmp_path / "build" / folder / "banz_unified_runner").write_bytes(b"")
        time.sleep(0.02)
    assert unified_runner_bin.find(tmp_path) == tmp_path / "build" / "debug" / "banz_unified_runner"  # the newest
    monkeypatch.setenv("BANZ_UNIFIED_RUNNER_BIN", "/x/runner")
    assert unified_runner_bin.find(tmp_path) == Path("/x/runner")
    old_default = '"bin" / ' + '"banz_unified_runner"'  # in two parts, so this file does not match itself
    for name in ("test_banz_unified_runner.py", "test_banz_unified_runner_engine_compile.py",
                 "test_banz_forge_layouts.py"):
        text = (TOOLS_DIR / name).read_text(encoding="utf-8")
        assert old_default not in text and "unified_runner_bin.find(" in text, name


def _run(args: List[str]) -> Tuple[int, Dict[str, Any]]:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    proc = subprocess.run([str(RUNNER_BIN), "--engine-compile-json", *args], capture_output=True, text=True, check=False)
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        pytest.fail(f"stdout is not one JSON document ({exc}); rc={proc.returncode} stderr={proc.stderr[:400]}")
    return proc.returncode, doc


def test_a_rope_the_kernels_cannot_turn_is_a_gate_fail() -> None:
    """Its own runner turns these heads; the graph's rope kernel would turn other values, so the compile refuses."""
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "qwen4_35b_a3b.json"), "--tp", "1"])
    assert rc == 1 and len(doc["errors"]) == 1 and "rope.rotary_dim: 64 of 256" in doc["errors"][0], doc["errors"]


def test_glm53_tp4_compiles_and_reports_every_section() -> None:
    spec = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "glm53_flash.json"), "--tp", "4"])
    assert rc == 0, doc.get("errors")
    assert doc["schema"] == "banz.engine_compile.v1"
    assert doc["ok"] is True and doc["tp"] == 4 and doc["rank"] == 0
    for key in ("errors", "unhandled_spec_keys", "referenced_kernels", "missing_kernels", "required_mme_shapes"):
        assert isinstance(doc[key], list), key
    assert doc["hbm"]["fits"] is True and doc["hbm"]["total_bytes"] > 0
    assert doc["ops"]["layers"] == spec["architecture"]["num_hidden_layers"] and doc["ops"]["by_kind"]["OpAttention"] > 0


def test_unsupported_tp_is_a_gate_fail_with_errors() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "qwen4_35b_a3b.json"), "--tp", "3"])
    assert rc == 1
    assert doc["ok"] is False
    assert any("world_size" in e for e in doc["errors"]), doc["errors"]


def test_unreadable_spec_exits_2_with_ok_false() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "no_such_spec.json")])
    assert rc == 2
    assert doc["ok"] is False and doc["errors"]


def test_strict_spec_refuses_a_key_the_engine_does_not_read() -> None:
    spec = json.loads((MODELS_DIR / "glm53_flash.json").read_text(encoding="utf-8"))
    spec["dimensions"]["compress_ratios"] = [0, 2]
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    path = SCRATCH_DIR / "glm53_with_compress_ratios.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    rc_plan, plan = _run(["--model-spec", str(path), "--tp", "4"])
    assert rc_plan == 0 and "dimensions.compress_ratios" in plan["unhandled_spec_keys"]
    rc_strict, strict = _run(["--model-spec", str(path), "--tp", "4", "--strict-spec"])
    assert rc_strict == 1 and strict["strict_spec"] is True
    assert any("dimensions.compress_ratios" in e for e in strict["errors"]), strict["errors"]


def test_rank_and_rows_reach_the_compile() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "glm53_flash.json"), "--tp", "4", "--rank", "3", "--rows", "16"])
    assert rc == 0, doc.get("errors")
    assert doc["tp"] == 4 and doc["rank"] == 3


@pytest.mark.parametrize("flag,value", [
    ("--tp", "4294967297"), ("--rank", "4294967296"), ("--tp", "-1"), ("--tp", "4x"), ("--tp", "+4"), ("--tp", " 4"),
    ("--rows", "0x10"), ("--context-len", ""), ("--max-seqs", "99999999999999999999"), ("--dp", "1.5")])
def test_unsigned_flags_take_whole_32_bit_tokens_or_exit_2(flag: str, value: str) -> None:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    args = ["--engine-compile-json", "--model-spec", str(MODELS_DIR / "glm53_flash.json"), "--tp", "4", flag, value]
    proc = subprocess.run([str(RUNNER_BIN), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 2, (flag, value, proc.returncode, proc.stdout[:200])
    assert proc.stderr.startswith("ERROR: ") and flag in proc.stderr, proc.stderr


def test_module6_guard_has_no_override() -> None:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    env = os.environ | {"BANZ_ALLOW_MODULE_6": "1"}
    proc = subprocess.run([str(RUNNER_BIN), "--selftest", "--json"], capture_output=True, text=True, check=False, env=env)
    checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
    guard = checks.get("module6_refused_no_override")
    assert guard is not None and guard["pass"] is True and "no override" in guard["detail"], guard
