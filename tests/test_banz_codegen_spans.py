# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the launch descriptors of tools/banz_codegen_tpc.py (--emit-spans, --emit-binder)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import re
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import banz_codegen_tpc as cg  # noqa: E402

SPANS_CPP = REPO_ROOT / "engine/src/core/player/kernel_spans.cpp"
BINDERS_CPP = REPO_ROOT / "engine/src/kernel_binders_fused.cpp"
BINDERS_HPP = REPO_ROOT / "engine/include/banz/kernel_binders.hpp"
FUSED = ("core_fused_sigmoid_mul_row_quant_f8", "core_fused_scale_norm_row_quant_f8")


def run_cli(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = cg.main(list(argv))
    return rc, out.getvalue()


def source_accesses(preset: str) -> dict[str, dict[str, set[str]]]:
    """Tensor -> {"ld"/"st": positions "col,row"} of a fused kernel's C text, its load helper written out."""
    src = cg.generate_tpc_c(cg.BUILTIN_PRESETS[preset])
    main = src[src.index("void main("):]
    main = re.sub(r"const int5 at = \(int5\)\{col, row, 0, 0, 0\};", "", main)
    main = re.sub(r"cg_sigmul_load\((\w+), (\w+), (\(int5\)\{[^}]*\}), \d\)", r"v_ld_tnsr_b(\3, \1) v_ld_tnsr_b(\3, \2)", main)
    found: dict[str, dict[str, set[str]]] = {}
    for kind, pos, name in re.findall(r"_(ld|st)_tnsr\w*\((at|\(int5\)\{[^}]*\}), (\w+)", main):
        where = "col,row" if pos == "at" else ",".join(re.findall(r"\w+", pos.split("{")[1])[:2])
        found.setdefault(name, {}).setdefault(kind, set()).add(where)
    return found


class TestCodegenSpans(unittest.TestCase):
    def test_table_holds_the_emitted_lines(self) -> None:
        table = SPANS_CPP.read_text(encoding="utf-8")
        for preset in FUSED:
            rc, line = run_cli("--preset", preset, "--emit-spans")
            self.assertEqual(rc, 0)
            self.assertEqual(table.count(line), 1, f"{preset}: kernel_spans.cpp does not hold what --emit-spans writes")

    def test_binder_table_holds_the_emitted_arguments(self) -> None:
        table, names = BINDERS_CPP.read_text(encoding="utf-8"), BINDERS_HPP.read_text(encoding="utf-8")
        blocks = dict(re.findall(r"\{(kFused\w+Kernel),\n\s+\{\n(.*?)\n\s+\}\},", table, re.DOTALL))
        self.assertEqual(len(blocks), len(FUSED))
        for preset in FUSED:
            rc, text = run_cli("--preset", preset, "--emit-binder")
            self.assertEqual(rc, 0)
            d = json.loads(text)
            constant = re.search(rf'(kFused\w+Kernel)\s*= "{preset}";', names)
            assert constant is not None, preset
            want = [f'{{"{t["name"]}", ArgType::Tensor, ge::{t["tpc_dtype"]}, "{"".join(t["shape"])}"}},' for t in d["tensors"]]
            want += [f'{{"{s["name"]}", ArgType::{s["type"].capitalize()}, {{}}, ""}},' for s in d["srfs"]]
            self.assertEqual([line.strip() for line in blocks[constant.group(1)].splitlines()], want, preset)
            self.assertEqual(d["index_space"], ["R"])
            self.assertIn(f"kWidthMultiple = {d['width_multiple']}u;", table)

    def test_fused_masks(self) -> None:
        sig = cg.kernel_spans(cg.BUILTIN_PRESETS[FUSED[0]])
        self.assertEqual((sig["mode"], sig["writes"]), (-1, 0b1100))
        self.assertEqual(sig["spans"], [(0, 0, 1, 1), (1, 0, 1, 1), (2, 0, 1, 1), (3, 0, 0, 1)])
        norm = cg.kernel_spans(cg.BUILTIN_PRESETS[FUSED[1]])
        self.assertEqual((norm["mode"], norm["writes"]), (-1, 0b1110000))
        self.assertEqual(norm["spans"], [(0, 0, 1, 1), (1, 0, 0, 1), (2, 0, 1, 1), (4, 0, 1, 1), (5, 0, 1, 1), (6, 0, 0, 1)])

    def test_fused_spans_match_the_c_source(self) -> None:
        """Every access of the kernel text lies where the spans say, and only the written tensors are stored to."""
        for preset in FUSED:
            recipe = cg.BUILTIN_PRESETS[preset]
            self.assertIn("for (int row = begin[0]; row < rows; ++row)", cg.generate_tpc_c(recipe))
            k, seen = cg.kernel_spans(recipe), source_accesses(preset)
            names = [t["name"] for t in recipe["inputs"] + recipe["outputs"]]
            self.assertEqual(set(seen), set(names))
            row_dim = {tensor: dim for tensor, _, dim, _ in k["spans"]}
            for i, name in enumerate(names):
                self.assertEqual("st" in seen[name], bool(k["writes"] >> i & 1), f"{preset}.{name}")
                want = {None: "col,0", 0: "row,0", 1: "col,row"}[row_dim.get(i)]
                self.assertEqual(set().union(*seen[name].values()), {want}, f"{preset}.{name}")
            reread = {t["name"] for t in cg.binder_descriptor(recipe)["tensors"] if t["access"] == "read_write"}
            self.assertEqual(reread, {n for n in seen if set(seen[n]) == {"ld", "st"}})

    def test_every_preset_names_its_real_grid(self) -> None:
        for name, recipe in cg.BUILTIN_PRESETS.items():
            src, k, b = cg.generate_tpc_c(recipe), cg.kernel_spans(recipe), cg.binder_descriptor(recipe)
            row_grid = int(re.search(r"for \(int r(?:ow)? = begin\[(\d)\]", src).group(1))
            self.assertEqual(b["index_space"].index("R"), row_grid, name)
            self.assertEqual(k["writes"], sum(1 << t["slot"] for t in b["tensors"] if "write" in t["access"]), name)
            for tensor, grid, dim, step in k["spans"]:
                shape = b["tensors"][tensor]["shape"]
                self.assertEqual((shape[dim], step) if grid == row_grid else (grid, dim, step),
                                 ("R", 1) if grid == row_grid else (0, 0, 128), name)
            tiles = "int tile = begin[0]" in src
            self.assertEqual(tiles, any(s[3] == 128 for s in k["spans"]), name)

    def test_tensor_read_at_row_zero_gets_no_row_span(self) -> None:
        recipe = copy.deepcopy(cg.BUILTIN_PRESETS["silu_mul_bias_bf16"])
        recipe["inputs"][2]["rank"] = 2  # the kernel still reads the bias at row 0 in every member
        self.assertNotIn((2, 1, 1, 1), cg.kernel_spans(recipe)["spans"])

    def test_group_columns_get_no_fixed_step(self) -> None:
        recipe = copy.deepcopy(cg.BUILTIN_PRESETS["residual_add_gemma_rmsnorm_bf16"])
        self.assertEqual({s[1] for s in cg.kernel_spans(recipe)["spans"]}, {0})
        recipe["steps"][1]["group_size"] = 256
        self.assertEqual({s[1] for s in cg.kernel_spans(recipe)["spans"]}, {1})

    def test_changed_fused_recipe_is_refused(self) -> None:
        """The row quant emitters write one fixed kernel: a recipe that says something else gets no descriptor."""
        faults = []
        for _ in range(4):
            faults.append(copy.deepcopy(cg.BUILTIN_PRESETS[FUSED[0]]))
        faults[0]["inputs"].reverse()
        faults[1]["inputs"][1]["dtype"] = "f32"
        faults[2]["steps"][0]["op"] = "silu"
        faults[3]["srfs"] = [{"name": "alpha", "type": "float"}]
        for bad in faults:
            for emit in (cg.kernel_spans, cg.binder_descriptor):
                with self.assertRaises(cg.CodegenError):
                    emit(bad)


class TestCodegenBinder(unittest.TestCase):
    def test_scale_norm_binder(self) -> None:
        rc, text = run_cli("--preset", FUSED[1], "--emit-binder")
        self.assertEqual(rc, 0)
        b = json.loads(text)
        self.assertEqual(b["layout"], "T:x,T:block_scale,T:res_in,T:gamma,T:res_out,T:codes,T:scales,F:epsilon,F:weight_offset")
        self.assertEqual([(t["tpc_dtype"], t["shape"]) for t in b["tensors"]], [
            ("kTpcDtBf16", ["W", "R"]), ("kTpcDtFp32", ["R"]), ("kTpcDtBf16", ["W", "R"]), ("kTpcDtBf16", ["W"]),
            ("kTpcDtBf16", ["W", "R"]), ("kTpcDtUint8", ["W", "R"]), ("kTpcDtFp32", ["R"])])
        self.assertEqual([(s["type"], s["default_bits"]) for s in b["srfs"]], [("float", "0x358637bd"), ("float", "0x3f800000")])
        self.assertEqual((b["index_space"], b["width_multiple"]), (["R"], 128))

    def test_layout_is_the_signature_of_main(self) -> None:
        letter = {"tensor": "T", "int": "I", "float": "F"}
        for name, recipe in cg.BUILTIN_PRESETS.items():
            args = re.search(r"void main\((.*?)\)", cg.generate_tpc_c(recipe), re.S).group(1)
            want = ",".join(f"{letter[t]}:{n}" for t, n in (a.split() for a in args.split(",")))
            self.assertEqual(cg.binder_descriptor(recipe)["layout"], want, name)

    def test_cli_files_and_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            rc, out = run_cli("--preset", FUSED[0], "--out", str(base / "k.c"), "--emit-spans", str(base / "k.inc"),
                              "--emit-binder", str(base / "k.json"))
            self.assertEqual(rc, 0)
            self.assertIn("BANZ_CODEGEN_WROTE", out)
            self.assertEqual((base / "k.c").read_text(encoding="utf-8"), cg.generate_tpc_c(cg.BUILTIN_PRESETS[FUSED[0]]))
            self.assertEqual(json.loads((base / "k.json").read_text(encoding="utf-8"))["kernel"], FUSED[0])
            self.assertEqual((base / "k.inc").read_text(encoding="utf-8"), cg.emit_kernel_spans_cpp(cg.BUILTIN_PRESETS[FUSED[0]]))
        rc, out = run_cli("--preset", FUSED[0], "--emit-spans", "--emit-binder")
        self.assertEqual(rc, 0)
        first, _, rest = out.partition("\n")
        self.assertIn(FUSED[0], first)
        self.assertEqual(json.loads(rest)["schema"], cg.BINDER_SCHEMA)
        self.assertNotIn("void main(", out)
        rc, out = run_cli("--preset", FUSED[0])
        self.assertEqual((rc, out), (0, cg.generate_tpc_c(cg.BUILTIN_PRESETS[FUSED[0]])))


if __name__ == "__main__":
    unittest.main()
