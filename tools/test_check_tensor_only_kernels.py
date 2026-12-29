#!/usr/bin/env python3
"""Tests of check_tensor_only_kernels.py: which TPC kernel sources provably touch memory only through their tensors."""
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_tensor_only_kernels as tk  # noqa: E402

TENSOR_ONLY = """
void main(tensor x, tensor y) {
  int5 c = {0, 0, 0, 0, 0};
  float64 v = v_f32_ld_tnsr_b(c, x);
  v_f32_st_tnsr(c, y, v);
  const int t = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, x));
  s_i32_st_g(gen_addr(c, y), t);
}
"""
RAW_POINTER = """
void main(tensor x, int addr_lo) {
  __global__ int* p = (__global__ int*)addr_lo;
  int t = s_i32_ld_g(p);
}
"""
POINTER_WALK = """
void main(tensor x) {
  __global__ int* p = gen_addr((int5){0, 0, 0, 0, 0}, x);
  int t = s_i32_ld_g(p + 4);
}
"""
ADDR_SWAP = """
void main(tensor x, int lo) {
  set_addr(x, lo);
}
"""


class Scan(unittest.TestCase):
    def test_tensor_only_passes(self):
        self.assertEqual(tk.problems(TENSOR_ONLY), [])

    def test_raw_pointer_pointer_walk_and_address_swap_fail(self):
        for text in (RAW_POINTER, POINTER_WALK, ADDR_SWAP):
            self.assertTrue(tk.problems(text), text)

    def test_comments_do_not_count(self):
        self.assertEqual(tk.problems(TENSOR_ONLY + "\n// __global__ int* p = (__global__ int*)0;\n/* set_addr */\n"), [])


class ListCheck(unittest.TestCase):
    def test_list_entries_must_pass_and_have_a_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "kernels/src").mkdir(parents=True)
            (root / "kernels/src/good_bf16.c").write_text(TENSOR_ONLY, encoding="utf-8")
            (root / "kernels/src/bad_bf16.c").write_text(RAW_POINTER, encoding="utf-8")
            self.assertEqual(tk.check_list(root, ["good_bf16"]), [])
            bad = tk.check_list(root, ["good_bf16", "bad_bf16", "gone_bf16"])
        self.assertEqual(len(bad), 2)
        self.assertTrue(any("bad_bf16" in b for b in bad))
        self.assertTrue(any("gone_bf16" in b and "no source" in b for b in bad))

    def test_runner_list_parses(self):
        text = 'x\ninline constexpr const char* kTensorOnlyKernels[] = {\n    "a_bf16", "b_bf16",\n    "c",\n};\ny'
        self.assertEqual(tk.runner_list(text), ["a_bf16", "b_bf16", "c"])


if __name__ == "__main__":
    unittest.main()
