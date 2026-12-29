#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/desk/silicon_gates.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "desk"))
import silicon_gates as sg  # noqa: E402


SAMPLE_CSV = """index, module_id, utilization.aip [%], memory.used [MiB], temperature.aip [C], power.draw [W]
0, 2, 43 %, 98304 MiB, 33 C, 249 W
5, 4, 98 %, 4096 MiB, 64 C, 540 W
7, 5, 95 %, 4096 MiB, 85 C, 590 W
"""


class TestSiliconGates(unittest.TestCase):
    def test_thermal_gate_pass_and_throttle_catch(self) -> None:
        rows = sg.parse_hl_smi_csv(SAMPLE_CSV)
        self.assertEqual(len(rows), 3)
        ok = sg.check_thermal_gate(rows, modules={4}, max_temp_c=83.0, max_power_w=610.0)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["peak_power_w"], 540.0)
        hot = sg.check_thermal_gate(rows, modules={5}, max_temp_c=83.0, max_power_w=610.0)
        self.assertFalse(hot["ok"])
        self.assertIn("throttle", hot["reason"])

    def test_numeric_parity_and_nonfinite_catch(self) -> None:
        ref = [1.0, 2.0, 3.0, 4.0]
        good = [1.001, 1.999, 3.001, 3.999]
        self.assertTrue(sg.check_numeric_parity(ref, good)["ok"])
        bad = [1.0, float("nan"), 3.0, 4.0]
        self.assertFalse(sg.check_numeric_parity(ref, bad)["ok"])
        flipped = [-1.0, -2.0, -3.0, -4.0]
        self.assertFalse(sg.check_numeric_parity(ref, flipped)["ok"])

    def test_repeatability_exact_and_divergence(self) -> None:
        self.assertTrue(sg.check_repeatability([10, 20, 30], [10, 20, 30])["ok"])
        diff = sg.check_repeatability([10, 20, 30], [10, 21, 30])
        self.assertFalse(diff["ok"])
        self.assertEqual(diff["first_diff"], 1)


if __name__ == "__main__":
    unittest.main()
