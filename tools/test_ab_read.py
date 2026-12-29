#!/usr/bin/env python3
"""Tests of tools/ab_read.py on a recorded step list (tools/testdata/ab_steps_recorded.txt): the list is cut into the
blocks the core would make (engine/include/banz/core/ab_turns.hpp), an effect is planted into the b blocks, and the
reader must find it, name the right switch, and stay silent where nothing was planted, also when the server gets slower
in the middle of the run. python3 -I tools/test_ab_read.py"""
import importlib.util
import pathlib
import re
import statistics
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ab_read", HERE / "ab_read.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

STEPS = []
for row in (HERE / "testdata" / "ab_steps_recorded.txt").read_text().splitlines()[1:]:
    size, ms = row.split()
    STEPS.append((size, float(ms)))
ENDS = [6, 12, 24, 48, 72, 96]


def side(j, block):
    return ((block >> j) ^ (block >> ((j + 1) % 4))) & 1


def lines(steps, names, planted, slow=lambda i: 1.0, first=0, full=(4, 3), skip=1):
    """The log lines the core prints for these steps, with `planted` percent on each switch's b side."""
    out = [f"[INFO] BANZ_CORE_AB: {';'.join(names)} take turns in this start, a block is {full[0]} steps"]
    block, count, cells, changed = first, [0, 0], {}, True
    arm = lambda b: "".join("ab"[side(j, b)] for j in range(len(names)))

    def flush():
        text = ",".join(f"{k}:{len(v)}:{statistics.median(v):.3f}:0.000" for k, v in cells.items())
        out.append(f"[CORE_AB] block={block} arm={arm(block)} at=0 steps={count[0]} pieces={count[1]} left=1 cells={text}")

    for i, (size, ms) in enumerate(steps):
        if count[0] >= full[0] or count[1] >= full[1]:
            flush()
            changed = arm(block + 1) != arm(block)
            block, count, cells = block + 1, [0, 0], {}
        kind = 1 if size[0] == "p" else 0
        for j, percent in enumerate(planted):
            ms *= 1.0 + side(j, block) * percent / 100.0
        if not changed or count[kind] >= skip:
            cells.setdefault(size, []).append(ms * slow(i))
        count[kind] += 1
    flush()
    return "\n".join(out)


def read(text):
    names, blocks = ab.parse(text)
    return ab.analyse(names, blocks, ENDS)


class Reader(unittest.TestCase):
    def test_parse(self):
        names, blocks = ab.parse(
            "x\n[INFO] BANZ_CORE_AB: OLD=0,1 take turns in\n[CORE_AB] block=0 arm=a at=0 steps=1 pieces=0 left=1 cells=\n"
            "[INFO] BANZ_CORE_AB: X=24,16;Y=0,1 take turns in this start\n"
            "[CORE_AB] block=3 arm=ab at=52 steps=4 pieces=2 left=1 cells=s12:3:10.000:13.000,p2048@5:1:260.500:0.000\n")
        self.assertEqual(names, ["X=24,16", "Y=0,1"])
        self.assertEqual(blocks, [(3, "ab", {("s", 12, 0): (3, 10.0, 13.0), ("p", 2048, 5): (1, 260.5, 0.0)})])

    def test_kept_words(self):
        out = ["[INFO] BANZ_CORE_AB: A=0,1 take turns in this start"]
        for block in range(200):
            arm = "ab"[side(0, block)]
            words = 260 + (block * 37) % 11 + (13 if arm == "b" else 0)
            out.append(f"[CORE_AB] block={block} arm={arm} at=0 steps=5 pieces=0 left=1 cells=s48:4:65.000:71.000 "
                       f"kept=48:80:{words}")
        text = "\n".join(out)
        self.assertEqual(ab.parse(text)[1][0][2]["k", 48, 0], (80, 260 / 80, 0.0))
        got = {r[1]: r for r in read(text)}
        self.assertAlmostEqual(got["kept"][6], 100 * 13 / 265, delta=0.6)
        self.assertTrue(got["kept"][8] and not got["step"][8])

    def test_table_is_the_cores(self):
        head = (HERE.parent / "engine/include/banz/core/ab_turns.hpp").read_text()
        self.assertIn("((block >> j) ^ (block >> ((j + 1u) % kMaxSwitches))) & 1u", head)
        self.assertRegex(head, re.compile(r"kMaxSwitches = 4u"))

    def test_planted_one_percent_is_found(self):
        rows = read(lines(STEPS, ["A=0,1", "B=0,1", "C=0,1", "D=0,1"], [1.0, 0.0, -1.0, 0.0]))
        got = {(r[0], r[2]): r for r in rows if r[1] == "step"}
        for label in ("26-48", "49-72"):
            self.assertTrue(got["A=0,1", label][8] and got["C=0,1", label][8], label)
            self.assertAlmostEqual(got["A=0,1", label][6], 1.0, delta=0.45)
            self.assertAlmostEqual(got["C=0,1", label][6], -1.0, delta=0.45)
            self.assertFalse(got["B=0,1", label][8] or got["D=0,1", label][8], label)

    def test_a_large_effect_does_not_widen_its_own_band(self):
        band = {}
        for percent in (0.0, 3.0, 10.0):
            rows = [r for r in read(lines(STEPS, ["A=0,1"], [percent])) if r[1] == "step"]
            band[percent] = {r[2]: r[7] for r in rows}
            if percent:
                self.assertEqual([r[2] for r in rows if not r[8] and r[3] >= 30], [], percent)
        for label, quiet in band[0.0].items():
            self.assertLess(band[10.0][label], 1.6 * quiet, label)

    def test_silent_on_none(self):
        loud = [first for first in range(16) if any(r[8] for r in read(lines(STEPS, ["A=0,1", "B=0,1"], [0, 0], first=first)))]
        self.assertLessEqual(len(loud), 2, f"a false word in the reports {loud}")

    def test_a_slower_server_in_the_middle(self):
        half = len(STEPS) // 2
        for slow in (lambda i: 1.12 if i > half else 1.0, lambda i: 1.0 + 0.12 * i / len(STEPS)):
            none = read(lines(STEPS, ["A=0,1"], [0.0], slow))
            self.assertEqual([r for r in none if r[8]], [])
            found = {r[2]: r for r in read(lines(STEPS, ["A=0,1"], [1.0], slow)) if r[1] == "step"}
            self.assertTrue(found["26-48"][8] and found["49-72"][8])

    def test_too_few_blocks_say_nothing(self):
        self.assertEqual(read(lines(STEPS[:20], ["A=0,1"], [50.0])), [])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
