"""Tests of the switches tools/lever_register.py announces: `check` passes in a tree that does not read them yet, in
one that reads them before its register names them, and after `seed`, and still fails for every other new switch.
Run: python3 -I tools/test_lever_register_announced.py. Trees go under BANZ_TEST_SCRATCH, else <tree parent>/_scratch_forge.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lever_register as reg  # noqa: E402

TREE = HERE.parent
SCRATCH = pathlib.Path(os.environ.get("BANZ_TEST_SCRATCH") or TREE.parent / "_scratch_forge")
SWITCHES = sorted(reg.ANNOUNCED)


def real_feature(name: str) -> dict:
    core = reg.load_core(TREE)
    return next(f for f in core["features"] if f["id"] == reg.ANNOUNCED[name]["feature"])


class Announced(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.root = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.root)
        features = {f["id"]: {**f, "switches": []} for f in map(real_feature, SWITCHES)}
        self.write("levers/core.json", json.dumps({"features": list(features.values())}))
        self.write("levers/families.json", (TREE / "levers" / "families.json").read_text(encoding="utf-8"))
        self.write("web.md", "")
        self.read_in_code([])
        self.run_tool("seed", "--web", str(self.root / "web.md"))

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def read_in_code(self, names: list[str]) -> None:
        self.write("engine/src/a.cpp", "".join(f'read("{name}");\n' for name in names))

    def run_tool(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = reg.main([args[0], "--root", str(self.root), *args[1:]])
        return code, out.getvalue()

    def test_a_tree_that_reads_none_of_them_is_as_before(self) -> None:
        code, out = self.run_tool("check")
        self.assertEqual((code, out), (0, "0 switches read, 0 registered, 0 lever keys, 0 problem(s)\n"))

    def test_each_passes_alone_and_all_pass_together_once_read(self) -> None:
        for names in [*([name] for name in SWITCHES), SWITCHES]:
            self.read_in_code(names)
            code, out = self.run_tool("check")
            self.assertEqual(code, 0, out)
            for name in names:
                self.assertIn(f"note: {name} is announced and read", out)

    def test_seed_writes_the_entries_and_check_needs_the_table_no_more(self) -> None:
        self.read_in_code(SWITCHES)
        self.assertEqual(self.run_tool("seed", "--web", str(self.root / "web.md"))[0], 0)
        code, out = self.run_tool("check")
        self.assertEqual((code, "note:" in out), (0, False), out)
        entries = {e["name"]: e for e in reg.load_register(self.root)["levers"]}
        self.assertEqual(sorted(entries), SWITCHES)
        for name, entry in entries.items():
            self.assertEqual(entry["core"]["feature"], reg.ANNOUNCED[name]["feature"])
            self.assertEqual((entry["judged"], entry["layouts"], entry["reads"]), ("hand", ["TP4"], 1))
            self.assertEqual(reg.DS52_ENV in entry["status"]["dsv41"]["reason"], entry["default"] == "0")

    def test_any_other_new_switch_still_fails(self) -> None:
        self.read_in_code([*SWITCHES, "BANZ_CORE_NOT_ANNOUNCED"])
        code, out = self.run_tool("check")
        self.assertEqual(code, 1)
        self.assertIn("missing in the register: BANZ_CORE_NOT_ANNOUNCED", out)
        self.assertIn("no core decision: BANZ_CORE_NOT_ANNOUNCED", out)
        self.assertIn("2 problem(s)", out)

    def test_a_registered_switch_nobody_reads_still_fails(self) -> None:
        self.read_in_code(SWITCHES)
        self.run_tool("seed", "--web", str(self.root / "web.md"))
        self.read_in_code(SWITCHES[1:])
        code, out = self.run_tool("check")
        self.assertEqual(code, 1)
        self.assertIn(f"registered but no longer read: {SWITCHES[0]}", out)

    def test_the_file_wins_over_the_table(self) -> None:
        core = json.loads((self.root / "levers/core.json").read_text(encoding="utf-8"))
        core["features"].append({**core["features"][0], "id": "own", "switches": [SWITCHES[0]]})
        self.write("levers/core.json", json.dumps(core))
        self.write("levers/judgements.json", json.dumps({"switches": {SWITCHES[0]: {"values": ["mine"]}}}))
        self.read_in_code(SWITCHES)
        self.run_tool("seed", "--web", str(self.root / "web.md"))
        entry = next(e for e in reg.load_register(self.root)["levers"] if e["name"] == SWITCHES[0])
        self.assertEqual((entry["core"]["feature"], entry["values"]), ("own", ["mine"]))
        self.assertEqual(self.run_tool("check")[0], 0)

    def test_the_real_tree_passes(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = reg.main(["check", "--root", str(TREE)])
        self.assertEqual(code, 0, out.getvalue())


if __name__ == "__main__":
    unittest.main()
