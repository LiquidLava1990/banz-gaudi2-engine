"""python3 -I deploy/row_decoder/test_print_layout.py: the printed lines of both layouts, and what is refused. Starts nothing."""
import copy
import pathlib
import sys
import unittest

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import print_layout as pl  # noqa: E402

DEVICES = {m: [f"/dev/accel/accel{m}"] for m in range(8)}


def layout(name: str) -> dict:
    return pl.load(HERE / "layouts" / f"{name}.json")


def flag(line: list, name: str) -> str:
    return line[line.index(name) + 1]


class PrintLayout(unittest.TestCase):
    def test_four_copies_and_their_router(self):
        lines = pl.commands(layout("copies4"), DEVICES)
        self.assertEqual(len(lines), 5)
        for module, line in zip((4, 5, 6, 7), lines):
            self.assertIn(f"BANZ_ALLOWED_MODULES={module}", line)
            self.assertIn(f"--device=/dev/accel/accel{module}", line)
            self.assertEqual(flag(line, "--tp"), "1")
        ports = [flag(line, "--bind").split(":")[1] for line in lines[:4]]
        self.assertEqual(flag(lines[4], "--backends"), ",".join(f"http://127.0.0.1:{p}" for p in ports))
        self.assertEqual(flag(lines[4], "--prefix-bytes"), "0")

    def test_the_runner_gets_the_spec_itself(self):
        """The server keeps its own --spec and passes only --runner-args on (card session ms1, 12-25)."""
        for line in pl.commands(layout("copies4"), DEVICES)[:4]:
            self.assertIn("--spec," + layout("copies4")["spec"], flag(line, "--runner-args"))

    def test_one_model_over_four_cards(self):
        lines = pl.commands(layout("tp4"), DEVICES)
        self.assertEqual(len(lines), 2)
        self.assertIn("BANZ_ALLOWED_MODULES=4,5,6,7", lines[0])
        self.assertIn("BANZ_CORE_KSOB_SUMS=1", lines[0])
        self.assertEqual(flag(lines[0], "--tp"), "4")
        self.assertEqual(sum(a.startswith("--device=") for a in lines[0]), 4)

    def test_clients_use_the_same_port_in_both(self):
        self.assertEqual(*(layout(n)["router_port"] for n in ("copies4", "tp4")))

    def test_the_release_of_module_6_is_never_set_only_passed_on(self):
        for name in ("copies4", "tp4"):
            for line in pl.commands(layout(name), DEVICES):
                self.assertFalse([a for a in line if a.startswith("BANZ_OWNER_RELEASE_CARD6=")])

    def test_refusals(self):
        good = layout("copies4")
        for change, why in (({"live_ports": [good["router_port"]]}, "live"), ({"pack": "/nowhere"}, "pack")):
            self.assertIn(why, " ".join(pl.problems(good | change)))
        twice = copy.deepcopy(good)
        twice["copies"][1]["modules"] = [4]
        self.assertIn("module 4 twice", " ".join(pl.problems(twice)))
        self.assertEqual(pl.problems(good), [])


if __name__ == "__main__":
    unittest.main()
