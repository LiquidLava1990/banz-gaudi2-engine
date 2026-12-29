"""The live compact MoE gate and up templates (tests/test_compact_gu_rows.cpp writes them as chain lines): for every M
and engine split, gate (C) and up (C + inter) never meet in the checker's row test, and a gate shifted by half a row
is a sure write after write clash with up.  Run: python3 -I tests/test_compact_gu_rows.py <test_compact_gu_rows> <dir>
"""
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import chain_hazard_check as ch  # noqa: E402

FAILS = []
CHECKS = [0]


def check(ok: bool, what: str) -> None:
    CHECKS[0] += 1
    if not ok:
        FAILS.append(what)
        print(f"FAIL {what}")


def write_span(op: dict) -> tuple:
    spans = [s for s in ch.uses(op, {}) if s[2] == "w"]
    return spans[0] if len(spans) == 1 else ()


def main() -> int:
    binary, folder = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    lines = folder / "compact_gu.jsonl"
    built = subprocess.run([str(binary), str(lines)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    print(built.stdout.strip())
    check(built.returncode == 0, f"the C++ side passes (exit {built.returncode})")
    chains = [json.loads(x) for x in lines.read_text(encoding="utf-8").splitlines() if x.strip()]
    check(len(chains) == 21, f"7 M buckets x 3 templates (one pair, e0, e1): {len(chains)} chains")
    for c in chains:
        gate, up, shifted = (write_span(op) for op in c["ops"])
        check(bool(gate) and bool(up) and bool(shifted), f"{c['name']}: one write span an op")
        if not (gate and up and shifted):
            continue
        check(not ch.strided_meet(gate, up) and ch.clash(gate, up) == ("", False),
              f"{c['name']}: gate and up never meet")
        check(ch.clash(shifted, up) == ("WAW", True), f"{c['name']}: a gate shifted by half a row is a sure WAW with up")
    print(f"test_compact_gu_rows.py: {CHECKS[0]} checks, {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
