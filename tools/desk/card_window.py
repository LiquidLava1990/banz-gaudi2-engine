#!/usr/bin/env python3
"""One card window of the desk as a session of the queue, card 4 alone (class P4), at most 8 minutes: the desk opens once, the
search feeds it from a method file, the desk closes. A bench: launches alone with random numbers, no server, no chats, no speed
claim for live (exempt row in results/DESK_LINES.txt). Started by pair_lane.py only, with the card free; it stops nothing but
its own box. The box has the lane's name of the cards (the pair's door and quiet.py go by it).

  card_window.py WORK WINDOW [--preflight]

WINDOW is a file of tools/windows: method, seconds, forms_least, beat {card_ms, says}; without card_ms the bar is the control
beside each form. Passes (exit 0) when so many forms were timed beside a control
within its bar, one is at least as fast on the card as `beat`, and both planted faults were refused. Exit 5 when not, 3 refused.
"""
import hashlib
import json
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
KIT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "tools"))
import seat  # noqa: E402

BOX, LIMIT_S, ROOM_S = "speed4-ds-ablation-b", 480.0, 50.0  # ROOM_S: to open and to close


def sums_right() -> bool:
    for line in (KIT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        want, name = line.split("  ", 1)
        if hashlib.sha256((KIT / name).read_bytes()).hexdigest() != want:
            print(f"FAIL the kit's {name} is not the one that was packed")
            return False
    return True


def search(conf: dict, work: pathlib.Path, *more: str) -> int:
    cmd = [sys.executable, "-I", str(KIT / "tools/search.py"), str(KIT / f"tools/methods/{conf['method']}.json"), "--desk", str(work / "jobs"),
           "--table", str(work / "table.jsonl"), "--planted", *more]
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False).returncode


def rows_of(work: pathlib.Path) -> list:
    table = work / "table.jsonl"
    return [json.loads(ln) for ln in table.read_text(encoding="utf-8").splitlines()] if table.exists() else []


def verdict(conf: dict, work: pathlib.Path, code: int) -> int:
    """The window's own sentence, from the table alone."""
    timed = [r for r in rows_of(work) if r["state"] == "timed"]
    states = {s: sum(r["state"] == s for r in rows_of(work)) for s in ("refused", "no verdict", "hung")}
    bar = conf["beat"].get("card_ms")
    fast = [r for r in timed if r["ms"] <= (bar or r["control"] / 1e3)]
    best = min(timed, key=lambda r: r["score"], default=None)
    good = code == 0 and len(timed) >= conf["forms_least"] and bool(fast)
    print(f"{'PASS' if good else 'FAIL'} {len(timed)} forms timed (at least {conf['forms_least']} asked), {len(fast)} at least as fast on the card as "
          f"{f'{bar} ms' if bar else 'the control'} ({conf['beat']['says']}), others: {states}")
    if best:
        print(f"best with the host's time: {best['ms']:.2f} ms card, {best['order_ms']:.1f} order, {best['plan_ms']:.1f} plan: {best['form']}")
    return 0 if good else 5


def preflight(conf: dict) -> int:
    """Sums, firmware, a dry window with the real method file and kernels, a live card refused, the card's holder."""
    if not sums_right():
        return 3
    with tempfile.TemporaryDirectory(dir=KIT.parent / "dry") as tmp:
        work = pathlib.Path(tmp)
        box = seat.Box(KIT, work, f"desk-dry-{time.time_ns() % 10**6}", dry=True)
        try:
            opened = box.open()
            code = search(conf, work, "--forms", "6", "--seconds", "60") if opened else 1
        finally:
            shut = box.close()
        dry = [r for r in rows_of(work) if r["state"] == "dry"]
        if not opened or code or shut or not dry:
            print(f"FAIL dry window: opened {opened}, search {code}, desk {shut}, forms {len(dry)}: {box.log.read_text(encoding='utf-8')[-300:]}")
            return 3
    live = seat.Box(KIT, KIT.parent / "dry", "desk-live", dry=True).line()
    live = [("--module" if a == "--dry" else a) for a in live]
    live.insert(live.index("--module") + 1, "3")
    said = subprocess.run(live, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if said.returncode != 2 or "refuse: module 3" not in said.stderr:
        print("FAIL a live card was not refused")
        return 3
    print(f"PREFLIGHT OK: sums, normal firmware, dry window with {len(dry)} forms, planted faults refused, module 3 refused; card {'fine' if seat.operational() else 'NOT Operational'}")
    return 0 if seat.operational() else 3


def well(wait_s: float = 30.0) -> bool:
    """The card is Operational, now or a little later (a card that hung is looked after by its own driver)."""
    end = time.monotonic() + wait_s
    while not (good := seat.operational()) and time.monotonic() < end:
        time.sleep(1.0)
    return good


def one_opening(conf: dict, work: pathlib.Path, seconds: float) -> tuple:
    """The desk from open to closed with a search between; the search's and the desk's exit codes."""
    start, box, code = time.monotonic(), seat.Box(KIT, work, BOX), 1
    try:
        if box.open():
            print(f"desk open after {time.monotonic() - start:.1f} s", flush=True)
            code = search(conf, work, "--seconds", str(seconds))
    finally:
        shut = box.close()
        box.answer_for_the_dead()
        print(f"card free after {time.monotonic() - start:.1f} s, desk's exit {shut}; {'Operational' if seat.operational() else 'NOT Operational'}", flush=True)
    return code, shut


def main(argv: list) -> int:
    if len(argv) not in (2, 3) or argv[2:] not in ([], ["--preflight"]):
        print(__doc__)
        return 3
    work, conf = pathlib.Path(argv[0]).resolve(), json.loads((KIT / f"tools/windows/{argv[1]}.json").read_text(encoding="utf-8"))
    if argv[2:]:
        return preflight(conf)
    if (work / "table.jsonl").exists() or not sums_right() or not seat.operational():
        print("refused: the folder holds a run, the kit changed, or the card is not Operational")
        return 3
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda n, _f: sys.exit(128 + n))
    start, code, shut = time.monotonic(), 1, 3
    for _ in range(seat.HANGS):  # a form that hangs is marked and the desk opens once more, with the time that is left
        left = min(conf["seconds"], LIMIT_S - (time.monotonic() - start) - ROOM_S)
        if shut != 3 or left < 60.0 or not well():
            break
        code, shut = one_opening(conf, work, left)
    return verdict(conf, work, code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
