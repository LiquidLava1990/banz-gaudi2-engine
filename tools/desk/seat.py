#!/usr/bin/env python3
"""The seat of the timing desk on test card 4: opens the desk when nobody needs the cards, closes it when somebody does.

  seat.py stand KIT WORK      stands until TERM or until a file OFF is in WORK; the search writes its jobs into WORK/jobs
  seat.py state KIT WORK      says who has the card and why the desk is open or not (changes nothing)

It takes no place in the queue of the card sessions and changes none of its files. It reads the queue, and it holds the lock
under which sessions start (start.lock) while the card is open: a session that comes meanwhile waits there, the seat sees its
line within a second and gives the card up, 15 s at most. The desk stays closed while any line of the queue is wanted or runs
(so never beside a speed test), while live is switched, and while something else has memory on the card.
A desk that ends with a hung form is opened again once; a second one, or a card that is not Operational, writes OFF: a
person looks. Nothing here resets a card.
"""
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ORCH = pathlib.Path(os.environ.get("PAIRLANE_ORCH", "/opt/banz-work"))
sys.path[:0] = [os.environ.get("PAIRLANE_CODE", str(ORCH / "pairlane")), "/opt/banz-work"]
import arm_start  # noqa: E402
import live_switch  # noqa: E402
import pair_queue  # noqa: E402
import pairs  # noqa: E402
from hold import OUT, STATE, Cards, held, line_alive, lock, output  # noqa: E402

MODULE, HANGS, CLOSE_S, TICK_S = 4, 2, 12.0, 1.0
IMAGE = "vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest"
SETTINGS = ("BANZ_CHAIN_TURBO=1", "BANZ_CHAIN_MME_B2B=1", "BANZ_CHAIN_DELTA_COMPACTION=1", "BANZ_CORE_SHARED_STREAM=1", "BANZ_TPC_CODE_LOAD=32wait",
            "BANZ_TPC_CODE_LOAD_SKIP=banz_dsv4_dd_kv_keylist,banz_dsv4_dec_dq_pcie_send_bf16,banz_dsv4_dec_route_rmw_i32,banz_kv_slot_list_i32")
FIRMWARE = ("cd /opt/habanalabs/engines_fw && sha256sum --quiet -c /k/normal_fw.sha256 || { echo 'refuse: not the normal firmware'; exit 2; }; cd /; exec \"$@\"")


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


class Box:
    """One run of the desk in its container; with a card, or dry."""

    def __init__(self, kit: pathlib.Path, work: pathlib.Path, name: str, dry: bool = False):
        self.kit, self.jobs, self.name, self.dry, self.proc = kit, work / "jobs", name, dry, None
        self.log = work / f"{name}.log"

    def line(self) -> list:
        cpus = "0-13,36-47" if self.dry else pairs.PAIRS["P4"].cpus
        cards = [] if self.dry else [f"--device={p}" for p, m in pairs.card_devices().items() if m == MODULE]
        settings = [x for s in (() if self.dry else SETTINGS) for x in ("-e", s)]
        where = ["--dry"] if self.dry else ["--module", str(MODULE)]
        return ["docker", "run", "--rm", "--init", "--name", self.name, "--network", "none", "--security-opt", "label=disable", "--memory", "24g",
                "--memory-swap", "24g", "--cpuset-cpus", cpus, "--pull", "never", "--ipc", "private", "--ulimit", "memlock=-1:-1", *cards,
                "-e", f"HABANA_VISIBLE_MODULES={MODULE}", "-e", f"BANZ_ALLOWED_MODULES={MODULE}", *settings, "-v", f"{self.kit}:/k:ro",
                "-v", f"{self.jobs}:/jobs", "--entrypoint", "/bin/bash", IMAGE, "-c", FIRMWARE, "desk", "/k/out/banz_desk", *where,
                "--elf", "/k/out/elfs", "--data", "/k/lists", "--jobs", "/jobs"]

    def open(self, wait_s: float = 60.0) -> bool:
        (self.jobs / "in").mkdir(parents=True, exist_ok=True)  # ours, not the box's: the search writes here
        (self.jobs / "results.jsonl").touch()
        (self.jobs / "CLOSE").unlink(missing_ok=True)
        with self.log.open("a", encoding="utf-8") as out:
            seen = out.tell()
            self.proc = subprocess.Popen(self.line(), stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        end = time.monotonic() + wait_s
        while not (up := "desk open" in self.log.read_text(encoding="utf-8", errors="replace")[seen:]) and time.monotonic() < end:
            if self.proc.poll() is not None:  # it may have opened and ended between two looks
                return "desk open" in self.log.read_text(encoding="utf-8", errors="replace")[seen:]
            time.sleep(0.1)
        return up

    def ended(self) -> bool:
        return self.proc is None or self.proc.poll() is not None

    def close(self) -> int:
        """Asks, waits for the form at hand, and only then ends the process; the desk's exit code."""
        if self.proc is None:
            return 0
        (self.jobs / "CLOSE").touch()
        try:
            return self.proc.wait(CLOSE_S)
        except subprocess.TimeoutExpired:
            output("docker", "stop", "-t", "10", self.name)
            return self.proc.wait(30)

    def answer_for_the_dead(self) -> None:
        """A form that took the desk with it before it could answer: it is answered here, so nobody tries it again."""
        trying = self.jobs / "trying"
        if trying.exists():
            found = re.search(r"^id=(.+)$", trying.read_text(encoding="utf-8"), re.M)
            row = {"id": found[1] if found else "", "state": "hung", "why": "the desk ended while it tried this form"}
            with (self.jobs / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            trying.unlink()


def operational() -> bool:
    """The card's own state, asked, never changed."""
    for card in pathlib.Path("/sys/class/accel").glob("accel[0-9]*"):
        if (card / "device/module_id").read_text().strip() == str(MODULE):
            said = output("hl-smi", "-q", "-i", (card / "device").resolve().name)
            return bool(re.search(r"Module status\s*:\s*Operational", said))
    return False


def wanted(mine: bool) -> str:
    """Why the card is somebody else's now, "" when nobody wants it. mine: this seat holds the card's own lock."""
    queue = pair_queue.QUEUE.read_text(encoding="utf-8") if pair_queue.QUEUE.is_file() else ""
    done = pair_queue.done_works()
    for pair_id in "PQ":
        if line_alive(pair_id) and isinstance(line := pair_queue.next_line(queue, pair_id, done, False), list):
            return f"the queue wants {line[2]}"
    runs = arm_start.queue_sessions(OUT.read_text(encoding="utf-8"))[1] if OUT.is_file() else set()
    if runs and (line_alive("P") or line_alive("Q")):
        return f"{sorted(runs)[0]} runs"
    if mine and line_alive("P"):
        return "the line of this pair starts"
    if held(ORCH / "session_b.lock"):
        return "the old queue runs"
    return "live is being switched" if live_switch.switch_running() else ""


class Seat:
    """The locks under which the card is ours."""

    def __init__(self):
        self.files, self.card = [], False

    def take(self) -> str:
        """"" when the card is ours, else why not."""
        if why := wanted(False):
            return why
        start = lock(STATE / "start.lock")
        if start is None:
            return "a session starts"
        self.files.append(start)
        if not line_alive("P"):  # with a line the line holds the card's lock, and start.lock stands between it and us
            own = lock(ORCH.parent / f"card{MODULE}.lock")
            if own is None:
                return self.give("somebody holds the card's lock")
            self.files.append(own)
            self.card = True
        why = wanted(self.card) or ("" if Cards(pairs.PAIRS["P4"]).empty() else "something has memory on the card")
        return self.give(why) if why else ""

    def give(self, why: str = "") -> str:
        while self.files:
            self.files.pop().close()
        self.card = False
        return why


class Stand:
    """Open, closed, open again."""

    def __init__(self, kit: pathlib.Path, work: pathlib.Path):
        self.kit, self.work, self.off = kit, work, work / "OFF"
        self.hangs, self.told, self.seat = 0, "", Seat()

    def tell(self, text: str) -> None:
        if text != self.told:
            self.told = text
            say(text)

    def walk(self) -> None:
        while not self.off.exists():
            why = self.seat.take()
            if why:
                self.tell(f"closed: {why}")
                time.sleep(TICK_S)
                continue
            try:
                self.sit()
            finally:
                self.seat.give()
        self.tell(f"off: {self.off.read_text(encoding='utf-8').strip() or 'by hand'}")

    def sit(self) -> None:
        box = Box(self.kit, self.work, f"desk-card{MODULE}")
        try:
            if not operational():
                return self.off.write_text("the card is not Operational: a person looks\n", encoding="utf-8") and None
            if not box.open():
                return self.off.write_text(f"the desk did not open, see {box.log}\n", encoding="utf-8") and None
            self.tell("open")
            while not box.ended() and not self.off.exists() and not (why := wanted(self.seat.card)):
                time.sleep(TICK_S)
        finally:
            asked, gone = time.monotonic(), box.ended()
            code = box.close()
            box.answer_for_the_dead()
        if gone:
            self.lost(code)
        else:
            self.tell(f"gave the card up in {time.monotonic() - asked:.1f} s: {'off' if self.off.exists() else why}")

    def lost(self, code: int) -> None:
        self.hangs += 1
        self.tell(f"the desk ended by itself, code {code}, time {self.hangs}")
        if self.hangs >= HANGS or not operational():
            self.off.write_text(f"the desk ended {self.hangs} times by itself, last code {code}: a person looks\n", encoding="utf-8")


def main(argv: list) -> int:
    if len(argv) != 3 or argv[0] not in ("stand", "state"):
        print(__doc__)
        return 2
    kit, work = pathlib.Path(argv[1]).resolve(), pathlib.Path(argv[2]).resolve()
    if argv[0] == "state":
        why = wanted(False)
        print(f"card {MODULE}: {why or 'free for the desk'}; {'OFF' if (work / 'OFF').exists() else 'not switched off'}")
        return 0
    work.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda n, _f: sys.exit(128 + n))
    Stand(kit, work).walk()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
