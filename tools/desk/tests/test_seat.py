"""The seat: open only when nobody wants the cards, closed within 15 s when somebody does, a hang at most twice."""
import fcntl
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

TOOLS = pathlib.Path(__file__).resolve().parents[1]
LINE = "P4|/a/script.py|/a/work\n"


class Room:
    """The seat as a program of its own in the test's room."""

    def __init__(self, base):
        self.base, self.lane = base, base / "orch/pairlane"
        self.work = base / "work"
        self.locks = []
        env = {**os.environ, "PAIRLANE_ORCH": str(base / "orch"), "PAIRLANE_CODE": "/opt/banz-work"}
        self.seat = subprocess.Popen([sys.executable, "-B", str(TOOLS / "seat.py"), "stand", str(base / "kit"), str(self.work)], env=env,
                                     stdout=(base / "said").open("w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def said(self) -> str:
        return (self.base / "said").read_text()

    def until(self, what, seconds=15.0) -> float:
        start = time.monotonic()
        while not what():
            assert time.monotonic() - start < seconds, self.said()
            time.sleep(0.02)
        return time.monotonic() - start

    def is_open(self) -> bool:
        return (self.base / "card4").exists()

    def lock(self, path) -> bool:
        file = path.open("a")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        self.locks.append(file)
        return True

    def job(self, **form) -> None:
        folder = self.work / "jobs/in"
        (folder / "x.new").write_text("id=7_00\nform=" + ",".join(f"{k}={v}" for k, v in form.items()) + "\n")
        os.replace(folder / "x.new", folder / "7_00.job")

    def results(self) -> list:
        return [json.loads(ln) for ln in (self.work / "jobs/results.jsonl").read_text().splitlines()]


@pytest.fixture(name="desk")
def _desk(room):
    here = Room(room)
    yield here
    here.seat.send_signal(signal.SIGTERM)
    here.seat.wait(30)
    assert not here.is_open()  # no way out leaves the card open


def test_gives_the_card_to_a_queue_line_and_comes_back(desk):
    desk.until(desk.is_open)
    assert not desk.lock(desk.lane / "state/start.lock")  # a session that starts now waits
    assert desk.lock(desk.lane / "state/line_P.lock")     # the line of the pair lives
    (desk.lane / "queue_pairs.txt").write_text(LINE)
    assert desk.until(lambda: not desk.is_open()) < 15.0
    desk.until(lambda: desk.lock(desk.lane / "state/start.lock"), 2.0)
    time.sleep(1.5)
    assert not desk.is_open()
    (desk.lane / "state/done.txt").write_text("/a/work\n")
    desk.locks.pop().close()
    desk.until(desk.is_open)
    assert "gave the card up" in desk.said()


def test_waits_for_a_running_session_and_for_memory_on_the_card(room):
    (room / "busy4").touch()
    desk = Room(room)
    try:
        desk.until(lambda: "something has memory" in desk.said())
        desk.lock(desk.lane / "state/line_Q.lock")
        (desk.lane / "queue_pairs.out").write_text("10:00:00 start /b/work\n")
        (room / "busy4").unlink()
        desk.until(lambda: "/b/work runs" in desk.said())
        assert not desk.is_open()
        (desk.lane / "queue_pairs.out").write_text("10:00:00 start /b/work\n10:01:00 ended /b/work, code 0\n")
        desk.until(desk.is_open)
    finally:
        desk.seat.send_signal(signal.SIGTERM)
        desk.seat.wait(30)


def test_a_second_hang_switches_the_desk_off(desk):
    for times in (1, 2):
        desk.until(desk.is_open)
        desk.job(a=9, b=1)
        desk.until(lambda n=times: f"time {n}" in desk.said())
    assert desk.seat.wait(10) == 0
    assert "a person looks" in (desk.work / "OFF").read_text() and not desk.is_open()


def test_a_form_that_kills_the_desk_is_answered(desk):
    desk.until(desk.is_open)
    desk.job(a=8, b=1)
    desk.until(lambda: desk.results())
    assert desk.results()[0]["id"] == "7_00" and desk.results()[0]["state"] == "hung"


def test_a_card_that_is_not_operational_is_left_alone(room):
    (room / "status").write_text("Malfunction")
    desk = Room(room)
    assert desk.seat.wait(15) == 0
    assert not (room / "calls").exists() and "not Operational" in (desk.work / "OFF").read_text()


def test_a_live_switch_or_the_old_queue_keeps_it_closed(room):
    (room / "orch/session_b.lock").touch()
    with (room / "orch/session_b.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        desk = Room(room)
        try:
            desk.until(lambda: "the old queue runs" in desk.said())
            assert not desk.is_open()
        finally:
            desk.seat.send_signal(signal.SIGTERM)
            desk.seat.wait(30)
