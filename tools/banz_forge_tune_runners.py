"""Runners of the forge tuner. A runner runs one arm: one engine boot with the base profile plus `changes`, then its
steps in order: ("speed",) the chat count curve, ("long", chats) the long answer cases at that many chats at once.
It returns {"speed": speed result or None, "long": {chats: {case: passed} or None}}.

RecordedRunner answers from files recorded before (dry run). ScriptRunner starts one arm script a call on the card,
inside the card frame of the queue script, in its own process group; exit 3 of the script is a hang (ArmHang), any
other non zero code ArmFailed, and past its limit the group is stopped and the result is a hang too.
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
from typing import Callable, Protocol

import banz_forge_tune_results as results


class Runner(Protocol):
    def run_arm(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict: ...


class ArmHang(Exception):
    """The engine stopped answering: the session ends at once."""


class ArmFailed(Exception):
    """The arm did not come up or a step failed without a hang."""


def parent_args() -> str:
    """Command line of this process's parent (Linux /proc), empty when unknown: the frame check of a card run."""
    try:
        ppid = pathlib.Path("/proc/self/stat").read_text().split(") ", 1)[1].split()[1]
        return pathlib.Path(f"/proc/{ppid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, IndexError):
        return ""


def changes_key(changes: dict[str, str]) -> str:
    return json.dumps(dict(sorted(changes.items())))


class RecordedRunner:
    """Dry run: arms with the same changes share their recorded files, used in order and then reused from the start
    (counted in `reused`, a reused file carries no new noise). An arm nobody recorded gives None."""

    def __init__(self, index_path: pathlib.Path) -> None:
        index = json.loads(pathlib.Path(index_path).read_text(encoding="utf-8"))
        self.context = index.get("context")
        self.notes = index.get("notes", "")
        self.speed: dict[str, list[str]] = {}
        self.long: dict[str, dict[int, list[str]]] = {}
        for arm in index["arms"]:
            key = changes_key(arm.get("changes", {}))
            self.speed.setdefault(key, []).extend(arm.get("speed", []))
            for chats, files in arm.get("long", {}).items():
                self.long.setdefault(key, {}).setdefault(int(chats), []).extend(files)
        self.used: dict[tuple, int] = {}
        self.reused = 0

    def next_file(self, slot: tuple, files: list[str]) -> str | None:
        if not files:
            return None
        n = self.used.get(slot, 0)
        self.used[slot] = n + 1
        if n >= len(files):
            self.reused += 1
        return files[n % len(files)]

    def run_arm(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict:
        key = changes_key(changes)
        out: dict = {"speed": None, "long": {}}
        for step in steps:
            if step[0] == "speed":
                path = self.next_file((key, "speed"), self.speed.get(key, []))
                out["speed"] = results.read_speed(pathlib.Path(path), self.context) if path else None
            else:
                path = self.next_file((key, step[1]), self.long.get(key, {}).get(step[1], []))
                out["long"][step[1]] = results.read_long(pathlib.Path(path)) if path else None
        return out


class ScriptRunner:
    """Card run: `command(tag, steps, changes)` gives the arm script's argv; the result files are read with
    `speed_path(tag)` and `long_path(tag, chats)`."""

    def __init__(self, command: Callable[[str, list[tuple], dict[str, str]], list[str]],
                 speed_path: Callable[[str], pathlib.Path], long_path: Callable[[str, int], pathlib.Path],
                 log_path: pathlib.Path, timeout_s: Callable[[list[tuple]], int], kill_grace_s: int,
                 gone: Callable[[str], str]) -> None:
        """timeout_s(steps): the outer limit of one arm, from the arm's own limits. On it the arm's process group
        gets SIGTERM and kill_grace_s to run its EXIT trap (test container stop); gone(tag) then names what still
        holds the card, empty when nothing does."""
        self.command, self.speed_path, self.long_path = command, speed_path, long_path
        self.log_path, self.timeout_s, self.kill_grace_s, self.gone = log_path, timeout_s, kill_grace_s, gone

    def stop_group(self, proc: subprocess.Popen) -> None:
        """SIGTERM to the arm's process group, time for its trap, SIGKILL for what is left."""
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=self.kill_grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()

    def run_script(self, tag: str, argv: list[str], limit_s: int) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"=== {tag}: {' '.join(argv)}\n")
            log.flush()
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=limit_s)
            except subprocess.TimeoutExpired:
                self.stop_group(proc)
                left = self.gone(tag)
                raise ArmHang(f"{tag}: the arm script ran past {limit_s} s" + (f"; {left}" if left else "")) from None
        tail = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
        if code == 3:
            raise ArmHang(f"{tag}: hang or a card that keeps memory: {' / '.join(tail)}")
        if code != 0:
            raise ArmFailed(f"{tag}: arm script exit {code}: {' / '.join(tail)}")

    def run_arm(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict:
        self.run_script(tag, self.command(tag, steps, changes), self.timeout_s(steps))
        out: dict = {"speed": None, "long": {}}
        for step in steps:
            if step[0] == "speed":
                out["speed"] = results.read_speed(self.speed_path(tag))
            else:
                out["long"][step[1]] = results.read_long(self.long_path(tag, step[1]))
        return out
