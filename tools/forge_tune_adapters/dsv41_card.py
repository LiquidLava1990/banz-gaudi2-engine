"""Four card runner of the DeepSeek adapter: one tuner session drives the ds_ablation_v5.py harness (imported, not
changed) as run_ds13.py does. The first arm stops live (after checking that live runs the tuner's base release), each
arm is one container on cards 0 to 3 with the base arm's settings, the stage and the arm's switches. close() brings
live back once, also after a hang or a later signal, but only after this session's stop finished (marker stopped) and
when, at that moment, live is down and no arm runs: a refused start (another session's arm, live down) and a foreign
arm leave the cards alone; after a failed live stop (any error, a signal during it, or a kill that leaves the marker
at stop_started) live stays down with one loud line (LOUD) and a lasting record the next session refuses on, since
the card may need a reset. A marker file in the arms folder carries that ownership to card_run.sh, which runs
`--restore-if-marked` inside the lock when the tuner died without closing (same check). Speed step: core_client.py at
4,000 tokens over the layout's chat counts, one round. Long step: the 36 long cases (eight_client.py) at that many
chats. Every /mnt path an arm names must exist under a folder the arm container mounts.
"""
from __future__ import annotations

import importlib
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time
from types import ModuleType
from typing import Callable

TOOLS = pathlib.Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:  # run as a script by card_run.sh (python3 -I): the tuner modules live in tools/
    sys.path.insert(0, str(TOOLS))

import banz_forge_tune_results as results  # noqa: E402
import banz_forge_tune_runners as runners  # noqa: E402

ROOT = pathlib.Path("/opt/banz-work")
ORCH = ROOT / "speed4-orch"
CORERUN = ROOT / "speed4-core/attention/corerun"
CORE_CLIENT = CORERUN / "core_client.py"
LONG_CLIENT = ROOT / "speed4-q4eight/eight_client.py"
LONG_GATE, LONG_TOOLS = ROOT / "speed4-engine/c840_qwen4_long.py", ROOT / "speed4-engine/src/tools"
COMMON_CONF = pathlib.Path("/opt/banz-f1/deploy/dsv41/common.conf")
BASE_SOURCE = "gate_core13"  # the core stage's DeepSeek base arm of run_ds13.py (speed4-orch/extra_arms.json)
SEEN = {"BANZ_DSV41_PROF_STEP": "1", "BANZ_HANG_REPORT": "1"}  # log lines only, in every arm (as run_ds13.py)
KERNEL_DIR = "tpc_elfs_ds"
SPEED_CONTEXT, SPEED_SECONDS, LONG_SECONDS = 4000, 900, 2700
RELEASE = re.compile(r"releases/([A-Za-z0-9_.-]+)/runner/banz_dsv41_runner")
MARKER = "live_stopped"  # in the session's arms folder while this session owns bringing live back
STARTED, STOPPED = "stop_started", "stopped"  # marker before and after a finished live stop
STOP_FAILED = "stop_failed: "  # marker and record text after a failed live stop: live stays down
LOCK = ORCH / "session.lock"  # every four card session takes it (card_run.sh, dsv41.card_script)
DEFAULT_RECORD = LOCK.with_name("forge_dsv41_stop_failed")  # beside the lock: seen by sessions from any checkout
LOUD = "live stop failed, live left down for a person"


def stage_env(stage: pathlib.Path) -> dict[str, str]:
    return {"RUNNER_BIN": f"{stage}/bin/banz_dsv41_runner", "RUNNER_LIB_DIR": f"{stage}/bin",
            "TPC_DIR": f"{stage}/{KERNEL_DIR}"}


def run_client(argv: list[str], out: pathlib.Path, timeout_s: int) -> int:
    """One client, its words in <out>.txt; 124 when it runs past its time."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".txt").open("w", encoding="utf-8") as said:
        try:
            return subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=said, stderr=subprocess.STDOUT,
                                  timeout=timeout_s, check=False).returncode
        except subprocess.TimeoutExpired:
            return 124


def path_problems(env: dict[str, str], mounts: list[str]) -> list[str]:
    """/mnt paths in the env that are missing or outside every mount of the arm container."""
    out = []
    for key, value in env.items():
        for path in re.findall(r"/mnt/[^\s:,;\"']+", value):
            if not any(path == m or path.startswith(m.rstrip("/") + "/") for m in mounts):
                out.append(f"{key}: {path} not mounted in the arm")
            elif not pathlib.Path(path).exists():
                out.append(f"{key}: {path} missing")
    return out


def live_release(spec: dict, conf: Callable[[], str]) -> str:
    """Release live runs: RUNNER_BIN of its container env, else the default of common.conf (read only then)."""
    env = dict(item.split("=", 1) for item in spec["Config"]["Env"])
    found = RELEASE.search(env.get("RUNNER_BIN") or conf())
    return found.group(1) if found else ""


def load_harness() -> tuple[ModuleType, ModuleType]:
    sys.path[:0] = [str(ORCH), str(CORERUN)]
    return importlib.import_module("ds_ablation_v5"), importlib.import_module("core_log")


def base_arm() -> dict:
    known = json.loads((ORCH / "extra_arms.json").read_text(encoding="utf-8"))
    if BASE_SOURCE not in known:
        raise ValueError(f"no arm {BASE_SOURCE} in {ORCH / 'extra_arms.json'}")
    return {"env": dict(known[BASE_SOURCE]["env"]), "args": dict(known[BASE_SOURCE].get("args", {}))}


def stop_record() -> pathlib.Path:
    """The lasting record of a failed live stop (FORGE_DSV41_STOP_RECORD, else beside the shared session lock)."""
    return pathlib.Path(os.environ.get("FORGE_DSV41_STOP_RECORD") or DEFAULT_RECORD)


def keep_record(reason: str) -> None:
    """Writes the record once, with time and reason; only a person removes it."""
    path = stop_record()
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {STOP_FAILED}{reason}\n", encoding="utf-8")


def refuse_on_record() -> None:
    path = stop_record()
    if path.is_file():
        raise runners.ArmFailed(f"refused: a live stop failed before ({path.read_text(encoding='utf-8').strip()}); "
                                f"check cards 0 to 3 (hl-smi, reset if needed), then clear it with: "
                                f"rm {shlex.quote(str(path))}")


def stop_live(harness: ModuleType, mark_stopped: Callable[[str], None]) -> None:
    """Marker stop_started, the stop, marker stopped. Any failure of the stop, a signal during it included, is a failed
    stop: kept in the record and the marker, live stays down. A SIGKILL leaves stop_started, read the same way."""
    mark_stopped(STARTED)
    try:
        harness.stop_fully(harness.LIVE)
    except SystemExit:
        fail_stop(mark_stopped, "interrupted during the stop")
        raise
    except Exception as err:  # a hung card can vanish from hl-smi: KeyError or ValueError in cards_empty
        fail_stop(mark_stopped, f"{type(err).__name__}: {err}")
        raise runners.ArmFailed(f"live {harness.LIVE} stop failed: {type(err).__name__}: {err}") from err
    mark_stopped(STOPPED)


def fail_stop(mark_stopped: Callable[[str], None], reason: str) -> None:
    keep_record(reason)
    mark_stopped(STOP_FAILED + reason)


def begin_session(harness: ModuleType, base_name: str, mark_stopped: Callable[[str], None]) -> dict:
    """Live's spec; refuses on the record of an earlier failed stop, when an arm runs, live is down or live runs another
    release; then stops live (stop_live). Whether to restore is decided at the end by the marker and what is true then
    (settle), never by the mark alone."""
    refuse_on_record()
    if harness.is_running(harness.ARM_NAME):
        raise runners.ArmFailed(f"{harness.ARM_NAME} is running: another session has the cards")
    if not harness.is_running(harness.LIVE):
        raise runners.ArmFailed(f"{harness.LIVE} is not running: another session has the cards")
    spec = json.loads(harness.run(["docker", "inspect", harness.LIVE]))[0]
    running = live_release(spec, lambda: COMMON_CONF.read_text(encoding="utf-8"))
    if running != base_name:
        raise runners.ArmFailed(f"live {harness.LIVE} runs {running or 'an unknown release'}, the tuner's base is "
                                f"{base_name}")
    stop_live(harness, mark_stopped)
    return spec


def say_left_down(reason: str) -> None:
    print(f"{LOUD} ({reason})", flush=True)


def restore_due(harness: object) -> bool:
    """A session that marked live stopped brings it back only when live is really down and no arm runs: restore_live
    stops and removes the arm container, which may be another session's."""
    return not harness.is_running(harness.LIVE) and not harness.is_running(harness.ARM_NAME)


def settle(harness: object, state: str) -> bool:
    """The end of a session from its marker state: after a finished stop live comes back when restore_due; any other
    state (stop_failed, or stop_started left by a kill) keeps the record and says so once. True when it restored."""
    if state == STOPPED:
        restore = restore_due(harness)
        if restore:
            harness.restore_live()
        return restore
    failed = state.startswith(STOP_FAILED)
    reason = state[len(STOP_FAILED):] if failed else f"the stop never finished (marker left at {state or 'nothing'})"
    say_left_down(reason)  # first: a full disk must not swallow the line
    try:
        keep_record(reason)
    except OSError as err:
        print(f"record of the failed stop not kept at {stop_record()}: {err}", flush=True)
    return False


def restore_if_marked(harness: object, work: pathlib.Path) -> bool:
    """After a tuner that died inside the lock: settle this session's marker if there is one. The marker goes; the
    record of a failed stop stays."""
    marker = pathlib.Path(work) / MARKER
    if not marker.is_file():
        return False
    restored = settle(harness, marker.read_text(encoding="utf-8").strip())
    marker.unlink()
    return restored


class HarnessRunner:
    """Runner of the tuner on the harness: run_arm boots one arm and runs its steps in place of the harness's bench."""

    def __init__(self, harness: object, log: object, arm: dict, seen: dict[str, str], work: pathlib.Path, *,
                 stage: pathlib.Path, counts: list[int], client: Callable[[list[str], pathlib.Path], int] | None = None,
                 long_client: Callable[[list[str], pathlib.Path], int] | None = None,
                 begin: Callable[[], dict] | None = None) -> None:
        self.harness, self.log, self.arm, self.seen, self.work = harness, log, arm, seen, pathlib.Path(work)
        self.stage, self.counts, self.begin = pathlib.Path(stage), list(counts), begin
        self.client = client or (lambda argv, out: run_client(argv, out, SPEED_SECONDS + 700))
        self.long_client = long_client or (lambda argv, out: run_client(argv, out, LONG_SECONDS))
        self.spec: dict | None = None
        self.closed = False
        self.live_stopped = False
        self.marker_state = ""
        self.arms: dict[str, dict] = {}
        self.steps: list[tuple] = []
        self.got: dict = {}
        self.fault: tuple[str, str] | None = None
        harness.bench = self.bench

    def env_for(self, changes: dict[str, str]) -> dict[str, str]:
        return {**self.arm["env"], **stage_env(self.stage), **self.seen, **changes}

    def mounts(self) -> list[str]:
        binds = (self.spec or {}).get("HostConfig", {}).get("Binds") or []
        return [str(ROOT), *(b.split(":")[0] for b in binds)]

    def run_arm(self, tag: str, changes: dict[str, str], steps: list[tuple]) -> dict:
        if self.spec is None:
            self.spec = self.begin() if self.begin else {}
        env = self.env_for(changes)
        lost = path_problems(env, self.mounts())
        if lost:
            raise runners.ArmFailed(f"{tag}: {'; '.join(lost)}")
        self.arms[tag] = {"env": env, "args": self.arm["args"]}
        (self.work / "extra_arms.json").write_text(json.dumps(self.arms, indent=1), encoding="utf-8")
        self.steps, self.got, self.fault = list(steps), {}, None
        self.harness.run_arm(self.spec, self.work, tag)
        return self.outcome(tag)

    def outcome(self, tag: str) -> dict:
        if self.fault is None and not self.got:
            log = self.work / f"runner_{tag}.log"
            hang = self.log.hang_line(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else ""
            self.fault = ("hang", hang) if hang else ("fault", "did not come up (see the runner log)")
        if self.fault and self.fault[0] == "hang":
            raise runners.ArmHang(f"{tag}: {self.fault[1]}")
        if self.fault:
            raise runners.ArmFailed(f"{tag}: {self.fault[1]}")
        return {"speed": self.got.get("speed"), "long": self.got.get("long", {})}

    def bench(self, work: pathlib.Path, tag: str) -> None:
        """Called by the harness while the arm is up; never raises, so the harness always stops the arm."""
        self.got = {"speed": None, "long": {}}
        url = f"http://127.0.0.1:{self.harness.ARM_PORT}"
        for step in self.steps:
            code, out = self.run_step(url, work, tag, step)
            if self.check(work, tag, code):
                return
            if step[0] == "speed":
                self.got["speed"] = results.read_speed(out, context=SPEED_CONTEXT)
            else:
                self.got["long"][step[1]] = results.read_long(out)

    def run_step(self, url: str, work: pathlib.Path, tag: str, step: tuple) -> tuple[int, pathlib.Path]:
        log = work / f"runner_{tag}.log"
        if step[0] == "speed":
            out = work / f"{tag}.json"
            argv = [sys.executable, "-I", str(CORE_CLIENT), url, str(log), str(out), "--steps", "ds",
                    "--chats", ",".join(map(str, self.counts)), "--contexts", str(SPEED_CONTEXT), "--rounds", "1",
                    "--seconds", str(SPEED_SECONDS)]
            return self.client(argv, out), out
        folder = work / f"{tag}_long_{step[1]}"
        argv = [sys.executable, "-I", str(LONG_CLIENT), str(LONG_GATE), str(LONG_TOOLS), url, str(step[1]), "all",
                str(folder)]
        return self.long_client(argv, folder / "summary.json"), folder / "summary.json"

    def check(self, work: pathlib.Path, tag: str, code: int) -> bool:
        """Records a hang (log line, client code 4 or past its time) or a fault; True when the arm must end."""
        log = work / f"runner_{tag}.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        hang = self.log.hang_line(text) or ("the client saw a hang line" if code == 4 else "")
        hang = hang or ("a client ran past its time" if code == 124 else "")
        faults = [f for f in self.log.switch_faults(text, self.arms[tag]["env"]) if f]
        if hang:
            self.fault = ("hang", hang)
        elif code != 0 or faults:
            self.fault = ("fault", "; ".join([*faults, *([f"client code {code}"] if code else [])]))
        return self.fault is not None

    def mark_live_stopped(self, state: str) -> None:
        """Marker state of this session's live stop (stop_started, stopped, stop_failed: reason): close() settles it;
        the marker lets card_run.sh do the same if the tuner dies."""
        self.live_stopped = True
        self.marker_state = state
        (self.work / MARKER).write_text(state + "\n", encoding="utf-8")

    def close(self) -> None:
        """Settles once, and only after this session began a live stop."""
        if self.closed:
            return
        self.closed = True
        if self.live_stopped:
            settle(self.harness, self.marker_state)
            (self.work / MARKER).unlink(missing_ok=True)


def make_runner(cfg: dict) -> HarnessRunner:
    harness, log = load_harness()
    work = pathlib.Path(cfg["out"]) / "arms"
    work.mkdir(parents=True, exist_ok=True)
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # a signal ends the session through close()
        signal.signal(signum, harness.stop_on_signal)
    runner = HarnessRunner(harness, log, base_arm(), SEEN, work, stage=pathlib.Path(cfg["stage"]),
                           counts=cfg["counts"])
    runner.begin = lambda: begin_session(harness, cfg["base_name"], runner.mark_live_stopped)
    return runner


def main(argv: list[str]) -> int:
    """dsv41_card.py --restore-if-marked WORK: run by card_run.sh inside the lock after the tuner, whatever its end."""
    if len(argv) != 2 or argv[0] != "--restore-if-marked":
        print("usage: dsv41_card.py --restore-if-marked WORK")
        return 2
    harness, _ = load_harness()
    print("live restored" if restore_if_marked(harness, pathlib.Path(argv[1])) else "nothing to restore")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
