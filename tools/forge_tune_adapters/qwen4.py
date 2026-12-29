"""Qwen4-35B-A3B adapter of the forge tuner: one card copies (TP1) in the card frames of speed4-orch.

The arm script qwen4_arm.sh boots live's container settings with the release wrapper moved to the stage (eight_lib.sh
boot and stop), runs the q4eight speed client (1 to 8 chats) and the q4eight long client (36 cases), and checks the
runner log with q4cl_check.py (hang and switch lines). Time estimates from run17.out and the q4gate summaries (12-23).
"""
from __future__ import annotations

import pathlib
import shlex
import subprocess

import banz_forge_tune_runners as runners

NAME = "qwen4"
STRATEGY = "single"  # an arm is a short boot: every candidate alone, base, on, base, on
NEEDS_CARD = True
DEFAULT_LAYOUT = "TP1"
LAYOUTS = {"TP1": list(range(1, 9))}
ACCURACY_CHATS = (8, 1)
KERNEL_DIR = "tpc_elfs_q4"
ARM_S = 100  # boot 25 s, curve 1 to 8 chats at 4,000 tokens and 256 answer tokens about 40 s, stop 33 s (run17.out)
LONG_S = 415  # 36 long cases: 385 to 427 s at 8 chats, 389 to 407 s at 1 chat (q4gate summaries 12-23)
# Limits (not estimates). The arm script gets STEP_S as FORGE_SPEED_S and FORGE_LONG_S; the rest mirror eight_lib.sh.
STEP_S = {"speed": 300, "long": 900}  # each client's timeout in qwen4_arm.sh run_step
WAIT_READY_S = 150 * (2 + 3)  # wait_ready: 150 polls, a 3 s curl limit and 2 s sleep each
STOP_S = 30 + 75 * 2  # stop_test: docker stop -t 30, then 75 card checks 2 s apart
BOOT_S = 6 * (WAIT_READY_S + STOP_S + 5)  # boot: six tries when the driver open gives -12, 5 s apart
CHECK_S = 120  # docker logs and q4cl_check.py after the steps
SPEED_STEP = "speed:4000:256"
ARM_SCRIPT = pathlib.Path(__file__).resolve().parent / "qwen4_arm.sh"
ORCH = pathlib.Path("/opt/banz-work")
QUEUES = {5: "queue_card5.sh", 7: "queue_card7.sh"}


def counts(layout: str) -> list[int]:
    if layout not in LAYOUTS:
        raise ValueError(f"{NAME} is tuned on {', '.join(LAYOUTS)} only, not {layout}")
    return list(LAYOUTS[layout])


def kernel_exists(stage: pathlib.Path, name: str) -> bool:
    return (pathlib.Path(stage) / KERNEL_DIR / f"{name}.o").is_file()


def fixed_switches() -> set[str]:
    """Switches an arm cannot change: none, the arm moves only folders in the wrapper copy and passes every switch."""
    return set()


def base_overlay() -> dict[str, str]:
    """Switches the arm sets beyond the live release: none, the arm runs live's own settings."""
    return {}


def frame_marker(card: int) -> str:
    if card not in QUEUES:
        raise ValueError(f"card {card} has no queue script; known: {sorted(QUEUES)}")
    return f"card{card}_live_down.sh"


def card_script(card: int, command: str, out: pathlib.Path) -> str:
    """Body of card_run.sh: refuses outside the card frame (its parent), then becomes the tuner. Live comes back
    through the frame, so out is not needed here."""
    marker = frame_marker(card)
    return (f"ps -o args= -p \"${{PPID}}\" | grep -qF {shlex.quote(marker)} || "
            f"{{ echo \"refused: start only inside {marker}\"; exit 2; }}\n"
            f"exec {command}\n")


def frame_problem(card: int | None) -> str:
    """Empty inside the card frame of queue_card<card>.sh, else why not."""
    if card is None:
        return "a card run needs --card"
    marker = frame_marker(card)
    return "" if marker in runners.parent_args() else f"not started by {marker}"


def queue_command(card: int, script: pathlib.Path, log: pathlib.Path) -> str:
    frame_marker(card)
    return (f"cd {shlex.quote(str(ORCH))} && setsid nohup bash {QUEUES[card]} {shlex.quote(str(script))} "
            f"> {shlex.quote(str(log))} 2>&1 </dev/null &")


def steps_arg(steps: list[tuple]) -> str:
    return ",".join(SPEED_STEP if s[0] == "speed" else f"long:{s[1]}" for s in steps)


def arm_limit_s(steps: list[tuple]) -> int:
    """Outer limit of one arm: the sum of the arm's own limits, so a slow healthy arm is never cut."""
    return BOOT_S + sum(STEP_S[s[0]] for s in steps) + STOP_S + CHECK_S


def leftover_container(card: int) -> str:
    name = f"speed4-card{card}-test"
    found = subprocess.run(["docker", "ps", "-aq", "-f", f"name=^{name}$"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, check=False).stdout.strip()
    return f"{name} still exists after the arm was stopped: live stays down for the frame's back check" if found else ""


def card_runner(cfg: dict) -> runners.ScriptRunner:
    frame_marker(cfg["card"])
    out = pathlib.Path(cfg["out"])

    def command(tag: str, steps: list[tuple], changes: dict[str, str]) -> list[str]:
        return ["env", f"FORGE_BASE_RELEASE={cfg['base_name']}", f"FORGE_SPEED_S={STEP_S['speed']}",
                f"FORGE_LONG_S={STEP_S['long']}", "bash", str(ARM_SCRIPT), str(cfg["card"]), str(cfg["port"]),
                str(cfg["stage"]), str(out), tag, steps_arg(steps), *[f"{k}={v}" for k, v in changes.items()]]

    return runners.ScriptRunner(command, lambda tag: out / tag / "speed.json",
                                lambda tag, chats: out / tag / f"long_{chats}" / "summary.json",
                                out / "arms.log", timeout_s=arm_limit_s, kill_grace_s=STOP_S + 30,
                                gone=lambda tag: leftover_container(cfg["card"]))
