"""DeepSeek-V4.1-Flash adapter of the forge tuner: four cards (EP4, TP4) at the gate plan's chat counts.

Every arm is one boot of about 7 minutes and the engine takes no switch change at run time, so this adapter tunes in
groups (banz_forge_tune_groups.py): all candidates at once first, leave one out only where the group's gain does not
add up. Card runs: dsv41_card.py drives the ds_ablation_v5.py harness under speed4-orch/session.lock (card_run.sh
takes the lock and marks the frame). The arm's base is live's container plus the core stage's base arm of run_ds13.py
(BASE_SOURCE); switches the live wrapper's best_config.env sets hard cannot change in an arm and are not tried.
Dry runs use recorded core client results (speed4-core/dsfast/runs/*/<arm>.json) and long gate summaries.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex

from forge_tune_adapters import dsv41_card as card

NAME = "dsv41"
STRATEGY = "groups"
NEEDS_CARD = False  # the whole four card set, taken through session.lock
DEFAULT_LAYOUT = "EP4"
LAYOUTS = ("EP4", "TP4")
ACCURACY_CHATS = (8, 1)
KERNEL_DIR = card.KERNEL_DIR
ARM_S = 420  # 5.6 to 6.4 min an arm in dsfast/runs/short2 (boot, 12 points at 4,000 tokens, stop), 9 counts ESTIMATE
LONG_S = 1000  # 36 long cases at 1 chat took 944 s on ds3b4 (GW_DSV41_DS3B4_LONG_GATE)
TREE = pathlib.Path(__file__).resolve().parents[2]
BEST_CFG = pathlib.Path("/opt/banz-f1/deploy/dsv41/best_config.env")
LOCK = card.LOCK  # one setting: the failed stop record sits beside it
FRAME = "dsv41-session"
ASSIGN = re.compile(r"^[ \t]*(?:export[ \t]+)?(BANZ_[A-Z0-9_]+)=(.*)$", re.MULTILINE)


def counts(layout: str) -> list[int]:
    if layout not in LAYOUTS:
        raise ValueError(f"{NAME} is tuned on {', '.join(LAYOUTS)} only, not {layout}")
    rules = json.loads((TREE / "gates" / "curve_rules.json").read_text(encoding="utf-8"))
    return list(rules["layouts"][layout]["plan_counts"])


def kernel_exists(stage: pathlib.Path, name: str) -> bool:
    return (pathlib.Path(stage) / KERNEL_DIR / f"{name}.o").is_file()


def hard_set(text: str) -> set[str]:
    """Switches a wrapper file sets without the ${NAME:-default} form, so the container env cannot change them."""
    return {m.group(1) for m in ASSIGN.finditer(text) if not m.group(2).lstrip("\"'").startswith("${" + m.group(1))}


def fixed_switches() -> set[str]:
    return hard_set(BEST_CFG.read_text(encoding="utf-8"))


def base_overlay() -> dict[str, str]:
    """Switches the base arm sets beyond the live release: they count as base when candidates are planned."""
    return {k: v for k, v in card.base_arm()["env"].items() if k.startswith("BANZ_")}


def card_script(card_no: int | None, command: str, out: pathlib.Path) -> str:
    """Body of card_run.sh: takes session.lock (refuses when another session holds it), runs the tuner with the frame
    mark, then, still inside the lock and whatever the tuner's end (even killed outright), brings live back if this
    session's marker says it stopped live. Only a kill of the lock holder itself skips that; then live stays down."""
    lock = shlex.quote(str(LOCK))
    restore = f"python3 -I {shlex.quote(str(card.__file__))} --restore-if-marked {shlex.quote(str(out / 'arms'))}"
    inner = f"FORGE_FRAME={FRAME} {command}; code=$?; {restore}; exit $code"
    return (f"flock -n {lock} true || {{ echo \"refused: another session holds {LOCK}\"; exit 1; }}\n"
            f"exec flock -n {lock} bash -c {shlex.quote(inner)}\n")


def frame_problem(card_no: int | None) -> str:
    return "" if os.environ.get("FORGE_FRAME") == FRAME else f"not started by card_run.sh under {LOCK}"


def queue_command(card_no: int | None, script: pathlib.Path, log: pathlib.Path) -> str:
    return f"setsid nohup bash {shlex.quote(str(script))} > {shlex.quote(str(log))} 2>&1 </dev/null &"


def card_runner(cfg: dict) -> card.HarnessRunner:
    return card.make_runner(cfg)
