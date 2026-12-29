"""Muse-Glimmer-1.5-30B adapter of the forge tuner: single-card TP1 replica matching mg6-abl-20261226.

One copy runs per released card in ALLOWED_CARDS (4, 5, 6, 7), matching mg6.json and spec.json.
Every arm uses a single-card lock (card<n>.lock) and explicit FORGE_FRAME guard; cards outside
ALLOWED_CARDS are refused.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess

import banz_forge_tune_runners as runners

NAME = "muse-glimmer-1.5-30b"
ALIASES = ("muse_glimmer",)
STRATEGY = "single"
NEEDS_CARD = True
DEFAULT_LAYOUT = "TP1"
ALLOWED_CARDS = (4, 5, 6, 7)
CARD_PORTS = {4: 18264, 5: 18265, 6: 18266, 7: 18267}
ROUTER_PORT = 18276
LAYOUTS = {"TP1": list(range(1, 17))}
ACCURACY_CHATS = (8, 1)
KERNEL_DIR = "tpc_elfs"
ARM_S = 120
LONG_S = 420
STEP_S = {"speed": 300, "long": 900}
STOP_S = 60 + 75 * 2
BOOT_S = 6 * (300 + STOP_S + 5)
CHECK_S = 120

RELEASE_NAME = "mg6-abl-20261226"
ARM_SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "mg_arm.sh"
RELEASE_DIR = pathlib.Path("/opt/banz-f1/release")
MG_ENV = RELEASE_DIR / "mg.env"
MG_CONF = RELEASE_DIR / "mg6.json"
MG_SPEC = RELEASE_DIR / "spec.json"
LOCK_DIR = pathlib.Path("/opt/banz-work")
CONTAINER_PREFIX = "banz-f1-muse6"
FRAME_PREFIX = "mg-card"

CONTEXT = 262144
PROMPT_ROWS = 64
ROWS = 257
KEEP_ROWS = 16384

_ASSIGN = re.compile(r"^[ \t]*(?:export[ \t]+)?([A-Z][A-Z0-9_]*)=(.*)$", re.MULTILINE)


def _require_card(card: int | None) -> int:
    if isinstance(card, bool) or not isinstance(card, int):
        raise ValueError(f"{NAME} requires an integer card in {ALLOWED_CARDS}, got {card!r}")
    if card not in ALLOWED_CARDS:
        raise ValueError(f"card {card} is not allowed for {NAME}; allowed cards: {ALLOWED_CARDS}")
    return card


def lock_path(card: int) -> pathlib.Path:
    checked = _require_card(card)
    return LOCK_DIR / f"card{checked}.lock"


def frame_name(card: int) -> str:
    checked = _require_card(card)
    return f"{FRAME_PREFIX}{checked}"


def counts(layout: str) -> list[int]:
    if layout not in LAYOUTS:
        raise ValueError(f"{NAME} is tuned on {', '.join(LAYOUTS)} only, not {layout}")
    return list(LAYOUTS[layout])


def kernel_exists(stage: pathlib.Path, name: str) -> bool:
    return (pathlib.Path(stage) / KERNEL_DIR / f"{name}.o").is_file()


def read_env_file(path: pathlib.Path = MG_ENV) -> dict[str, str]:
    out: dict[str, str] = {}
    text = pathlib.Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN.match(stripped)
        if not match:
            continue
        key, raw = match.group(1), match.group(2).strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("\"", "'"):
            raw = raw[1:-1]
        out[key] = raw
    return out


def fixed_switches() -> set[str]:
    """Module visibility switches are locked by the release wrapper and cannot be altered by an arm."""
    return {"BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"}


def base_overlay() -> dict[str, str]:
    """Switches set by the mg6 release environment file."""
    return {k: v for k, v in read_env_file(MG_ENV).items() if k.startswith("BANZ_")}


def release_info() -> dict[str, object]:
    """Return validated metadata from mg6.json and spec.json."""
    conf = json.loads(MG_CONF.read_text(encoding="utf-8"))
    spec = json.loads(MG_SPEC.read_text(encoding="utf-8"))
    copies = conf.get("copies", [])
    modules = [int(c["module"]) for c in copies]
    for mod in modules:
        _require_card(mod)
    return {
        "name": RELEASE_NAME,
        "model_id": spec["model_id"],
        "pack": conf["pack"],
        "draft": conf["draft"],
        "context": int(conf["context"]),
        "chats": int(conf["chats"]),
        "rows": int(conf["rows"]),
        "prompt_rows": int(conf["prompt_rows"]),
        "keep_rows": int(conf["keep_rows"]),
        "modules": modules,
        "ports": [int(c["port"]) for c in copies],
        "router_port": int(conf["router"]["port"]),
    }


def card_script(card: int, command: str, out: pathlib.Path) -> str:
    """Body of card_run.sh: takes card<n>.lock (refuses when busy), runs the tuner under FORGE_FRAME."""
    checked = _require_card(card)
    lock = shlex.quote(str(lock_path(checked)))
    frame = frame_name(checked)
    inner = f"FORGE_FRAME={frame} {command}"
    return (
        f"flock -n {lock} true || {{ echo \"refused: another session holds {lock}\"; exit 1; }}\n"
        f"exec flock -n {lock} bash -c {shlex.quote(inner)}\n"
    )


def frame_problem(card: int | None) -> str:
    """Empty when card is allowed and running inside its FORGE_FRAME, else explanation."""
    if card is None:
        return "a card run needs --card"
    try:
        frame = frame_name(card)
    except ValueError as err:
        return str(err)
    return "" if os.environ.get("FORGE_FRAME") == frame else f"not started by card_run.sh under {lock_path(card)}"


def queue_command(card: int, script: pathlib.Path, log: pathlib.Path) -> str:
    _require_card(card)
    return f"setsid nohup bash {shlex.quote(str(script))} > {shlex.quote(str(log))} 2>&1 </dev/null &"


def arm_limit_s(steps: list[tuple]) -> int:
    return BOOT_S + sum(STEP_S[s[0]] for s in steps) + STOP_S + CHECK_S


def leftover_container(card: int) -> str:
    checked = _require_card(card)
    name = f"{CONTAINER_PREFIX}-m{checked}-test"
    found = subprocess.run(
        ["docker", "ps", "-aq", "-f", f"name=^{name}$"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{name} still exists after the arm was stopped" if found else ""


def card_runner(cfg: dict) -> runners.ScriptRunner:
    checked = _require_card(cfg.get("card"))
    out = pathlib.Path(cfg["out"])
    def command(tag: str, steps: list[tuple], changes: dict[str, str]) -> list[str]:
        step_arg = ",".join(
            f"speed:{CONTEXT}:256" if s[0] == "speed" else f"long:{s[1]}" for s in steps
        )
        return [
            "env",
            f"FORGE_BASE_RELEASE={cfg['base_name']}",
            f"FORGE_CARD={checked}",
            f"BANZ_ALLOWED_MODULES={checked}",
            f"HABANA_VISIBLE_MODULES={checked}",
            f"FORGE_SPEED_S={STEP_S['speed']}",
            f"FORGE_LONG_S={STEP_S['long']}",
            "bash",
            str(ARM_SCRIPT),
            str(checked),
            str(cfg["port"]),
            str(cfg["stage"]),
            str(out),
            tag,
            step_arg,
            *[f"{k}={v}" for k, v in changes.items()],
        ]

    return runners.ScriptRunner(
        command,
        lambda tag: out / tag / "speed.json",
        lambda tag, chats: out / tag / f"long_{chats}" / "summary.json",
        out / "arms.log",
        timeout_s=arm_limit_s,
        kill_grace_s=STOP_S + 30,
        gone=lambda tag: leftover_container(checked),
    )
