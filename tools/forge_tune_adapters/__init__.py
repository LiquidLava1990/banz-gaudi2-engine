"""Model adapters of the forge tuner (tools/banz_forge_tune.py). The only place where a model is named.

An adapter is a module here that sets NAME; helper modules (no NAME line) are not adapters. An adapter may also set
ALIASES (a tuple of string literals) so dashed model ids resolve to the module. An adapter has: NAME,
STRATEGY ("single": each candidate alone; "groups": all at once first, see banz_forge_tune_groups.py), NEEDS_CARD,
DEFAULT_LAYOUT, LAYOUTS {layout: chat counts}, ACCURACY_CHATS, KERNEL_DIR, ARM_S and LONG_S (time estimates of one arm
and one long step, s), counts(layout), kernel_exists(stage, name), fixed_switches() (switches an arm cannot change),
base_overlay(), card_script(card, command, out) (body of card_run.sh: the frame, the tuner, live back),
frame_problem(card) (empty inside the frame), queue_command(card, script, log) and card_runner(cfg).
"""
from __future__ import annotations

import importlib
import pathlib
import re
from types import ModuleType

HERE = pathlib.Path(__file__).resolve().parent
NAME_LINE = re.compile(r"^NAME = ", re.MULTILINE)
NAME_VALUE = re.compile(r"""^NAME = ["']([^"']+)["']""", re.MULTILINE)
ALIASES_LINE = re.compile(r"^ALIASES = \(([^)]*)\)", re.MULTILINE)
STR_LITERAL = re.compile(r"""["']([^"']+)["']""")


def _module_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for path in sorted(HERE.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        text = path.read_text(encoding="utf-8")
        if not NAME_LINE.search(text):
            continue
        mapping[path.stem] = path.stem
        match_name = NAME_VALUE.search(text)
        if match_name:
            mapping.setdefault(match_name.group(1), path.stem)
        match_aliases = ALIASES_LINE.search(text)
        if match_aliases:
            for alias in STR_LITERAL.findall(match_aliases.group(1)):
                mapping.setdefault(alias, path.stem)
    return mapping


def known() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.py")
                  if not p.stem.startswith("_") and NAME_LINE.search(p.read_text(encoding="utf-8")))


def load(name: str) -> ModuleType:
    mapping = _module_map()
    stem = mapping.get(name)
    if stem is None:
        raise ValueError(f"no tuner adapter {name!r}; known: {', '.join(sorted(mapping))}")
    return importlib.import_module(f"{__name__}.{stem}")
