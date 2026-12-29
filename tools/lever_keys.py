"""Lever keys of the engine beside the BANZ_ switches, read from the code with the parsers the forge tests use:
the canonical catalog (engine/src/speed_levers.cpp), the runner EngineLevers keys (struct fields and parse_kv keys) of
the three runners, and the autotune knobs (engine/include/banz/autotune_cache.hpp). Stdlib only.
"""
from __future__ import annotations

import pathlib
import re

import banz_forge_run as forge_run
import check_default_profile as default_profile
import check_model_parity as parity

RUNNERS = ("banz_glm53_runner.cpp", "banz_qwen4_runner.cpp", "banz_qwen4_tp_runner.cpp")
# EngineLevers fields declared over several lines, which the field parser does not see (as the lever coverage test).
MULTILINE_FIELDS = ("kda_wy_shared_tmpl", "kda_wy_f32_io", "kda_wy_f32_aux", "kda_wy_delta_hilo")


def runner_keys(path: pathlib.Path) -> set[str]:
    keys = set(default_profile.parse_runner_engine_levers(path))
    return keys | parity.runner_lever_keys(parity.runner_lever_source(path))


def scan_keys(root: pathlib.Path) -> dict[str, list[str]]:
    """Every lever key with where it is defined: canonical, runner <file>, autotune knob."""
    found: dict[str, set[str]] = {}
    for item in parity.parse_speed_lever_catalog(root / "engine" / "src" / "speed_levers.cpp"):
        found.setdefault(item["name"], set()).add("canonical")
    for runner in RUNNERS:
        for key in runner_keys(root / "tools" / runner):
            found.setdefault(key, set()).add(f"runner {runner}")
    for key in MULTILINE_FIELDS:
        found.setdefault(key, set()).add("runner (multi line field)")
    header = root / "engine" / "include" / "banz" / "autotune_cache.hpp"
    for key in forge_run.load_knob_registry(header):
        found.setdefault(key, set()).add("autotune knob")
    return {k: sorted(v) for k, v in sorted(found.items())}
