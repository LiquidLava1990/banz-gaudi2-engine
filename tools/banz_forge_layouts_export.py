#!/usr/bin/env python3
"""Export of the layouts hooks in tools/banz_forge.py (the series export of the hooks).

    python3 -I tools/banz_forge_layouts_export.py export <base ref>   # pin: the base's tools/banz_forge.py, re-pin at
                                                                       # each rebase (export cc32d3a)
    python3 -I tools/banz_forge_layouts_export.py check               # a landing run step: exit 1 when stale

The patch turns the pinned base forge with every hook at its V1 form (HOOKS) into that base forge; its index line
names both git blobs, the second is the pin. The unit tests (test_banz_forge_layouts.py) apply it onto v1_text(our
forge), so they go red only when our hooks differ from the export. A hook added, changed or removed fails v1_text
until HOOKS names its V1 form.
"""
from __future__ import annotations

import difflib
import hashlib
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FORGE = pathlib.Path("tools/banz_forge.py")
PATCH = pathlib.Path("tools/banz_forge_layouts.patch")
MODE = "100644"
HOOKS: list[tuple[str, str, int]] = [  # (hook text in the forge, its V1 text, times it occurs)
    ("import functools\nimport importlib\nimport json\n", "import functools\nimport json\n", 1),
    ('forge_layouts = importlib.import_module("banz_forge_layouts")  # own module beside this file; '
     'BANZ_FORGE_LAYOUTS=0 is V1\n', "", 1),
    ('if scoring_func not in ("sigmoid", "softmax") + forge_layouts.router_score_funcs():',
     'if scoring_func not in ("sigmoid", "softmax"):', 1),
    ("    quant_summary, expert_wt_dtype = forge_layouts.expert_dtype_overlay(\n"
     "        root_cfg, text_cfg, _detect_quantization(root_cfg, text_cfg, weight_keys)\n    )\n",
     "    quant_summary, expert_wt_dtype = _detect_quantization(root_cfg, text_cfg, weight_keys)\n", 1),
    ("    spec = forge_layouts.apply(spec, root_cfg, text_cfg, weight_index, hf_dir, build_tp_topology)\n"
     "    is_mla, supported_tp, default_tp = forge_layouts.lever_inputs(spec, is_mla)\n", "", 1),
    ("forge_layouts.representative_layers(spec) or _pick_representative_2_layers(spec)",
     "_pick_representative_2_layers(spec)", 1),
    ("forge_layouts.tier2_shards(spec, weight_index) or _extract_tier2_shards(", "_extract_tier2_shards(", 1),
    ("f\"5. Re-run deterministic greedy token parity + p50/p99 decode latency check on "
     "{forge_layouts.tier3_target(spec, tp) or 'Node A (modules 4,5,6,7)'}.\",",
     "\"5. Re-run deterministic greedy token parity + p50/p99 decode latency check on Node A (modules 4,5,6,7).\","
     , 1),
    ("forge_layouts.rank_gib(spec, tp) or round(", "round(", 1),
    ("    return forge_layouts.default_modules(spec, tp) or default_mods\n", "    return default_mods\n", 1),
    ('    return forge_layouts.finish_wrapper("\\n".join(lines) + "\\n", spec)\n',
     '    return "\\n".join(lines) + "\\n"\n', 1),
    ("forge_open.write_spec(forge_layouts.split_to_layouts_file(spec, target), ", "forge_open.write_spec(spec, ", 1),
    ("    spec = forge_layouts.load_spec(args.spec_json)\n",
     '    spec = json.loads(args.spec_json.read_text(encoding="utf-8"))\n', 2),
]


def v1_text(forge: str) -> str:
    """The forge with every hook at its V1 form; refuses when a hook is not where HOOKS says or one is left over."""
    for hook, v1, times in HOOKS:
        found = forge.count(hook)
        if found != times:
            raise ValueError(f"hook found {found} times, HOOKS says {times}: {hook[:70]!r}; name its V1 form in HOOKS")
        forge = forge.replace(hook, v1)
    if "forge_layouts" in forge:
        at = forge.index("forge_layouts")
        raise ValueError(f"a hook HOOKS does not name: {forge[max(0, at - 80):at + 60]!r}")
    return forge


def blob_hash(data: bytes) -> str:
    """The git blob hash of these bytes (what `git hash-object` prints), without git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def render_patch(base: str) -> str:
    """A git style patch from v1_text(base) to base, its index line naming both blobs (the second is the pin)."""
    v1 = v1_text(base)
    head = [f"diff --git a/{FORGE.as_posix()} b/{FORGE.as_posix()}\n",
            f"index {blob_hash(v1.encode('utf-8'))}..{blob_hash(base.encode('utf-8'))} {MODE}\n"]
    body = difflib.unified_diff(v1.splitlines(keepends=True), base.splitlines(keepends=True),
                                f"a/{FORGE.as_posix()}", f"b/{FORGE.as_posix()}")
    return "".join(head) + "".join(body)


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def pinned_blob(patch: str) -> str:
    found = re.search(r"^index [0-9a-f]{40}\.\.([0-9a-f]{40}) ", patch, re.M)
    if not found:
        raise ValueError(f"{PATCH} has no index line: run export <base ref>")
    return found.group(1)


def main(argv: list[str]) -> int:
    if not (len(argv) == 2 and argv[0] == "export") and argv != ["check"]:
        print(__doc__)
        return 2
    try:
        if argv[0] == "export":
            text = render_patch(git("cat-file", "blob", git("rev-parse", f"{argv[1]}:{FORGE.as_posix()}").strip()))
            (REPO_ROOT / PATCH).write_bytes(text.encode("utf-8"))
            print(f"layouts export: wrote {PATCH} from {argv[1]}:{FORGE.as_posix()} (pin {pinned_blob(text)})")
            return 0
        committed = (REPO_ROOT / PATCH).read_text(encoding="utf-8")
        stale = render_patch(git("cat-file", "blob", pinned_blob(committed))) != committed
    except (OSError, ValueError) as err:
        print(f"layouts export: {err}")
        return 1
    print("layouts export: " + ("out of date: run export <base ref>" if stale else "current"))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
