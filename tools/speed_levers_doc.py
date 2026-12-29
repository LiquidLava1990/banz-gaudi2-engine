"""SPEED_LEVERS.md from the lever register: per model, the tunable switches by state (live, candidate, off, wrong) with
value, layouts, needs, text change, web rows and reason; other kinds and switches not judged yet are counted only.
Written by `lever_register.py doc` (and by seed); `lever_register.py check` fails when the file is stale. Stdlib only.
"""
from __future__ import annotations

import lever_register as reg

TITLE = "# Speed levers"
SPDX = "<!-- SPDX-License-Identifier: Apache-2.0 -->"
HEAD = ("Written by tools/lever_register.py doc from levers/register.json: generated, do not edit by hand. States: live "
        "(set in the live release), candidate (to try, `banz_forge.py tune`), off (kept off for the reason given), "
        "wrong (a value known to be bad).")
LISTED_STATES = ("live", "candidate", "off", "wrong")
COLUMNS = ("| switch | value | kind | layouts | needs | text | web | reason |\n"
           "|---|---|---|---|---|---|---|---|")


def cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def needs_text(entry: dict, status: dict) -> str:
    needs = entry["needs"]
    parts = [f"kernel {k}" for k in needs["kernels"]]
    parts += [f"{k}={v}" for k, v in sorted(needs["switches"].items())]
    parts += [f"firmware {needs['firmware']}"] if needs["firmware"] else []
    parts += [f"spec {s}" for s in needs["spec"]]
    parts += [f"set with {k}={v}" for k, v in sorted(status.get("with", {}).items())]
    return "; ".join(parts)


def row(entry: dict, status: dict) -> str:
    web = (status.get("web") or entry["web"])[:2]
    fields = (entry["name"], status.get("value", ""), entry["kind"], ",".join(entry["layouts"]),
              needs_text(entry, status), entry["text"], " ".join(web), status.get("reason", ""))
    return "| " + " | ".join(cell(f) for f in fields) + " |"


def model_section(model: str, family: dict, levers: list[dict]) -> list[str]:
    judged = [(e, e["status"][model]) for e in levers if e["status"].get(model, {}).get("state") in LISTED_STATES]
    listed = [(e, s) for e, s in judged if e["kind"] in reg.TUNABLE_KINDS]
    counts = ", ".join(f"{st} {sum(1 for _, s in listed if s['state'] == st)}" for st in LISTED_STATES)
    lines = [f"## {model} (layouts {', '.join(family.get('layouts', []))})", "",
             f"Tunable switches: {counts}. Other kinds with a state (operational, debug, path): "
             f"{len(judged) - len(listed)}.", ""]
    for state in LISTED_STATES:
        rows = [row(e, s) for e, s in sorted(listed, key=lambda p: p[0]["name"]) if s["state"] == state]
        if rows:
            lines += [f"### {state}", "", COLUMNS, *rows, ""]
    return lines


def note_text(notes: list[dict]) -> str:
    return " ".join(f"{n['text']} ({n['source']})" for n in notes)


def keys_section(keys: list[dict]) -> list[str]:
    rows = [f"| `{k['name']}` | {cell('; '.join(k['where']))} | {cell(note_text(k['notes']))} |" for k in keys]
    knobs = [f"- `{k['name']}`" + (f": {note_text(k['notes'])}" if k["notes"] else "") for k in keys
             if "autotune knob" in k["where"]]
    return (["## Lever keys", "", f"{len(keys)} lever keys beside the switches (`--lever`, `--levers`, spec `levers`, "
             "runner keys), read from the code by tools/lever_keys.py.", "",
             "| key | where | notes |", "|---|---|---|", *rows, ""]
            + ["## Autotune knobs", "", *knobs, ""])


def notes_section(register: dict) -> list[str]:
    switch = [f"- {e['name']}: {note_text(e['notes'])}" for e in register["levers"] if e.get("notes")]
    general = [f"- {n['text']} ({n['source']})" for n in register.get("notes", [])]
    out = ["## Switch notes", "", *switch, ""] if switch else []
    return out + (["## Notes", "", *general, ""] if general else [])


def render(register: dict, families: dict) -> str:
    levers = register["levers"]
    judged = {j: sum(1 for e in levers if e["judged"] == j) for j in reg.JUDGED}
    unjudged = [e for e in levers if e["judged"] == "no"]
    kinds = ", ".join(f"{k} {sum(1 for e in unjudged if e['kind'] == k)}" for k in reg.KINDS)
    lines = [TITLE, "", SPDX, HEAD, "",
             f"{len(levers)} switches read by the engine: judged by hand {judged['hand']}, from releases "
             f"{judged['release']}, not judged {judged['no']}.", ""]
    for model, family in families["models"].items():
        lines += model_section(model, family, levers)
    lines += ["## Not judged", "", f"{len(unjudged)} switches have generated entries only, by kind: {kinds}. "
              "`lever_register.py show NAME` prints one.", ""]
    lines += keys_section(register.get("keys", [])) + notes_section(register)
    return "\n".join(lines)
