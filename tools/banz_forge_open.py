#!/usr/bin/env python3
"""What a model does that neither its config.json nor its tensor names say: asked, answered from the model's reference
code, or left open. The spec writer never fills one of these in by itself.

A question (tools/forge_open_facts.json) is closed by a config key or tensor name, by --set, by a spec that is served for
the same model type, or by a written answer. A written answer names the function and the line of the reference code that
prove it; the line is looked up again on every run, and an answer whose line is gone is open again. This file names no
model: model types stand in the JSON file only.
"""
from __future__ import annotations

import ast
import copy
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402

FACTS_PATH = TOOLS_DIR / "forge_open_facts.json"
UNKNOWN = "UNKNOWN"  # no reader takes it: not a boolean, not a number, no form the engine builds
NONE = "none"        # an answer: the model does not do this, the spec has no field for it


@lru_cache(maxsize=1)
def load() -> Dict[str, Any]:
    return json.loads(FACTS_PATH.read_text(encoding="utf-8"))


def reference_files(folder: Path, model_type: str) -> List[Path]:
    """Reference code of a model type on this machine: beside the checkpoint first, then the library folders."""
    kind = re.sub(r"_text$", "", model_type)
    beside = [p for sub in (folder, folder / "inference") for p in (*sorted(sub.glob("modeling_*.py")), sub / "model.py")]
    library = [Path(root) / kind / f"modeling_{kind}.py" for root in load()["reference_roots"]]
    return [p for p in (*beside, *library) if p.is_file()]


@lru_cache(maxsize=None)
def functions(path: Path) -> Tuple[Tuple[str, int, Tuple[str, ...]], ...]:
    """(Class.function, first line, its lines) of every function of a Python file, in order."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines, out = text.splitlines(), []

    def walk(node: ast.AST, prefix: str) -> None:
        for sub in ast.iter_child_nodes(node):
            if isinstance(sub, ast.ClassDef):
                walk(sub, f"{prefix}{sub.name}.")
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((prefix + sub.name, sub.lineno, tuple(lines[sub.lineno - 1:sub.end_lineno])))

    try:
        walk(ast.parse(text), "")
    except SyntaxError:
        return ()
    return tuple(out)


def _lines(code: Sequence[Path]) -> Iterator[Tuple[Path, str, int, str]]:
    skip = re.compile(load()["skip_places"])
    for path in code:
        for name, first, body in functions(path):
            if not skip.search(name):
                yield from ((path, name, first + i, line) for i, line in enumerate(body))


def look_for(question: Dict[str, Any], code: Sequence[Path]) -> str:
    """Where a person reads the answer: file:line and function of the first line that fits, best word first."""
    if not code:
        return "no reference code on this machine: get the model's modeling file, then give it with --reference FILE"
    for word in question["look"]:
        for path, name, num, line in _lines(code):
            if re.search(word, line):
                return f"{path}:{num} {name}"
    return f"{code[0]}: no line looks like it, read the whole forward pass"


def check_answer(row: Dict[str, Any], code: Sequence[Path]) -> Tuple[str, str]:
    """(holds | moved | not checked, place) of a written answer against the reference code on this machine."""
    mine = [p for p in code if p.name == row["file"]]
    if not mine:
        return "not checked", f"{row['file']} {row['in']}: not on this machine"
    for path, name, num, line in _lines(mine):
        if name == row["in"] and row["says"] in line:
            return "holds", f"{path.name}:{num} {name}"
    return "moved", f"{row['file']} {row['in']} no longer has the line {row['says']!r}"


def answer_rows(text_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The written answers of a config's model type, each with its value (`value_of` names a config key)."""
    rows = load()["answers"].get(str(text_cfg.get("model_type", "")).lower(), [])
    return [{**r, "value": r["value"] if "value" in r else text_cfg.get(r["value_of"])} for r in rows]


def set_field(spec: Dict[str, Any], dotted: str, value: Any) -> None:
    *heads, last = dotted.split(".")
    cur = spec
    for key in heads:
        cur = cur.setdefault(key, {})
    cur[last] = value


def put_answers(spec: Dict[str, Any], text_cfg: Dict[str, Any]) -> None:
    """Written answers into a spec; a config key that says something else stays and is no answer's business."""
    for row in answer_rows(text_cfg):
        if row["value"] is not None:
            set_field(spec, row["path"], row["value"])


def applies(spec: Dict[str, Any], question: Dict[str, Any]) -> bool:
    val = fit.get_path(spec, question["when"]["path"]) if "when" in question else True
    return val is not fit.MISSING and bool(val)


def drop_none(spec: Dict[str, Any], path: str) -> None:
    """The answer "none": the block of the field goes, the engine reads its absence as "not done"."""
    *heads, _last = path.split(".")
    parent = fit.get_path(spec, ".".join(heads[:-1]))
    if isinstance(parent, dict):
        parent.pop(heads[-1], None)


def ask(spec: Dict[str, Any], assumed: Sequence[str], settled: Sequence[str], code: Sequence[Path],
        text_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The open questions of a spec. `assumed`: values the writer gave without a key or tensor. `settled`: paths a person
    or a served spec of the same model type answers."""
    answers = {r["path"]: r for r in answer_rows(text_cfg)}
    out = []
    for question in load()["questions"]:
        path = question["path"]
        given = fit.get_path(spec, path) is not fit.MISSING and path not in assumed and path not in answers
        if not applies(spec, question) or path in settled or given:
            continue
        state, place = check_answer(answers[path], code) if path in answers else ("none", "")
        if state in ("holds", "not checked"):
            continue
        look = look_for(question, code)
        out.append({"path": path, "ask": question["ask"], "look": look if state == "none" else f"{place}; now see {look}"})
    return out


def draft_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}.draft.json")


def write_spec(spec: Dict[str, Any], rows: Sequence[Dict[str, Any]], out: Path) -> Path:
    """The spec to `out` when nothing is open; else a draft beside it, its open fields UNKNOWN, and `out` is not touched."""
    doc, where = copy.deepcopy(spec), draft_path(out) if rows else out
    for row in rows:
        set_field(doc, row["path"], UNKNOWN)
    where.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    return where


def print_open(rows: Sequence[Dict[str, Any]]) -> None:
    for row in rows:
        print(f"  OPEN     {row['path']}: {row['ask']}\n             look: {row['look']}\n"
              f"             then: --set {row['path']}=...")


def told(where: Path, rows: Sequence[Dict[str, Any]], out: Path) -> str:
    if not rows:
        return f"wrote {where}"
    old = f"; {out} is an older file and was not touched" if out.exists() else ""
    return f"NOT READY: {len(rows)} open questions, only a draft was written: {where}{old}"


def leaves(val: Any, name: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(val, dict) and val:
        for key, sub in val.items():
            yield from leaves(sub, f"{name}.{key}" if name else key)
    else:
        yield name, val


def explains(reason: Dict[str, Any], forged: Dict[str, Any], served: Any) -> bool:
    """A reason may pin the served value, or name the forged field that must hold the same."""
    if "same_as" in reason:
        return fit.get_path(forged, reason["same_as"]) == served
    return "served" not in reason or reason["served"] == served


def unexplained(forged: Dict[str, Any], served: Dict[str, Any], kind: str) -> List[str]:
    """Fields of the forged spec that differ from the served one and have no reason in the facts file."""
    a, b = dict(leaves(forged)), dict(leaves(served))
    reasons = {**load()["differences"].get("every model", {}), **load()["differences"].get(kind, {})}
    out = []
    for path in sorted(set(a) | set(b)):
        x, y = a.get(path, "absent"), b.get(path, "absent")
        if x == y and isinstance(x, bool) == isinstance(y, bool):
            continue
        if not any(re.fullmatch(p, path) and explains(r, forged, y) for p, r in reasons.items()):
            out.append(f"{path}: forged {json.dumps(x)[:80]}, served {json.dumps(y)[:80]}")
    return out
