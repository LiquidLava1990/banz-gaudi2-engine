#!/usr/bin/env python3
"""Account for every key of a checkpoint's config.json: carried into the spec, needed later (an optional job), not
needed (with the reason), or refused with a message. Nothing drops out in silence.

"Carried" is proved, not declared: the key is changed, the spec is written again (banz_forge.build_model_spec, then the
fills of tools/forge_config_keys.json), and a field of the spec must move. A key no field follows needs a rule in that
file; without a rule it is refused.

    python3 -I tools/banz_forge_keys.py MODEL_DIR [--json]        exit 1 when a key is refused

This file names no model: every rule is a config key, a tensor name pattern or a spec path in the JSON file.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402

RULES_PATH = TOOLS_DIR / "forge_config_keys.json"
PARSER_PATH = TOOLS_DIR.parent / "engine" / "src" / "layer_graph.cpp"
SECTIONS = {"text_config": "text", "vision_config": "vision", "quantization_config": "quant"}
# spec blocks that are labels, tuned switches or sizes guessed from the config: a change there proves nothing
LABELS = ("levers", "runner_levers", "tp1_runner_levers", "hf_reference", "family", "thinking_efforts", "model_id", "context_regimes", "sharding")
ENGINE_ROOTS = ("architecture.", "dimensions.", "layer_schedule.", "decode_loop.", "kv_cache.")
PROBE_DIR = "/nonexistent/probe"  # no shard headers are read while a key is probed
EXTRA_EXPERT = re.compile(r"\.experts\.[1-9]\d*\.")
Raw = Tuple[str, ...]
CASTS: Dict[str, Callable[[Any], Any]] = {
    "int": int, "float": float, "str": str, "bool": bool, "copy": copy.deepcopy, "one": lambda _v: 1, "true": lambda _v: True,
}


@lru_cache(maxsize=1)
def load_rules() -> Dict[str, Any]:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def flatten(cfg: Dict[str, Any]) -> Dict[str, Raw]:
    """Every leaf of the config: name (`text.`, `vision.`, `quant.` or `root.` first) -> its path in the raw file. A
    config without a text block counts as text."""
    nested = isinstance(cfg.get("text_config"), dict)
    out: Dict[str, Raw] = {}

    def walk(val: Any, name: str, raw: Raw) -> None:
        if isinstance(val, dict) and val:
            for key, sub in val.items():
                walk(sub, f"{name}.{key}", raw + (key,))
        else:
            out[name] = raw

    for key, val in cfg.items():
        section = SECTIONS.get(key) if isinstance(val, dict) else None
        walk(val, section or f"{'root' if nested else 'text'}.{key}", (key,))
    return out


def raw_get(cfg: Dict[str, Any], raw: Raw) -> Any:
    cur: Any = cfg
    for key in raw:
        cur = cur[key]
    return cur


def raw_with(cfg: Dict[str, Any], raw: Raw, value: Any) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    raw_get(out, raw[:-1])[raw[-1]] = value
    return out


def set_path(spec: Dict[str, Any], dotted: str, value: Any) -> None:
    *heads, last = dotted.split(".")
    cur = spec
    for key in heads:
        cur = cur.setdefault(key, {})
    cur[last] = value


def text_names(names: Sequence[str]) -> List[str]:
    """Tensor names of the text model: no picture tower and no drafter, whose layers repeat the same words."""
    skip = re.compile(load_rules()["skip_names"])
    return [n for n in names if not skip.search(n)]


def facts_of(names: Sequence[str]) -> Dict[str, Any]:
    """Spec values the tensor names prove: each rule wants all its patterns found."""
    mine = text_names(names)
    out: Dict[str, Any] = {}
    for rule in load_rules()["tensor_facts"]:
        if all(any(re.search(p, n) for n in mine) for p in rule["pattern"]):
            out[rule["to"]] = rule["value"]
    return out


def holds(spec: Dict[str, Any], when: Optional[Dict[str, Any]]) -> bool:
    if not when:
        return True
    val = fit.get_path(spec, when["path"])
    if "match" in when:
        return val is not fit.MISSING and re.search(when["match"], str(val)) is not None
    return val is not fit.MISSING and bool(val)


def fill(spec: Dict[str, Any], cfg: Dict[str, Any], facts: Dict[str, Any]) -> None:
    """Copy the config keys the spec writer does not read, then the facts of the tensor names."""
    keys = flatten(cfg)
    for rule in load_rules()["fills"]:
        val = raw_get(cfg, keys[rule["key"]]) if rule["key"] in keys else None
        if val is None or not holds(spec, rule.get("when")):
            continue
        cur = fit.get_path(spec, rule["to"])
        if rule.get("if_unset") and cur is not fit.MISSING and cur:
            continue
        if rule["as"] in ("one", "true") and not val:
            continue
        set_path(spec, rule["to"], CASTS[rule["as"]](val))
    for path, val in facts.items():
        parent = fit.get_path(spec, path.rsplit(".", 1)[0])
        if isinstance(parent, dict) and parent.get("enabled") is not False:
            parent[path.rsplit(".", 1)[1]] = val


def write_spec(cfg: Dict[str, Any], index: Dict[str, Any], hf_dir: str, facts: Dict[str, Any]) -> Dict[str, Any]:
    spec, _ = fit.load_forge().build_model_spec(hf_dir, copy.deepcopy(cfg), index)
    fill(spec, cfg, facts)
    return spec


def spec_leaves(spec: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def walk(val: Any, name: str) -> None:
        if isinstance(val, dict):
            for key, sub in val.items():
                walk(sub, f"{name}.{key}" if name else key)
        else:
            out[name] = val

    walk({k: v for k, v in spec.items() if k not in LABELS}, "")
    return out


def variants(value: Any) -> Iterator[Any]:
    """Other values of the same type: one of them must move the spec when the key is really read."""
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, int):
        yield value + 1
        yield max(1, value * 2)
    elif isinstance(value, float):
        yield value * 2 + 1.0
    elif isinstance(value, str):
        yield value + "_x"
    elif isinstance(value, list) and value:
        yield [next(variants(value[0]), None)] + value[1:]
        yield value[:-1]
        yield []


def resized(cfg: Dict[str, Any], raw: Raw, new: Any) -> Dict[str, Any]:
    """The config with one key changed; when the key is a count, the lists beside it that had that length follow (a
    writer that checks list lengths would refuse the probe else)."""
    out = raw_with(cfg, raw, new)
    old = raw_get(cfg, raw)
    if isinstance(old, bool) or not isinstance(old, int) or not isinstance(new, int):
        return out
    for key, val in raw_get(out, raw[:-1]).items():
        if isinstance(val, list) and val and len(val) == old:
            raw_get(out, raw[:-1])[key] = (val + [val[-1]] * max(0, new - old))[:new]
    return out


def same(a: Any, b: Any) -> bool:
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def moved_fields(probe: Callable[[Dict[str, Any]], Dict[str, Any]], base: Dict[str, Any], cfg: Dict[str, Any],
                 raw: Raw) -> List[str]:
    """Spec fields that follow the key, those holding the key's own value first. A probe the writer throws on proves
    nothing and the next one is tried."""
    value = raw_get(cfg, raw)
    for new in variants(value):
        try:
            got = probe(resized(cfg, raw, new))
        except Exception:  # noqa: BLE001 (the writer refuses the probe value: no proof either way)
            continue
        fields = [p for p in sorted(set(base) | set(got)) if not same(base.get(p, fit.MISSING), got.get(p, fit.MISSING))]
        if fields:
            return sorted(fields, key=lambda p: (not same(base.get(p, fit.MISSING), value), not p.startswith(ENGINE_ROOTS)))
    return []


def rule_of(key: str, table: str, base: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """First rule whose name fits; a rule with `field` holds only when the spec has that field or fields below it."""
    return next((r for r in load_rules()[table] if re.fullmatch(r["key"], key)
                 and ("field" not in r or any(p == r["field"] or p.startswith(r["field"] + ".") for p in base))), None)


def allowed(value: Any, only: Optional[Sequence[Any]]) -> bool:
    """`only` lists the values a rule holds for; a list value must hold for each entry."""
    if only is None:
        return True
    return all(any(same(v, o) for o in only) for v in (value if isinstance(value, list) else [value]))


@lru_cache(maxsize=1)
def parser_text() -> str:
    return PARSER_PATH.read_text(encoding="utf-8")


def short(value: Any) -> str:
    text = json.dumps(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _row(key: str, state: str, why: str, value: Any, **extra: Any) -> Dict[str, Any]:
    return {"key": key, "state": state, "why": why, "value": value, "fields": [], **extra}


def _refused(key: str, value: Any, why: str, job: Optional[str] = None) -> Dict[str, Any]:
    return _row(key, "refused", f"{key} = {short(value)}: {why}", value, job=job)


def judge_key(key: str, value: Any, fields: List[str], base: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The state of one key from its own proof and rules; None when only a second copy of it can explain it."""
    if value is None or value == {}:
        return _row(key, "not needed", "not set in the config", value)
    limit = rule_of(key, "values", base)
    if limit and not allowed(value, limit["only"]):
        return _refused(key, value, limit["why"], limit.get("job"))
    if fields:
        first = fields[0]
        note = first if same(base.get(first, fit.MISSING), value) else f"{first} = {short(base.get(first, 'absent'))} (another form)"
        reads = any(f'"{p.rsplit(".", 1)[-1]}"' in parser_text() for p in fields)
        return _row(key, "carried", note, value, fields=fields, engine_reads=reads)
    rule = rule_of(key, "keys", base)
    if rule is None:
        return None
    if rule["state"] == "refused" or not allowed(value, rule.get("only")):
        return _refused(key, value, rule["why"], rule.get("job"))
    return _row(key, rule["state"], rule["why"], value)


def judge_copy(key: str, value: Any, rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """A key without a proof or a rule: fine only as a second copy, with the same value, of a key that has one."""
    last = key.rsplit(".", 1)[-1]
    for other, row in rows.items():
        if other != key and other.rsplit(".", 1)[-1] == last and other.split(".")[0] in ("text", "root") and row["state"] == "carried":
            if same(row["value"], value):
                return _row(key, "not needed", f"same value as {other}, which is carried", value)
            return _refused(key, value, f"differs from {other} = {short(row['value'])}, which the spec follows; make them agree")
    return _refused(key, value, "nothing in the spec follows this key and no rule explains it; find what it does in the "
                    f"model's reference code, then add a fill or a reason to {RULES_PATH.name}")


def account(cfg: Dict[str, Any], names: Sequence[str], hf_dir: str = PROBE_DIR,
            index: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """(spec with the fills, one row a config key). `names` are the tensor names; `index` and `hf_dir`, when given,
    are used for the returned spec only (weight sizes), never for a probe."""
    facts = facts_of(names)
    small = {"weight_map": {n: "" for n in names if not EXTRA_EXPERT.search(n)}}

    def probe(new: Dict[str, Any]) -> Dict[str, Any]:
        return spec_leaves(write_spec(new, small, PROBE_DIR, facts))

    base = probe(cfg)
    keys = flatten(cfg)
    rows: Dict[str, Dict[str, Any]] = {}
    for key, raw in keys.items():
        row = judge_key(key, raw_get(cfg, raw), moved_fields(probe, base, cfg, raw), base)
        if row is not None:
            rows[key] = row
    for key, raw in keys.items():
        if key not in rows:
            rows[key] = judge_copy(key, raw_get(cfg, raw), dict(rows))
    spec = write_spec(cfg, index if index is not None else small, hf_dir, facts)
    return spec, [rows[k] for k in keys]


def assumed(spec: Dict[str, Any], rows: Sequence[Dict[str, Any]], names: Sequence[str]) -> List[str]:
    """Spec values about the model that no config key and no tensor name gave: the writer's own defaults, "off" too (a
    thing the model does without a key or a tensor for it looks just like that)."""
    given: Set[str] = {p for r in rows for p in r["fields"]} | set(facts_of(names))
    present = {r["key"] for r in rows if r["value"] is not None}
    given |= {f["to"] for f in load_rules()["fills"] if f["key"] in present}
    return [p for p, v in spec_leaves(spec).items() if p.startswith("dimensions.") and p not in given and v is not None and v != []]


def read_index(folder: Path) -> Dict[str, Any]:
    path = folder / "model.safetensors.index.json"
    return fit.read_json(path) if path.is_file() else {}


def names_of(folder: Path, index: Dict[str, Any]) -> Tuple[List[str], str]:
    """Tensor names and where they come from: the index, else the headers of the shards that are complete."""
    listed = list((index.get("weight_map") or {}).keys())
    if listed:
        return listed, "index"
    names: List[str] = []
    done = 0
    for path in sorted(folder.glob("*.safetensors")) if folder.is_dir() else []:
        try:
            header = fit.safetensors_header(path)
        except (OSError, ValueError):
            continue
        names += [n for n in header if n != "__metadata__"]
        done += 1
    return (names, f"headers of {done} shards, no index yet") if names else ([], "none")


def print_rows(rows: Sequence[Dict[str, Any]]) -> None:
    order = ("refused", "carried", "later", "not needed")
    print("config keys: " + ", ".join(f"{sum(r['state'] == s for r in rows)} {s}" for s in order))
    for state in order:
        for row in (r for r in rows if r["state"] == state):
            unread = "  [the engine's spec parser does not read this field]" if row.get("engine_reads") is False else ""
            head = "" if state == "refused" else f"{row['key']} -> " if state == "carried" else f"{row['key']}: "
            print(f"  {state.upper():<10} {head}{row['why']}{unread}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    names, source = names_of(args.model_dir, read_index(args.model_dir))
    _, rows = account(fit.read_json(args.model_dir / "config.json"), names)
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print(f"tensor names: {source}")
        print_rows(rows)
    return 1 if any(r["state"] == "refused" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
