#!/usr/bin/env python3
"""Say from a checkpoint's config and tensor names which core parts take the model as it is. One verdict a job:

    TAKES    every number is known and inside the part's limit, the line of that limit is in the tree, and a file
             outside the tests uses the part; with the card counts it holds for
    SET      a serving choice of the spec is one the part refuses: choose another with --set path=value
    BUILD    a number is outside the limit, a config key is refused, or nobody calls the part yet
    MISSING  the part is not in the tree
    UNKNOWN  a number is not known or only the spec writer's guess, has no rule, or the line of its limit moved

    python3 -I tools/banz_forge_ready.py MODEL_DIR [--set path=value ...] [--reference FILE] [--out spec.json]

Exit 1 while a config key is refused, a question is open (what no key and no tensor says, banz_forge_open.py), a job of the first token is not TAKES, a spec value has no judge, or nobody has
read the reference code of a model type no backend serves (--reference). The jobs
are those of tools/forge_fit_jobs.json, the limits those of tools/forge_part_limits.json; this file names no model.
"A file uses the part" is read from the includes and kernel names: it proves the part is built in, not that a run
reached it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402
import banz_forge_keys as keys  # noqa: E402
import banz_forge_open as opened  # noqa: E402

LIMITS_PATH = TOOLS_DIR / "forge_part_limits.json"
CORE_DIRS = ("engine/include/banz/core/", "engine/src/core/")
SOURCE_DIRS = ("engine", "tools", "kernels", "addons")
SOURCE_ENDS = (".hpp", ".h", ".cpp", ".cc", ".c")
ORDER = ("TAKES", "SET", "UNKNOWN", "BUILD", "MISSING")  # best to worst
JUDGED_ROOTS = ("dimensions.", "architecture.", "layer_schedule.")
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)
WORD = re.compile(r"[A-Za-z0-9_]{6,}")
Found = Tuple[str, str]  # verdict, text


def load_limits() -> Dict[str, Any]:
    return json.loads(LIMITS_PATH.read_text(encoding="utf-8"))


def load_jobs(limits: Dict[str, Any]) -> List[Dict[str, Any]]:
    return fit.read_json(fit.JOBS_PATH)["jobs"] + limits["extra_jobs"]


def is_test(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return "/tests/" in rel or name.startswith("test_") or re.search(r"_(self)?test\.\w+$", name) is not None


@lru_cache(maxsize=1)
def include_graph() -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """(file name of an include -> files that include it, word -> non-test C++ files that hold it) of the tree."""
    by_name: Dict[str, Set[str]] = {}
    words: Dict[str, Set[str]] = {}
    stems = {p.stem for p in (fit.REPO_ROOT / "kernels" / "src").glob("*.c")}
    for top in SOURCE_DIRS:
        for path in sorted((fit.REPO_ROOT / top).rglob("*")):
            rel = path.relative_to(fit.REPO_ROOT).as_posix()
            if path.suffix not in SOURCE_ENDS or is_test(rel) or "/build" in rel or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for inc in INCLUDE.findall(text):
                by_name.setdefault(inc.rsplit("/", 1)[-1], set()).add(rel)
            if path.suffix != ".c":
                for word in stems.intersection(WORD.findall(text)):
                    words.setdefault(word, set()).add(rel)
    return by_name, words


@lru_cache(maxsize=1)
def plan_printers() -> Tuple[str, ...]:
    """Programs that make no card call: a part only they use has never run."""
    return tuple(load_limits()["plan_printers"])


def caller_of(rel: str) -> Optional[str]:
    """The .cpp outside core and tests that this part ends up in, through includes and kernel names; a header nobody
    compiles is no caller. A part that is a program is its own."""
    if rel.endswith(".cpp") and listed_in({"file": rel}, r"(?m)^int main\("):
        return rel
    includers, words = include_graph()
    seen, todo = {rel, *plan_printers()}, [rel]
    while todo:
        cur = todo.pop(0)
        if cur != rel and cur.endswith((".cpp", ".cc")):
            if not cur.startswith(CORE_DIRS):
                return cur
            continue
        users = words.get(Path(cur).stem, set()) if cur.endswith(".c") else includers.get(cur.rsplit("/", 1)[-1], set())
        for nxt in sorted(users - seen):
            seen.add(nxt)
            todo.append(nxt)
    return None


@lru_cache(maxsize=None)
def _word_in(root: Path, folder: str, word: str) -> Optional[str]:
    for path in sorted((root / folder).rglob("*")):
        if path.suffix in SOURCE_ENDS and word in path.read_text(encoding="utf-8", errors="replace"):
            return path.relative_to(root).as_posix()
    return None


def gate_state(gate: Dict[str, str]) -> Tuple[bool, str]:
    """(does the evidence still hold, where). A gate is a line of a file, or a word that is in no file of a folder."""
    if "word" in gate:
        _word_in.cache_clear()
        where = _word_in(fit.REPO_ROOT, gate["dir"], gate["word"])
        return where is None, f"no {gate['word']} in {gate['dir']}" if where is None else f"{gate['word']} is now in {where}"
    line, where = fit.find_anchor(gate["file"], gate["anchor"])
    return line is not None, where


def _number(spec: Dict[str, Any], path: str) -> float:
    val = fit.get_path(spec, path)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0


def _split(spec: Dict[str, Any], path: str, cards: int) -> Any:
    total = _number(spec, path)
    return fit.MISSING if total <= 0 else whole(total / cards)


def whole(val: float) -> Any:
    return int(val) if float(val).is_integer() else val


ATT = "dimensions.attention."
MOE = "dimensions.ffn.moe."


def _expert_width(spec: Dict[str, Any], cards: int) -> Any:
    sharded = fit.get_path(spec, "sharding.ep_mode") == "tp_sharded_experts"
    return _split(spec, MOE + "moe_intermediate_size", cards if sharded else 1)


def _experts_held(spec: Dict[str, Any], cards: int) -> Any:
    sharded = fit.get_path(spec, "sharding.ep_mode") == "tp_sharded_experts"
    return _split(spec, MOE + "n_routed_experts", 1 if sharded else cards)


def _kv_heads(spec: Dict[str, Any], cards: int) -> Any:
    heads = _number(spec, ATT + "num_key_value_heads")
    return fit.MISSING if heads <= 0 else 1 if heads <= cards else whole(heads / cards)


def _queries_a_kv(spec: Dict[str, Any], cards: int) -> Any:
    heads, kv = _split(spec, ATT + "num_attention_heads", cards), _kv_heads(spec, cards)
    return fit.MISSING if fit.MISSING in (heads, kv) else whole(heads / kv)


def _ratio(top: str, bottom: str) -> Any:
    def fact(spec: Dict[str, Any], _cards: int) -> Any:
        a, b = _number(spec, top), _number(spec, bottom)
        return fit.MISSING if a <= 0 or b <= 0 else whole(a / b)
    return fact


def _kv_group(spec: Dict[str, Any], _cards: int) -> Any:
    match = re.search(r"group(\d+)$", str(fit.get_path(spec, "kv_cache.dtype")))
    return int(match.group(1)) if match else fit.MISSING


# facts a part sees that the spec does not hold as such: (spec, cards) -> value
FACTS = {
    "card.count": lambda _s, c: c,
    "card.query_heads": lambda s, c: _split(s, ATT + "num_attention_heads", c),
    "card.queries_a_kv_head": _queries_a_kv,
    "card.output_groups": lambda s, c: _split(s, ATT + "o_groups", c),
    "card.index_heads": lambda s, c: _split(s, ATT + "sparse_indexer.num_heads", c),
    "card.experts": _experts_held,
    "card.expert_split": lambda s, c: _split(s, MOE + "n_routed_experts", c),
    "card.expert_width": _expert_width,
    "card.ffn_blocks": lambda s, c: int(_number(s, "dimensions.ffn.dense_intermediate_size") // (128 * c)),
    "kv.row_width": lambda s, _c: whole(_number(s, ATT + "kv_lora_rank") or _number(s, ATT + "head_dim")) or fit.MISSING,
    "kv.group": _kv_group,
    "card.key_heads": lambda s, c: _split(s, "dimensions.recurrent.num_key_heads", c),
    "recurrent.values_a_key_head": _ratio("dimensions.recurrent.num_heads", "dimensions.recurrent.num_key_heads"),
}


def fact_of(name: str, spec: Dict[str, Any], cards: int) -> Any:
    val = FACTS[name](spec, cards) if name in FACTS else fit.get_path(spec, name)
    return fit.MISSING if val is None else val


def covers(check: Dict[str, Any]) -> List[str]:
    """Spec paths a check judges: those it lists, else its own fact."""
    return check.get("covers", [check["fact"]])


def listed_in(gate: Dict[str, str], pattern: str) -> List[str]:
    path = fit.REPO_ROOT / gate["file"]
    return re.findall(pattern, path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else []


def inside(check: Dict[str, Any], val: Any) -> bool:
    """Is a known value inside the limit? A number that must split into whole parts and does not is outside."""
    op, limit = check["op"], check.get("value")
    if op == "any":
        return True
    if op == "absent":
        return not val
    if op == "listed":
        return val in listed_in(check["gate"], limit)
    if op == "in":
        return any(keys.same(val, v) for v in limit)
    if op == "regex":
        return re.fullmatch(limit, str(val)) is not None
    if isinstance(val, bool) or not isinstance(val, int):
        return False
    if op == "multiple_of":
        return val % limit == 0
    return val <= limit if op == "max" else val >= limit


def try_check(check: Dict[str, Any], spec: Dict[str, Any], cards: int) -> Found:
    """One limit at one card count. The evidence is looked at first: a limit nobody can point to judges nothing."""
    ok, where = gate_state(check["gate"])
    val = fact_of(check["fact"], spec, cards)
    if val is fit.MISSING:
        if "if_missing" not in check:
            return "UNKNOWN", f"{check['fact']} is not in the config or the tensor names; find it in the model's reference " \
                              f"code and give it with --set ({check['why']})"
        val = check["if_missing"]
    if check["op"] == "absent" and not val:
        return "TAKES", f"{check['fact']} not used"
    if not ok:
        return "UNKNOWN", f"the evidence for {check['fact']} moved ({where}): read the part again"
    if inside(check, val):
        return "TAKES", f"{check['fact']} = {keys.short(val)} ({where})"
    verdict = {"set": "SET", "build": "BUILD", "unknown": "UNKNOWN"}[check["fix"]]
    size = f", about {check['lines']} lines (E)" if check.get("lines") else ""
    return verdict, f"{check['fact']} = {keys.short(val)}: {check['why']} ({where}){size}"


def parser_reads(path: str) -> bool:
    return not path.startswith(JUDGED_ROOTS) or f'"{path.rsplit(".", 1)[-1]}"' in keys.parser_text()


def shipped_specs() -> List[Dict[str, Any]]:
    """The specs of models/ whose family a backend serves: read by hand against the reference code and run on cards."""
    served = listed_in({"file": "tools/banz_engine_main.cpp"}, r'r\.add\(\{"([^"]+)"')
    specs = [fit.read_json(p) for p in sorted((fit.REPO_ROOT / "models").glob("*.json")) if p.name != "schema.json"]
    return [s for s in specs if s.get("family") in served]


def unsettled(spec: Dict[str, Any], paths: Sequence[str], choices: Dict[str, Any],
              shipped: Sequence[Dict[str, Any]]) -> List[str]:
    """Assumed values that neither a --set nor a shipped spec of the same model type (with the same value) settles."""
    kind = fit.get_path(spec, "hf_reference.model_type")
    twins = [s for s in shipped if fit.get_path(s, "hf_reference.model_type") == kind]
    return [p for p in paths if p not in choices
            and not any(keys.same(fit.get_path(t, p), fit.get_path(spec, p)) for t in twins)]


def under(path: str, tops: Sequence[str]) -> bool:
    return any(path == top or path.startswith(top + ".") for top in tops)


def fixed_findings(job: Dict[str, Any], entry: Dict[str, Any], checks: Sequence[Dict[str, Any]], spec: Dict[str, Any],
                   refused: Sequence[Dict[str, Any]], assumed: Sequence[str]) -> List[Found]:
    """What does not depend on the card count: refused keys, values only assumed, numbers without a rule or that the
    engine does not parse, and parts nobody calls."""
    out: List[Found] = [("BUILD", r["why"]) for r in refused if r.get("job") and job["job"].startswith(r["job"])]
    judged = {p for c in checks for p in covers(c)}
    for path in (p for p in assumed if under(p, sorted(judged))):
        out.append(("UNKNOWN", f"{path} = {keys.short(fit.get_path(spec, path))} is the spec writer's own default: neither the "
                               f"config nor the tensor names say it. Look in the model's reference code, then --set {path}=..."))
    for path in job.get("numbers", []):
        if path not in judged:
            out.append(("UNKNOWN", f"{path} has no rule in {LIMITS_PATH.name}"))
        elif not parser_reads(path) and path not in entry.get("parsed_elsewhere", {}):
            out.append(("BUILD", f"{path}: the engine's spec parser does not read it (engine/src/layer_graph.cpp)"))
    variant = fit.get_path(spec, (job.get("variant") or {}).get("path", "-"))
    for part in job.get("parts", []):
        if part.get("for") and variant not in part["for"]:
            continue
        user = caller_of(part["file"])
        out.append(("BUILD", f"{part['file']}: no caller outside the tests, wire it into a runner") if user is None else
                   ("TAKES", f"{part['file']} is built into {user}"))
    return out


def worst(found: Sequence[Found]) -> str:
    return max((v for v, _ in found), key=ORDER.index, default="TAKES")


def judge(job: Dict[str, Any], entry: Optional[Dict[str, Any]], spec: Dict[str, Any], cards: Sequence[int],
          refused: Sequence[Dict[str, Any]], assumed: Sequence[str] = ()) -> Dict[str, Any]:
    row = {"job": job["job"], "phase": job["phase"], "cards": [], "why": [], "proof": []}
    base = fit.judge_job(job, spec)
    if base["status"] == "missing":
        size = f", about {base['size_lines']} lines (E)" if base.get("size_lines") else ""
        gone = "; ".join(base["gone"])
        return {**row, "verdict": "MISSING", "why": [f"{base['what']}{size}" + (f" ({gone})" if gone else "")]}
    if entry is None:
        return {**row, "verdict": "UNKNOWN", "why": [f"no entry in {LIMITS_PATH.name}"]}
    checks = [c for c in entry["checks"] if keys.holds(spec, c.get("when"))]
    fixed = fixed_findings(job, entry, checks, spec, refused, assumed)
    by_cards = {n: [try_check(c, spec, n) for c in checks] for n in cards}
    state = {n: worst(fixed + found) for n, found in by_cards.items()}
    best = min(state.values(), key=ORDER.index)
    good = [n for n in cards if state[n] == "TAKES"]
    why = [text for v, text in fixed if v != "TAKES"]
    for text in dict.fromkeys(t for found in by_cards.values() for v, t in found if v != "TAKES"):
        at = [n for n in cards if any(t == text for _, t in by_cards[n])]
        where = "" if len(at) == len(cards) else f"at {'/'.join(map(str, at))} card{'s' if at != [1] else ''}: "
        why.append(where + text)
    shown = by_cards[good[-1] if good else cards[-1]]
    return {**row, "verdict": best, "cards": good, "why": why, "proof": [t for v, t in [*shown, *fixed] if v == "TAKES"]}


def unjudged(spec: Dict[str, Any], jobs: Sequence[Dict[str, Any]], entries: Dict[str, Any],
             elsewhere: Dict[str, str]) -> List[str]:
    """Live spec values about the model that no applicable job judges and no reason explains."""
    known: Set[str] = set()
    for job in jobs:
        known.update(job.get("numbers", []))
        known.update(p for c in (entries.get(job["job"]) or {"checks": []})["checks"] for p in covers(c))
    return [p for p, v in keys.spec_leaves(spec).items()
            if p.startswith(JUDGED_ROOTS) and v not in (None, False, 0, "", "none") and v != []
            and not under(p, sorted(known))
            and not any(re.fullmatch(pat, p) for pat in elsewhere)]


def parse_choice(text: str) -> Tuple[str, Any]:
    path, sep, raw = text.partition("=")
    if not sep or "." not in path and path != "family":
        raise SystemExit(f"--set {text!r}: want spec.path=value")
    try:
        return path, json.loads(raw)
    except ValueError:
        return path, raw


def code_known(spec: Dict[str, Any], reference: Optional[Path], shipped: Sequence[Dict[str, Any]]) -> bool:
    """Has anybody read what this model type does without a key or a tensor? Yes for a served one, else by --reference."""
    kind = fit.get_path(spec, "hf_reference.model_type")
    return (reference is not None and reference.is_file()) or any(
        fit.get_path(s, "hf_reference.model_type") == kind for s in shipped)


def is_ready(state: Dict[str, Any], code: bool) -> bool:
    return (bool(state["cards"]) and not state["refused"] and not state["left"] and not state.get("open")
            and bool(state["names"]) and code)


def text_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg


def open_questions(spec: Dict[str, Any], assumed: Sequence[str], cfg: Dict[str, Any], choices: Dict[str, Any],
                   shipped: Sequence[Dict[str, Any]], code: Sequence[Path]) -> List[Dict[str, Any]]:
    """What nobody has said about the model: not the config, the tensors, a --set, a served spec or a written answer."""
    paths = [q["path"] for q in opened.load()["questions"]]
    left = unsettled(spec, paths, choices, shipped)
    return opened.ask(spec, assumed, [p for p in paths if p not in left], code, text_config(cfg))


def open_of(spec: Dict[str, Any], cfg: Dict[str, Any], index: Optional[Dict[str, Any]], folder: Path) -> List[Dict[str, Any]]:
    """The open questions of a spec the writer just made (banz_forge.py inspect)."""
    names = list(((index or {}).get("weight_map") or {}).keys())
    base, rows = keys.account(cfg, names)
    code = opened.reference_files(folder, str(fit.get_path(spec, "hf_reference.model_type")))
    return open_questions(spec, keys.assumed(base, rows, names), cfg, {}, shipped_specs(), code)


def build(folder: Path, choices: Dict[str, Any], reference: Optional[Path] = None) -> Dict[str, Any]:
    """The whole report of one checkpoint folder: spec, keys, one row a job, and what is left before a first form."""
    cfg = fit.read_json(folder / "config.json")
    index = keys.read_index(folder)
    names, source = keys.names_of(folder, index)
    spec, rows = keys.account(cfg, names, str(folder), index)
    fit.apply_generation_config(spec, folder)
    assumed = keys.assumed(spec, rows, names)
    for path, val in choices.items():
        keys.set_path(spec, path, val)
        if val == opened.NONE and path.endswith(".kind"):
            opened.drop_none(spec, path)
    limits = load_limits()
    jobs = [j for j in load_jobs(limits) if fit.job_applies(j, spec)]
    refused = [r for r in rows if r["state"] == "refused"]
    cards = tuple(fit.spec_list(spec, "sharding.supported_tp")) or fit.CARD_COUNTS
    shipped = shipped_specs()
    kind = str(fit.get_path(spec, "hf_reference.model_type"))
    files = [p for p in (reference,) if p and p.is_file()] + opened.reference_files(folder, kind)
    questions = open_questions(spec, assumed, cfg, choices, shipped, files)
    answers = [r for r in opened.answer_rows(text_config(cfg)) if r["path"] not in {q["path"] for q in questions}]
    guessed = unsettled(spec, [p for p in assumed if p not in {r["path"] for r in answers}], choices, shipped)
    guessed = [p for p in guessed if not any(re.fullmatch(pat, p) for pat in limits["judged_elsewhere"])]
    judged = [{**judge(j, limits["jobs"].get(j["job"]), spec, cards, refused, guessed), "later": j["job"] in limits["later"]}
              for j in jobs]
    left = unjudged(spec, jobs, limits["jobs"], limits["judged_elsewhere"])
    need = [r for r in judged if not r["later"]]
    common = [n for n in cards if all(n in r["cards"] for r in need)]
    code = bool(answers) or code_known(spec, reference, shipped)
    state = {"cards": common, "refused": refused, "left": left, "names": names, "open": questions}
    return {"model": folder.name, "names": source, "spec": spec, "keys": rows, "jobs": judged, "unjudged": left,
            "assumed": guessed, "choices": choices, "open": questions,
            "answers": [{**r, "place": " ".join(opened.check_answer(r, files))} for r in answers],
            "schema_errors": fit.load_forge().validate_spec_against_schema(spec), "card_counts": list(cards),
            "ready_cards": common, "code_read": code, "first_form_ready": is_ready(state, code)}


def print_job(row: Dict[str, Any]) -> None:
    cards = f" at {'/'.join(map(str, row['cards']))} cards" if row["cards"] else ""
    print(f"  {row['verdict']:<8} {row['job']}{cards}{'  [not needed for the first token]' if row['later'] else ''}")
    for text in row["why"]:
        print(f"             {'note' if row['verdict'] == 'TAKES' else 'why '}: {text}")
    if row["verdict"] == "TAKES" and row["proof"]:
        print("             proof: " + "; ".join(row["proof"]))


def print_report(rep: Dict[str, Any]) -> None:
    print(f"{rep['model']}: tensor names from {rep['names']}; card counts {rep['card_counts']}")
    if rep["choices"]:
        print("  set by hand: " + ", ".join(f"{k}={v}" for k, v in rep["choices"].items()))
    keys.print_rows(rep["keys"])
    print("\ncore parts")
    for verdict in reversed(ORDER):
        for row in (r for r in rep["jobs"] if r["verdict"] == verdict):
            print_job(row)
    for path in rep["unjudged"]:
        print(f"  NO JUDGE {path}: the model sets it and no job looks at it")
    opened.print_open(rep["open"])
    for row in rep["answers"]:
        print(f"  ANSWER   {row['path']} = {keys.short(row['value'])}: {row['place']}")
    if not rep["code_read"]:
        print("  NOT READ the model's reference code: a norm or a scale on the embedding, norm weights stored around 0 and a "
              "norm without weights have no key and no tensor. Read it, then give the file with --reference FILE")
    for err in rep["schema_errors"]:
        print(f"  SCHEMA   {err}")
    need = [r for r in rep["jobs"] if not r["later"]]
    count = ", ".join(f"{sum(r['verdict'] == v for r in need)} {v}" for v in ORDER)
    tail = f"READY at {rep['ready_cards']} cards" if rep["first_form_ready"] else "NOT READY"
    print(f"\nfirst token: {tail}. Jobs it needs: {count}; refused keys {sum(r['state'] == 'refused' for r in rep['keys'])}; "
          f"values without a judge {len(rep['unjudged'])}; open questions {len(rep['open'])}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="PATH=VALUE", help="a serving choice or a fact by hand")
    ap.add_argument("--reference", type=Path, metavar="FILE", help="the model's reference code, read by whoever runs this")
    ap.add_argument("--out", type=Path, help="write the spec here; with an open question only NAME.draft.json is written")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = build(args.model_dir, dict(parse_choice(t) for t in args.set), args.reference)
    if args.out:
        written = opened.write_spec(rep["spec"], rep["open"], args.out)
    print(json.dumps(rep, indent=1, default=str)) if args.json else print_report(rep)
    if args.out:
        print(opened.told(written, rep["open"], args.out), file=sys.stderr if args.json else sys.stdout)
    return 0 if rep["first_form_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
