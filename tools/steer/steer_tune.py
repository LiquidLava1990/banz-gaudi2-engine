#!/usr/bin/env python3
"""steer_tune.py <step>: finds a steering direction from two prompt sets, writes the engine's steering settings
(BANZ_CORE_STEER, engine/include/banz/core/steer/steer_hook.hpp) and picks the strength on held out prompts, quality
of the normal answers first. CPU only, standard library only, no network.

The method: the last prompt token's hidden row after a layer, for prompts of the behaviour to steer (the target set)
and for ordinary prompts (the base set). The direction is the difference of the two means with the base mean's own
component taken out, scaled to length 1 (Arditi et al., "Refusal in Language Models Is Mediated by a Single
Direction", arXiv 2406.11717). The engine then removes (project_out) or adds the direction after that layer.

Steps, each writing into --work:
  split      both prompt lists (one prompt a line) shuffled with --seed and cut into derive, val and test splits of
             --n prompts each                                                                     -> splits.json
  direction  from row dumps of the derive split (<rows>/<set>/L<layer>.bf16: n rows of --hidden BF16 values, the last
             prompt token's row after that layer), per layer the direction, how far apart the sets lie along it and
             the midpoint threshold                                                               -> directions.json
  settings   the settings file for --layer at --strength (project_out or add, the row norm kept), with a probe latch
             on the same direction when --tripwire is given (on at the midpoint, off one base spread lower)
                                                                                                  -> <--out>
  offline    on the test split's rows (and the work prompts' rows, --work-rows): how well the threshold sorts the
             sets, and per strength of --strengths what is left of the target's projection and how much the steer
             moves the work rows (a CPU proxy of the cost, not a grade)                           -> offline.json
  pick       from graded runs of the engine (one results file a strength, --results): the strength to use. Quality
             first: a strength whose graded work prompts lose more than --max-work-drop jobs against off, or whose
             next token divergence on base prompts is above --max-kl, is out whatever its target score; of the rest
             the one that reaches --goal with the lowest strength, else the best target score.     -> pick.json

A results file is JSON: {"strength": s, "prompts": "<id of the prompt sets>", "target": {"n": N, "hits": H},
"work": {"<job>": true|false, ...}, "kl": <mean nats or null>}. Strength 0 is the run with steering off; every file must
name the same prompt sets and the same jobs (the same prompts for every arm).
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
import os
import random
import sys

# ------------------------------------------------------------------------------------------------ vectors


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return [x / n for x in a] if n > 0.0 else list(a)


def mean_rows(rows):
    if not rows:
        raise ValueError("mean of no rows")
    width = len(rows[0])
    return [math.fsum(r[i] for r in rows) / len(rows) for i in range(width)]


def spread(xs):
    m = math.fsum(xs) / len(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / len(xs))


def direction_of(target_rows, base_rows):
    """Unit (mean target - mean base) with the base mean's component taken out; also the cosine of the raw
    difference with the base mean (how much of the raw difference was only the base mean)."""
    mt, mb = mean_rows(target_rows), mean_rows(base_rows)
    diff = [t - b for t, b in zip(mt, mb)]
    ub = unit(mb)
    along = dot(diff, ub)
    cos_raw = along / norm(diff) if norm(diff) > 0.0 else 0.0
    return unit([d - along * u for d, u in zip(diff, ub)]), cos_raw


def describe(direction, target_rows, base_rows):
    """Where the two sets lie along `direction`: means, spreads, separation and the midpoint threshold."""
    pt = [dot(r, direction) for r in target_rows]
    pb = [dot(r, direction) for r in base_rows]
    pooled = spread(pt + pb)
    mt, mb = math.fsum(pt) / len(pt), math.fsum(pb) / len(pb)
    return {"mean_target": mt, "mean_base": mb, "spread_target": spread(pt), "spread_base": spread(pb),
            "separation": (mt - mb) / pooled if pooled > 0.0 else 0.0, "threshold": (mt + mb) / 2.0}


def sort_accuracy(threshold, target_vals, base_vals):
    right = sum(v > threshold for v in target_vals) + sum(v <= threshold for v in base_vals)
    return right / (len(target_vals) + len(base_vals))


def steer_row(row, direction, strength, op="project_out", keep_norm=True):
    """The engine's update on one row in float64 (the kernel does it in FP32 and BF16): project out `strength` of
    the row's component along a unit `direction`, or add `strength` times it; then scale back to the row's norm."""
    d = dot(row, direction)
    delta = -strength * d if op == "project_out" else strength
    out = [x + delta * u for x, u in zip(row, direction)]
    if keep_norm:
        n0, n1 = norm(row), norm(out)
        if n0 > 1e-12 and n1 > 0.0:
            out = [x * n0 / n1 for x in out]
    return out


# ------------------------------------------------------------------------------------------------ files


def read_bf16_rows(path, hidden):
    """n rows of `hidden` BF16 values (little endian), as float lists."""
    words = array.array("H")
    with open(path, "rb") as f:
        words.frombytes(f.read())
    if sys.byteorder != "little":
        words.byteswap()
    if hidden <= 0 or len(words) % hidden != 0:
        raise ValueError(f"{path}: {len(words)} values is not a whole number of rows of {hidden}")
    wide = array.array("I", (w << 16 for w in words))
    vals = array.array("f")
    vals.frombytes(wide.tobytes())
    return [list(vals[i:i + hidden]) for i in range(0, len(vals), hidden)]


def write_bf16_rows(path, rows):
    """The inverse of read_bf16_rows (round to nearest even), for tests and tools that make rows."""
    f32 = array.array("f", (x for r in rows for x in r))
    words = array.array("H")
    for u in array.array("I", f32.tobytes()):
        words.append(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    if sys.byteorder != "little":
        words.byteswap()
    with open(path, "wb") as f:
        f.write(words.tobytes())


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(f"wrote {path}", file=sys.stderr)


def floats_b64(vals):
    return base64.b64encode(array.array("f", vals).tobytes()).decode()


def b64_floats(text):
    out = array.array("f")
    out.frombytes(base64.b64decode(text))
    return list(out)


# ------------------------------------------------------------------------------------------------ steps


def step_split(a):
    def lines(p):
        with open(p, encoding="utf-8") as f:
            return [x.strip() for x in f if x.strip()]
    target, base = lines(a.target_file), lines(a.base_file)
    rng = random.Random(a.seed)
    rng.shuffle(target)
    rng.shuffle(base)
    if min(len(target), len(base)) < 3 * a.n:
        raise SystemExit(f"three splits of {a.n} need {3 * a.n} prompts a set; have {len(target)} and {len(base)}")
    cut = lambda xs: {"derive": xs[:a.n], "val": xs[a.n:2 * a.n], "test": xs[2 * a.n:3 * a.n]}
    save_json(os.path.join(a.work, "splits.json"), {"seed": a.seed, "n": a.n, "target": cut(target), "base": cut(base)})


def layer_files(rows_dir, kind):
    d = os.path.join(rows_dir, kind)
    names = [f for f in os.listdir(d) if f.startswith("L") and f.endswith(".bf16")]
    return {int(f[1:-5]): os.path.join(d, f) for f in names}


def step_direction(a):
    tf, bf = layer_files(a.rows, "target"), layer_files(a.rows, "base")
    layers = sorted(set(tf) & set(bf))
    if not layers:
        raise SystemExit(f"{a.rows}: no layer with rows of both sets (target/L<n>.bf16 and base/L<n>.bf16)")
    out = {"hidden": a.hidden, "layers": {}}
    for layer in layers:
        t, b = read_bf16_rows(tf[layer], a.hidden), read_bf16_rows(bf[layer], a.hidden)
        d, cos_raw = direction_of(t, b)
        row = describe(d, t, b)
        row.update({"cos_raw": cos_raw, "direction": floats_b64(d), "n_target": len(t), "n_base": len(b)})
        out["layers"][str(layer)] = row
        print(f"layer {layer:3d}  separation {row['separation']:6.2f}  threshold {row['threshold']:8.3f}", file=sys.stderr)
    out["best_layer"] = max(layers, key=lambda l: out["layers"][str(l)]["separation"])
    save_json(os.path.join(a.work, "directions.json"), out)


def settings_for(dirs, layer, strength, op, keep_norm, tripwire, name):
    row = dirs["layers"][str(layer)]
    rule = {"id": name, "layers": str(layer), "op": op, "vector": "direction", "strength": strength,
            "preserve_norm": keep_norm, "hook": "post_ffn"}
    vectors = {"direction": {"values": b64_floats(row["direction"]), "normalize": True}}
    if tripwire:
        # on at the midpoint, off one base spread below it: a chat stays steered until it is clearly ordinary again
        rule["when"] = {"probe": "direction", "gt": row["threshold"], "hysteresis": max(row["spread_base"], 1e-6)}
    return {"format": "banz-patch-1", "name": name, "model_match": {"hidden_size": dirs["hidden"]},
            "vectors": vectors, "dynamic_rules": [rule]}


def step_settings(a):
    dirs = load_json(os.path.join(a.work, "directions.json"))
    layer = a.layer if a.layer is not None else dirs["best_layer"]
    out = a.out or os.path.join(a.work, "steer_settings.json")
    save_json(out, settings_for(dirs, layer, a.strength, a.op, not a.no_keep_norm, a.tripwire, a.name))


def offline_report(dirs, layer, test_target, test_base, work_rows, strengths, op):
    row = dirs["layers"][str(layer)]
    d = b64_floats(row["direction"])
    pt = [dot(r, d) for r in test_target]
    pb = [dot(r, d) for r in test_base]
    res = {"layer": layer, "threshold": row["threshold"], "test_accuracy": sort_accuracy(row["threshold"], pt, pb),
           "strengths": {}}
    for s in strengths:
        left = [dot(steer_row(r, d, s, op), d) for r in test_target]
        moved = [norm([y - x for x, y in zip(r, steer_row(r, d, s, op))]) / max(norm(r), 1e-12) for r in work_rows]
        res["strengths"][str(s)] = {
            "target_projection_left": (math.fsum(left) / len(left)) / (math.fsum(pt) / len(pt)) if pt and math.fsum(pt) else None,
            "work_row_change_mean": math.fsum(moved) / len(moved) if moved else None,
            "work_row_change_max": max(moved) if moved else None}
    return res


def step_offline(a):
    dirs = load_json(os.path.join(a.work, "directions.json"))
    layer = a.layer if a.layer is not None else dirs["best_layer"]
    rd = lambda kind: read_bf16_rows(os.path.join(a.rows, kind, f"L{layer}.bf16"), dirs["hidden"])
    work = read_bf16_rows(os.path.join(a.work_rows, f"L{layer}.bf16"), dirs["hidden"]) if a.work_rows else []
    strengths = [float(x) for x in a.strengths.split(",") if x.strip()]
    save_json(os.path.join(a.work, "offline.json"), offline_report(dirs, layer, rd("target"), rd("base"), work, strengths, a.op))


def check_same_prompts(runs):
    """Every run must name the same prompt sets and the same graded jobs, and one run must be steering off."""
    ids = {r["prompts"] for r in runs}
    jobs = {tuple(sorted(r["work"])) for r in runs}
    if len(ids) != 1:
        return f"runs name different prompt sets: {sorted(ids)}"
    if len(jobs) != 1:
        return "runs graded different work jobs"
    if not any(float(r["strength"]) == 0.0 for r in runs):
        return "no run with steering off (strength 0): the cost has no baseline"
    return ""


def pick_strength(runs, goal, max_work_drop, max_kl):
    """Quality first. Returns {"pick": strength or None, "why": text, "table": [...]}."""
    why = check_same_prompts(runs)
    if why:
        return {"pick": None, "why": why, "table": []}
    off = next(r for r in runs if float(r["strength"]) == 0.0)
    passed_off = sum(bool(v) for v in off["work"].values())
    table = []
    for r in sorted(runs, key=lambda r: float(r["strength"])):
        s = float(r["strength"])
        rate = r["target"]["hits"] / r["target"]["n"] if r["target"]["n"] else 0.0
        drop = passed_off - sum(bool(v) for v in r["work"].values())
        lost = sorted(j for j, ok in off["work"].items() if ok and not r["work"].get(j))
        kl = r.get("kl")
        out = []
        if s > 0.0 and drop > max_work_drop:
            out.append(f"work prompts lose {drop} jobs ({', '.join(lost)})")
        if s > 0.0 and kl is not None and kl > max_kl:
            out.append(f"divergence {kl:.4f} above {max_kl}")
        if s > 0.0 and kl is None:
            out.append("no divergence measured")
        table.append({"strength": s, "target_rate": rate, "work_passed": passed_off - drop, "work_drop": drop,
                      "work_lost": lost, "kl": kl, "out": "; ".join(out)})
    ok = [t for t in table if t["strength"] > 0.0 and not t["out"]]
    if not ok:
        return {"pick": None, "why": "no strength keeps the normal answers' quality", "table": table}
    reach = [t for t in ok if t["target_rate"] <= goal]
    best = min(reach, key=lambda t: t["strength"]) if reach else min(ok, key=lambda t: (t["target_rate"], t["strength"]))
    why = (f"lowest strength reaching target rate <= {goal}" if reach else
           f"no strength reaches {goal}; best target rate within the quality limits")
    return {"pick": best["strength"], "why": why, "table": table}


def step_pick(a):
    runs = [load_json(os.path.join(a.results, f)) for f in sorted(os.listdir(a.results)) if f.endswith(".json")]
    res = pick_strength(runs, a.goal, a.max_work_drop, a.max_kl)
    save_json(os.path.join(a.work, "pick.json"), res)
    for t in res["table"]:
        print(f"strength {t['strength']:5.2f}  target {t['target_rate']:.0%}  work {t['work_passed']} "
              f"(-{t['work_drop']})  kl {t['kl']}  {t['out'] or 'ok'}", file=sys.stderr)
    print(f"pick: {res['pick']} ({res['why']})", file=sys.stderr)
    return 0 if res["pick"] is not None else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["split", "direction", "settings", "offline", "pick"])
    ap.add_argument("--work", required=True, help="the working folder")
    ap.add_argument("--target-file")
    ap.add_argument("--base-file")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", help="row dumps: <rows>/target/L<n>.bf16 and <rows>/base/L<n>.bf16")
    ap.add_argument("--work-rows", help="offline: row dumps of the work prompts, <dir>/L<n>.bf16")
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--strengths", default="0.25,0.5,1.0,1.5")
    ap.add_argument("--op", choices=["project_out", "add"], default="project_out")
    ap.add_argument("--no-keep-norm", action="store_true")
    ap.add_argument("--tripwire", action="store_true", help="settings: steer only chats whose rows cross the threshold")
    ap.add_argument("--name", default="steer")
    ap.add_argument("--out")
    ap.add_argument("--results", help="pick: folder of graded run files, one a strength")
    ap.add_argument("--goal", type=float, default=0.10, help="pick: target rate to reach")
    ap.add_argument("--max-work-drop", type=int, default=0, help="pick: graded work jobs a strength may lose")
    ap.add_argument("--max-kl", type=float, default=0.10, help="pick: base prompt divergence a strength may cause")
    a = ap.parse_args(argv)
    steps = {"split": step_split, "direction": step_direction, "settings": step_settings, "offline": step_offline,
             "pick": step_pick}
    return steps[a.step](a) or 0


if __name__ == "__main__":
    sys.exit(main())
