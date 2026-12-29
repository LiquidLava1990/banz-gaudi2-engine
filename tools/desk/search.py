#!/usr/bin/env python3
"""Makes forms from a method file, drops what breaks a rule, has the desk time the rest, keeps the best, changes them, goes on.

  search.py METHOD.json --desk FOLDER --table TABLE.jsonl [--seconds 420] [--forms N] [--seed 1] [--planted] [--only-planted]
  search.py METHOD.json --count          how many forms the method allows (no desk)
  search.py METHOD.json --best TABLE.jsonl

A method file (docs/DESK.md) names the open choices with their values, the rules, the lines of a job and the weights of a
form's score. A form and its time stand once in the table: what stands there is never sent again, a hung form least of all.
No model is asked anything. Exit: 0 done, 1 the desk went away, 5 no form was timed or a planted fault got through.
"""
import argparse
import functools
import hashlib
import itertools
import json
import os
import pathlib
import random
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import launch_list  # noqa: E402

FIRST, KEPT, STRANGERS, WAIT_S = 24, 8, 0.15, 60.0
SAFE = {"__builtins__": {}}
AGAIN = 2  # tries of a form whose control was off


@functools.lru_cache(maxsize=None)
def parsed(rule: str):
    return compile(rule, rule, "eval")


class Method:
    """A method file and what may be done with its forms."""

    def __init__(self, path: pathlib.Path):
        self.conf = self.read(path)
        self.choices, self.facts = self.conf["choices"], self.conf.get("facts", {})
        self.digest = hashlib.sha256(json.dumps([self.conf["kind"], self.conf["job"], self.conf.get("list"), self.facts, self.conf.get("control")], sort_keys=True).encode()).hexdigest()[:10]

    def read(self, path: pathlib.Path) -> dict:
        """A method file; one with "like" is another one with some parts changed."""
        own = json.loads(path.read_text(encoding="utf-8"))
        if "like" not in own:
            return own
        base = self.read(path.with_name(own.pop("like") + ".json"))
        return {**base, **{k: {**base[k], **v} if isinstance(v, dict) and k in base else v for k, v in own.items()}}

    def holds(self, rule: str, form: dict) -> bool:
        return bool(eval(parsed(rule), SAFE, {**self.facts, **form}))  # our own method files only  # noqa: S307

    def clean(self, form: dict) -> dict:
        """The form without the choices that mean nothing in it, so that one form has one name."""
        full = {name: form.get(name, c["values"][0]) for name, c in self.choices.items()}
        return {name: v for name, v in full.items() if self.holds(self.choices[name].get("when", "True"), full)}

    def against_a_rule(self, form: dict) -> str:
        full = {name: form.get(name, c["values"][0]) for name, c in self.choices.items()}
        return next((says for says, rule in self.conf["rules"] if not self.holds(rule, full)), "")

    def broken(self, form: dict) -> str:
        """The first rule the form breaks, in words; of a launch list also what the list itself breaks."""
        why = self.against_a_rule(form)
        if why or self.conf["kind"] != "list":
            return why
        try:
            return self.text(form) and ""
        except launch_list.Broken as err:
            return str(err)

    def text(self, form: dict) -> str:
        """The launch list of a form (kind "list")."""
        return launch_list.text(self, form)

    def key(self, form: dict) -> str:
        return hashlib.sha256((self.digest + json.dumps(form, sort_keys=True)).encode()).hexdigest()[:16]

    def score(self, row: dict) -> float:
        weights = {k: v for k, v in self.conf["score"].items() if k != "says"}
        values = {"card_ms": row["ms"], "order_ms": row["order_ms"], "plan_ms": row["plan_ms"]}
        return sum(w * values[k] for k, w in weights.items())

    def every(self):
        for values in itertools.product(*(c["values"] for c in self.choices.values())):
            yield dict(zip(self.choices, values))


class Table:
    """Every form tried and its time, one JSON line each."""

    def __init__(self, path: pathlib.Path, method: Method):
        self.path, self.method = path, method
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.rows = {}
        for row in map(json.loads, lines):
            if row["method"] == method.digest:
                self.rows[row["key"]] = row

    def add(self, form: dict, result: dict) -> dict:
        key = self.method.key(form)
        tries = self.rows.get(key, {}).get("tries", 0) + 1
        row = {"method": self.method.digest, "key": key, "form": form, "tries": tries, **{k: v for k, v in result.items() if k != "id"}}
        if row["state"] in ("timed", "dry"):
            row["score"] = round(self.method.score(row), 3)
        self.rows[key] = row
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def open_for(self, form: dict) -> bool:
        row = self.rows.get(self.method.key(form))
        return row is None or (row["state"] == "no verdict" and row["tries"] < AGAIN)

    def best(self, n: int) -> list:
        return sorted((r for r in self.rows.values() if "score" in r), key=lambda r: r["score"])[:n]


class DeskGone(RuntimeError):
    """No answer came, or none that says anything of a form."""


class Desk:
    """The folder of a desk that stands."""

    def __init__(self, folder: pathlib.Path, method: Method):
        self.folder, self.method, self.sent = folder, method, 0
        (folder / "in").mkdir(parents=True, exist_ok=True)
        self.results = folder / "results.jsonl"
        self.at = self.results.stat().st_size if self.results.exists() else 0

    def time(self, form: dict, plant: str = "") -> dict:
        self.sent += 1
        name = f"{time.time_ns()}_{self.method.key(form)}"
        lines = {"id": name, "kind": self.method.conf["kind"], **self.method.conf["job"], **self.what(form, name)}
        if plant:
            lines["plant"] = plant
        fresh = self.folder / f"in/{name}.new"
        fresh.write_text("".join(f"{k}={v}\n" for k, v in lines.items()), encoding="utf-8")
        os.replace(fresh, fresh.with_suffix(".job"))
        return self.answer(name)

    def what(self, form: dict, name: str) -> dict:
        if self.method.conf["kind"] == "reads":
            return {"form": ",".join(f"{k}={v}" for k, v in form.items())}
        lists, control = self.folder / "lists", f"lists/control_{self.method.digest}.txt"
        lists.mkdir(exist_ok=True)
        (lists / f"{name}.txt").write_text(self.method.text(form), encoding="utf-8")
        (self.folder / control).write_text(self.method.text(self.method.conf["control"]), encoding="utf-8")
        return {"list": f"lists/{name}.txt", "control.list": control}

    def answer(self, name: str) -> dict:
        end = time.monotonic() + WAIT_S
        while time.monotonic() < end:
            if self.results.exists() and self.results.stat().st_size > self.at:
                with self.results.open("rb") as f:
                    f.seek(self.at)
                    new = f.read()
                whole = new[: new.rfind(b"\n") + 1]
                self.at += len(whole)
                for row in map(json.loads, whole.splitlines()):
                    if row["id"] == name and row["state"] == "no method":
                        raise DeskGone(f"the method itself does not work: {row['why']}")
                    if row["id"] == name:
                        return row
            time.sleep(0.003)
        raise DeskGone(f"no answer to {name} in {WAIT_S:.0f} s")


class Search:
    """First strangers, then changes of the best and children of two of them, now and then a stranger again."""

    def __init__(self, method: Method, table: Table, seed: int):
        self.method, self.table, self.dice = method, table, random.Random(seed)
        self.dropped: dict = {}

    def stranger(self) -> dict:
        return {name: self.dice.choice(c["values"]) for name, c in self.method.choices.items()}

    def changed(self, form: dict) -> dict:
        """One or two choices moved, a number mostly to its neighbour."""
        out = {name: form.get(name, self.dice.choice(c["values"])) for name, c in self.method.choices.items()}
        for name in self.dice.sample(sorted(out), self.dice.choice((1, 1, 2, 3))):
            values = self.method.choices[name]["values"]
            at = values.index(out[name])
            near = [v for i, v in enumerate(values) if abs(i - at) == 1]
            numbers = isinstance(values[0], (int, float))
            out[name] = self.dice.choice(near if numbers and near and self.dice.random() < 0.7 else values)
        return out

    def child(self, a: dict, b: dict) -> dict:
        return {name: self.dice.choice([p.get(name, c["values"][0]) for p in (a, b)]) for name, c in self.method.choices.items()}

    def proposal(self) -> dict:
        best = [r["form"] for r in self.table.best(KEPT)]
        if len(self.table.rows) < FIRST or len(best) < 2 or self.dice.random() < STRANGERS:
            return self.stranger()
        mother = best[min(int(self.dice.expovariate(0.5)), len(best) - 1)]
        return self.changed(mother) if self.dice.random() < 0.75 else self.child(mother, self.dice.choice(best))

    def next(self) -> dict | None:
        """A legal form that is not in the table; None when none turned up in many throws."""
        for _ in range(20000):
            form = self.proposal()
            why = self.method.broken(form)
            if why:
                self.dropped[why] = self.dropped.get(why, 0) + 1
                continue
            form = self.method.clean(form)
            if self.table.open_for(form):
                return form
        return None


def planted_refused(desk: Desk, method: Method, form: dict) -> bool:
    """A form that loses a key and one that lost a wait: the desk must refuse both before the card."""
    good = True
    for plant in ("key", "wait") if method.conf["kind"] == "reads" else ("wait",):
        row = desk.time(form, plant)
        good = good and row["state"] == "refused"
        print(f"planted {plant}: {row['state']}: {row['why']}", flush=True)
    return good


def told(row: dict) -> str:
    form = " ".join(f"{k}={v}" for k, v in row["form"].items())
    if "score" not in row:
        return f"{row['state']}: {row['why'][:120]} | {form}"
    return (f"{row['ms']:7.2f} ms card + {row['order_ms']:5.1f} order, {row['plan_ms']:5.1f} plan on the host = {row['score']:7.2f} | "
            f"{row['runs']} runs {row['ms10']:.2f} to {row['ms90']:.2f} | control {row['control']:.1f} us | {row['seconds']:.1f} s | {form}")


def counted(method: Method, sample: int = 400) -> str:
    """How many forms hold the written rules; of launch lists also which share of a sample holds as a list."""
    forms = {method.key(clean): clean for clean in (method.clean(f) for f in method.every() if not method.against_a_rule(f))}
    if method.conf["kind"] != "list" or not forms:
        return f"{len(forms)} forms"
    some = random.Random(1).sample(list(forms.values()), min(sample, len(forms)))
    good = sum(not method.broken(f) for f in some)
    return f"{len(forms)} forms by the written rules, {good} of a sample of {len(some)} hold as lists: about {len(forms) * good // len(some)}"


def walk(args, method: Method, table: Table) -> int:
    desk, search = Desk(args.desk, method), Search(method, table, args.seed)
    start, timed, planted = time.monotonic(), 0, True
    if args.planted:
        first = method.clean(search.next())
        planted = planted_refused(desk, method, first)
    while not args.only_planted and time.monotonic() - start < args.seconds and timed < args.forms:
        form = search.next()
        if form is None:
            print("every form in reach stands in the table")
            break
        was = table.best(1)
        row = table.add(form, desk.time(form))
        timed += "score" in row
        if not was or row.get("score", 1e9) < was[0]["score"] or "score" not in row:
            print(f"{time.monotonic() - start:6.1f} s, form {len(table.rows):4d}: {told(row)}", flush=True)
        if row["state"] == "hung":
            raise DeskGone("a form hung; it is marked in the table")
    spent = time.monotonic() - start
    print(f"{timed} forms timed in {spent:.0f} s, {spent / max(timed, 1):.2f} s a form; dropped by rule: {json.dumps(search.dropped)}")
    print("planted faults " + ("refused" if planted else "GOT THROUGH") if args.planted else "nothing planted")
    return 0 if planted and (timed or args.only_planted) else 5


def report(table: Table) -> None:
    print("best by card and host:")
    for row in table.best(8):
        print("  " + told(row))
    cards = sorted((r for r in table.rows.values() if "score" in r), key=lambda r: r["ms"])[:3]
    print("fastest on the card alone:")
    for row in cards:
        print("  " + told(row))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", type=pathlib.Path)
    ap.add_argument("--desk", type=pathlib.Path)
    ap.add_argument("--table", type=pathlib.Path)
    ap.add_argument("--best", type=pathlib.Path)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--seconds", type=float, default=420.0)
    ap.add_argument("--forms", type=int, default=10**9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--only-planted", action="store_true")
    args = ap.parse_args()
    method = Method(args.method)
    if args.count:
        print(f"{method.conf['name']}: {counted(method)}")
        return 0
    if args.best:
        report(Table(args.best, method))
        return 0
    if not args.desk or not args.table:
        ap.error("--desk and --table")
    table = Table(args.table, method)
    try:
        return walk(args, method, table)
    except DeskGone as err:
        print(f"stopped: {err}")
        return 1
    finally:
        report(table)


if __name__ == "__main__":
    sys.exit(main())
