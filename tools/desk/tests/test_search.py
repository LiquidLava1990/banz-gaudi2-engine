"""The search: rules before the desk, nothing timed twice, the best found, a hang and a broken method end it."""
import json
import pathlib
import subprocess
import sys

import pytest
import search

TOOLS = pathlib.Path(__file__).resolve().parents[1]
METHOD = {"name": "toy", "kind": "reads", "job": {}, "choices": {
    "a": {"values": list(range(10))}, "b": {"values": list(range(30))}, "c": {"values": [1, 2], "when": "b > 20"}},
    "rules": [["a hang is not asked for", "a != 9 and a != 8"], ["the sum fits", "a + b < limit"]], "facts": {"limit": 25}, "score": {"card_ms": 1.0}}


@pytest.fixture(name="toy")
def _toy(tmp_path):
    (tmp_path / "toy.json").write_text(json.dumps(METHOD))
    jobs = tmp_path / "jobs"
    (jobs / "in").mkdir(parents=True)
    desk = subprocess.Popen([sys.executable, "-B", str(TOOLS / "tests/fake_desk.py"), str(jobs)], stdout=subprocess.DEVNULL)
    yield tmp_path
    (jobs / "CLOSE").touch()
    desk.wait(10)


def run(toy, *more):
    done = subprocess.run([sys.executable, "-B", str(TOOLS / "search.py"), str(toy / "toy.json"), "--desk", str(toy / "jobs"), "--table", str(toy / "t.jsonl"), *more],
                          capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
    rows = [json.loads(ln) for ln in (toy / "t.jsonl").read_text().splitlines()] if (toy / "t.jsonl").exists() else []
    return done, rows


def test_finds_the_best_and_times_nothing_twice(toy):
    done, rows = run(toy, "--forms", "90", "--planted")
    assert done.returncode == 0, done.stdout + done.stderr
    assert min(r["ms"] for r in rows) == 10.0  # a=5, b=3 of 191 legal forms
    more, both = run(toy, "--forms", "60", "--seed", "2")
    assert more.returncode == 0 and len(both) == 150 and len({r["key"] for r in both}) == 150
    assert all(r["form"]["a"] < 8 and r["form"]["a"] + r["form"]["b"] < 25 for r in both)
    assert all(("c" in r["form"]) == (r["form"]["b"] > 20) for r in both)  # a choice that means nothing is not in the name
    last, all_rows = run(toy, "--forms", "500", "--seed", "3")
    assert "stands in the table" in last.stdout and len({r["key"] for r in all_rows}) == len(all_rows)


def test_a_hung_form_is_marked_and_never_sent_again(toy):
    (toy / "toy.json").write_text(json.dumps(METHOD | {"rules": [["only the one that hangs", "a == 9 and b == 0"]]}))
    done, rows = run(toy, "--forms", "5")
    assert done.returncode == 1 and [r["state"] for r in rows] == ["hung"]
    method = search.Method(toy / "toy.json")
    assert not search.Table(toy / "t.jsonl", method).open_for({"a": 9, "b": 0})


def test_a_broken_method_marks_no_form(toy):
    (toy / "toy.json").write_text(json.dumps(METHOD | {"job": {"broken": "1"}}))
    done, rows = run(toy, "--forms", "5")
    assert done.returncode == 1 and "no key list" in done.stdout and not rows


def test_a_control_that_was_off_is_tried_once_more(tmp_path):
    (tmp_path / "toy.json").write_text(json.dumps(METHOD))
    method = search.Method(tmp_path / "toy.json")
    table, form = search.Table(tmp_path / "t.jsonl", method), {"a": 1, "b": 1}
    off = {"id": "x", "state": "no verdict", "why": "", "ms": 1.0, "order_ms": 0.0, "plan_ms": 0.0}
    table.add(form, off)
    assert table.open_for(form)
    table.add(form, off)
    assert not table.open_for(form) and not table.best(3)


def test_every_method_file_allows_forms_and_names_its_rules():
    for path in sorted((TOOLS / "methods").glob("*.json")):
        method = search.Method(path)
        walk = search.Search(method, search.Table(pathlib.Path("/nowhere"), method), 1)
        forms = [walk.next() for _ in range(20)]
        assert all(forms) and all(not method.broken(f) for f in forms), path
