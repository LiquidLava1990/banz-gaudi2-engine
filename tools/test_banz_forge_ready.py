"""Tests of banz_forge_ready.py: a job is green only when every number is known, inside the limit of its part, the
line of that limit is in the tree, and somebody outside the tests calls the part."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402
import banz_forge_ready as ready  # noqa: E402
from test_banz_forge_keys import DENSE_WINDOW, LATENT_MOE, RECURRENT_MOE  # noqa: E402

CORE = "engine/include/banz/core"


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    core = tmp_path / CORE
    core.mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (core / "part.hpp").write_text("if (width != 256u) return false;\nint heads;\n", encoding="utf-8")
    (core / "inner.hpp").write_text('#include "banz/core/part.hpp"\n', encoding="utf-8")
    (tmp_path / "tools" / "runner.cpp").write_text('#include "banz/core/inner.hpp"\n', encoding="utf-8")
    monkeypatch.setattr(fit, "REPO_ROOT", tmp_path)
    ready.include_graph.cache_clear()
    yield tmp_path
    ready.include_graph.cache_clear()


JOB = {"job": "j", "phase": "step", "parts": [{"file": f"{CORE}/part.hpp", "anchor": "width"}], "numbers": ["a.width"]}


def limits(**check: Any) -> Dict[str, Any]:
    base = {"fact": "a.width", "op": "in", "value": [256], "gate": {"file": f"{CORE}/part.hpp", "anchor": "width != 256u"},
            "why": "the part takes 256", "fix": "build", "lines": 10}
    return {"checks": [{**base, **check}]}


def verdict(width: Any, lim: Dict[str, Any], cards: tuple = (1,)) -> Dict[str, Any]:
    spec = {"a": {"width": width}} if width is not None else {}
    return ready.judge(JOB, lim, spec, cards, [])


def test_a_number_inside_the_limit_is_taken(tree: Path) -> None:
    row = verdict(256, limits())
    assert row["verdict"] == "TAKES"
    assert f"{CORE}/part.hpp:1" in row["proof"][0]


def test_a_number_outside_the_limit_needs_a_build(tree: Path) -> None:
    row = verdict(128, limits())
    assert row["verdict"] == "BUILD"
    assert "128" in row["why"][0] and "the part takes 256" in row["why"][0]


def test_a_choice_is_set_not_built(tree: Path) -> None:
    assert verdict(128, limits(fix="set"))["verdict"] == "SET"


def test_an_unknown_number_is_never_green(tree: Path) -> None:
    assert verdict(None, limits())["verdict"] == "UNKNOWN"


def test_a_number_without_a_rule_is_never_green(tree: Path) -> None:
    row = verdict(256, {"checks": []})
    assert row["verdict"] == "UNKNOWN" and "a.width" in row["why"][0]


def test_a_job_without_an_entry_is_never_green(tree: Path) -> None:
    assert verdict(256, None)["verdict"] == "UNKNOWN"


def test_a_moved_limit_line_is_never_green(tree: Path) -> None:
    row = verdict(256, limits(gate={"file": f"{CORE}/part.hpp", "anchor": "no such line"}))
    assert row["verdict"] == "UNKNOWN" and "read the part again" in row["why"][0]


def test_a_refused_key_of_the_job_needs_a_build(tree: Path) -> None:
    refused = [{"key": "text.x", "state": "refused", "why": "x = 3: nobody reads it", "job": "j"}]
    row = ready.judge(JOB, limits(), {"a": {"width": 256}}, (1,), refused)
    assert row["verdict"] == "BUILD" and "nobody reads it" in row["why"][0]


def test_a_value_the_writer_only_assumed_is_never_green(tree: Path) -> None:
    row = ready.judge(JOB, limits(), {"a": {"width": 256}}, (1,), [], ["a.width"])
    assert row["verdict"] == "UNKNOWN"
    assert "a.width = 256" in row["why"][0] and "--set a.width=" in row["why"][0]


def test_an_assumed_value_is_settled_by_hand_or_by_a_shipped_spec_of_the_same_model_type() -> None:
    spec = {"hf_reference": {"model_type": "t"}, "dimensions": {"norm": {"type": "RMSNorm", "qk_norm": False, "eps": 1e-6}}}
    shipped = [{"hf_reference": {"model_type": "t"}, "dimensions": {"norm": {"type": "RMSNorm", "qk_norm": True}}}]
    paths = ["dimensions.norm.type", "dimensions.norm.qk_norm", "dimensions.norm.eps"]
    assert ready.unsettled(spec, paths, {"dimensions.norm.eps": 1e-6}, shipped) == ["dimensions.norm.qk_norm"]
    shipped[0]["hf_reference"]["model_type"] = "other"
    assert ready.unsettled(spec, paths, {}, shipped) == paths


def test_a_part_without_a_caller_is_not_green(tree: Path) -> None:
    (tree / "tools" / "runner.cpp").write_text("int main() {}\n", encoding="utf-8")
    (tree / "tools" / "test_part.cpp").write_text('#include "banz/core/part.hpp"\n', encoding="utf-8")
    row = verdict(256, limits())
    assert row["verdict"] == "BUILD" and "no caller" in row["why"][0]


@pytest.mark.parametrize("user", ["engine/src/core/part.cpp", "tools/loose_header.hpp"])
def test_only_a_source_file_outside_the_core_is_a_caller(tree: Path, user: str) -> None:
    (tree / "tools" / "runner.cpp").unlink()
    (tree / user).parent.mkdir(parents=True, exist_ok=True)
    (tree / user).write_text('#include "banz/core/part.hpp"\n', encoding="utf-8")
    assert "no caller" in verdict(256, limits())["why"][0]


def test_a_program_that_only_prints_plans_is_no_caller(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert verdict(256, limits())["verdict"] == "TAKES"
    monkeypatch.setattr(ready, "plan_printers", lambda: ("tools/runner.cpp",))
    assert "no caller" in verdict(256, limits())["why"][0]


def test_a_gone_part_is_missing(tree: Path) -> None:
    (tree / CORE / "part.hpp").unlink()
    assert verdict(256, limits())["verdict"] == "MISSING"


def test_the_absence_of_a_word_holds_only_while_it_is_absent(tree: Path) -> None:
    lim = limits(op="absent", gate={"dir": CORE, "word": "soft_gate"})
    assert verdict(256, lim)["verdict"] == "BUILD"
    (tree / CORE / "new.hpp").write_text("soft_gate\n", encoding="utf-8")
    assert verdict(256, lim)["verdict"] == "UNKNOWN"


def test_a_limit_may_hold_on_some_card_counts_only(tree: Path) -> None:
    spec = {"dimensions": {"attention": {"num_attention_heads": 64}}}
    job = {**JOB, "numbers": ["dimensions.attention.num_attention_heads"]}
    lim = limits(fact="card.query_heads", op="max", value=16, covers=["dimensions.attention.num_attention_heads"])
    row = ready.judge(job, lim, spec, (1, 4, 8), [])
    assert (row["verdict"], row["cards"]) == ("TAKES", [4, 8])
    assert any("1 card" in w for w in row["why"])


def test_a_live_spec_value_no_job_judges_is_listed() -> None:
    spec = {"dimensions": {"attention": {"head_dim": 256, "odd_new_thing": 3, "off_thing": 0}}}
    jobs = [{"job": "j", "numbers": ["dimensions.attention.head_dim"]}]
    assert ready.unjudged(spec, jobs, {"j": {"checks": []}}, {}) == ["dimensions.attention.odd_new_thing"]


def test_every_job_and_number_has_a_rule_and_every_line_is_in_the_tree() -> None:
    data = ready.load_limits()
    for job in ready.load_jobs(data):
        entry = data["jobs"].get(job["job"])
        assert entry is not None, job["job"]
        covered = {p for c in entry["checks"] for p in ready.covers(c)}
        assert set(job.get("numbers", [])) <= covered, job["job"]
        for check in entry["checks"]:
            assert ready.gate_state(check["gate"])[0], (job["job"], check["gate"])


def test_the_tools_name_no_model() -> None:
    for name in ("banz_forge_ready.py", "banz_forge_keys.py"):
        text = (TOOLS_DIR / name).read_text(encoding="utf-8").lower()
        assert not [w for w in ("deepseek", "dsv4", "qwen", "glm", "muse") if w in text]


KV_CHOICE = {"kv_cache.dtype": "int4_symmetric_group256", "kv_cache.scale_dtype": "fp32"}
BUILT: Dict[str, Dict[str, Any]] = {}


def report(folder: Path, choices: Dict[str, Any] = {}) -> Dict[str, Any]:
    """One build a folder and choice for all tests."""
    if not (folder / "config.json").is_file():
        pytest.skip(f"{folder} not on this machine")
    key = f"{folder} {sorted(choices)}"
    if key not in BUILT:
        BUILT[key] = ready.build(folder, choices)
        BUILT[key]["by"] = {row["job"].split(" (")[0]: row for row in BUILT[key]["jobs"]}
    return BUILT[key]


def test_the_parts_the_served_latent_model_runs_are_green_at_four_cards() -> None:
    by = report(LATENT_MOE)["by"]
    for job in ("attention mechanics", "attention formula kernel", "key search", "router and expert pick",
                "routed experts loop", "expert unpack", "prompt attention", "model backend"):
        assert by[job]["verdict"] == "TAKES" and 4 in by[job]["cards"], (job, by[job]["why"])
    # core/exchange_chain.hpp is reached by core and tests only: the served runner sums through other exchange parts
    assert "exchange_chain.hpp: no caller" in by["card exchange"]["why"][0]


def test_the_dense_window_model_has_no_false_green() -> None:
    rep = report(DENSE_WINDOW)
    for job in ("attention mechanics", "attention formula kernel", "prompt attention", "model backend",
                "window attention"):
        assert rep["by"][job]["verdict"] != "TAKES", job
    assert not rep["first_form_ready"]


def test_the_recurrent_moe_model_is_not_served_by_the_loops_of_the_latent_one() -> None:
    by = report(RECURRENT_MOE)["by"]
    for job in ("routed experts loop", "mHC residual streams", "key search", "host n-gram memory", "shared expert"):
        assert by[job]["verdict"] != "TAKES", job
    after = report(RECURRENT_MOE, KV_CHOICE)["by"]
    for job in ("attention formula kernel", "prompt attention"):
        assert by[job]["verdict"] == "SET", job
        assert after[job]["verdict"] == "TAKES", (job, after[job]["why"])


def test_the_facts_no_config_key_holds_are_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """This model stores its norm weights around 0, norms queries and keys without a tensor and turns the halves of a
    head: nothing in the folder says so. With its written answers gone each is asked, with the place in the code."""
    if not (DENSE_WINDOW / "config.json").is_file():
        pytest.skip(f"{DENSE_WINDOW} not on this machine")
    assert report(DENSE_WINDOW)["open"] == []
    monkeypatch.setitem(ready.opened.load(), "answers", {})
    rep = ready.build(DENSE_WINDOW, {})
    look = {q["path"]: q["look"] for q in rep["open"]}
    assert "rotate_half" in look["dimensions.attention.rope.interleaved"]
    assert "Attention.forward" in look["dimensions.attention.output_gate_type"]
    assert "CenteredRMSNorm.forward" in look["dimensions.norm.weight_offset"]
    assert "dimensions.norm.qk_norm" in look and not rep["first_form_ready"]


@pytest.mark.parametrize("folder", [LATENT_MOE, RECURRENT_MOE, DENSE_WINDOW])
def test_a_picture_tower_is_never_a_core_part(folder: Path) -> None:
    assert report(folder)["by"]["picture input"]["verdict"] == "BUILD"


def test_the_report_is_plain_json(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 1024, "num_hidden_layers": 2}), encoding="utf-8")
    json.dumps(ready.build(tmp_path, {}), default=str)


@pytest.mark.parametrize("path,value", [("head_dim", 192), ("v_head_dim", 256), ("qk_rope_head_dim", 128)])
def test_the_latent_formula_judges_every_width_it_covers(path: str, value: int) -> None:
    rep = report(LATENT_MOE)
    spec = json.loads(json.dumps(rep["spec"]))
    spec["dimensions"]["attention"][path] = value
    data = ready.load_limits()
    job = next(j for j in ready.load_jobs(data) if j["job"] == "attention formula kernel")
    assert ready.judge(job, data["jobs"][job["job"]], spec, (4,), [])["verdict"] == "BUILD"


def test_a_new_model_type_is_never_ready_before_its_reference_code_is_read(tmp_path: Path) -> None:
    """A norm on the embedding or a norm without weights has no key and no tensor: only the code shows it."""
    ok = {"cards": [1], "refused": [], "left": [], "names": ["a"]}
    spec = {"hf_reference": {"model_type": "never_seen"}}
    code = tmp_path / "modeling.py"
    code.write_text("class A: pass\n", encoding="utf-8")
    assert not ready.is_ready(ok, ready.code_known(spec, None, []))
    assert ready.is_ready(ok, ready.code_known(spec, code, []))
    assert not ready.is_ready(ok, ready.code_known(spec, tmp_path / "gone.py", []))
    assert ready.is_ready(ok, ready.code_known(spec, None, [spec]))
    assert not ready.is_ready({**ok, "names": []}, True)
