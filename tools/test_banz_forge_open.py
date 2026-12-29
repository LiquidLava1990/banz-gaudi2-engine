"""Tests of banz_forge_open.py: what neither the config nor a tensor name says is asked, with the place in the model's
reference code, and a spec with an open question is never written as a finished one."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402
import banz_forge_layouts  # noqa: E402
import banz_forge_open as opened  # noqa: E402
import banz_forge_ready as ready  # noqa: E402
from test_banz_forge_keys import DENSE_WINDOW, LATENT_MOE, RECURRENT_MOE, dense_cfg  # noqa: E402

ROPE = "dimensions.attention.rope.interleaved"
GATE = "dimensions.attention.output_gate_type"
CODE = '''class MadeUpVisionAttention:
    def forward(self, x):
        return torch.sigmoid(self.gate_proj(x))

def rotate_half(x):
    return torch.cat((-x[..., 64:], x[..., :64]), dim=-1)

class MadeUpAttention:
    def forward(self, x):
        return self.o_proj(x * torch.sigmoid(self.gate_proj(x)))
'''


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    """A checkpoint of a model type nobody has seen, with a gate weight and its reference code beside it."""
    (tmp_path / "config.json").write_text(json.dumps(dense_cfg()), encoding="utf-8")
    names = ["m.layers.0.self_attn.gate_proj.weight", "m.layers.0.self_attn.q_proj.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "a" for n in names}}), encoding="utf-8")
    (tmp_path / "modeling_made_up.py").write_text(CODE, encoding="utf-8")
    return tmp_path


def by_path(rep: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {q["path"]: q for q in rep["open"]}


def test_a_new_model_is_asked_for_its_rope_order_and_gate_form_with_the_place(folder: Path) -> None:
    rep = ready.build(folder, {})
    got = by_path(rep)
    assert not rep["first_form_ready"]
    assert "modeling_made_up.py:6 rotate_half" in got[ROPE]["look"]
    assert "modeling_made_up.py:10 MadeUpAttention.forward" in got[GATE]["look"]  # not the picture tower's gate


def test_what_the_writer_does_not_know_is_not_in_its_spec(folder: Path) -> None:
    spec = ready.build(folder, {})["spec"]
    assert fit.get_path(spec, ROPE) is fit.MISSING and fit.get_path(spec, GATE) is fit.MISSING


def test_norm_offsets_and_an_embedding_norm_are_asked_too(folder: Path) -> None:
    got = by_path(ready.build(folder, {}))
    assert {"dimensions.norm.weight_offset", "dimensions.norm.final_weight_offset", "dimensions.norm.embedding_norm.kind",
            "dimensions.norm.qk_norm"} <= set(got)


def test_no_reference_code_is_said_and_stays_open(folder: Path) -> None:
    (folder / "modeling_made_up.py").unlink()
    assert "no reference code" in by_path(ready.build(folder, {}))[ROPE]["look"]


def test_an_answer_by_hand_or_a_config_key_closes_a_question(folder: Path) -> None:
    assert ROPE not in by_path(ready.build(folder, {ROPE: False}))
    (folder / "config.json").write_text(json.dumps(dense_cfg(output_gate_type="sigmoid", rope_interleave=True)), encoding="utf-8")
    rep = ready.build(folder, {})
    assert not {ROPE, GATE} & set(by_path(rep))
    assert fit.get_path(rep["spec"], ROPE) is True


def run(folder: Path, out: Path, *more: str) -> int:
    return ready.main([str(folder), "--out", str(out), *more])


def test_an_open_spec_is_a_draft_no_reader_takes(folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "spec.json"
    assert run(folder, out) == 1
    draft = json.loads((tmp_path / "spec.draft.json").read_text(encoding="utf-8"))
    assert not out.exists() and fit.get_path(draft, ROPE) == "UNKNOWN" and fit.get_path(draft, GATE) == "UNKNOWN"
    assert any("interleaved" in e for e in fit.load_forge().validate_spec_against_schema(draft))
    assert "OPEN" in capsys.readouterr().out


def test_with_every_question_answered_the_spec_is_written(folder: Path, tmp_path: Path) -> None:
    out, answers = tmp_path / "spec.json", []
    for path in by_path(ready.build(folder, {})):
        value = {ROPE: "false", GATE: "sigmoid"}.get(path, "0.0" if path.endswith("offset") else "none")
        answers += ["--set", f"{path}={'false' if path.endswith('qk_norm') else value}"]
    run(folder, out, *answers)
    assert out.is_file() and not (tmp_path / "spec.draft.json").exists()


def test_a_written_answer_holds_only_while_its_line_is_in_the_reference_code(folder: Path) -> None:
    good = {"path": GATE, "value": "sigmoid", "file": "modeling_made_up.py", "in": "MadeUpAttention.forward",
            "says": "torch.sigmoid(self.gate_proj("}
    code = opened.reference_files(folder, "made_up")
    assert opened.check_answer(good, code) == ("holds", "modeling_made_up.py:10 MadeUpAttention.forward")
    assert opened.check_answer({**good, "says": "torch.tanh("}, code)[0] == "moved"
    assert opened.check_answer(good, [])[0] == "not checked"


def test_every_written_answer_has_a_question_and_a_line() -> None:
    data = opened.load()
    paths = {q["path"] for q in data["questions"]}
    for rows in data["answers"].values():
        assert paths >= {r["path"] for r in rows if not r.get("detail")}
        assert all(r["says"] and r["in"] and r["file"] for r in rows)


def test_a_reason_covers_only_the_served_value_it_names() -> None:
    forged = {"a": 1, "copy": {"b": 7}}
    assert opened.explains({"why": "x"}, forged, 5)
    assert opened.explains({"why": "x", "served": 5}, forged, 5) and not opened.explains({"why": "x", "served": 5}, forged, 6)
    assert opened.explains({"why": "x", "same_as": "copy.b"}, forged, 7) and not opened.explains({"why": "x", "same_as": "copy.b"}, forged, 8)


def test_inspect_runs_without_numpy(folder: Path, tmp_path: Path) -> None:
    """The writer is for any machine with a plain python: nothing on inspect's way may load the packer."""
    run = tmp_path / "run.py"
    run.write_text("import runpy, sys\nsys.modules['numpy'] = None\nsys.argv = sys.argv[1:]\n"
                   f"sys.path.insert(0, {str(TOOLS_DIR)!r})\nrunpy.run_path(sys.argv[0], run_name='__main__')\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", str(run), str(TOOLS_DIR / "banz_forge.py"), "inspect", str(folder)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "OPEN" in done.stdout, done.stderr[-500:]


def test_the_tool_names_no_model() -> None:
    text = (TOOLS_DIR / "banz_forge_open.py").read_text(encoding="utf-8").lower()
    assert not [w for w in ("deepseek", "dsv4", "qwen", "glm", "muse", "gemma") if w in text]


def differences(folder: Path, served: Path, prefix: str) -> List[str]:
    if not (folder / "config.json").is_file() or not served.is_file():
        pytest.skip(f"{folder} or {served} not on this machine")
    rep = ready.build(folder, {})
    assert rep["open"] == []
    return opened.unexplained(rep["spec"], banz_forge_layouts.load_spec(served), prefix)


MODELS = TOOLS_DIR.parent / "models"


@pytest.mark.parametrize("folder,served,name", [
    (LATENT_MOE, MODELS / "deepseek_v4_1_flash_1214.json", "deepseek_v41_text"),
    (RECURRENT_MOE, MODELS / "qwen4_35b_a3b.json", "qwen4_moe_text"),
    (DENSE_WINDOW, MODELS / "card_ready" / "muse_glimmer.spec.json", "muse_glimmer_text")])
def test_the_three_models_come_out_as_served(folder: Path, served: Path, name: str) -> None:
    """Every field that differs from the spec the engine runs has a reason in forge_open_facts.json."""
    assert differences(folder, served, name) == []
