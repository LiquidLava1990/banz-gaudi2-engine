"""Tests of banz_card_ready.py that need no image and no model: a part that cannot run is red, a missed plant is told,
and each planted fault really changes the form. The parts themselves are proven by the command's own --plants."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_card_ready as card  # noqa: E402
import card_ready_client as client  # noqa: E402

FORMS = TOOLS_DIR.parent / "models" / "card_ready"
FORM = json.loads((FORMS / "muse_glimmer.json").read_text(encoding="utf-8"))


def rehearse(form: Dict[str, Any], tmp: Path) -> card.Rehearsal:
    return card.Rehearsal(form, TOOLS_DIR.parent / "models" / "card_ready", tmp, "0")


def test_a_part_that_cannot_run_is_red(tmp_path: Path) -> None:
    got = card.check(rehearse({"kind": "x"}, tmp_path), card.PARTS)
    assert set(got) == set(card.PARTS) and not any(ok for ok, _why in got.values())


@pytest.mark.parametrize("name", sorted(p.name for p in FORMS.glob("*.json") if ".spec." not in p.name))
def test_every_plant_changes_the_form_and_names_known_parts(name: str, tmp_path: Path) -> None:
    given = json.loads((FORMS / name).read_text(encoding="utf-8"))
    plants = card.plants_of(given)
    assert len(plants) == (7 if "reference" in given["layers"] else 6)
    for n, (fault, (plant, reasons)) in enumerate(plants.items()):
        form = copy.deepcopy(given)
        folder = plant(form, FORMS, tmp_path / str(n))
        changed = (folder / form["spec"]).resolve().read_text(encoding="utf-8") != (FORMS / given["spec"]).resolve().read_text(encoding="utf-8")
        assert (form != given) or changed, fault
        assert folder == FORMS or changed, fault
        assert reasons and set(reasons) <= set(card.PARTS) and all(reasons.values()), fault


def test_the_layer_faults_of_an_expert_model_each_have_their_own_reason() -> None:
    words = [reasons["layers"] for _plant, reasons in card.EXPERT_PLANTS.values() if "layers" in reasons]
    assert len(words) == 5 == len(set(words))


def test_an_expert_model_goes_to_the_reference_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr(card.Rehearsal, "simulated", lambda _self, part, program, args, passed, **_k: asked.append((part, program, args, passed)) or (True, ""))
    form = json.loads((FORMS / "qwen4_moe.json").read_text(encoding="utf-8"))
    assert rehearse(form, tmp_path).layers()[0] and "plant" not in asked[0][2]
    form["layers"]["plant"] = "experts swapped"
    assert rehearse(form, tmp_path).layers()[0] and asked[1][2]["plant"] == "experts swapped"
    assert {a[1] for a in asked} == {"expert_layer.py"}


def test_a_table_that_is_not_in_memory_stops_the_start(tmp_path: Path) -> None:
    table = tmp_path / "table.bin"
    with table.open("wb") as out:
        out.truncate(1 << 20)  # a hole: no page of it is held
    ok, why = rehearse({**FORM, "resident": [str(table)]}, tmp_path).start()
    assert not ok and "not in memory" in why


def test_a_missed_plant_fails_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    for part in card.PARTS:
        monkeypatch.setattr(card.Rehearsal, part, lambda _self: (True, "blind"))
    assert not card.try_plants(FORM, TOOLS_DIR.parent / "models" / "card_ready", tmp_path, "0")
    assert "MISSED by" in capsys.readouterr().out


def test_red_for_another_reason_is_a_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    for part in card.PARTS:
        monkeypatch.setattr(card.Rehearsal, part, lambda _self: (False, "no image"))
    assert not card.try_plants(FORM, TOOLS_DIR.parent / "models" / "card_ready", tmp_path, "0")
    assert "CAUGHT" not in capsys.readouterr().out


def test_not_all_parts_is_not_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    for part in card.PARTS:
        monkeypatch.setattr(card.Rehearsal, part, lambda _self: (True, "fine"))
    form = str(TOOLS_DIR.parent / "models" / "card_ready" / "muse_glimmer.json")
    assert card.main([form, "--only", "spec", "--work", str(tmp_path)]) == 1
    assert "NOT ALL PARTS RAN" in capsys.readouterr().out
    assert card.main([form, "--work", str(tmp_path)]) == 0


def test_a_compare_against_the_references_own_stream_is_refused(tmp_path: Path) -> None:
    form = {**FORM, "card_compare": {"from": "reference", "limits": [0.15, 0.2]}}
    ok, why = rehearse(form, tmp_path).layers()
    assert not ok and "adds up" in why


def test_only_a_stop_at_the_missing_card_counts_as_a_start(tmp_path: Path) -> None:
    log = tmp_path / "runner.log"
    log.write_text("[INFO] x\n[FAIL] --spec, --pack and --elfs are needed\n", encoding="utf-8")
    assert not client.failure(log).startswith(client.NO_CARD)
    log.write_text("[FAIL] setup: no device\n", encoding="utf-8")
    assert client.failure(log).startswith(client.NO_CARD)


def test_the_command_names_no_model() -> None:
    for name in ("banz_card_ready.py", "card_ready_client.py"):
        text = (TOOLS_DIR / name).read_text(encoding="utf-8").lower()
        assert not [w for w in ("deepseek", "dsv4", "qwen", "glm", "muse", "gemma") if w in text]
