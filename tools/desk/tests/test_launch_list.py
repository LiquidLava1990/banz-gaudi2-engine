"""Launch lists from a method file: waits named by themselves, banks that would be read after another unit's write thrown out."""
import json
import pathlib

import launch_list
import pytest
import search

METHODS = pathlib.Path(__file__).resolve().parents[1] / "methods"
W = {"copy": ["out"]}


def lines(*texts):
    return [ln.rsplit(" @", 1)[1] for ln in launch_list.with_waits([launch_list.Launch(t, W) for t in texts])]


def copy(a, b):
    return f"kernel copy grid 1 box 1 in={a}:u8:4 out={b}:u8:4"


def test_a_launch_waits_for_what_it_reads_and_for_who_still_reads_what_it_writes():
    assert lines(copy("a", "b"), copy("c", "d"), copy("b", "e"), copy("x", "b")) == ["0", "1", "2<0", "3<2"]
    assert lines(copy("a", "b"), copy("a", "b+4")) == ["0", "1"]  # beside each other: no wait
    assert lines(copy("p", "a"), "matrix 1x4x4 fp8 bf16 a w g", "matrix 1x4x4 fp8 bf16 g w h", copy("h", "z")) == ["0", "m0<0", "m1", "1<m1"]


def test_every_control_is_a_legal_form():
    for path in METHODS.glob("*.json"):
        method = search.Method(path)
        assert method.broken(method.conf.get("control", {})) == "" if method.conf["kind"] == "list" else True, path


@pytest.mark.parametrize("name", ["expert_group", "expert_wave_48"])
@pytest.mark.parametrize("more", [{"up_level": "chip", "up_banks": 1, "up_lead": 1}, {"up_level": "chip", "up_banks": 2, "up_lead": 4, "down_level": "card"},
                                  {"down_level": "chip", "down_banks": 2, "down_lead": 2}])
def test_unpacking_ahead_into_a_bank_still_in_use_is_thrown_out(name, more):
    method = search.Method(METHODS / f"{name}.json")
    assert "another unit" in method.broken({**method.conf["control"], **more})


def test_a_read_before_its_write_is_thrown_out(tmp_path):
    conf = json.loads((METHODS / "expert_group.json").read_text())
    steps = conf["list"]["phases"][0]["steps"]
    steps.insert(0, steps.pop())  # the last product before all that feeds it
    (tmp_path / "early.json").write_text(json.dumps(conf))
    method = search.Method(tmp_path / "early.json")
    assert "before" in method.broken(method.conf["control"])
