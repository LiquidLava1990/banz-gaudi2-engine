"""Tests of banz_forge_drafter.py: a block drafter's config and tensor list into the model spec, each key accounted for,
each tensor held against the sizes, and what the core has for it."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_drafter as fd  # noqa: E402

CONFIG: Dict[str, Any] = {
    "architectures": ["AnyDraftModel"], "model_type": "any", "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 5e5, "rope_type": "default"}, "vocab_size": 384, "hidden_act": "silu",
    "attention_bias": False, "tie_word_embeddings": False, "is_causal": False, "num_target_layers": 8,
    "max_position_embeddings": 4096, "sliding_window": 256, "use_sliding_window": True, "max_window_layers": 2,
    "layer_types": ["sliding_attention"] * 2, "dtype": "bfloat16", "use_cache": False,
    "dflash_config": {"block_size": 8, "mask_token_id": 380, "target_layer_ids": [1, 4, 7], "conv_kernel_size": 2,
                      "conv_group_size": 16, "selector_rank": 128, "selector_top_k": 16},
}
TARGET: Dict[str, Any] = {"architecture": {"hidden_size": 256, "num_hidden_layers": 8, "vocab_size": 384},
                          "decode_loop": {"kind": "Autoregressive", "async_depth": 2}, "levers": {"drafter_mode": "off"}}


def write_drafter(folder: Path, cfg: Dict[str, Any], change: Dict[str, List[int]] | None = None) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    header, at = {}, 0
    for name, shape in {**fd.tensor_shapes(fd.facts(CONFIG)[0], CONFIG["hidden_size"], CONFIG["vocab_size"]), **(change or {})}.items():
        size = 2
        for s in shape:
            size *= s
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(header).encode()
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(8 + len(raw) + at)
    return folder


def with_key(path: str, value: Any) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(CONFIG))
    node = cfg
    *head, last = path.split(".")
    for k in head:
        node = node[k]
    node[last] = value
    return cfg


def test_facts_go_into_the_target_spec_and_nothing_else_moves(tmp_path: Path) -> None:
    spec, problems = fd.spec_with_drafter(TARGET, write_drafter(tmp_path / "d", CONFIG))
    assert problems == []
    d = spec["decode_loop"]["speculation"]["block_drafter"]
    assert (d["num_layers"], d["num_attention_heads"], d["num_key_value_heads"], d["head_dim"]) == (2, 8, 2, 128)
    assert (d["dense_intermediate_size"], d["norm_eps"], d["rope_theta"], d["sliding_window_size"]) == (512, 1e-5, 5e5, 256)
    assert (d["block_size"], d["mask_token_id"], d["target_layer_ids"]) == (8, 380, [1, 4, 7])
    assert (d["conv_taps"], d["conv_group"], d["selector_rank"], d["selector_top_k"]) == (2, 16, 128, 16)
    spec["decode_loop"].pop("speculation")
    assert spec == TARGET and "speculation" not in TARGET["decode_loop"]


@pytest.mark.parametrize("path, value, word", [
    ("hidden_act", "gelu", "hidden_act"), ("attention_bias", True, "attention_bias"), ("is_causal", True, "is_causal"),
    ("hidden_size", 512, "hidden_size"), ("vocab_size", 512, "vocab_size"), ("num_target_layers", 9, "num_target_layers"),
    ("layer_types", ["sliding_attention", "full_attention"], "layer_types"), ("a_new_key", 3, "a_new_key"),
    ("dflash_config.a_new_key", 3, "a_new_key"), ("rope_parameters.rope_type", "yarn", "rope_type"),
    ("num_key_value_heads", 3, "num_key_value_heads"), ("dflash_config.target_layer_ids", [1, 8], "target_layer_ids"),
    ("dflash_config.selector_top_k", 32, "selector_top_k"),
])
def test_a_key_the_core_does_not_take_is_named(tmp_path: Path, path: str, value: Any, word: str) -> None:
    folder = write_drafter(tmp_path / "d", CONFIG)
    (folder / "config.json").write_text(json.dumps(with_key(path, value)), encoding="utf-8")
    _, problems = fd.spec_with_drafter(TARGET, folder)
    assert any(word in p for p in problems), problems


def test_a_tensor_of_another_shape_a_missing_and_an_extra_one_are_named(tmp_path: Path) -> None:
    folder = write_drafter(tmp_path / "d", CONFIG, {"fc.weight": [256, 512], "layers.0.extra.weight": [4]})
    _, problems = fd.spec_with_drafter(TARGET, folder)
    assert any("fc.weight" in p for p in problems) and any("layers.0.extra.weight" in p for p in problems)
    assert len(problems) == 2


def test_the_judge_finds_each_limit_line_in_the_tree() -> None:
    rows = fd.judge(fd.facts(CONFIG)[0], 256, 384)
    assert rows and all(r.verdict in ("HAS", "BUILD") for r in rows), rows
    moved = [r for r in rows if r.verdict == "BUILD" and "line is gone" in r.why]
    assert moved == []
