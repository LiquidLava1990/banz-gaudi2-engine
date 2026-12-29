"""Tests of banz_forge_keys.py: every config key is carried into the spec (proved by changing it), needed later, not
needed with a reason, or refused with a message. Nothing may drop out in silence."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402
import banz_forge_keys as keys  # noqa: E402

RECURRENT_MOE = Path("/data/models/Qwen4-35B-A3B-FP8-Abliterated")
LATENT_MOE = Path("/mnt/data2/models/DeepSeek-V4.1-Flash-1214")
DENSE_WINDOW = Path("/mnt/data1/models/Muse-Glimmer-1.5-30B")
STATES = {"carried", "later", "not needed", "refused"}


def dense_cfg(**extra: Any) -> Dict[str, Any]:
    text = {"model_type": "made_up", "hidden_size": 1024, "num_hidden_layers": 4, "num_attention_heads": 8,
            "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 4096, "vocab_size": 32000,
            "rms_norm_eps": 1e-5, "hidden_act": "silu", "rope_theta": 10000.0, "max_position_embeddings": 32768}
    return {"architectures": ["MadeUp"], "text_config": {**text, **extra}}


def moe_cfg(**extra: Any) -> Dict[str, Any]:
    return dense_cfg(**{"num_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 512, **extra})


def judge(cfg: Dict[str, Any], names: List[str] = []) -> Dict[str, Dict[str, Any]]:
    _, rows = keys.account(cfg, names)
    return {row["key"]: row for row in rows}


def test_every_key_gets_one_state() -> None:
    cfg = dense_cfg(initializer_range=0.02, brand_new_factor=3.0)
    _, rows = keys.account(cfg, [])
    assert sorted(r["key"] for r in rows) == sorted(["root.architectures"] + [f"text.{k}" for k in cfg["text_config"]])
    assert {r["state"] for r in rows} <= STATES


def test_a_key_that_changes_the_spec_is_carried_and_names_the_field() -> None:
    row = judge(dense_cfg())["text.head_dim"]
    assert row["state"] == "carried"
    assert "dimensions.attention.head_dim" in row["fields"]


def test_a_key_nobody_reads_is_refused_with_its_name_and_value() -> None:
    row = judge(dense_cfg(brand_new_factor=3.0))["text.brand_new_factor"]
    assert row["state"] == "refused"
    assert "brand_new_factor" in row["why"] and "3.0" in row["why"]


def test_a_training_key_is_not_needed_only_at_the_value_that_makes_it_so() -> None:
    assert judge(dense_cfg(attention_dropout=0.0))["text.attention_dropout"]["state"] == "not needed"
    assert judge(dense_cfg(attention_dropout=0.1))["text.attention_dropout"]["state"] == "refused"


def test_a_value_the_writer_would_change_in_silence_is_refused() -> None:
    # the writer maps the exact gelu to the tanh form, and an unknown router score to softmax
    assert judge(dense_cfg(hidden_act="gelu"))["text.hidden_act"]["state"] == "refused"
    assert judge(moe_cfg(scoring_func="entmax"))["text.scoring_func"]["state"] == "refused"
    assert judge(dense_cfg(hidden_act="silu"))["text.hidden_act"]["state"] == "carried"


def test_a_null_key_is_unset() -> None:
    assert judge(dense_cfg(pad_token_id=None))["text.pad_token_id"]["state"] == "not needed"


def test_a_root_copy_of_a_text_key_must_agree() -> None:
    cfg = dense_cfg(tie_word_embeddings=False)
    cfg["tie_word_embeddings"] = False
    assert judge(cfg)["root.tie_word_embeddings"]["state"] == "not needed"
    cfg["tie_word_embeddings"] = True
    assert judge(cfg)["root.tie_word_embeddings"]["state"] == "refused"


def test_gate_and_shared_expert_keys_reach_the_spec() -> None:
    cfg = moe_cfg(output_gate_type="sigmoid", shared_expert_intermediate_size=512)
    spec, _ = keys.account(cfg, [])
    assert fit.get_path(spec, "dimensions.attention.attention_output_gate") is True
    assert fit.get_path(spec, "dimensions.attention.output_gate_type") == "sigmoid"
    assert fit.get_path(spec, "dimensions.ffn.moe.shared_intermediate_size") == 512
    assert fit.get_path(spec, "dimensions.ffn.moe.n_shared_experts") == 1


def test_tensor_names_give_the_facts_the_config_leaves_out() -> None:
    names = ["m.layers.0.self_attn.q_norm.weight", "m.layers.0.self_attn.gate_proj.weight",
             "m.layers.0.pre_feedforward_layernorm.weight", "m.layers.0.post_feedforward_layernorm.weight"]
    spec, _ = keys.account(dense_cfg(), names)
    assert fit.get_path(spec, "dimensions.norm.qk_norm") is True
    assert fit.get_path(spec, "dimensions.norm.placement") == "pre_and_post"
    assert fit.get_path(spec, "dimensions.attention.attention_output_gate") is True


def test_a_gate_form_no_key_names_stays_unknown() -> None:
    spec, _ = keys.account(dense_cfg(), ["m.layers.0.self_attn.gate_proj.weight"])
    assert fit.get_path(spec, "dimensions.attention.output_gate_type") is fit.MISSING


def test_no_tensor_names_is_said() -> None:
    assert keys.names_of(Path("/nonexistent"), {}) == ([], "none")


def test_a_field_the_engine_does_not_parse_is_marked() -> None:
    row = judge(dense_cfg(final_logit_softcapping=20.0))["text.final_logit_softcapping"]
    assert row["state"] == "carried"
    assert row["engine_reads"] == ('"final_logit_softcap"' in keys.PARSER_PATH.read_text(encoding="utf-8"))


def test_every_rule_is_well_formed() -> None:
    rules = keys.load_rules()
    for rule in rules["fills"]:
        assert {"key", "to", "as"} <= set(rule) and rule["as"] in keys.CASTS
    for rule in rules["keys"]:
        assert rule["state"] in STATES and rule["why"], rule
    assert all({"pattern", "to", "value"} <= set(r) for r in rules["tensor_facts"])


def real(folder: Path) -> Dict[str, Any]:
    if not (folder / "config.json").is_file():
        pytest.skip(f"{folder} not on this machine")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    names, _ = keys.names_of(folder, keys.read_index(folder))
    spec, rows = keys.account(cfg, names)
    return {"spec": spec, "rows": {r["key"]: r for r in rows}}


GAPS = ("attention.attention_output_gate", "attention.output_gate_type", "attention.sparse_indexer.kind",
        "attention.sparse_indexer.num_kv_heads", "ffn.moe.n_shared_experts", "ffn.moe.shared_intermediate_size",
        "ffn.moe.shared_expert_gate", "ffn.moe.separate_gate_up_weights", "ffn.moe.weight_block_size", "norm.qk_norm",
        "norm.qk_norm_type", "engram_host_prefetch.ngram_vocab_size_base", "engram_host_prefetch.ple_conv_kernel_size")


def test_the_writer_gaps_of_the_recurrent_moe_model_now_equal_its_shipped_spec() -> None:
    got = real(RECURRENT_MOE)
    shipped = json.loads((TOOLS_DIR.parent / "models" / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    for gap in GAPS:
        path = f"dimensions.{gap}"
        assert fit.get_path(got["spec"], path) == fit.get_path(shipped, path), path


@pytest.mark.parametrize("folder", [RECURRENT_MOE, LATENT_MOE])
def test_the_two_served_models_have_no_refused_key(folder: Path) -> None:
    refused = [k for k, r in real(folder)["rows"].items() if r["state"] == "refused"]
    assert refused == []


def test_the_dense_window_model_has_no_refused_key() -> None:
    rows = real(DENSE_WINDOW)["rows"]
    assert {k for k, r in rows.items() if r["state"] == "refused"} == set()
    # fields of the spec since the row decoder; the engine's parser reads each
    for key in ("text.qk_scale_factor", "text.output_multiplier", "text.post_norm_eps"):
        assert rows[key]["state"] == "carried" and rows[key]["engine_reads"], rows[key]
    assert rows["text.layer_rope_theta"]["state"] == "carried"
