"""Tests of banz_forge_fit.py: shard headers, card bytes, the core KV formula, job verdicts, spec differences."""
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

import banz_forge_fit as fit  # noqa: E402

CLASSES = json.loads((TOOLS_DIR / "forge_fit_jobs.json").read_text(encoding="utf-8"))["weight_classes"]


def write_shard(path: Path, tensors: Dict[str, Any]) -> None:
    header: Dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def test_tensor_table_reads_only_headers(tmp_path: Path) -> None:
    write_shard(tmp_path / "a.safetensors", {"x.weight": ("BF16", [4, 8], 64)})
    write_shard(tmp_path / "b.safetensors", {"y.weight": ("F8_E4M3", [16], 16)})
    index = {"weight_map": {"x.weight": "a.safetensors", "y.weight": "b.safetensors"}}
    rows = fit.tensor_table(tmp_path, index)
    assert sorted(rows) == [("x.weight", "BF16", [4, 8], 64), ("y.weight", "F8_E4M3", [16], 16)]


def test_tensor_table_none_when_a_shard_is_missing(tmp_path: Path) -> None:
    assert fit.tensor_table(tmp_path, {"weight_map": {"x": "gone.safetensors"}}) is None


def test_wide_experts_become_q4_and_their_scales_drop() -> None:
    rows = [("layers.0.mlp.experts.3.up_proj.weight", "F8_E4M3", [64, 64], 4096),
            ("layers.0.mlp.experts.3.up_proj.weight_scale_inv", "F32", [1, 1], 4),
            ("layers.0.self_attn.q_proj.weight", "BF16", [1024, 1024], 2 * 1024 * 1024)]
    out = fit.weight_classes_sum(rows, CLASSES, q4=True)
    assert out["experts"]["card"] == pytest.approx(4096 * 4.25 / 8)
    assert out["experts"]["stored"] == 4100
    assert out["dense layers"]["card"] == 2 * 1024 * 1024


def test_packed_experts_keep_stored_bytes() -> None:
    rows = [("layers.0.ffn.experts.1.w1.weight", "I8", [64, 32], 2048),
            ("layers.0.ffn.experts.1.w1.scale", "F8_E8M0", [64, 2], 128)]
    assert fit.weight_classes_sum(rows, CLASSES, q4=True)["experts"]["card"] == 2176


def test_stored_experts_switch_keeps_wide_bytes() -> None:
    rows = [("m.experts.0.w2.weight", "F8_E4M3", [64, 64], 4096)]
    assert fit.weight_classes_sum(rows, CLASSES, q4=False)["experts"]["card"] == 4096


def test_host_tables_cost_no_card_memory() -> None:
    spec = {"dimensions": {"attention": {"num_key_value_heads": 1, "head_dim": 128}}, "layer_schedule": {"attention_layers": [0]},
            "kv_cache": {"dtype": "bf16"}}
    weights = {"host table": {"place": "host", "stored": 8 * fit.GIB, "card": 8 * fit.GIB, "tensors": 1}}
    assert all(row["weights_gib"] == 0 for row in fit.memory_plan(spec, weights))


def kv_spec(dtype: str, scale: str = "fp32") -> Dict[str, Any]:
    return {"kv_cache": {"dtype": dtype, "scale_dtype": scale},
            "dimensions": {"attention": {"num_key_value_heads": 2, "head_dim": 256}},
            "layer_schedule": {"attention_layers": list(range(10))}}


def test_kv_token_bytes_follows_the_core_formula() -> None:
    # kv_token_bytes.hpp: 2 x layers x (values x bits / 8 + values / group x scale width)
    assert fit.kv_token_bytes(kv_spec("int4_symmetric_group256"))[0] == 2 * 10 * (512 * 4 // 8 + 512 // 256 * 4)
    assert fit.kv_token_bytes(kv_spec("bf16"))[0] == 2 * 10 * 1024
    assert fit.kv_token_bytes(kv_spec("weird"))[0] == 0


def test_kv_scale_dtype_defaults_to_bf16_like_the_core_parser() -> None:
    # engine/src/layer_graph.cpp:1311 and models/schema.json:410: an absent kv_cache.scale_dtype reads "bf16"
    spec = kv_spec("int4_symmetric_group32")
    del spec["kv_cache"]["scale_dtype"]
    per_token, note = fit.kv_token_bytes(spec)
    assert per_token == 2 * 10 * (512 * 4 // 8 + 512 // 32 * 2)
    assert "bf16" in note


def test_kv_share_copies_a_single_head_on_every_card() -> None:
    assert fit.kv_card_share(1000, 1, 4) == 1000
    assert fit.kv_card_share(1000, 8, 4) == 250
    assert fit.kv_card_share(1000, 2, 4) == 500


def test_floor_only_where_the_owner_set_one() -> None:
    plan = fit.memory_plan(kv_spec("int4_symmetric_group256"), {})
    assert [r["floor_tokens"] for r in plan] == [0, 0, 1638400, 0]
    assert all(r["fits"] for r in plan)


def test_kv_pools_view_from_a_layouts_block() -> None:
    spec = kv_spec("int4_symmetric_group32")
    spec["family_block"] = {"kv_pools": {"main": {"bytes_per_entry": 100, "entries_per_token": 2.0},
                                         "ring": {"layers": 2, "slots_per_sequence": 4, "bytes_per_slot": 8}}}
    per_token, fixed, _ = fit.kv_pool_bytes(spec)
    assert (per_token, fixed) == (200.0, 64.0)
    assert fit.memory_plan(spec, {})[2]["pool_view"]["floor_gib"] == pytest.approx(1638400 * 200 / fit.GIB)


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "part.hpp").write_text("// head\nstruct Part {\n};\n", encoding="utf-8")
    monkeypatch.setattr(fit, "REPO_ROOT", tmp_path)
    return tmp_path


SPEC = {"kind": "A", "n": 7, "gone": None}


def job(**over: Any) -> Dict[str, Any]:
    base = {"job": "j", "phase": "step", "parts": [{"file": "core/part.hpp", "anchor": "struct Part"}], "numbers": []}
    base.update(over)
    return base


def test_job_exists_with_file_and_line(tree: Path) -> None:
    row = fit.judge_job(job(), SPEC)
    assert row["status"] == "exists" and row["parts"] == ["core/part.hpp:2 [core]"]


def test_job_needs_numbers_and_flags_the_ones_config_lacks(tree: Path) -> None:
    row = fit.judge_job(job(numbers=["n", "gone", "absent"]), SPEC)
    assert row["status"] == "needs numbers"
    assert row["numbers"]["n"] == 7 and row["unknown_numbers"] == ["gone", "absent"]


def test_job_missing_when_the_variant_is_not_covered(tree: Path) -> None:
    row = fit.judge_job(job(variant={"path": "kind", "covered": ["B"]}, missing={"lines": 90, "what": "w", "twin": "t"}), SPEC)
    assert (row["status"], row["size_lines"], row["variant"]) == ("missing", 90, "A")


def test_job_missing_when_the_anchor_is_gone(tree: Path) -> None:
    row = fit.judge_job(job(parts=[{"file": "core/part.hpp", "anchor": "struct Gone"}]), SPEC)
    assert row["status"] == "missing" and "anchor" in row["gone"][0]


def test_job_parts_for_one_variant_only(tree: Path) -> None:
    parts = [{"file": "core/part.hpp", "anchor": "", "for": ["A"]}, {"file": "core/none.hpp", "anchor": "", "for": ["B"]}]
    row = fit.judge_job(job(parts=parts, variant={"path": "kind", "covered": ["A", "B"]}), SPEC)
    assert row["status"] == "exists" and row["gone"] == []


def test_job_applies_by_match_and_truthy() -> None:
    spec = {"p": {"mix": ["Recurrent(X)", "Attention(Y)"], "on": 0}}
    assert fit.job_applies({"when": {"path": "p.mix", "match": "Attention"}}, spec)
    assert not fit.job_applies({"when": {"path": "p.on", "truthy": True}}, spec)
    assert not fit.job_applies({"when": {"path": "p.none", "truthy": True}}, spec)


RULES = [{"path": "a.id", "why": "naming"}, {"prefix": "levers", "why": "tuned"}]


def test_diff_explains_by_path_prefix_and_moved_value() -> None:
    derived = {"a": {"id": "x"}, "levers": {"k": 1}, "block": {"rows": [1, 2]}, "same": 3}
    shipped = {"a": {"id": "y"}, "levers": {"k": 2}, "sched": {"rows": [1, 2]}, "same": 3.0}
    rows = {r["path"]: r["why"] for r in fit.spec_diff(derived, shipped, RULES)}
    assert rows["a.id"] == "naming" and rows["levers.k"] == "tuned"
    assert rows["sched.rows"].startswith("same value, derived at block.rows")
    assert "same" not in rows


def test_diff_leaves_a_chance_boolean_unexplained() -> None:
    rows = fit.spec_diff({"x": {"flag": True}}, {"y": {"flag": True}}, [])
    assert [r["why"] for r in rows if r["path"] == "y.flag"] == [None]


def test_generation_config_gives_the_stop_and_start_ids(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 5, "eos_token_id": [7, 5], "pad_token_id": 5}), encoding="utf-8")
    spec: Dict[str, Any] = {"architecture": {"eos_token_ids": [5], "bos_token_id": None}}
    filled = fit.apply_generation_config(spec, tmp_path)
    assert spec["architecture"] == {"eos_token_ids": [7, 5], "bos_token_id": 5, "pad_token_id": 5}
    assert sorted(filled) == ["architecture.bos_token_id", "architecture.eos_token_ids", "architecture.pad_token_id"]


def test_no_generation_config_changes_nothing(tmp_path: Path) -> None:
    spec: Dict[str, Any] = {"architecture": {"eos_token_ids": [1]}}
    assert fit.apply_generation_config(spec, tmp_path) == [] and spec == {"architecture": {"eos_token_ids": [1]}}


def window_spec() -> Dict[str, Any]:
    """10 layers, 8 of them window layers of 1,024 tokens, BF16 KV: 2 x 2 heads x 256 x 2 B = 2,048 B a layer and token."""
    spec = kv_spec("bf16")
    spec["layer_schedule"]["sliding_attention_layers"] = [0, 1, 2, 4, 5, 6, 8, 9]
    spec["dimensions"]["attention"]["sliding_window_size"] = 1024
    return spec


def test_window_layers_keep_only_their_window() -> None:
    assert fit.kv_chat_bytes(window_spec(), 512) == 2 * 2048 * 512 + 8 * 2048 * 1024  # the ring is held whole
    assert fit.kv_chat_bytes(window_spec(), 4096, rows_a_step=6) == 2 * 2048 * 4096 + 8 * 2048 * 1152  # 1,029 rows, 9 pages
    assert fit.kv_chat_bytes(window_spec(), 4096) == 2 * 2048 * 4096 + 8 * 2048 * 1024


def test_chat_bytes_without_a_window_is_the_core_formula() -> None:
    spec = kv_spec("int4_symmetric_group256")
    assert fit.kv_chat_bytes(spec, 3000) == fit.kv_token_bytes(spec)[0] * 3000


def test_chat_table_gives_the_longest_chat_for_1_to_16_chats() -> None:
    spec, room = window_spec(), float(1 << 30)
    rows = fit.chat_context_table(spec, room, cards=1)
    assert [r["chats"] for r in rows] == [1, 2, 4, 8, 12, 16]
    for r in rows:
        n, t = r["chats"], r["max_context"]
        assert n * fit.kv_chat_bytes(spec, t) <= room < n * fit.kv_chat_bytes(spec, t + 1)
        assert r["tokens_card"] == n * t and r["max_context_no_window"] <= t
    assert rows[0]["max_context_no_window"] == int(room // (10 * 2048))


def test_chat_table_splits_heads_over_cards() -> None:
    one = fit.chat_context_table(window_spec(), float(1 << 30), cards=1)[0]["max_context"]
    two = fit.chat_context_table(window_spec(), float(1 << 30), cards=2)[0]["max_context"]
    assert two > one  # 2 KV heads on 2 cards: half the bytes a token on each card


def test_dense_fp8_pack_rule_and_all_dense_view() -> None:
    rows = [("model.layers.0.self_attn.q_proj.weight", "BF16", [1024, 1024], 2 << 20),
            ("model.layers.0.mlp.up_proj.weight", "BF16", [2048, 1000], 4096000),
            ("model.embed_tokens.weight", "BF16", [8192, 1024], 16 << 20)]
    scales = lambda n, k: -(-n // 128) * -(-k // 128) * 4  # noqa: E731, one fp32 scale a 128 x 128 block
    pack = fit.weight_classes_sum(rows, CLASSES, q4=True, dense_fp8="pack")
    every = fit.weight_classes_sum(rows, CLASSES, q4=True, dense_fp8="all")
    assert pack["dense layers"]["card"] == (1 << 20) + scales(1024, 1024) + 4096000  # the pack rule keeps mlp in BF16
    assert every["dense layers"]["card"] == (1 << 20) + scales(1024, 1024) + 2048 * 1000 + scales(2048, 1000)
    assert pack["embedding and head"]["card"] == every["embedding and head"]["card"] == 16 << 20


def dense_cfg(**over: Any) -> Dict[str, Any]:
    cfg = {"architectures": ["TinyForCausalLM"], "model_type": "tiny", "hidden_size": 256, "num_hidden_layers": 4,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
           "intermediate_size": 512, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "eos_token_id": 2}
    cfg.update(over)
    return cfg


def test_tensor_rows_from_the_spec_when_no_shard_is_on_disk() -> None:
    spec, _ = fit.load_forge().build_model_spec("tiny", dense_cfg(attention_output_gate=True), {})
    rows = fit.tensor_rows_from_spec(spec)
    params = sum(r[3] for r in rows) // 2
    layer = 256 * 4 * 64 * 2 + 2 * 256 * 2 * 64 + 4 * 64 * 256 + 3 * 256 * 512 + 2 * 256  # q with gate, k, v, o, ffn, norms
    assert params == 4 * layer + 2 * 1024 * 256 + 256
    assert all(r[1] == "BF16" for r in rows)


def test_tensor_rows_refuse_experts() -> None:
    assert fit.tensor_rows_from_spec({"dimensions": {"ffn": {"moe": {"enabled": True}}}}) is None


def test_new_jobs_apply_to_a_dense_window_gated_capped_model() -> None:
    cfg = dense_cfg(layer_types=["sliding_attention"] * 3 + ["full_attention"], sliding_window=128,
                    no_rope_layers=[1, 1, 1, 0], attention_output_gate=True, final_logit_softcapping=20.0)
    spec, _ = fit.load_forge().build_model_spec("tiny", cfg, {})
    jobs = fit.read_json(fit.JOBS_PATH)["jobs"]
    names = {j["job"] for j in jobs if fit.job_applies(j, spec)}
    for name in ("dense FFN (gate, up, activation, down)", "window attention (ring of keys)",
                 "position a layer (rope theta a layer, none on some)", "final logits softcap", "attention output gate"):
        assert name in names, name
    plain, _ = fit.load_forge().build_model_spec("tiny", dense_cfg(), {})
    assert not {j["job"] for j in jobs if fit.job_applies(j, plain)} & {
        "window attention (ring of keys)", "position a layer (rope theta a layer, none on some)", "final logits softcap"}


def test_main_without_an_index_uses_the_spec_shapes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "config.json").write_text(json.dumps(dense_cfg()), encoding="utf-8")
    rc = fit.main([str(tmp_path)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "E from the spec shapes" in text and "index total" not in text


def test_tool_names_no_model() -> None:
    text = (TOOLS_DIR / "banz_forge_fit.py").read_text(encoding="utf-8").lower()
    for word in ("deepseek", "qwen", "glm", "dsv4", "minimax", "mimo", "ernie"):
        assert word not in text, word


def test_main_on_a_small_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = {"architectures": ["TinyForCausalLM"], "model_type": "tiny", "hidden_size": 256, "num_hidden_layers": 2,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
           "intermediate_size": 512, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "eos_token_id": 2}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    write_shard(tmp_path / "m.safetensors", {"model.layers.0.self_attn.q_proj.weight": ("BF16", [256, 256], 131072)})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.self_attn.q_proj.weight": "m.safetensors"}}), encoding="utf-8")
    out = tmp_path / "spec" / "tiny.json"
    out.parent.mkdir()
    rc = fit.main([str(tmp_path), "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "== jobs of a step" in text and "card memory plan" in text and "8 card(s)" in text
    assert json.loads(out.read_text(encoding="utf-8"))["architecture"]["hidden_size"] == 256
