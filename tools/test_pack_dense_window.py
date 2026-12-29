"""Packer on a made up dense windowed GQA model: BF16 safetensors (two shards plus a vision part) -> FP8_143 pack
for 1 and 4 cards with --quant-dense-fp8 --quant-lm-head --quant-dense-decoder --exclude-vision.
Checks: every projection (attention, output gate, FFN) and the output head is FP8 with 128 x 128 block scales,
norms and embedding stay BF16, the vision part is left out and listed, full CRC32 on every rank, 2 key/value heads
on 4 cards = each head on two cards, the head's 4 card rows (not whole blocks) get a rank-local scale grid, the
4 card pack joins back to the 1 card pack byte for byte elsewhere, per tensor error table, BF16 against FP8
logits with stage dumps. Use: python3 -I -m pytest -q tools/test_pack_dense_window.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack  # noqa: E402
import banz_ref_dense_window as ref  # noqa: E402

PFX = "model.language_model."
FP8_PROJ = sorted(("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
VISION = "model.vision_tower.blocks.0.attn.qkv.weight"


def _pack(model: Path, out: Path, tp: int, decoder: bool = True) -> Path:
    rc = banz_pack.execute_pack(model, out, tp, "", 2, [], exclude_vision=True, quant_dense_fp8=True,
                                quant_lm_head=True, quant_dense_decoder=decoder)
    assert rc == 0
    return out


@pytest.fixture(scope="module")
def packs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("dense_window")
    model = ref.make_synthetic_model(root / "bf16", ref.load_preset())
    vis = ref.f32_to_bf16_bits(np.full((384, 128), 0.01, np.float32)).tobytes()
    banz_pack.write_synthetic_safetensors(model / "model-vision.safetensors", {VISION: ("BF16", [384, 128], vis)})
    return {"bf16": model, "tp1": _pack(model, root / "tp1", 1), "tp4": _pack(model, root / "tp4", 4), "root": root}


def _toc(pack: Path, rank: int) -> dict[str, dict]:
    return {t["name"]: t for t in ref.read_bnzw(pack / f"rank{rank}.bnzw")}


def test_projections_gate_ffn_and_head_are_fp8_norms_and_embedding_stay_bf16(packs: dict[str, Path]) -> None:
    toc = _toc(packs["tp1"], 0)
    assert VISION not in toc
    for name, t in toc.items():
        if banz_pack.is_fp8_scale_tensor(name):
            assert t["dtype"] == "F32"
        elif name.split(".")[-2] in FP8_PROJ or name == "lm_head.weight":
            assert t["dtype"] == "F8_E4M3", f"{name} is {t['dtype']}"
            sc = toc[banz_pack.synthetic_scale_name_for(name)]
            assert sc["shape"] == [-(-t["shape"][0] // 128), -(-t["shape"][1] // 128)]
        else:
            assert t["dtype"] == "BF16" and ("norm" in name or "embed_tokens" in name), name


def test_without_the_new_switch_ffn_gate_and_four_card_head_stay_bf16(packs: dict[str, Path]) -> None:
    off = _toc(_pack(packs["bf16"], packs["root"] / "tp4_off", 4, decoder=False), 0)
    assert off[PFX + "layers.0.mlp.gate_proj.weight"]["dtype"] == "BF16"
    assert off[PFX + "layers.0.self_attn.gate_proj.weight"]["dtype"] == "BF16"
    assert off["lm_head.weight"]["dtype"] == "BF16"
    assert off[PFX + "layers.0.self_attn.q_proj.weight"]["dtype"] == "F8_E4M3"


def test_head_on_four_cards_gets_a_rank_local_scale_grid(packs: dict[str, Path]) -> None:
    for r in range(4):
        toc = _toc(packs["tp4"], r)
        assert toc["lm_head.weight"]["dtype"] == "F8_E4M3" and toc["lm_head.weight"]["shape"] == [130, 256]
        assert toc["lm_head.weight_scale_inv"]["shape"] == [2, 2]  # ceil(130 / 128) rows of blocks a card
    err = ref.tensor_error(ref.SafetensorsSource(packs["bf16"]), ref.PackSource(packs["tp4"]), "lm_head.weight")
    assert err["cos"] > 0.999 and err["shape"] == [520, 256]


def test_table_fp8_convert_is_bit_equal_to_the_arithmetic_one() -> None:
    rng = np.random.default_rng(13)
    hi = np.repeat(np.arange(1 << 16, dtype=np.uint32), 4) << np.uint32(16)
    low = rng.integers(0, 1 << 16, size=hi.size, dtype=np.uint32)
    low[::4] = 0
    low[1::4] = 1
    low[2::4] = 0xFFFF
    x = (hi | low).view(np.float32)
    assert np.array_equal(banz_pack.f32_to_g2_fp8_143_rhne(x), banz_pack._f32_to_g2_fp8_143_rhne_arith(x))
    y = rng.standard_normal((300, 70)).astype(np.float32) * 50
    assert np.array_equal(banz_pack.f32_to_g2_fp8_143_rhne(y), banz_pack._f32_to_g2_fp8_143_rhne_arith(y))
    assert banz_pack.f32_to_g2_fp8_143_rhne(1.0).shape == banz_pack._f32_to_g2_fp8_143_rhne_arith(1.0).shape


def test_quantizer_by_row_chunks_gives_the_same_codes_and_scales() -> None:
    rng = np.random.default_rng(11)
    w = ref.f32_to_bf16_bits(rng.standard_normal((1000, 300)).astype(np.float32) * 0.02)
    whole = banz_pack.quantize_bf16_to_g2_fp8_143_block128(w, 128, 0)
    chunked = banz_pack.quantize_bf16_to_g2_fp8_143_block128(w, 128, 256)
    assert np.array_equal(whole[0], chunked[0]) and np.array_equal(whole[1], chunked[1])
    assert abs(whole[2] - chunked[2]) < 1e-12
    with pytest.raises(ValueError):
        banz_pack.quantize_bf16_to_g2_fp8_143_block128(w, 128, 200)


def test_every_rank_has_full_crc32_and_passes_verify(packs: dict[str, Path]) -> None:
    for key, world in (("tp1", 1), ("tp4", 4)):
        for r in range(world):
            rep = banz_pack.verify_bnzw_file(packs[key] / f"rank{r}.bnzw")
            assert rep["crc32_mode"] == "full" and rep["world_size"] == world


def test_four_cards_hold_eight_query_heads_and_the_one_kv_head_they_read(packs: dict[str, Path]) -> None:
    name = PFX + "layers.0.self_attn.k_proj.weight"
    k_all = _toc(packs["tp1"], 0)[name]["array"]
    for r in range(4):
        toc = _toc(packs["tp4"], r)
        assert toc[name]["shard_mode"] == "kv_rep_shard" and toc[name]["shard_index"] == r // 2
        assert np.array_equal(toc[name]["array"], k_all[(r // 2) * 128:(r // 2 + 1) * 128])
        for proj in ("q_proj", "gate_proj"):
            assert toc[PFX + f"layers.0.self_attn.{proj}.weight"]["shape"][0] == 8 * 128 // 4


def test_four_card_pack_joins_back_to_the_one_card_pack(packs: dict[str, Path]) -> None:
    one, four = ref.PackSource(packs["tp1"]), ref.PackSource(packs["tp4"])
    assert sorted(one.names()) == sorted(four.names())
    for name in one.names():
        if name != "lm_head.weight":  # the head's block grid is rank-local on 4 cards (own test)
            assert np.array_equal(one.get(name), four.get(name)), name


def test_error_table_per_tensor_lists_unused_names(packs: dict[str, Path]) -> None:
    errs = ref.weight_errors(ref.SafetensorsSource(packs["bf16"]), ref.PackSource(packs["tp4"]))
    assert errs["unused_names"] == [VISION]
    by = {t["name"]: t for t in errs["tensors"]}
    assert by[PFX + "layers.0.mlp.down_proj.weight"]["pack_dtype"] == "F8_E4M3"
    assert 0.0 < by[PFX + "layers.0.mlp.down_proj.weight"]["mean_abs_err_over_mean_abs"] < 0.05
    assert by[PFX + "norm.weight"]["rel_err"] == 0.0 and by[PFX + "norm.weight"]["shape"] == [256]


def test_row_quantizer_scale_is_the_group_amax_over_240() -> None:
    w = ref.f32_to_bf16_bits(np.random.default_rng(12).standard_normal((300, 200)).astype(np.float32))
    wf = ref.bf16_bits_to_f32(w)
    for group in (1, 128):
        codes, sc, cos = banz_pack.quantize_bf16_to_g2_fp8_143_rows(w, group, 256)
        whole = banz_pack.quantize_bf16_to_g2_fp8_143_rows(w, group, 4096)
        assert np.array_equal(codes, whole[0]) and np.array_equal(sc, whole[1])
        amax = [np.abs(wf[r:r + group]).max() for r in range(0, 300, group)]
        assert sc.shape == (len(amax), 1) and np.allclose(sc[:, 0], np.float32(amax) / np.float32(240.0), rtol=0, atol=0)
        assert cos > 0.999


@pytest.mark.parametrize("form", ["per_channel", "per_nblk128"])
def test_row_scale_forms_on_one_and_four_cards(packs: dict[str, Path], form: str) -> None:
    group = banz_pack.DENSE_SCALE_ROW_GROUP[form]
    out = {}
    for tp in (1, 4):
        out[tp] = packs["root"] / f"{form}_tp{tp}"
        assert banz_pack.execute_pack(packs["bf16"], out[tp], tp, "", 2, [], exclude_vision=True, quant_dense_fp8=True,
                                      quant_lm_head=True, quant_dense_decoder=True, dense_fp8_scale=form) == 0
        for r in range(tp):
            assert banz_pack.verify_bnzw_file(out[tp] / f"rank{r}.bnzw")["crc32_mode"] == "full"
    toc = _toc(out[4], 1)
    sc = lambda n: toc[banz_pack.synthetic_scale_name_for(PFX + f"layers.0.{n}.weight")]  # noqa: E731
    assert sc("self_attn.q_proj")["shape"] == [256 // group, 1]
    assert sc("self_attn.k_proj")["shape"] == [128 // group, 1]
    assert sc("self_attn.o_proj")["shape"] == [256 // group, 1] and sc("self_attn.o_proj")["global_shape"] == [256 // group, 4]
    assert sc("mlp.down_proj")["shape"] == [256 // group, 1]
    assert toc["lm_head.weight_scale_inv"]["shape"] == [-(-130 // group), 1]
    head = toc["lm_head.weight"]
    if form == "per_nblk128":  # rows padded with zero codes to whole blocks, real rows kept in the TOC
        assert head["shape"] == [256, 256] and head["real_rows"] == 130 and head["global_shape"] == [1024, 256]
        assert not head["array"][130:].any()
        assert _toc(out[1], 0)["lm_head.weight"]["shape"] == [640, 256]
    else:
        assert head["shape"] == [130, 256] and "real_rows" not in head
    one, four, bf = ref.PackSource(out[1]), ref.PackSource(out[4]), ref.SafetensorsSource(packs["bf16"])
    for name in four.names():
        if "q_proj" in name or "k_proj" in name or "up_proj" in name:  # output split: same rows, same scales
            assert np.array_equal(one.get(name), four.get(name)), name
    errs = ref.weight_errors(bf, four)
    worst = min(t["cos"] for t in errs["tensors"])
    assert worst > 0.999 and errs["unused_names"] == [VISION]


def test_truth_run_saves_every_stage_logits_drafter_hidden_and_pack_gap(packs: dict[str, Path]) -> None:
    prompts = [{"name": "a", "tokens": [1, 5, 9, 200 % 520, 33]}, {"name": "b", "tokens": list(range(30))}]
    out = packs["root"] / "truth"
    summ = ref.truth(packs["bf16"], prompts, out, packs["tp4"])
    one = ref.forward(ref.load_config(packs["bf16"]), ref.SafetensorsSource(packs["bf16"]), np.arange(30))
    assert np.allclose(np.load(out / "bf16" / "b" / "logits.npy"), one["logits"], atol=1e-6)  # batch = alone
    assert np.array_equal(np.load(out / "bf16" / "b" / "L05.ffn_act.npy"), one["L05.ffn_act"])
    assert np.load(out / "bf16" / "a" / "drafter_hidden_L01_13_25_37_49.npy").shape == (5, 256)  # 8 layers: L01 only
    assert summ["pack"]["b"]["logits_cos"] > 0.9 and len(summ["pack"]["b"]["resid_out_cos"]) == 8
    assert summ["bf16"]["a"]["argmax"] == np.load(out / "bf16" / "a" / "logits.npy").argmax(-1).tolist()


def test_bf16_against_fp8_logits_with_stage_dumps_and_layer_report(packs: dict[str, Path]) -> None:
    out = packs["root"] / "compare"
    rep = ref.compare(packs["bf16"], packs["tp4"], out, prompt_len=40, seed=1224)
    # random weights: every sandwich post norm brings a branch back to unit size, so the about 2.7 percent
    # FP8 error of each matmul adds up over 8 layers (0.998 after L00, 0.947 after L07, M 12-25); the real
    # model's own numbers are in MUSEPACK_RESULT.md, this guards the path, not the model
    assert rep["logits"]["cos"] > 0.9 and rep["top1_agree"] >= 0.5, rep["logits"]
    cos_by_layer = [v["cos"] for v in rep["resid_out_per_layer"].values()]
    assert cos_by_layer[0] > 0.995 and cos_by_layer == sorted(cos_by_layer, reverse=True)
    for layer, row in rep["weights_per_layer"].items():
        if layer != "top":
            assert sorted(row["changed"]) == FP8_PROJ and row["worst_cos"] > 0.999, layer
    assert rep["weights_per_layer"]["top"]["changed"] == ["lm_head"]
    with np.load(out / "stages_pack.npz") as z:
        assert "L07.resid_out" in z.files and "logits" in z.files
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["tokens"] == 40


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", __file__]))


def test_a_named_matrix_joins_the_fp8_form_and_a_table_stays(tmp_path: Path) -> None:
    rng, model = np.random.default_rng(5), tmp_path / "bf16"
    model.mkdir()
    shapes = {"fc.weight": [256, 768], "layers.0.mix.kernel_projection.weight": [128, 256], "pick.table": [384, 256],
              "layers.0.mlp.down_proj.weight": [256, 512]}
    raw = {n: ("BF16", s, ref.f32_to_bf16_bits(rng.normal(0, 0.1, s).astype(np.float32)).tobytes()) for n, s in shapes.items()}
    banz_pack.write_synthetic_safetensors(model / "model.safetensors", raw)
    (model / "config.json").write_text("{}", encoding="utf-8")
    args = dict(quant_dense_fp8=True, quant_dense_decoder=True, dense_fp8_scale="per_nblk128")
    for name, extra, fp8 in (("off", {}, {"layers.0.mlp.down_proj.weight"}),
                             ("on", {"quant_dense_patterns": ["fc.weight", "kernel_projection"]}, set(shapes) - {"pick.table"})):
        assert banz_pack.execute_pack(model, tmp_path / name, 1, "", 2, [], **args, **extra) == 0
        toc = _toc(tmp_path / name, 0)
        assert {n for n in shapes if toc[n]["dtype"] == "F8_E4M3"} == fp8
    errors = ref.weight_errors(ref.SafetensorsSource(model), ref.PackSource(tmp_path / "on"))["tensors"]
    assert max(e["rel_err"] for e in errors) < 0.03
    assert "quant_dense_patterns" not in (tmp_path / "off" / "manifest.json").read_text(encoding="utf-8")
