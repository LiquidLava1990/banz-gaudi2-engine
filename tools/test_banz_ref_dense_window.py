"""CPU reference of the dense windowed GQA form: checked against a slow loop version written apart (per query,
per head, explicit key list, RoPE as a complex rotation, FP64), plus window, no position encoding, gate, softcap,
config reading and layer by layer sources.
Use: python3 -I -m pytest -q tools/test_banz_ref_dense_window.py   (or python3 -I tools/test_banz_ref_dense_window.py)"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_ref_dense_window as ref  # noqa: E402

PFX = "model.language_model."


class DictSource:
    def __init__(self, w: dict[str, np.ndarray]) -> None:
        self.w = w

    def names(self) -> list[str]:
        return list(self.w)

    def shape(self, name: str) -> tuple[int, ...]:
        return self.w[name].shape

    def rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        return self.w[name][r0:r1]

    def get(self, name: str) -> np.ndarray:
        return self.w[name]


def _cfg(**over: object) -> ref.DenseWindowConfig:
    return dataclasses.replace(ref.DenseWindowConfig.from_config(ref.load_preset()["config"]), **over)


def _weights(cfg: ref.DenseWindowConfig, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    synth = ref.load_preset()["synth"]
    return {n: ref.synth_values(rng, n, list(s), synth).astype(np.float32) for n, s in ref.weight_shapes(cfg, PFX).items()}


def _rms(v: np.ndarray, eps: float) -> np.ndarray:
    return v / np.sqrt(np.mean(v * v) + eps)


def _rotate(vec: np.ndarray, pos: int, theta: float) -> np.ndarray:
    """RoPE as a complex rotation of the pairs (d, d + half)."""
    half = vec.shape[0] // 2
    z = (vec[:half] + 1j * vec[half:]) * np.exp(1j * pos * theta ** (-np.arange(half) * 2.0 / vec.shape[0]))
    return np.concatenate([z.real, z.imag])


def _loop_model(cfg: ref.DenseWindowConfig, w: dict[str, np.ndarray], tokens: np.ndarray) -> np.ndarray:
    """Whole model, one query and one head at a time, in FP64."""
    f = {k: v.astype(np.float64) for k, v in w.items()}
    hd, rep = cfg.head_dim, cfg.q_heads // cfg.kv_heads
    xs = [_rms(f[PFX + "embed_tokens.weight"][t], cfg.eps) for t in tokens]
    for layer in range(cfg.layers):
        p, theta = f"{PFX}layers.{layer}.", cfg.layer_theta[layer]
        hs = [_rms(x, cfg.eps) * (1 + f[p + "input_layernorm.weight"]) for x in xs]
        qs, ks, vs, gs = ([f[p + f"self_attn.{n}_proj.weight"] @ h for h in hs] for n in ("q", "k", "v", "gate"))
        out = []
        for i in range(len(tokens)):
            keys = [j for j in range(i + 1) if theta == 0.0 or i - j < cfg.window]
            heads = []
            for h in range(cfg.q_heads):
                q = _rms(qs[i][h * hd:(h + 1) * hd], cfg.eps) * cfg.qk_prescale
                q = _rotate(q, i, theta) if theta else q
                g = h // rep
                kk = [_rms(ks[j][g * hd:(g + 1) * hd], cfg.eps) for j in keys]
                kk = [_rotate(k, j, theta) if theta else k for k, j in zip(kk, keys)]
                sc = np.array([q @ k / np.sqrt(hd) for k in kk])
                pr = np.exp(sc - sc.max())
                pr /= pr.sum()
                ctx = sum(pr[n] * vs[j][g * hd:(g + 1) * hd] for n, j in enumerate(keys))
                heads.append(ctx / (1.0 + np.exp(-gs[i][h * hd:(h + 1) * hd])))
            attn = f[p + "self_attn.o_proj.weight"] @ np.concatenate(heads)
            x = xs[i] + _rms(attn, cfg.post_eps) * (1 + f[p + "post_attention_layernorm.weight"])
            h2 = _rms(x, cfg.eps) * (1 + f[p + "pre_feedforward_layernorm.weight"])
            a = f[p + "mlp.gate_proj.weight"] @ h2
            y = f[p + "mlp.down_proj.weight"] @ (a / (1.0 + np.exp(-a)) * (f[p + "mlp.up_proj.weight"] @ h2))
            out.append(x + _rms(y, cfg.post_eps) * (1 + f[p + "post_feedforward_layernorm.weight"]))
        xs = out
    raw = np.array([f["lm_head.weight"] @ (_rms(x, cfg.eps) * f[PFX + "norm.weight"]) for x in xs]) * cfg.output_multiplier
    return cfg.softcap * np.tanh(raw / cfg.softcap)


def test_whole_model_matches_a_slow_loop_version() -> None:
    cfg = _cfg(layers=4, layer_theta=(500000.0, 500000.0, 500000.0, 0.0))
    w = _weights(cfg)
    tokens = np.random.default_rng(3).integers(0, cfg.vocab, size=24)
    got = ref.forward(cfg, DictSource(w), tokens)["logits"]
    want = _loop_model(cfg, w, tokens)
    assert np.max(np.abs(got - want)) < 2e-4, f"max diff {np.max(np.abs(got - want))}"


def test_local_layer_cannot_see_past_the_window_global_layer_can() -> None:
    tokens = np.random.default_rng(4).integers(0, 512, size=40)
    moved = tokens.copy()
    moved[0] = (tokens[0] + 1) % 512
    for theta, should_change in ((500000.0, False), (0.0, True)):
        cfg = _cfg(layers=1, layer_theta=(theta,))
        src = DictSource(_weights(cfg))
        a, b = ref.forward(cfg, src, tokens)["logits"], ref.forward(cfg, src, moved)["logits"]
        far = slice(cfg.window, None)  # positions whose window no longer holds token 0
        assert bool(np.any(a[far] != b[far])) == should_change, f"theta={theta}"
        assert bool(np.all(np.any(a[:cfg.window] != b[:cfg.window], axis=-1))), f"theta={theta}: near rows"


def test_global_layer_has_no_position_encoding() -> None:
    x = np.random.default_rng(5).standard_normal((12, 2, 128)).astype(np.float32)
    assert np.array_equal(ref.rope(x, 0.0), x)
    rot = ref.rope(x, 500000.0)
    assert np.allclose(np.linalg.norm(rot, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
    same = ref.rope(np.repeat(x[:1], 12, axis=0), 500000.0)
    assert abs(float(same[3, 0] @ same[1, 1]) - float(same[9, 0] @ same[7, 1])) < 1e-3


def test_output_gate_at_zero_halves_the_context() -> None:
    cfg = _cfg(layers=1, layer_theta=(500000.0,))
    w = _weights(cfg)
    w[PFX + "layers.0.self_attn.gate_proj.weight"][:] = 0.0
    d = ref.forward(cfg, DictSource(w), np.arange(20))
    assert np.allclose(d["L00.attn_gated"], 0.5 * d["L00.attn_ctx"], atol=1e-7)


def test_softcap_bounds_the_logits_and_is_off_at_zero() -> None:
    x = np.linspace(-500.0, 500.0, 101, dtype=np.float32)
    assert float(np.max(np.abs(ref.softcap(x, 20.0)))) <= 20.0
    assert abs(float(ref.softcap(np.float32(0.5), 20.0)) - 0.5) < 1e-3
    assert np.array_equal(ref.softcap(x, 0.0), x)


def test_config_reads_the_real_text_config_form() -> None:
    full = {"text_config": dict(ref.load_preset()["config"], qk_scale_factor=43.784, rms_norm_eps=1e-5)}
    cfg = ref.DenseWindowConfig.from_config(full)
    assert cfg.local_layers == (True, True, True, False) * 2 and cfg.layer_theta[3] == 0.0
    assert abs(cfg.qk_prescale - 43.784 / np.sqrt(128)) < 1e-9  # raw factor folded
    assert ref.DenseWindowConfig.from_config(ref.load_preset()["config"]).qk_prescale == 3.87  # folded kept
    assert cfg.sandwich and cfg.norm_offset == 1.0 and cfg.post_eps == 1e-8 and cfg.softcap == 20.0


def test_torch_matmul_backend_gives_the_same_logits() -> None:
    cfg = _cfg(layers=4, layer_theta=(500000.0, 500000.0, 500000.0, 0.0))
    src = DictSource(_weights(cfg))
    toks = np.arange(30)
    plain = ref.forward(cfg, src, toks)["logits"]
    try:
        ref.use_torch_matmul(4)
    except ImportError:
        import pytest
        pytest.skip("torch not installed for this user")
    try:
        fast = ref.forward(cfg, src, toks)["logits"]
    finally:
        ref._MATMUL.clear()
    assert np.max(np.abs(fast - plain)) < 1e-4


def test_fp8_rows_are_the_nearest_codes_under_the_row_scale() -> None:
    x = np.random.default_rng(6).standard_normal((9, 512)).astype(np.float32)
    x[0] = 0.0
    got = ref.fp8_rows(x)
    scale = np.maximum(np.abs(x).max(-1, keepdims=True) / np.float32(240.0), np.float32(1e-12))
    code = np.arange(0x78)
    values = np.where(code < 8, code * 2.0**-9, (8 + code % 8) * 2.0 ** (code // 8 - 10.0))
    values = np.concatenate([-values[::-1], values])
    best = np.abs((x / scale)[..., None] - values).min(-1)
    assert np.allclose(np.abs(x / scale - got / scale), best, atol=1e-4)


def test_fp4_groups_match_the_kernel_reference() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kernels" / "tests" / "ring_attn"))
    import ref_ring_attn
    x = np.random.default_rng(8).standard_normal((7, 2, 128)).astype(np.float32) * np.float32(3.0)
    x[0, 0, :32] = 0.0
    assert np.array_equal(ref.fp4_groups(x), ref_ring_attn.quantize_fp4(x)[2].astype(np.float32))


def test_engine_forms_move_the_logits_a_little_and_only_when_asked() -> None:
    cfg = _cfg(layers=4, layer_theta=(500000.0, 500000.0, 500000.0, 0.0))
    src, toks = DictSource(_weights(cfg)), np.arange(30)
    plain = ref.forward(cfg, src, toks)["logits"]
    for forms in ({"act8": True}, {"kv4": True}, {"bf16": True}):
        moved = ref.forward(dataclasses.replace(cfg, **forms), src, toks)["logits"]
        assert 1e-4 < ref.rel_err(plain, moved) < 0.5, forms


def test_every_stage_is_dumped_per_layer() -> None:
    cfg = _cfg()
    dumps = ref.forward(cfg, DictSource(_weights(cfg)), np.arange(24))
    for i in range(cfg.layers):
        for stage in ("attn_norm", "q", "k", "v", "attn_ctx", "attn_gated", "attn_out", "resid_mid",
                      "ffn_norm", "ffn_act", "ffn_out", "resid_out"):
            assert f"L{i:02d}.{stage}" in dumps
    assert dumps["logits"].shape == (24, cfg.vocab)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main(["-q", __file__]))


def _dump_of(cfg: ref.DenseWindowConfig, model: Path, tokens: np.ndarray, out: Path, scale: float = 1.0, query: float = 1.0) -> Path:
    """An engine's dump made of the reference itself, rounded in another order (an engine rounds, it does not jitter on top:
    half the jitter of the limits); `scale` plants a wrong first layer, `query` a wrong query scale in every layer."""
    out.mkdir()
    st = ref.forward(dataclasses.replace(cfg, jitter=0.5, qk_prescale=cfg.qk_prescale * query), ref.SafetensorsSource(model), tokens)
    streams = [st["embed"]] + [st[f"L{i:02d}.resid_out"] for i in range(cfg.layers)]
    streams[1] = streams[0] + (streams[1] - streams[0]) * scale
    for i, rows in enumerate(streams):
        ref.f32_to_bf16_bits(rows).tofile(out / f"stream.{i}.bf16")
    st["logits_raw"].astype("<f4").tofile(out / "logits.0.f32")
    return out


@pytest.fixture()
def made_up(tmp_path: Path) -> tuple:
    model = ref.make_synthetic_model(tmp_path / "model", ref.load_preset())
    cfg = ref.load_config(model).with_forms(ref.FORMS)
    return cfg, model, np.random.default_rng(3).integers(0, cfg.vocab, size=24), tmp_path


def test_step_limits_come_from_the_models_own_rounding(made_up: tuple, capsys: pytest.CaptureFixture) -> None:
    cfg, model, tokens, tmp = made_up
    src = ref.SafetensorsSource(model)
    assert ref.step_check(cfg, src, tokens, _dump_of(cfg, model, tokens, tmp / "right"), ref.StepLimits())
    assert not ref.step_check(cfg, src, tokens, _dump_of(cfg, model, tokens, tmp / "tight"), ref.StepLimits(mean_times=1e-6))
    assert not ref.step_check(cfg, src, tokens, _dump_of(cfg, model, tokens, tmp / "wrong", 1.5), ref.StepLimits())
    assert "first past its limits: L00" in capsys.readouterr().out


def test_a_small_fault_in_every_layer_shows_in_the_mean(made_up: tuple, capsys: pytest.CaptureFixture) -> None:
    cfg, model, tokens, tmp = made_up
    dump = _dump_of(cfg, model, tokens, tmp / "query", query=1.5)
    assert not ref.step_check(cfg, ref.SafetensorsSource(model), tokens, dump, ref.StepLimits())
    assert "MEAN PAST ITS LIMIT" in capsys.readouterr().out


def test_a_fixed_limit_that_rounding_alone_breaks_is_refused(made_up: tuple, capsys: pytest.CaptureFixture) -> None:
    cfg, model, tokens, tmp = made_up
    src, dump = ref.SafetensorsSource(model), _dump_of(cfg, model, tokens, tmp / "right")
    assert not ref.step_check(cfg, src, tokens, dump, ref.StepLimits((1e-4, 1e-4)))
    assert "LIMIT UNDER THE ROUNDING" in capsys.readouterr().out
    assert ref.step_check(cfg, src, tokens, dump, ref.StepLimits((0.5, 0.5)))
