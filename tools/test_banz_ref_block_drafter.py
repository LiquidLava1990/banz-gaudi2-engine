"""Tests of the CPU reference of a drafter that fills a block in one pass, against the formulas written out value by
value on a made up drafter of the size of a few rows."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_drafter as fd  # noqa: E402
import banz_ref_block_drafter as ref  # noqa: E402

HIDDEN, VOCAB = 64, 40
FACTS = {"num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8, "dense_intermediate_size": 32,
         "norm_eps": 1e-5, "rope_theta": 100.0, "sliding_window_size": 12, "block_size": 5, "mask_token_id": 39,
         "target_layer_ids": [0, 2], "conv_taps": 2, "conv_group": 16, "selector_rank": 6, "selector_top_k": 3}


class Made:
    """A made up checkpoint: the drafter's tensors plus the target's rows and head."""

    def __init__(self, seed: int = 3) -> None:
        rng = np.random.default_rng(seed)
        self.t = {n: rng.normal(0, 0.3, s).astype(np.float32) for n, s in fd.tensor_shapes(FACTS, HIDDEN, VOCAB).items()}
        self.embed = rng.normal(0, 1, (VOCAB, HIDDEN)).astype(np.float32)
        self.head = rng.normal(0, 0.3, (VOCAB, HIDDEN)).astype(np.float32)
        self.stream = rng.normal(0, 1, (30, HIDDEN * 2)).astype(np.float32)

    def get(self, name: str) -> np.ndarray:
        return self.t[name]

    def drafter(self) -> "ref.BlockDrafter":
        return ref.BlockDrafter(ref.DrafterConfig.from_facts(FACTS, HIDDEN), self, self.embed, self.head)


def rms(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(np.square(x)) + 1e-5)


def turned(x: np.ndarray, pos: int) -> np.ndarray:
    out, half = np.zeros(8), 4
    for i in range(half):
        a = pos / 100.0 ** (2 * i / 8)
        out[i], out[i + half] = x[i] * math.cos(a) - x[i + half] * math.sin(a), x[i + half] * math.cos(a) + x[i] * math.sin(a)
    return out


def slow_conv(m: Made, name: str, h: np.ndarray, x: np.ndarray, side: int) -> np.ndarray:
    base, proj = m.t[name + ".base_kernel"], h @ m.t[name + ".kernel_projection.weight"].T
    out = np.zeros_like(x)
    for p in range(len(x)):
        for c in range(HIDDEN):
            for t in range(2):
                if p >= t:
                    out[p, c] += (base[side, t, c] + proj[p, side * 2 * 4 + t * 4 + c // 16]) * x[p - t, c]
    return out


def slow_layer(m: Made, i: int, x: np.ndarray, state: np.ndarray, pos0: int) -> np.ndarray:
    p, w = f"layers.{i}.", m.t
    h = np.stack([rms(r) for r in x]) * w[p + "input_layernorm.weight"]
    y = slow_conv(m, p + "attention_conv", h, h, 0)
    at = [(j, turned(rms(w[p + "self_attn.k_proj.weight"] @ s) * w[p + "self_attn.k_norm.weight"], j), w[p + "self_attn.v_proj.weight"] @ s)
          for j, s in list(enumerate(state)) + [(pos0 + b, r) for b, r in enumerate(y)]]
    seen = [(k, v) for j, k, v in at if j > pos0 + len(x) - 1 - 12]
    o = np.zeros((len(x), 32))
    for b, r in enumerate(y):
        q = (w[p + "self_attn.q_proj.weight"] @ r).reshape(4, 8)
        for a in range(4):
            qa = turned(rms(q[a]) * w[p + "self_attn.q_norm.weight"], pos0 + b)
            s = np.array([qa @ k for k, _ in seen]) / math.sqrt(8)
            s = np.exp(s - s.max())
            o[b, a * 8:a * 8 + 8] = sum(si * v for si, (_, v) in zip(s / s.sum(), seen))
    x = x + slow_conv(m, p + "attention_conv", h, o @ w[p + "self_attn.o_proj.weight"].T, 1)
    h = np.stack([rms(r) for r in x]) * w[p + "post_attention_layernorm.weight"]
    y = slow_conv(m, p + "mlp_conv", h, h, 0)
    g = y @ w[p + "mlp.gate_proj.weight"].T
    f = (g / (1 + np.exp(-g)) * (y @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    return x + slow_conv(m, p + "mlp_conv", h, f, 1)


def test_a_block_is_the_formulas_value_by_value() -> None:
    m = Made()
    for kept in (3, 20):  # inside the window, and past it
        d = m.drafter()
        d.commit(m.stream[:kept])
        got = d.draft(7)
        state = np.stack([rms(r) for r in m.stream[:kept] @ m.t["fc.weight"].T]) * m.t["hidden_norm.weight"]
        x = m.embed[[7, 39, 39, 39, 39]].astype(np.float64)
        for i in range(2):
            x = slow_layer(m, i, x, state, kept)
            assert np.allclose(got.stages[f"L{i}"], x, atol=2e-4), (kept, i)
        h = (np.stack([rms(r) for r in x]) * m.t["norm.weight"])[1:]
        logits, pair, prev, want = h @ m.head.T, h @ m.t["candidate_selector.hidden_projection.weight"].T, 7, []
        for r in range(4):
            best = np.argsort(-logits[r])[:3]
            score = [logits[r, b] + np.sum(m.t["candidate_selector.predecessor_codebook"][prev] * pair[r]
                                           * m.t["candidate_selector.successor_codebook"][b]) for b in best]
            prev = int(best[int(np.argmax(score))])
            want.append(prev)
        assert got.tokens == want


def test_the_state_grows_by_what_is_kept_and_a_draft_leaves_none() -> None:
    m = Made()
    once, bits = m.drafter(), m.drafter()
    once.commit(m.stream[:20])
    for lo, hi in ((0, 5), (5, 6), (6, 20)):
        bits.commit(m.stream[lo:hi])
        bits.draft(3)
    a, b = once.draft(9), bits.draft(9)
    assert a.tokens == b.tokens and np.allclose(a.stages["L1"], b.stages["L1"], atol=1e-4)


def test_keys_and_values_are_kept_each_in_its_own_form() -> None:
    m = Made()
    plain = m.drafter()
    d = ref.BlockDrafter(plain.cfg, m, m.embed, m.head, lambda k: k * 0.0, lambda v: v + 1.0)
    for x in (plain, d):
        x.commit(m.stream[:4])
    for (k, v), (k0, v0) in zip(d.kv, plain.kv):
        assert not k.any() and k0.any() and np.array_equal(v, v0 + 1.0)


def test_a_shorter_block_drafts_fewer_tokens() -> None:
    d = Made().drafter()
    d.commit(Made().stream[:4])
    assert len(d.draft(1, rows=3).tokens) == 2
