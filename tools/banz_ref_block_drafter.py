#!/usr/bin/env python3
"""CPU reference (numpy, FP32) of a drafter that fills a block of tokens in one pass (decode_loop.speculation.
block_drafter), written from the public formulas; the truth the engine's draft turn is held against.

State: for every kept token the target's stream after some layers, joined: c = rms(Wfc joined) * w. Each layer keeps
  k = rope(rms(Wk c) * wk) and v = Wv c a kept token; nothing of a block stays.
Block: raw token rows of the last real token and `mask` in each draft's place, at the positions after the kept ones. A layer:
  h = rms(x) * w;  x += conv1(attention(conv0(h)));  h = rms(x) * w;  x += conv1(ffn(conv0(h)))
  attention: heads with weighted norms on q and k, rope in halves; a row sees the kept rows inside the window that ends
  with the block, and the whole block in both directions
  conv_side: out[p] = sum over t = 0, 1 of (base[side, t] + D[p, side, t, channel // group]) * in[p - t], D = Wd h
Pick: the target's head on the draft rows, the best k of each; from the last real token on, each row takes the b with the
  highest logit(b) + sum_r P[a, r] * (Wh h)[r] * S[b, r], a the token taken before it.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from banz_ref_dense_window import mm, rms_norm  # noqa: E402


@dataclass(frozen=True)
class DrafterConfig:
    hidden: int
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    eps: float
    theta: float
    window: int
    block: int
    mask: int
    group: int
    top_k: int

    @staticmethod
    def from_facts(d: Dict[str, Any], hidden: int) -> "DrafterConfig":
        return DrafterConfig(hidden=hidden, layers=d["num_layers"], q_heads=d["num_attention_heads"],
                             kv_heads=d["num_key_value_heads"], head_dim=d["head_dim"], eps=d["norm_eps"], theta=d["rope_theta"],
                             window=d["sliding_window_size"], block=d["block_size"], mask=d["mask_token_id"],
                             group=d["conv_group"], top_k=d["selector_top_k"])


@dataclass
class Draft:
    tokens: List[int]
    stages: Dict[str, np.ndarray] = field(default_factory=dict)


def rope_at(x: np.ndarray, theta: float, pos: np.ndarray) -> np.ndarray:
    """Halves form; x is [rows, heads, head_dim], `pos` the position of each row."""
    half = x.shape[-1] // 2
    ang = pos[:, None].astype(np.float64) * theta ** (-np.arange(half, dtype=np.float64) / half)[None, :]
    cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    lo, hi = x[..., :half], x[..., half:]
    return np.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], axis=-1)


def conv(x: np.ndarray, base: np.ndarray, delta: np.ndarray, side: int, group: int) -> np.ndarray:
    """`base` [2, taps, channels]; `delta` [rows, 2 * taps * groups], a correction of each group's kernels a row."""
    d = np.repeat(delta.reshape(len(x), 2, base.shape[1], -1)[:, side], group, axis=-1)
    out = (base[side, 0] + d[:, 0]) * x
    out[1:] += (base[side, 1] + d[1:, 1]) * x[:-1]
    return out


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Every query row over every key row; [rows, heads, head_dim] each, q in whole groups a key head."""
    rep, out = q.shape[1] // k.shape[1], np.empty(q.shape, np.float32)
    for h in range(q.shape[1]):
        s = q[:, h] @ k[:, h // rep].T / np.float32(math.sqrt(q.shape[2]))
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        out[:, h] = p @ v[:, h // rep] / p.sum(axis=-1, keepdims=True)
    return out.reshape(len(q), -1)


class BlockDrafter:
    """One chat's drafter. `source.get(name)` gives the drafter's tensors (or what mm() takes in their place); `embed`
    holds the target's raw token rows and `head` its head. `keep_keys` and `keep_values` round as an engine stores them:
    keys in 4 bits share their scales in the order of the rope's pairs (banz_ref_dense_window.fp4_keys)."""

    def __init__(self, cfg: DrafterConfig, source: Any, embed: np.ndarray, head: Any,
                 keep_keys: Callable[[np.ndarray], np.ndarray] = lambda x: x,
                 keep_values: Callable[[np.ndarray], np.ndarray] = lambda x: x,
                 read: Callable[[np.ndarray], np.ndarray] = lambda x: x) -> None:
        self.cfg, self.embed, self.head, self.read = cfg, embed, head, read
        self.keep_keys, self.keep_values = keep_keys, keep_values
        self.w = source.get
        self.kept = 0
        empty = np.zeros((0, cfg.kv_heads, cfg.head_dim), np.float32)
        self.kv = [(empty, empty) for _ in range(cfg.layers)]

    def _mm(self, x: np.ndarray, name: str) -> np.ndarray:
        return mm(self.read(x), self.w(name))

    def _keys(self, i: int, x: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, p = self.cfg, f"layers.{i}.self_attn."
        k = self._mm(x, p + "k_proj.weight").reshape(len(x), c.kv_heads, c.head_dim)
        v = self._mm(x, p + "v_proj.weight").reshape(len(x), c.kv_heads, c.head_dim)
        return self.keep_keys(rope_at(rms_norm(k, self.w(p + "k_norm.weight"), c.eps), c.theta, pos)), self.keep_values(v)

    def commit(self, stream: np.ndarray) -> None:
        """The next kept tokens: the target's stream after each tapped layer, joined, a row a token."""
        c = rms_norm(self._mm(stream, "fc.weight"), self.w("hidden_norm.weight"), self.cfg.eps)
        pos = np.arange(self.kept, self.kept + len(stream))
        for i in range(self.cfg.layers):
            new = self._keys(i, c, pos)
            self.kv[i] = tuple(np.concatenate([old, x])[-self.cfg.window:] for old, x in zip(self.kv[i], new))
        self.kept += len(stream)

    def _attention(self, i: int, x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        c, p = self.cfg, f"layers.{i}.self_attn."
        q = self._mm(x, p + "q_proj.weight").reshape(len(x), c.q_heads, c.head_dim)
        q = rope_at(rms_norm(q, self.w(p + "q_norm.weight"), c.eps), c.theta, pos)
        k, v = (np.concatenate([old, new])[-c.window:] for old, new in zip(self.kv[i], self._keys(i, x, pos)))
        return self._mm(attend(q, k, v), p + "o_proj.weight")

    def _ffn(self, i: int, x: np.ndarray) -> np.ndarray:
        g = self._mm(x, f"layers.{i}.mlp.gate_proj.weight")
        return self._mm(g / (1.0 + np.exp(-g)) * self._mm(x, f"layers.{i}.mlp.up_proj.weight"), f"layers.{i}.mlp.down_proj.weight")

    def _half(self, x: np.ndarray, norm: str, name: str, inner: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        h = rms_norm(x, self.w(norm), self.cfg.eps)
        base, delta = self.w(name + ".base_kernel"), self._mm(h, name + ".kernel_projection.weight")
        return x + conv(inner(conv(h, base, delta, 0, self.cfg.group)), base, delta, 1, self.cfg.group)

    def draft(self, anchor: int, rows: int = 0) -> Draft:
        """The tokens after `anchor`, the last real token, which is not kept yet; `rows` of the block, all by default."""
        c, rows = self.cfg, rows or self.cfg.block
        x = self.embed[[anchor] + [c.mask] * (rows - 1)].astype(np.float32)
        pos, out = np.arange(self.kept, self.kept + rows), Draft([])
        for i in range(c.layers):
            p = f"layers.{i}."
            x = self._half(x, p + "input_layernorm.weight", p + "attention_conv", lambda y, i=i: self._attention(i, y, pos))
            x = self._half(x, p + "post_attention_layernorm.weight", p + "mlp_conv", lambda y, i=i: self._ffn(i, y))
            out.stages[f"L{i}"] = x
        h = rms_norm(x, self.w("norm.weight"), c.eps)[1:]
        out.stages["logits"] = mm(self.read(h), self.head)
        out.stages["pair"] = self._mm(h, "candidate_selector.hidden_projection.weight")
        out.tokens = self.walk(out.stages["logits"], out.stages["pair"], anchor)
        return out

    def walk(self, logits: np.ndarray, pair: np.ndarray, anchor: int) -> List[int]:
        before, after = self.w("candidate_selector.predecessor_codebook"), self.w("candidate_selector.successor_codebook")
        tokens = [anchor]
        for row, link in zip(logits, pair):
            best = np.argsort(-row, kind="stable")[: self.cfg.top_k]
            tokens.append(int(best[np.argmax(row[best] + after[best] @ (before[tokens[-1]] * link))]))
        return tokens[1:]
