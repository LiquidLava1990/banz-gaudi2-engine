#!/usr/bin/env python3
"""Index keys and queries of one random chat from the model's own indexer code, as input for test_idx_rule.cpp. Torch on the CPU.

Usage: make_reference.py <folder with transformers> <out folder>
Writes picks.i32 [tokens - 2040, 2051] (rows from 2040 on, -1 where a row has fewer), raw.bf16 [tokens, 640], norms.bf16 [2, 128], rope.f32 [tokens, 128] (the engine's table), q.bf16 [tokens, 4, 128] and
keys.bf16 [tokens / 4, 128]. The rotary given to the model's code is the engine's table, so the two sides differ only in the rule.
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch

TOKENS, THETA, FIRST_PICKS, WIDTH = 6000, 10_000_000.0, 2040, 2051


def bf16_bytes(x: "torch.Tensor") -> bytes:
    return x.contiguous().view(torch.int16).numpy().tobytes()


def engine_rope(tokens: int) -> np.ndarray:
    """banz_qwen4_runner.cpp builds rope_table_va like this: 64-bit angles, then FP32."""
    angle = np.arange(tokens, dtype=np.float64)[:, None] / THETA ** (np.arange(0, 64, 2, dtype=np.float64) / 64)
    cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    return np.concatenate((cos, cos, sin, sin), axis=1)


def pick_table(picks: "torch.Tensor") -> np.ndarray:
    """The picked tokens of every row from FIRST_PICKS on, ascending, then -1."""
    table = np.full((TOKENS - FIRST_PICKS, WIDTH), -1, np.int32)
    for row, line in zip(range(FIRST_PICKS, TOKENS), picks[FIRST_PICKS:].numpy()):
        own = np.unique(line[(line >= 0) & (line <= row)])
        table[row - FIRST_PICKS, :len(own)] = own
    return table


class Config:
    indexer_n_heads, indexer_kv_heads, indexer_head_dim, indexer_budget = 4, 1, 128, 2048
    indexer_compress_ratio, hidden_size, rms_norm_eps = 4, 640, 1e-6


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    sys.path.insert(0, sys.argv[1])
    sys.modules.setdefault("regex", re)  # that folder's regex is built for another Python; it is only imported here
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    out = Path(sys.argv[2])
    torch.manual_seed(7)
    raw = (torch.randn(TOKENS, 640) * torch.exp(torch.randn(TOKENS, 1))).to(torch.bfloat16)
    weights = (torch.randn(2, 128) * 0.3).to(torch.bfloat16)
    rope = engine_rope(TOKENS)
    model = mq.Qwen4MoeTextQSAIndexer(Config(), 3).to(torch.bfloat16)
    model.index_qk_proj = torch.nn.Identity()  # the engine's projection is the input
    model.q_layernorm.weight.data, model.k_layernorm.weight.data = weights[0].clone(), weights[1].clone()
    turned, turn = [], mq.apply_rotary_pos_emb
    mq.apply_rotary_pos_emb = lambda *a, **k: turned.append(turn(*a, **k)) or turned[-1]
    cos, sin = (torch.from_numpy(rope[:, s]).to(torch.bfloat16)[None] for s in (slice(0, 64), slice(64, 128)))
    with torch.no_grad():
        picks = model(raw[None], (cos, sin), torch.arange(TOKENS + 1))
    q, keys = turned
    (out / "picks.i32").write_bytes(pick_table(picks.reshape(TOKENS, -1)).tobytes())
    (out / "raw.bf16").write_bytes(bf16_bytes(raw))
    (out / "norms.bf16").write_bytes(bf16_bytes(weights))
    (out / "rope.f32").write_bytes(rope.tobytes())
    (out / "q.bf16").write_bytes(bf16_bytes(q[0]))
    (out / "keys.bf16").write_bytes(bf16_bytes(keys[0].reshape(-1, 128)[:TOKENS // 4]))
    print(f"reference written: {TOKENS} rows, {TOKENS // 4} groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
