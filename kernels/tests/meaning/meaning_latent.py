"""The reference of a latent attention model (its own model.py) in the call shapes meaning.py asks for."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Tuple

import torch

from expert_latent import load_reference

REF = load_reference()
Norm = REF.RMSNorm


def config(folder: Path) -> SimpleNamespace:
    held = json.loads((folder / "inference" / "config.json").read_text(encoding="utf-8"))
    return SimpleNamespace(**held, rms_norm_eps=held["norm_eps"])


def rotary(cfg: Any, theta: float | None = None, trained: int = 0) -> Callable[..., Tuple[torch.Tensor, torch.Tensor]]:
    table = REF.precompute_freqs_cis(cfg.rope_head_dim, 512, trained, theta or cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)
    return lambda _x, where: (table[where[0]].real, table[where[0]].imag)


def rotary_sparse(cfg: Any) -> Callable[..., Tuple[torch.Tensor, torch.Tensor]]:
    return rotary(cfg, cfg.compress_rope_theta, cfg.original_seq_len)


def rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The last values of each head turn, in place, as the reference's attention calls it."""
    def turn(x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2).clone()
        REF.apply_rotary_emb(y[..., -2 * cos.shape[-1]:], torch.complex(cos, sin))
        return y.transpose(1, 2)
    return turn(q), turn(k)


def ffn(cfg: Any) -> torch.nn.Module:
    return REF.Expert(cfg.dim, cfg.moe_inter_dim, swiglu_limit=cfg.swiglu_limit)
