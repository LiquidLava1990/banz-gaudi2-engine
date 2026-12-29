"""The rig of expert_layer.py for latent attention over a window and an index, FP4 experts and a square root softplus router."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np
import torch

from expert_layer import Rig
from meaning import at, bf16

LINEAR, QUANTIZE, WEIGH_FIRST = 1, 4, 8  # flags of kernels/src/banz_dsv4_mxfp4_vmoe_bf16.c
RING, PAGE = 256, 64
SHARED_KV = 1 << 18


def load_reference() -> ModuleType:
    """The model's own model.py; its GPU kernels are replaced by their CPU port (form: mounts, /reference)."""
    sys.path[:0] = ["/reference", "/model/inference"]
    from dsv41cpu import kernels
    from p2golden.tp_sim import cuda_order_topk
    sys.modules["kernel"] = kernels
    spec = importlib.util.spec_from_file_location("reference_model", "/model/inference/model.py")
    ref = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(ref)  # type: ignore[union-attr]
    ref.default_dtype = torch.float8_e4m3fn
    torch.Tensor.topk = cuda_order_topk
    return ref


class Latent(Rig):
    def __init__(self, args: Any, form: Dict[str, Any], spec: Dict[str, Any]) -> None:
        super().__init__(args, form, spec)
        torch.set_default_dtype(torch.bfloat16)  # generate.py
        self.ref = load_reference()
        self.cfg = self.ref.ModelArgs(**json.loads(Path("/model/inference/config.json").read_text(encoding="utf-8")))
        self.cfg.max_batch_size, self.cfg.max_seq_len = 1, self.want["tokens"]

    def fill(self, module: torch.nn.Module, prefix: str) -> torch.nn.Module:
        """The checkpoint's tensors into a module of the reference, as its own loader does it."""
        for name, old in list(module.named_parameters()):
            full, target = f"{prefix}.{name}", old.dtype
            t = self.model.get(full)
            if name.endswith("wo_a.weight") and t.dtype == torch.float8_e4m3fn:
                scale = self.model.get(f"{prefix}.wo_a.scale").float()
                t = t.float() * scale.repeat_interleave(t.shape[0] // scale.shape[0], 0).repeat_interleave(t.shape[1] // scale.shape[1], 1)
            t = t.view(target) if t.dtype == torch.int8 else t.to(target)
            owner = module.get_submodule(name.rpartition(".")[0])
            setattr(owner, name.rpartition(".")[2], torch.nn.Parameter(t, requires_grad=False))
        for sub in module.modules():
            if getattr(sub, "scale", None) is not None:
                sub.weight.scale = sub.scale
        return module

    def reference_layer(self, i: int) -> torch.nn.Module:
        """The reference's MoE with the experts it asks for read when it asks."""
        rig, ref, cfg = self, self.ref, self.cfg

        class Asked(dict):
            def __missing__(self, e: int) -> torch.nn.Module:
                self[e] = rig.fill(ref.Expert(cfg.dim, cfg.moe_inter_dim, torch.float4_e2m1fn_x2, cfg.swiglu_limit), f"layers.{i}.ffn.experts.{e}")
                return self[e]

        moe = ref.MoE.__new__(ref.MoE)
        torch.nn.Module.__init__(moe)
        moe.dim, moe.n_routed_experts, moe.experts_start_idx, moe.experts_end_idx = cfg.dim, cfg.n_routed_experts, 0, cfg.n_routed_experts
        moe.experts = Asked()
        moe.gate = self.fill(ref.Gate(i, cfg), f"layers.{i}.ffn.gate")
        moe.shared_experts = self.fill(ref.Expert(cfg.dim, cfg.moe_inter_dim, swiglu_limit=cfg.swiglu_limit), f"layers.{i}.ffn.shared_experts")
        return moe

    def experts(self) -> None:
        i, rows = self.want["layer"], self.want["rows"]
        x = self.text_rows("embed.weight", rows)
        moe = self.reference_layer(i)
        weights, ids = moe.gate(x)
        want = moe(x)
        logits = x.float() @ self.pack.get(f"layers.{i}.ffn.gate.weight").float().T
        got_ids, got_weights = self.kernel_router(i, logits)
        self.router(got_ids, got_weights, ids, weights)
        moe.gate.forward = lambda *_a: (weights, ids)  # the same picks when the rows are rounded in another order
        self.hold("expert layer", self.kernel_experts(i, x, got_ids, got_weights), want, lambda: moe(self.jitter(x)), moe.shared_experts(x))

    def kernel_router(self, i: int, logits: torch.Tensor) -> List[np.ndarray]:
        moe, (rows, count) = self.moe, logits.shape
        bias = self.pack.get(f"layers.{i}.ffn.gate.bias").numpy()
        if moe["scoring_func"] != "sqrtsoftplus":
            raise ValueError(f"no router kernel for {moe['scoring_func']}")
        k = moe["num_experts_per_tok"]
        return self.kernel("banz_dsv4_router_f32", [(logits.numpy(), "f32", (count, rows)), (bias, "f32", (count,)), (None, "f32", (count,)), (None, "i32", (rows,)),
                                                    ("out", "i32", (k, rows)), ("out", "f32", (k, rows))],
                           [k, 1.0, float(moe["routed_scaling_factor"]), 0, int(moe["norm_topk_prob"])], [rows])

    def kernel_quantize(self, x: np.ndarray) -> np.ndarray:
        size = (x.shape[1], x.shape[0], 1, 1)
        return self.kernel("fp8_fake_quant_b32_bf16", [(bf16(x), "bf16", size), ("out", "bf16", size), (None, "bf16", (1,)), (None, "f32", (1,))], [0],
                           [(x.shape[1] + 127) // 128, x.shape[0], 1, 1])[0].reshape(x.shape)

    def kernel_experts(self, i: int, x: torch.Tensor, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Routed experts on the FP4 bytes of the pack (gate and up in one launch, down in one), then the shared expert."""
        rows, wide, narrow = len(ids), self.cfg.dim, self.moe["moe_intermediate_size"]
        active, place = self.routes(ids)
        slots = [[(t, float(weights[t, s])) for t in range(rows) for s in range(ids.shape[1]) if place[int(ids[t, s])] == a] for a in range(len(active))]
        most, n = max(map(len, slots)), len(active)
        tok, wt = np.zeros((n, most), "<i4"), np.zeros((n, most), "<f4")
        for a, found in enumerate(slots):
            for s, (t, w) in enumerate(found):
                tok[a, s], wt[a, s] = t, w
        meta = np.zeros(64, "<i4")
        meta[0] = n
        plan = [(np.arange(n, dtype="<i4"), "i32", (n,)), (np.array([len(s) for s in slots], "<i4"), "i32", (n,)), (tok, "i32", (most, n)),
                (wt, "f32", (most, n)), (meta, "i32", (64,))]
        raw = {(e, m, f): self.pack.raw(f"layers.{i}.ffn.experts.{e}.{m}.{f}") for e in active for m in ("w1", "w2", "w3") for f in ("weight", "scale")}
        pair, pair_scale = (np.concatenate([raw[e, m, f] for e in active for m in ("w1", "w3")]) for f in ("weight", "scale"))
        down, down_scale = (np.concatenate([raw[e, "w2", f] for e in active]) for f in ("weight", "scale"))
        flags = LINEAR | QUANTIZE | WEIGH_FIRST
        mid = self.kernel("banz_dsv4_mxfp4_vmoe_bf16",
                          [(bf16(self.kernel_quantize(x.float().numpy())), "bf16", (wide, rows)), (pair, "u8", (wide // 2, narrow, 2, n)),
                           (pair_scale, "u8", (wide // 32, narrow, 2, n)), *plan, ("out", "bf16", (narrow, most, n))],
                          [0, rows, flags, float(at(self.spec, "dimensions.ffn.swiglu_limit"))], [narrow // 32, n])[0]
        out = self.kernel("banz_dsv4_mxfp4_vmoe_bf16",
                          [(bf16(mid), "bf16", (narrow, most, n)), (down, "u8", (narrow // 2, wide, 1, n)), (down_scale, "u8", (narrow // 32, wide, 1, n)),
                           *plan, ("out", "f32", (wide, rows))], [1, rows, flags, 0.0], [wide // 64, 1])[0]
        return f32_of(torch.from_numpy(out) + (self.shared(i, x) if self.moe["n_shared_experts"] else 0.0))

    def shared(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """The matrix engine's part as host math, on the pack's bytes."""
        def times(m: str, rows: torch.Tensor) -> torch.Tensor:
            w, s = (self.pack.get(f"layers.{i}.ffn.shared_experts.{m}.{f}").float() for f in ("weight", "scale"))
            return (torch.from_numpy(self.kernel_quantize(rows.float().numpy())) @ (w * s.repeat_interleave(32, 0).repeat_interleave(32, 1)).T).bfloat16().float()
        limit = float(at(self.spec, "dimensions.ffn.swiglu_limit"))
        gate, up = times("w1", x).clamp(max=limit), times("w3", x).clamp(-limit, limit)
        return times("w2", (torch.nn.functional.silu(gate) * up).bfloat16())

    def attention(self) -> None:
        """The reference's attention as a whole up to its softmax: queries, window and compressed keys and the index's picks
        are its own, the kernel reads them from a ring and pages as a chat's memory holds them."""
        i, rows, seen = self.want["attention_layer"], self.want["attention_rows"], {}
        inner = self.ref.sparse_attn

        def last_rows(q: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, idxs: torch.Tensor, scale: float) -> torch.Tensor:
            seen.update(q=q[:, -rows:, :16], kv=kv, sink=sink[:16], idxs=idxs[:, -rows:], scale=scale)
            return torch.zeros_like(q)

        self.ref.sparse_attn = last_rows
        attn = self.fill(self.ref.Attention(i, self.cfg), f"layers.{i}.attn")
        attn(self.text_rows("embed.weight", self.want["tokens"])[None], 0)
        want = inner(seen["q"], seen["kv"], seen["sink"], seen["idxs"], seen["scale"])[0]
        other = lambda: inner(self.jitter(seen["q"]), self.jitter(seen["kv"]), seen["sink"], seen["idxs"], seen["scale"])[0]  # noqa: E731
        self.hold("attention", self.kernel_attention(**seen), want, other)

    def kernel_attention(self, q: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, idxs: torch.Tensor, scale: float) -> np.ndarray:
        tokens, attn, kv = self.want["tokens"], at(self.spec, "dimensions.attention"), kv[0].float().numpy()
        window, (rows, heads, wide) = attn["sliding_window_size"], q.shape[1:]
        ring = np.zeros((RING, wide), np.float32)
        ring[np.arange(tokens - RING, tokens) % RING] = kv[tokens - RING:tokens]
        stored = kv[tokens:]
        pages = -(-len(stored) // PAGE)
        pool = np.zeros((pages * PAGE, wide), np.float32)
        pool[:len(stored)] = stored
        picks = idxs[0].numpy()
        picks = np.where(picks >= tokens, picks - tokens, -1)
        lists = [np.concatenate([np.arange(window), window + self.row_off(row[row >= 0], len(stored))]) for row in picks]
        most = max(map(len, lists))
        table = np.stack([np.pad(row, (0, most - len(row)), constant_values=-1) for row in lists]).astype("<i4")
        meta = np.array([[window + len(stored), tokens - rows + r, 0, most] for r in range(rows)], "<i4")
        blocks, page = np.tile(np.arange(pages, dtype="<i4"), (rows, 1)), (bf16(pool), "bf16", (wide, PAGE, 1, pages))
        size = (wide, heads, rows)
        return self.kernel("mla_dsa_attn_decode_sink_bf16",
                           [(bf16(q[0].float().numpy()), "bf16", size), page, page, (blocks, "i32", (pages, rows)), (meta, "i32", (4, rows)),
                            (table, "i32", (most, rows)), ("out", "bf16", size), ("out", "f32", (heads, rows)), (sink.float().numpy(), "f32", (heads,)),
                            (bf16(ring), "bf16", (wide, RING, 1, 1)), (np.zeros(rows, "<i4"), "i32", (rows,))],
                           [attn["head_dim"] ** -0.5, 3, window, 1, 1, 0, SHARED_KV, 0.0], [heads, rows, 1])[0]


def f32_of(x: torch.Tensor) -> np.ndarray:
    return x.bfloat16().float().numpy()


def make(args: Any, form: Dict[str, Any], spec: Dict[str, Any]) -> Latent:
    return Latent(args, form, spec)
