"""The rig of expert_layer.py for grouped attention over a token index, FP8 experts, a softmax router and a gated shared expert."""
from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, List

import numpy as np
import torch

from expert_layer import Rig
from meaning import MODES, at, bf16

SLOT_IDS = 4  # flag of kernels/src/banz_qwen4_splitkv_int4_bf16.c


class Grouped(Rig):
    def __init__(self, args: Any, form: Dict[str, Any], spec: Dict[str, Any]) -> None:
        super().__init__(args, form, spec)
        sys.path.append("/library")
        sys.modules["kernels"] = None  # type: ignore[assignment]  # no kernel hub: the modeling file's own functions
        from transformers import AutoConfig
        self.code = importlib.import_module(self.want["reference"])
        self.cfg = AutoConfig.from_pretrained("/model", local_files_only=True).text_config
        self.cfg._attn_implementation = "eager"
        self.head = self.want["prefix"]
        self.lost: List[float] = []

    def ref(self, name: str) -> Any:
        return getattr(self.code, self.want["classes"] + name)

    def matrix(self, name: str) -> torch.Tensor:
        """A checkpoint matrix in FP32: an FP8 one times its block scales."""
        w = self.model.get(name).float()
        scale = name.replace(".weight", ".weight_scale_inv")
        if scale not in self.model.places:
            return w
        s = self.model.get(scale).float()
        return w * s.repeat_interleave(w.shape[0] // s.shape[0], 0).repeat_interleave(w.shape[1] // s.shape[1], 1)

    def packed_matrix(self, name: str) -> torch.Tensor:
        """An expert matrix as the pack holds it, in FP32. A pack in the card's own FP8 range is rounded a second time: how
        far that is from the checkpoint is kept for `repacked`."""
        w, s = self.pack.places[name][0][2]["shape"], self.pack.places[name.replace(".weight", ".weight_scale_inv")][0][2]["shape"]
        codes = torch.from_numpy(self.pack.raw(name)).view(torch.float8_e4m3fn).reshape(w).float()
        scale = torch.from_numpy(self.pack.raw(name.replace(".weight", ".weight_scale_inv")).view("<f4").copy()).reshape(s)
        held, told = (codes * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)).T, self.matrix(name)
        self.lost.append(float((held - told).norm() / told.norm()))
        return held

    def repacked(self) -> None:
        """The pack's expert weights against the checkpoint's: equal, or as far off as the form says and why."""
        given = self.want.get("repacked", {"limit": 0.0})
        self.say("expert weights", max(self.lost) <= given["limit"], f"the pack's are up to {max(self.lost):.4f} off the checkpoint's, limit {given['limit']} "
                 f"({given.get('why', 'the pack holds them as the checkpoint does')})")

    def fill(self, module: torch.nn.Module, prefix: str) -> torch.nn.Module:
        for name, _old in list(module.named_parameters()):
            owner = module.get_submodule(name.rpartition(".")[0])
            setattr(owner, name.rpartition(".")[2], torch.nn.Parameter(self.matrix(f"{prefix}.{name}").bfloat16(), requires_grad=False))
        return module

    def reference_layer(self, p: str) -> torch.nn.Module:
        """The reference's block; of the expert matrices only those it picks are read."""
        with torch.device("meta"):
            block = self.ref("SparseMoeBlock")(self.cfg)
        for name in ("gate", "shared_expert", "shared_expert_gate"):
            self.fill(getattr(block, name), f"{p}.{name}")
        rig = self

        class Asked:
            def __init__(self, *names: str) -> None:
                self.names, self.seen = names, {}  # type: ignore[var-annotated]

            def __getitem__(self, e: Any) -> torch.Tensor:
                e = int(e)
                if e not in self.seen:
                    self.seen[e] = torch.cat([rig.packed_matrix(f"{p}.experts.{e}.{n}.weight") for n in self.names]).bfloat16()
                return self.seen[e]

        experts = block.experts
        for name, asked in (("gate_up_proj", Asked("gate_proj", "up_proj")), ("down_proj", Asked("down_proj"))):
            del experts._parameters[name]
            object.__setattr__(experts, name, asked)
        return block

    def experts(self) -> None:
        p, rows = f"{self.head}.layers.{self.want['layer']}.mlp", self.want["rows"]
        x = self.text_rows(f"{self.head}.embed_tokens.weight", rows)
        block = self.reference_layer(p)
        _logits, weights, ids = block.gate(x)
        want = block(x[None])[0]
        self.repacked()
        got_ids, got_weights = self.kernel_router(p, x)
        self.router(got_ids, got_weights, ids, weights)
        block.gate.forward = lambda _x: (None, weights, ids)
        self.hold("expert layer", self.kernel_experts(p, x, got_ids, got_weights), want, lambda: block(self.jitter(x)[None])[0],
                  torch.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x))

    def kernel_router(self, p: str, x: torch.Tensor) -> List[np.ndarray]:
        moe = self.moe
        logits = (x.float() @ self.pack.get(f"{p}.gate.weight").float().T).numpy()
        rows, count, k = len(x), logits.shape[1], moe["num_experts_per_tok"]
        mode = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}[moe["scoring_func"]]
        return self.kernel("moe_router_topk_bf16", [(bf16(logits), "bf16", (count, rows)), (None, "f32", (count,)), ("out", "i32", (k, rows)), ("out", "f32", (k, rows)),
                                                    (None, "i32", (count,))],
                           [k, mode, int(moe["norm_topk_prob"]), int(moe["use_routing_bias"]), float(moe["routed_scaling_factor"]), 0, 1, 1], [rows])

    def kernel_experts(self, p: str, x: torch.Tensor, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
        rows, wide, narrow = len(ids), x.shape[1], self.moe["moe_intermediate_size"]
        active, place = self.routes(ids)
        routes = [(np.array([place[int(e)] for e in ids.flat], "<i4"), "i32", (ids.size,)), (np.repeat(np.arange(rows, dtype="<i4"), ids.shape[1]), "i32", (ids.size,)),
                  (weights.astype("<f4"), "f32", (ids.size,))]

        def product(name: str, rows_in: np.ndarray, k: int, n: int, per_route: int, add: int) -> np.ndarray:
            w = np.concatenate([self.pack.raw(f"{p}.experts.{e}.{name}.weight") for e in active])
            s = np.concatenate([self.pack.raw(f"{p}.experts.{e}.{name}.weight_scale_inv") for e in active])
            return self.kernel("per_route_moe_fp8_bf16", [(bf16(rows_in), "bf16", (k, len(rows_in))), (w, "u8", (n, k, len(active))), (s, "f32", (n // 128, k // 128, len(active))),
                                                          *routes, ("out", "bf16", (n, rows if add else ids.size))],
                               [ids.size, rows, 0, per_route, add, add, 1.0], [(n + 255) // 256, 1 if add else ids.size])[0]

        gate, up = (product(name, x.float().numpy(), wide, narrow, 0, 0) for name in ("gate_proj", "up_proj"))
        mode = MODES[at(self.spec, "dimensions.ffn.activation")]
        mid = self.kernel("swiglu_bf16", [(bf16(np.concatenate([gate, up], 1)), "bf16", (2 * narrow, ids.size)), ("out", "bf16", (narrow, ids.size))],
                          [1.0, 0, 0, mode], [narrow // 128, ids.size, 1])[0]
        out = torch.from_numpy(product("down_proj", mid, narrow, wide, 1, 1))
        return (out + (self.shared(p, x) if self.moe["n_shared_experts"] else 0.0)).bfloat16().float().numpy()

    def shared(self, p: str, x: torch.Tensor) -> torch.Tensor:
        """The matrix engine's part as host math, on the pack's bytes."""
        def times(name: str, rows: torch.Tensor) -> torch.Tensor:
            return (rows.float() @ self.pack.get(f"{p}.{name}.weight").float().T).bfloat16()
        mid = (torch.nn.functional.silu(times("shared_expert.gate_proj", x)) * times("shared_expert.up_proj", x)).bfloat16()
        return torch.sigmoid(times("shared_expert_gate", x)).float() * times("shared_expert.down_proj", mid).float()

    def attention(self) -> None:
        """The reference's attention as a whole up to its softmax: queries, keys, values and the index's picks are its own; keys
        and values are held in 4 bits on both sides, as the engine keeps them."""
        tokens, rows, seen = self.want["tokens"], self.want["attention_rows"], {}
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        def last_rows(_module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, _mask: Any, scaling: float, indices: Any = None, **_kw: Any) -> Any:
            seen.update(q=query[0, :, -rows:], k=key[0], v=value[0], idx=indices[0, -rows:], scale=scaling)
            return torch.zeros_like(query).transpose(1, 2), None

        i = self.want["attention_layer"]
        with torch.device("meta"):
            attn = self.ref("Attention")(self.cfg, i)
        self.fill(attn, f"{self.head}.layers.{i}.self_attn")
        x = self.text_rows(f"{self.head}.embed_tokens.weight", tokens)[None]
        turn = self.ref("RotaryEmbedding")(self.cfg)(x, torch.arange(tokens)[None, None])
        self.code.eager_attention_forward, inner = last_rows, self.code.eager_attention_forward
        assert "eager" not in ALL_ATTENTION_FUNCTIONS
        attn(x, turn, attention_mask=torch.arange(tokens + 1)[None])
        (kq, ks), (vq, vs) = four_bits(seen["k"]), four_bits(seen["v"])
        k, v = ((q * s[..., None]).bfloat16() for q, s in ((kq, ks), (vq, vs)))

        def of(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            mask = torch.full((rows, tokens), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
            for r, picks in enumerate(seen["idx"]):
                mask[r, picks[picks >= 0].long()] = 0.0
            return inner(attn, q[None], k[None], v[None], mask[None, None], seen["scale"])[0][0]

        got = self.kernel_attention(seen["q"], kq, ks, vq, vs, seen["idx"].numpy(), tokens)
        self.hold("attention", got, of(seen["q"], k, v), lambda: of(*(self.jitter(t) for t in (seen["q"], k, v))))

    def kernel_attention(self, q: torch.Tensor, kq: torch.Tensor, ks: torch.Tensor, vq: torch.Tensor, vs: torch.Tensor, picks: np.ndarray, tokens: int) -> np.ndarray:
        (heads, rows, wide), kv_heads = q.shape, kq.shape[0]
        def packed(x: torch.Tensor) -> np.ndarray:
            n = x.transpose(0, 1).numpy().astype(np.int8) & 0xF
            return (n[..., 0::2] | (n[..., 1::2] << 4)).astype(np.uint8)
        def scales(s: torch.Tensor) -> np.ndarray:
            return s.T.contiguous().float().numpy()
        table = self.row_off(picks, tokens).astype("<i4")
        slab, line, size = (wide // 2, kv_heads, tokens), (kv_heads, tokens), (wide, heads, rows)
        return self.kernel("banz_qwen4_splitkv_int4_bf16",
                           [(bf16(q.transpose(0, 1).float().numpy()), "bf16", size), (packed(kq), "u8", slab), (scales(ks), "f32", line), (packed(vq), "u8", slab), (scales(vs), "f32", line),
                            (np.zeros(rows, "<i4"), "i32", (rows,)), (np.full(rows, tokens, "<i4"), "i32", (rows,)), (table, "i32", (table.shape[1], rows)),
                            ("out", "bf16", size), (None, "f32", (wide, 1, heads, rows)), (None, "f32", (1, heads, rows)), (None, "f32", (1, heads, rows))],
                           [at(self.spec, "dimensions.attention.head_dim") ** -0.5, 0, 1, heads // kv_heads, tokens, table.shape[1], SLOT_IDS], [kv_heads, 1, rows])[0]


def four_bits(x: torch.Tensor) -> Any:
    """Whole numbers -7 to 7 and a BF16 scale a row, as kernels/src/banz_int4_kv_quant_idx_bf16.c keeps keys and values."""
    scale = (x.float().abs().amax(-1) / 7.0).bfloat16().float()
    return (x.float() / scale[..., None].clamp_min(1e-30)).round().clamp(-7, 7), scale


def make(args: Any, form: Dict[str, Any], spec: Dict[str, Any]) -> Grouped:
    return Grouped(args, form, spec)
