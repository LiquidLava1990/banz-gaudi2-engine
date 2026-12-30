#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU reference check of the DSpine2-b8 drafter on the real rank0..3 pack.

  health   headers, TOC, checksums, NaN and zero checks, norms, and pack bytes against the checkpoint
  capture  one teacher forced pass of the reference target (CPU) over a sample, saving what the drafter reads
  accept   the drafter over every replay position, in the published form and with each W48 difference put back
  report   kept drafts a position and a verify round from the files `accept` wrote

No card is used. Every input is read only. Token ids and captures stay in the folder given on the command line.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN, HEADS, KV, ROPE = 5120, 64, 512, 64
BLOCK, WINDOW, INDEX, UNION, STAGES, STREAMS = 8, 128, 512, 768, 3, 4
TAPS, WINDOWS, LISTS, GLOBAL = (21, 37, 38, 39), (37, 38, 39), (36, 32), 20
MASK_TOKEN, VOCAB, WORLD, EXPERTS, ROUTES = 128799, 129280, 4, 128, 3
EPS, BRIDGE_EPS, HC_EPS = 1e-20, 1e-6, 1e-6
TEXT_BLOCK = 48  # tokens of text taken as one independent stretch in the intervals
SLOPES = (0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0)
DTYPES = {"BF16": (np.uint16, torch.bfloat16), "F32": (np.uint32, torch.float32), "I64": (np.int64, torch.int64),
          "I8": (np.uint8, torch.uint8), "U8": (np.uint8, torch.uint8),
          "F8_E4M3": (np.uint8, torch.float8_e4m3fn), "F8_E8M0": (np.uint8, torch.uint8)}


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


# ---------------------------------------------------------------- pack files


@dataclass(frozen=True)
class Entry:
    path: Path
    start: int
    toc: dict


class Pack:
    """The rank files of one TP4 pack, joined back into whole checkpoint tensors. Bytes stay memory mapped."""

    def __init__(self, folder: Path, pattern: str) -> None:
        self.entries: dict[str, list[Entry]] = {}
        self.files = [folder / pattern.format(rank) for rank in range(WORLD)]
        self.maps = {path: np.memmap(path, np.uint8, "r") for path in self.files}
        for path in self.files:
            toc, start = self._toc(path)
            for item in toc["tensors"]:
                self.entries.setdefault(item["name"], []).append(Entry(path, start, item))

    def _toc(self, path: Path) -> tuple[dict, int]:
        head = self.maps[path][:72].tobytes()
        toc_at, toc_bytes, data_at, _ = struct.unpack("<4Q", head[32:64])
        raw = self.maps[path][toc_at : toc_at + toc_bytes].tobytes()
        if head[:8] != b"BNZW0001" or zlib.crc32(raw) != struct.unpack("<I", head[64:68])[0]:
            raise ValueError(f"{path}: damaged header or TOC")
        return json.loads(raw), data_at

    def raw(self, entry: Entry) -> np.ndarray:
        at = entry.start + entry.toc["offset"]
        return self.maps[entry.path][at : at + entry.toc["nbytes"]]

    def part(self, entry: Entry) -> torch.Tensor:
        stored, kind = DTYPES[entry.toc["dtype"]]
        array = self.raw(entry).view(stored).reshape(entry.toc["shape"])
        return torch.from_numpy(array).view(kind)

    def tensor(self, name: str) -> torch.Tensor:
        entries = self.entries[name]
        if entries[0].toc["shard_mode"] != "shard":
            return self.part(entries[0])
        parts = [self.part(e) for e in sorted(entries, key=lambda e: e.toc["shard_index"])]
        if name.endswith("ctx_slot_init.down.weight"):  # seven slot groups, each cut over the four ranks
            groups = [p.unflatten(0, (BLOCK - 1, -1)) for p in parts]
            return torch.cat(groups, dim=1).flatten(0, 1)
        return torch.cat(parts, dim=entries[0].toc["shard_axis"])


# ---------------------------------------------------------------- target capture


class TargetTap:
    """Hooks on the reference target that keep every tensor the drafter reads, for all positions of one pass."""

    def __init__(self, model) -> None:
        self.kept: dict[str, torch.Tensor] = {}
        for layer in TAPS:
            model.layers[layer].register_forward_pre_hook(self._tap(layer))
        for layer in WINDOWS:
            self._wrap_window(model.layers[layer].attn, layer)
        for layer in LISTS:
            model.layers[layer].attn.indexer.register_forward_hook(self._list(layer))
        model.norm.register_forward_hook(self._final)

    def _tap(self, layer: int):
        def hook(_module, args):  # the attention input of the layer, mean over the four streams
            self.kept[f"tap{layer}"] = args[0][0].mean(dim=1)
        return hook

    def _wrap_window(self, attn, layer: int) -> None:
        inner = attn._window_kv

        def window(x, freqs, start):
            kv, picks = inner(x, freqs, start)
            self.kept[f"window{layer}"] = kv[0].clone()
            return kv, picks
        attn._window_kv = window

    def _list(self, layer: int):
        def hook(_module, args, output):
            picks = output[0]
            self.kept[f"list{layer}"] = torch.where(picks >= 0, picks - args[4], picks)
        return hook

    def _final(self, _module, args, output) -> None:
        self.kept["final_input"], self.kept["final"] = args[0][0].clone(), output[0].clone()


def engram_tables(folder: Path) -> dict[str, torch.Tensor]:
    """The host table as model.py's two embeddings: 256 E4M3 bytes, then 8 E8M0 scales a row."""
    tables, plan = {}, json.loads((folder / "manifest.json").read_text())["engram"]
    file = np.memmap(folder / plan["host_table_file"], np.uint8, "r")
    for table in plan["tables"]:
        rows, width = table["shape"]
        values = torch.from_numpy(file[table["offset"] : table["offset"] + rows * width].reshape(rows, width))
        tables[table["name"] + ".weight"] = values[:, :256].view(torch.float8_e4m3fn)
        tables[table["name"] + ".scale"] = values[:, 256:].view(torch.float8_e8m0fnu)
    return tables


def pack_source(folder: Path, base):
    """The golden runner's weight source, reading the served TP4 pack instead of the checkpoint."""
    pack, engrams = Pack(folder, "rank{}.bnzw"), engram_tables(folder)
    views = {"I8": torch.int8, "F8_E8M0": torch.float8_e8m0fnu}

    class Source(base):
        def __init__(self) -> None:
            super().__init__(None, 0, 1, 384)

        def get(self, name: str) -> torch.Tensor:
            if name in engrams:
                return engrams[name]
            tensor = pack.tensor(name)
            kind = views.get(pack.entries[name][0].toc["dtype"])
            return tensor.view(kind) if kind else tensor

        def _tensor_for(self, name: str, dtype: torch.dtype) -> torch.Tensor:
            if name.endswith("wo_a.weight"):  # the pack holds it dequantized
                return self.get(name)
            return super()._tensor_for(name, dtype)
    return Source()


def build_target(cfg: argparse.Namespace, positions: int):
    """The golden runner's untouched model.py on CPU, one simulated rank."""
    sys.path.insert(0, str(cfg.golden_tools))
    from p2golden import build, prompts, refmod, tp_sim, weights

    torch.set_default_dtype(torch.bfloat16)
    ref, collective = refmod.load_reference(1)
    args = refmod.load_args(ref, positions)
    engram = refmod.import_ref("engram")
    hasher = engram.NgramHashState(args, engram.EngramLayout.from_args(args), prompts.load_tokenizer())
    source = pack_source(cfg.target_pack, weights.RankSource)
    return ref, build.build_rank_model(ref, args, source, hasher, 40, log), tp_sim.RankPool(collective)


def capture(cfg: argparse.Namespace) -> None:
    torch.set_num_threads(cfg.threads)
    sample = json.loads(cfg.sample.read_text())
    ids = torch.tensor([sample["tokens"]], dtype=torch.long)
    ref, model, pool = build_target(cfg, max(2048, ids.size(1) + 2 * BLOCK))
    tap = TargetTap(model)
    for layer, block in enumerate(model.layers):
        block.register_forward_hook(lambda _m, _a, _o, layer=layer: log(f"target layer {layer} done"))
    began = time.time()
    pool.run(lambda _rank: ref.Transformer.forward(model, ids, 0, None, None))
    source = model.layers[GLOBAL].attn
    tap.kept["global"] = source.compress_kv_cache[0, : ids.size(1)].clone()
    tap.kept["freqs"] = source.freqs_cis[: ids.size(1) + 2 * BLOCK].clone()
    tap.kept["tokens"] = ids[0]
    tap.kept["prompt_len"] = torch.tensor(sample["prompt_len"])
    torch.save(tap.kept, cfg.out)
    log(f"{sample['name']}: {ids.size(1)} tokens in {time.time() - began:.0f} s, saved {cfg.out}")


# ---------------------------------------------------------------- drafter


@dataclass(frozen=True)
class Form:
    """The differences between the W48 card graph and the published drafter. All off is the published form."""

    gate_sigmoid: bool = False    # slot 0 fusion: gate squashed by a sigmoid instead of used as stored
    context_linear: bool = False  # slot context: no SiLU between the down and up projections
    read_raw: bool = False        # translator: residual added to the raw state, not the normalized one
    swa_last: bool = False        # own window: residual on the newest row only, not on all 128
    mix_own: bool = False         # streams collapsed with the sublayer's own mix, not the previous sublayer's
    mean_exit: bool = False       # streams averaged before the head, not collapsed with the last mix


W48 = Form(**{f.name: True for f in fields(Form)})


def forms() -> dict[str, Form]:
    """The published form, the W48 graph, each difference alone, and W48 repaired step by step, worst difference first."""
    table = {"published": Form(), "w48": W48}
    for f in fields(Form):
        table["only_" + f.name] = replace(Form(), **{f.name: True})
    repaired = W48
    for step, names in (("gate", ["gate_sigmoid"]), ("context", ["context_linear"]), ("mix", ["mix_own", "mean_exit"]),
                        ("window", ["swa_last"])):
        repaired = replace(repaired, **dict.fromkeys(names, False))
        table["repair_to_" + step] = repaired
    return table


def powers(codes: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(torch.ones(codes.shape), codes.view(torch.uint8).int() - 127)


FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
FP4_PAIRS = torch.stack([FP4[torch.arange(256) & 15], FP4[torch.arange(256) >> 4]], dim=-1)


def dequant(pack: Pack, stem: str) -> torch.Tensor:
    """FP8 blocks of 32x32 or packed FP4 groups of 1x32 (low nibble first), times their E8M0 scales."""
    weight, scale = pack.tensor(stem + ".weight"), powers(pack.tensor(stem + ".scale"))
    if weight.dtype == torch.float8_e4m3fn:
        return weight.float() * scale.repeat_interleave(32, 0).repeat_interleave(32, 1)
    values = FP4_PAIRS[weight.view(torch.uint8).long()].flatten(-2)
    return (values.unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rms(x: torch.Tensor, floor: float) -> torch.Tensor:
    return x.square().mean(-1, keepdim=True).clamp_min(floor).sqrt()


def rotate(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """RoPE on the last 64 channels, adjacent channels as one complex number."""
    pairs = torch.view_as_complex(x[..., -ROPE:].contiguous().unflatten(-1, (-1, 2)))
    return torch.cat((x[..., :-ROPE], torch.view_as_real(pairs * freqs).flatten(-2)), dim=-1)


class Weights:
    """Drafter tensors by name as FP32, kept after the first use. Experts are kept as BF16 to save memory."""

    def __init__(self, pack: Pack) -> None:
        self.pack, self.kept = pack, {}

    def __call__(self, name: str) -> torch.Tensor:
        if name not in self.kept:
            plain = name in self.pack.entries
            self.kept[name] = self.pack.tensor(name).float() if plain else dequant(self.pack, name)
        return self.kept[name]

    def expert(self, stem: str) -> torch.Tensor:
        if stem not in self.kept:
            self.kept[stem] = dequant(self.pack, stem).bfloat16()
        return self.kept[stem].float()


@dataclass
class Replay:
    """One captured target pass and the drafting positions read from it. Row p - 1 is the newest committed row."""

    taps: torch.Tensor     # [rows, 4, hidden]
    final: torch.Tensor    # [rows, hidden], after the final norm
    windows: torch.Tensor  # [3, rows, kv]
    globals: torch.Tensor  # [rows, kv]
    lists: list[torch.Tensor]
    freqs: torch.Tensor
    tokens: torch.Tensor
    anchors: torch.Tensor  # [n] positions of the pending token

    @staticmethod
    def load(path: Path, stride: int) -> "Replay":
        k = torch.load(path)
        rows, first = k["tokens"].numel(), int(k["prompt_len"])
        return Replay(torch.stack([k[f"tap{t}"] for t in TAPS], 1).float(), k["final"].float(),
                      torch.stack([k[f"window{t}"] for t in WINDOWS]).float(), k["global"].float(),
                      [k[f"list{t}"] for t in LISTS], k["freqs"], k["tokens"],
                      torch.arange(first, rows - BLOCK, stride))

    def union(self) -> torch.Tensor:
        """Per anchor: the layer 36 picks, then the layer 32 picks not among them, up to 768; -1 marks unused."""
        out = torch.full((len(self.anchors), UNION), -1)
        for row, p in enumerate(self.anchors.tolist()):
            first, second = ([i for i in picks[p - 1].tolist() if i >= 0] for picks in self.lists)
            known = set(first)
            merged = (first + [i for i in second if i not in known])[:UNION]
            out[row, : len(merged)] = torch.tensor(merged)
        return out


def slot_attention(query, context, visible, draft, sink):
    """Queries [n, 8, heads, kv] over shared context rows and earlier draft rows, plus a learned empty key."""
    scale = KV**-0.5
    old = torch.einsum("nshd,nkd->nshk", query, context) * scale
    old = old.masked_fill(~visible[:, None, None, :], -math.inf)
    new = torch.einsum("nshd,nkd->nshk", query, draft) * scale
    causal = torch.ones(BLOCK, BLOCK, dtype=torch.bool).tril()
    new = new.masked_fill(~causal[None, :, None, :], -math.inf)
    empty = sink.view(1, 1, HEADS, 1).expand(*query.shape[:3], 1)
    share = torch.softmax(torch.cat((old, new, empty), dim=-1), dim=-1)
    split = old.shape[-1]
    return (torch.einsum("nshk,nkd->nshd", share[..., :split], context)
            + torch.einsum("nshk,nkd->nshd", share[..., split:-1], draft))


class Drafter:
    """The three stage drafter in FP32 on whole tensors. Shapes keep [anchors, 8 slots, ...]."""

    def __init__(self, pack: Pack, embed: torch.Tensor, head: torch.Tensor) -> None:
        self.w, self.embed, self.head = Weights(pack), embed, head

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed[ids].float()

    def fuse(self, final: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        w, a = self.w, "aux_hidden_fusion."
        cat = torch.cat([rms_norm(taps[:, i], w(f"{a}aux_norms.{i}.weight"), EPS) for i in range(4)], dim=-1)
        gate = F.linear(rms_norm(final, w(a + "l40_norm.weight"), EPS), w(a + "gate.weight"), w(a + "gate.bias"))
        return final + F.linear(F.silu(F.linear(cat, w(a + "down.weight"))) * torch.sigmoid(gate), w(a + "up.weight"))

    def _pair(self, stem: str, token: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return torch.cat((rms_norm(token, self.w(stem + "enorm.weight"), EPS),
                          rms_norm(hidden, self.w(stem + "hnorm.weight"), EPS)), dim=-1)

    def slots(self, anchor: torch.Tensor, hidden: torch.Tensor, form: Form) -> torch.Tensor:
        w, m, c = self.w, "mtp.0.mtp_fusion.", "mtp.0.ctx_slot_init."
        gate = w(m + "gate")
        delta = F.linear(self._pair(m, anchor, hidden), w(m + "eh_proj.weight"))
        first = anchor + delta * (torch.sigmoid(gate) if form.gate_sigmoid else gate)
        low = F.linear(self._pair(c, anchor, hidden), w(c + "down.weight")).unflatten(-1, (BLOCK - 1, -1))
        low = low if form.context_linear else F.silu(low)
        context = torch.stack([F.linear(low[:, j], w(f"{c}up.{j}.weight")) for j in range(BLOCK - 1)], dim=1)
        learned = w("mtp.0.slot_conv.slot_embed").T.unsqueeze(0)
        mask = self.lookup(torch.tensor(MASK_TOKEN)).view(1, 1, -1)
        rest = mask + rms(first, 1e-6).unsqueeze(1) * learned + rms(anchor, 1e-6).unsqueeze(1) * context
        return torch.cat((first.unsqueeze(1), rest), dim=1)

    def window(self, stage: int, replay: Replay, fused: torch.Tensor) -> torch.Tensor:
        """The residual every committed row adds to the target's window key."""
        w, a = self.w, f"mtp.{stage}.attn."
        x = F.linear(rms_norm(fused, w(a + "swa_in_norm.weight"), EPS), w(a + "swa_wkv.weight"))
        x = rms_norm(x, w(a + "swa_kv_norm.weight"), EPS) * w(a + "swa_gate")
        return rotate(x, replay.freqs[: len(fused)])

    def context(self, stage: int, replay: Replay, residual, union, form: Form):
        """Keys [n, 128 + 768, kv] each anchor sees, and which of them hold a row."""
        p = replay.anchors.unsqueeze(1)
        near = p - WINDOW + torch.arange(WINDOW)
        rows = near.clamp_min(0)
        added = residual[rows]
        if form.swa_last:
            added = added * (near == p - 1).unsqueeze(-1)
        keys = torch.cat((replay.windows[stage][rows] + added, replay.globals[union.clamp_min(0)]), dim=1)
        return keys, torch.cat((near >= 0, union >= 0), dim=1)

    def attention(self, stage: int, x, replay: Replay, keys, visible) -> torch.Tensor:
        w, a = self.w, f"mtp.{stage}.attn."
        freqs = replay.freqs[replay.anchors.unsqueeze(1) + torch.arange(BLOCK)]
        q = F.linear(rms_norm(F.linear(x, w(a + "wq_a")), w(a + "q_norm.weight"), EPS), w(a + "wq_b"))
        q = rotate(q.unflatten(-1, (HEADS, KV)), freqs.unsqueeze(2))
        own = rotate(rms_norm(F.linear(x, w(a + "wkv")), w(a + "kv_norm.weight"), EPS), freqs)
        parts = [slot_attention(q[i : i + 32], keys[i : i + 32], visible[i : i + 32], own[i : i + 32],
                                w(a + "attn_sink")) for i in range(0, len(q), 32)]
        out = rotate(torch.cat(parts), freqs.unsqueeze(2).conj()).flatten(2).unflatten(-1, (8, -1))
        low = torch.einsum("nsgd,grd->nsgr", out, w(a + "wo_a").unflatten(0, (8, -1)))
        return F.linear(low.flatten(2), w(a + "wo_b"))

    def mixes(self, stage: int, part: str, streams: torch.Tensor):
        """Pre, post and doubly stochastic residual mixes of one sublayer, from the streams entering it."""
        w, stem = self.w, f"mtp.{stage}.hc_{part}_"
        flat = streams.flatten(-2)
        raw = F.linear(flat, w(stem + "fn")) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
        scale, base = w(stem + "scale"), w(stem + "base")
        pre = torch.sigmoid(raw[..., :4] * scale[0] + base[:4]) + HC_EPS
        post = 2 * torch.sigmoid(raw[..., 4:8] * scale[1] + base[4:8])
        comb = torch.softmax((raw[..., 8:] * scale[2] + base[8:]).unflatten(-1, (4, 4)), dim=-1) + HC_EPS
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
        for _ in range(19):
            comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
            comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
        return pre, post, comb

    def routed(self, stage: int, x: torch.Tensor) -> torch.Tensor:
        w, m, flat = self.w, f"mtp.{stage}.ffn.", x.flatten(0, 1)
        scores = F.softplus(F.linear(flat, w(m + "gate.weight"))).sqrt()
        picks = (scores + w(m + "gate.bias")).topk(ROUTES, dim=-1).indices
        share = scores.gather(1, picks)
        share = 1.5 * share / (share.sum(-1, keepdim=True) + 1e-20)
        out = self._swiglu(flat, *(w(f"{m}shared_experts.w{i}") for i in (1, 2, 3)), None)
        for e in picks.unique().tolist():
            row, at = torch.where(picks == e)
            stem = f"{m}experts.{e}."
            out[row] += self._swiglu(flat[row], *(w.expert(f"{stem}w{i}") for i in (1, 2, 3)), share[row, at, None])
        return out.view_as(x)

    @staticmethod
    def _swiglu(x, w1, w2, w3, share):
        y = F.silu(F.linear(x, w1).clamp(max=10.0)) * F.linear(x, w3).clamp(-10.0, 10.0)
        return F.linear(y if share is None else y * share, w2)

    def bridge(self, hop: int, state, anchor_ids, last, form: Form):
        """One token spine hop: guess earlier tokens from the state, pass them to later slots."""
        w, b = self.w, "selected_prefix_bridge."
        controls = b + "fp32_controls."
        normed = rms_norm(state, w(f"{b}read_norms.{hop}.weight"), BRIDGE_EPS)
        low = F.silu(F.linear(normed, w(f"{b}read_gate.{hop}.weight"))) * F.linear(normed, w(f"{b}read_down.{hop}.weight"))
        scale = w(controls + "read_res_scales")[hop]
        read = (state if form.read_raw else normed) + scale * F.linear(low, w(f"{b}read_up.{hop}.weight"))
        core = self.w.pack.tensor(b + "core_ids")
        best = F.linear(read[:, :-1], self.head[core]).topk(16, dim=-1)
        beta = 0.5 + 11.5 * torch.sigmoid(w(controls + "raw_inv_temp")[hop])
        share = torch.softmax(best.values * beta, dim=-1)
        guess = (share.unsqueeze(-1) * self.lookup(core[best.indices])).sum(-2)
        token = torch.cat((self.lookup(anchor_ids).unsqueeze(1), guess), dim=1)
        message = self._spine(rms_norm(state, w(f"{b}state_norms.{hop}.weight"), BRIDGE_EPS),
                              rms_norm(token, w(f"{b}emb_norms.{hop}.weight"), BRIDGE_EPS))
        if last is not None:
            message = torch.sigmoid(w(controls + "rec_gate_biases")).view(-1) * last + message
        write = F.linear(message, w(f"{b}write_projs.{hop}.weight"))
        delta = rms(state, 1e-6) * w(controls + "write_scales")[hop] * write
        return torch.cat((torch.zeros_like(delta[:, :1]), delta[:, 1:]), dim=1), message

    def _spine(self, state, token) -> torch.Tensor:
        q, k, v = (F.linear(x, self.w(f"selected_prefix_bridge.spine_pfx_{n}.weight")).unflatten(-1, (8, 64)).transpose(1, 2)
                   for n, x in (("q", state), ("k", token), ("v", token)))
        slot = torch.arange(BLOCK)
        gap = (slot[:, None] - slot[None, :]).float()
        scores = q @ k.transpose(-1, -2) / 8 - torch.tensor(SLOPES).view(8, 1, 1) * gap.clamp_min(0)
        return (torch.softmax(scores.masked_fill(gap < 0, -math.inf), dim=-1) @ v).transpose(1, 2).flatten(2)

    def trunk(self, replay: Replay, form: Form) -> torch.Tensor:
        """The state each slot hands to the head, before the exit norm."""
        w, ids = self.w, replay.tokens[replay.anchors]
        fused, union = self.fuse(replay.final, replay.taps), replay.union()
        slots = self.slots(self.lookup(ids), fused[replay.anchors - 1], form)
        streams = slots.unsqueeze(2).repeat(1, 1, STREAMS, 1)
        carried, message = F.one_hot(torch.zeros(slots.shape[:2], dtype=torch.long), STREAMS).float(), None
        collapse = lambda mix, s: (mix.unsqueeze(-1) * s).sum(2)
        rebuild = lambda x, s, post, comb: post.unsqueeze(-1) * x.unsqueeze(2) + torch.einsum("nstz,nstd->nszd", comb, s)
        for stage in range(STAGES):
            pre, post, comb = self.mixes(stage, "attn", streams)
            x = rms_norm(collapse(pre if form.mix_own else carried, streams), w(f"mtp.{stage}.attn_norm.weight"), EPS)
            keys, visible = self.context(stage, replay, self.window(stage, replay, fused), union, form)
            streams = rebuild(self.attention(stage, x, replay, keys, visible), streams, post, comb)
            if stage:
                delta, message = self.bridge(stage - 1, collapse(pre, streams), ids, message, form)
                streams = streams + (delta / pre.sum(-1, keepdim=True).clamp_min(1e-6)).unsqueeze(2)
            own, post, comb = self.mixes(stage, "ffn", streams)
            x = rms_norm(collapse(own if form.mix_own else pre, streams), w(f"mtp.{stage}.ffn_norm.weight"), EPS)
            streams, carried = rebuild(self.routed(stage, x), streams, post, comb), own
        return streams.mean(2) if form.mean_exit else collapse(carried, streams)

    def draft(self, replay: Replay, form: Form) -> torch.Tensor:
        """Greedy tokens [n, 8]: slot 0 from the head, each later slot corrected by the token before it."""
        w, b = self.w, "selected_prefix_bridge.tail_"
        base = rms_norm(self.trunk(replay, form), w("mtp.2.norm.weight"), EPS)
        short = torch.cat([F.linear(part, self.head).topk(1024, dim=-1).indices for part in base.split(64)])
        out = [short[:, 0, 0]]
        normed = rms_norm(base, w(b + "h_norm.weight"), BRIDGE_EPS)
        for j in range(1, BLOCK):
            token = rms_norm(self.lookup(out[-1]), w(b + "embed_norm.weight"), BRIDGE_EPS)
            pair = torch.cat((normed[:, j], token), dim=-1)
            low = F.silu(F.linear(pair, w(b + "gate_proj.weight"))) * F.linear(pair, w(b + "up_proj.weight"))
            x = base[:, j] + w("selected_prefix_bridge.fp32_controls.tail_scales")[1] * F.linear(low, w(b + "down_proj.weight"))
            x = x * rms(base[:, j], 1e-8) / rms(x, 1e-8)
            scores = torch.einsum("nkd,nd->nk", self.head[short[:, j]], x)
            out.append(short[:, j].gather(1, scores.argmax(-1, keepdim=True))[:, 0])
        return torch.stack(out, dim=1)


# ---------------------------------------------------------------- pack health


def finite_floats(entry: Entry, raw: np.ndarray) -> tuple[int, float, float]:
    """Bad values, root mean square and the share of zeros of one stored tensor. Scales report their exponents."""
    kind = entry.toc["dtype"]
    if kind == "I64":
        ids = raw.view(np.int64)
        return int(((ids < 0) | (ids >= VOCAB)).sum()) + len(ids) - len(np.unique(ids)), float(len(ids)), 0.0
    if kind == "F8_E8M0":
        exponents = raw.astype(np.float32) - 127
        return int((raw == 255).sum()), float(np.sqrt(np.mean(np.exp2(2 * exponents)))), 0.0
    if kind == "I8":  # FP4 pairs have no bad codes
        low, high = np.bincount(raw & 15, minlength=16), np.bincount(raw >> 4, minlength=16)
        share = (low + high) / (2 * raw.size)
        return 0, float(np.sqrt((share * FP4.numpy() ** 2).sum())), float(share[0] + share[8])
    table = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}[kind]
    values = torch.from_numpy(raw.copy()).view(table).float()
    bad = ~torch.isfinite(values)
    kept = torch.where(bad, 0.0, values)
    return int(bad.sum()), float(kept.square().mean().sqrt()), float((kept == 0).float().mean())


def check_rank(pack: Pack, path: Path) -> dict[str, dict]:
    out = {}
    for entries in pack.entries.values():
        for entry in (e for e in entries if e.path == path):
            raw = pack.raw(entry)
            bad, size, zeros = finite_floats(entry, raw)
            out[entry.toc["name"]] = {"crc": zlib.crc32(raw) == int(entry.toc["crc32"], 16),
                                      "bad": bad, "rms": size, "zeros": zeros}
    return out


class Checkpoint:
    """Raw bytes of the published safetensors files."""

    def __init__(self, folder: Path) -> None:
        self.found: dict[str, tuple[np.ndarray, int, dict]] = {}
        for path in sorted(folder.glob("*.safetensors")):
            data = np.memmap(path, np.uint8, "r")
            size = int.from_bytes(data[:8].tobytes(), "little")
            for name, item in json.loads(data[8 : 8 + size].tobytes()).items():
                if name != "__metadata__":
                    self.found[name] = (data, 8 + size, item)

    def raw(self, name: str) -> np.ndarray:
        data, start, item = self.found[name]
        return data[start + item["data_offsets"][0] : start + item["data_offsets"][1]]


def same_bytes(pack: Pack, checkpoint: Checkpoint, name: str) -> bool:
    if name not in checkpoint.found:
        return False
    joined = pack.tensor(name).contiguous()
    raw = joined.view(torch.uint8) if joined.dtype != torch.uint8 else joined
    return np.array_equal(raw.numpy().reshape(-1), checkpoint.raw(name))


def family(name: str) -> str:
    return ".".join("N" if part.isdigit() else part for part in name.split("."))


def health(cfg: argparse.Namespace) -> None:
    pack, checkpoint = Pack(cfg.drafter_pack, "rank{}.dspine2.bnzw"), Checkpoint(cfg.checkpoint)
    names = sorted(pack.entries)
    with ThreadPoolExecutor(cfg.threads) as pool:
        ranks = list(pool.map(lambda path: check_rank(pack, path), pack.files))
        same = dict(zip(names, pool.map(lambda name: same_bytes(pack, checkpoint, name), names)))
    checks = [(name, item) for rank in ranks for name, item in rank.items()]
    families: dict[str, list[float]] = {}
    for name, item in checks:
        families.setdefault(family(name), []).append(item["rms"])
    controls = {n.rsplit(".", 1)[1]: pack.tensor(n).float().flatten().tolist() for n in names
                if ".fp32_controls." in n and "rec_gate" not in n}
    gates = {n: pack.tensor(n).float() for n in ("mtp.0.mtp_fusion.gate", *(f"mtp.{i}.attn.swa_gate" for i in range(3)))}
    report = {"entries": len(checks), "names": len(names), "checkpoint_names": len(checkpoint.found),
              "crc_mismatch": [n for n, i in checks if not i["crc"]], "bad_values": [n for n, i in checks if i["bad"]],
              "all_zero": sorted({n for n, i in checks if i["rms"] == 0}),
              "differs_from_checkpoint": [n for n in names if not same[n]],
              "missing_from_pack": sorted(set(checkpoint.found) - set(names)), "controls": controls,
              "gates": {n: {"min": g.min().item(), "mean": g.mean().item(), "max": g.max().item()} for n, g in gates.items()},
              "rms_range": {k: [min(v), max(v)] for k, v in sorted(families.items())}}
    report["healthy"] = not any(report[k] for k in ("crc_mismatch", "bad_values", "differs_from_checkpoint", "missing_from_pack"))
    cfg.out.write_text(json.dumps(report, indent=1) + "\n")
    log(f"{report['entries']} entries, {report['names']} tensors, healthy={report['healthy']}")
    for key in ("crc_mismatch", "bad_values", "all_zero", "differs_from_checkpoint", "missing_from_pack"):
        log(f"{key}: {len(report[key])} {report[key][:4]}")


# ---------------------------------------------------------------- acceptance


@dataclass
class Trial:
    """One sample's drafts [n, 8] with what they are held against.

    `best` is the replayed target's greedy choice at the row of each draft, `text` the tokens the engine really wrote.
    A round is only observable while the kept drafts equal the text: `risk` marks the drafts judged, `hits` those kept.
    """

    drafts: torch.Tensor
    best: torch.Tensor
    text: torch.Tensor
    stride: int

    def judged(self) -> tuple[torch.Tensor, torch.Tensor]:
        hit, follows = self.drafts == self.best, self.best == self.text
        alive = torch.ones(len(hit), dtype=torch.bool)
        risk, hits = torch.zeros_like(hit), torch.zeros_like(hit)
        for j in range(BLOCK):
            risk[:, j], hits[:, j] = alive, alive & hit[:, j]
            alive = hits[:, j] & follows[:, j]
        return risk, hits

    def kept_text(self) -> torch.Tensor:
        return (self.drafts == self.text).long().cumprod(1).sum(1)


def walk(accepted: list[int], start: int) -> list[int]:
    """The anchors one chat visits: each round starts after the last one's kept drafts and its extra token."""
    visited, at = [], start
    while at < len(accepted):
        visited.append(at)
        at += accepted[at] + 1
    return visited


def product_limit(tally: np.ndarray) -> np.ndarray:
    """Mean kept drafts from [..., 16] totals, drafts judged and drafts kept a depth. Rounds may be cut before they fail."""
    seen, kept = tally[..., :BLOCK], tally[..., BLOCK:]
    return (kept / np.maximum(seen, 1)).cumprod(-1).sum(-1)


def average(tally: np.ndarray) -> np.ndarray:
    return tally[..., 0] / tally[..., 1]


def by_block(accepted: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """`rows` [n, k] summed over the rounds of the walks from every phase, one total a stretch of text.

    Walks from different phases reread the same text, so only whole stretches count as independent.
    """
    totals = np.zeros((len(accepted) // TEXT_BLOCK + 1, rows.shape[1]))
    for start in range(BLOCK + 1):
        for at in walk(accepted.tolist(), start):
            totals[at // TEXT_BLOCK] += rows[at]
    return totals


def spread(blocks: np.ndarray, estimate, draws: int = 2000) -> list[float]:
    """5 % and 95 % of `estimate` when the stretches of text are drawn again with replacement."""
    picks = np.random.default_rng(0).integers(0, len(blocks), (draws, len(blocks)))
    return np.quantile(estimate(blocks[picks].sum(1)), (0.05, 0.95)).round(3).tolist()


def summarize(trials: list[Trial]) -> dict:
    """Kept drafts a position, and (stride 1) a verify round, which is what the engine's mean_accept counts.

    per_round holds the drafts against the replayed target and cuts a round where that target leaves the text.
    per_round_text holds them against the text itself: no cuts, but every replay mismatch counts as a miss.
    """
    rows = [torch.cat(t.judged(), dim=1).double().numpy() for t in trials]
    total = sum(r.sum(0) for r in rows)
    out = {"per_position": round(float(product_limit(total)), 3),
           "slot_rates": (total[BLOCK:] / np.maximum(total[:BLOCK], 1)).round(3).tolist()}
    if any(t.stride != 1 for t in trials):
        return out
    greedy = [by_block(r[:, BLOCK:].sum(1).astype(int), r) for r in rows]
    kept = [t.kept_text().numpy() for t in trials]
    written = [by_block(k, np.stack((k, np.ones_like(k)), axis=1)) for k in kept]
    for key, blocks, estimate in (("per_round", greedy, product_limit), ("per_round_text", written, average)):
        whole = np.concatenate(blocks)
        out |= {key: round(float(estimate(whole.sum(0))), 3), key + "_90": spread(whole, estimate),
                key + "_by_sample": [round(float(estimate(b.sum(0))), 3) for b in blocks]}
    return out


def replays_of(cfg: argparse.Namespace, head: torch.Tensor) -> list[tuple[Replay, torch.Tensor]]:
    out = []
    for path in cfg.captures:
        replay = Replay.load(path, cfg.stride)
        best = torch.cat([F.linear(part, head).argmax(-1) for part in replay.final.split(256)])
        first = int(replay.anchors[0])
        agree = (best[first - 1 : -1] == replay.tokens[first:]).float().mean().item()
        log(f"{path.stem}: {len(replay.tokens) - first} written tokens, the replayed target's own choice for {agree:.3f}")
        out.append((replay, best))
    return out


def accept(cfg: argparse.Namespace) -> None:
    torch.set_num_threads(cfg.threads)
    target = Pack(cfg.target_pack, "rank{}.bnzw")
    head = target.tensor("head.weight").float()
    drafter = Drafter(Pack(cfg.drafter_pack, "rank{}.dspine2.bnzw"), target.tensor("embed.weight"), head)
    table, kept = forms(), {}
    with torch.inference_mode():
        replays = replays_of(cfg, head)
        for name in cfg.forms or table:
            for path, (replay, best) in zip(cfg.captures, replays):
                at = replay.anchors.unsqueeze(1) + torch.arange(BLOCK)
                kept[name, path.stem] = Trial(drafter.draft(replay, table[name]), best[at], replay.tokens[at + 1], cfg.stride)
                log(f"{name} {path.stem}: {summarize([kept[name, path.stem]])}")
    torch.save({key: vars(trial) for key, trial in kept.items()}, cfg.out)


def report(cfg: argparse.Namespace) -> None:
    """All trials of the given `accept` files, joined over the samples."""
    joined: dict[str, list[Trial]] = {}
    for path in cfg.trials:
        for (form, _sample), item in torch.load(path).items():
            joined.setdefault(form, []).append(Trial(**item))
    table = {form: summarize(trials) for form, trials in joined.items()}
    cfg.out.write_text(json.dumps(table, indent=1) + "\n")
    for form, row in table.items():
        log(f"{form}: {row}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--sample", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--golden-tools", type=Path, required=True)
    run.add_argument("--target-pack", type=Path, required=True)
    run.add_argument("--threads", type=int, default=8)
    run.set_defaults(run=capture)
    run = commands.add_parser("health")
    run.add_argument("--drafter-pack", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--threads", type=int, default=8)
    run.set_defaults(run=health)
    run = commands.add_parser("accept")
    run.add_argument("--captures", type=Path, nargs="+", required=True)
    run.add_argument("--drafter-pack", type=Path, required=True)
    run.add_argument("--target-pack", type=Path, required=True)
    run.add_argument("--forms", nargs="*", choices=sorted(forms()))
    run.add_argument("--stride", type=int, default=1)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--threads", type=int, default=8)
    run.set_defaults(run=accept)
    run = commands.add_parser("report")
    run.add_argument("--trials", type=Path, nargs="+", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(run=report)
    return parser.parse_args()


if __name__ == "__main__":
    options = parse_args()
    options.run(options)
