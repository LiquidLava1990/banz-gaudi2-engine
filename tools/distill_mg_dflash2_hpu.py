#!/usr/bin/env python3
"""Offline CE distillation from target taps and teacher tokens. No model downloads."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import adapt_mg_dflash2_proj as a
from banz_forge_drafter import facts as forge_facts

TARGET = a.PACKS / "muse_glimmer_abl_fp8_per_nblk128_tp1"


def load_facts(src, path):
    if path is None:
        path = Path(src.manifest["model_source"]) / "config.json"
    a.check(path.is_file(), f"need --facts pointing to drafter config, spec or block facts: {path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    if "decode_loop" in d:
        d = d["decode_loop"]["speculation"]["block_drafter"]
    elif "dflash_config" in d:
        d, problems = forge_facts(d)
        a.check(not any("missing" in x or "built for" in x for x in problems), str(problems))
    for key, value in src.facts.items():
        if key == "target_layer_ids":
            ids = d[key]
            a.check(len(ids) == len(value) and sorted(set(ids)) == ids and min(ids) >= 0,
                    "invalid fc tap order/count")
        else:
            a.check(d[key] == value, f"facts mismatch: {key}")
    a.check(2 <= d["block_size"] <= d["sliding_window_size"] and
            0 <= d["mask_token_id"] < src.manifest["config"]["vocab_size"] and
            d["norm_eps"] > 0 and d["rope_theta"] > 0, "invalid drafter runtime facts")
    return d


def examples(path, src, d):
    with np.load(path, allow_pickle=False) as z:
        tokens, taps, ids = z["tokens"], z["taps"], z["target_layer_ids"]
    a.check(ids.tolist() == d["target_layer_ids"], "wrong target tap order")
    a.check(tokens.ndim == 2 and tokens.shape[1] == d["block_size"] and len(tokens)
            and tokens.dtype.kind in "iu" and tokens.min() >= 0
            and tokens.max() < src.manifest["config"]["vocab_size"], "invalid token blocks")
    a.check(taps.ndim == 3 and taps.shape[0] == len(tokens) and taps.shape[1] > 0
            and taps.shape[2] == src.shape("fc.weight")[1] and taps.dtype.kind == "f"
            and np.isfinite(taps).all(), "need finite float taps [N,context,fc_input]")
    return torch.from_numpy(taps), torch.from_numpy(tokens.astype(np.int64))


def find_weight(target, suffix):
    found = [k for k in target.entries if k == suffix or k.endswith("." + suffix)]
    a.check(len(found) == 1, f"expected one {suffix}, got {found}")
    return found[0]


def rms(x, weight, eps):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def conv(x, base, delta, side, group):
    b, t, h = x.shape
    d = delta.reshape(b, t, 2, 2, h // group)[:, :, side]
    d = d.unsqueeze(-1).expand(-1, -1, -1, -1, group).reshape(b, t, 2, h)
    kernel = base[side] + d
    prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
    return kernel[:, :, 0] * x + kernel[:, :, 1] * prev


class Drafter(nn.Module):
    """Teacher-forced block logits with frozen target embedding and output head."""

    def __init__(self, src, target, facts, context, device, rank):
        super().__init__()
        self.d = d = facts
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.w = {}
        self.adapters = nn.ParameterDict()
        self.names = {}
        self.gain = 1.0 / math.sqrt(rank)
        for name in src.entries:
            if name.endswith("_scale_inv") or name.startswith("candidate_selector."):
                continue
            w = src.tensor(name, self.dtype).to(device)
            self.w[name] = w
            if name.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight", "fc.weight")):
                key = name.replace(".", "_")
                self.names[name] = key
                left = torch.empty(rank, w.shape[1]).normal_(std=w.shape[1] ** -0.5)
                self.adapters[key + "_a"] = nn.Parameter(left.to(device))
                self.adapters[key + "_b"] = nn.Parameter(torch.zeros(w.shape[0], rank, device=device))
        cfg = src.manifest["config"]
        for key in ("embed_tokens.weight", "lm_head.weight"):
            name = find_weight(target, key)
            a.check(target.shape(name) == [cfg["vocab_size"], cfg["hidden_size"]], f"bad {name}")
            self.w[key] = target.tensor(name, self.dtype).to(device)
        # The anchor is not committed. A common shift of every RoPE position cancels.
        self.keep = min(context, d["sliding_window_size"] - d["block_size"])
        half = d["head_dim"] // 2
        pos = torch.arange(self.keep + d["block_size"], dtype=torch.float64)
        theta = d["rope_theta"] ** (-torch.arange(half, dtype=torch.float64) / half)
        angles = (pos[:, None] * theta)[None, :, None, :]
        self.cos, self.sin = (f(angles).float().to(device) for f in (torch.cos, torch.sin))

    def linear(self, x, name):
        y = F.linear(x, self.w[name])
        if name in self.names:
            key = self.names[name]
            low = F.linear(x, self.adapters[key + "_a"].to(x.dtype))
            y = y + F.linear(low, self.adapters[key + "_b"].to(x.dtype)) * self.gain
        return y

    def rope(self, x):
        lo, hi = x.float().chunk(2, -1)
        c, s = self.cos[:, -x.size(1):], self.sin[:, -x.size(1):]
        return torch.cat((lo*c - hi*s, hi*c + lo*s), dim=-1).to(x.dtype)

    def attention(self, x, context, prefix):
        d, p = self.d, prefix + "self_attn."
        dim, heads, kv = d["head_dim"], d["num_attention_heads"], d["num_key_value_heads"]
        both = torch.cat((context, x), dim=1)

        def heads_of(z, letter, count):
            out = self.linear(z, p + letter + "_proj.weight").reshape(*z.shape[:2], count, dim)
            if letter != "v":
                out = self.rope(rms(out, self.w[p + letter + "_norm.weight"], d["norm_eps"]))
            return out.transpose(1, 2)

        q = heads_of(x, "q", heads)
        k = heads_of(both, "k", kv).repeat_interleave(heads // kv, dim=1)
        v = heads_of(both, "v", kv).repeat_interleave(heads // kv, dim=1)
        scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(dim)
        y = scores.softmax(-1).to(v.dtype) @ v
        return self.linear(y.transpose(1, 2).reshape(*x.shape[:2], heads*dim), p + "o_proj.weight")

    def forward(self, taps, tokens):
        d, eps = self.d, self.d["norm_eps"]
        ctx = self.linear(taps[:, taps.size(1)-self.keep:], "fc.weight")
        ctx = rms(ctx, self.w["hidden_norm.weight"], eps)
        ids = torch.cat((tokens[:, :1], torch.full_like(tokens[:, 1:], d["mask_token_id"])), 1)
        x = F.embedding(ids, self.w["embed_tokens.weight"])
        for i in range(d["num_layers"]):
            p = f"layers.{i}."
            for branch, norm in (("attention", "input_layernorm"), ("mlp", "post_attention_layernorm")):
                h = rms(x, self.w[p + norm + ".weight"], eps)
                key = p + branch + "_conv."
                base = self.w[key + "base_kernel"]
                delta = self.linear(h, key + "kernel_projection.weight")
                y = conv(h, base, delta, 0, d["conv_group"])
                if branch == "attention":
                    y = self.attention(y, ctx, p)
                else:
                    gate = self.linear(y, p + "mlp.gate_proj.weight")
                    up = self.linear(y, p + "mlp.up_proj.weight")
                    y = self.linear(F.silu(gate) * up, p + "mlp.down_proj.weight")
                x = x + conv(y, base, delta, 1, d["conv_group"])
        h = rms(x[:, 1:], self.w["norm.weight"], eps)
        return F.linear(h, self.w["lm_head.weight"]).float()

    @torch.no_grad()
    def merged(self, src):
        for name, key in self.names.items():
            left = self.adapters[key + "_a"].cpu()
            right = self.adapters[key + "_b"].cpu()
            # Use original FP32 dequantization, avoiding an extra BF16 round.
            yield name, src.tensor(name).addmm_(right, left, alpha=self.gain)


def setup_device(device):
    if device == "cpu":
        return lambda: None
    import habana_frameworks.torch.core as htcore
    a.check(torch.hpu.is_available() and torch.hpu.device_count() == 1,
            "expose exactly one Gaudi module to this process")
    if os.environ.get("PT_HPU_LAZY_MODE", "1") == "1":
        return htcore.mark_step
    return lambda: None


def train(args):
    a.check(args.max_minutes > 0 and math.isfinite(args.max_minutes) and args.steps > 0
            and args.rank > 0 and args.batch > 0 and math.isfinite(args.lr) and args.lr > 0,
            "invalid training limits")
    a.check(not args.out.exists(), f"output already exists: {args.out}")
    mark = setup_device(args.device)
    torch.manual_seed(args.seed)
    src = a.Pack(args.pack)
    d = load_facts(src, args.facts)
    taps, tokens = examples(args.data, src, d)
    target = a.Pack(args.target, drafter=False)
    model = Drafter(src, target, d, taps.shape[1], args.device, args.rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=False)
    start = time.monotonic()
    deadline = start + 60 * args.max_minutes
    step = 0
    while step < args.steps and time.monotonic() < deadline:
        ix = torch.randint(len(tokens), (args.batch,))
        batch = tokens[ix].to(args.device)
        x = taps[ix].to(device=args.device, dtype=model.dtype)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, batch)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        mark()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        optimizer.step()
        mark()
        if args.device == "hpu":
            torch.hpu.synchronize()
        value = loss.detach().item()
        a.check(math.isfinite(value), "nonfinite CE loss")
        step += 1
        if step == 1 or step % 25 == 0:
            print(f"step={step} ce={value:.6f}", flush=True)
    a.check(step > 0, "no optimization step completed")
    info = dict(mode="offline_ce_lora", steps=step, last_ce=value, rank=args.rank, lr=args.lr,
                train_seconds=round(time.monotonic()-start, 3), target_layer_ids=d["target_layer_ids"],
                target_toc_crc32=target.report["toc_crc32"], seed=args.seed)
    a.publish(src, args.out, model.merged(src), info)
    print(f"TRAIN_OK steps={step} last_ce={value:.6f}")
    return model


def self_test():
    from test_w46_dflash2_adapt import fixture, check_logits
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=HERE, prefix="w46-ce-") as temp:
        root = Path(temp)
        fixture(root)
        check_logits(root)
        args = parse(["--device", "cpu", "--pack", str(root / "draft"), "--target", str(root / "target"),
                      "--facts", str(root / "facts.json"), "--data", str(root / "train.npz"),
                      "--out", str(root / "trained"), "--steps", "3", "--rank", "4",
                      "--batch", "2", "--lr", "0.01"])
        train(args)
        result = a.Pack(args.out)
        changed = result.manifest["adaptation"]["changed"]
        a.check("fc.weight" in changed and all(any(n.startswith(f"layers.{i}.") for n in changed)
                                               for i in range(5)), "missing LoRA changes")
    print("SELF_TEST_OK reference_logits=matched layers=5 crc32=full")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--pack", type=Path, default=a.DRAFT)
    p.add_argument("--target", type=Path, default=TARGET)
    p.add_argument("--facts", type=Path, help="drafter config.json, forge spec or block facts")
    p.add_argument("--data", type=Path, help="NPZ containing taps, tokens and target_layer_ids")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cpu", "hpu"], default="hpu")
    p.add_argument("--max-minutes", type=float, default=20)
    p.add_argument("--steps", type=int, default=1000000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=46)
    args = p.parse_args(argv)
    if not args.self_test and (args.out is None or args.data is None):
        p.error("--out and --data are required for training")
    return args


if __name__ == "__main__":
    options = parse()
    if options.self_test:
        self_test()
    else:
        train(options)
