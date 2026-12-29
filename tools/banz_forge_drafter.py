#!/usr/bin/env python3
"""Facts of a drafter that fills a block of tokens in one pass, from its checkpoint folder into a target's model spec
(decode_loop.speculation.block_drafter), and what the core has for it.

    python3 -I tools/banz_forge_drafter.py DRAFTER_DIR --spec TARGET.json [--out SPEC.json]

Every key of the drafter's config is carried, held against the target, or refused; every tensor's shape follows from the
facts, none may be missing or left over. The judge names, a part of the draft turn, the core file that takes it with the
line that holds its limit, or BUILD. Only the header of the weights is read. Exit 1 while a problem or a gone line
stands. This file names no model.
"""
from __future__ import annotations

import argparse
import copy
import json
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parent.parent
Facts = Dict[str, Any]
# config key -> spec key; "a.b" is a key inside a block
CARRIED = {
    "num_hidden_layers": "num_layers", "num_attention_heads": "num_attention_heads",
    "num_key_value_heads": "num_key_value_heads", "head_dim": "head_dim", "intermediate_size": "dense_intermediate_size",
    "rms_norm_eps": "norm_eps", "rope_parameters.rope_theta": "rope_theta", "sliding_window": "sliding_window_size",
    "dflash_config.block_size": "block_size", "dflash_config.mask_token_id": "mask_token_id",
    "dflash_config.target_layer_ids": "target_layer_ids", "dflash_config.conv_kernel_size": "conv_taps",
    "dflash_config.conv_group_size": "conv_group", "dflash_config.selector_rank": "selector_rank",
    "dflash_config.selector_top_k": "selector_top_k",
}
# keys whose only value the draft turn is written for
FIXED = {"hidden_act": "silu", "attention_bias": False, "is_causal": False, "rope_parameters.rope_type": "default",
         "use_sliding_window": True, "tie_word_embeddings": False, "dtype": "bfloat16"}
# keys that must be the target's
SAME = {"hidden_size": "hidden_size", "vocab_size": "vocab_size", "num_target_layers": "num_hidden_layers"}
# keys with no part in the draft turn: labels, the target's own tokens and length, a cache flag of another library
UNUSED = {"architectures", "model_type", "bos_token_id", "eos_token_id", "pad_token_id", "max_position_embeddings", "use_cache"}
LISTS = {"layer_types", "max_window_layers"}  # held against the layer count


def flat(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in cfg.items():
        out.update({f"{key}.{k}": v for k, v in val.items()} if isinstance(val, dict) else {key: val})
    return out


def facts(cfg: Dict[str, Any]) -> Tuple[Facts, List[str]]:
    """The spec block, and a line for each key that is missing, has another value than the one built, or is unknown."""
    keys = flat(cfg)
    problems = [f"config key {k} is missing" for k in CARRIED if k not in keys]
    out = {spec: keys.get(k) for k, spec in CARRIED.items()}
    problems += [f"config key {k} is {keys[k]!r}, built for {v!r} only" for k, v in FIXED.items() if k in keys and keys[k] != v]
    layers = out["num_layers"]
    if keys.get("layer_types", ["sliding_attention"] * (layers or 0)) != ["sliding_attention"] * (layers or 0):
        problems.append("config key layer_types: every layer must be sliding_attention")
    if keys.get("max_window_layers", layers) != layers:
        problems.append("config key max_window_layers is not the layer count")
    known = set(CARRIED) | set(FIXED) | set(SAME) | UNUSED | LISTS
    return out, problems + [f"config key {k} is not known: read what it does first" for k in keys if k not in known]


def tensor_shapes(d: Facts, hidden: int, vocab: int) -> Dict[str, List[int]]:
    """Every tensor of the checkpoint. A convolution holds two sides (before and after its block) of `taps` kernels."""
    q, kv = d["num_attention_heads"] * d["head_dim"], d["num_key_value_heads"] * d["head_dim"]
    ffn, taps, rank = d["dense_intermediate_size"], d["conv_taps"], d["selector_rank"]
    out = {"fc.weight": [hidden, hidden * len(d["target_layer_ids"])], "hidden_norm.weight": [hidden], "norm.weight": [hidden],
           "candidate_selector.hidden_projection.weight": [rank, hidden],
           "candidate_selector.predecessor_codebook": [vocab, rank], "candidate_selector.successor_codebook": [vocab, rank]}
    for i in range(d["num_layers"]):
        p = f"layers.{i}."
        out.update({p + n: s for n, s in {
            "input_layernorm.weight": [hidden], "post_attention_layernorm.weight": [hidden],
            "self_attn.q_proj.weight": [q, hidden], "self_attn.k_proj.weight": [kv, hidden],
            "self_attn.v_proj.weight": [kv, hidden], "self_attn.o_proj.weight": [hidden, q],
            "self_attn.q_norm.weight": [d["head_dim"]], "self_attn.k_norm.weight": [d["head_dim"]],
            "mlp.gate_proj.weight": [ffn, hidden], "mlp.up_proj.weight": [ffn, hidden], "mlp.down_proj.weight": [hidden, ffn],
        }.items()})
        for conv in ("attention_conv", "mlp_conv"):
            out[f"{p}{conv}.base_kernel"] = [2, taps, hidden]
            out[f"{p}{conv}.kernel_projection.weight"] = [2 * taps * hidden // d["conv_group"], hidden]
    return out


def header(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        out = json.loads(f.read(size))
    out.pop("__metadata__", None)
    return out


def tensor_problems(want: Dict[str, List[int]], got: Dict[str, Any]) -> List[str]:
    out = [f"tensor {n} is missing" for n in want if n not in got]
    out += [f"tensor {n} is not known" for n in got if n not in want]
    out += [f"tensor {n} is {got[n]['dtype']} {got[n]['shape']}, the facts say BF16 {s}" for n, s in want.items()
            if n in got and (got[n]["shape"] != s or got[n]["dtype"] != "BF16")]
    return out


class Row(NamedTuple):
    part: str
    verdict: str  # HAS or BUILD
    number: str
    where: str
    why: str


class Part(NamedTuple):
    name: str
    file: str
    anchor: str  # the words of the line that holds the limit
    number: Callable[[Facts, int, int], str]
    fits: Callable[[Facts, int, int], bool]
    why: str


def split_of(vocab: int) -> Tuple[int, int]:
    """Columns a shard and shards of a head row for the pick kernel: whole blocks of 128, at most 65,536 a shard."""
    rows = -(-vocab // 128) * 128
    shards = -(-rows // 65536)
    return -(-rows // shards // 128) * 128, shards


PARTS = (
    Part("weights in FP8, one scale a 128 rows", "engine/include/banz/core/decoder/decoder_weights.hpp", "FP8_143 values with one FP32 scale a 128 rows",
         lambda d, h, v: f"rows {h}, {d['dense_intermediate_size']}", lambda d, h, v: h % 128 == 0 and d["dense_intermediate_size"] % 128 == 0, "every matrix has whole blocks of 128 rows"),
    Part("keys and values in 4 bit pages", "engine/include/banz/core/decoder/decoder_kv.hpp", "struct KvPlan",
         lambda d, h, v: f"{d['num_key_value_heads']} heads of {d['head_dim']}", lambda d, h, v: d["head_dim"] == 128, "a page is 128 rows of one head of 128"),
    Part("attention, the block sees itself", "engine/include/banz/core/attention/ring_attn_plan.hpp", "s.heads / s.kv_heads % kRingAttnBoxHeads == 0u",
         lambda d, h, v: f"{d['num_attention_heads']} over {d['num_key_value_heads']} heads, window {d['sliding_window_size']}",
         lambda d, h, v: d["num_attention_heads"] % (4 * d["num_key_value_heads"]) == 0, "a row reads up to the position its meta names, so each row of a block names the block's last"),
    Part("head norms with weights", "kernels/src/rms_norm_bf16.c", "float epsilon", lambda d, h, v: f"eps {d['norm_eps']}", lambda d, h, v: True, "weight and eps are arguments"),
    Part("rope in halves", "engine/include/banz/core/decoder/decoder_weights.hpp", "paired_values", lambda d, h, v: f"theta {d['rope_theta']}", lambda d, h, v: d["head_dim"] == 128, "theta is an argument; query and key rows and their norms' weights lie in the rope kernel's pairs"),
    Part("convolution over the block", "kernels/src/dflash2_conv_bf16.c", "D <= 0 || (D & 127) != 0", lambda d, h, v: f"width {h}, groups of {d['conv_group']}, {d['conv_taps']} rows",
         lambda d, h, v: h % 128 == 0 and d["conv_group"] == 16 and d["conv_taps"] == 2, "any whole number of 128 channels, groups of 16, 2 rows"),
    Part("best 16 of a head row", "kernels/src/banz_shard_top16_bf16.c", "chunk > 65536", lambda d, h, v: f"{v} words in {split_of(v)[1]} shards of {split_of(v)[0]}",
         lambda d, h, v: d["selector_top_k"] == 16, "shards of at most 65,536 words, k is 16"),
    Part("walk over the pair scores", "kernels/src/banz_df2_topk_merge_sel_bf16.c", "rank % 128 == 0", lambda d, h, v: f"rank {d['selector_rank']}, {d['block_size'] - 1} drafts",
         lambda d, h, v: d["selector_rank"] % 128 == 0, "tables of the whole vocabulary in BF16"),
    Part("accept, take back, counts, frames", "engine/include/banz/core/serve/spec_decoder.hpp", "class DraftSource", lambda d, h, v: f"{d['block_size'] - 1} drafts", lambda d, h, v: d["block_size"] <= 16, "the core's draft hook"),
    Part("rows a chat count", "engine/include/banz/core/serve/draft_rows.hpp", "kMostRows  = 16u", lambda d, h, v: f"{d['block_size']} rows", lambda d, h, v: d["block_size"] <= 16, "BANZ_CORE_DRAFT_ROWS"),
    Part("draft turn on the row decoder", "engine/include/banz/core/decoder/block_drafter_rank.hpp", "class BlockDrafterRank", lambda d, h, v: f"{d['num_layers']} layers", lambda d, h, v: True, "graph, launches and rings of the drafter"),
)


def judge(d: Facts, hidden: int, vocab: int) -> List[Row]:
    rows = []
    for p in PARTS:
        path = ROOT / p.file
        there, line = path.is_file(), 0
        if there:
            text = path.read_text(encoding="utf-8").splitlines()
            line = next((i for i, t in enumerate(text, 1) if p.anchor in t), 0)
        why = p.why if line else "the file is not there" if not there else "the limit's line is gone"
        ok = line > 0 and p.fits(d, hidden, vocab)
        rows.append(Row(p.name, "HAS" if ok else "BUILD", p.number(d, hidden, vocab), f"{p.file}:{line}", why))
    return rows


def spec_with_drafter(target: Dict[str, Any], folder: Path) -> Tuple[Dict[str, Any], List[str]]:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    d, problems = facts(cfg)
    if any(v is None for v in d.values()):
        return target, problems
    arch = target["architecture"]
    problems += [f"config key {k} is {cfg.get(k)}, the target has {arch[t]}" for k, t in SAME.items() if cfg.get(k) != arch[t]]
    if d["num_attention_heads"] % (4 * d["num_key_value_heads"]):
        problems.append("config key num_key_value_heads: whole groups of 4 query heads a key/value head are built")
    if d["target_layer_ids"] != sorted(set(d["target_layer_ids"])) or d["target_layer_ids"][-1] >= arch["num_hidden_layers"]:
        problems.append("config key target_layer_ids: not layers of the target in rising order")
    if d["selector_top_k"] != 16:
        problems.append("config key selector_top_k: the pick kernel keeps the best 16")
    problems += tensor_problems(tensor_shapes(d, arch["hidden_size"], arch["vocab_size"]), header(folder / "model.safetensors"))
    spec = copy.deepcopy(target)
    spec["decode_loop"].setdefault("speculation", {})["block_drafter"] = d
    return spec, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("drafter", type=Path)
    ap.add_argument("--spec", type=Path, required=True, help="the target's model spec")
    ap.add_argument("--out", type=Path, help="write the spec with the drafter here")
    args = ap.parse_args()
    target = json.loads(args.spec.read_text(encoding="utf-8"))
    spec, problems = spec_with_drafter(target, args.drafter)
    print("\n".join(["PROBLEM " + p for p in problems] or ["every config key and tensor accounted for"]))
    d = (spec["decode_loop"].get("speculation") or {}).get("block_drafter")
    if d is None:
        return 1
    print(json.dumps(d))
    for r in judge(d, target["architecture"]["hidden_size"], target["architecture"]["vocab_size"]):
        print(f"{r.verdict:5s} | {r.part} | {r.number} | {r.where} | {r.why}")
    if args.out and not problems:
        args.out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
