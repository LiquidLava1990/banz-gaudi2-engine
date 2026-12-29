#!/usr/bin/env python3
"""Fit a new model onto the common core: read config.json and the weight index of a checkpoint already on disk (no
download), write the model spec (banz_forge.build_model_spec, reused), and print for every job of a step and of a
prompt whether the core part exists, exists but needs numbers from the spec, or is missing (file:line, size), plus a
card memory plan for 1, 2, 4 and 8 cards. With --against SPEC every difference to a shipped spec is listed with its
reason from tools/forge_fit_jobs.json; one without a reason is UNEXPLAINED and the exit code is 1.

    python3 -E -s tools/banz_forge_fit.py MODEL_DIR [--out spec.json] [--against models/x.json] [--json]

Model facts come from the checkpoint and the spec only: this file names no model.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
JOBS_PATH = TOOLS_DIR / "forge_fit_jobs.json"
CARD_COUNTS = (1, 2, 4, 8)
CHAT_COUNTS = (1, 2, 4, 8, 12, 16)  # the owner's law counts
CARD_GIB = 96.0          # Gaudi 2 card memory (hl-smi 98,304 MiB)
RESERVE_GIB = 8.0        # code, chains, scratch: E, the forge's 88 GiB fit line (banz_forge.py compute_fp4_weight_plan)
KV_SCALE_DEFAULT = "bf16"  # engine/src/layer_graph.cpp:1311, models/schema.json:410: the parser's default
FLOOR_TOKENS = {4: 1638400}  # owner floor, engine/include/banz/core/kv_card_bytes.hpp kOwnerFloors
Q4_BITS = 4.25           # 4 bit values plus one 8 bit scale per 32
GIB = float(1 << 30)
MISSING = object()


def load_forge() -> Any:
    """banz_forge imports its layouts module by bare name, so the tools folder must be on the path (also under -I)."""
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import banz_forge  # noqa: E402
    return banz_forge


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}; give a checkpoint folder holding config.json") from exc


GEN_IDS = (("bos_token_id", "bos_token_id"), ("eos_token_id", "eos_token_ids"), ("pad_token_id", "pad_token_id"))


def apply_generation_config(spec: Dict[str, Any], model_dir: Path) -> List[str]:
    """Start, stop and pad ids from generation_config.json when the checkpoint has one (config.json may hold only one
    stop id); returns the spec paths it changed."""
    path = model_dir / "generation_config.json"
    if not path.is_file():
        return []
    gen = read_json(path)
    arch = spec.setdefault("architecture", {})
    filled: List[str] = []
    for src, dst in GEN_IDS:
        val = gen.get(src)
        if val is None:
            continue
        val = [int(v) for v in val] if dst == "eos_token_ids" and isinstance(val, list) else (
            [int(val)] if dst == "eos_token_ids" else int(val))
        if arch.get(dst) != val:
            arch[dst] = val
            filled.append(f"architecture.{dst}")
    return filled


def get_path(obj: Any, dotted: str) -> Any:
    """Value at a dotted path, MISSING when any step is absent."""
    cur = obj
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return MISSING
        cur = cur[key]
    return cur


def spec_int(spec: Dict[str, Any], dotted: str, default: int) -> int:
    """Whole number at a dotted path, `default` when absent or null."""
    val = get_path(spec, dotted)
    return default if val is MISSING or val is None else int(val)


def spec_list(spec: Dict[str, Any], dotted: str) -> List[Any]:
    """List at a dotted path, empty when absent or not a list."""
    val = get_path(spec, dotted)
    return val if isinstance(val, list) else []


def safetensors_header(path: Path) -> Dict[str, Any]:
    """The JSON header of one safetensors file: the first 8 bytes give its length; only the header is read."""
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: shorter than a safetensors header")
        (size,) = struct.unpack("<Q", raw)
        if size <= 0 or size > 256 << 20:
            raise ValueError(f"{path}: header length {size} out of range")
        return json.loads(fh.read(size))


def tensor_table(model_dir: Path, index: Dict[str, Any]) -> Optional[List[Tuple[str, str, List[int], int]]]:
    """(name, dtype, shape, bytes) of every tensor from the shard headers, None when a shard is not on disk."""
    shards = sorted(set((index.get("weight_map") or {}).values()))
    rows: List[Tuple[str, str, List[int], int]] = []
    for shard in shards:
        path = model_dir / shard
        if not path.is_file():
            return None
        for name, meta in safetensors_header(path).items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            begin, end = meta.get("data_offsets", [0, 0])
            rows.append((name, str(meta.get("dtype", "")), list(meta.get("shape", [])), int(end) - int(begin)))
    return rows


def classify(name: str, nbytes: int, classes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    for cls in classes:
        limit = cls.get("max_bytes")
        if limit is not None and nbytes <= int(limit):
            return cls
        if cls.get("pattern") and re.search(cls["pattern"], name):
            return cls
    return classes[-1]


PACKED_DTYPES = ("I8", "U8", "F4", "F4_E2M1")


def is_scale_name(name: str) -> bool:
    return name.endswith((".scale", ".scale_inv", "_scale", "_scale_inv", ".weight_scale_inv"))


def card_bytes_of(name: str, dtype: str, shape: Sequence[int], nbytes: int, place: str, q4_from_wide: bool) -> float:
    """Card bytes of one tensor. Experts stored wider than 4 bits become Q4 (4.25 bits a value, scales included);
    experts stored packed already keep their stored bytes, scales too."""
    if place != "experts" or not q4_from_wide:
        return float(nbytes)
    if is_scale_name(name):
        return 0.0
    elems = 1
    for dim in shape:
        elems *= int(dim)
    return elems * Q4_BITS / 8.0


def load_pack() -> Any:
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    return importlib.import_module("banz_pack")  # needs numpy; only the dense FP8 views, never the spec writer


def dense_fp8_bytes(name: str, dtype: str, shape: Sequence[int], nbytes: int, rule: str) -> float:
    """Card bytes of a dense tensor packed to FP8 with one fp32 scale a 128 x 128 block (banz_pack.py
    quantize_bf16_to_g2_fp8_143_block128). rule "pack": only what banz_pack.py --quant-dense-fp8 takes today
    (is_dense_fp8_eligible); rule "all": every 2D BF16 projection of the dense layers."""
    pack = load_pack()
    dims = [int(d) for d in shape]
    if rule == "pack":
        take = pack.is_dense_fp8_eligible(name, dtype, dims, set())
    else:
        take = dtype == "BF16" and len(dims) == 2 and min(dims) >= pack.DENSE_FP8_MIN_DIM
    if not take:
        return float(nbytes)
    blk = pack.DENSE_FP8_BLOCK
    return float(dims[0] * dims[1] + -(-dims[0] // blk) * -(-dims[1] // blk) * 4)


def weight_classes_sum(rows: Sequence[Tuple[str, str, List[int], int]], classes: Sequence[Dict[str, Any]],
                       q4: bool, dense_fp8: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    tagged = [(row, classify(row[0], row[3], classes)) for row in rows]
    packed = any(cls["place"] == "experts" and row[1] in PACKED_DTYPES for row, cls in tagged)
    out: Dict[str, Dict[str, float]] = {}
    for (name, dtype, shape, nbytes), cls in tagged:
        slot = out.setdefault(cls["name"], {"place": cls["place"], "stored": 0.0, "card": 0.0, "tensors": 0})
        slot["stored"] += nbytes
        if dense_fp8 and cls["name"] == "dense layers":
            slot["card"] += dense_fp8_bytes(name, dtype, shape, nbytes, dense_fp8)
        else:
            slot["card"] += card_bytes_of(name, dtype, shape, nbytes, cls["place"], q4 and not packed)
        slot["tensors"] += 1
    return out


def tensor_rows_from_spec(spec: Dict[str, Any]) -> Optional[List[Tuple[str, str, List[int], int]]]:
    """BF16 tensor rows of a dense attention model from its spec shapes (E: no shard on disk; the output gate counted
    as a second query width, the packed layout). None for experts or recurrent layers, whose shapes this does not know."""
    if get_path(spec, "dimensions.ffn.moe.enabled") is True or get_path(spec, "dimensions.recurrent.enabled") is True:
        return None
    hid = spec_int(spec, "architecture.hidden_size", 0)
    heads = spec_int(spec, "dimensions.attention.num_attention_heads", 0)
    kv = spec_int(spec, "dimensions.attention.num_key_value_heads", 0)
    hd = spec_int(spec, "dimensions.attention.head_dim", 0)
    ffn = spec_int(spec, "dimensions.ffn.dense_intermediate_size", 0)
    vocab = spec_int(spec, "architecture.vocab_size", 0)
    layers = spec_int(spec, "architecture.num_hidden_layers", 0)
    if 0 in (hid, heads, kv, hd, ffn, vocab, layers):
        return None
    q_rows = heads * hd * (2 if get_path(spec, "dimensions.attention.attention_output_gate") is True else 1)
    shapes = {"self_attn.q_proj.weight": [q_rows, hid], "self_attn.k_proj.weight": [kv * hd, hid],
              "self_attn.v_proj.weight": [kv * hd, hid], "self_attn.o_proj.weight": [hid, heads * hd],
              "mlp.gate_proj.weight": [ffn, hid], "mlp.up_proj.weight": [ffn, hid], "mlp.down_proj.weight": [hid, ffn],
              "input_layernorm.weight": [hid], "post_attention_layernorm.weight": [hid]}
    rows = [(f"model.layers.{i}.{n}", "BF16", s, 2 * _elems(s)) for i in range(layers) for n, s in shapes.items()]
    rows.append(("model.embed_tokens.weight", "BF16", [vocab, hid], 2 * vocab * hid))
    rows.append(("model.norm.weight", "BF16", [hid], 2 * hid))
    if get_path(spec, "architecture.tie_word_embeddings") is not True:
        rows.append(("lm_head.weight", "BF16", [vocab, hid], 2 * vocab * hid))
    return rows


def _elems(shape: Sequence[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def kv_token_bytes(spec: Dict[str, Any]) -> Tuple[int, str]:
    """KV bytes a token as the core counts them (engine/include/banz/core/kv_token_bytes.hpp:53): K and V of every
    attention layer, KV heads times head width in kv_cache.dtype, plus group scales."""
    dtype = str(get_path(spec, "kv_cache.dtype") or "")
    scale_dtype = get_path(spec, "kv_cache.scale_dtype")
    scale_dtype = KV_SCALE_DEFAULT if scale_dtype is MISSING or not scale_dtype else str(scale_dtype)
    scale = {"fp32": 4, "bf16": 2}.get(scale_dtype, 0)
    match = re.fullmatch(r"int4_symmetric_group(\d+)", dtype)
    bits, group = (4, int(match.group(1))) if match else (16 if dtype == "bf16" else 8 if dtype.startswith("fp8") else 0, 0)
    heads = int(get_path(spec, "dimensions.attention.num_key_value_heads") or 0)
    width = int(get_path(spec, "dimensions.attention.head_dim") or 0)
    layers = len(get_path(spec, "layer_schedule.attention_layers") or [])
    if bits == 0 or heads * width == 0 or layers == 0:
        return 0, f"kv bytes unknown (dtype {dtype!r}, {heads} heads x {width}, {layers} layers)"
    values = heads * width
    per_layer = values * bits // 8 + (values // group * scale if group else 0)
    note = f" scales {scale_dtype}"
    return 2 * layers * per_layer, f"{layers} layers x {heads} heads x {width} at {dtype}{note}"


def kv_chat_bytes(spec: Dict[str, Any], context: int, rows_a_step: int = 1) -> int:
    """KV bytes of one chat of `context` tokens on all cards, as the core counts them (kv_window_bytes.hpp
    kv_window_chat_bytes): full layers keep every token; each window layer (layer_schedule.sliding_attention_layers)
    holds a whole ring of window + rows_a_step - 1 rows in pages of kv_cache.block_tokens (window_ring.hpp)."""
    per_token = kv_token_bytes(spec)[0]
    layers = len(spec_list(spec, "layer_schedule.attention_layers"))
    if per_token == 0 or layers == 0:
        return 0
    window = spec_int(spec, "dimensions.attention.sliding_window_size", 0)
    win_layers = len(spec_list(spec, "layer_schedule.sliding_attention_layers")) if window > 0 else 0
    page = max(spec_int(spec, "kv_cache.block_tokens", 128), 1)
    ring = -(-(window + max(rows_a_step, 1) - 1) // page) * page if win_layers else 0
    per_layer = per_token // layers
    return per_layer * ((layers - win_layers) * context + win_layers * ring)


def chat_context_table(spec: Dict[str, Any], room: float, cards: int) -> List[Dict[str, Any]]:
    """For 1, 2, 4, 8, 12 and 16 chats of equal length: the longest chat that fits `room` bytes a card, with and
    without the window saving, and the tokens a card then holds. Heads split over cards as kv_card_share."""
    heads = spec_int(spec, "dimensions.attention.num_key_value_heads", 1)
    share = kv_card_share(1, heads, cards)
    per_token = kv_token_bytes(spec)[0] * share
    rows: List[Dict[str, Any]] = []
    for chats in CHAT_COUNTS:
        budget = room / chats
        rows.append({"chats": chats, "max_context": _longest_chat(spec, budget, share),
                     "max_context_no_window": int(budget // per_token) if per_token > 0 else 0})
        rows[-1]["tokens_card"] = chats * rows[-1]["max_context"]
    return rows


def _longest_chat(spec: Dict[str, Any], budget: float, share: float) -> int:
    """Largest context t with kv_chat_bytes(t) x share <= budget (bytes grow with t, so a doubling then halving search)."""
    def fits(t: int) -> bool:
        return kv_chat_bytes(spec, t) * share <= budget
    if kv_token_bytes(spec)[0] == 0 or not fits(1):
        return 0
    hi = 1
    while fits(hi * 2) and hi < (1 << 40):
        hi *= 2
    lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def kv_pool_bytes(spec: Dict[str, Any]) -> Optional[Tuple[float, float, str]]:
    """Bytes a token and fixed bytes a chat from a layouts doc kv_pools block (compressed latent models, whose KV the
    core formula does not know): pools with bytes_per_entry x entries_per_token, rings with layers x slots x
    bytes_per_slot. None when the spec has no such block. E: copied on every card (sequence sharding not applied)."""
    pools = next((v for k, v in leaves_dicts(spec) if k.endswith("kv_pools")), None)
    if not isinstance(pools, dict):
        return None
    per_token = fixed = 0.0
    for pool in (p for p in pools.values() if isinstance(p, dict)):
        per_token += float(pool.get("bytes_per_entry") or 0) * float(pool.get("entries_per_token") or 0)
        if pool.get("slots_per_sequence"):
            fixed += float(pool.get("layers") or 0) * float(pool["slots_per_sequence"]) * float(pool.get("bytes_per_slot") or 0)
    return per_token, fixed, f"layouts kv_pools: {per_token:.0f} B a token, {fixed / (1 << 20):.2f} MiB a chat of rings (E)"


def leaves_dicts(obj: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """(dotted path, value) of every dict inside obj, outermost first."""
    out: List[Tuple[str, Any]] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(val, dict):
                out.append((path, val))
                out.extend(leaves_dicts(val, path))
    return out


def kv_card_share(per_token: int, heads: int, cards: int) -> float:
    """One card's share (kv_card_bytes.hpp:39): heads split over the cards, one copy a card when heads <= cards."""
    heads = max(heads, 1)
    per_card_heads = 1 if heads <= cards else -(-heads // cards)
    return per_token * per_card_heads / heads


def memory_plan(spec: Dict[str, Any], weights: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
    per_token, kv_note = kv_token_bytes(spec)
    heads = int(get_path(spec, "dimensions.attention.num_key_value_heads") or 1)
    plan: List[Dict[str, Any]] = []
    for cards in CARD_COUNTS:
        card = 0.0
        for slot in weights.values():
            card += {"host": 0.0, "copy": slot["card"]}.get(slot["place"], slot["card"] / cards)
        room = (CARD_GIB - RESERVE_GIB) * GIB - card
        kv_tok = kv_card_share(per_token, heads, cards)
        floor = FLOOR_TOKENS.get(cards, 0)
        row = {"cards": cards, "weights_gib": card / GIB, "kv_bytes_per_token_card": kv_tok, "floor_tokens": floor,
               "floor_gib": floor * kv_tok / GIB, "room_gib": room / GIB,
               "max_tokens": int(room // kv_tok) if kv_tok > 0 and room > 0 else 0, "kv_note": kv_note}
        row["fits"] = room > 0 and (floor == 0 or row["floor_gib"] * GIB <= room)
        add_pool_view(row, kv_pool_bytes(spec), room, floor)
        row["chats"] = chat_context_table(spec, room, cards) if room > 0 else []
        plan.append(row)
    return plan


def add_pool_view(row: Dict[str, Any], pools: Optional[Tuple[float, float, str]], room: float, floor: int) -> None:
    """Second KV view from the layouts kv_pools block, when the spec has one (16 chats of rings counted)."""
    if pools is None or pools[0] <= 0:
        return
    per_token, fixed, note = pools
    usable = room - 16 * fixed
    row["pool_view"] = {"note": note, "floor_gib": floor * per_token / GIB,
                        "max_tokens": int(usable // per_token) if usable > 0 else 0,
                        "fits": usable > 0 and floor * per_token <= usable}


def find_anchor(rel: str, anchor: str) -> Tuple[Optional[int], str]:
    """Line of `anchor` in REPO_ROOT/rel; line 1 for an empty anchor; None when the file or anchor is gone."""
    path = REPO_ROOT / rel
    if not path.is_file():
        return None, f"{rel}: file not in this tree"
    if not anchor:
        return 1, f"{rel}:1"
    for num, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if anchor in line:
            return num, f"{rel}:{num}"
    return None, f"{rel}: anchor {anchor!r} gone"


def job_applies(job: Dict[str, Any], spec: Dict[str, Any]) -> bool:
    cond = job.get("when")
    if not cond:
        return True
    val = get_path(spec, cond["path"])
    if val is MISSING:
        return False
    if cond.get("truthy"):
        return bool(val)
    items = val if isinstance(val, list) else [val]
    return any(cond["match"] in str(item) for item in items)


def job_parts(job: Dict[str, Any], variant: Any) -> Tuple[List[str], List[str]]:
    """file:line of the parts serving this variant, and the parts that are gone."""
    found: List[str] = []
    gone: List[str] = []
    for part in job.get("parts", []):
        if part.get("for") and variant not in part["for"]:
            continue
        line, where = find_anchor(part["file"], part.get("anchor", ""))
        tag = "model kernel, reuse" if part.get("kind") == "model kernel" else "core"
        (found if line else gone).append(f"{where} [{tag}]")
    return found, gone


def judge_job(job: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    vpath = (job.get("variant") or {}).get("path")
    variant = get_path(spec, vpath) if vpath else None
    found, gone = job_parts(job, variant)
    covered = not vpath or variant in job["variant"]["covered"]
    numbers = {p: get_path(spec, p) for p in job.get("numbers", [])}
    unknown = [p for p, v in numbers.items() if v is MISSING or v is None]
    row = {"job": job["job"], "phase": job["phase"], "parts": found, "gone": gone, "variant": variant,
           "numbers": {p: (None if v is MISSING else v) for p, v in numbers.items()}, "unknown_numbers": unknown}
    if gone or not covered or not found:
        miss = job.get("missing") or {}
        row.update(status="missing", size_lines=miss.get("lines"), what=miss.get("what", "no part"),
                   twin=miss.get("twin", ""))
    else:
        row["status"] = "needs numbers" if numbers else "exists"
    return row


def leaves(obj: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(obj, dict) and obj:
        out: Dict[str, Any] = {}
        for key, val in obj.items():
            out.update(leaves(val, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: obj}


def explain_for(path: str, rules: Sequence[Dict[str, Any]]) -> Optional[str]:
    for rule in rules:
        if rule.get("path") == path:
            return rule["why"]
    for rule in rules:
        pre = rule.get("prefix")
        if pre and (path == pre or path.startswith(pre + ".")):
            return rule["why"]
    return None


def moved_from(path: str, value: Any, derived_leaves: Dict[str, Any]) -> Optional[str]:
    """A shipped-only leaf whose value the derived spec holds under the same last key elsewhere."""
    last = path.rsplit(".", 1)[-1]
    if isinstance(value, bool) or value is None:
        return None  # a true or false under the same key name elsewhere is chance, not the same fact
    for other, val in derived_leaves.items():
        if other != path and other.rsplit(".", 1)[-1] == last and val == value:
            return f"same value, derived at {other} (the forge keeps it in the layouts doc; the engine reads it here)"
    return None


def spec_diff(derived: Dict[str, Any], shipped: Dict[str, Any], rules: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every leaf that differs, is only derived or only shipped, with its reason (None = UNEXPLAINED)."""
    left, right = leaves(derived), leaves(shipped)
    rows: List[Dict[str, Any]] = []
    for path in sorted(set(left) | set(right)):
        a, b = left.get(path, MISSING), right.get(path, MISSING)
        if a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b)):
            continue
        why = (moved_from(path, b, left) if a is MISSING else None) or explain_for(path, rules)
        rows.append({"path": path, "derived": None if a is MISSING else a, "shipped": None if b is MISSING else b,
                     "only": "shipped" if a is MISSING else "derived" if b is MISSING else "", "why": why})
    return rows


def short(val: Any, width: int = 48) -> str:
    text = json.dumps(val, separators=(",", ":")) if not isinstance(val, str) else val
    return text if len(text) <= width else text[: width - 3] + "..."


def print_jobs(rows: Sequence[Dict[str, Any]]) -> None:
    for phase in ("step", "prompt", "both"):
        print(f"\n== jobs of {'a step and a prompt' if phase == 'both' else 'a ' + phase}")
        for row in (r for r in rows if r["phase"] == phase):
            print(f"  [{row['status'].upper():13}] {row['job']}" + (f" ({row['variant']})" if row["variant"] else ""))
            for where in row["parts"] + [f"GONE {g}" for g in row["gone"]]:
                print(f"      {where}")
            if row["status"] == "missing":
                print(f"      build: {row['what']}, about {row['size_lines']} lines (E); twin {row['twin']}")
            for path, val in row["numbers"].items():
                flag = "  <- not derivable from config.json: give by hand" if path in row["unknown_numbers"] else ""
                print(f"      {path} = {short(val)}{flag}")


def print_memory(plan: Sequence[Dict[str, Any]], weights: Dict[str, Dict[str, float]], source: str) -> None:
    print(f"\n== card memory plan (weights {source}, experts Q4; card {CARD_GIB:.0f} "
          f"GiB less {RESERVE_GIB:.0f} reserve E)")
    for name, slot in weights.items():
        print(f"  {name:42} {slot['tensors']:7} tensors  stored {slot['stored'] / GIB:8.2f} GiB  card {slot['card'] / GIB:8.2f}"
              f" GiB  ({slot['place']})")
    print(f"  KV a token: {plan[0]['kv_note']}")
    for row in plan:
        floor = f"floor {row['floor_tokens']:,} tok = {row['floor_gib']:.2f} GiB" if row["floor_tokens"] else "no owner floor"
        print(f"  {row['cards']} card(s): weights {row['weights_gib']:7.2f} GiB/card, room {row['room_gib']:7.2f} GiB, "
              f"KV {row['kv_bytes_per_token_card']:.0f} B/token/card, {floor}, max {row['max_tokens']:,} tokens, "
              f"{'FITS' if row['fits'] else 'DOES NOT FIT'}")
        pool = row.get("pool_view")
        if pool:
            print(f"      second view, {pool['note']}: floor {pool['floor_gib']:.2f} GiB, max {pool['max_tokens']:,} "
                  f"tokens, {'FITS' if pool['fits'] else 'DOES NOT FIT'}")
        cells = "; ".join(f"{c['chats']}: {c['max_context']:,} ({c['max_context_no_window']:,})" for c in row.get("chats", []))
        if cells:
            print(f"      longest chat at N chats, window kept (no window): {cells}")


def print_diff(rows: Sequence[Dict[str, Any]]) -> None:
    unexplained = [r for r in rows if not r["why"]]
    print(f"\n== differences to the shipped spec: {len(rows)}, unexplained {len(unexplained)}")
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["why"] or "UNEXPLAINED", []).append(row)
    for why, items in groups.items():
        print(f"  {len(items):4} x {why}")
        for row in items[:6] if why != "UNEXPLAINED" else items:
            print(f"        {row['path']}: derived {short(row['derived'], 36)} | shipped {short(row['shipped'], 36)}")
        if why != "UNEXPLAINED" and len(items) > 6:
            print(f"        ... {len(items) - 6} more")


def weights_of(model_dir: Path, index: Dict[str, Any], spec: Dict[str, Any], classes: Sequence[Dict[str, Any]],
               q4: bool, dense_fp8: Optional[str]) -> Tuple[Dict[str, Dict[str, float]], str]:
    """Weight classes and their source: the shard headers (M), else rows from the spec shapes (E), else the index
    total (E, as stored)."""
    rows = tensor_table(model_dir, index) if index else None
    if rows:
        return weight_classes_sum(rows, classes, q4, dense_fp8), "M from shard headers"
    rows = tensor_rows_from_spec(spec)
    if rows:
        return weight_classes_sum(rows, classes, q4, dense_fp8), "E from the spec shapes, no shard on disk"
    total = float(get_path(index, "metadata.total_size") or 0)
    return {"all (index total, no shard headers)": {"place": "split", "tensors": 0, "stored": total, "card": total}}, \
        "E, index total as stored"


def build_report(model_dir: Path, against: Optional[Path], q4: bool, dense_fp8: Optional[str] = None) -> Dict[str, Any]:
    forge = load_forge()
    cfg = read_json(model_dir / "config.json")
    index_path = model_dir / "model.safetensors.index.json"
    index = read_json(index_path) if index_path.is_file() else {}
    spec, family = forge.build_model_spec(str(model_dir), cfg, index)
    gen_filled = apply_generation_config(spec, model_dir)
    jobs = read_json(JOBS_PATH)
    weights, source = weights_of(model_dir, index, spec, jobs["weight_classes"], q4, dense_fp8)
    report: Dict[str, Any] = {
        "spec": spec, "family": family, "schema_errors": forge.validate_spec_against_schema(spec),
        "core_spec_keys": {k: get_path(spec, k) is not MISSING for k in jobs["core_spec_keys"]},
        "jobs": [judge_job(j, spec) for j in jobs["jobs"] if job_applies(j, spec)],
        "weights": weights, "weights_exact": source.startswith("M"), "weights_source": source,
        "index_total": spec_int(index, "metadata.total_size", 0), "memory": memory_plan(spec, weights)}
    report["forge_rank_gib"] = get_path(spec, "sharding.hbm_per_rank_gib")
    report["generation_config_filled"] = gen_filled
    if against is not None:  # the shipped spec plus its layouts doc, as the forge reads it
        report["diff"] = spec_diff(spec, forge.forge_layouts.load_spec(against), jobs["explain"])
    return report


def print_report(rep: Dict[str, Any]) -> None:
    print(f"model {rep['spec'].get('model_id')}  family {rep['family']}  schema errors {len(rep['schema_errors'])}")
    keys = rep["core_spec_keys"]
    absent = [k for k, ok in keys.items() if not ok]
    print(f"core spec keys: {len(keys) - len(absent)} of {len(keys)} present" + (f"; absent {absent}" if absent else ""))
    if rep.get("generation_config_filled"):
        print(f"from generation_config.json: {rep['generation_config_filled']}")
    print_jobs(rep["jobs"])
    counts: Dict[str, int] = {}
    for row in rep["jobs"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    size = sum(int(r.get("size_lines") or 0) for r in rep["jobs"] if r["status"] == "missing")
    print(f"\n== summary: {counts}; missing about {size} lines (E)")
    print_memory(rep["memory"], rep["weights"], rep["weights_source"])
    if rep.get("index_total") and not rep["weights_exact"]:
        stored = sum(s["stored"] for s in rep["weights"].values())
        print(f"  index total {float(rep['index_total']) / GIB:.2f} GiB as stored against {stored / GIB:.2f} GiB from the "
              f"spec shapes ({100.0 * (stored / float(rep['index_total']) - 1.0):+.1f} percent)")
    forge_gib = rep.get("forge_rank_gib")
    if isinstance(forge_gib, dict):
        cells = ", ".join(f"{k} card(s) {v} GiB" for k, v in forge_gib.items())
        print(f"  forge pack rules (sharding.hbm_per_rank_gib, {get_path(rep['spec'], 'sharding.weights_source')}): {cells}")
    if "diff" in rep:
        print_diff(rep["diff"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_dir", type=Path, help="checkpoint folder with config.json (and model.safetensors.index.json)")
    ap.add_argument("--out", type=Path, help="write the model spec here")
    ap.add_argument("--against", type=Path, help="shipped spec to compare with")
    ap.add_argument("--stored-experts", action="store_true", help="memory plan with experts as stored, not Q4")
    ap.add_argument("--dense-fp8", choices=("pack", "all"),
                    help="dense layers packed to FP8 block 128: by the banz_pack.py rule today, or every dense projection")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    rep = build_report(args.model_dir, args.against, q4=not args.stored_experts, dense_fp8=args.dense_fp8)
    if args.out is not None:  # engine spec plus its layouts doc, the shipped form (banz_forge inspect --out)
        engine = load_forge().forge_layouts.split_to_layouts_file(rep["spec"], args.out)
        args.out.write_text(json.dumps(engine, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(rep, indent=1, default=str))
    else:
        print_report(rep)
    unexplained = [r for r in rep.get("diff", []) if not r["why"]]
    return 1 if unexplained or rep["schema_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
