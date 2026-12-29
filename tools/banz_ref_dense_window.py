#!/usr/bin/env python3
"""CPU reference (numpy, FP32 math) of a dense windowed GQA decoder, text part only, read layer by layer.

Form (every knob read from config.json, text_config when present):
  embed -> [weightless RMSNorm when the config has sandwich norms] ->
  per layer: x + post_attn_norm(attn(input_norm(x))), then x + post_ffn_norm(ffn(pre_ffn_norm(x)))
             (plain pre-norm form when there are no sandwich norms: x + attn(norm(x)), x + ffn(norm2(x)))
  attn: q, k, v; weightless per head RMSNorm on q and k with a query pre-scale (when `qk_scale_factor` is set);
        RoPE (rotate half) with the layer's theta, theta 0 = no position encoding and full attention, else a
        sliding window; GQA; softmax scale 1/sqrt(head); elementwise sigmoid output gate from the layer input
        (separate `self_attn.gate_proj`); o_proj
  ffn:  SwiGLU (gate_proj, up_proj, down_proj)
  final RMSNorm, head, times `output_multiplier`, softcap cap * tanh(x / cap).
Sandwich norms use x * (1 + w) with `post_norm_eps` on the post norms; the final norm uses x * w.

Weights stream from a BF16 safetensors folder or a packed `.bnzw` folder (FP8_143 with 128 x 128 block scales
per rank piece, any rank count), one layer at a time, so the full size model needs a few GB, not 120.
Every stage output is kept by name ("L03.attn_out", "logits", ...) for layer by layer engine compares.

Use:
  python3 -I tools/banz_ref_dense_window.py --make-synth DIR
  python3 -I tools/banz_ref_dense_window.py --compare BF16_DIR PACK_DIR --dump-dir OUT
  python3 -I tools/banz_ref_dense_window.py --weight-errors BF16_DIR PACK_DIR --out errors.json
  python3 -I tools/banz_ref_dense_window.py --truth MODEL_DIR --tokens-json prompts.json --dump-dir OUT
"""
from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Iterable, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack  # noqa: E402

DEFAULT_PRESET = Path(__file__).resolve().parent / "synth_presets" / "dense_window_gqa.json"
FP8_BLOCK = banz_pack.DENSE_FP8_BLOCK
ROW_CHUNK = 4096
BF16_STEP = 2.0 ** -7
_JITTER = np.random.default_rng(1225)
# A layer is right while its error stays under these times what rounding in another order gives it (worst row, middle row).
# Measured on card run mn2 with all 52 layers right: at most 1.95 and 1.74 times.
ROUNDING_TIMES = (3.0, 2.5)
# A fault may move every layer by less than that. So the mean over the layers of middle row / its rounding is held against
# what it is in a right run: mn2 0.86, the same run against a query scale 10 % off 1.01, on the same 12 layers.
MEAN_TIMES = 0.94
FORMS = ("act8", "kv4", "bf16")  # how the engine rounds, each off by default (DenseWindowConfig)
_G2_LUT = np.asarray(banz_pack.build_fp8_e4m3_to_f32_table(gaudi2_ieee=True), dtype=np.float32)


@dataclass(frozen=True)
class DenseWindowConfig:
    hidden: int
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    window: int
    layer_theta: tuple[float, ...]
    softcap: float
    eps: float
    post_eps: float
    sandwich: bool
    qk_norm: bool
    qk_prescale: float
    output_multiplier: float
    norm_offset: float
    act8: bool = False  # what a matrix product reads is rounded to FP8 a row
    kv4: bool = False   # keys and values are kept in 4 bits
    bf16: bool = False  # every stage between two operations is stored in BF16
    jitter: float = 0.0  # and is moved by up to this many half BF16 steps first: the same model, rounded in another order

    @property
    def local_layers(self) -> tuple[bool, ...]:
        return tuple(t > 0.0 for t in self.layer_theta)

    def keep(self, x: np.ndarray) -> np.ndarray:
        if self.jitter:
            x = x * (1.0 + (_JITTER.random(x.shape, dtype=np.float32) - np.float32(0.5)) * np.float32(self.jitter * BF16_STEP))
        return bf16_bits_to_f32(f32_to_bf16_bits(x)) if self.bf16 else x

    def with_forms(self, forms: Iterable[str]) -> "DenseWindowConfig":
        return dataclasses.replace(self, **{f: f in forms for f in FORMS})

    def read(self, x: np.ndarray) -> np.ndarray:
        return fp8_rows(x) if self.act8 else x

    @staticmethod
    def from_config(full: dict[str, Any]) -> "DenseWindowConfig":
        cfg = full.get("text_config") if isinstance(full.get("text_config"), dict) else full
        layers = int(cfg["num_hidden_layers"])
        q_heads, kv_heads, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
        if q_heads % kv_heads:
            raise ValueError(f"num_attention_heads={q_heads} is not a multiple of num_key_value_heads={kv_heads}")
        sandwich = "post_norm_eps" in cfg
        qk_raw = cfg.get("qk_scale_factor")
        # a pre-folded factor (below sqrt(head)) is used as is; a raw one still carries sqrt(head)
        prescale = 1.0 if qk_raw is None else (float(qk_raw) / math.sqrt(hd) if float(qk_raw) >= math.sqrt(hd) else float(qk_raw))
        return DenseWindowConfig(
            hidden=int(cfg["hidden_size"]), layers=layers, q_heads=q_heads, kv_heads=kv_heads, head_dim=hd,
            ffn=int(cfg["intermediate_size"]), vocab=int(cfg["vocab_size"]), window=int(cfg["sliding_window"]),
            layer_theta=_layer_theta(cfg, layers), softcap=float(cfg.get("final_logit_softcapping") or 0.0),
            eps=float(cfg.get("rms_norm_eps", 1e-6)), post_eps=float(cfg.get("post_norm_eps", cfg.get("rms_norm_eps", 1e-6))),
            sandwich=sandwich, qk_norm=bool(cfg.get("use_qk_norm", qk_raw is not None)), qk_prescale=prescale,
            output_multiplier=float(cfg.get("output_multiplier", 1.0)),
            norm_offset=1.0 if sandwich else float(cfg.get("norm_offset", 0.0)),
        )


def _layer_theta(cfg: dict[str, Any], layers: int) -> tuple[float, ...]:
    if cfg.get("layer_rope_theta") is not None:
        theta = [float(t or 0.0) for t in cfg["layer_rope_theta"]]
    else:
        base = float(cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta", 0.0))
        theta = [base if t == "sliding_attention" else 0.0 for t in cfg.get("layer_types") or []]
    if len(theta) != layers:
        raise ValueError(f"{len(theta)} per layer rope entries for {layers} layers; give layer_rope_theta or layer_types")
    return tuple(theta)


def load_preset(path: Path = DEFAULT_PRESET) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------
# Made up model
# ---------------------------------------------------------------------------------------------------------

def weight_shapes(cfg: DenseWindowConfig, prefix: str = "model.") -> dict[str, list[int]]:
    hd, h, qd = cfg.head_dim, cfg.hidden, cfg.q_heads * cfg.head_dim
    shapes: dict[str, list[int]] = {prefix + "embed_tokens.weight": [cfg.vocab, h]}
    norms = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
    for i in range(cfg.layers):
        p = f"{prefix}layers.{i}."
        shapes.update({p + n + ".weight": [h] for n in (norms if cfg.sandwich else norms[:2])})
        shapes.update({
            p + "self_attn.q_proj.weight": [qd, h], p + "self_attn.k_proj.weight": [cfg.kv_heads * hd, h],
            p + "self_attn.v_proj.weight": [cfg.kv_heads * hd, h], p + "self_attn.gate_proj.weight": [qd, h],
            p + "self_attn.o_proj.weight": [h, qd], p + "mlp.gate_proj.weight": [cfg.ffn, h],
            p + "mlp.up_proj.weight": [cfg.ffn, h], p + "mlp.down_proj.weight": [h, cfg.ffn],
        })
    shapes[prefix + "norm.weight"] = [h]
    shapes["lm_head.weight"] = [cfg.vocab, h]
    return shapes


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round to nearest even FP32 -> BF16 bit pattern (uint16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def make_synthetic_model(out_dir: Path, preset: dict[str, Any], shards: int = 2) -> Path:
    """Write config.json plus `shards` BF16 safetensors files of a made up model of the preset's form."""
    cfg_dict, synth = preset["config"], preset["synth"]
    cfg = DenseWindowConfig.from_config(cfg_dict)
    rng = np.random.default_rng(int(synth["seed"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    names = list(weight_shapes(cfg, synth.get("prefix", "model.")).items())
    per = math.ceil(len(names) / shards)
    for s in range(shards):
        tensors = {n: ("BF16", shp, f32_to_bf16_bits(synth_values(rng, n, shp, synth)).tobytes())
                   for n, shp in names[s * per:(s + 1) * per]}
        banz_pack.write_synthetic_safetensors(out_dir / f"model-{s + 1:05d}-of-{shards:05d}.safetensors", tensors)
    return out_dir


def synth_values(rng: np.random.Generator, name: str, shape: list[int], synth: dict[str, Any]) -> np.ndarray:
    if name.endswith("norm.weight"):
        base = 0.0 if "layers." in name and synth.get("offset_norms", True) else 1.0
        return base + float(synth["norm_jitter"]) * rng.standard_normal(shape)
    std = float(synth["embed_std"]) if "embed_tokens" in name else float(synth["weight_std"])
    return std * rng.standard_normal(shape)


# ---------------------------------------------------------------------------------------------------------
# Weight sources: rows of a tensor as FP32, read on demand
# ---------------------------------------------------------------------------------------------------------

def _decode(raw: bytes, dtype: str, shape: list[int], name: str) -> np.ndarray:
    if dtype == "BF16":
        return bf16_bits_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(shape)
    if dtype == "F8_E4M3":
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    raise ValueError(f"{name}: dtype {dtype} is not handled by the reference loader (BF16, F32, F8_E4M3)")


@dataclass(frozen=True)
class _Piece:
    path: Path
    offset: int  # absolute file offset of the piece's first byte
    dtype: str
    shape: tuple[int, ...]
    index: int
    axis: int


def _read_rows(piece: _Piece, r0: int, r1: int) -> np.ndarray:
    row_elems = int(np.prod(piece.shape[1:])) if len(piece.shape) > 1 else 1
    eb = banz_pack.dtype_bytes(piece.dtype)
    with piece.path.open("rb") as f:
        f.seek(piece.offset + r0 * row_elems * eb)
        raw = f.read((r1 - r0) * row_elems * eb)
    return _decode(raw, piece.dtype, [r1 - r0, *piece.shape[1:]], str(piece.path))


class SafetensorsSource:
    """BF16 / F32 safetensors folder (any number of shard files)."""

    def __init__(self, model_dir: Path) -> None:
        self.dir = Path(model_dir)
        self.pieces: dict[str, _Piece] = {}
        for path in sorted(self.dir.glob("*.safetensors")):
            header, data_start = banz_pack.read_safetensors_header(path)
            for name, meta in header.items():
                if name != "__metadata__":
                    self.pieces[name] = _Piece(path, data_start + meta["data_offsets"][0], meta["dtype"],
                                               tuple(meta["shape"]), 0, 0)

    def names(self) -> list[str]:
        return list(self.pieces)

    def shape(self, name: str) -> tuple[int, ...]:
        return self.pieces[name].shape

    def rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        p = self.pieces[name]
        return _read_rows(p, r0, r1) if len(p.shape) > 1 else _read_rows(p, 0, p.shape[0])

    def get(self, name: str) -> np.ndarray:
        return self.rows(name, 0, self.shape(name)[0])


class PackSource:
    """A `.bnzw` pack folder: rank pieces joined on their shard axis, FP8 pieces expanded with their own scale."""

    def __init__(self, pack_dir: Path) -> None:
        self.dir = Path(pack_dir)
        manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.world = int(manifest["world_size"])
        form = (manifest.get("quant_dense_fp8") or {}).get("scale_form", "block128")
        self.row_group = banz_pack.DENSE_SCALE_ROW_GROUP.get(form)  # None = 128 x 128 blocks
        self.pieces: dict[str, dict[int, _Piece]] = {}
        self.global_shape: dict[str, tuple[int, ...]] = {}
        for rinfo in manifest["ranks"]:
            path = self.dir / rinfo["file"]
            for t in read_bnzw_toc(path):
                mode = t.get("shard_mode", "rep")
                idx = int(t.get("shard_index", 0)) if mode not in (None, "rep") else 0
                shp = list(t["shape"])
                if "real_rows" in t:  # rows padded to whole blocks: read only the real ones (row major)
                    shp[0] = int(t["real_rows"])
                self.pieces.setdefault(t["name"], {})[idx] = _Piece(
                    path, int(t["abs_offset"]), t["dtype"], tuple(shp), idx, int(t.get("shard_axis", 0) or 0))
                self.global_shape[t["name"]] = tuple(t.get("global_shape", t["shape"]))

    def names(self) -> list[str]:
        return [n for n in self.pieces if not banz_pack.is_fp8_scale_tensor(n)]

    def dtype(self, name: str) -> str:
        return next(iter(self.pieces[name].values())).dtype

    def shape(self, name: str) -> tuple[int, ...]:
        parts = [self.pieces[name][i] for i in sorted(self.pieces[name])]
        shp = list(parts[0].shape)
        if len(parts) > 1:
            shp[parts[0].axis] = sum(p.shape[parts[0].axis] for p in parts)
        return tuple(shp)

    def _piece_rows(self, name: str, piece: _Piece, r0: int, r1: int) -> np.ndarray:
        if len(piece.shape) == 1:
            return _read_rows(piece, 0, piece.shape[0])
        arr = _read_rows(piece, r0, r1)
        if piece.dtype != "F8_E4M3":
            return arr.astype(np.float32)
        sp = self.pieces[banz_pack.synthetic_scale_name_for(name)][piece.index]
        rg = self.row_group or FP8_BLOCK
        b0, b1 = r0 // rg, (r1 + rg - 1) // rg
        sc = _read_rows(sp, b0, b1)
        out = np.empty(arr.shape, np.float32)

        def block(b: int) -> None:  # the rows of one scale row
            lo, hi = max(r0, b * rg) - r0, min(r1, (b + 1) * rg) - r0
            scale = sc[b - b0] if self.row_group else np.repeat(sc[b - b0], rg)[: arr.shape[1]]
            np.take(_G2_LUT, arr[lo:hi], out=out[lo:hi], mode="clip")
            out[lo:hi] *= scale

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(block, range(b0, b1)))
        return out

    def rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        parts = [self.pieces[name][i] for i in sorted(self.pieces[name])]
        if len(parts) == 1 or len(parts[0].shape) == 1:
            return self._piece_rows(name, parts[0], r0, r1)
        if parts[0].axis == 1:
            return np.concatenate([self._piece_rows(name, p, r0, r1) for p in parts], axis=1)
        out, base = [], 0
        for p in parts:
            lo, hi = max(r0, base), min(r1, base + p.shape[0])
            if lo < hi:
                out.append(self._piece_rows(name, p, lo - base, hi - base))
            base += p.shape[0]
        return np.concatenate(out, axis=0)

    def get(self, name: str) -> np.ndarray:
        return self.rows(name, 0, self.shape(name)[0])


def read_bnzw_toc(path: Path) -> list[dict[str, Any]]:
    """TOC entries of one rank file, each with `abs_offset` (file offset of its bytes)."""
    with Path(path).open("rb") as f:
        head = struct.unpack(banz_pack.HEADER_FMT, f.read(banz_pack.HEADER_SIZE))
        toc_offset, toc_len, data_offset = head[7], head[8], head[9]
        f.seek(toc_offset)
        entries = json.loads(f.read(toc_len).decode("utf-8"))["tensors"]
    for t in entries:
        t["abs_offset"] = data_offset + int(t["offset"])
    return entries


def read_bnzw(path: Path) -> list[dict[str, Any]]:
    """TOC entries of one rank file with the decoded array under "array" (FP8 stays uint8 codes)."""
    entries = read_bnzw_toc(path)
    with Path(path).open("rb") as f:
        for t in entries:
            f.seek(t["abs_offset"])
            t["array"] = _decode(f.read(int(t["nbytes"])), t["dtype"], t["shape"], t["name"])
    return entries


def text_prefix(names: list[str]) -> str:
    """Weight name prefix of the text decoder ("model.language_model." or "model.")."""
    for cand in ("model.language_model.", "language_model.model.", "model."):
        if cand + "embed_tokens.weight" in names:
            return cand
    raise ValueError("no embed_tokens.weight under model.language_model., language_model.model. or model.")


# ---------------------------------------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------------------------------------

_MATMUL: list[Callable[[np.ndarray, np.ndarray], np.ndarray]] = []


def mm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x @ w.T in FP32 (numpy, or torch when use_torch_matmul() was called: the server's numpy links the
    plain reference BLAS, about 6 minutes a full size layer, torch's threaded kernels take seconds)."""
    return _MATMUL[0](x, w) if _MATMUL else x @ w.T


def use_torch_matmul(threads: int) -> None:
    """Route mm() through torch (FP32). torch lives in the user site, which `python3 -I` leaves out, so its
    folder is added on purpose here and only here."""
    import site
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.append(user_site)
    import torch
    torch.set_num_threads(int(threads))

    def _torch_mm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        a = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        return (a @ b.T).numpy()

    _MATMUL[:] = [_torch_mm]


def rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float, offset: float = 0.0) -> np.ndarray:
    out = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return out if w is None else out * (w + offset)


def rope(x: np.ndarray, theta: float) -> np.ndarray:
    """Rotate half RoPE over the whole head; x is [T, heads, head_dim]; theta 0 means no rotation."""
    if theta <= 0.0:
        return x
    seq, _, hd = x.shape
    inv = theta ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = np.arange(seq, dtype=np.float64)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1).astype(np.float32)[:, None, :]
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1).astype(np.float32)[:, None, :]
    half = hd // 2
    return x * cos + np.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin


def attention_mask(seq: int, window: int) -> np.ndarray:
    """True where query i may see key j: causal, and i - j < window when window > 0."""
    i, j = np.arange(seq)[:, None], np.arange(seq)[None, :]
    keep = j <= i
    return keep & (i - j < window) if window > 0 else keep


def softcap(logits: np.ndarray, cap: float) -> np.ndarray:
    return cap * np.tanh(logits / cap) if cap > 0.0 else logits


FP4_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)  # between the magnitudes of FP4 E2M1
FP4_VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def fp8_rows(x: np.ndarray) -> np.ndarray:
    """Rows as an FP8 matrix product reads them: 3 mantissa bits under one scale a row, the largest value on 240."""
    scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True) / np.float32(240.0), np.float32(1e-12))
    y = x / scale
    ulp = np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(y), np.float32(2.0**-20)))), -6.0) - 3.0)
    return (np.rint(y / ulp) * ulp * scale).astype(np.float32)


def fp4_groups(x: np.ndarray) -> np.ndarray:
    """Keys or values as the 4 bit pages keep them: FP4 E2M1 codes under one scale of 3 mantissa bits a 32 values."""
    g = bf16_bits_to_f32(f32_to_bf16_bits(x)).reshape(*x.shape[:-1], -1, 32)
    sixth = np.abs(g).max(axis=-1, keepdims=True) * np.float32(1.0 / 6.0)
    up = ((sixth.view(np.uint32) + 0xFFFFF) & 0xFFF00000).astype(np.uint32).view(np.float32)
    scale = np.clip(up, np.float32(2.0**-19), np.float32(7680.0))
    code = np.searchsorted(FP4_MID, np.abs(g) / scale, side="left")
    return (np.sign(g) * FP4_VALUES[code] * scale).astype(np.float32).reshape(x.shape)


def fp4_keys(k: np.ndarray) -> np.ndarray:
    """fp4_groups() of keys: the pages hold a head's value i beside value i + half, the two the rope turns together
    (engine/include/banz/core/decoder/decoder_weights.hpp), so that order says which 32 values share a scale."""
    order = np.arange(k.shape[-1]).reshape(2, -1).T.ravel()
    out = np.empty_like(k)
    out[..., order] = fp4_groups(k[..., order])
    return out


def _attention(cfg: DenseWindowConfig, w: Callable[[str], np.ndarray], h: np.ndarray, theta: float,
               dump: dict[str, np.ndarray]) -> np.ndarray:
    seq, hd, hq, hkv = h.shape[0], cfg.head_dim, cfg.q_heads, cfg.kv_heads
    h = cfg.read(h)
    q = cfg.keep(mm(h, w("self_attn.q_proj.weight"))).reshape(seq, hq, hd)
    k = cfg.keep(mm(h, w("self_attn.k_proj.weight"))).reshape(seq, hkv, hd)
    v = cfg.keep(mm(h, w("self_attn.v_proj.weight"))).reshape(seq, hkv, hd)
    if cfg.qk_norm:
        q, k = cfg.keep(rms_norm(q, None, cfg.eps)) * np.float32(cfg.qk_prescale), cfg.keep(rms_norm(k, None, cfg.eps))
    q, k = cfg.keep(rope(q, theta)), cfg.keep(rope(k, theta))
    if cfg.kv4:
        k, v = fp4_keys(k), fp4_groups(v)
    dump["q"], dump["k"], dump["v"] = q, k, v
    rep = hq // hkv
    scores = np.einsum("ihd,jhd->hij", q, np.repeat(k, rep, axis=1)) / np.float32(math.sqrt(hd))
    scores = np.where(attention_mask(seq, cfg.window if theta > 0.0 else 0)[None], scores, np.float32(-np.inf))
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    ctx = np.einsum("hij,jhd->ihd", probs, np.repeat(v, rep, axis=1)).reshape(seq, hq * hd)
    ctx = cfg.keep(ctx)
    dump["attn_ctx"] = ctx
    gate = cfg.keep(mm(h, w("self_attn.gate_proj.weight")))
    ctx = cfg.keep(ctx / (1.0 + np.exp(-gate)))
    dump["attn_gated"] = ctx
    return cfg.keep(mm(cfg.read(ctx), w("self_attn.o_proj.weight")))


def _ffn(cfg: DenseWindowConfig, w: Callable[[str], np.ndarray], h: np.ndarray, dump: dict[str, np.ndarray]) -> np.ndarray:
    h = cfg.read(h)
    g = cfg.keep(mm(h, w("mlp.gate_proj.weight")))
    act = g / (1.0 + np.exp(-g)) * cfg.keep(mm(h, w("mlp.up_proj.weight")))
    dump["ffn_act"] = act
    return cfg.keep(mm(cfg.read(act), w("mlp.down_proj.weight")))


def layer_forward(cfg: DenseWindowConfig, w: Callable[[str], np.ndarray], i: int, x: np.ndarray) -> dict[str, np.ndarray]:
    """One decoder layer; returns its stages, "resid_out" is the layer output."""
    st: dict[str, np.ndarray] = {}
    off = cfg.norm_offset
    st["attn_norm"] = cfg.keep(rms_norm(x, w("input_layernorm.weight"), cfg.eps, off))
    st["attn_out"] = _attention(cfg, w, st["attn_norm"], cfg.layer_theta[i], st)
    branch = rms_norm(st["attn_out"], w("post_attention_layernorm.weight"), cfg.post_eps, off) if cfg.sandwich else st["attn_out"]
    st["resid_mid"] = cfg.keep(x + cfg.keep(branch))
    ffn_w = "pre_feedforward_layernorm.weight" if cfg.sandwich else "post_attention_layernorm.weight"
    st["ffn_norm"] = cfg.keep(rms_norm(st["resid_mid"], w(ffn_w), cfg.eps, off))
    st["ffn_out"] = _ffn(cfg, w, st["ffn_norm"], st)
    branch = rms_norm(st["ffn_out"], w("post_feedforward_layernorm.weight"), cfg.post_eps, off) if cfg.sandwich else st["ffn_out"]
    st["resid_out"] = cfg.keep(st["resid_mid"] + cfg.keep(branch))
    return {k: v.astype(np.float32) for k, v in st.items()}


def forward(cfg: DenseWindowConfig, src: Any, tokens: np.ndarray) -> dict[str, np.ndarray]:
    """Run one prompt, layer by layer from `src`; returns every stage plus "logits_raw" and "logits"."""
    dumps: dict[str, np.ndarray] = {}
    out = forward_many(cfg, src, [tokens], lambda _p, tag, st: dumps.update({tag + k: v for k, v in st.items()}))
    dumps.update(out[0])
    return dumps


def forward_many(cfg: DenseWindowConfig, src: Any, prompts: list[np.ndarray],
                 on_stage: Callable[[int, str, dict[str, np.ndarray]], None]) -> list[dict[str, np.ndarray]]:
    """Several prompts, each layer's weights read once for all of them. Stages go to `on_stage(prompt, tag, st)`
    as they are made ("L03." tags, "" for embed), so memory holds one layer; returns final norm and logits."""
    prefix = text_prefix(src.names())
    xs = []
    for pi, toks in enumerate(prompts):
        emb = np.stack([src.rows(prefix + "embed_tokens.weight", int(t), int(t) + 1)[0] for t in np.asarray(toks)])
        xs.append(cfg.keep((rms_norm(emb, None, cfg.eps) if cfg.sandwich else emb).astype(np.float32)))
        on_stage(pi, "", {"embed": xs[-1]})
    for i in range(cfg.layers):
        p = f"{prefix}layers.{i}."
        cache: dict[str, np.ndarray] = {}

        def w(n: str, p: str = p, cache: dict[str, np.ndarray] = cache) -> np.ndarray:
            if n not in cache:
                cache[n] = src.get(p + n)
            return cache[n]

        for pi in range(len(prompts)):
            st = layer_forward(cfg, w, i, xs[pi])
            xs[pi] = st["resid_out"]
            on_stage(pi, f"L{i:02d}.", st)
    head, final_w = "lm_head.weight", src.get(prefix + "norm.weight")
    vocab = src.shape(head)[0]
    finals = [cfg.keep(rms_norm(x, final_w, cfg.eps, 0.0)) for x in xs]
    raws = [np.zeros((x.shape[0], vocab), np.float32) for x in xs]
    for r0, r1 in _row_chunks(vocab, ROW_CHUNK * 4):
        rows = src.rows(head, r0, r1)
        for raw, fin in zip(raws, finals):
            raw[:, r0:r1] = mm(cfg.read(fin), rows)
    out = []
    for fin, raw in zip(finals, raws):
        raw *= np.float32(cfg.output_multiplier)
        out.append({"final_norm": fin, "logits_raw": raw, "logits": softcap(raw, cfg.softcap)})
    return out


# ---------------------------------------------------------------------------------------------------------
# Error reports
# ---------------------------------------------------------------------------------------------------------

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    den = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(a64 @ b64 / den) if den > 0.0 else 1.0


def rel_err(ref: np.ndarray, got: np.ndarray) -> float:
    den = float(np.linalg.norm(ref.astype(np.float64)))
    return float(np.linalg.norm((got - ref).astype(np.float64)) / den) if den > 0.0 else 0.0


def _row_chunks(n: int, step: int = ROW_CHUNK) -> Iterator[tuple[int, int]]:
    for r in range(0, n, step):
        yield r, min(r + step, n)


def tensor_error(ref: Any, got: Any, name: str) -> dict[str, Any]:
    """Shape, dtype and error of one tensor of `got` against `ref`, in row chunks (bounded memory)."""
    shp = tuple(ref.shape(name))
    if tuple(got.shape(name)) != shp:
        raise ValueError(f"{name}: shape {got.shape(name)} in the pack, {shp} in the model")
    dot = nr = ng = se = sa = sref = 0.0
    worst = 0.0
    n_el = 0
    for r0, r1 in _row_chunks(shp[0]) if len(shp) > 1 else [(0, shp[0])]:
        a = ref.rows(name, r0, r1).astype(np.float64)
        b = got.rows(name, r0, r1).astype(np.float64)
        d = b - a
        dot, nr, ng = dot + float((a * b).sum()), nr + float((a * a).sum()), ng + float((b * b).sum())
        se, sa, sref = se + float((d * d).sum()), sa + float(np.abs(d).sum()), sref + float(np.abs(a).sum())
        worst = max(worst, float(np.abs(d).max()))
        n_el += a.size
    dtype = got.dtype(name) if hasattr(got, "dtype") else "?"
    return {
        "name": name, "shape": list(shp), "pack_dtype": dtype,
        "cos": dot / math.sqrt(nr * ng) if nr > 0 and ng > 0 else 1.0,
        "rel_err": math.sqrt(se / nr) if nr > 0 else 0.0,
        "mean_abs_err_over_mean_abs": sa / sref if sref > 0 else 0.0,
        "worst_abs_err": worst, "mean_abs": sref / max(n_el, 1),
    }


def weight_errors(ref: Any, got: Any) -> dict[str, Any]:
    """Every tensor of the pack against the model; names the pack did not use are listed apart."""
    rows = [tensor_error(ref, got, n) for n in sorted(got.names(), key=banz_pack._natural_key)]
    unused = sorted(set(ref.names()) - set(got.names()), key=banz_pack._natural_key)
    return {"tensors": rows, "unused_names": unused}


def stage_error_report(ref: dict[str, np.ndarray], got: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {k: {"cos": cosine(ref[k], got[k]), "rel_err": rel_err(ref[k], got[k])} for k in ref if k in got}


def _layer_of(name: str) -> str:
    parts = name.split(".")
    return f"L{int(parts[parts.index('layers') + 1]):02d}" if "layers" in parts else "top"


def per_layer(errors: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in errors["tensors"]:
        row = out.setdefault(_layer_of(t["name"]), {"worst_cos": 1.0, "worst_rel_err": 0.0, "changed": []})
        if t["rel_err"] == 0.0:
            continue
        row["changed"].append(t["name"].split(".")[-2])
        row["worst_cos"] = min(row["worst_cos"], t["cos"])
        row["worst_rel_err"] = max(row["worst_rel_err"], t["rel_err"])
    return out


def load_config(model_dir: Path) -> DenseWindowConfig:
    return DenseWindowConfig.from_config(json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8")))


def compare(bf16_dir: Path, pack_dir: Path, dump_dir: Path, prompt_len: int, seed: int) -> dict[str, Any]:
    """BF16 model against its pack: stage dumps of both saved as npz, per layer weight and stage errors."""
    cfg = load_config(bf16_dir)
    tokens = np.random.default_rng(seed).integers(0, cfg.vocab, size=prompt_len)
    ref, got = SafetensorsSource(bf16_dir), PackSource(pack_dir)
    d_ref, d_pack = forward(cfg, ref, tokens), forward(cfg, got, tokens)
    dump_dir.mkdir(parents=True, exist_ok=True)
    np.savez(dump_dir / "stages_bf16.npz", tokens=tokens, **d_ref)
    np.savez(dump_dir / "stages_pack.npz", tokens=tokens, **d_pack)
    stages = stage_error_report(d_ref, d_pack)
    report = {
        "tokens": int(prompt_len),
        "weights_per_layer": per_layer(weight_errors(ref, got)),
        "resid_out_per_layer": {k: v for k, v in stages.items() if k.endswith("resid_out")},
        "logits": stages["logits"],
        "top1_agree": float(np.mean(d_ref["logits"].argmax(-1) == d_pack["logits"].argmax(-1))),
    }
    (dump_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


DRAFTER_LAYERS = (1, 13, 25, 37, 49)  # hidden states after these layers (after the FFN add) feed the drafter


def run_prompts(cfg: DenseWindowConfig, src: Any, prompts: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Every stage of every layer to `out_dir/<prompt>/<tag><stage>.npy` (FP32), logits and the joined drafter
    hidden state (layers 1, 13, 25, 37, 49) per prompt; returns last position top 5 and greedy ids."""
    drafter: dict[int, dict[int, np.ndarray]] = {}

    def on_stage(pi: int, tag: str, st: dict[str, np.ndarray]) -> None:
        d = out_dir / prompts[pi]["name"]
        d.mkdir(parents=True, exist_ok=True)
        for k, v in st.items():
            np.save(d / f"{tag}{k}.npy", v)
        layer = int(tag[1:3]) if tag else -1
        if layer in DRAFTER_LAYERS:
            drafter.setdefault(pi, {})[layer] = st["resid_out"]

    toks = [np.asarray(p["tokens"], dtype=np.int64) for p in prompts]
    outs = forward_many(cfg, src, toks, on_stage)
    summary: dict[str, Any] = {}
    for pi, (p, o) in enumerate(zip(prompts, outs)):
        d = out_dir / p["name"]
        np.save(d / "tokens.npy", toks[pi])
        for k, v in o.items():
            np.save(d / f"{k}.npy", v)
        np.save(d / "drafter_hidden_L01_13_25_37_49.npy", np.concatenate([drafter[pi][i] for i in DRAFTER_LAYERS if i in drafter.get(pi, {})] or [np.zeros((len(toks[pi]), 0), np.float32)], axis=1))
        summary[p["name"]] = {"tokens": len(toks[pi]), "top5_last": np.argsort(-o["logits"][-1])[:5].tolist(),
                              "top5_last_logits": np.sort(o["logits"][-1])[::-1][:5].round(4).tolist(),
                              "argmax": o["logits"].argmax(-1).tolist()}
    return summary


def truth(model_dir: Path, prompts: list[dict[str, Any]], dump_dir: Path, pack_dir: Path | None,
          forms: Iterable[str] = ()) -> dict[str, Any]:
    """Reference over real prompts from the BF16 model (the truth for the first card run); with a pack, the same
    prompts through the pack and the per layer gap (cosine of every layer output and of the logits). `forms` round
    the pack's run as the engine does: "act8" what every product reads, "kv4" the keys and values,
    "bf16" every stage between."""
    cfg = load_config(model_dir)
    summary: dict[str, Any] = {"bf16": run_prompts(cfg, SafetensorsSource(model_dir), prompts, dump_dir / "bf16")}
    (dump_dir / "truth_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if pack_dir is not None:
        summary["pack"] = run_prompts(cfg.with_forms(forms),
                                      PackSource(pack_dir), prompts, dump_dir / "pack")
        for p in prompts:
            a, b = dump_dir / "bf16" / p["name"], dump_dir / "pack" / p["name"]
            gap = {f"L{i:02d}": cosine(np.load(a / f"L{i:02d}.resid_out.npy"), np.load(b / f"L{i:02d}.resid_out.npy"))
                   for i in range(cfg.layers)}
            la, lb = np.load(a / "logits.npy"), np.load(b / "logits.npy")
            summary["pack"][p["name"]].update({
                "resid_out_cos": {k: round(v, 6) for k, v in gap.items()},
                "logits_cos": cosine(la, lb), "logits_rel_err": rel_err(la, lb),
                "top1_agree": float(np.mean(la.argmax(-1) == lb.argmax(-1))),
            })
        (dump_dir / "truth_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


@dataclass
class StepLimits:
    """What a layer's worst and middle row may be off. `fixed` limits hold for every layer; without them they come from
    the reference itself, rounded in another order from the same stream. A fixed limit that this alone breaks is refused."""
    fixed: tuple[float, float] | None = None
    mean_times: float = MEAN_TIMES
    broken: list[str] = dataclasses.field(default_factory=list)
    noise: dict[str, float] = dataclasses.field(default_factory=dict)  # the middle row's rounding, by layer

    def of(self, name: str, want: np.ndarray, other: Callable[[], np.ndarray]) -> tuple[float, float]:
        import banz_decoder_compare as dumps
        noise = dumps.row_errors(other(), want, name)
        found = (float(noise.max()), float(np.median(noise)))
        self.noise[name] = found[1]
        if self.fixed is None:
            return tuple(max(k * n, BF16_STEP) for k, n in zip(ROUNDING_TIMES, found))  # type: ignore[return-value]
        if any(n > f for n, f in zip(found, self.fixed)):
            self.broken.append(f"{name}: rounding alone gives {found[0]:.5f} and {found[1]:.5f}")
        return self.fixed

    def mean_ok(self, middles: dict[str, float]) -> bool:
        """The layers' middle rows as a whole: many small errors of one kind show here, not in a single layer."""
        times = [m / max(self.noise[n], 1e-12) for n, m in middles.items() if n.startswith("L")]
        mean, ok = float(np.mean(times)), self.fixed is not None or float(np.mean(times)) <= self.mean_times
        print(f"mean of the layers' middle rows: {np.mean([m for n, m in middles.items() if n.startswith('L')]):.5f}, "
              f"{mean:.2f} times their rounding, limit {self.mean_times}" + ("" if ok else "   MEAN PAST ITS LIMIT"))
        return ok


def _step_embed(cfg: DenseWindowConfig, src: Any, prefix: str, tokens: np.ndarray) -> np.ndarray:
    emb = np.stack([src.rows(prefix + "embed_tokens.weight", int(t), int(t) + 1)[0] for t in tokens])
    return cfg.keep(rms_norm(emb, None, cfg.eps) if cfg.sandwich else emb)


def _step_layer(src: Any, prefix: str, i: int, x: np.ndarray) -> Callable[[DenseWindowConfig], np.ndarray]:
    """Layer `i` from the stream `x`, for any rounding; its weights are read once."""
    cache: dict[str, np.ndarray] = {}

    def w(n: str) -> np.ndarray:
        return cache[n] if n in cache else cache.setdefault(n, src.get(f"{prefix}layers.{i}.{n}"))

    return lambda cfg: layer_forward(cfg, w, i, x)["resid_out"]


def _step_logits(src: Any, prefix: str, x: np.ndarray, cfgs: Iterable[DenseWindowConfig]) -> dict[float, np.ndarray]:
    """The head's rows from the last stream, by rounding (jitter or not). The head is read once, in pieces: as FP32 the
    whole one is gigabytes."""
    norm, vocab = src.get(prefix + "norm.weight"), src.shape("lm_head.weight")[0]
    reads = {c.jitter: c.read(c.keep(rms_norm(x, norm, c.eps, 0.0))) for c in cfgs}
    out = {c.jitter: np.zeros((x.shape[0], vocab), np.float32) for c in cfgs}
    for r0, r1 in _row_chunks(vocab):
        rows = src.rows("lm_head.weight", r0, r1)
        for c in cfgs:
            out[c.jitter][:, r0:r1] = mm(reads[c.jitter], rows) * np.float32(c.output_multiplier)
    return out


def step_check(cfg: DenseWindowConfig, src: Any, tokens: np.ndarray, dump: Path, limits: StepLimits) -> bool:
    """Every layer from the engine's own stream before it (a dump of banz_decoder_runner), so no error adds up and the
    first line past its limits (worst row, middle row) names the faulty layer; the last line is STEP CHECK PASS or STEP
    CHECK FAIL."""
    import banz_decoder_compare as dumps
    prefix, bad, middles, other = text_prefix(src.names()), [], {}, dataclasses.replace(cfg, jitter=1.0)

    def hold(name: str, got: np.ndarray, make: Callable[[DenseWindowConfig], np.ndarray]) -> None:
        want = make(cfg)
        worst, middle = limits.of(name, want, lambda: make(other))
        err = dumps.row_errors(got, want, name)
        past = err.max() > worst or np.median(err) > middle
        middles[name] = float(np.median(err))
        print(f"{name:7s} worst {err.max():.5f} at token {int(err.argmax())}, middle {np.median(err):.5f}, "
              f"limits {worst:.5f} and {middle:.5f}" + ("   PAST THE LIMIT" if past else ""), flush=True)
        bad.extend([name] if past else [])

    x = dumps.bf16_rows(dump / "stream.0.bf16", cfg.hidden)
    hold("embed", x, lambda c: _step_embed(c, src, prefix, tokens))
    for i in range(cfg.layers):
        got = dumps.bf16_rows(dump / f"stream.{i + 1}.bf16", cfg.hidden)
        hold(f"L{i:02d}", got, _step_layer(src, prefix, i, x))
        x = got
    logits = _step_logits(src, prefix, x, (cfg, other))
    hold("logits", dumps.engine_logits(dump, len(tokens))[:, :logits[0.0].shape[1]], lambda c: logits[c.jitter])
    mean_ok = limits.mean_ok(middles)
    for line in limits.broken:
        print(f"LIMIT UNDER THE ROUNDING {limits.fixed}, {line}")
    ok = mean_ok and not bad and not limits.broken
    print((f"first past its limits: {bad[0]}\n" if bad else "") + ("STEP CHECK PASS" if ok else "STEP CHECK FAIL"))
    return ok


def step_check_of(args: argparse.Namespace) -> bool:
    cfg = load_config(args.truth).with_forms(args.forms)
    cfg = dataclasses.replace(cfg, layers=args.step_layers or cfg.layers)
    tokens = np.asarray(json.loads(args.tokens_json.read_text(encoding="utf-8"))[0]["tokens"])
    tokens = tokens[:(args.step_check / "stream.0.bf16").stat().st_size // (2 * cfg.hidden)]
    return step_check(cfg, PackSource(args.pack), tokens, args.step_check,
                      StepLimits(tuple(args.step_limits) if args.step_limits else None, args.mean_times))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    ap.add_argument("--make-synth", type=Path, help="write a made up BF16 model of the preset's form here")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BF16_DIR", "PACK_DIR"))
    ap.add_argument("--weight-errors", nargs=2, type=Path, metavar=("BF16_DIR", "PACK_DIR"))
    ap.add_argument("--truth", type=Path, metavar="MODEL_DIR", help="reference over --tokens-json prompts")
    ap.add_argument("--tokens-json", type=Path, help='[{"name": ..., "tokens": [...]}, ...]')
    ap.add_argument("--pack", type=Path, help="with --truth: also run the prompts through this pack")
    ap.add_argument("--forms", nargs="*", default=[], choices=FORMS,
                    help="with --pack: round as the engine does: FP8 rows into every product, 4 bit keys and values, BF16 stages")
    ap.add_argument("--step-check", type=Path, metavar="DUMP",
                    help="with --truth, --pack and one prompt: hold an engine's dump layer by layer, no reference is written")
    ap.add_argument("--mean-times", type=float, default=MEAN_TIMES, help="limit of the layers' mean, in times their rounding")
    ap.add_argument("--step-limits", nargs=2, type=float, metavar=("WORST", "MIDDLE"),
                    help="fixed limits for a layer's rows, not from its own rounding; one that rounding alone breaks fails the check")
    ap.add_argument("--step-layers", type=int, default=0, help="the dump is of a run of the first N layers only")
    ap.add_argument("--dump-dir", type=Path)
    ap.add_argument("--out", type=Path, help="where --weight-errors writes its json")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=0, help="matmuls through torch with this many threads (0 = numpy)")
    args = ap.parse_args()
    if args.torch_threads > 0:
        use_torch_matmul(args.torch_threads)
    if not (args.make_synth or args.compare or args.weight_errors or args.truth):
        ap.error("give --make-synth, --compare, --weight-errors or --truth")
    preset = load_preset(args.preset) if args.make_synth or args.compare else {}  # a staged copy has no presets
    if args.make_synth:
        print(f"made up model: {make_synthetic_model(args.make_synth, preset)}")
    if args.compare:
        if not args.dump_dir:
            ap.error("--compare needs --dump-dir")
        plen = args.prompt_len or int(preset["synth"]["prompt_len"])
        rep = compare(args.compare[0], args.compare[1], args.dump_dir, plen, int(preset["synth"]["seed"]))
        print(json.dumps({"logits": rep["logits"], "top1_agree": rep["top1_agree"]}))
    if args.weight_errors:
        if not args.out:
            ap.error("--weight-errors needs --out")
        errs = weight_errors(SafetensorsSource(args.weight_errors[0]), PackSource(args.weight_errors[1]))
        args.out.write_text(json.dumps(errs, indent=1), encoding="utf-8")
        print(f"tensors={len(errs['tensors'])} unused={len(errs['unused_names'])} -> {args.out}")
    if args.step_check:
        return 0 if step_check_of(args) else 1
    if args.truth:
        if not (args.tokens_json and args.dump_dir):
            ap.error("--truth needs --tokens-json and --dump-dir")
        prompts = json.loads(args.tokens_json.read_text(encoding="utf-8"))
        print(json.dumps(truth(args.truth, prompts, args.dump_dir, args.pack, args.forms))[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
