#!/usr/bin/env python3
"""Project DFlash2 residual writers and optionally the input slices of its tap mixer."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banz_pack as bp
from banz_forge_drafter import tensor_shapes

PACKS = Path("/mnt/data1/banz-packs")
DRAFT = PACKS / "muse_glimmer_dflash2_fp8"
OVERLAY = Path("/mnt/data1/models/Muse-Glimmer-1.5-30B-abliteration")
FP8 = "F8_E4M3"
FORMAT = "gaudi2_ieee_143"
LUT = np.array(bp.build_fp8_e4m3_to_f32_table(True), dtype=np.float32)
SCALE = bp.synthetic_scale_name_for
DTYPES = {FP8: "u1", "BF16": "<u2", "F32": "<f4"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def crc(data):
    return f"0x{zlib.crc32(data):08x}"


class Pack:
    """TP1 v2 reader. The canonical verifier checks every byte and all spans."""

    def __init__(self, folder, *, drafter=True):
        self.folder = Path(folder)
        self.path = self.folder / "rank0.bnzw"
        self.manifest = m = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.report = bp.verify_bnzw_file(self.path)
        check(self.report["crc32_mode"] == "full", "missing tensor CRC32")
        with self.path.open("rb") as f:
            header = struct.unpack(bp.HEADER_FMT, f.read(bp.HEADER_SIZE))
            magic, version, flags, rank, world, align, count, off, size, data, length = header
            check((magic, version, rank, world, align) == (bp.MAGIC, 2, 0, 1, bp.ALIGN)
                  and flags & bp.FLAG_HAS_CRC32, "expected BNZW0001 v2 TP1 with CRC32")
            self.data, self.toc_offset, self.toc_size = data, off, size
            f.seek(off)
            self.toc = json.loads(f.read(size))
        self.entries = {t["name"]: t for t in self.toc["tensors"]}
        check(len(m["ranks"]) == 1 and m["magic"] == magic.decode(), "bad manifest")
        for obj in (m, self.toc):
            check((obj["format"], obj["version"], obj["world_size"], obj["align_bytes"])
                  == ("bnzw", version, world, align), "manifest/TOC version or alignment")
        expected = dict(rank=rank, version=version, file=self.path.name,
                        tensor_count=count, data_offset=data, data_bytes=length,
                        file_bytes=data + length, toc_crc32=self.report["toc_crc32"])
        check(self.path.stat().st_size == data + length, "unexpected file length")
        for key, value in expected.items():
            check(m["ranks"][0][key] == value, f"manifest mismatch: {key}")
            if key in ("rank", "data_offset", "data_bytes"):
                check(self.toc[key] == value, f"TOC mismatch: {key}")
        if drafter:
            self.validate_drafter()

    def shape(self, name):
        t = self.entries[name]
        shape = list(t["shape"])
        if "real_rows" in t:
            n = t["real_rows"]
            check(t["dtype"] == FP8 and 0 < n <= shape[0] == bp.align_up(n, 128),
                  f"bad padding: {name}")
            shape[0] = n
        return shape

    def validate_drafter(self):
        m, e = self.manifest, self.entries
        cfg, quant = m["config"], m["quant_dense_fp8"]
        h, v, heads = cfg["hidden_size"], cfg["vocab_size"], cfg["num_attention_heads"]
        check("DFlash2DraftModel" in cfg["architectures"] and cfg["num_hidden_layers"] == 5
              and len(e) == 128 and min(h, v, heads) > 0, "expected 5-layer DFlash2 with 128 tensors")
        check(quant["enabled"] and quant["block_size"] == [128, "K"]
              and quant["scale_form"] == "per_nblk128"
              and m["dense_fp8_format"] == quant["fp8_format"] == FORMAT
              and m.get("fp8_format", FORMAT) == FORMAT, "wrong FP8 format")
        # The reduced manifest omits these dimensions. Infer each once, then
        # require the complete forge schema across all five blocks.
        dim = self.shape("layers.0.self_attn.q_norm.weight")[0]
        kv = self.shape("layers.0.self_attn.k_proj.weight")[0]
        kernels = self.shape("layers.0.attention_conv.kernel_projection.weight")[0]
        taps = self.shape("fc.weight")[1] // h
        check(dim > 0 and dim % 2 == 0 and kv > 0 and kv % dim == 0 and heads % (kv // dim) == 0
              and kernels > 0 and 4*h % kernels == 0 and taps > 0, "invalid heads/groups/taps")
        self.facts = dict(num_layers=5, num_attention_heads=heads, head_dim=dim,
                          num_key_value_heads=kv // dim, conv_taps=2, conv_group=4*h // kernels,
                          target_layer_ids=list(range(taps)),
                          dense_intermediate_size=self.shape("layers.0.mlp.up_proj.weight")[0],
                          selector_rank=self.shape("candidate_selector.hidden_projection.weight")[0])
        shapes = tensor_shapes(self.facts, h, v)
        names = {n for n, s in shapes.items() if len(s) == 2 and n.endswith(".weight")}
        check(len(names) == quant["tensor_count"] == len(quant["quantized_tensors"]) == 47
              and names == set(quant["quantized_tensors"]), "FP8 name/count mismatch")
        check(set(e) == set(shapes) | {SCALE(n) for n in names}, "DFlash2 tensor set mismatch")
        for name, shape in shapes.items():
            t = e[name]
            check(min(shape) > 0 and self.shape(name) == shape, f"shape mismatch: {name}, want {shape}")
            if name in names:
                s = e[SCALE(name)]
                check(t["dtype"] == FP8 and s["dtype"] == "F32"
                      and s["shape"] == [(shape[0]+127)//128, 1], f"FP8/scale mismatch: {name}")
                scales = self.raw(SCALE(name))
                check(np.isfinite(scales).all() and (scales > 0).all(), f"bad scales: {name}")
            else:
                check(t["dtype"] in ("BF16", "F32"), f"bad dtype: {name}")
        total = sum(math.prod(shapes[n]) for n in names)
        if "bf16_bytes_before" in quant:
            check(2 * total == quant["bf16_bytes_before"], "logical weight bytes mismatch")
        if "fp8_plus_scale_bytes_after" in quant:
            check(total + sum(e[SCALE(n)]["nbytes"] for n in names)
                  == quant["fp8_plus_scale_bytes_after"], "logical FP8 bytes mismatch")

    def raw(self, name):
        t = self.entries[name]
        return np.memmap(self.path, dtype=DTYPES[t["dtype"]], mode="r",
                         offset=self.data + t["offset"], shape=tuple(t["shape"]))

    def tensor(self, name, dtype=torch.float32):
        """Read one logical tensor. Padding never participates in the model."""
        t, shape = self.entries[name], self.shape(name)
        raw = self.raw(name)
        if t["dtype"] != FP8:
            if t["dtype"] == "BF16":
                x = torch.from_numpy(raw.view(np.int16).copy()).view(torch.bfloat16)
            else:
                x = torch.from_numpy(raw.copy())
            return x.to(dtype)
        check(self.manifest["dense_fp8_format"] == FORMAT and
              self.manifest["quant_dense_fp8"]["block_size"] == [128, "K"], "unsupported FP8")
        scales = self.raw(SCALE(name))
        check(scales.shape == ((shape[0]+127)//128, 1), f"bad scale shape: {name}")
        out = torch.empty(shape, dtype=dtype)
        for i in range(0, shape[0], 512):
            j = min(i + 512, shape[0])
            a = LUT[raw[i:j]]
            a *= np.repeat(scales[i//128:(j+127)//128], 128, axis=0)[:j-i]
            check(np.isfinite(a).all(), f"nonfinite FP8: {name}")
            out[i:j].copy_(torch.from_numpy(a))
        return out

    def roundtrip(self):
        """Recompute both codes and scales from decoded BF16, including tail blocks."""
        for name, t in self.entries.items():
            raw = self.raw(name)
            if t["dtype"] == FP8:
                scales = self.raw(SCALE(name))
                logical = self.shape(name)[0]
                for i in range(0, logical, 128):
                    q = raw[i:i+128]
                    s = scales[i//128:i//128+1]
                    x = torch.from_numpy(LUT[q[:logical-i]] * s)
                    codes, rebuilt, _ = quantize(x, len(q))
                    check(np.array_equal(codes, q) and rebuilt.tobytes() == s.tobytes(),
                          f"roundtrip: {name} row {i}")
            else:
                x = self.tensor(name)
                check(bool(torch.isfinite(x).all()), f"nonfinite: {name}")
                if t["dtype"] == "BF16":
                    x = x.bfloat16().view(torch.int16)
                check(x.numpy().tobytes() == raw.tobytes(), f"roundtrip: {name}")


def quantize(x, physical_rows):
    check(x.ndim == 2 and len(x) <= physical_rows, "expected matrix")
    bf = x.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    check(bool(torch.isfinite(bf).all()), "nonfinite modified weight")
    bits = bf.view(torch.int16).numpy().view(np.uint16)
    q, s, worst = bp.quantize_bf16_to_g2_fp8_143_rows(bits, group_rows=128, chunk_rows=128)
    if physical_rows > len(x):
        q = np.pad(q, ((0, physical_rows-len(x)), (0, 0)))
    return q, s, worst


def publish(src, output, changes, info, *, identical=False):
    """Patch a private copy, preserving every unrelated byte and layout field."""
    output = Path(output).resolve()
    check(not output.exists(), f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=output.parent, prefix="." + output.name + "-"))
    try:
        path = stage / src.path.name
        shutil.copyfile(src.path, path)
        toc, manifest = copy.deepcopy(src.toc), copy.deepcopy(src.manifest)
        entries = {t["name"]: t for t in toc["tensors"]}
        changed, worst = [], 1.0
        with path.open("r+b") as f:
            for name, weight in changes:
                t = entries[name]
                check(t["dtype"] == FP8 and list(weight.shape) == src.shape(name), f"bad update: {name}")
                q, scales, cos = quantize(weight, t["shape"][0])
                worst = min(worst, cos)
                for n, array in ((name, q), (SCALE(name), scales)):
                    item = entries[n]
                    check(array.nbytes == item["nbytes"], f"byte count: {n}")
                    new_crc = crc(array)
                    if new_crc != item["crc32"]:
                        changed.append(n)
                        f.seek(src.data + item["offset"])
                        f.write(array)
                        item["crc32"] = new_crc
                del weight, q, scales
            if changed:
                encoded = json.dumps(toc, separators=(",", ":")).encode()
                check(len(encoded) == src.toc_size, "unexpected TOC serialization length")
                f.seek(src.toc_offset)
                f.write(encoded)
                f.seek(bp.HEADER_SIZE)
                f.write(struct.pack("<I", zlib.crc32(encoded)))
                manifest["ranks"][0]["toc_crc32"] = crc(encoded)
                quant = manifest["quant_dense_fp8"]
                quant["worst_block_cosine"] = min(worst, quant.get("worst_block_cosine", 1.0))
            f.flush()
            os.fsync(f.fileno())
        check(changed or identical, "no changes survived FP8 quantization")
        manifest["adaptation"] = dict(info, changed=changed, source_toc_crc32=src.report["toc_crc32"])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verified = Pack(stage)
        if identical:
            with src.path.open("rb") as a, path.open("rb") as b:
                for chunk in iter(lambda: a.read(8 << 20), b""):
                    check(chunk == b.read(len(chunk)), "zero-alpha output differs")
                check(not b.read(1), "unexpected trailing bytes")
        report = dict(verified.report, file=str(output / path.name))
        line = "BANZ_VERIFY_OK " + json.dumps(report)
        (stage / ".verify.log").write_text(line + "\n", encoding="utf-8")
        stage.rename(output)
        print(line, flush=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def safe_array(path, keys):
    header, start = bp.read_safetensors_header(path)
    name = next((k for k in keys if k in header), None)
    if name is None and keys[0] == "coding_basis":
        options = set(header) - {"__metadata__"}
        if len(options) == 1:
            name = options.pop()
    check(name is not None, f"{path}: expected {keys}, found {list(header)}")
    t = header[name]
    begin, end = t["data_offsets"]
    dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[t["dtype"]]
    check(0 <= begin < end <= path.stat().st_size - start and
          end-begin == math.prod(t["shape"]) * np.dtype(dtype).itemsize, f"bad span: {name}")
    a = np.memmap(path, mode="r", dtype=dtype, offset=start+begin, shape=tuple(t["shape"]))
    if t["dtype"] == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a


class Directions:
    def __init__(self, folder, hidden):
        path = folder / "directions.safetensors"
        self.dirs = [safe_array(path, (n + "_clean", n)) for n in ("think", "prompt")]
        self.basis = safe_array(folder / "coding_basis.safetensors", ("coding_basis", "basis"))
        check(all(a.shape == (53, hidden) for a in self.dirs), "need [53,H] think and prompt")
        b = self.basis
        check(b.ndim in (2, 3) and b.shape[-1] == hidden, "expected coding rows ending in H")
        if b.ndim == 3:
            if b.shape[0] != 53 and b.shape[1] == 53:
                self.basis = b.swapaxes(0, 1)
            check(self.basis.shape[0] == 53, "expected state-specific coding rows")
        check(self.basis.shape[-2] >= 32, "need 32 coding rows")
        self.cache = {}

    def at(self, state):
        if state not in self.cache:
            b = self.basis if self.basis.ndim == 2 else self.basis[state]
            b = torch.tensor(b[:32], dtype=torch.float64)
            d = torch.tensor(np.stack([a[state] for a in self.dirs]), dtype=torch.float64)
            check(bool(torch.isfinite(b).all() and torch.isfinite(d).all()), "nonfinite directions")
            # A pseudoinverse also handles dependent or zero coding rows.
            d = d - ((d @ b.T) @ torch.linalg.pinv(b @ b.T, hermitian=True)) @ b
            norm = d.norm(dim=1, keepdim=True)
            check(bool((norm > 1e-9).all()), f"empty protected direction at state {state}")
            self.cache[state] = (d / norm).float()
        return self.cache[state]


def project(w, directions, alpha, row_norm=False, *, inputs=False):
    """Subtract both rank-one components computed from the same original matrix."""
    x = w.T if inputs else w
    old = w.norm(dim=1, keepdim=True) if row_norm else None
    coeff = directions @ x
    coeff.mul_(torch.tensor(alpha, dtype=x.dtype)[:, None])
    x.addmm_(directions.T, coeff, alpha=-1)
    if old is not None:
        preserve(w, old)
    return w


def preserve(w, norms):
    new = w.norm(dim=1, keepdim=True)
    check(not bool(((new == 0) & (norms > 0)).any()), "projection erased a nonzero row")
    w.mul_(norms / new.clamp_min(1e-30))


def indices(value):
    return [int(x) for x in value.split(",")]


def pair(value):
    values = [float(x) for x in value.split(",")]
    if len(values) not in (1, 2) or not all(map(math.isfinite, values)):
        raise argparse.ArgumentTypeError("expected finite alpha or think,prompt")
    return values * 2 if len(values) == 1 else values


def edits(src, dirs, args):
    for i in args.draft_layers:
        d = dirs.at(args.layers[i])
        for suffix, alpha in (("self_attn.o_proj", args.alpha_o), ("mlp.down_proj", args.alpha_d)):
            if any(alpha):
                name = f"layers.{i}.{suffix}.weight"
                yield name, project(src.tensor(name), d, alpha, args.row_norm)
    if args.project_fc and any(args.alpha_fc):
        w = src.tensor("fc.weight")
        old = w.norm(dim=1, keepdim=True) if args.row_norm else None
        for chunk, state in zip(w.split(w.shape[0], dim=1), args.fc_layers):
            project(chunk, dirs.at(state), args.alpha_fc, inputs=True)
        if old is not None:
            preserve(w, old)
        yield "fc.weight", w


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=DRAFT)
    p.add_argument("--out", type=Path)
    p.add_argument("--overlay", type=Path, default=OVERLAY)
    p.add_argument("--alpha-o", type=pair, default="2.2,2.1", help="scalar or think,prompt")
    p.add_argument("--alpha-d", type=pair, default="1.2,0.8")
    p.add_argument("--layers", type=indices, default="14,23,32,42,51",
                   help="five direction state indices for drafter layers 0 through 4")
    p.add_argument("--draft-layers", type=indices, default="0,1,2,3,4")
    p.add_argument("--row-norm", "--row_norm", action="store_true")
    p.add_argument("--project-fc", action="store_true")
    p.add_argument("--fc-layers", type=indices, help="state index for each tap in concatenation order")
    p.add_argument("--alpha-fc", type=pair, help="defaults to --alpha-o")
    p.add_argument("--verify-roundtrip", action="store_true", help="force all alphas to zero")
    args = p.parse_args(argv)
    src = Pack(args.pack)
    if args.verify_roundtrip:
        src.roundtrip()
        if args.out:
            publish(src, args.out, (), {"mode": "roundtrip"}, identical=True)
        print("ROUNDTRIP_OK alpha=0 bit_exact=128/128")
        return
    check(args.out is not None, "--out required")
    check(len(args.layers) == 5 and all(0 <= i < 53 for i in args.layers), "need five states 0..52")
    check(len(set(args.draft_layers)) == len(args.draft_layers)
          and all(0 <= i < 5 for i in args.draft_layers), "invalid drafter layer list")
    args.alpha_fc = args.alpha_fc or args.alpha_o
    if args.project_fc:
        check(args.fc_layers and len(args.fc_layers) == len(src.facts["target_layer_ids"])
              and all(0 <= i < 53 for i in args.fc_layers), "supply one --fc-layers state per fc tap")
    zero = not (any(args.alpha_o) or any(args.alpha_d) or (args.project_fc and any(args.alpha_fc)))
    info = {k: v for k, v in vars(args).items() if k not in ("pack", "out", "overlay")}
    changes = () if zero else edits(src, Directions(args.overlay, src.shape("norm.weight")[0]), args)
    publish(src, args.out, changes, dict(info, mode="projection"), identical=zero)


if __name__ == "__main__":
    main()
