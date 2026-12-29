"""Stream Muse Glimmer BF16 vision weights into the banz sidecar format."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

SHARD = "model-00012-of-00012.safetensors"
INDEX = "model.safetensors.index.json"
DATA, MANIFEST, NAMES, CONFIG, SUMS = (
    "weights.bf16", "manifest.tsv", "source_names.tsv", "vit.cfg", "SHA256SUMS"
)
FILES = (DATA, MANIFEST, NAMES, CONFIG)
CHUNK = 4 << 20
FULL = (*range(3, 48, 4), 49)
TYPES = ["full_attention" if i in FULL else "window_attention" for i in range(50)]


@dataclass(frozen=True)
class Dimensions:
    dim: int = 1536
    heads: int = 16
    inter: int = 8960
    adapter: int = 4096


MODEL = Dimensions()


def configuration(d=MODEL):
    return dict(model_type="muse_glimmer_vision", layers=50, dim=d.dim, heads=d.heads,
                inter=d.inter, patch=14, channels=3, patch_temporal=2, merge=2,
                lm_dim=6656, adapter_dim=d.adapter, out_hidden_size=4*d.dim,
                pos_emb_height=32, pos_emb_width=32, max_position_embeddings=1024,
                use_ij_pos_encoding=1, rope_theta=10000, eps="1e-05", norm="layer_norm",
                mlp="gelu", window_patches=32, layer_types=",".join(TYPES),
                max_image_tokens=4096, video_compression_ratio=4)


def check_config(src):
    cfg = read_json(src / "config.json")
    v = cfg["vision_config"]
    required = dict(model_type="muse_glimmer_vision", hidden_size=1536,
                    num_hidden_layers=50, intermediate_size=8960, num_attention_heads=16,
                    patch_size=14, patch_temporal=2, merge_size=2, pos_emb_height=32,
                    pos_emb_width=32, use_ij_pos_encoding=True, hidden_act="gelu",
                    layer_norm_eps=1e-5, max_position_embeddings=1024, layer_types=TYPES,
                    video_compression_ratio=4)
    for key, value in required.items():
        if v.get(key) != value:
            raise ValueError(f"unexpected vision_config.{key}")
    if (v["rope_parameters"]["rope_theta"] != 10000 or cfg["out_hidden_size"] != 6144
            or v["rope_parameters"]["rope_type"] not in ("default", "axial")
            or cfg["projector_hidden_size"] != 4096 or cfg["projector_hidden_act"] != "gelu"
            or cfg["text_config"]["hidden_size"] != 6656
            or cfg["text_config"]["rms_norm_eps"] != 1e-5):
        raise ValueError("incompatible RoPE, adapter or text configuration")
    processor = src / "processor_config.json"
    if processor.exists():
        image = read_json(processor)["image_processor"]
        expected = dict(do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True,
                        image_mean=[0.5]*3, image_std=[0.5]*3, max_image_tokens=4096,
                        merge_size=2, patch_size=14, resample=1, rescale_factor=1/255,
                        temporal_patch_size=2)
        for key, value in expected.items():
            if image.get(key) != value:
                raise ValueError(f"unexpected image_processor.{key}")


def schema(d=MODEL):
    """Encoder name -> (checkpoint name, exact dimensions)."""
    h, f, a = d.dim, d.inter, d.adapter
    tower = "model.vision_tower."
    result = {
        "patch.w": (tower + "patch_embedder.patch_embedding.weight", (h, 1176)),
        "pos.w": (tower + "patch_embedder.position_embedding_table.weight", (1024, h)),
        "adapter.fc1.w": ("model.vision_adapter.fc1.weight", (a, 4*h)),
        "adapter.fc2.w": ("model.vision_adapter.fc2.weight", (a, a)),
        "projection.w": ("model.vision_projection.weight", (6656, a)),
    }

    def affine(name, source, *shape):
        result[name + ".w"] = (tower + source + ".weight", shape)
        result[name + ".b"] = (tower + source + ".bias", shape[:1])

    affine("pre", "ln_pre", h)
    affine("post", "ln_post", h)
    for i in range(50):
        prefix, base = f"blk.{i}.", f"layers.{i}."
        for n in ("1", "2"):
            affine(prefix + "n" + n, base + "norm" + n, h)
        for qkv in "qkv":
            affine(prefix + qkv, base + "attn." + qkv + "_proj", h, h)
        affine(prefix + "o", base + "attn.proj", h, h)
        affine(prefix + "fc1", base + "mlp.fc1", f, h)
        affine(prefix + "fc2", base + "mlp.fc2", h, f)
    return dict(sorted(result.items()))


ENCODER = {source: name for name, (source, _) in schema().items()}


def vit_name(source):
    if source not in ENCODER:
        raise ValueError(f"unexpected tensor {source}")
    return ENCODER[source]


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def check_keys(mapping):
    keys = {k for k in mapping if k.startswith("model.vision_")}
    if keys != ENCODER.keys():
        raise ValueError(f"vision key mismatch: missing {sorted(ENCODER.keys()-keys)[:3]}, "
                         f"extra {sorted(keys-ENCODER.keys())[:3]}")
    return keys


def check_index(src):
    mapping = read_json(src / INDEX)["weight_map"]
    if any(mapping[k] != SHARD for k in check_keys(mapping)):
        raise ValueError(f"expected all vision tensors in {SHARD}")


@dataclass(frozen=True)
class Row:
    name: str
    source: str
    shape: tuple[int, ...]
    offset: int  # bytes
    size: int


def layout(d=MODEL):
    cursor = 0
    rows = []
    for name, (source, shape) in schema(d).items():
        cursor = (cursor + 255) & ~255
        size = math.prod(shape) * 2
        rows.append(Row(name, source, shape, cursor, size))
        cursor += size
    return rows


def metadata(rows, d):
    manifest = "".join(f"{r.name}\t{r.offset//2}\t{r.size//2}\t"
                       f"{','.join(map(str, r.shape))}\n" for r in rows)
    names = "".join(f"{r.name}\t{r.source}\n" for r in rows)
    cfg = "".join(f"{k}={v}\n" for k, v in configuration(d).items())
    return {MANIFEST: manifest.encode(), NAMES: names.encode(), CONFIG: cfg.encode()}


def scan(file, rows):
    """Check all ranges, including unselected text, before reading any tensor."""
    length = file.seek(0, 2)
    file.seek(0)
    raw = file.read(8)
    if len(raw) != 8:
        raise ValueError("missing safetensors header")
    n, = struct.unpack("<Q", raw)
    if not 2 <= n <= min(100_000_000, length-8):
        raise ValueError("invalid safetensors header length")
    header = json.loads(file.read(n), object_pairs_hook=unique)
    header.pop("__metadata__", None)
    check_keys(header)
    spans = []
    offsets = {}
    for key, tensor in header.items():
        start, end = tensor["data_offsets"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= length-8-n:
            raise ValueError(f"invalid bounds for {key}")
        spans.append((start, end))
        offsets[key] = 8 + n + start
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("overlap or gap in safetensors payload")
        cursor = end
    if cursor != length-8-n:
        raise ValueError("unindexed safetensors bytes")
    for r in rows:
        t = header[r.source]
        start, end = t["data_offsets"]
        if (t["dtype"] != "BF16" or end-start != r.size or tuple(t["shape"]) != r.shape
                or any(type(x) is not int for x in t["shape"])):
            raise ValueError(f"wrong dtype, shape or size for {r.source}")
    return offsets


def blocks(file, size):
    while size:
        block = file.read(min(CHUNK, size))
        if not block:
            raise ValueError("truncated tensor")
        yield block
        size -= len(block)


def sums(side):
    lines = []
    for name in FILES:
        digest = hashlib.sha256()
        with (side / name).open("rb") as file:
            for block in iter(lambda: file.read(CHUNK), b""):
                digest.update(block)
        lines.append(f"{digest.hexdigest()}  {name}\n")
    return "".join(lines).encode()


def pack(src, side, d=MODEL):
    rows = layout(d)
    check_index(src)
    if d == MODEL:
        check_config(src)
    with (src / SHARD).open("rb") as file:
        offsets = scan(file, rows)
        if side.exists() and (not side.is_dir() or any(side.iterdir())):
            raise ValueError("output must be absent or empty")
        side.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".vision-", dir=side.parent))
        try:
            with (stage / DATA).open("wb") as out:
                for r in rows:
                    file.seek(offsets[r.source])
                    out.write(bytes(r.offset-out.tell()))
                    for block in blocks(file, r.size):
                        out.write(block)
            for name, data in metadata(rows, d).items():
                (stage / name).write_bytes(data)
            (stage / SUMS).write_bytes(sums(stage))
            if side.exists():
                side.rmdir()
            stage.rename(side)
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def verify(side, src=None, d=MODEL):
    rows = layout(d)
    expected = metadata(rows, d)
    for name, data in expected.items():
        if (side / name).stat().st_size != len(data) or (side / name).read_bytes() != data:
            raise ValueError(f"invalid {name}")
    if (side / DATA).stat().st_size != rows[-1].offset + rows[-1].size:
        raise ValueError("invalid weights length")
    if (side / SUMS).stat().st_size > 512 or (side / SUMS).read_bytes() != sums(side):
        raise ValueError("SHA256 mismatch")
    if src is not None:
        check_index(src)
        if d == MODEL:
            check_config(src)
        with (src / SHARD).open("rb") as file, (side / DATA).open("rb") as packed:
            offsets = scan(file, rows)
            for r in rows:
                file.seek(offsets[r.source])
                packed.seek(r.offset)
                for block in blocks(file, r.size):
                    if packed.read(len(block)) != block:
                        raise ValueError(f"source mismatch for {r.source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    src, side = args.src_dir, args.out_dir
    if src is None and not args.verify_only:
        parser.error("--src-dir required for packing or dry run")
    if side is None and not args.dry_run:
        parser.error("--out-dir required for packing or verification")
    rows = layout()
    try:
        if args.dry_run:
            check_index(src)
            check_config(src)
            status = "index + config only (shard absent)"
            if (src / SHARD).exists():
                with (src / SHARD).open("rb") as file:
                    scan(file, rows)
                status = "index + config + shard header"
        elif args.verify_only:
            verify(side, src)
            status = "verified against source" if src else "verified sidecar"
        else:
            pack(src, side)
            status = "packed"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(f"{status}: {len(rows)} tensors, {sum(r.size for r in rows):,} payload bytes, "
          f"{rows[-1].offset+rows[-1].size:,} file bytes")


if __name__ == "__main__":
    main()
