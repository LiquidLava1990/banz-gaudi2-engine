#!/usr/bin/env python3
"""How far a pack's block scaled FP8 weights are from the model's own (every tensor with a scale per block, any rank count).

The model stores OCP FP8 codes with one scale a block; the pack stores the card's FP8 (largest value 240) with its scales.
Both are expanded in FP32 and compared. Names, shapes, cuts and scales come from the files; nothing about a model is known here.

Use: python3 -I tools/banz_pack_block_error.py MODEL_DIR PACK_DIR --out rows.json [--match REGEX] [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack  # noqa: E402
import banz_ref_dense_window as files  # noqa: E402

TRANSPOSED = ("n_fastest", "c2_per_nblk128")  # stored [K, N], the model has [N, K]
_OCP = np.asarray(banz_pack.build_fp8_e4m3_to_f32_table(False), np.float32)
_CARD = np.asarray(banz_pack.build_fp8_e4m3_to_f32_table(True), np.float32)


def _raw(path: Path, offset: int, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    kind = np.uint8 if dtype == "F8_E4M3" else np.dtype("<f4")
    return np.fromfile(path, kind, int(np.prod(shape)), offset=offset).reshape(shape)


def expand(codes: np.ndarray, scale: np.ndarray, table: np.ndarray) -> np.ndarray:
    """FP32 weights of codes [N, K] with one scale a block."""
    rows, cols = (-(-c // s) for c, s in zip(codes.shape, scale.shape))
    grid = np.repeat(np.repeat(scale, rows, 0), cols, 1)[: codes.shape[0], : codes.shape[1]]
    return table[codes] * grid


class PackBlocks:
    """The pack's rank files; a cut tensor is joined on its cut axis."""

    def __init__(self, pack_dir: Path) -> None:
        self.pieces: dict[str, dict[int, tuple[Path, dict[str, Any]]]] = {}
        for rank in json.loads((pack_dir / "manifest.json").read_text())["ranks"]:
            path = pack_dir / rank["file"]
            for t in files.read_bnzw_toc(path):
                self.pieces.setdefault(t["name"], {})[int(t.get("shard_index") or 0)] = (path, t)

    def turned(self, name: str) -> bool:
        """Whether the tensor is stored [K, N]; a layout that is not known here is an error."""
        layout = next(iter(self.pieces[name].values()))[1].get("layout")
        if layout is not None and layout not in TRANSPOSED:
            raise ValueError(f"{name}: layout {layout!r} is not known here; known: {', '.join(TRANSPOSED)}")
        return layout is not None

    def shape(self, name: str) -> tuple[int, ...]:
        """The whole tensor's shape as the model orders it, from the index alone."""
        entries = [t for _, t in self.pieces[name].values()]
        shape = list(entries[0]["shape"])
        if len(entries) > 1:
            axis = int(entries[0]["shard_axis"])
            shape[axis] = sum(t["shape"][axis] for t in entries)
        return tuple(shape[::-1] if self.turned(name) else shape)

    def get(self, name: str) -> np.ndarray:
        """The whole tensor as the model orders it, [N, K]."""
        parts = [self.pieces[name][i] for i in sorted(self.pieces[name])]
        arrays = [_raw(p, t["abs_offset"], t["dtype"], tuple(t["shape"])) for p, t in parts]
        whole = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=int(parts[0][1]["shard_axis"]))
        return whole.T if self.turned(name) else whole


def error_row(name: str, ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    diff = (got - ref).ravel()
    square, total = float(diff @ diff), float(ref.ravel() @ ref.ravel())
    ids = [int(p) for p in name.split(".") if p.isdigit()]
    return {"name": name, "layer": ids[0] if ids else -1, "expert": ids[1] if len(ids) > 1 else -1,
            "part": name.split(".")[-2], "square": square, "total": total,
            "rel_err": math.sqrt(square / total) if total else 0.0,
            "changed": float(np.count_nonzero(diff)) / diff.size}


def measure(model_dir: Path, pack_dir: Path, names: list[str]) -> list[dict[str, Any]]:
    model, pack, rows = files.SafetensorsSource(model_dir), PackBlocks(pack_dir), []
    for name in names:
        w, s = model.pieces[name], model.pieces[banz_pack.synthetic_scale_name_for(name)]
        ref = expand(_raw(w.path, w.offset, w.dtype, w.shape), _raw(s.path, s.offset, s.dtype, s.shape), _OCP)
        got = expand(pack.get(name), pack.get(banz_pack.synthetic_scale_name_for(name)), _CARD)
        rows.append(error_row(name, ref, got))
    return rows


def block_names(model_dir: Path, pack_dir: Path, match: str) -> list[str]:
    """Every FP8 weight of the model with block scales; one that the pack lacks is an error, not a gap."""
    model, pack = files.SafetensorsSource(model_dir), PackBlocks(pack_dir)
    names = [n for n, p in model.pieces.items() if p.dtype == "F8_E4M3"
             and banz_pack.synthetic_scale_name_for(n) in model.pieces and re.search(match, n)]
    lost = [n for n in names if n not in pack.pieces]
    if lost:
        raise ValueError(f"{len(lost)} block scaled weights are not in the pack, first {lost[0]}")
    for n in names:
        if pack.shape(n) != tuple(model.pieces[n].shape):
            raise ValueError(f"{n}: shape {pack.shape(n)} in the pack, {tuple(model.pieces[n].shape)} in the model")
    return sorted(names, key=banz_pack._natural_key)


def summary(rows: list[dict[str, Any]], key: str) -> dict[Any, dict[str, float]]:
    groups: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {k: {"rel_err": math.sqrt(sum(r["square"] for r in g) / max(sum(r["total"] for r in g), 1e-300)),
                "least": min(r["rel_err"] for r in g), "most": max(r["rel_err"] for r in g),
                "changed": sum(r["changed"] for r in g) / len(g), "tensors": len(g)} for k, g in groups.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--match", default="")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    names = block_names(a.model_dir, a.pack_dir, a.match)
    cuts = [names[i:: a.jobs] for i in range(a.jobs)]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [r for part in pool.map(measure, [a.model_dir] * a.jobs, [a.pack_dir] * a.jobs, cuts) for r in part]
    a.out.write_text(json.dumps(rows))
    for key in ("part", "layer"):
        for k, v in sorted(summary(rows, key).items()):
            print(key, k, " ".join(f"{n}={x:.6g}" for n, x in v.items()))
    print("all", summary([dict(r, all=0) for r in rows], "all")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
