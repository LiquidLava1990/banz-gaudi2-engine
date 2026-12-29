#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Holds a dump of banz_decoder_runner against the CPU reference (banz_ref_dense_window.py), layer by layer.

  banz_decoder_compare.py --reference DIR --dump DIR [--stream-limit 0.2] [--first-limit 0.15] [--prompt-rows N]

The reference folder has embed.npy, Lnn.resid_out.npy and logits_raw.npy, one row a token. Prints, a layer, the
relative error |engine - reference| / |reference| of the worst token of the prompt pass and of the decode steps after
row N (BF16 rounding alone reached 0.10 after 8 layers of a made up model, a wrong query scale 0.57 after the first),
names the first layer past the limit, and says where the picked tokens differ. The last line is COMPARE PASS
(every layer inside its limit and the last token's pick equal) or COMPARE FAIL. Exit 0 or 1; 2 for unusable input.

The embedding and the first layer have a limit of their own: that layer starts from the exact embedding, so nothing
before it excuses an error (the engine's roundings in another order reach 0.07 there on a full size model).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np


def bf16_rows(path: Path, width: int) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u2")
    if raw.size == 0 or raw.size % width:
        raise ValueError(f"{path}: {raw.size} values are not whole rows of {width}")
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, width)


def row_errors(got: np.ndarray, want: np.ndarray, name: str) -> np.ndarray:
    if got.shape != want.shape:
        raise ValueError(f"{name}: engine {got.shape}, reference {want.shape}")
    diff = np.linalg.norm(got.astype(np.float64) - want, axis=1)
    err = diff / np.maximum(np.linalg.norm(want.astype(np.float64), axis=1), 1e-30)
    return np.where(np.isfinite(err), err, np.inf)


def reference_streams(ref: Path) -> list:
    layers = sorted((int(m.group(1)), p) for p in ref.glob("L*.resid_out.npy") if (m := re.match(r"L(\d+)\.", p.name)))
    if not layers or [n for n, _ in layers] != list(range(len(layers))):
        raise ValueError(f"{ref}: the layers' resid_out files are not 0 to N")
    return [("embed", ref / "embed.npy")] + [(f"L{n:02d}", p) for n, p in layers]


def engine_logits(dump: Path, rows: int) -> np.ndarray:
    parts = [np.fromfile(p, dtype="<f4") for p in sorted(dump.glob("logits.*.f32"))]
    if not parts or any(p.size == 0 or p.size % rows for p in parts):
        raise ValueError(f"{dump}: no logits of {rows} rows")
    return np.concatenate([p.reshape(rows, -1) for p in parts], axis=1)


def compare_streams(ref: Path, dump: Path, limits: tuple, prompt: int) -> tuple:
    first_bad, rows = None, 0
    print("layer   prompt pass   decode steps")
    for i, (name, path) in enumerate(reference_streams(ref)):
        want = np.load(path)
        err = row_errors(bf16_rows(dump / f"stream.{i}.bf16", want.shape[1]), want, name)
        rows = len(err)
        limit = min(limits) if i < 2 else limits[1]
        steps = f"{err[prompt:].max():12.5f}" if 0 < prompt < rows else "           -"
        print(f"{name:6s} {err[:prompt or rows].max():12.5f}   {steps}{'   PAST THE LIMIT' if err.max() > limit else ''}")
        if first_bad is None and err.max() > limit:
            first_bad = f"{limit}: {name}, token {int(np.argmax(err > limit))}, error {err.max():.4f}"
    return first_bad, rows


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--stream-limit", type=float, default=0.2)
    ap.add_argument("--first-limit", type=float, default=0.15, help="for the embedding and the first layer")
    ap.add_argument("--prompt-rows", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        first_bad, rows = compare_streams(a.reference, a.dump, (a.first_limit, a.stream_limit), a.prompt_rows)
        want = np.load(a.reference / "logits_raw.npy")
        got = engine_logits(a.dump, rows)[:, : want.shape[1]]
        logit_err = row_errors(got, want, "logits_raw")
    except (OSError, ValueError) as e:
        print(f"COMPARE UNUSABLE: {e}")
        return 2
    picks, right = got.argmax(axis=1), want.argmax(axis=1)
    differ = np.flatnonzero(picks != right)
    print(f"logits error: worst token {logit_err.max():.5f}, last token {logit_err[-1]:.5f}")
    print(f"picks equal: {rows - len(differ)} of {rows}" + (f", first difference at token {differ[0]}" if len(differ) else ""))
    print(f"next token: engine {picks[-1]}, reference {right[-1]}")
    ok = first_bad is None and picks[-1] == right[-1]
    if first_bad is not None:
        print(f"first layer past {first_bad}")
    print("COMPARE PASS" if ok else "COMPARE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
