"""Packs recorded router picks (router_ids / router_weights .npy dumps, one file pair a layer and phase) into
real_picks.bin for the list route simulator check: "LRP1", top_k, expert count, dump count, rows of each dump, then
every id as I32 and every weight as F32, rows in dump order.

usage: python3 -I make_real_picks.py <dump folder> <expert count> <out file>
"""
import glob
import os
import struct
import sys

import numpy as np


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    root, experts, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob(os.path.join(root, "**", "*.router_ids.npy"), recursive=True))
    ids, weights, rows = [], [], []
    for f in files:
        a = np.load(f).astype(np.int64)
        w = np.load(f.replace("router_ids", "router_weights")).astype(np.float32)
        if a.ndim != 2 or a.shape != w.shape or a.min() < 0 or a.max() >= experts:
            raise SystemExit(f"refuse {f}: shape {a.shape} / {w.shape} or ids out of 0..{experts - 1}")
        ids.append(a.astype(np.int32))
        weights.append(w)
        rows.append(a.shape[0])
    if not files:
        raise SystemExit(f"no router_ids dumps under {root}")
    top_k = ids[0].shape[1]
    if any(a.shape[1] != top_k for a in ids):
        raise SystemExit("dumps differ in picks a row")
    with open(out, "wb") as fh:
        fh.write(struct.pack("<4I", 0x3150524C, top_k, experts, len(rows)))
        fh.write(struct.pack(f"<{len(rows)}I", *rows))
        fh.write(np.concatenate(ids).astype("<i4").tobytes())
        fh.write(np.concatenate(weights).astype("<f4").tobytes())
    print(f"{out}: {len(rows)} dumps, {sum(rows)} rows, {top_k} picks a row, {experts} experts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
