# numpy reference of the grouped head ring attention (kernels/src/banz_ring_attn_f8_bf16.c) on random data.
#   ref_ring_attn.py list <kind>        lines "seed splits case" (splits 0: the plan's own); the longest chat only for f8
#   ref_ring_attn.py make <case> <seed> <folder>    writes the launch's inputs (raw little endian files and shape.txt)
#   ref_ring_attn.py check <case> <seed> <folder>   compares out.bin with the reference; prints the case line
# A last word "bf16" after make and check is the matrix engine's form (../grouped_mme): the row scales are BF16 values and
# the reference reads each key and value as code times scale rounded once to BF16, as that form declares. The error against
# the exact products is printed beside it.
# A last word "fp4" is the 4 bit form (banz_ring_attn_fp4_bf16): keys and values in FP4 pages. The step's own rows are left
# out of the pages the launch gets; banz_ring_kv_write_fp4 writes them first, and check compares every byte of the pages.
# "fp4_read" is the same with the step's rows in the pages already (../grouped_mme).
# The reference works on positions only: it keeps every key a chat ever wrote and picks the window by position. The
# card memory is made by writing the same keys in order into the chat's blocks, so ring wrap, stale rows and scattered
# blocks exist only on the kernel's side. Unwritten rows hold loud keys, so a read outside the window shows.
import sys

import numpy as np

HEAD, BLOCK = 128, 128

# heads, kv heads, window (0: all keys), rows one step writes, query positions a chat, padding rows, query gain, fault
CASES = {
    "window_1card": (32, 2, 2048, 1, [[0], [2046], [2047], [2048], [5000]], 1, 1.0, ""),
    "window_1card_1chat": (32, 2, 2048, 1, [[4351]], 0, 1.0, ""),
    "window_4cards_checks": (8, 1, 2048, 8, [range(2172, 2180), range(4345, 4353), range(3, 11)], 0, 1.0, ""),
    "window_1card_checks": (32, 2, 2048, 16, [range(1144, 1160)], 0, 1.0, ""),  # a drafter's block over the edge of a page
    "window_8cards": (4, 1, 2048, 1, [[2175], [2176], [9000]], 3, 1.0, ""),
    "window_small": (8, 2, 100, 4, [range(97, 101), range(254, 258), range(1000, 1004)], 2, 1.0, ""),
    "window_blocks": (8, 1, 256, 1, [[255], [256], [383], [384], [511]], 0, 1.0, ""),
    "window_sharp": (8, 1, 2048, 1, [[2047], [3000], [6001]], 1, 12.0, ""),
    "full_1card_mixed": (32, 2, 0, 1, [[0], [126], [127], [128], [3000]], 2, 1.0, ""),
    "full_4cards_long": (8, 1, 0, 1, [[13999]], 0, 1.0, ""),
    "full_4cards_131072": (8, 1, 0, 1, [[131071]], 0, 1.0, ""),
    "full_4cards_checks": (8, 1, 0, 8, [range(4090, 4098), range(1, 9)], 0, 1.0, ""),
    "full_sharp": (16, 2, 0, 1, [[2500], [700]], 0, 12.0, ""),
    "lost_block": (8, 1, 0, 1, [[1000], [300]], 0, 1.0, "lost_block"),
    "ring_too_short": (8, 1, 2048, 1, [[2500], [100]], 0, 1.0, "ring_too_short"),
}
LONGEST = "full_4cards_131072"
# Prompt pieces, the rows of a chat side by side (../grouped_mme, share): the first at the start, the edge of a window
# and of a block inside a piece, a wrapped ring.
PIECES = {
    "piece_window": (8, 2, 2048, 16, [range(2040, 2056), range(4600, 4616), range(0, 16)], 0, 1.0, ""),
    "piece_full": (8, 2, 0, 16, [range(1016, 1032), range(0, 16)], 0, 1.0, ""),
    "piece_sharp": (16, 1, 256, 32, [range(250, 282), range(700, 732)], 0, 12.0, ""),
    "piece_block": (32, 8, 2048, 16, [range(1144, 1160)], 0, 1.0, ""),  # a drafter's block: more key heads, one unit each
}
# The same with 16 query heads a key head, a line of the merge by lines: a window that fills inside a piece (2,047 to
# 2,050 keys), one far into a chat, and full layers over more than one wave.
LINE_PIECES = {
    "line_window": (32, 2, 2048, 16, [range(2040, 2056), range(4600, 4616)], 0, 1.0, ""),
    "line_full": (32, 2, 0, 16, [range(1016, 1032), range(4990, 5006)], 0, 1.0, ""),
    "line_sharp": (32, 2, 0, 16, [range(3000, 3016)], 0, 12.0, ""),
    "line_block": (32, 8, 2048, 16, [range(1144, 1160)], 0, 1.0, ""),  # a drafter's block: a quarter of a line a key head
}
# Whole pieces, all rows of one chat on one copy of the keys (../grouped_mme, piece): the edges of a window of 2,048 inside a
# piece, a deep chat, two key heads or one, sharp queries, a lost block.
WHOLE = {
    "whole_window": (8, 2, 2048, 256, [range(1900, 2156)], 0, 1.0, ""),
    "whole_window_deep": (8, 2, 2048, 64, [range(9000, 9064)], 0, 1.0, ""),
    "whole_full": (8, 2, 0, 256, [range(3000, 3256)], 0, 1.0, ""),
    "whole_full_deep": (8, 2, 0, 32, [range(14000, 14032)], 0, 1.0, ""),
    "whole_start": (8, 1, 0, 64, [range(0, 64)], 0, 1.0, ""),
    "whole_sharp": (16, 2, 0, 64, [range(2500, 2564)], 0, 12.0, ""),
    "whole_very_sharp": (8, 1, 0, 64, [range(2500, 2564)], 0, 60.0, ""),
    "whole_lost": (8, 1, 0, 64, [range(1000, 1064)], 0, 1.0, "lost_blocks"),
}


def bf16(x):
    """x rounded to BF16 (nearest, ties to even): the bits and the values."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


def fp8_values():
    """The finite magnitudes of the card's FP8 with 4 exponent and 3 mantissa bits, by code 0 to 0x77."""
    code = np.arange(0x78)
    e, m = code >> 3, code & 7
    return np.where(e == 0, m * 2.0**-9, (8 + m) * 2.0 ** (e - 10.0))


def quantize(rows, bf16_scales=False):
    """Rows [..., 128] to FP8 codes and one FP32 scale a row; also the values the card's memory stands for."""
    table = fp8_values()
    scale = np.maximum(np.abs(rows).max(-1) / 240.0, 1e-12).astype(np.float32)
    scale = bf16(scale)[1] if bf16_scales else scale
    mag = np.abs(rows) / scale[..., None].astype(np.float64)
    hi = np.clip(np.searchsorted(table, mag), 1, len(table) - 1)
    code = np.where(mag - table[hi - 1] <= table[hi] - mag, hi - 1, hi)
    values = np.sign(rows) * table[code] * scale[..., None]
    return (code | np.where(rows < 0, 0x80, 0)).astype(np.uint8), scale, values


FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
LINES = 34  # a page of 128 rows: 32 lines of codes, 2 of scales


def quantize_fp4(rows):
    """Rows [..., 128] rounded to BF16, then to FP4 codes and a scale byte a 32 values; also the values they stand for."""
    x = bf16(rows)[1].reshape(*rows.shape[:-1], 4, 32)
    sixth = np.abs(x).max(-1) * np.float32(1.0 / 6.0)
    up = ((sixth.view(np.uint32) + 0xFFFFF) & 0xFFF00000).view(np.float32)
    scale = np.clip(up, np.float32(2.0**-19), np.float32(7680.0))
    byte = ((scale.view(np.uint32) >> 16) - 0x3600) >> 4
    mag = np.abs(x) / scale[..., None].astype(np.float64)
    code = (mag[..., None] > (FP4[1:] + FP4[:-1]) / 2).sum(-1)
    values = np.sign(x) * FP4[code] * scale[..., None].astype(np.float64)
    code = code | np.where((x < 0) & (code > 0), 8, 0)
    return code.astype(np.uint8).reshape(rows.shape), byte.astype(np.uint8), values.reshape(rows.shape)


def pages(code, byte):
    """Codes [pages, 128, 128] and scale bytes [pages, 128, 4] as the pages' bytes [pages, LINES, 256]."""
    out = np.zeros((len(code), LINES, 256), np.uint8)
    group = code.reshape(-1, 128, 4, 32).astype(np.uint16)
    lanes = group[:, :, 0] | group[:, :, 1] << 4 | group[:, :, 2] << 8 | group[:, :, 3] << 12
    out[:, :32] = lanes.astype("<u2").view(np.uint8).reshape(-1, 32, 256)
    out[:, 32:] = byte.reshape(-1, 2, 256)
    return out


class Launch:
    def __init__(self, name, seed, form=""):
        self.form = "fp4" if form.startswith("fp4") else form
        self.bf16_form = form == "bf16"
        self.heads, self.kv, self.window, self.step, chats, pad, gain, self.fault = {**CASES, **PIECES, **LINE_PIECES, **WHOLE}[name]
        self.g = np.random.default_rng(1000 * seed + sum(map(ord, name)))
        self.chats = [list(c) for c in chats]
        self.rows = [(c, p) for c, ps in enumerate(self.chats) for p in ps] + [(-1, -1)] * pad
        q = self.g.normal(size=(len(self.rows), self.heads, HEAD)) * gain
        self.q_bits, self.q = bf16(q)
        self.k, self.v = zip(*(self.keys(c) for c in range(len(self.chats))))
        self.ring = 0
        if self.window:
            self.ring = -(-(self.window + self.step - 1) // BLOCK)
            self.ring -= 4 if self.fault == "ring_too_short" else 0
        self.fill_memory()

    def first(self, pos):
        return max(0, pos + 1 - self.window) if self.window else 0

    def keys(self, chat):
        """Every key and value of a chat by position; the keys just outside each row's window answer its query loudly."""
        n = self.chats[chat][-1] + 1
        k = self.g.normal(size=(n, self.kv, HEAD)) * self.g.uniform(0.2, 3.0, size=(n, self.kv, 1))
        v = self.g.normal(size=(n, self.kv, HEAD)) * self.g.uniform(0.2, 3.0, size=(n, self.kv, 1))
        for row, (c, pos) in enumerate(self.rows):
            for p in (self.first(pos) - 1, pos + 1):
                if c == chat and 0 <= p < n:
                    k[p] = 2.0 * self.q[row, :: self.heads // self.kv]
        return k, v

    def fill_memory(self):
        need = [self.ring or -(-len(k) // BLOCK) for k in self.k]
        total = sum(need) + 3
        place = self.g.permutation(total)
        loud = self.g.normal(size=(total, self.kv, BLOCK, HEAD)) * 9.0
        pack = quantize_fp4 if self.form == "fp4" else lambda x: quantize(x, self.bf16_form)
        self.kf, self.ks, _ = pack(loud)
        self.vf, self.vs, _ = pack(loud * 7.0)
        self.cols = max(need)
        self.table = np.full((len(self.rows), self.cols), -1, np.int32)
        self.kq, self.vq, at = [], [], 0
        for c, blocks in enumerate(need):
            mine = place[at : at + blocks]
            at += blocks
            self.table[[r for r, x in enumerate(self.rows) if x[0] == c], :blocks] = mine
            for src, codes, scales, seen in ((self.k[c], self.kf, self.ks, self.kq), (self.v[c], self.vf, self.vs, self.vq)):
                code, scale, values = pack(src)
                seen.append(values)
                for p in range(len(src)):  # in the order written: a ring row keeps its newest key
                    b = mine[(p // BLOCK) % blocks]
                    codes[b, :, p % BLOCK], scales[b, :, p % BLOCK] = code[p], scale[p]
        if self.fault == "lost_block":
            self.table[0, 2] = -1
        if self.fault == "lost_blocks":
            self.table[:, 2] = -1

    def reference(self, exact=True):
        if not exact:
            kept = self.kq, self.vq
            self.kq, self.vq = ([bf16(x)[1].astype(np.float64) for x in side] for side in kept)
            out = self.reference()
            self.kq, self.vq = kept
            return out
        out = np.zeros((len(self.rows), self.heads, HEAD))
        for row, (c, pos) in enumerate(self.rows):
            if c < 0:
                continue
            span = slice(self.first(pos), pos + 1)
            for h in range(self.heads):
                kv = h * self.kv // self.heads
                s = self.kq[c][span, kv] @ self.q[row, h].astype(np.float64) / np.sqrt(HEAD)
                p = np.exp(s - s.max())
                out[row, h] = p @ self.vq[c][span, kv] / p.sum()
        return out

    def write_fp4(self, folder):
        """The pages before the step's writes, after them, and the inputs of the two writes: a row a (step row, head)."""
        ring = self.ring or 1 << 30
        written = [(r, c, p) for r, (c, p) in enumerate(self.rows)] if not self.fault else []
        for tag, codes, scales, src in (("k", self.kf, self.ks, self.k), ("v", self.vf, self.vs, self.v)):
            pages(codes.reshape(-1, 128, 128), scales.reshape(-1, 128, 4)).tofile(f"{folder}/{tag}_after.bin")
            for r, c, p in written:
                if c >= 0:
                    b = self.table[r, p // BLOCK % ring]
                    codes[b, :, p % BLOCK], scales[b, :, p % BLOCK] = 0x5, 0xA5
            pages(codes.reshape(-1, 128, 128), scales.reshape(-1, 128, 4)).tofile(f"{folder}/{tag}f.bin")
            rows = np.stack([src[c][p] if c >= 0 else np.ones((self.kv, HEAD)) for _, c, p in written] or [np.ones((self.kv, HEAD))])
            bf16(rows)[0].tofile(f"{folder}/{tag}_src.bin")
        at = [(p % BLOCK, self.table[r, p // BLOCK % ring] * self.kv + h) if p >= 0 else (-1, -1)
              for r, _, p in written for h in range(self.kv)] or [(-1, -1)] * self.kv
        np.array(at, np.int32).tofile(f"{folder}/w_at.bin")

    def write(self, folder):
        for name in ("q_bits", "kf", "ks", "vf", "vs", "table"):
            getattr(self, name).tofile(f"{folder}/{name}.bin")
        if self.form == "fp4":
            self.write_fp4(folder)
        meta = np.array([[p + 1, p, 0, 0] if c >= 0 else [0, -1, 0, 0] for c, p in self.rows], np.int32)
        meta.tofile(f"{folder}/meta.bin")
        longest = max(p for _, p in self.rows) + 1
        numbers = (self.heads, self.kv, len(self.rows), self.kf.shape[0], self.cols, self.window, self.ring, longest)
        with open(f"{folder}/shape.txt", "w", encoding="ascii") as f:
            f.write(" ".join(map(str, numbers)) + "\n")


def worst_error(got, want):
    err = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    return float(err.max()) if err.size else 0.0


def pages_differ(folder):
    return sum(int((np.fromfile(f"{folder}/{t}_out.bin", np.uint8) != np.fromfile(f"{folder}/{t}_after.bin", np.uint8)).sum())
               for t in "kv")


def check(name, seed, folder, form):
    """Error of each row and head against its own size. The weights and the result round to BF16 (at most 0.4 percent of a value each,
    0.16 in the mean); the bar is 0.6 percent."""
    run = Launch(name, seed, form)
    bf16_form = form == "bf16"
    bits = np.fromfile(f"{folder}/out.bin", np.uint16).reshape(len(run.rows), run.heads, HEAD)
    got = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    want = run.reference(exact=not bf16_form)
    every = range(len(run.rows))
    lost = {"lost_block": [0], "lost_blocks": every, "ring_too_short": every}.get(run.fault, [])
    real = [r for r, x in enumerate(run.rows) if x[0] >= 0 and r not in lost]
    pads = [r for r, x in enumerate(run.rows) if x[0] < 0]
    worst = worst_error(got[real], want[real])
    ok = bool(np.isnan(got[lost]).all()) and not got[pads].any() and worst < 6e-3
    if form == "fp4" and not run.fault:
        differ = pages_differ(folder)
        ok = ok and differ == 0
        print(f"pages: {differ} bytes differ")
    exact = f" (exact keys {worst_error(got[real], run.reference()[real]):.2e})" if bf16_form else ""
    print(f"case {name} seed {seed} rows {len(run.rows)} worst_error {worst:.2e}{exact} {'EQUAL' if ok else 'DIFF'}")


def main():
    form = sys.argv[-1] if sys.argv[-1] in ("bf16", "fp4", "fp4_read") else ""
    if sys.argv[1] == "list":
        kind   = sys.argv[2]
        pieces = WHOLE if "piece" in kind else LINE_PIECES if kind.startswith("lines_") else PIECES if kind.startswith("share") else None
        for name in pieces if pieces else [c for c in CASES if CASES[c][2] > 0 or kind != "wide"]:
            runs = ["0 0"] if name == LONGEST else ["0 0", "1 1", "1 5"]
            for run in runs if name != LONGEST or sys.argv[2] in ("f8", "fp4") else []:
                print(run, name)
    elif sys.argv[1] == "make":
        Launch(sys.argv[2], int(sys.argv[3]), form).write(sys.argv[4])
    else:
        check(sys.argv[2], int(sys.argv[3]), sys.argv[4], form)


if __name__ == "__main__":
    main()
