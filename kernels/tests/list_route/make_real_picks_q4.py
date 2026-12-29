"""Packs recorded router ids of the 256 expert, top 8 model (route capture CSV: "ROUTE_IDS,<rows>,<step>,<layer>,
<rows x 8 ids>", one line a layer and step) into the LRP1 file of the list route simulator check, one dump a line.
The capture holds ids only: each row gets 8 finite weights from a fixed formula (falling, summing to 1), which the
kernel copies as bits, so they test the copy path; routing comes from the recorded ids alone.
Optional step stride N keeps the steps 1, 1 + N, 1 + 2N, ... with every layer and row count of each; the committed
real_picks_q4.bin is N = 16 of sol-compact-r4/route918QWEN.csv (66 steps x 40 layers x rows 1, 8, 16, 32: steps 1,
17, 33, 49, 65, so 800 dumps, 11,400 rows).

usage: python3 -I make_real_picks_q4.py <route csv> <out file> [step stride, default 1]
"""
import struct
import sys

TOP_K = 8
EXPERTS = 256


def row_weights(line_no: int, row: int) -> list:
    raw = [1.0 / (1.0 + k + ((line_no * 131 + row * 17 + k * 7) % 5) * 0.1) for k in range(TOP_K)]
    total = sum(raw)
    return [x / total for x in raw]


def read_dumps(path: str, stride: int) -> tuple:
    rows, ids, weights = [], [], []
    with open(path, encoding="ascii") as fh:
        for line_no, line in enumerate(fh):
            parts = line.strip().split(",")
            if len(parts) < 5 or parts[0] != "ROUTE_IDS" or (int(parts[2]) - 1) % stride != 0:
                continue
            n = int(parts[1])
            vals = [int(v) for v in parts[4:]]
            if n < 1 or len(vals) != n * TOP_K or min(vals) < 0 or max(vals) >= EXPERTS:
                raise SystemExit(f"refuse line {line_no + 1}: rows {n}, {len(vals)} ids")
            rows.append(n)
            ids.extend(vals)
            for r in range(n):
                weights.extend(row_weights(line_no, r))
    if not rows:
        raise SystemExit(f"no ROUTE_IDS lines in {path}")
    return rows, ids, weights


def step_stride(argv: list) -> int:
    """The optional step stride (1 when absent); 0 when the arguments are wrong."""
    if len(argv) == 3:
        return 1
    if len(argv) == 4 and argv[3].isdigit() and int(argv[3]) > 0:
        return int(argv[3])
    return 0


def main() -> int:
    stride = step_stride(sys.argv)
    if stride == 0:
        print(__doc__)
        return 2
    rows, ids, weights = read_dumps(sys.argv[1], stride)
    with open(sys.argv[2], "wb") as fh:
        fh.write(struct.pack("<4I", 0x3150524C, TOP_K, EXPERTS, len(rows)))
        fh.write(struct.pack(f"<{len(rows)}I", *rows))
        fh.write(struct.pack(f"<{len(ids)}i", *ids))
        fh.write(struct.pack(f"<{len(weights)}f", *weights))
    print(f"{sys.argv[2]}: {len(rows)} dumps, {sum(rows)} rows, {TOP_K} picks a row, {EXPERTS} experts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
