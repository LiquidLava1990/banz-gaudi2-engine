"""The block error tool against packs with a known error: the card's own range (halved codes) and one scale per output block.
Use: python3 -I tools/test_banz_pack_block_error.py (or -m pytest -q)"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack  # noqa: E402
import banz_pack_block_error as pbe  # noqa: E402

NAME = "model.layers.5.mlp.experts.7.gate_proj.weight"
SCALE = NAME + "_scale_inv"
N, K = 256, 512


def _model(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = rng.integers(0x10, 0x7F, (N, K), dtype=np.uint8) | (rng.integers(0, 2, (N, K), dtype=np.uint8) << 7)
    return codes, rng.uniform(1e-4, 3e-4, (N // 128, K // 128)).astype("<f4")


def _write_pack(path: Path, codes: np.ndarray, scale: np.ndarray, world: int) -> None:
    """Rank files of an N-fastest pack, the output axis cut over the ranks."""
    ranks = []
    for r in range(world):
        c = np.ascontiguousarray(np.split(codes.T, world, axis=1)[r])
        s = np.ascontiguousarray(np.split(scale.T, world, axis=1)[r])
        toc, data = [], b""
        for name, arr, dt in ((NAME, c, "F8_E4M3"), (SCALE, s, "F32")):
            toc.append({"name": name, "offset": len(data), "nbytes": arr.nbytes, "dtype": dt, "shape": list(arr.shape),
                        "shard_mode": "shard" if world > 1 else "rep", "shard_axis": 1 if world > 1 else -1,
                        "shard_index": r, "layout": "n_fastest"})
            data += arr.tobytes()
        text = json.dumps({"tensors": toc}).encode()
        head = struct.pack(banz_pack.HEADER_FMT, banz_pack.MAGIC, 2, 5, r, world, 0, len(toc),
                           banz_pack.HEADER_SIZE, len(text), banz_pack.HEADER_SIZE + len(text), len(data))
        (path / f"rank{r}.bnzw").write_bytes(head + text + data)
        ranks.append({"rank": r, "file": f"rank{r}.bnzw"})
    (path / "manifest.json").write_text(json.dumps({"world_size": world, "ranks": ranks}))


def test_a_shape_that_does_not_fit_stops_before_the_measuring() -> None:
    codes, scale, _ = banz_pack.shift_ocp_e4m3_blocks_to_g2(*_model())
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        d = Path(tmp)
        _write_model(d)
        _write_pack(d, codes, scale, 2)
        assert pbe.block_names(d, d, "") == [NAME]
        _write_pack(d, codes.T, scale.T, 1)  # the output axis first, though the layout mark says otherwise
        try:
            pbe.block_names(d, d, "")
        except ValueError as e:
            assert NAME in str(e) and "shape" in str(e)
        else:
            raise AssertionError("a pack with a turned tensor was accepted")


def _write_model(d: Path) -> None:
    codes, scale = _model()
    banz_pack.write_synthetic_safetensors(d / "m.safetensors", {
        NAME: ("F8_E4M3", [N, K], codes.tobytes()), SCALE: ("F32", list(scale.shape), scale.tobytes())})


def _measure(codes: np.ndarray, scale: np.ndarray, world: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        d = Path(tmp)
        _write_model(d)
        _write_pack(d, codes, scale, world)
        rows = pbe.measure(d, d, [NAME])
    assert len(rows) == 1
    return rows[0]


def test_halved_codes_are_exact_at_one_and_two_ranks() -> None:
    codes, scale, _ = banz_pack.shift_ocp_e4m3_blocks_to_g2(*_model())
    for world in (1, 2):
        row = _measure(codes, scale, world)
        assert row["rel_err"] == 0.0 and row["changed"] == 0.0
        assert (row["layer"], row["expert"]) == (5, 7)


def test_one_scale_for_an_output_block_is_seen() -> None:
    codes, scale, _ = banz_pack.shift_ocp_e4m3_blocks_to_g2(*_model())
    smax = np.broadcast_to(scale.max(axis=1, keepdims=True), scale.shape)
    ratio = np.repeat(np.repeat(scale / smax, 128, 0), 128, 1)
    lut = np.asarray(banz_pack.build_fp8_e4m3_to_f32_table(True), np.float32)
    row = _measure(banz_pack.f32_to_g2_fp8_143_rhne(lut[codes] * ratio), np.ascontiguousarray(smax), 1)
    assert 0.01 < row["rel_err"] < 0.04 and row["changed"] > 0.5


def test_swapped_ranks_are_seen() -> None:
    codes, scale, _ = banz_pack.shift_ocp_e4m3_blocks_to_g2(*_model())
    row = _measure(np.roll(codes, 128, axis=0), np.roll(scale, 1, axis=0), 2)
    assert row["rel_err"] > 0.5


if __name__ == "__main__":
    for key, fn in list(globals().items()):
        if key.startswith("test_"):
            fn()
            print("ok", key)
