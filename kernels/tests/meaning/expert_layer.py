#!/usr/bin/env python3
"""One router, one expert layer with its shared expert and one index attention: the staged kernels in the simulator on the
pack's own bytes, against the model's own reference code on the checkpoint's. For models with experts, which the engine's
host stream does not run (what is missing: docs/NEW_MODEL.md).

  python3 -I expert_layer.py --form F.json --spec S.json --work W [--plant NAME]

Engine side: numbers (picks, norm, scale, shared expert) from the spec to be served, weights from the pack, kernels from
the stage. The matrix engine's products (router logits, shared expert) are host math. Picks must be equal; values stay in
the limits of the reference's own rounding (tools/banz_ref_dense_window.py, StepLimits). Last line EXPERT LAYER PASS or
EXPERT LAYER FAIL. Runs in the build image, started by tools/banz_card_ready.py; no card, no network.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "tools")]
import banz_decoder_compare as dumps  # noqa: E402
import banz_ref_dense_window as window  # noqa: E402
from meaning import SIM, at, bf16, bits, f32  # noqa: E402

TYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}
PLANTS = ("experts swapped", "memory row off")
WEIGHT_LIMITS = {torch.float32: 1e-5, torch.bfloat16: 2.0 ** -7}  # a routed weight, by what the reference keeps it in


class Weights:
    """Tensors of a checkpoint folder or of a pack (all ranks' pieces joined), as stored; only what is asked is read."""

    def __init__(self, folder: Path) -> None:
        self.places: Dict[str, List[Tuple[Path, int, Dict[str, Any]]]] = {}
        packs = sorted(folder.glob("rank*.bnzw"))
        for path in packs:
            for t in window.read_bnzw_toc(path):
                self.places.setdefault(t["name"], []).append((path, t["abs_offset"], t))
        for path in [] if packs else sorted(folder.glob("*.safetensors")):
            header, start = window.banz_pack.read_safetensors_header(path)
            for name, t in header.items():
                if name != "__metadata__":
                    self.places[name] = [(path, start + t["data_offsets"][0], {**t, "nbytes": t["data_offsets"][1] - t["data_offsets"][0]})]

    def raw(self, name: str) -> np.ndarray:
        """The bytes of a tensor that one rank holds whole, in the shape of the file."""
        path, offset, t = self.places[name][0]
        return np.fromfile(path, dtype=np.uint8, count=t["nbytes"], offset=offset)

    def get(self, name: str) -> torch.Tensor:
        parts = []
        for path, offset, t in self.places[name]:
            data = np.fromfile(path, dtype=np.uint8, count=t["nbytes"], offset=offset)
            parts.append(torch.from_numpy(data).view(TYPES[t["dtype"]]).reshape(t["shape"]))
            axis = t.get("shard_axis", -1)
            if t.get("shard_mode") != "shard":
                return parts[0]
        if len(parts) == 1:
            return parts[0]
        whole = torch.cat([p.view(torch.uint8) if p.dtype.itemsize == 1 else p for p in parts], dim=axis)
        return whole.view(parts[0].dtype)

    def rows(self, name: str, rows: Sequence[int]) -> torch.Tensor:
        """Rows of a BF16 matrix (the embedding), from whichever rank holds them."""
        out = {}
        for path, offset, t in self.places[name]:
            first, (n, width) = t.get("shard_index", 0) * t["shape"][0] if t.get("shard_mode") == "shard" else 0, t["shape"]
            for r in {r for r in rows if first <= r < first + n}:
                out[r] = np.fromfile(path, dtype="<u2", count=width, offset=offset + (r - first) * width * 2)
        return torch.from_numpy(f32(np.stack([out[r] for r in rows])))


class Rig:
    """The common part of both forms: kernel runs, compares, the rows that go in."""

    def __init__(self, args: argparse.Namespace, form: Dict[str, Any], spec: Dict[str, Any]) -> None:
        self.args, self.want, self.spec, self.bad = args, form["layers"], spec, []  # type: ignore[var-annotated]
        self.moe = at(spec, "dimensions.ffn.moe")
        self.elfs = form.get("elfs", "/stage/elfs")
        self.pack, self.model = Weights(Path("/pack")), Weights(Path("/model"))
        self.rng = np.random.default_rng(1225)

    def kernel(self, name: str, tensors: Sequence[Tuple[Any, str, Sequence[int]]], srfs: Sequence[Any], grid: Sequence[int]) -> List[np.ndarray]:
        """One launch in the simulator. A tensor is an array, None (not read) or "out"; returns the outputs."""
        folder = self.args.work / f"{len(list(self.args.work.iterdir())):02d}_{name}"
        folder.mkdir(parents=True)
        lines, outs = [f"kernel {name}"], []
        for i, (data, kind, size) in enumerate(tensors):
            what = f"t{i}.bin" if isinstance(data, np.ndarray) else ("none" if data is None else data + (str(len(outs)) if outs else ""))
            if isinstance(data, np.ndarray):
                data.tofile(folder / what)
            if what.startswith("out"):
                outs.append((f"got{str(len(outs)) if outs else ''}.bin", kind, tuple(reversed(size))))
            lines.append(f"tensor {what} {kind} {' '.join(map(str, size))}")
        lines += [f"srf {bits(s) if isinstance(s, float) else int(s)}" for s in srfs] + ["grid " + " ".join(map(str, grid)), f"workers {len(os.sched_getaffinity(0))}"]
        (folder / "launch.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        done = subprocess.run([str(self.args.program), SIM, self.elfs, str(folder)], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{name}: {(done.stdout + done.stderr).strip()[-300:]}")
        read = {"bf16": lambda p: f32(np.fromfile(p, "<u2")), "f32": lambda p: np.fromfile(p, "<f4"), "i32": lambda p: np.fromfile(p, "<i4")}
        return [read[kind](folder / file).reshape(shape) for file, kind, shape in outs]

    def jitter(self, x: torch.Tensor) -> torch.Tensor:
        """The same numbers rounded in another order: up to half a BF16 step off."""
        off = (self.rng.random(tuple(x.shape), dtype=np.float32) - 0.5) * np.float32(window.BF16_STEP)
        return (x.float() * (1.0 + torch.from_numpy(off))).to(x.dtype)

    def say(self, name: str, ok: bool, text: str) -> None:
        print(f"{name:14s} {'EQUAL' if ok else 'DIFFERS'}  {text}", flush=True)
        self.bad.extend([] if ok else [name])

    def hold(self, name: str, got: np.ndarray, want: torch.Tensor, other: Callable[[], torch.Tensor], shared: torch.Tensor | None = None) -> None:
        """Rows against the reference, in the limits its own rounding sets (worst row, middle row). With `shared`, the
        shared expert's part of an expert layer, a wrong layer is told by its part."""
        flat = [np.asarray(a, dtype=np.float32).reshape(len(got), -1) for a in (got, want.float().numpy())]
        worst, middle = window.StepLimits().of(name, flat[1], lambda: other().float().numpy().reshape(len(got), -1))
        err = dumps.row_errors(flat[0], flat[1], name)
        ok, part = bool(err.max() <= worst and np.median(err) <= middle), ""
        if not ok and shared is not None:
            routed = flat[1] - shared.float().numpy().reshape(len(got), -1)
            part = ", THE SHARED EXPERT IS MISSING" if dumps.row_errors(flat[0], routed, name).max() <= worst else ", THE EXPERTS' OWN PART"
        self.say(name, ok, f"worst row {err.max():.5f}, middle {np.median(err):.5f}, limits {worst:.5f} and {middle:.5f}{part}")

    def text_rows(self, name: str, count: int) -> torch.Tensor:
        """Rows of the size a layer reads: the model's own embedding rows, each brought to a mean square of 1."""
        x = self.pack.rows(name, [int(i) for i in self.rng.integers(1000, 100000, count)])
        return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).bfloat16()

    def router(self, ids: np.ndarray, weights: np.ndarray, want_ids: torch.Tensor, want_weights: torch.Tensor) -> None:
        """Picks as sets with the weight of each; a wrong weight is told as a scale (all rows alike) or a norm (each row its own)."""
        a, b = np.argsort(ids, 1), np.argsort(want_ids.numpy(), 1)
        ids, want = np.take_along_axis(ids, a, 1), np.take_along_axis(want_ids.numpy(), b, 1)
        self.say("router picks", bool((ids == want).all()), f"{int((ids == want).sum())} of {ids.size} picks equal")
        times = np.take_along_axis(weights, a, 1).sum(1) / want_weights.float().numpy().sum(1)
        off = np.abs(np.take_along_axis(weights, a, 1) / np.take_along_axis(want_weights.float().numpy(), b, 1) - 1).max()
        ok = bool(off <= WEIGHT_LIMITS[want_weights.dtype])
        same = np.ptp(times) / times.mean() < max(1e-3, WEIGHT_LIMITS[want_weights.dtype])
        alike = "every row alike: THE EXPERT SCALE" if same else "each row by its own: THE ROUTER NORM"
        self.say("router weights", ok, f"at most {off:.2e} off" + ("" if ok else f", the sums {times.min():.3f} to {times.max():.3f} times the reference's, {alike}"))

    def routes(self, ids: np.ndarray) -> Tuple[List[int], Dict[int, int]]:
        """The experts of these rows and the place each has in the engine's weights; the planted fault swaps an
        expert of the first row with one only the second asks for (two of one row with about equal weights change little)."""
        active = sorted({int(e) for e in ids.flat})
        place = {e: i for i, e in enumerate(active)}
        if self.args.plant == "experts swapped":
            first, second = int(ids[0, 0]), next(int(e) for e in ids[1] if e not in ids[0])
            place[first], place[second] = place[second], place[first]
        return active, place

    def row_off(self, rows: np.ndarray, end: int) -> np.ndarray:
        """Planted: a page of the chat's memory read one row off."""
        return np.where(rows >= 0, np.minimum(rows + 1, end - 1), rows) if self.args.plant == "memory row off" else rows


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    for name in ("form", "spec", "work", "program"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--plant", choices=PLANTS)
    args = ap.parse_args()
    form, spec = (json.loads(p.read_text(encoding="utf-8")) for p in (args.form, args.spec))
    kind = at(spec, "dimensions.attention.kind")
    rigs = {"MLA_DSA": "expert_latent", "SparseGQA": "expert_grouped"}
    if kind not in rigs or not form["layers"].get("reference"):
        print(f"no reference for experts with {kind} attention: write a rig as expert_latent.py\nEXPERT LAYER FAIL")
        return 1
    args.work.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        rig = importlib.import_module(rigs[kind]).make(args, form, spec)
        for part in (rig.experts, rig.attention):
            try:
                part()
            except Exception as error:  # noqa: BLE001 (a part that cannot be compared is a failure with its reason)
                rig.say(part.__name__, False, f"not compared: {type(error).__name__}: {error}")
    print("EXPERT LAYER FAIL: " + ", ".join(rig.bad) if rig.bad else "EXPERT LAYER PASS")
    return 1 if rig.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
