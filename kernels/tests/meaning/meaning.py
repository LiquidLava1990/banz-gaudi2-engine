#!/usr/bin/env python3
"""Every kernel's own meaning against the model's own reference code: the staged .o files run in the simulator on the
launch the spec asks for, the model's Python functions (its modeling file, by the names in tools/forge_open_facts.json)
run on the same numbers. Parts: rope, the norm forms, the activation, the final softcap (host code, no kernel). A model
whose code has other call shapes names a module of this folder that wraps it (meaning_latent.py); a part that no kernel of
its own runs is named under left_out with the reason, and printed.

Runs in the build image, started by tools/banz_card_ready.py; no card, no network, no weights.
  python3 -I meaning.py --facts F --kind TEXT_MODEL_TYPE --spec S --model-dir M --library L --elfs E --program T --work W
Last line MEANING PASS or MEANING FAIL. --spec-set path=value plants a wrong spec.
"""
from __future__ import annotations

import argparse
import inspect
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

SIM = "/usr/lib/habanalabs/libtpcsim_shared.so"
STEP = 2.0 ** -7       # a BF16 step, relative to the power of two below the value
ROWS = 4
MODES = {"silu": 0, "swiglu": 0, "gelu_pytorch_tanh": 1, "geglu": 1}  # act_mode of kernels/src/swiglu_bf16.c


def bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def at(obj: Dict[str, Any], path: str, default: Any = None) -> Any:
    for key in path.split("."):
        if not isinstance(obj, dict) or key not in obj:
            return default
        obj = obj[key]
    return obj


class Absent(SimpleNamespace):
    """What a model's inner forward returns: every field not given is None."""

    def __getattr__(self, _name: str) -> None:
        return None


class Bench:
    """Cases of one spec: writes a launch, runs it, and holds the result against the reference."""

    def __init__(self, args: argparse.Namespace, spec: Dict[str, Any], names: Dict[str, Any]) -> None:
        import torch
        sys.path[:0] = [str(Path(__file__).resolve().parent)]
        sys.path.append(str(args.library))
        sys.modules["kernels"] = None  # type: ignore[assignment]  # no kernel hub: the modeling file's own functions
        self.torch, self.args, self.spec, self.names = torch, args, spec, names
        self.code = __import__(names["module"], fromlist=["x"])
        full = self.code.config(args.model_dir) if hasattr(self.code, "config") else auto_config(args.model_dir)
        self.full, self.text = full, getattr(full, "text_config", full)
        self.rng, self.bad = np.random.default_rng(1225), []  # type: ignore[var-annotated]

    def rows(self, *shape: int, sd: float = 1.0) -> np.ndarray:
        return f32(bf16(self.rng.normal(0.0, sd, shape)))

    def ref(self, name: str) -> Any:
        return getattr(self.code, self.names[name])

    def run(self, name: str, lines: List[str], files: Dict[str, np.ndarray], want: np.ndarray, over: str = "value") -> None:
        folder = self.args.work / name
        folder.mkdir(parents=True, exist_ok=True)
        for file, data in files.items():
            data.tofile(folder / file)
        (folder / "launch.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        done = subprocess.run([str(self.args.program), SIM, str(self.args.elfs), str(folder)], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, check=False)
        if done.returncode != 0:
            return self.say(name, False, (done.stdout + done.stderr).strip()[-300:])
        raw = np.fromfile(folder / "got.bin", dtype="<u2" if any(x.startswith("tensor out bf16") for x in lines) else "<f4")
        got = (f32(raw) if raw.dtype == np.uint16 else raw).reshape(want.shape)
        self.judge(name, got, want, over)

    def judge(self, name: str, got: np.ndarray, want: np.ndarray, over: str) -> None:
        """At most two BF16 steps off: of the value itself, or of the row's largest where two products are added."""
        size = np.abs(want) if over == "value" else np.broadcast_to(np.abs(want).max(axis=-1, keepdims=True), want.shape)
        off = np.abs(got - want) / np.maximum(size * STEP, 1e-30)
        off = np.where((want == 0) & (got == 0), 0.0, np.where(np.isfinite(off), off, np.inf))
        wrong = int((off > 2.0).sum())
        self.say(name, wrong == 0, f"{wrong} of {want.size} values wrong, worst {off.max():.2f} BF16 steps")

    def say(self, name: str, ok: bool, text: str) -> None:
        print(f"{name:12s} {'EQUAL' if ok else 'DIFFERS'}  {text}", flush=True)
        self.bad.extend([] if ok else [name])

    def rope(self) -> None:
        """The table comes from the spec's numbers, the turn and the frequencies of the reference from its own code."""
        rope = at(self.spec, "dimensions.attention.rope")
        if at(rope, "enabled"):
            self.turned("rope", "rotary", rope, inverse=0)
        if at(rope, "output_inverse"):
            self.turned("rope_back", "rotary", rope, inverse=1)
        if at(rope, "sparse_layers"):
            self.turned("rope_sparse", "rotary_sparse", {**rope, **rope["sparse_layers"]}, inverse=0)

    def turned(self, name: str, rotary: str, rope: Dict[str, Any], inverse: int) -> None:
        t, heads, width = self.torch, 4, at(self.spec, "dimensions.attention.head_dim")
        x, where = self.rows(ROWS, heads, width), np.array([0, 1, 131, 509], dtype=np.int32)
        cos, sin = self.ref(rotary)(self.text)(t.zeros(1, dtype=t.float32), t.from_numpy(where.astype(np.int64))[None])
        q = t.from_numpy(x)[None].transpose(1, 2)
        want = self.ref("rope")(q, q, cos, -sin if inverse else sin)[0].transpose(1, 2)[0].numpy()
        partial = not rope.get("interleaved") and rope["rotary_dim"] < width  # the first values of a head turn, not the last
        size = f"{width} {heads} {ROWS}" if partial else f"{width} {heads} 1 {ROWS}"
        inputs = [f"tensor x.bin bf16 {size}", f"tensor at.bin i32 {ROWS}", "tensor table.bin f32 128 512", f"tensor out bf16 {size}"]
        if partial:
            lines = ["kernel rope_neox_head_bf16", *inputs, "srf 0", "srf 1", f"srf {rope['rotary_dim']}"]
        else:
            lines = ["kernel rope_tail_bf16", *([] if rope.get("interleaved") else ["pairs"]), *inputs, "tensor none f32 64", "tensor none f32 64",
                     f"srf {inverse}", "srf 0", f"srf {rope['rotary_dim']}"]
        self.run(name, [*lines, f"grid {heads} {ROWS}"], {"x.bin": bf16(x), "at.bin": where, "table.bin": turn_table(rope, partial)}, want, over="row")

    def norm(self, name: str, ref: Any, eps: float, offset: float, weighted: bool, width: int) -> None:
        t, x = self.torch, self.rows(ROWS, width, sd=2.0)
        x[1] = f32(bf16(x[1] * 1e-4))  # a tiny row shows a wrong eps
        w = f32(bf16(self.rng.normal(0.0, 0.2, width) + 1.0 - ref_offset(t, ref))) if weighted else np.ones(width, np.float32)
        if weighted:
            ref.weight.data = t.from_numpy(w.copy())
        want = ref(t.from_numpy(x)).detach().numpy()
        size = f"bf16 {width} {ROWS}"
        if group := self.names.get("grouped_norm"):  # its kernel holds 1 + weight itself
            lines = [f"kernel {group}", f"tensor x.bin {size}", f"tensor w.bin bf16 {width}", "tensor none bf16 128", f"tensor out {size}",
                     "srf 7", f"srf {width}", f"srf {bits(eps)}", f"grid 1 {ROWS}"]
        else:
            lines = ["kernel rms_norm_bf16", f"tensor x.bin {size}", f"tensor w.bin bf16 {width}", f"tensor out {size}",
                     f"srf {bits(eps)}", f"srf {bits(offset)}", f"grid {ROWS}"]
        self.run(name, lines, {"x.bin": bf16(x), "w.bin": bf16(w)}, want)

    def norms(self) -> None:
        n, cfg, hidden = at(self.spec, "dimensions.norm"), self.text, at(self.spec, "architecture.hidden_size")
        eps, offset = float(n["eps"]), float(n.get("weight_offset", 1.0 if n["type"] == "GemmaRMSNorm" else 0.0))
        layer = self.ref("layer_norm")
        self.norm("norm_layer", layer(hidden, eps=cfg.rms_norm_eps), eps, offset, True, hidden)
        if "post_eps" in n:
            self.norm("norm_post", layer(hidden, eps=cfg.post_norm_eps), float(n["post_eps"]), offset, True, hidden)
        self.norm("norm_final", self.ref("final_norm")(hidden, eps=cfg.rms_norm_eps), eps, float(n.get("final_weight_offset", offset)),
                  True, hidden)
        if n.get("qk_norm_type") == "per_head_no_weight":
            bare = self.ref("bare_norm")(eps=cfg.rms_norm_eps, with_scale=False)
            self.norm("norm_head", bare, float(n["qk_norm_eps"]), 0.0, False, at(self.spec, "dimensions.attention.head_dim"))
            self.norm("norm_embed", bare, float(at(n, "embedding_norm.eps", 0.0)), 0.0, False, hidden)

    def activation(self) -> None:
        """The reference's whole FFN forward, its three matrices replaced by the rows themselves."""
        t, width = self.torch, 2048
        g, u = self.rows(ROWS, width, sd=3.0), self.rows(ROWS, width)
        with t.device("meta"):  # no memory for its matrices
            ffn = self.ref("ffn")(self.text, *(getattr(self.text, key) for key in self.names.get("ffn_sizes", [])))
        gate, up, down = self.names.get("ffn_matrices", ["gate_proj", "up_proj", "down_proj"])
        for name, rows in ((gate, t.from_numpy(g)), (up, t.from_numpy(u)), (down, None)):
            del ffn._modules[name]
            object.__setattr__(ffn, name, lambda y, rows=rows: y if rows is None else rows)
        want = ffn(t.from_numpy(g)).numpy()
        limit = float(at(self.spec, "dimensions.ffn.swiglu_limit", 0.0))
        lines = ["kernel swiglu_bf16", f"tensor gu.bin bf16 {2 * width} {ROWS}", f"tensor out bf16 {width} {ROWS}", f"srf {bits(1.0)}",
                 f"srf {bits(limit)}", "srf 0", f"srf {MODES[at(self.spec, 'dimensions.ffn.activation')]}", f"grid {width // 128} {ROWS} 1"]
        self.run("activation", lines, {"gu.bin": bf16(np.concatenate([g, u], axis=1))}, want)

    def softcap(self) -> None:
        """The end of the reference's own forward, from the head's output on."""
        t, arch = self.torch, self.spec["architecture"]
        head = self.rng.normal(0.0, 60.0, (ROWS, 4096)).astype(np.float32)
        made = Absent(last_hidden_state=t.from_numpy(head)[None])
        me = SimpleNamespace(model=lambda **_k: made, lm_head=lambda x: x, config=self.full)
        want = inspect.unwrap(self.ref("head").forward)(me).logits[0].numpy()
        x = head * np.float32(arch.get("final_logit_multiplier", 1.0))
        lines = ["kernel softcap", f"tensor x.bin f32 4096 {ROWS}", f"tensor out f32 4096 {ROWS}", f"srf {bits(float(arch.get('final_logit_softcap', 0.0)))}"]
        self.run("softcap", lines, {"x.bin": x.astype("<f4")}, want)


def auto_config(folder: Path) -> Any:
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(str(folder), local_files_only=True)


def turn_table(rope: Dict[str, Any], first: bool, positions: int = 512) -> np.ndarray:
    """Cosines and sines of the spec's rotation as the kernels read them: 64 and 64, the turned pairs at the end, or
    (`first`) the pairs twice. With a stretch for long texts (yarn) as engine/src/rope_table.cpp builds it."""
    pairs = int(rope["rotary_dim"]) // 2
    theta = float(rope["theta"])
    speed = 1.0 / theta ** (np.arange(pairs) / pairs)
    if yarn := rope.get("yarn"):
        def band(turns: float) -> float:
            return pairs * np.log(yarn["original_seq_len"] / (turns * 2 * np.pi)) / np.log(theta)
        low, high = max(np.floor(band(yarn["beta_fast"])), 0.0), min(np.ceil(band(yarn["beta_slow"])), 2 * pairs - 1)
        slow = np.clip((np.arange(pairs) - low) / max(high - low, 1e-3), 0, 1)
        speed = speed / yarn["factor"] * slow + speed * (1 - slow)
    angle = np.arange(positions)[:, None] * (np.tile(speed, 2) if first else np.concatenate([np.zeros(64 - pairs), speed]))
    return np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype("<f4")


def ref_offset(t: Any, ref: Any) -> float:
    """0 when the reference multiplies by the weight, 1 for 1 + weight: the stored weights lie around 1 or around 0."""
    ref.weight.data = t.zeros_like(ref.weight.data)
    return 1.0 if bool(ref(t.ones(1, ref.weight.shape[0])).abs().sum() > 0) else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    for name in ("facts", "spec", "model-dir", "library", "elfs", "program", "work"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--kind", required=True)
    ap.add_argument("--spec-set", action="append", default=[], metavar="PATH=JSON")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    for item in args.spec_set:
        path, _, value = item.partition("=")
        *heads, last = path.split(".")
        at(spec, ".".join(heads))[last] = json.loads(value)
    names = json.loads(args.facts.read_text(encoding="utf-8"))["meaning"].get(args.kind)
    if names is None:
        print(f"no names of the reference's functions for {args.kind} in {args.facts.name}, block meaning\nMEANING FAIL")
        return 1
    bench = Bench(args, spec, names)
    left_out = names.get("left_out", {})
    for part in (bench.rope, bench.norms, bench.activation, bench.softcap):
        if part.__name__ in left_out:
            print(f"{part.__name__:12s} LEFT OUT  {left_out[part.__name__]}")
            continue
        try:
            part()
        except Exception as error:  # noqa: BLE001 (a part that cannot be compared is a failure with its reason)
            bench.say(part.__name__, False, f"not compared: {type(error).__name__}: {error}")
    print("MEANING FAIL: " + ", ".join(bench.bad) if bench.bad else "MEANING PASS")
    return 1 if bench.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
