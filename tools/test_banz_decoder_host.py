# SPDX-License-Identifier: Apache-2.0
"""The row decoder from a pack to its logits against the packer's own reference, without a card.

  python3 -I tools/test_banz_decoder_host.py TEST_CORE_DECODER

Makes the small synthetic dense window model, packs it in FP8 with banz_pack, runs the pack through test_core_decoder
(every launch computed over simulated memory: 28 prompt rows, then 12 decode steps over the window's edge), and holds the
dump against banz_ref_dense_window.py, rounded as the engine rounds, layer by layer from the engine's own streams (a
random model blows one flipped 4 bit code up from layer to layer, so the end to end numbers are printed, not judged). A
spec with a wrong query scale must fail the same check, a reference that does not round must be further away, and a pack
whose scales no matrix product can apply must be refused.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banz_decoder_compare as compare  # noqa: E402
import banz_pack  # noqa: E402
import banz_ref_dense_window as ref  # noqa: E402

PROMPT_ROWS, TOKENS = 28, 40


def spec_of(cfg: dict) -> dict:
    n = cfg["num_hidden_layers"]
    every = list(range(n))
    return {
        "schema_version": 1, "model_id": "synthetic", "family": "gqa_dense",
        "architecture": {
            "hidden_size": cfg["hidden_size"], "num_hidden_layers": n, "vocab_size": cfg["vocab_size"],
            "max_position_embeddings": cfg["max_position_embeddings"], "tie_word_embeddings": False,
            "final_logit_softcap": cfg["final_logit_softcapping"], "final_logit_multiplier": cfg["output_multiplier"],
            "step_lowering": "row_decoder"},
        "dimensions": {
            "norm": {"type": "RMSNorm", "eps": cfg["rms_norm_eps"], "post_eps": cfg["post_norm_eps"],
                     "placement": "pre_and_post", "weight_offset": 1.0, "final_weight_offset": 0.0, "qk_norm": True,
                     "qk_norm_type": "per_head_no_weight", "qk_norm_eps": cfg["rms_norm_eps"],
                     "embedding_norm": {"kind": "rms_no_weight", "eps": cfg["rms_norm_eps"]}},
            "attention": {"kind": "Causal", "num_attention_heads": cfg["num_attention_heads"],
                          "num_key_value_heads": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"],
                          "attention_output_gate": True, "output_gate_type": "sigmoid",
                          "query_scale": cfg["qk_scale_factor"], "sliding_window_size": cfg["sliding_window"],
                          "rope": {"enabled": True, "theta": 500000.0, "rotary_dim": cfg["head_dim"],
                                   "interleaved": False},
                          "layer_rope_theta": [float(t) for t in cfg["layer_rope_theta"]]},
            "ffn": {"dense_intermediate_size": cfg["intermediate_size"], "activation": "silu"}},
        "layer_schedule": {
            "attention_layers": every, "ffn_dense_layers": every,
            "sliding_attention_layers": [i for i in every if cfg["layer_types"][i] == "sliding_attention"]},
        "sharding": {"supported_tp": [1, 2, 4], "default_tp": 1},
        "kv_cache": {"dtype": "fp4_e2m1_group32", "block_tokens": 128, "tp8_lane_or_ownership": True},
        "hf_reference": {"quantization": "fp8_dense_per_nblk128"}}


def run(binary: str, spec: dict, pack: Path, work: Path) -> subprocess.CompletedProcess:
    """The pack through the engine; its dump lands in `work`/dump."""
    work.mkdir()
    (work / "spec.json").write_text(json.dumps(spec))
    (work / "dump").mkdir()
    return subprocess.run([binary, work / "spec.json", pack, work.parent / "tokens.i32", work / "dump", str(PROMPT_ROWS)],
                          capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)


def held(done: subprocess.CompletedProcess, work: Path, model: Path, pack: Path, forms: list[str]) -> bool:
    if done.returncode != 0:
        print(done.stdout[-2000:], done.stderr[-2000:])
        return False
    checked = subprocess.run([sys.executable, "-I", str(HERE / "banz_ref_dense_window.py"), "--truth", str(model), "--pack",
                              str(pack), "--tokens-json", str(work.parent / "prompts.json"), "--step-check",
                              str(work / "dump"), "--forms", *forms], capture_output=True,
                             text=True, check=False, stdin=subprocess.DEVNULL)
    print(checked.stdout[-1500:], checked.stderr[-1500:])
    return checked.returncode == 0


def make_pack(model: Path, pack: Path, form: str) -> Path:
    assert banz_pack.execute_pack(model, pack, 1, "", 2, [], exclude_vision=True, quant_dense_fp8=True,
                                  quant_lm_head=True, quant_dense_decoder=True, dense_fp8_scale=form) == 0
    return pack


def make_reference(model: Path, pack: Path, root: Path, name: str, forms: list[str]) -> Path:
    made = subprocess.run([sys.executable, "-I", str(HERE / "banz_ref_dense_window.py"), "--truth", str(model),
                           "--tokens-json", str(root / "prompts.json"), "--pack", str(pack), "--dump-dir",
                           str(root / name), "--forms", *forms], capture_output=True, text=True, check=False,
                          stdin=subprocess.DEVNULL)
    assert made.returncode == 0, made.stderr[-2000:]
    return root / name / "pack" / "text"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    preset = ref.load_preset()
    cfg = preset["config"]
    wrong = spec_of(cfg)
    wrong["dimensions"]["attention"]["query_scale"] = 1.0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = ref.make_synthetic_model(root / "bf16", preset)
        tokens = np.random.default_rng(3).integers(0, cfg["vocab_size"], TOKENS)
        tokens.astype("<i4").tofile(root / "tokens.i32")
        (root / "prompts.json").write_text(json.dumps([{"name": "text", "tokens": [int(t) for t in tokens]}]))
        pack = make_pack(model, root / "pack", "per_nblk128")
        forms = list(ref.FORMS)
        done = run(sys.argv[1], spec_of(cfg), pack, root / "run")
        print("== engine, layer by layer, against the reference rounded as the engine rounds")
        good = held(done, root / "run", model, pack, forms)
        print("== end to end against the same reference (information)")
        compare.main(["--reference", str(make_reference(model, pack, root, "ref", forms)), "--dump",
                      str(root / "run" / "dump"), "--prompt-rows", str(PROMPT_ROWS)])
        print("== the reference without the engine's rounding: must be past the limit")
        good = not held(done, root / "run", model, pack, []) and good
        print("== planted fault: query scale 1")
        fault = run(sys.argv[1], wrong, pack, root / "run_wrong")
        good = fault.returncode == 0 and not held(fault, root / "run_wrong", model, pack, forms) and good
        refused = run(sys.argv[1], spec_of(cfg), make_pack(model, root / "block128", "block128"), root / "run_block128")
        named = "not one a 128 rows" in refused.stdout
        print("== a pack with scales inside a row:", "refused" if refused.returncode != 0 and named else "NOT REFUSED")
        good = refused.returncode != 0 and named and good
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
