# SPDX-License-Identifier: Apache-2.0
"""banz_decoder_compare.py on made up dumps: equal ones pass, a planted fault is named by its layer and token."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).with_name("banz_decoder_compare.py")
ROWS, HIDDEN, VOCAB, LAYERS = 12, 32, 40, 3


@pytest.fixture()
def dumps(tmp_path):
    rng = np.random.default_rng(5)
    ref, eng = tmp_path / "ref", tmp_path / "eng"
    ref.mkdir()
    eng.mkdir()
    for i, name in enumerate(["embed"] + [f"L{n:02d}.resid_out" for n in range(LAYERS)]):
        x = rng.normal(size=(ROWS, HIDDEN)).astype(np.float32)
        np.save(ref / f"{name}.npy", x)
        write_stream(eng, i, x)
    logits = rng.normal(size=(ROWS, VOCAB)).astype(np.float32)
    np.save(ref / "logits_raw.npy", logits)
    padded = np.concatenate([logits, np.full((ROWS, 8), 99.0, np.float32)], axis=1)  # rows a split pads
    for r in range(2):
        padded[:, r * 24 : (r + 1) * 24].tofile(eng / f"logits.{r}.f32")
    return ref, eng


def write_stream(eng, i, x):
    (x.view(np.uint32) >> 16).astype("<u2").tofile(eng / f"stream.{i}.bf16")


def run(ref, eng, *more):
    p = subprocess.run([sys.executable, "-I", str(TOOL), "--reference", str(ref), "--dump", str(eng), *more],
                       capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout


def test_equal_dumps_pass(dumps):
    rc, out = run(*dumps, "--prompt-rows", "8")
    assert rc == 0 and out.endswith("COMPARE PASS\n") and "picks equal: 12 of 12" in out


def test_a_wrong_layer_is_named(dumps):
    ref, eng = dumps
    x = np.load(ref / "L01.resid_out.npy")
    x[9] *= 1.5
    write_stream(eng, 2, x)
    rc, out = run(ref, eng, "--prompt-rows", "8")
    assert rc == 1 and "first layer past 0.2: L01, token 9" in out


def test_nan_is_a_failure(dumps):
    ref, eng = dumps
    x = np.load(ref / "embed.npy")
    x[0, 0] = np.nan
    write_stream(eng, 0, x)
    assert run(ref, eng)[0] == 1


def test_a_wrong_last_pick_fails(dumps):
    ref, eng = dumps
    want = np.load(ref / "logits_raw.npy")
    want[-1, (want[-1].argmax() + 1) % VOCAB] = 50.0
    np.save(ref / "logits_raw.npy", want)
    rc, out = run(ref, eng)
    assert rc == 1 and "first difference at token 11" in out


def test_a_missing_layer_is_unusable(dumps):
    ref, eng = dumps
    (eng / "stream.2.bf16").unlink()
    rc, out = run(ref, eng)
    assert rc == 2 and "COMPARE UNUSABLE" in out


@pytest.mark.parametrize("name, stream", [("embed", 0), ("L00.resid_out", 1)])
def test_the_first_layer_has_its_own_limit(dumps, name, stream):
    """It starts from the exact embedding: no rounding before it excuses an error, however wide --stream-limit is.
    mn1 (12-25) was .84 off there under a limit of 1.0, and the verdict named layer 3."""
    ref, eng = dumps
    write_stream(eng, stream, np.load(ref / f"{name}.npy") * np.float32(1.84))
    rc, out = run(ref, eng, "--stream-limit", "1.0")
    assert rc == 1 and f"first layer past 0.15: {name[:5].split('.')[0]}, token 0" in out


def test_a_later_layer_keeps_the_wide_limit(dumps):
    ref, eng = dumps
    write_stream(eng, 2, np.load(ref / "L01.resid_out.npy") * np.float32(1.6))
    assert run(ref, eng, "--stream-limit", "1.0")[0] == 0
