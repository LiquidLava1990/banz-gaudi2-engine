# SPDX-License-Identifier: Apache-2.0
"""Tests of banz_decoder_chat.py: a made up model folder (byte level BPE, a template with the generation block) and a
made up runner that speaks the stdio protocol. With a second argument, a real model folder, and a third, a file of
rendered prompts and their tokens ([{name, text, tokens}]), the real tokenizer and template are held against it.

  python3 -I tools/test_banz_decoder_chat.py [MODEL_DIR PROMPTS.json]
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_decoder_chat as chat  # noqa: E402

SPECIAL = ["<|bos|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
TEMPLATE = """{{- bos_token -}}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}{%- generation %}{{ '<|start|>assistant<|message|>' + m.content + '<|eot|>' }}{%- endgeneration %}
{%- elif m.role == 'user' -%}{{ '<|start|>user<|message|>' + m.content + '<|eot|>' }}
{%- else -%}{{ raise_exception('role ' + m.role) }}{%- endif -%}
{%- endfor -%}
{%- if tools -%}{{ tools | tojson }}{%- endif -%}
{%- if add_generation_prompt -%}{{ '<|start|>assistant' }}{%- endif -%}
"""
FAKE_RUNNER = """import json, sys
print(json.dumps({"event": "loading"}), flush=True)
print(json.dumps({"event": "ready", "max_slots": 2}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    assert r["cmd"] == "enqueue"
    reply = REPLY
    for t in reply[:r["max_tokens"]]:
        print(json.dumps({"event": "token", "req_id": r["req_id"], "id": r["req_id"], "tok": t, "done": False}), flush=True)
    print(json.dumps({"event": "done", "req_id": r["req_id"], "id": r["req_id"], "done": True, "finish_reason": "stop",
                      "stats": {"prompt_tokens": len(r["prompt_ids"]), "temperature": r["temperature"]}}), flush=True)
"""


def made_up_model(folder: Path) -> None:
    letters = [chat.byte_map()[b] for b in range(256)]
    vocab = {c: i for i, c in enumerate(letters)}
    merges = ["h e", "l l", "he ll", "hell o"]
    for m in merges:
        vocab[m.replace(" ", "")] = len(vocab)
    added = [{"id": 300 + i, "content": s, "special": True} for i, s in enumerate(SPECIAL)]
    tok = {"added_tokens": added, "normalizer": None,
           "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
               {"type": "Split", "pattern": {"Regex": r" ?\p{L}+(?i:'s)?|\p{N}{1,3}"}, "behavior": "Isolated", "invert": False},
               {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}]},
           "decoder": {"type": "ByteLevel"}, "model": {"type": "BPE", "vocab": vocab, "merges": merges}}
    (folder / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|bos|>"}), encoding="utf-8")
    (folder / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    (folder / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 0.7, "top_k": 64}), encoding="utf-8")


def check_text(m: chat.ModelText) -> None:
    ids = m.tokens("hello, 12345 \u00e9<|eot|>")
    assert ids[0] == 259 and ids[-1] == 304, ids  # merged whole, the marker one token
    back = m.stream()
    assert "".join(t for i in ids for _, t in back.plain(i)) == "hello, 12345 \u00e9"
    text = m.render([{"role": "user", "content": "hello"}], tools=[{"a": "\u00e9<"}])
    assert text == '<|bos|><|start|>user<|message|>hello<|eot|>[{"a": "\u00e9<"}]<|start|>assistant', text
    said = m.render([{"role": "assistant", "content": "x"}])
    assert "<|start|>assistant<|message|>x<|eot|>" in said, said
    for bad in ([{"role": "judge", "content": "x"}], []):
        try:
            m.render(bad)
        except chat.ChatError:
            continue
        raise AssertionError(f"{bad} was rendered")


def check_channels(m: chat.ModelText) -> None:
    reply = (m.tokens(" to=self<|message|>hm \u00e9<|eom|><|start|>assistant to=user<|message|>hello") +
             m.tokens("<|eom|><|start|>assistant to=find<|message|>{}"))
    s, got = m.stream(), {}
    for t in reply:
        for channel, piece in s.feed(t):
            got[channel] = got.get(channel, "") + piece
    assert got == {"thinking": "hm \u00e9", "text": "hello", "tool:find": "{}"}, got


def check_runner(m: chat.ModelText, folder: Path) -> None:
    fake = folder / "fake_runner.py"
    reply = m.tokens(" to=user<|message|>hello 12")
    fake.write_text(FAKE_RUNNER.replace("REPLY", repr(reply)), encoding="utf-8")
    runner = chat.Runner([sys.executable, "-I", str(fake)])
    ask = [{"id": f"c{i}", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 50} for i in range(3)]
    events = list(chat.converse(m, runner, ask))
    again = list(chat.converse(m, runner, ask[:1]))  # a second round on the same runner
    assert again[-1]["event"] == "done" and again[:-1] == [e for e in events if e["id"] == "c0"][:-1], again
    assert runner.close() == 0
    for i in range(3):
        mine = [e for e in events if e["id"] == f"c{i}"]
        assert "".join(e.get("text", "") for e in mine if e["event"] == "text") == "hello 12", mine
        assert mine[-1]["event"] == "done" and mine[-1]["finish_reason"] == "stop", mine
        assert mine[-1]["stats"]["temperature"] == 0.7, mine[-1]  # the folder's own default
    dead = chat.Runner([sys.executable, "-I", "-c", "print('{\"event\":\"loading\"}')"])
    try:
        list(chat.converse(m, dead, ask))
    except chat.ChatError as e:
        assert "ended" in str(e), e
    else:
        raise AssertionError("a runner that ended was not noticed")


def check_real(model: Path, prompts: Path) -> None:
    m = chat.ModelText(model)
    asked = {"capital": "What is the capital of France? Answer in one word.",
             "count": "Count from one to ten, separated by commas.",
             "code": "Write a Python function that returns the square of a number."}
    rows = json.loads(prompts.read_text(encoding="utf-8"))
    for row in rows:
        text = m.render([{"role": "user", "content": asked[row["name"]]}], reasoning_effort="low", current_date="2026-12-25")
        assert text == row["text"] and m.tokens(text) == row["tokens"], row["name"]
    print(f"[INFO] real folder: {len(rows)} prompts equal in text and tokens")


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        made_up_model(folder)
        m = chat.ModelText(folder)
        check_text(m)
        check_channels(m)
        check_runner(m, folder)
    if len(sys.argv) == 3:
        check_real(Path(sys.argv[1]), Path(sys.argv[2]))
    print("PASS test_banz_decoder_chat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
