# SPDX-License-Identifier: Apache-2.0
"""Chat requests to text over a stdio runner: the model folder's own chat_template.jinja and tokenizer.json make the
prompt tokens, the runner (banz_decoder_serve, or any that speaks the stdio protocol 2) makes the reply's tokens, and
they come back as text, split into what the model thinks, says and sends to a tool.

  python3 tools/banz_decoder_chat.py --model DIR --requests FILE.jsonl [--tokens-only] [-- RUNNER ARGS...]

A request line: {"id": "a", "messages": [...], "max_tokens": 200, and optionally "tools", "reasoning_effort",
"temperature", "top_k", "top_p", "seed"}. Lines out: {"id", "event": "text" | "thinking" | "tool", "text"} as they come,
then {"id", "event": "done", "finish_reason", "stats"}. The template is a downloaded file, so it runs in jinja's sandbox.
"""
from __future__ import annotations

import argparse
import codecs
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterator

import jinja2
import jinja2.ext
import jinja2.sandbox
import regex

SAMPLING = ("temperature", "top_k", "top_p", "seed")
NO_MERGE = 1 << 60


class ChatError(RuntimeError):
    """A request, a model folder or a runner that cannot work."""


def byte_map() -> dict[int, str]:
    """The letters byte level BPE writes for the 256 bytes: printable ones as they are, the rest from U+0100 on."""
    keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in keep]
    return {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(rest)}}


class Generation(jinja2.ext.Extension):
    """{% generation %} marks the model's own text for training; here its body is rendered as it is."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class Tokenizer:
    """Byte level BPE of a tokenizer.json. A file of any other form is refused by name."""

    def __init__(self, spec: dict) -> None:
        steps = spec["pre_tokenizer"].get("pretokenizers", [spec["pre_tokenizer"]])
        forms = [s["type"] for s in steps]
        if spec["model"]["type"] != "BPE" or spec.get("normalizer") is not None or forms != ["Split", "ByteLevel"]:
            raise ChatError(f"tokenizer.json: only byte level BPE after one split is read, not {forms}")
        if steps[0].get("behavior") != "Isolated" or steps[0].get("invert") or steps[1].get("use_regex"):
            raise ChatError("tokenizer.json: the split's form is not known")
        model = spec["model"]
        self.vocab: dict[str, int] = model["vocab"]
        pairs = (tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in model["merges"])
        self.rank = {pair: i for i, pair in enumerate(pairs)}
        self.whole = bool(model.get("ignore_merges"))
        self.added = {a["content"]: a["id"] for a in spec["added_tokens"]}
        self.names = {i: name for name, i in self.added.items()}
        longest_first = sorted(self.added, key=len, reverse=True)
        self.marks = regex.compile("(" + "|".join(map(regex.escape, longest_first)) + ")") if self.added else None
        self.split = regex.compile(steps[0]["pattern"]["Regex"])
        self.letters = byte_map()
        back = {c: b for b, c in self.letters.items()}
        self.bytes = {i: bytes(back[c] for c in piece) for piece, i in self.vocab.items() if i not in self.names}
        self.seen: dict[str, list[int]] = {}

    def _word(self, word: str) -> list[int]:
        if self.whole and word in self.vocab:
            return [self.vocab[word]]
        parts = list(word)
        while len(parts) > 1:
            rank, at = min((self.rank.get(pair, NO_MERGE), i) for i, pair in enumerate(zip(parts, parts[1:])))
            if rank == NO_MERGE:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self.vocab[p] for p in parts]

    def _piece(self, text: str) -> list[int]:
        if text not in self.seen:
            self.seen[text] = self._word("".join(self.letters[b] for b in text.encode("utf-8")))
        return self.seen[text]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self.marks.split(text) if self.marks else [text]:
            if chunk in self.added:
                ids.append(self.added[chunk])
                continue
            at = 0
            for hit in self.split.finditer(chunk):
                if hit.start() > at:  # text the pattern passes over is a piece of its own
                    ids += self._piece(chunk[at:hit.start()])
                if hit.group():
                    ids += self._piece(hit.group())
                at = hit.end()
            if at < len(chunk):
                ids += self._piece(chunk[at:])
        return ids


class Stream:
    """One reply's tokens to text. A reply opens inside the header the prompt left open ("<|start|>assistant"); a
    header names who the message is for: the model itself (thinking), the user, or a tool."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self.framed = {"<|start|>", "<|message|>"} <= set(tok.added)
        self.header: str | None = "" if self.framed else None  # None: inside a message
        self.channel = "text"

    def plain(self, token: int) -> list[tuple[str, str]]:
        """The text a token completes; a marker has none."""
        if token in self.tok.names:
            return []
        if token not in self.tok.bytes:
            raise ChatError(f"token {token} is not in the tokenizer")
        text = self.utf8.decode(self.tok.bytes[token])
        return [(self.channel, text)] if text else []

    def _to(self, header: str) -> str:
        hit = regex.search(r"\bto=(\S+)", header)
        who = hit.group(1) if hit else "user"
        return {"self": "thinking", "commentary": "thinking", "user": "text"}.get(who, "tool:" + who)

    def feed(self, token: int) -> list[tuple[str, str]]:
        mark = self.tok.names.get(token) if self.framed else None
        if mark == "<|start|>":
            self.header = ""
        elif mark == "<|message|>":
            self.channel, self.header = self._to(self.header or ""), None
        elif self.header is not None:
            self.header += "".join(text for _, text in self.plain(token))
        else:
            return self.plain(token)
        return []


class ModelText:
    """The text side of a model folder."""

    def __init__(self, folder: Path) -> None:
        def read(name: str) -> dict:
            path = folder / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        self.tok = Tokenizer(read("tokenizer.json"))
        config = read("tokenizer_config.json")
        self.special = {k: v["content"] if isinstance(v, dict) else v for k, v in config.items()
                        if k in ("bos_token", "eos_token", "pad_token") and v}
        defaults = read("generation_config.json")
        self.sampling = {k: defaults[k] for k in SAMPLING if k in defaults} if defaults.get("do_sample") else {"temperature": 0.0}
        self.template = self._template((folder / "chat_template.jinja").read_text(encoding="utf-8"))

    @staticmethod
    def _template(source: str) -> jinja2.Template:
        def refuse(why: str) -> None:
            raise ChatError(f"chat template: {why}")

        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                           extensions=[Generation, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
        env.globals["raise_exception"] = refuse
        env.globals["strftime_now"] = lambda form: datetime.now().strftime(form)
        return env.from_string(source)

    def render(self, messages: list[dict], **more) -> str:
        if not messages:
            raise ChatError("a chat without messages")
        given = {k: v for k, v in more.items() if v is not None}
        try:
            return self.template.render(messages=messages, add_generation_prompt=True, **self.special, **given)
        except jinja2.TemplateError as e:
            raise ChatError(f"chat template: {e}") from e

    def tokens(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def stream(self) -> Stream:
        return Stream(self.tok)

    def enqueue(self, req_id: int, ask: dict) -> dict:
        """The runner's request of a chat: the prompt's tokens, and the folder's sampling where the chat names none."""
        text = self.render(ask["messages"], tools=ask.get("tools"), reasoning_effort=ask.get("reasoning_effort"),
                           current_date=ask.get("current_date"))
        how = {**self.sampling, **{k: ask[k] for k in SAMPLING if ask.get(k) is not None}}
        return {"cmd": "enqueue", "req_id": req_id, "prompt_ids": self.tokens(text), "max_tokens": ask.get("max_tokens", 512),
                "do_sample": how.get("temperature", 1.0) > 0.0, **how}


class Runner:
    """A runner process: JSON lines in and out. Its own prints go to this process's stderr."""

    def __init__(self, command: list[str]) -> None:
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.is_ready = False
        self.next_id = 1

    def send(self, line: dict) -> None:
        try:
            self.proc.stdin.write(json.dumps(line) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError as e:
            raise ChatError("the runner ended") from e

    def frames(self) -> Iterator[dict]:
        for line in self.proc.stdout:
            if line.strip():
                yield json.loads(line)

    def ready(self) -> None:
        """Waits for the runner's start, once."""
        if self.is_ready:
            return
        for frame in self.frames():
            if frame.get("event") == "ready":
                self.is_ready = True
                return
            if frame.get("error"):
                raise ChatError(f"the runner did not start: {frame['error']}")
        raise ChatError("the runner ended before it was ready")

    def close(self) -> int:
        self.proc.stdin.close()
        return self.proc.wait()


def _events(name: str, stream: Stream, frame: dict) -> Iterator[dict]:
    if frame.get("event") == "token":
        for channel, text in stream.feed(frame["tok"]):
            kind, _, tool = channel.partition(":")
            yield {"id": name, "event": kind, "text": text, **({"name": tool} if tool else {})}
    elif frame.get("event") in ("done", "cancelled", "error"):
        yield {"id": name, **{k: frame[k] for k in ("event", "finish_reason", "error", "stats") if k in frame}}


def converse(model: ModelText, runner: Runner, asks: list[dict]) -> Iterator[dict]:
    """Sends every chat at once and yields their events as the runner makes them, until each has ended."""
    first = runner.next_id
    runner.next_id += len(asks)
    lines = [model.enqueue(first + i, ask) for i, ask in enumerate(asks)]
    runner.ready()
    for line in lines:
        runner.send(line)
    open_chats = {first + i: (str(ask.get("id", first + i)), model.stream()) for i, ask in enumerate(asks)}
    if not open_chats:
        return
    for frame in runner.frames():
        req = frame.get("req_id", frame.get("id"))
        if req not in open_chats:
            continue
        yield from _events(*open_chats[req], frame)
        if frame.get("event") in ("done", "cancelled", "error"):
            del open_chats[req]
            if not open_chats:
                return
    raise ChatError(f"the runner ended with {len(open_chats)} chats open")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--tokens-only", action="store_true", help="print the runner's request lines and start none")
    ap.add_argument("runner", nargs="*")
    args = ap.parse_args()
    asks = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        model = ModelText(args.model)
        if args.tokens_only or not args.runner:
            for i, ask in enumerate(asks):
                print(json.dumps(model.enqueue(i + 1, ask)))
            return 0
        runner = Runner(args.runner)
        for event in converse(model, runner, asks):
            print(json.dumps(event, ensure_ascii=False), flush=True)
        return runner.close()
    except ChatError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
