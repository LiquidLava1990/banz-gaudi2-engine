"""The two protocols as their clients read them: sends a request, joins a stream, checks the order of its events."""
import json
import socket
import urllib.error
import urllib.request
from urllib.parse import urlsplit

HEADERS = {"content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "local", "user-agent": "client-protocol-test"}


class Reply:
    """What a client ends up with, the same for both protocols."""

    def __init__(self, code: int, raw: str, kind: str = "") -> None:
        self.code, self.raw, self.kind = code, raw, kind
        self.think = self.text = self.stop = ""
        self.calls, self.usage, self.faults, self.ids = [], {}, [], []
        self.calls_after_text = True

    @property
    def body(self) -> dict:
        try:
            out = json.loads(self.raw)
            return out if isinstance(out, dict) else {}
        except ValueError:
            return {}

    @property
    def error(self) -> dict:
        found = self.body.get("error")
        return found if isinstance(found, dict) else {}

    def same_as(self, other: "Reply") -> bool:
        return (self.think, self.text, self.calls, self.stop) == (other.think, other.text, other.calls, other.stop)

    def short(self) -> str:
        if self.code != 200:
            return f"{self.code} {self.raw[:220]}"
        return f"stop={self.stop} think={self.think[:40]!r} text={self.text[:120]!r} calls={json.dumps(self.calls, ensure_ascii=False)[:260]} faults={self.faults}"


def arguments(raw: str, reply: Reply):
    try:
        return json.loads(raw)
    except ValueError:
        reply.faults.append(f"arguments are not JSON: {raw[:80]!r}")
        return raw


class Server:
    def __init__(self, base: str, model: str | None = None, limit_s: float = 300) -> None:
        self.base, self.sent, self.limit_s = base.rstrip("/"), 0, limit_s
        self.model = model or self.get("/v1/models").body["data"][0]["id"]

    def raw(self, path: str, data: bytes | None, headers: dict | None = None) -> Reply:
        ask = urllib.request.Request(self.base + path, data, {**HEADERS, **(headers or {})})
        try:
            with urllib.request.urlopen(ask, timeout=self.limit_s) as r:
                return Reply(r.status, r.read().decode(), r.headers.get("content-type", ""))
        except urllib.error.HTTPError as e:
            return Reply(e.code, e.read().decode(), e.headers.get("content-type", ""))

    def get(self, path: str) -> Reply:
        return self.raw(path, None)

    def post(self, path: str, body: dict) -> Reply:
        self.sent += "count_tokens" not in path
        return self.raw(path, json.dumps({"model": self.model, **body}).encode())

    def chat(self, body: dict) -> Reply:
        r = self.post("/v1/chat/completions", body)
        if r.code == 200:
            (read_chunks if body.get("stream") else read_chat)(r)
        return r

    def messages(self, body: dict) -> Reply:
        r = self.post("/v1/messages", body)
        if r.code == 200:
            (read_events if body.get("stream") else read_message)(r)
        return r

    def hang_up(self, path: str, body: dict, after: bytes) -> bytes:
        """Reads until `after` came, then drops the connection as a client that was stopped does."""
        self.sent += 1
        at, data = urlsplit(self.base), json.dumps({"model": self.model, **body}).encode()
        head = "".join(f"{k}: {v}\r\n" for k, v in {**HEADERS, "host": at.netloc, "content-length": str(len(data))}.items())
        seen = b""
        with socket.create_connection((at.hostname, at.port), timeout=self.limit_s) as s:
            s.sendall(f"POST {path} HTTP/1.1\r\n{head}\r\n".encode() + data)
            while after not in seen:
                piece = s.recv(4096)
                if not piece:
                    break
                seen += piece
        return seen


def read_chat(r: Reply) -> None:
    choice = r.body["choices"][0]
    m = choice["message"]
    r.think, r.text, r.stop, r.usage = m.get("reasoning_content") or "", m.get("content") or "", choice["finish_reason"], r.body["usage"]
    for c in m.get("tool_calls") or []:
        r.calls.append([c["function"]["name"], arguments(c["function"]["arguments"], r)])
        r.ids.append(c["id"])


def data_lines(r: Reply) -> list:
    return [line[6:] for line in r.raw.splitlines() if line.startswith("data: ")]


def read_chunks(r: Reply) -> None:
    lines, held = data_lines(r), {}
    if not lines or lines[-1] != "[DONE]":
        r.faults.append("the stream does not end in [DONE]")
    for chunk in map(json.loads, [line for line in lines if line != "[DONE]"]):
        if "error" in chunk:
            r.faults.append(f"error in the stream: {chunk['error']}")
            continue
        r.usage = chunk.get("usage") or r.usage
        for choice in chunk["choices"]:
            delta = choice["delta"]
            r.think += delta.get("reasoning_content") or ""
            r.text += delta.get("content") or ""
            r.stop = choice["finish_reason"] or r.stop
            for c in delta.get("tool_calls") or []:
                at = held.setdefault(c["index"], {"id": "", "name": "", "arguments": ""})
                at["id"] += c.get("id") or ""
                at["name"] += c["function"].get("name") or ""
                at["arguments"] += c["function"].get("arguments") or ""
    r.calls = [[c["name"], arguments(c["arguments"], r)] for _, c in sorted(held.items())]
    r.ids = [c["id"] for _, c in sorted(held.items())]


def read_blocks(blocks: list, r: Reply) -> None:
    for b in blocks:
        if b["type"] == "thinking":
            r.think += b["thinking"]
            r.faults += [] if b.get("signature") else ["a thinking block has no signature"]
        elif b["type"] == "text":
            r.text += b["text"]
        elif b["type"] == "tool_use":
            r.calls.append([b["name"], b["input"]])
            r.ids.append(b["id"])
        else:
            r.faults.append(f"unknown block {b['type']}")


def read_message(r: Reply) -> None:
    r.stop, r.usage = r.body["stop_reason"], r.body["usage"]
    read_blocks(r.body["content"], r)


DELTAS = {"text_delta": ("text", "text"), "thinking_delta": ("thinking", "thinking"), "signature_delta": ("thinking", "signature"),
          "input_json_delta": ("tool_use", "partial_json")}


def read_events(r: Reply) -> None:
    """The stream as Anthropic's own client builds it, with every break of the event order as a fault."""
    events = [json.loads(line) for line in data_lines(r)]
    names = [line[7:] for line in r.raw.splitlines() if line.startswith("event: ")]
    if names != [e["type"] for e in events]:
        r.faults.append("event names and data types differ")
    kinds = [e["type"] for e in events if e["type"] != "ping"]
    if kinds[:1] != ["message_start"] or kinds[-2:] != ["message_delta", "message_stop"]:
        r.faults.append(f"starts {kinds[:1]}, ends {kinds[-2:]}")
    blocks, open_at = [], None
    for e in events:
        if e["type"] == "content_block_start":
            if open_at is not None or e["index"] != len(blocks):
                r.faults.append(f"block {e['index']} starts while {open_at} is open, {len(blocks)} known")
            blocks.append({**e["content_block"], "partial_json": ""})
            open_at = e["index"]
        elif e["type"] == "content_block_delta":
            kind, key = DELTAS[e["delta"]["type"]]
            if e["index"] != open_at or blocks[open_at]["type"] != kind:
                r.faults.append(f"{e['delta']['type']} for block {e['index']} while {open_at} is open")
            blocks[e["index"]][key] += e["delta"][key]
        elif e["type"] == "content_block_stop":
            open_at = None if e["index"] == open_at else r.faults.append(f"stop of block {e['index']}")
        elif e["type"] == "message_delta":
            r.stop, r.usage = e["delta"]["stop_reason"], e["usage"]
        elif e["type"] == "error":
            r.faults.append(f"error in the stream: {e['error']}")
    for b in blocks:
        if b["type"] == "tool_use":
            b["input"] = arguments(b["partial_json"] or "{}", r)
    read_blocks(blocks, r)
