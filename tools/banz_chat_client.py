"""Streaming chat client for OpenAI compatible servers. Stdlib only.

parse_event, event_text and the stream loop come from lanes/speed4-20261222/bench_fair.py (chat, lines 36 to 75). This
version keeps the arrival time of every streamed piece, can be stopped from another thread (Abort) and can end its own
stream after a few pieces (a client that leaves). It sends chat requests and GETs, nothing else.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

READ_TIMEOUT_S = 900.0  # one socket read, not the whole chat; the hang guard decides what a stall is


class ChatError(RuntimeError):
    """A request that cannot work at all: bad endpoint, no model list, no prompt length."""


def parse_event(raw: bytes) -> dict | None:
    line = raw.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:") or line.endswith("[DONE]"):
        return None
    return json.loads(line[5:])


def _delta(event: dict) -> dict:
    return (event.get("choices") or [{}])[0].get("delta") or {}


def event_text(event: dict) -> str:
    delta = _delta(event)
    return (delta.get("content") or "") + (delta.get("reasoning_content") or "")


def event_content(event: dict) -> str:
    """The answer text only, without reasoning_content: what a non streaming reply holds as message.content."""
    return _delta(event).get("content") or ""


class Hooks(Protocol):
    """Told about a chat by stream_chat: the hang guard listens here."""

    def begin(self, key: str) -> None: ...

    def token(self, key: str, at: float) -> None: ...

    def end(self, key: str) -> None: ...


class NoHooks:
    def begin(self, key: str) -> None:
        pass

    def token(self, key: str, at: float) -> None:
        pass

    def end(self, key: str) -> None:
        pass


class Abort:
    """One stop switch for every open stream: trigger() cuts the sockets, so blocked reads end at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: set[socket.socket] = set()
        self.event = threading.Event()

    @property
    def is_set(self) -> bool:
        return self.event.is_set()

    def register(self, sock: socket.socket) -> bool:
        with self._lock:
            if self.event.is_set():
                return False
            self._open.add(sock)
            return True

    def release(self, sock: socket.socket | None) -> None:
        with self._lock:
            self._open.discard(sock)

    def trigger(self) -> None:
        with self._lock:
            self.event.set()
            socks = list(self._open)
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


@dataclass
class StreamOptions:
    """What a stream does besides reading: tell the hang guard, leave early (after a piece count, or when stop(now) says so),
    keep the text, wait longer for a first byte."""
    hooks: Hooks | None = None
    cancel_after: int | None = None
    stop: Callable[[float], bool] | None = None
    keep_text: bool = False
    read_timeout_s: float = READ_TIMEOUT_S


@dataclass
class ChatResult:
    """One chat: when each piece arrived and how it ended (ok, error, cancelled, aborted)."""
    key: str
    start: float
    pieces: list[tuple[float, int]] = field(default_factory=list)  # (arrival, characters) of pieces with text
    usage_tokens: int = 0
    prompt_tokens: int = 0
    status: str = "ok"
    error: str | None = None
    end: float = 0.0
    digest: str = ""
    parts: list[str] = field(default_factory=list)  # the text, only when StreamOptions.keep_text
    content_parts: list[str] = field(default_factory=list)  # the same without reasoning_content

    @property
    def text(self) -> str:
        return "".join(self.parts)

    @property
    def content(self) -> str:
        return "".join(self.content_parts)

    @property
    def first(self) -> float | None:
        return self.pieces[0][0] if self.pieces else None


def _parts(base: str) -> urllib.parse.SplitResult:
    parts = urllib.parse.urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ChatError(f"bad endpoint {base!r}: use http://host:port")
    return parts


def _connect(base: str, timeout: float) -> http.client.HTTPConnection:
    parts = _parts(base)
    make = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    return make(parts.hostname, parts.port, timeout=timeout)


def _url(base: str, path: str) -> str:
    return base.rstrip("/") + path


def _path(base: str, path: str) -> str:
    return _parts(base).path.rstrip("/") + path


def get_text(url: str, timeout: float = 5.0) -> str | None:
    """Body of a GET, or None when the server does not answer 200."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace") if resp.status == 200 else None
    except urllib.error.HTTPError as err:
        err.close()
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def health_ok(url: str, timeout: float = 3.0) -> bool:
    return get_text(url, timeout) is not None


def get_model(base: str) -> str:
    body = get_text(_url(base, "/v1/models"), timeout=15.0)
    if body is None:
        raise ChatError(f"{base}/v1/models gives no answer: is the server up and is this its address?")
    try:
        return json.loads(body)["data"][0]["id"]
    except (ValueError, KeyError, IndexError, TypeError) as err:
        raise ChatError(f"{base}/v1/models has no model id: {body[:200]!r}") from err


def _take(event: dict, result: ChatResult, opts: StreamOptions, digest) -> bool:
    """Fold one event into the result; True when it carried text."""
    if event.get("error"):
        raise ValueError(f"the server sent an error event: {str(event['error'])[:200]}")
    usage = event.get("usage") or {}
    result.usage_tokens = usage.get("completion_tokens", result.usage_tokens)
    result.prompt_tokens = usage.get("prompt_tokens", result.prompt_tokens)
    text = event_text(event)
    if not text:
        return False
    now = time.monotonic()
    result.pieces.append((now, len(text)))
    digest.update(text.encode("utf-8"))
    if opts.keep_text:
        result.parts.append(text)
        result.content_parts.append(event_content(event))
    if opts.hooks is not None:
        opts.hooks.token(result.key, now)
    return True


def _wants_out(result: ChatResult, opts: StreamOptions) -> bool:
    """True when the client should close the stream after this piece."""
    if opts.cancel_after is not None and len(result.pieces) >= opts.cancel_after:
        return True
    return opts.stop is not None and opts.stop(result.pieces[-1][0])


def _exchange(conn: http.client.HTTPConnection, base: str, body: dict, result: ChatResult, opts: StreamOptions) -> None:
    payload = json.dumps(body).encode("utf-8")
    conn.request("POST", _path(base, "/v1/chat/completions"), payload, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        result.status, result.error = "error", f"HTTP {resp.status}: {resp.read(300).decode('utf-8', 'replace')}"
        return
    digest = hashlib.sha256()
    for raw in iter(resp.readline, b""):
        event = parse_event(raw)
        if event is not None and _take(event, result, opts, digest) and _wants_out(result, opts):
            result.status = "cancelled"
            break
    result.digest = digest.hexdigest()[:16]


def _record_failure(result: ChatResult, err: Exception, abort: Abort) -> None:
    result.status = "aborted" if abort.is_set else "error"
    result.error = None if abort.is_set else f"{type(err).__name__}: {err}"


def stream_chat(base: str, body: dict, key: str, abort: Abort, options: StreamOptions | None = None) -> ChatResult:
    """Send one streaming chat and keep when every piece arrived. Never raises for a failed chat: see status."""
    opts = options or StreamOptions()
    hooks = opts.hooks or NoHooks()
    result = ChatResult(key=key, start=time.monotonic())
    conn = _connect(base, opts.read_timeout_s)
    sock = None
    hooks.begin(key)
    try:
        conn.connect()
        sock = conn.sock  # kept here: http.client drops conn.sock once a close-delimited answer starts
        if abort.register(sock):
            _exchange(conn, base, body, result, opts)
        else:
            result.status = "aborted"
    except (OSError, http.client.HTTPException, ValueError) as err:
        _record_failure(result, err, abort)
    finally:
        abort.release(sock)
        conn.close()
        result.end = time.monotonic()
        hooks.end(key)
    return result
