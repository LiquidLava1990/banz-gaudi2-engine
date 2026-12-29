"""Fake OpenAI server for the gate kit tests and dry runs. No card and no real server. Stdlib only.

One engine thread steps all open chats together like a batched runner: a step costs base_ms + per_chat_ms x chats, gives
every open chat one token and writes the runner log lines the gate reads (PROF_SL and STATS in the dsv41 shape).
Planted faults: hole_count (that chat count is slow), stall_count (the engine stops for stall_s while /health says ok),
fallback_from_count (the fallback counter rises), fail_requests (HTTP 500), bad_log_line (a CG timeout line).

  python3 -I fake_openai_server.py --port 18999 --log run.log --hole 5 --stall 2 --stall-s 20
"""
from __future__ import annotations

import argparse
import http.server
import json
import pathlib
import queue
import re
import threading
import time
from dataclasses import dataclass


@dataclass
class FakeConfig:
    base_ms: float = 12.0
    per_chat_ms: float = 3.0
    hole_count: int | None = None
    hole_factor: float = 1.6
    stall_count: int | None = None
    stall_s: float = 0.0
    stall_after_steps: int = 3  # steps at stall_count chats before the stall, so tokens were flowing
    health_ok_during_stall: bool = True
    fallback_from_count: int | None = None
    fail_requests: tuple[int, ...] = ()
    bad_log_line: str | None = None
    bad_log_after_steps: int = 0
    accept_share: float = 0.6
    rows_per_chat: int = 6
    buckets: tuple[int, ...] = (6, 24, 32, 48, 64, 96)
    join_wait_s: float = 0.03
    serial: bool = False  # serve one chat at a time (the others wait): a server that cannot hold chats together
    forget_beyond_tokens: int | None = None  # needles deeper than this are left out of the answer
    leak_previous_marker: bool = False  # needle answers also name the key of the request before (a mixing bug)
    prefill_s_per_word: float = 0.0  # prompts are read one at a time, this long a word, before the chat joins the steps


NEEDLE = re.compile(r"NOTE: the secret code at position (\d+) is (KV[0-9A-F]+)")
PASSKEY = re.compile(r"BANZ-KEY-[0-9A-F]{8}-\d{4}")
NEEDLE_ANSWER_TOKENS = 60


class Chat:
    def __init__(self, tokens: int, texts: list[str] | None = None) -> None:
        self.queue: queue.Queue = queue.Queue()
        self.total = self.remaining = tokens
        self.texts = texts
        self.alive = True

    def take(self) -> str:
        """Text of the next token; the planned answer first, then filler."""
        index = self.total - self.remaining
        self.remaining -= 1
        return self.texts[index] if self.texts and index < len(self.texts) else f"t{self.remaining} "


class FakeEngine:
    def __init__(self, cfg: FakeConfig, log_path: str | pathlib.Path | None) -> None:
        self.cfg = cfg
        self.closing = threading.Event()
        self.in_stall = False
        self.last_key: str | None = None
        self.prompt_tokens_seen: list[int] = []  # of requests that write more than one token
        self._chats: list[Chat] = []
        self._cond = threading.Condition()
        self._log = open(log_path, "a", buffering=1, encoding="utf-8") if log_path else None
        self._counts = {"steps": 0, "accepted": 0, "drafted": 0, "fallback": 0, "requests": 0}
        self._stalled_once = False
        self._steps_at_stall_count = 0
        self._prefill_lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="fake-engine", daemon=True)
        self._thread.start()

    def prefill(self, words: int) -> None:
        """Read a prompt: one at a time, so long prompts start their answers one after the other."""
        if self.cfg.prefill_s_per_word > 0:
            with self._prefill_lock:
                self.closing.wait(self.cfg.prefill_s_per_word * words)

    def add(self, chat: Chat) -> None:
        with self._cond:
            self._chats.append(chat)
            self._cond.notify_all()

    def remove(self, chat: Chat) -> None:
        chat.alive = False
        with self._cond:
            if chat in self._chats:
                self._chats.remove(chat)

    def next_request(self) -> int:
        with self._cond:
            self._counts["requests"] += 1
            return self._counts["requests"]

    def healthy(self) -> bool:
        return not (self.in_stall and not self.cfg.health_ok_during_stall)

    def metrics_text(self) -> str:
        c = self._counts
        return (f"banz_fallback_total {c['fallback']}\nbanz_mtp_accepted_total {c['accepted']}\n"
                f"banz_mtp_drafted_total {c['drafted']}\n")

    def step_ms(self, chats: int) -> float:
        ms = self.cfg.base_ms + self.cfg.per_chat_ms * chats
        return round(ms * (self.cfg.hole_factor if chats == self.cfg.hole_count else 1.0), 1)

    def bucket_for(self, rows: int) -> int:
        return next((b for b in self.cfg.buckets if b >= rows), rows)

    def close(self) -> None:
        self.closing.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5.0)
        if self._log:
            self._log.close()

    def _loop(self) -> None:
        while not self.closing.is_set():
            with self._cond:
                if not self._chats:
                    self._cond.wait(0.05)
                busy = bool(self._chats)
            if busy:
                self.closing.wait(self.cfg.join_wait_s)
                while self._step():
                    pass

    def _nap(self, seconds: float) -> None:
        """Sleep that stops when the server closes, and keeps 1 ms accuracy on every platform."""
        end = time.perf_counter() + seconds
        while not self.closing.is_set() and time.perf_counter() < end:
            time.sleep(min(0.002, max(0.0, end - time.perf_counter())))

    def _step(self) -> bool:
        with self._cond:
            chats = [c for c in self._chats if c.alive]
        chats = chats[:1] if self.cfg.serial else chats
        if not chats or self.closing.is_set():
            return False
        self._maybe_stall(len(chats))
        ms = self.step_ms(len(chats))
        self._nap(ms / 1000.0)
        self._emit(chats, ms)
        return True

    def _maybe_stall(self, chats: int) -> None:
        if chats != self.cfg.stall_count or self._stalled_once:
            return
        self._steps_at_stall_count += 1
        if self._steps_at_stall_count > self.cfg.stall_after_steps:
            self._stalled_once, self.in_stall = True, True
            self.closing.wait(self.cfg.stall_s)
            self.in_stall = False

    def _emit(self, chats: list[Chat], ms: float) -> None:
        for chat in chats:
            chat.queue.put(chat.take())
            if chat.remaining <= 0:
                chat.queue.put(None)
                self.remove(chat)
        self._write_log(len(chats), ms)

    def _write_log(self, chats: int, ms: float) -> None:
        c, cfg = self._counts, self.cfg
        c["steps"] += 1
        c["drafted"] += 5 * chats
        c["accepted"] += round(cfg.accept_share * 5 * chats)
        if cfg.fallback_from_count is not None and chats >= cfg.fallback_from_count:
            c["fallback"] += 1
        if self._log is None:
            return
        rows = cfg.rows_per_chat * chats
        self._log.write(f"[PROF_SL] b={self.bucket_for(rows)} rows={rows} tbl=0.0 meta=0.0 in=0.1 exec={ms - 0.5:.1f} "
                        f"tap=0.0 log=0.1 tot={ms:.1f} ms\n[STATS] request fallback_count={c['fallback']}\n"
                        f"[STATS] mtp accepted={c['accepted']} drafted={c['drafted']} verifies={c['steps']} suffix_hits=0\n")
        if cfg.bad_log_line and c["steps"] == cfg.bad_log_after_steps:
            self._log.write(cfg.bad_log_line + "\n")


def passkey_answer(prompt: str, engine: FakeEngine) -> list[str] | None:
    """For the long gate's passkey question: the key of the prompt, filler words, and (with the fault) the last key."""
    keys = list(dict.fromkeys(PASSKEY.findall(prompt)))
    if not keys:
        return None
    named = keys + ([engine.last_key] if engine.cfg.leak_previous_marker and engine.last_key else [])
    engine.last_key = keys[0]
    return [f"{key} " for key in named] + ["ok "] * NEEDLE_ANSWER_TOKENS


def answer_for(prompt: str, engine: FakeEngine, wanted: int) -> list[str] | None:
    """For the needle questions: the codes in the prompt (those not deeper than forget_beyond_tokens), then numbers."""
    cfg = engine.cfg
    if "session passkey" in prompt:
        return passkey_answer(prompt, engine)
    if "secret codes that start with KV" not in prompt:
        return None
    found = NEEDLE.findall(prompt)
    codes = [code + " " for pos, code in found if cfg.forget_beyond_tokens is None or int(pos) <= cfg.forget_beyond_tokens]
    return (codes + [f"{n} " for n in range(1, wanted)])[:wanted]


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "FakeOpenAI/1"

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        engine: FakeEngine = self.server.engine
        path = self.path.split("?")[0]
        if path in ("/health", "/ready"):
            self._send(200 if engine.healthy() else 503, "text/plain", b"ok" if engine.healthy() else b"not ok")
        elif path == "/v1/models":
            self._send(200, "application/json", json.dumps({"data": [{"id": "fake-model"}]}).encode())
        elif path == "/metrics":
            self._send(200, "text/plain", engine.metrics_text().encode())
        else:
            self._send(404, "text/plain", b"no such path")

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send(404, "text/plain", b"no such path")
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        engine: FakeEngine = self.server.engine
        if engine.next_request() in engine.cfg.fail_requests:
            self._send(500, "text/plain", b"planted failure")
            return
        prompt = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
        words = len(prompt.split())
        wanted = int(body.get("max_tokens") or 16)
        if wanted > 1:
            engine.prompt_tokens_seen.append(words)
        texts = answer_for(prompt, engine, wanted)
        self._stream(engine, words, len(texts) if texts else wanted, texts)

    def _stream(self, engine: FakeEngine, words: int, wanted: int, texts: list[str] | None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chat = Chat(wanted, texts)
        engine.prefill(words)
        engine.add(chat)
        try:
            self._pump(engine, chat, words, wanted)
        except OSError:
            pass
        finally:
            engine.remove(chat)

    def _pump(self, engine: FakeEngine, chat: Chat, words: int, wanted: int) -> None:
        while not engine.closing.is_set():
            try:
                item = chat.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                usage = {"choices": [], "usage": {"prompt_tokens": words, "completion_tokens": wanted}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                return
            event = {"choices": [{"delta": {"content": item}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())


class _Httpd(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


class FakeServer:
    """Context manager: with FakeServer(cfg, log_path) as server: ... server.url"""

    def __init__(self, cfg: FakeConfig | None = None, log_path: str | pathlib.Path | None = None,
                 port: int = 0) -> None:
        self.engine = FakeEngine(cfg or FakeConfig(), log_path)
        self.httpd = _Httpd(("127.0.0.1", port), Handler)
        self.httpd.engine = self.engine
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="fake-http", daemon=True)

    def __enter__(self) -> FakeServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.engine.close()
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="fake OpenAI server with planted faults")
    parser.add_argument("--port", type=int, default=18999)
    parser.add_argument("--log", help="runner log to write")
    parser.add_argument("--hole", type=int, help="chat count that is slow")
    parser.add_argument("--stall", type=int, help="chat count at which the engine stops once")
    parser.add_argument("--stall-s", type=float, default=20.0)
    args = parser.parse_args(argv)
    cfg = FakeConfig(hole_count=args.hole, stall_count=args.stall, stall_s=args.stall_s)
    with FakeServer(cfg, args.log, args.port) as server:
        print(f"fake OpenAI server at {server.url} (Ctrl-C to stop)", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
