#!/usr/bin/env python3
"""router_two_models.py: what one address with two models needs from the router, asked of the real router program and two
small backends on free local ports. No card, no live port. Exit 1 while a need is open."""
import json
import pathlib
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROUTER = pathlib.Path(__file__).resolve().parents[3] / "tools" / "banz_dp4_router.py"
MODELS = ("model-a", "model-b")


def backend(model: str) -> int:
    """A server of one model as ours is: another model's name is a 404."""
    class Handler(BaseHTTPRequestHandler):
        def give(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self.give(200, {"object": "list", "data": [{"id": model}]} if self.path == "/v1/models" else {"status": "ready"})

        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["content-length"])))["model"]
            self.give(200 if asked == model else 404, {"served_by": model, "model": asked})

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_port


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ask(url: str, body: dict | None = None) -> tuple:
    data = json.dumps(body).encode() if body else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, {"content-type": "application/json"}), timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except OSError:
        return 0, {}


def needs(base: str) -> list:
    # shuffled: turns that alternate can fall in step with the router's own round robin and look right by luck
    right, order = {}, random.Random(7).choices(MODELS, k=60)
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
        got = [ask(base + path, {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": f"chat {i}"}]})[0] for i, model in enumerate(order)]
        right[path] = (got.count(200), sorted(set(got)))
    listed = [m["id"] for m in ask(base + "/v1/models")[1].get("data", [])]
    unknown = ask(base + "/v1/messages", {"model": "model-c", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]})
    return [(f"{path}: {n} of 60 requests reach a copy of the model they name (statuses {seen})", n == 60) for path, (n, seen) in right.items()] + [
        (f"/v1/models lists {listed}, both are served", sorted(listed) == sorted(MODELS)),
        (f"an unknown model is a 404 in the Anthropic form: {unknown}", unknown[0] == 404 and unknown[1].get("type") == "error")]


def main() -> int:
    port, urls = free_port(), ",".join(f"http://127.0.0.1:{backend(m)}" for m in MODELS)
    child = subprocess.Popen([sys.executable, str(ROUTER), "--host", "127.0.0.1", "--port", str(port), "--backends", urls, "--answer-check-interval", "0", "--health-interval", "0.3"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base, until = f"http://127.0.0.1:{port}", time.time() + 10
        while ask(base + "/ready")[0] != 200 and time.time() < until:
            time.sleep(0.1)
        time.sleep(1)
        found = needs(base)
    finally:
        child.terminate()
        child.wait(10)
    print(*[f"{'ok  ' if ok else 'OPEN'} {text}" for text, ok in found], sep="\n")
    return 0 if all(ok for _, ok in found) else 1


if __name__ == "__main__":
    sys.exit(main())
