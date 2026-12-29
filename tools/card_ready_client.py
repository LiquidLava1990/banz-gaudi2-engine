#!/usr/bin/env python3
"""Runs in the box of tools/banz_card_ready.py: starts the real HTTP server with its runner, no card.

  python3 -I card_ready_client.py replies <tokenizer.json> <reply text file> <out>     the stand-in's replies as token ids
  python3 -I card_ready_client.py start <its line at the missing card> <runner log> <server> <arguments...>    how far does the real runner come?
  python3 -I card_ready_client.py chat <runner log> <question> <word of the right answer> <server> <arguments...>

`start` is right when the runner takes its arguments, spec and pack and stops at the missing card, nowhere before.
`chat` is right when a streamed answer holds the word. An error in the stream is an error, whatever the HTTP status says.
"""
import contextlib
import json
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NO_CARD = "[FAIL] setup: "  # the runner prints it when all before the card is right
STEP_S = 0.2
WAIT_S = 180.0  # a big host table is touched page by page before the card


@contextlib.contextmanager
def server(command: list):
    with open("/work/server.log", "wb") as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield proc
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def base_of(command: list) -> str:
    return "http://" + command[command.index("--bind") + 1]


def failure(log: Path) -> str:
    text = log.read_text(errors="replace") if log.exists() else ""
    return next((line for line in text.splitlines() if "[FAIL]" in line), "")


def ready(proc: subprocess.Popen, base: str, log: Path) -> str:
    """"" when the server is ready, else why not."""
    for _step in range(int(WAIT_S / STEP_S)):  # not the clock: a box may be paused meanwhile
        if failure(log):
            return failure(log)
        if proc.poll() is not None:
            return "the server ended: " + Path("/work/server.log").read_text(errors="replace").strip()[-300:]
        with contextlib.suppress(urllib.error.URLError, OSError):
            with urllib.request.urlopen(f"{base}/ready", timeout=5) as resp:
                if resp.status == 200:
                    return ""
        time.sleep(STEP_S)
    return f"not ready after {WAIT_S:.0f} s"


def ask(base: str, question: str) -> str:
    with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as resp:
        model = json.loads(resp.read())["data"][0]["id"]
    body = {"model": model, "stream": True, "max_tokens": 200, "temperature": 0, "messages": [{"role": "user", "content": question}]}
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith("event:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:]) if line.startswith("data:") else {"error": line}
            if event.get("error"):
                raise RuntimeError(f"status {resp.status} with an error: {json.dumps(event['error'])[:400]}")
            for choice in event.get("choices") or []:
                text += (choice.get("delta") or {}).get("content") or ""
    return text


def main(argv: list) -> int:
    if argv[0] == "replies":
        sys.path.append("/library")  # the reference's own library: any tokenizer.json, as the server reads it
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(argv[1]).encode(Path(argv[2]).read_text(encoding="utf-8"), add_special_tokens=False).ids
        return 0 if Path(argv[3]).write_text(" ; " + " ".join(map(str, ids)) + "\n", encoding="utf-8") else 1
    no_card = argv.pop(1) if argv[0] == "start" else ""
    log = Path(argv[1])
    command = argv[2:] if argv[0] == "start" else argv[4:]
    with server(command) as proc:
        why = ready(proc, base_of(command), log)
        if argv[0] == "start":
            ok = why.startswith(no_card)
            print("the runner stops only at the missing card" if ok else f"the runner does not get to the card: {why or 'ready?'}")
            return 0 if ok else 1
        if why:
            return print(f"no chat: {why}"), 1
        try:
            text = ask(base_of(command), argv[2])
        except (OSError, RuntimeError, ValueError) as error:
            return print(f"the chat is refused: {error}"), 1
        ok = argv[3].lower() in text.lower()
        print(f"answer {text!r}" + ("" if ok else f" does not hold {argv[3]!r}"))
        return 0 if ok else 1


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.exit(code if isinstance(code, int) else code[1])
