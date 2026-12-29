#!/usr/bin/env python3
"""A runner without a card or weights for the client protocol tests: speaks the server's stdio protocol 2, finds the last
[[name]] mark in the prompt and writes that script (thinking, text, calls) in the form of tool text the tokenizer's model
uses. STAND_IN_TOKENIZER: tokenizer.json. STAND_IN_SCRIPTS: the scripts as JSON. STAND_IN_STEP_MS: time of a token."""
import json
import os
import queue
import re
import sys
import threading
import time

from tokenizers import Tokenizer

TOK = Tokenizer.from_file(os.environ["STAND_IN_TOKENIZER"])
SCRIPTS = json.loads(open(os.environ["STAND_IN_SCRIPTS"], encoding="utf-8").read())
STEP_S = float(os.environ.get("STAND_IN_STEP_MS", "1")) / 1000
LOG = os.environ.get("STAND_IN_LOG")


def as_text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def recipients_form(s: dict, _: str) -> str:
    """Every message names its recipient."""
    parts = [f" to=self<|message|>{s['think']}"] if s.get("think") else []
    if s.get("text"):
        parts.append(f" to={'commentary' if s.get('calls') else 'user'}<|message|>{s['text']}")
    for name, args in s.get("calls", []):
        inner = "".join(f'<atem:parameter name="{k}">{as_text(v)}</atem:parameter>\n' for k, v in args.items())
        parts.append(f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n{inner}</atem:invoke>\n</atem:function_calls>')
    return "<|eom|><|start|>assistant".join(parts) + "<|eot|>"


def thought(s: dict, prompt: str) -> str:
    opened = prompt.rfind("<think>") > prompt.rfind("</think>")
    return (s.get("think", "") + "</think>\n\n") if opened else ""


def dsml_form(s: dict, prompt: str) -> str:
    out = thought(s, prompt).rstrip("\n") + s.get("text", "")
    calls = ""
    for name, args in s.get("calls", []):
        inner = "".join(f'<｜DSML｜ parameter name="{k}" string="{str(isinstance(v, str)).lower()}">{as_text(v)}</｜DSML｜ parameter>\n' for k, v in args.items())
        calls += f'<｜DSML｜ invoke name="{name}">\n{inner}</｜DSML｜ invoke>\n'
    return out + (f"\n\n<｜DSML｜ calls>\n{calls}</｜DSML｜ calls>" if calls else "") + "<｜end▁of▁sentence｜>"


def tagged_form(s: dict, prompt: str) -> str:
    out = thought(s, prompt) + s.get("text", "")
    for name, args in s.get("calls", []):
        inner = "".join(f"<parameter={k}>\n{as_text(v)}\n</parameter>\n" for k, v in args.items())
        out += f"\n<tool_call>\n<function={name}>\n{inner}</function>\n</tool_call>"
    return out + "<|im_end|>"


FORMS = [("<|eom|>", recipients_form, "<|eot|>"), ("<｜Assistant｜>", dsml_form, "<｜end▁of▁sentence｜>"), ("<|im_end|>", tagged_form, "<|im_end|>")]
FORM, END = next((form, TOK.token_to_id(end)) for mark, form, end in FORMS if TOK.token_to_id(mark) is not None)


def reply(ids: list) -> tuple:
    """The tokens to write, and how many of them are thinking."""
    prompt = TOK.decode(ids, skip_special_tokens=False)
    marks = [m for m in re.findall(r"\[\[(\w+)\]\]", prompt) if m in SCRIPTS]
    script = SCRIPTS[marks[-1]] if marks else {"think": "No mark.", "text": "The capital of France is Paris."}
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"mark": marks[-1] if marks else None, "prompt": prompt}, ensure_ascii=False) + "\n")
    out = TOK.encode(FORM(script, prompt), add_special_tokens=False).ids
    closes = TOK.token_to_id("</think>")
    return out, out.index(closes) + 1 if closes in out else 0


def put(frame: dict) -> None:
    sys.stdout.write(json.dumps(frame) + "\n")
    sys.stdout.flush()


def take(msg, chats: dict) -> bool:
    if msg is None or msg.get("cmd") == "shutdown":
        return False
    if msg.get("cmd") == "ping":
        put({"event": "pong", "seq": msg.get("seq", 0)})
    elif msg.get("cmd") in ("cancel", "abort"):
        rid = msg.get("req_id", msg.get("id"))
        chats.pop(rid, None)
        put({"event": "cancelled", "req_id": rid, "id": rid})
        if LOG:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"cancelled": rid}) + "\n")
    elif msg.get("cmd") in ("enqueue", "generate"):
        ids = msg["prompt_ids"]
        out, thinking = reply(ids)
        chats[msg.get("req_id", msg.get("id"))] = {"left": out[:msg["max_tokens"]], "thinking": thinking, "prompt": len(ids), "made": 0}
    return True


def step(chats: dict) -> None:
    for rid, c in list(chats.items()):
        tok = c["left"].pop(0)
        c["made"] += 1
        put({"event": "token", "req_id": rid, "id": rid, "tok": tok, "text": "", "is_thinking": c["made"] <= c["thinking"], "done": False})
        if not c["left"]:
            put({"event": "done", "req_id": rid, "id": rid, "done": True, "finish_reason": "stop" if tok == END else "length", "slot_id": 0, "cached_tokens": 0,
                 "stats": {"prompt_tokens": c["prompt"], "output_tokens": c["made"], "cached_tokens": 0, "free_hbm_gib": 60.0}})
            del chats[rid]


def main() -> int:
    put({"event": "ready", "model": "stand-in", "tp": 1, "protocol_version": 2, "max_slots": 16, "continuous_batching": True,
         "chunked_prefill": True, "prefix_checkpoints": False, "queued_progress": True})
    lines: queue.Queue = queue.Queue()

    def read() -> None:
        for raw in sys.stdin:
            lines.put(json.loads(raw))
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    chats: dict = {}
    while True:
        while not chats or not lines.empty():
            if not take(lines.get(), chats):
                return 0
        time.sleep(STEP_S)
        step(chats)


if __name__ == "__main__":
    if LOG:
        sys.stderr = open(LOG + ".err", "a", encoding="utf-8", buffering=1)
    sys.exit(main())
