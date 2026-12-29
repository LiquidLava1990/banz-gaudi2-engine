#!/usr/bin/env python3
"""mg_prove.py <base url> <model>: what a new address must do before clients get it, in the sampling a client gets that names none:
a right first answer, a stream, and a tool call with its result handed back as Claude Code does it. Exit 0 only when all are right."""
import pathlib
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wire  # noqa: E402

TRIES = 2  # the answers are drawn: one that is not the wanted one may be asked for again, a fault may not
READ = {"name": "Read", "description": "Reads a file from the local filesystem.",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string", "description": "The absolute path"}}, "required": ["file_path"]}}
BASH = {"name": "Bash", "description": "Executes a bash command.",
        "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}
SYSTEM = [{"type": "text", "text": "You are a coding agent in a terminal. Use the tools to look at files; never guess what a file holds."}]


def answer(s: wire.Server) -> tuple:
    r = s.chat({"messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}], "max_tokens": 3000})
    return "paris" in r.text.lower() and r.stop == "stop", r


def stream(s: wire.Server) -> tuple:
    r = s.chat({"messages": [{"role": "user", "content": "Count from 1 to 20, the numbers alone, with commas between them."}], "max_tokens": 3000,
                "stream": True, "stream_options": {"include_usage": True}})
    pieces = len(wire.data_lines(r))
    return pieces >= 4 and "18" in r.text and "20" in r.text and bool(r.usage) and r.stop == "stop", r


def tool(s: wire.Server) -> tuple:
    """Two turns of an agent: the call, then its result; the second answer must hold what only the result says."""
    turns = [{"role": "user", "content": "Read the file /srv/box/name.txt and tell me the name in it."}]
    body = {"system": SYSTEM, "tools": [READ, BASH], "max_tokens": 3000, "stream": True}
    first = s.messages(body | {"messages": turns})
    if first.code != 200 or first.faults or len(first.calls) != 1 or first.calls[0] != ["Read", {"file_path": "/srv/box/name.txt"}] or not first.ids:
        return False, first
    said = [{"type": "text", "text": first.text}] if first.text else []
    turns += [{"role": "assistant", "content": [*said, {"type": "tool_use", "id": first.ids[0], "name": "Read", "input": first.calls[0][1]}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": first.ids[0], "content": "heron-4417\n"}]}]
    second = s.messages(body | {"messages": turns})
    return "heron-4417" in second.text, second


def prove(s: wire.Server, name: str, ask) -> bool:
    for _ in range(TRIES):
        t0 = time.monotonic()
        good, r = ask(s)
        good = good and r.code == 200 and not r.faults
        print(f"[PROVE] {name}: {'right' if good else 'WRONG'}, {time.monotonic() - t0:.1f} s, {r.short()}"[:400], flush=True)
        if good or r.code != 200 or r.faults:
            return good
    return False


def main(argv: list) -> int:
    s = wire.Server(argv[0], argv[1], limit_s=120)
    listed = [m["id"] for m in s.get("/v1/models").body.get("data", [])]
    print(f"[PROVE] models: {', '.join(listed)}")
    return 0 if all([prove(s, "answer", answer), prove(s, "stream", stream), prove(s, "tool call", tool)]) else 5


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except OSError as error:
        sys.exit(f"[PROVE] WRONG: {error!r}")
