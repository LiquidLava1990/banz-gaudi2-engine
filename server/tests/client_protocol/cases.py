"""One function a case: asks a server as Claude Code, OpenCode or an agent team does and says what came back wrong.
Every case has a script the stand-in runner answers with; a real model gets the same words as a plain request."""
import json
import re
import time

import sent
from sent import CODE, FILE, SYSTEM, TODOS, anthropic_tools, ask_call, openai_tools

CASES: list = []
SCRIPTS: dict = {}
PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
WRITE, TODO_ARGS = {"file_path": FILE, "content": CODE}, {"todos": TODOS}


def case(name: str, live: bool = True, **scripts):
    def add(run):
        SCRIPTS.update(scripts)
        CASES.append((name, live, run))
        return run
    return add


def says(think: str = "", text: str = "", calls: list | None = None) -> dict:
    return {"think": think, "text": text, "calls": calls or []}


def user(text) -> dict:
    return {"role": "user", "content": text}


def called(r, *want) -> list:
    """Faults of a reply that must hold exactly these calls."""
    want = [list(w) for w in want]
    faults = list(r.faults) + ([] if r.code == 200 else [r.short()])
    if r.calls != want:
        faults.append(f"calls {json.dumps(r.calls, ensure_ascii=False)[:400]} are not {json.dumps(want, ensure_ascii=False)[:400]}")
    if r.stop not in ("tool_calls", "tool_use"):
        faults.append(f"stop is {r.stop!r}")
    if len(set(r.ids)) != len(want) or not all(r.ids):
        faults.append(f"ids {r.ids}")
    return faults


def refused(r, code: int, kind: str, *words) -> list:
    faults = [] if r.code == code else [f"status {r.code}, not {code}: {r.raw[:200]}"]
    if not r.error.get("message") or r.error.get("type") != kind:
        faults.append(f"error is {r.raw[:200]!r}, its type should be {kind}")
    return faults + [f"{w!r} is not in {r.raw[:200]!r}" for w in words if w not in r.raw]


def oa(mark_text, **more) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM}, user(mark_text)], "tools": openai_tools(), "temperature": 0, "max_tokens": 3000, **more}


def an(mark_text, **more) -> dict:
    return {"system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}], "messages": [user([{"type": "text", "text": mark_text, "cache_control": {"type": "ephemeral"}}])],
            "tools": anthropic_tools(), "temperature": 0, "max_tokens": 3000, **more}


@case("write_code", w1=says("I write the file.", "", [["Write", WRITE]]))
def write_code(s):
    """Windows path, quotes, newlines and code as arguments, both protocols, streamed and not."""
    text = ask_call("w1", "Write", WRITE)
    plain, streamed = s.chat(oa(text)), s.chat(oa(text, stream=True, stream_options={"include_usage": True}))
    message, events = s.messages(an(text)), s.messages(an(text, stream=True))
    out = [f"{n}: {f}" for n, r in [("chat", plain), ("chat stream", streamed), ("messages", message), ("messages stream", events)] for f in called(r, ["Write", WRITE])]
    out += [] if plain.same_as(streamed) else [f"chat stream differs: {streamed.short()} | {plain.short()}"]
    return out + ([] if message.same_as(events) else [f"messages stream differs: {events.short()} | {message.short()}"])


@case("many_tools", n1=says("The list.", "I note the steps.", [["TodoWrite", TODO_ARGS]]))
def many_tools(s):
    """60 tools, an array of objects as the argument."""
    return called(s.messages({**an(ask_call("n1", "TodoWrite", TODO_ARGS), stream=True), "tools": anthropic_tools(60)}), ["TodoWrite", TODO_ARGS])


@case("empty_arguments", e1=says("None needed.", "", [["ListMcpResources", {}]]))
def empty_arguments(s):
    text = ask_call("e1", "ListMcpResources", {})
    return called(s.chat(oa(text, stream=True)), ["ListMcpResources", {}]) + called(s.messages(an(text, stream=True)), ["ListMcpResources", {}])


TEXT_ARGS = {"key": "123", "value": "42", "level": "1"}


@case("text_that_looks_like_numbers", v1=says("", "", [["SetValue", TEXT_ARGS]]))
def text_numbers(s):
    """"42" stays text where the schema allows text: by anyOf and by an enum without a type."""
    return called(s.chat(oa(ask_call("v1", "SetValue", TEXT_ARGS))), ["SetValue", TEXT_ARGS])


TAGGED = {"file_path": FILE, "content": "a </parameter> b\n<parameter=x>\n</atem:parameter> c\n</tool_call> </invoke> d"}


@case("tags_in_arguments", live=False, x1=says("", "", [["Write", TAGGED]]))
def tags_in_arguments(s):
    """A file that holds the model's own call marks, as when an agent edits this server."""
    return called(s.chat(oa(ask_call("x1", "Write", TAGGED))), ["Write", TAGGED])


TWO = [["Read", {"file_path": "/a b/1.txt"}], ["Read", {"file_path": "/a b/2.txt", "limit": 20}]]


@case("two_calls", p1=says("Both.", "I read both.", TWO))
def two_calls(s):
    text = "[[p1]] Say 'I read both.' and call Read twice in this one reply: file_path \"/a b/1.txt\", and file_path \"/a b/2.txt\" with limit 20."
    return called(s.messages(an(text, stream=True)), *TWO)


@case("tool_choice", c1=says("", "", [["Read", {"file_path": "/x"}]]), c2=says("No tools.", "Hello."))
def tool_choice(s):
    """none, any, named: accepted in every spelling; none gives no call, the others do."""
    read, out = "[[c1]] Read the file /x now.", []
    for body in (oa(read, tool_choice="required"), oa(read, tool_choice={"type": "function", "function": {"name": "Read"}}), oa(read, tool_choice="auto", parallel_tool_calls=True)):
        r = s.chat(body)
        out += [] if r.code == 200 and r.calls and not r.faults else [f"{body['tool_choice']}: {r.short()}"]
    for choice in ({"type": "any"}, {"type": "tool", "name": "Read"}, {"type": "auto", "disable_parallel_tool_use": True}):
        r = s.messages(an(read, tool_choice=choice))
        out += [] if r.code == 200 and r.calls and not r.faults else [f"{choice}: {r.short()}"]
    for r in (s.chat(oa("[[c2]] Say Hello.", tool_choice="none")), s.messages(an("[[c2]] Say Hello.", tool_choice={"type": "none"}))):
        out += [] if r.code == 200 and not r.calls and r.text else [f"none: {r.short()}"]
    return out


@case("strict_tools", s1=says("", "", [["Read", {"file_path": "/x"}]]))
def strict_tools(s):
    """Clients mark tools strict; a server that cannot bind them must still serve the turn."""
    body, a_body = oa("[[s1]] Read the file /x now."), an("[[s1]] Read the file /x now.")
    for t in body["tools"]:
        t["function"]["strict"] = True
    for t in a_body["tools"]:
        t["strict"] = True
    return called(s.chat(body), ["Read", {"file_path": "/x"}]) + called(s.messages(a_body), ["Read", {"file_path": "/x"}])


def history(rounds: int, mark: str) -> tuple:
    """The same session in both protocols: `rounds` calls, one of them failed, and the next question."""
    chat, messages = [user("Look through the files.")], [user("Look through the files.")]
    for i in range(rounds):
        name, args, failed = "Read", {"file_path": f"/src/{i}.ts"}, i == 3
        result = "File does not exist." if failed else f"line {i}: \"ok\" <b>"
        chat += [{"role": "assistant", "content": None, "reasoning_content": f"Next is {i}.", "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                 {"role": "tool", "tool_call_id": f"call_{i}", "content": result}]
        messages += [{"role": "assistant", "content": [{"type": "thinking", "thinking": f"Next is {i}.", "signature": "x"}, {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}]},
                     user([{"type": "tool_result", "tool_use_id": f"toolu_{i}", "is_error": failed, "content": [{"type": "text", "text": result}]}])]
    ask = f"[[{mark}]] <system-reminder>Be brief.</system-reminder> Which file was missing? Answer with its path only."
    messages[-1]["content"].append({"type": "text", "text": ask})
    return [{"role": "system", "content": SYSTEM}, *chat, user(ask)], messages


@case("ten_rounds", h1=says("The fourth.", "/src/3.ts"))
def ten_rounds(s):
    """A session of ten tool rounds with one failed call; count_tokens gives what the reply counts."""
    chat, messages = history(10, "h1")
    a, b = s.chat({**oa(""), "messages": chat}), s.messages({**an(""), "messages": messages, "stream": True})
    out = [f"{n}: {r.short()}" for n, r in (("chat", a), ("messages", b)) if r.code != 200 or "/src/3.ts" not in r.text or r.faults or r.calls]
    counted = s.post("/v1/messages/count_tokens", {**an(""), "messages": messages}).body.get("input_tokens")
    used = b.usage.get("input_tokens", 0) + b.usage.get("cache_read_input_tokens", 0) if b.code == 200 else None
    return out + ([] if counted == used else [f"count_tokens {counted}, the reply {used}"])


@case("usage", live=False, u1=says("Short.", "Four words in all."))
def usage(s):
    """Token counts add up, and the parts of a prompt sent as text or as blocks count the same."""
    r, t = s.chat(oa("[[u1]] hi")), s.chat(oa("[[u1]] hi", stream=True, stream_options={"include_usage": True}))
    u, a = r.usage, s.messages(an("[[u1]] hi")).usage
    out = [] if u and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] and u["completion_tokens"] > 4 else [f"usage {u}"]
    out += [] if t.usage == u else [f"the stream's usage {t.usage} is not {u}"]
    whole = a["input_tokens"] + a["cache_read_input_tokens"]
    return out + ([] if whole == u["prompt_tokens"] and a["output_tokens"] == u["completion_tokens"] else [f"messages {a}, chat {u}"])


@case("system_later", m1=says("", "Yes."))
def system_later(s):
    """A system message in the middle, and the developer role."""
    turns = [user("Hi."), {"role": "assistant", "content": "Hello."}, {"role": "system", "content": "The user opened a.py."}, user("[[m1]] Say Yes.")]
    a, b = s.chat({"messages": [{"role": "developer", "content": "Be brief."}, *turns], "max_tokens": 1500}), s.messages({"messages": turns, "max_tokens": 1500})
    return [f"{n}: {r.short()}" for n, r in (("chat", a), ("messages", b)) if r.code != 200 or not r.text]


EXTRA_CHAT = {"store": False, "metadata": {"a": "b"}, "service_tier": "auto", "user": "u", "prompt_cache_key": "k", "verbosity": "low", "stream_options": None, "tools": None,
              "temperature": None, "top_p": None, "stop": None, "tool_choice": None, "response_format": None, "stream": False, "reasoning_effort": "medium"}
EXTRA_MESSAGES = {"metadata": {"user_id": "{\"device\":\"x\"}"}, "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}, "service_tier": "auto",
                  "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}, "stop_sequences": None, "tools": [], "diagnostics": None, "speed": "fast"}


@case("unknown_fields", f1=says("", "Fine."))
def unknown_fields(s):
    """Fields this server does not know, and known ones sent as null."""
    a, b = s.chat({"messages": [user("[[f1]] Say Fine.")], "max_completion_tokens": 1500, **EXTRA_CHAT}), s.messages({"messages": [user("[[f1]] Say Fine.")], "max_tokens": 1500, **EXTRA_MESSAGES})
    return [f"{n}: {r.short()}" for n, r in (("chat", a), ("messages", b)) if r.code != 200 or not r.text]


@case("efforts", live=False, g1=says("", "Fine."))
def efforts(s):
    """Every effort name the clients offer is taken, in the field each of them uses."""
    out = []
    for name in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        for r in (s.chat({"messages": [user("[[g1]] x")], "reasoning_effort": name}), s.messages({"messages": [user("[[g1]] x")], "max_tokens": 99, "output_config": {"effort": name}})):
            out += [] if r.code == 200 and r.text.strip() == "Fine." else [f"{name}: {r.short()}"]
    return out


@case("stop_sequences", q1=says("Count.", "one two three four five"))
def stop_sequences(s):
    text = "[[q1]] Write exactly: one two three four five"
    a = s.chat({"messages": [user(text)], "stop": ["three"], "max_tokens": 1500, "temperature": 0})
    b = s.messages({"messages": [user(text)], "stop_sequences": ["three"], "max_tokens": 1500, "temperature": 0})
    out = [] if a.text.strip() == "one two" and a.stop == "stop" else [f"chat: {a.short()}"]
    return out + ([] if b.text.strip() == "one two" and b.stop == "stop_sequence" and b.body.get("stop_sequence") == "three" else [f"messages: {b.short()}"])


@case("cut_in_a_call", live=False, k1=says("", "I write it.", [["Write", {"file_path": FILE, "content": CODE * 9}]]))
def cut_in_a_call(s):
    """The limit falls inside a call: no half call, no call marks as text, and the reason is the limit."""
    out = []
    for r in (s.chat(oa("[[k1]] x", max_tokens=60)), s.chat(oa("[[k1]] x", max_tokens=60, stream=True)), s.messages(an("[[k1]] x", max_tokens=60)), s.messages(an("[[k1]] x", max_tokens=60, stream=True))):
        half = r.calls and "data: " not in r.raw  # a stream may have begun the call, as Anthropic's own does
        out += [] if r.stop in ("length", "max_tokens") and not half and r.text.strip() == "I write it." else [r.short()]
    return out


@case("two_texts", live=False, y1=says("Look.", "I look first.", [["Read", {"file_path": "/x"}]]))
def two_texts(s):
    r = s.messages(an("[[y1]] x"))
    return called(r, ["Read", {"file_path": "/x"}]) + ([] if r.text.strip() == "I look first." else [r.short()])


@case("responses_loop", r1=says("Read it.", "", [["Read", {"file_path": "/x"}]]), r2=says("Done.", "It says 7."))
def responses_loop(s):
    """/v1/responses with its own output as the next input: reasoning, the call, the result."""
    tools = [{"type": "function", "name": n, "description": d, "parameters": p, "strict": False} for n, d, p in sent.tools(5)]
    ask = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "[[r1]] Read the file /x now."}]}]
    first = s.post("/v1/responses", {"input": ask, "instructions": "Be brief.", "tools": tools, "max_output_tokens": 1500, "store": False, "reasoning": {"effort": "medium"}})
    calls = [i for i in first.body.get("output", []) if i["type"] == "function_call"]
    if not calls:
        return [f"no call: {first.code} {first.raw[:300]}"]
    result = {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": "7 [[r2]]"}
    second = s.post("/v1/responses", {"input": [*ask, *first.body["output"], result], "tools": tools, "max_output_tokens": 1500, "store": False})
    text = "".join(c.get("text", "") for i in second.body.get("output", []) if i["type"] == "message" for c in i["content"])
    return [] if second.code == 200 and "7" in text else [f"second turn: {second.code} {second.raw[:300]}"]


def picture_part(data: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


@case("pictures", i1=says("", "I see."))
def pictures(s):
    """A server with sight takes them, also inside a tool's result; one without says so with a 400, or in words the model reads."""
    sight = "image" in s.get("/v1/models").body["data"][0].get("architecture", {}).get("input_modalities", [])
    bad = s.messages({"messages": [user([picture_part("AAAA"), {"type": "text", "text": "[[i1]] What is it?"}])], "max_tokens": 1500})
    out = [] if (bad.code == 400) == sight or bad.code == 400 else [f"a broken picture: {bad.short()}"]
    url = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}}
    a = s.chat({"messages": [user([url, {"type": "text", "text": "[[i1]] Say: I see."}])], "max_tokens": 1500})
    out += [] if a.code == 200 and a.text or (not sight and a.code == 400 and "image" in a.raw) else [f"chat: {a.short()}"]
    turns = [user("Read a.png"), {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.png"}}]}]
    with_picture = [*turns, user([{"type": "tool_result", "tool_use_id": "t1", "content": [picture_part(PIXEL)]}, {"type": "text", "text": "[[i1]] Say: I see."}])]
    counts = [s.post("/v1/messages/count_tokens", {"messages": [*turns, user([{"type": "tool_result", "tool_use_id": "t1", "content": c}, {"type": "text", "text": "[[i1]] Say: I see."}])],
                                                   "tools": anthropic_tools(3)}).body.get("input_tokens") for c in ("", [picture_part(PIXEL)])]
    r = s.messages({"messages": with_picture, "tools": anthropic_tools(3), "max_tokens": 1500})
    out += [] if r.code == 200 and r.text else [f"tool result: {r.short()}"]
    if sight and "text-only" in json.dumps(s.last_prompt() or ""):
        out.append(f"the picture in a tool's result became a note that the server cannot see (count {counts})")
    return out


@case("errors", z1=says("", "x"))
def errors(s):
    """Each wrong request gets its own protocol's error, with a status a client does not retry."""
    bad, hi = "invalid_request_error", [user("[[z1]] hi")]
    out = refused(s.raw("/v1/messages", b"{not json"), 400, bad) + refused(s.raw("/v1/chat/completions", b"{not json"), 400, bad)
    out += refused(s.messages({"messages": [], "max_tokens": 9}), 400, bad) + refused(s.chat({"messages": []}), 400, bad)
    out += refused(s.messages({"messages": hi}), 400, bad, "max_tokens") + refused(s.messages({"messages": "hi", "max_tokens": 9}), 400, bad)
    out += refused(s.chat({"messages": hi, "temperature": "hot"}), 400, bad)
    out += refused(s.chat({"messages": [{"role": "alien", "content": "x"}, *hi]}), 400, bad)
    out += refused(s.chat({"messages": hi, "tools": openai_tools(2), "tool_choice": {"type": "function", "function": {"name": "Nope"}}}), 400, bad, "Nope")
    for r in (s.raw("/v1/messages", json.dumps({"model": "m-x", "messages": hi, "max_tokens": 9}).encode()),):
        out += refused(r, 404, "not_found_error", "m-x")
    out += refused(s.raw("/v1/chat/completions", json.dumps({"model": "m-x", "messages": hi}).encode()), 404, bad, "m-x")
    typed = s.messages({"messages": [], "max_tokens": 9}).body.get("type")
    return out + ([] if typed == "error" else [f"the Anthropic error has type {typed!r} at its top"])


@case("models", live=True)
def models(s):
    """The list and a single entry, in the words both clients' model pickers read."""
    entry = s.get("/v1/models").body["data"][0]
    missing = [k for k in ("id", "object", "created", "owned_by", "context_length", "type", "display_name", "created_at") if k not in entry]
    one = s.get(f"/v1/models/{s.model}")
    return ([f"/v1/models has no {missing}"] if missing else []) + ([] if one.body.get("id") == s.model else [f"/v1/models/<id>: {one.code}"])


@case("too_long", l1=says("", "x"))
def too_long(s):
    """Past the context: a 400 in the words that make each client compact its session."""
    limit = s.get("/v1/models").body["data"][0]["context_length"]
    turns = [user("[[l1]] " + "word " * (limit + 2000))]
    a, b = s.messages({"messages": turns, "max_tokens": 9}), s.chat({"messages": turns, "max_tokens": 9})
    out = refused(a, 400, "invalid_request_error", "prompt is too long: ")
    # The answer needs one position, so the longest prompt may be one below the context.
    said = re.search(r"prompt is too long: (\d+) tokens > (\d+) maximum", a.raw)
    if not said or int(said[2]) not in (limit - 1, limit) or int(said[1]) <= int(said[2]):
        out.append(f"the context is {limit}, the refusal says {said and said[0]!r}")
    return out + refused(b, 400, "invalid_request_error", "maximum context length is", "context_length_exceeded")


@case("hang_up", b1=says("Long. " * 40, "word " * 600))
def hang_up(s):
    """A client that goes away in the middle of a stream frees its chat within five seconds."""
    for path, after in (("/v1/messages", b"_delta"), ("/v1/chat/completions", b"reasoning_content")):
        seen = s.hang_up(path, {"messages": [user("[[b1]] Count from 1 to 400 in words.")], "max_tokens": 3000, "stream": True}, after)
        if after not in seen:
            return [f"{path}: the stream gave {seen[-200:]!r}"]
    until = time.time() + 5
    while time.time() < until:
        busy = s.busy()
        if busy == 0:
            return []
        time.sleep(0.2)
    return [f"{busy} chats still run"]
