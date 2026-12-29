#!/usr/bin/env python3
"""The prefix hash of the router: the same keys and the same copy as before, without holding the event loop.

router_hash_golden.json was written by the code before the cut (python3 -I test_router_hash.py write)."""
import asyncio
import json
import pathlib
import random
import sys
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "server/tests/client_protocol"))
import banz_dp4_router as router  # noqa: E402
import cases  # noqa: E402
import wire  # noqa: E402

GOLDEN = HERE / "router_hash_golden.json"
WORDS = ["the", "of", "and", "config.json", "x", "=", "(a)", "[b]", '"d"', "don't", "may", "March", "Mon,", "Sun", "sat", "at", "10", "2026",
         "5,", "12:30", "Z", "UTC", "é", "€", "ſun", "١٢٣٤", "\ud800", "_id", "+0200", "Sept.", "files:", "**x**", "a/b", "#"]
SPACES = [" ", " ", " ", " ", "\n", "  ", "\t", ", ", ".\n\n", "\u00a0", "\x1c", "-"]
DATES = ["2026-12-25", "2026-12-25T10:11:12.5Z", "2026-12-25 10:11 EST", "Friday, December 25, 2026", "Dec. 25 2026",
         "25 December 2026", "10:11:12 +01:00", "mon may 5, 2026", "Auguſt 1, 2026", "May\n\n5,\n2026"]
# Small limits reach the head, tail and cut paths with short texts.
LIMITS = [{}, {"max_prefix_bytes": 300, "max_system_bytes": 200, "max_leading_system_bytes": 90, "tail_bytes": 40, "min_system_bytes": 20},
          {"max_prefix_bytes": 50, "max_system_bytes": 50, "max_leading_system_bytes": 700, "tail_bytes": 4096, "min_system_bytes": 1}]


def text(rnd: random.Random, chars: int, words=WORDS, spaces=SPACES) -> str:
    out, size = [], 0
    while size < chars:
        word = rnd.choice(DATES) if rnd.random() < 0.02 else rnd.choice(words)
        out.append(word + rnd.choice(spaces))
        size += len(out[-1])
    return "".join(out)


def client_requests() -> list:
    """(path, body) of every request the client_protocol cases send; a made up reply answers them."""
    seen: list = []

    class Recorder(wire.Server):
        def raw(self, path, data, headers=None):
            if data is not None:
                seen.append((path, data))
            return wire.Reply(200, '{"data":[{"id":"m","context_length":32768}],"input_tokens":1,"output":[]}', "application/json")

        busy = last_prompt = lambda self: None

    for _, _, run in cases.CASES:
        if run.__name__ == "hang_up":  # opens its own socket
            continue
        try:
            run(Recorder("http://127.0.0.1:1", "m"))
        except Exception:  # the made up reply ends a case after its first request
            pass
    return seen


def long_requests() -> list:
    rnd, out = random.Random(7), []
    for size in (40, 700, 9_000, 30_000, 70_000, 200_000):
        system, user = text(rnd, size), text(rnd, size)
        reminder = f"a <System-Reminder>{text(rnd, 300)}</system-reminder> b <system-reminder>{text(rnd, 100)}"
        billing = "x-anthropic-billing-header: cch=1;\n" + system
        for body in ({"system": system, "messages": [{"role": "user", "content": user}]},
                     {"system": [{"type": "text", "text": billing}, {"type": "text", "text": reminder}, {"type": "text", "text": user}], "messages": []},
                     {"messages": [{"role": "system", "content": system + reminder}, {"role": "user", "content": [user, {"type": "image"}]}], "prompt_cache_key": " k "},
                     {"instructions": system, "input": [{"role": "developer", "content": user}, {"type": "message", "role": "user", "content": "go"}], "tools": cases.openai_tools(20)},
                     {"system": text(rnd, size, ["word", "other", "2026", "May", "5"], [" ", "\n", ", ", ". "]), "messages": []},
                     {"system": " " * size + system, "prompt": user},
                     {"system": "x" * 65530 + " tail " + system, "messages": []},
                     {"system": "\u2003\u00a0 X-Anthropic-Billing-Header: 1\n" + system, "messages": []},
                     {"system": "a <\u017fystem-reminder>kept</system-reminder> " + system, "messages": []}):
            out.append(("/v1/messages", json.dumps(body).encode()))
    return out


def keys_and_copies() -> list:
    """[full, system, leading, copy] of each request in turn, four copies, the chosen one kept busy for three requests."""
    state = router.Dp4RouterState(router.RouterConfig(backends=[f"http://127.0.0.1:{9100 + i}" for i in range(4)]), clock=lambda: 1.0)
    for backend in state.backends:
        backend.healthy = True
    rows, busy = [], []
    for limits in LIMITS:
        for _, body in client_requests() + long_requests():
            keys = router.extract_all_prefix_hashes(body, **limits)
            backend, *_ = state.acquire_backend(keys[0], system_key=keys[1], leading_system_key=keys[2], body_bytes=len(body))
            rows.append([*keys, backend.index])
            busy.append(backend)
            if len(busy) > 3:
                state.release_backend(busy.pop(0))
    return rows


def forget() -> None:
    """Drops what the router keeps of earlier turns (the old code keeps nothing)."""
    for name in ("_normalized", "_strip_dates"):
        getattr(getattr(router, name, None), "cache_clear", lambda: None)()


def best_ms(body: bytes, *, first_turn: bool, runs: int = 15) -> float:
    best = 1e9
    router.extract_all_prefix_hashes(body)
    for _ in range(runs):
        if first_turn:
            forget()
        start = time.thread_time()
        router.extract_all_prefix_hashes(body)
        best = min(best, time.thread_time() - start)
    return best * 1000


def chats() -> dict:
    """Three 60 KB shapes of prose with a date of every form here and there."""
    rnd = random.Random(3)
    plain = ["the", "of", "and", "in", "config.json", "path", "(see", "below)", "`x`", "value", "file:", "server", "request", "2026", "10", "may"]
    system, user = text(rnd, 30_000, plain), text(rnd, 30_000, plain)
    return {"system_and_user": {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            "one_long_user": {"messages": [{"role": "user", "content": system + user}]},
            "long_system": {"system": system + user, "messages": [{"role": "user", "content": "go"}]}}


async def burst(bodies: list) -> str:
    """Sends the bodies to a router at once; "h" for each hash and "t" for each millisecond the loop was free."""
    proxy = router.BanzDp4Router(router.RouterConfig(backends=["http://127.0.0.1:9"]))
    seen, plain = [], router.extract_all_prefix_hashes

    class Writer:
        get_extra_info = write = close = lambda self, *a: None
        is_closing = lambda self: False

        async def drain(self):
            pass

    def hashed(*a, **k):
        seen.append("h")
        return plain(*a, **k)

    async def tick():
        while True:
            seen.append("t")
            await asyncio.sleep(0.0005)

    ticker = asyncio.create_task(tick())
    router.extract_all_prefix_hashes = hashed
    try:
        await asyncio.sleep(0.01)
        await asyncio.gather(*[proxy._proxy_request(method="POST", target="/v1/messages", path_only="/v1/messages", req_headers=[],
                                                    connection_tokens=set(), body=body, client_reader=asyncio.StreamReader(),
                                                    client_writer=Writer()) for body in bodies])
    finally:
        router.extract_all_prefix_hashes = plain
        ticker.cancel()
    return "".join(seen).strip("t")


class RouterHashTest(unittest.TestCase):
    def test_the_loop_runs_between_two_hashes_of_a_burst(self):
        order = asyncio.run(burst([json.dumps(body).encode() for body in chats().values()] * 3))
        self.assertEqual(order.count("h"), 9)
        self.assertNotIn("hh", order)


    def test_same_keys_and_same_copy_as_before(self):
        want, got = json.loads(GOLDEN.read_text()), keys_and_copies()
        self.assertEqual(len(got), len(want))
        self.assertEqual([i for i, (a, b) in enumerate(zip(got, want)) if a != b], [])
        self.assertEqual(sorted({row[3] for row in got}), [0, 1, 2, 3])

    def test_many_tools_and_other_chats_do_not_push_a_chat_out(self):
        mine = chats()["long_system"]
        agent = {**mine, "tools": cases.openai_tools(60), "system": [{"type": "text", "text": mine["system"]},
                                                                     *[{"type": "text", "text": f"rule {i}"} for i in range(80)]]}
        body = json.dumps(agent).encode()
        others = [json.dumps({**agent, "messages": [{"role": "user", "content": text(random.Random(i), 3000)}]}).encode() for i in range(24)]
        def redone() -> int:
            return router._normalized.cache_info().misses + router._strip_dates.cache_info().misses

        forget()
        router.extract_all_prefix_hashes(body)
        for other in others:
            router.extract_all_prefix_hashes(other)
        before = redone()
        router.extract_all_prefix_hashes(body)
        self.assertEqual(redone() - before, 0)

    def test_60_kb_does_not_hold_the_loop(self):
        """The bar is 2 ms; 8 here leaves room for a busy test host (the old code takes 16 to 40)."""
        for name, body in chats().items():
            with self.subTest(name):
                self.assertLess(best_ms(json.dumps(body).encode(), first_turn=True), 8.0)

    def test_a_later_turn_reuses_the_earlier_one(self):
        for name, body in chats().items():
            later = {**body, "messages": [*body["messages"], {"role": "assistant", "content": "ok"}, {"role": "user", "content": "and now?"}]}
            with self.subTest(name):
                self.assertLess(best_ms(json.dumps(later).encode(), first_turn=False), 1.0)
                self.assertEqual(router.extract_all_prefix_hashes(json.dumps(later).encode()),
                                 router.extract_all_prefix_hashes(json.dumps(body).encode()))


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        GOLDEN.write_text("[\n" + ",\n".join(json.dumps(row) for row in keys_and_copies()) + "\n]\n")
    else:
        unittest.main()
