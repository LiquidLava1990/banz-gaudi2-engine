"""One address for several models: the rules of banz_router_models and of the router that uses it, against small copies
on free local ports. No card, no live port.

Run: python -B -m pytest tools/test_router_models.py -p no:cacheprovider
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banz_dp4_router as dp4  # noqa: E402
import banz_router_models as models  # noqa: E402
import banz_router_v110 as v110  # noqa: E402

CHAT, MESSAGES, COUNT = "/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"
RESPONSES, RESPONSES_COUNT = "/v1/responses", "/v1/responses/input_tokens"
PIECES = 20


class Copy:
    """A server of one model as ours is: it lists its model, tells its status, and answers another name with 404."""

    def __init__(self, model: str, entry: dict | None = None, status: dict | None = None, step_s: float = 0.0) -> None:
        self.model, self.step_s = model, step_s
        self.entry = {"id": model, "object": "model", "context_length": 1000, **(entry or {})}
        self.status = status or {}
        self.asked: list[tuple[str, bytes]] = []
        self.raw: list[bytes] = []
        self.port = 0
        self._server: asyncio.AbstractServer | None = None
        self._open: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def up(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    def die(self) -> None:
        """As a killed process: the port closes and every open answer is cut."""
        if self._server is not None:
            self._server.close()
        for writer in list(self._open):
            writer.transport.abort()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._open.add(writer)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            path = head.split(b" ", 2)[1].decode()
            length = next((int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length:")), 0)
            await self._answer(path, head, await reader.readexactly(length), writer)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self._open.discard(writer)
            writer.close()

    async def _answer(self, path: str, head: bytes, body: bytes, writer: asyncio.StreamWriter) -> None:
        if path == "/ready":
            return self._give(writer, 200, {})
        if path == "/v1/models":
            return self._give(writer, 200, {"object": "list", "data": [self.entry]})
        if path == "/v1/engine/status":
            return self._give(writer, 200, self.status)
        self.asked.append((path, body))
        self.raw.append(head + body)
        doc = json.loads(body)
        if doc.get("model") != self.model:
            return self._give(writer, 404, {"wrong": self.model})
        if doc.get("stream"):
            return await self._stream(writer)
        return self._give(writer, 200, {"served_by": self.model, "port": self.port})

    @staticmethod
    def _give(writer: asyncio.StreamWriter, code: int, doc: dict) -> None:
        data = json.dumps(doc).encode()
        writer.write(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (code, len(data)) + data)

    async def _stream(self, writer: asyncio.StreamWriter) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        for i in range(PIECES):
            piece = f"data: {self.model} {i}\n\n".encode()
            writer.write(b"%x\r\n" % len(piece) + piece + b"\r\n")
            await writer.drain()
            await asyncio.sleep(self.step_s)
        writer.write(b"0\r\n\r\n")


async def call(port: int, path: str, doc: Any = None, headers: str = "", method: str = "") -> tuple[int, dict[str, str], bytes]:
    body = b"" if doc is None else doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"{method or ('POST' if body else 'GET')} {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {len(body)}\r\n\r\n".encode() + body)
    raw = await asyncio.wait_for(reader.read(), 20)
    writer.close()
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    return int(lines[0].split(" ")[1]), {k.lower(): v for k, _, v in (h.partition(": ") for h in lines[1:])}, rest


def chat(model: str | None, text: str = "hi", **more: Any) -> dict:
    return {**({} if model is None else {"model": model}), "max_tokens": 1, "messages": [{"role": "user", "content": text}], **more}


Body = Callable[[dp4.BanzDp4Router], Awaitable[None]]


def with_router(copies: list[Copy], body: Body, down: tuple[int, ...] = (), **settings: Any) -> None:
    """Runs `body` against a router before `copies`; those in `down` have a port and are not running."""
    async def run() -> None:
        for copy in copies:
            await copy.up()
        for i in down:
            copies[i].die()
        router = dp4.BanzDp4Router(dp4.RouterConfig(**{
            "port": 0, "backends": tuple(c.url for c in copies), "health_interval_s": 0.1, "health_timeout_s": 1.0,
            "answer_check_interval_s": 0.0, "kv_poll_interval_s": 0.0, "stranded_grace_s": 0.3, **settings}))
        await router.start()
        try:
            await body(router)
        finally:
            await router.stop()
            for copy in copies:
                copy.die()
    asyncio.run(run())


async def until(true: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not true():
            await asyncio.sleep(0.02)


def a_b_b() -> list[Copy]:
    return [Copy("model-a"), Copy("model-b"), Copy("model-b")]


# one model: as today


def test_one_copy_gets_the_same_bytes_as_before_and_is_never_asked_for_its_models() -> None:
    only = Copy("m")
    sent = b'{ "messages" : [{"role":"user","content":"\\u00e9 hi"}],  "model":"m", "x": 1.0 }'

    async def body(router: dp4.BanzDp4Router) -> None:
        code, headers, _ = await call(router.bound_port, CHAT, sent, "X-Mine: 1\r\n")
        assert code == 200
        assert only.raw == [(f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{only.port}\r\nConnection: close\r\nContent-Length: {len(sent)}\r\n"
                             "X-Mine: 1\r\nX-Forwarded-For: 127.0.0.1\r\n\r\n").encode() + sent]
        assert [k for k in headers if k.startswith("x-banz")] == ["x-banz-backend", "x-banz-prefix-hit", "x-banz-prefix-hit-kind"]
        assert (await call(router.bound_port, CHAT, chat("other")))[2] == b'{"wrong": "m"}'
        assert router.state.backends[0].model_entries == {}
    with_router([only], body)


def test_copies_of_one_model_leave_names_and_choice_as_before() -> None:
    copies = [Copy("m"), Copy("m"), Copy("m")]

    async def body(router: dp4.BanzDp4Router) -> None:
        assert not router.models.several()
        ports = [json.loads((await call(router.bound_port, CHAT, chat("m", f"chat {i}")))[2])["port"] for i in range(6)]
        assert ports == [c.port for c in copies] * 2
        assert (await call(router.bound_port, CHAT, chat("other")))[2] == b'{"wrong": "m"}'
        plain = dp4.extract_all_prefix_hashes(json.dumps(chat("m", "chat 0")).encode())[0]
        assert plain in router.state.prefix_lru
    with_router(copies, body)


# several models: the choice


@pytest.mark.parametrize("path", [CHAT, MESSAGES, COUNT, RESPONSES, RESPONSES_COUNT, "/v1/completions"])
def test_every_request_reaches_a_copy_of_the_model_it_names(path: str) -> None:
    async def body(router: dp4.BanzDp4Router) -> None:
        for i, name in enumerate(random.Random(7).choices(["model-a", "model-b"], k=30)):
            code, _, raw = await call(router.bound_port, path, chat(name, f"chat {i}"))
            assert (code, json.loads(raw).get("served_by")) == (200, name)
    with_router(a_b_b(), body)


def test_the_same_chat_with_two_models_keeps_a_home_with_each() -> None:
    copies = [Copy("model-a"), Copy("model-a"), Copy("model-b"), Copy("model-b")]

    async def body(router: dp4.BanzDp4Router) -> None:
        homes: dict[str, set[int]] = {"model-a": set(), "model-b": set()}
        for turn in range(4):
            for name in homes:
                _, headers, raw = await call(router.bound_port, CHAT, chat(name, "one text", user=str(turn)))
                homes[name].add(json.loads(raw)["port"])
                assert headers["x-banz-prefix-hit-kind"] == ("full" if turn else "miss")
        assert [len(ports) for ports in homes.values()] == [1, 1]
    with_router(copies, body)


def test_an_unknown_model_is_a_404_in_the_form_of_each_protocol() -> None:
    copies = a_b_b()

    async def body(router: dp4.BanzDp4Router) -> None:
        code, _, raw = await call(router.bound_port, MESSAGES, chat("model-c"))
        doc = json.loads(raw)
        assert (code, doc["type"], doc["error"]["type"]) == (404, "error", "not_found_error")
        assert all(name in doc["error"]["message"] for name in ("model-c", "model-a", "model-b"))
        for header in ("", "anthropic-version: 2023-06-01\r\n"):  # the path says which protocol it is
            code, _, raw = await call(router.bound_port, CHAT, chat("model-c"), header)
            assert (code, json.loads(raw)["error"].get("code")) == (404, "model_not_found")
        assert not any(c.asked for c in copies)
    with_router(copies, body)


@pytest.mark.parametrize("sent", [chat(None), chat(5), b"[1]", b"not json", b"\xff\xfe"])  # type: ignore[arg-type]
def test_a_body_that_names_no_model_is_a_400(sent: Any) -> None:
    async def body(router: dp4.BanzDp4Router) -> None:
        code, _, raw = await call(router.bound_port, MESSAGES, sent)
        assert (code, json.loads(raw)["error"]["type"]) == (400, "invalid_request_error")
    with_router(a_b_b(), body)


# several models: copies that are down


def test_a_model_whose_copies_are_down_is_a_503_and_comes_back() -> None:
    copies = a_b_b()

    async def body(router: dp4.BanzDp4Router) -> None:
        port = router.bound_port
        copies[0].die()
        code, headers, raw = await call(port, MESSAGES, chat("model-a"))  # before the health check has seen it
        assert (code, json.loads(raw)["error"]["type"]) == (503, "overloaded_error") and int(headers["retry-after"]) > 0
        await until(lambda: not router.state.backends[0].healthy)
        code, headers, _ = await call(port, CHAT, chat("model-a"))
        assert code == 503 and int(headers["retry-after"]) > 0
        assert not copies[1].asked and not copies[2].asked
        assert (await call(port, CHAT, chat("model-b")))[0] == 200
        await copies[0].up()
        await until(lambda: router.state.backends[0].healthy)
        assert (await call(port, CHAT, chat("model-a")))[0] == 200
    with_router(copies, body)


def test_a_copy_that_never_came_up_makes_an_unknown_name_a_503_not_a_404() -> None:
    copies = [Copy("model-a"), Copy("model-b")]

    async def body(router: dp4.BanzDp4Router) -> None:
        code, headers, _ = await call(router.bound_port, CHAT, chat("model-b"))
        assert code == 503 and "retry-after" in headers and not copies[0].asked
        assert (await call(router.bound_port, CHAT, chat("model-a")))[0] == 200
        await copies[1].up()
        await until(lambda: bool(router.state.backends[1].model_entries) and router.state.backends[1].healthy)
        assert (await call(router.bound_port, CHAT, chat("model-b")))[0] == 200
        assert (await call(router.bound_port, CHAT, chat("model-c")))[0] == 404
    with_router(copies, body, down=(1,))


def test_a_copy_that_comes_back_with_another_model_is_asked_again() -> None:
    copies = a_b_b()

    async def body(router: dp4.BanzDp4Router) -> None:
        copies[2].die()
        await until(lambda: not router.state.backends[2].healthy)
        copies[2].model = "model-c"
        copies[2].entry["id"] = "model-c"
        await copies[2].up()
        await until(lambda: "model-c" in router.state.backends[2].model_entries and router.state.backends[2].healthy)
        assert json.loads((await call(router.bound_port, CHAT, chat("model-c")))[2])["port"] == copies[2].port
    with_router(copies, body)


def test_24_chats_on_three_copies_while_one_dies_in_its_streams() -> None:
    copies = [Copy("model-a", step_s=0.02), Copy("model-b", step_s=0.02), Copy("model-b", step_s=0.02)]

    async def one(port: int, i: int) -> tuple[str, int, bytes]:
        name = "model-a" if i % 3 == 0 else "model-b"
        code, _, raw = await call(port, CHAT, chat(name, f"chat {i}", stream=True))
        return name, code, raw

    async def body(router: dp4.BanzDp4Router) -> None:
        chats = [asyncio.create_task(one(router.bound_port, i)) for i in range(24)]
        await until(lambda: sum(len(c.asked) for c in copies) == 24)
        await asyncio.sleep(0.1)
        assert [len(c.asked) for c in copies] == [8, 8, 8]
        copies[2].die()
        done = await asyncio.gather(*chats)
        whole = [raw.endswith(b"0\r\n\r\n") and raw.count(b"data: ") == PIECES for _, _, raw in done]
        assert sum(whole) == 16 and all(ok for ok, (name, _, _) in zip(whole, done) if name == "model-a")
        for name, code, raw in done:
            assert code == 200 and (b"model-b" if name == "model-a" else b"model-a") not in raw
        assert [b.inflight for b in router.state.backends] == [0, 0, 0]
        again = await asyncio.gather(*(one(router.bound_port, i) for i in range(24)))
        assert all(code == 200 and raw.count(b"data: ") == PIECES for _, code, raw in again)
        assert len(copies[2].asked) == 8 and len(copies[0].asked) == 16
    with_router(copies, body)


# several models: each has its own limits


def test_a_full_model_does_not_hold_back_the_other() -> None:
    async def body(router: dp4.BanzDp4Router) -> None:
        router.state.backends[1].inflight = router.state.backends[2].inflight = 4
        code, headers, _ = await call(router.bound_port, CHAT, chat("model-b"))
        assert code == 503 and "retry-after" in headers
        assert (await call(router.bound_port, CHAT, chat("model-a")))[0] == 200
    with_router(a_b_b(), body, max_connections=16)


def test_answers_are_compared_between_copies_of_one_model_only() -> None:
    cards = [dp4.parse_backend_url("http://127.0.0.1:1", i, initial_healthy=True) for i in range(4)]
    for card, name in zip(cards, ["model-a", "model-b", "model-b", "model-b"]):
        card.model_entries = {name: {"id": name}}
    for _ in range(3):
        v110.apply_answer_results(cards, {0: "Ready.", 1: "ready", 2: "ready", 3: "!!"}, 3)
    assert [c.healthy for c in cards] == [True, True, True, False]


def test_the_last_copy_of_a_model_is_not_drained() -> None:
    copies = a_b_b()

    async def body(router: dp4.BanzDp4Router) -> None:
        codes = [(await call(router.bound_port, f"{dp4.DRAIN_PATH}?port={c.port}&secs=60", method="POST"))[0] for c in copies]
        assert codes == [409, 200, 409]
    with_router(copies, body)


# the alias table


def test_an_alias_reaches_its_model_and_only_the_name_changes_in_the_body() -> None:
    copies = a_b_b()
    sent = b'{"x": 1.50, "messages":[{"role":"user","content":"\\u00e9 \xc3\xa9 model"}], "meta":{"model":"claude-x"}, "model" : "claude-x", "y":[1E5]}'

    async def body(router: dp4.BanzDp4Router) -> None:
        for path in (MESSAGES, COUNT):
            assert (await call(router.bound_port, path, sent))[0] == 200
        assert copies[0].asked == [(p, sent.replace(b'"model" : "claude-x"', b'"model" : "model-a"')) for p in (MESSAGES, COUNT)]
        assert (await call(router.bound_port, MESSAGES, chat("claude-y")))[0] == 404
    with_router(copies, body, model_aliases={"claude-x": "model-a", "model-b": "model-a"})


def test_a_served_name_wins_over_an_alias_and_one_copy_can_have_aliases() -> None:
    copies = [Copy("m", {"aliases": ["old-m"]})]

    async def body(router: dp4.BanzDp4Router) -> None:
        for name in ("m", "claude-x"):
            assert (await call(router.bound_port, CHAT, chat(name)))[0] == 200
        assert (await call(router.bound_port, CHAT, chat("old-m")))[2] == b'{"wrong": "m"}'  # sent on with its own name
        assert (await call(router.bound_port, CHAT, chat("other")))[0] == 404
    with_router(copies, body, model_aliases={"claude-x": "m", "m": "nothing"})


@pytest.mark.parametrize("text", ["[]", '{"aliases": []}', '{"aliases": {"a": 1}}', '{"aliases": {"": "m"}}', '{"alias": {}}', "{"])
def test_a_wrong_settings_file_stops_the_start(text: str, tmp_path: Path) -> None:
    file = tmp_path / "router.json"
    file.write_text(text)
    assert dp4.main(["--settings", str(file)]) == 2


def test_the_settings_file_gives_the_alias_table(tmp_path: Path) -> None:
    file = tmp_path / "router.json"
    file.write_text('{"aliases": {"claude-haiku-4-5": "m"}}')
    assert models.read_settings(str(file)) == {"claude-haiku-4-5": "m"}
    assert models.read_settings("") == {}


# what clients read


def test_the_list_tells_what_each_model_is_and_no_controls() -> None:
    told = {"family": "fam-a", "thinking_efforts": ["low", "high"], "default_thinking_effort": "high", "cards": 4, "secret_lever": 1}
    status = {"family": "fam-b", "world_size": 1, "reasoning_policy": {"default_effort": "high", "force_thinking": False}, "runner_bridge": {"runner_bin": "/x"}}
    copies = [Copy("model-a", told), Copy("model-b", {"context_length": 900}, status), Copy("model-b", None, status)]

    async def body(router: dp4.BanzDp4Router) -> None:
        code, _, raw = await call(router.bound_port, "/v1/models")
        doc = json.loads(raw)
        assert code == 200 and (doc["object"], doc["first_id"], doc["last_id"], doc["has_more"]) == ("list", "model-a", "model-b", False)
        a, b = doc["data"]
        assert {k: v for k, v in told.items() if k != "secret_lever"}.items() <= a.items() and a["copies"] == 1 and a["ready"] is True
        assert (b["family"], b["cards"], b["copies"], b["context_length"], b["default_thinking_effort"]) == ("fam-b", 2, 2, 900, "high")
        assert not {"secret_lever", "runner_bridge", "reasoning_policy", "status"} & (a.keys() | b.keys())
        assert a["aliases"] == ["claude-x"]
        assert json.loads((await call(router.bound_port, "/v1/models/claude-x"))[2])["id"] == "model-a"
        assert (await call(router.bound_port, "/v1/models/none"))[0] == 404
        assert json.loads((await call(router.bound_port, "/v1/models/none", headers="anthropic-version: 2023-06-01\r\n"))[2])["type"] == "error"
        assert (await call(router.bound_port, "/v1/engine/status"))[0] == 403
        copies[0].die()
        await until(lambda: not router.state.backends[0].healthy)
        assert [m["ready"] for m in json.loads((await call(router.bound_port, "/v1/models"))[2])["data"]] == [False, True]
    with_router(copies, body, model_aliases={"claude-x": "model-a"})


@pytest.mark.parametrize("layout", [[("glimmer", 1)] * 4 + [("deep", 4)], [("glimmer", 4), ("deep", 4)]])
def test_four_single_card_copies_or_one_of_four_cards_beside_another_model(layout: list[tuple[str, int]]) -> None:
    copies = [Copy(name, {"cards": cards}) for name, cards in layout]

    async def body(router: dp4.BanzDp4Router) -> None:
        listed = {m["id"]: m["cards"] for m in json.loads((await call(router.bound_port, "/v1/models"))[2])["data"]}
        assert listed == {"glimmer": 4, "deep": 4}
        for i in range(8):
            for name in listed:
                assert (await call(router.bound_port, CHAT, chat(name, f"chat {i}")))[0] == 200
        assert {len(c.asked) for c in copies[:-1]} == {8 // (len(copies) - 1)} and len(copies[-1].asked) == 8
    with_router(copies, body)


@pytest.mark.parametrize("text,name", [
    ('{"model":"m"}', "m"), (' { "a" : [1, {"model":"no"}] , "model" : "\\u006d" } ', "m"), ('{"a":"model","model":"m"}', "m"),
    ('{"a":1}', None), ("{}", None), ('{"a":1,}', None), ('{"model":null}', None), ("", None), ("[" * 5000, None)])
def test_the_name_is_found_at_the_top_of_the_body_only(text: str, name: str | None) -> None:
    found = models.find_model(text.encode())
    assert (found.name if found else None) == name


def test_large_bodies_pass_as_far_as_the_server_takes_them() -> None:
    assert dp4.DEFAULT_MAX_BODY_BYTES == 32 * 1024 * 1024


def test_no_model_names_in_the_model_module() -> None:
    text = Path(models.__file__).read_text(encoding="utf-8").lower()
    assert not [name for name in ("deepseek", "qwen", "muse", "glimmer", "glm") if name in text]
