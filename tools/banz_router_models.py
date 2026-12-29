"""Which model each copy behind the router serves, and what clients are told about them.

A copy is asked for its /v1/models when it comes up and now and then after. While all copies serve one model and no
alias is set, the router does not look at the names in requests. With several models a request goes to the copies of
the model it names; an unknown name is a 404, a known model without a copy that is up is a 503, never another model.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, NamedTuple
from urllib.parse import unquote

import banz_router_v110 as v110

MODELS_PATH = "/v1/models"
READ_AGAIN_S = 30.0  # a copy that restarted with another model between two health checks is noticed by then
RETRY_AFTER_S = 10  # what a client is told to wait for a model that is down or full
# What a list entry may tell; levers, paths and counters of a copy stay behind the router.
TOLD = ("id", "object", "type", "display_name", "created", "created_at", "owned_by", "architecture", "context_length",
        "long_slot_max", "family", "thinking_efforts", "default_thinking_effort", "cards", "aliases")
_SPACE = re.compile(r"[ \t\n\r]*")
_DECODER = json.JSONDecoder()


class Found(NamedTuple):
    """The model a body names and where its value stands in the text."""

    name: str
    text: str
    start: int
    end: int

    def with_name(self, name: str) -> bytes:
        return (self.text[:self.start] + json.dumps(name) + self.text[self.end:]).encode("utf-8")


@dataclass(frozen=True)
class ModelRoute:
    """Where a request may go. `model` is "" while the router does not choose by model."""

    model: str = ""
    body: bytes = b""
    foreign: frozenset[int] = frozenset()  # copies that do not serve the model
    status: int = 0  # not 0: the request is refused with this status
    message: str = ""

    def key(self, prefix: str | None) -> str | None:
        """The same text is another prefix with another model."""
        return prefix if prefix is None or not self.model else f"{self.model}\0{prefix}"

    def headers(self) -> dict[str, str]:
        return retry_headers(self.status)

    def last_word(self, status: int) -> tuple[int, dict[str, str]]:
        """Status and headers when no copy answered: one that cannot be reached is a model that is down."""
        if not self.model:
            return status, {}
        status = 503 if status == 502 else status
        return status, retry_headers(status)


def retry_headers(status: int) -> dict[str, str]:
    return {"Retry-After": str(RETRY_AFTER_S)} if status == 503 else {}


def find_model(body: bytes) -> Found | None:
    """The text value of "model" at the top of a JSON object, read no further than needed."""
    try:
        text = body.decode("utf-8")
        pos = _SPACE.match(text).end()  # type: ignore[union-attr]
        mark = "{"
        while text[pos] == mark:
            key, pos = _DECODER.raw_decode(text, _SPACE.match(text, pos + 1).end())  # type: ignore[union-attr]
            pos = _SPACE.match(text, pos).end()  # type: ignore[union-attr]
            if not isinstance(key, str) or text[pos] != ":":
                return None
            start = _SPACE.match(text, pos + 1).end()  # type: ignore[union-attr]
            value, pos = _DECODER.raw_decode(text, start)
            if key == "model":
                return Found(value, text, start, pos) if isinstance(value, str) and value else None
            pos, mark = _SPACE.match(text, pos).end(), ","  # type: ignore[union-attr]
    except (ValueError, IndexError, RecursionError):
        pass
    return None


def read_settings(path: str) -> dict[str, str]:
    """The alias table of the settings file, {"aliases": {"asked name": "served model"}}; ValueError when it is wrong."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as file:
        doc = json.load(file)
    table = doc.get("aliases", {}) if isinstance(doc, dict) and doc.keys() <= {"aliases"} else None
    if not isinstance(table, dict) or not all(k and isinstance(v, str) and v for k, v in table.items()):
        raise ValueError(f'{path}: expected {{"aliases": {{"asked name": "served model"}}}}')
    return table


def served_id(card: Any, name: str) -> str | None:
    """The copy's own id for a name it answers to."""
    if name in card.model_entries:
        return name
    return next((i for i, entry in card.model_entries.items() if name in (entry.get("aliases") or ())), None)


def refusal(anthropic: bool, status: int, message: str) -> bytes:
    """A refusal about the model in the words of the caller's protocol."""
    if anthropic:
        kind = {400: "invalid_request_error", 404: "not_found_error"}.get(status, "overloaded_error")
        return json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()
    kind = "service_unavailable" if status == 503 else "invalid_request_error"
    code = "model_not_found" if status == 404 else status
    return json.dumps({"error": {"message": message, "type": kind, "param": "model", "code": code}}).encode()


class ModelCatalog:
    """The models of all copies, as last read from them."""

    def __init__(self, cards: list[Any], aliases: dict[str, str], max_connections: int) -> None:
        self.cards, self.aliases, self.max_connections = cards, aliases, max_connections

    def several(self) -> bool:
        """The router chooses by model: more than one is served, or names are translated."""
        return bool(self.aliases) or len({frozenset(c.model_entries) for c in self.cards if c.model_entries}) > 1

    def _one_not_known(self) -> bool:
        """One model so far, and a copy that is down has never told what it serves."""
        return any(c.model_entries for c in self.cards) and any(not c.model_entries and not c.healthy for c in self.cards)

    def reads_names(self) -> bool:
        return self.several() or self._one_not_known()

    def ids(self) -> list[str]:
        return list(dict.fromkeys(i for c in self.cards for i in c.model_entries))

    def _model_of(self, name: str) -> tuple[str, str]:
        """The served id for an asked name ("" = none), and the name to send on."""
        for sent in (name, self.aliases.get(name)):
            found = next((i for c in self.cards if sent and (i := served_id(c, sent))), "")
            if found and sent:
                return found, sent
        return "", name

    def route(self, found: Found | None, body: bytes) -> ModelRoute:
        several = self.several()
        if found is None:
            return ModelRoute(status=400, message='the body must be a JSON object with a "model"') if several else ModelRoute(body=body)
        model, sent = self._model_of(found.name)
        if not model:
            return self._unknown(found.name)
        if not several:
            return ModelRoute(body=body)
        holders = [c for c in self.cards if model in c.model_entries]
        if not any(c.routable for c in holders):
            return ModelRoute(status=503, message=f"model {model!r} is down or loading, try again")
        if sum(c.inflight for c in holders) >= max(1, self.max_connections // len(self.ids())):
            return ModelRoute(status=503, message=f"model {model!r} has too many open requests, try again")
        foreign = frozenset(c.index for c in self.cards if model not in c.model_entries)
        return ModelRoute(model, body if sent == found.name else found.with_name(sent), foreign)

    def _unknown(self, name: str) -> ModelRoute:
        name = name[:200]
        if any(not c.model_entries for c in self.cards):
            return ModelRoute(status=503, message=f"model {name!r} is not served by the copies that are up; another one is still down, try again")
        return ModelRoute(status=404, message=f"model {name!r} is not served; served: {', '.join(self.ids())}")

    def foreign_to(self, card: Any) -> set[int]:
        """Copies that cannot stand in for this one."""
        if not self.several():
            return set()
        return {c.index for c in self.cards if not c.model_entries.keys() & card.model_entries.keys()}

    def _entry(self, model: str) -> dict[str, Any]:
        holders = [c for c in self.cards if model in c.model_entries]
        told = [c.model_entries[model] for c in holders]
        entry = dict(told[0])
        for limit in ("context_length", "long_slot_max"):
            if limit in entry:
                entry[limit] = min(t.get(limit) or 0 for t in told)
        if cards := sum(t.get("cards") or 0 for t in told):
            entry["cards"] = cards
        names = [*(entry.get("aliases") or ()), *(a for a in self.aliases if self._model_of(a)[0] == model and a != model)]
        return {**entry, "aliases": list(dict.fromkeys(names)), "copies": len(holders), "ready": any(c.routable for c in holders)}

    def answer(self, path: str) -> tuple[int, dict[str, Any] | str]:
        """GET /v1/models or /v1/models/<name>: status and document, or the words of the refusal."""
        name = unquote(path[len(MODELS_PATH):].strip("/"))
        if name:
            model = self._model_of(name)[0]
            if model:
                return 200, self._entry(model)
            refused = self._unknown(name)
            return refused.status, refused.message
        ids = self.ids()
        first, last = (ids[0], ids[-1]) if ids else (None, None)
        return 200, {"object": "list", "data": [self._entry(i) for i in ids], "has_more": False, "first_id": first, "last_id": last}

    def due(self, answered: list[bool], now: float) -> list[Any]:
        """The copies to ask for their models after a health round; one that did not answer is asked once it is back."""
        if len(self.cards) < 2 and not self.aliases:
            return []
        for card, ok in zip(self.cards, answered):
            if not ok:
                card.models_until = 0.0
        return [c for c, ok in zip(self.cards, answered) if ok and now >= c.models_until]


def _from_status(info: Any) -> dict[str, Any]:
    """What a copy's status tells about its model, for servers whose list entry does not."""
    policy = info.get("reasoning_policy") if isinstance(info, dict) else None
    told = {"family": info.get("family"), "cards": info.get("world_size")} if isinstance(info, dict) else {}
    told["default_thinking_effort"] = policy.get("default_effort") if isinstance(policy, dict) else None
    return {k: v for k, v in told.items() if v}


async def read_models(card: Any, timeout_s: float, now: float) -> bool:
    """Ask one copy what it serves; True when that changed from another model."""
    status, info = await v110.http_json(card.host, card.port, "GET", card.base_path + MODELS_PATH, None, timeout_s)
    data = info.get("data") if status == 200 and isinstance(info, dict) else None
    entries = {e["id"]: {k: e[k] for k in TOLD if k in e} for e in (data if isinstance(data, list) else [])
               if isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"]}
    if not entries:
        return False
    if len(entries) == 1 and any(k not in e for e in entries.values() for k in ("family", "cards", "default_thinking_effort")):
        _, told = await v110.http_json(card.host, card.port, "GET", f"{card.base_path}/v1/engine/status", None, timeout_s)
        entries = {i: {**_from_status(told), **e} for i, e in entries.items()}
    changed = bool(card.model_entries) and card.model_entries.keys() != entries.keys()
    card.model_entries, card.models_until, card.model_id = entries, now + READ_AGAIN_S, next(iter(entries))
    return changed
