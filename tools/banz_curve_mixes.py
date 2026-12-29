"""Mixes (short greedy, short sampled, long 40K) and the chat request bodies. Stdlib only."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from banz_chat_client import Abort, ChatError, stream_chat
from banz_curve_model import RulesError, dig

TASKS = ("Explain how a sailing boat can move against the wind", "Write a Python class for a priority queue with tests",
         "Compare three ways to store solar power overnight", "Prove that the square root of 2 is irrational",
         "Plan a week of dinners for a family of four", "Describe how a jet engine produces thrust",
         "Write a SQL schema for a library and five queries", "Explain why the sky is blue and sunsets are red",
         "Tell a short story about a lighthouse keeper", "Explain how public key encryption works",
         "List the steps to repair a bicycle tyre and why each matters", "Summarise how the human kidney works",
         "Write a Rust function that merges sorted lists", "Explain inflation to a twelve year old",
         "Describe the life cycle of a star", "Draft a polite letter asking for a refund")
PROBE_LINES = (50, 250)


@dataclass(frozen=True)
class Mix:
    name: str
    max_tokens: int
    sampling: dict
    prompt_tokens: int | None = None  # set for a long prompt mix
    hang_s: float | None = None
    hold_s: float | None = None  # long mix: close all chats together once the last has written this long (banz_curve_hold)


def select_mixes(spec: str, rules: dict, max_tokens: int | None = None, long_tokens: int | None = None,
                 hold_s: float | None = None) -> list[Mix]:
    """Mixes by name from the rules file; max_tokens, long_tokens and hold_s override for dry runs."""
    known = dig(rules, "mixes")
    names = list(known) if spec in (None, "", "all") else [n.strip() for n in spec.split(",") if n.strip()]
    missing = [n for n in names if n not in known]
    if missing:
        raise RulesError(f"unknown mix {', '.join(missing)}: known mixes are {', '.join(known)}")
    return [_mix(n, known[n], max_tokens, long_tokens, hold_s) for n in names]


def _mix(name: str, spec: dict, max_tokens: int | None, long_tokens: int | None, hold_s: float | None) -> Mix:
    prompt = spec.get("prompt_tokens")
    return Mix(name=name, max_tokens=max_tokens or spec["max_tokens"], sampling=dict(spec["sampling"]),
               prompt_tokens=(long_tokens or prompt) if prompt else None, hang_s=spec.get("hang_s"),
               hold_s=hold_s or spec.get("hold_s"))


def warm_mix(mix: Mix, tokens: int = 32) -> Mix:
    return dataclasses.replace(mix, max_tokens=min(mix.max_tokens, tokens), hold_s=None)


def request_body(model: str, prompt: str, mix: Mix, max_tokens: int | None = None) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens or mix.max_tokens, "stream": True, "stream_options": {"include_usage": True},
            **mix.sampling}


def filler(tag: str, lines: int, inserts: dict[int, str] | None = None) -> str:
    """Filler text of `lines` lines; `inserts` puts extra lines (a needle) before the filler line with that index."""
    inserts = inserts or {}
    body = []
    for n in range(lines):
        if n in inserts:
            body.append(inserts[n] + "\n")
        body.append(f"Line {n}: the quick brown fox jumps over the lazy dog near the river bank number {n}.\n")
    return f"Request {tag}.\n" + "".join(body)


class Prompts:
    """Prompt text for a chat. Every prompt differs from the first line on, so no prefix cache can join chats."""

    def __init__(self, base: str, model: str, abort: Abort) -> None:
        self._base, self._model, self._abort = base, model, abort
        self._per_line: float | None = None

    def text(self, mix: Mix, tag: str, chat: int) -> str:
        if mix.prompt_tokens:
            return filler(f"{mix.name}-{tag}-{chat}", self.lines_for(mix.prompt_tokens))
        return f"Request {mix.name}-{tag}-{chat}. {TASKS[chat % len(TASKS)]}. Give details and examples, at least 1500 words."

    def lines_for(self, wanted: int) -> int:
        """Filler lines that give about `wanted` prompt tokens."""
        return max(1, int(wanted / self.per_line()))

    def per_line(self) -> float:
        """Prompt tokens one filler line takes, from two one token requests (asked once)."""
        if self._per_line is None:
            self._per_line = self._calibrate()
        return self._per_line

    def _calibrate(self) -> float:
        probe = Mix("probe", 1, {"temperature": 0.0})
        asked = [stream_chat(self._base, request_body(self._model, filler("probe", n), probe), f"probe{n}", self._abort)
                 for n in PROBE_LINES]
        failed = [r for r in asked if r.status != "ok"]
        if failed:
            raise ChatError(f"the prompt length probe failed: {failed[0].error}")
        per_line = (asked[1].prompt_tokens - asked[0].prompt_tokens) / (PROBE_LINES[1] - PROBE_LINES[0])
        if per_line <= 0:
            raise ChatError("the server reports no prompt_tokens in the stream usage; the long prompt length cannot be set")
        return per_line
