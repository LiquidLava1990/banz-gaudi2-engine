"""KV capacity gate (CORE_RULES rule 10): 8 chats of up to 262,144 tokens at once, needles checked at 200,000 and 250,000.

Every chat gets its own prompt of filler lines with one needle line (a code that only that chat knows) at each needle
position, then a question for all codes. The gate passes when every chat finishes, the server saw the whole prompt, every
code is in the answer, and the chats were open together (the last first token came before the first chat ended).
Stdlib only. It sends chat requests only; the hang guard watches and never restarts anything.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from banz_chat_client import ChatResult, StreamOptions, stream_chat
from banz_curve_mixes import Mix, filler, request_body
from banz_curve_model import RulesError, dig
from banz_curve_stats import decode_speed

KV_SCHEMA = "banz.kv/1"
QUESTION = ("\nQuestion: the document above holds secret codes that start with KV. Write every one of them in the order "
            "they appear, separated by spaces.{hold}\n")
HOLD = " Then write the numbers from 1 to {n}, separated by spaces, and stop."


@dataclass(frozen=True)
class KvSpec:
    chats: int
    context: int
    needles: tuple[int, ...]
    max_tokens: int
    reserve: int
    min_fill: float
    read_timeout_s: float
    hold_numbers: int = 0  # ask for this many numbers after the codes so the chats stay open together

    @property
    def prompt_tokens(self) -> int:
        return self.context - self.max_tokens - self.reserve

    @property
    def required_kv(self) -> int:
        return self.chats * self.context


def kv_spec(rules: dict, chats: int | None, context: int | None, needles: str | None, max_tokens: int | None,
            hold_numbers: int | None) -> KvSpec:
    kv = dig(rules, "kv")
    spec = KvSpec(chats=chats or kv["chats"], context=context or kv["context_tokens"],
                  needles=tuple(sorted(int(n) for n in needles.split(","))) if needles else tuple(kv["needle_at"]),
                  max_tokens=max_tokens or kv["max_tokens"], reserve=kv["reserve_tokens"], min_fill=kv["min_fill"],
                  read_timeout_s=kv["read_timeout_s"], hold_numbers=kv.get("hold_numbers", 0) if hold_numbers is None else hold_numbers)
    if spec.prompt_tokens <= 0 or any(n >= spec.prompt_tokens for n in spec.needles):
        raise RulesError(f"needles {spec.needles} do not fit in a prompt of {spec.prompt_tokens} tokens "
                         f"(context {spec.context} minus {spec.max_tokens} answer tokens): raise --context or move them")
    return spec


def needle_code(chat: int, position: int) -> str:
    """A code only this chat and position has, so no shared cache or guess can answer for it."""
    return "KV" + hashlib.sha256(f"{chat}:{position}".encode()).hexdigest()[:10].upper()


def build_prompt(spec: KvSpec, per_line: float, chat: int) -> tuple[str, dict[int, str]]:
    """The prompt of one chat and its codes by token position."""
    lines = max(1, int(spec.prompt_tokens / per_line))
    codes = {pos: needle_code(chat, pos) for pos in spec.needles}
    inserts = {int(pos / per_line): f"NOTE: the secret code at position {pos} is {code}." for pos, code in codes.items()}
    if len(inserts) != len(codes):
        raise RulesError(f"two needles of {spec.needles} fall on the same line: move them apart")
    hold = HOLD.format(n=spec.hold_numbers) if spec.hold_numbers else ""
    return filler(f"kv-{chat}", lines, inserts) + QUESTION.format(hold=hold), codes


def needles_found(text: str, codes: dict[int, str]) -> dict[int, bool]:
    squeezed = "".join(text.split())
    return {pos: code in squeezed for pos, code in codes.items()}


def chat_report(result: ChatResult, spec: KvSpec, codes: dict[int, str]) -> dict:
    speed = decode_speed(result)
    first = result.first
    return {"chat": result.key, "status": result.status, "error": result.error, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.usage_tokens or len(result.pieces),
            "ttft_s": None if first is None else round(first - result.start, 1),
            "decode_tok_s": None if speed is None else round(speed, 1),
            "filled": result.prompt_tokens >= spec.min_fill * spec.prompt_tokens,
            "needles": {str(p): ok for p, ok in needles_found(result.text, codes).items()}}


def overlap_s(results: list[ChatResult]) -> float | None:
    """How long every chat had its first token and none had ended: the time all prompts sat in KV together."""
    firsts = [r.first for r in results if r.first is not None]
    if len(firsts) != len(results) or not results:
        return None
    return min(r.end for r in results) - max(firsts)


def kv_problems(reports: list[dict], spec: KvSpec, overlap: float | None, kv_tokens: int) -> list[str]:
    problems = []
    for r in reports:
        if r["status"] != "ok":
            problems.append(f"{r['chat']}: {r['status']} {r['error'] or ''}".strip())
            continue
        if not r["filled"]:
            problems.append(f"{r['chat']}: the server saw {r['prompt_tokens']} prompt tokens of the {spec.prompt_tokens} sent")
        problems += [f"{r['chat']}: needle at {pos} tokens not in the answer" for pos, ok in r["needles"].items() if not ok]
    if overlap is not None and overlap <= 0:
        problems.append(f"the chats were not open together (gap {-overlap:.1f} s): the server queued them or ended one early")
    if kv_tokens < spec.min_fill * spec.required_kv:
        problems.append(f"{kv_tokens} tokens of {spec.required_kv} required were in the chats")
    return problems


def run_kv(sess, spec: KvSpec) -> dict:
    """Send the chats at once and judge them. `sess` is a Session (base, model, abort, guard, prompts)."""
    per_line = sess.prompts.per_line()
    built = [build_prompt(spec, per_line, chat) for chat in range(spec.chats)]
    mix = Mix("kv", spec.max_tokens, {"temperature": 0.0})
    options = StreamOptions(hooks=sess.guard, keep_text=True, read_timeout_s=spec.read_timeout_s)
    with ThreadPoolExecutor(max_workers=spec.chats) as pool:
        jobs = [pool.submit(stream_chat, sess.base, request_body(sess.model, prompt, mix), f"kv.{chat}", sess.abort, options)
                for chat, (prompt, _) in enumerate(built)]
        results = [job.result() for job in jobs]
    reports = [chat_report(r, spec, built[i][1]) for i, r in enumerate(results)]
    kv_tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in reports if r["status"] == "ok")
    held = overlap_s(results)
    problems = kv_problems(reports, spec, held, kv_tokens)
    return {"schema": KV_SCHEMA, "chats": spec.chats, "context_tokens": spec.context, "needle_at": list(spec.needles),
            "required_kv_tokens": spec.required_kv, "kv_tokens": kv_tokens,
            "overlap_s": None if held is None else round(held, 1), "per_chat": reports, "problems": problems,
            "verdict": "FAIL" if problems else "PASS"}


def kv_lines(doc: dict) -> list[str]:
    """What the run prints: the verdict first, then every problem."""
    head = (f"KV {doc['verdict']}: {doc['chats']} chats of {doc['context_tokens']} tokens, {doc['kv_tokens']} of "
            f"{doc['required_kv_tokens']} tokens in the chats, open together for {doc['overlap_s']} s, needles at "
            f"{', '.join(str(n) for n in doc['needle_at'])}")
    return [head] + [f"problem: {p}" for p in doc["problems"]]
