"""Groups first strategy of the forge tuner, for backends where every arm is one long boot (no switch changes at run
time). All candidates go in one group: base, all on, base, all on. When the group wins and its gain reaches
group_adds_up_share of the gains its parts were expected to bring (expected_pct of the register, 0 when unknown),
every part is kept with the group, marked "not proven alone". Otherwise each part gets one arm with the group minus
that part (and minus the parts that need it), judged against the group runs with the group phase's base noise as the
floor; only parts whose removal costs speed go into the final set. Leave one out arms stop where the card time budget
leaves room only for the final set. Stdlib only.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import banz_forge_tune_judge as judge

if TYPE_CHECKING:
    from banz_forge_tune import Session

PART_WORDS = {"win": "win", "loss": "loss: faster without it", "no gain": "no gain: nothing measurable without it",
              "slower first token": "slower first token with it", "not measured": "not measured"}


def merged(cands: list[dict]) -> dict[str, str]:
    changes: dict[str, str] = {}
    for cand in cands:
        changes.update(cand["changes"])
    return changes


def expected_sum(cands: list[dict]) -> float:
    return round(sum(float(c.get("expected_pct") or 0.0) for c in cands), 2)


def adds_up(group_v: dict, cands: list[dict], rules: dict) -> bool:
    return group_v["verdict"] == "win" and group_v["gain_pct"] >= rules["group_adds_up_share"] * expected_sum(cands)


def without(cands: list[dict], part: dict) -> dict[str, str]:
    gone = {part["name"]} | {c["name"] for c in cands if part["name"] in c.get("needs", [])}
    return merged([c for c in cands if c["name"] not in gone])


def fit(session: Session, cands: list[dict]) -> list[dict]:
    """All candidates when the group phase and the final set fit the budget, else none (None: no budget)."""
    cfg = session.cfg
    group_s = session.fixed_cost() + 4 * cfg["arm_s"]
    most_s = group_s + len(cands) * cfg["arm_s"]
    session.notes.append(f"card time of this plan: about {round(group_s / 60)} min, {round(most_s / 60)} min with "
                         f"every leave one out arm (ESTIMATE)")
    if cfg["budget_s"] is None or group_s <= cfg["budget_s"]:
        return cands
    for cand in cands:
        session.verdicts[cand["name"]] = {"verdict": "not tried: time budget", "incomplete": True}
    return []


def run_group(session: Session, cands: list[dict]) -> tuple[list[dict], list[dict]]:
    changes, base, group = merged(cands), [], []
    for tag, role in (("base_1", "base"), ("group_1", "on"), ("base_2", "base"), ("group_2", "on")):
        if role == "base":
            speed = session.take_base(session.run_one(tag, {}, session.base_steps()))
            base += [speed] if speed is not None else []
            continue
        speed = session.run_one(tag, changes, [("speed",)]).get("speed")
        group += [speed] if speed is not None else []
    return base, group


def room_arms(session: Session) -> int:
    cfg = session.cfg
    if cfg["budget_s"] is None:
        return 1 << 30
    left = cfg["budget_s"] - session.spent - session.cost([("speed",), *session.long_steps()])
    return max(0, left // cfg["arm_s"])


def part_verdict(v: dict) -> dict:
    out = {**v, "verdict": PART_WORDS.get(v["verdict"], v["verdict"])}
    if v["verdict"] == "win":
        out["why"] = f"removing it costs {v['gain_pct']} percent against a base noise of {v['noise_pct']} percent"
    return out


def leave_one_out(session: Session, cands: list[dict], group: list[dict], group_v: dict) -> list[dict]:
    winners, room = [], room_arms(session)
    for i, part in enumerate(cands):
        if i >= room:
            session.verdicts[part["name"]] = {"verdict": "not left out: time budget", "incomplete": True}
            continue
        speed = session.run_one(f"without_{part['name']}", without(cands, part), [("speed",)]).get("speed")
        v = judge.judge_candidate([speed] if speed is not None else [], group, session.cfg["counts"], session.rules,
                                  noise_floor_pct=group_v["noise_pct"])
        session.verdicts[part["name"]] = part_verdict(v)
        winners += [part] if v["verdict"] == "win" else []
    return winners


def run_groups(session: Session, cands: list[dict]) -> list[dict]:
    """The parts that go into the final set."""
    base, group = run_group(session, cands)
    group_v = judge.judge_candidate(base, group, session.cfg["counts"], session.rules)
    expected = expected_sum(cands)
    session.group = {**group_v, "expected_pct": expected, "adds_up": adds_up(group_v, cands, session.rules)}
    if not session.group["adds_up"]:
        return leave_one_out(session, cands, group, group_v)
    why = (f"kept with its group: the group gained +{group_v['gain_pct']} percent over a base noise of "
           f"{group_v['noise_pct']} percent, its parts were expected to add up to {expected} percent; not proven alone")
    for cand in cands:
        session.verdicts[cand["name"]] = {**group_v, "verdict": "win", "why": why}
    session.notes.append(f"not proven alone (kept with the group): {', '.join(c['name'] for c in cands)}")
    return list(cands)
