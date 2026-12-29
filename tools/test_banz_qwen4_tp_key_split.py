"""Hook points of the core key split rule (banz/core/attention/key_split.hpp, BANZ_CORE_KEY_SPLIT) in the Qwen4 TP runner."""
from pathlib import Path

RUNNER = (Path(__file__).resolve().parent / "banz_qwen4_tp_runner.cpp").read_text(encoding="utf-8")


def body(start: str, end: str) -> str:
    begin = RUNNER.index(start)
    return RUNNER[begin:RUNNER.index(end, begin)]


def test_switch_is_read_once_at_start() -> None:
    assert RUNNER.count("key_split_from_env()") == 1
    assert "key_split_on = false;" in RUNNER, "off without the switch"


def test_a_forced_count_wins_and_off_takes_the_old_rule() -> None:
    rule = body("uint32_t effective_skv_splits(", "\n    }\n")
    forced, core, old = (rule.index(x) for x in ("levers.splitkv_force_splits)", "if (key_split_on) return core_key_splits(rows, kv_len);",
                                                 "choose_unified_dflash2_skv_splits("))
    assert forced < core < old


def test_the_cut_stays_inside_the_partial_sums_room() -> None:
    rule = body("uint32_t core_key_splits(", "\n    }\n")
    assert "rows <= skv_part_cap_rows ? kMaxSkvSplits : 1u" in rule
    assert "banz::core::attention::pick_key_splits(" in rule


def test_chain_keys_hold_the_count() -> None:
    """A prepared step chain is only taken again for the same count."""
    assert "key = fnv1a_pod(key, skv_s);" in RUNNER and "ck = fnv1a_pod(ck, skv_v8_s);" in RUNNER
