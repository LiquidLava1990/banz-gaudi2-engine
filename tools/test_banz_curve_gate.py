"""Tests of the WP1 gate kit. Run: python3 -I tools/test_banz_curve_gate.py

Tests come first: the fake OpenAI server of fake_openai_server.py plants a hole at 5 chats (30 rows in the 32 row
bucket), a stall at 2 chats and a counter that goes above 0. Scratch files go under BANZ_TEST_SCRATCH, else under
<wp1 parent>/_scratch_wp1 (never /tmp).
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import banz_chat_client as client  # noqa: E402
import banz_curve_gate as gate  # noqa: E402
import banz_curve_hold as hold_mod  # noqa: E402
import banz_curve_logs as logs  # noqa: E402
import banz_curve_model as model  # noqa: E402
import banz_curve_rules as rules_mod  # noqa: E402
import banz_curve_stats as stats  # noqa: E402
from fake_openai_server import FakeConfig, FakeServer  # noqa: E402

WP1 = HERE.parent
RULES_PATH = WP1 / "gates" / "curve_rules.json"
FIXTURE = WP1 / "tests" / "fixtures" / "runner_prof_163k_trim.log"
REAL_LOG = pathlib.Path(os.environ.get("BANZ_REPLAY_LOG", "/opt/banz-work"))
SCRATCH = pathlib.Path(os.environ.get("BANZ_TEST_SCRATCH") or WP1.parent / "_scratch_wp1")  # outside any git tree, never /tmp
MINE = ("banz_chat_client", "banz_curve_gate", "banz_curve_hold", "banz_curve_logs", "banz_curve_mixes", "banz_curve_model", "banz_curve_report",
        "banz_curve_rules", "banz_curve_session", "banz_curve_stats", "banz_hang_guard", "banz_kv_gate", "banz_soak",
        "fake_openai_server", "test_banz_curve_gate")
CLEAN = {"buckets": tuple(6 * c for c in range(1, 33))}  # a bucket for every count: no padding, no hump
FAST = ["--max-tokens", "12", "--warmup", "0", "--min-window-s", "0.05", "--stall-s", "8", "--hang-s", "30"]


def scratch_dir() -> pathlib.Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))


def run_cli(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = gate.main(argv)
    return code, out.getvalue()


def load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def result_with(times: list[float], chars: list[int], usage: int) -> client.ChatResult:
    result = client.ChatResult(key="k", start=0.0, usage_tokens=usage)
    result.pieces = list(zip(times, chars))
    result.end = times[-1]
    return result


class ScratchCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = scratch_dir()
        self.addCleanup(shutil.rmtree, self.tmp, True)


class ClientAndStatsTests(unittest.TestCase):
    def test_parse_event_and_text(self) -> None:
        event = client.parse_event(b'data: {"choices":[{"delta":{"content":"ab","reasoning_content":"c"}}]}\n')
        self.assertEqual(client.event_text(event), "abc")
        self.assertIsNone(client.parse_event(b"data: [DONE]\n"))
        self.assertIsNone(client.parse_event(b": keep alive\n"))

    def test_decode_speed_leaves_first_token_out(self) -> None:
        result = result_with([0.0, 1.0, 1.5, 2.0], [1, 1, 1, 1], usage=4)
        self.assertAlmostEqual(stats.decode_speed(result), 3 / 2.0)

    def test_pieces_with_several_tokens_split_usage_by_characters(self) -> None:
        result = result_with([0.0, 1.0, 2.0], [2, 2, 6], usage=10)
        self.assertEqual(stats.piece_tokens(result), [2.0, 2.0, 6.0])
        self.assertAlmostEqual(stats.decode_speed(result), 8 / 2.0)

    def test_one_piece_gives_no_speed(self) -> None:
        self.assertIsNone(stats.decode_speed(result_with([0.0], [1], usage=1)))

    def test_aggregate_counts_tokens_while_all_chats_write(self) -> None:
        a = result_with([0.0, 1.0, 2.0, 3.0, 4.0], [1] * 5, usage=5)
        b = result_with([1.0, 2.0, 3.0, 4.0, 5.0], [1] * 5, usage=5)
        total, basis = stats.aggregate_speed([a, b], min_window_s=1.0)
        self.assertEqual(basis, "all_active")
        self.assertAlmostEqual(total, 6 / 3.0)  # window 1.0 to 4.0: 3 tokens of a, 3 of b

    def test_aggregate_falls_back_to_wall_time_when_window_is_short(self) -> None:
        a = result_with([0.0, 1.0, 2.0], [1] * 3, usage=3)
        b = result_with([1.9, 2.5, 3.0], [1] * 3, usage=3)
        total, basis = stats.aggregate_speed([a, b], min_window_s=5.0)
        self.assertEqual(basis, "wall")
        self.assertAlmostEqual(total, 4 / 3.0)

    def test_speed_and_gaps_are_taken_only_while_all_chats_write(self) -> None:
        early = [i / 10 for i in range(0, 21)] + [i / 10 for i in range(60, 101)]  # a writes, waits for b's prompt, writes
        late = [i / 10 for i in range(60, 101)]
        a, b = result_with(early, [1] * len(early), usage=len(early)), result_with(late, [1] * len(late), usage=len(late))
        out = stats.summarize_rounds([[a, b]], min_window_s=1.0)
        self.assertEqual(out.basis, "all_active")
        self.assertAlmostEqual(out.per_chat_tps, 10.0, places=6)
        self.assertAlmostEqual(out.slowest_chat_tps, 10.0, places=6)
        self.assertAlmostEqual(out.p99_gap_ms, 100.0, places=3)  # the 4 s wait of a is outside the window

    def test_percentile_interpolates(self) -> None:
        self.assertAlmostEqual(stats.percentile([1, 2, 3, 4, 5], 0.5), 3.0)
        self.assertAlmostEqual(stats.percentile([0, 10], 0.99), 9.9)
        self.assertIsNone(stats.percentile([], 0.99))

    def test_median_of_three_rounds(self) -> None:
        def one_round(step: float) -> list[client.ChatResult]:
            return [result_with([i * step for i in range(6)], [1] * 6, usage=6)]
        count = stats.summarize_rounds([one_round(0.1), one_round(0.5), one_round(0.2)], min_window_s=0.0)
        self.assertAlmostEqual(count.per_chat_tps, 5 / 1.0)  # rates 10, 2, 5: median 5
        self.assertEqual(count.rounds, 3)
        self.assertGreater(count.p99_gap_ms, count.median_gap_ms)


class HoldTests(unittest.TestCase):
    def open_hold(self, firsts: dict[str, float], count: int = 3, hold_s: float = 5.0) -> hold_mod.Hold:
        hold = hold_mod.Hold(client.NoHooks(), count, hold_s)
        for key, at in firsts.items():
            hold.begin(key)
            hold.token(key, at)
        return hold

    def test_not_done_until_every_chat_has_written_for_the_hold_time(self) -> None:
        hold = self.open_hold({"a": 0.0, "b": 1.0})
        self.assertFalse(hold.done(100.0), "chat c has no first token yet")
        hold.begin("c")
        hold.token("c", 3.0)
        self.assertFalse(hold.done(7.9))
        self.assertTrue(hold.done(8.0))

    def test_a_chat_that_ends_without_a_token_does_not_block_the_others(self) -> None:
        hold = self.open_hold({"a": 0.0, "b": 1.0})
        hold.begin("c")
        hold.end("c")
        self.assertFalse(hold.done(5.9))
        self.assertTrue(hold.done(6.0))

    def test_the_hold_passes_tokens_on_to_the_hang_guard(self) -> None:
        seen = []

        class Spy(client.NoHooks):
            def token(self, key: str, now: float) -> None:
                seen.append(key)

        hold = hold_mod.Hold(Spy(), 1, 1.0)
        hold.begin("a")
        hold.token("a", 0.5)
        self.assertEqual(seen, ["a"])


class RulesFileTests(unittest.TestCase):
    def test_rules_file_loads_with_every_layout(self) -> None:
        rules = model.load_rules(RULES_PATH)
        self.assertEqual(set(rules["layouts"]), {"TP1", "TP2", "TP4", "TP8", "EP4", "EP8"})
        self.assertEqual(rules["holes"]["R2"]["ratio_max"], 1.15)

    def test_missing_limit_names_the_key(self) -> None:
        bad = SCRATCH / "bad_rules.json"
        SCRATCH.mkdir(parents=True, exist_ok=True)
        rules = load_json(RULES_PATH)
        del rules["holes"]["R3"]
        bad.write_text(json.dumps(rules), encoding="utf-8")
        with self.assertRaisesRegex(model.RulesError, r"holes\.R3\.padded_share_max"):
            model.load_rules(bad)

    def test_counts_by_layout(self) -> None:
        rules = model.load_rules(RULES_PATH)
        self.assertEqual(gate.resolve_counts("full", "TP1", rules), list(range(1, 9)))
        self.assertEqual(gate.resolve_counts("full", "TP4", rules), list(range(1, 17)))
        self.assertEqual(gate.resolve_counts("full", "TP8", rules), list(range(1, 33)))
        self.assertEqual(gate.resolve_counts("full", "EP8", rules), list(range(1, 33)))
        self.assertEqual(gate.resolve_counts("full", "TP2", rules), list(range(1, 13)))
        self.assertEqual(gate.resolve_counts("plan", "TP4", rules), [1, 2, 3, 4, 5, 6, 8, 12, 16])
        self.assertEqual(gate.resolve_counts("3,1,2,12", "TP1", rules), [1, 2, 3, 12])

    def test_unknown_layout_and_bad_counts_are_clear(self) -> None:
        rules = model.load_rules(RULES_PATH)
        with self.assertRaisesRegex(model.RulesError, "TP3.*TP1, TP2, TP4, TP8, EP4, EP8"):
            gate.resolve_counts("full", "TP3", rules)
        with self.assertRaisesRegex(model.RulesError, "positive whole numbers"):
            gate.resolve_counts("1,x", "TP1", rules)

    def test_unknown_mix_lists_the_known_ones(self) -> None:
        rules = model.load_rules(RULES_PATH)
        with self.assertRaisesRegex(model.RulesError, "short_greedy"):
            gate.select_mixes("nope", rules)


def row(count: int, **fields) -> model.CountRow:
    return model.CountRow(count=count, mix="m", **fields)


def group(bucket: int, rows: int, ms: float, n: int = 20) -> model.StepGroup:
    return model.StepGroup(bucket=bucket, rows=rows, n=n, ms=ms, chats=rows // 6 if rows % 6 == 0 else None)


class RuleTests(unittest.TestCase):
    rules = model.load_rules(RULES_PATH)

    def evaluate(self, rows: list[model.CountRow], groups: list[model.StepGroup] | None = None):
        return rules_mod.evaluate_curve(rows, groups or [], self.rules, "m")

    def test_r1_aggregate_drop_over_3_percent(self) -> None:
        rows = [row(1, aggregate_tps=100.0), row(2, aggregate_tps=180.0), row(3, aggregate_tps=175.0),
                row(4, aggregate_tps=160.0)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [[], [], [], ["R1"]])  # 3: 2.8 percent below, 4: 8.6 percent

    def test_r2_step_above_line_between_neighbours(self) -> None:
        rows = [row(1, step_ms=10.0), row(2, step_ms=20.0), row(3, step_ms=40.0), row(4, step_ms=40.0)]
        self.evaluate(rows)
        self.assertEqual(rows[2].holes, ["R2"])  # line from 2 to 4 is 30; 40 is 1.33 times
        self.assertEqual(rows[1].holes, [])

    def test_r2_needs_two_neighbours(self) -> None:
        rows = [row(1, step_ms=50.0), row(2, step_ms=10.0)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [[], []])

    def test_r3_padding_over_20_percent(self) -> None:
        rows = [row(3, rows=18, bucket=24), row(4, rows=24, bucket=24), row(5, rows=30, bucket=32)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [["R3"], [], []])  # 25 percent, 0, 6 percent

    def test_r4_any_counter_above_zero(self) -> None:
        rows = [row(1, fallback=0), row(2, fallback=1)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [[], ["R4"]])

    def test_r5_p99_gap_over_4_times_median(self) -> None:
        rows = [row(1, p99_gap_ms=39.0, median_gap_ms=10.0), row(2, p99_gap_ms=41.0, median_gap_ms=10.0)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [[], ["R5"]])

    def test_beyond_target_counts_only_need_to_run(self) -> None:
        rows = [row(1, aggregate_tps=100.0), row(2, aggregate_tps=10.0, beyond_target=True)]
        self.evaluate(rows)
        self.assertEqual([r.holes for r in rows], [[], []])

    def test_r6_smaller_step_slower_than_a_bigger_one(self) -> None:
        groups = [group(24, 24, 71.1), group(32, 30, 82.7), group(48, 36, 76.4), group(48, 48, 78.4)]
        result = self.evaluate([], groups)
        flagged = [f for f in result.findings if f.rule == "R6"]
        self.assertEqual([(f.bucket, f.rows) for f in flagged], [(32, 30)])
        self.assertIn("36 rows", flagged[0].text)
        self.assertIn("bucket 48", flagged[0].text)

    def test_r7_bucket_above_line_between_neighbour_buckets(self) -> None:
        groups = [group(24, 24, 71.1), group(32, 30, 82.7), group(48, 48, 78.4)]
        result = self.evaluate([], groups)
        flagged = [f for f in result.findings if f.rule == "R7"]
        self.assertEqual([(f.from_bucket, f.bucket) for f in flagged], [(24, 32)])
        self.assertIn("24 to 32", flagged[0].text)

    def test_clean_linear_groups_trip_nothing(self) -> None:
        groups = [group(6, 6, 15.0), group(24, 24, 24.0), group(32, 30, 27.0), group(48, 48, 36.0)]
        self.assertEqual(self.evaluate([], groups).findings, [])

    def test_groups_below_min_steps_are_ignored(self) -> None:
        groups = [group(24, 24, 71.1), group(32, 30, 82.7, n=2), group(48, 48, 78.4)]
        self.assertEqual(self.evaluate([], groups).findings, [])

    def test_gap_is_the_climb_into_an_inverted_count(self) -> None:
        ms = {1: 28.7, 2: 48.0, 3: 57.9, 4: 71.1, 5: 82.7, 6: 76.4, 7: 78.1, 8: 78.4}
        rows = [row(c, step_ms=v, rows=6 * c, bucket={1: 6, 2: 24, 3: 24, 4: 24, 5: 32}.get(c, 48)) for c, v in ms.items()]
        groups = [group(r.bucket, r.rows, r.step_ms) for r in rows]
        result = self.evaluate(rows, groups)
        self.assertEqual([(g["from_count"], g["to_count"]) for g in result.gaps], [(3, 5)])
        self.assertIn("R6", rows[4].holes)

    def test_a_flagged_count_without_a_climb_is_no_gap(self) -> None:
        rows = [row(1, step_ms=30.0, rows=6, bucket=6), row(2, step_ms=31.0, rows=12, bucket=24),
                row(3, step_ms=60.0, rows=18, bucket=24), row(4, step_ms=40.0, rows=24, bucket=24)]
        result = self.evaluate(rows, [group(24, 18, 60.0), group(24, 24, 40.0)])
        self.assertIn("R6", rows[2].holes)
        self.assertEqual(result.gaps, [])  # 3 chats jump but 2 chats were not a climb (first gap count is 3)

    def test_fit_cost_recovers_a_line(self) -> None:
        groups = [group(24, 24, 24.0), group(32, 30, 27.0), group(48, 48, 36.0)]
        fit = rules_mod.fit_cost(groups)
        self.assertAlmostEqual(fit["fixed_ms"], 12.0)
        self.assertAlmostEqual(fit["per_row_ms"], 0.5)
        self.assertLess(fit["rms_ms"], 1e-6)
        self.assertIsNone(rules_mod.fit_cost(groups[:2]))


SAMPLE_LOG = """\
[INFO] rank 0 ready
[PROF_SL] b=32 rows=30 tbl=0.0 meta=0.0 in=0.1 exec=82.0 tap=0.0 log=0.1 tot=82.7 ms
[PROF_SL] b=32 rows=30 tbl=0.0 meta=0.0 in=0.1 exec=81.0 tap=0.0 log=0.1 tot=83.7 ms
[PROF_SL] b=6 rows=6 tbl=0.4 meta=0.0 in=0.2 exec=26.0 tap=0.0 log=0.1 tot=26.7 ms
[STATS] request fallback_count=0
[STATS] mtp accepted=100 drafted=200 verifies=40 suffix_hits=1
[STATS] request fallback_count=2
[STATS] mtp accepted=160 drafted=300 verifies=60 suffix_hits=1
[ERROR] Dsv41KsobAllReduce: timed out after 30000ms in RS+AG
[ERROR] CG timeout on rank 2
"""
QWEN_LOG = """\
[PROF_QWEN_DD] path=verify B=3 T=12 direct=1 step_us=900.0 patch_us=10.0 wall_us=1500.0 max_kv=4000
[ROW-SAMPLER] ready=1 top64_calls=0 host_steps=0 fallbacks=4 site_rows=0
[SCAL-STATS] release pool_free=217.6/224.0 MiB raw_fb=1 defrag=0
"""


class LogTests(unittest.TestCase):
    rules = model.load_rules(RULES_PATH)

    def test_dsv41_steps_fallbacks_drafts_and_bad_lines(self) -> None:
        fmt = logs.load_format(self.rules, "dsv41")
        lines = SAMPLE_LOG.splitlines()
        steps = logs.parse_steps(lines, fmt)
        self.assertEqual([(s.bucket, s.rows, s.ms) for s in steps], [(32, 30, 82.7), (32, 30, 83.7), (6, 6, 26.7)])
        self.assertEqual(logs.parse_fallback(lines, fmt), 2)
        self.assertAlmostEqual(logs.accepted_share(lines, fmt), 60 / 100)
        self.assertEqual(len(logs.bad_lines(lines, ["CG timeout", "timed out"])), 2)

    def test_qwen4_step_and_counters(self) -> None:
        fmt = logs.load_format(self.rules, "qwen4")
        lines = QWEN_LOG.splitlines()
        steps = logs.parse_steps(lines, fmt)
        self.assertEqual([(s.chats, s.rows, s.bucket, s.ms) for s in steps], [(3, 12, None, 1.5)])
        self.assertEqual(logs.parse_fallback(lines, fmt), 4)
        self.assertIsNone(logs.accepted_share(lines, fmt))

    def test_unknown_format_is_clear(self) -> None:
        with self.assertRaisesRegex(model.RulesError, "dsv41, qwen4"):
            logs.load_format(self.rules, "glm")

    def test_groups_use_median_and_drop_small_groups(self) -> None:
        fmt = logs.load_format(self.rules, "dsv41")
        steps = logs.parse_steps(SAMPLE_LOG.splitlines(), fmt)
        groups = logs.group_steps(steps, min_n=2, max_bucket=256, rows_per_chat=6)
        self.assertEqual([(g.bucket, g.rows, g.n, g.chats) for g in groups], [(32, 30, 2, 5)])
        self.assertAlmostEqual(groups[0].ms, 83.2)

    def test_cursor_reads_only_new_bytes(self) -> None:
        tmp = scratch_dir()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = tmp / "run.log"
        path.write_bytes(b"old line\n")
        cursor = logs.LogCursor(path)
        offset = cursor.size()
        with open(path, "ab") as handle:
            handle.write(b"new line\n")
        self.assertEqual(cursor.read_from(offset), ["new line"])
        self.assertEqual(logs.LogCursor(tmp / "missing.log").size(), 0)


class LiveTests(ScratchCase):
    def live(self, cfg: FakeConfig, counts: str | None = None, extra: list[str] | None = None, log: bool = True):
        log_path = self.tmp / "runner.log"
        with FakeServer(cfg, log_path) as server:
            argv = ["live", "--endpoint", server.url, "--layout", "TP1", "--mix", "short_greedy",
                    "--repeats", "3", "--out", str(self.tmp / "out"), *FAST, *(extra or [])]
            argv += [] if counts is None else ["--counts", counts]
            if log:
                argv += ["--runner-log", str(log_path), "--format", "dsv41"]
            code, text = run_cli(argv)
        return code, text, load_json(self.tmp / "out" / "curve.json")

    def rows_of(self, curve: dict) -> dict[int, dict]:
        return {r["count"]: r for r in curve["curves"]["short_greedy"]["rows"]}

    def test_clean_fake_passes_every_count(self) -> None:
        code, text, curve = self.live(FakeConfig(**CLEAN))  # no --counts: every count from 1 to the TP1 max of 8
        rows = self.rows_of(curve)
        self.assertEqual(code, 0, text)
        self.assertEqual(curve["verdict"], "PASS")
        self.assertEqual(sorted(rows), [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertTrue(all(r["holes"] == [] for r in rows.values()), rows)
        self.assertAlmostEqual(rows[2]["accepted_share"], 0.6, places=2)
        self.assertTrue(all(r["aggregate_tps"] and r["per_chat_tps"] for r in rows.values()))
        self.assertTrue((self.tmp / "out" / "curve.md").is_file())

    def test_hole_at_5_chats_trips_r2_and_the_climb_is_a_gap(self) -> None:
        code, text, curve = self.live(FakeConfig(hole_count=5))
        rows = self.rows_of(curve)
        self.assertEqual(sorted(rows), [1, 2, 3, 4, 5, 6, 7, 8])  # 3, 4 and 5 are points of the curve
        self.assertEqual(code, 1, text)
        self.assertIn("R2", rows[5]["holes"])
        self.assertIn("R1", rows[5]["holes"])
        self.assertTrue(all("R2" not in r["holes"] for c, r in rows.items() if c != 5))
        self.assertEqual([(g["from_count"], g["to_count"]) for g in curve["gaps"]], [(3, 5)])

    def test_30_rows_in_bucket_32_is_seen_and_caught_by_the_bucket_rules(self) -> None:
        _, _, curve = self.live(FakeConfig(hole_count=5))
        five = self.rows_of(curve)[5]
        self.assertEqual((five["rows"], five["bucket"]), (30, 32))
        self.assertAlmostEqual(five["padded_share"], 2 / 32, places=3)
        self.assertNotIn("R3", five["holes"])  # 6 percent padding is under the 20 percent limit of R3
        rules_hit = {f["rule"] for f in curve["findings"] if f["bucket"] == 32}
        self.assertTrue({"R6", "R7"} <= rules_hit, rules_hit)

    def test_r3_trips_when_the_bucket_is_mostly_padding(self) -> None:
        _, _, curve = self.live(FakeConfig(rows_per_chat=3), counts="1,2,3,4")
        rows = self.rows_of(curve)
        self.assertIn("R3", rows[3]["holes"])  # 9 rows in the 24 row bucket
        self.assertNotIn("R3", rows[2]["holes"])  # 6 rows in the 6 row bucket

    def test_without_a_runner_log_the_client_proxy_still_finds_the_hole(self) -> None:
        _, _, curve = self.live(FakeConfig(hole_count=5), log=False)
        rows = self.rows_of(curve)
        self.assertEqual(rows[5]["step_source"], "client")
        self.assertIn("R2", rows[5]["holes"])
        self.assertIsNone(rows[5]["bucket"])

    def test_fallback_counter_trips_r4(self) -> None:
        _, _, curve = self.live(FakeConfig(fallback_from_count=3), counts="1,2,3,4")
        rows = self.rows_of(curve)
        self.assertEqual([c for c, r in rows.items() if "R4" in r["holes"]], [3, 4])

    def test_counts_beyond_the_layout_must_run_but_are_not_judged(self) -> None:
        _, _, curve = self.live(FakeConfig(hole_count=9), counts="1,2,9")
        rows = self.rows_of(curve)
        self.assertTrue(rows[9]["beyond_target"])
        self.assertEqual(rows[9]["holes"], [])
        self.assertGreater(rows[9]["aggregate_tps"], 0)

    def test_acceptance_comes_from_metrics_without_a_log(self) -> None:
        _, _, curve = self.live(FakeConfig(), counts="1,2", log=False)
        self.assertIsNone(self.rows_of(curve)[1]["accepted_share"])  # no log, no metrics url: not reported
        with FakeServer(FakeConfig(), self.tmp / "m.log") as server:
            run_cli(["live", "--endpoint", server.url, "--layout", "TP1", "--counts", "1,2", "--mix", "short_greedy",
                     "--repeats", "3", "--metrics-url", server.url + "/metrics", "--out", str(self.tmp / "out2"),
                     *FAST])
        rows = self.rows_of(load_json(self.tmp / "out2" / "curve.json"))
        self.assertAlmostEqual(rows[2]["accepted_share"], 0.6, places=2)

    def test_long_mix_sets_its_prompt_length_from_the_server(self) -> None:
        with FakeServer(FakeConfig(), self.tmp / "l.log") as server:
            code, text = run_cli(["live", "--endpoint", server.url, "--layout", "TP1", "--counts", "1,2", "--mix",
                                  "long40k", "--repeats", "3", "--long-tokens", "600", "--out", str(self.tmp / "o3"),
                                  *FAST])
            seen = server.engine.prompt_tokens_seen
        self.assertNotEqual(code, 2, text)  # counts 1,2 only: the verdict is INCOMPLETE, the run itself worked
        self.assertTrue(all(540 <= n <= 660 for n in seen), seen)

    def test_long_chats_that_prefill_one_after_another_are_held_open_together(self) -> None:
        cfg = FakeConfig(**CLEAN, prefill_s_per_word=0.002)  # about 0.4 s of prefill a chat, one chat at a time
        with FakeServer(cfg, self.tmp / "h.log") as server:
            started = time.monotonic()
            code, text = run_cli(["live", "--endpoint", server.url, "--layout", "TP1", "--counts", "1,4", "--mix", "long40k",
                                  "--long-tokens", "200", "--max-tokens", "100000", "--hold-s", "1.0", "--repeats", "1",
                                  "--warmup", "0", "--min-window-s", "0.3", "--stall-s", "8", "--hang-s", "30",
                                  "--out", str(self.tmp / "o"), "--runner-log", str(self.tmp / "h.log"), "--format", "dsv41"])
            took = time.monotonic() - started
        rows = {r["count"]: r for r in load_json(self.tmp / "o" / "curve.json")["curves"]["long40k"]["rows"]}
        self.assertNotEqual(code, 2, text)
        self.assertLess(took, 20.0, "the hold must end the chats, not the 100000 token limit")
        self.assertEqual(rows[4]["speed_basis"], "all_active")
        self.assertGreater(rows[4]["per_chat_tps"], 25.0)  # 12 + 3 x 4 = 24 ms a step is 41.7 tok/s
        self.assertLess(rows[4]["per_chat_tps"], 50.0)
        self.assertEqual(rows[4]["errors"], 0)

    def test_a_sparse_count_list_is_incomplete_and_names_the_missing_counts(self) -> None:
        code, text, curve = self.live(FakeConfig(**CLEAN), counts="1,2,6,8")
        self.assertEqual((code, curve["verdict"]), (1, "INCOMPLETE"), text)
        self.assertEqual(curve["targets"]["missing_counts"], [3, 4, 5, 7])
        self.assertFalse(curve["targets"]["complete"])
        self.assertIn("counts NOT measured: 3, 4, 5, 7", text)
        self.assertIn("Counts not measured: 3, 4, 5, 7", (self.tmp / "out" / "curve.md").read_text(encoding="utf-8"))

    def test_curve_json_is_the_cost_table_the_planner_reads(self) -> None:
        _, _, curve = self.live(FakeConfig(**CLEAN))
        self.assertEqual(curve["schema"], "banz.curve/1")
        self.assertEqual(curve["layout"], "TP1")
        self.assertEqual(curve["targets"], {"counts": [1, 2, 3, 4, 5, 6, 7, 8], "max_chats": 8, "weights": "equal",
                                              "missing_counts": [], "complete": True})
        body = curve["curves"]["short_greedy"]
        self.assertEqual(set(body), {"rows", "steps", "fit"})
        step = body["steps"][0]
        self.assertEqual(set(step), {"bucket", "rows", "n", "ms", "chats", "padded_share"})
        self.assertEqual(set(body["fit"]), {"form", "fixed_ms", "per_row_ms", "rms_ms", "groups"})
        columns = {"count", "aggregate_tps", "per_chat_tps", "p99_gap_ms", "step_ms", "rows", "bucket", "padded_share",
                   "fallback", "holes"}
        self.assertTrue(columns <= set(body["rows"][0]))
        header = (self.tmp / "out" / "curve.md").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(line.startswith("| count | aggregate tok/s") for line in header))


class SoakTests(ScratchCase):
    def soak(self, cfg: FakeConfig, extra: list[str] | None = None, counts: str = "2,3"):
        log_path = self.tmp / "runner.log"
        with FakeServer(cfg, log_path) as server:
            started = time.monotonic()
            code, text = run_cli(["soak", "--endpoint", server.url, "--layout", "TP1", "--counts", counts,
                                  "--minutes", "0.08", "--probe-every", "0.2", "--cancel-share", "0.3",
                                  "--runner-log", str(log_path), "--out", str(self.tmp / "out"), "--max-tokens", "12",
                                  "--stall-s", "8", "--hang-s", "30", *(extra or [])])
            took = time.monotonic() - started
        return code, text, load_json(self.tmp / "out" / "soak.json"), took

    def test_dry_run_against_a_clean_fake_passes(self) -> None:
        code, text, soak, _ = self.soak(FakeConfig())
        self.assertEqual(code, 0, text)
        self.assertEqual(soak["verdict"], "PASS")
        self.assertGreater(soak["rounds"], 2)
        self.assertGreater(soak["cancelled_chats"], 0)
        self.assertEqual((soak["http_errors"], soak["stalls"], soak["log_hits"]), ([], [], []))
        self.assertGreater(soak["probes_ok"], 0)

    def test_stall_at_2_chats_fails_the_soak_and_keeps_its_log_lines(self) -> None:
        cfg = FakeConfig(stall_count=2, stall_s=1.2)
        code, text, soak, _ = self.soak(cfg, extra=["--stall-s", "0.3"])
        self.assertEqual(code, 1, text)
        self.assertEqual(soak["verdict"], "FAIL")
        first = soak["first_stall"]
        self.assertGreater(first["silent_s"], 0.3)
        self.assertTrue(first["health_ok"])
        self.assertTrue(first["log_lines"], "the stall must carry the runner log lines around it")

    def test_hang_stops_at_once_and_says_so(self) -> None:
        cfg = FakeConfig(stall_count=2, stall_s=15.0)
        code, text, soak, took = self.soak(cfg, extra=["--stall-s", "0.3", "--hang-s", "0.8"], counts="2")
        self.assertEqual(code, 3, text)
        self.assertEqual(soak["verdict"], "HANG")
        self.assertIn("HANG: no token from any chat for", text)
        self.assertIn("/health says ok", text)
        self.assertLess(took, 8.0, "the tool must not wait for the stall to end")
        self.assertTrue(soak["hang"]["health_ok"])

    def test_health_down_is_called_down_not_hang(self) -> None:
        cfg = FakeConfig(stall_count=2, stall_s=15.0, health_ok_during_stall=False)
        code, text, soak, _ = self.soak(cfg, extra=["--stall-s", "0.3", "--hang-s", "0.8"], counts="2")
        self.assertEqual(code, 3, text)
        self.assertEqual(soak["verdict"], "DOWN")
        self.assertNotIn("HANG:", text)

    def test_http_error_fails_the_soak(self) -> None:
        code, text, soak, _ = self.soak(FakeConfig(fail_requests=(3,)))
        self.assertEqual(code, 1, text)
        self.assertEqual(soak["verdict"], "FAIL")
        self.assertIn("HTTP 500", soak["http_errors"][0])

    def test_cg_timeout_log_line_fails_the_soak(self) -> None:
        code, text, soak, _ = self.soak(FakeConfig(bad_log_line="[ERROR] CG timeout on rank 2", bad_log_after_steps=5))
        self.assertEqual(code, 1, text)
        self.assertIn("CG timeout", soak["log_hits"][0])


class KvTests(ScratchCase):
    """Owner rule 10: 8 chats of up to 262,144 tokens at once, needles at 200,000 and 250,000."""

    def kv(self, cfg: FakeConfig, extra: list[str]):
        with FakeServer(cfg, self.tmp / "runner.log") as server:
            started = time.monotonic()
            code, text = run_cli(["kv", "--endpoint", server.url, "--layout", "TP4", "--out", str(self.tmp / "out"),
                                  "--stall-s", "8", *extra])
            took = time.monotonic() - started
        path = self.tmp / "out" / "kv.json"
        return code, text, (load_json(path) if path.is_file() else {}), took

    def test_rules_hold_the_owner_numbers(self) -> None:
        kv = model.load_rules(RULES_PATH)["kv"]
        self.assertEqual((kv["chats"], kv["context_tokens"], kv["needle_at"]), (8, 262144, [200000, 250000]))
        self.assertEqual(kv["chats"] * kv["context_tokens"], 2_097_152)

    def test_full_size_dry_run_holds_2m_tokens_and_finds_both_needles(self) -> None:
        code, text, doc, _ = self.kv(FakeConfig(**CLEAN), ["--max-tokens", "40", "--hold-numbers", "0"])
        self.assertEqual(code, 0, text)
        self.assertEqual((doc["verdict"], doc["chats"], doc["context_tokens"]), ("PASS", 8, 262144))
        self.assertEqual(doc["needle_at"], [200000, 250000])
        self.assertGreaterEqual(doc["kv_tokens"], 0.99 * 2_097_152)
        self.assertGreater(doc["overlap_s"], 0)
        self.assertTrue(all(c["needles"] == {"200000": True, "250000": True} for c in doc["per_chat"]), doc["per_chat"])
        self.assertTrue(all(c["filled"] for c in doc["per_chat"]))

    def test_a_forgotten_deep_needle_fails_the_gate(self) -> None:
        cfg = FakeConfig(**CLEAN, forget_beyond_tokens=33000)
        code, text, doc, _ = self.kv(cfg, ["--chats", "3", "--context", "40000", "--needles", "30000,38000",
                                           "--max-tokens", "40", "--hold-numbers", "0"])
        self.assertEqual((code, doc["verdict"]), (1, "FAIL"), text)
        self.assertTrue(all(c["needles"] == {"30000": True, "38000": False} for c in doc["per_chat"]))
        self.assertIn("needle at 38000 tokens not in the answer", text)

    def test_a_server_that_queues_the_chats_does_not_hold_them_together(self) -> None:
        code, text, doc, _ = self.kv(FakeConfig(**CLEAN, serial=True), ["--chats", "3", "--context", "6000", "--needles",
                                                                       "2000,4000", "--max-tokens", "30", "--hold-numbers", "0"])
        self.assertEqual((code, doc["verdict"]), (1, "FAIL"), text)
        self.assertLess(doc["overlap_s"], 0)
        self.assertIn("not open together", text)

    def test_needles_that_do_not_fit_the_context_are_a_clear_error(self) -> None:
        code, text, _, _ = self.kv(FakeConfig(**CLEAN), ["--context", "1000", "--needles", "5000", "--max-tokens", "40"])
        self.assertEqual(code, 2)
        self.assertIn("do not fit in a prompt of", text)

    def test_a_hang_during_the_kv_run_stops_at_once(self) -> None:
        cfg = FakeConfig(**CLEAN, stall_count=3, stall_s=15.0)
        code, text, doc, took = self.kv(cfg, ["--chats", "3", "--context", "6000", "--needles", "2000,4000",
                                              "--max-tokens", "30", "--hold-numbers", "0", "--hang-s", "0.8"])
        self.assertEqual((code, doc["verdict"]), (3, "HANG"), text)
        self.assertLess(took, 8.0)
        self.assertIn("HANG: no token from any chat for", text)


class ReplayTests(ScratchCase):
    def replay(self, log: pathlib.Path):
        code, text = run_cli(["replay", "--runner-log", str(log), "--format", "dsv41", "--out", str(self.tmp / "out")])
        return code, text, load_json(self.tmp / "out" / "curve.json")

    def check_known_holes(self, log: pathlib.Path) -> None:
        code, text, curve = self.replay(log)
        findings = curve["findings"]
        jump = [f for f in findings if f["rule"] == "R7" and (f["from_bucket"], f["bucket"]) == (24, 32)]
        self.assertEqual([(f["rows"], f["count"]) for f in jump], [(30, 5)], text)  # 30 rows in bucket 32 is 5 chats
        self.assertIn("jump 24 to 32", text)
        self.assertEqual([(g["from_count"], g["to_count"]) for g in curve["gaps"]], [(3, 5)])
        self.assertIn("gap at 3 to 5 chats", text)
        self.assertEqual(code, 1)
        slow_partial = [f for f in findings if f["rule"] == "R6" and f["bucket"] == 5]
        self.assertTrue(slow_partial, "2 to 5 row verifies in bucket 5 cost more than 6 rows in bucket 6")

    def test_trimmed_163k_log_reports_the_24_to_32_jump_and_the_3_to_5_chat_gap(self) -> None:
        self.check_known_holes(FIXTURE)

    @unittest.skipUnless(REAL_LOG.is_file(), f"the 163k runner log is not at {REAL_LOG}")
    def test_real_163k_log(self) -> None:
        self.check_known_holes(REAL_LOG)

    def test_replay_writes_cost_table_and_markdown(self) -> None:
        _, _, curve = self.replay(FIXTURE)
        self.assertEqual(curve["mode"], "replay")
        body = curve["curves"]["log"]
        self.assertIn((24, 24), [(s["bucket"], s["rows"]) for s in body["steps"]])
        self.assertTrue(body["fit"]["per_row_ms"] > 0)
        self.assertNotIn(2048, [s["bucket"] for s in body["steps"]])  # prompt steps are not decode buckets
        text = (self.tmp / "out" / "curve.md").read_text(encoding="utf-8")
        self.assertIn("| 5 |", text)

    def test_replay_without_step_lines_says_so(self) -> None:
        empty = self.tmp / "empty.log"
        empty.write_text("[INFO] nothing here\n", encoding="utf-8")
        code, text = run_cli(["replay", "--runner-log", str(empty), "--format", "dsv41", "--out", str(self.tmp / "o")])
        self.assertEqual(code, 2)
        self.assertIn("no step lines", text)


class SourceRuleTests(unittest.TestCase):
    sources = sorted(HERE / f"{name}.py" for name in MINE if not name.startswith("test_"))

    def test_functions_are_short_and_flat(self) -> None:
        problems = [p for name in MINE for p in oversize(HERE / f"{name}.py")]
        self.assertEqual(problems, [])

    def test_the_tool_cannot_restart_anything(self) -> None:
        banned = ("subprocess", "os.system", "os.kill", "systemctl", "docker", "os.popen", "signal.")
        for path in self.sources:
            if path.name == "fake_openai_server.py":
                continue
            text = path.read_text(encoding="utf-8")
            hits = [word for word in banned if word in text]
            self.assertEqual(hits, [], f"{path.name} must only read and send chat requests")

    def test_no_dashes_in_sources(self) -> None:
        for path in [HERE / f"{name}.py" for name in MINE] + [RULES_PATH]:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, path.name)
            self.assertNotIn("\u2013", text, path.name)


def oversize(path: pathlib.Path) -> list[str]:
    """Functions of a file over 50 lines or nested deeper than 3."""
    found = []
    functions = (n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    for node in functions:
        length, depth = node.end_lineno - node.lineno + 1, nesting(node)
        if length > 50 or depth > 3:
            found.append(f"{path.name}:{node.name} length {length} nesting {depth}")
    return found


BLOCKS = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.AsyncFor, ast.AsyncWith)


def is_elif(parent: ast.AST, child: ast.AST) -> bool:
    return isinstance(parent, ast.If) and isinstance(child, ast.If) and parent.orelse == [child]


def nesting(node: ast.AST, depth: int = 0) -> int:
    """Deepest chain of if, for, while, try and with inside a function (an elif is not one deeper)."""
    deepest = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        bump = isinstance(child, BLOCKS) and not is_elif(node, child)
        deepest = max(deepest, nesting(child, depth + 1 if bump else depth))
    return deepest


if __name__ == "__main__":
    unittest.main(verbosity=1)
