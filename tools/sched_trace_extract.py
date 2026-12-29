#!/usr/bin/env python3
"""Extract the schedule rules a Qwen4 serve run printed into core scheduler trace files (JSONL).

Usage: python3 -I tools/sched_trace_extract.py <out_dir> <runner log>...

Per distinct settings (from the [LEVERS] Active line, max_batch and the [BDF2-LONG] line) it writes
qwen4_cfg<k>.jsonl: a config line in core scheduler terms, then
  read   one per prompt length and piece count seen ([PREFILL-POOL] T=, chunks=), checked at 0 and 1 writer
         because the log does not print how many chats wrote beside the prompt;
  draft  one per batched draft shape seen ([BDF2] B=, blk=; [DIRECT] first verify batch=1 block=8);
  draft  the source rules the logs cannot show: the long pair rule (qwen4_long_batch.hpp Gate::may_join) and
         nobody drafting above batched_dflash2_max_b (banz_qwen4_runner.cpp batched draft gate);
  note   what was seen but is not compared: a lone chat at 4 rows (acceptance driven, the log has no cause) and
         reads in fewer pieces than prefill_chunk allows (prefix hits: the log prints no hit and no hit length).
"""
import json
import os
import re
import sys

LEVER_KEY = re.compile(r'"(prefill_chunk|prefill_interleave_slice|batched_dflash2_serve|batched_dflash2_max_b|'
                       r'mixed_keep_df2)":(\d+|true|false)')
MAX_BATCH = re.compile(r"max_batch=(\d+)")
LONG_RULE = re.compile(r"\[BDF2-LONG\] up to (\d+) chats")
POOL = re.compile(r"\[PREFILL-POOL\] slot=(\d+) T=(\d+) chunks=(\d+) batched=0")
SYS_SAVED = re.compile(r"\[PREFIX-SYS\] saved slot=(\d+) idx=\d+/\d+ sys_end=(\d+)/(\d+)")
BDF2 = re.compile(r"\[BDF2\] B=(\d+) blk=(\d+) T=(\d+)")
DIRECT = re.compile(r"\[DIRECT\] first verify batch=1 block=(\d+)")

HOST_ROOT = "/opt/banz-work/"
MAX_VERIFY_BLOCK = 8      # banz_qwen4_p3_helpers.hpp choose_batched_dflash2_block_size, B == 1
BATCHED_BLOCK = 4         # same function, 2 <= B <= 32
LONG_KV = 4096 - 4        # BANZ_BDF2_MAX_KV default 4096; a chat is long when seq_pos + 4 >= it
LOW_WRITERS, LOW_SLICE, MIN_PIECE = 4, 1024, 64  # choose_prefill_interleave_chunk, adaptive low concurrency


def settings_of(levers, max_batch, long_chats):
    """The core scheduler config of one Qwen4 run. Pieces and writes run as separate launches there, so no
    launch row cap applies to a piece."""
    batched = levers.get("batched_dflash2_serve", False)
    return {
        "ev": "config", "max_slots": max_batch, "max_positions": 262144, "max_launch_rows": 0,
        "solo": levers.get("prefill_chunk", 4096), "conc": levers.get("prefill_interleave_slice", 256),
        "low_writer_max": LOW_WRITERS, "low_writer_slice": LOW_SLICE, "min_piece": MIN_PIECE,
        "cap_by_solo": 1, "shortest_first": 0, "solo_in_one_launch": 1,
        "rows_solo": MAX_VERIFY_BLOCK, "rows_batched": BATCHED_BLOCK,
        "batched_max": levers.get("batched_dflash2_max_b", 2) if batched else 1,
        # long rule 0 (off) lets a long chat draft only alone, which a cap of 1 says
        "long_from": LONG_KV, "long_max": max(long_chats, 1), "beside": 1 if levers.get("mixed_keep_df2") else 0,
        "full_piece_every": 0,  # a piece beside writers every step (prefill_interleave_slice)
    }


class Run:
    """What one log shows."""

    def __init__(self):
        self.levers, self.max_batch, self.long_chats = {}, 8, 0
        self.reads, self.drafts = {}, {}
        self.notes = {"lone_chat_4_rows": 0, "prefix_hit_reads": 0}
        self.saved = {}  # slot -> [sys_end, total, fresh]: the last system prefix the slot saved

    def take(self, line, where):
        for found in LEVER_KEY.finditer(line):  # the [LEVERS] line is often split by other stderr writers
            value = found.group(2)
            self.levers[found.group(1)] = int(value) if value.isdigit() else value == "true"
        for rx, fn in ((MAX_BATCH, self._batch), (LONG_RULE, self._long), (SYS_SAVED, self._saved),
                       (POOL, self._read), (BDF2, self._draft), (DIRECT, self._direct)):
            found = rx.search(line)
            if found:
                fn(found, where)

    def _batch(self, m, _):
        self.max_batch = int(m.group(1))

    def _long(self, m, _):
        self.long_chats = int(m.group(1))

    def _saved(self, m, _):
        self.saved[int(m.group(1))] = [int(m.group(2)), int(m.group(3)), True]

    def _read(self, m, where):
        """A read right after its slot saved a system prefix of the same prompt ends a piece at that prefix (stop,
        from the [PREFIX-SYS] line). A read in fewer pieces than prefill_chunk allows is a prefix hit whose length the
        log does not print: counted, not compared."""
        slot, total, pieces = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if pieces * self.levers.get("prefill_chunk", 4096) < total:
            self.notes["prefix_hit_reads"] += 1
            return
        saved = self.saved.get(slot)
        stop = 0
        if saved and saved[2] and saved[1] == total:
            stop, saved[2] = saved[0], False
        self.reads.setdefault((total, pieces, stop), where)

    def _draft(self, m, where):
        key = (int(m.group(1)), int(m.group(2)))
        self.drafts.setdefault(key, [where, 0])[1] += 1

    def _direct(self, m, where):
        if int(m.group(1)) == MAX_VERIFY_BLOCK:
            self.drafts.setdefault((1, MAX_VERIFY_BLOCK), [where, 0])[1] += 1
        else:
            self.notes["lone_chat_4_rows"] += 1


def read_run(path):
    run = Run()
    with open(path, errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            run.take(line, "%s:%d" % (path.replace(HOST_ROOT, ""), n))
    return run


def source_rules(cfg):
    """Rules the logs cannot show, from the source."""
    src_long = "engine/include/banz/qwen4_long_batch.hpp:47 Gate::may_join"
    src_max = "tools/banz_qwen4_runner.cpp:42071 B <= bdf2_max_b"
    rules = []
    if cfg["long_max"] >= 2:
        rules.append({"ev": "draft", "chats": cfg["long_max"], "long": 1, "rows_per_chat": BATCHED_BLOCK,
                      "src": src_long})
    over = max(cfg["long_max"], 1) + 1  # one long chat more than the rule lets draft together
    if over <= cfg["max_slots"]:
        rules.append({"ev": "draft", "chats": over, "long": 1, "rows_per_chat": 0, "src": src_long})
    if 1 < cfg["batched_max"] < cfg["max_slots"]:
        rules.append({"ev": "draft", "chats": cfg["batched_max"] + 1, "long": 0, "rows_per_chat": 0, "src": src_max})
    return rules


def merged(runs):
    reads, drafts, notes = {}, {}, {}
    for run in runs:
        for key, where in run.reads.items():
            reads.setdefault(key, where)
        for key, (where, count) in run.drafts.items():
            drafts.setdefault(key, [where, 0])[1] += count
        for key, count in run.notes.items():
            notes[key] = notes.get(key, 0) + count
    return reads, drafts, notes


def lines_for(cfg, runs):
    reads, drafts, notes = merged(runs)
    out = [cfg]
    for (prompt, pieces, stop), where in sorted(reads.items()):
        for writers in (0, 1):
            out.append({"ev": "read", "prompt": prompt, "pieces": pieces, "writers": writers, "stop": stop,
                        "src": where})
    for (chats, blk), (where, count) in sorted(drafts.items()):
        out.append({"ev": "draft", "chats": chats, "long": 0, "rows_per_chat": blk, "count": count, "src": where})
    out.extend(source_rules(cfg))
    out.append(dict({"ev": "note", "why": "seen, not compared: causes not printed"}, **notes))
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    groups = {}
    for path in argv[2:]:
        run = read_run(path)
        if not run.levers:
            continue
        cfg = settings_of(run.levers, run.max_batch, run.long_chats)
        groups.setdefault(json.dumps(cfg, sort_keys=True), (cfg, []))[1].append(run)
    for k, (cfg, runs) in enumerate(sorted(groups.values(), key=lambda g: json.dumps(g[0], sort_keys=True))):
        path = os.path.join(argv[1], "qwen4_cfg%d.jsonl" % k)
        lines = lines_for(cfg, runs)
        with open(path, "w") as fh:
            fh.write("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))
        print("wrote %s: %d runs, %d lines" % (path, len(runs), len(lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
