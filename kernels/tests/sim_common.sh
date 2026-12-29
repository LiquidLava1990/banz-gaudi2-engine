# Shared by the kernel simulator checks (kernels/tests/*/sim_check.sh), sourced: the skip when the simulator is not
# there, the shard of the case list a run takes, and the verdict over the case files. Runs inside the build image.
TPC_CLANG=/opt/habanalabs/bin/tpc-clang
SIM=/usr/lib/habanalabs/libtpcsim_shared.so
SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prints "SIM_CHECK SKIPPED: <what> not run, <reason>" and exits 77 (CTest: skipped) without the numerics library
# (NUMERICS), tpc-clang or the simulator library.
sim_require() {  # <what>
  local why=""
  if [ -z "${NUMERICS:-}" ]; then why="NUMERICS (BANZ_SIM_NUMERICS) is not set"
  elif [ ! -f "$NUMERICS/libtpc_numerics.so" ]; then why="no libtpc_numerics.so in NUMERICS=$NUMERICS"
  elif [ ! -x "$TPC_CLANG" ]; then why="no $TPC_CLANG"
  elif [ ! -f "$SIM" ]; then why="no $SIM"
  fi
  [ -z "$why" ] && return 0
  echo "SIM_CHECK SKIPPED: $1 not run, $why"
  exit 77
}

# Shards. A check is one list of case lines (every case, every seed, in a fixed order). Shard i of n (1 <= i <= n) takes its
# share of those lines: they are packed by the seconds in sim_costs.tsv (longest first into the lightest shard; a line whose
# case is not in the table counts 5), so the n shards are about equally long and together hold every line once
# (kernels/tests/sim_shards_cover.sh proves it from the real lists). No shard given = shard 1 of 1 = every case, as before.
# CTest runs the shards as separate entries (cmake/sim_kernel_checks.cmake), each in its own folder, after one build entry that
# compiles once (SIM_PHASE build): the shards find the kernels and the test binary in SIM_BUILD_DIR.
#   sim_check.sh <kind> [build | <shard> <of>]      SIM_LIST=1: print this shard's case lines and stop (no simulator needed)
sim_args() {  # <build | shard> [of]; called from the check's own sim_check.sh (its folder names the check in the cost table)
  SIM_CHECK="$(basename "$(dirname "${BASH_SOURCE[1]}")")"
  SIM_PHASE=run; SIM_SHARD=1; SIM_OF=1
  [ "${1:-}" = build ] && { SIM_PHASE=build; return 0; }
  [ -n "${1:-}" ] || return 0
  SIM_SHARD="$1"; SIM_OF="${2:-}"
  [[ "$SIM_SHARD" =~ ^[0-9]+$ && "$SIM_OF" =~ ^[0-9]+$ ]] && [ "$SIM_SHARD" -ge 1 ] && [ "$SIM_SHARD" -le "$SIM_OF" ] ||
    { echo "usage: sim_check.sh <kind> [build | <shard> <of>] with 1 <= shard <= of, got '$1' '${2:-}'" >&2; exit 2; }
}

# Stdin: the case lines of the whole check (the case name is the last field). Stdout: the lines of this shard, in order.
sim_shard_lines() {
  local tab=$'\t'
  [ "$SIM_OF" -gt 1 ] || { cat; return; }
  awk -v costs="$SIM_DIR/sim_costs.tsv" -v check="$SIM_CHECK" '
    BEGIN { while ((getline row < costs) > 0) { split(row, f, "\t"); if (f[1] == check) sec[f[2]] = f[3] + 0 } }
    { n = split($0, w, " "); printf "%d\t%d\t%s\n", NR, (w[n] in sec) ? sec[w[n]] : 5, $0 }' |
    sort -t "$tab" -k2,2nr -k1,1n |
    awk -F'\t' -v n="$SIM_OF" -v me="$SIM_SHARD" '
      BEGIN { for (i = 1; i <= n; i++) load[i] = 0 }
      { best = 1; for (i = 2; i <= n; i++) if (load[i] < load[best]) best = i
        load[best] += $2
        if (best == me) printf "%s\t%s\n", $1, $3 }' |
    sort -n | cut -f2-
}

# Stdin: the case lines of the whole check. Runs this shard's lines, JOBS at a time, each through `sh -c <command>` (the
# fields of the line are $0 $1 ...), and sets SIM_RAN to how many lines it ran (the verdicts want that many case lines back).
# Every line also adds "<seconds> <fields>" to case_times.txt, the numbers sim_costs.tsv is made from.
sim_run_cases() {  # <command>
  sim_shard_lines > cases.in
  SIM_RAN=$(wc -l < cases.in)
  : > case_times.txt
  xargs -P "${JOBS:-8}" -L 1 sh -c "t0=\$(date +%s); $1; echo \"\$((\$(date +%s) - t0)) \$0 \$1 \$2\" >> case_times.txt" < cases.in
}

# The verdict over case.* in the current folder: every case ran, no access left its region, and the EQUAL count is
# `want` ("all" or a number). Exit 0 when it holds, else 1. With SIM_RAN set, a case that printed no case line is a failure.
sim_verdict() {  # <what> <want>
  local cases equal bad
  cases=$(cat case.* 2>/dev/null | grep -c "^case" || true)
  equal=$(cat case.* 2>/dev/null | grep -c " EQUAL$" || true)
  bad=$(cat case.* 2>/dev/null | grep -cE "VIOLATION|terminate|abort" || true)
  local want="$2"; [ "$want" = all ] && want="$cases"
  echo "SUMMARY $1 cases=$cases ran=${SIM_RAN:-$cases} equal=$equal violations=$bad want_equal=$want"
  [ "$cases" -gt 0 ] && [ "$cases" -eq "${SIM_RAN:-$cases}" ] && [ "$equal" -eq "$want" ] && { [ "$2" != all ] || [ "$bad" -eq 0 ]; }
}

# The verdict of a control (a planted wrong build): every case ran, no access left its region, and at least one case
# differs, so the check can see the planted fault. Exit 0 when it holds, else 1.
sim_verdict_some_diff() {  # <what>
  local cases equal bad
  cases=$(cat case.* 2>/dev/null | grep -c "^case" || true)
  equal=$(cat case.* 2>/dev/null | grep -c " EQUAL$" || true)
  bad=$(cat case.* 2>/dev/null | grep -cE "VIOLATION|terminate|abort" || true)
  echo "SUMMARY $1 cases=$cases ran=${SIM_RAN:-$cases} equal=$equal violations=$bad want_some_diff"
  [ "$cases" -gt 0 ] && [ "$cases" -eq "${SIM_RAN:-$cases}" ] && [ "$equal" -lt "$cases" ] && [ "$bad" -eq 0 ]
}

# A squeeze counter's reset is a register move that does not wait for the squeeze stores before it: between two rows it
# overtakes them on a card and the rows run into each other, which the simulator never shows. So the machine code <file.s> of
# a kernel whose rows are one stream may set a counter only before its first loop and its first squeeze store.
counters_once() {  # <file.s>
  awk '/^[ \t{]*(loop|st_tnsr_sqz)[ \t]/ { begun = 1 }
       /mov\.to_hw_reg[ \t]+0x1[0-7],/ { n++; if (begun) { print FILENAME ":" FNR ": a squeeze counter set behind a loop or a store:" $0; bad = 1 } }
       END { if (!n) { print FILENAME ": no counter is set at entry"; bad = 1 } exit bad }' "$1"
}
