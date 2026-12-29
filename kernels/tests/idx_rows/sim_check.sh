#!/usr/bin/env bash
# BANZ_DSV41_IDX_REAL_ROWS in the vendor TPC simulator, in the current folder (CTest runs it as idx_rows_sim_*): the
# live banz_dsv41_idx_score_bf16, its FP4 key build banz_dsv41_idx_score_fp4 and banz_dsv41_idx_select_bf16 of a
# short last prompt piece over today's 2,048 row grid against the engine's cut grid, seeds 0 and 1, every case its own process, JOBS side by side. No card, no devices.
# sim_check.sh [real|control] [build | <shard> <of>]   real: every case EQUAL; control: the real row grid without its last box must differ
#   shard i of n: its share of the case lines (sim_common.sh); build: compile into this folder and stop
set -euo pipefail
KIND="${1:-real}"
case "$KIND" in real) EXTRA="" ;; control) EXTRA="control" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with the kernels and test_idx_rows: the build entry's, else this one
build_test() {
  g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../tools" -I"$K/../engine/include" -o test_idx_rows \
    "$T/test_idx_rows.cpp" -ldl
}
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
  $cc -c "$K/src/banz_dsv41_idx_score_bf16.c" -o score.o
  $cc -c "$K/src/banz_dsv41_idx_select_bf16.c" -o select.o
  $cc -c "$K/src/banz_dsv41_idx_score_fp4.c" -o score_fp4.o
}
case_lines() {  # "<seed> <case>" of the whole check
  local s c
  for s in 0 1; do for c in $("$B/test_idx_rows"); do echo "$s $c"; done; done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "idx_rows $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
export B EXTRA
rm -f case.*
sim_run_cases 'k="$B/score.o"; case "$1" in select*) k="$B/select.o" ;; fp4*) k="$B/score_fp4.o" ;; esac;
  "$B/test_idx_rows" "$SIM" "$k" "$1" "$0" $EXTRA > "case.$1.s$0" 2>&1 || true' < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = real ]; then sim_verdict "idx_rows real" all; else sim_verdict_some_diff "idx_rows control"; fi
