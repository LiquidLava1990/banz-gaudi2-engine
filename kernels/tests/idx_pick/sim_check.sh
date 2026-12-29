#!/usr/bin/env bash
# The indexer pick in the vendor TPC simulator, in the current folder (CTest runs it as idx_pick_sim): banz_idx_pick_bf16
# against the live banz_dsv41_idx_select_bf16 then banz_dsv41_idx_emit_i32 on the same score rows, every case of
# test_pick (layers r2, r1, cs, cl; 300 to 262,144 tokens; 1 to 48 rows; norm, ties, edge, cut, pad), seeds 0 and 1,
# every case its own process, JOBS side by side. The list must be equal byte for byte. No card, no devices.
# sim_check.sh [all|quick|control] [build | <shard> <of>]
#   quick: 6 row cases up to 55,329 tokens, seed 0; control: the pick built with PICK_NEG_CONTROL (one equal slot short
#   at the cut) on the quick cases, at least one must differ
#   shard i of n: every n-th case line (sim_common.sh); build: compile into this folder and stop (the CTest build entry)
set -euo pipefail
KIND="${1:-all}"
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with the kernels and test_pick: the build entry's, else this one
build_test() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_pick "$T/test_pick.cpp" -ldl; }
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common" defs=""
  [ "$KIND" = control ] && defs="-DPICK_NEG_CONTROL"
  $cc -c "$K/src/banz_dsv41_idx_select_bf16.c" -o select.o
  $cc -c "$K/src/banz_dsv41_idx_emit_i32.c" -o emit.o
  # shellcheck disable=SC2086
  $cc $defs -c "$K/src/banz_idx_pick_bf16.c" -o pick.o
}
case_lines() {  # "<seed> <case>" of the whole check
  local seeds filter s c
  if [ "$KIND" != all ]; then seeds=0; filter='_(300|4096|55329)_6_'; else seeds="0 1"; filter='.'; fi
  for s in $seeds; do for c in $("$B/test_pick" | grep -E "$filter"); do echo "$s $c"; done; done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "idx_pick $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "\"$B/test_pick\" \"\$SIM\" \"$B/select.o\" \"$B/emit.o\" \"$B/pick.o\" \$1 \$0 > case.\$1.s\$0 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
if [ "$KIND" = control ]; then sim_verdict_some_diff "idx_pick control"; else sim_verdict "idx_pick $KIND" all; fi
