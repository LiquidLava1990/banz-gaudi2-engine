#!/usr/bin/env bash
# Decode indexer scoring on the matrix engine in the vendor TPC simulator, in the current folder (CTest runs it as
# idx_score_mme_sim_<kind>): the score ops the executor builds (banz/core/key_search/idx_exec.hpp idx_exec_score_ops), run with their
# own descriptors, SRFs, index space and 24 TPC slices on the real key gather and reduce kernels (matrix jobs on the
# host at the executor addresses), against the live banz_dsv41_idx_score_bf16, every case of test_score_mme (layers r2,
# r1, cl; 300 to 55,329 tokens; 1 to 48 rows; 8 and 32 heads; one chat, chats, padding row), seeds 0 and 1, every case
# its own process, JOBS side by side. The scores buffer must be equal byte for byte. No card, no devices.
# sim_check.sh [all|quick|control|wide|wide_control] [build | <shard> <of>]
#   quick: 6 row cases, seed 0; control (6, 24, 48 rows): bounds rounded up to a block of 8, must differ; wide: the 24 and
#   48 row mixed chat set up to 128K tokens and one chat at 16K to 64K with one list or a list a row, seed 0; wide_control:
#   its 24 and 48 row cases at 64K with the plant
#   shard i of n: every n-th case line (sim_common.sh); build: compile into this folder and stop (the CTest build entry)
set -euo pipefail
KIND="${1:-all}"
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with the kernels and test_score_mme: the build entry's, else this one
build_test() {
  g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_score_mme \
    "$T/test_score_mme.cpp" -ldl
}
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
  $cc -c "$K/src/banz_dsv41_idx_score_bf16.c" -o score.o
  $cc -c "$K/src/banz_dsv41_idx_k_gather_bf16.c" -o gather.o
  $cc -c "$K/src/banz_dsv41_idx_mme_reduce_bf16.c" -o reduce.o
}
plant=""; list=""
seeds="0 1"; filter='.'
[ "$KIND" = quick ] && { seeds=0; filter='_6_8_'; }
[ "$KIND" = control ] && { seeds=0; filter='^(r2|cl)_(300|4096)_(6|24|48)_8_'; plant=plant; }
[ "$KIND" = wide ] && { seeds=0; list=wide; }
[ "$KIND" = wide_control ] && { seeds=0; list=wide; filter='^(r1|cl)_65536_(24|48|144)_8_mix$'; plant=plant; }
case_lines() {  # "<seed> <case>" of the whole check
  local s c
  for s in $seeds; do for c in $("$B/test_score_mme" $list | grep -E "$filter"); do echo "$s $c"; done; done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "idx_score_mme $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "\"$B/test_score_mme\" \"\$SIM\" \"$B/score.o\" \"$B/gather.o\" \"$B/reduce.o\" \$1 \$0 $plant > case.\$1.s\$0 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
case "$KIND" in
  control|wide_control) sim_verdict_some_diff "idx_score_mme $KIND" ;;
  *) sim_verdict "idx_score_mme $KIND" all ;;
esac
