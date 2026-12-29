#!/usr/bin/env bash
# The key score reduce variant in the vendor TPC simulator, in the current folder (CTest runs it as
# key_score_reduce_sim_*): banz_key_score_reduce_bf16 against the live index matrix reduce kernel, every case of
# test_key_score_reduce (heads 8, 16, 32 and the odd 12 and 6; row tiles 64 to 256; slot tiles 128 to 1024; ratios
# 1, 2, 4; dense, candidates, nvalid, fill, accum, FP32 dots, FP32 weights, head outer; norm, special values, pad
# rows), seeds 0 and 1, every case its own process, JOBS side by side. The scores must be equal byte for byte. No card.
# sim_check.sh [v2|control] [build | <shard> <of>]   v2: every case EQUAL; control: v2 built with KEY_SCORE_REDUCE_NEG_CONTROL (two heads of
#   a group added out of order) must differ in at least one case
#   shard i of n: its share of the case lines (sim_common.sh); build: compile into this folder and stop
set -euo pipefail
KIND="${1:-v2}"
case "$KIND" in v2) DEFS="" ;; control) DEFS="-DKEY_SCORE_REDUCE_NEG_CONTROL"; FILTER="${FILTER:-_q2_(dense|outer|nvalid)_(norm|spec)$}"; SEEDS="${SEEDS:-0}" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with the kernels and the test binary: the build entry's, else this one
build_test() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_key_score_reduce "$T/test_key_score_reduce.cpp" -ldl; }
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
  $cc -c "$K/src/banz_dsv41_idx_mme_reduce_bf16.c" -o live.o
  # shellcheck disable=SC2086
  $cc $DEFS -c "$K/src/banz_key_score_reduce_bf16.c" -o v2.o
}
case_lines() {  # "<seed> <case>" of the whole check
  local s c
  for s in ${SEEDS:-0 1}; do for c in $("$B/test_key_score_reduce" | grep -E "${FILTER:-.}"); do echo "$s $c"; done; done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "key_score_reduce $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "\"$B/test_key_score_reduce\" \"\$SIM\" \"$B/live.o\" \"$B/v2.o\" \$1 \$0 > case.\$1.s\$0 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
if [ "$KIND" = control ]; then sim_verdict_some_diff "key_score_reduce control"; else sim_verdict "key_score_reduce v2" all; fi
