#!/usr/bin/env bash
# BANZ_ROPE_TAIL_SKIP_PREFIX in the vendor TPC simulator, in the current folder (CTest runs it as rope_tail_sim_*):
# rope_tail_bf16_v2 (skips storing the unrotated head prefix back on the binder's in-place mark) against the live
# rope_tail_bf16 at the binder's launches, seeds 0 and 1, every case its own process, JOBS side by side. No card.
# sim_check.sh [v2|control|turn|turn_control|turn_stored]
#   v2: every box EQUAL; control: v2 built with ROPE_NEG_CONTROL (the prefix skipped out of place too) must differ in at
#   least one box
#   turn: the live kernel turns the values the host model of the step tests turns (engine/tests/rope_turn.hpp), and a
#   model that turns halves with its rows laid out in pairs; turn_control: a host model that turns halves must be seen;
#   turn_stored: the rows of a model that turns halves, not laid out, must be seen
set -euo pipefail
KIND="${1:-v2}"
case "$KIND" in v2|turn) DEFS="" ;; turn_control) DEFS="-DTURN_FAULT_HALVES" ;; turn_stored) DEFS="-DTURN_FAULT_STORED" ;; control) DEFS="-DROPE_NEG_CONTROL" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "rope_tail $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/rope_tail_bf16.c" -o live.o
if [[ "$KIND" == turn* ]]; then
  # shellcheck disable=SC2086
  g++ -O2 -std=c++20 -Wall -Wextra -Werror $DEFS -I"$K/tests/flash_rows4" -o test_rope_turn "$T/test_rope_turn.cpp" -ldl
  rm -f case.*
  LD_LIBRARY_PATH="$NUMERICS" ./test_rope_turn "$SIM" live.o > case.turn 2>&1 || true
  cat case.turn
  if [ "$KIND" = turn ]; then sim_verdict "rope_tail turn" all; else sim_verdict_some_diff "rope_tail $KIND"; fi
  exit
fi
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/rope_tail_bf16_v2.c" -o v2.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_rope_tail "$T/test_rope_tail.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_rope_tail); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_rope_tail "$SIM" live.o v2.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "rope_tail control"; else sim_verdict "rope_tail v2" all; fi
