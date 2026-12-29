#!/usr/bin/env bash
# The matrix attention's softmax (both builds) and merge kernels at 8 heads a card (TP8) in the vendor TPC simulator,
# against the same kernel at 16 heads (the live TP4 launch), in the current folder (CTest runs check and control as
# attn_heads8_sim_*). Seeds 0 and 1, every case its own process, JOBS side by side. Correctness only. No card.
# sim_check.sh [check|control|merge|geom]
#   check    softmax cases: every twin row of the 8-head launch equals its 16-head row, byte for byte: every box EQUAL
#   control  the 8-head softmax launch passes 16 heads (the old constant): at least one box must differ
#   merge    diagnosis, not a CTest: the merge cases at 8 against 16 heads. Its bytes also change with the box split
#            at 16 heads alone (geom, 12-23: the last box of a launch), so no byte reference exists for it this way
#   geom     diagnosis, not a CTest: both launches at 16 heads, only the box split differs
set -euo pipefail
KIND="${1:-check}"
case "$KIND" in
  check) MODE=""; PAT="^softmax" ;;
  control) MODE="control"; PAT="^softmax" ;;
  merge) MODE=""; PAT="^merge" ;;
  geom) MODE="geom"; PAT="." ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "attn_heads8 $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_mme_dsa_softmax_bf16.c" -o softmax.o
$CC -c "$K/src/banz_mme_dsa_softmax_quad_bf16.c" -o softmax4.o
$CC -c "$K/src/banz_mme_prefill_flash_sink_bf16.c" -o merge.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_heads8 "$T/test_heads8.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM MODE
rm -f case.*
for s in 0 1; do for c in $(./test_heads8 | grep -E "$PAT"); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_heads8 "$SIM" softmax.o softmax4.o merge.o $1 $0 $MODE > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "attn_heads8 control"; else sim_verdict "attn_heads8 $KIND" all; fi
