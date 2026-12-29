#!/usr/bin/env bash
# The common candidate list union and per row compact in the vendor TPC simulator, in the current folder (CTest runs it
# as cand_union_sim_all and cand_union_sim_control): banz_cand_union_i32 then banz_cand_compact_bf16 against the host
# reference engine/include/banz/core/cand_union.hpp, every case of test_cand_union (1 to 8 chats of 1 to 6 rows, row cap
# 64 and 2,048, lists same, near, far, a padding row, union room too small), seeds 0 and 1, every case its own
# process, JOBS side by side. Union, meta, compacted scores and row flags must be equal byte for byte. No card.
# sim_check.sh [all|control]   control: the compact built with CAND_COMPACT_NEG_CONTROL (each block read one union
#   entry late), at least one case must differ
set -euo pipefail
KIND="${1:-all}"
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "cand_union $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_cand_union_i32.c" -o union.o
DEFS=""; [ "$KIND" = control ] && DEFS="-DCAND_COMPACT_NEG_CONTROL"
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_cand_compact_bf16.c" -o compact.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_cand_union \
  "$T/test_cand_union.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
if [ "$KIND" = control ]; then seeds=0; filter='_(near|far)$'; else seeds="0 1"; filter='.'; fi
for s in $seeds; do for c in $(./test_cand_union | grep -E "$filter"); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_cand_union "$SIM" union.o compact.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|^  meta|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
if [ "$KIND" = control ]; then sim_verdict_some_diff "cand_union control"; else sim_verdict "cand_union $KIND" all; fi
