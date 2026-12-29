#!/usr/bin/env bash
# The paged 4-bit attention's dense build (banz_splitkv_int4_attn_dense_bf16: 8 keys at a time) in the vendor TPC simulator,
# against today's build of the same source and a plain FP64 softmax, in the current folder (CTest: skv_dense_sim_*). No card.
# sim_check.sh check     every case EQUAL: no larger error than today's build, at most half its cycles from 512 keys a box on
# sim_check.sh control   the dense build with one planted fault (the last 8 keys of a run dropped): it must be found
set -euo pipefail
KIND="${1:-check}"
case "$KIND" in check | control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "skv_dense $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
FAULT=""; [ "$KIND" = control ] && FAULT="-DSKV_DENSE8_FAULT"
$CC -c "$K/src/banz_splitkv_int4_attn_bf16.c" -o a.o
$CC $FAULT -c "$K/src/banz_splitkv_int4_attn_dense_bf16.c" -o b.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_skv_dense "$T/test_skv_dense.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_skv_dense); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_skv_dense "$SIM" a.o b.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "skv_dense $KIND"; else sim_verdict "skv_dense $KIND" all; fi
