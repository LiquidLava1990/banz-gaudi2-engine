#!/usr/bin/env bash
# BANZ_CORE_LIST_NEED=2 in the vendor TPC simulator, in the current folder (CTest runs it as list_rows_sim_*): select and
# emit of a key list on the rows one card reads against the same on all rows, with the live emit and the emit v2, seeds
# 0 and 1, every case its own process, JOBS side by side. No card, no devices.
# sim_check.sh [rows|control]   rows: every case EQUAL; control: an emit one row wider than its select must differ
set -euo pipefail
KIND="${1:-rows}"
case "$KIND" in rows) EXTRA="" ;; control) EXTRA="control" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "list_rows $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv41_idx_select_bf16.c" -o select.o
$CC -c "$K/src/banz_dsv41_idx_emit_i32.c" -o emit.o
$CC -c "$K/src/banz_key_list_emit_i32.c" -o emit_v2.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_list_rows \
  "$T/test_list_rows.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM EXTRA
rm -f case.*
for e in emit emit_v2; do for s in 0 1; do for c in $(./test_list_rows); do echo "$e $s $c"; done; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_list_rows "$SIM" select.o "$0.o" "$2" "$1" $EXTRA > "case.$2.s$1.$0" 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = rows ]; then sim_verdict "list_rows rows" all; else sim_verdict_some_diff "list_rows control"; fi
