#!/usr/bin/env bash
# The core host sum (engine/include/banz/core/exchange_host_sum.hpp) against the card's own sums in the vendor TPC
# simulator, in the current folder: banz_roce_reduce_bf16 and banz_fp32_sumw_ordered at W = 2 to 8, seeds 0 and 1,
# every case its own process, JOBS side by side. No card.
# sim_check.sh [equal|control]   equal: every case EQUAL; control: the BF16 host side rounds after every add (the
# DeepSeek copy before 12-24) and must differ in at least one case
set -euo pipefail
KIND="${1:-equal}"
case "$KIND" in equal) DEFS="" ;; control) DEFS="-DHOST_SUM_NEG_CONTROL" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; R="$(cd "$K/.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "host_sum $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_roce_reduce_bf16.c" -o roce_reduce.o
$CC -c "$K/src/banz_fp32_sumw_ordered.c" -o sumw.o
# shellcheck disable=SC2086
g++ -O2 -std=c++17 -Wall -Wextra -Werror $DEFS -I"$K/tests/flash_rows4" -I"$R/engine/include" -o test_host_sum \
  "$T/test_host_sum.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_host_sum); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_host_sum "$SIM" roce_reduce.o sumw.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "host_sum control"; else sim_verdict "host_sum" all; fi
