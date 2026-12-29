#!/usr/bin/env bash
# banz_fp32_sumw_ordered in the vendor TPC simulator, in the current folder: at W = 4 byte for byte against the live
# banz_fp32_sum4_ordered, at W = 2 to 8 against a host left to right sum, seeds 0 and 1, every case its own process,
# JOBS side by side. No card.
# sim_check.sh [sumw|control]   sumw: every case EQUAL; control: sumw built with SUMW_NEG_CONTROL (ranks 0 to 3 added
# as two halves) must differ in at least one case
set -euo pipefail
KIND="${1:-sumw}"
case "$KIND" in sumw) DEFS="" ;; control) DEFS="-DSUMW_NEG_CONTROL" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "fp32_sumw $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_fp32_sum4_ordered.c" -o sum4.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_fp32_sumw_ordered.c" -o sumw.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_fp32_sumw "$T/test_fp32_sumw.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_fp32_sumw); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_fp32_sumw "$SIM" sumw.o sum4.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "fp32_sumw control"; else sim_verdict "fp32_sumw" all; fi
