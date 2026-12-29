#!/usr/bin/env bash
# The row quant cut over the cores (banz_row_quant_cut_bf16, two launches) in the vendor TPC simulator, byte for byte against
# the one launch of banz_swiglu_f8quant_bf16, in the current folder. No card, no devices.
# sim_check.sh [equal|peak_control|tail_control]   equal: every case the same bytes; peak_control: a build that scales by one chunk's peak
# must miss in at least one case; tail_control: the same for a build of banz_row_quant_plain_bf16 that leaves out a row's tail
set -euo pipefail
KIND="${1:-equal}"
case "$KIND" in equal) DEFS="" ;; peak_control) DEFS="-DRQ_FAULT_PEAK" ;; tail_control) DEFS="-DRP_FAULT_TAIL" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "row_quant_cut $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_swiglu_f8quant_bf16.c" -o one.o &
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_row_quant_cut_bf16.c" -o cut.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_row_quant_plain_bf16.c" -o plain.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_row_quant_cut "$T/test_row_quant_cut.cpp" -ldl
wait $!
export LD_LIBRARY_PATH="$NUMERICS"
rm -f case.*
# The parts are independent: side by side.
for part in 0 1 2 3 4; do ./test_row_quant_cut "$SIM" one.o cut.o plain.o "$part" > "case.$part" 2>&1 & done
wait || true
cat case.*
if [ "$KIND" = equal ]; then sim_verdict "row_quant_cut $KIND" all; else sim_verdict_some_diff "row_quant_cut $KIND"; fi
