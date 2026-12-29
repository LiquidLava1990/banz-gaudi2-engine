#!/usr/bin/env bash
# The block quant variant in the vendor TPC simulator, in the current folder (CTest runs it as act_quant_sim_*):
# fp8_fake_quant_b32_bf16_v2 (BF16 block grid, kernels/common/banz_block_grid.h) against the live kernel, every case of
# test_act_quant (kv, attention output, FP8 rows at 1, 2 and 4 cards, 48 to 4,096 rows, part chunks), seeds 0 to 3,
# every case its own process, JOBS side by side. Every output byte equal. No card. First the host check of the FP8
# emit factor (emit_factor.cpp) with its control.
# sim_check.sh [v2|control|factor_control|row_control]   controls: a planted fault must differ in at least one case
#   (one mantissa bit too many; the nearest BF16 factor everywhere; an odd last row left out)
set -euo pipefail
KIND="${1:-v2}"; FILTER="_48|tail"
case "$KIND" in
  v2) DEFS=""; FILTER="" ;;
  control) DEFS="-DBGRID_FAULT_MAGIC" ;;
  factor_control) DEFS="-DBGRID_FAULT_FACTOR" ;;
  row_control) DEFS="-DFQ_FAULT_LAST_ROW" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "act_quant $KIND"
g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -o emit_factor "$T/emit_factor.cpp"
./emit_factor && ./emit_factor control
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/fp8_fake_quant_b32_bf16.c" -o live.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/fp8_fake_quant_b32_bf16_v2.c" -o v2.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_act_quant "$T/test_act_quant.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1 2 3; do for c in $(./test_act_quant | grep -E "$FILTER"); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_act_quant "$SIM" live.o v2.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
cat cases.txt
if [ "$KIND" = v2 ]; then sim_verdict "act_quant v2" all; else sim_verdict_some_diff "act_quant $KIND"; fi
