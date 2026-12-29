#!/usr/bin/env bash
# The norm variant on the BF16 block grid in the vendor TPC simulator, in the current folder (CTest runs it as
# hc_norm_grid_sim_*): banz_hc_norm_grid_bf16 against the hc_norm v2, every case of test_hc_norm_grid (each launch form,
# 1 to 65 chunks a row, 8 to 4,096 rows), seeds 0 to 3, every case its own process, JOBS side by side. Every output byte
# equal. No card. The FP8 emit factor has its own host check in kernels/tests/act_quant.
# sim_check.sh [grid|control|factor_control|tail_control]   controls: a planted fault must differ in at least one case
#   (one mantissa bit too many; the nearest BF16 factor everywhere; the chunks after the last whole trip left out)
set -euo pipefail
KIND="${1:-grid}"; FILTER="_48|_96"
case "$KIND" in
  grid) DEFS=""; FILTER="" ;;
  control) DEFS="-DBGRID_FAULT_MAGIC" ;;
  factor_control) DEFS="-DBGRID_FAULT_FACTOR" ;;
  tail_control) DEFS="-DHCN_GRID_FAULT_TAIL" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "hc_norm_grid $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv4_hc_norm_q32_bf16_v2.c" -o v2.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_hc_norm_grid_bf16.c" -o grid.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_hc_norm_grid "$T/test_hc_norm_grid.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1 2 3; do for c in $(./test_hc_norm_grid | grep -E "$FILTER"); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_hc_norm_grid "$SIM" v2.o grid.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
cat cases.txt
if [ "$KIND" = grid ]; then sim_verdict "hc_norm_grid grid" all; else sim_verdict_some_diff "hc_norm_grid $KIND"; fi
