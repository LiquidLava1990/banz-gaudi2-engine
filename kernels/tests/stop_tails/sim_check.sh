#!/usr/bin/env bash
# BANZ_DSV41_PREFIX_STOPS in the vendor TPC simulator, in the current folder (run.sh starts a container with it; CTest
# runs it as stop_tails_sim_*): the real compressor pool kernel (banz_dsv41_csa_pool_f32) read across a stop, a cold
# read against a slot reset as a fresh one at the stop. No card, no devices.
# sim_check.sh [reset|control]   reset: one case per compress ratio above 1 of models/deepseek_v4_1_flash_1214.json,
# at the stops 4,096 and 32,768 and tail rings of 18 and 2,052 rows, every case EQUAL (a ratio added to the model that
# does not divide 4,096 fails here); control: ratio 3 at 4,096, which leaves an open group at the stop, must DIFFER
set -euo pipefail
KIND="${1:-reset}"
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "stop_tails $KIND"
$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" -I"$K/../tpc_kernels" -c "$K/src/banz_dsv41_csa_pool_f32.c" -o pool.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_stop_tails "$T/test_stop_tails.cpp" -ldl
SPEC="$K/../models/deepseek_v4_1_flash_1214.json"
RATIOS=$(python3 -I -c "import json,sys; print(' '.join(sorted({str(r) for r in json.load(open(sys.argv[1]))['layer_schedule']['compress_ratios']})))" "$SPEC")
case "$KIND" in
  reset) CASES=$(./test_stop_tails list $RATIOS); WANT=all ;;
  control) CASES="r3_d4096_s18"; WANT=0 ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
echo "ratios of the model: $RATIOS"
export LD_LIBRARY_PATH="$NUMERICS"
rm -f case.*
for c in $CASES; do echo "$c"; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_stop_tails "$0" pool.o "$1" > case.$1 2>&1 || true' "$SIM"
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
sim_verdict "stop_tails $KIND" "$WANT"
