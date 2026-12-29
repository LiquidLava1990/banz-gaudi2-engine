#!/usr/bin/env bash
# BANZ_DSV41_CM_UNPACK_CCV in the vendor TPC simulator, in the current folder (run.sh starts a container with it; CTest
# runs it as cm_unpack_ccv_sim_*): banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv against the live slut unpack (slut.c with
# -DSLUT_HALF=1 -DSLUT_CC_AHEAD=1), every byte bit equal. No card, no devices. Every case in every mode (exact, hash1,
# hash2) is its own process; JOBS run side by side.
# sim_check.sh [ccv|control]   ccv: every case EQUAL; control: the slut_lu unpack as B (K permuted): every case fails
set -euo pipefail
KIND="${1:-ccv}"
case "$KIND" in ccv) B_SRC=banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv; WANT=all ;;
  control) B_SRC=banz_dsv4_mxfp4_unpack_sram_f8_slut_lu; WANT=0 ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "cm_unpack_ccv $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -DSLUT_HALF=1 -DSLUT_CC_AHEAD=1 -c "$K/src/banz_dsv4_mxfp4_unpack_sram_f8_slut.c" -o a.o
$CC -c "$K/src/$B_SRC.c" -o b.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_ccv_slut "$T/test_ccv_slut.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for m in exact hash1 hash2; do for c in $(./test_ccv_slut); do echo "$m $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c 'TSIM_FP_MODE=$0 ./test_ccv_slut "$SIM" a.o b.o $1 > case.$0.$1 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION" | sort
sim_verdict "$B_SRC" "$WANT"
