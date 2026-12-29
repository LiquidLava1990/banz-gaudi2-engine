#!/usr/bin/env bash
# The latent gather over 4 bit pages (banz_dsv4_kv_gather_fp4) against the BF16 gather (banz_dsv4_kv_gather_bf16) on BF16
# pages that hold the same rows, in the vendor TPC simulator, in the current folder (CTest: kv_gather_fp4_sim_*): every
# byte of the tile equal, on lists as a writing step and a prompt tile make them. No card, no devices.
# sim_check.sh [all|control]   all: every case EQUAL; control: a flipped page byte must make each case differ.
set -euo pipefail
KIND="${1:-all}"
case "$KIND" in all|control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "kv_gather_fp4 $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -c "$K/src/banz_dsv4_kv_gather_bf16.c" -o bf16.o &
$CC -c "$K/src/banz_dsv4_kv_gather_fp4.c" -o fp4.o &
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_kv_gather "$T/test_kv_gather.cpp" -ldl
wait -n; wait
[ -f bf16.o ] && [ -f fp4.o ]
export LD_LIBRARY_PATH="$NUMERICS" SIM KIND
rm -f case.*
./test_kv_gather | xargs -P "${JOBS:-8}" -I{} sh -c './test_kv_gather "$SIM" bf16.o fp4.o {} "$KIND" > case.{} 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = all ]; then sim_verdict "kv_gather_fp4 all" all; else sim_verdict_some_diff "kv_gather_fp4 control"; fi
