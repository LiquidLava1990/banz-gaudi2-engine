#!/usr/bin/env bash
# The early fetch stages of the dynamic HBM QMAN code (banz/core/dyn_qman_fetch.hpp) in the vendor TPC simulator, in
# the current folder (CTest runs it as dyn_qman_early_sim_*): the real EP4 pack, EP4 router pack and TP4 pack kernels,
# one layer each with 0, 1, 2 and 5 active experts. No card, no devices. Simulator time is not a speed result.
# sim_check.sh [fixed|control]   fixed: every case EQUAL (stages 0 and 1 hold the first image's active bytes in every
# layer, later stages follow the experts, no access outside its region); control: the count 0 in the kernel config
# (the build before the cure) must differ in some case
set -euo pipefail
KIND="${1:-fixed}"
case "$KIND" in fixed|control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "dyn_qman_early $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o ep4.o
$CC -c "$K/src/banz_dsv4_ep4_router_pack_qman.c" -o router.o
$CC -c "$K/src/banz_dsv4_tp4_sram_pack_qman.c" -o tp4.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_dyn_qman_early \
  "$T/test_dyn_qman_early.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS"
rm -f case.*
for k in ep4 router tp4; do echo "$k"; done |
  xargs -P "${JOBS:-3}" -L 1 sh -c './test_dyn_qman_early "$0" "$2.o" "$2" "$1" > "case.$2" 2>&1 || true' "$SIM" "$KIND"
cat case.* | grep -E "^case|VIOLATION|terminate|abort|rror" | sort
if [ "$KIND" = fixed ]; then sim_verdict "dyn_qman_early fixed" all; else sim_verdict_some_diff "dyn_qman_early control"; fi
