#!/usr/bin/env bash
# The second holder build of the EP4 pack kernel (BANZ_PACK_HOLDER=1, kernels/common/banz_holder_pick_tpc.h) in the
# vendor TPC simulator, in the current folder (CTest runs it as holder_pack_sim_*): 1, 2, 4 and 8 cards, every rank,
# 6 steps a seed, 4 seeds, against the host's own choice (banz/core/experts/holder_plan.hpp) and the plain build.
# No card, no devices. Simulator time is not a speed result.
# sim_check.sh [exact|control]   exact: every case EQUAL; control: the holder build with its tie rule planted wrong
# (ties to the extra card) must differ in some case
set -euo pipefail
KIND="${1:-exact}"
case "$KIND" in exact|control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "holder_pack $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/../tpc_kernels"
CC="$CC -DEP4Q_KPERM=1"  # the live pair's pack (banz_dsv4_ep4_sram_pack_qman_kperm)
$CC -I"$K/common" -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o plain.o
if [ "$KIND" = exact ]; then
  $CC -I"$K/common" -DBANZ_PACK_HOLDER=1 -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o holder.o
else
  mkdir -p bad
  sed -e 's/BANZ_HP_OF(lo, hi, extra) < BANZ_HP_OF/BANZ_HP_OF(lo, hi, extra) <= BANZ_HP_OF/' \
    "$K/common/banz_holder_pick_tpc.h" > bad/banz_holder_pick_tpc.h
  if cmp -s "$K/common/banz_holder_pick_tpc.h" bad/banz_holder_pick_tpc.h; then echo "control: the fault was not planted"; exit 1; fi
  $CC -Ibad -I"$K/common" -DBANZ_PACK_HOLDER=1 -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o holder.o
fi
size -A holder.o | grep -E "^\.text" || true
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -isystem "$K/../engine/include" -o test_holder_pack \
  "$T/test_holder_pack.cpp" "$K/../engine/src/core/sha256.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for c in 1 2 4 8; do for s in 1 2 3 4; do echo "$c $s"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_holder_pack "$SIM" plain.o holder.o $0 $1 > case.c$0.s$1 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort|rror" | sort
if [ "$KIND" = exact ]; then sim_verdict "holder_pack exact" all; else sim_verdict_some_diff "holder_pack control"; fi
