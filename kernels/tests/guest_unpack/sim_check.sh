#!/usr/bin/env bash
# The live unpack of the few row chain on second expert copies behind a layer's own records, at the layout's real distances,
# in the vendor TPC simulator, in the current folder (CTest: guest_unpack_sim_*): 1, 2, 4 and 8 cards, first and last copy,
# up and down pass. No card, no devices. Simulator time is not a speed result.
# sim_check.sh [exact|control]   exact: every case EQUAL; control: the copy's record is named one too low: some case differs
set -euo pipefail
KIND="${1:-exact}"
case "$KIND" in exact) SHIFT=0 ;; control) SHIFT=1 ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "guest_unpack $KIND"
$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" -DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=1 -DSLUT_LU=1 \
  -DEP4SW_KPERM=1 -c "$K/src/banz_dsv4_ep4_join6_f8.c" -o live.o  # the flags of its CMake line
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_guest_unpack "$T/test_guest_unpack.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM SHIFT
rm -f case.*
for c in 1 2 4 8; do for k in 0 3; do for p in up down; do echo "$c $k $p"; done; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_guest_unpack "$SIM" live.o $0 $1 $2 $SHIFT > case.c$0.k$1.$2 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort|rror" | sort
if [ "$KIND" = exact ]; then sim_verdict "guest_unpack exact" all; else sim_verdict_some_diff "guest_unpack control"; fi
