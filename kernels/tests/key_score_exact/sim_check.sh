#!/usr/bin/env bash
# The exact key score variant in the vendor TPC simulator, in the current folder (CTest runs it as key_score_exact_sim_*):
# banz_key_score_exact_bf16 against the live lane tree score kernel, every case of test_key_score_exact (1 to 96 rows, 5 to
# 32 heads, ratios 1, 2, 4, dense and candidate lists, block scales inside, at and past the exact limit, products that cancel, special values, rows
# without a position), seeds 0 and 1, two launches in a row, every case its own process, JOBS side by side. The scores must
# be equal byte for byte. No card.
# sim_check.sh [v2|dirty|control]   v2: every case EQUAL; dirty: the same with KEY_SCORE_EXACT_DIRTY (local memory and the
#   squeeze counter start as another launch may leave them); control: KEY_SCORE_EXACT_NEG_CONTROL (the guard never sends a
#   tile to the lane tree) must differ in at least one case past the limit
set -euo pipefail
KIND="${1:-v2}"
case "$KIND" in
  v2) DEFS="" ;;
  dirty) DEFS="-DKEY_SCORE_EXACT_DIRTY"; SEEDS="${SEEDS:-0}" ;;
  control) DEFS="-DKEY_SCORE_EXACT_NEG_CONTROL"; FILTER="${FILTER:-_(wide|spec|cancel)$}"; SEEDS="${SEEDS:-0}" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "key_score_exact $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv41_idx_score_bf16.c" -o live.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_key_score_exact_bf16.c" -o v2.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_key_score_exact "$T/test_key_score_exact.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
SEEDS="${SEEDS:-0 1}"
for s in $SEEDS; do for c in $(./test_key_score_exact | grep -E "${FILTER:-.}"); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_key_score_exact "$SIM" live.o v2.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
if [ "$KIND" = control ]; then sim_verdict_some_diff "key_score_exact control"; else sim_verdict "key_score_exact $KIND" all; fi
