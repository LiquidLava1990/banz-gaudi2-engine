#!/usr/bin/env bash
# Wide key tiles of the prompt key score (BANZ_CORE_KEY_TILE) in the vendor TPC simulator, in the current folder (CTest:
# key_tile_sim_*): one launch over 2,048 or 4,096 keys against today's launches of 1,024 in a row, for both key gathers
# (BF16 and FP4 pages) and both score reduces (the live one and its four heads build). Same bytes everywhere. No card.
# sim_check.sh [wide|control]   wide: every case EQUAL; control: the wide reduce is the build that adds two heads out of
#   order (KEY_SCORE_REDUCE_NEG_CONTROL) and must differ in at least one case
set -euo pipefail
KIND="${1:-wide}"
case "$KIND" in wide) DEFS="" ;; control) DEFS="-DKEY_SCORE_REDUCE_NEG_CONTROL"; FILTER="${FILTER:-^reduce4_.*_spec$}" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "key_tile $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv41_idx_mme_reduce_bf16.c" -o reduce.o
$CC -c "$K/src/banz_key_score_reduce_bf16.c" -o reduce4.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_key_score_reduce_bf16.c" -o reduce4_wide.o
$CC -c "$K/src/banz_dsv41_idx_k_gather_bf16.c" -o gather.o
$CC -c "$K/src/banz_dsv41_idx_k_gather_fp4.c" -o gatherfp4.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_key_tile_sim "$T/test_key_tile_sim.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
./test_key_tile_sim | grep -E "${FILTER:-.}" |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_key_tile_sim "$SIM" $0 > case.$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -c EQUAL cases.txt || true
if [ "$KIND" = control ]; then sim_verdict_some_diff "key_tile control"; else sim_verdict "key_tile wide" all; fi
