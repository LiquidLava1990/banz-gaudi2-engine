#!/usr/bin/env bash
# BANZ_ATTN_SOFTMAX4 in the vendor TPC simulator, in the current folder (CTest runs it as attn_softmax4_sim_*): the
# 4 heads a pass bitmask softmax (banz_mme_dsa_softmax_quad_bf16) against the live build (banz_mme_dsa_softmax_bf16)
# at the launch shapes of the DeepSeek MME attention, seeds 0 and 1, every case its own process, JOBS side by side.
# No card, no devices.
# sim_check.sh [quad|control]   quad: every box EQUAL; control: the quad built with DSA_SM_QUAD_NO_SWAP (its pass 2
# reads the wrong half of each lane pair) must differ in at least one box
set -euo pipefail
KIND="${1:-quad}"
case "$KIND" in quad) DEFS="" ;; control) DEFS="-DDSA_SM_QUAD_NO_SWAP" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "attn_softmax4 $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_mme_dsa_softmax_bf16.c" -o live.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_mme_dsa_softmax_quad_bf16.c" -o quad.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_softmax4 "$T/test_softmax4.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_softmax4); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_softmax4 "$SIM" live.o quad.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = quad ]; then sim_verdict "attn_softmax4 quad" all; else sim_verdict_some_diff "attn_softmax4 control"; fi
