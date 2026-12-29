#!/usr/bin/env bash
# The attention merge builds in the vendor TPC simulator, in the current folder (CTest runs it as attn_merge_sim_*):
# a faster build against the live banz_mme_prefill_flash_sink_bf16 at the launch shapes of the DeepSeek MME attention
# and direct decode, seeds 0 and 1, every case its own process, JOBS side by side. No card, no devices.
# sim_check.sh [v16|control|r4]
#   v16      banz_mme_prefill_flash_sink_v16_bf16 (loaded with BANZ_TPC_VARIANTS): every box EQUAL
#   control  v16 built with V16_NEG_CONTROL (a general row drops its old output): at least one box must differ
#   r4       banz_mme_prefill_flash_sink_r4_bf16 (the live build plus the four row D=256 path): every box EQUAL, so
#            the core merge build with the four row path still gives DeepSeek launches live bytes
set -euo pipefail
KIND="${1:-v16}"
case "$KIND" in
  v16) B=banz_mme_prefill_flash_sink_v16_bf16; DEFS="" ;;
  r4) B=banz_mme_prefill_flash_sink_r4_bf16; DEFS="" ;;
  control) B=banz_mme_prefill_flash_sink_v16_bf16; DEFS="-DV16_NEG_CONTROL" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "attn_merge $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_mme_prefill_flash_sink_bf16.c" -o live.o
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/$B.c" -o fast.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_merge "$T/test_merge.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for s in 0 1; do for c in $(./test_merge); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_merge "$SIM" live.o fast.o $1 $0 > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "attn_merge control"; else sim_verdict "attn_merge $KIND" all; fi
