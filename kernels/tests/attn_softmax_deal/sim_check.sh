#!/usr/bin/env bash
# BANZ_CORE_ATTN_DEAL in the vendor TPC simulator, in the current folder (CTest: attn_softmax_deal_sim_*): the dealt
# bitmask softmax (banz_mme_dsa_softmax_deal_bf16) against the 4 heads a pass build on whole launches, seeds 0 and 1,
# every case its own process, JOBS side by side. No card, no devices.
# sim_check.sh [deal|vmask|control|vcontrol] [build | <shard> <of>]
#   deal, vmask (the mask read as vectors): every launch EQUAL; control, vcontrol: a build whose members leave out their last group must differ
# MASKS=<folder>: also every recorded mask file in it (128 rows of 32 words).
set -euo pipefail
KIND="${1:-deal}"
FORM=deal; TDEFS=""
case "$KIND" in v*) FORM=deal_vmask; TDEFS="-DSOFTMAX_VMASK" ;; esac
case "$KIND" in deal | vmask) DEFS="" ;; control | vcontrol) DEFS="-DDSA_SM_DEAL_FAULT" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${@:2}"
if [ -z "${SIM_LIST:-}" ]; then sim_require "attn_softmax_deal $KIND"; fi
B="${SIM_BUILD_DIR:-.}"
if [ "$SIM_PHASE" = build ] || [ ! -x "$B/test_softmax_deal" ]; then
  CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
  $CC -c "$K/src/banz_mme_dsa_softmax_quad_bf16.c" -o "$B/quad.o"
  # shellcheck disable=SC2086
  $CC $DEFS -c "$K/src/banz_mme_dsa_softmax_${FORM}_bf16.c" -o "$B/deal.o"
  # shellcheck disable=SC2086
  g++ $TDEFS -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o "$B/test_softmax_deal" "$T/test_softmax_deal.cpp" -ldl
  [ "$SIM_PHASE" = build ] && exit 0
fi
export LD_LIBRARY_PATH="$NUMERICS" SIM B
for s in 0 1; do for c in $("$B/test_softmax_deal") ${MASKS:+"$MASKS"/*}; do echo "$s $c"; done; done |
  sim_run_cases '"$B/test_softmax_deal" "$SIM" "$B/quad.o" "$B/deal.o" $1 $0 > case.$(basename $1).s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ -z "$DEFS" ]; then sim_verdict "attn_softmax_deal $KIND" all; else sim_verdict_some_diff "attn_softmax_deal $KIND"; fi
