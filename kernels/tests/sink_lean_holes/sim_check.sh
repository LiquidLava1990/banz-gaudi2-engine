#!/usr/bin/env bash
# BANZ_DSV41_SINK_LEAN in the vendor TPC simulator, in the current folder (run.sh starts a container with it; CTest runs
# it as sink_lean_holes_sim_*): the lean list walk (mla_dsa_attn_decode_sink_lean_bf16) against the full sink build
# (mla_dsa_attn_decode_sink_bf16) on lists with -1 holes as the list-ready guard lets them through. No card, no devices.
# Every case in every mode (exact, hash1, hash2) is its own process; JOBS run side by side.
# sim_check.sh [lean|control|fp4|fp4_control]   fp4: the same over FP4 pages (mla_dsa_attn_decode_sink_lean_fp4 against
# mla_dsa_attn_decode_sink_fp4); lean, fp4: every case EQUAL; controls: the lean build reads every hole as row 0, so only the
# 3 hole-free cases (one case in each mode) stay EQUAL
set -euo pipefail
KIND="${1:-lean}"
case "$KIND" in lean|fp4) CTL=run; WANT=all ;; control|fp4_control) CTL=control; WANT=3 ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
case "$KIND" in fp4*) FMT=fp4 ;; *) FMT=bf16 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "sink_lean_holes $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -c "$K/src/mla_dsa_attn_decode_sink_$FMT.c" -o full.o
$CC -c "$K/src/mla_dsa_attn_decode_sink_lean_$FMT.c" -o lean.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_sink_lean "$T/test_sink_lean.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM CTL FMT
rm -f case.*
for m in exact hash1 hash2; do for c in $(./test_sink_lean); do echo "$m $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c 'TSIM_FP_MODE=$0 ./test_sink_lean "$SIM" full.o lean.o $1 $CTL $FMT > case.$0.$1 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
sim_verdict "sink_lean $KIND" "$WANT"
