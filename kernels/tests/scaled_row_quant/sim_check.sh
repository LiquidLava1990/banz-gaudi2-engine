#!/usr/bin/env bash
# The scales, SwiGLU and FP8 codes after a gate and up matrix in one launch (banz_scaled_swiglu_f8quant_f32) in the vendor
# TPC simulator, byte for byte against banz_block_scale_bf16 and both passes of banz_row_quant_cut_bf16, in the current
# folder. No card, no devices.
# sim_check.sh [equal|scale_control]   equal: every case the same bytes; scale_control: a build that gives up the weight
# scales of gate must miss in at least one case
set -euo pipefail
KIND="${1:-equal}"
case "$KIND" in equal) DEFS="" ;; scale_control) DEFS="-DSQ_FAULT_SCALE" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "scaled_row_quant $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_block_scale_bf16.c" -o scale.o
$CC -c "$K/src/banz_row_quant_cut_bf16.c" -o cut.o &
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_scaled_swiglu_f8quant_f32.c" -o joined.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_scaled_row_quant "$T/test_scaled_row_quant.cpp" -ldl
wait $!
export LD_LIBRARY_PATH="$NUMERICS"
rm -f case.*
# The parts are independent: side by side.
for part in 0 1 2 3; do ./test_scaled_row_quant "$SIM" scale.o cut.o joined.o "$part" > "case.$part" 2>&1 & done
wait || true
cat case.*
if [ "$KIND" = equal ]; then sim_verdict "scaled_row_quant $KIND" all; else sim_verdict_some_diff "scaled_row_quant $KIND"; fi
