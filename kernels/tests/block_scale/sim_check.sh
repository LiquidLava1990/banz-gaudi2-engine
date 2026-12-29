#!/usr/bin/env bash
# The scale pass after an FP8 matrix product (banz_block_scale_bf16) in the vendor TPC simulator, bit for bit against the
# same products on the host, in the current folder. No card, no devices.
# sim_check.sh [f32|block_control]   f32: every case equal; block_control: a build whose scales cover 256 outputs each
# must miss in at least one case
set -euo pipefail
KIND="${1:-f32}"
case "$KIND" in f32) DEFS="" ;; block_control) DEFS="-DBS_FAULT_BLOCK" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "block_scale $KIND"
# shellcheck disable=SC2086
"$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" $DEFS -c "$K/src/banz_block_scale_bf16.c" -o scale.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_block_scale "$T/test_block_scale.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS"
rm -f case.*
./test_block_scale "$SIM" scale.o > case.all 2>&1 || true
cat case.all
if [ "$KIND" = f32 ]; then sim_verdict "block_scale $KIND" all; else sim_verdict_some_diff "block_scale $KIND"; fi
