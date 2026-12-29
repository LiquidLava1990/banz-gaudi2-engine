#!/usr/bin/env bash
# The grouped head ring attention (banz_ring_attn_f8_bf16) in the vendor TPC simulator against a numpy reference on
# random data, in the current folder: window edge, ring wrap, chats of different lengths, padding rows, scattered
# blocks, the split and the single pass, a lost block and a ring shorter than its window (both must give NaN).
# No card, no devices.
# sim_check.sh [f8|edge_control|ring_control|fp4|fp4_edge_control|fp4_scale_control]   the fp4 kinds take the 4 bit pages
# (banz_ring_attn_fp4_bf16, the step's own rows written by banz_ring_kv_write_fp4 first, the pages compared byte for
# byte; fp4_scale_control: a writer with power of two scales). f8: every case inside the bar; edge_control: a build whose window starts
# one key early; ring_control: a build that takes the ring one block short: each must miss in at least one case
set -euo pipefail
KIND="${1:-f8}"
ELF=banz_ring_attn_f8_bf16; FORM=""; WDEFS=""
case "$KIND" in f8 | fp4) DEFS="" ;; edge_control | fp4_edge_control) DEFS="-DRA_FAULT_EDGE" ;; ring_control) DEFS="-DRA_FAULT_RING" ;;
  fp4_scale_control) DEFS=""; WDEFS="-DKW_FAULT_SCALE" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
case "$KIND" in fp4*) ELF=banz_ring_attn_fp4_bf16; FORM=fp4 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "ring_attn $KIND"
# shellcheck disable=SC2086
"$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" $DEFS -c "$K/src/$ELF.c" -o ring.o
[ -z "$FORM" ] || "$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" $WDEFS -c "$K/src/banz_ring_kv_write_fp4.c" -o writer.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/../engine/include" -o test_ring_attn \
  "$T/test_ring_attn.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM FORM REF="$T/ref_ring_attn.py"
rm -rf case.* data.*
one() {  # <seed> <splits> <case>
  local d="data.$3.$1.$2"; mkdir -p "$d"
  python3 -I "$REF" make "$3" "$1" "$d" $FORM
  ./test_ring_attn "$SIM" ring.o "$d" "$2" ${FORM:+writer.o} && python3 -I "$REF" check "$3" "$1" "$d" $FORM
}
export -f one
python3 -I "$REF" list "$KIND" > lines
SIM_RAN=$(wc -l < lines)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P "${JOBS:-8}" -L 1 bash -c 'one "$0" "$1" "$2" > "case.$2.$0.$1" 2>&1 || true' < lines
grep -HE "^case|^cycles|^pages|VIOLATION|terminate|abort|Error" case.* | sort
if [ "$KIND" = f8 ] || [ "$KIND" = fp4 ]; then sim_verdict "ring_attn $KIND" all; else sim_verdict_some_diff "ring_attn $KIND"; fi
