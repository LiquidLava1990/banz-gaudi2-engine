#!/usr/bin/env bash
# The steer kernel (tpc_kernels/banz_steer_project_bf16.c) in the vendor TPC simulator against the core's CPU form
# (engine/include/banz/core/steer/steer_ref.hpp), in the current folder (CTest runs it as steer_project_sim_*). No
# card, no devices. The kernel's machine code is the release's: this check only reads it.
# sim_check.sh exact     every family (project out with the norm kept, add, add with the norm kept, probe latch over
#                        three steps, ramp, 4 streams a token, gates 0, negative, inf and NaN, non-finite rows, tails of 44 and 104 columns, 24
#                        chats at 7168) x 5 seeds, boxes of whole chats over 1, 3 and 24 TPCs: every byte EQUAL
# sim_check.sh control   kernels with one planted fault each, and the CPU form reading a direction one bit off: every
#                        one must be found
set -euo pipefail
KIND="${1:-exact}"
case "$KIND" in exact | control) ;; *) echo "usage: sim_check.sh exact|control" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; R="$(cd "$K/.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "steer_project $KIND"
# The kernel and its row math (kernels/common/banz_steer_row.h) as one file, so a fault can be planted in either.
SRC="steer_src.c"
sed -e "/#include \"banz_steer_row.h\"/{r $K/common/banz_steer_row.h
d}" "$R/tpc_kernels/banz_steer_project_bf16.c" > "$SRC"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$R/tpc_kernels"
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -isystem "$R/engine/include" -o test_steer_project \
  "$T/test_steer_project.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.* bad_*
if [ "$KIND" = exact ]; then
  $CC -c "$SRC" -o steer.o
  size -A steer.o | grep -E "^\.text" || true
  for f in $(./test_steer_project); do for s in 1 2 3 4 5; do echo "$f $s"; done; done |
    xargs -P "${JOBS:-8}" -L 1 sh -c './test_steer_project "$SIM" steer.o $0 $1 "${LAUNCHES:-6}" > case.$0.s$1 2>&1 || true'
  cat case.* | grep -E "^case|VIOLATION|terminate|abort|DIFFERENT|first difference" | sort
  cat case.* | grep -E "^cycles " | sort
  sim_verdict "steer_project exact" all
  exit
fi
plant() {  # <name> <sed expression>: the kernel with one fault, compiled; refuses a sed that changed nothing
  sed -e "$2" "$SRC" > "bad_$1.c"
  if cmp -s "$SRC" "bad_$1.c"; then echo "$1: the fault was not planted" > "bad_$1.txt"; return; fi
  $CC -c "bad_$1.c" -o "bad_$1.o"
}
detect() {  # <name>: some launch must differ; stops at the first family that sees it; verdict in bad_<name>.txt
  [ -f "bad_$1.o" ] || return 0
  for f in project_norm tail latch streams4 add_norm gates nonfinite ramp; do
    ./test_steer_project "$SIM" "bad_$1.o" $f 9 "${LAUNCHES:-4}" >> "bad_$1.log" 2>&1 || true
    if grep -q "DIFFERENT" "bad_$1.log"; then echo "$1: found ($f)" > "bad_$1.txt"; return 0; fi
  done
  echo "$1: MISSED" > "bad_$1.txt"
}
plant half_lanes "s/dv1 = v_f32_mac_b(hf.v2, vf.v2, dv1, 0);/dv1 = v_f32_mac_b(hf.v1, vf.v2, dv1, 0);/"
plant latch_swapped "s/(cached_hyst_prev != 0) ? (float64)thr_off : (float64)thr_on/(cached_hyst_prev != 0) ? (float64)thr_on : (float64)thr_off/"
plant latch_stream1 "s/if (stream == 0 \&\& slot < hyst_cap)/if (stream == 1 \&\& slot < hyst_cap)/"
plant norm_cross "s/v_f32_mac_b(delta, norm2_v, 2.0f \* dot_v, 0)/v_f32_mac_b(delta, norm2_v, 1.0f * dot_v, 0)/"
plant gate_next_chat "s/(int5){slot, 0, 0, 0, 0}, slot_gate/(int5){slot + 1, 0, 0, 0, 0}, slot_gate/"
plant tail_short "s/hidden, ob, cnt, 0, 0)/hidden, ob, (char)(cnt - 1), 0, 0)/"
plant ramp_unclamped "s/gate_mult = v_f32_min_b(v_f32_max_b((score - thr_off) \* inv_span, zf), one_f);/gate_mult = v_f32_max_b((score - thr_off) * inv_span, zf);/"
plant no_sanitize "s/hf.v1 = st_san(hf.v1);/hf.v1 = hf.v1;/"
for p in half_lanes latch_swapped latch_stream1 norm_cross gate_next_chat tail_short ramp_unclamped no_sanitize; do
  detect "$p" &
done
$CC -c "$SRC" -o steer.o
( for f in project_norm add latch; do STEER_HOST_PLANT=1 ./test_steer_project "$SIM" steer.o $f 9 3 || true; done ) > host_plant.log 2>&1 &
wait
if grep -q "DIFFERENT" host_plant.log; then echo "host_plant: found"; else echo "host_plant: MISSED"; fi > bad_host.txt
cat bad_*.txt
! grep -q "MISSED\|not planted" bad_*.txt
