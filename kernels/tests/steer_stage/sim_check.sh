#!/usr/bin/env bash
# The steered stage kernel (banz_hc_stage_q32_fast_bf16.c built with HCQ_STEER) in the vendor TPC simulator, in the
# current folder (CTest runs it as steer_stage_sim_*), against the same work in launches of its own. No card, no devices.
# sim_check.sh exact     6 to 96 rows, project and add, norm kept or not, one receive or four, with and without
#                        act_quant rows, gates 0, negative and NaN, and every gate off against the plain stage: seeds 0
#                        and 1, every byte EQUAL
# sim_check.sh control   one planted fault each (norm factor, one stream's sums, steering read before the scatter, the
#                        gate of the next row) and a direction one bit off: every one must be found
set -euo pipefail
KIND="${1:-exact}"
case "$KIND" in exact | control) ;; *) echo "usage: sim_check.sh exact|control" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; R="$(cd "$K/.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "steer_stage $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$R/tpc_kernels"
SRC="$K/src/banz_hc_stage_q32_fast_bf16.c"
FUSED="-DHCQ_PREFETCH=1 -DHCQ_STEER=1"
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.* bad_*
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -isystem "$R/engine/include" -o test_steer_stage \
  "$T/test_steer_stage.cpp" -ldl &
$CC $FUSED -c "$SRC" -o fused.o &
$CC -c "$K/src/banz_dsv4_dec_hc_stage_q32_bf16.c" -o stage.o &
$CC -c "$R/tpc_kernels/banz_steer_project_bf16.c" -o steer.o &
for j in $(jobs -p); do wait "$j"; done
if [ "$KIND" = exact ]; then
  size -A fused.o | grep -E "^\.text"
  SIM_RAN=$(($(./test_steer_stage | wc -l) * 2))  # a case that dies prints no case line and fails the verdict
  for s in 0 1; do for c in $(./test_steer_stage); do echo "$s $c"; done; done |
    xargs -P "${JOBS:-8}" -L 1 sh -c './test_steer_stage "$SIM" fused.o stage.o steer.o $1 $0 > case.$1.s$0 2>&1 || true'
  cat case.* | grep -E "^case|VIOLATION|terminate|abort|first difference" | sort
  sim_verdict "steer_stage exact" all
  exit
fi
plant() {  # <name> <sed expression>: the kernel with one fault, compiled; refuses a sed that changed nothing
  sed -e "$2" "$SRC" > "bad_$1.c"
  if cmp -s "$SRC" "bad_$1.c"; then echo "$1: the fault was not planted" > "bad_$1.txt"; return; fi
  $CC $FUSED -c "bad_$1.c" -o "bad_$1.o"
}
detect() {  # <name> <fused.o>: some case must differ; stops at the first; verdict in bad_<name>.txt
  [ -f "$2" ] || return 0
  for c in add_keep_16 project_keep_8 rx_24; do
    ./test_steer_stage "$SIM" "$2" stage.o steer.o $c 5 > "bad_$1.log" 2>&1 || true
    if grep -q " DIFF$" "bad_$1.log"; then echo "$1: found ($c)" > "bad_$1.txt"; return 0; fi
  done
  echo "$1: MISSED" > "bad_$1.txt"
}
plant no_norm "s/out.scale\[s\] = st.keep_norm ?/out.scale[s] = (st.keep_norm \&\& s != 3) ?/" &
plant half_sum "s/dv\[s\].v2 = v_f32_mac_b(h.v2, v.v2, dv\[s\].v2, 0);/dv[s].v2 = v_f32_mac_b(h.v2, v.v1, dv[s].v2, 0);/" &
plant old_rows "s/g_hcq_x\[2\]\[t\] = x.s2;/g_hcq_x[2][t] = x.s1;/" &
plant gate_next "s/(int5){r, 0, 0, 0, 0}, steer_gate/(int5){r + 1, 0, 0, 0, 0}, steer_gate/" &
wait
for p in no_norm half_sum old_rows gate_next; do detect $p "bad_$p.o" & done
( export STEER_HOST_PLANT=1; detect host fused.o ) &
wait
cat bad_*.txt
[ "$(cat bad_*.txt | wc -l)" -eq 5 ] && ! grep -q "MISSED\|not planted" bad_*.txt
