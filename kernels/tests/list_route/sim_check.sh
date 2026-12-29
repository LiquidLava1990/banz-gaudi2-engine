#!/usr/bin/env bash
# The list route kernel (banz_list_route_i32.c) in the vendor TPC simulator against its CPU reference and the host's
# tight M plan, in the current folder (CTest runs it as list_route_sim_*). No card, no devices.
# sim_check.sh exact     every family (list_route_gen.hpp) x 5 seeds: recorded picks (windows, mixed, the live 48 row
#                        EP4 shape), uniform, skewed, all to one expert, empty, short steps, random variant tables,
#                        planted faults, and the host families host_ds (384 experts, top 6, EP4, 1 to 24 chats, 6 to
#                        144 rows) and host_q4 (256 experts, top 8, TP, 1 to 32 chats, 8 to 256 rows): every byte
#                        EQUAL, every layout, cycles printed
# sim_check.sh control   kernels with one planted fault each, and the host side expectation moved by one place: every
#                        one must be found
# REAL (default real_picks.bin, make_real_picks.py) and REAL_Q4 (default real_picks_q4.bin, make_real_picks_q4.py at
# step stride 16) name the recorded picks, both committed; a family without its file prints NO_REAL_PICKS and fails.
set -euo pipefail
KIND="${1:-exact}"
case "$KIND" in exact | control) ;; *) echo "usage: sim_check.sh exact|control" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "list_route $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/common"
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -isystem "$K/../engine/include" -o test_list_route \
  "$T/test_list_route.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
export REAL="${REAL:-$T/real_picks.bin}" REAL_Q4="${REAL_Q4:-$T/real_picks_q4.bin}"
rm -f case.* bad_*
if [ "$KIND" = exact ]; then
  $CC -c "$K/src/banz_list_route_i32.c" -o list_route.o
  size -A list_route.o | grep -E "^\.text" || true
  for f in $(./test_list_route); do for s in 1 2 3 4 5; do echo "$f $s"; done; done |
    xargs -P "${JOBS:-8}" -L 1 sh -c './test_list_route "$SIM" list_route.o $0 $1 "${ROUTINGS:-250}" "$REAL" "$REAL_Q4" > case.$0.s$1 2>&1 || true'
  cat case.* | grep -E "^case|VIOLATION|terminate|abort|DIFFERENT|first difference" | sort
  cat case.* | grep -E "^(cycles|cycles_host|errors) " | sort
  cat case.* | awk '/^case/ && $5 != "planted" {n += $7} END {print "routings", n}'
  sim_verdict "list_route exact" all
  exit
fi
plant() {  # <name> <sed expression>: the kernel with one fault, compiled; refuses a sed that changed nothing
  sed -e "s#\.\./common/#$K/common/#" -e "$2" "$K/src/banz_list_route_i32.c" > "bad_$1.c"
  if cmp -s "$K/src/banz_list_route_i32.c" "bad_$1.c"; then echo "$1: the fault was not planted" > "bad_$1.txt"; return; fi
  $CC -c "bad_$1.c" -o "bad_$1.o"
}
detect() {  # <name>: some routing must differ; stops at the first family that sees it; verdict in bad_<name>.txt
  [ -f "bad_$1.o" ] || return 0
  for f in faults uniform short_step one_expert host_ds; do
    ./test_list_route "$SIM" "bad_$1.o" $f 9 "${ROUTINGS:-60}" "$REAL" "$REAL_Q4" >> "bad_$1.log" 2>&1 || true
    if grep -q "DIFFERENT" "bad_$1.log"; then echo "$1: found ($f)" > "bad_$1.txt"; return 0; fi
  done
  echo "$1: MISSED" > "bad_$1.txt"
}
host_plant() {  # <1|2> <family>: the host side expectation one place off (1 a job, 2 a slot row) must differ
  LR_HOST_PLANT=$1 ./test_list_route "$SIM" list_route.o "$2" 9 "${HOST_ROUTINGS:-40}" "$REAL" "$REAL_Q4" \
    > "host_plant_$1_$2.log" 2>&1 || true
  if grep -q "DIFFERENT" "host_plant_$1_$2.log"; then echo "host_plant_$1 $2: found"; else echo "host_plant_$1 $2: MISSED"; fi \
    > "bad_host_$1_$2.txt"
}
plant nan_passes "s/(wb & LR_EXP_MASK) == LR_EXP_MASK/(wb \& LR_EXP_MASK) == 0x12345678/"
plant id_unchecked "s/stride, n_local) >= n_experts) {/stride, n_local) >= n_experts + 0x40000000) {/"
plant largest_m "s/while (v < nv \&\& g_var\[5 \* v\] < c) ++v;/v = nv - 1;/"
plant tok_row_off "s/v_i32_sel_eq_i32_b(lane, lane, r, r)/v_i32_sel_eq_i32_b(lane, lane, r + 1, r + 1)/"
plant no_pad "s/const int64 none = -1;/const int64 none = 0;/"
plant over_dropped "s/over += v == nv;/over += 0;/"
plant order_one_slot "s/(n >> 1), 0, 0, 0, 0}, list), low | (j << 16)/0, 0, 0, 0, 0}, list), low | (j << 16)/"
plant slot_row_base "s/k, first + q, line)/k, first + q + 1, line)/"
plant list_unchecked "s/lr_dim(list, 0) >= LR_ORDER_AT + ((n_jobs + 1) >> 1)/lr_dim(list, 0) >= 1/"
plant step_rows_ignored "s/if (lr_read_picks(ids, live,/if (lr_read_picks(ids, rows,/"
$CC -c "$K/src/banz_list_route_i32.c" -o list_route.o
for p in nan_passes id_unchecked largest_m tok_row_off no_pad over_dropped order_one_slot slot_row_base \
         list_unchecked step_rows_ignored; do detect "$p" & done
for hp in 1 2; do for f in host_ds host_q4; do host_plant "$hp" "$f" & done; done
wait
cat bad_*.txt
! grep -q "MISSED\|not planted" bad_*.txt
