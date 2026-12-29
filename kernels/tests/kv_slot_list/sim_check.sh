#!/usr/bin/env bash
# The vector key list of the decode attention in the vendor TPC simulator, in the current folder (CTest runs it as
# kv_slot_list_sim_*): banz_kv_slot_list_i32 against the live scalar banz_dsv4_dd_kv_keylist and the plain contract, every
# case of test_kv_slot_list (1 to 96 rows, rings of 128 and 136, pages of 64 and 128 rows, holes, idle rows, lists cut at
# K, dense rows, odd windows and pages), seeds 0 and 1, every case its own process, JOBS side by side. No card.
# sim_check.sh [equal|control]   equal: every case EQUAL, the kernel holds no scalar global store and no cache flush, and its
#   squeeze counters are set only before its first loop (the simulator runs a reset in order, a card does not: see counters_once);
#   control: each fault of FAULTS, planted into a copy of the source, must make its case differ
set -euo pipefail
KIND="${1:-equal}"
case "$KIND" in equal | control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; NEW=banz_kv_slot_list_i32
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "kv_slot_list $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv4_dd_kv_keylist.c" -o live.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_kv_slot_list "$T/test_kv_slot_list.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -rf case.* bad
# case | what | sed expression
FAULTS='r6_g136_p64_live|ring one row off|s/qr - back/qr - back - 1/
r6_g128_p64_mixed|window past the position|s/v_i32_sel_leq_i32_b(e, w.q_pos, keep, 0)/keep + 0/
past_rows|pick past the kept rows|s/v_i32_sel_less_i32_b(e, w.len, e, -1)/e + 0/
cut_list|no cut at K|s/w.cut = .*;/w.cut = 0;/
r12_g136_p128_holes|page past the pool|s/v_i32_sel_less_i32_b(page, w.pages, 1, 0)/1/
table_65|block past the table|s/v_i32_sel_less_i32_b(blk, w.blocks, blk, -1)/blk + 0/
r24_g128_p64_holes|one pad short|s/const int64 left = w.K - n;/const int64 left = w.K - n - 1;/
spare_columns_rows|spare columns left out of the stream|s/gap = done \* (cols - K)/gap = done * 0 * K/
r90_g128_p64_mixed|a row starts at its own line|s/int5 at = {0, first, 0, 0, 0};/int5 at = {0, first + done, 0, 0, 0};/'
plant() {  # <case> <what> <fault>
  local d="bad/$1"; mkdir -p "$d"
  sed -e "$3" "$K/src/$NEW.c" > "$d/$NEW.c"
  if cmp -s "$K/src/$NEW.c" "$d/$NEW.c"; then echo "NOT PLANTED $2" > "case.$1"; return; fi
  $CC -Wno-unused -c "$d/$NEW.c" -o "$d/new.o" && ./test_kv_slot_list "$SIM" live.o "$d/new.o" "$1" 0 > "case.$1" 2>&1 || true
}
if [ "$KIND" = control ]; then
  while IFS='|' read -r c what fault; do plant "$c" "$what" "$fault" & done <<< "$FAULTS"
  wait
  cat case.*
  [ "$(cat case.* | grep -c "^case .* DIFF$")" -eq "$(wc -l <<< "$FAULTS")" ]; exit
fi
$CC -c "$K/src/$NEW.c" -o new.o
$CC -S "$K/src/$NEW.c" -o new.s
if grep -nE "^[^/]*\b(st_g|cache_flush)\b" new.s; then echo "$NEW stores through the scalar cache"; exit 1; fi
counters_once new.s
for s in ${SEEDS:-0 1}; do for c in $(./test_kv_slot_list | grep -E "${FILTER:-.}"); do echo "$s $c"; done; done > lines.txt
xargs -P "${JOBS:-8}" -L 1 sh -c './test_kv_slot_list "$SIM" live.o new.o $1 $0 > case.$1.s$0 2>&1 || true' < lines.txt
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
SIM_RAN=$(wc -l < lines.txt)
sim_verdict "kv_slot_list $KIND" all
