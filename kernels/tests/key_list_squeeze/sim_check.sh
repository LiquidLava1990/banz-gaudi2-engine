#!/usr/bin/env bash
# The key list emits in the vendor TPC simulator, in the current folder (CTest runs it as key_list_squeeze_sim_*):
# banz_key_list_squeeze_i32 and banz_key_list_emit_i32 (v2) against banz_dsv41_idx_emit_i32 on one selection, every case of
# test_key_list_squeeze (layers r2, r1, cs, cl; 300 to 1,048,576 tokens; 1 to 96 rows in the card's boxes; ties, cuts at the
# budget and at the list's end, missing blocks, idle rows, lists off the 64 grid), seeds 0 and 1, every case its own process,
# JOBS side by side. The selection is made on the host (../idx_pick/select_ref.hpp), so a case simulates the emits only.
# sim_check.sh [equal|select|control] [build | <shard> <of>]
#   equal: every case EQUAL; the new kernel's code holds no scalar store to global memory and no cache flush, sets its squeeze
#     counter only before its first loop and store (counters_once), and fits one bulk code load (32 KiB)
#   select: the host's selection against banz_dsv41_idx_select_bf16 itself, cases of 1 and 2 rows up to 40,960 tokens
#   control: each fault of FAULTS, planted into a copy of its source, must make its case differ
set -euo pipefail
KIND="${1:-equal}"
case "$KIND" in equal | select | control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with the kernels and the test: the build entry's, else this one
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
OLD=banz_dsv41_idx_emit_i32 V2=banz_key_list_emit_i32 NEW=banz_key_list_squeeze_i32
build_test() {  # [<folder of the test's sources> <program>]
  g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o "${2:-test_key_list_squeeze}" \
    "${1:-$K/tests}/key_list_squeeze/test_key_list_squeeze.cpp" -ldl
}
machine_code() {  # the new kernel's assembly and size
  $CC -S "$K/src/$NEW.c" -o new.s
  ! grep -nE "^[^/]*\b(st_g|cache_flush)\b" new.s || { echo "$NEW stores through the scalar cache"; return 1; }
  counters_once new.s || return 1
  objcopy -I elf32-little -O binary --only-section=.text new.o new.txt
  [ "$(stat -c %s new.txt)" -le 32768 ] || { echo "$NEW: $(stat -c %s new.txt) B, over one code load"; return 1; }
}
build_kernels() {
  $CC -c "$K/src/$OLD.c" -o old.o & $CC -c "$K/src/$V2.c" -o v2.o & $CC -c "$K/src/$NEW.c" -o new.o &
  $CC -c "$K/src/banz_dsv41_idx_select_bf16.c" -o select.o & wait
  machine_code
}
case_lines() {
  local s c select=""; [ "$KIND" != select ] || select=select
  for s in ${SEEDS:-0 1}; do for c in $("$B/test_key_list_squeeze" $select | grep -E "${FILTER:-.}"); do echo "$s $c"; done; done
}
# case | file | what | sed expression
FAULTS="r2_4096_2_ties|$NEW|budget one short|s/w.m = kq_word(0, row, meta);/w.m = kq_word(0, row, meta) - 1;/
r1_40960_1_ties|$NEW|equal slots of the batches before not counted|s/left = limit - w.seen,/left = limit + 0 * w.seen,/
r2_14336_12_ties|$NEW|second batch of a pair not told of the first|s/more = left - lane_sum(na);/more = left;/
r2_4096_1_ties|$NEW|groups before a word not counted|s/return left - above -/return left -/
r2_14336_48_ties|$NEW|a word's prefix four bits short|s/kq_fits(word, 0xF, left)/0/
r2_900_3_room|$NEW|no cut at the list's end|s/w.cut = K > w.room;/w.cut = 0;/
cl_1100_2_hole|$NEW|missing block taken for a block|s/v_i32_sel_less_i32_b(b0, 0, w.C, \(.*\));  /\1;  /
cl_300_1_norm|$NEW|position past C kept|s/v_i32_sel_less_i32_b(p0, w.C, p0 + w.voff, -1)/p0 + w.voff/
r2_300_1_norm|$NEW|tail one short|s/w.room - lane_sum(tally)/w.room - 1 - lane_sum(tally)/
r2_14336_48_norm|$NEW|window entries left out of the stream|s/^    kq_same(w, row, entry0, list);$//
r2_14336_96_idle|$NEW|idle row left out of the stream|s/for (; next < row; ++next) kq_same/for (; next < row; ++next) if (0) kq_same/
r2_900_50_off|$NEW|window rounded to whole vectors|s/v_i32_cmp_less_b(lid, n - i)/v_i32_cmp_less_b(lid, 64)/
cs_40960_1_norm|$NEW|second half of a batch's blocks from the first|s/lane_pick(dual + 4)/lane_pick(dual)/
r2_4096_1_norm|$NEW|upper lanes of the words not read|s/word = word ^ (uchar256)4;/word = word ^ (uchar256)0;/
r1_300_1_norm|$NEW|stale batch behind the last one|s/b + 1 < w.batches/1/
r2_4096_6_cut|$V2|v2: budget one short|s/kl_st\[1\] = kl_ld(meta, 0, row);/kl_st[1] = kl_ld(meta, 0, row) - 1;/"
plant() {  # <case> <kernel> <what> <fault>: one fault in a copy of the sources, its case run
  local d n="$1.${3//[^a-z0-9]/_}"; d="bad/$n"; mkdir -p "$d"
  cp "$K/src/$2.c" "$K"/common/banz_key_list_emit.h "$d/"; sed -i -e "$4" "$d"/*.[ch]
  if cmp -s "$K/src/$2.c" "$d/$2.c" && cmp -s "$K/common/banz_key_list_emit.h" "$d/banz_key_list_emit.h"; then
    echo "NOT PLANTED $3" > "case.$n"; return
  fi
  # shellcheck disable=SC2086
  $TPC_CLANG -march=gaudi2 -O2 -I"$d" -I"$K/src" -I"$K/common" -c "$d/$2.c" -o "$d/bad.o"
  local v2=v2.o new=new.o; if [ "$2" = "$V2" ]; then v2="$d/bad.o"; else new="$d/bad.o"; fi
  ./test_key_list_squeeze "$SIM" "$1" 0 old.o "$v2" "$new" > "case.$n" 2>&1 || true
}
plant_select() {  # the host selection with -0 below +0: its check must see it
  mkdir -p bad/tests; cp -r "$K/tests/idx_pick" "$K/tests/key_list_squeeze" "$K"/tests/*.hpp "$K/tests/flash_rows4" bad/tests/
  sed -i 's/return (v \& 0x8000) != 0 ? -mag : mag;/return (v \& 0x8000) != 0 ? -mag - 1 : mag;/' bad/tests/idx_pick/select_ref.hpp
  ! cmp -s "$K/tests/idx_pick/select_ref.hpp" bad/tests/idx_pick/select_ref.hpp || { echo "NOT PLANTED zeros" > case.zeros; return; }
  build_test bad/tests bad/test_zeros
  ./bad/test_zeros select "$SIM" r2_300_1_edge 0 select.o > case.zeros 2>&1 || true
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "key_list_squeeze $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_test & build_kernels; wait $!; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -rf case.* bad
if [ "$KIND" = control ]; then
  while IFS='|' read -r c file what fault; do plant "$c" "$file" "$what" "$fault" & done <<< "$FAULTS"
  plant_select & wait
  cat case.*
  [ "$(cat case.* | grep -c "^case .* DIFF$")" -eq "$(($(wc -l <<< "$FAULTS") + 1))" ]; exit
fi
if [ "$KIND" = select ]; then run="select \"\$SIM\" \$1 \$0 \"$B/select.o\""; else run="\"\$SIM\" \$1 \$0 \"$B/old.o\" \"$B/v2.o\" \"$B/new.o\""; fi
sim_run_cases "\"$B/test_key_list_squeeze\" $run > case.\$1.s\$0 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
grep -v " EQUAL$" cases.txt | head -20 || true
sim_verdict "key_list_squeeze $KIND" all
