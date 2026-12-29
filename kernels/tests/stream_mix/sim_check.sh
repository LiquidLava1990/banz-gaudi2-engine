#!/usr/bin/env bash
# The two stream kernels in the vendor TPC simulator against the one vector kernels they replace, in the current
# folder. No card, no devices. Runs inside the build image (run.sh starts one; CTest runs it in the build container).
# sim_check.sh gated_mean|add_norm   every output value must be EQUAL; prints bundles a box, reference -> candidate
# sim_check.sh control               candidates with one planted fault each: every one must be found
# NUMERICS: folder with the simulator's numerics library (libtpc_numerics.so). Without it, tpc-clang or the simulator
# library it prints "STREAM_MIX_SIM SKIPPED: <reason>" and exits 77 (CTest: skipped).
set -euo pipefail
KIND="${1:-}"
case "$KIND" in gated_mean | add_norm | control) ;; *) echo "usage: sim_check.sh gated_mean|add_norm|control" >&2; exit 2 ;; esac
K="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
T=$K/tests/stream_mix; GM=banz_gated_mean4_x2_bf16.c; AN=banz_stream_add_norm_x2_bf16.c
TPC_CLANG=/opt/habanalabs/bin/tpc-clang; SIM=/usr/lib/habanalabs/libtpcsim_shared.so
skip() { echo "STREAM_MIX_SIM SKIPPED: $KIND not run, $1"; exit 77; }
[ -n "${NUMERICS:-}" ] || skip "NUMERICS (BANZ_SIM_NUMERICS) is not set"
[ -f "$NUMERICS/libtpc_numerics.so" ] || skip "no libtpc_numerics.so in NUMERICS=$NUMERICS"
[ -x "$TPC_CLANG" ] || skip "no $TPC_CLANG"
[ -f "$SIM" ] || skip "no $SIM"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -Wno-unused-function -I$K/src -I$K/common"
$CC -DSIG_P2_MODE=4 -c $T/ref_gated_mean4.c -o ref_gated_mean.o
$CC -DPN_CACHE_G=1 -DPN_Y_F32=1 -c $T/ref_stream_add_norm.c -o ref_add_norm.o
g++ -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -I$K/tests/flash_rows4 -o test_stream_mix $T/test_stream_mix.cpp -ldl
export LD_LIBRARY_PATH="$NUMERICS" TSIM_FP_MODE=exact
run() { timeout 3000 ./test_stream_mix "$SIM" "ref_$1.o" "$2" "$1"; }
case "$KIND" in
gated_mean) $CC -c $K/src/$GM -o gated_mean.o; run gated_mean gated_mean.o; exit ;;
add_norm) $CC -c $K/src/$AN -o add_norm.o; run add_norm add_norm.o; exit ;;
esac
missed=0
plant() {  # <kind> <kernel file> <name> <sed expression>
  sed -e "s#\.\./common/#$K/common/#" -e "$4" "$K/src/$2" > "bad_$3.c"
  if cmp -s <(sed -e "s#\.\./common/#$K/common/#" "$K/src/$2") "bad_$3.c"; then echo "$3: the fault was not planted"; missed=1; return; fi
  $CC -c "bad_$3.c" -o "bad_$3.o"
  run "$1" "bad_$3.o" > "bad_$3.log" 2>&1 || true
  local cases; cases=$(grep -c "DIFFERENT differing [1-9]" "bad_$3.log" || true)
  if [ "$cases" -gt 0 ]; then echo "$3: found in $cases cases"; else echo "$3: MISSED ($(tail -n 1 "bad_$3.log"))"; missed=1; fi
}
plant gated_mean $GM last_digit "s/2.40222116e-01f/2.40222131e-01f/"
plant gated_mean $GM reciprocal_seed "s/0x7EF127EA/0x7EF12800/"
plant gated_mean $GM nan_lost "s/(unsigned short)0xFF80/(unsigned short)0xFFFF/"
plant gated_mean $GM sum_not_cleared "s/acc.v2 = v_f32_mov_b(0.0f, 0, acc.v2, second, 0);//"
plant add_norm $AN row_weight "s/vlm.weight\[q\]/vlm.weight[0]/"
plant add_norm $AN stream_group "s/OWN_GROUP(0, 0, 3, 0)/OWN_GROUP(0, 0, 1, 0)/"
plant add_norm $AN gain_half "s/gain\[i\].v1, gain\[i\].v2/gain[i].v1, gain[i].v1/"
exit $missed
