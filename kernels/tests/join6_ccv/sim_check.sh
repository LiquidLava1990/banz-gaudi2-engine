#!/usr/bin/env bash
# The join6 variant banz_dsv4_ep4_join6_ccv_f8 (BANZ_TPC_VARIANTS=banz_dsv4_ep4_join6_f8:banz_dsv4_ep4_join6_ccv_f8) in
# the vendor TPC simulator, in the current folder (CTest runs it as join6_ccv_sim_*): join6 built with
# SLUT_CC_AHEAD=1 and SLUT_CC_VEC=1, as CMake's banz_decode_variant line builds it, against the live join6, all three
# modes, seeds 1 and 2, exact, hash1 and hash2 numerics, every case its own process, JOBS side by side. Its .text must
# stay under the 64 KiB load limit. No card, no devices.
# sim_check.sh [ccv|control] [build | <shard> <of>]
#   ccv      every case EQUAL
#   control  B built with SLUT_CC_VEC=2 (column code computed from the column number, wrong bytes): some case differs
#   shard i of n: every n-th case line (sim_common.sh); build: compile into this folder and stop (the CTest build entry)
set -euo pipefail
KIND="${1:-ccv}"
case "$KIND" in
  ccv) DEFS="-DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=1" ;;
  control) DEFS="-DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=2" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
# shellcheck source=slut_guard.sh
. "$T/slut_guard.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"   # the folder with a.o, b.o and test_join6_ccv: the build entry's, else this one
build_test() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_join6_ccv "$T/test_join6_ccv.cpp" -ldl; }
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common" text
  $cc -c "$K/src/banz_dsv4_ep4_join6_f8.c" -o a.o
  # shellcheck disable=SC2086
  $cc $DEFS -c "$K/src/banz_dsv4_ep4_join6_f8.c" -o b.o
  objcopy -O binary --only-section=.text b.o b.text
  text=$(stat -c %s b.text)
  echo "TEXT join6_ccv $KIND .text=$text B (limit 65536)"
  [ "$text" -lt 65536 ] || { echo "SUMMARY join6_ccv $KIND text $text B is not under 65536"; exit 1; }
}
case_lines() {  # "<mode> <seed> <case>" of the whole check: mode 0 codes cases only, see below
  local m s c
  for m in exact hash1 hash2; do for s in 1 2; do for c in $("$B/test_join6_ccv" | grep "^deq_"); do echo "$m $s $c"; done; done; done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "join6_ccv $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
# Mode 0 cases only: the flags act in the unpack alone; modes 1 and 2 need rounding modes this numerics library
# lacks (their code holds no SLUT_ name, comments aside, checked below; the build entry first tests the guard itself).
[ "$SIM_PHASE" != build ] || bash "$T/test_slut_guard.sh"
slut_free "$K/src/banz_dsv4_ep4_sram_swiglu_f8.c" "$K/src/banz_dsv4_shared_mid_f8.c" ||
  { echo "SUMMARY join6_ccv $KIND: a SLUT_ flag reaches mode 1 or 2; run their cases too"; exit 1; }
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "TSIM_FP_MODE=\$0 \"$B/test_join6_ccv\" \"\$SIM\" \"$B/a.o\" \"$B/b.o\" \$2 \$1 > case.\$0.s\$1.\$2 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort|Abort" | sort
GOT_LINES=$(cat case.* | grep -c "^case" || true)
[ "$GOT_LINES" -eq "$SIM_RAN" ] || { echo "SUMMARY join6_ccv $KIND: $GOT_LINES case lines of $SIM_RAN"; exit 1; }
if [ "$KIND" = control ]; then sim_verdict_some_diff "join6_ccv control"; else sim_verdict "join6_ccv $KIND" all; fi
