#!/usr/bin/env bash
# The K-permuted pair of the 6 row expert loop (BANZ_DSV41_EP4_JOIN6_LU=1) in the vendor TPC simulator, in the current
# folder: banz_dsv4_ep4_join6_lu_f8 and banz_dsv4_ep4_sram_pack_qman_kperm, built with the flags of their CMake lines,
# against the live builds (test_ep4_lu.cpp). Seeds 1 and 2, exact numerics (the hash numerics scramble products, and
# the two unpacks form them in different ways). The joined text must stay under the 64 KiB load limit. No card.
# sim_check.sh [lu|control] [build | <shard> <of>]
#   lu       every case EQUAL
#   SIM_CASES=<regex>: only these cases, for a first look (the SUMMARY line counts what ran)
#   control  B is the live pair (natural order): some case differs
# The numerics library lacks SW_RZ, the SwiGLU's one round to odd convert: both SwiGLU builds take SW_RHNE there
# (EP4SW_RZ, test only), and the shared mid cases stay out (mode 2 holds no flag of this pair, checked below).
set -euo pipefail
KIND="${1:-lu}"
case "$KIND" in
  lu) JOIN_DEFS="-DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=1 -DSLUT_LU=1 -DEP4SW_KPERM=1"; PACK_DEFS="-DEP4Q_KPERM=1" ;;
  control) JOIN_DEFS=""; PACK_DEFS="" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"
build_test() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_ep4_lu "$T/test_ep4_lu.cpp" -ldl; }
build_side_by_side() {  # <command>...
  local command job jobs_now=()
  for command in "$@"; do $command & jobs_now+=($!); done
  for job in "${jobs_now[@]}"; do wait "$job" || { echo "SUMMARY ep4_lu $KIND: a kernel did not compile"; exit 1; }; done
}
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common" text
  # shellcheck disable=SC2086
  build_side_by_side \
    "$cc -DEP4SW_RZ=SW_RHNE -c $K/src/banz_dsv4_ep4_join6_f8.c -o join_a.o" \
    "$cc -DEP4SW_RZ=SW_RHNE $JOIN_DEFS -c $K/src/banz_dsv4_ep4_join6_f8.c -o join_b.o" \
    "$cc $JOIN_DEFS -c $K/src/banz_dsv4_ep4_join6_f8.c -o join_ship.o"
  build_side_by_side "$cc -c $K/src/banz_dsv4_ep4_sram_pack_qman.c -o pack_a.o" \
    "$cc $PACK_DEFS -c $K/src/banz_dsv4_ep4_sram_pack_qman.c -o pack_b.o"
  objcopy -O binary --only-section=.text join_ship.o join_ship.text
  text=$(stat -c %s join_ship.text)
  echo "TEXT ep4_lu $KIND .text=$text B (limit 65536)"
  [ "$text" -lt 65536 ] || { echo "SUMMARY ep4_lu $KIND text $text B is not under 65536"; exit 1; }
}
case_lines() { local s c; for s in 1 2; do for c in $("$B/test_ep4_lu" | grep -v "^mid_" | grep -E "${SIM_CASES:-.}"); do echo "exact $s $c"; done; done; }
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "ep4_lu $KIND"
! grep -nE "SLUT_|EP4SW_" "$K/src/banz_dsv4_shared_mid_f8.c" ||
  { echo "SUMMARY ep4_lu $KIND: a flag of the pair reaches the shared mid; run its cases too"; exit 1; }
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "TSIM_FP_MODE=\$0 \"$B/test_ep4_lu\" \"\$SIM\" \"$B/join_a.o\" \"$B/join_b.o\" \"$B/pack_a.o\" \"$B/pack_b.o\" \$2 \$1 > case.\$0.s\$1.\$2 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort|Abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "ep4_lu control"; else sim_verdict "ep4_lu $KIND" all; fi
