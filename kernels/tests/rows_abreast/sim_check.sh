#!/usr/bin/env bash
# Kernels with several independent chains in flight against the live builds of the same sources, in the vendor TPC
# simulator, in the current folder (test_rows_abreast.cpp): the router with four rows abreast and the shared expert's act
# with two chunks abreast, and the expert combine with four chunks of the four card sum, all read through
# BANZ_TPC_VARIANTS. Seeds 0 and 1. No card.
# sim_check.sh [route|act|comb|route_control|act_control|comb_control] [build | <shard> <of>]
#   route, act, comb    every output byte EQUAL; the control builds a planted fault and must differ in some case
# The numerics library lacks SW_RZ, the act's one round to odd convert: both of its builds take SW_RHNE there (SMF_RZ,
# test only). The shipped files keep SW_RZ in the same place of the same source.
set -euo pipefail
KIND="${1:-route}"
case "$KIND" in
  route) SRC=banz_dsv4_router_f32; DEFS="-DRT_ROWS4=1" ;;
  route_control) SRC=banz_dsv4_router_f32; DEFS="-DRT_ROWS4=1 -DRT_ROWS4_CTL=1" ;;
  act) SRC=banz_dsv4_shared_mid_f8; DEFS="-DSMF_PAIR=1" ;;
  act_control) SRC=banz_dsv4_shared_mid_f8; DEFS="-DSMF_PAIR=1 -DSMF_PAIR_CTL=1" ;;
  comb) SRC=banz_dsv4_moe_combine_f32; DEFS="-DCB_RX4=1" ;;
  comb_control) SRC=banz_dsv4_moe_combine_f32; DEFS="-DCB_RX4=1 -DCB_RX4_CTL=1" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"
build_test() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_rows_abreast "$T/test_rows_abreast.cpp" -ldl; }
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -DSMF_RZ=SW_RHNE -I$K/src -I$K/common" text
  $cc -c "$K/src/$SRC.c" -o live.o
  # shellcheck disable=SC2086
  $cc $DEFS -c "$K/src/$SRC.c" -o new.o
  objcopy -O binary --only-section=.text new.o new.text
  text=$(stat -c %s new.text)
  echo "TEXT rows_abreast $KIND .text=$text B (limit 65536)"
  [ "$text" -lt 65536 ] || { echo "SUMMARY rows_abreast $KIND text $text B is not under 65536"; exit 1; }
}
case_lines() {  # "<seed> <case>" of the whole check; SIM_CASES=<regex> takes only these, for a first look
  local s c
  for s in 0 1; do
    for c in $("$B/test_rows_abreast" | grep "^${KIND%_control}_" | grep -E "${SIM_CASES:-.}"); do echo "$s $c"; done
  done
}
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "rows_abreast $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "\"$B/test_rows_abreast\" \"\$SIM\" \"$B/live.o\" \"$B/new.o\" \$1 \$0 > case.\$1.s\$0 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
if [[ "$KIND" = *_control ]]; then sim_verdict_some_diff "rows_abreast $KIND"; else sim_verdict "rows_abreast $KIND" all; fi
