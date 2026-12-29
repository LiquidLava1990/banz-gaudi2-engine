#!/usr/bin/env bash
# The counting builds of the EP4 pack (BANZ_PACK_STAGE_COUNTS=1) in the vendor TPC simulator, in the current folder, built
# with the flags of their CMake lines, each against the same kernel without the counts (test_pack_counts.cpp). Seeds 1
# and 2. The text must stay under the 64 KiB load limit. No card.
# sim_check.sh [plain|kperm|control] [build | <shard> <of>]
#   plain    banz_dsv4_ep4_sram_pack_qman_counts against banz_dsv4_ep4_sram_pack_qman: every case EQUAL
#   kperm    the same for the K-permuted pack of the LU pair (EP4Q_KPERM=1): every case EQUAL
#   control  B is the build without counts: some case differs
set -euo pipefail
KIND="${1:-plain}"
case "$KIND" in
  plain) BASE=""; COUNT="-DBANZ_PACK_STAGE_COUNTS=1" ;;
  kperm) BASE="-DEP4Q_KPERM=1"; COUNT="-DBANZ_PACK_STAGE_COUNTS=1" ;;
  control) BASE=""; COUNT="" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
B="${SIM_BUILD_DIR:-.}"
build_test() {
  g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$K/tests" -I"$K/../engine/include" \
    -o test_pack_counts "$T/test_pack_counts.cpp" -ldl
}
build_kernels() {
  local cc="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common" text
  # shellcheck disable=SC2086
  $cc $BASE -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o pack_a.o
  # shellcheck disable=SC2086
  $cc $BASE $COUNT -c "$K/src/banz_dsv4_ep4_sram_pack_qman.c" -o pack_b.o
  objcopy -O binary --only-section=.text pack_b.o pack_b.text
  text=$(stat -c %s pack_b.text)
  echo "TEXT pack_counts $KIND .text=$text B (limit 65536)"
  [ "$text" -lt 65536 ] || { echo "SUMMARY pack_counts $KIND text $text B is not under 65536"; exit 1; }
}
case_lines() { local s c; for s in 1 2; do for c in $("$B/test_pack_counts"); do echo "exact $s $c"; done; done; }
if [ -n "${SIM_LIST:-}" ]; then
  [ -n "${SIM_BUILD_DIR:-}" ] || build_test
  case_lines | sim_shard_lines; exit 0
fi
sim_require "pack_counts $KIND"
if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then build_kernels; build_test; fi
[ "$SIM_PHASE" = build ] && exit 0
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
sim_run_cases "TSIM_FP_MODE=\$0 \"$B/test_pack_counts\" \"\$SIM\" \"$B/pack_a.o\" \"$B/pack_b.o\" \$2 \$1 > case.\$0.s\$1.\$2 2>&1 || true" < <(case_lines)
cat case.* | grep -E "^case|VIOLATION|terminate|abort|Abort" | sort
if [ "$KIND" = control ]; then sim_verdict_some_diff "pack_counts control"; else sim_verdict "pack_counts $KIND" all; fi
