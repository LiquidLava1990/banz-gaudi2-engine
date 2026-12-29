#!/usr/bin/env bash
# FP4 chat pages (BANZ_DSV41_KV_QUANT=1) give back every BF16 bit of the graph's own rounding, in the vendor TPC simulator,
# in the current folder (CTest: fp4_pages_sim_*): banz_dsv4_fp4_fake_quant_bf16, then banz_dsv41_kv_write_fp4, then
# banz_dsv4_kv_gather_fp4 (latent rows) or banz_dsv41_idx_k_gather_fp4 (index keys), launched as
# tools/banz_dsv41_kv_oracle.hpp launches them on the card, over every positive BF16 block maximum. No card, no devices.
# sim_check.sh [all|control]   all: every case EQUAL; control: a flipped page byte must make each case differ.
# sim_check.sh [check|check_control]   the start check itself (banz/core/attention/kv_page_check.hpp) as a card start runs it:
#   its rows for ranks 0 to RANKS - 1 (8) over the kv sources SOURCES (layer:ratio,...), page write, gathers, comparison.
#   PAGE_ELFS=<folder>: the kernel files of a stage instead of this tree's (the preflight of a card start).
set -euo pipefail
KIND="${1:-all}"
case "$KIND" in all|control|check|check_control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "fp4_pages $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -c "$K/src/banz_dsv4_fp4_fake_quant_bf16.c" -o fq.o
$CC -c "$K/src/banz_dsv41_kv_write_fp4.c" -o write.o
$CC -c "$K/src/banz_dsv4_kv_gather_fp4.c" -o glat.o
$CC -c "$K/src/banz_dsv41_idx_k_gather_fp4.c" -o gkey.o
INC="-I$K/tests/flash_rows4 -I$K/../engine/include"
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
if [[ "$KIND" = check* ]]; then
  W=write.o; L=glat.o; G=gkey.o; PLANT=""
  if [ -n "${PAGE_ELFS:-}" ]; then
    W="$PAGE_ELFS/banz_dsv41_kv_write_fp4.o"; L="$PAGE_ELFS/banz_dsv4_kv_gather_fp4.o"; G="$PAGE_ELFS/banz_dsv41_idx_k_gather_fp4.o"
  fi
  [ "$KIND" = check ] || PLANT=control
  g++ -O2 -std=c++20 -Wall -Wextra -Werror $INC -o test_page_check "$T/test_page_check.cpp" -ldl -pthread
  export W L G PLANT SOURCES="${SOURCES:-2:2,8:2,14:2,20:1}"
  seq 0 $((${RANKS:-8} - 1)) | xargs -P "${JOBS:-8}" -I{} sh -c \
    './test_page_check "$SIM" "$W" "$L" "$G" {} "$SOURCES" $PLANT > case.{} 2>&1 || true'
  cat case.* | grep -E "^case|VIOLATION|terminate|abort|^  diff" | sort
  if [ "$KIND" = check ]; then sim_verdict "fp4_pages check" all; else sim_verdict_some_diff "fp4_pages check_control"; fi
  exit $?
fi
g++ -O2 -std=c++20 -Wall -Wextra -Werror $INC -o test_fp4_pages "$T/test_fp4_pages.cpp" -ldl -pthread
if [ "$KIND" = control ]; then printf "latent 1 0 control\nkey 1 0 control\n"; else ./test_fp4_pages; fi > cases.in
awk '{ g = ($1 == "latent") ? "glat.o" : "gkey.o"
       printf "./test_fp4_pages \"$SIM\" fq.o write.o %s %s %s %s %s > case.%04d 2>&1 || true\n", g, $1, $2, $3, $4, NR }' \
  cases.in > cmds.txt
xargs -P "${JOBS:-8}" -d '\n' -I{} sh -c '{}' < cmds.txt
cat case.* | grep -E "^case|VIOLATION|terminate|abort|^  diff" | sort
if [ "$KIND" = all ]; then sim_verdict "fp4_pages all" all; else sim_verdict_some_diff "fp4_pages control"; fi
