#!/usr/bin/env bash
# The late Sinkhorn (BANZ_CORE_LATE_MIX) in the vendor TPC simulator, in the current folder (CTest runs it as
# hc_norm_split_sim_*): the norm kernel with the Sinkhorn fused in against the norm without it plus the standalone
# mhc_sinkhorn_f32, every case of test_hc_norm_split (8 to 128 rows, FP8 and BF16 forms), seeds 0 and 1, every case its
# own process, JOBS side by side. Every output byte equal. No card.
# sim_check.sh [v1|v2|control]   v1: banz_dsv4_hc_norm_q32_bf16, v2: its _v2 build (BANZ_TPC_VARIANTS); control: the
#   standalone Sinkhorn with one round fewer must differ in at least one case
# The norm rounds FP32 to BF16 toward zero (SW_RZ): NUMERICS must hold mode 1 of tpcsim_fp32_to_bf16.
set -euo pipefail
KIND="${1:-v2}"
case "$KIND" in v1) SUF="" ;; v2|control) SUF="_v2" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "hc_norm_split $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
$CC -c "$K/src/banz_dsv4_hc_norm_q32_bf16${SUF}.c" -o norm.o
$CC -c "$K/src/mhc_sinkhorn_f32.c" -o sinkhorn.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_split "$T/test_hc_norm_split.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
EXTRA=""; [ "$KIND" = control ] && EXTRA="control"
rm -f case.*
for s in 0 1; do for c in $(./test_split); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_split "$SIM" norm.o sinkhorn.o $1 $0 '"$EXTRA"' > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort > cases.txt || true
cat cases.txt
if [ "$KIND" = control ]; then sim_verdict_some_diff "hc_norm_split control"; else sim_verdict "hc_norm_split $KIND" all; fi
