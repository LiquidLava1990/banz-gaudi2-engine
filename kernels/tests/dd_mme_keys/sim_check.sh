#!/usr/bin/env bash
# BANZ_DSV41_DD_MME_ATTN key proof in the vendor TPC simulator, in the current folder (run.sh starts a container with
# it; CTest runs it as dd_mme_keys_sim_*): the matrix path's key list and gather (banz_dsv4_dd_kv_keylist, then
# banz_dsv4_kv_gather_bf16 or _fp4, launches made by banz/core/attention/dd_mme_attn.hpp) must read exactly the keys of
# the sink kernel (mla_dsa_attn_decode_sink_lean_bf16 on BF16 pages, mla_dsa_attn_decode_sink_fp4 or its lean build on 4-bit pages) for
# every row of the 6, 8, 24 and 48 row buckets. No card, no devices. Every case is its own process; JOBS side by side.
# sim_check.sh [bf16|fp4|lean_fp4|control]   bf16, fp4, lean_fp4: every case EQUAL; control: BF16 lists whose ring part has holes (a
# list the host never writes) must differ, so the check can see a single key read differently
set -euo pipefail
KIND="${1:-bf16}"
case "$KIND" in
  bf16) FMT=bf16; CTL=""; SINK=mla_dsa_attn_decode_sink_lean_bf16 ;;
  fp4) FMT=fp4; CTL=""; SINK=mla_dsa_attn_decode_sink_fp4 ;;
  lean_fp4) FMT=fp4; CTL=""; SINK=mla_dsa_attn_decode_sink_lean_fp4 ;;
  control) FMT=bf16; CTL=control; SINK=mla_dsa_attn_decode_sink_lean_bf16 ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; S="$(cd "$K/.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "dd_mme_keys $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common -I$K/../tpc_kernels"
$CC -c "$K/src/$SINK.c" -o sink.o
$CC -c "$K/src/banz_dsv4_dd_kv_keylist.c" -o keylist.o
$CC -c "$K/src/banz_dsv4_kv_gather_$FMT.c" -o gather.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$S/engine/include" -I"$S/tools" \
  -I"$S/addons/dsv41/include" -I"$S/addons/dsv41/runner" \
  -o test_dd_mme_keys "$T/test_dd_mme_keys.cpp" -ldl -pthread
export LD_LIBRARY_PATH="$NUMERICS" SIM FMT CTL
rm -f case.*
./test_dd_mme_keys | xargs -P "${JOBS:-8}" -I{} sh -c \
  './test_dd_mme_keys "$SIM" sink.o keylist.o gather.o "$FMT" {} $CTL > case.{} 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
if [ -z "$CTL" ]; then sim_verdict "dd_mme_keys $KIND" all; else sim_verdict_some_diff "dd_mme_keys control"; fi
