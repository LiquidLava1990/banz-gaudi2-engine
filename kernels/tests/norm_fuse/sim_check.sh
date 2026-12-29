#!/usr/bin/env bash
# The fused launches of a layer with norms before and after each block (test_norm_fuse.cpp) in the vendor TPC simulator,
# in the current folder (CTest runs it as norm_fuse_sim_*): the fused kernels against the chain of live kernels they
# replace, byte for byte, and against an FP64 reference. No card.
# sim_check.sh [fused|control]   fused: every case EQUAL; control: three planted faults a case, none may be EQUAL
set -euo pipefail
KIND="${1:-fused}"
case "$KIND" in
  fused) RUNS="0:0 1:0" ;;
  control) RUNS="0:1 0:2 0:3" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "norm_fuse $KIND"
export TPC_CLANG K
KERNELS="rms_norm_bf16 residual_add_rms_norm_bf16 banz_norm_add_norm_bf16 rope_tail_bf16 banz_dsv41_kv_write_bf16
  banz_head_norm_rope_bf16 mla_dsa_attn_decode_bf16 sigmoid_mul_bf16 mla_dsa_attn_decode_gated_bf16"
# shellcheck disable=SC2016,SC2086
printf '%s\n' $KERNELS | xargs -P 4 -I{} sh -c \
  '"$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" -c "$K/src/{}.c" -o "{}.o"'
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_norm_fuse "$T/test_norm_fuse.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM
rm -f case.*
for r in $RUNS; do for c in $(./test_norm_fuse); do echo "${r%:*} ${r#*:} $c"; done; done > cases.txt
SIM_RAN=$(wc -l < cases.txt)
# shellcheck disable=SC2016
xargs -P "${JOBS:-8}" -L 1 sh -c './test_norm_fuse "$SIM" . $2 $0 $1 > case.$2.s$0.f$1 2>&1 || true' < cases.txt
cat case.* | sort
if [ "$KIND" = control ]; then sim_verdict "norm_fuse control" 0; else sim_verdict "norm_fuse" all; fi
