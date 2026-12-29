#!/usr/bin/env bash
# The norm and gate forms of a dense gated model (test_norm_forms.cpp) in the vendor TPC simulator, in the current
# folder (CTest runs it as norm_forms_sim_*): the live kernels, unchanged, against a plain FP64 reference. No card.
# sim_check.sh [forms|control]   forms: every case EQUAL; control: a planted mix up in every case, none may be EQUAL
set -euo pipefail
KIND="${1:-forms}"
case "$KIND" in forms) FAULT="" ;; control) FAULT="fault" ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "norm_forms $KIND"
for k in rms_norm_bf16 residual_add_rms_norm_bf16 sigmoid_mul_bf16; do
  "$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -I"$K/src" -I"$K/common" -c "$K/src/$k.c" -o "$k.o"
done
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_norm_forms "$T/test_norm_forms.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM FAULT
rm -f case.*
for s in 0 1; do for c in $(./test_norm_forms); do echo "$s $c"; done; done > cases.txt
SIM_RAN=$(wc -l < cases.txt)
# shellcheck disable=SC2016
xargs -P "${JOBS:-8}" -L 1 sh -c './test_norm_forms "$SIM" . $1 $0 $FAULT > case.$1.s$0 2>&1 || true' < cases.txt
cat case.* | sort
if [ "$KIND" = control ]; then sim_verdict "norm_forms control" 0; else sim_verdict "norm_forms" all; fi
