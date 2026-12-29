#!/usr/bin/env bash
# Common gather attention kernels in the vendor TPC simulator. No card, no devices.
# run.sh <case regex> [gather|block|control] [modes, default exact]
#   gather   every output byte against banz_qwen4_splitkv_int4_bf16 (EXACT)
#   control  gather with another row's K scale: must print MISMATCH
#   block    error against a double precision result, at most twice the reference's (CLOSE)
# A case that takes more bundles than the reference on its worst core says so.
# NUMERICS: folder with the simulator's numerics library. OUT: work folder. CORES: cpus of the container.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
IMG="${IMG:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
: "${NUMERICS:?folder with the simulator numerics library}" "${OUT:?work folder}"
KIND="${2:-gather}"
case "$KIND" in gather | control) WAY="" ;; block) WAY=close ;; *) echo "unknown kernel $KIND" >&2; exit 2 ;; esac
mkdir -p "$OUT"
nice -n 19 docker run --rm --name "${NAME:-banz-attn-gather-sim-$$}" --cpuset-cpus="${CORES:-122-139}" --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e FILT="$1" -e KIND="$KIND" -e WAY="$WAY" -e MODES="${3:-exact}" -v "$SRC:/src:ro" -v "$OUT:/out" \
  -v "$NUMERICS:/numerics:ro" -w /out --entrypoint /bin/bash "$IMG" -c '
set -euo pipefail
K=/src/kernels; T=$K/tests/attn_gather
CC="/opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Wno-unused-function -I$K/src -I$K/common -I/src/tpc_kernels"
$CC -c $K/src/banz_qwen4_splitkv_int4_bf16.c -o ref.o
$CC -c $K/src/banz_attn_gather_int4_bf16.c -o gather.o
$CC -DATTN_GATHER_CONTROL=1 -c $K/src/banz_attn_gather_int4_bf16.c -o control.o
$CC -c $K/src/banz_attn_gather_block_int4_bf16.c -o block.o
$CC -c $T/block_parts.c -o block_parts.o
g++ -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -I$K/tests/flash_rows4 -o test_gather $T/test_gather.cpp -ldl
g++ -O2 -std=c++17 -Wall -Wextra -I$K/tests/flash_rows4 -o test_parts $T/test_parts.cpp -ldl
export LD_LIBRARY_PATH=/numerics SIM=/usr/lib/habanalabs/libtpcsim_shared.so
[ "$KIND" != block ] || timeout 600 ./test_parts $SIM block_parts.o | tail -n 1
one() { TSIM_FP_MODE=$1 timeout 3000 ./test_gather $SIM ref.o "$KIND.o" "$2" $WAY > "$KIND.$1.$2.log" 2>&1 || true; }
export -f one; export KIND WAY
rm -f "$KIND".*.log
slower() { awk -F"[= ]+" "/^  A: tpc_max/{a=\$4} /^  B: tpc_max/{if (\$4 > a) s=1} END{if (s) printf \" SLOWER THAN THE REFERENCE\"}" "$1"; }
{ grep -oE "\"(b[0-9]+_[a-z0-9_]+)\"" $T/test_gather.cpp | tr -d "\"" | grep -v b8_sparse_lin_junk
  for g in 8 4 2 1; do for s in _b1_s24 _b4_s6_zeros _b4_junk_direct _b3_dense; do echo "layout_1x$g$s"; done; done
  for g in 8 4 2; do for s in far sharp even inf; do echo "${s}_1x$g"; done; done; } > names
for m in $MODES; do grep -E "$FILT" names | sed "s/^/$m /"; done | xargs -P 12 -L 1 bash -c '"'"'one "$0" "$1"'"'"'
for f in "$KIND".*.log; do
  v=$(grep -oE "EXACT|MISMATCH|CLOSE|FAR" "$f" | sort | uniq -c | tr "\n" " ")
  echo "${f%.log}: ${v:-NO RESULT $(tail -n 1 "$f" | cut -c1-120)} $(grep -oE "[AB]: tpc_max=[0-9]+" "$f" | tr "\n" " ")$(grep -oE "A 0.* B .*" "$f" | head -n 1)$(slower "$f")"
done'
