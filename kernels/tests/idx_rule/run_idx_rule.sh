#!/usr/bin/env bash
# Builds banz_qwen4_idx_rule_bf16 and compares it with the model's own indexer code in the vendor simulator. No card, no network.
# usage: run_idx_rule.sh <source tree> <folder with transformers> <folder of live kernels> [STUB=1: a kernel that writes nothing]
set -euo pipefail
SRC="$(cd "$1" && pwd)"
nice -n 19 docker run --rm --name "speed4-q4long-idxsim" --network none --cpuset-cpus=122-139 --entrypoint /bin/bash -e STUB="${STUB:-0}" \
  -v "$SRC:/src" -v "$2:/pylib:ro" -v "$3:/live:ro" \
  vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest -c '
set -euo pipefail
export PATH=/opt/habanalabs/bin:$PATH
SIM=$(find / -name libtpcsim_shared.so -not -path "/proc/*" 2>/dev/null | head -1)
mkdir -p /ref /out && cd /out
for f in /pylib/*; do case "${f##*/}" in kernels*|regex*|numpy*|torch*) ;; *) ln -s "$f" /ref/;; esac; done
python3 -B -s /src/kernels/tests/idx_rule/make_reference.py /ref /out </dev/null 2>&1 | grep reference
K=/src/kernels/src/banz_qwen4_idx_rule_bf16.c
if [ "$STUB" = 1 ]; then sed "s/row < last; ++row/row < 0 \&\& row < last; ++row/" $K > stub.c; K=stub.c; fi
tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -c $K -o new.o
tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Wno-unused-function -I/src/kernels/common -I/src/kernels/src -c /src/kernels/src/banz_qwen4_idx_rule_pick_f32.c -o pick.o
size -A new.o pick.o | grep -E "^\.text"
cp /numerics/* . 2>/dev/null || true
g++ -O2 -std=c++17 -Wall -Wextra -I/src/kernels/tests/flash_rows4 -o t /src/kernels/tests/idx_rule/test_idx_rule.cpp -ldl
export LD_LIBRARY_PATH=/src/numerics
./t "$SIM" new.o /live/${IDX_LIVE:-banz_qwen4_qsa_sparse_idx_pipe_bf16.o} /out pick.o'
