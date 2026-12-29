#!/usr/bin/env bash
# The two stream kernels in the vendor TPC simulator, in a fresh build image (sim_check.sh does the work; CTest runs
# the same script as stream_mix_sim_*). No card, no devices.
# run.sh gated_mean|add_norm     every output value must be EQUAL; prints bundles a box, reference -> candidate
# run.sh control                 candidates with one planted fault each: every one must be found
# NUMERICS: folder with the simulator's numerics library. OUT: work folder. CORES: cpus of the container.
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
IMG="${IMG:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
: "${NUMERICS:?folder with the simulator numerics library}" "${OUT:?work folder}"
KIND="${1:-}"
case "$KIND" in gated_mean | add_norm | control) ;; *) echo "usage: run.sh gated_mean|add_norm|control" >&2; exit 2 ;; esac
mkdir -p "$OUT"
nice -n 19 docker run --rm --name "${NAME:-banz-stream-mix-sim-$$}" --network none --cpuset-cpus="${CORES:-122-139}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e NUMERICS=/numerics -v "$SRC:/src:ro" -v "$OUT:/out" \
  -v "$NUMERICS:/numerics:ro" -w /out --entrypoint /bin/bash "$IMG" /src/kernels/tests/stream_mix/sim_check.sh "$KIND"
