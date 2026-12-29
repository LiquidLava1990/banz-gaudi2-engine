#!/usr/bin/env bash
# A kernel simulator check (kernels/tests/<check>/sim_check.sh) in a fresh build image. No card, no devices.
# sim_run.sh <check> [kind]   NUMERICS: folder with the simulator's numerics library. OUT: work folder.
# CORES: cpus of the container. JOBS: cases side by side. PAGE_ELFS: kernel folder of a stage for a check that takes one.
set -euo pipefail
CHECK="${1:?usage: sim_run.sh <check> [kind]}"; shift
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMG="${IMG:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
: "${NUMERICS:?folder with the simulator numerics library}" "${OUT:?work folder}"
[ -f "$SRC/kernels/tests/$CHECK/sim_check.sh" ] || { echo "no kernels/tests/$CHECK/sim_check.sh" >&2; exit 2; }
mkdir -p "$OUT"
STAGE=(); [ -z "${PAGE_ELFS:-}" ] || STAGE=(-v "$PAGE_ELFS:/page_elfs:ro" -e PAGE_ELFS=/page_elfs)
nice -n 19 docker run --rm --name "${NAME:-banz-$CHECK-sim-$$}" --cpuset-cpus="${CORES:-122-139}" --network none \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e NUMERICS=/numerics -e JOBS="${JOBS:-10}" -v "$SRC:/src:ro" \
  -v "$OUT:/out" -v "$NUMERICS:/numerics:ro" "${STAGE[@]}" -w /out --entrypoint /bin/bash "$IMG" \
  "/src/kernels/tests/$CHECK/sim_check.sh" "$@"
