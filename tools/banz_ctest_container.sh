#!/usr/bin/env bash
# The whole host test suite (CTest) in the build image, the same for every seat: no devices, no network, nice 19,
# its own cores, and read only the inputs some tests need (the packs for test_weight_upload, our engine firmware folder
# for banz_engine's firmware check). A test that finds an input missing fails as NOT-VERIFIED; it never passes.
# Usage: tools/banz_ctest_container.sh SRC_DIR BUILD_DIR [CTEST_REGEX]
#   BANZ_CTEST_CPUS (default 120-143), BANZ_CTEST_JOBS (default 6), BANZ_CTEST_IMAGE (default the 1.24.2 image).
set -euo pipefail
SRC="$(cd "${1:?usage: banz_ctest_container.sh SRC_DIR BUILD_DIR [CTEST_REGEX]}" && pwd)"
BUILD="$(cd "${2:?usage: banz_ctest_container.sh SRC_DIR BUILD_DIR [CTEST_REGEX]}" && pwd)"
RX="${3:-.}"
CPUS="${BANZ_CTEST_CPUS:-120-143}"
JOBS="${BANZ_CTEST_JOBS:-6}"
IMG="${BANZ_CTEST_IMAGE:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
PACKS=/data/banz-packs
FIRMWARE=/opt/banz-f1/build/arc_fw/fw_v17_full
MOUNTS=()
for ro in "$PACKS" "$FIRMWARE"; do
    if [[ -d "$ro" ]]; then
        MOUNTS+=(-v "$ro:$ro:ro")
    else
        echo "[banz_ctest] $ro is missing on this host: the tests that read it report NOT-VERIFIED" >&2
    fi
done
exec nice -n 19 docker run --rm --name "banz-ctest-$$" --cpuset-cpus="$CPUS" --network none \
    --entrypoint /bin/bash --user "$(id -u):$(id -g)" -v "$SRC:/rc/work/src" -v "$BUILD:/rc/work/build" \
    "${MOUNTS[@]}" -e RX="$RX" -e JOBS="$JOBS" "$IMG" \
    -c 'cd /rc/work/build && ctest -j"$JOBS" --output-on-failure -R "$RX"'
