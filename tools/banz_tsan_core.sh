#!/usr/bin/env bash
# Thread sanitizer run of the core pool and watchdog with their host tests, without the card library: build image, no
# devices, no network, own cores. Two things in the image stop a TSan binary at start and are undone here: the image's
# LD_PRELOAD of tcmalloc (crash before main) and the kernel's address layout (vm.mmap_rnd_bits above what GCC 13's TSan
# maps: "unexpected memory mapping"), which setarch -R turns off for the test process (needs seccomp unconfined).
# Usage: tools/banz_tsan_core.sh SRC_DIR OUT_DIR [POOL_RUNS]   (exit 0: both tests pass and TSan reports nothing)
set -euo pipefail
SRC="$(cd "${1:?usage: banz_tsan_core.sh SRC_DIR OUT_DIR [POOL_RUNS]}" && pwd)"
mkdir -p "${2:?usage: banz_tsan_core.sh SRC_DIR OUT_DIR [POOL_RUNS]}"
OUT="$(cd "$2" && pwd)"
RUNS="${3:-20000}"
IMG="${BANZ_CTEST_IMAGE:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
exec nice -n 19 docker run --rm --name "banz-tsan-$$" --security-opt seccomp=unconfined \
    --cpuset-cpus="${BANZ_CTEST_CPUS:-120-143}" --network none --entrypoint /bin/bash --user "$(id -u):$(id -g)" \
    -e LD_PRELOAD= -e RUNS="$RUNS" -v "$SRC:/rc/src:ro" -v "$OUT:/rc/out" "$IMG" -c '
set -uo pipefail
cd /rc/out
core="/rc/src/engine/src/core/worker_pool.cpp /rc/src/engine/src/core/watchdog.cpp"
flags="-std=c++20 -O1 -g -fsanitize=thread -fno-omit-frame-pointer -I/rc/src/engine/include -pthread"
bad=0
for t in worker_pool watchdog; do
    g++ $flags $core "/rc/src/engine/tests/test_core_$t.cpp" -o "tsan_$t" || { echo "$t: build failed"; exit 2; }
done
TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R ./tsan_worker_pool "$RUNS" > worker_pool.txt 2>&1 || bad=1
TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R ./tsan_watchdog > watchdog.txt 2>&1 || bad=1
for t in worker_pool watchdog; do
    echo "$t: TSan warnings $(grep -c "WARNING: ThreadSanitizer" "$t.txt"); $(tail -1 "$t.txt")"
done
exit "$bad"'
