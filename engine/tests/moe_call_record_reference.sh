#!/usr/bin/env bash
# moe_call_record_reference.sh <scratch dir> [table]: is the table of test_moe_call_record really the one of core round
# 14d? Checks that commit out in a worktree of its own, puts today's recorder files in, builds them with the library and
# the banz_qwen4_p3_helpers.hpp of that commit, prints the table and compares it with the committed one, or with [table].
# Exit 0 equal, 1 different or not built, 77 not checked (CTest: Skipped): this source has no git history with the
# commit, as an exported tree. BANZ_HISTORY_REPO=<clone> then names one that has it. The worktree is always removed.
set -euo pipefail
COMMIT=cc32d3a8059a94c10f0104289d01a315f90e2127
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${1:?usage: moe_call_record_reference.sh <scratch dir> [table]}"
TABLE="${2:-$TESTS/moe_call_record_reference.inc}"
REPO="${BANZ_HISTORY_REPO:-$TESTS}"
JOBS="${BUILD_JOBS:-6}"

if ! why="$(git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>&1)"; then
    echo "SKIPPED, the reference table was NOT checked: no commit ${COMMIT:0:7} in $REPO (${why:-not found})"
    exit 77
fi

W="$(mktemp -d "$(cd "$SCRATCH" && pwd)/moe_reference.XXXXXX")"
clean_up() {
    local rc=$?
    if [ -e "$W/src" ]; then git -C "$REPO" worktree remove --force "$W/src" || rc=1; fi
    rm -rf "$W" || rc=1
    exit "$rc"
}
trap clean_up EXIT

run() { # run <what> <command...>: its output only when it fails
    local what="$1"; shift
    "$@" > "$W/log" 2>&1 || { echo "FAIL: $what"; tail -n 30 "$W/log"; exit 1; }
}
run "worktree of ${COMMIT:0:7}" git -C "$REPO" worktree add --detach "$W/src" "$COMMIT"
cp "$TESTS/recording_card.hpp" "$TESTS/test_moe_call_record.cpp" "$TESTS/moe_call_record_reference.inc" "$W/src/engine/tests/"
run "configure" cmake -S "$W/src" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DBANZ_BUILD_TESTS=OFF
run "library" cmake --build "$W/build" -j"$JOBS" --target banz_f1
run "recorder" "${CXX:-g++}" -std=c++20 -O2 -march=native -rdynamic -I"$W/src/engine/include" -I"$W/src/tools" \
    "$W/src/engine/tests/test_moe_call_record.cpp" -L"$W/build" -Wl,-rpath,"$W/build" -lbanz_f1 -lpthread -ldl -o "$W/record"
# The recorder must run on the library of cc32d3a: the image's LD_LIBRARY_PATH ends in ":" (the working folder),
# which wins over RUNPATH, and CTest runs in the build folder of the tree under test (its own libbanz_f1.so).
(cd "$W" && LD_LIBRARY_PATH="$W/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$W/record" --print) > "$W/out" 2> "$W/log" || { echo "FAIL: recorder run"; tail -n 30 "$W/log"; exit 1; }

grep -E '^(constexpr|    \{Path::|\};)' "$W/out" > "$W/printed"
sed '/^\/\//d' "$TABLE" > "$W/committed"
if ! diff "$W/committed" "$W/printed" > "$W/diff"; then
    echo "FAIL: $TABLE is not the table of ${COMMIT:0:7}: $(grep -c '^<' "$W/diff" || true) lines differ (< table, > ${COMMIT:0:7})"
    head -n 12 "$W/diff"
    exit 1
fi
echo "PASS: $(grep -c 'Path::' "$W/printed") cases printed from ${COMMIT:0:7} equal $TABLE"
