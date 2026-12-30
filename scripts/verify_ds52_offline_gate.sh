#!/usr/bin/env bash
# Offline certification of an integrated ds52 worktree. No stage sees a card: the build and CTest run in a container
# without devices or network, and the gate stops when a card device is visible in there.
#
# Usage: scripts/verify_ds52_offline_gate.sh WORKTREE BUILD_DIR METRICS_DIR [STAGES]
#   STAGES  default "1 2 3 4 5 6 7"; a shorter list, such as "4 5 6", never certifies
#     1  container: CMake and Ninja build of banz_dsv41_runner and all test targets
#     2  container: the whole CTest suite
#     3  cargo clippy with warnings as errors, and cargo test
#     4  tools/check_model_names.py
#     5  tools/lever_register.py check
#     6  hygiene of the lines and commit messages added since the base commit
#     7  gaudi2_ds_conc_sim_v5.py on METRICS_DIR
# Exit: 0 every stage asked for passed, 1 one failed, 2 wrong usage. Logs: BUILD_DIR/gate_logs.
# Settings: BANZ_GATE_BASE (fe674297), BANZ_GATE_CPUS (28-71,100-143), BANZ_GATE_JOBS (8), BANZ_GATE_IMAGE,
#   BANZ_GATE_SIM (path of the simulator), BANZ_GATE_ACCEPT_FAILED (names of CTests that may fail, none by default;
#   those that did are named in the result).
# Stages that do not need each other run at the same time; 2 and the tests of 3 wait for 1.
set -uo pipefail

usage() { sed -n '5,18p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "[gate] $*" >&2; exit 2; }

[[ $# -eq 3 || $# -eq 4 ]] || usage
WT="$(cd "$1" 2>/dev/null && pwd)" || die "no such worktree: $1"
git -C "$WT" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "not a git worktree: $WT"
[[ -f "$WT/CMakeLists.txt" && -f "$WT/server/Cargo.toml" ]] || die "not a core worktree: $WT"
mkdir -p "$2" && BUILD="$(cd "$2" && pwd)" || die "cannot use the build folder: $2"
[[ "$BUILD" != "$WT" ]] || die "the build folder must not be the worktree"
METRICS="$3"
STAGES=" ${4:-1 2 3 4 5 6 7} "
[[ "$STAGES" =~ ^[1-7\ ]+$ && "$STAGES" =~ [1-7] ]] || usage

BASE="${BANZ_GATE_BASE:-fe674297}"
CPUS="${BANZ_GATE_CPUS:-28-71,100-143}"
JOBS="${BANZ_GATE_JOBS:-8}"
IMAGE="${BANZ_GATE_IMAGE:-vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest}"
LOGS="$BUILD/gate_logs"
SCRATCH="$BUILD/gate_tmp"
CONTAINER="ds52-gate-$$"
# Cargo tells worktrees that share a target folder apart by file times only and may run the tests of another one, so
# the caller's CARGO_TARGET_DIR is not used.
export CARGO_TARGET_DIR="$BUILD/cargo_target"
export TMPDIR="$SCRATCH" BANZ_TEST_SCRATCH="$SCRATCH" BANZ_TEST_SCRATCH_DIR="$SCRATCH" PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/.cargo/bin:$PATH"
mkdir -p "$LOGS" "$SCRATCH" || die "cannot write to $BUILD"
rm -f "$LOGS"/stage*.log "$LOGS"/stage*.result "$LOGS"/added_lines.txt

wants() { [[ "$STAGES" == *" $1 "* ]]; }
pinned() { taskset -c "$CPUS" nice -n 19 "$@"; }

# result STAGE PASS|FAIL TEXT: the last call for a stage counts.
result() { printf '%s %s\n' "$2" "$3" > "$LOGS/stage$1.result"; echo "[gate] stage $1 $2: $3"; }
passed() { [[ "$(cut -d' ' -f1 "$LOGS/stage$1.result" 2>/dev/null)" == PASS ]]; }

stop_containers() {
    local part
    # shellcheck disable=SC2046  # one word a job
    kill $(jobs -p) 2>/dev/null
    for part in build ctest; do docker rm -f "$CONTAINER-$part" >/dev/null 2>&1; done
    return 0
}
trap stop_containers EXIT
trap 'exit 130' INT TERM

# The folder every lane lies in, at the same path inside; without one, the worktree and the build folder alone.
mounts() {
    local top="$WT"
    while [[ "$top" != / && "$(basename "$top")" != coremax ]]; do top="$(dirname "$top")"; done
    if [[ "$top" != / && "$BUILD/" == "$top/"* ]]; then
        printf '%s\0' -v "$top:$top"
    else
        printf '%s\0' -v "$WT:$WT" -v "$BUILD:$BUILD"
    fi
    local inputs
    for inputs in /data/banz-packs /opt/banz-f1/build/arc_fw/fw_v17_full; do
        [[ -d "$inputs" ]] && printf '%s\0' -v "$inputs:$inputs:ro"
    done
    return 0
}

# in_container NAME COMMAND: the command in the build image, in BUILD, as this user, without devices or network.
in_container() {
    local -a mount
    mapfile -d '' -t mount < <(mounts)
    # shellcheck disable=SC2016  # expands inside the container
    local guard='for d in /dev/accel* /dev/habanalabs* /dev/infiniband; do
        if [ -e "$d" ]; then echo "card device $d is visible, stopping"; exit 97; fi; done; '
    nice -n 19 docker run --rm --name "$CONTAINER-$1" --runtime=runc --network none --cpus=8 --cpuset-cpus="$CPUS" \
        --user "$(id -u):$(id -g)" "${mount[@]}" -w "$BUILD" -e HOME="$SCRATCH" -e TMPDIR="$SCRATCH" \
        -e BANZ_TEST_SCRATCH="$SCRATCH" -e PYTHONDONTWRITEBYTECODE=1 -e WT="$WT" -e BUILD="$BUILD" -e JOBS="$JOBS" \
        --entrypoint /bin/bash "$IMAGE" -c "$guard$2" < /dev/null
}

stage1_build() {
    local log="$LOGS/stage1.log"
    # shellcheck disable=SC2016
    if in_container build 'set -e
        cmake -S "$WT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-DBANZ_CORE_DSPINE2=1" \
            -DBANZ_TPC_CLANG=/opt/habanalabs/bin/tpc-clang -DBANZ_BUILD_TESTS=ON -DBANZ_BUILD_C2_DECODE=OFF \
            -DBANZ_BUILD_COMPACT_BENCH=OFF -DBANZ_BUILD_COMPACT_RUNNERS=OFF -DBANZ_BUILD_DECODE_ELFS=OFF \
            -DBANZ_BUILD_EXPERT_ORDER=OFF -DBANZ_BUILD_KDA_DECODE=OFF -DBANZ_BUILD_QWEN_DECODE=OFF \
            -DBANZ_BUILD_WAVE_FP32=OFF
        ninja -j "$JOBS" -k 0 banz_dsv41_runner all  # on past a broken target: one run names them all
        test -x banz_dsv41_runner && test -f libbanz_f1.so' > "$log" 2>&1; then
        result 1 PASS "banz_dsv41_runner and all test targets built"
    else
        result 1 FAIL "$(grep -c '^FAILED:' "$log") broken step(s): $(build_errors "$log")"
    fi
}

# The first errors of the build log, each once, without the folders.
build_errors() {
    grep -E 'card device|CMake Error|error: |ninja: error' "$1" | sed 's|^/[^:]*/||' | awk '!seen[$0]++' | head -5 |
        cut -c1-200 | paste -sd';'
}

# One number of the <testsuite> line of the JUnit report; empty when it is not there.
junit() { grep -m1 -A8 '<testsuite' "$LOGS/ctest.xml" | grep -m1 -oE "\b$1=\"[0-9]+\"" | grep -oE '[0-9]+'; }

stage2_ctest() {
    local log="$LOGS/stage2.log" rc total failed skipped disabled
    rm -f "$LOGS/ctest.xml"
    # shellcheck disable=SC2016
    in_container ctest 'ctest -j "$JOBS" --output-on-failure --no-tests=error --output-junit "$BUILD/gate_logs/ctest.xml"' \
        > "$log" 2>&1
    rc=$?
    total="$(junit tests)" failed="$(junit failures)" skipped="$(junit skipped)" disabled="$(junit disabled)"
    if [[ -z "$total" || -z "$failed" || -z "$skipped" || -z "$disabled" ]]; then
        result 2 FAIL "ctest left no report (exit $rc): $(tail -1 "$log" | cut -c1-200)"
        return
    fi
    local counts="$((total - failed - skipped - disabled))/$total passed, $failed failed, $((skipped + disabled)) not run"
    if [[ $rc -eq 0 && $failed -eq 0 ]]; then
        result 2 PASS "$counts"
    elif [[ $rc -eq 8 ]] && all_accepted "$failed" "$(failed_tests "$log")"; then  # 8: ctest ran, some tests failed
        result 2 PASS "$counts, all of them accepted by the caller: $(failed_tests "$log")"
    else
        result 2 FAIL "$counts (exit $rc): $(failed_tests "$log")"
    fi
}

# all_accepted COUNT NAMES: every failed test is named in BANZ_GATE_ACCEPT_FAILED, and all COUNT of them were read.
all_accepted() {
    local count=0 name
    for name in $2; do
        [[ " ${BANZ_GATE_ACCEPT_FAILED:-} " == *" $name "* ]] || return 1
        count=$((count + 1))
    done
    [[ $count -gt 0 && $count -ge $1 ]]
}

failed_tests() { sed -n '/The following tests FAILED/,$p' "$1" | grep -vE 'Skipped|Disabled' | awk '/ - /{print $3}' | tr '\n' ' '; }

clippy() { cd "$WT/server" && pinned cargo clippy --workspace --all-targets --offline --locked -- -D warnings; }
rust_tests() {
    cd "$WT/server" && LIBRARY_PATH="$BUILD" LD_LIBRARY_PATH="$BUILD" \
        pinned cargo test --workspace --no-fail-fast --offline --locked
}

stage3_rust() {
    local log="$LOGS/stage3.log" counts
    if ! (clippy) > "$log" 2>&1 < /dev/null; then
        result 3 FAIL "clippy: $(grep -m1 -E '^(error|warning)' "$log" | cut -c1-200)"
        return
    fi
    if wants 1; then wait_for 1; fi
    if [[ ! -f "$BUILD/libbanz_f1.so" ]]; then
        result 3 FAIL "clippy clean, tests not run: no libbanz_f1.so in $BUILD (stage 1)"
        return
    fi
    (rust_tests) >> "$log" 2>&1 < /dev/null
    local rc=$?
    counts="$(awk '/^test result:/ {p += $4; f += $6; i += $8; n++}
                   END {printf "%d passed, %d failed, %d ignored in %d suites", p, f, i, n}' "$log")"
    if [[ $rc -eq 0 && "$counts" != 0\ passed* ]]; then
        result 3 PASS "clippy clean, $counts"
    else
        result 3 FAIL "clippy clean, $counts (exit $rc)"
    fi
}

# Stages 4 and 5: a tool of the worktree that ends its last line with "0 problem(s)" when all is well.
tool_stage() {
    local stage="$1" log="$LOGS/stage$1.log" rc last
    shift
    (cd "$WT" && pinned python3 -I "$@") > "$log" 2>&1 < /dev/null
    rc=$?
    last="$(tail -1 "$log")"
    if [[ $rc -eq 0 && "$last" =~ (^|[^0-9])0\ problem\(s\)$ ]]; then
        result "$stage" PASS "$last"
    else
        result "$stage" FAIL "exit $rc: $(head -1 "$log" | cut -c1-200) ... $last"
    fi
}

# Every line added since the base commit, as path:line<TAB>text.
added_lines() {
    git -C "$WT" -c core.quotepath=off diff --no-color --no-ext-diff --no-renames -U0 "$BASE..HEAD" | awk '
        old > 0 && /^-/      { old--; next }
        new > 0 && /^\+/     { print path ":" line++ "\t" substr($0, 2); new--; next }
        /^\+\+\+ /           { path = substr($0, 7); sub(/\t$/, "", path); next }
        /^@@ /               { split($2, o, ","); split($3, n, ",")
                               old = (2 in o) ? o[2] : 1; new = (2 in n) ? n[2] : 1
                               line = substr(n[1], 2) + 0; delete o; delete n }'
}

commit_texts() {
    git -C "$WT" log --format='%H' "$BASE..HEAD" | while read -r commit; do
        git -C "$WT" log -1 --format='%B' "$commit" | sed "s/^/commit ${commit:0:10}\t/"
    done
}

# find_in LABEL FILE GREP_OPTIONS PATTERN: prints the hits; the pattern looks at the text after the tab only. The
# patterns are spelled so that they do not match their own source.
find_in() {
    local label="$1" file="$2" options="$3" pattern="$4"
    LC_ALL=C grep -aP"$options" "^[^\t]*\t.*(?:$pattern)" "$file" | cut -c1-240 | sed "s/^/$label: /"
}

hygiene_hits() {
    local lines="$1" both="$2"
    local octet='(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])'
    find_in "em or en dash" "$both" "" '\xE2\x80[\x93\x94]'
    find_in "attribution" "$both" "i" 'co-[a]uthored-by|\b[c]laude\b|\b[a]nthropic\b|\b(?:[o]pus|[s]onnet|[h]aiku)\b|\b[c]hatgpt\b|\b[c]opilot\b|generated (?:with|by) (?:an? )?[a]i\b'
    find_in "attribution" "$both" "" '\b[A]I\b|\xF0\x9F\xA4\x96'
    find_in "temporary folder" "$lines" "" '/[t]mp(?:/|["'"'"'])'
    find_in "private address" "$both" "" "(?<![0-9.])(?:10\\.$octet|192\\.168|172\\.(?:1[6-9]|2[0-9]|3[01])|100\\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\\.$octet\\.$octet(?![0-9.])"
    find_in "private mail address" "$both" "i" '[a-z0-9._%+-]+@(?:gmail|outlook|hotmail|yahoo|icloud|proton|protonmail)\.[a-z]+'
    find_in "secret" "$both" "" '-----BEGIN [A-Z ]*PRIVATE KEY|\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{20,}|\bhf_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}|\bAIza[A-Za-z0-9_-]{35}'
    find_in "secret" "$both" "i" '(?:password|passwd|secret|api_?key|auth_?token|access_?token)["'"'"']?\s*[:=]\s*["'"'"'][a-z0-9+/_=-]{16,}["'"'"']'
    git -C "$WT" log --format='%h %ae%n%h %ce' "$BASE..HEAD" | sort -u | grep -v '@users\.noreply\.github\.com$' |
        sed 's/ .*//; s/^/commit identity is not a noreply address: /'
    git -C "$WT" status --porcelain | sed 's/^/not committed: /'
}

stage6_hygiene() {
    local log="$LOGS/stage6.log" lines="$LOGS/added_lines.txt" messages="$SCRATCH/messages.txt" both="$SCRATCH/both.txt"
    if ! git -C "$WT" merge-base --is-ancestor "$BASE" HEAD 2> "$log"; then
        result 6 FAIL "$BASE is not in the history of HEAD"
        return
    fi
    if ! added_lines > "$lines" || ! commit_texts > "$messages" || ! cat "$lines" "$messages" > "$both"; then
        result 6 FAIL "cannot read the changes since $BASE"
        return
    fi
    local commits listed counted hits
    commits="$(git -C "$WT" rev-list --count "$BASE..HEAD")"
    listed="$(wc -l < "$lines")"
    counted="$(git -C "$WT" diff --no-ext-diff --no-renames --numstat "$BASE..HEAD" | awk '{n += $1} END {print n + 0}')"
    hygiene_hits "$lines" "$both" > "$log" 2>&1
    hits="$(wc -l < "$log")"
    if [[ $commits -eq 0 ]]; then
        result 6 FAIL "no commit since $BASE, nothing to certify"
    elif [[ $listed -ne $counted ]]; then
        result 6 FAIL "read $listed added lines, git counts $counted"
    elif [[ $hits -ne 0 ]]; then
        result 6 FAIL "$hits hit(s) in $listed added lines and $commits commit(s), first: $(head -1 "$log")"
    else
        result 6 PASS "0 hits in $listed added lines and $commits commit(s)"
    fi
}

find_sim() {
    local name=gaudi2_ds_conc_sim_v5.py dir="$WT"
    if [[ -n "${BANZ_GATE_SIM:-}" ]]; then echo "$BANZ_GATE_SIM"; return; fi
    if [[ -f "$WT/tools/sim_ds52/$name" ]]; then echo "$WT/tools/sim_ds52/$name"; return; fi
    while [[ "$dir" != / ]]; do
        dir="$(dirname "$dir")"
        if [[ -f "$dir/sim/$name" ]]; then echo "$dir/sim/$name"; return; fi
    done
}

# The simulator takes a default for a lane without metrics, so the lanes it really read are part of the result.
stage7_sim() {
    local log="$LOGS/stage7.log" sim lane file rc missing="" read=0
    sim="$(find_sim)"
    if [[ ! -f "$sim" ]]; then result 7 FAIL "gaudi2_ds_conc_sim_v5.py not found"; return; fi
    for lane in L01 L02 L03 L04 L05 L06 L07 L08; do
        file="$METRICS/$lane.json"
        if [[ ! -f "$file" ]]; then missing+=" $lane"; continue; fi
        if ! python3 -m json.tool "$file" > /dev/null 2> "$log"; then result 7 FAIL "$file is not JSON"; return; fi
        read=$((read + 1))
    done
    if [[ $read -eq 0 ]]; then result 7 FAIL "no L01.json to L08.json in $METRICS"; return; fi
    pinned python3 "$sim" --metrics-dir "$METRICS" --out-dir "$LOGS" > "$log" 2>&1 < /dev/null
    rc=$?
    local text="exit $rc, $read of 8 lanes read${missing:+, on defaults:$missing}"
    if [[ $rc -eq 0 ]]; then
        result 7 PASS "$text; $(grep -m1 '^GUARDS=' "$log")"
    else
        result 7 FAIL "$text; $(grep -m1 -E '^GUARD FAILED|Error' "$log" | cut -c1-200)"
    fi
}

wait_for() { until [[ -f "$LOGS/stage$1.result" ]]; do sleep 1; done; }

after_build() {
    if wants 1; then wait_for 1; fi
    if wants 1 && ! passed 1; then result 2 FAIL "not run: stage 1 failed"; else stage2_ctest; fi
}

echo "[gate] $WT at $(git -C "$WT" rev-parse --short=10 HEAD), base $BASE, stages$STAGES"
SECONDS=0
wants 1 && stage1_build &
wants 2 && after_build &
wants 3 && stage3_rust &
wants 4 && tool_stage 4 tools/check_model_names.py &
wants 5 && tool_stage 5 tools/lever_register.py check &
wants 6 && stage6_hygiene &
wants 7 && stage7_sim &
wait

echo "[gate] ---- result after ${SECONDS} s, logs in $LOGS"
failures=0
for stage in $STAGES; do
    passed "$stage" || failures=$((failures + 1))
    echo "[gate] stage $stage $(cat "$LOGS/stage$stage.result" 2>/dev/null || echo 'FAIL ended without a result')"
done
if [[ $failures -ne 0 ]]; then
    echo "[gate] FAILED: $failures stage(s)"
    exit 1
fi
if [[ "$STAGES" != " 1 2 3 4 5 6 7 " ]]; then
    echo "[gate] PARTIAL: the stages asked for passed, this is no certificate"
    exit 0
fi
accepted="$(sed -n 's/.*accepted by the caller: /, with failed tests accepted by the caller: /p' "$LOGS/stage2.result")"
echo "[gate] CERTIFIED offline: all 7 stages passed$accepted"
