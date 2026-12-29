#!/usr/bin/env bash
# The prompt attention merge at Qwen4's launch shapes in the vendor TPC simulator, in the current folder (CTest runs it
# as attn_merge_q4_sim_*): the core's row by row merge banz_mme_prefill_flash_sink_bf16 (A) against its four row build
# banz_mme_prefill_flash_sink_r4_bf16 (B), which Qwen4's prompt pass launches; sink flag off, seeds 0 and 1, every case
# its own process. No card, no devices.
# sim_check.sh [r4|control|live_same]
#   r4          every box EQUAL and B's cycles over all boxes at most R4_SUM_RATIO of A's
#   control     B with the sink flag and sinks on finalize kinds: at least one box must differ
#   live_same   no simulator: the loaded sections (.text, .tpc_metadata, .KernelInfo, .llvmbc: the release rule of
#               speed4-orch/kernel_same.py; the embedded .source text may differ) of the live merge builds (DeepSeek loads
#               banz_mme_prefill_flash_sink_bf16 and its v16 swap) and of Qwen4's prompt kernel equal the sums in
#               live_text.sha256 (the merge builds: release 8's head 40e275e and the ds7b file; Qwen4's kernel: release
#               36, the first without a merge of its own)
set -euo pipefail
KIND="${1:-r4}"
case "$KIND" in
  r4|live_same) EXTRA="" ;;
  control) EXTRA="control" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
if [ "$KIND" = live_same ]; then
  [ -x "$TPC_CLANG" ] || { echo "SIM_CHECK SKIPPED: attn_merge_q4 live_same not run, no $TPC_CLANG"; exit 77; }
  bad=0; W="$(pwd)"
  while read -r want name; do  # lane_stage.sh's command from the tree root: the bitcode holds the source path as given
    (cd "$K/.." && $TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -Ikernels/src -Ikernels/common -Itpc_kernels \
       -c "kernels/src/$name.c" -o "$W/$name.o")
    got=$(for s in .text .tpc_metadata .KernelInfo .llvmbc; do readelf -x "$s" "$name.o" | tail -n +3; done |
          sha256sum | cut -c1-64)
    if [ "$got" = "$want" ]; then echo "SAME $name"; else echo "MOVED $name text $got want $want"; bad=1; fi
  done < "$T/live_text.sha256"
  echo "SUMMARY attn_merge_q4 live_same moved=$bad"
  exit "$bad"
fi
sim_require "attn_merge_q4 $KIND"
$CC -c "$K/src/banz_mme_prefill_flash_sink_bf16.c" -o rows1.o
$CC -c "$K/src/banz_mme_prefill_flash_sink_r4_bf16.c" -o rows4.o
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_merge_q4 "$T/test_merge_q4.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM EXTRA
rm -f case.*
for s in 0 1; do for c in $(./test_merge_q4); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_merge_q4 "$SIM" rows1.o rows4.o $1 $0 $EXTRA > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|VIOLATION|terminate|abort" | sort
case "$KIND" in
  control) sim_verdict_some_diff "attn_merge_q4 $KIND" ;;
  r4)
    sim_verdict "attn_merge_q4 $KIND" all || exit 1
    # Cycles of B against A summed over all boxes (0.325 at release 36). No limit a box: one past the prompt's end writes
    # nothing and leaves the row by row build in 1,650 cycles, the four row one in 4,280.
    cat case.* | grep "^case" | sed -E 's/.*cycles A=([0-9]+) B=([0-9]+) ratio=([0-9.]+).*/\1 \2 \3/' |
      awk -v sm="${R4_SUM_RATIO:-0.40}" '
        { a += $1; b += $2; n += 1; if ($3 > top) top = $3; if (low == "" || $3 < low) low = $3 }
        END { printf "CYCLES attn_merge_q4 r4 boxes=%d A=%d B=%d sum ratio=%.3f box min=%.3f max=%.3f (limit sum %s)\n",
                     n, a, b, b / a, low, top, sm
              exit !(n > 0 && b / a <= sm + 0) }' ;;
esac
