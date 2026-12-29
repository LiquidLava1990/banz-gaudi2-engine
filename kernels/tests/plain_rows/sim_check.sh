#!/usr/bin/env bash
# The row kernels a live step launches, in the vendor TPC simulator, each against a plain host reference written from what the
# step must compute (plain_ref.hpp), at the engine's own launch shapes. In the current folder (CTest: plain_rows_sim_*). No card.
# sim_check.sh <group> [build | <shard> <of>]    every case of the group's kernels EQUAL, seeds 0 and 1
#   f8_row   banz_dsv4_bf16_to_f8_row, its _v2 (BANZ_TPC_VARIANTS) and its _kperm build
#   stage    banz_dsv4_dec_hc_fused_fp8, banz_hc_stage_q32_fast_pf_bf16, mhc_ms_post_bf16
#   attn     banz_dsv4_dec_attn_glue_bf16, banz_dsv4_kv_prep_fused_bf16
#   expert   banz_moe_mme_ops_bf16 and its _kperm build
#   q4_rows  qwen4_hc_ops_bf16, banz_qwen4_mega_post_f8_bf16, banz_qwen4_gdn_tile4_cow_w2
#   q4_index banz_qwen4_idx_rule_bf16, banz_qwen4_idx_rule_pick_f32 and banz_qwen4_qsa_sparse_idx_pipe_bf16 as one chain,
#            banz_qwen4_splitkv_int4_pipe_bf16
# sim_check.sh control   one planted fault in each kernel, every one must be found
set -euo pipefail
KIND="${1:?f8_row, stage, attn, expert, q4_rows, q4_index or control}"
case "$KIND" in f8_row | stage | attn | expert | q4_rows | q4_index | control) ;; *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_args "${2:-}" "${3:-}"
[ -n "${SIM_LIST:-}" ] || sim_require "plain_rows $KIND"
B="${SIM_BUILD_DIR:-$PWD}"
declare -A TEST=([f8_row]=test_f8_row [stage]=test_stage [attn]=test_attn_rows [expert]=test_expert_rows
                 [q4_rows]=test_q4_rows [q4_index]=test_q4_index)
INDEX=banz_qwen4_idx_rule_bf16,banz_qwen4_idx_rule_pick_f32,banz_qwen4_qsa_sparse_idx_pipe_bf16  # one chain

# <kernel, or a chain's kernels with commas>:<cases as a pattern>: the kernels of a group and the cases each one runs.
kernels_of() {
  case "$1" in
    f8_row) echo "banz_dsv4_bf16_to_f8_row:^[^p] banz_dsv4_bf16_to_f8_row_v2:^[^p] banz_dsv4_bf16_to_f8_row_kperm:^perm" ;;
    stage) echo "banz_dsv4_dec_hc_fused_fp8:^fused banz_hc_stage_q32_fast_pf_bf16:^fast mhc_ms_post_bf16:^post" ;;
    attn) echo "banz_dsv4_dec_attn_glue_bf16:^glue banz_dsv4_kv_prep_fused_bf16:^prep" ;;
    expert) echo "banz_moe_mme_ops_bf16:^(gather|bytes|back) banz_moe_mme_ops_kperm_bf16:^(perm|bytes|back)" ;;
    q4_rows) echo "qwen4_hc_ops_bf16:^hc banz_qwen4_mega_post_f8_bf16:^post banz_qwen4_gdn_tile4_cow_w2:^gdn" ;;
    q4_index) echo "$INDEX:^pick banz_qwen4_splitkv_int4_pipe_bf16:^skv" ;;
  esac
}
compile() {  # <source without .c> <object> [flags]
  "$TPC_CLANG" -march=gaudi2 -O2 -Wall -Wextra -Werror -Wno-unused-function -I"$K/src" -I"$K/common" "${@:3}" -c "$1.c" -o "$2"
}
compile_kernel() {  # <kernel> [source folder]: <kernel>.o; the prefetch build is a define of the CMake build
  local from="${2:-$K/src}"
  if [ "$1" = banz_hc_stage_q32_fast_pf_bf16 ]; then compile "$from/banz_hc_stage_q32_fast_bf16" "$1.o" -DHCQ_PREFETCH=1
  else compile "$from/$1" "$1.o"; fi
}
test_binary() { g++ -O2 -std=c++17 -Wall -Wextra -Werror -rdynamic -I"$K/tests/flash_rows4" -o "$1" "$T/$1.cpp" -ldl; }
objects() { sed "s|[^,]*|$2/&.o|g" <<< "$1"; }  # <kernels> <folder>
wait_all() { local j; for j in $(jobs -p); do wait "$j"; done; }

export LD_LIBRARY_PATH="${NUMERICS:-}" SIM B
if [ "$KIND" != control ]; then
  BIN="${TEST[$KIND]}"; export BIN
  if [ "$SIM_PHASE" = build ] || [ -z "${SIM_BUILD_DIR:-}" ]; then
    test_binary "$BIN"
    if [ -z "${SIM_LIST:-}" ]; then
      for e in $(kernels_of "$KIND"); do for k in $(tr , " " <<< "${e%%:*}"); do compile_kernel "$k" & done; done
      wait_all
    fi
  fi
  [ "$SIM_PHASE" = run ] || exit 0
  lines() {
    local e c s
    for s in 0 1; do for e in $(kernels_of "$KIND"); do
      for c in $("$B/$BIN" | grep -E "${e#*:}"); do echo "$s ${e%%:*} $c"; done
    done; done
  }
  if [ -n "${SIM_LIST:-}" ]; then lines | sim_shard_lines; exit 0; fi
  rm -f case.*
  # shellcheck disable=SC2016
  sim_run_cases '"$B/$BIN" "$SIM" "$(echo "$1" | sed "s|[^,]*|$B/&.o|g")" $2 $0 > case.${1##*,}.$2.s$0 2>&1 || true' < <(lines)
  grep -hE "^case|VIOLATION|terminate|abort|: got" case.* | sort | uniq -c
  sim_verdict "plain_rows $KIND" all
  exit
fi

# <kernel>|<test>|<case that must see it>|<the fault, a sed expression>
FAULTS='banz_dsv4_bf16_to_f8_row_v2|test_f8_row|quant_1280_6|s/const int do_q32      = (mode == 3) ? 1 : 0;/const int do_q32 = 0;/
banz_dsv4_dec_hc_fused_fp8|test_stage|fused_scatter_ms_6|s/const float inv_4h = 0.25f \* inv_h;/const float inv_4h = 0.2501f * inv_h;/
banz_hc_stage_q32_fast_bf16|test_stage|fast_6|s/const bfloat128 q1 = hcn_scale_clamp_rto_bf16(g_hcn_y\[t + 1\], isc);/const bfloat128 q1 = hcn_scale_clamp_rto_bf16(g_hcn_y[t], isc);/
mhc_ms_post_bf16|test_stage|post_parts_ms_8|s/acc.v1 = v_f32_add_b(acc.v1, f2.v1);/acc.v1 = v_f32_add_b(acc.v1, f1.v1);/
banz_dsv4_dec_attn_glue_bf16|test_attn_rows|glue_kv_6|s/ring_row = dag_mod_ring(kp, kv_ring, kv_ring_p2);/ring_row = dag_mod_ring(kp + 1, kv_ring, kv_ring_p2);/
banz_dsv4_kv_prep_fused_bf16|test_attn_rows|prep_6|s/const int skip_pairs *= (table_width - rope_dim) >> 1;/const int skip_pairs = ((table_width - rope_dim) >> 1) + 1;/
banz_moe_mme_ops_bf16|test_expert_rows|back_25|s/const float64 xv1 = (float64)xs1;/const float64 xv1 = (float64)(xs1 * 1.01f);/
qwen4_hc_ops_bf16|test_q4_rows|hc_norm_4|s/(xf.v1 \* inv) \* (wf.v1 + 1.0f)/(xf.v1 * inv) * (wf.v1 + 1.01f)/
banz_qwen4_mega_post_f8_bf16|test_q4_rows|post_shared_4|s/gen_addr((int5){s, t, 0, 0, 0}, raw_inj)/gen_addr((int5){s ^ 1, t, 0, 0, 0}, raw_inj)/
banz_qwen4_gdn_tile4_cow_w2|test_q4_rows|gdn_1x4_kept|s/h3a \*= dec; h3b \*= dec;/h3a *= dec;/
banz_qwen4_idx_rule_bf16|test_q4_index|pick_1x8|s/ir_turn(r.pos - 3, rope, n)/ir_turn(r.pos, rope, n)/
banz_qwen4_idx_rule_pick_f32|test_q4_index|pick_1x8|s/{row, seen >> 2, budget >> 2}/{row, seen >> 2, (budget >> 2) - 1}/
banz_qwen4_qsa_sparse_idx_pipe_bf16|test_q4_index|pick_1x8|s/s_i32_min(tau.pick_h << 2, budget)/s_i32_min((tau.pick_h << 2) - 4, budget)/
banz_qwen4_splitkv_int4_pipe_bf16|test_q4_index|skv_16_all|s/vs_prev = sc.v;/vs_prev = sc.k;/'
plant() {  # <kernel> <test> <case> <fault>: compiles and runs the case on the faulty kernel (a chain: its other kernels clean)
  local kernel="$1" d="bad/$1" chain
  mkdir -p "$d/src"; cp "$K"/src/*.[ch] "$d/src/"
  sed -i -e "$4" "$d/src/$kernel.c"
  if cmp -s "$K/src/$kernel.c" "$d/src/$kernel.c"; then echo "$kernel: the fault was not planted"; return; fi
  chain="${kernel/fast_bf16/fast_pf_bf16}"; [[ "$INDEX" != *"$kernel"* ]] || chain="$INDEX"
  for k in ${chain//,/ }; do (cd "$d" && compile_kernel "$k" "$PWD/src") || { echo "$kernel: $k does not compile"; return; }; done
  "./$2" "$SIM" "$(objects "$chain" "$d")" "$3" 0 > "$d/log" 2>&1 || true
  if grep -q "^case .* DIFF$" "$d/log" && ! grep -q VIOLATION "$d/log"; then echo "$kernel: found ($3)"; else echo "$kernel: MISSED"; fi
}
rm -rf bad found.*
for t in "${TEST[@]}"; do test_binary "$t" & done
wait_all
while IFS='|' read -r kernel bin case fault; do
  while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-8}" ]; do sleep 0.2; done
  plant "$kernel" "$bin" "$case" "$fault" > "found.$kernel" &
done <<< "$FAULTS"
wait_all
cat found.*
[ "$(cat found.* | wc -l)" -eq "$(wc -l <<< "$FAULTS")" ] && ! grep -qv ": found (" found.*
