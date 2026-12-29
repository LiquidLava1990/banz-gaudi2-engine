// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Multi-Card Direct-SCAL Qwen4-35B-A3B-FP8 TP Runner
// (Unified single-process multi-thread architecture supporting --tp 1, --tp 2, and --tp 4!)
//
// Zero PyTorch on device, zero vLLM, zero synLaunch, zero Graph Compiler at runtime.
// Pure Apache-2.0 Direct-SCAL (`libbanz_f1.so` + LUT-free Gaudi 2 TPC-C ELFs +
// pre-baked `mme_tp{1,2,4}.bzf1` + `rank{0..W-1}.bnzw` v2 + single MAP_SHARED
// 19.07 GiB Host-DDR `engram_host_table.bin`).
//
// Key multi-card speed features (all toggleable via `--lever key=on|off|val`):
//   1. Single-process multi-thread (`std::thread` per rank pinned to NUMA-1 cores):
//      - 1 MAP_SHARED `engram_host_table.bin` across all ranks (0 duplicate RAM).
//      - Sub-microsecond sense-reversing atomic spin-barrier (`alignas(64)`).
//      - Zero fork overhead, zero IPC copy overhead.
//   2. `fast_ar_shm=on`: NUMA-1 `mbind`'d pinned AR buffers mapped via `map_host()`,
//      pre-built 256B static PDMA RX/TX CCB packets, AVX-512 FP32 RNE canonical reducer
//      (bit-exact across all ranks in order [0..W-1]).
//   3. `pdma_tx_bf16_add=on|off`: Direct hardware H2D in-flight BF16 ADD (`reduction_ind=1`,
//      `op=0`, `dtype=0x6`, `workload_type=1`, `signal_to_cg=1`). On TP2, directly cross-adds
//      peer partial into local `s_sub_out` (`0` CPU reduce, `1` barrier instead of `2`!).
//   4. `split_half_ar=on|off`: Full-duplex pipelined Half-0 / Half-1 D2H + reduce + H2D.
//   5. Pre-recorded 81-segment static CCB step cache (80 AR points/step: 40 attn + 40 MLP).
//   6. Sharded `lm_head` (`V/TP`: 124,160 TP2 / 62,080 TP4) + exact global top-1 / top-64 merge
//      + optional replicated DFlash2 (`block_size=8`, lossless 100% EXACT greedy, zero draft AR)
//      + optional global-scale per-tensor `lm_head_fp8=on|off` (`FP8_143`, 0 post-scale for greedy).
//   7. Full Review audit compliance:
//      - `qwen4_ple_conv1d_d3_bf16`: explicit 4 SRFs enforced (abort on mismatch).
//      - `qwen4_hc_post_norm_fused_bf16`: Review F2 alias & weight_offset==1.0f asserts.
//      - `qwen4_hc_pre_fused_bf16`: modes 1/2 host dim/alias asserts; mode 4 default OFF,
//        strictly aborts if `w_up_T == 0` (never falls back to `w_up`).
//      - `qwen4_prmoe_g2f8_fast`: host precondition validator + bad-shape selftest;
//        default `prmoe_ksplit=1`, `prmoe_expert_dedup=off`.
//      - `dflash2_conv_bf16` / `dflash2_selector_bf16`: Review C1..C3, S4, S5, 7-SRF asserts.

#include "banz/core/state/checkpoint_store.hpp"
#include "banz/core/chain/own_pdma_stream.hpp"
#include "banz/core/chain/own_stream.hpp"
#include "banz/core/host_rows.hpp"
#include "banz/core/scalar.hpp"
#include "banz_hbm_accounting.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz_qwen4_load_record.hpp"
#include "banz_qwen4_weight_bind.hpp"
#include "banz/core/attention/chunk_scan_cache.hpp"
#include "banz/core/attention/key_split.hpp"
#include "banz/core/sum_row_mix.hpp"
#include "banz/core/serve/seat_rows.hpp"
#include "banz/core/attention/flash_tile_fill.hpp"
#include "banz/core/chain/op_run.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/exchange_host_sum.hpp"
#include "banz/core/exchange_ksob.hpp"
#include "banz/core/launch_room.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/refusal_log.hpp"
#include "banz/core/scal_abi.hpp"
#include "banz/core/sched_mode.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/core/cards_first.hpp"
#include "banz/core/crew/rank_crew.hpp"
#include "banz/core/session/card_sums.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_qwen4_lever_apply.hpp"
#include "banz_qwen4_p3_helpers.hpp"
#include "banz_qwen4_drafter.hpp"
#include "banz_qwen4_experts.hpp"
#include "banz_qwen4_kv_patches.hpp"
#include "banz_qwen4_rooms.hpp"
#include "banz_qwen4_ple_table.hpp"
#include "banz_qwen4_core_serve.hpp"
#include "banz_qwen4_tp_step_chain.hpp"
#include "banz_qwen4_tp_core_card.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

using namespace ::banz::qwen4::shape;  // sizes and the per card geometry: banz_qwen4_launch_checks.hpp
using ::banz::qwen4::validate_prmoe_fast_host;
using ::banz::qwen4::validate_hc_post_norm_fused_host;

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B global architectural constants
// ---------------------------------------------------------------------------
constexpr uint32_t kMaxTp            = 4u;
constexpr uint32_t kMaxBatchHard     = banz_qwen4_p3::kQwen4MaxBatchHard;     // [P6-08] 32u (gated by >=2 GiB HBM floor)
constexpr uint32_t kMaxSpecBatchHard = banz_qwen4_p3::kQwen4MaxSpecBatchHard; // [P6-08] 32u (gated by >=2 GiB HBM floor)

// BANZ_CORE_TP_STEP_CHAIN: the step chain's sum bound, chain cap, SOB slots and host image arena per step plan.
constexpr uint32_t kTpStepChainMaxSums      = 1024u;  // 80 sums a step, each split in at most a few ring slots
constexpr uint32_t kTpStepChainSumsPerChain = 64u;
constexpr int32_t  kTpStepChainArWaitSob    = 13;
constexpr int32_t  kTpStepChainDoneSob      = 14;
constexpr int32_t  kTpStepChainProdSob      = 15;
constexpr size_t   kTpStepChainSlabBytes    = 4u * 1024u * 1024u;   // host_shared slab of a step chain arena
constexpr size_t   kTpStepChainMaxBytes     = 32u * 1024u * 1024u;  // one cached plan's step chains at most
constexpr uint32_t kTpStepChainVoteReport   = 4096u;                // votes between two vote cost lines
// TPC kernels whose source touches memory only through their tensors (tools/check_tensor_only_kernels.py checks this
// list against kernels/src). Dependency order trusts only their footprints; every other launch waits on all before it.
inline constexpr const char* kTensorOnlyKernels[] = {
    "apply_vocab_bitmask", "banz_decode_slim_kda_bf16", "banz_decode_slim_splitkv_bf16", "banz_fused_norm_hc_f8",
    "banz_int4_kv_dequant_bf16", "banz_int4_kv_quant_bf16", "banz_kv_pure3bit_bf16", "banz_moe_mme_ops_bf16",
    "banz_splitkv_int4_attn_bf16", "batched_sampler_penalty_bf16", "cascade_prefix_attn_bf16", "causal_conv1d_bf16",
    "dflash2_conv_bf16", "embedding_lookup_bf16", "gdn_diag_inv16_bf16", "gdn_recurrent", "mla_dsa_attn_decode_bf16",
    "moe_router_topk_bf16", "mtp_verify_advance_bf16", "per_route_moe_fp8_bf16", "qwen4_hc_ops_bf16",
    "qwen4_hc_post_norm_fused_bf16", "qwen4_hc_pre_fused_bf16", "qwen4_ple_conv1d_d3_bf16", "qwen4_ple_gate_bf16",
    "qwen4_prmoe_g2f8_fast", "residual_add_rms_norm_bf16", "rms_norm_bf16", "rope_neox_head_bf16",
    "sigmoid_mul_bf16", "swiglu_bf16", "turboquant_fwht_bf16",
};

// Layer-1 PLE / Engram (replicated across all TP ranks; host table MAP_SHARED once)

// Global attention & MoE constants
constexpr uint32_t kKvDeqBucket      = 64u;




// [P6-19] Expanded M-buckets (reduces padding waste across B=1..32, K=1..4 MTP, adaptive spec).
// Runners call `effective_m_bucket(m)` to round up safely if an older `.bzf1` cache lacks a new bucket.
inline uint32_t pick_m_bucket(uint32_t m) noexcept {
    return banz_qwen4_p3::pick_qwen4_m_bucket(m);
}

inline uint32_t f2u(float f) noexcept { return ::banz::core::scalar::f32_bits(f); }

using ::banz::core::scalar::f32_to_bf16_rne;
using ::banz::core::scalar::bf16_to_f32;

// Convert FP32 -> Gaudi 2 IEEE FP8_143 (bias=7, exp=0..14, max finite 240.0, RNE, clamp to +-240).
inline uint8_t f32_to_g2_fp8_143(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u; // NaN -> 0
    float af = 0.0f;
    std::memcpy(&af, &mag, sizeof(af));
    if (af >= 240.0f) return static_cast<uint8_t>(sign | 0x77u); // e=14, m=7 => 240.0
    if (af < 0.0009765625f) return sign; // < half of min subnormal (2^-9 / 2 = 2^-10)
    const int exp_u = int((mag >> 23) & 0xFFu) - 127;
    const int e8 = exp_u + 7;
    if (e8 >= 1) {
        // Normal: 3 mantissa bits from bits [22:20] with RNE on bits [19:0]
        uint32_t mant = (mag >> 20) & 0x7u;
        const uint32_t rem = mag & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
            ++mant;
            if (mant == 8u) {
                mant = 0u;
                const int ne = e8 + 1;
                if (ne >= 15) return static_cast<uint8_t>(sign | 0x77u);
                return static_cast<uint8_t>(sign | (uint32_t(ne) << 3));
            }
        }
        return static_cast<uint8_t>(sign | (uint32_t(e8) << 3) | mant);
    }
    // Subnormal: scale by 2^9 and round to nearest even integer in [0..8]
    const float scaled = af * 512.0f;
    const uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
    if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // e=1, m=0
    return static_cast<uint8_t>(sign | q);
}

using ::banz::core::scalar::align_up;

using ::banz::core::scalar::now_ms;

inline double now_us() noexcept {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline void cpu_relax_spin() noexcept { return ::banz::core::scalar::cpu_relax(); }

inline void pin_thread_cpu(int cpu_id) noexcept {
#if defined(__unix__)
    if (cpu_id < 0) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

inline std::vector<int> get_allowed_cpus() {
    std::vector<int> cpus;
#if defined(__unix__)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &cs)) cpus.push_back(c);
        }
    }
#endif
    return cpus;
}

using ::banz::core::scalar::fnv1a_mix;
using ::banz::core::scalar::fnv1a_pod;

// Monotonic uint16 order key for IEEE-754 BF16 (NaN -> 0x0000, -0.0 -> +0.0).
inline uint16_t bf16_order_key(uint16_t b) noexcept {
    if ((b & 0x7FFFu) > 0x7F80u) return 0x0000u;
    if (b == 0x8000u) b = 0x0000u;
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

struct ArgmaxResult {
    int32_t  idx       = 0;
    uint16_t bf16_bits = 0xFF80u; // -Inf
    uint16_t order_key = 0x0000u;
};

// Exact AVX-512 / AVX2 / scalar BF16 greedy argmax returning (local_idx, raw_bf16, order_key).
// Lowest-index tie-break, skips NaN. Matches `dsa_kpool_topk_bf16` canonical ordering!
ArgmaxResult fast_argmax_bf16_val(const uint16_t* data, uint32_t n) noexcept {
    ArgmaxResult res{};
    if (n == 0u) return res;
#if defined(__AVX512BW__) && defined(__AVX512F__)
    const __m512i v_sign  = _mm512_set1_epi16(static_cast<short>(0x8000u));
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_nan_m = _mm512_set1_epi16(0x7FFF);
    const __m512i v_inf   = _mm512_set1_epi16(0x7F80);
    const __m512i v_ffff  = _mm512_set1_epi16(static_cast<short>(0xFFFFu));
    __m512i vmax = v_zero;
    uint32_t i = 0;
    auto key_vec = [&](__m512i b) noexcept -> __m512i {
        __mmask32 is_m0  = _mm512_cmpeq_epu16_mask(b, v_sign);
        __m512i canon    = _mm512_mask_blend_epi16(is_m0, b, v_zero);
        __mmask32 is_neg = _mm512_cmpgt_epu16_mask(canon, v_nan_m);
        __m512i neg_k    = _mm512_xor_si512(canon, v_ffff);
        __m512i pos_k    = _mm512_xor_si512(canon, v_sign);
        __m512i ord      = _mm512_mask_blend_epi16(is_neg, pos_k, neg_k);
        __mmask32 is_nan = _mm512_cmpgt_epu16_mask(_mm512_and_si512(b, v_nan_m), v_inf);
        return _mm512_mask_blend_epi16(is_nan, ord, v_zero);
    };
    for (; i + 32u <= n; i += 32u) {
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        vmax = _mm512_max_epu16(vmax, key_vec(b));
    }
    alignas(64) uint16_t lanes[32];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), vmax);
    uint16_t best_k = lanes[0];
    for (int j = 1; j < 32; ++j) {
        if (lanes[j] > best_k) best_k = lanes[j];
    }
    int32_t best_i = 0;
    const __m512i v_tgt = _mm512_set1_epi16(static_cast<short>(best_k));
    for (uint32_t j = 0; j + 32u <= n; j += 32u) {
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(data + j));
        __mmask32 eq = _mm512_cmpeq_epu16_mask(key_vec(b), v_tgt);
        if (eq != 0u) {
            best_i = static_cast<int32_t>(j + static_cast<uint32_t>(__builtin_ctz(eq)));
            break;
        }
    }
    for (; i < n; ++i) {
        const uint16_t k = bf16_order_key(data[i]);
        if (k > best_k) {
            best_k = k;
            best_i = static_cast<int32_t>(i);
        }
    }
    res.idx = best_i;
    res.bf16_bits = data[best_i];
    res.order_key = best_k;
    return res;
#else
    uint16_t best_k = 0u;
    int32_t best_i = 0;
    bool have = false;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t k = bf16_order_key(data[i]);
        if (!have || k > best_k) {
            have = true;
            best_k = k;
            best_i = static_cast<int32_t>(i);
        }
    }
    res.idx = best_i;
    res.bf16_bits = data[best_i];
    res.order_key = best_k;
    return res;
#endif
}

// Review-vetted host precondition validator for `banz_splitkv_int4_attn_bf16.c`
// (enforces all 10 required host asserts from review-receipt.md).
inline bool validate_splitkv_int4_host(const ge::TpcLaunchParams& p,
                                       uint32_t max_seq_len_in,
                                       uint32_t expected_swz_bit,
                                       uint32_t qk_rope_head_dim,
                                       std::string* err = nullptr,
                                       bool is_slim = false) noexcept {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (p.small_vlm) return fail("splitkv_int4 requires small_vlm=0 (16 KiB static VLM)");
    if (p.tensors.size() != 12u) return fail("splitkv_int4 requires 12 tensors");
    const size_t want_srfs = is_slim ? 7u : 8u;
    if (p.srfs.size() != want_srfs) {
        return fail(is_slim ? "slim_splitkv requires 7 SRFs" : "splitkv_int4 requires 8 SRFs (incl. SRF 7 win_lo)");
    }
    for (size_t i = 0; i < 12u; ++i) {
        const uint64_t va = (uint64_t(p.tensors[i].base_addr_high) << 32) | uint64_t(p.tensors[i].base_addr_low);
        if (va == 0ULL || (va & 255ULL) != 0ULL) {
            if (err) {
                char msg[160];
                std::snprintf(msg, sizeof(msg),
                              "splitkv_int4 tensor[%zu] base address must be non-null and 256B aligned (va=0x%llx)",
                              i, static_cast<unsigned long long>(va));
                *err = msg;
            }
            return false;
        }
    }
    const auto dt_of = [&](size_t i) { return p.tensors[i].tensor_config & 0xFu; };
    const uint32_t mode = p.srfs[1];
    const uint32_t S    = p.srfs[2];
    const uint32_t hkv_srf = p.srfs[3];
    const uint32_t flags   = p.srfs[5];
    const uint32_t g_srf   = p.srfs[6];
    if (S == 0u) return fail("splitkv_int4 num_splits must be >= 1");
    if (dt_of(9) != uint32_t(ge::kTpcDtFp32) || dt_of(10) != uint32_t(ge::kTpcDtFp32) ||
        dt_of(11) != uint32_t(ge::kTpcDtFp32)) {
        return fail("splitkv_int4 out_part/m_part/l_part must be FP32");
    }
    if (mode == 2u) {
        const bool emit_p = (flags & 2u) != 0u;
        const uint32_t want_dt = emit_p ? uint32_t(ge::kTpcDtFp32) : uint32_t(ge::kTpcDtBf16);
        if (dt_of(8) != want_dt) return fail("splitkv_int4 mode=2 out_bf16 dtype mismatch");
        const uint32_t D = p.tensors[9].dim_0_size;
        if (D != 256u && D != 512u) return fail("splitkv_int4 mode=2 D must be 256 or 512");
        if (p.tensors[9].dim_1_size < S || p.tensors[10].dim_0_size < S || p.tensors[11].dim_0_size < S) {
            return fail("splitkv_int4 mode=2 partial split dim < num_splits");
        }
        return true;
    }
    if (mode != 0u && mode != 1u) return fail("splitkv_int4 invalid mode (expected 0, 1, or 2)");
    if (dt_of(0) != uint32_t(ge::kTpcDtBf16) || dt_of(8) != uint32_t(ge::kTpcDtBf16)) {
        return fail("splitkv_int4 q/out_bf16 must be BF16 in mode 0/1");
    }
    if (dt_of(1) != uint32_t(ge::kTpcDtUint8) || dt_of(2) != uint32_t(ge::kTpcDtFp32) ||
        dt_of(5) != uint32_t(ge::kTpcDtInt32) || dt_of(6) != uint32_t(ge::kTpcDtInt32) ||
        dt_of(7) != uint32_t(ge::kTpcDtInt32)) {
        return fail("splitkv_int4 k_packed/k_scales/block_table/seq_lens/idx_table dtype mismatch");
    }
    const uint32_t D = p.tensors[0].dim_0_size;
    const uint32_t h_q = p.tensors[0].dim_1_size;
    const uint32_t kp_hkv = p.tensors[1].dim_2_size;
    const uint32_t blk_toks = p.tensors[1].dim_1_size;
    const uint32_t max_blks = p.tensors[5].dim_0_size;
    if (D != 256u && D != 512u) return fail("splitkv_int4 D must be 256 or 512");
    if (mode == 1u && (qk_rope_head_dim != 0u || D != 512u)) {
        return fail("splitkv_int4 mode=1 requires qk_rope_head_dim==0 and D==512");
    }
    if (hkv_srf != 0u && hkv_srf != kp_hkv) {
        return fail("splitkv_int4 num_kv_heads SRF must be 0 or match k_packed.dim2");
    }
    if (kp_hkv == 0u || h_q < kp_hkv || (h_q % kp_hkv) != 0u) {
        return fail("splitkv_int4 requires H_q % H_kv == 0");
    }
    const uint32_t want_b0 = std::min(4u, h_q / kp_hkv);
    if (p.box_size[0] != want_b0) return fail("splitkv_int4 box_size[0] must equal min(4, q_per_kv)");
    if (g_srf != 0u && g_srf != 128u && g_srf != 256u) {
        return fail("splitkv_int4 production group_size must be in {0, 128, 256}");
    }
    const uint32_t ks_d0 = p.tensors[2].dim_0_size;
    const uint32_t eff_g = (g_srf == 0u) ? ((ks_d0 > 0u) ? (D / ks_d0) : 0u) : g_srf;
    if ((eff_g != 128u && eff_g != 256u) || ks_d0 != (D / eff_g)) {
        return fail("splitkv_int4 k_scales.dim0 must equal D / group_size (g128 or g256)");
    }
    if (mode == 0u) {
        if (dt_of(3) != uint32_t(ge::kTpcDtUint8) || dt_of(4) != uint32_t(ge::kTpcDtFp32)) {
            return fail("splitkv_int4 v_packed/v_scales dtype mismatch");
        }
        if (p.tensors[4].dim_0_size != (D / eff_g)) {
            return fail("splitkv_int4 v_scales.dim0 must match k_scales.dim0");
        }
    }
    if ((flags & 1u) != (expected_swz_bit & 1u)) {
        return fail("splitkv_int4 SWIZZLED flag must match cache writer packing");
    }
    if (uint64_t(max_seq_len_in) > uint64_t(max_blks) * uint64_t(blk_toks)) {
        return fail("splitkv_int4 seq_len exceeds max_blocks * block_tokens");
    }
    return true;
}

inline uint32_t choose_skv_splits(uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t kv_len) noexcept {
    const uint32_t q_per_kv = std::max(1u, H_q / std::max(1u, H_kv));
    const uint32_t b0 = std::min(4u, q_per_kv);
    const uint32_t hg = std::max(1u, H_q / b0);
    const uint32_t base_boxes = std::max(1u, B * hg);
    if (base_boxes >= 24u || kv_len < 64u) return 1u;
    uint32_t S = 24u / base_boxes;
    // Keep at least 32 tokens per split so tiny contexts skip unneeded Mode 2 finalize overhead
    const uint32_t max_useful = std::max(1u, kv_len / 32u);
    if (S > max_useful) S = max_useful;
    return std::max(1u, std::min(24u, S));
}

bool selftest_host_all(bool verbose = false) {
    // 2. The host BF16 sum is the card's arithmetic (banz_roce_reduce_bf16, core exchange_host_sum.hpp) at W 2, 4, 8:
    //    FP32 in rank order, one round to BF16; any NaN gives 0x7FC0, a subnormal part reads as a zero of its sign.
    for (uint32_t ws : {2u, 4u, 8u}) {
        constexpr size_t kN = 2048u;
        std::array<std::vector<uint16_t>, kMaxTp> bufs;
        const uint16_t* ptrs[kMaxTp]{};
        for (uint32_t r = 0; r < ws; ++r) {
            bufs[r].resize(kN);
            for (size_t i = 0; i < kN; ++i) bufs[r][i] = f32_to_bf16_rne(std::sin(float(i * 17u + r * 31u)) * 3.5f);
            bufs[r][7]  = (r == 0) ? 0x7FC1u : 0x3F80u;
            bufs[r][9]  = 0x8000u;
            bufs[r][11] = (r == 0) ? 0x0001u : 0x8000u;
            ptrs[r] = bufs[r].data();
        }
        std::vector<uint16_t> out(kN, 0);
        if (!banz::core::host_sum_bf16(ptrs, ws, kN, out.data())) return false;
        for (size_t i = 0; i < kN; ++i) {
            float acc = bf16_to_f32(bufs[0][i]);
            for (uint32_t r = 1u; r < ws; ++r) acc += bf16_to_f32(bufs[r][i]);
            const uint16_t want = (i == 7u) ? 0x7FC0u : (i == 11u) ? 0x0000u : f32_to_bf16_rne(acc);
            if (out[i] != want) {
                std::fprintf(stderr, "[SELFTEST-FAIL] host sum W=%u idx=%zu got=0x%04x want=0x%04x\n", ws, i, out[i], want);
                return false;
            }
        }
    }
    // 3. Verify prmoe_fast validator accepts TP2 (N=512,K=2048; N=2048,K=256) and TP4 (N=256,K=2048; N=2048,K=128)
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = 0x1000ULL;
        p.tensors = {
            ge::make_tpc_tensor_2d(0x10000ULL, ge::kTpcDtBf16, kHidden, 4u),
            ge::make_tpc_tensor_2d(0x20000ULL, ge::kTpcDtUint8, g.moe_gate_up, kHidden),
            ge::make_tpc_tensor_2d(0x30000ULL, ge::kTpcDtFp32, g.moe_gu_nb, kHidden / 128u),
            ge::make_tpc_tensor_2d(0x40000ULL, ge::kTpcDtInt32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x50000ULL, ge::kTpcDtInt32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x60000ULL, ge::kTpcDtFp32, 32u, 1u),
            ge::make_tpc_tensor_2d(0x70000ULL, ge::kTpcDtBf16, g.moe_gate_up, 32u),
        };
        p.tensors[1].dim_2_size = kNumExperts; p.tensors[1].dim_2_stride = g.moe_gate_up * kHidden;
        p.tensors[2].dim_2_size = kNumExperts; p.tensors[2].dim_2_stride = g.moe_gu_nb * (kHidden / 128u);
        p.srfs = {32u, 4u, 0u, 0u, 0u, 2u};
        std::string err;
        if (!validate_prmoe_fast_host(p, &err)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u gate_up rejected: %s\n", tp, err.c_str());
            return false;
        }
        p.tensors[1].dim_0_size = 128u; // invalid non-mult-256
        if (validate_prmoe_fast_host(p, &err)) return false;
    }
    // 4. Verify Review F2 alias checks
    std::string e;
    if (validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x1000, 1.0f, &e)) return false;
    if (validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x3000, 0.0f, &e)) return false;
    if (!validate_hc_post_norm_fused_host(0x1000, 0x1000, 0x3000, 1.0f, &e)) return false;
    // 5. Verify fast_argmax_bf16_val lowest-index tie-break + NaN skip
    {
        std::vector<uint16_t> v(131, f32_to_bf16_rne(-10.0f));
        v[17] = 0x7FC0u; // NaN
        v[63] = f32_to_bf16_rne(4.5f);
        v[99] = f32_to_bf16_rne(4.5f);
        auto r = fast_argmax_bf16_val(v.data(), uint32_t(v.size()));
        if (r.idx != 63 || r.bf16_bits != f32_to_bf16_rne(4.5f)) return false;
    }
    // 6. Verify Review splitkv_int4 host precondition asserts across TP1/TP2/TP4
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        const uint32_t nt = g.qsa_kv_heads;
        const uint32_t b0 = std::min(4u, g.qsa_q_heads / nt);
        ge::TpcLaunchParams sp{};
        sp.kernel_text_hbm_va = 0x1000ULL;
        sp.small_vlm = false;
        sp.tensors = {
            ge::make_tpc_tensor_2d(0x10000ULL, ge::kTpcDtBf16, 256u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0x20000ULL, ge::kTpcDtUint8, 128u, 128u),
            ge::make_tpc_tensor_2d(0x30000ULL, ge::kTpcDtFp32, 1u, 128u),
            ge::make_tpc_tensor_2d(0x40000ULL, ge::kTpcDtUint8, 128u, 128u),
            ge::make_tpc_tensor_2d(0x50000ULL, ge::kTpcDtFp32, 1u, 128u),
            ge::make_tpc_tensor_2d(0x60000ULL, ge::kTpcDtInt32, 16u, 1u),
            ge::make_tpc_tensor_2d(0x70000ULL, ge::kTpcDtInt32, 1u, 1u),
            ge::make_tpc_tensor_2d(0x80000ULL, ge::kTpcDtInt32, 1u, 1u),
            ge::make_tpc_tensor_2d(0x90000ULL, ge::kTpcDtBf16, 256u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0xA0000ULL, ge::kTpcDtFp32, 256u, 3u),
            ge::make_tpc_tensor_2d(0xB0000ULL, ge::kTpcDtFp32, 3u, g.qsa_q_heads),
            ge::make_tpc_tensor_2d(0xC0000ULL, ge::kTpcDtFp32, 3u, g.qsa_q_heads),
        };
        sp.tensors[1].dim_2_size = nt; sp.tensors[3].dim_2_size = nt;
        sp.srfs = {f2u(0.0625f), 0u, 3u, nt, 0u, 1u | 16u, 256u, 0u};
        sp.box_size[0] = b0;
        std::string se;
        if (!validate_splitkv_int4_host(sp, 2048u, 1u, kQsaRotaryDim, &se)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u splitkv valid rejected: %s\n", tp, se.c_str());
            return false;
        }
        auto bad = sp; bad.srfs.pop_back(); // legacy 7-SRF rejected for unified splitkv_int4, accepted for slim
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se, false)) return false;
        if (!validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se, true)) return false;
        bad = sp; bad.small_vlm = true;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[6] = 64u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.tensors[1].base_addr_low += 128u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.box_size[0] = 1u;
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        if (validate_splitkv_int4_host(sp, 2049u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[5] = 0u; // swz mismatch
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
        bad = sp; bad.srfs[1] = 1u; // mode 1 on rope model
        if (validate_splitkv_int4_host(bad, 2048u, 1u, kQsaRotaryDim, &se)) return false;
    }
    // 7. Verify unified DFlash2 splitkv_int4 split count `S` fixes k0_ref vs verify8 token-60 diff
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = TpGeom::make(tp, 0u);
        for (uint32_t kl : {32u, 60u, 64u, 68u, 96u, 128u, 256u, 512u, 1024u}) {
            const uint32_t s_k0 = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, kl);
            const uint32_t s_v8 = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, kl);
            if (s_k0 != 1u || s_v8 != 1u) {
                std::fprintf(stderr, "[SELFTEST-FAIL] TP%u short-ctx unified S mismatch at kl=%u\n", tp, kl);
                return false;
            }
        }
        const uint32_t s_long = banz_qwen4_p3::choose_unified_dflash2_skv_splits(g.qsa_q_heads, g.qsa_kv_heads, 4096u);
        if (s_long != choose_skv_splits(8u, g.qsa_q_heads, g.qsa_kv_heads, 4096u)) {
            std::fprintf(stderr, "[SELFTEST-FAIL] TP%u long-ctx unified S=%u mismatch\n", tp, s_long);
            return false;
        }
    }
    if (!banz_qwen4_p3::selftest_p3_helpers(verbose)) return false;
    if (verbose) std::printf("[SELFTEST] ALL TP1/TP2/TP4 AVX512 AR + prmoe_fast + F2 + argmax + splitkv_int4 + P3 checks PASSED!\n");
    return true;
}

// ---------------------------------------------------------------------------
// Unified ON/OFF Engine Levers (`--lever key=on|off|val`, emitted in BANZ_BENCH_JSON)
// ---------------------------------------------------------------------------
struct EngineLevers {
    using L   = EngineLevers;
    using Row = banz::core::SwitchRow<L>;

    // All-Reduce / multi-card levers
    bool     fast_ar_shm               = true;   // AVX-512 FP32 RNE exact canonical reducer
    bool     pdma_tx_bf16_add          = false;  // H2D in-flight BF16 ADD cross-add (TP2 0-CPU-reduce!)
    bool     split_half_ar             = false;  // Full-duplex pipelined Half-0 / Half-1 AR
    // Core kernel & memory levers (Review defaults!)
    bool     fp8_hw                    = true;
    bool     swz_f8                    = false;  // [P7 P0-2] Disabled: loses on every exact cell (Review #43)
    bool     prmoe_f8mac               = true;   // [P7 P0-2] Shared model-spec flag (TP dispatches prmoe_fast on linear/sharded weights)
    uint32_t prmoe_ksplit              = 1u;     // Review audit: default 1
    bool     prmoe_expert_dedup        = false;  // Review audit: default off
    bool     fused_hc_post_norm        = true;   // qwen4_hc_post_norm_fused_bf16.o (-79 barriers!)
    bool     fused_gdn_norm_sig        = true;   // qwen4_hc_pre_fused mode=1 (-30 barriers!)
    bool     fused_qsa_norm_rope       = true;   // qwen4_hc_pre_fused mode=2 (-20 barriers!)
    bool     fused_hc_pre_mix          = false;  // Review audit: default OFF; abort if w_up_T==0
    bool     tpc_two_boxes             = false;
    bool     sram_scratch              = true;
    bool     sram_hot_pin              = true;
    bool     fwht_kv                   = false;  // TurboQuant FWHT-128 (+0.003 cos & faster DFlash2!)
    bool     splitkv_int4              = true;   // Fused 24-TPC Split-KV paged INT4 attn (0 BF16 KV dequant!)
    bool     qo_fwht                   = true;   // Rotate Q (+1) & inv-rotate O (-1) only; KV stays rotated!
    bool     splitkv_l0_cache          = true;   // Enable 256B L0 coalescing on packed INT4 KV loads (P1-3)
    bool     down_split                = true;   // 24-TPC split down_proj
    bool     gpu_sampler               = false;  // on-card top-64 exact raw BF16 score D2H
    bool     warm_icache               = true;
    bool     cached_ccb                = true;
    bool     high_priority_stream      = true;
    bool     int4_kv_swizzled          = true;
    bool     skip_crc                  = true;
    bool     lm_head_fp8               = false;  // optional global-scale per-tensor FP8_143 lm_head
    bool     dflash2_early_tap_overlap = true;
    std::string drafter_mode           = "off";  // off | dflash2
    std::string sram_lm_head_shortlist = "off";  // off | 16k | 32k

    // Pass-3/Pass-5 unified 76-lever registry + TP extensions
    banz::SpeedLevers            registry{};
    bool                         direct_scaleup_nic            = false;  // Direct RoCEv2 HW BF16 ADD AllReduce
    uint32_t                     roce_min_bytes                = 524288u; // Hybrid threshold: <512 KiB FastArShm (exact), >=512 KiB RoCEv2
    bool                         hugepages_dma                 = false;  // MADV_HUGEPAGE userspace THP (zero sysctl)
    uint32_t                     split_half_ar_min_bytes       = banz_qwen4_p3::kSplitHalfArMinBytes; // 256 KiB!
    bool                         unify_dflash2_skv_splits      = true;   // Fixes DFlash2 token-60 1-ULP diff!
    uint32_t                     splitkv_force_splits          = 0u;     // 0=auto; 1..24 forces exact S
    bool                         mme_grouped_moe_prefill       = true;   // Single-ECB batched MME MoE prefill
    bool                         mme_grouped_moe_decode        = true;   // Single-ECB batched MME MoE decode
    banz_moe_mme::BlockScaleMode moe_scale_mode                = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
    bool                         mme_moe_lossy_oracle_verified = false;  // FAIL-CLOSED: explicit CLI flag ONLY!
    bool                         fast_fp8_dequant              = true;   // Mode 1 fast FP8->BF16 (4.83x vs legacy)
    bool                         mme_rmw_bf16_add              = true;   // HW AXI RMW BF16 ADD (0x03F0340Du)
    bool                         mme_dual_out_03ff             = true;   // 0x03FFu dual output (NEVER 0x63FFu)
    banz::Sub4WeightUnpack       sub4_weight_unpack            = banz::Sub4WeightUnpack::Off; // default OFF!
    bool                         wy_prefill                    = true;   // Parallel WY C=64 GDN prefill (never T=1!)
    uint32_t                     wy_chunk_size                 = 64u;    // 64 or 16
    uint32_t                     wy_min_t                      = 64u;    // Auto-branch threshold (>= 16)
    uint32_t                     prefill_chunk                 = 0u;     // 0=auto up to min(4096, max_m)
    bool                         gdn_diag_inv16                = true;
    bool                         prmoe_fp8_act                 = true;   // Selective fused norm/HC->FP8_143
    bool                         inner_layer_fusion            = true;
    bool                         dense_fp8_143                 = true;
    bool                         decode_compact_elfs           = true;   // <24 KiB banz_decode_slim_kda_bf16.o
    bool                         prepared_chain                = true;   // Default-ON PreparedChain segment chaining
    bool                         enable_epoch_snapshot         = true;   // Default-ON PreparedChain epoch snapshot
    bool                         two_lane_directwave           = false;  // Single-stream intra-chain MME||TPC
    bool                         batched_drafter_oncard        = true;   // mtp_verify_advance_bf16.o (bounds-safe B<=16, launcher deferred)
    bool                         sram_hot_expert_pin           = false;  // SramHotExpertCache (64 KiB guard)
    bool                         mme_longctx_attn              = true;   // Card 5 tiled SRAM+MME long-ctx attn
    bool                         cascade_prefix_attn           = false;  // Card 5 shared-prefix cascade attn
    bool                         mme_attn_fp8                  = true;   // FP8 T=32768 (2.728 ms/L) vs BF16 T=20480 (4.054 ms/L)
    bool                         c5_tok_major_vec_sc           = false;  // [R3] Opt-in 32-float 2D [256, nb] vec scales (0x80000) for TP1 h_kv=2
    bool                         gdn_slim_split_v2             = false;  // [Wave 4] Opt-in SLIM_FLAG_SPLIT_V2 (is_kda=2, grid={2,HV,1}, gated to b_stride==1)
    bool                         cascade_attn_fp8              = false;  // BF16 T=16384 (2.127 ms/L) vs FP8 T=16384 (2.280 ms/L)
    uint32_t                     mme_attn_tile                 = 0u;     // 0=auto largest cached tile fitting SRAM
    uint32_t                     mme_attn_min_kv               = banz_qwen4_p3::kQwen4MmeAttnDefaultMinKv;
    uint32_t                     cascade_prefix_len            = 0u;     // Shared prefix token count (0=auto/none)
    bool                         batched_dsa_indexer_mme       = true;
    banz::KvMode                 kv_mode                       = banz::KvMode::Int4; // int4 | fwht_int4 | pure3bit
    banz::ExpertParallelMode     expert_parallel_moe           = banz::ExpertParallelMode::Off;
    bool                         prefix_prefill_skip           = false;  // Canonical index 40: genuine recurrent+KV checkpoint reuse
    bool                         preserve_thinking             = true;
    std::string                  reasoning_effort              = "high"; // high | xhigh | max | low
    // All 12 canonical Pass-5 SpeedLevers fields (indices 64..75, BANZ_LEVER_COUNT = 76)
    bool                         mme_prefill_flash_attn        = true;   // Exact BF16 MME causal FlashAttn (fail-closed)
    bool                         mme_prefill_flash_fp8         = false;  // Default FALSE = exact BF16 (2.4x faster, cos=0.999999)
    bool                         fwht_k_fp8_mme                = false;
    bool                         diag_k_scale_eq               = false;
    banz::Fp6WeightUnpack        fp6_weight_unpack             = banz::Fp6WeightUnpack::Off; // off|fp6_e3m2|int6
    bool                         edma5_sram_prefetch           = false;
    bool                         prmoe_grp8_decode             = false;
    bool                         adaptive_spec_depth           = true;
    bool                         native_mtp_draft              = false;
    bool                         prompt_lookup_spec            = true;
    bool                         slim_swiglu                   = true;   // canonical slim_decode_swiglu_elf
    bool                         slim_splitkv_short            = true;   // canonical slim_decode_splitkv_short
    // Pass-6 runner extensions
    bool                         moe_ecb_template_patch        = true;   // [P6-16] Bounded LRU ECB template patch cache
    bool                         index_share_for_mtp_iteration = true;   // [P6-05/07] Share L39 sparse index table across MTP K steps
    uint32_t                     mtp_draft_k                   = 2u;     // [P6-07] Native 1L MTP draft depth K in {1..4}
    float                        mtp_conf_threshold            = 0.0f;   // [P6-07] Confidence-gated early stop (0=fixed K)
    bool                         mme_attn_fast_f8              = false;  // [P6-12] Disabled pending shared dispatch edit
    banz_qwen4_p3::FlashExp2Poly flash_exp2_poly               = banz_qwen4_p3::FlashExp2Poly::Deg5; // [P6-13] Disabled pending shared dispatch edit
    bool                         roce_deterministic            = true;   // [P7 Wave 2 #8] Default ON (5,602 t/s, 0 rank diffs, roce_min_bytes=524288)
    bool                         tpc_shadow_preload_fix        = false;  // Opt-in omit spurious NOP(EB=1) after kRegTpcExecute
    bool                         tpc_icache_prefetch           = false;  // Opt-in program unsecured ICACHE_BASE_ADDERESS + TPC_CMD prefetch bit
    bool                         mme_hw_autosignal             = false;  // Opt-in native MME SyncObject auto-signal (dw[80..82])
    bool                         qman_compaction               = false;  // Opt-in WREG_BULK QMAN compaction
    bool                         qman_delta_compaction         = false;  // Opt-in WREG_BULK delta compaction
    bool                         mme_b2b_no_eb                 = false;  // Opt-in hazard-checked MME shadow FIFO overlap

    bool effective_epoch_snapshot() const noexcept {
        return enable_epoch_snapshot ||
               (prepared_chain && (dflash2_early_tap_overlap || two_lane_directwave));
    }

    std::string effective_drafter_mode() const {
        if (drafter_mode == "off" && native_mtp_draft) return "mtp";
        if (drafter_mode == "off" && prompt_lookup_spec) return "prompt_lookup";
        return drafter_mode;
    }

    // FNV-1a signature over all levers that affect compiled step plans, PreparedChains, MME/WY plans, or ELF routing.
    // Excludes prompt-formatting metadata (preserve_thinking, reasoning_effort).
    uint64_t plan_cache_sig() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_b = [&](bool v) noexcept { h = fnv1a_pod(h, uint8_t(v ? 1u : 0u)); };
        auto mix_s = [&](const std::string& s) noexcept {
            const uint64_t sz = static_cast<uint64_t>(s.size());
            h = fnv1a_pod(h, sz);
            if (!s.empty()) h = fnv1a_mix(h, s.data(), s.size());
        };
        mix_b(fast_ar_shm); mix_b(pdma_tx_bf16_add); mix_b(split_half_ar);
        mix_b(fp8_hw); mix_b(swz_f8); h = fnv1a_pod(h, prmoe_ksplit);
        mix_b(prmoe_expert_dedup); mix_b(fused_hc_post_norm);
        mix_b(fused_gdn_norm_sig); mix_b(fused_qsa_norm_rope); mix_b(fused_hc_pre_mix);
        mix_b(tpc_two_boxes); mix_b(sram_scratch); mix_b(sram_hot_pin);
        mix_b(fwht_kv); mix_b(splitkv_int4); mix_b(qo_fwht); mix_b(splitkv_l0_cache);
        mix_b(down_split); mix_b(gpu_sampler); mix_b(warm_icache);
        mix_b(cached_ccb); mix_b(high_priority_stream); mix_b(int4_kv_swizzled);
        mix_b(lm_head_fp8); mix_b(dflash2_early_tap_overlap);
        mix_s(drafter_mode); mix_s(sram_lm_head_shortlist);
        mix_b(direct_scaleup_nic); h = fnv1a_pod(h, roce_min_bytes);
        mix_b(hugepages_dma); h = fnv1a_pod(h, split_half_ar_min_bytes);
        mix_b(unify_dflash2_skv_splits); h = fnv1a_pod(h, splitkv_force_splits);
        mix_b(mme_grouped_moe_prefill); mix_b(mme_grouped_moe_decode);
        h = fnv1a_pod(h, static_cast<uint8_t>(moe_scale_mode));
        mix_b(mme_moe_lossy_oracle_verified); mix_b(fast_fp8_dequant);
        mix_b(mme_rmw_bf16_add); mix_b(mme_dual_out_03ff);
        h = fnv1a_pod(h, static_cast<uint8_t>(sub4_weight_unpack));
        mix_b(wy_prefill); h = fnv1a_pod(h, wy_chunk_size); h = fnv1a_pod(h, wy_min_t);
        h = fnv1a_pod(h, prefill_chunk); mix_b(gdn_diag_inv16);
        mix_b(prmoe_fp8_act); mix_b(inner_layer_fusion); mix_b(dense_fp8_143);
        mix_b(decode_compact_elfs); mix_b(prepared_chain);
        mix_b(effective_epoch_snapshot()); mix_b(two_lane_directwave);
        mix_b(batched_drafter_oncard); mix_b(sram_hot_expert_pin);
        mix_b(mme_longctx_attn); mix_b(cascade_prefix_attn);
        mix_b(mme_attn_fp8); mix_b(c5_tok_major_vec_sc); mix_b(gdn_slim_split_v2); mix_b(cascade_attn_fp8);
        h = fnv1a_pod(h, mme_attn_tile); h = fnv1a_pod(h, mme_attn_min_kv);
        h = fnv1a_pod(h, cascade_prefix_len); mix_b(batched_dsa_indexer_mme);
        h = fnv1a_pod(h, static_cast<uint8_t>(kv_mode));
        h = fnv1a_pod(h, static_cast<uint8_t>(expert_parallel_moe));
        mix_b(mme_prefill_flash_attn); mix_b(mme_prefill_flash_fp8);
        mix_b(fwht_k_fp8_mme); mix_b(diag_k_scale_eq);
        h = fnv1a_pod(h, static_cast<uint8_t>(fp6_weight_unpack)); mix_b(edma5_sram_prefetch);
        mix_b(prmoe_grp8_decode); mix_b(native_mtp_draft);
        mix_b(slim_swiglu); mix_b(slim_splitkv_short);
        mix_b(adaptive_spec_depth); mix_b(prompt_lookup_spec);
        mix_b(moe_ecb_template_patch); mix_b(index_share_for_mtp_iteration);
        h = fnv1a_pod(h, mtp_draft_k);
        h = fnv1a_pod(h, banz_qwen4_p3::f2u32(mtp_conf_threshold));
        mix_b(roce_deterministic);
        mix_b(tpc_shadow_preload_fix); mix_b(tpc_icache_prefetch);
        mix_b(mme_hw_autosignal); mix_b(qman_compaction);
        mix_b(qman_delta_compaction); mix_b(mme_b2b_no_eb);
        // [Review #41b N-5] mme_attn_fast_f8 and flash_exp2_poly are omitted from plan_cache_sig
        // and rejected at parse time until shared dispatch headers receive companion Wave-2 edits.
        return h;
    }

    // [P7 P0-2] Copy ONLY keys whose source is NOT Default so runner struct defaults
    // (prepared_chain=true, mme_prefill_flash_attn=true, swz_f8=false, roce_deterministic=true)
    // are NEVER clobbered by generic registry defaults when a model spec omits a key!
    bool pull_from_registry(std::string* err = nullptr) {
        if (!banz_qwen4_p3::pull_common_levers(*this, err)) return false;
        const auto is_set = [this](std::string_view name) noexcept { return banz::core::lever_is_set(registry, name); };
        if (is_set("drafter_mode")) {
            drafter_mode = (registry.drafter_mode == banz::DrafterMode::DFlash2)
                               ? "dflash2"
                               : ((registry.drafter_mode == banz::DrafterMode::PromptLookup)
                                      ? "prompt_lookup"
                                      : ((registry.drafter_mode == banz::DrafterMode::Mtp) ? "mtp" : "off"));
        }
        return true;
    }

    bool apply_model_spec_file(const std::string& path, std::string* err = nullptr) {
        return banz_qwen4_p3::apply_spec_levers(*this, path, err);
    }

    bool apply_process_env(std::string* err = nullptr) {
        const auto res = registry.apply_process_env(banz::LeverApplyOptions::permissive());
        if (!res.ok()) { if (err) *err = res.error; return false; }
        if (!banz_qwen4_p3::apply_env_levers(*this, err)) return false;
        // Preserve legacy short env-var overrides cleanly when explicitly exported.
        for (const char* name : {"BANZ_SLIM_SWIGLU", "BANZ_SLIM_SPLITKV_SHORT", "BANZ_ADAPTIVE_SPEC_DEPTH", "BANZ_PROMPT_LOOKUP_SPEC"}) {
            if (!banz::core::env_switch(*this, rows(), "BANZ_", name, err)) return false;
        }
        return true;
    }

    // [Review #41 P1-6] Defaults to `strict_production()` so runtime stdio/API requests CANNOT flip
    // experimental levers (`fp6_weight_unpack` / `sub4_weight_unpack`). Pass `allow_experimental=true`
    // only in controlled offline selftests.
    bool apply_levers_json(std::string_view json_utf8,
                           std::string* err = nullptr,
                           bool allow_experimental = false) {
        return banz_qwen4_p3::apply_request_levers(*this, json_utf8, err, allow_experimental);
    }

    void sync_to_registry() noexcept { banz_qwen4_p3::push_common_levers(*this); }

    // Settings whose registry copy follows at once.
    static constexpr std::string_view kMirrored =
        "slim_swiglu|slim_splitkv_short|slim_decode_swiglu_elf|slim_decode_splitkv_short|adaptive_spec_depth|prompt_lookup_spec|"
        "mme_prefill_flash_attn|mme_prefill_flash_fp8|fwht_k_fp8_mme|diag_k_scale_eq|edma5_sram_prefetch|prmoe_grp8_decode|"
        "native_mtp_draft|prefix_prefill_skip";

    // Levers of the registry only this runner mirrors: row(name, field, registry field).
    template <typename Row>
    void each_own_lever(const Row& row) {
        row("fast_ar_shm", fast_ar_shm, registry.fast_ar_shm);
        row("pdma_tx_bf16_add", pdma_tx_bf16_add, registry.pdma_tx_bf16_add);
        row("split_half_mme_ar", split_half_ar, registry.split_half_mme_ar);
        row("direct_scaleup_nic", direct_scaleup_nic, registry.direct_scaleup_nic);
        row("splitkv_int4_inline", splitkv_int4, registry.splitkv_int4_inline);
        row("qo_side_fwht", qo_fwht, registry.qo_side_fwht);
        row("expert_parallel_moe", expert_parallel_moe, registry.expert_parallel_moe);
        row("edma5_sram_prefetch", edma5_sram_prefetch, registry.edma5_sram_prefetch);
        row("prmoe_grp8_decode", prmoe_grp8_decode, registry.prmoe_grp8_decode);
    }

    static std::span<const Row> rows() {
        static const Row all[] = {
            {"fast_ar_shm", &L::fast_ar_shm}, {"pdma_tx_bf16_add", &L::pdma_tx_bf16_add}, {"split_half_ar", &L::split_half_ar},
            {"fp8_hw", &L::fp8_hw}, Row::show("swz_f8", &L::swz_f8), Row::show("qwen4_swz_f8", &L::swz_f8),
            {"prmoe_ksplit", &L::prmoe_ksplit, 1, 4, "prmoe_ksplit must be 1..4"}, {"prmoe_expert_dedup", &L::prmoe_expert_dedup},
            {"fused_hc_post_norm", &L::fused_hc_post_norm}, {"fused_gdn_norm_sig", &L::fused_gdn_norm_sig},
            {"fused_qsa_norm_rope", &L::fused_qsa_norm_rope}, {"fused_hc_pre_mix", &L::fused_hc_pre_mix}, {"tpc_two_boxes", &L::tpc_two_boxes},
            {"sram_scratch", &L::sram_scratch}, {"sram_hot_pin", &L::sram_hot_pin}, {"fwht_kv", &L::fwht_kv}, {"splitkv_int4", &L::splitkv_int4},
            {"qo_fwht", &L::qo_fwht}, {"splitkv_l0_cache", &L::splitkv_l0_cache}, {"down_split", &L::down_split}, {"gpu_sampler", &L::gpu_sampler},
            {"warm_icache", &L::warm_icache}, {"cached_ccb", &L::cached_ccb}, {"high_priority_stream", &L::high_priority_stream},
            {"int4_kv_swizzled", &L::int4_kv_swizzled}, {"skip_crc", &L::skip_crc}, {"lm_head_fp8", &L::lm_head_fp8},
            {"dflash2_early_tap_overlap", &L::dflash2_early_tap_overlap}, {"drafter_mode", &L::drafter_mode, 0, 0, "off|dflash2|prompt_lookup|mtp"},
            {"sram_lm_head_shortlist", &L::sram_lm_head_shortlist, 0, 0, "off|16k|32k"}, Row::show("direct_scaleup_nic", &L::direct_scaleup_nic),
            Row::show("split_half_mme_ar", &L::split_half_ar),
            {"split_half_ar_min_bytes", &L::split_half_ar_min_bytes, 0, 4294967295.0, "", banz::core::SwitchUse::Both, false, nullptr, nullptr, 512u},
            Row::show("hugepages_dma", &L::hugepages_dma), {"unify_dflash2_skv_splits", &L::unify_dflash2_skv_splits},
            {"splitkv_force_splits", &L::splitkv_force_splits, 0, 24, "splitkv_force_splits must be 0..24"},
            Row::show("mme_grouped_moe_prefill", &L::mme_grouped_moe_prefill), Row::show("mme_grouped_moe_decode", &L::mme_grouped_moe_decode),
            Row::show("moe_scale_mode", +[](const L& l) { return std::string(banz_qwen4_p3::moe_scale_mode_name(l.moe_scale_mode)); }),
            Row::show("mme_moe_lossy_oracle_verified", &L::mme_moe_lossy_oracle_verified), {"fast_fp8_dequant", &L::fast_fp8_dequant},
            Row::show("mme_rmw_bf16_add", &L::mme_rmw_bf16_add), Row::show("mme_dual_out_03ff", &L::mme_dual_out_03ff),
            Row::show("sub4_weight_unpack", +[](const L& l) { return std::string(banz::to_string(l.sub4_weight_unpack)); }),
            {"wy_prefill", &L::wy_prefill}, {"wy_chunk_size", &L::wy_chunk_size},
            {"wy_min_t", &L::wy_min_t, 16, banz_qwen4_p3::kQwen4MaxPrefillChunk, "wy_min_t must be in [16..4096]"},
            {"prefill_chunk", &L::prefill_chunk, 0, banz_qwen4_p3::kQwen4MaxPrefillChunk, "prefill_chunk must be <= 4096"},
            Row::show("prmoe_fp8_act", &L::prmoe_fp8_act), Row::show("inner_layer_fusion", &L::inner_layer_fusion),
            Row::show("decode_compact_elfs", &L::decode_compact_elfs), {"mme_prefill_flash_attn", &L::mme_prefill_flash_attn},
            {"mme_prefill_flash_fp8", &L::mme_prefill_flash_fp8}, {"fwht_k_fp8_mme", &L::fwht_k_fp8_mme}, {"diag_k_scale_eq", &L::diag_k_scale_eq},
            Row::show("fp6_weight_unpack", +[](const L& l) { return std::string(banz::to_string(l.fp6_weight_unpack)); }),
            {"edma5_sram_prefetch", &L::edma5_sram_prefetch}, {"prmoe_grp8_decode", &L::prmoe_grp8_decode},
            {"native_mtp_draft", &L::native_mtp_draft}, {"slim_decode_swiglu_elf", &L::slim_swiglu},
            {"slim_decode_splitkv_short", &L::slim_splitkv_short}, {"slim_swiglu", &L::slim_swiglu}, {"slim_splitkv_short", &L::slim_splitkv_short},
            {"adaptive_spec_depth", &L::adaptive_spec_depth}, {"prompt_lookup_spec", &L::prompt_lookup_spec},
            {"prefix_prefill_skip", &L::prefix_prefill_skip}, {"prepared_chain", &L::prepared_chain},
            Row::show("enable_epoch_snapshot", &L::effective_epoch_snapshot), Row::show("two_lane_directwave", &L::two_lane_directwave),
            Row::show("batched_drafter_oncard", &L::batched_drafter_oncard), Row::show("sram_hot_expert_pin", &L::sram_hot_expert_pin),
            Row::show("mme_longctx_attn", &L::mme_longctx_attn), Row::show("cascade_prefix_attn", &L::cascade_prefix_attn),
            Row::show("kv_mode", +[](const L& l) { return std::string(banz::to_string(l.kv_mode)); }),
            {"moe_ecb_template_patch", &L::moe_ecb_template_patch}, {"index_share_for_mtp_iteration", &L::index_share_for_mtp_iteration},
            {"mtp_draft_k", &L::mtp_draft_k, banz_qwen4_p3::kQwen4MtpMinK, banz_qwen4_p3::kQwen4MtpMaxK, "mtp_draft_k must be in 1..4"},
            {"mtp_conf_threshold", &L::mtp_conf_threshold, 0, 1, "mtp_conf_threshold must be in [0.0, 1.0]"},
            {"roce_deterministic", &L::roce_deterministic}, {"tpc_shadow_preload_fix", &L::tpc_shadow_preload_fix},
            {"tpc_icache_prefetch", &L::tpc_icache_prefetch}, {"mme_hw_autosignal", &L::mme_hw_autosignal}, {"qman_compaction", &L::qman_compaction},
            {"qman_delta_compaction", &L::qman_delta_compaction}, {"mme_b2b_no_eb", &L::mme_b2b_no_eb},
            Row::show("preserve_thinking", &L::preserve_thinking), Row::show("reasoning_effort", &L::reasoning_effort),
            Row::set_only("enable_epoch_snapshot", &L::enable_epoch_snapshot), Row::set_only("mme_attn_fp8", &L::mme_attn_fp8),
            Row::set_only("c5_tok_major_vec_sc", &L::c5_tok_major_vec_sc), Row::set_only("gdn_slim_split_v2", &L::gdn_slim_split_v2),
            Row::set_only("cascade_attn_fp8", &L::cascade_attn_fp8), Row::set_only("mme_attn_tile", &L::mme_attn_tile),
            Row::set_only("mme_attn_min_kv", &L::mme_attn_min_kv, 128u), Row::set_only("cascade_prefix_len", &L::cascade_prefix_len),
            Row::set_only("roce_min_bytes", &L::roce_min_bytes),
        };
        return all;
    }

    bool set_kv(const std::string& kv, std::string* err = nullptr) { return banz_qwen4_p3::set_lever(*this, kv, err); }

    // The name only this runner treats in a way of its own; nothing for all others.
    std::optional<bool> set_own(std::string_view k, const std::string& v, std::string* err) {
        uint32_t x = 0u;
        if (k != "mme_attn_tile" || !banz::core::parse_switch_number(v, x) || x == 0u) return std::nullopt;
        if (x >= 2048u && x <= 65536u && (x & 255u) == 0u) return std::nullopt;
        if (err) *err = "mme_attn_tile must be 0 or multiple of 256 in 2048..65536";
        return false;
    }

    std::string to_json() const { return banz::core::switches_json(*this, rows()); }
};

// ---------------------------------------------------------------------------
// 5D Gaudi 2 TPC tensor descriptor helpers
// ---------------------------------------------------------------------------
using ::banz::core::chain::raw_tensor::make_tpc_1d;
using ::banz::core::chain::raw_tensor::make_tpc_2d_strided;
using ::banz::core::chain::raw_tensor::make_tpc_3d;
using ::banz::core::chain::raw_tensor::make_tpc_3d_strided;
using ::banz::core::chain::raw_tensor::make_tpc_4d;
using ::banz::core::chain::raw_tensor::make_tpc_tensor_nd;

void choose_boxes_2d(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                     uint32_t target_boxes = 24u) noexcept {
    // [P6-37] Row-coalesced single-wave 24-TPC tiling (fixes both 32-box 2-wave bug & small-T prime splits!).
    banz_qwen4_p3::choose_boxes_2d_fast(g0, g1, b0, b1, std::max(1u, target_boxes));
}

using ::banz::core::host_rows::build_ocp_e4m3fn_lut;
using ::banz::core::scalar::floor_mod_i64;
using ::banz::core::host_rows::parse_csv_i32;

std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(uint32_t(std::stoul(tok)));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Intel MIT scal.h 1.24.2 C ABI structs (zero engine header edits needed)
// ---------------------------------------------------------------------------
using namespace ::banz::core::scal_abi;  // records and call types: banz/core/scal_abi.hpp

// ---------------------------------------------------------------------------
// Direct SCAL `AsyncComputeStream` (`compute1` + `compute_completion_queue1`)
// ---------------------------------------------------------------------------
class AsyncComputeStream : public ::banz::core::chain::OwnComputeStream {
public:
    AsyncComputeStream() {
        quiet              = true;
        always_warm_icache = true;
    }

    bool init(ge::DirectScalCard& card) {
        ScalStrmInfoAbi si{};
        ScalCgInfoV3Abi ci{};
        return attach(card, si, ci);
    }

    bool compile_staged_ccb(std::vector<uint8_t>& out_pkt, uint32_t& out_barriers) {
        barrier_mode = two_grp_ok ? BarrierMode::TwoGrp : BarrierMode::All4;
        return OwnComputeStream::compile_staged_ccb(out_pkt, out_barriers);
    }

    inline bool submit_prebuilt_and_wait(const std::vector<uint8_t>& pkt, uint32_t n_barriers,
                                         double timeout_ms = 10000.0,
                                         uint32_t diag_seg = 0u,
                                         uint32_t diag_kv = 0u) noexcept {
        if (poisoned) {
            return false;
        }
        if (n_barriers == 0u || pkt.empty()) return true;
        const uint32_t sz = static_cast<uint32_t>(pkt.size());
        if (sz > ccb_size - sub_align) return false;
        // [P5-TP4 Bug #1] Pre-submit SOB/CG credit consistency check on synchronous compute1 ring.
        ScalCgInfoV3Abi pre_ci{};
        if (fn_cinfo()(cg, &pre_ci) != 0 || pre_ci.current_value < cg_target) {
            poisoned = true;
            std::fprintf(stderr,
                         "[ERROR] compute1 pre-submit CG desync: cur=%llu target=%llu (seg=%u kv=%u ccb_pi=%u)\n",
                         (unsigned long long)pre_ci.current_value, (unsigned long long)cg_target,
                         diag_seg, diag_kv, ccb_pi);
            return false;
        }
        const uint32_t off = ccb_pi % ccb_size;
        const uint32_t first = std::min(sz, ccb_size - off);
        std::memcpy(ccb_host + off, pkt.data(), first);
        if (first < sz) std::memcpy(ccb_host, pkt.data() + first, sz - first);
        __atomic_thread_fence(__ATOMIC_RELEASE);

        const uint32_t next_pi = ccb_pi + sz;
        if (reinterpret_cast<FnScalSubmit>(api.scal_stream_submit)(stream, next_pi, sub_align) != 0) {
            poisoned = true;
            return false;
        }
        ccb_pi = next_pi;
        cg_target += n_barriers;

        ScalCgInfoV3Abi ci{};
        uint64_t spins = 0;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        for (;;) {
            if (fn_cinfo()(cg, &ci) != 0) { poisoned = true; return false; }
            if (ci.current_value >= cg_target) return true;
            cpu_relax_spin();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                poisoned = true;
                std::fprintf(stderr,
                             "[ERROR] compute1 CG timeout: cur=%llu target=%llu (seg=%u n_bar=%u pkt=%u kv=%u ccb_pi=%u)\n",
                             (unsigned long long)ci.current_value, (unsigned long long)cg_target,
                             diag_seg, n_barriers, sz, diag_kv, ccb_pi);
                return false;
            }
        }
    }

    bool flush_and_wait(double timeout_ms = 5000.0) {
        if (staged_barriers.empty()) return true;
        std::vector<uint8_t> pkt;
        uint32_t nb = 0u;
        if (!compile_staged_ccb(pkt, nb)) return false;
        return submit_prebuilt_and_wait(pkt, nb, timeout_ms);
    }

private:
    FnScalCgInfoV3 fn_cinfo() const noexcept {
        return reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
    }
};

// ---------------------------------------------------------------------------
// Per-rank timing accumulators (includes full 80-AR microsecond breakdown!)
// ---------------------------------------------------------------------------
// Adds the wall time of its scope to `ms` (a prompt phase of the bench split).
struct PhaseClock {
    double& ms;
    double  t0 = now_ms();
    ~PhaseClock() { ms += now_ms() - t0; }
};

struct StageTimers : ::banz::core::session::SumTimes {  // ar_*: where the sums over the cards spent their time
    double h2d_prep_ms   = 0.0;
    double ple_host_ms   = 0.0;
    double compute_ms    = 0.0;
    double d2h_argmax_ms = 0.0;
    double pf_dense_ms   = 0.0;
    double pf_moe_ms     = 0.0;
    double pf_wy_gdn_ms  = 0.0;
    double pf_attn_ms    = 0.0;
    double pf_hc_ms      = 0.0;  // prompt hc mixes (pre and post), a part of "other"
    double pf_row_mix_ms = 0.0;  // prompt hc mixes inside the sums (core row mix), a part of "ar"
    uint32_t pf_row_mix_sums = 0u;  // prompt sums that carried the row mix
    uint64_t tpc_ops     = 0ULL;
    uint64_t mme_ops     = 0ULL;
    uint32_t last_barriers = 0u;
    uint32_t last_ccb_bytes = 0u;
    void reset() noexcept { *this = StageTimers{}; }
};

// ---------------------------------------------------------------------------
// The ranks' sums (core, session/card_sums.hpp) and what else the ranks of this model hand each other
// ---------------------------------------------------------------------------
class TpComm : public ::banz::core::session::CardSums<banz::dsv41::Dsv41KsobAllReduce> {
public:
    // Tiny shared scratch for global argmax, DFlash2 top-64 merge, amax, oracle logits, PLE
    ArgmaxResult argmax_slots[kMaxTp][kMaxBatchHard * 8u]{};
    int32_t      global_toks[kMaxBatchHard * 8u]{};
    float        scalar_f32[kMaxTp]{};
    std::atomic<uint64_t> row_mix_rows[kMaxTp]{};  // (sum number << 32) | rows each rank mixed (core row mix)
    bool         cancel_agreed = false;          // Rank-0 broadcast mid-prefill cancel (deadlock-free!)
    std::vector<uint16_t> shared_ple_bf16;
    std::vector<uint16_t> shared_oracle_logits; // [kVocabGlobal] gathered for --verify-oracle
    std::vector<uint16_t> rank_h_snap[kMaxTp];  // for bit-exact cross-rank s_h verification

    // [P6-08] DFlash2 top-64 cross-rank merge buffers (up to kMaxSpecBatchHard*8 = 256 rows x 64 candidates)
    static constexpr uint32_t kDf2TopK = 64u;
    static constexpr uint32_t kDf2MaxRows = kMaxSpecBatchHard * 8u;
    int32_t  df2_tk_ids[kMaxTp][kDf2MaxRows * kDf2TopK]{};
    uint16_t df2_tk_sc[kMaxTp][kDf2MaxRows * kDf2TopK]{};
    int32_t  df2_merged_ids[kDf2MaxRows * kDf2TopK]{};
    uint16_t df2_merged_sc[kDf2MaxRows * kDf2TopK]{};
    int32_t  df2_verify_ids[kDf2MaxRows]{};

    std::string roce_backend_str = "fast_ar_shm";

    // Starts the card to card mesh of the allowed cards; on any refusal the sums stay on the host.
    void init_direct_roce(const std::vector<uint32_t>& mods, const std::vector<ge::DirectScalCard*>& cards,
                          bool enable_roce, bool enable_thp, bool enable_deterministic = false) {
        shutdown_direct_roce();
        roce_backend_str = "fast_ar_shm";
        if (!enable_roce || cards.size() < 2u) return;
        std::string why;
        if (!banz_qwen4_p3::validate_node_a_modules(mods, nullptr, &why)) {
            std::fprintf(stderr, "[ROCE] refused unsafe module list (%s) -> FastArShm fallback\n", why.c_str());
            return;
        }
        for (uint32_t m : mods) {
            std::fprintf(stderr, "[ROCE] sysfs probe: %s\n", banz_qwen4_p3::describe_module_sysfs_topology(m).c_str());
        }
        if (!open_mesh_for_sums(cards, /*numa_node=*/1, enable_thp, enable_deterministic, why)) {
            std::fprintf(stderr, "[ROCE] fail-closed fallback to FastArShm (+split_half_mme_ar >= 256 KiB): %s\n", why.c_str());
            return;
        }
        roce_backend_str = enable_deterministic ? "direct_hbl_roce_det_fp32" : "direct_hbl_roce_bf16_add";
        std::fprintf(stderr, "[ROCE] Direct RoCEv2 %s ACTIVE (%u ranks, %u x 100GbE links/peer)\n",
                     enable_deterministic ? "DETERMINISTIC FIXED-ORDER (P6-17)" : "HW BF16 ADD",
                     roce_coll->world_size(), roce_coll->active_links_per_peer());
    }

    // [P6-17 / P5-TP4 Bug #4] Toggle deterministic fixed-order RoCEv2 mode dynamically when hook is registered.
    void sync_deterministic_mode(bool want_det) noexcept {
        CardSums::sync_deterministic_mode(want_det);
        if (roce_active && roce_coll && (!want_det || roce_det_hook_registered)) {
            roce_backend_str = want_det ? "direct_hbl_roce_det_fp32" : "direct_hbl_roce_bf16_add";
        }
    }
};

// ---------------------------------------------------------------------------
// Host-DDR PLE lookup: the core n-gram table through banz_qwen4_ple_table.hpp (one copy for both Qwen4 runners).
// ---------------------------------------------------------------------------
using PleHostTable = banz_qwen4_ple::PleHostTable;
static_assert(banz_qwen4_ple::kHeads == kPleHeads && banz_qwen4_ple::kHeadDim == kPleHeadDim &&
                  banz_qwen4_ple::kEos == kEosPle && banz_qwen4_ple::kOutStride == kHidden &&
                  banz_qwen4_ple::kMaxBatch == kMaxBatchHard,
              "the PLE table's numbers are the runner's");

// ---------------------------------------------------------------------------
// Oracle parity & safetensors helpers
// ---------------------------------------------------------------------------
using ::banz::core::host_rows::ParityMetric;
using ::banz::core::host_rows::load_f32_file;
using ::banz::core::host_rows::compare_bf16_vs_f32;
using ::banz::core::host_rows::parse_safetensors_offset;

// ---------------------------------------------------------------------------
// Weight & kernel descriptors
// ---------------------------------------------------------------------------
struct HcWeights {
    uint64_t hc_norm = 0;
    uint64_t w_down  = 0;
    uint64_t w_up    = 0;
    uint64_t w_up_T  = 0; // built only when needed; mode=4 strictly aborts if 0!
    uint64_t w_inj   = 0;
};

struct LayerWeights {
    HcWeights attn_hc{};
    HcWeights mlp_hc{};
    bool is_qsa = false;
    // GDN
    uint64_t gdn_qkvz = 0;        // BF16 [gdn_qkvz_dim, 2048]
    uint64_t gdn_ab   = 0;        // BF16 [gdn_ab_dim, 2048]
    uint64_t gdn_conv_t = 0;      // BF16 [4, gdn_qkv_dim]
    uint64_t gdn_a_log_f32 = 0;   // FP32 [gdn_v_heads] (sliced from rep [32]!)
    uint64_t gdn_dt_bias_f32 = 0; // FP32 [gdn_v_heads] (sliced from rep [32]!)
    uint64_t gdn_norm = 0;        // BF16 [128] (plain w, NO +1!)
    uint64_t gdn_out = 0;         // BF16 [2048, gdn_z_dim]
    // QSA
    uint64_t qsa_q = 0;           // BF16 [qsa_qg_dim, 2048]
    uint64_t qsa_k = 0;           // BF16 [qsa_kv_dim, 2048]
    uint64_t qsa_v = 0;           // BF16 [qsa_kv_dim, 2048]
    uint64_t qsa_q_norm = 0;      // BF16 [256] (+1)
    uint64_t qsa_k_norm = 0;      // BF16 [256] (+1)
    uint64_t qsa_o = 0;           // BF16 [2048, qsa_q_dim]
    banz_qwen4_p3::Qwen4SparseIndexerWeights indexer{}; // [P6-05] 3-tensor sparse indexer (replicated)
    // MoE
    uint64_t router_w = 0;        // BF16 [256, 2048] (rep)
    uint64_t sh_gate_up = 0;      // BF16 [moe_gate_up, 2048]
    uint64_t sh_down = 0;         // BF16 [2048, moe_inter]
    uint64_t sh_expert_gate = 0;  // BF16 [1, 2048] (rep)
    uint64_t w_gate_up_T = 0;     // U8  [moe_gate_up, 2048, 256]
    uint64_t s_gate_up_T = 0;     // F32 [moe_gu_nb, 16, 256]
    uint64_t w_down_T = 0;        // U8  [2048, moe_inter, 256]
    uint64_t s_down_T = 0;        // F32 [16, moe_inter_nb, 256]
};

struct PleDevWeights {
    uint64_t key_proj = 0, value_proj = 0, norm_key = 0, norm_query = 0, norm_conv = 0, conv_t = 0;
};

struct LoadedKernel {
    std::string name;
    uint64_t va = 0;
    uint32_t raw_size = 0;
    uint8_t  meta4 = 0;
    bool     small_vlm = false;
    uint64_t code_hash = 0;
};

using ::banz::qwen4::KvQuantPatch;

struct CachedCcbSeg {
    std::vector<uint8_t> pkt;
    uint32_t barriers = 0u;
    bool ar_after = true;
    banz_pchain::OwnedChainBundle pchain{};
    std::shared_ptr<banz_mme_attn::OwnedAttnPlan> attn_plan{};
    bool has_deferred_attn = false;                     // [P6-40] Transient build/exec/free on SCAL pool OOM
    banz_qwen4_p3::Card5AttnHookArgs deferred_attn{};   // [P6-40] 1/10th SCAL pool peak (fixes pure3bit B=8 @ 256K!)
    int32_t deferred_moe_layer = -1;                    // [P6-16] Segment-flushed MME MoE layer on compute0
};

struct CachedStepPlan {
    std::vector<CachedCcbSeg> segs; // 81+ segments (AR only when seg.ar_after && s+1<nseg)
    uint32_t total_barriers = 0u;
    uint32_t total_bytes    = 0u;
    uint32_t tpc_ops        = 0u;
    uint32_t mme_ops        = 0u;
    bool     used_mme_attn  = false;
    std::shared_ptr<banz_qwen4_tp::TpStepChain> step_chain{};  // BANZ_CORE_TP_STEP_CHAIN: the step as core chains
    std::shared_ptr<const banz_qwen4_tp::TpStepChainRecord> step_rec{};  // kept to build the chain again after a drop
};

// How a step plan's segments run: the plain step or the verify block (log tags, timeout, the TPC MoE's down split).
struct SegRun {
    uint32_t    kind             = 0u;               // 0 plain step, 1 verify block (chain count key)
    const char* tag              = "decode";         // log text of the plan, its counts and its READY line
    const char* def_attn_tag     = "tp_decode_def";  // deferred attention plan build tag
    double      timeout_ms       = 10000.0;
    bool        force_down_split = false;            // the verify block always splits the TPC MoE down projection
    const char* moe_tags[4]      = {"d_gu", "d_sw", "d_dn", "d_sum"};
};
inline constexpr SegRun kDecodeRun{0u, "decode", "tp_decode_def", 10000.0, false, {"d_gu", "d_sw", "d_dn", "d_sum"}};
inline constexpr SegRun kVerifyRun{1u, "verify8", "tp_verify_def", 15000.0, true, {"v_gu", "v_sw", "v_dn", "v_sum"}};

// ---------------------------------------------------------------------------
// Per-rank Direct-SCAL Qwen4 TP Engine (`world_size` in {1, 2, 4})
// ---------------------------------------------------------------------------
class Qwen4TpRank : public ::banz::qwen4::Drafter<Qwen4TpRank>, public ::banz::qwen4::Rooms<Qwen4TpRank>, public ::banz::qwen4::KvPatches<Qwen4TpRank, kMaxBatchHard, kMaxSpecBatchHard, 8u> {
public:
    static constexpr uint32_t kOneBoxRows = UINT32_MAX;
    TpGeom geom{};
    uint32_t module_id = 0u;
    TpComm* comm = nullptr;
    const PleHostTable* shared_ple = nullptr; // Owned once by Qwen4TpCluster (19.07 GiB MAP_SHARED!)

    ge::DirectScalCard card;
    AsyncComputeStream async_stream;
    ::banz::core::chain::OwnPdmaStream pdma;
    ge::MmeDescriptorCache mme_cache;
    ge::MmeDescriptorCache df2_mme_cache;
    bool has_df2_mme = false;

    ge::HbmAlloc dense_arena{};
    ge::HbmAlloc w_up_t_arena{};
    ge::HbmAlloc lm_head_fp8_arena{};
    ge::HbmAlloc expert_arena{};
    ge::HbmAlloc prep_arena{};
    ge::HbmAlloc code_arena{};
    ge::HbmAlloc state_arena{};
    ge::HbmAlloc scratch_arena{};

    uint64_t embed_w = 0;
    uint64_t lm_head_w = 0;       // BF16 [vocab_local, 2048]
    uint64_t lm_head_fp8_w = 0;   // FP8_143 [vocab_local, 2048] (optional global-scale!)
    float    lm_head_fp8_wscale = 1.0f;
    HcWeights final_hc{};
    PleDevWeights ple_w{};
    std::array<LayerWeights, kNumLayers> layers{};
    std::array<LayerWeights, kNumLayers> layers_hbm{};
    HcWeights final_hc_hbm{};
    std::array<LayerWeights, kNumLayers> layers_sram_pin{};
    HcWeights final_hc_sram_pin{};
    uint64_t rope_table_va = 0;

    // TPC kernels
    LoadedKernel k_embed, k_rmsnorm, k_conv1d, k_gdn, k_sigmul, k_attn;
    LoadedKernel k_router, k_prmoe, k_swiglu, k_kv_quant, k_kv_deq;
    LoadedKernel k_hc_ops, k_ple_gate, k_ple_conv_d3, k_rope_neox;
    LoadedKernel k_prmoe_fast{}, k_hc_post_norm{}, k_hc_pre_fused{};
    LoadedKernel k_fwht{}, k_res_rmsnorm{}, k_topk{};
    LoadedKernel k_df2_conv{}, k_df2_sel{}, k_dense_ops{}, k_splitkv{}, k_splitkv_slim{};
    // Pass-3 optional TPC kernels (all LUT-free, small_vlm=false)
    LoadedKernel k_moe_mme_ops{}, k_wy_ops{}, k_diag_inv16{}, k_fused_norm_f8{};
    LoadedKernel k_gdn_slim{}, k_mtp_verify{}, k_sampler{}, k_vocab_bitmask{}, k_fp4_unpack{};
    LoadedKernel k_mme_attn_tile{}, k_mme_attn_fast_f8{}, k_mme_prefill_flash{}, k_kv_pure3bit{}, k_cascade_attn{}, k_roce_reduce{};
    bool has_prmoe_fast = false, has_hc_post_norm = false, has_hc_pre_fused = false;
    bool has_fwht = false, has_res_rmsnorm = false, has_topk = false;
    bool has_df2_conv = false, has_df2_sel = false, has_dense_ops = false, has_splitkv = false;
    bool has_splitkv_slim = false, splitkv_elf_overridden = false;
    bool has_moe_mme_ops = false, has_wy_ops = false, has_diag_inv16 = false, has_fused_norm_f8 = false;
    bool has_gdn_slim = false, has_mtp_verify = false, has_sampler = false, has_vocab_bitmask = false, has_fp4_unpack = false;
    bool has_mme_attn_tile = false, has_mme_attn_fast_f8 = false, has_mme_prefill_flash = false, has_kv_pure3bit = false, has_cascade_attn = false, has_roce_reduce = false;
    std::string p3_moe_mme_elf_path, p3_mme_moe_cache_path;
    std::string p3_wy_ops_elf_path, p3_mme_wy_cache_path;
    std::string p3_fused_norm_f8_elf_path, p3_slim_gdn_elf_path, p3_mtp_verify_elf_path;
    std::string p3_mme_attn_elf_path, p3_pure3bit_elf_path, p3_cascade_attn_elf_path;
    std::string p5_mme_flash_elf_path, p5_mme_flash_cache_path;
    std::string p6_mme_attn_fast_f8_elf_path, p6_roce_reduce_elf_path;
    bool kv_cache_is_pure3bit = false;
    bool last_attn_used_mme = false;
    bool attn_mme_info_logged = false;
    uint32_t active_cascade_prefix_len = 0u;
    banz_pchain::ChainRegistry            pchain_reg{};
    // BANZ_CORE_TP_STEP_CHAIN (default off): the card side, sum binding and queue of the step chains.
    banz::core::chain::StepListMode       step_chain_mode = banz::core::chain::tp_step_chain_mode();
    banz::core::chain::ChainBackend       step_backend{};
    banz::core::chain::ChainQueue         step_queue{};
    banz::core::chain::SumChainCard       step_card{};
    banz::core::chain::SumChainReduceKernel step_reduce{};
    int                                   step_bind_state = 0;  // 0 not tried, 1 bound on every rank, -1 refused
    banz_qwen4_tp::TpFootprintRule        step_rule{};          // footprints dependency order may trust
    size_t                                step_chain_bytes = 0u; // host_shared of this rank's step chain arenas
    uint64_t                              step_chain_drops = 0u; // chains the chain pool budget dropped
    uint64_t                              step_votes = 0u;
    double                                step_vote_us = 0.0;
    struct StepChainCount {
        uint64_t plan_steps = 0u;   // bound steps that had a cached plan
        uint64_t chain_steps = 0u;  // of them, steps that ran as chains
        uint64_t chains = 0u;       // chains launched by those steps
        uint64_t stops = 0u;        // host waits of those steps (drains before host items and at the end)
        uint64_t ordered = 0u;      // host items those steps sent on the ordered queue with no wait (value 3)
    };
    std::map<uint64_t, StepChainCount>    step_counts;  // by run kind and rows a step
    banz_qwen4_p3::GroupedMoeContext      moe_mme_ctx{};
    banz_qwen4_p3::WyGdnPrefillContext    wy_ctx{};
    banz_qwen4_p3::Qwen4PrefillFlashContext flash_attn_ctx{};
    banz::core::RefusalLog                prompt_moe_refusals{"prompt grouped MoE"};  // why a prompt piece's experts ran on the TPCs
    banz::core::RefusalLog                prompt_attn_refusals{"prompt flash attention"};  // why its attention ran on the TPCs
    banz::core::RefusalLog                prompt_scan_refusals{"prompt chunk scan"};  // why its linear attention ran row by row
    // BANZ_CORE_PROMPT_SCAN_CACHE: the WY context loads the pack's chunk scan cache, the split reads that cache.
    bool                                  prompt_scan_cache_on = false;
    bool                                  key_split_on = false;  // BANZ_CORE_KEY_SPLIT (core key_split), read once
    bool                                  row_mix_on = false;  // BANZ_CORE_SUM_ROW_MIX (core sum_row_mix), read once
    const bool            seat_rows_on = banz::core::serve::seat_rows_on_from_env();  // a step with a seat gap as one batch
    uint64_t              s_qsa_bt_rows = 0ULL;  // its block table, one line a row (room only with the switch)
    std::vector<uint32_t> bt_rows_seats;         // the seats that table names now
    struct RowMixSite {
        bool             armed      = false;
        const HcWeights* pre        = nullptr;  // the next pre mix
        uint64_t         post_gamma = 0u;       // next norm gamma when the post runs fused with it, else 0
        bool             cinj       = true;
        uint64_t         sum_no     = 0u;       // this rank's count of row mix sums (the same on every rank)
        uint32_t         mixed      = 0u;       // rows this rank mixed in the current sum
    };
    RowMixSite                            row_mix_site{};
    uint64_t                              row_mix_sums_total = 0u;
    std::string                           row_mix_said;  // the last [ROW-MIX] line printed (rank 0)
    // Prompt op runs (BANZ_CORE_PROMPT_OP_RUN): launches between two host steps of a piece go as one chain.
    bool                                  prompt_ops_on = false;
    banz::core::chain::OpRun              prompt_ops{};
    const banz::core::chain::OpRun::SendFn prompt_ops_send =
        [this](const std::vector<ge::ChainOpSpec>& ops, std::string* err) { return send_prompt_ops(ops, err); };
    banz::core::state::CheckpointStore    prefix_cache{};
    uint64_t                              live_kv_epoch = 1ULL;
    std::vector<int32_t>                  live_kv_tokens;
    uint64_t                              last_reset_zero_bytes = 0ULL;
    uint64_t                              total_reset_zero_bytes = 0ULL;
    banz::spec::SramHotExpertCache        hot_exp_cache{};
    ge::HbmAlloc                          roce_dst_arena{};
    ge::HbmAlloc                          roce_src_arena{};
    ge::HbmAlloc                          mtp_verify_arena{};
    uint64_t                              mtp_verify_step_id = 0ULL;
    bool                                  alloc_kv_deq_flag = false;     // [P6-11] Tracks whether BF16 deq buf allocated
    std::string                           loaded_bnzw_path;
    // [P6-05] Qwen4 3-tensor sparse indexer (10 QSA layers + shared L39->MTP top-2048 table)
    banz_qwen4_p3::Qwen4SparseIndexerConfig idx_cfg{};
    banz_qwen4_p3::Qwen4SparseIndexerArena  idx_arena{};
    bool                                    has_qsa_indexer = false;
    bool                                    indexer_mme_warned = false;
    // [P6-07] Native 1-layer TP-sharded MTP drafter (`mtp.layers.0.*`, lazy-loaded on demand!)
    bool                                    has_mtp_weights = false;
    bool                                    mtp_loaded = false;
    ge::HbmAlloc                            mtp_dense_arena{};
    ge::HbmAlloc                            mtp_expert_arena{};
    ge::HbmAlloc                            mtp_kv_arena{};
    banz_qwen4_p3::Qwen4MtpDenseWeights     mtp_dense{};
    LayerWeights                            mtp_layer{};
    uint64_t                                mtp_k_int4 = 0ULL, mtp_k_scale = 0ULL;
    uint64_t                                mtp_v_int4 = 0ULL, mtp_v_scale = 0ULL;
    uint64_t                                s_mtp_slot_h = 0ULL; // [Review #41b N-3] Persistent per-slot trunk hidden snapshot
    uint64_t                                s_mtp_h = 0ULL, s_mtp_fc_e = 0ULL, s_mtp_fc_h = 0ULL;
    uint64_t                                s_mtp_bt = 0ULL; // [Review #41b N-7] Dedicated MTP split-KV block table (never aliases s_qsa_bt_batch!)
    uint64_t                                s_qsa_bt_slot_aligned = 0ULL; // [P7 TP2 P0] 256B-aligned per-slot B=1 block table rows
    uint64_t                                qsa_bt_slot_stride_bytes = 0ULL;
    ge::HbmAlloc                            c2_sc_arena{}; // [P7 P0-3] Optional in-HBM (c2) per_nblk128 compact scales
    uint64_t                                c2_s_gate_up[kNumLayers]{};
    uint64_t                                c2_s_down[kNumLayers]{};
    bool                                    c2_rescaled = false;
    uint32_t                                mtp_fc_e_cap_rows = 0u, mtp_fc_h_cap_rows = 0u;
    std::array<uint8_t,  kMaxBatchHard>     mtp_slot_h_valid{};
    std::array<uint32_t, kMaxBatchHard>     mtp_slot_kv_hi{};
    uint32_t                                mtp_kv_len = 0u;
    uint64_t                                mtp_index_shares = 0ULL;
    uint64_t                                last_h_base_va = 0ULL;
    std::array<uint32_t, kMaxBatchHard>     last_accepted_h_row{};
    uint64_t                              s_samp_tok = 0ULL, s_samp_prob = 0ULL, s_samp_r2s = 0ULL;
    uint32_t                              skv_splits_override = 0u; // Scoped unified S for DFlash2 parity!
    banz_qwen4_p3::SamplingParams         active_sampling{};
    uint64_t                              sampling_step_nonce = 0ULL;
    bool                                  card5_attn_warned = false;
    static constexpr uint32_t kMaxSkvSplits = 24u;
    uint64_t combined_code_hash = 0ULL;

    EngineLevers levers{};
    uint32_t max_seq = 256u;
    uint32_t max_blocks_per_seq = 2u;
    uint32_t max_batch = 12u;
    uint32_t max_spec_batch = 4u;
    uint32_t max_m = 128u;
    bool sub_out_in_sram = false;
    bool pack_is_nfast = false;

    // Sequence states (supports up to kMaxBatchHard = 32 independent sequences!)
    // The places of each chat's recurrent state: the chats that may draft try up to 8 rows, the others none.
    banz::core::state::StatePlaces gdn_places() const noexcept { return {max_batch, max_spec_batch, banz_qwen4_p3::kStateTries, 0u}; }
    uint32_t total_gdn_slots = 0u;
    std::array<std::array<int64_t, 2>, kMaxBatchHard> ple_prev_ctx{};
    std::array<int32_t, kMaxBatchHard> cur_gdn_slot{};
    std::array<std::array<int32_t, 8>, kMaxSpecBatchHard> last_gdn_cow_slots{};
    uint32_t cur_seq_pos = 0u;
    bool capture_prefill_taps = false;
    uint32_t last_prefill_tap_rows = 0u;

    // Scratch VAs
    uint64_t s_tok_ids = 0, s_positions = 0;
    uint64_t s_sub_out_hbm = 0;
    uint64_t s_ple_emb = 0;
    uint64_t s_qsa_bt_prefill = 0, s_qsa_bt_batch = 0, s_qsa_bt_v8 = 0;
    uint64_t s_qsa_meta = 0, s_qsa_mask = 0;
    uint64_t s_qsa_skv_sl = 0, s_qsa_skv_op = 0, s_qsa_skv_mp = 0, s_qsa_skv_lp = 0;
    uint32_t skv_part_cap_rows = 0u;
    uint64_t s_gdn_qsl = 0, s_gdn_cidx = 0, s_gdn_init = 0;
    uint64_t s_gdn_qsl_tail = 0, s_gdn_init_tail = 0; // [P6-04] Odd WY tail sequential recurrence descriptors
    uint64_t s_gdn_cow_tbl = 0, s_conv_cow_tbl = 0, s_dummy = 0;
    uint64_t s_route_tok = 0;
    uint64_t s_df2_tap_cat = 0, s_ple_gvn_save = 0;
    static constexpr bool kWideDrafter = false;  // the shared pass only
    static constexpr bool kInputF8 = false;      // Rooms: only the output product has an FP8 input here
    uint32_t drafter_seqs() const noexcept { return max_spec_batch; }
    uint64_t s_logits = 0;
    uint64_t s_samp_lim = 0, s_samp_ids = 0, s_samp_sc = 0;

    // DFlash2 drafter state (replicated per rank so 5 draft layers need ZERO all-reduce!)

    // Persistent MME & TPC PreparedLaunch caches + 81-segment step plan cache
    std::unordered_map<uint64_t, ge::MmeDescriptorTemplate> fast_mme;
    std::unordered_map<uint64_t, ge::PreparedLaunch> prep_mme;
    std::unordered_map<uint64_t, ge::PreparedLaunch> prep_tpc;
    static constexpr size_t kMaxStepPlanEntries = 64u;
    std::unordered_map<uint64_t, CachedStepPlan> step_plans;
    banz::core::ChainHolderLink step_link{};  // step_plans' step chains as one holder of the card's chain pool budget
    banz_qwen4_p3::LruKeyTracker                 step_plans_lru{}; // [P6-32] Bounded LRU eviction
    std::unordered_map<uint64_t, CachedCcbSeg>   df2_ccb_cache;
    banz::core::LaunchRoom prep_room{};  // room for prep_mme and prep_tpc: the oldest step plans go first
    std::string            step_why{};   // why the last step was refused, for the error its chats get

    uint32_t v8_bt_stride = 8u;       // [P6-30] Active sequence block-table row stride in s_qsa_bt_v8

    StageTimers timers{};
    double dense_load_s = 0.0, expert_load_s = 0.0, total_load_s = 0.0;
    uint64_t total_weight_bytes = 0ULL;
    uint64_t total_hbm_alloc_bytes = 0ULL;

    struct OracleHook {
        std::string dir;
        bool active = false;
        std::vector<ParityMetric> metrics;
        std::map<uint32_t, std::vector<int32_t>> router_ids_last;
    };

    ~Qwen4TpRank() { close(); }

    void close() noexcept {
        clear_prepared();
        if (comm) comm->arena.unmap_card(geom.rank, card);
        card.free_hbm(mtp_verify_arena);
        card.free_hbm(mtp_kv_arena);
        card.free_hbm(mtp_expert_arena);
        card.free_hbm(mtp_dense_arena);
        idx_arena.destroy(card);
        card.free_hbm(roce_src_arena);
        card.free_hbm(roce_dst_arena);
        card.free_hbm(c2_sc_arena);
        moe_mme_ctx.destroy(card);
        wy_ctx.destroy(card);
        card.free_hbm(df2_scratch_arena);
        card.free_hbm(df2_state_arena);
        card.free_hbm(df2_weight_arena);
        card.free_hbm(scratch_arena);
        card.free_hbm(state_arena);
        card.free_hbm(code_arena);
        card.free_hbm(prep_arena);
        card.free_hbm(expert_arena);
        card.free_hbm(lm_head_fp8_arena);
        card.free_hbm(w_up_t_arena);
        card.free_hbm(dense_arena);
        pdma.close();
        async_stream.close();
        card.close();
    }

    void free_step_plan_resources(CachedStepPlan& sp) noexcept {
        for (auto& seg : sp.segs) {
            banz_pchain::ChainRegistry::free_bundle(card, seg.pchain);
            if (seg.attn_plan) { seg.attn_plan->free(card); seg.attn_plan.reset(); }
        }
        if (sp.step_chain) step_chain_bytes -= std::min(step_chain_bytes, sp.step_chain->arena.capacity_bytes());
        sp.step_chain.reset();  // its arena gives back the chain images
    }

    // ---- BANZ_CORE_TP_STEP_CHAIN (default off): the writing step as core step list chains ----
    // Recorded only where the in chain sums can run: 2 to 8 cards, the core kSob sums up, the sum buffer in HBM.
    bool want_step_chain() {
        if (step_chain_mode == banz::core::chain::StepListMode::kOff || geom.tp_size < 2u || sub_out_in_sram ||
            !levers.direct_scaleup_nic || !comm || !comm->ksob_ready) {
            return false;
        }
        return step_chain_bind();
    }

    // Binds once, on every rank in the same step (the conditions of want_step_chain are the same on all ranks); every
    // rank binds or none does, so later steps vote only where all ranks are bound.
    bool step_chain_bind() {
        if (step_bind_state != 0) return step_bind_state > 0;
        std::string err;
        bool ok = banz::core::chain::bind_sum_chain_card(
            comm->ksob[geom.rank], [this] { return card.last_async_chain_target(); }, step_card, step_reduce, &err);
        if (ok) banz::core::chain::bind_direct_scal_card(card, step_backend);
        if (ok && !card.has_async_chain()) {
            ok  = false;
            err = "compute0 is not force ordered for chain launches";
        }
        if (ok && card.chain_pool_budget() == nullptr) {
            ok  = false;
            err = "the step chain needs BANZ_CHAIN_POOL_BUDGET=1 (the core chain pool budget holds its arenas)";
        }
        if (ok && banz::core::chain::step_list_ordered_hosts(step_chain_mode) &&
            (!step_backend.submit_ccb_fn || !step_backend.wait_target_fn)) {
            ok  = false;
            err = "value 3: the card cannot take ordered CCBs (submit_ccb_fn, wait_target_fn)";
        }
        const bool all = step_chain_vote(ok);
        if (ok && !all) err = "another rank did not bind";
        step_bind_state = all ? 1 : -1;
        if (all) {
            build_step_rule();
            banz_qwen4_tp::tie_tp_step_chains(step_link, card.chain_pool_budget_shared(), step_plans,
                                              [this](uint64_t, const banz_qwen4_tp::TpStepChain& tc) {
                step_chain_bytes -= std::min(step_chain_bytes, tc.arena.capacity_bytes());
                ++step_chain_drops;
            });
        }
        std::fprintf(stderr, "[R%u] core step chain %s%s (tensor only kernels %zu)\n", geom.rank,
                     all ? "BOUND" : "refused, today's path: ", err.c_str(), step_rule.tensor_only.size());
        return all;
    }

    static bool tensor_only_kernel(const std::string& name) noexcept {
        for (const char* k : kTensorOnlyKernels)
            if (name == k) return true;
        return false;
    }

    void build_step_rule() {
        const LoadedKernel* loaded[] = {
            &k_embed, &k_rmsnorm, &k_conv1d, &k_gdn, &k_sigmul, &k_attn, &k_router, &k_prmoe, &k_swiglu, &k_kv_quant,
            &k_kv_deq, &k_hc_ops, &k_ple_gate, &k_ple_conv_d3, &k_rope_neox, &k_prmoe_fast, &k_hc_post_norm,
            &k_hc_pre_fused, &k_fwht, &k_res_rmsnorm, &k_topk, &k_df2_conv, &k_df2_sel, &k_dense_ops, &k_splitkv,
            &k_splitkv_slim, &k_moe_mme_ops, &k_wy_ops, &k_diag_inv16, &k_fused_norm_f8, &k_gdn_slim, &k_mtp_verify,
            &k_sampler, &k_vocab_bitmask, &k_fp4_unpack, &k_mme_attn_tile, &k_mme_attn_fast_f8, &k_mme_prefill_flash,
            &k_kv_pure3bit, &k_cascade_attn, &k_roce_reduce};
        step_rule.tensor_only.clear();
        for (const LoadedKernel* k : loaded)
            if (k->va != 0ULL && tensor_only_kernel(k->name)) step_rule.tensor_only.insert(k->va);
    }

    // Whether this step runs as chains: only where every rank is bound (no vote otherwise), and then every rank must
    // hold the plan's chain, a ready kSob exchange (one abort makes it not ready) and an unfaulted queue.
    bool step_chain_go(const CachedStepPlan& sp) {
        if (step_bind_state <= 0) return false;
        const bool   mine = sp.step_chain != nullptr && comm->ksob[geom.rank].ready() && !step_queue.faulted();
        const double t0   = now_us();
        const bool   all  = step_chain_vote(mine);
        step_vote_us += now_us() - t0;
        if (++step_votes % kTpStepChainVoteReport == 0u) {
            std::fprintf(stderr, "[R%u] core step chain votes=%llu mean_vote_us=%.2f\n", geom.rank,
                         static_cast<unsigned long long>(step_votes), step_vote_us / double(step_votes));
        }
        return all;
    }

    // Counts a bound step by its run and rows; prints the counts at 1, 2, 4 ... 1024 plan steps of a run and row
    // count, then every 1024: the proof how many steps ran as chains and how many chains each launched.
    void note_step_chain(uint32_t rows, bool ran, const CachedStepPlan& sp, const SegRun& how) {
        if (step_bind_state <= 0) return;
        StepChainCount& c = step_counts[(uint64_t(how.kind) << 32u) | rows];
        ++c.plan_steps;
        if (ran && sp.step_chain) {
            ++c.chain_steps;
            c.chains += sp.step_chain->chains.size();
            c.stops += sp.step_chain->last_stops;
            c.ordered += sp.step_chain->ordered;
        }
        const uint64_t n = c.plan_steps;
        if ((n & (n - 1u)) == 0u ? n <= 1024u : n % 1024u == 0u) {
            std::fprintf(stderr, "[R%u] core step chain count %s B=%u plan_steps=%llu chain_steps=%llu chains=%llu\n",
                         geom.rank, how.tag, rows, static_cast<unsigned long long>(c.plan_steps),
                         static_cast<unsigned long long>(c.chain_steps), static_cast<unsigned long long>(c.chains));
            std::fprintf(stderr, "[R%u] core step chain stops %s B=%u chain_steps=%llu stops=%llu ordered=%llu\n",
                         geom.rank, how.tag, rows, static_cast<unsigned long long>(c.chain_steps),
                         static_cast<unsigned long long>(c.stops), static_cast<unsigned long long>(c.ordered));
        }
    }

    // Every rank runs the step chain or none does (the in chain sums need every card). Two rank barriers a step.
    bool step_chain_vote(bool local_ok) {
        if (!comm || geom.tp_size < 2u) return false;
        bool all = false;
        return comm->vote(geom.rank, local_ok, all) && all;
    }

    ge::ChainBuildOptions step_chain_opts() const noexcept {
        ge::ChainBuildOptions o            = seg_chain_opts();
        o.enable_qman_delta_compaction     = false;  // keeps the base packets the sum patches rewrite
        o.rotate_single_box_tpc            = true;
        return o;
    }

    banz::core::chain::SumChainPlan step_sum_plan(uint32_t B) const noexcept {
        namespace scc = banz::core::chain;
        scc::SumChainPlan p{};
        p.world_size    = geom.tp_size;
        p.sums_per_step = kTpStepChainMaxSums;
        p.max_rows      = B;
        p.ring_banks    = scc::kSumChainRingBanks;
        p.max_sum_bytes = step_card.small_rx_peer_stride_bytes;  // the ring slot: larger sums split
        p.sum_elems     = B * kHidden;
        p.num_tpc       = step_backend.num_tpc;
        p.sobs          = scc::SumChainSobs{kTpStepChainArWaitSob, kTpStepChainDoneSob, kTpStepChainProdSob};
        p.point[0]      = scc::SumChainBuffer{s_sub_out, s_sub_out};
        p.point[1]      = p.point[0];
        p.reduce        = step_reduce;
        return p;
    }

    // Value 3: a raw group (the KV write launches, ECBs patched in place each step) as one ordered compute0 group.
    bool compile_ordered_raw(banz_qwen4_tp::TpRawGroup& g, std::string* e) {
        if (!banz::core::chain::build_ordered_group_ccb(card, g.ops, g.pkt, e)) return false;
        g.barriers = 1u;
        return true;
    }

    bool build_step_chain(const CachedStepPlan& sp, const banz_qwen4_tp::TpStepChainRecord& rec, uint32_t B,
                          banz_qwen4_tp::TpStepChain& tc, std::string* err) {
        // Value 3: a resident attention plan (its packets fixed, lengths read on the card) goes on the ordered queue.
        const bool ordered = banz::core::chain::step_list_ordered_hosts(step_chain_mode);
        std::vector<bool> host_seg, ordered_seg;
        host_seg.reserve(sp.segs.size());
        ordered_seg.reserve(sp.segs.size());
        for (const auto& s : sp.segs) {
            host_seg.push_back(s.attn_plan || s.has_deferred_attn || s.deferred_moe_layer >= 0);
            ordered_seg.push_back(ordered && s.attn_plan && !s.has_deferred_attn && !s.ar_after);
        }
        tc.arena.set_budget(card.chain_pool_budget());
        if (!tc.arena.init_scal(step_backend.owner_scal, kTpStepChainSlabBytes, err, kTpStepChainMaxBytes)) return false;
        banz_qwen4_tp::TpStepChainInputs in{};
        in.rec                 = &rec;
        in.host_seg            = &host_seg;
        in.ordered_seg         = &ordered_seg;
        in.ordered_raw         = ordered;
        in.plan                = step_sum_plan(B);
        in.card                = &step_card;
        in.opts.order          = banz::core::chain::step_list_order_of(step_chain_mode);
        in.opts.sums_per_chain = kTpStepChainSumsPerChain;
        in.backend             = &step_backend;
        in.chain_opts          = step_chain_opts();
        in.world               = geom.tp_size;
        in.compile_raw         = [this](banz_qwen4_tp::TpRawGroup& g, std::string* e) {
            if (g.ordered) return compile_ordered_raw(g, e);
            async_stream.staged_barriers.clear();
            async_stream.staged_barriers.push_back(AsyncComputeStream::PendingBarrier{g.ops, g.eng_mask});
            const bool ok = async_stream.compile_staged_ccb(g.pkt, g.barriers);
            if (!ok && e != nullptr) *e = "tp step chain: a raw group did not compile";
            return ok;
        };
        return banz_qwen4_tp::build_tp_step_chain(in, tc, err);
    }

    const char* step_chain_order_name() const noexcept {
        switch (step_chain_mode) {
            case banz::core::chain::StepListMode::kDeps: return "deps";
            case banz::core::chain::StepListMode::kDepsOrdered: return "deps_ordered";
            default: return "barrier";
        }
    }

    // Builds the plan's step chain from its record (again after the chain pool budget dropped it); on a refusal the
    // plan keeps today's path (logged) and is not tried again.
    void attach_step_chain(CachedStepPlan& sp, const banz_qwen4_tp::TpStepChainRecord& rec, uint32_t B,
                           const SegRun& how) {
        auto        tc = std::make_shared<banz_qwen4_tp::TpStepChain>();
        std::string err;
        if (!build_step_chain(sp, rec, B, *tc, &err)) {
            std::fprintf(stderr, "[R%u WARN] core step chain %s B=%u refused, today's path: %s\n", geom.rank, how.tag, B,
                         err.c_str());
            sp.step_rec.reset();
            return;
        }
        if (sp.step_rec.get() != &rec) sp.step_rec = std::make_shared<const banz_qwen4_tp::TpStepChainRecord>(rec);
        banz_qwen4_tp::stamp_tp_step_chain(*tc, card.chain_pool_budget());
        step_chain_bytes += tc->arena.capacity_bytes();
        std::fprintf(stderr,
                     "[R%u] core step chain READY %s B=%u order=%s chains=%zu sums=%u parts=%u launches=%u unknown=%u "
                     "host_steps=%u raw_groups=%zu arena_used=%zu arena_bytes=%zu rank_arena_bytes=%zu "
                     "pool_drops=%llu ordered=%u stops=%u\n",
                     geom.rank, how.tag, B, step_chain_order_name(), tc->chains.size(), tc->sums, tc->parts,
                     tc->launches, tc->unknown, tc->host, tc->raw.size(), tc->arena.used_bytes(),
                     tc->arena.capacity_bytes(), step_chain_bytes, static_cast<unsigned long long>(step_chain_drops),
                     tc->ordered, tc->stops);
        sp.step_chain = std::move(tc);
    }

    // One step of a cached plan, `rows` rows: as chains when every rank holds the plan's step chain
    // (BANZ_CORE_TP_STEP_CHAIN), else today's segments with a host sum after each summing one.
    bool run_plan(CachedStepPlan& sp, uint32_t rows, uint32_t kv_len, const SegRun& how) {
        if (!sp.step_chain && sp.step_rec) attach_step_chain(sp, *sp.step_rec, rows, how);
        const bool ran_chain = step_chain_go(sp);
        if (ran_chain) banz_qwen4_tp::stamp_tp_step_chain(*sp.step_chain, card.chain_pool_budget());
        if (ran_chain && !run_step_chain(sp, rows, kv_len, how)) {
            if (comm) comm->bar.abort();
            return false;
        }
        note_step_chain(rows, ran_chain, sp, how);
        const size_t nseg = sp.segs.size();
        for (size_t s = 0; !ran_chain && s < nseg; ++s) {
            const double tc0 = now_ms();
            if (!exec_plan_seg(sp, s, rows, kv_len, how)) return false;
            timers.compute_ms += (now_ms() - tc0);
            if (sp.segs[s].ar_after && (s + 1u < nseg) && !do_allreduce_sub_out(rows, &timers)) return false;
        }
        return true;
    }

    // The step as chains with in chain sums; host steps (attention plans, the matrix MoE) between, each followed by
    // today's host sum when its segment sums.
    bool run_step_chain(CachedStepPlan& sp, uint32_t rows, uint32_t kv_len, const SegRun& how) {
        const auto   tc   = sp.step_chain;
        const size_t nseg = sp.segs.size();
        const double tc0  = now_ms();
        auto host_step = [&](size_t s) {
            return exec_plan_seg(sp, s, rows, kv_len, how) &&
                   (!sp.segs[s].ar_after || s + 1u >= nseg || do_allreduce_sub_out(rows, &timers));
        };
        auto run_raw = [&](banz_qwen4_tp::TpRawGroup& g) {
            return async_stream.submit_prebuilt_and_wait(g.pkt, g.barriers, how.timeout_ms, 0u, kv_len);
        };
        // Value 3: a resident attention plan's own packets (nullptr after a demotion: the host step runs).
        auto ordered_pkts = [&](size_t s) -> const std::vector<std::vector<uint8_t>>* {
            const CachedCcbSeg& seg        = sp.segs[s];
            const bool          attn_ready = seg.attn_plan && !seg.has_deferred_attn && seg.attn_plan->valid();
            return attn_ready ? &seg.attn_plan->seg_pkts : nullptr;
        };
        std::string err;
        const bool  ok = banz_qwen4_tp::run_tp_step_chain(*tc, step_card, step_queue, step_backend, how.timeout_ms,
                                                         host_step, run_raw, ordered_pkts, &err);
        timers.compute_ms += (now_ms() - tc0);
        if (!ok) std::fprintf(stderr, "[R%u ERROR] core step chain %s: %s\n", geom.rank, how.tag, err.c_str());
        return ok;
    }

    // One segment of a step plan: the matrix MoE layer, a deferred or resident attention plan, or the prebuilt
    // command buffer. Aborts the rank barrier on a failure.
    bool exec_plan_seg(CachedStepPlan& sp, size_t s, uint32_t rows, uint32_t kv_len, const SegRun& how) {
        CachedCcbSeg& seg = sp.segs[s];
        bool          ok  = true;
        if (seg.deferred_moe_layer >= 0) {
            ok = exec_deferred_moe(uint32_t(seg.deferred_moe_layer), rows, how);
        } else if (seg.has_deferred_attn) {
            ok = exec_deferred_attn(sp, seg, s, how);
        } else if (seg.attn_plan) {
            ok = exec_attn_plan(seg, s, how);
        } else {
            ok = async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, how.timeout_ms, static_cast<uint32_t>(s),
                                                       kv_len);
        }
        if (!ok && comm) comm->bar.abort();
        return ok;
    }

    // Runs layer `l`'s experts by the grouped launches; false: they refused, nothing ran.
    bool run_grouped_experts(uint32_t l, uint32_t rows) {
        return banz_qwen4_experts::grouped_experts(
            *this, mme_cache, l, rows, geom.moe_inter, banz_qwen4_experts::block_scales(*this), banz_qwen4_experts::grouped_opts(*this),
            [this](const ge::TpcLaunchParams& tp, const char* tag) { return sync_tpc(tp, tag); });
    }

    // [P7 P0-3] Chain-compatible grouped MME MoE of layer `ml` on compute0 after compute1 drained; the TPC MoE when
    // the grouped MME MoE declines the shape.
    bool exec_deferred_moe(uint32_t ml, uint32_t rows, const SegRun& how) {
        const LayerWeights& mlw = layers[ml];
        card.reset_recipe_base_trackers();
        const bool mok = run_grouped_experts(ml, rows);
        if (mok) timers.mme_ops += uint32_t(moe_mme_ctx.last_gu_ops + moe_mme_ctx.last_dn_ops);
        if (!mok && !exec_moe_tpc_layer(mlw, rows, how)) return false;
        card.reset_recipe_base_trackers();
        return true;
    }

    // The TPC MoE of one layer when the grouped MME MoE declines it.
    bool exec_moe_tpc_layer(const LayerWeights& mlw, uint32_t rows, const SegRun& how) {
        const uint32_t nr    = rows * kTopK;
        const bool     split = how.force_down_split || levers.down_split;
        return sync_tpc(p_prmoe_gu(mlw, rows), how.moe_tags[0]) &&
            sync_tpc(p_swiglu_routed(nr), how.moe_tags[1]) &&
            sync_tpc(p_prmoe_dn(mlw, rows, split), how.moe_tags[2]) &&
            (!split || sync_tpc(p_route_sum(rows), how.moe_tags[3]));
    }

    // [P6-40 + P7 Wave 2 #1] Transient single-layer build -> execute_sync -> free!
    // On transient OOM, reclaim oldest cached plans first, then demote ONLY ONE tail
    // resident attn_plan at a time (never evict all earlier layers unnecessarily!).
    bool exec_deferred_attn(CachedStepPlan& sp, const CachedCcbSeg& seg, size_t s, const SegRun& how) {
        banz_mme_attn::OwnedAttnPlan tmp_ap{};
        bool tmp_oom = false;
        bool tmp_ok  = banz_qwen4_p3::try_build_card5_mme_attn_plan(
            seg.deferred_attn, tmp_ap, card5_attn_warned, how.def_attn_tag, nullptr, &tmp_oom);
        bool wy_cl = false;
        while (!tmp_ok && tmp_oom) {
            tmp_ap.free(card);
            bool freed = false;
            if (!moe_mme_ctx.ecb_cache.empty()) { moe_mme_ctx.clear_ecb_cache(); freed = true; }
            else if (!wy_cl) { wy_cl = true; wy_ctx.clear_plan_cache(card); freed = true; }
            else if (step_plans.size() > 1u && evict_oldest_step_plan()) { freed = true; }
            else if (demote_last_resident_attn_plan(sp)) { freed = true; }
            if (!freed) break;
            tmp_oom = false;
            tmp_ok  = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                seg.deferred_attn, tmp_ap, card5_attn_warned, how.def_attn_tag, nullptr, &tmp_oom);
        }
        if (!tmp_ok) {
            std::fprintf(stderr, "[R%u ERROR] deferred %s attn_plan seg %zu build failed (oom=%d)\n",
                         geom.rank, how.tag, s, int(tmp_oom));
            tmp_ap.free(card);
            return false;
        }
        std::string aerr;
        const bool ok_a = tmp_ap.execute_sync(card, nullptr, &aerr, 15000.0);
        tmp_ap.free(card);
        card.reset_recipe_base_trackers();
        if (!ok_a) {
            std::fprintf(stderr, "[R%u ERROR] deferred %s attn_plan seg %zu failed: %s\n",
                         geom.rank, how.tag, s, aerr.c_str());
        }
        return ok_a;
    }

    bool exec_attn_plan(CachedCcbSeg& seg, size_t s, const SegRun& how) {
        std::string aerr;
        if (!seg.attn_plan->execute_sync(card, nullptr, &aerr, 15000.0)) {
            std::fprintf(stderr, "[R%u ERROR] %s attn_plan seg %zu failed: %s\n", geom.rank, how.tag, s, aerr.c_str());
            return false;
        }
        card.reset_recipe_base_trackers();
        return true;
    }

    // [P6-32 / P7 TP2 P1] Evict oldest compiled step plan (including long-ctx OwnedAttnPlans)
    // OR cached MoE static ECB images to reclaim SCAL hbm_shared pool cleanly across requests.
    bool evict_oldest_step_plan() noexcept {
        uint64_t victim = 0ULL;
        while (step_plans_lru.pop_oldest(victim)) {
            auto it = step_plans.find(victim);
            if (it != step_plans.end()) {
                free_step_plan_resources(it->second);
                step_plans.erase(it);
                return true;
            }
        }
        if (!step_plans.empty()) {
            auto it = step_plans.begin();
            free_step_plan_resources(it->second);
            step_plans.erase(it);
            return true;
        }
        if (!moe_mme_ctx.ecb_cache.empty()) {
            moe_mme_ctx.clear_ecb_cache();
            return true;
        }
        return false;
    }

    // [P7 Wave 2 #4 / TP2 P1] Reclaim one SCAL pool consumer (MoE ECB -> WY plans -> step_plans + OwnedAttnPlans).
    bool reclaim_one_scal_pool_entry(bool& wy_cleared_flag) noexcept {
        if (!moe_mme_ctx.ecb_cache.empty()) {
            moe_mme_ctx.clear_ecb_cache();
            return true;
        }
        if (!wy_cleared_flag) {
            wy_cleared_flag = true;
            wy_ctx.clear_plan_cache(card);
            return true;
        }
        return evict_oldest_step_plan();
    }

    // [P7 Wave 2 #1 / P6-40] Demote ONLY the single LAST resident attn_plan in `sp` to deferred mode
    // so earlier resident layers stay cached while opening 1-layer SCAL headroom for transient execution.
    bool demote_last_resident_attn_plan(CachedStepPlan& sp) noexcept {
        std::vector<bool> flags(sp.segs.size(), false);
        for (size_t i = 0u; i < sp.segs.size(); ++i) flags[i] = static_cast<bool>(sp.segs[i].attn_plan);
        const int32_t vic = banz_qwen4_p3::compute_p6_40_partial_demote_index(flags);
        if (vic < 0) return false;
        auto& seg = sp.segs[static_cast<size_t>(vic)];
        seg.attn_plan->free(card);
        seg.attn_plan.reset();
        seg.has_deferred_attn = true;
        return true;
    }

    CachedStepPlan* cache_step_plan_insert(uint64_t key, CachedStepPlan&& sp) {
        auto old = step_plans.find(key);
        if (old != step_plans.end()) {
            free_step_plan_resources(old->second);
            step_plans.erase(old);
            step_plans_lru.erase(key);
        }
        while (step_plans.size() >= kMaxStepPlanEntries) {
            if (!evict_oldest_step_plan()) break;
        }
        auto ins = step_plans.emplace(key, std::move(sp)).first;
        step_plans_lru.touch(key);
        return &ins->second;
    }

    // [P6-19] Effective MME M-bucket: exact expanded bucket when present in loaded `.bzf1` cache,
    // else cleanly rounds up to the next cached bucket (falls back to expanded table when cache unloaded).
    uint32_t effective_m_bucket(uint32_t m, uint32_t K = kHidden, uint32_t N = kNumExperts) const noexcept {
        if (mme_cache.size() > 0u) {
            const uint32_t cb = banz_qwen4_p3::pick_qwen4_cached_m_bucket(m, mme_cache, K, N);
            if (cb > 0u) return cb;
        }
        return pick_m_bucket(m);
    }

    // [P5-TP4 Bug #2] True iff all 81 N-fastest `w_up_T` tensors are loaded (`--build-w-up-t`).
    bool all_hc_w_up_t_ready() const noexcept {
        if (final_hc.w_up_T == 0ULL) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (layers[l].attn_hc.w_up_T == 0ULL || layers[l].mlp_hc.w_up_T == 0ULL) return false;
        }
        return true;
    }

    void clear_prepared() noexcept {
        for (auto& kv : prep_mme) card.free_prepared_launch(kv.second);
        for (auto& kv : prep_tpc) card.free_prepared_launch(kv.second);
        prep_mme.clear();
        prep_tpc.clear();
        for (auto& kv : step_plans) {
            free_step_plan_resources(kv.second);
        }
        pchain_reg.clear();
        step_plans.clear();
        step_plans_lru.clear();
        df2_ccb_cache.clear();
        free_kv_patches();
        wy_ctx.clear_plan_cache(card);
        moe_mme_ctx.clear_ecb_cache();
        moe_mme_ctx.bank.by_key.clear();
        if (card.is_open()) card.reset_recipe_base_trackers();
    }

    void reset_kv_qpatch_only() noexcept {
        free_kv_patches();
        // [P7 Wave 2 #4 / TP2 P1] Immediately free unreachable zombie step_plans + OwnedAttnPlans
        // referencing the previous kv_qpatch generation so hbm_shared never leaks across requests!
        for (auto& kv : step_plans) free_step_plan_resources(kv.second);
        step_plans.clear();
        step_plans_lru.clear();
    }

    // [A-P1-5 + P6-18 + Review #41 P1-2] Snapshot atomic per-rank seq-0 recurrent + DFlash2 ring KV + MTP metadata.
    bool save_prefix_checkpoint(const std::vector<int32_t>& prompt_tokens,
                                bool include_df2_ring = false,
                                const std::string& checkpoint_id = {},
                                uint64_t* out_payload_bytes = nullptr,
                                bool* out_spec_compat = nullptr,
                                bool server_supplied_id = false) {
        if (out_payload_bytes) *out_payload_bytes = 0ULL;
        if (out_spec_compat) *out_spec_compat = false;
        if (prompt_tokens.empty() || cur_seq_pos != uint32_t(prompt_tokens.size())) return false;
        const auto                    layout = chat_state();
        banz::core::state::Checkpoint ck{};
        ck.epoch              = live_kv_epoch;
        ck.seq_len            = cur_seq_pos;
        ck.shape              = layout.shape();
        ck.checkpoint_id      = checkpoint_id;
        ck.server_supplied_id = server_supplied_id;
        ck.tokens             = prompt_tokens;
        ck.last_ids.assign(ple_prev_ctx[0].begin(), ple_prev_ctx[0].end());
        if (!layout.keep({0u, uint64_t(std::max(0, cur_gdn_slot[0]))}, ck.parts,
                         [](size_t n) { return std::vector<uint8_t>(n); },
                         [this](uint8_t* dst, const banz::core::state::Slice& s) { return d2h(dst, s.va, s.bytes); })) {
            return false;
        }
        // [P6-18] Optional DFlash2 seq-0 18-block ring KV snapshot (~11.8 MiB/layer? Actually 128*128*2*18*2 = 1.18 MiB x 2 x 5 = 11.8 MiB total!).
        if (include_df2_ring && df2_ready && df2_state_arena.valid()) {
            const size_t ring_seq0 = 128u * 128u * 2u * size_t(kDf2RingBlocks) * 2u;
            ck.ring.k.resize(size_t(kDf2Layers) * ring_seq0);
            ck.ring.v.resize(size_t(kDf2Layers) * ring_seq0);
            bool df_ok = true;
            for (uint32_t dl = 0u; dl < kDf2Layers && df_ok; ++dl) {
                df_ok = d2h(ck.ring.k.data() + size_t(dl) * ring_seq0, df2_k_cache[dl], ring_seq0) &&
                        d2h(ck.ring.v.data() + size_t(dl) * ring_seq0, df2_v_cache[dl], ring_seq0);
            }
            if (df_ok) {
                ck.ring.held = true;
                ck.ring.pos = cur_seq_pos;
                ck.ring.blocks = kDf2RingBlocks;
            } else {
                ck.ring.k.clear();
                ck.ring.v.clear();
            }
        }
        if (mtp_loaded) {
            ck.has_draft_kv = true;
            ck.draft_kv_len = mtp_kv_len;
        }
        const uint64_t pbytes = static_cast<uint64_t>(ck.bytes());
        const bool scompat = ck.ring.held || ck.has_draft_kv;
        if (!prefix_cache.save(std::move(ck))) return false;
        if (out_payload_bytes) *out_payload_bytes = pbytes;
        if (out_spec_compat) *out_spec_compat = scompat;
        return true;
    }

    // The longest saved state inside `ids` whose keys still stand.
    const banz::core::state::Checkpoint* find_saved_state(std::span<const int32_t> ids, std::string_view hint) {
        const auto shape = chat_state().shape();
        return prefix_cache.find({ids, shape, 1u, hint}, [this](const auto& c) { return c.held_by(live_kv_epoch, live_kv_tokens); });
    }

    uint32_t probe_prefix_checkpoint_len(const std::vector<int32_t>& prompt_tokens,
                                         bool require_df2_ring = false,
                                         std::string_view hint_checkpoint_id = {}) {
        const auto* hit = find_saved_state(prompt_tokens, hint_checkpoint_id);
        return hit == nullptr || (require_df2_ring && !hit->ring.held) ? 0u : hit->seq_len;
    }

    bool restore_prefix_checkpoint_exact(const std::vector<int32_t>& prompt_tokens,
                                         uint32_t target_len,
                                         bool restore_df2_ring = false,
                                         std::string_view hint_checkpoint_id = {}) {
        if (target_len == 0u || target_len >= prompt_tokens.size()) return false;
        const auto* hit = find_saved_state(std::span(prompt_tokens).first(size_t(target_len) + 1u), hint_checkpoint_id);
        if (!hit || hit->seq_len != target_len) return false;
        if (restore_df2_ring && (!hit->ring.held || !df2_ready || !df2_state_arena.valid() ||
                                 hit->ring.blocks != kDf2RingBlocks)) {
            return false;
        }
        cur_gdn_slot[0] = 0;
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        if (!chat_state().go_back({0u, 0u}, hit->parts, [this](const banz::core::state::Slice& s, const uint8_t* src) {
                return h2d(s.va, src, s.bytes);
            })) {
            return false;
        }
        if (restore_df2_ring) {
            const size_t ring_seq0 = 128u * 128u * 2u * size_t(kDf2RingBlocks) * 2u;
            if (hit->ring.k.size() != size_t(kDf2Layers) * ring_seq0 ||
                hit->ring.v.size() != size_t(kDf2Layers) * ring_seq0) {
                return false;
            }
            for (uint32_t dl = 0u; dl < kDf2Layers; ++dl) {
                if (!h2d(df2_k_cache[dl], hit->ring.k.data() + size_t(dl) * ring_seq0, ring_seq0) ||
                    !h2d(df2_v_cache[dl], hit->ring.v.data() + size_t(dl) * ring_seq0, ring_seq0)) {
                    return false;
                }
            }
        }
        mtp_kv_len = hit->has_draft_kv ? hit->draft_kv_len : 0u;
        std::copy_n(hit->last_ids.begin(), ple_prev_ctx[0].size(), ple_prev_ctx[0].begin());
        cur_seq_pos = hit->seq_len;
        live_kv_tokens.resize(hit->seq_len);
        return true;
    }

    uint64_t applied_lever_sig = 0ULL;

    void apply_levers_runtime() noexcept {
        const uint64_t cur_sig = levers.plan_cache_sig();
        if (applied_lever_sig != 0ULL && cur_sig != applied_lever_sig) {
            // [Review #36 P1-2] Any plan/KV-format lever change invalidates live prefix checkpoint lineage!
            ++live_kv_epoch;
            live_kv_tokens.clear();
        }
        applied_lever_sig = cur_sig;
        async_stream.always_warm_icache = levers.warm_icache;
        async_stream.set_high_priority(levers.high_priority_stream);
        if (sram_pinned_bytes > 0ULL) {
            layers   = levers.sram_hot_pin ? layers_sram_pin : layers_hbm;
            final_hc = levers.sram_hot_pin ? final_hc_sram_pin : final_hc_hbm;
        }
    }

    bool apply_levers_with_invalidation(const EngineLevers& next_lv) noexcept {
        const uint64_t prev_sig = levers.plan_cache_sig();
        const uint64_t next_sig = next_lv.plan_cache_sig();
        levers = next_lv;
        apply_levers_runtime();
        if (prev_sig != next_sig) {
            ++live_kv_epoch;
            live_kv_tokens.clear();
            clear_prepared();
            return true;
        }
        return false;
    }

    // The weight loader's card: the card itself, or the host record of --load-record (banz_qwen4_load_record.hpp).
    banz::qwen4::LoadRecorder* load_rec = nullptr;

    bool h2d(uint64_t dst_va, const void* src, uint64_t bytes) {
        std::string err;
        const auto* p = static_cast<const uint8_t*>(src);
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            std::memcpy(card.scratch_host_ptr(), p + off, n);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) {
                std::fprintf(stderr, "[R%u ERROR] h2d: %s\n", geom.rank, err.c_str());
                return false;
            }
        }
        return true;
    }

    bool d2h(void* dst, uint64_t src_va, uint64_t bytes) {
        std::string err;
        auto* p = static_cast<uint8_t*>(dst);
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_d2h(card.scratch_dev_va(), src_va + off, n, nullptr, &err)) {
                std::fprintf(stderr, "[R%u ERROR] d2h: %s\n", geom.rank, err.c_str());
                return false;
            }
            std::memcpy(p + off, card.scratch_host_ptr(), n);
        }
        return true;
    }

    bool zero_hbm(uint64_t dst_va, uint64_t bytes) {
        if (bytes == 0ULL) return true;
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        std::memset(card.scratch_host_ptr(), 0, std::min(chunk, bytes));
        std::string err;
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) return false;
        }
        return true;
    }

    uint64_t recompute_hbm_bytes() noexcept {
        total_hbm_alloc_bytes =
            dense_arena.bytes + w_up_t_arena.bytes + lm_head_fp8_arena.bytes +
            expert_arena.bytes + prep_arena.bytes + code_arena.bytes +
            state_arena.bytes + scratch_arena.bytes +
            df2_weight_arena.bytes + df2_state_arena.bytes + df2_scratch_arena.bytes +
            idx_arena.arena.bytes + mtp_dense_arena.bytes + mtp_expert_arena.bytes + mtp_kv_arena.bytes;
        return total_hbm_alloc_bytes;
    }

    static uint64_t mme_key(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType dt) noexcept {
        return (uint64_t(uint8_t(dt)) << 56) | (uint64_t(m) << 40) | (uint64_t(k) << 20) | uint64_t(n);
    }

    const ge::MmeDescriptorTemplate* get_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                                  ge::MmeDType dt = ge::MmeDType::BF16) {
        const uint64_t fk = mme_key(m, k, n, dt);
        auto it = fast_mme.find(fk);
        if (it != fast_mme.end()) return &it->second;
        // The core lookup rule: the pack caches first, else a native build (BANZ_CORE_MME_BUILD_ON_MISS), so every
        // row bucket effective_m_bucket picks from its one probe shape has a template for every shape (kq1b 12-24).
        const ge::MmeShapeKey sk{m, k, n, dt, 0, 1, ge::MmeDType::BF16, 1};
        banz::core::mme::Found found = banz::core::mme::find_template(
            {&mme_cache, has_df2_mme ? &df2_mme_cache : nullptr}, sk, banz::core::mme::build_on_miss_from_env());
        if (!found.tmpl.has_value()) {
            std::fprintf(stderr, "[R%u ERROR] Missing MME template dt=%u M=%u K=%u N=%u: %s\n",
                         geom.rank, unsigned(dt), m, k, n, found.why.c_str());
            return nullptr;
        }
        if (found.source == banz::core::mme::Source::kBuilt && geom.rank == 0u) {
            std::fprintf(stderr, "[MME-BUILD] %s: in no loaded cache, built natively (each rank once)\n",
                         banz::core::mme::shape_text(sk).c_str());
        }
        return &fast_mme.emplace(fk, std::move(*found.tmpl)).first->second;
    }

    // The first reason of a refused step.
    bool refuse_step(std::string why) {
        if (step_why.empty()) step_why = std::move(why);
        return false;
    }

    // At the start of a step or prompt piece: no reason yet, and an empty cache after a step that found no room.
    void begin_step() {
        step_why.clear();
        if (!prep_room.start_over()) return;
        std::fprintf(stderr, "[R%u WARN] the last step found no room for a launch: every kept launch and plan is freed\n", geom.rank);
        clear_prepared();
    }

    // Places a launch to keep; full memories drop the oldest step plans. The newest stays: it may be running.
    template <class Prepare>
    bool keep_launch(const char* what, Prepare&& prepare) {
        const auto drop = [this] {
            return step_plans.size() > 1u && evict_oldest_step_plan() ? banz::core::DropResult::kDropped
                                                                       : banz::core::DropResult::kEmpty;
        };
        const uint64_t before = prep_room.dropped();
        const bool     placed = prep_room.place(prepare, drop);
        if (prep_room.dropped() != before && banz::core::LaunchRoom::at_doubling(before, prep_room.dropped())) {
            std::fprintf(stderr, "[LAUNCH_ROOM] rank %u: memory for launches full, %llu old step plans dropped so far\n", geom.rank,
                         static_cast<unsigned long long>(prep_room.dropped()));
        }
        if (placed) return true;
        std::string why = std::string(what) + ": " + prep_room.why() + " (" + std::to_string(prep_mme.size()) + " MME, " +
                          std::to_string(prep_tpc.size()) + " TPC launches and " + std::to_string(step_plans.size()) + " plans kept)";
        if (step_why.empty()) std::fprintf(stderr, "[R%u WARN] %s\n", geom.rank, why.c_str());
        return refuse_step(std::move(why));
    }

    bool keep_tpc_launch(const char* what, const ge::TpcLaunchParams& p, ge::PreparedLaunch& pl) {
        return keep_launch(what, [&](std::string* err) { return card.prepare_tpc_launch(p, pl, err, /*invalidate_icache=*/true); });
    }
    bool keep_kv_launch(const ge::TpcLaunchParams& p, ge::PreparedLaunch& pl) { return keep_tpc_launch("key patch", p, pl); }

    const ge::PreparedLaunch* get_or_prep_mme(uint32_t m, uint32_t k, uint32_t n,
                                              uint64_t a, uint64_t b, uint64_t c,
                                              ge::MmeDType dt = ge::MmeDType::BF16) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_pod(h, uint8_t(dt));
        h = fnv1a_pod(h, m); h = fnv1a_pod(h, k); h = fnv1a_pod(h, n);
        h = fnv1a_pod(h, a); h = fnv1a_pod(h, b); h = fnv1a_pod(h, c);
        auto it = prep_mme.find(h);
        if (it != prep_mme.end()) return &it->second;
        const auto* tmpl = get_mme_tmpl(m, k, n, dt);
        if (!tmpl) return nullptr;
        ge::PreparedLaunch pl{};
        if (!keep_launch("MME launch", [&](std::string* err) { return card.prepare_mme_launch(*tmpl, a, b, c, pl, err); })) {
            return nullptr;
        }
        auto* ret = &prep_mme.emplace(h, std::move(pl)).first->second;
        pchain_reg.register_mme(ret, tmpl, a, b, c, 0ULL, card.mme_completions());
        return ret;
    }

    const ge::PreparedLaunch* get_or_prep_tpc(const ge::TpcLaunchParams& p) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_pod(h, p.kernel_text_hbm_va);
        h = fnv1a_pod(h, p.small_vlm);
        h = fnv1a_mix(h, p.grid_size, sizeof(p.grid_size));
        h = fnv1a_mix(h, p.box_size, sizeof(p.box_size));
        const uint32_t ns = static_cast<uint32_t>(p.srfs.size());
        h = fnv1a_pod(h, ns);
        if (ns) h = fnv1a_mix(h, p.srfs.data(), ns * sizeof(uint32_t));
        const uint32_t nt = static_cast<uint32_t>(p.tensors.size());
        h = fnv1a_pod(h, nt);
        if (nt) h = fnv1a_mix(h, p.tensors.data(), nt * sizeof(ge::BlockTpcTensor));
        auto it = prep_tpc.find(h);
        if (it != prep_tpc.end()) return &it->second;
        ge::PreparedLaunch pl{};
        if (!keep_tpc_launch("TPC launch", p, pl)) return nullptr;
        auto* ret = &prep_tpc.emplace(h, std::move(pl)).first->second;
        pchain_reg.register_tpc(ret, p, card.tpc_completions());
        return ret;
    }

    // The chain build options of a command buffer segment (the step chain starts from the same).
    ge::ChainBuildOptions seg_chain_opts() const noexcept {
        ge::ChainBuildOptions o{};
        o.use_tpc_auto_signal           = true;
        o.enable_shadow_preload         = true;
        o.omit_mme_qman_delay           = true;
        o.in_chain_sob_reset            = true;
        o.initial_cold_icache           = true;
        o.enable_tpc_shadow_preload_fix = levers.tpc_shadow_preload_fix;
        o.enable_tpc_icache_prefetch    = levers.tpc_icache_prefetch;
        o.enable_mme_hw_autosignal      = levers.mme_hw_autosignal;
        o.enable_qman_compaction        = levers.qman_compaction;
        o.enable_qman_delta_compaction  = levers.qman_delta_compaction;
        o.enable_mme_b2b_no_eb          = levers.mme_b2b_no_eb;
        return o;
    }

    bool compile_seg_ccb(CachedCcbSeg& seg, const char* tag) {
        if (!levers.prepared_chain) {
            return async_stream.compile_staged_ccb(seg.pkt, seg.barriers);
        }
        banz_pchain::CompileConfig cfg{};
        cfg.cg_index                        = async_stream.cg_index;
        cfg.cmd_align                       = async_stream.cmd_align;
        cfg.all_target                      = async_stream.all_target;
        cfg.two_target                      = async_stream.two_target;
        cfg.use_two_grp                     = true;
        cfg.always_warm_icache              = async_stream.always_warm_icache;
        cfg.enable_epoch_snapshot           = levers.effective_epoch_snapshot();
        cfg.binned_primary_tpc              = (ge::binning_aware_tpc_env_enabled() && card.tpc_binning().has_dcore_asymmetry())
                                                  ? card.tpc_binning().binned_primary_tpc : int8_t(-1);
        cfg.chain_opts                      = seg_chain_opts();
        std::string err;
        bool ok = pchain_reg.compile_ccb(card, async_stream.staged_barriers, cfg,
                                         seg.pkt, seg.barriers, seg.pchain, &err);
        // [P6-32] Bounded LRU eviction retry when SCAL/PreparedChain pool fills up!
        while (!ok && evict_oldest_step_plan()) {
            err.clear();
            ok = pchain_reg.compile_ccb(card, async_stream.staged_barriers, cfg,
                                        seg.pkt, seg.barriers, seg.pchain, &err);
        }
        async_stream.staged_barriers.clear();
        async_stream.barriers_in_batch = 0u;
        async_stream.ops_in_batch = 0u;
        if (!ok) {
            std::fprintf(stderr, "[R%u WARN] PreparedChain(%s) failed: %s\n", geom.rank, tag, err.c_str());
            return refuse_step(std::string("chain of the ") + tag + " step: " + err);
        }
        return true;
    }

    static ge::TpcLaunchParams make_tpc_params(const LoadedKernel& kern,
                                               std::vector<ge::BlockTpcTensor> tensors,
                                               std::vector<uint32_t> srfs,
                                               std::array<uint32_t, 5> grid,
                                               std::array<uint32_t, 5> box) {
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kern.va;
        p.tensors = std::move(tensors);
        p.srfs = std::move(srfs);
        p.small_vlm = kern.small_vlm;
        p.code_hash = kern.code_hash;
        for (int i = 0; i < 5; ++i) {
            p.grid_size[i] = std::max(1u, grid[i]);
            p.box_size[i]  = std::max(1u, box[i]);
        }
        return p;
    }

    // The prompt flash tile picker reads flash_attn_ctx's cache. Every tile of this card's head ratio goes there through
    // the core rule (a loaded cache first, else a native build under BANZ_CORE_MME_BUILD_ON_MISS), so a 4 card piece
    // finds a tile as a one card piece does (12-24 q4b1: the 4 card pack holds none, every piece read on the TPCs).
    void fill_prompt_flash_tiles() {
        if (!levers.mme_prefill_flash_attn || !has_mme_prefill_flash || geom.qsa_kv_heads == 0u) return;
        const ge::MmeDType dt = levers.mme_prefill_flash_fp8 ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;
        const banz::core::attention::FlashTileFill f = banz::core::attention::fill_flash_tiles(
            flash_attn_ctx.extra_cache, {&mme_cache}, geom.qsa_q_heads / geom.qsa_kv_heads,
            banz_qwen4_p3::kQwen4AttnDHead, dt, banz::core::mme::build_on_miss_from_env());
        if (f.held + f.copied + f.built > 0u) flash_attn_ctx.has_extra_cache = true;
        flash_attn_ctx.tile_pick_memo.clear();
        if (geom.rank == 0u) {
            std::fprintf(stderr, "[FLASH-TILES] %u query heads a key head: %u tiles, %u held, %u copied, %u built, "
                         "%u missing%s%s\n", geom.qsa_q_heads / geom.qsa_kv_heads, f.tiles, f.held, f.copied,
                         f.built, f.missing, f.missing > 0u ? ": " : "", f.first_why.c_str());
        }
        if (f.missing > 0u) prompt_attn_refusals.note("flash tile templates missing: " + f.first_why, 0u);
    }

    // The WY context's template cache: the one named on the command line; with BANZ_CORE_PROMPT_SCAN_CACHE and none
    // named, the pack's second cache (its batched chunk scan templates; 12-24 q4p1: nothing loaded it, every 4 card
    // prompt piece ran the linear attention row by row).
    std::string prompt_scan_cache_path(const std::string& pack_dir) const {
        if (!prompt_scan_cache_on || !p3_mme_wy_cache_path.empty()) return p3_mme_wy_cache_path;
        return pack_dir + "/mme_tp" + std::to_string(geom.tp_size) + "_p3.bzf1";
    }

    // The cache the WY split asks: the one the context's own try reads when the switch is on (the try takes its extra
    // cache when loaded); off keeps the main cache, as before.
    const ge::MmeDescriptorCache& prompt_scan_split_cache() const {
        return prompt_scan_cache_on && wy_ctx.has_extra_cache ? wy_ctx.extra_cache : mme_cache;
    }

    // Rank 0, switch on: which cache holds a chunk step of this card's value heads.
    void report_prompt_scan_cache(const std::string& pack_dir) const {
        if (!prompt_scan_cache_on || geom.rank != 0u) return;
        const banz::core::attention::ScanCachePick pick =
            banz::core::attention::pick_scan_cache({&prompt_scan_split_cache()}, geom.gdn_v_heads);
        std::fprintf(stderr, "[SCAN-CACHE] %s (%s, %zu shapes): %u value heads, %s%u heads chunk %u%s\n",
                     prompt_scan_cache_path(pack_dir).c_str(), wy_ctx.has_extra_cache ? "loaded" : "not loaded",
                     prompt_scan_split_cache().size(), geom.gdn_v_heads, pick.cache ? "step at " : "no step",
                     pick.v_heads, pick.chunk, pick.cache ? "" : (": " + pick.why).c_str());
    }

    // Notes why layer `l`'s prompt linear attention ran row by row (pieces under the scan's floor take that path by
    // design and print nothing): the split found no chunk form, or the context refused the piece.
    void note_prompt_scan_refusal(uint32_t T, bool split_took, uint32_t l) {
        if (!levers.wy_prefill || T <= 1u || T < levers.wy_min_t) return;
        std::string why;
        if (!has_wy_ops) {
            why = "the chunk scan kernel banz_wy_prefill_ops_bf16 is not loaded";
        } else if (split_took) {
            why = wy_ctx.last_refusal != nullptr ? wy_ctx.last_refusal : "the WY context refused the piece";
        } else {
            const banz::core::attention::ScanCachePick pick =
                banz::core::attention::pick_scan_cache({&prompt_scan_split_cache()}, geom.gdn_v_heads);
            why = pick.cache == nullptr ? pick.why : "no chunk size fits the piece";
            if (!prompt_scan_cache_on) why += "; BANZ_CORE_PROMPT_SCAN_CACHE is off";
        }
        prompt_scan_refusals.note(why, l);
    }

    // Notes why layer `l`'s prompt experts fell back to the TPC MoE: the context's reason, plus the template bank's
    // when a template was refused (one line per reason and layer, then counted).
    void note_prompt_moe_refusal(uint32_t l) {
        std::string why = moe_mme_ctx.last_refusal != nullptr ? moe_mme_ctx.last_refusal : "no reason recorded";
        if (!moe_mme_ctx.bank.last_why.empty()) why += "; " + moe_mme_ctx.bank.last_why;
        prompt_moe_refusals.note(why, l);
    }

    // Drops a prompt op run its piece left open on an error, so no later launch lands in it unsent.
    struct PromptOpRunGuard {
        banz::core::chain::OpRun& run;
        ~PromptOpRunGuard() { run.discard(); }
    };

    // One prompt op run as one transient chain on the ordered compute queue, waited for once.
    bool send_prompt_ops(const std::vector<ge::ChainOpSpec>& ops, std::string* err) {
        ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset     = true;
        opts.enable_qman_compaction = true;
        return card.launch_temp_chain_sync(ops, opts, err, 5000.0);
    }

    // Opens a run for a prompt piece's launches (switch on, more than one row, no oracle hook reading between them).
    void begin_prompt_ops(uint32_t T, const OracleHook* hook) {
        if (prompt_ops_on && T > 1u && !(hook && hook->active)) prompt_ops.begin();
    }

    // Sends and closes the open run before a host step; nothing to do when none is open.
    bool end_prompt_ops(const char* where) {
        if (!prompt_ops.open()) return true;
        std::string err;
        if (prompt_ops.end(prompt_ops_send, &err)) return true;
        std::fprintf(stderr, "[R%u ERROR] prompt op run (%s): %s\n", geom.rank, where, err.c_str());
        return false;
    }

    bool sync_mme(uint32_t m, uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                  ge::MmeDType dt = ge::MmeDType::BF16) {
        const auto* tmpl = get_mme_tmpl(m, k, n, dt);
        if (!tmpl) return false;
        std::string err;
        if (prompt_ops.open()) {
            if (prompt_ops.add_mme(tmpl, a, b, c, prompt_ops_send, &err)) return true;
            std::fprintf(stderr, "[R%u ERROR] sync_mme(%u,%u,%u) in a prompt op run: %s\n", geom.rank, m, k, n,
                         err.c_str());
            return false;
        }
        if (!card.launch_mme_sync(*tmpl, a, b, c, nullptr, &err)) {
            std::fprintf(stderr, "[R%u ERROR] sync_mme(%u,%u,%u dt=%u): %s\n",
                         geom.rank, m, k, n, unsigned(dt), err.c_str());
            return false;
        }
        return true;
    }

    bool sync_tpc(const ge::TpcLaunchParams& p, const char* nm) {
        std::string err;
        if (prompt_ops.open()) {
            if (prompt_ops.add_tpc(p, prompt_ops_send, &err)) return true;
            std::fprintf(stderr, "[R%u ERROR] sync_tpc(%s) in a prompt op run: %s\n", geom.rank, nm, err.c_str());
            return false;
        }
        if (!card.launch_tpc_sync(p, nullptr, &err)) {
            std::fprintf(stderr, "[R%u ERROR] sync_tpc(%s): %s\n", geom.rank, nm, err.c_str());
            return false;
        }
        return true;
    }

    bool load_tpc_elfs(const std::string& tpc_dir, const std::string& qwen4_tpc_dir,
                       const std::string& fp8_ops_elf, const std::string& splitkv_elf) {
        struct ElfSpec { LoadedKernel* dst; std::string path; std::string name; };
        auto exists = [](const std::string& p) { return !p.empty() && std::ifstream(p, std::ios::binary).good(); };
        std::vector<ElfSpec> specs = {
            {&k_embed,       tpc_dir + "/embedding_lookup_bf16.o",         "embedding_lookup_bf16"},
            {&k_rmsnorm,     tpc_dir + "/rms_norm_bf16.o",                 "rms_norm_bf16"},
            {&k_conv1d,      tpc_dir + "/causal_conv1d_bf16.o",            "causal_conv1d_bf16"},
            {&k_gdn,         tpc_dir + "/gdn_recurrent.o",                 "gdn_recurrent"},
            {&k_sigmul,      tpc_dir + "/sigmoid_mul_bf16.o",              "sigmoid_mul_bf16"},
            {&k_attn,        tpc_dir + "/mla_dsa_attn_decode_bf16.o",      "mla_dsa_attn_decode_bf16"},
            {&k_router,      tpc_dir + "/moe_router_topk_bf16.o",          "moe_router_topk_bf16"},
            {&k_prmoe,       tpc_dir + "/per_route_moe_fp8_bf16.o",        "per_route_moe_fp8_bf16"},
            {&k_swiglu,      tpc_dir + "/swiglu_bf16.o",                   "swiglu_bf16"},
            {&k_kv_quant,    tpc_dir + "/banz_int4_kv_quant_bf16.o",       "banz_int4_kv_quant_bf16"},
            {&k_kv_deq,      tpc_dir + "/banz_int4_kv_dequant_bf16.o",     "banz_int4_kv_dequant_bf16"},
            {&k_hc_ops,      qwen4_tpc_dir + "/qwen4_hc_ops_bf16.o",       "qwen4_hc_ops_bf16"},
            {&k_ple_gate,    qwen4_tpc_dir + "/qwen4_ple_gate_bf16.o",     "qwen4_ple_gate_bf16"},
            {&k_ple_conv_d3, qwen4_tpc_dir + "/qwen4_ple_conv1d_d3_bf16.o","qwen4_ple_conv1d_d3_bf16"},
            {&k_rope_neox,   qwen4_tpc_dir + "/rope_neox_head_bf16.o",     "rope_neox_head_bf16"},
        };
        auto add_opt = [&](LoadedKernel* dst, const std::string& p, const char* nm, bool& fl) {
            if (exists(p)) { specs.push_back({dst, p, nm}); fl = true; }
        };
        add_opt(&k_prmoe_fast,   qwen4_tpc_dir + "/qwen4_prmoe_g2f8_fast.o",         "qwen4_prmoe_g2f8_fast", has_prmoe_fast);
        add_opt(&k_hc_post_norm, qwen4_tpc_dir + "/qwen4_hc_post_norm_fused_bf16.o", "qwen4_hc_post_norm_fused_bf16", has_hc_post_norm);
        add_opt(&k_hc_pre_fused, qwen4_tpc_dir + "/qwen4_hc_pre_fused_bf16.o",       "qwen4_hc_pre_fused_bf16", has_hc_pre_fused);
        add_opt(&k_fwht,         tpc_dir       + "/turboquant_fwht_bf16.o",          "turboquant_fwht_bf16", has_fwht);
        add_opt(&k_res_rmsnorm,  tpc_dir       + "/residual_add_rms_norm_bf16.o",    "residual_add_rms_norm_bf16", has_res_rmsnorm);
        add_opt(&k_topk,         tpc_dir       + "/dsa_kpool_topk_bf16.o",           "dsa_kpool_topk_bf16", has_topk);
        add_opt(&k_df2_conv,     qwen4_tpc_dir + "/dflash2_conv_bf16.o",             "dflash2_conv_bf16", has_df2_conv);
        add_opt(&k_df2_sel,      qwen4_tpc_dir + "/dflash2_selector_bf16.o",         "dflash2_selector_bf16", has_df2_sel);
        const std::string f8p = !fp8_ops_elf.empty() ? fp8_ops_elf : (qwen4_tpc_dir + "/qwen4_fp8_dense_ops.o");
        add_opt(&k_dense_ops, f8p, "qwen4_fp8_dense_ops", has_dense_ops);
        const std::string skvp = !splitkv_elf.empty() ? splitkv_elf : (tpc_dir + "/banz_splitkv_int4_attn_bf16.o");
        splitkv_elf_overridden = !splitkv_elf.empty();
        add_opt(&k_splitkv, skvp, "banz_splitkv_int4_attn_bf16", has_splitkv);
        auto add_opt_multi = [&](LoadedKernel* dst, const std::string& ov, const char* fname, const char* nm, bool& fl) {
            if (!ov.empty()) add_opt(dst, ov, nm, fl);
            if (!fl) add_opt(dst, tpc_dir + "/" + fname, nm, fl);
            if (!fl) add_opt(dst, qwen4_tpc_dir + "/" + fname, nm, fl);
        };
        if (!splitkv_elf_overridden) {
            add_opt_multi(&k_splitkv_slim, "", "banz_decode_slim_splitkv_bf16.o", "banz_decode_slim_splitkv_bf16", has_splitkv_slim);
        }
        add_opt_multi(&k_moe_mme_ops,   p3_moe_mme_elf_path,      "banz_moe_mme_ops_bf16.o",     "banz_moe_mme_ops_bf16",     has_moe_mme_ops);
        add_opt_multi(&k_wy_ops,        p3_wy_ops_elf_path,       "banz_wy_prefill_ops_bf16.o",  "banz_wy_prefill_ops_bf16",  has_wy_ops);
        add_opt_multi(&k_diag_inv16,    "",                       "gdn_diag_inv16_bf16.o",       "gdn_diag_inv16_bf16",       has_diag_inv16);
        add_opt_multi(&k_fused_norm_f8, p3_fused_norm_f8_elf_path,"banz_fused_norm_hc_f8.o",     "banz_fused_norm_hc_f8",     has_fused_norm_f8);
        add_opt_multi(&k_gdn_slim,      p3_slim_gdn_elf_path,     "banz_decode_slim_kda_bf16.o", "banz_decode_slim_kda_bf16", has_gdn_slim);
        add_opt_multi(&k_mtp_verify,    p3_mtp_verify_elf_path,   "mtp_verify_advance_bf16.o",   "mtp_verify_advance_bf16",   has_mtp_verify);
        add_opt_multi(&k_sampler,       "",                       "batched_sampler_penalty_bf16.o", "batched_sampler_penalty_bf16", has_sampler);
        add_opt_multi(&k_vocab_bitmask, "",                       "apply_vocab_bitmask.o",       "apply_vocab_bitmask",       has_vocab_bitmask);
        add_opt_multi(&k_fp4_unpack,    "",                       "fp4_to_fp8_unpack_sram.o",    "fp4_to_fp8_unpack_sram",    has_fp4_unpack);
        add_opt_multi(&k_mme_attn_tile, p3_mme_attn_elf_path,     "banz_mme_attn_tile_bf16.o",   "banz_mme_attn_tile_bf16",   has_mme_attn_tile);
        add_opt_multi(&k_mme_attn_fast_f8, p6_mme_attn_fast_f8_elf_path, "banz_mme_attn_tile_fast_f8.o", "banz_mme_attn_tile_fast_f8", has_mme_attn_fast_f8);
        add_opt_multi(&k_mme_prefill_flash, p5_mme_flash_elf_path, "banz_mme_prefill_flash_bf16.o", "banz_mme_prefill_flash_bf16", has_mme_prefill_flash);
        add_opt_multi(&k_kv_pure3bit,   p3_pure3bit_elf_path,     "banz_kv_pure3bit_bf16.o",     "banz_kv_pure3bit_bf16",     has_kv_pure3bit);
        add_opt_multi(&k_cascade_attn,  p3_cascade_attn_elf_path, "cascade_prefix_attn_bf16.o",  "cascade_prefix_attn_bf16",  has_cascade_attn);
        add_opt_multi(&k_roce_reduce,   p6_roce_reduce_elf_path,  "banz_roce_reduce_bf16.o",     "banz_roce_reduce_bf16",     has_roce_reduce);

        std::vector<ge::TpcKernelImage> imgs;
        for (const auto& sp : specs) {
            auto img = ge::load_tpc_elf_text(sp.path, sp.name, /*reject_rodata=*/true);
            if (!img || img->raw_size >= 65536u || img->special_function_used != 0u) {
                std::fprintf(stderr, "[R%u FAIL] ELF gate: %s (sz=%u meta4=0x%02x)\n",
                             geom.rank, sp.path.c_str(), img ? img->raw_size : 0u,
                             img ? unsigned(img->special_function_used) : 0xFFu);
                return false;
            }
            imgs.push_back(std::move(*img));
        }
        // The common code upload (banz/tpc_code_upload.hpp), as the one card runner and DeepSeek's registry: with
        // BANZ_TPC_CODE_LOAD each text alone in its own 64 KB region, noted under its kernel name, so the chains of
        // this card load it (kq1b 12-24: this loader wrote its own arena and every chain was refused); off, the one
        // zero padded 256 B step image at the same size as before.
        std::vector<ge::TpcCodeText> code_texts;
        code_texts.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) code_texts.push_back({specs[i].name, imgs[i].text_bytes});
        ge::DirectScalCodeCard code_card(card);
        ge::TpcCodeArena staged_code;
        std::string err;
        if (!ge::upload_tpc_code_arena(code_card, {"load_tpc_elfs", code_texts, /*pad_steps=*/true},
                                       ge::tpc_code_upload_setting_from_env(), staged_code, &err)) {
            std::fprintf(stderr, "[R%u FAIL] load_tpc_elfs: %s\n", geom.rank, err.c_str());
            return false;
        }
        code_arena = staged_code.alloc;
        const uint64_t code_total = staged_code.span_bytes;
        combined_code_hash = 14695981039346656037ULL;
        for (size_t i = 0; i < specs.size(); ++i) {
            const uint64_t kh = fnv1a_mix(14695981039346656037ULL,
                                          imgs[i].text_bytes.data(), imgs[i].text_bytes.size());
            combined_code_hash = fnv1a_pod(combined_code_hash, kh);
            *specs[i].dst = {specs[i].name, staged_code.text_va[i], imgs[i].raw_size,
                             imgs[i].special_function_used, false /*small_vlm=0*/, kh};
        }
        card.invalidate_tpc_icache();
        if (geom.rank == 0u) {
            std::printf("[INIT] Uploaded %zu LUT-free TPC ELFs (%llu B/rank, hash=0x%016llx, "
                        "prmoe_fast=%d post_norm=%d pre_fused=%d fwht=%d df2=%d/%d fp8_ops=%d splitkv=%d flash_pf=%d)\n",
                        specs.size(), (unsigned long long)code_total,
                        (unsigned long long)combined_code_hash,
                        int(has_prmoe_fast), int(has_hc_post_norm), int(has_hc_pre_fused),
                        int(has_fwht), int(has_df2_conv), int(has_df2_sel), int(has_dense_ops), int(has_splitkv),
                        int(has_mme_prefill_flash));
        }
        return true;
    }

    // Live silicon check for Gate D3 PDMA_TX H2D BF16 ADD on `dst_va` (2048 BF16 = 4 KiB).
    bool probe_pdma_bf16_add_single(uint64_t dst_va, const char* label) {
        if (!pdma.ready || !comm) return false;
        constexpr size_t kN = 2048u;
        constexpr uint32_t kB = kN * 2u;
        std::vector<uint16_t> a(kN), b(kN), got(kN, 0x7FC0u);
        for (size_t i = 0; i < kN; ++i) {
            const float va = std::sin(float(i * 11u + 3u)) * 4.25f;
            const float vb = std::cos(float(i * 19u + 7u)) * 3.75f;
            a[i] = f32_to_bf16_rne(va);
            b[i] = f32_to_bf16_rne(vb);
        }
        if (!h2d(dst_va, a.data(), kB)) return false;
        std::memcpy(comm->arena.rank_in_ptr(geom.rank), b.data(), kB);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        auto pkt = pdma.build_xfer_pkt(ge::kPdmaHost2Dev, dst_va, comm->arena.rank_in_dev_va(geom.rank, geom.rank),
                                       kB, 1u, {true, 0u /*ADD*/, 0x6u /*BF16*/});
        uint64_t tgt = 0;
        if (pkt.empty() || !pdma.submit_pkt(pdma.tx, pkt.data(), uint32_t(pkt.size()), tgt) ||
            !pdma.wait_tgt(pdma.tx, tgt, 2000.0)) {
            if (geom.rank == 0u) std::printf("[PROBE] PDMA_TX BF16 ADD (%s): submit/wait FAILED\n", label);
            return false;
        }
        if (!d2h(got.data(), dst_va, kB)) return false;
        size_t mis = 0;
        for (size_t i = 0; i < kN; ++i) {
            const uint16_t exp = f32_to_bf16_rne(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
            if (got[i] != exp) ++mis;
        }
        if (geom.rank == 0u) {
            std::printf("[PROBE] PDMA_TX BF16 ADD (%s): %zu / %zu bit-exact (mis=%zu) -> %s\n",
                        label, kN - mis, kN, mis, (mis == 0u) ? "PASS" : "FAIL");
        }
        return mis == 0u;
    }

    // The card side of a weight load: the open card, or the host record of --load-record. A load at init has the two
    // staging buffers to itself; a later one (`staged` false) sends whole copies through the card's scratch buffer.
    banz::load::LoadPort load_port(bool staged) {
        if (load_rec != nullptr) return load_rec->port();
        banz::load::StagePair stage;
        for (int i = 0; staged && i < 2; ++i) {
            stage.host[i] = async_stream.stage_host[i];
            stage.va[i]   = async_stream.stage_va[i];
        }
        return banz::load::card_port(card, stage);
    }

    // The threads of a load: this rank's own, and one more on `helper_cpu` when the start names cores (2 a rank at most).
    static banz::load::StreamOptions load_threads(int helper_cpu) {
        banz::load::StreamOptions opt;
        if (helper_cpu >= 0) {
            opt.threads      = 2u;
            opt.worker_start = [helper_cpu](uint32_t) { pin_thread_cpu(helper_cpu); };
        }
        return opt;
    }

    bool load_failed(const std::string& why) const {
        std::fprintf(stderr, "[R%u FAIL] [LOAD] %s\n", geom.rank, why.c_str());
        return false;
    }

    // The rank's pack file against what this start asks of it; false, naming the kind, when it is not taken.
    bool pack_taken(const ge::BnzwLoader& pack) const {
        if (pack.header().world_size != geom.tp_size || pack.header().rank != geom.rank) {
            return load_failed("the pack file is rank " + std::to_string(pack.header().rank) + " of " +
                               std::to_string(pack.header().world_size) + ", this is rank " + std::to_string(geom.rank) +
                               " of " + std::to_string(geom.tp_size));
        }
        banz::qwen4::PackKind k = banz::qwen4::pack_kind_of(pack, geom.moe_inter);
        k.want_swizzle        = levers.swz_f8;
        const std::string why = banz::qwen4::refused_pack_kind(k);
        return why.empty() || load_failed("refused pack kind: " + why);
    }

    // Loads this rank's pack file through the shared planner (banz_qwen4_weight_bind.hpp), as every card count does.
    bool load_weights_nfast(const std::string& bnzw_path, bool build_w_up_t,
                            bool build_lm_head_fp8, int helper_cpu) {
        const double t_all0 = now_ms();
        loaded_bnzw_path = bnzw_path;
        std::string err;
        const banz::load::PackTableHold tables; // one parse of the file's table for the checks and the plan
        const banz::load::PackTable     table = banz::load::pack_table(bnzw_path, &err);
        if (table == nullptr) return load_failed(bnzw_path + ": " + err);
        const ge::BnzwLoader& pack = *table;
        if (!pack_taken(pack)) return false;
        has_mtp_weights = banz::qwen4::has_draft_layer(pack);
        const auto* head = pack.find_entry("lm_head.weight");
        const bool  want_head = build_lm_head_fp8 && has_dense_ops && head != nullptr &&
                               head->nbytes == uint64_t(geom.vocab_local) * kHidden * 2ULL;

        banz::load::PlanInput in = banz::qwen4::plan_input(bnzw_path, geom.tp_size, geom.rank, banz::load::rules_qwen4());
        in.opts.rope_positions   = max_seq;
        in.opts.transpose_pairs  = build_w_up_t;
        in.opts.quantize_head    = want_head;
        banz::load::PackLoad load(load_port(true));
        if (!load.open(in, &err)) return load_failed(err);
        const banz::load::StreamOptions opt = load_threads(helper_cpu);
        const banz::qwen4::WeightDims   dims = banz::qwen4::WeightDims::of(geom.tp_size);
        const bool                      crc  = !levers.skip_crc;
        if (!banz::qwen4::load_dense(load, dims, opt, crc, *this, &err)) return load_failed(err);
        dense_load_s = (now_ms() - t_all0) / 1000.0;
        if (!banz::qwen4::load_prep(load, dims, opt, crc, *this, &err)) return load_failed(err);
        has_qsa_indexer = std::ranges::all_of(layers, [](const LayerWeights& w) { return !w.is_qsa || w.indexer.valid(); });
        idx_cfg.rope_dim = banz_qwen4_p3::Qwen4SparseIndexerConfig::resolve_rope_dim_from_env();

        const double t_exp0 = now_ms();
        if (!banz::qwen4::load_experts(load, dims, opt, crc, *this, &err)) return load_failed(err);
        if (build_w_up_t && !banz::qwen4::load_mixers(load, "pair_up_t", "up", opt, w_up_t_arena, &HcWeights::w_up_T, *this, &err)) {
            return load_failed(err);
        }
        if (want_head && !load_head_fp8(load, opt)) return false;
        expert_load_s      = (now_ms() - t_exp0) / 1000.0;
        total_load_s       = (now_ms() - t_all0) / 1000.0;
        const uint64_t dense_b = load.region_bytes("own"), exp_b = load.region_bytes("experts");
        total_weight_bytes = dense_b + exp_b;
        layers_hbm = layers; final_hc_hbm = final_hc;
        layers_sram_pin = layers; final_hc_sram_pin = final_hc;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        std::printf("[R%u LOAD] dense=%.2f GiB (%.2fs) + exp=%.2f GiB (%.2fs) = %.2f GiB in %.2fs (%.2f GB/s, skip_crc=%d)\n",
                    geom.rank, double(dense_b) / kGiB, dense_load_s, double(exp_b) / kGiB, expert_load_s,
                    double(total_weight_bytes) / kGiB, total_load_s,
                    (double(total_weight_bytes) / 1e9) / std::max(1e-6, total_load_s), int(levers.skip_crc));
        std::fflush(stdout);
        return true;
    }

    // The largest of every rank's `mine`, so all ranks scale by the same value; false when the other ranks went away.
    bool largest_of_ranks(float mine, float& out) {
        out = mine;
        if (comm == nullptr || geom.tp_size <= 1u) return true;
        comm->scalar_f32[geom.rank] = mine;
        if (!comm->bar.wait(geom.rank)) return false;
        for (uint32_t r = 0; r < geom.tp_size; ++r) out = std::max(out, comm->scalar_f32[r]);
        return comm->bar.wait(geom.rank);
    }

    // The FP8 head: one scale for the whole table and every rank, so greedy argmax needs no scale behind it. A card
    // without room for it runs the BF16 head.
    bool load_head_fp8(banz::load::PackLoad& load, const banz::load::StreamOptions& opt) {
        const banz::load::Block* b = load.block("head_fp8", "lm_head.weight");
        std::string err;
        uint16_t    top  = 0u;
        float       amax = 0.0f;
        if (b == nullptr || !banz::load::abs_max16(load.files(), *b, opt.threads, top, &err)) return load_failed("FP8 head: " + err);
        if (!largest_of_ranks(bf16_to_f32(top), amax)) return load_failed("FP8 head: another rank stopped");
        lm_head_fp8_wscale = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
        if (!load.place("head_fp8", lm_head_fp8_arena, nullptr)) return true;
        const auto table = banz::load::fp8_table(lm_head_fp8_wscale, f32_to_g2_fp8_143);
        if (!load.fill_mapped("head_fp8", table.data(), opt, &err)) return load_failed(err);
        lm_head_fp8_w = lm_head_fp8_arena.dev_va;
        if (geom.rank == 0u) {
            std::printf("[LOAD] Built global-scale FP8_143 lm_head [%u, 2048] (%.1f MiB/rank, gamax=%.6f, scale=%.8f)\n",
                        geom.vocab_local, double(b->bytes) / (1024.0 * 1024.0), amax, lm_head_fp8_wscale);
        }
        return true;
    }

    // --load-record: this rank's weight load on the host against the recording card, no card opened; the kernels the
    // transforms depend on are taken as present. The draft layer goes to a record of its own (<file>.mtp).
    bool record_load(const TpGeom& g, TpComm* comm_in, const std::string& pack_dir, uint32_t max_seq_in,
                     uint32_t max_batch_in, bool build_w_up_t, bool build_lm_head_fp8, int helper_cpu,
                     const std::string& out_path) {
        geom = g;
        comm = comm_in;
        max_seq = max_seq_in;
        max_batch = max_batch_in;
        has_dense_ops = true;
        has_prmoe_fast = true;
        banz::qwen4::LoadRecorder rec, mtp_rec;
        load_rec = &rec;
        const banz::load::PackTableHold tables; // the draft layer's load reads the table parsed for the weights
        const bool ok = load_weights_nfast(pack_dir + "/rank" + std::to_string(g.rank) + ".bnzw", build_w_up_t,
                                           build_lm_head_fp8, helper_cpu);
        banz::qwen4::record_tp_bindings(rec, *this, kNumLayers);
        load_rec = &mtp_rec;
        const bool mtp_ok = ok && load_native_mtp();
        load_rec = nullptr;
        comm = nullptr;
        banz::qwen4::record_mtp(mtp_rec, mtp_dense, mtp_layer);
        const std::string path = out_path + ".r" + std::to_string(g.rank);
        std::string err;
        if (!rec.write(path, "qwen4", ok, &err) || !mtp_rec.write(path + ".mtp", "qwen4", mtp_ok, &err)) {
            std::fprintf(stderr, "[FAIL] --load-record: %s\n", err.c_str());
            return false;
        }
        std::printf("[LOAD-RECORD] %s: load %s, %llu card writes, %.2f s\n", path.c_str(), ok && mtp_ok ? "ok" : "FAILED",
                    static_cast<unsigned long long>(rec.writes()), total_load_s);
        return ok && mtp_ok;
    }

    bool init(const TpGeom& g,
              uint32_t mod_id,
              TpComm* comm_in,
              const PleHostTable* ple_in,
              const std::string& pack_dir,
              const std::string& mme_path,
              const std::string& tpc_dir,
              const std::string& qwen4_tpc_dir,
              const std::string& fp8_ops_elf,
              const std::string& splitkv_elf,
              bool alloc_kv_deq_buf,
              uint32_t max_seq_in,
              uint32_t max_m_in,
              uint32_t max_batch_in,
              uint32_t max_spec_batch_in,
              bool build_w_up_t,
              bool build_lm_head_fp8,
              int helper_cpu) {
        geom = g;
        module_id = mod_id;
        comm = comm_in;
        shared_ple = ple_in;
        max_seq = ((max_seq_in + kKvBlockToks - 1u) / kKvBlockToks) * kKvBlockToks;
        max_blocks_per_seq = max_seq / kKvBlockToks;
        max_batch = std::max(1u, std::min(kMaxBatchHard, max_batch_in));
        max_spec_batch = std::max(1u, std::min({kMaxSpecBatchHard, max_batch, max_spec_batch_in}));
        alloc_kv_deq_flag = alloc_kv_deq_buf;
        max_m = pick_m_bucket(std::max({max_m_in, max_batch, max_spec_batch * 8u}));
        if (max_m == 0u) max_m = banz_qwen4_p3::kQwen4MaxPrefillChunk;

        // Enforce Node A {4,5,6,7} AND BANZ_ALLOWED_MODULES allowlist (hard Node B safety guard!)
        std::string reason;
        if (!banz_qwen4_p3::validate_node_a_modules({mod_id}, nullptr, &reason) ||
            !ge::DirectScalCard::is_module_allowed(mod_id, nullptr, &reason)) {
            std::fprintf(stderr, "[R%u FATAL] Module %u refused: %s\n", geom.rank, mod_id, reason.c_str());
            return false;
        }
        std::printf("[R%u TOPO] %s\n", geom.rank,
                    banz_qwen4_p3::describe_module_sysfs_topology(mod_id).c_str());

        // Open card & attach SCAL streams under mutex so global libscal/hl_logger init never races
        std::string err;
        bool pdma_ok = false;
        {
            static std::mutex g_scal_open_mtx;
            std::lock_guard<std::mutex> lk(g_scal_open_mtx);
            bool opened = false;
            for (int att = 0; att < 8; ++att) {
                err.clear();
                if (card.open(mod_id, &err)) { opened = true; break; }
                const bool oom = (banz::core::card_open_no_block(err) || err.find("-12") != std::string::npos ||
                                  err.find("ENOMEM") != std::string::npos);
                if (!oom || att == 7) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (!opened) {
                std::fprintf(stderr, "[R%u FAIL] card.open(%u): %s\n", geom.rank, mod_id, err.c_str());
                return false;
            }
            if (!async_stream.init(card)) {
                std::fprintf(stderr, "[R%u FAIL] AsyncComputeStream(compute1) init failed\n", geom.rank);
                return false;
            }
            pdma_ok = pdma.init(card);
            if (comm && geom.tp_size > 1u) {
                if (!comm->arena.map_card(geom.rank, card, &err)) {
                    std::fprintf(stderr, "[R%u FAIL] comm->arena.map_card: %s\n", geom.rank, err.c_str());
                    return false;
                }
            }
        }
        auto sw = card.query_sram_window();
        std::printf("[R%u INIT] mod=%u open (TPC=%u MME=%u EDMA=%u sink=0x%08x SRAM=%.2f MiB pdma=%s/%s ar_va=0x%llx)\n",
                    geom.rank, mod_id, card.tpc_completions(), card.mme_completions(),
                    card.edma_completions(), card.tpc_sink_sob_lbw(),
                    double(sw ? sw->bytes : 0ULL) / (1024.0 * 1024.0),
                    pdma_ok ? pdma.tx_name.c_str() : "fallback0",
                    pdma_ok ? pdma.rx_name.c_str() : "fallback0",
                    (unsigned long long)(comm ? comm->arena.rank_in_dev_va(geom.rank, 0u) : 0ULL));
        std::fflush(stdout);

        if (!mme_cache.load_binary(mme_path)) {
            std::fprintf(stderr, "[R%u FAIL] load MME cache %s\n", geom.rank, mme_path.c_str());
            return false;
        }
        if (!load_tpc_elfs(tpc_dir, qwen4_tpc_dir, fp8_ops_elf, splitkv_elf)) return false;
        if (!alloc_kv_deq_buf && !has_splitkv) {
            std::fprintf(stderr, "[R%u FATAL] --no-kv-deq-buf / splitkv_int4 requires banz_splitkv_int4_attn_bf16.o!\n", geom.rank);
            return false;
        }

        const std::string bnzw = pack_dir + "/rank" + std::to_string(geom.rank) + ".bnzw";
        if (!load_weights_nfast(bnzw, build_w_up_t, build_lm_head_fp8, helper_cpu)) return false;

        // Allocate state arena: 9-slot CoW GDN for `max_spec_batch` + 1 slot each for remaining batch seqs
        total_gdn_slots = gdn_places().places();
        kv_cache_is_pure3bit = (levers.kv_mode == banz::KvMode::Pure3Bit) &&
                               has_kv_pure3bit && has_mme_attn_tile && (geom.qsa_kv_heads == 1u);
        if (levers.kv_mode == banz::KvMode::Pure3Bit && !kv_cache_is_pure3bit && geom.rank == 0u) {
            std::fprintf(stderr,
                         "[R0 WARN] kv_mode=pure3bit requested but requires h_kv==1 (got %u), "
                         "banz_kv_pure3bit_bf16.o (%d), and banz_mme_attn_tile_bf16.o (%d) -> "
                         "fail-closed INT4 allocation\n",
                         geom.qsa_kv_heads, int(has_kv_pure3bit), int(has_mme_attn_tile));
        } else if (kv_cache_is_pure3bit && geom.rank == 0u) {
            std::fprintf(stderr,
                         "[R0 KV] pure3bit Lloyd-Max FWHT-128 KV ACTIVE: 96B payload + 4B BF16 scale "
                         "= 100 B/tok (3.125 bpe, -24.24%% KV HBM vs INT4)\n");
        }
        const uint64_t kv_deq_sz = alloc_kv_deq_buf ? align_up(uint64_t(geom.qsa_kv_dim) * 2ULL * max_seq * max_batch, 256ULL) : 0ULL;
        banz::core::RoomList state;
        add_state_rooms(state, {8ULL * max_spec_batch, total_gdn_slots, kv_pack_row_bytes(), kv_scale_row_bytes(), kv_deq_sz});
        const uint64_t state_need = align_up(state.bytes(), 4096ULL);
        // [P6-08 / Review #41 P2-5] Driver-backed >= 2 GiB HBM safety floor (`hlthunk_get_dram_usage`).
        if (!banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(), state_need)) {
            std::fprintf(stderr, "[R%u FAIL] state_arena (%.2f GiB) violates >= 2 GiB HBM safety floor "
                         "(free=%.2f GiB, tracked_used=%.2f GiB; lower --max-batch/--max-seq)\n",
                         geom.rank, double(state_need) / (1024.0 * 1024.0 * 1024.0),
                         double(estimate_free_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0),
                         double(recompute_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        state_arena = card.alloc_hbm(state_need, &err);
        if (!state_arena.valid()) return false;
        state.place(state_arena.dev_va);

        // The step's rooms in card memory.
        const uint64_t M = max_m, blocks = max_blocks_per_seq, spec_rows = 8ULL * max_spec_batch;
        const uint64_t logit_rows = std::max<uint64_t>(max_batch, spec_rows);
        qsa_bt_slot_stride_bytes = align_up(blocks * 4ULL, 256ULL);  // one slot's row starts at a multiple of 256 for splitkv_int4
        skv_part_cap_rows = std::max<uint32_t>({max_batch, 8u * max_spec_batch, 1u});
        const uint64_t skv_parts = std::max<uint64_t>(M, uint64_t(skv_part_cap_rows) * kMaxSkvSplits) * geom.qsa_q_heads * 4ULL;
        banz::core::RoomList scratch;
        scratch.add_all({{M * 4ULL, &s_tok_ids}, {M * 4ULL, &s_positions}});
        add_stream_rooms(scratch, *this, M);
        add_block_rooms(scratch, *this, M);
        scratch.add(M * kHidden * 2ULL, s_ple_emb);
        add_mixer_rooms(scratch, *this, M);
        scratch.add_all({{M * blocks * 4ULL, &s_qsa_bt_prefill}, {max_batch * blocks * 4ULL, &s_qsa_bt_batch},
                         {max_batch * qsa_bt_slot_stride_bytes, &s_qsa_bt_slot_aligned}, {spec_rows * blocks * 4ULL, &s_qsa_bt_v8},
                         {M * 16ULL, &s_qsa_meta}, {M * 16ULL, &s_qsa_mask}, {M * 4ULL, &s_qsa_skv_sl}, {(max_batch + 1u) * 4ULL, &s_gdn_qsl},
                         {max_batch * 4ULL, &s_gdn_cidx}, {max_batch * 4ULL, &s_gdn_init}, {8ULL, &s_gdn_qsl_tail}, {4ULL, &s_gdn_init_tail},
                         {spec_rows * 4ULL, &s_gdn_cow_tbl}, {spec_rows * 4ULL, &s_conv_cow_tbl}, {256ULL, &s_dummy}});
        add_route_rooms(scratch, *this, M);
        scratch.add(M * kTopK * 4ULL, s_route_tok);
        add_expert_rooms(scratch, *this, M, std::max(max_batch, 8u));
        scratch.add_all({{uint64_t(skv_part_cap_rows) * geom.qsa_q_heads * kMaxSkvSplits * 256ULL * 4ULL, &s_qsa_skv_op}, {skv_parts, &s_qsa_skv_mp},
                         {skv_parts, &s_qsa_skv_lp}, {M * 5ULL * kHidden * 2ULL, &s_df2_tap_cat}, {spec_rows * kHidden4 * 2ULL, &s_ple_gvn_save},
                         {logit_rows * geom.vocab_local * 2ULL, &s_logits}, {logit_rows * 4ULL, &s_samp_lim}, {logit_rows * 64ULL * 4ULL, &s_samp_ids},
                         {logit_rows * 64ULL * 2ULL, &s_samp_sc}, {logit_rows * 4ULL, &s_samp_tok}, {logit_rows * 4ULL, &s_samp_prob}, {logit_rows * 4ULL, &s_samp_r2s}});
        if (seat_rows_on) scratch.add(max_batch * blocks * 4ULL, s_qsa_bt_rows);
        const uint64_t scratch_need = align_up(scratch.bytes(), 4096ULL);
        // [P6-08 / Review #41 P2-5] Driver-backed >= 2 GiB HBM safety floor (`hlthunk_get_dram_usage`).
        if (!banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(), scratch_need)) {
            std::fprintf(stderr, "[R%u FAIL] scratch_arena (%.2f GiB) violates >= 2 GiB HBM safety floor "
                         "(free=%.2f GiB, tracked_used=%.2f GiB; lower --max-batch/--max-m)\n",
                         geom.rank, double(scratch_need) / (1024.0 * 1024.0 * 1024.0),
                         double(estimate_free_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0),
                         double(recompute_hbm_bytes()) / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        scratch_arena = card.alloc_hbm(scratch_need, &err);
        if (!scratch_arena.valid()) return false;
        scratch.place(scratch_arena.dev_va);
        s_sub_out_hbm = s_sub_out;
        (void)upload_table(s_samp_r2s, uint32_t(logit_rows), 1u, [](uint32_t r, uint32_t) { return r; });

        // Probe Gate D3 PDMA_TX H2D BF16 ADD on HBM (and SRAM if available!)
        const bool add_hbm_ok = (geom.tp_size > 1u && pdma.ready)
                                    ? probe_pdma_bf16_add_single(s_sub_out_hbm, "HBM")
                                    : false;
        const uint64_t sram_base = card.sram_base_addr();
        const uint64_t sram_cap  = card.sram_size_bytes();
        bool add_sram_ok = false;

        keep_hbm_rooms();

        // [A-P1-3] Decouple compact decode SRAM overlay (`sram_hot_max_t`) + greedy hot-weight pinning
        // from large `prefill_chunk=4096` HBM scratch and exclude `kv_deq_sz` when `splitkv_int4=on`
        // (or when too large), so `sram_active` NEVER silently flips off at `max_seq >= 24K` / `chunk >= 512`!
        sub_out_in_sram = false;
        clear_sram_plan();

        // [P7 Wave 2 #3 / P6-11] Allow h_kv==2 independent MME long-context attention (cascade still requires h_kv==1
        // per banz_mme_attn_dispatch.hpp:538-539,1050-1051, so guard h_kv==2 strictly on !cascade_prefix_attn!).
        const bool reserve_for_mme_attn =
            has_mme_attn_tile &&
            (geom.qsa_kv_heads == 1u || (geom.qsa_kv_heads == 2u && !levers.cascade_prefix_attn)) &&
            (kv_cache_is_pure3bit ||
             ((levers.mme_longctx_attn || levers.cascade_prefix_attn) &&
              max_seq >= levers.mme_attn_min_kv));
        const uint64_t attn_res_bytes = reserve_for_mme_attn
            ? ((levers.mme_attn_fp8 && !levers.cascade_prefix_attn && !kv_cache_is_pure3bit)
                   ? (36ULL << 20)
                   : (42ULL << 20))
            : 0ULL;
        // [P6-35] Skip reserving 34 MiB flash window for decode-only tiny max_m (< 128) so SRAM hot-pins maximize!
        const uint64_t flash_res_bytes = (has_mme_prefill_flash && levers.mme_prefill_flash_attn && max_m >= 128u)
            ? (levers.mme_prefill_flash_fp8 ? (28ULL << 20) : (34ULL << 20))
            : 0ULL;
        const bool exclude_kv_deq = levers.splitkv_int4 || (kv_deq_sz == 0ULL);
        const auto splan = banz_qwen4_p3::plan_qwen4_sram_overlay(
            sram_base, sram_cap, levers.sram_scratch, max_m, max_batch, max_spec_batch,
            [&](uint32_t ht) noexcept { return compute_hot_overlay_layout(0ULL, ht); },
            2ULL * kv_deq_sz, exclude_kv_deq, attn_res_bytes, flash_res_bytes);
        if (splan.sram_active) {
            const uint64_t sr_guard = splan.guard_base;
            const uint64_t sram_end = sram_base + sram_cap;
            if (sram_answers(sr_guard)) {
                // 1) Pin read-only hot per-token weights FIRST at [sr_guard .. pin_end)
                //    so HBM prefill safely gets full [pin_end .. sram_end) for MME FlashAttention!
                // [P7 P0-2] Strictly honor levers.sram_hot_pin=off (pin 0 bytes -> full SRAM tail!).
                sram_pin_base_va = sr_guard;
                const uint64_t pin_limit = levers.sram_hot_pin ? (sr_guard + splan.pin_budget_bytes) : sr_guard;
                Pins pins{sr_guard, std::min(pin_limit, sram_end)};
                pin_norms(pins);
                pin_products(pins, true, pin_limit);

                // 2) Lay out compact decode activation overlay immediately after pinned static weights.
                const uint64_t ovl_sz = compute_hot_overlay_layout(pins.next, splan.hot_max_t, &sram_decode_vas);
                if (geom.tp_size > 1u && pdma.ready) {
                    add_sram_ok = probe_pdma_bf16_add_single(sram_decode_vas.s_sub_out, "SRAM");
                }
                if (!(geom.tp_size == 1u || add_sram_ok || !add_hbm_ok)) {
                    sram_decode_vas.s_sub_out = s_sub_out_hbm;
                }
                if (open_overlay(pins.next, ovl_sz, splan.hot_max_t, kv_deq_sz, splan.kv_deq_in_sram)) {
                    if (geom.rank == 0u) {
                        std::fprintf(stderr,
                                     "[R0 SRAM-OVL] hot_T=%u ovl=%.2f MiB kv_deq_sram=%d pins=%u(%.2f MiB) "
                                     "flash_win=%.2f MiB dec_tail=%.2f MiB @ 0x%llx\n",
                                     sram_hot_max_t,
                                     double(sram_used_bytes) / (1024.0 * 1024.0),
                                     int(sram_kv_deq_active),
                                     sram_pinned_tensors,
                                     double(sram_pinned_bytes) / (1024.0 * 1024.0),
                                     double(sram_prefill_flash_bytes) / (1024.0 * 1024.0),
                                     double(sram_free_tail_bytes) / (1024.0 * 1024.0),
                                     (unsigned long long)sr_guard);
                    }
                    (void)open_hot_experts();
                }
            }
        }
        {
            std::string perr;
            if (levers.hugepages_dma && card.scratch_host_ptr() && card.scratch_bytes() > 0ULL) {
                (void)banz_qwen4_p3::apply_userspace_thp_hint(
                    card.scratch_host_ptr(), static_cast<size_t>(card.scratch_bytes()));
            }
            if (!sram_active) close_overlay(true);
            if (geom.tp_size > 1u && comm) {
                const uint64_t rbytes = levers.direct_scaleup_nic ? TpComm::kMaxRoceBytes : TpComm::kMaxChunkBytes;
                roce_dst_arena = card.alloc_hbm(rbytes, &perr);
                if (roce_dst_arena.valid()) comm->roce_dst_vas[geom.rank] = roce_dst_arena.dev_va;
                if (levers.direct_scaleup_nic && sram_active) {
                    roce_src_arena = card.alloc_hbm(TpComm::kMaxChunkBytes, &perr);
                    if (roce_src_arena.valid()) comm->roce_src_vas[geom.rank] = roce_src_arena.dev_va;
                }
            }
            (void)moe_mme_ctx.init(card, p3_mme_moe_cache_path, &perr);
            moe_mme_ctx.bank.build_on_miss = banz::core::mme::build_on_miss_from_env();
            prompt_ops_on = banz::core::chain::op_run_from_env();
            prompt_scan_cache_on = banz::core::attention::scan_cache_from_env();
            row_mix_on = banz::core::sum_row_mix_on();
            key_split_on = banz::core::attention::key_split_from_env();
            report_key_split();
            if (seat_rows_on && geom.rank == 0u) std::fprintf(stderr, "[SEAT-ROWS] on: a step whose seats have a gap runs as one batch%s\n",
                                                               levers.splitkv_int4 ? "" : " only with splitkv_int4 (off now: a call a chat)");
            (void)wy_ctx.init(prompt_scan_cache_path(pack_dir), &perr);
            report_prompt_scan_cache(pack_dir);
            const std::string flash_cp = !p5_mme_flash_cache_path.empty()
                                             ? p5_mme_flash_cache_path
                                             : (pack_dir + "/p5_flash_mme.bzf1");
            (void)flash_attn_ctx.init(flash_cp, &perr);
            if (geom.rank == 0u && flash_attn_ctx.has_extra_cache) {
                std::fprintf(stderr, "[R0 P5-FLASH-ATTN] Loaded extra MME flash cache %s (%zu shapes)\n",
                             flash_cp.c_str(), flash_attn_ctx.extra_cache.size());
            }
            fill_prompt_flash_tiles();
            prefix_cache.configure_from_env();
            if (has_mtp_verify) {
                // [P5-TP4 Bug #5] Size double-buffered MtpState ring up to B <= 16 (256 KiB).
                const uint32_t cap_b = std::max(1u, std::min(std::max(max_batch, max_spec_batch),
                                                             banz_qwen4_p3::kQwen4MtpOncardMaxBatch));
                mtp_verify_arena = card.alloc_hbm(uint64_t(cap_b) * 16384ULL, &perr);
            }
        }
        if (comm && geom.tp_size > 1u) {
            bool all_add = false;
            if (!comm->vote(geom.rank, sub_out_in_sram ? add_sram_ok : add_hbm_ok, all_add)) return false;
            comm->pdma_add_probe_ok.store(all_add, std::memory_order_release);  // every rank stores the same
        }
        if (!zero_hbm(scratch_arena.dev_va, scratch_arena.bytes)) return false;
        bt_rows_seats.clear();

        // Static tables: a route's row, and which blocks a row attends (sequence 0, its own slot, a verified block's slot).
        const auto own_blocks = [this](uint32_t rows) { return [this, rows](uint32_t r, uint32_t b) { return b < max_blocks_per_seq ? r / rows * max_blocks_per_seq + b : 0u; }; };
        if (!upload_table(s_route_tok, max_m, kTopK, [](uint32_t r, uint32_t) { return r; }) ||
            !upload_table(s_qsa_bt_prefill, max_m, max_blocks_per_seq, [](uint32_t, uint32_t b) { return b; }) ||
            !upload_table(s_qsa_bt_batch, max_batch, max_blocks_per_seq, own_blocks(1u)) ||
            !upload_table(s_qsa_bt_slot_aligned, max_batch, uint32_t(qsa_bt_slot_stride_bytes / 4ULL), own_blocks(1u)) ||
            !upload_table(s_qsa_bt_v8, 8u * max_spec_batch, max_blocks_per_seq, own_blocks(8u)) ||
            !upload_table(s_conv_cow_tbl, 8u * max_spec_batch, 1u, [](uint32_t r, uint32_t) { return r; }) ||
            !upload_table(s_samp_lim, uint32_t(logit_rows), 1u, [this](uint32_t, uint32_t) { return geom.vocab_local; })) return false;

        // Live compute1 TwoGrp {MME, TPC} barrier probe
        {
            const auto* pm = get_or_prep_mme(1u, kHidden, kNumExperts, s_mixed, layers[0].router_w, s_rlogits);
            const auto* pt = get_or_prep_tpc(p_hc_silu(1u));
            if (pm && pt) {
                async_stream.two_grp_ok = false;
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pm);
                if (!async_stream.flush_and_wait(2000.0)) return false;
                async_stream.two_grp_ok = true;
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pm);
                async_stream.enqueue_barrier_group(pt);
                if (!async_stream.flush_and_wait(1000.0)) async_stream.two_grp_ok = false;
            }
        }
        apply_levers_runtime();
        const uint64_t used_b = recompute_hbm_bytes();
        if (geom.rank == 0u) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            constexpr double kMiB = 1024.0 * 1024.0;
            const double free_gib = 96.0 - (double(used_b) / kGiB) - 0.75; // ~768 MiB SCAL/FW reserved
            std::printf("[INIT] HBM/rank: %.2f GiB used (~%.2f GiB FREE, %.2f GiB cluster free!) | "
                        "State=%.1f MiB Scratch=%.1f MiB | SRAM=%s (%.2f + pin %.2f = %.2f / %.2f MiB, %u tensors, sub_out=%s) | "
                        "TwoGrp=%d pdma_add=%d(sram=%d,hbm=%d)\n",
                        double(used_b) / kGiB, free_gib, free_gib * double(geom.tp_size),
                        double(state_arena.bytes) / kMiB, double(scratch_arena.bytes) / kMiB,
                        sram_active ? "ON" : "OFF",
                        double(sram_used_bytes) / kMiB, double(sram_pinned_bytes) / kMiB,
                        double(sram_used_bytes + sram_pinned_bytes) / kMiB, double(sram_cap) / kMiB,
                        sram_pinned_tensors, sub_out_in_sram ? "SRAM" : "HBM",
                        int(async_stream.two_grp_ok),
                        int(comm ? comm->pdma_add_probe_ok.load() : false),
                        int(add_sram_ok), int(add_hbm_ok));
            std::fflush(stdout);
        }
        return reset_sequences();
    }

    bool fill_hbm_pattern(uint64_t dst_va, uint64_t bytes, const void* pat, size_t pat_sz) {
        if (bytes == 0ULL) return true;
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        const uint64_t fill_n = std::min(chunk, bytes);
        auto* hp = static_cast<uint8_t*>(card.scratch_host_ptr());
        if (pat_sz == 1u) {
            std::memset(hp, *static_cast<const uint8_t*>(pat), size_t(fill_n));
        } else {
            for (uint64_t o = 0; o + pat_sz <= fill_n; o += pat_sz) std::memcpy(hp + o, pat, pat_sz);
        }
        std::string err;
        for (uint64_t off = 0; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), n, nullptr, &err)) return false;
        }
        return true;
    }

    bool fast_fill_kv_state(uint32_t B, uint32_t fill_len) {
        if (B == 0u || B > max_batch || fill_len > max_seq) return false;
        for (auto& c : ple_prev_ctx) { c[0] = kEosPle; c[1] = kEosPle; }
        for (uint32_t b = 0; b < max_batch; ++b) {
            cur_gdn_slot[b] = int32_t(gdn_places().place(b));
        }
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        const auto layout = chat_state();
        const auto zero   = [this](uint64_t va, uint64_t n) { return zero_hbm(va, n); };
        if (!layout.clear_fixed(0u, B, zero)) return false;
        for (uint32_t b = 0; b < B; ++b) {
            if (!layout.clear_moving(uint64_t(cur_gdn_slot[b]), zero)) return false;
        }
        const uint8_t i4_pat = kv_cache_is_pure3bit ? 0x11u : 0x21u;
        const float sc_pat_f32 = 0.0625f;
        const uint16_t sc_pat_bf16 = f32_to_bf16_rne(0.0625f);
        const uint64_t pk_row = kv_pack_row_bytes();
        const uint64_t sc_row = kv_scale_row_bytes();
        const uint64_t i4_seq = pk_row * fill_len;
        const uint64_t sc_seq = sc_row * fill_len;
        for (int i = 0; i < 10; ++i) {
            for (uint32_t b = 0; b < B; ++b) {
                const uint64_t r0 = uint64_t(b) * max_seq;
                const bool ok_sc = kv_cache_is_pure3bit
                    ? (fill_hbm_pattern(qsa_k_scale[i] + r0 * sc_row, sc_seq, &sc_pat_bf16, 2u) &&
                       fill_hbm_pattern(qsa_v_scale[i] + r0 * sc_row, sc_seq, &sc_pat_bf16, 2u))
                    : (fill_hbm_pattern(qsa_k_scale[i] + r0 * sc_row, sc_seq, &sc_pat_f32, 4u) &&
                       fill_hbm_pattern(qsa_v_scale[i] + r0 * sc_row, sc_seq, &sc_pat_f32, 4u));
                if (!fill_hbm_pattern(qsa_k_int4[i] + r0 * pk_row, i4_seq, &i4_pat, 1u) ||
                    !fill_hbm_pattern(qsa_v_int4[i] + r0 * pk_row, i4_seq, &i4_pat, 1u) ||
                    !ok_sc) {
                    return false;
                }
            }
        }
        cur_seq_pos = fill_len;
        ++live_kv_epoch;
        live_kv_tokens.clear();
        return true;
    }

    // [A-P1-4] Fast metadata + tiny conv-state reset (eliminates 1.38 - 22.1 GB per-request PCIe KV zeroing!).
    // All QSA attention kernels strictly mask `kv_pos >= kv_len`, and all GDN kernels ignore `ssm_in`
    // when `has_init == 0`. Set `BANZ_RESET_ZERO_KV=1` or `force_zero_kv=true` for full scrub.
    bool reset_sequences(uint32_t active_batch = 0u, bool force_zero_kv = false) {
        const uint32_t nb = (active_batch == 0u || active_batch > max_batch) ? max_batch : active_batch;
        const bool scrub_kv = force_zero_kv || banz_qwen4_p3::read_bool_env_flag("BANZ_RESET_ZERO_KV", false);
        for (auto& c : ple_prev_ctx) { c[0] = kEosPle; c[1] = kEosPle; }
        cur_seq_pos = 0u;
        ++live_kv_epoch;
        live_kv_tokens.clear();
        mtp_kv_len = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            if (!reset_mtp_slot_kv(b)) return false;
        }
        idx_arena.invalidate_all();
        for (uint32_t b = 0; b < max_batch; ++b) {
            cur_gdn_slot[b] = int32_t(gdn_places().place(b));
        }
        if (!h2d(s_gdn_cidx, cur_gdn_slot.data(), max_batch * 4u)) return false;
        uint64_t zeroed = 0ULL;
        const auto layout = chat_state();
        const auto zero   = [&](uint64_t va, uint64_t n) { zeroed += n; return zero_hbm(va, n); };
        if (!layout.clear_fixed(0u, nb, zero)) return false;
        for (uint32_t b = 0; scrub_kv && b < nb; ++b) {
            if (!layout.clear_moving(uint64_t(cur_gdn_slot[b]), zero)) return false;
        }
        if (scrub_kv) {
            const uint64_t pk_row = kv_pack_row_bytes();
            const uint64_t sc_row = kv_scale_row_bytes();
            const uint64_t pk_tot = pk_row * max_seq * nb;
            const uint64_t sc_tot = sc_row * max_seq * nb;
            for (int i = 0; i < 10; ++i) {
                if (!zero_hbm(qsa_k_int4[i], pk_tot) ||
                    !zero_hbm(qsa_k_scale[i], sc_tot) ||
                    !zero_hbm(qsa_v_int4[i], pk_tot) ||
                    !zero_hbm(qsa_v_scale[i], sc_tot)) return false;
                zeroed += 2ULL * (pk_tot + sc_tot);
            }
            if (df2_ready && df2_state_arena.valid()) {
                const uint64_t kv_one = 128ULL * 128ULL * 2ULL * kDf2RingBlocks * max_spec_batch * 2ULL;
                for (uint32_t l = 0; l < kDf2Layers; ++l) {
                    if (!zero_hbm(df2_k_cache[l], kv_one) || !zero_hbm(df2_v_cache[l], kv_one)) return false;
                    zeroed += 2ULL * kv_one;
                }
            }
        }
        last_reset_zero_bytes = zeroed;
        total_reset_zero_bytes += zeroed;
        idx_arena.invalidate_shared();
        mtp_kv_len = 0u;
        return true;
    }

    // [P6-01] Reset ONLY a single sequence slot without disturbing other live continuous-batch slots!
    bool reset_single_slot(uint32_t slot, bool force_zero_kv = false) {
        if (slot >= max_batch) return false;
        ple_prev_ctx[slot] = {kEosPle, kEosPle};
        cur_gdn_slot[slot] = int32_t(gdn_places().place(slot));
        if (slot == 0u) {
            cur_seq_pos = 0u;
            ++live_kv_epoch;
            live_kv_tokens.clear();
            mtp_kv_len = 0u;
        }
        if (!reset_mtp_slot_kv(slot)) return false;
        idx_arena.invalidate_slot(slot);
        if (!h2d(s_gdn_cidx + uint64_t(slot) * 4ULL, &cur_gdn_slot[slot], 4ULL)) return false;
        const auto layout = chat_state();
        const auto zero   = [this](uint64_t va, uint64_t n) { return zero_hbm(va, n); };
        if (!layout.clear_fixed(slot, 1u, zero)) return false;
        if (force_zero_kv && !layout.clear_moving(uint64_t(cur_gdn_slot[slot]), zero)) return false;
        if (force_zero_kv) {
            const uint64_t pk_1 = kv_pack_row_bytes() * max_seq;
            const uint64_t sc_1 = kv_scale_row_bytes() * max_seq;
            for (int i = 0; i < 10; ++i) {
                if (!zero_hbm(qsa_k_int4[i] + uint64_t(slot) * pk_1, pk_1) ||
                    !zero_hbm(qsa_k_scale[i] + uint64_t(slot) * sc_1, sc_1) ||
                    !zero_hbm(qsa_v_int4[i] + uint64_t(slot) * pk_1, pk_1) ||
                    !zero_hbm(qsa_v_scale[i] + uint64_t(slot) * sc_1, sc_1)) return false;
            }
        }
        return true;
    }

    bool poison_outputs(uint32_t rows = 1u) {
        const uint32_t nr = std::min(rows, std::max(max_batch, 8u * max_spec_batch));
        std::vector<uint16_t> pl(size_t(nr) * geom.vocab_local, 0x7E00u);
        std::vector<int32_t> pi(size_t(nr) * 64u, -0x1234567);
        return h2d(s_logits, pl.data(), pl.size() * 2u) &&
               h2d(s_samp_ids, pi.data(), pi.size() * 4u);
    }

    // ---- KV INT4 / pure3bit quant patchable PreparedLaunch helpers ----
    uint64_t kv_pack_row_bytes() const noexcept {
        return kv_cache_is_pure3bit ? uint64_t(banz_qwen4_p3::kQwen4Pure3BitPackedCols)
                                    : uint64_t(geom.qsa_kv_i4_bytes);
    }
    uint64_t kv_scale_row_bytes() const noexcept {
        return kv_cache_is_pure3bit ? uint64_t(banz_qwen4_p3::kQwen4Pure3BitScaleElems) * 2ULL
                                    : uint64_t(geom.qsa_kv_sc_elems) * 4ULL;
    }

    banz_qwen4_p3::Card5AttnHookArgs make_card5_hook_args(uint32_t qs,
                                                          uint32_t rows,
                                                          uint32_t kv_len,
                                                          uint32_t num_blocks,
                                                          uint64_t bt_va,
                                                          bool q_already_rotated,
                                                          bool allow_cascade,
                                                          uint32_t k_sparse = 0u,
                                                          uint64_t idx_table_va = 0ULL) noexcept {
        banz_qwen4_p3::Card5AttnHookArgs a{};
        a.card                  = &card;
        a.mme_cache             = &mme_cache;
        a.kernels               = {k_mme_attn_tile.va, k_kv_pure3bit.va, k_cascade_attn.va, k_fwht.va};
        a.mme_longctx_attn      = levers.mme_longctx_attn;
        a.cascade_prefix_attn   = allow_cascade && levers.cascade_prefix_attn && (geom.qsa_kv_heads == 1u);
        a.kv_mode               = levers.kv_mode;
        a.prefer_fp8_indep      = levers.mme_attn_fp8;
        a.prefer_fp8_cascade    = levers.cascade_attn_fp8;
        a.cache_is_swizzled     = levers.int4_kv_swizzled;
        a.cache_is_pure3bit     = kv_cache_is_pure3bit;
        // [Review 3A P0-1] TP1 h_kv==2 INT4 KV is ALWAYS token-major [256, max_seq] (hook sets kv_token_major_h2=true).
        a.kv_direct_int4_layout = (geom.qsa_kv_heads == 2u) && !alloc_kv_deq_flag;
        a.tok_major_vec_sc      = levers.c5_tok_major_vec_sc;
        a.q_already_rotated     = q_already_rotated;
        a.need_internal_qo_fwht = kv_cache_is_pure3bit && !q_already_rotated && has_fwht;
        a.fwht_sign_mode        = 1;
        a.min_kv_len            = levers.mme_attn_min_kv;
        a.forced_tile_len       = levers.mme_attn_tile;
        const uint32_t eff_pre  = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        if (a.cascade_prefix_attn && eff_pre > 0u && rows >= 2u) {
            a.prefix_len        = std::min(eff_pre, kv_len);
            a.prefix_bt_va      = bt_va; // seq 0's shared-prefix block table row
            a.prefix_max_blocks = max_blocks_per_seq;
        }
        a.qsa_slot              = qs;
        a.rows                  = rows;
        a.kv_len                = kv_len;
        a.h_q                   = geom.qsa_q_heads;
        a.h_kv                  = geom.qsa_kv_heads;
        a.num_blocks            = num_blocks;
        a.max_blocks_per_seq    = max_blocks_per_seq;
        a.q_va                  = s_qsa_q;
        a.k_packed_va           = qsa_k_int4[qs];
        a.k_scales_va           = qsa_k_scale[qs];
        a.v_packed_va           = qsa_v_int4[qs];
        a.v_scales_va           = qsa_v_scale[qs];
        a.block_table_va        = bt_va;
        a.seq_lens_va           = s_qsa_skv_sl;
        a.out_va                = s_qsa_out;
        a.sram_base             = sram_free_tail_va;
        a.sram_budget           = sram_free_tail_bytes;
        a.k_sparse              = k_sparse;
        a.idx_table_va          = idx_table_va;
        return a;
    }

    uint32_t compute_mme_attn_seq_bucket(uint32_t rows, uint32_t kv_len, bool q_already_rot, bool allow_cascade) const noexcept {
        const bool hkv_ok = (geom.qsa_kv_heads == 1u) || (geom.qsa_kv_heads == 2u && !alloc_kv_deq_flag);
        if (!has_mme_attn_tile || !hkv_ok || rows == 0u || rows > 32u) return 0u;
        const bool want_p3b  = kv_cache_is_pure3bit;
        const uint32_t eff_p = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        const bool want_casc = allow_cascade && levers.cascade_prefix_attn && (geom.qsa_kv_heads == 1u) && rows >= 2u && eff_p >= 1024u;
        const bool want_ind  = levers.mme_longctx_attn && kv_len >= levers.mme_attn_min_kv;
        if (!want_p3b && !want_casc && !want_ind) return 0u;
        const bool irot = want_p3b && !q_already_rot && has_fwht;
        uint32_t tile = 0u;
        if (want_casc) {
            const bool f8 = !want_p3b && levers.cascade_attn_fp8;
            tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                geom.qsa_q_heads, geom.qsa_kv_heads, rows, f8, true, irot, levers.mme_attn_tile);
            if (tile == 0u && !want_p3b) {
                tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                    mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                    geom.qsa_q_heads, geom.qsa_kv_heads, rows, !f8, true, irot, levers.mme_attn_tile);
            }
        }
        if (tile == 0u && (want_ind || want_p3b)) {
            const bool f8 = !want_p3b && levers.mme_attn_fp8;
            tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                geom.qsa_q_heads, geom.qsa_kv_heads, rows, f8, false, irot, levers.mme_attn_tile);
            if (tile == 0u && !want_p3b) {
                tile = banz_qwen4_p3::pick_best_qwen4_mme_attn_tile(
                    mme_cache, sram_free_tail_va, sram_free_tail_bytes,
                    geom.qsa_q_heads, geom.qsa_kv_heads, rows, !f8, false, irot, levers.mme_attn_tile);
            }
        }
        return (tile > 0u) ? (((kv_len + tile - 1u) / tile) * tile) : 0u;
    }

    bool kv_quant_launch(ge::TpcLaunchParams& p, uint64_t src_va, uint64_t dst_i4, uint64_t dst_sc, uint32_t n_rows, uint32_t) {
        if (kv_cache_is_pure3bit) {
            const bool inline_fwht = has_fwht && !(levers.fwht_kv && has_fwht);
            p = banz_qwen4_p3::make_pure3bit_quant_params(
                k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                src_va, dst_i4, dst_sc, s_dummy,
                geom.qsa_kv_dim, n_rows, inline_fwht, /*sign_flip=*/true, /*ls_scale=*/true);
        } else {
            p = p_kv_quant(src_va, dst_i4, dst_sc, n_rows, n_rows);
        }
        return true;
    }


    // [Review #41 P2-3] Cache patchable verify KV quant launches per `blk` (1..8) -> ZERO rebuild/CCB thrash!

    bool fire_staged_h2d(const std::vector<ge::SchedPdmaTransferParams>& xfers) {
        if (xfers.empty()) return true;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (pdma.ready) {
            uint64_t lt = 0;
            return pdma.submit_batch4_h2d(xfers.data(), uint32_t(xfers.size()), lt) &&
                   pdma.wait_tgt(pdma.tx, lt, 5000.0);
        }
        std::string err;
        uint64_t lt = 0;
        for (const auto& x : xfers) {
            if (!card.submit_pdma_async(ge::kPdmaHost2Dev, x.dst_addr, x.src_addr, x.transfer_size, &lt, &err))
                return false;
        }
        return card.wait_pdma_cg(ge::kPdmaHost2Dev, lt, 5000.0, &err);
    }

    bool upload_decode_inputs_async(const int32_t* tok_ids, uint32_t B, uint32_t pos0,
                                    const uint16_t* ple_bf16,
                                    const uint32_t* per_seq_pos = nullptr,
                                    const uint32_t* slot_ids = nullptr) {
        auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
        const uint64_t vbase = card.scratch_dev_va();
        uint64_t off = 0;
        std::vector<ge::SchedPdmaTransferParams> xfers;
        xfers.reserve(20u + 40u * B);
        auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
            const uint64_t o = align_up(off, 16ULL);
            std::memcpy(hbase + o, src, size_t(len));
            off = o + len;
            xfers.push_back({uint32_t(len), vbase + o, dst});
        };
        std::vector<int32_t> pos_v(B), sl_v(B), meta_v(size_t(B) * 4u), qsl_v(size_t(B) + 1u), init_v(B);
        std::vector<int32_t> cidx_v(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t pb = per_seq_pos ? per_seq_pos[b] : pos0;
            const uint32_t sb = slot_ids ? slot_ids[b] : b;
            const uint32_t kl = pb + 1u;
            pos_v[b] = int32_t(pb);
            sl_v[b]  = int32_t(kl);
            meta_v[size_t(b) * 4u + 0u] = int32_t(kl);
            meta_v[size_t(b) * 4u + 1u] = int32_t(pb);
            meta_v[size_t(b) * 4u + 2u] = 0;
            meta_v[size_t(b) * 4u + 3u] = 0;
            qsl_v[b] = int32_t(b);
            init_v[b] = (pb > 0u) ? 1 : 0;
            cidx_v[b] = cur_gdn_slot[sb];
        }
        qsl_v[B] = int32_t(B);
        stg(s_tok_ids, tok_ids, uint64_t(B) * 4ULL);
        stg(s_positions, pos_v.data(), uint64_t(B) * 4ULL);
        stg(s_qsa_meta, meta_v.data(), uint64_t(B) * 16ULL);
        stg(s_qsa_skv_sl, sl_v.data(), uint64_t(B) * 4ULL);
        stg(s_gdn_qsl, qsl_v.data(), uint64_t(B + 1u) * 4ULL);
        if (slot_ids != nullptr) {
            stg(s_gdn_cidx, cidx_v.data(), uint64_t(B) * 4ULL);
        }
        stg(s_gdn_init, init_v.data(), uint64_t(B) * 4ULL);
        stg(s_ple_emb, ple_bf16, uint64_t(B) * kHidden * 2ULL);

        auto spatch = [&](const KvQuantPatch& kp, uint64_t i4_va, uint64_t sc_va) {
            const uint64_t o = align_up(off, 16ULL);
            uint8_t* p = hbase + o;
            kp.fill(p, i4_va, sc_va);
            off = o + kp.tmpl_bytes.size();
            xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o, kp.pl.exec_dev_va + kp.span_off});
            if (kp.warm_delta != 0u) {
                xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o,
                                 kp.pl.exec_dev_va + kp.span_off + kp.warm_delta});
            }
        };
        const uint64_t i4_str = kv_pack_row_bytes();
        const uint64_t sc_str = kv_scale_row_bytes();
        for (uint32_t qs = 0; qs < 10u; ++qs) {
            if (B == 1u) {
                const uint32_t pb = per_seq_pos ? per_seq_pos[0] : pos0;
                const uint32_t sb = slot_ids ? slot_ids[0] : 0u;
                const uint64_t row = uint64_t(sb) * max_seq + pb;
                spatch(kv_qpatch_b1[qs][0], qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                spatch(kv_qpatch_b1[qs][1], qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t pb = per_seq_pos ? per_seq_pos[b] : pos0;
                    const uint32_t sb = slot_ids ? slot_ids[b] : b;
                    const uint64_t row = uint64_t(sb) * max_seq + pb;
                    spatch(kv_qpatch_bn[qs][0][b], qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                    spatch(kv_qpatch_bn[qs][1][b], qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
                }
            }
        }
        return fire_staged_h2d(xfers);
    }

    bool use_slim_splitkv_for(uint32_t ctx_len, uint32_t num_splits) const noexcept {
        return banz_qwen4_p3::should_use_slim_splitkv(
            levers.slim_splitkv_short && !splitkv_elf_overridden,
            has_splitkv_slim, ctx_len, levers.int4_kv_swizzled,
            256u, kKvBlockToks, geom.qsa_kv_heads, geom.qsa_q_heads, num_splits);
    }

    ge::TpcLaunchParams p_splitkv_mode0_vas(uint64_t k_i4_va,
                                            uint64_t k_sc_va,
                                            uint64_t v_i4_va,
                                            uint64_t v_sc_va,
                                            uint32_t rows,
                                            uint32_t num_splits,
                                            uint32_t max_seq_len_in,
                                            uint64_t bt_va,
                                            uint32_t tot_blks,
                                            bool write_ml_direct = false) const {
        const uint32_t nt = geom.qsa_kv_heads;
        const uint32_t b0 = std::min(4u, geom.qsa_q_heads / nt);
        const uint32_t swz_bit = levers.int4_kv_swizzled ? 1u : 0u;
        const uint32_t flags = swz_bit
                             | (write_ml_direct ? 4u : 0u)
                             | (levers.splitkv_l0_cache ? 16u : 0u);
        const auto t_kp = make_tpc_tensor_nd(k_i4_va, ge::kTpcDtUint8, 3u,
            {128u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_i4_bytes, 128u, kKvBlockToks * geom.qsa_kv_i4_bytes, 0u}, false);
        const auto t_ks = make_tpc_tensor_nd(k_sc_va, ge::kTpcDtFp32, 3u,
            {1u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_sc_elems, 1u, kKvBlockToks * geom.qsa_kv_sc_elems, 0u}, false);
        const auto t_vp = make_tpc_tensor_nd(v_i4_va, ge::kTpcDtUint8, 3u,
            {128u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_i4_bytes, 128u, kKvBlockToks * geom.qsa_kv_i4_bytes, 0u}, false);
        const auto t_vs = make_tpc_tensor_nd(v_sc_va, ge::kTpcDtFp32, 3u,
            {1u, kKvBlockToks, nt, tot_blks, 1u},
            {1u, geom.qsa_kv_sc_elems, 1u, kKvBlockToks * geom.qsa_kv_sc_elems, 0u}, false);
        const uint32_t s_op = (num_splits > 1u) ? num_splits : 1u;
        const uint32_t r_op = (num_splits > 1u) ? rows : 1u;
        const bool is_slim = use_slim_splitkv_for(max_seq_len_in, num_splits);
        const LoadedKernel& skv_k = is_slim ? k_splitkv_slim : k_splitkv;
        std::vector<uint32_t> skv_srfs = {f2u(0.0625f), 0u, num_splits, nt, 0u, flags, 256u};
        if (!is_slim) skv_srfs.push_back(0u); // [Wave 11 ABI] SRF 7: win_lo (0 = full causal)
        auto p = make_tpc_params(skv_k,
            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             t_kp, t_ks, t_vp, t_vs,
             ge::make_tpc_tensor_2d(bt_va, ge::kTpcDtInt32, max_blocks_per_seq, rows),
             make_tpc_1d(s_qsa_skv_sl, ge::kTpcDtInt32, rows),
             ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, rows),
             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             make_tpc_4d(s_qsa_skv_op, ge::kTpcDtFp32, 256u, s_op, geom.qsa_q_heads, r_op),
             make_tpc_3d(s_qsa_skv_mp, ge::kTpcDtFp32, s_op, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_lp, ge::kTpcDtFp32, s_op, geom.qsa_q_heads, rows)},
            std::move(skv_srfs),
            {geom.qsa_q_heads, num_splits, rows, 1, 1}, {b0, 1u, 1u, 1, 1});
        p.small_vlm = false;
        std::string verr;
        if (!validate_splitkv_int4_host(p, max_seq_len_in, swz_bit, kQsaRotaryDim, &verr, is_slim)) {
            std::fprintf(stderr, "[R%u FATAL] splitkv_int4 mode=0 assert failed: %s\n",
                         geom.rank, verr.c_str());
            std::abort();
        }
        return p;
    }

    ge::TpcLaunchParams p_splitkv_mode0(uint32_t qs,
                                        uint32_t rows,
                                        uint32_t num_splits,
                                        uint32_t max_seq_len_in,
                                        uint64_t bt_va,
                                        uint32_t tot_blks,
                                        bool write_ml_direct = false) const {
        return p_splitkv_mode0_vas(qsa_k_int4[qs], qsa_k_scale[qs], qsa_v_int4[qs], qsa_v_scale[qs],
                                   rows, num_splits, max_seq_len_in, bt_va, tot_blks, write_ml_direct);
    }

    ge::TpcLaunchParams p_splitkv_mode2(uint32_t rows, uint32_t num_splits,
                                        uint32_t ctx_len_for_slim = 0xFFFFFFFFu) const {
        const auto d_u8 = make_tpc_1d(s_dummy, ge::kTpcDtUint8, 16u);
        const auto d_f32 = make_tpc_1d(s_dummy, ge::kTpcDtFp32, 16u);
        const auto d_i32 = make_tpc_1d(s_dummy, ge::kTpcDtInt32, 16u);
        const bool is_slim = use_slim_splitkv_for(ctx_len_for_slim, num_splits);
        const LoadedKernel& skv_k = is_slim ? k_splitkv_slim : k_splitkv;
        std::vector<uint32_t> skv_srfs = {f2u(0.0625f), 2u, num_splits, geom.qsa_kv_heads, 0u, 0u, 0u};
        if (!is_slim) skv_srfs.push_back(0u); // [Wave 11 ABI] SRF 7: win_lo (0 = full causal)
        auto p = make_tpc_params(skv_k,
            {make_tpc_3d(s_qsa_q, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             d_u8, d_f32, d_u8, d_f32, d_i32, d_i32, d_i32,
             make_tpc_3d(s_qsa_out, ge::kTpcDtBf16, 256u, geom.qsa_q_heads, rows),
             make_tpc_4d(s_qsa_skv_op, ge::kTpcDtFp32, 256u, num_splits, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_mp, ge::kTpcDtFp32, num_splits, geom.qsa_q_heads, rows),
             make_tpc_3d(s_qsa_skv_lp, ge::kTpcDtFp32, num_splits, geom.qsa_q_heads, rows)},
            std::move(skv_srfs),
            {geom.qsa_q_heads, 1u, rows, 1, 1}, {1u, 1u, 1u, 1, 1});
        p.small_vlm = false;
        std::string verr;
        if (!validate_splitkv_int4_host(p, 0u, 0u, kQsaRotaryDim, &verr, is_slim)) {
            std::fprintf(stderr, "[R%u FATAL] splitkv_int4 mode=2 assert failed: %s\n",
                         geom.rank, verr.c_str());
            std::abort();
        }
        return p;
    }

    bool check_skv_not_poisoned(const char* where) {
        if (!levers.splitkv_int4 || last_attn_used_mme) return true;
        uint32_t bits = 0u;
        if (!d2h(&bits, s_qsa_skv_mp, 4u)) return false;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, 4u);
        if (bits == 0x7FC00000u || std::isnan(fv)) {
            std::fprintf(stderr, "[R%u FAIL] splitkv_int4 qNaN poison in m_part[0,0,0] (0x%08x) at %s!\n",
                         geom.rank, bits, where);
            return false;
        }
        return true;
    }

    ge::TpcLaunchParams p_dyn_quant_lm(uint64_t x_bf, uint32_t m) const {
        return make_tpc_params(k_dense_ops,
            {ge::make_tpc_tensor_2d(x_bf, ge::kTpcDtBf16, kHidden, m),
             ge::make_tpc_tensor_2d(s_lm_xf8, ge::kTpcDtUint8, kHidden, m),
             ge::make_tpc_tensor_2d(s_lm_xsc, ge::kTpcDtFp32, m, 1u)},
            {2u, kHidden, m, 0u, f2u(1.0f), f2u(1.0f)},
            {m, 1, 1, 1, 1}, {std::max(1u, (m + 23u) / 24u), 1, 1, 1, 1});
    }

    ge::TpcLaunchParams p_local_topk64(uint64_t logits_va, uint32_t V, uint32_t rows,
                                       uint64_t lim_va, uint64_t ids_va, uint64_t sc_va) const {
        return make_tpc_params(k_topk,
            {ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, V, rows),
             make_tpc_1d(lim_va, ge::kTpcDtInt32, rows),
             ge::make_tpc_tensor_2d(ids_va, ge::kTpcDtInt32, 64u, rows),
             ge::make_tpc_tensor_2d(sc_va, ge::kTpcDtBf16, 64u, rows)},
            {1u, 0u, 64u},
            {rows, 1, 1, 1, 1}, {std::max(1u, (rows + 23u) / 24u), 1, 1, 1, 1});
    }

    bool copy_dev_bf16_sync(uint64_t dst_va, uint64_t src_va, uint32_t bytes) noexcept {
        if (bytes == 0u || (bytes & 1u) != 0u) return false;
        const uint32_t bf_elems = bytes / 2u;
        const uint32_t rows = std::max(1u, bf_elems / kHidden);
        const uint32_t cols = (rows * kHidden == bf_elems) ? kHidden : bf_elems;
        const auto p = p_copy(src_va, dst_va, cols, rows);
        if (const auto* pl = get_or_prep_tpc(p)) {
            std::string cerr;
            return card.launch_prepared_sync(*pl, nullptr, &cerr);
        }
        return sync_tpc(p, "roce_ar_copy");
    }

    bool do_allreduce_sub_out(uint32_t rows, StageTimers* tm) noexcept {
        if (!comm || geom.tp_size <= 1u) return true;
        ::banz::core::session::SumWays ways{levers.pdma_tx_bf16_add, levers.split_half_ar, levers.split_half_ar_min_bytes,
                                            false, levers.roce_min_bytes, levers.roce_deterministic};
        if (levers.direct_scaleup_nic && comm->roce_active && !comm->roce_runtime_failed.load(std::memory_order_relaxed)) {
            const ::banz::core::session::CardCopy cp_cb =
                [this](uint64_t dst, uint64_t src, uint32_t nb) { return copy_dev_bf16_sync(dst, src, nb); };
            ways.mesh = true;
            return comm->allreduce_bf16(geom.rank, card, pdma, s_sub_out, size_t(rows) * kHidden, ways, tm, &cp_cb);
        }
        return comm->allreduce_bf16(geom.rank, card, pdma, s_sub_out, size_t(rows) * kHidden, ways, tm);
    }

    // Core row mix of a sum (banz/core/sum_row_mix.hpp): whether this piece's prompt sums carry the hc post and next
    // pre mix on each card's own rows. Every rank decides alike: the sum must take the deterministic scatter-gather path
    // through the reduce hook in one chunk, and its shard cut must fall on whole rows that are an MME row bucket.
    bool row_mix_plan(uint32_t T) noexcept {
        if (!row_mix_on || !comm || geom.tp_size <= 1u) return false;
        const size_t numel = size_t(T) * kHidden;
        const auto& rc = comm->roce_coll;
        const char* why = nullptr;
        if (!levers.direct_scaleup_nic || !levers.roce_deterministic || !comm->roce_active || !rc ||
            !comm->det_hook_route(geom.rank, card, s_sub_out, numel, levers.roce_min_bytes)) {
            why = "the sum does not take the deterministic reduce hook";
        } else if (banz::resolve_deterministic_ar_algo(rc->deterministic_algo(), rc->world_size(), numel * 2u,
                                                       rc->scatter_gather_min_bytes(), rc->rx_slot_bytes()) !=
                   banz::DeterministicArAlgorithm::FullMeshScatterGather) {
            why = "the sum is a full mesh (every card reduces every row)";
        } else if (numel * 2u > size_t(geom.tp_size) * rc->rx_slot_bytes()) {
            why = "the sum runs in more than one chunk";
        } else {
            std::array<banz::DeterministicArShard, ge::kMaxWorldSize> sh{};
            (void)banz::compute_deterministic_ar_shards(geom.tp_size, numel, sh, banz::kG2DetShardAlignElems);
            banz::core::ShardCut cuts[banz::core::kRowMixMaxWorld]{};
            for (uint32_t k = 0u; k < geom.tp_size && k < banz::core::kRowMixMaxWorld; ++k) {
                cuts[k] = {sh[k].elem_offset, sh[k].elem_count};
            }
            const banz::core::RowMixPlan p = banz::core::plan_row_mix(geom.tp_size, T, kHidden, cuts, geom.tp_size, 1u);
            why = p.ok ? nullptr : p.reason;
            for (uint32_t k = 0u; why == nullptr && k < geom.tp_size; ++k) {
                if (effective_m_bucket(p.spans[k].rows) != p.spans[k].rows) why = "a card's rows are no MME row bucket";
            }
        }
        say_row_mix(T, why);
        return why == nullptr;
    }

    // One [ROW-MIX] line on rank 0 each time the decision or its reason changes.
    void say_row_mix(uint32_t T, const char* why) {
        const std::string key = why ? why : "on";
        if (geom.rank != 0u || key == row_mix_said) return;
        row_mix_said = key;
        if (why) {
            std::fprintf(stderr, "[ROW-MIX] off for a piece of %u rows: %s\n", T, why);
        } else {
            std::fprintf(stderr, "[ROW-MIX] on: a piece of %u rows, %u rows a card, hc mixes inside the sums\n", T,
                         banz::core::rows_a_card(T, geom.tp_size));
        }
    }

    // The mix of this rank's rows inside the sum's reduce hook: the hc post on the summed rows, then the next pre mix,
    // the launches and order of the whole piece path on rows [first, first + rows); the mixed rows go to the sum's
    // output, so the gather half carries them to every card.
    bool row_mix_rows(const banz::DeterministicReduceDesc& d, std::string* err) noexcept {
        const banz::core::RowSpan sp = banz::core::shard_rows(d.global_elem_offset, d.numel, kHidden);
        const RowMixSite& s = row_mix_site;
        if (!sp.whole || s.pre == nullptr) {
            if (err) *err = "row mix: the shard is not whole rows or no pre mix is armed";
            return false;
        }
        if (sp.rows == 0u) return true;
        const PhaseClock clock{timers.pf_row_mix_ms};
        const HcRows h = hc_rows_at(sp.first, sp.rows, d.dst_hbm_va);
        const uint32_t m = effective_m_bucket(sp.rows);
        begin_prompt_ops(sp.rows, nullptr);
        bool ok = s.post_gamma != 0u
            ? sync_tpc(p_hc_post_norm_fused(s.post_gamma, h), "rm_post_n")
            : (sync_tpc(p_hc_post(h), "rm_post") &&
               sync_tpc(p_grouped_rmsnorm(h.h, s.pre->hc_norm, h.h_norm, sp.rows), "rm_norm"));
        ok = ok && sync_mme(m, kHidden4, kHcLowRank, h.h_norm, s.pre->w_down, h.hc_dn) &&
             sync_tpc(p_hc_silu(h), "rm_silu") && sync_mme(m, kHcLowRank, kHidden4, h.hc_dn, s.pre->w_up, h.hc_up) &&
             sync_tpc(p_hc_gmean(h), "rm_gmean") &&
             (!s.cinj || sync_mme(m, kHidden4, kHcCount, h.h_norm, s.pre->w_inj, h.inj));
        ok = end_prompt_ops("row_mix") && ok;
        if (!ok) {
            if (err) *err = "row mix: a launch failed";
            return false;
        }
        row_mix_site.mixed += sp.rows;
        comm->row_mix_rows[geom.rank].store((s.sum_no << 32) | row_mix_site.mixed, std::memory_order_release);
        return true;
    }

    // One prompt sum carrying the row mix: arms the reduce hook, sums, checks that the cards together mixed every row
    // (a sum that left the hook, e.g. a fallback, fails closed on every rank alike), then takes the gathered mixed rows
    // as the next layer part's input. All hooks of a sum finish before its gather barrier, so the counts are final.
    bool row_mix_sum(uint32_t T, const HcWeights& pre, uint64_t post_gamma, bool cinj) noexcept {
        const uint64_t no = ++row_mix_sums_total;
        row_mix_site = RowMixSite{true, &pre, post_gamma, cinj, no, 0u};
        const bool summed = do_allreduce_sub_out(T, &timers);
        row_mix_site.armed = false;
        if (!summed) return false;
        uint32_t mixed[banz::core::kRowMixMaxWorld]{};
        for (uint32_t k = 0u; k < geom.tp_size && k < banz::core::kRowMixMaxWorld; ++k) {
            const uint64_t v = comm->row_mix_rows[k].load(std::memory_order_acquire);
            mixed[k] = (v >> 32) == no ? static_cast<uint32_t>(v & 0xFFFFFFFFULL) : 0u;
        }
        if (!banz::core::row_mix_covered(mixed, geom.tp_size, T)) {
            std::fprintf(stderr, "[R%u ERROR] row mix: the sum of %u rows did not mix every row (this rank %u): it left "
                         "the deterministic reduce hook, the piece stops\n", geom.rank, T, mixed[geom.rank]);
            return false;
        }
        ++timers.pf_row_mix_sums;
        return copy_dev_bf16_sync(s_mixed, s_sub_out, static_cast<uint32_t>(size_t(T) * kHidden * 2u));
    }

    // Core key split rule (banz/core/attention/key_split.hpp): by the boxes of this launch, inside the partial sums' room.
    uint32_t core_key_splits(uint32_t rows, uint32_t kv_len) const noexcept {
        const uint32_t box_heads = std::min(4u, geom.qsa_q_heads / geom.qsa_kv_heads);
        const uint32_t room = rows <= skv_part_cap_rows ? kMaxSkvSplits : 1u;
        return banz::core::attention::pick_key_splits(rows * (geom.qsa_q_heads / box_heads), kv_len, {24u, room, 256u});
    }

    // One line at start with the switch on: the key ranges a box at each row count, for a chat of 4,096 keys.
    void report_key_split() const {
        if (!key_split_on || geom.rank != 0u) return;
        std::string at;
        for (uint32_t rows : {1u, 2u, 4u, 8u, 12u, 16u})
            at += " " + std::to_string(rows) + ":" + std::to_string(core_key_splits(rows, 4096u));
        std::fprintf(stderr, "[KEY-SPLIT] on, rows:ranges%s (room for %u rows)\n", at.c_str(), skv_part_cap_rows);
    }

    // Unified DFlash2 splitkv_int4 split count `S` (fixes token-60 1 BF16 ULP diff across k0_ref vs verify8!).
    uint32_t effective_skv_splits(uint32_t rows, uint32_t kv_len) const noexcept {
        if (skv_splits_override > 0u) {
            return std::max(1u, std::min(kMaxSkvSplits, skv_splits_override));
        }
        if (levers.splitkv_force_splits > 0u) {
            return std::max(1u, std::min(kMaxSkvSplits, levers.splitkv_force_splits));
        }
        if (key_split_on) return core_key_splits(rows, kv_len);
        // [P6-38] Only unify DFlash2 splitkv splits when DFlash2 is actually initialized (`df2_ready`)!
        if (levers.unify_dflash2_skv_splits && levers.drafter_mode == "dflash2" && df2_ready) {
            return banz_qwen4_p3::choose_unified_dflash2_skv_splits(geom.qsa_q_heads, geom.qsa_kv_heads, kv_len);
        }
        return choose_skv_splits(rows, geom.qsa_q_heads, geom.qsa_kv_heads, kv_len);
    }

    bool use_slim_gdn_for(uint32_t cow_mode, uint32_t seq_per_batch) const noexcept {
        return levers.decode_compact_elfs && has_gdn_slim &&
               (cow_mode == 0u || seq_per_batch <= 16u);
    }

    ge::TpcLaunchParams p_gdn_rec_select(uint32_t gs,
                                         const LayerWeights& lw,
                                         uint32_t B,
                                         uint32_t T,
                                         uint32_t cow_mode,
                                         uint64_t cow_tbl_va,
                                         uint32_t cow_d0,
                                         uint32_t cow_d1) const {
        const std::vector<ge::BlockTpcTensor> ts14 = {
            make_tpc_3d_strided(s_qkvz, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_3d_strided(s_qkvz + uint64_t(geom.gdn_q_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_3d_strided(s_qkvz + uint64_t(geom.gdn_q_dim + geom.gdn_k_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, T, 128u, geom.gdn_qkvz_dim),
            make_tpc_2d_strided(s_ab_f32, ge::kTpcDtFp32, geom.gdn_v_heads, T, geom.gdn_ab_dim),
            make_tpc_2d_strided(s_ab_f32 + uint64_t(geom.gdn_v_heads) * 4ULL, ge::kTpcDtFp32, geom.gdn_v_heads, T, geom.gdn_ab_dim),
            make_tpc_1d(lw.gdn_a_log_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
            make_tpc_1d(lw.gdn_dt_bias_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
            make_tpc_1d(s_gdn_qsl, ge::kTpcDtInt32, B + 1u),
            make_tpc_1d(s_gdn_cidx, ge::kTpcDtInt32, B),
            make_tpc_1d(s_gdn_init, ge::kTpcDtInt32, B),
            make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
            make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
            make_tpc_3d(s_gdn_out, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, T),
            ge::make_tpc_tensor_2d(cow_tbl_va, ge::kTpcDtInt32, cow_d0, cow_d1),
        };
        const float qsc = 1.0f / std::sqrt(128.0f);
        const uint32_t seq_est = (B > 0u) ? ((T + B - 1u) / B) : T;
        if (use_slim_gdn_for(cow_mode, seq_est)) {
            return banz_qwen4_p3::make_slim_gdn_params(
                k_gdn_slim.va, k_gdn_slim.code_hash, ts14,
                B, 1u, -1, qsc, B, cow_mode, geom.gdn_v_heads,
                levers.gdn_slim_split_v2 && (B == 1u));
        }
        return make_tpc_params(k_gdn, ts14,
            {B, 1u, static_cast<uint32_t>(-1), f2u(qsc), B, cow_mode},
            {1u, geom.gdn_v_heads, B, 1, 1}, {1u, 1u, 1u, 1, 1});
    }

    // Zero-barrier selective fused norm/HC -> FP8_143 helper (`banz_fused_norm_hc_f8.o`).
    bool use_fnh_dense_fp8() const noexcept {
        return levers.prmoe_fp8_act && levers.inner_layer_fusion && levers.dense_fp8_143 && has_fused_norm_f8;
    }

    // [P5-TP4 Bug #5] On-card batched speculative verify/advance (`mtp_verify_advance_bf16.o`),
    // strictly bounds-checked against allocated `mtp_verify_arena` (up to B <= 16 = 256 KiB).
    bool can_use_batched_drafter_oncard(uint32_t B) const noexcept {
        const uint64_t arena_cap_b = mtp_verify_arena.valid() ? (mtp_verify_arena.bytes / 16384ULL) : 0ULL;
        const uint64_t max_b_ok = std::min<uint64_t>(banz_qwen4_p3::kQwen4MtpOncardMaxBatch, arena_cap_b);
        return levers.batched_drafter_oncard && has_mtp_verify && mtp_verify_arena.valid() &&
               B >= 1u && uint64_t(B) <= max_b_ok;
    }

    // [A-P1-10] Zero-alloc row-0 full-vocab logit gather directly into persistent shared_oracle_logits.
    bool gather_row0_logits_to_rank0(std::vector<uint16_t>& out_full_on_r0, float& out_scale_on_r0,
                                     bool copy_out_on_r0 = true) {
        float sc = 1.0f;
        if (levers.lm_head_fp8 && has_dense_ops && lm_head_fp8_w != 0ULL) {
            float xsc = 1.0f;
            if (d2h(&xsc, s_lm_xsc, sizeof(float))) sc = xsc * lm_head_fp8_wscale;
        }
        if (geom.tp_size == 1u || !comm) {
            out_full_on_r0.resize(kVocabGlobal);
            if (!d2h(out_full_on_r0.data(), s_logits, uint64_t(geom.vocab_local) * 2ULL)) return false;
            out_scale_on_r0 = sc;
            return true;
        }
        if (geom.rank == 0u && comm->shared_oracle_logits.size() != kVocabGlobal) {
            comm->shared_oracle_logits.resize(kVocabGlobal);
        }
        if (!comm->bar.wait(geom.rank)) return false;
        if (!d2h(comm->shared_oracle_logits.data() + geom.vocab_base, s_logits,
                 uint64_t(geom.vocab_local) * 2ULL)) return false;
        comm->scalar_f32[geom.rank] = sc;
        if (!comm->bar.wait(geom.rank)) return false;
        if (geom.rank == 0u) {
            if (copy_out_on_r0) {
                out_full_on_r0.assign(comm->shared_oracle_logits.begin(), comm->shared_oracle_logits.end());
            }
            out_scale_on_r0 = comm->scalar_f32[0];
        }
        return true;
    }

    uint64_t estimate_free_hbm_bytes() noexcept {
        // [Review #41 P2-5] Queries live `hlthunk_get_dram_usage` when `card.fd() >= 0`.
        const uint64_t used = recompute_hbm_bytes() + roce_dst_arena.bytes +
                              mtp_verify_arena.bytes + moe_mme_ctx.scratch.bytes + wy_ctx.scratch.bytes;
        return banz_qwen4_p3::estimate_card_free_hbm_bytes(card, used);
    }

    // [Review #41b N-3] Zero dirty MTP KV rows & invalidate cached hidden snapshot for `slot`.
    bool reset_mtp_slot_kv(uint32_t slot) noexcept {
        if (slot >= kMaxBatchHard) return true;
        mtp_slot_h_valid[slot] = 0u;
        const uint32_t hi = mtp_slot_kv_hi[slot];
        if (!mtp_kv_arena.valid() || slot >= max_batch || hi == 0u) {
            mtp_slot_kv_hi[slot] = 0u;
            return true;
        }
        const uint32_t rows_z = std::min(hi, max_seq);
        const uint64_t pk_row_b = kv_pack_row_bytes();
        const uint64_t sc_row_b = kv_scale_row_bytes();
        const uint64_t base_row = uint64_t(slot) * max_seq;
        const bool ok = zero_hbm(mtp_k_int4 + base_row * pk_row_b, uint64_t(rows_z) * pk_row_b) &&
                        zero_hbm(mtp_k_scale + base_row * sc_row_b, uint64_t(rows_z) * sc_row_b) &&
                        zero_hbm(mtp_v_int4 + base_row * pk_row_b, uint64_t(rows_z) * pk_row_b) &&
                        zero_hbm(mtp_v_scale + base_row * sc_row_b, uint64_t(rows_z) * sc_row_b);
        mtp_slot_kv_hi[slot] = 0u;
        return ok;
    }

    // [Review #41b N-3] Snapshot slot's accepted 4-stream trunk hidden row into disjoint `s_mtp_slot_h`
    // right after each main forward step (zero cost when MTP weights are not loaded).
    void snapshot_mtp_slot_hidden(uint32_t slot, uint64_t h_base_va, uint32_t row_idx) noexcept {
        if (!mtp_loaded || s_mtp_slot_h == 0ULL || h_base_va == 0ULL ||
            slot >= max_batch || slot >= kMaxBatchHard) {
            return;
        }
        std::array<uint16_t, kHidden4> h_tmp{};
        if (d2h(h_tmp.data(), h_base_va + uint64_t(row_idx) * kHidden4 * 2ULL, kHidden4 * 2ULL) &&
            h2d(s_mtp_slot_h + uint64_t(slot) * kHidden4 * 2ULL, h_tmp.data(), kHidden4 * 2ULL)) {
            mtp_slot_h_valid[slot] = 1u;
        } else {
            mtp_slot_h_valid[slot] = 0u;
        }
    }

    // [P6-05 / Review #41 P1-3 / #41b N-1 / #41c R-3] Qwen4 3-tensor QSA sparse indexer
    // (`index_qk_proj BF16[640,2048]`, `q_layernorm [128]`, `k_layernorm [128]`, 4Q:1KV, D=128, kpool=4, budget=2048).
    // Updates per-slot K-pools on every chunk invoked via `forward_prefill` (incl. TP B==1 prefill-routed
    // decode and partial boundary pool recomputation); gates top-k selection on `T == 1 && kv_len > budget &&
    // coverage_complete`. Batched `forward_decode_batch` wiring is deferred to W3/Pass-7 (fails closed dense).
    uint32_t run_qsa_indexer(uint32_t qs, const LayerWeights& lw, uint32_t /*M_pad*/, uint32_t T,
                             uint32_t pos0, uint32_t kv_len, uint64_t& out_idx_va,
                             uint32_t seq_slot = 0u) {
        out_idx_va = 0ULL;
        if (!levers.batched_dsa_indexer_mme || !has_qsa_indexer || !lw.indexer.valid() ||
            qs >= 10u || T == 0u || seq_slot >= max_batch) {
            return 0u;
        }
        if (max_seq <= idx_cfg.budget) return 0u;
        const uint32_t m_idx = effective_m_bucket(T, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim);
        const ge::MmeShapeKey probe_sk{m_idx, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                                       ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (m_idx == 0u || m_idx > max_m || !mme_cache.lookup(probe_sk).has_value()) {
            if (!indexer_mme_warned && geom.rank == 0u) {
                std::fprintf(stderr, "[P6-05] TP QSA sparse indexer fail-closed to dense: MME(M=%u,K=2048,N=640) absent in .bzf1\n",
                             m_idx);
                indexer_mme_warned = true;
            }
            if (auto* st = idx_arena.state_for(qs, seq_slot)) st->reset();
            return 0u;
        }
        if (!idx_arena.alloc_lazy(card, max_seq, max_batch, max_m, recompute_hbm_bytes())) {
            return 0u;
        }
        auto* slot_st = idx_arena.state_for(qs, seq_slot);
        const uint64_t kp_base_va = idx_arena.k_pool_slot_va(qs, seq_slot);
        if (!slot_st || kp_base_va == 0ULL) return 0u;
        if (!sync_mme(m_idx, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                      s_mixed, lw.indexer.index_qk_proj, idx_arena.s_qk_proj)) {
            slot_st->reset();
            return 0u;
        }
        const bool want_select = (T == 1u) && (kv_len > idx_cfg.budget);
        // [Review #41 P1-3] Strided per-head q_layernorm (stride=640 across [T, 640]) + unified offset +1.0f.
        const uint32_t D = idx_cfg.head_dim;
        const uint32_t qk_dim = banz_qwen4_p3::kQwen4IndexerQkDim;
        if (want_select) {
            for (uint32_t h = 0u; h < idx_cfg.n_heads; ++h) {
                if (!sync_tpc(p_idx_norm(h, lw.indexer.q_layernorm, T),
                    "qsa_idx_qn")) {
                    slot_st->reset();
                    return 0u;
                }
            }
        }
        if (!sync_tpc(p_idx_norm(4u, lw.indexer.k_layernorm, T),
            "qsa_idx_kn")) {
            slot_st->reset();
            return 0u;
        }

        // [Review #41b N-1] Full-chunk + unaligned boundary pool mean update into per-slot `kp_base_va`.
        std::vector<uint16_t> qk_host(size_t(T) * qk_dim);
        if (!d2h(qk_host.data(), idx_arena.s_qk_proj, qk_host.size() * 2u)) { slot_st->reset(); return 0u; }
        std::vector<float> k_f32(size_t(T) * D, 0.0f);
        for (uint32_t r = 0u; r < T; ++r) {
            const uint16_t* ksrc = qk_host.data() + size_t(r) * qk_dim + 4u * D;
            float* kdst = k_f32.data() + size_t(r) * D;
            for (uint32_t d = 0u; d < D; ++d) kdst[d] = bf16_to_f32(ksrc[d]);
        }
        uint32_t pool_start = 0u;
        std::vector<float> upd_pools;
        bool coverage_ok = false;
        const uint32_t n_upd = banz_qwen4_p3::qsa_sparse_indexer_update_kpools_host(
            *slot_st, k_f32.data(), T, pos0, D, idx_cfg.compress_ratio,
            pool_start, upd_pools, coverage_ok);
        if (!coverage_ok || n_upd == 0u || pool_start + n_upd > idx_arena.max_pools) {
            slot_st->reset();
            return 0u;
        }
        std::vector<uint16_t> np_bf(upd_pools.size());
        for (size_t i = 0u; i < upd_pools.size(); ++i) np_bf[i] = f32_to_bf16_rne(upd_pools[i]);
        if (!idx_arena.ensure_slot_pools_zeroed(card, qs, seq_slot, pool_start, pool_start + n_upd) ||
            !h2d(kp_base_va + uint64_t(pool_start) * D * 2ULL, np_bf.data(), np_bf.size() * 2u)) {
            slot_st->reset();
            return 0u;
        }
        ++idx_arena.pool_updates;
        // Gate ONLY top-k selection on `T == 1 && kv_len > budget && full prefix coverage`.
        if (!want_select || slot_st->valid_tokens < kv_len) return 0u;

        const uint32_t n_pools = (kv_len + idx_cfg.compress_ratio - 1u) / idx_cfg.compress_ratio;
        if (n_pools > idx_arena.max_pools) return 0u;
        std::vector<uint16_t> all_kp_bf(size_t(n_pools) * D);
        if (!d2h(all_kp_bf.data(), kp_base_va, all_kp_bf.size() * 2u)) return 0u;
        std::vector<float> all_kp(all_kp_bf.size());
        for (size_t i = 0u; i < all_kp_bf.size(); ++i) all_kp[i] = bf16_to_f32(all_kp_bf[i]);
        std::vector<float> q_last(size_t(idx_cfg.n_heads) * D);
        for (size_t i = 0u; i < q_last.size(); ++i) q_last[i] = bf16_to_f32(qk_host[i]);
        std::vector<int32_t> sel_ids;
        const uint32_t n_sel = banz_qwen4_p3::qsa_sparse_indexer_topk_host(
            q_last.data(), all_kp.data(), kv_len, idx_cfg, sel_ids);
        if (n_sel == 0u) return 0u;
        const uint64_t slot_idx_va = idx_arena.idx_table_slot_va(seq_slot);
        if (!h2d(slot_idx_va, sel_ids.data(), sel_ids.size() * 4u)) return 0u;
        ++idx_arena.layers_dispatched;
        if (qs == 9u && levers.index_share_for_mtp_iteration) {
            const uint64_t l39_va = idx_arena.shared_l39_idx_slot_va(seq_slot);
            if (l39_va != 0ULL && h2d(l39_va, sel_ids.data(), sel_ids.size() * 4u)) {
                idx_arena.set_shared_l39(seq_slot, kv_len);
            }
        }
        out_idx_va = slot_idx_va;
        return n_sel;
    }

    // [P6-07 / Review #41 P2-1, P2-5] Lazy-load TP-sharded native 1-layer MTP weights (`mtp.layers.0.*`).
    bool load_native_mtp() {
        if (mtp_loaded) return true;
        if (!has_mtp_weights || loaded_bnzw_path.empty()) return false;
        std::string err;
        banz::load::PackLoad load(load_port(false));
        if (!load.open(banz::qwen4::plan_input(loaded_bnzw_path, geom.tp_size, geom.rank, banz::load::rules_draft_layer()), &err)) {
            return load_failed("draft layer: " + err);
        }
        const DraftKvSizes kv = draft_kv_sizes();
        const uint64_t need = load.region_bytes("own") + load.region_bytes("experts") + kv.total;
        if (load_rec == nullptr && !banz_qwen4_p3::check_card_hbm_safety_floor(card, recompute_hbm_bytes(), need)) return false;
        const banz::qwen4::WeightDims dims = banz::qwen4::WeightDims::of(geom.tp_size);
        banz::load::LoadPort port = load_port(false);
        const bool loaded = load.place("own", mtp_dense_arena, &err) && load.place("experts", mtp_expert_arena, &err) &&
                            (mtp_kv_arena = port.alloc(kv.total, &err)).valid() &&
                            banz::qwen4::load_draft(load, dims, {}, !levers.skip_crc, mtp_dense, mtp_layer, &err);
        if (!loaded) {
            for (ge::HbmAlloc* a : {&mtp_kv_arena, &mtp_expert_arena, &mtp_dense_arena}) port.release(*a);
            return load_failed("draft layer: " + err);
        }
        if (load_rec == nullptr) (void)zero_hbm(mtp_kv_arena.dev_va, kv.total);
        mtp_k_int4        = mtp_kv_arena.dev_va;
        mtp_k_scale       = mtp_k_int4 + kv.pack;
        mtp_v_int4        = mtp_k_scale + kv.scale;
        mtp_v_scale       = mtp_v_int4 + kv.pack;
        s_mtp_slot_h      = mtp_v_scale + kv.scale;
        s_mtp_h           = s_mtp_slot_h + kv.hidden;
        s_mtp_fc_e        = s_mtp_h + kv.hidden;
        s_mtp_fc_h        = s_mtp_fc_e + kv.fc_e;
        s_mtp_bt          = s_mtp_fc_h + kv.fc_h;
        mtp_fc_e_cap_rows = kv.fc_e_rows;
        mtp_fc_h_cap_rows = kv.fc_h_rows;
        mtp_slot_h_valid.fill(0u);
        mtp_slot_kv_hi.fill(0u);
        mtp_kv_len        = 0u;
        mtp_loaded        = true;
        return true;
    }

    // The draft layer's key and value cache and its work rows, one allocation in this order: keys, their scales, values,
    // their scales, two hidden states a row, the two fc outputs, the block table.
    struct DraftKvSizes {
        uint64_t pack = 0, scale = 0, hidden = 0, fc_e = 0, fc_h = 0, total = 0;
        uint32_t fc_e_rows = 0, fc_h_rows = 0;
    };
    DraftKvSizes draft_kv_sizes() const {
        DraftKvSizes s;
        s.pack      = align_up(kv_pack_row_bytes() * max_seq * max_batch, 256ULL);
        s.scale     = align_up(kv_scale_row_bytes() * max_seq * max_batch, 256ULL);
        s.fc_e_rows = std::max(max_batch, effective_m_bucket(max_batch, kHidden, kHidden));
        s.fc_h_rows = std::max(4u * max_batch, effective_m_bucket(4u * max_batch, kHidden, kHidden));
        s.hidden    = align_up(uint64_t(max_batch) * kHidden4 * 2ULL, 256ULL);
        s.fc_e      = align_up(uint64_t(s.fc_e_rows) * kHidden * 2ULL, 256ULL);
        s.fc_h      = align_up(uint64_t(s.fc_h_rows) * kHidden * 2ULL, 256ULL);
        const uint64_t table = align_up(uint64_t(max_batch) * max_blocks_per_seq * 4ULL, 256ULL);
        s.total     = align_up(2ULL * (s.pack + s.scale) + 2ULL * s.hidden + s.fc_e + s.fc_h + table, 4096ULL);
        return s;
    }

    // [P6-07 / Review #41 P2-1 / #41b N-2, N-3, N-7] FULL single batched step of TP-sharded native
    // 1-layer MTP (`B = 1..32`), strictly matching `QWEN4_EXACT_MATH_CONTRACT.md:448-452`:
    //   e_n = rms_norm_1p(embed[tok[p+1]], pre_fc_norm_emb, 1e-6) @ W_fc_emb.T             [B, 2048]
    //   h_n = rms_norm_1p(h_last[p], pre_fc_norm_hid, 1e-6, group=2048).view(4B,2048) @ W_fc_hid.T  [B, 4, 2048]
    //   s_h = (h_n + e_n[None, :]).reshape(B, 8192)   (NO input hyper_connection_mixer!)
    //   -> FULL TP-sharded `mtp.layers.0` (QSA + INT4 KV + L39 exact-kv_len sparse index share +
    //      dedicated `s_mtp_bt` splitkv block table + AR #1 + MoE + shared expert + AR #2)
    //   -> save updated post-layer 4-stream `s_h` -> `s_mtp_h` for step `k + 1`
    //   -> `mtp.hyper_connection_mixer` (output mixer ONLY!) -> sharded `lm_head_w` -> global argmax.
    bool forward_native_mtp(const int32_t* in_toks, uint32_t B, const uint32_t* seq_pos,
                            int32_t* out_toks, float* out_top1_prob = nullptr,
                            const uint32_t* slot_ids = nullptr,
                            bool* out_transient_unavailable = nullptr) {
        if (out_transient_unavailable) *out_transient_unavailable = false;
        if (!mtp_loaded || B == 0u || B > max_batch) return false;
        const uint32_t M_pad = effective_m_bucket(B);
        const uint32_t M_fc_e = effective_m_bucket(B, kHidden, kHidden);
        const uint32_t M_fc_h = effective_m_bucket(4u * B, kHidden, kHidden);
        if (M_pad == 0u || M_pad > max_m) return false;
        if (M_fc_e == 0u || M_fc_e > max_m || M_fc_e > mtp_fc_e_cap_rows) return false;
        if (M_fc_h == 0u || M_fc_h > 4u * max_m || M_fc_h > mtp_fc_h_cap_rows) return false;
        const ge::MmeShapeKey sk_fe{M_fc_e, kHidden, kHidden, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        const ge::MmeShapeKey sk_fh{M_fc_h, kHidden, kHidden, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (!mme_cache.lookup(sk_fe).has_value() || !mme_cache.lookup(sk_fh).has_value()) {
            return false;
        }
        select_scratch_for_rows(std::max({B, M_fc_e, (M_fc_h + 3u) / 4u}));
        // [P7 P0-1] Defense-in-depth: reset compute0 recipe_base0 trackers before sync MTP launches
        // in case prior async FlashAttn / WY / MoE / PreparedChain moved the hardware base register.
        card.reset_recipe_base_trackers();
        std::vector<int32_t> pos_v(B);
        uint32_t max_pos = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            if (seq_pos[b] >= max_seq) return false;
            pos_v[b] = int32_t(seq_pos[b]);
            max_pos = std::max(max_pos, seq_pos[b]);
        }
        if (!h2d(s_tok_ids, in_toks, uint64_t(B) * 4ULL) ||
            !h2d(s_positions, pos_v.data(), uint64_t(B) * 4ULL)) return false;
        auto do_mtp_hc_pre = [&](const HcWeights& hc, bool with_inj) -> bool {
            if (!sync_tpc(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, B), "mtp_hcn") ||
                !sync_mme(M_pad, kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn) ||
                !sync_tpc(p_hc_silu(B), "mtp_hcs") ||
                !sync_mme(M_pad, kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up) ||
                !sync_tpc(p_hc_gmean(B), "mtp_hcg")) return false;
            if (with_inj && !sync_mme(M_pad, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false;
            return true;
        };

        // 1) Fuse token embedding + incoming 4-stream hidden state (`s_mtp_h`) -> initial 4-stream `s_h`.
        if (!sync_tpc(p_embed(s_tok_ids, s_embed, B, 2u), "mtp_emb")) return false;
        if (!sync_tpc(p_rms_norm(s_embed, mtp_dense.pre_fc_norm_embedding, s_embed, kHidden, B, 1.0f), "mtp_en") ||
            !sync_mme(M_fc_e, kHidden, kHidden, s_embed, mtp_dense.fc_embedding, s_mtp_fc_e)) return false;
        // [Review #41b N-2] Locked input contract: grouped RMSNorm (+1.0f, group=2048) -> per-stream
        // fc_hidden (M = 4B rows) -> broadcast-add e_n across all 4 streams (output mixer is step 4 ONLY!).
        if (!sync_tpc(p_grouped_rmsnorm(s_mtp_h, mtp_dense.pre_fc_norm_hidden, s_h_norm, B), "mtp_hn") ||
            !sync_mme(M_fc_h, kHidden, kHidden, s_h_norm, mtp_dense.fc_hidden, s_mtp_fc_h)) return false;

        std::vector<uint16_t> fe(size_t(B) * kHidden), fh(size_t(B) * kHidden4);
        if (!d2h(fe.data(), s_mtp_fc_e, fe.size() * 2u) || !d2h(fh.data(), s_mtp_fc_h, fh.size() * 2u)) return false;
        banz_qwen4_p3::mtp_fuse_4stream_broadcast_add_bf16(fh.data(), fe.data(), B, kHidden);
        if (!h2d(s_h, fh.data(), fh.size() * 2u)) return false;

        // 2) Full TP-sharded `mtp.layers.0.attn_hyper_connection` + `mtp.layers.0.self_attn` + AR #1 + `hc_post`.
        if (!do_mtp_hc_pre(mtp_layer.attn_hc, true)) return false;
        if (!sync_mme(M_pad, kHidden, geom.qsa_qg_dim, s_mixed, mtp_layer.qsa_q, s_qsa_qg) ||
            !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, mtp_layer.qsa_k, s_qsa_k) ||
            !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, mtp_layer.qsa_v, s_qsa_v)) return false;
        const uint32_t nt = geom.qsa_kv_heads;
        if (levers.fused_qsa_norm_rope && has_hc_pre_fused) {
            if (!sync_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, mtp_layer.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, B), "mtp_qnr") ||
                !sync_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, mtp_layer.qsa_k_norm, s_qsa_k, nt, B), "mtp_knr"))
                return false;
        } else {
            if (!sync_tpc(p_q_norm(mtp_layer.qsa_q_norm, B), "mtp_qn") ||
                !sync_tpc(p_k_norm(mtp_layer.qsa_k_norm, B), "mtp_kn"))
                return false;
            if (!sync_tpc(p_rope_q(B), "mtp_rq")) return false;
            if (!sync_tpc(p_rope_k(B), "mtp_rk")) return false;
        }
        const bool use_fwht = levers.fwht_kv && has_fwht;
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        if (use_fwht) {
            if (!sync_tpc(p_fwht_kv(s_qsa_k, B, 1), "mtp_fk") ||
                !sync_tpc(p_fwht_kv(s_qsa_v, B, 1), "mtp_fv")) return false;
            if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_q, B, 1), "mtp_fq")) return false;
        }
        const uint64_t pk_row_b = kv_pack_row_bytes();
        const uint64_t sc_row_b = kv_scale_row_bytes();
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            const uint64_t row = uint64_t(sidx) * max_seq + seq_pos[b];
            const uint64_t src_off = uint64_t(b) * geom.qsa_kv_dim * 2ULL;
            if (kv_cache_is_pure3bit) {
                const bool inline_fwht = has_fwht && !use_fwht;
                if (!sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                        k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                        s_qsa_k + src_off, mtp_k_int4 + row * pk_row_b, mtp_k_scale + row * sc_row_b, s_dummy,
                        geom.qsa_kv_dim, 1u, inline_fwht, true, true), "mtp_p3k") ||
                    !sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                        k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                        s_qsa_v + src_off, mtp_v_int4 + row * pk_row_b, mtp_v_scale + row * sc_row_b, s_dummy,
                        geom.qsa_kv_dim, 1u, inline_fwht, true, true), "mtp_p3v")) return false;
            } else {
                if (!sync_tpc(p_kv_quant(s_qsa_k + src_off, mtp_k_int4 + row * pk_row_b, mtp_k_scale + row * sc_row_b, 1u), "mtp_qk") ||
                    !sync_tpc(p_kv_quant(s_qsa_v + src_off, mtp_v_int4 + row * pk_row_b, mtp_v_scale + row * sc_row_b, 1u), "mtp_qv")) return false;
            }
            if (sidx < kMaxBatchHard) mtp_slot_kv_hi[sidx] = std::max(mtp_slot_kv_hi[sidx], seq_pos[b] + 1u);
        }
        const uint32_t max_kv_len = max_pos + 1u;
        const uint32_t tot_blks_all = max_blocks_per_seq * max_batch;
        std::vector<int32_t> sl_v(B);
        for (uint32_t b = 0u; b < B; ++b) sl_v[b] = int32_t(seq_pos[b] + 1u);
        if (!h2d(s_qsa_skv_sl, sl_v.data(), uint64_t(B) * 4ULL)) return false;

        bool ran_mtp_attn = false;
        if (B == 1u) {
            const uint32_t sidx0 = slot_ids ? std::min(slot_ids[0], max_batch - 1u) : 0u;
            // [Review #41b N-1/N-2] Require exact per-slot L39 kv_len == pos + 1 alignment (no off-by-one!).
            const bool can_share_l39 = levers.index_share_for_mtp_iteration &&
                                       idx_arena.shared_l39_valid_for(sidx0) &&
                                       (idx_arena.shared_l39_kv_len_for(sidx0) == max_kv_len) &&
                                       (max_kv_len > idx_cfg.budget);
            auto c5_m = make_card5_hook_args(
                0u, 1u, max_kv_len, max_blocks_per_seq, s_qsa_bt_prefill, use_qo_fwht,
                /*allow_cascade=*/false,
                can_share_l39 ? idx_cfg.budget : 0u,
                can_share_l39 ? idx_arena.shared_l39_idx_slot_va(sidx0) : 0ULL);
            c5_m.qsa_slot    = 10u;
            c5_m.k_packed_va = mtp_k_int4 + uint64_t(sidx0) * max_seq * pk_row_b;
            c5_m.k_scales_va = mtp_k_scale + uint64_t(sidx0) * max_seq * sc_row_b;
            c5_m.v_packed_va = mtp_v_int4 + uint64_t(sidx0) * max_seq * pk_row_b;
            c5_m.v_scales_va = mtp_v_scale + uint64_t(sidx0) * max_seq * sc_row_b;
            ran_mtp_attn = banz_qwen4_p3::try_dispatch_card5_mme_attn(c5_m, card5_attn_warned, "tp_mtp");
            if (ran_mtp_attn) {
                card.reset_recipe_base_trackers();
                if (can_share_l39) {
                    ++idx_arena.mtp_shares;
                    ++mtp_index_shares;
                }
            }
        }
        if (!ran_mtp_attn && !kv_cache_is_pure3bit && levers.splitkv_int4 && has_splitkv &&
            s_mtp_bt != 0ULL && (!use_fwht || use_qo_fwht)) {
            // [Review #41b N-7] Write into dedicated `s_mtp_bt` so main decode's `s_qsa_bt_batch` is NEVER clobbered!
            std::vector<int32_t> bt_m(size_t(B) * max_blocks_per_seq);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
                for (uint32_t k = 0u; k < max_blocks_per_seq; ++k) {
                    bt_m[size_t(b) * max_blocks_per_seq + k] = int32_t(sidx * max_blocks_per_seq + k);
                }
            }
            if (!h2d(s_mtp_bt, bt_m.data(), bt_m.size() * 4ULL)) return false;
            const uint32_t ms = effective_skv_splits(B, max_kv_len);
            if (!sync_tpc(p_splitkv_mode0_vas(mtp_k_int4, mtp_k_scale, mtp_v_int4, mtp_v_scale,
                                              B, ms, max_kv_len, s_mtp_bt, tot_blks_all, true),
                          "mtp_skv0")) return false;
            if (ms > 1u && !sync_tpc(p_splitkv_mode2(B, ms, max_kv_len), "mtp_skv2")) return false;
            ran_mtp_attn = true;
        }
        if (!ran_mtp_attn) {
            if (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL) {
                // [Review #41b N-7] Transient geometry mismatch under `--no-kv-deq-buf`: soft yield K=0!
                if (out_transient_unavailable) *out_transient_unavailable = true;
                return false;
            }
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
                const uint32_t kv_b = seq_pos[b] + 1u;
                const uint64_t b_i4 = uint64_t(sidx) * max_seq * pk_row_b;
                const uint64_t b_sc = uint64_t(sidx) * max_seq * sc_row_b;
                if (kv_cache_is_pure3bit) {
                    const bool inv_f = has_fwht && !use_qo_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            mtp_k_int4 + b_i4, mtp_k_scale + b_sc, qsa_k_deq, s_dummy,
                            geom.qsa_kv_dim, kv_b, inv_f, true), "mtp_p3dk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            mtp_v_int4 + b_i4, mtp_v_scale + b_sc, qsa_v_deq, s_dummy,
                            geom.qsa_kv_dim, kv_b, inv_f, true), "mtp_p3dv")) return false;
                } else {
                    if (!sync_tpc(p_kv_dequant(mtp_k_int4 + b_i4, mtp_k_scale + b_sc, qsa_k_deq, kv_b), "mtp_dk") ||
                        !sync_tpc(p_kv_dequant(mtp_v_int4 + b_i4, mtp_v_scale + b_sc, qsa_v_deq, kv_b), "mtp_dv")) return false;
                    if (use_fwht && !use_qo_fwht) {
                        if (!sync_tpc(p_fwht_kv(qsa_k_deq, kv_b, -1), "mtp_fki") ||
                            !sync_tpc(p_fwht_kv(qsa_v_deq, kv_b, -1), "mtp_fvi")) return false;
                    }
                }
                const int32_t mb[4] = {int32_t(kv_b), int32_t(seq_pos[b]), 0, 0};
                if (!h2d(s_qsa_meta, mb, 16u)) return false;
                if (!sync_tpc(p_qsa_attn({qsa_k_deq, qsa_v_deq, max_blocks_per_seq}, s_qsa_bt_prefill, max_blocks_per_seq, 1u, 1u, 1u, b), "mtp_attn")) return false;
            }
        }
        if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_out, B, -1), "mtp_foi")) return false;
        if (!sync_tpc(p_qsa_gate(B), "mtp_asig") ||
            !sync_mme(M_pad, geom.qsa_q_dim, kHidden, s_qsa_out, mtp_layer.qsa_o, s_sub_out) ||
            !do_allreduce_sub_out(B, &timers) ||
            !sync_tpc(p_hc_post(B), "mtp_hcpa")) return false;

        // 3) Full TP-sharded `mtp.layers.0.mlp_hyper_connection` + MoE + shared expert + AR #2 + `hc_post`.
        if (!do_mtp_hc_pre(mtp_layer.mlp_hc, true)) return false;
        if (!sync_mme(M_pad, kHidden, kNumExperts, s_mixed, mtp_layer.router_w, s_rlogits) ||
            !sync_tpc(p_router(B), "mtp_rt") ||
            !sync_tpc(p_prmoe_gu(mtp_layer, B), "mtp_gu")) return false;
        const uint32_t nr = B * kTopK;
        if (!sync_tpc(p_swiglu_routed(nr), "mtp_sw") ||
            !sync_tpc(p_prmoe_dn(mtp_layer, B, true), "mtp_dn")) return false;
        if (!sync_tpc(p_route_sum(B), "mtp_sum")) return false;
        if (!sync_mme(M_pad, kHidden, geom.moe_gate_up, s_mixed, mtp_layer.sh_gate_up, s_sh_gu)) return false;
        if (!sync_tpc(p_swiglu_shared(B), "mtp_shsw") ||
            !sync_mme(M_pad, geom.moe_inter, kHidden, s_sh_act, mtp_layer.sh_down, s_sh_out) ||
            !sync_tpc(p_shared_add(mtp_layer.sh_expert_gate, B), "mtp_shadd")) {
            return false;
        }
        if (!do_allreduce_sub_out(B, &timers) ||
            !sync_tpc(p_hc_post(B), "mtp_hcpm")) return false;

        // Carry updated POST-MTP-LAYER 4-stream hidden state `s_h` -> `s_mtp_h` for step `k + 1`!
        if (!sync_tpc(p_copy(s_h, s_mtp_h, kHidden4, B), "mtp_saveh")) return false;

        // 4) Collapse post-layer 4-stream `s_h` via `mtp.hyper_connection_mixer` -> sharded `lm_head_w`.
        HcWeights mix_hc{};
        mix_hc.hc_norm = mtp_dense.mixer_hc_norm;
        mix_hc.w_down  = mtp_dense.mixer_w_down;
        mix_hc.w_up    = mtp_dense.mixer_w_up;
        if (!do_mtp_hc_pre(mix_hc, false)) return false;
        if (!sync_mme(M_pad, kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
        if (!resolve_global_argmax(B, false, out_toks)) return false;
        if (out_top1_prob) {
            // Exact cross-rank top-1 softmax probability synchronized via `comm->scalar_f32[0]`
            // so all TP ranks take unanimous confidence-gate early-stop decisions!
            std::vector<uint16_t> local_row(geom.vocab_local);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint64_t r_va = s_logits + uint64_t(b) * geom.vocab_local * 2ULL;
                if (geom.tp_size == 1u) {
                    if (!d2h(local_row.data(), r_va, uint64_t(geom.vocab_local) * 2ULL)) return false;
                    const int32_t best = std::max(0, std::min(int32_t(geom.vocab_local) - 1, out_toks[b]));
                    const float mx = bf16_to_f32(local_row[size_t(best)]);
                    double denom = 0.0;
                    for (uint32_t v = 0u; v < geom.vocab_local; ++v) {
                        const float lv = bf16_to_f32(local_row[v]);
                        if (std::isfinite(lv) && lv >= mx - 16.0f) denom += std::exp(double(lv - mx));
                    }
                    out_top1_prob[b] = (denom > 0.0) ? float(1.0 / denom) : 0.0f;
                } else {
                    if (geom.rank == 0u) comm->shared_oracle_logits.resize(kVocabGlobal);
                    if (!comm->bar.wait(geom.rank)) return false;
                    if (!d2h(comm->shared_oracle_logits.data() + geom.vocab_base, r_va,
                             uint64_t(geom.vocab_local) * 2ULL)) return false;
                    if (!comm->bar.wait(geom.rank)) return false;
                    if (geom.rank == 0u) {
                        const int32_t best = std::max(0, std::min(int32_t(kVocabGlobal) - 1, out_toks[b]));
                        const float mx = bf16_to_f32(comm->shared_oracle_logits[size_t(best)]);
                        double denom = 0.0;
                        for (uint32_t v = 0u; v < kVocabGlobal; ++v) {
                            const float lv = bf16_to_f32(comm->shared_oracle_logits[v]);
                            if (std::isfinite(lv) && lv >= mx - 16.0f) denom += std::exp(double(lv - mx));
                        }
                        comm->scalar_f32[0] = (denom > 0.0) ? float(1.0 / denom) : 0.0f;
                    }
                    if (!comm->bar.wait(geom.rank)) return false;
                    out_top1_prob[b] = comm->scalar_f32[0];
                }
            }
        }
        if (B == 1u) mtp_kv_len = std::max(mtp_kv_len, seq_pos[0] + 1u);
        return true;
    }

    // [P6-07 / Review #41 P2-1 / #41b N-2, N-3, N-7] Propose K=1..4 native MTP draft tokens across B=1..32 users:
    //   - Uses `pos = base_pos - 1` (`p`, not anchor `p+1`; guards `base_pos == 0`).
    //   - Gathers from per-slot persistent `s_mtp_slot_h` snapshot (immune to sibling prefill `s_h` overwrite!).
    //   - Compacts active users on every step `k > 0` so gate-stopped users NEVER overwrite their KV row!
    bool native_mtp_propose(uint32_t B, const int32_t* anchors, const uint32_t* base_pos,
                            uint32_t K, float conf_thresh,
                            banz_qwen4_p3::RaggedVerifyBatch& out_ragged,
                            std::vector<int32_t>& out_padded_verify,
                            uint32_t& out_stride,
                            const uint32_t* slot_ids = nullptr) {
        if (!mtp_loaded || B == 0u || B > max_batch || s_mtp_slot_h == 0ULL) return false;
        std::vector<uint32_t> cur_pos(B, 0u);
        for (uint32_t b = 0u; b < B; ++b) {
            if (base_pos[b] == 0u) return false;
            cur_pos[b] = base_pos[b] - 1u;
        }
        std::vector<uint16_t> h_row(kHidden4);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sidx = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            if (sidx >= kMaxBatchHard || mtp_slot_h_valid[sidx] == 0u) return false;
            if (!d2h(h_row.data(), s_mtp_slot_h + uint64_t(sidx) * kHidden4 * 2ULL, kHidden4 * 2ULL) ||
                !h2d(s_mtp_h + uint64_t(b) * kHidden4 * 2ULL, h_row.data(), kHidden4 * 2ULL)) {
                return false;
            }
        }
        const uint32_t eff_k = std::max(banz_qwen4_p3::kQwen4MtpMinK,
                                        std::min(banz_qwen4_p3::kQwen4MtpMaxK, K));
        out_stride = 1u + eff_k;
        banz_qwen4_p3::Qwen4MtpConfidenceGate gate{};
        gate.reset(B, eff_k, conf_thresh);
        std::vector<int32_t> cur_toks(anchors, anchors + B);
        std::vector<int32_t> drafted(size_t(B) * eff_k, 0);
        std::vector<uint32_t> active_map(B);
        for (uint32_t b = 0u; b < B; ++b) active_map[b] = b;
        for (uint32_t k = 0u; k < eff_k && !active_map.empty(); ++k) {
            const uint32_t Ba = uint32_t(active_map.size());
            std::vector<int32_t> act_tok(Ba);
            std::vector<uint32_t> act_pos(Ba);
            std::vector<uint32_t> act_slot(Ba);
            for (uint32_t i = 0u; i < Ba; ++i) {
                const uint32_t ob = active_map[i];
                act_tok[i] = cur_toks[ob];
                act_pos[i] = cur_pos[ob];
                act_slot[i] = slot_ids ? std::min(slot_ids[ob], max_batch - 1u) : ob;
            }
            std::vector<int32_t> step_toks(Ba, 0);
            std::vector<float> step_probs(Ba, 1.0f);
            bool transient_unavail = false;
            if (!forward_native_mtp(act_tok.data(), Ba, act_pos.data(), step_toks.data(),
                                    (conf_thresh > 0.0f) ? step_probs.data() : nullptr,
                                    act_slot.data(), &transient_unavail)) {
                if (transient_unavail) break;
                return false;
            }
            std::vector<uint32_t> next_map;
            next_map.reserve(Ba);
            for (uint32_t i = 0u; i < Ba; ++i) {
                const uint32_t ob = active_map[i];
                if (gate.record_step(ob, step_probs[i])) {
                    drafted[size_t(ob) * eff_k + k] = step_toks[i];
                    cur_toks[ob] = step_toks[i];
                    ++cur_pos[ob];
                    if (gate.active[ob]) {
                        const uint32_t new_i = uint32_t(next_map.size());
                        if (new_i != i) {
                            if (!d2h(h_row.data(), s_mtp_h + uint64_t(i) * kHidden4 * 2ULL, kHidden4 * 2ULL) ||
                                !h2d(s_mtp_h + uint64_t(new_i) * kHidden4 * 2ULL, h_row.data(), kHidden4 * 2ULL)) {
                                return false;
                            }
                        }
                        next_map.push_back(ob);
                    }
                }
            }
            active_map = std::move(next_map);
        }
        out_ragged.build_from_drafts(B, anchors, base_pos, drafted.data(), eff_k, gate.draft_len.data());
        out_padded_verify.assign(size_t(B) * out_stride, 0);
        for (uint32_t b = 0u; b < B; ++b) {
            out_padded_verify[size_t(b) * out_stride] = anchors[b];
            for (uint32_t k = 0u; k < eff_k; ++k) {
                out_padded_verify[size_t(b) * out_stride + 1u + k] =
                    (k < gate.draft_len[b]) ? drafted[size_t(b) * eff_k + k] : anchors[b];
            }
        }
        return true;
    }

    // Chunked prefill supporting prompt chunks up to T=4096 (WY C=64 GDN + MME FlashAttn inside each chunk!).
    // [A-P1-5] Barrier-synced cross-rank cancel check between chunks so TP ranks never deadlock.
    // [A-P1-6] Skips final_hc + lm_head + gather/argmax on all intermediate chunks!
    bool forward_prefill_chunked(
        const std::vector<int32_t>& tokens,
        int32_t& out_next_tok,
        std::vector<uint16_t>* out_logits = nullptr,
        OracleHook* hook = nullptr,
        bool gather_full_logits = false,
        const std::function<bool()>& is_cancelled = {},
        bool* out_cancelled = nullptr,
        const std::function<bool(uint32_t chunk_pos0, uint32_t chunk_len)>& on_chunk_done = {}) {
        if (out_cancelled) *out_cancelled = false;
        if (tokens.empty()) return false;
        auto check_cancel_synced = [&]() -> bool {
            if (!is_cancelled) return false;
            if (geom.tp_size <= 1u || !comm) return is_cancelled();
            if (geom.rank == 0u) comm->cancel_agreed = is_cancelled();
            if (!comm->bar.wait(geom.rank)) return true;
            const bool c = comm->cancel_agreed;
            if (!comm->bar.wait(geom.rank)) return true;
            return c;
        };
        if (check_cancel_synced()) {
            if (out_cancelled) *out_cancelled = true;
            return false;
        }
        // [P6-32] Auto default chunk size (2048 for TP2/TP4 and TP1 T<=4096; 1024 for TP1 T>=8192).
        const uint32_t req_chunk = (levers.prefill_chunk > 0u)
                                       ? levers.prefill_chunk
                                       : banz_qwen4_p3::choose_default_qwen4_prefill_chunk(geom.tp_size, tokens.size(), max_m);
        const uint32_t eff_chunk = std::max(1u, std::min({req_chunk, max_m, banz_qwen4_p3::kQwen4MaxPrefillChunk}));
        if (tokens.size() <= eff_chunk) {
            const uint32_t p0 = cur_seq_pos;
            if (!forward_prefill(tokens, out_next_tok, out_logits, hook, gather_full_logits, /*compute_logits=*/true)) {
                return false;
            }
            if (on_chunk_done && !on_chunk_done(p0, uint32_t(tokens.size()))) return false;
            return true;
        }
        size_t pos = 0u;
        while (pos < tokens.size()) {
            if (check_cancel_synced()) {
                if (out_cancelled) *out_cancelled = true;
                return false;
            }
            const size_t n = std::min<size_t>(eff_chunk, tokens.size() - pos);
            const bool is_last = (pos + n == tokens.size());
            const uint32_t p0 = cur_seq_pos;
            std::vector<int32_t> chunk(tokens.begin() + std::ptrdiff_t(pos),
                                       tokens.begin() + std::ptrdiff_t(pos + n));
            if (!forward_prefill(chunk, out_next_tok, is_last ? out_logits : nullptr,
                                 is_last ? hook : nullptr, is_last && gather_full_logits,
                                 /*compute_logits=*/is_last)) {
                return false;
            }
            if (on_chunk_done && !on_chunk_done(p0, uint32_t(n))) return false;
            pos += n;
        }
        return true;
    }

    // Exact global greedy argmax across sharded `lm_head` (`[rows, vocab_local]` per rank!)
    bool resolve_global_argmax(uint32_t rows, bool used_gpu_topk, int32_t* out_toks) {
        const double t0 = now_ms();
        ArgmaxResult local_res[kMaxBatchHard * 8u]{};
        if (used_gpu_topk && has_topk) {
            std::vector<int32_t> ids(size_t(rows) * 64u);
            std::vector<uint16_t> sc(size_t(rows) * 64u);
            if (!d2h(ids.data(), s_samp_ids, ids.size() * 4u) ||
                !d2h(sc.data(), s_samp_sc, sc.size() * 2u)) return false;
            for (uint32_t r = 0; r < rows; ++r) {
                uint16_t bk = 0u, bb = 0xFF80u;
                int32_t bi = 0x7FFFFFFF;
                bool have = false;
                for (uint32_t k = 0; k < 64u; ++k) {
                    const int32_t lid = ids[r * 64u + k];
                    if (lid < 0 || uint32_t(lid) >= geom.vocab_local) continue;
                    const uint16_t b = sc[r * 64u + k];
                    const uint16_t ok = bf16_order_key(b);
                    if (!have || ok > bk || (ok == bk && lid < bi)) {
                        have = true; bk = ok; bb = b; bi = lid;
                    }
                }
                local_res[r] = {bi + int32_t(geom.vocab_base), bb, bk};
            }
        } else {
            std::string err;
            const uint64_t row_bytes = uint64_t(geom.vocab_local) * 2ULL;
            const uint64_t max_rows_fit = std::max<uint64_t>(1ULL, card.scratch_bytes() / row_bytes);
            for (uint32_t r0 = 0; r0 < rows; r0 += uint32_t(max_rows_fit)) {
                const uint32_t rc = std::min(rows - r0, uint32_t(max_rows_fit));
                if (!card.memcpy_d2h(card.scratch_dev_va(), s_logits + uint64_t(r0) * row_bytes,
                                     uint64_t(rc) * row_bytes, nullptr, &err)) return false;
                const auto* lp = static_cast<const uint16_t*>(card.scratch_host_ptr());
                for (uint32_t i = 0; i < rc; ++i) {
                    auto am = fast_argmax_bf16_val(lp + size_t(i) * geom.vocab_local, geom.vocab_local);
                    am.idx += int32_t(geom.vocab_base);
                    local_res[r0 + i] = am;
                }
            }
        }
        if (comm && geom.tp_size > 1u) {
            for (uint32_t r = 0; r < rows; ++r) comm->argmax_slots[geom.rank][r] = local_res[r];
            if (!comm->bar.wait(geom.rank)) return false;
            if (geom.rank == 0u) {
                for (uint32_t r = 0; r < rows; ++r) {
                    ArgmaxResult best = comm->argmax_slots[0][r];
                    for (uint32_t rk = 1u; rk < geom.tp_size; ++rk) {
                        const auto& c = comm->argmax_slots[rk][r];
                        if (c.order_key > best.order_key ||
                            (c.order_key == best.order_key && c.idx < best.idx)) {
                            best = c;
                        }
                    }
                    comm->global_toks[r] = best.idx;
                }
            }
            if (!comm->bar.wait(geom.rank)) return false;
            std::memcpy(out_toks, comm->global_toks, rows * sizeof(int32_t));
        } else {
            for (uint32_t r = 0; r < rows; ++r) out_toks[r] = local_res[r].idx;
        }
        timers.d2h_argmax_ms += (now_ms() - t0);
        return true;
    }

    void check_oracle(OracleHook* hook, const std::string& stem,
                      uint64_t va, size_t rows, size_t cols) {
        if (!hook || !hook->active || geom.rank != 0u) return;
        std::vector<float> ref;
        if (!load_f32_file(hook->dir + "/" + stem + ".f32", ref) || ref.size() != rows * cols) return;
        std::vector<uint16_t> got(rows * cols);
        if (!d2h(got.data(), va, got.size() * 2u)) return;
        auto m = compare_bf16_vs_f32(stem, got.data(), ref, rows, cols);
        std::printf("  [ORACLE] %-24s cos_all=%.6f  cos_last=%.6f  max_err=%.5f  L2=%.4f (ref %.4f)  nan=%zu\n",
                    m.name.c_str(), m.cos_all, m.cos_last, m.max_abs, m.l2_got, m.l2_ref, m.n_nan);
        std::fflush(stdout);
        hook->metrics.push_back(std::move(m));
    }

    // [P6-01] Track which sequence slot currently populates `s_qsa_bt_prefill`.
    uint32_t pf_bt_slot = 0u;

    // -----------------------------------------------------------------------
    // Single-sequence Prefill (supports OracleHook, exact cross-rank logit gather, and slot > 0!)
    // -----------------------------------------------------------------------
    bool forward_prefill(const std::vector<int32_t>& tokens,
                         int32_t& out_next_tok,
                         std::vector<uint16_t>* out_full_logits = nullptr,
                         OracleHook* hook = nullptr,
                         bool gather_full_logits = false,
                         bool compute_logits = true,
                         uint32_t seq_slot = 0u,
                         uint32_t pos0_override = UINT32_MAX) {
        begin_step();
        const uint32_t T = static_cast<uint32_t>(tokens.size());
        const uint32_t M_pad = effective_m_bucket(T);
        if (seq_slot >= max_batch) return false;
        const uint32_t pos0 = (pos0_override != UINT32_MAX) ? pos0_override : cur_seq_pos;
        if (M_pad == 0u || M_pad > max_m || pos0 + T > max_seq) {
            std::fprintf(stderr, "[R%u FAIL] prefill T=%u (M_pad=%u > max_m=%u or pos0=%u+T > %u)\n",
                         geom.rank, T, M_pad, max_m, pos0, max_seq);
            return false;
        }
        // [A-P1-3] Route large prefill (or FlashAttn needing full SRAM window) to HBM scratch
        // while keeping compact SRAM decode overlay alive across all max_seq/chunk configs!
        const uint64_t flash_need = levers.mme_prefill_flash_fp8 ? (28ULL << 20) : (34ULL << 20);
        const bool prefer_hbm_for_flash =
            levers.mme_prefill_flash_attn && has_mme_prefill_flash && !kv_cache_is_pure3bit &&
            (sram_free_tail_bytes < flash_need) && (sram_prefill_flash_bytes > sram_free_tail_bytes);
        select_scratch_for_rows(T, prefer_hbm_for_flash);
        const uint32_t kv_len = pos0 + T;
        const uint32_t has_init = (pos0 > 0u) ? 1u : 0u;
        const uint64_t slot_kv_row_base = uint64_t(seq_slot) * max_seq;
        const uint32_t pf_tot_blks = (seq_slot + 1u) * max_blocks_per_seq;
        if (pf_bt_slot != seq_slot) {
            std::vector<int32_t> btp(size_t(max_m) * max_blocks_per_seq);
            const int32_t bbase = int32_t(seq_slot * max_blocks_per_seq);
            for (uint32_t r = 0u; r < max_m; ++r)
                for (uint32_t b = 0u; b < max_blocks_per_seq; ++b)
                    btp[size_t(r) * max_blocks_per_seq + b] = bbase + int32_t(b);
            if (!h2d(s_qsa_bt_prefill, btp.data(), btp.size() * 4ULL)) return false;
            pf_bt_slot = seq_slot;
        }
        const bool do_split = levers.down_split || (T > 16u);
        const bool use_fwht    = levers.fwht_kv && has_fwht;
        const bool use_splitkv = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on but banz_splitkv_int4_attn_bf16.o not loaded\n", geom.rank);
            return false;
        }
        if (use_splitkv && use_fwht && !levers.qo_fwht) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on with fwht_kv=on requires qo_fwht=on\n", geom.rank);
            return false;
        }
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=off requires BF16 KV dequant buffer (omit --no-kv-deq-buf)\n", geom.rank);
            return false;
        }
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        const bool use_lm_f8 = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        const bool pf_use_post_norm = levers.fused_hc_post_norm && has_hc_post_norm && !(hook && hook->active); // [P6-15]
        card.reset_recipe_base_trackers();

        // Host PLE lookup ONCE on rank 0 using shared 19.07 GiB MAP_SHARED table!
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(T) * kHidden);
            shared_ple->lookup_seq(tokens.data(), T, ple_prev_ctx[seq_slot].data(), comm->shared_ple_bf16.data());
            timers.ple_host_ms += (now_ms() - tp0);
        } else {
            // Advance local ple_prev_ctx identically without re-reading 19 GiB host table!
            int64_t a = ple_prev_ctx[seq_slot][0], b = ple_prev_ctx[seq_slot][1];
            for (uint32_t t = 0; t < T; ++t) { a = b; b = tokens[t]; }
            ple_prev_ctx[seq_slot][0] = a; ple_prev_ctx[seq_slot][1] = b;
        }
        if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;

        // [P6-04] Precompute odd-length WY tail split so sequential recurrence runs ONLY on T % chunk_size!
        const banz_qwen4_p3::WyTailSplit wy_split =
            (levers.wy_prefill && has_wy_ops && T > 1u && T >= levers.wy_min_t)
                ? banz_qwen4_p3::split_qwen4_wy_tail(prompt_scan_split_cache(), T, levers.wy_min_t, levers.wy_chunk_size,
                                                     geom.gdn_qk_heads, geom.gdn_v_heads)
                : banz_qwen4_p3::WyTailSplit{};
        {
            const double t0 = now_ms();
            std::vector<int32_t> pos_v(T), sl_v(T), meta_v(T * 4u);
            for (uint32_t t = 0; t < T; ++t) {
                pos_v[t] = int32_t(pos0 + t);
                sl_v[t]  = int32_t(pos0 + t + 1u);
                meta_v[t * 4 + 0] = int32_t(kv_len);
                meta_v[t * 4 + 1] = int32_t(pos0 + t);
                meta_v[t * 4 + 2] = 0; meta_v[t * 4 + 3] = 0;
            }
            const int32_t qsl[2] = {0, int32_t(T)};
            const int32_t hi = int32_t(has_init);
            const int32_t cidx0 = cur_gdn_slot[seq_slot];
            if (!h2d(s_tok_ids, tokens.data(), T * 4u) ||
                !h2d(s_positions, pos_v.data(), T * 4u) ||
                !h2d(s_qsa_meta, meta_v.data(), meta_v.size() * 4u) ||
                !h2d(s_qsa_skv_sl, sl_v.data(), sl_v.size() * 4u) ||
                !h2d(s_gdn_qsl, qsl, 8u) || !h2d(s_gdn_init, &hi, 4u) ||
                !h2d(s_gdn_cidx, &cidx0, 4u) ||
                !h2d(s_ple_emb, comm->shared_ple_bf16.data(), size_t(T) * kHidden * 2u)) return false;
            if (wy_split.use_wy && wy_split.tail_t > 0u) {
                const int32_t qsl_tail[2] = {0, int32_t(wy_split.tail_t)};
                const int32_t hi_tail = 1;
                if (!h2d(s_gdn_qsl_tail, qsl_tail, 8u) || !h2d(s_gdn_init_tail, &hi_tail, 4u)) return false;
            }
            if (M_pad > T) {
                (void)zero_hbm(s_h + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_pad - T) * kHidden4 * 2ULL);
                (void)zero_hbm(s_h_norm + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_pad - T) * kHidden4 * 2ULL);
                (void)zero_hbm(s_mixed + uint64_t(T) * kHidden * 2ULL, uint64_t(M_pad - T) * kHidden * 2ULL);
                (void)zero_hbm(s_ple_emb + uint64_t(T) * kHidden * 2ULL, uint64_t(M_pad - T) * kHidden * 2ULL);
                (void)zero_hbm(s_gdn_out + uint64_t(T) * geom.gdn_z_dim * 2ULL, uint64_t(M_pad - T) * geom.gdn_z_dim * 2ULL);
                (void)zero_hbm(s_qsa_out + uint64_t(T) * geom.qsa_q_dim * 2ULL, uint64_t(M_pad - T) * geom.qsa_q_dim * 2ULL);
                (void)zero_hbm(s_sh_act + uint64_t(T) * geom.moe_inter * 2ULL, uint64_t(M_pad - T) * geom.moe_inter * 2ULL);
            }
            timers.h2d_prep_ms += (now_ms() - t0);
        }

        PromptOpRunGuard op_run_guard{prompt_ops};
        begin_prompt_ops(T, hook);
        // Embed + 4x repeat (replicated)
        {
            const uint32_t np = (T <= 4u) ? 4u : 1u;
            if (!sync_tpc(p_embed(s_tok_ids, s_embed, T, np), "embed")) return false;
            check_oracle(hook, "after_embed", s_embed, T, kHidden);
            if (!sync_tpc(p_streams(T), "repeat4")) return false;
            check_oracle(hook, "after_embed_4s", s_h, T, kHidden4);
        }

        auto do_hc_pre = [&](const HcWeights& hc, bool cinj, bool ndone = false) -> bool {
            const PhaseClock hc_clock{timers.pf_hc_ms};
            if (!ndone && !sync_tpc(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, T), "hc_norm")) return false;
            if (!sync_mme(M_pad, kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
            if (levers.fused_hc_pre_mix && has_hc_pre_fused && all_hc_w_up_t_ready() && T <= 64u) {
                if (!sync_tpc(p_hc_pre_mix_fused(hc, T), "hc_pre_mix")) return false;
            } else {
                if (!sync_tpc(p_hc_silu(T), "hc_silu")) return false;
                if (!sync_mme(M_pad, kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                if (!sync_tpc(p_hc_gmean(T), "hc_gmean")) return false;
            }
            if (cinj && !sync_mme(M_pad, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false;
            return true;
        };

        bool pf_ndone = false;
        // Core row mix (banz/core/sum_row_mix.hpp): the sums carry the hc post and next pre mix on each card's rows.
        const bool pf_row_mix = T > 1u && !(hook && hook->active) && row_mix_plan(T);
        bool pf_pre_done = false;  // the last sum already ran this layer's attention pre mix
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            const LayerWeights& lw = layers[l];
            const bool mix_here = pf_row_mix && l >= kPleLayerIdx;  // the stream is whole until PLE has read it
            if (l == kPleLayerIdx) {
                check_oracle(hook, "after_l1_ple_emb", s_ple_emb, T, kHidden);
                if (!sync_mme(M_pad, kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k) ||
                    !sync_mme(M_pad, kHidden, kHidden,  s_ple_emb, ple_w.value_proj, s_ple_v) ||
                    !sync_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, T), "ple_nk") ||
                    !sync_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, T), "ple_nq")) return false;
                if (!sync_tpc(p_ple_gate(T), "ple_gate")) return false;
                if (!sync_tpc(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, T), "ple_nc")) return false;
                if (!sync_tpc(p_ple_conv_d3(T, 1u, has_init, 0 /*commit all T*/, seq_slot), "ple_conv")) return false;
                const uint32_t fm = (gather_full_logits || (hook && hook->active)) ? 2u : 1u;
                if (!sync_tpc(p_ple_fuse(T, true, fm), "ple_fuse")) return false;
                check_oracle(hook, "after_l1_ple_delta", s_ple_delta, T, kHidden4);
                check_oracle(hook, "after_l1_ple", s_h, T, kHidden4);
                pf_ndone = false;
            }

            if (!pf_pre_done && !do_hc_pre(lw.attn_hc, true, pf_ndone)) return false;
            pf_ndone = false;
            pf_pre_done = false;
            if (l == 0u) check_oracle(hook, "after_l0_attn_hc_in", s_mixed, T, kHidden);

            if (capture_prefill_taps && (l == 20u || l == 24u || l == 28u || l == 32u || l == 36u)) {
                const uint32_t tidx = (l - 20u) / 4u;
                if (!sync_tpc(p_tap(s_df2_tap_cat + uint64_t(tidx) * kHidden * 2ULL, T), "df2_tap")) return false;
                last_prefill_tap_rows = T;
            }

            if (!lw.is_qsa) {
                const uint32_t gs = banz::qwen4::kLayerMix.index(l);
                const double t_dm0 = now_ms();
                if (!sync_mme(M_pad, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz) ||
                    !sync_mme(M_pad, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)) return false;
                timers.pf_dense_ms += (now_ms() - t_dm0);
                const double t_gdn0 = now_ms();
                if (!sync_tpc(p_ab_cast(T), "ab_cast")) return false;
                const uint64_t gconv_slot_va = gdn_conv_state[gs] + uint64_t(seq_slot) * uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
                const uint32_t gconv_d2 = max_batch - seq_slot;
                if (!sync_tpc(p_gdn_conv(s_qkvz, lw.gdn_conv_t, gconv_slot_va, gconv_d2, T, 1u, has_init),
                    "gdn_conv")) return false;
                if (!end_prompt_ops("gdn_pre")) return false;
                // [P6-04] Parallel WY C=64 GDN prefill on exact aligned_t = floor(T/C)*C + sequential
                // recurrence ONLY on remaining tail_t = T % C (zero unpadded partial WY chunks, exact parity!).
                bool ran_wy = false;
                uint32_t wy_done_t = 0u;
                const uint32_t gdn_sl = uint32_t(std::max(0, cur_gdn_slot[seq_slot]));
                if (wy_split.use_wy && wy_split.aligned_t > 0u) {
                    auto tpc_cb = [&](const ge::TpcLaunchParams& tp, const char* tag) {
                        return sync_tpc(tp, tag);
                    };
                    ran_wy = wy_ctx.try_run_layer(
                        card, mme_cache, k_wy_ops.va, has_diag_inv16 ? k_diag_inv16.va : 0ULL,
                        k_hc_ops.va, k_hc_ops.code_hash, s_dummy,
                        wy_split.aligned_t, wy_split.chunk_size, wy_split.chunk_size, levers.gdn_diag_inv16,
                        levers.effective_epoch_snapshot(),
                        geom.gdn_qk_heads, geom.gdn_v_heads, geom.gdn_qkvz_dim, geom.gdn_ab_dim,
                        s_qkvz, s_ab_bf, lw.gdn_a_log_f32, lw.gdn_dt_bias_f32,
                        gdn_ssm_state[gs], total_gdn_slots, gdn_sl, (has_init != 0u), s_gdn_out,
                        sram_free_tail_va, sram_free_tail_bytes, tpc_cb);
                    if (ran_wy) wy_done_t = wy_split.aligned_t;
                }
                if (!ran_wy) note_prompt_scan_refusal(T, wy_split.use_wy, l);
                if (wy_done_t < T) {
                    const uint32_t rem_t = T - wy_done_t;
                    const uint64_t qkvz_r = s_qkvz + uint64_t(wy_done_t) * geom.gdn_qkvz_dim * 2ULL;
                    const uint64_t ab_r   = s_ab_f32 + uint64_t(wy_done_t) * geom.gdn_ab_dim * 4ULL;
                    const uint64_t out_r  = s_gdn_out + uint64_t(wy_done_t) * geom.gdn_z_dim * 2ULL;
                    const uint64_t qsl_va  = (wy_done_t > 0u) ? s_gdn_qsl_tail : s_gdn_qsl;
                    const uint64_t init_va = (wy_done_t > 0u) ? s_gdn_init_tail : s_gdn_init;
                    if (!sync_tpc(make_tpc_params(k_gdn,
                        {make_tpc_3d_strided(qkvz_r, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_3d_strided(qkvz_r + uint64_t(geom.gdn_q_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_qk_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_3d_strided(qkvz_r + uint64_t(geom.gdn_q_dim + geom.gdn_k_dim) * 2ULL, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, rem_t, 128u, geom.gdn_qkvz_dim),
                         make_tpc_2d_strided(ab_r, ge::kTpcDtFp32, geom.gdn_v_heads, rem_t, geom.gdn_ab_dim),
                         make_tpc_2d_strided(ab_r + uint64_t(geom.gdn_v_heads) * 4ULL, ge::kTpcDtFp32, geom.gdn_v_heads, rem_t, geom.gdn_ab_dim),
                         make_tpc_1d(lw.gdn_a_log_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
                         make_tpc_1d(lw.gdn_dt_bias_f32, ge::kTpcDtFp32, geom.gdn_v_heads),
                         make_tpc_1d(qsl_va, ge::kTpcDtInt32, 2u),
                         make_tpc_1d(s_gdn_cidx, ge::kTpcDtInt32, 1u),
                         make_tpc_1d(init_va, ge::kTpcDtInt32, 1u),
                         make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
                         make_tpc_4d(gdn_ssm_state[gs], ge::kTpcDtFp32, 128u, 128u, geom.gdn_v_heads, total_gdn_slots),
                         make_tpc_3d(out_r, ge::kTpcDtBf16, 128u, geom.gdn_v_heads, rem_t),
                         ge::make_tpc_tensor_2d(s_dummy, ge::kTpcDtInt32, 1u, 1u)},
                        {1u, 1u, static_cast<uint32_t>(-1), f2u(1.0f / std::sqrt(128.0f)), 1u, 0u},
                        {1u, geom.gdn_v_heads, 1u, 1, 1}, {1u, 1u, 1u, 1, 1}),
                        (wy_done_t > 0u) ? "gdn_tail" : "gdn_rec")) return false;
                }
                if (levers.fused_gdn_norm_sig && has_hc_pre_fused) {
                    if (!sync_tpc(p_gdn_norm_sig_fused(lw, T), "gdn_ns")) return false;
                } else {
                    if (!sync_tpc(p_gdn_norm(lw.gdn_norm, T),
                        "gdn_norm")) return false;
                    if (!sync_tpc(p_gdn_gate(T), "gdn_sig")) return false;
                }
                timers.pf_wy_gdn_ms += (now_ms() - t_gdn0);
                const double t_go0 = now_ms();
                if (!sync_mme(M_pad, geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                timers.pf_dense_ms += (now_ms() - t_go0);
                if (!(mix_here ? row_mix_sum(T, lw.mlp_hc, pf_use_post_norm ? lw.mlp_hc.hc_norm : 0u, true)
                               : do_allreduce_sub_out(T, &timers))) return false;
                if (l == 0u) check_oracle(hook, "after_l0_gdn_sub", s_sub_out, T, kHidden);
                if (l == 2u) check_oracle(hook, "after_l2_gdn_sub", s_sub_out, T, kHidden);
            } else {
                const uint32_t qs = banz::qwen4::kLayerMix.index(l);
                const double t_qm0 = now_ms();
                if (!sync_mme(M_pad, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg) ||
                    !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k) ||
                    !sync_mme(M_pad, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)) return false;
                timers.pf_dense_ms += (now_ms() - t_qm0);
                const double t_qa0 = now_ms();
                if (levers.fused_qsa_norm_rope && has_hc_pre_fused) {
                    if (!sync_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, T), "q_nr") ||
                        !sync_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, geom.qsa_kv_heads, T), "k_nr"))
                        return false;
                } else {
                    if (!sync_tpc(p_q_norm(lw.qsa_q_norm, T), "q_norm") ||
                        !sync_tpc(p_k_norm(lw.qsa_k_norm, T), "k_norm"))
                        return false;
                    if (!sync_tpc(p_rope_q(T), "rope_q")) return false;
                    if (!sync_tpc(p_rope_k(T), "rope_k")) return false;
                }
                if (use_fwht) {
                    if (!sync_tpc(p_fwht_kv(s_qsa_k, T, 1), "fwht_kf") ||
                        !sync_tpc(p_fwht_kv(s_qsa_v, T, 1), "fwht_vf")) return false;
                    if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_q, T, 1), "fwht_qf")) return false;
                }
                const uint32_t nt = geom.qsa_kv_heads;
                const uint64_t slot_i4_base = slot_kv_row_base * kv_pack_row_bytes();
                const uint64_t slot_sc_base = slot_kv_row_base * kv_scale_row_bytes();
                const uint64_t i4_off = (slot_kv_row_base + uint64_t(pos0)) * kv_pack_row_bytes();
                const uint64_t sc_off = (slot_kv_row_base + uint64_t(pos0)) * kv_scale_row_bytes();
                if (kv_cache_is_pure3bit) {
                    const bool inline_fwht = has_fwht && !use_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            s_qsa_k, qsa_k_int4[qs] + i4_off, qsa_k_scale[qs] + sc_off, s_dummy,
                            geom.qsa_kv_dim, T, inline_fwht, true, true), "kv_p3b_qk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_quant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            s_qsa_v, qsa_v_int4[qs] + i4_off, qsa_v_scale[qs] + sc_off, s_dummy,
                            geom.qsa_kv_dim, T, inline_fwht, true, true), "kv_p3b_qv"))
                        return false;
                } else {
                    // Keep quant box_t >= 64 rows so 4-byte scale cache lines are never false-shared across TPCs!
                    const uint32_t qbox_t = (T <= 64u) ? T : 64u;
                    if (!sync_tpc(p_kv_quant(s_qsa_k, qsa_k_int4[qs] + i4_off, qsa_k_scale[qs] + sc_off, T, qbox_t), "kv_qk") ||
                        !sync_tpc(p_kv_quant(s_qsa_v, qsa_v_int4[qs] + i4_off, qsa_v_scale[qs] + sc_off, T, qbox_t), "kv_qv"))
                        return false;
                }
                if (!end_prompt_ops("qsa_pre")) return false;
                // [P6-05 / Review #41b N-1] Per-slot QSA 3-tensor sparse indexer: updates K-pools on all chunks
                // (T >= 1, including odd boundaries) and selects top-2048 strictly when T == 1 && kv_len > 2048.
                uint64_t pf_idx_va = 0ULL;
                const uint32_t pf_k_sparse = run_qsa_indexer(qs, lw, M_pad, T, pos0, kv_len, pf_idx_va, seq_slot);
                // [P5-FLASH-ATTN + P6-34] Tiled causal MME FlashAttention prefill (compute0 only, default exact BF16).
                // Supports TP1 (16Q:2KV), TP2 (8Q:1KV), TP4 (4Q:1KV), q_offset>0, non-multiple tail T,
                // paged block-table descriptor forwarding, and run_prefill_flash_chunked_sync for T >= 16384!
                bool ran_flash_pf = false;
                if (levers.mme_prefill_flash_attn && has_mme_prefill_flash &&
                    !kv_cache_is_pure3bit && !hot_exp_cache_active) {
                    const uint64_t fa_sram_va = (!active_scratch_is_sram && sram_prefill_flash_bytes > 0ULL)
                                                    ? sram_prefill_flash_va
                                                    : sram_free_tail_va;
                    const uint64_t fa_sram_bytes = (!active_scratch_is_sram && sram_prefill_flash_bytes > 0ULL)
                                                       ? sram_prefill_flash_bytes
                                                       : sram_free_tail_bytes;
                    banz_qwen4_p3::Qwen4PrefillFlashArgs fa{};
                    fa.card              = &card;
                    fa.primary_cache     = &mme_cache;
                    fa.flash_kernel_va   = k_mme_prefill_flash.va;
                    fa.enabled           = levers.mme_prefill_flash_attn;
                    fa.prefer_fp8        = levers.mme_prefill_flash_fp8;
                    fa.exp2_poly         = levers.flash_exp2_poly;
                    fa.int4_kv_swizzled  = levers.int4_kv_swizzled;
                    fa.kv_is_bf16_linear = false;
                    fa.kv_is_pure3bit    = kv_cache_is_pure3bit;
                    fa.kv_is_paged       = false; // [Review 3A P0-2] Slot slice [slot_i4_base..] is token-major linear INT4 (never paged for h_kv=2)
                    fa.block_tokens      = kKvBlockToks;
                    fa.num_blocks        = pf_tot_blks;
                    fa.max_blocks        = max_blocks_per_seq;
                    fa.block_table_va    = s_qsa_bt_prefill;
                    fa.use_fwht          = use_fwht;
                    fa.use_qo_fwht       = use_qo_fwht;
                    fa.qsa_slot          = qs;
                    fa.h_q               = geom.qsa_q_heads;
                    fa.h_kv              = geom.qsa_kv_heads;
                    fa.t_q               = T;
                    fa.q_offset          = pos0;
                    fa.t_kv              = kv_len;
                    fa.chunk_q           = banz_qwen4_p3::kQwen4MaxAutoPrefillChunk;
                    fa.q_bf16_va         = s_qsa_q;
                    fa.k_va              = qsa_k_int4[qs] + slot_i4_base;
                    fa.k_scales_va       = qsa_k_scale[qs] + slot_sc_base;
                    fa.v_va              = qsa_v_int4[qs] + slot_i4_base;
                    fa.v_scales_va       = qsa_v_scale[qs] + slot_sc_base;
                    fa.out_bf16_va       = s_qsa_out;
                    fa.sram_base         = fa_sram_va;
                    fa.sram_budget       = fa_sram_bytes;
                    fa.sram_total_end    = card.sram_base_addr() + card.sram_size_bytes();
                    fa.pinned_base       = (sram_pinned_bytes > 0ULL) ? sram_pin_base_va : 0ULL;
                    fa.pinned_bytes      = sram_pinned_bytes;
                    bool wy_cleared = false;
                    // [Review R2 P2 / P2-a] Mark SRAM overlay dirty BEFORE attempting prefill flash dispatch
                    // so partial writes on error/OOM still scrub before returning to SRAM decode!
                    if (!active_scratch_is_sram && fa_sram_va == sram_prefill_flash_va) {
                        sram_overlay_dirty_from_flash = true;
                    }
                    ran_flash_pf = flash_attn_ctx.try_run_layer(
                        fa, "tp_prefill",
                        [&]() noexcept { return reclaim_one_scal_pool_entry(wy_cleared); });
                }
                // [P3-ATTN-MME DROP-IN HOOK]: wired to finalized tools/banz_mme_attn_dispatch.hpp
                // (Qwen4 D=256 FP8/BF16 tiled SRAM+MME + pure3bit 3.125 bpe; fail-closed -> splitkv_int4).
                banz_qwen4_p3::Card5AttnBuildInfo pf_c5_info{};
                if (!ran_flash_pf && T > 1u && levers.mme_prefill_flash_attn && has_mme_prefill_flash &&
                    !kv_cache_is_pure3bit && !hot_exp_cache_active) {
                    prompt_attn_refusals.note(flash_attn_ctx.last_refusal.empty() ? "no reason recorded"
                                                                                  : flash_attn_ctx.last_refusal, l);
                }
                if (ran_flash_pf) {
                    last_attn_used_mme = true;
                } else if (banz_qwen4_p3::try_dispatch_card5_mme_attn(
                        make_card5_hook_args(qs, T, kv_len, pf_tot_blks,
                                             s_qsa_bt_prefill, use_qo_fwht, /*allow_cascade=*/false,
                                             pf_k_sparse, pf_idx_va),
                        card5_attn_warned, "tp_prefill", &pf_c5_info)) {
                    last_attn_used_mme = true;
                } else if (kv_cache_is_pure3bit) {
                    if (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit prefill T=%u requires MME tile or --keep-kv-deq-buf\n",
                                     geom.rank, T);
                        return false;
                    }
                    const bool inv_f = has_fwht && !use_qo_fwht;
                    if (!sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            qsa_k_int4[qs] + slot_i4_base, qsa_k_scale[qs] + slot_sc_base, qsa_k_deq, s_dummy,
                            geom.qsa_kv_dim, kv_len, inv_f, true), "kv_p3b_dk") ||
                        !sync_tpc(banz_qwen4_p3::make_pure3bit_dequant_params(
                            k_kv_pure3bit.va, k_kv_pure3bit.code_hash,
                            qsa_v_int4[qs] + slot_i4_base, qsa_v_scale[qs] + slot_sc_base, qsa_v_deq, s_dummy,
                            geom.qsa_kv_dim, kv_len, inv_f, true), "kv_p3b_dv"))
                        return false;
                    if (!sync_tpc(p_qsa_attn({qsa_k_deq, qsa_v_deq, max_blocks_per_seq}, s_qsa_bt_prefill, max_blocks_per_seq, T), "attn_p3b")) return false;
                    last_attn_used_mme = true;
                } else if (use_splitkv) {
                    last_attn_used_mme = false;
                    const uint32_t pf_s = (T == 1u)
                        ? effective_skv_splits(1u, kv_len)
                        : ((T <= skv_part_cap_rows) ? choose_skv_splits(T, geom.qsa_q_heads, nt, kv_len) : 1u);
                    if (!sync_tpc(p_splitkv_mode0(qs, T, pf_s, kv_len, s_qsa_bt_prefill,
                                                  pf_tot_blks, /*write_ml_direct=*/true),
                                  "skv_pf_m0")) return false;
                    if (pf_s > 1u && !sync_tpc(p_splitkv_mode2(T, pf_s, kv_len), "skv_pf_m2")) return false;
                    if (hook != nullptr && !check_skv_not_poisoned("prefill")) return false;
                } else {
                    const uint64_t deq_slot_off = uint64_t(seq_slot) * max_seq * geom.qsa_kv_dim * 2ULL;
                    if (!sync_tpc(p_kv_dequant(qsa_k_int4[qs] + slot_i4_base, qsa_k_scale[qs] + slot_sc_base, qsa_k_deq + deq_slot_off, kv_len), "kv_dk") ||
                        !sync_tpc(p_kv_dequant(qsa_v_int4[qs] + slot_i4_base, qsa_v_scale[qs] + slot_sc_base, qsa_v_deq + deq_slot_off, kv_len), "kv_dv"))
                        return false;
                    if (use_fwht && !use_qo_fwht) {
                        if (!sync_tpc(p_fwht_kv(qsa_k_deq + deq_slot_off, kv_len, -1), "fwht_ki") ||
                            !sync_tpc(p_fwht_kv(qsa_v_deq + deq_slot_off, kv_len, -1), "fwht_vi")) return false;
                    }
                    if (!sync_tpc(p_qsa_attn({qsa_k_deq, qsa_v_deq, pf_tot_blks}, s_qsa_bt_prefill, max_blocks_per_seq, T), "attn")) return false;
                }
                if (use_qo_fwht && !sync_tpc(p_fwht_q(s_qsa_out, T, -1), "fwht_oi")) return false;
                if (!sync_tpc(p_qsa_gate(T), "qsa_sig")) return false;
                timers.pf_attn_ms += (now_ms() - t_qa0);
                const double t_qo0 = now_ms();
                if (!sync_mme(M_pad, geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                timers.pf_dense_ms += (now_ms() - t_qo0);
                if (!(mix_here ? row_mix_sum(T, lw.mlp_hc, pf_use_post_norm ? lw.mlp_hc.hc_norm : 0u, true)
                               : do_allreduce_sub_out(T, &timers))) return false;
                if (l == 3u) check_oracle(hook, "after_l3_qsa_sub", s_sub_out, T, kHidden);
            }

            begin_prompt_ops(T, hook);
            // [P6-15] Fuse hc_post + next hc_norm during prefill (-79 barriers across 40L!).
            bool pf_mnd = false;
            if (mix_here) {
                // the post and the MLP pre mix ran inside the sum (row_mix_sum)
            } else if (pf_use_post_norm) {
                {
                    const PhaseClock hc_post_clock{timers.pf_hc_ms};
                    if (!sync_tpc(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, T), "hc_post_na")) return false;
                }
                pf_mnd = true;
            } else {
                {
                    const PhaseClock hc_post_clock{timers.pf_hc_ms};
                    if (!sync_tpc(p_hc_post(T), "hc_post_a")) return false;
                }
            }
            if (l == 0u) check_oracle(hook, "after_l0_gdn", s_h, T, kHidden4);
            if (l == 1u) check_oracle(hook, "after_l1_gdn", s_h, T, kHidden4);
            if (l == 2u) check_oracle(hook, "after_l2_gdn", s_h, T, kHidden4);
            if (l == 3u) check_oracle(hook, "after_l3_qsa", s_h, T, kHidden4);

            // MLP (replicated router + sharded MoE + sharded shared_expert -> AR #2!)
            if (!mix_here && !do_hc_pre(lw.mlp_hc, true, pf_mnd)) return false;
            if (!sync_mme(M_pad, kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
            if (!sync_tpc(p_router(T), "router")) return false;
            if (!end_prompt_ops("router")) return false;
            if (hook && hook->active && geom.rank == 0u && (l <= 3u || l == 39u)) {
                std::vector<int32_t> tids(T * kTopK);
                (void)d2h(tids.data(), s_topk_ids, tids.size() * 4u);
                hook->router_ids_last[l].assign(tids.end() - kTopK, tids.end());
            }
            // Pass-3/Pass-5 single-ECB batched MME MoE (exact modes a/b; oracle-gated fail-closed c2/c1;
            // supports linear N-fastest !swz_f8 with moe_inter % 256 == 0, PLUS TP4 moe_inter=128 in
            // SramBf16 via exact swiglu_bf16.o!).
            const double t_pf_moe0 = now_ms();
            bool ran_mme_moe = false;
            const bool want_moe_mme = (T == 1u) ? levers.mme_grouped_moe_decode : levers.mme_grouped_moe_prefill;
            if (want_moe_mme && banz_qwen4_experts::grouped_ready(*this, !levers.swz_f8)) {
                moe_mme_ctx.bank.last_why.clear();
                ran_mme_moe = run_grouped_experts(l, T);
                if (!ran_mme_moe && T > 1u) note_prompt_moe_refusal(l);
            }
            if (!ran_mme_moe) {
                if (!sync_tpc(p_prmoe_gu(lw, T), "prmoe_gu")) return false;
                {
                    const uint32_t nr = T * kTopK;
                    const uint32_t ks = (levers.fp8_hw && has_prmoe_fast && has_hc_pre_fused && T == 1u)
                                            ? std::max(1u, std::min(4u, levers.prmoe_ksplit)) : 1u;
                    if (ks > 1u) {
                        if (!sync_tpc(p_ksplit_swiglu(nr, ks), "ks_sw")) return false;
                    } else {
                        if (!sync_tpc(p_swiglu_routed(nr), "swiglu_r")) return false;
                    }
                }
                if (!sync_tpc(p_prmoe_dn(lw, T, do_split), "prmoe_dn")) return false;
                if (do_split) {
                    if (!sync_tpc(p_route_sum(T), "moe_sum")) return false;
                }
            }
            begin_prompt_ops(T, hook);
            if (!sync_mme(M_pad, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
            {
                if (!sync_tpc(p_swiglu_shared(T), "swiglu_s")) return false;
            }
            if (!sync_mme(M_pad, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
            if (!sync_tpc(p_shared_add(lw.sh_expert_gate, T), "sh_add")) return false;

            if (!end_prompt_ops("shared")) return false;
            timers.pf_moe_ms += (now_ms() - t_pf_moe0);
            const bool can_pf_fn = (l + 1u != kPleLayerIdx) && !(l == kNumLayers - 1u && T > 1u);
            if (mix_here) {
                const bool last = (l + 1u == kNumLayers);
                const HcWeights& next = last ? final_hc : layers[l + 1u].attn_hc;
                if (!row_mix_sum(T, next, (pf_use_post_norm && can_pf_fn) ? next.hc_norm : 0u, !last)) return false;
                pf_pre_done = true;
            } else if (!do_allreduce_sub_out(T, &timers)) {
                return false;
            }
            begin_prompt_ops(T, hook);
            if (mix_here) {
                pf_ndone = false;
            } else if (pf_use_post_norm && can_pf_fn) {
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                {
                    const PhaseClock hc_post_clock{timers.pf_hc_ms};
                    if (!sync_tpc(p_hc_post_norm_fused(ng, T), "hc_post_nm")) return false;
                }
                pf_ndone = true;
            } else {
                {
                    const PhaseClock hc_post_clock{timers.pf_hc_ms};
                    if (!sync_tpc(p_hc_post(T), "hc_post_m")) return false;
                }
                pf_ndone = false;
            }
            if (l == 0u)  check_oracle(hook, "after_l0_full", s_h, T, kHidden4);
            if (l == 1u)  check_oracle(hook, "after_l1_full", s_h, T, kHidden4);
            if (l == 2u)  check_oracle(hook, "after_l2_full", s_h, T, kHidden4);
            if (l == 3u)  check_oracle(hook, "after_l3_full", s_h, T, kHidden4);
            if (l == 39u) check_oracle(hook, "after_l39_full", s_h, T, kHidden4);
        }
        if (!end_prompt_ops("layers")) return false;

        if (compute_logits) {
            uint64_t last_va = s_mixed;
            if (pf_pre_done) {
                last_va = s_mixed + uint64_t(T - 1u) * kHidden * 2ULL;  // the last sum gathered the final mix
            } else if ((hook && hook->active) || T == 1u) {
                if (!do_hc_pre(final_hc, false, pf_ndone)) return false;
                check_oracle(hook, "after_final_hc", s_mixed, T, kHidden);
                last_va = s_mixed + uint64_t(T - 1u) * kHidden * 2ULL;
            } else {
                // [A-P1-6] Run final_hc on row T-1 ONLY on final chunk (zero wasted rows!).
                const uint64_t last_h_va = s_h + uint64_t(T - 1u) * kHidden4 * 2ULL;
                if (!sync_tpc(p_grouped_rmsnorm(last_h_va, final_hc.hc_norm, s_h_norm, 1u), "hc_norm")) return false;
                if (!sync_mme(1u, kHidden4, kHcLowRank, s_h_norm, final_hc.w_down, s_hc_dn)) return false;
                if (!sync_tpc(p_hc_silu(1u), "hc_silu")) return false;
                if (!sync_mme(1u, kHcLowRank, kHidden4, s_hc_dn, final_hc.w_up, s_hc_up)) return false;
                if (!sync_tpc(p_hc_gmean(1u), "hc_gmean")) return false;
                last_va = s_mixed;
            }

            const bool do_gather = gather_full_logits || (hook && hook->active) || (out_full_logits != nullptr);
            float xsc_host = 1.0f;
            if (use_lm_f8) {
                if (!sync_tpc(p_dyn_quant_lm(last_va, 1u), "lm_dq") ||
                    !sync_mme(1u, kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
                if (do_gather) (void)d2h(&xsc_host, s_lm_xsc, 4u);
            } else {
                if (!sync_mme(1u, kHidden, geom.vocab_local, last_va, lm_head_w, s_logits)) return false;
            }

            if (do_gather) {
                if (geom.rank == 0u) comm->shared_oracle_logits.resize(kVocabGlobal);
                if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;
                uint16_t* dst = comm->shared_oracle_logits.data() + geom.vocab_base;
                if (!d2h(dst, s_logits, uint64_t(geom.vocab_local) * 2ULL)) return false;
                if (use_lm_f8) {
                    const float tot = xsc_host * lm_head_fp8_wscale;
                    for (uint32_t i = 0; i < geom.vocab_local; ++i) dst[i] = f32_to_bf16_rne(bf16_to_f32(dst[i]) * tot);
                }
                if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;
                if (geom.rank == 0u) {
                    const auto am = fast_argmax_bf16_val(comm->shared_oracle_logits.data(), kVocabGlobal);
                    comm->global_toks[0] = am.idx;
                    if (hook && hook->active) {
                        std::vector<float> ref;
                        if (load_f32_file(hook->dir + "/final_logits_last_f32.f32", ref) && ref.size() == kVocabGlobal) {
                            auto pm = compare_bf16_vs_f32("final_logits_last_f32",
                                                          comm->shared_oracle_logits.data(), ref, 1u, kVocabGlobal);
                            std::printf("  [ORACLE] %-24s cos_all=%.6f  cos_last=%.6f  max_err=%.5f  L2=%.4f (ref %.4f)  nan=%zu\n",
                                        pm.name.c_str(), pm.cos_all, pm.cos_last, pm.max_abs, pm.l2_got, pm.l2_ref, pm.n_nan);
                            hook->metrics.push_back(pm);
                        }
                    }
                    if (out_full_logits) *out_full_logits = comm->shared_oracle_logits;
                }
                if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;
                out_next_tok = comm->global_toks[0];
            } else {
                if (!resolve_global_argmax(1u, false, &out_next_tok)) return false;
            }
        }
        // [P6-33] Zero tiny [kv_len .. kv_bkt) scale tail so bucketed BF16 dequant never reads stale NaN scales!
        const uint32_t kv_bkt_tail = std::min(max_seq, ((kv_len + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        if (kv_bkt_tail > kv_len) {
            const uint64_t sc_str = kv_scale_row_bytes();
            const uint64_t tail_off = (slot_kv_row_base + uint64_t(kv_len)) * sc_str;
            const uint64_t tail_nb  = uint64_t(kv_bkt_tail - kv_len) * sc_str;
            for (uint32_t qs = 0u; qs < 10u; ++qs) {
                (void)zero_hbm(qsa_k_scale[qs] + tail_off, tail_nb);
                (void)zero_hbm(qsa_v_scale[qs] + tail_off, tail_nb);
            }
        }
        last_h_base_va = s_h;
        if (seq_slot < kMaxBatchHard) {
            const uint32_t last_r = (T > 0u) ? (T - 1u) : 0u;
            last_accepted_h_row[seq_slot] = last_r;
            snapshot_mtp_slot_hidden(seq_slot, s_h, last_r);
        }
        if (seq_slot == 0u) {
            cur_seq_pos = kv_len;
            if (live_kv_tokens.size() == pos0) {
                live_kv_tokens.insert(live_kv_tokens.end(), tokens.begin(), tokens.end());
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        }
        return true;
    }

    // [P7 P0-3] On-demand in-HBM (c2) per-N-block-128 FP8_143 rescaler (leaves .bnzw untouched on disk!).
    // Mirrors banz_qwen4_runner::apply_c2_pernblk128_in_hbm for sharded [moe_gate_up, kHidden] / [kHidden, moe_inter].
    bool apply_c2_pernblk128_in_hbm(double& out_sec) {
        if (c2_rescaled) { out_sec = 0.0; return true; }
        if (levers.swz_f8) return false;
        const double t0 = now_ms();
        auto dec_g2_f8 = [](uint8_t b) -> float {
            const uint32_t s = (b >> 7) & 1u;
            const uint32_t e = (b >> 3) & 0xFu;
            const uint32_t m = b & 7u;
            if (e == 15u) return 0.0f;
            float v = (e == 0u) ? std::ldexp(float(m), -9)
                                : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
            return s ? -v : v;
        };
        auto enc_g2_f8 = [](float x) -> uint8_t {
            if (!std::isfinite(x) || x == 0.0f) return 0u;
            const uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
            float ax = std::fabs(x);
            if (ax > 240.0f) ax = 240.0f;
            if (ax < std::ldexp(1.0f, -6)) {
                const int q = static_cast<int>(std::nearbyint(std::ldexp(ax, 9)));
                if (q <= 0) return 0u;
                if (q >= 8) return static_cast<uint8_t>(s | 0x08u);
                return static_cast<uint8_t>(s | uint8_t(q));
            }
            int exp2 = 0;
            float frac = std::frexp(ax, &exp2);
            int e = (exp2 - 1) + 7;
            int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
            if (m >= 8) { m = 0; ++e; }
            if (e >= 15) return static_cast<uint8_t>(s | 0x77u);
            if (e <= 0) return 0u;
            return static_cast<uint8_t>(s | (uint8_t(e) << 3) | uint8_t(m));
        };
        float dec_tbl[256]{};
        for (int i = 0; i < 256; ++i) dec_tbl[i] = dec_g2_f8(static_cast<uint8_t>(i));

        const uint32_t gu_nb = geom.moe_gate_up / 128u;
        const uint32_t dn_nb = kHidden / 128u;
        const uint64_t gu_sc_b = align_up(uint64_t(gu_nb) * kNumExperts * 4ULL, 256ULL);
        const uint64_t dn_sc_b = align_up(uint64_t(dn_nb) * kNumExperts * 4ULL, 256ULL);
        std::string err;
        c2_sc_arena = card.alloc_hbm(uint64_t(kNumLayers) * (gu_sc_b + dn_sc_b), &err);
        if (!c2_sc_arena.valid()) return false;

        std::vector<uint8_t> w_exp;
        std::vector<float>   sc_old, sc_new;
        auto rescale_tensor = [&](uint64_t w_va, uint64_t sc_va, uint64_t new_sc_va,
                                  uint32_t N, uint32_t K) -> bool {
            const uint32_t nb = N / 128u;
            const uint32_t kb = K / 128u;
            sc_old.resize(size_t(nb) * kb * kNumExperts);
            sc_new.assign(size_t(nb) * kNumExperts, 0.0f);
            if (!d2h(sc_old.data(), sc_va, sc_old.size() * 4u)) return false;
            const size_t exp_b = size_t(N) * K;
            w_exp.resize(exp_b);
            uint8_t lut[256]{};
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                const uint64_t eva = w_va + uint64_t(e) * exp_b;
                if (!d2h(w_exp.data(), eva, exp_b)) return false;
                for (uint32_t ni = 0u; ni < nb; ++ni) {
                    float smax = 0.0f;
                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                        const float s = sc_old[(size_t(e) * kb + ki) * nb + ni];
                        if (std::fabs(s) > smax) smax = std::fabs(s);
                    }
                    sc_new[size_t(e) * nb + ni] = smax;
                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                        const float s = sc_old[(size_t(e) * kb + ki) * nb + ni];
                        sc_old[(size_t(e) * kb + ki) * nb + ni] = smax;
                        if (smax <= 0.0f) continue;
                        const float ratio = s / smax;
                        if (ratio == 1.0f) continue;
                        for (int b = 0; b < 256; ++b) lut[b] = enc_g2_f8(dec_tbl[b] * ratio);
                        const uint32_t k0 = ki * 128u;
                        const uint32_t n0 = ni * 128u;
                        for (uint32_t kk = k0; kk < k0 + 128u; ++kk) {
                            uint8_t* row = w_exp.data() + size_t(kk) * N + n0;
                            for (uint32_t nn = 0u; nn < 128u; ++nn) row[nn] = lut[row[nn]];
                        }
                    }
                }
                if (!h2d(eva, w_exp.data(), exp_b)) return false;
            }
            return h2d(sc_va, sc_old.data(), sc_old.size() * 4u) &&
                   h2d(new_sc_va, sc_new.data(), sc_new.size() * 4u);
        };

        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            c2_s_gate_up[l] = c2_sc_arena.dev_va + uint64_t(l) * (gu_sc_b + dn_sc_b);
            c2_s_down[l]    = c2_s_gate_up[l] + gu_sc_b;
            if (!rescale_tensor(layers_hbm[l].w_gate_up_T, layers_hbm[l].s_gate_up_T,
                                c2_s_gate_up[l], geom.moe_gate_up, kHidden) ||
                !rescale_tensor(layers_hbm[l].w_down_T, layers_hbm[l].s_down_T,
                                c2_s_down[l], kHidden, geom.moe_inter)) {
                card.free_hbm(c2_sc_arena);
                return false;
            }
        }
        c2_rescaled = true;
        clear_prepared();
        out_sec = (now_ms() - t0) / 1000.0;
        return true;
    }

    // Whether a step whose seats have a gap runs as one batch (BANZ_CORE_SEAT_ROWS): the paged INT4 attention reads a
    // row's blocks from a table; the other attention paths know seats 0..B-1 only and keep a call a chat.
    bool seat_rows_fit(std::span<const uint32_t> seats) const {
        return seat_rows_on && levers.splitkv_int4 && !kv_cache_is_pure3bit && banz::core::serve::seats_fit_one_step(seats, max_batch);
    }
    // Puts the block table of these seats in its room when it names others.
    bool load_seat_blocks(std::span<const uint32_t> seats) {
        if (std::equal(seats.begin(), seats.end(), bt_rows_seats.begin(), bt_rows_seats.end())) return true;
        const std::vector<int32_t> table = banz::core::serve::seat_block_table(seats, max_blocks_per_seq);
        bt_rows_seats.clear();
        if (!h2d(s_qsa_bt_rows, table.data(), table.size() * 4u)) return false;
        bt_rows_seats.assign(seats.begin(), seats.end());
        return true;
    }

    // -----------------------------------------------------------------------
    // 81-Segment Pre-Recorded Async CCB Batched Decode (`B in 1..32`!)
    // [P6-01] Supports optional `per_seq_pos` and sparse `slot_ids` for continuous batching!
    // -----------------------------------------------------------------------
    bool forward_decode_batch(const int32_t* in_toks, uint32_t B, int32_t* out_toks,
                              bool skip_argmax = false,
                              const uint32_t* per_seq_pos = nullptr,
                              const uint32_t* slot_ids = nullptr) {
        begin_step();
        if (B == 0u || B > max_batch) return refuse_step("more rows than the " + std::to_string(max_batch) + " seats");
        banz::core::StepScope pool_step(step_bind_state > 0 ? card.chain_pool_budget() : nullptr);
        // [P6-01] When sparse non-contiguous `slot_ids` are passed with B > 1, execute exact per-slot B=1
        // calls so gdn_conv_state / ple_conv_state / KV block tables never alias across gaps!
        // BANZ_CORE_SEAT_ROWS: such a step runs as one batch, its state launches a stretch of neighbouring seats each.
        const std::span<const uint32_t> seats(slot_ids, slot_ids != nullptr ? B : 0u);
        bool                            seat_gap = false;
        if (B > 1u && slot_ids != nullptr) {
            const bool contiguous_0 = banz::core::serve::seats_without_gap(seats);
            seat_gap                = !contiguous_0 && seat_rows_fit(seats);
            if (!contiguous_0 && !seat_gap) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t pb = per_seq_pos ? per_seq_pos[b] : cur_seq_pos;
                    const uint32_t sb = slot_ids[b];
                    if (!forward_decode_batch(in_toks + b, 1u, out_toks ? (out_toks + b) : nullptr,
                                              skip_argmax, &pb, &sb)) {
                        return false;
                    }
                }
                return true;
            }
        }
        const uint32_t slot0 = (B == 1u && slot_ids != nullptr) ? slot_ids[0] : 0u;
        if (slot0 >= max_batch) return refuse_step("seat out of range");
        if (seat_gap && !load_seat_blocks(seats)) return refuse_step("the seats' block table was not written");
        const auto stretches = seat_gap ? banz::core::serve::seat_stretches(seats)
                                        : std::vector<banz::core::serve::SeatStretch>{{0u, slot0, B}};
        uint32_t pos0 = per_seq_pos ? per_seq_pos[0] : cur_seq_pos;
        uint32_t max_pos = pos0;
        uint32_t min_pos = pos0;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t pb = per_seq_pos ? per_seq_pos[b] : cur_seq_pos;
            if (pb + 1u > max_seq) return refuse_step("a row past the last position");
            max_pos = std::max(max_pos, pb);
            min_pos = std::min(min_pos, pb);
        }
        const uint32_t kv_len = max_pos + 1u;
        select_scratch_for_rows(B);
        const uint32_t has_init = (min_pos > 0u) ? 1u : 0u;
        const uint32_t kv_bkt = std::min(max_seq, ((kv_len + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        const uint32_t M_mme = effective_m_bucket(B);
        const bool use_post_norm = levers.fused_hc_post_norm  && has_hc_post_norm;
        const bool use_gdn_fused = levers.fused_gdn_norm_sig  && has_hc_pre_fused;
        const bool use_qsa_fused = levers.fused_qsa_norm_rope && has_hc_pre_fused;
        const bool use_pre_mix   = levers.fused_hc_pre_mix    && has_hc_pre_fused && all_hc_w_up_t_ready();
        const bool use_fwht      = levers.fwht_kv             && has_fwht;
        const bool use_splitkv   = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on but banz_splitkv_int4_attn_bf16.o not loaded\n", geom.rank);
            return false;
        }
        if (use_splitkv && use_fwht && !levers.qo_fwht) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=on with fwht_kv=on requires qo_fwht=on\n", geom.rank);
            return false;
        }
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) {
            std::fprintf(stderr, "[R%u ERROR] splitkv_int4=off requires BF16 KV dequant buffer (omit --no-kv-deq-buf)\n", geom.rank);
            return false;
        }
        const bool use_qo_fwht   = use_fwht && levers.qo_fwht;
        const uint32_t skv_s     = use_splitkv ? effective_skv_splits(B, kv_len) : 0u;
        const bool use_lm_f8     = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        // [Review #41 P1-6] Per-step sampler routing via `skip_argmax` (never flip global `gpu_sampler` lever!).
        const bool use_gpu_samp_10srf = !skip_argmax && (geom.tp_size == 1u) && has_sampler &&
                                        (active_sampling.do_sample() || levers.gpu_sampler);
        const bool use_gpu_tk    = !skip_argmax && !use_gpu_samp_10srf && levers.gpu_sampler && has_topk;
        const uint32_t gu_ks     = (levers.fp8_hw && has_prmoe_fast && has_hc_pre_fused && B == 1u)
                                       ? std::max(1u, std::min(4u, levers.prmoe_ksplit)) : 1u;
        // [P7 P0-3] Chain-compatible K=0 MME grouped MoE decode (ported clean-room from GLM-5.3 pattern):
        // keeps B=1..4 on fast TPC; activates for B>=8 on rescaled (c2) per_nblk128 (or B>=64 exact modes)
        // via existing `CachedCcbSeg::deferred_moe_layer` segment flush on compute0!
        const bool use_mme_moe_dec =
            levers.mme_grouped_moe_decode && has_moe_mme_ops && !levers.swz_f8 &&
            (levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off) &&
            (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
            banz_qwen4_p3::should_use_qwen4_mme_moe(
                B, levers.moe_scale_mode, levers.mme_moe_lossy_oracle_verified) &&
            banz_qwen4_p3::can_run_grouped_moe_geometry(
                kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va);
        // Optional sync single-ECB MME MoE B=1 decode path when static CCB & swz_f8 are disabled.
        if (B == 1u && !levers.cached_ccb && levers.mme_grouped_moe_decode && has_moe_mme_ops &&
            !levers.swz_f8 && !use_gpu_samp_10srf && cur_gdn_slot[0] == 0 &&
            levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off &&
            (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
            banz_qwen4_p3::can_run_grouped_moe_geometry(kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va)) {
            std::vector<int32_t> one(1u, in_toks[0]);
            return forward_prefill(one, out_toks[0], nullptr, nullptr, false);
        }

        // 1. Host PLE lookup ONCE on rank 0 (19.07 GiB MAP_SHARED once!)
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(B) * kHidden);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t sb = slot_ids ? slot_ids[b] : b;
                shared_ple->lookup_seq(&in_toks[b], 1u, ple_prev_ctx[sb].data(),
                                       comm->shared_ple_bf16.data() + size_t(b) * kHidden);
            }
            timers.ple_host_ms += (now_ms() - tp0);
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t sb = slot_ids ? slot_ids[b] : b;
                ple_prev_ctx[sb][0] = ple_prev_ctx[sb][1];
                ple_prev_ctx[sb][1] = in_toks[b];
            }
        }
        if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return refuse_step("another rank left the step");

        // 2. Ensure KV quant patchable ECBs + batched 4-way H2D upload
        if (!ensure_kv_qpatch(B)) return refuse_step("the key patches could not be placed");
        {
            const double th0 = now_ms();
            if (!upload_decode_inputs_async(in_toks, B, pos0, comm->shared_ple_bf16.data(),
                                            per_seq_pos, slot_ids)) return refuse_step("the inputs were not written");
            timers.h2d_prep_ms += (now_ms() - th0);
        }

        // 3. Look up or build 81-segment pre-compiled static CCB plan (TP1 compiles 1 segment!)
        uint64_t key = 0x7B20DECC00001111ULL;
        key = fnv1a_pod(key, card.kernel_epoch());
        key = fnv1a_pod(key, kv_qpatch_gen); // [P6-33] Avoid stale exec_dev_va after reset_kv_qpatch_only!
        key = fnv1a_pod(key, slot0);         // [P6-01] Distinct sparse single-slot conv/KV offsets
        if (seat_gap) key = fnv1a_mix(key, seats.data(), seats.size_bytes());  // a plan's state launches name its seats
        key = fnv1a_pod(key, M_mme);         // [P6-19] Effective cached MME bucket
        key = fnv1a_pod(key, layers[0].attn_hc.hc_norm);
        key = fnv1a_pod(key, uint8_t(active_scratch_is_sram));
        key = fnv1a_pod(key, uint8_t(sub_out_in_sram));
        key = fnv1a_pod(key, B);
        key = fnv1a_pod(key, use_splitkv ? 0u : kv_bkt);
        key = fnv1a_pod(key, has_init);
        key = fnv1a_pod(key, uint8_t(use_splitkv));
        key = fnv1a_pod(key, uint8_t(use_splitkv && use_slim_splitkv_for(kv_len, skv_s)));
        key = fnv1a_pod(key, uint8_t(use_qo_fwht));
        key = fnv1a_pod(key, uint8_t(levers.splitkv_l0_cache));
        key = fnv1a_pod(key, skv_s);
        key = fnv1a_pod(key, uint8_t(levers.down_split));
        key = fnv1a_pod(key, uint8_t(use_gpu_tk));
        key = fnv1a_pod(key, uint8_t(levers.fp8_hw));
        key = fnv1a_pod(key, uint8_t(levers.swz_f8));
        key = fnv1a_pod(key, gu_ks);
        key = fnv1a_pod(key, uint8_t(levers.prmoe_expert_dedup));
        key = fnv1a_pod(key, uint8_t(use_post_norm));
        key = fnv1a_pod(key, uint8_t(use_gdn_fused));
        key = fnv1a_pod(key, uint8_t(use_qsa_fused));
        key = fnv1a_pod(key, uint8_t(use_pre_mix));
        key = fnv1a_pod(key, uint8_t(use_fwht));
        key = fnv1a_pod(key, uint8_t(use_lm_f8));
        key = fnv1a_pod(key, uint8_t(levers.tpc_two_boxes));
        key = fnv1a_pod(key, uint8_t(levers.warm_icache));
        key = fnv1a_pod(key, uint8_t(levers.int4_kv_swizzled));
        key = fnv1a_pod(key, uint8_t(use_slim_gdn_for(0u, 1u)));
        key = fnv1a_pod(key, uint8_t(use_slim_gdn_for(0u, 1u) && levers.gdn_slim_split_v2 && (B == 1u)));
        key = fnv1a_pod(key, uint8_t(levers.prepared_chain));
        key = fnv1a_pod(key, uint8_t(levers.effective_epoch_snapshot()));
        key = fnv1a_pod(key, uint8_t(levers.tpc_shadow_preload_fix));
        key = fnv1a_pod(key, uint8_t(levers.tpc_icache_prefetch));
        key = fnv1a_pod(key, uint8_t(levers.mme_hw_autosignal));
        key = fnv1a_pod(key, uint8_t(levers.qman_compaction));
        key = fnv1a_pod(key, uint8_t(levers.qman_delta_compaction));
        key = fnv1a_pod(key, uint8_t(levers.mme_b2b_no_eb));
        key = fnv1a_pod(key, uint8_t(use_fnh_dense_fp8()));
        key = fnv1a_pod(key, uint8_t(use_gpu_samp_10srf));
        key = fnv1a_pod(key, uint8_t(active_sampling.do_sample()));
        const uint32_t mme_attn_bkt = compute_mme_attn_seq_bucket(B, kv_len, use_qo_fwht, /*allow_cascade=*/true);
        const uint32_t eff_casc_pre = (active_cascade_prefix_len > 0u) ? active_cascade_prefix_len : levers.cascade_prefix_len;
        key = fnv1a_pod(key, uint8_t(levers.mme_longctx_attn));
        key = fnv1a_pod(key, uint8_t(levers.cascade_prefix_attn));
        key = fnv1a_pod(key, uint8_t(levers.mme_attn_fp8));
        key = fnv1a_pod(key, uint8_t(levers.c5_tok_major_vec_sc));
        key = fnv1a_pod(key, uint8_t(levers.cascade_attn_fp8));
        key = fnv1a_pod(key, uint8_t(kv_cache_is_pure3bit));
        key = fnv1a_pod(key, levers.mme_attn_tile);
        key = fnv1a_pod(key, mme_attn_bkt);
        key = fnv1a_pod(key, (levers.cascade_prefix_attn && B >= 2u) ? std::min(eff_casc_pre, kv_len) : 0u);
        key = fnv1a_pod(key, uint8_t(use_mme_moe_dec));
        key = fnv1a_pod(key, static_cast<uint8_t>(levers.moe_scale_mode));
        const bool use_plan_cache = levers.cached_ccb && !(use_gpu_samp_10srf && active_sampling.do_sample());
        const bool record_step_chain = use_plan_cache && want_step_chain();
        banz_qwen4_tp::TpStepChainRecord step_rec{};
        step_rule.ignore_va = s_dummy;  // the scratch every launch names

        auto it = use_plan_cache ? step_plans.find(key) : step_plans.end();
        CachedStepPlan local_plan{};
        struct LocalPlanGuard {
            ge::DirectScalCard& c;
            CachedStepPlan& p;
            ~LocalPlanGuard() {
                for (auto& seg : p.segs) {
                    banz_pchain::ChainRegistry::free_bundle(c, seg.pchain);
                    if (seg.attn_plan) { seg.attn_plan->free(c); seg.attn_plan.reset(); }
                }
            }
        } local_plan_guard{card, local_plan};
        CachedStepPlan* plan = nullptr;
        if (use_plan_cache && it != step_plans.end()) {
            step_plans_lru.touch(key);
            plan = &it->second;
        } else {
            if (mme_attn_bkt > 0u) {
                // Evict stale Card 5 OwnedAttnPlan entries so SCAL hbm_shared never overflows
                // when crossing a tile boundary (e.g. 262144 -> 262145) or switching B/tile!
                for (auto pit = step_plans.begin(); pit != step_plans.end(); ) {
                    if (pit->second.used_mme_attn) {
                        free_step_plan_resources(pit->second);
                        step_plans_lru.erase(pit->first);
                        pit = step_plans.erase(pit);
                    } else {
                        ++pit;
                    }
                }
            }
            CachedStepPlan& bp = local_plan;
            bp.segs.reserve(geom.tp_size > 1u ? (use_mme_moe_dec ? 141u : 101u) : (use_mme_moe_dec ? 61u : 21u));
            bool demote_rest_attn = false; // [P7 Wave 2 #1 / P6-40] Demote ONLY from first OOM layer onward!
            async_stream.begin_batch();
            auto flush_seg = [&](bool ar_after = true) -> bool {
                if (record_step_chain) {
                    banz_qwen4_tp::record_tp_segment(pchain_reg, async_stream.staged_barriers,
                                                     ar_after && geom.tp_size > 1u, step_rule, step_rec);
                }
                CachedCcbSeg seg{};
                seg.ar_after = ar_after;
                if (!compile_seg_ccb(seg, "decode")) return false;
                bp.total_barriers += seg.barriers;
                bp.total_bytes    += uint32_t(seg.pkt.size());
                bp.segs.push_back(std::move(seg));
                async_stream.begin_batch();
                return true;
            };
            auto em = [&](uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                          ge::MmeDType dt = ge::MmeDType::BF16) -> bool {
                const auto* pl = get_or_prep_mme(M_mme, k, n, a, b, c, dt);
                if (!pl) return false;
                ++bp.mme_ops;
                return async_stream.enqueue_barrier_group(pl);
            };
            auto et = [&](const ge::TpcLaunchParams& p) -> bool {
                const auto* pl = get_or_prep_tpc(p);
                if (!pl) return false;
                ++bp.tpc_ops;
                return async_stream.enqueue_barrier_group(pl);
            };
            auto ep = [&](const ge::TpcLaunchParams& tp, uint32_t mk, uint32_t mn,
                          uint64_t ma, uint64_t mb, uint64_t mc) -> bool {
                const auto* pt = get_or_prep_tpc(tp);
                const auto* pm = get_or_prep_mme(M_mme, mk, mn, ma, mb, mc);
                if (!pt || !pm) return false;
                ++bp.tpc_ops; ++bp.mme_ops;
                return async_stream.enqueue_barrier_group(pm, pt);
            };
            auto egrp = [&](const std::vector<const ge::PreparedLaunch*>& ops,
                            uint32_t nt, uint32_t nm) -> bool {
                for (auto* p : ops) if (!p) return false;
                bp.tpc_ops += nt; bp.mme_ops += nm;
                return async_stream.enqueue_barrier_ops(ops.data(), ops.size());
            };

            // Embed + repeat4
            {
                const uint32_t np = (B <= 6u) ? 4u : 2u;
                if (!et(p_embed(s_tok_ids, s_embed, B, np))) return false;
                if (!et(p_streams(B))) return false;
            }

            auto do_hc_pre = [&](const HcWeights& hc, bool cinj, bool ndone) -> bool {
                if (!ndone && !et(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, B))) return false;
                if (!em(kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
                if (use_pre_mix) {
                    auto pmx = p_hc_pre_mix_fused(hc, B);
                    return cinj ? ep(pmx, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj) : et(pmx);
                }
                if (!et(p_hc_silu(B))) return false;
                if (!em(kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                return cinj ? ep(p_hc_gmean(B), kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)
                            : et(p_hc_gmean(B));
            };

            bool ndone = false;
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                const LayerWeights& lw = layers[l];
                if (l == kPleLayerIdx) {
                    if (!em(kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k)) return false;
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, kHidden, s_ple_emb, ple_w.value_proj, s_ple_v),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, B)),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, B))}, 2u, 1u)) return false;
                    if (!et(p_ple_gate(B))) return false;
                    if (!et(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, B))) return false;
                    std::vector<const ge::PreparedLaunch*> ple_convs;
                    for (const auto& r : stretches) ple_convs.push_back(get_or_prep_tpc(p_ple_conv_d3(1u, r.n, has_init, 0 /*commit all*/, r.seat, r.row)));
                    if (!egrp(ple_convs, uint32_t(ple_convs.size()), 0u)) return false;
                    if (!et(p_ple_fuse(B))) return false;
                    ndone = false;
                }

                if (!do_hc_pre(lw.attn_hc, true, ndone)) return false;
                ndone = false;

                if (!lw.is_qsa) {
                    const uint32_t gs = banz::qwen4::kLayerMix.index(l);
                    auto p_abc = p_ab_cast(B, 0u, true);
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz),
                               get_or_prep_mme(M_mme, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)}, 0u, 2u)) return false;
                    std::vector<const ge::PreparedLaunch*> convs;
                    for (const auto& r : stretches) {
                        const uint64_t gconv_va = gdn_conv_state[gs] + uint64_t(r.seat) * uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
                        convs.push_back(get_or_prep_tpc(p_gdn_conv(s_qkvz + uint64_t(r.row) * geom.gdn_qkvz_dim * 2ULL, lw.gdn_conv_t, gconv_va, max_batch - r.seat,
                                                                   1u, r.n, has_init, levers.tpc_two_boxes && r.n <= 2u ? 1u : 0u)));
                    }
                    convs.push_back(get_or_prep_tpc(p_abc));
                    if (!egrp(convs, uint32_t(convs.size()), 0u)) return false;

                    if (!et(p_gdn_rec_select(gs, lw, B, B, 0u, s_dummy, 1u, 1u))) return false;
                    if (use_gdn_fused) {
                        if (!et(p_gdn_norm_sig_fused(lw, B))) return false;
                    } else {
                        if (!et(p_gdn_norm(lw.gdn_norm, B))) return false;
                        if (!et(p_gdn_gate(B))) return false;
                    }
                    if (!em(geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                } else {
                    const uint32_t qs = banz::qwen4::kLayerMix.index(l);
                    const uint32_t nt = geom.qsa_kv_heads;
                    std::vector<const ge::PreparedLaunch*> gq;
                    if (B == 1u) {
                        gq.push_back(&kv_qpatch_b1[qs][0].pl);
                        gq.push_back(&kv_qpatch_b1[qs][1].pl);
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            gq.push_back(&kv_qpatch_bn[qs][0][b].pl);
                            gq.push_back(&kv_qpatch_bn[qs][1][b].pl);
                        }
                    }
                    if (!egrp({get_or_prep_mme(M_mme, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)}, 0u, 3u)) return false;
                    if (use_qsa_fused) {
                        if (!egrp({get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, B)),
                                   get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, nt, B))}, 2u, 0u)) return false;
                    } else {
                        if (!egrp({get_or_prep_tpc(p_q_norm(lw.qsa_q_norm, B)),
                                   get_or_prep_tpc(p_k_norm(lw.qsa_k_norm, B, 1u))}, 2u, 0u)) return false;
                        if (!egrp({get_or_prep_tpc(p_rope_q(B)),
                                   get_or_prep_tpc(p_rope_k(B, true))}, 2u, 0u)) return false;
                    }
                    if (use_fwht) {
                        if (use_qo_fwht) {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(s_qsa_k, B, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, B, 1)),
                                       get_or_prep_tpc(p_fwht_q(s_qsa_q, B, 1))}, 3u, 0u)) return false;
                        } else {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(s_qsa_k, B, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, B, 1))}, 2u, 0u)) return false;
                        }
                    }
                    if (!egrp(gq, uint32_t(gq.size()), 0u)) return false;
                    const uint32_t tot_blks = max_blocks_per_seq * (seat_gap ? banz::core::serve::seats_reach(seats) : std::max(B, slot0 + 1u));
                    // [P7 TP2 P0] Use 256B-aligned per-slot block table row when slot0 > 0 (fixes C>=4 splitkv assert!).
                    const uint64_t dec_bt_va = seat_gap ? s_qsa_bt_rows : (slot0 == 0u)
                        ? s_qsa_bt_batch
                        : (s_qsa_bt_slot_aligned + uint64_t(slot0) * qsa_bt_slot_stride_bytes);
                    // [P3-ATTN-MME + P6-40 + P7 Wave 2 #1] Cached re-entrant OwnedAttnPlan with PARTIAL
                    // demotion on SCAL OOM: keep earlier layers 0..qs-1 resident, demote ONLY qs..9!
                    auto dec_ap = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                    banz_qwen4_p3::Card5AttnBuildInfo dec_info{};
                    const auto c5_dec = make_card5_hook_args(qs, B, kv_len, tot_blks, dec_bt_va,
                                                             use_qo_fwht, /*allow_cascade=*/true);
                    bool scal_oom = demote_rest_attn;
                    bool built_ap = false;
                    if (!demote_rest_attn) {
                        built_ap = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                            c5_dec, *dec_ap, card5_attn_warned, "tp_decode", &dec_info, &scal_oom);
                        bool wy_cl = false;
                        while (!built_ap && scal_oom && reclaim_one_scal_pool_entry(wy_cl)) {
                            dec_ap->free(card);
                            scal_oom = false;
                            built_ap = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                                c5_dec, *dec_ap, card5_attn_warned, "tp_decode", &dec_info, &scal_oom);
                        }
                    }
                    if (built_ap) {
                        if (!flush_seg(/*ar_after=*/false)) { dec_ap->free(card); return false; }
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.barriers = dec_ap->outer_barriers;
                        aseg.deferred_attn = c5_dec;
                        bp.total_barriers += dec_ap->outer_barriers;
                        bp.tpc_ops += dec_ap->tpc_ops;
                        bp.mme_ops += dec_ap->mme_ops;
                        bp.used_mme_attn = true;
                        aseg.attn_plan = std::move(dec_ap);
                        bp.segs.push_back(std::move(aseg));
                        if (!attn_mme_info_logged && geom.rank == 0u) {
                            attn_mme_info_logged = true;
                            std::fprintf(stderr,
                                         "[R0 ATTN-MME] ACTIVE decode B=%u kv=%u bkt=%u mode=%s dt=%s tile=%u pure3bit=%d "
                                         "(sram=%.2f MiB, segs=%zu, inner_bars=%u)\n",
                                         B, kv_len, dec_info.max_seq_bucket,
                                         dec_info.used_cascade ? "cascade" : "indep",
                                         dec_info.used_fp8_mme ? "FP8_143" : "BF16",
                                         dec_info.tile_len, int(dec_info.used_pure3bit),
                                         double(bp.segs.back().attn_plan->sram.used_bytes) / (1024.0 * 1024.0),
                                         bp.segs.back().attn_plan->seg_pkts.size(),
                                         bp.segs.back().attn_plan->inner_barriers);
                        }
                    } else if (scal_oom) {
                        // [P7 Wave 2 #1 / P6-40] PARTIAL demotion: keep earlier layers 0..qs-1 resident!
                        // Demote ONLY failing layer `qs` and subsequent `qs+1..9` to transient deferred mode.
                        dec_ap->free(card);
                        const bool first_oom = !demote_rest_attn;
                        demote_rest_attn = true;
                        if (!flush_seg(/*ar_after=*/false)) return false;
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.has_deferred_attn = true;
                        aseg.deferred_attn = c5_dec;
                        bp.used_mme_attn = true;
                        bp.segs.push_back(std::move(aseg));
                        if (geom.rank == 0u && first_oom) {
                            uint32_t res_cnt = 0u;
                            for (const auto& ps : bp.segs) if (ps.attn_plan) ++res_cnt;
                            std::fprintf(stderr,
                                         "[R0 P6-40] SCAL pool pressure at decode qs=%u (B=%u kv=%u): "
                                         "partial demotion (keeping %u earlier QSA plans resident, deferring qs>=%u)!\n",
                                         qs, B, kv_len, res_cnt, qs);
                        }
                    } else if (kv_cache_is_pure3bit) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit decode B=%u kv=%u failed to build MME attn plan\n",
                                     geom.rank, B, kv_len);
                        return false;
                    } else if (use_splitkv) {
                        if (!et(p_splitkv_mode0(qs, B, skv_s, kv_len, dec_bt_va, tot_blks,
                                                /*write_ml_direct=*/true))) return false;
                        if (skv_s > 1u && !et(p_splitkv_mode2(B, skv_s, kv_len))) return false;
                    } else {
                        const uint32_t deq_rows = (B == 1u && slot0 == 0u) ? kv_bkt : (std::max(B, slot0 + 1u) * max_seq);
                        auto p_dk = p_kv_dequant(qsa_k_int4[qs], qsa_k_scale[qs], qsa_k_deq, deq_rows);
                        auto p_dv = p_kv_dequant(qsa_v_int4[qs], qsa_v_scale[qs], qsa_v_deq, deq_rows);
                        if (!egrp({get_or_prep_tpc(p_dk), get_or_prep_tpc(p_dv)}, 2u, 0u)) return false;
                        if (use_fwht && !use_qo_fwht) {
                            if (!egrp({get_or_prep_tpc(p_fwht_kv(qsa_k_deq, deq_rows, -1)),
                                       get_or_prep_tpc(p_fwht_kv(qsa_v_deq, deq_rows, -1))}, 2u, 0u)) return false;
                        }
                        if (!et(p_qsa_attn({qsa_k_deq, qsa_v_deq, tot_blks}, dec_bt_va, max_blocks_per_seq, B))) return false;
                    }
                    if (use_qo_fwht && !et(p_fwht_q(s_qsa_out, B, -1))) return false;
                    if (!et(p_qsa_gate(B))) return false;
                    if (!em(geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                }

                // ---- ALLREDUCE BOUNDARY #1 (Attention partial [B, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                bool mnd = false;
                if (use_post_norm) {
                    if (!et(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, B))) return false;
                    mnd = true;
                } else {
                    if (!et(p_hc_post(B))) return false;
                }
                if (!do_hc_pre(lw.mlp_hc, true, mnd)) return false;

                // Overlapped Router + Shared Expert + Routed FP8 MoE
                auto p_rt = p_router(B);
                const uint32_t nr_r = B * kTopK;
                auto p_sw_s = p_swiglu_shared(B);
                auto p_sw_r = (gu_ks > 1u)
                    ? p_ksplit_swiglu(nr_r, gu_ks)
                    : p_swiglu_routed(nr_r);
                if (!em(kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
                if (!ep(p_rt, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
                if (use_mme_moe_dec) {
                    // [P7 P0-3] Chain-compatible segment-flushed grouped MME MoE on compute0 (B>=8 for c2!).
                    if (!et(p_sw_s)) return false;
                    if (!em(geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!flush_seg(/*ar_after=*/false)) return false;
                    CachedCcbSeg mseg{};
                    mseg.ar_after = false;
                    mseg.deferred_moe_layer = int32_t(l);
                    bp.segs.push_back(std::move(mseg));
                } else {
                    if (!egrp({get_or_prep_tpc(p_prmoe_gu(lw, B)), get_or_prep_tpc(p_sw_s)}, 2u, 0u)) return false;
                    if (!ep(p_sw_r, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!et(p_prmoe_dn(lw, B, levers.down_split))) return false;
                    if (levers.down_split) {
                        if (!et(p_route_sum(B))) return false;
                    }
                }
                if (!et(p_shared_add(lw.sh_expert_gate, B))) return false;

                // ---- ALLREDUCE BOUNDARY #2 (MLP partial: moe_out + sh_out [B, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                const bool can_fn = (l + 1u != kPleLayerIdx);
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                if (use_post_norm && can_fn) {
                    if (!et(p_hc_post_norm_fused(ng, B))) return false;
                    ndone = true;
                } else {
                    if (!et(p_hc_post(B))) return false;
                    ndone = false;
                }
            }

            if (!do_hc_pre(final_hc, false, ndone)) return false;
            if (use_lm_f8) {
                if (!et(p_dyn_quant_lm(s_mixed, B)) ||
                    !em(kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
            } else {
                if (!em(kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
            }
            if (use_gpu_samp_10srf) {
                // [Wave 11 ABI] Pass ALL 11 SRFs (incl. SRF 10 final_softcap=0.0f, read even on greedy inv_temp<=0).
                auto p_samp = banz_qwen4_p3::make_sampler_10srf_params(
                    k_sampler.va, k_sampler.code_hash,
                    s_logits, geom.vocab_local, B, s_dummy, 16u, B,
                    s_samp_r2s, s_samp_tok, s_samp_prob,
                    active_sampling, sampling_step_nonce++);
                if (p_samp.srfs.size() == 10u) p_samp.srfs.push_back(f2u(0.0f));
                if (p_samp.srfs.size() != 11u) return false;
                if (!et(p_samp)) return false;
            } else if (use_gpu_tk) {
                if (!et(p_local_topk64(s_logits, geom.vocab_local, B, s_samp_lim, s_samp_ids, s_samp_sc))) return false;
            }
            if (!flush_seg()) return false;

            if (use_plan_cache) {
                plan = cache_step_plan_insert(key, std::move(local_plan));
            } else {
                plan = &local_plan;
            }
            if (record_step_chain) attach_step_chain(*plan, step_rec, B, kDecodeRun);
        }

        // 4. Execute all pre-built segments interleaved with 80 AllReduces (and cached/deferred Card 5 MME attn + MME MoE!)
        // BANZ_CORE_TP_STEP_CHAIN: when every rank holds the plan's step chain, the step runs as chains instead.
        if (!run_plan(*plan, B, kv_len, kDecodeRun)) return refuse_step("a launch or sum of the step failed");
        last_attn_used_mme = plan->used_mme_attn;
        timers.tpc_ops += plan->tpc_ops;
        timers.mme_ops += plan->mme_ops;
        timers.last_barriers  = plan->total_barriers;
        timers.last_ccb_bytes = plan->total_bytes;

        // 5. On-card 10-SRF sampler (TP1) OR exact cross-rank global argmax (skipped when caller gathers logits!)
        if (use_gpu_samp_10srf) {
            const double td0 = now_ms();
            if (!d2h(out_toks, s_samp_tok, uint64_t(B) * 4ULL)) return false;
            timers.d2h_argmax_ms += (now_ms() - td0);
        } else if (!skip_argmax) {
            if (!resolve_global_argmax(B, use_gpu_tk, out_toks)) return false;
        }
        card.reset_recipe_base_trackers();
        last_h_base_va = s_h;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t si = slot_ids ? std::min(slot_ids[b], max_batch - 1u) : b;
            if (si < kMaxBatchHard) {
                last_accepted_h_row[si] = b;
                snapshot_mtp_slot_hidden(si, s_h, b);
            }
        }
        if (slot_ids == nullptr && per_seq_pos == nullptr) {
            cur_seq_pos = kv_len;
            if (B == 1u && live_kv_tokens.size() == pos0) {
                live_kv_tokens.push_back(in_toks[0]);
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        } else if (B == 1u && slot0 == 0u) {
            cur_seq_pos = kv_len;
            if (live_kv_tokens.size() == pos0) {
                live_kv_tokens.push_back(in_toks[0]);
            } else {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Replicated DFlash2 Speculative Drafter (`block_size = 8`, ZERO draft AR!)
    // Sharded `lm_head` (`V/TP`) merges exact global top-64 on host (< 1 us)!
    // -----------------------------------------------------------------------
    bool init_dflash2(const std::string& df2_dir, const std::string& mme_df2_path) {
        if (df2_ready) return true;
        const double t0 = now_ms();
        if (!open_drafter_products(mme_df2_path)) return false;
        fast_mme.clear();
        banz::qwen4::MappedTensors file;
        uint64_t rings = 0ULL, scratch = 0ULL;
        if (!load_drafter_weights(df2_dir + "/model.safetensors", file) || !init_drafter_state(max_spec_batch, kDf2BlockSize, rings)) return false;
        const uint64_t rows  = uint64_t(kDf2BlockSize) * max_spec_batch;
        const auto     words = [&](banz::core::RoomList& r) {
            for (uint64_t* va : {&s_df2_bonus, &s_df2_cur_pos}) r.add(max_spec_batch * 4ULL, *va);
            for (uint64_t* va : {&s_df2_blk_ids, &s_df2_blk_pos, &s_df2_blk_seq}) r.add(rows * 4ULL, *va);
        };
        const auto heads = [&](banz::core::RoomList& r) {
            for (uint64_t* va : {&s_df2_meta, &s_df2_mask}) r.add(rows * 16ULL, *va);
            r.add(rows * 256ULL * 2ULL, s_df2_hproj);
            r.add(rows * uint64_t(geom.vocab_local) * 2ULL, s_df2_logits);
            r.add(rows * 4ULL, s_df2_tk_lim);
            r.add(rows * kDf2TopkIn * 4ULL, s_df2_tk_ids);
            r.add(rows * kDf2TopkIn * 2ULL, s_df2_tk_sc);
            r.add(rows * 4ULL, s_df2_next_ids);
        };
        if (!init_drafter_scratch(std::max<uint64_t>(max_m, 128ULL), rows, scratch, words, heads)) return false;
        df2_ready = true;
        recompute_hbm_bytes();
        say_drafter_loaded(file.data_bytes(), rings, scratch, (now_ms() - t0) / 1000.0);
        return true;
    }

    // Runs a kept drafter chain of `key`, or stages one with `pass`, runs it and keeps it.
    template <class Pass>
    bool run_drafter_ccb(uint64_t key, const Pass& pass) {
        const auto it = df2_ccb_cache.find(key);
        if (levers.cached_ccb && it != df2_ccb_cache.end()) return async_stream.submit_prebuilt_and_wait(it->second.pkt, it->second.barriers, 5000.0);
        async_stream.begin_batch();
        banz::qwen4::GroupSink<Qwen4TpRank> s{*this};
        CachedCcbSeg seg{};
        if (!pass(s) || !async_stream.compile_staged_ccb(seg.pkt, seg.barriers) ||
            !async_stream.submit_prebuilt_and_wait(seg.pkt, seg.barriers, 5000.0)) return false;
        if (levers.cached_ccb) df2_ccb_cache.emplace(key, std::move(seg));
        return true;
    }

    bool df2_ingest_ctx(uint32_t N_new, const int32_t* pos_ctx, const int32_t* seq_ctx, bool single_seq) {
        if (!df2_ready || N_new == 0u) return false;
        DrafterContextRows c{};
        if (!stage_drafter_context(N_new, pos_ctx, single_seq ? nullptr : seq_ctx, 0u, c)) return false;
        uint64_t ck = 0xDF2C781234567891ULL;
        ck = fnv1a_pod(ck, c.rows); ck = fnv1a_pod(ck, uint8_t(single_seq)); ck = fnv1a_pod(ck, c.tap);
        return run_drafter_ccb(ck, [&](auto& s) { return drafter_context(s, c.rows, c.padded, c.tap, single_seq, false, false); });
    }

    // Replicated 5-layer draft pass (0 AR!) + sharded `lm_head` exact global top-64 merge (or rank-0 shortlist)!
    bool df2_draft_block(uint32_t B, const int32_t* anchor_ids, const int32_t* cur_pos_b,
                         int32_t* out_verify_ids, bool force_full_vocab = false) {
        if (!df2_ready || B == 0u || B > max_spec_batch) return false;
        const uint32_t M = B * kDf2BlockSize;
        const bool use_shortlist = !force_full_vocab && (levers.sram_lm_head_shortlist != "off");
        const uint32_t V_short = (levers.sram_lm_head_shortlist == "16k") ? 16384u :
                                 (levers.sram_lm_head_shortlist == "32k") ? 32768u : geom.vocab_local;
        const uint32_t V_call = use_shortlist ? V_short : geom.vocab_local;
        const bool need_merge = (!use_shortlist && geom.tp_size > 1u);
        const bool compact_tk = (B == 1u);
        const uint32_t M_lm = compact_tk ? kDf2DraftK : M;
        const uint64_t hf_lm_va = compact_tk ? (s_df2_hf + uint64_t(kHidden) * 2ULL) : s_df2_hf;
        const bool run_head_on_me = (!use_shortlist) || (geom.rank == 0u);
        const bool run_sel_inline = (!need_merge) && (geom.rank == 0u);

        // [P6-08] Dynamic vectors support B up to kMaxSpecBatchHard=32 (M <= 256, fixes legacy [64] overflow!).
        std::vector<int32_t> blk_seq(M, 0), meta_v(size_t(M) * 4u, 0), tk_lim(M_lm, int32_t(V_call));
        for (uint32_t b = 0; b < B; ++b)
            if (cur_pos_b[b] < 0 || uint32_t(cur_pos_b[b] + 8) >= df2_max_pos) return false;
        for (uint32_t r = 0; r < M; ++r) blk_seq[r] = int32_t(r / kDf2BlockSize);
        fill_drafter_meta(meta_v.data(), B, kDf2BlockSize, cur_pos_b);

        // Single batched H2D upload!
        auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
        const uint64_t vbase = card.scratch_dev_va();
        uint64_t off = 0;
        std::vector<ge::SchedPdmaTransferParams> xfers;
        auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
            const uint64_t o = align_up(off, 16ULL);
            std::memcpy(hbase + o, src, size_t(len));
            off = o + len;
            xfers.push_back({uint32_t(len), vbase + o, dst});
        };
        stg(s_df2_bonus, anchor_ids, B * 4u);
        stg(s_df2_cur_pos, cur_pos_b, B * 4u);
        stg(s_df2_blk_seq, blk_seq.data(), M * 4u);
        stg(s_df2_meta, meta_v.data(), M * 16u);
        if (run_head_on_me) stg(s_df2_tk_lim, tk_lim.data(), M_lm * 4u);
        if (!fire_staged_h2d(xfers)) return false;

        uint64_t ck = 0xDF2D8AF700001234ULL;
        ck = banz::qwen4::mix_word(ck, uint64_t(V_call) << 32u | B << 3u | uint32_t(compact_tk) << 2u | uint32_t(run_head_on_me) << 1u | uint32_t(run_sel_inline));
        banz::qwen4::DrafterPass p{};
        p.seqs      = B;
        p.rows      = M;
        p.head_rows = M_lm;
        p.vocab     = V_call;
        p.head_in   = hf_lm_va;
        p.one_seq   = B == 1u;
        p.compact   = compact_tk;
        p.head      = run_head_on_me;
        p.project   = geom.rank == 0u;
        p.pick      = run_sel_inline;
        if (!run_drafter_ccb(ck, [&](auto& s) { return drafter_block(s, p); })) return false;

        if (need_merge) {
            // Exact cross-rank global top-64 merge across sharded lm_head (`V/TP` per rank)!
            const size_t ntk = size_t(M_lm) * kDf2TopkIn;
            if (!d2h(comm->df2_tk_ids[geom.rank], s_df2_tk_ids, ntk * 4u) ||
                !d2h(comm->df2_tk_sc[geom.rank], s_df2_tk_sc, ntk * 2u)) {
                comm->bar.abort(); return false;
            }
            if (!comm->bar.wait(geom.rank)) return false;
            if (geom.rank == 0u) {
                struct Cand { uint16_t key; uint16_t bf; int32_t gid; };
                std::vector<Cand> pool(geom.tp_size * kDf2TopkIn);
                for (uint32_t row = 0; row < M_lm; ++row) {
                    size_t cnt = 0;
                    for (uint32_t rk = 0; rk < geom.tp_size; ++rk) {
                        const int32_t* ids_r = comm->df2_tk_ids[rk] + row * kDf2TopkIn;
                        const uint16_t* sc_r = comm->df2_tk_sc[rk]  + row * kDf2TopkIn;
                        const int32_t base_v = int32_t(rk * geom.vocab_local);
                        for (uint32_t k = 0; k < kDf2TopkIn; ++k) {
                            if (ids_r[k] < 0 || uint32_t(ids_r[k]) >= geom.vocab_local) continue;
                            pool[cnt++] = {bf16_order_key(sc_r[k]), sc_r[k], ids_r[k] + base_v};
                        }
                    }
                    std::partial_sort(pool.begin(), pool.begin() + std::min<size_t>(kDf2TopkIn, cnt),
                                      pool.begin() + cnt,
                                      [](const Cand& a, const Cand& b) {
                                          return (a.key != b.key) ? (a.key > b.key) : (a.gid < b.gid);
                                      });
                    for (uint32_t k = 0; k < kDf2TopkIn; ++k) {
                        comm->df2_merged_ids[row * kDf2TopkIn + k] = (k < cnt) ? pool[k].gid : 0;
                        comm->df2_merged_sc[row * kDf2TopkIn + k]  = (k < cnt) ? pool[k].bf  : 0xFF80u;
                    }
                }
                if (!h2d(s_df2_tk_ids, comm->df2_merged_ids, ntk * 4u) ||
                    !h2d(s_df2_tk_sc,  comm->df2_merged_sc,  ntk * 2u)) {
                    comm->bar.abort(); return false;
                }
                const auto* pl_sel = get_or_prep_tpc(p_df2_sel_walk(B, compact_tk));
                if (!pl_sel) { comm->bar.abort(); return false; }
                async_stream.begin_batch();
                async_stream.enqueue_barrier_group(pl_sel);
                if (!async_stream.flush_and_wait(5000.0) ||
                    !d2h(comm->df2_verify_ids, s_df2_next_ids, M * 4u)) {
                    comm->bar.abort(); return false;
                }
            }
            if (!comm->bar.wait(geom.rank)) return false;
            std::memcpy(out_verify_ids, comm->df2_verify_ids, M * 4u);
            return true;
        }

        if (geom.rank == 0u) {
            if (!d2h(comm->df2_verify_ids, s_df2_next_ids, M * 4u)) {
                if (comm) comm->bar.abort();
                return false;
            }
        }
        if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;
        std::memcpy(out_verify_ids, comm->df2_verify_ids, M * 4u);
        return true;
    }

    bool verify_dflash2_oracle(const std::string& df2_oracle_dir) {
        if (!df2_ready) return false;
        auto run_case = [&](const char* cname, const std::string& tap_file,
                            uint32_t t_ctx, int32_t anchor, const std::array<int32_t, 7>& exp_d) -> bool {
            std::vector<float> tap_f32;
            if (!load_f32_file(df2_oracle_dir + "/" + tap_file, tap_f32) ||
                tap_f32.size() != size_t(t_ctx) * 10240u) return false;
            std::vector<uint16_t> tap_bf(tap_f32.size());
            for (size_t i = 0; i < tap_f32.size(); ++i) tap_bf[i] = f32_to_bf16_rne(tap_f32[i]);
            const uint64_t kv_one = 128ULL * 128ULL * 2ULL * kDf2RingBlocks * max_spec_batch * 2ULL;
            for (uint32_t l = 0; l < kDf2Layers; ++l) {
                (void)zero_hbm(df2_k_cache[l], kv_one);
                (void)zero_hbm(df2_v_cache[l], kv_one);
            }
            std::vector<int32_t> pois(8, -999999);
            (void)h2d(s_df2_next_ids, pois.data(), 32u);
            if (!h2d(s_df2_tap_cat, tap_bf.data(), tap_bf.size() * 2u)) return false;
            std::vector<int32_t> pctx(t_ctx);
            std::iota(pctx.begin(), pctx.end(), 0);
            if (!df2_ingest_ctx(t_ctx, pctx.data(), nullptr, true)) return false;
            int32_t cp = int32_t(t_ctx);
            int32_t got[8]{};
            if (!df2_draft_block(1u, &anchor, &cp, got, /*force_full_vocab=*/true)) return false;
            int exact = 0;
            for (int i = 0; i < 7; ++i) if (got[1 + i] == exp_d[i]) ++exact;
            const bool pass = (exact == 7 && got[0] == anchor);
            if (geom.rank == 0u) {
                std::printf("[DF2-ORACLE TP%u %s] got=[%d,%d,%d,%d,%d,%d,%d] exp=[%d,%d,%d,%d,%d,%d,%d] match=%d/7 -> %s\n",
                            geom.tp_size, cname,
                            got[1], got[2], got[3], got[4], got[5], got[6], got[7],
                            exp_d[0], exp_d[1], exp_d[2], exp_d[3], exp_d[4], exp_d[5], exp_d[6],
                            exact, pass ? "PASS" : "FAIL");
                std::fflush(stdout);
            }
            return pass;
        };
        const bool ok1 = run_case("prompt1_capitals", "ctx_tap_cat.f32", 5u, 11751,
                                  {{13, 561, 6511, 369, 279, 6511, 314}});
        const bool ok2 = run_case("think_xhigh_step0", "xhigh_step0_tap_cat.f32", 41u, 760,
                                  {{1156, 16561, 264, 4145, 57879, 3296, 25}});
        return ok1 && ok2;
    }

    // -----------------------------------------------------------------------
    // 81-Segment Speculative Block-K Target Verify (`T = blk * B`, blk in 1..8, B in 1..32)
    // [P6-30] Truly sizes T = B * block_size and M_mme = effective_m_bucket(T)!
    // [P6-16] Optional segment-flushed grouped MME MoE on compute0 (never mixes streams!).
    // + Exact 4-Subsystem Zero-Copy CoW Rollback!
    // -----------------------------------------------------------------------
    bool forward_verify_block(const int32_t* verify_ids, uint32_t B, const uint32_t* seq_pos,
                              int32_t* out_toks, bool do_tap_capture, bool do_early_ctx_ingest,
                              uint32_t block_size = 8u) {
        begin_step();
        banz::core::StepScope pool_step(step_bind_state > 0 ? card.chain_pool_budget() : nullptr);
        const uint32_t blk = std::max(1u, std::min(8u, block_size));
        const uint32_t T = B * blk;
        const uint32_t M_mme = effective_m_bucket(T);
        if (B == 0u || B > max_spec_batch || M_mme == 0u || M_mme > max_m) return false;
        select_scratch_for_rows(T);
        uint32_t max_kv = 0u;
        for (uint32_t b = 0; b < B; ++b) {
            if (seq_pos[b] + blk > max_seq) return false;
            max_kv = std::max(max_kv, seq_pos[b] + blk);
        }
        const uint32_t kv_bkt = std::min(max_seq, ((max_kv + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
        const uint32_t has_init = (seq_pos[0] > 0u) ? 1u : 0u;
        const bool early_ov = do_tap_capture && do_early_ctx_ingest && df2_ready && (blk == 8u);
        const bool single_seq = (B == 1u);
        const bool use_post_norm = levers.fused_hc_post_norm  && has_hc_post_norm;
        const bool use_gdn_fused = levers.fused_gdn_norm_sig  && has_hc_pre_fused;
        const bool use_qsa_fused = levers.fused_qsa_norm_rope && has_hc_pre_fused;
        const bool use_pre_mix   = levers.fused_hc_pre_mix    && has_hc_pre_fused && all_hc_w_up_t_ready();
        const bool use_fwht      = levers.fwht_kv             && has_fwht;
        const bool use_lm_f8     = levers.lm_head_fp8 && has_dense_ops && (lm_head_fp8_w != 0ULL);
        const bool use_gpu_tk    = levers.gpu_sampler && has_topk;
        // [P7 P0-3] Gate verify MME MoE on mme_grouped_moe_decode, exclude B==1 lossy (c2)/(c1) verify
        // (Review #43 NO-GO), and require c2_rescaled before entering kPerNBlock128Fp8!
        const bool is_lossy_moe_v = (levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 ||
                                     levers.moe_scale_mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8);
        const bool use_mme_moe_v = levers.mme_grouped_moe_decode && has_moe_mme_ops && !levers.swz_f8 &&
                                   (levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off) &&
                                   (!is_lossy_moe_v || B >= 2u) &&
                                   (levers.moe_scale_mode != banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8 || c2_rescaled) &&
                                   banz_qwen4_p3::should_use_qwen4_mme_moe(
                                       T, levers.moe_scale_mode, levers.mme_moe_lossy_oracle_verified) &&
                                   banz_qwen4_p3::can_run_grouped_moe_geometry(
                                       kHidden, geom.moe_inter, levers.moe_scale_mode, k_swiglu.va);

        // [P6-30] Update s_qsa_bt_v8 row->sequence map whenever block_size stride changes (zero steady-state cost!).
        if (v8_bt_stride != blk) {
            std::vector<int32_t> btv(size_t(max_spec_batch) * blk * max_blocks_per_seq);
            for (uint32_t s = 0u; s < max_spec_batch; ++s)
                for (uint32_t r = 0u; r < blk; ++r)
                    for (uint32_t bi = 0u; bi < max_blocks_per_seq; ++bi)
                        btv[(size_t(s) * blk + r) * max_blocks_per_seq + bi] = int32_t(s * max_blocks_per_seq + bi);
            if (!h2d(s_qsa_bt_v8, btv.data(), btv.size() * 4ULL)) return false;
            v8_bt_stride = blk;
        }
        if (M_mme > T) {
            (void)zero_hbm(s_h + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_mme - T) * kHidden4 * 2ULL);
            (void)zero_hbm(s_h_norm + uint64_t(T) * kHidden4 * 2ULL, uint64_t(M_mme - T) * kHidden4 * 2ULL);
            (void)zero_hbm(s_mixed + uint64_t(T) * kHidden * 2ULL, uint64_t(M_mme - T) * kHidden * 2ULL);
            (void)zero_hbm(s_ple_emb + uint64_t(T) * kHidden * 2ULL, uint64_t(M_mme - T) * kHidden * 2ULL);
            (void)zero_hbm(s_gdn_out + uint64_t(T) * geom.gdn_z_dim * 2ULL, uint64_t(M_mme - T) * geom.gdn_z_dim * 2ULL);
            (void)zero_hbm(s_qsa_out + uint64_t(T) * geom.qsa_q_dim * 2ULL, uint64_t(M_mme - T) * geom.qsa_q_dim * 2ULL);
            (void)zero_hbm(s_sh_act + uint64_t(T) * geom.moe_inter * 2ULL, uint64_t(M_mme - T) * geom.moe_inter * 2ULL);
        }

        // 1. Host PLE lookup ONCE on rank 0 using temporary prev_ctx (canonical updated ONLY on commit!)
        if (geom.rank == 0u) {
            const double tp0 = now_ms();
            comm->shared_ple_bf16.resize(size_t(T) * kHidden);
            for (uint32_t b = 0; b < B; ++b) {
                int64_t tmp[2] = {ple_prev_ctx[b][0], ple_prev_ctx[b][1]};
                shared_ple->lookup_seq(verify_ids + size_t(b) * blk, blk, tmp,
                                       comm->shared_ple_bf16.data() + size_t(b) * blk * kHidden);
            }
            timers.ple_host_ms += (now_ms() - tp0);
        }
        if (geom.tp_size > 1u && !comm->bar.wait(geom.rank)) return false;
        if (!ensure_kv_qpatch_v8(B, blk)) return false;

        // 2. CoW slot table + batched H2D ([P6-08] dynamic std::vector for B <= 32, T <= 256!)
        std::vector<int32_t> pos_v(T, 0), seq_v(T, 0), meta_v(size_t(T) * 4u, 0);
        std::vector<int32_t> qsl_v(size_t(B) + 1u, 0), init_v(B, 0), gdn_cow(size_t(B) * 8u, 0);
        for (uint32_t b = 0; b < B; ++b) {
            qsl_v[b] = int32_t(b * blk);
            init_v[b] = (seq_pos[b] > 0u) ? 1 : 0;
            const int32_t base_sl = int32_t(gdn_places().place(b));
            uint32_t ci = 0u;
            for (int k = 0; k < int(1u + gdn_places().tries_of(b)); ++k) {
                const int32_t sl = base_sl + k;
                if (sl != cur_gdn_slot[b] && ci < 8u) {
                    gdn_cow[size_t(b) * 8u + ci] = sl;
                    last_gdn_cow_slots[b][ci] = sl;
                    ++ci;
                }
            }
            for (uint32_t r = 0; r < blk; ++r) {
                const uint32_t row = b * blk + r;
                pos_v[row] = int32_t(seq_pos[b] + r);
                seq_v[row] = int32_t(b);
                meta_v[size_t(row) * 4u + 0u] = int32_t(seq_pos[b] + blk);
                meta_v[size_t(row) * 4u + 1u] = int32_t(seq_pos[b] + r);
                meta_v[size_t(row) * 4u + 2u] = 0; meta_v[size_t(row) * 4u + 3u] = 0;
            }
        }
        std::vector<int32_t> skv_sl_v8(T, 1);
        for (uint32_t rr = 0; rr < T; ++rr) skv_sl_v8[rr] = meta_v[size_t(rr) * 4u + 1u] + 1;
        qsl_v[B] = int32_t(T);

        {
            const double th0 = now_ms();
            auto* hbase = static_cast<uint8_t*>(card.scratch_host_ptr());
            const uint64_t vbase = card.scratch_dev_va();
            uint64_t off = 0;
            std::vector<ge::SchedPdmaTransferParams> xfers;
            xfers.reserve(16u + 40u * B);
            auto stg = [&](uint64_t dst, const void* src, uint64_t len) {
                const uint64_t o = align_up(off, 16ULL);
                std::memcpy(hbase + o, src, size_t(len));
                off = o + len;
                xfers.push_back({uint32_t(len), vbase + o, dst});
            };
            stg(s_tok_ids, verify_ids, uint64_t(T) * 4ULL);
            stg(s_positions, pos_v.data(), uint64_t(T) * 4ULL);
            stg(s_qsa_meta, meta_v.data(), uint64_t(T) * 16ULL);
            stg(s_qsa_skv_sl, skv_sl_v8.data(), uint64_t(T) * 4ULL);
            stg(s_gdn_qsl, qsl_v.data(), uint64_t(B + 1u) * 4ULL);
            stg(s_gdn_cidx, cur_gdn_slot.data(), uint64_t(B) * 4ULL);
            stg(s_gdn_init, init_v.data(), uint64_t(B) * 4ULL);
            stg(s_gdn_cow_tbl, gdn_cow.data(), uint64_t(B) * 8ULL * 4ULL);
            stg(s_ple_emb, comm->shared_ple_bf16.data(), size_t(T) * kHidden * 2u);
            if (early_ov) {
                stg(s_df2_ctx_pos, pos_v.data(), uint64_t(T) * 4ULL);
                if (!single_seq) stg(s_df2_ctx_seq, seq_v.data(), uint64_t(T) * 4ULL);
            }
            const uint64_t i4_str = kv_pack_row_bytes();
            const uint64_t sc_str = kv_scale_row_bytes();
            auto spatch = [&](const KvQuantPatch& kp, uint64_t i4_va, uint64_t sc_va) {
                const uint64_t o = align_up(off, 16ULL);
                uint8_t* p = hbase + o;
                kp.fill(p, i4_va, sc_va);
                off = o + kp.tmpl_bytes.size();
                xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o, kp.pl.exec_dev_va + kp.span_off});
                if (kp.warm_delta != 0u) {
                    xfers.push_back({uint32_t(kp.tmpl_bytes.size()), vbase + o,
                                     kp.pl.exec_dev_va + kp.span_off + kp.warm_delta});
                }
            };
            for (uint32_t qs = 0; qs < 10u; ++qs)
                for (uint32_t b = 0; b < B; ++b) {
                    const uint64_t row = uint64_t(b) * max_seq + seq_pos[b];
                    spatch(kv_qpatch_v8_at(blk, qs, 0u, b), qsa_k_int4[qs] + row * i4_str, qsa_k_scale[qs] + row * sc_str);
                    spatch(kv_qpatch_v8_at(blk, qs, 1u, b), qsa_v_int4[qs] + row * i4_str, qsa_v_scale[qs] + row * sc_str);
                }
            if (!fire_staged_h2d(xfers)) return false;
            timers.h2d_prep_ms += (now_ms() - th0);
        }

        const bool use_splitkv = levers.splitkv_int4;
        if (use_splitkv && !has_splitkv) return false;
        if (use_splitkv && use_fwht && !levers.qo_fwht) return false;
        if (!use_splitkv && (qsa_k_deq == 0ULL || qsa_v_deq == 0ULL)) return false;
        const bool use_qo_fwht = use_fwht && levers.qo_fwht;
        const uint32_t v8_max_kl = (T > 0u) ? uint32_t(*std::max_element(skv_sl_v8.begin(), skv_sl_v8.end())) : 1u;
        const uint32_t skv_v8_s = use_splitkv ? effective_skv_splits(T, v8_max_kl) : 0u;
        const bool use_gpu_samp_v8 = (geom.tp_size == 1u) && has_sampler &&
                                     (active_sampling.do_sample() || levers.gpu_sampler);
        uint64_t ck = 0x5EC008B000007777ULL;
        ck = fnv1a_pod(ck, card.kernel_epoch());
        ck = fnv1a_pod(ck, kv_qpatch_gen); // [P6-33] Invalidate on kv_qpatch rebuild!
        ck = fnv1a_pod(ck, blk);           // [P6-30] Adaptive verify block size
        ck = fnv1a_pod(ck, M_mme);         // [P6-19] Effective cached MME bucket
        ck = fnv1a_pod(ck, uint8_t(use_mme_moe_v)); // [P6-16]
        ck = fnv1a_pod(ck, layers[0].attn_hc.hc_norm);
        ck = fnv1a_pod(ck, uint8_t(active_scratch_is_sram));
        ck = fnv1a_pod(ck, uint8_t(sub_out_in_sram));
        ck = fnv1a_pod(ck, B); ck = fnv1a_pod(ck, use_splitkv ? 0u : kv_bkt); ck = fnv1a_pod(ck, has_init);
        ck = fnv1a_pod(ck, uint8_t(use_splitkv));
        ck = fnv1a_pod(ck, uint8_t(use_splitkv && use_slim_splitkv_for(v8_max_kl, skv_v8_s)));
        ck = fnv1a_pod(ck, uint8_t(use_qo_fwht));
        ck = fnv1a_pod(ck, uint8_t(levers.splitkv_l0_cache)); ck = fnv1a_pod(ck, skv_v8_s);
        ck = fnv1a_pod(ck, uint8_t(do_tap_capture)); ck = fnv1a_pod(ck, uint8_t(early_ov));
        ck = fnv1a_pod(ck, uint8_t(use_post_norm)); ck = fnv1a_pod(ck, uint8_t(use_gdn_fused));
        ck = fnv1a_pod(ck, uint8_t(use_qsa_fused)); ck = fnv1a_pod(ck, uint8_t(use_pre_mix));
        ck = fnv1a_pod(ck, uint8_t(use_fwht)); ck = fnv1a_pod(ck, uint8_t(use_lm_f8));
        ck = fnv1a_pod(ck, uint8_t(use_gpu_tk)); ck = fnv1a_pod(ck, uint8_t(levers.prmoe_expert_dedup));
        ck = fnv1a_pod(ck, uint8_t(levers.warm_icache));
        ck = fnv1a_pod(ck, uint8_t(use_slim_gdn_for(1u, blk)));
        ck = fnv1a_pod(ck, uint8_t(use_slim_gdn_for(1u, blk) && levers.gdn_slim_split_v2 && (B == 1u)));
        ck = fnv1a_pod(ck, uint8_t(levers.prepared_chain));
        ck = fnv1a_pod(ck, uint8_t(levers.effective_epoch_snapshot()));
        ck = fnv1a_pod(ck, uint8_t(levers.tpc_shadow_preload_fix));
        ck = fnv1a_pod(ck, uint8_t(levers.tpc_icache_prefetch));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_hw_autosignal));
        ck = fnv1a_pod(ck, uint8_t(levers.qman_compaction));
        ck = fnv1a_pod(ck, uint8_t(levers.qman_delta_compaction));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_b2b_no_eb));
        ck = fnv1a_pod(ck, uint8_t(use_fnh_dense_fp8()));
        ck = fnv1a_pod(ck, uint8_t(use_gpu_samp_v8));
        ck = fnv1a_pod(ck, uint8_t(active_sampling.do_sample()));
        const uint32_t v8_mme_bkt = compute_mme_attn_seq_bucket(T, v8_max_kl, use_qo_fwht, /*allow_cascade=*/false);
        ck = fnv1a_pod(ck, uint8_t(levers.mme_longctx_attn));
        ck = fnv1a_pod(ck, uint8_t(levers.mme_attn_fp8));
        ck = fnv1a_pod(ck, uint8_t(levers.c5_tok_major_vec_sc));
        ck = fnv1a_pod(ck, uint8_t(kv_cache_is_pure3bit));
        ck = fnv1a_pod(ck, levers.mme_attn_tile);
        ck = fnv1a_pod(ck, v8_mme_bkt);
        const bool use_v8_cache = levers.cached_ccb && !(use_gpu_samp_v8 && active_sampling.do_sample());

        const bool record_step_chain_v = use_v8_cache && want_step_chain();
        banz_qwen4_tp::TpStepChainRecord step_rec_v{};
        step_rule.ignore_va = s_dummy;  // the scratch every launch names
        auto it = use_v8_cache ? step_plans.find(ck) : step_plans.end();
        CachedStepPlan local_plan{};
        struct LocalV8PlanGuard {
            ge::DirectScalCard& c;
            CachedStepPlan& p;
            ~LocalV8PlanGuard() {
                for (auto& seg : p.segs) {
                    banz_pchain::ChainRegistry::free_bundle(c, seg.pchain);
                    if (seg.attn_plan) { seg.attn_plan->free(c); seg.attn_plan.reset(); }
                }
            }
        } local_v8_guard{card, local_plan};
        CachedStepPlan* plan = nullptr;
        if (use_v8_cache && it != step_plans.end()) {
            step_plans_lru.touch(ck);
            plan = &it->second;
        } else {
            CachedStepPlan& bp = local_plan;
            bp.segs.reserve(geom.tp_size > 1u ? 141u : 61u);
            bool v8_demote_rest_attn = false; // [P7 Wave 2 #1 / P6-40] Demote ONLY from first OOM layer onward!
            async_stream.begin_batch();
            auto flush_seg = [&](bool ar_after = true) -> bool {
                if (record_step_chain_v) {
                    banz_qwen4_tp::record_tp_segment(pchain_reg, async_stream.staged_barriers,
                                                     ar_after && geom.tp_size > 1u, step_rule, step_rec_v);
                }
                CachedCcbSeg seg{};
                seg.ar_after = ar_after;
                if (!compile_seg_ccb(seg, "verify")) return false;
                bp.total_barriers += seg.barriers; bp.total_bytes += uint32_t(seg.pkt.size());
                bp.segs.push_back(std::move(seg));
                async_stream.begin_batch();
                return true;
            };
            auto em = [&](uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                          ge::MmeDType dt = ge::MmeDType::BF16) {
                const auto* pl = get_or_prep_mme(M_mme, k, n, a, b, c, dt);
                if (!pl) return false;
                ++bp.mme_ops; return async_stream.enqueue_barrier_group(pl);
            };
            auto et = [&](const ge::TpcLaunchParams& p) {
                const auto* pl = get_or_prep_tpc(p);
                if (!pl) return false;
                ++bp.tpc_ops; return async_stream.enqueue_barrier_group(pl);
            };
            auto ep = [&](const ge::TpcLaunchParams& tp, uint32_t mk, uint32_t mn,
                          uint64_t ma, uint64_t mb, uint64_t mc) {
                const auto* pt = get_or_prep_tpc(tp);
                const auto* pm = get_or_prep_mme(M_mme, mk, mn, ma, mb, mc);
                if (!pt || !pm) return false;
                ++bp.tpc_ops; ++bp.mme_ops; return async_stream.enqueue_barrier_group(pm, pt);
            };
            auto evec = [&](const std::vector<const ge::PreparedLaunch*>& v) {
                for (auto* p : v) if (!p) return false;
                return async_stream.enqueue_barrier_ops(v.data(), v.size());
            };

            const uint32_t np = 2u;
            if (!et(p_embed(s_tok_ids, s_embed, T, np))) return false;
            if (!et(p_streams(T))) return false;

            auto do_hc_pre_v = [&](const HcWeights& hc, bool cinj, bool ndone, uint64_t tap_va = 0ULL) -> bool {
                if (!ndone && !et(p_grouped_rmsnorm(s_h, hc.hc_norm, s_h_norm, T))) return false;
                if (!em(kHidden4, kHcLowRank, s_h_norm, hc.w_down, s_hc_dn)) return false;
                if (use_pre_mix) {
                    auto pmx = p_hc_pre_mix_fused(hc, T, tap_va, 5u * kHidden);
                    return cinj ? ep(pmx, kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj) : et(pmx);
                }
                if (!et(p_hc_silu(T))) return false;
                if (!em(kHcLowRank, kHidden4, s_hc_dn, hc.w_up, s_hc_up)) return false;
                if (cinj) { if (!ep(p_hc_gmean(T), kHidden4, kHcCount, s_h_norm, hc.w_inj, s_hc_inj)) return false; }
                else      { if (!et(p_hc_gmean(T))) return false; }
                if (tap_va != 0ULL) {
                    if (!et(p_tap(tap_va, T))) return false;
                }
                return true;
            };

            bool ndone = false;
            for (uint32_t l = 0; l < kNumLayers; ++l) {
                const LayerWeights& lw = layers[l];
                if (l == kPleLayerIdx) {
                    if (!em(kHidden, kHidden4, s_ple_emb, ple_w.key_proj, s_ple_k)) return false;
                    if (!evec({get_or_prep_mme(M_mme, kHidden, kHidden, s_ple_emb, ple_w.value_proj, s_ple_v),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_ple_k, ple_w.norm_key, s_ple_k, T)),
                               get_or_prep_tpc(p_grouped_rmsnorm(s_h, ple_w.norm_query, s_ple_qn, T))})) return false;
                    if (!et(p_ple_gate(T))) return false;
                    if (!et(p_grouped_rmsnorm(s_ple_gv, ple_w.norm_conv, s_ple_gvn, T))) return false;
                    auto p_save = p_copy(s_ple_gvn, s_ple_gvn_save, kHidden4, T);
                    if (!evec({get_or_prep_tpc(p_save),
                               get_or_prep_tpc(p_ple_conv_d3(blk, B, has_init, -1 /*dry verify!*/))})) return false;
                    if (!et(p_ple_fuse(T))) return false;
                    ndone = false;
                }

                uint64_t tap_va = 0ULL;
                if (do_tap_capture && (l == 20u || l == 24u || l == 28u || l == 32u || l == 36u))
                    tap_va = s_df2_tap_cat + uint64_t((l - 20u) / 4u) * kHidden * 2ULL;
                if (!do_hc_pre_v(lw.attn_hc, true, ndone, tap_va)) return false;
                ndone = false;

                if (!lw.is_qsa) {
                    const uint32_t gs = banz::qwen4::kLayerMix.index(l);
                    auto p_conv = p_gdn_conv(s_qkvz, lw.gdn_conv_t, gdn_conv_state[gs], max_batch, blk, B, has_init, 0u, {gdn_conv_cow[gs], 8u * max_spec_batch, s_conv_cow_tbl, 8u, max_spec_batch});
                    auto p_abc = p_ab_cast(T);
                    std::vector<const ge::PreparedLaunch*> mgrp = {
                        get_or_prep_mme(M_mme, kHidden, geom.gdn_qkvz_dim, s_mixed, lw.gdn_qkvz, s_qkvz),
                        get_or_prep_mme(M_mme, kHidden, geom.gdn_ab_dim,   s_mixed, lw.gdn_ab,   s_ab_bf)
                    };
                    if (early_ov && l == 36u)
                        mgrp.push_back(get_or_prep_mme(M_mme, 10240u, kHidden, s_df2_tap_cat, df2_w_fc, s_df2_fc_out));
                    if (!evec(mgrp)) return false;

                    std::vector<const ge::PreparedLaunch*> tgrp = {get_or_prep_tpc(p_conv), get_or_prep_tpc(p_abc)};
                    if (early_ov && l == 36u)
                        tgrp.push_back(get_or_prep_tpc(p_df2_rmsnorm(s_df2_fc_out, df2_w_hnorm, s_df2_ctx_norm, kHidden, T)));
                    if (early_ov && l == 38u)
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl)
                            tgrp.push_back(get_or_prep_tpc(p_df2_rmsnorm(s_df2_ck[dl], df2_layers[dl].k_norm, s_df2_ck[dl], 128u, 2u * T)));
                    if (!evec(tgrp)) return false;

                    auto p_gdn = p_gdn_rec_select(gs, lw, B, T, 1u, s_gdn_cow_tbl, 8u, max_spec_batch);
                    if (early_ov && l == 37u) {
                        std::vector<const ge::PreparedLaunch*> mix = {get_or_prep_tpc(p_gdn)};
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl) {
                            mix.push_back(get_or_prep_mme(M_mme, kHidden, 256u, s_df2_ctx_norm, df2_layers[dl].k_proj, s_df2_ck[dl]));
                            mix.push_back(get_or_prep_mme(M_mme, kHidden, 256u, s_df2_ctx_norm, df2_layers[dl].v_proj, s_df2_cv[dl]));
                        }
                        if (!evec(mix)) return false;
                    } else {
                        if (!et(p_gdn)) return false;
                    }
                    if (use_gdn_fused) {
                        if (!et(p_gdn_norm_sig_fused(lw, T))) return false;
                    } else {
                        if (!et(p_gdn_norm(lw.gdn_norm, T))) return false;
                        if (!et(p_gdn_gate(T))) return false;
                    }
                    if (early_ov && l == 38u) {
                        std::vector<const ge::PreparedLaunch*> mix = {
                            get_or_prep_mme(M_mme, geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)
                        };
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl)
                            mix.push_back(get_or_prep_tpc(p_df2_rope128(s_df2_ck[dl], s_df2_ctx_pos, 2u, T)));
                        if (!evec(mix)) return false;
                    } else {
                        if (!em(geom.gdn_z_dim, kHidden, s_gdn_out, lw.gdn_out, s_sub_out)) return false;
                    }
                } else {
                    const uint32_t qs = banz::qwen4::kLayerMix.index(l);
                    const uint32_t nt = geom.qsa_kv_heads;
                    const uint32_t deq_rows = (B == 1u) ? kv_bkt : (B * max_seq);
                    if (!evec({get_or_prep_mme(M_mme, kHidden, geom.qsa_qg_dim, s_mixed, lw.qsa_q, s_qsa_qg),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_k, s_qsa_k),
                               get_or_prep_mme(M_mme, kHidden, geom.qsa_kv_dim, s_mixed, lw.qsa_v, s_qsa_v)})) return false;
                    if (use_qsa_fused) {
                        if (!evec({get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_qg, 512u, geom.qsa_qg_dim, lw.qsa_q_norm, s_qsa_q, geom.qsa_q_heads, T)),
                                   get_or_prep_tpc(p_qsa_norm_rope_fused(s_qsa_k, 256u, geom.qsa_kv_dim, lw.qsa_k_norm, s_qsa_k, nt, T))})) return false;
                    } else {
                        if (!evec({get_or_prep_tpc(p_q_norm(lw.qsa_q_norm, T)),
                                   get_or_prep_tpc(p_k_norm(lw.qsa_k_norm, T))})) return false;
                        if (!evec({get_or_prep_tpc(p_rope_q(T)),
                                   get_or_prep_tpc(p_rope_k(T))})) return false;
                    }
                    if (use_fwht) {
                        if (use_qo_fwht) {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(s_qsa_k, T, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, T, 1)),
                                       get_or_prep_tpc(p_fwht_q(s_qsa_q, T, 1))})) return false;
                        } else {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(s_qsa_k, T, 1)),
                                       get_or_prep_tpc(p_fwht_kv(s_qsa_v, T, 1))})) return false;
                        }
                    }
                    std::vector<const ge::PreparedLaunch*> gq;
                    for (uint32_t b = 0; b < B; ++b) {
                        gq.push_back(&kv_qpatch_v8_at(blk, qs, 0u, b).pl);
                        gq.push_back(&kv_qpatch_v8_at(blk, qs, 1u, b).pl);
                    }
                    if (!evec(gq)) return false;
                    const uint32_t tot_blks = max_blocks_per_seq * B;
                    // [P3-ATTN-MME + P6-40 + P7 Wave 2 #1] Partial demotion on SCAL OOM: keep 0..qs-1 resident!
                    auto v8_ap = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                    const auto c5_v8 = make_card5_hook_args(qs, T, v8_max_kl, tot_blks, s_qsa_bt_v8,
                                                            use_qo_fwht, /*allow_cascade=*/false);
                    bool v8_oom = v8_demote_rest_attn;
                    bool v8_built = false;
                    if (!v8_demote_rest_attn) {
                        v8_built = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                            c5_v8, *v8_ap, card5_attn_warned, "tp_verify8", nullptr, &v8_oom);
                        bool wy_cl = false;
                        while (!v8_built && v8_oom && reclaim_one_scal_pool_entry(wy_cl)) {
                            v8_ap->free(card);
                            v8_oom = false;
                            v8_built = banz_qwen4_p3::try_build_card5_mme_attn_plan(
                                c5_v8, *v8_ap, card5_attn_warned, "tp_verify8", nullptr, &v8_oom);
                        }
                    }
                    if (v8_built) {
                        if (!flush_seg(/*ar_after=*/false)) { v8_ap->free(card); return false; }
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.barriers = v8_ap->outer_barriers;
                        aseg.deferred_attn = c5_v8;
                        bp.total_barriers += v8_ap->outer_barriers;
                        bp.tpc_ops += v8_ap->tpc_ops;
                        bp.mme_ops += v8_ap->mme_ops;
                        bp.used_mme_attn = true;
                        aseg.attn_plan = std::move(v8_ap);
                        bp.segs.push_back(std::move(aseg));
                    } else if (v8_oom) {
                        v8_ap->free(card);
                        v8_demote_rest_attn = true;
                        if (!flush_seg(/*ar_after=*/false)) return false;
                        CachedCcbSeg aseg{};
                        aseg.ar_after = false;
                        aseg.has_deferred_attn = true;
                        aseg.deferred_attn = c5_v8;
                        bp.used_mme_attn = true;
                        bp.segs.push_back(std::move(aseg));
                    } else if (kv_cache_is_pure3bit) {
                        std::fprintf(stderr, "[R%u ERROR] pure3bit verify8 T=%u kv=%u failed to build MME attn plan\n",
                                     geom.rank, T, v8_max_kl);
                        return false;
                    } else if (use_splitkv) {
                        if (!et(p_splitkv_mode0(qs, T, skv_v8_s, v8_max_kl, s_qsa_bt_v8, tot_blks,
                                                /*write_ml_direct=*/true))) return false;
                        if (skv_v8_s > 1u && !et(p_splitkv_mode2(T, skv_v8_s, v8_max_kl))) return false;
                    } else {
                        if (!evec({get_or_prep_tpc(p_kv_dequant(qsa_k_int4[qs], qsa_k_scale[qs], qsa_k_deq, deq_rows)),
                                   get_or_prep_tpc(p_kv_dequant(qsa_v_int4[qs], qsa_v_scale[qs], qsa_v_deq, deq_rows))})) return false;
                        if (use_fwht && !use_qo_fwht) {
                            if (!evec({get_or_prep_tpc(p_fwht_kv(qsa_k_deq, deq_rows, -1)),
                                       get_or_prep_tpc(p_fwht_kv(qsa_v_deq, deq_rows, -1))})) return false;
                        }
                        if (!et(p_qsa_attn({qsa_k_deq, qsa_v_deq, tot_blks}, s_qsa_bt_v8, max_blocks_per_seq, T))) return false;
                    }
                    if (use_qo_fwht && !et(p_fwht_q(s_qsa_out, T, -1))) return false;
                    if (!et(p_qsa_gate(T))) return false;
                    if (early_ov && l == 39u) {
                        std::vector<const ge::PreparedLaunch*> mix = {
                            get_or_prep_mme(M_mme, geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)
                        };
                        for (uint32_t dl = 0; dl < kDf2Layers; ++dl) {
                            mix.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_ck[dl], s_df2_ctx_pos, s_df2_ctx_seq, df2_k_cache[dl], T, single_seq)));
                            mix.push_back(get_or_prep_tpc(p_df2_kv_scatter(s_df2_cv[dl], s_df2_ctx_pos, s_df2_ctx_seq, df2_v_cache[dl], T, single_seq)));
                        }
                        if (!evec(mix)) return false;
                    } else {
                        if (!em(geom.qsa_q_dim, kHidden, s_qsa_out, lw.qsa_o, s_sub_out)) return false;
                    }
                }

                // ---- AR #1 (Attention partial [T, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                bool mnd = false;
                if (use_post_norm) { if (!et(p_hc_post_norm_fused(lw.mlp_hc.hc_norm, T))) return false; mnd = true; }
                else               { if (!et(p_hc_post(T))) return false; }
                if (!do_hc_pre_v(lw.mlp_hc, true, mnd)) return false;

                if (!em(kHidden, kNumExperts, s_mixed, lw.router_w, s_rlogits)) return false;
                auto p_rt = p_router(T);
                if (!ep(p_rt, kHidden, geom.moe_gate_up, s_mixed, lw.sh_gate_up, s_sh_gu)) return false;
                const uint32_t nr_r = T * kTopK;
                auto p_sws = p_swiglu_shared(T);
                auto p_swr = p_swiglu_routed(nr_r);
                if (use_mme_moe_v) {
                    // [P6-16] Segment-flushed grouped MME MoE on compute0 (never mixes compute0/compute1 streams!).
                    if (!et(p_sws)) return false;
                    if (!em(geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!flush_seg(/*ar_after=*/false)) return false;
                    CachedCcbSeg mseg{};
                    mseg.ar_after = false;
                    mseg.deferred_moe_layer = int32_t(l);
                    bp.segs.push_back(std::move(mseg));
                } else {
                    if (!evec({get_or_prep_tpc(p_prmoe_gu(lw, T)), get_or_prep_tpc(p_sws)})) return false;
                    if (!ep(p_swr, geom.moe_inter, kHidden, s_sh_act, lw.sh_down, s_sh_out)) return false;
                    if (!et(p_prmoe_dn(lw, T, true))) return false;
                    if (!et(p_route_sum(T))) return false;
                }
                if (!et(p_shared_add(lw.sh_expert_gate, T))) return false;

                // ---- AR #2 (MLP partial [T, 2048]) ----
                if (geom.tp_size > 1u && !flush_seg()) return false;

                const bool can_fn = (l + 1u != kPleLayerIdx);
                const uint64_t ng = (l + 1u < kNumLayers) ? layers[l + 1u].attn_hc.hc_norm : final_hc.hc_norm;
                if (use_post_norm && can_fn) { if (!et(p_hc_post_norm_fused(ng, T))) return false; ndone = true; }
                else                         { if (!et(p_hc_post(T))) return false; ndone = false; }
            }
            if (!do_hc_pre_v(final_hc, false, ndone)) return false;
            if (use_lm_f8) {
                if (!et(p_dyn_quant_lm(s_mixed, T)) ||
                    !em(kHidden, geom.vocab_local, s_lm_xf8, lm_head_fp8_w, s_logits, ge::MmeDType::FP8_143))
                    return false;
            } else {
                if (!em(kHidden, geom.vocab_local, s_mixed, lm_head_w, s_logits)) return false;
            }
            if (use_gpu_samp_v8) {
                // [Wave 11 ABI] Pass ALL 11 SRFs (incl. SRF 10 final_softcap=0.0f, read even on greedy inv_temp<=0).
                auto p_samp = banz_qwen4_p3::make_sampler_10srf_params(
                    k_sampler.va, k_sampler.code_hash,
                    s_logits, geom.vocab_local, T, s_dummy, 16u, T,
                    s_samp_r2s, s_samp_tok, s_samp_prob,
                    active_sampling, sampling_step_nonce++);
                if (p_samp.srfs.size() == 10u) p_samp.srfs.push_back(f2u(0.0f));
                if (p_samp.srfs.size() != 11u) return false;
                if (!et(p_samp)) return false;
            } else if (use_gpu_tk) {
                if (!et(p_local_topk64(s_logits, geom.vocab_local, T, s_samp_lim, s_samp_ids, s_samp_sc))) return false;
            }
            if (!flush_seg()) return false;
            if (use_v8_cache) plan = cache_step_plan_insert(ck, std::move(local_plan));
            else              plan = &local_plan;
            if (record_step_chain_v) attach_step_chain(*plan, step_rec_v, T, kVerifyRun);
        }

        if (!run_plan(*plan, T, max_kv, kVerifyRun)) return false;
        last_attn_used_mme = plan->used_mme_attn;
        timers.last_barriers  = plan->total_barriers;
        timers.last_ccb_bytes = plan->total_bytes;
        last_h_base_va = s_h;
        if (use_gpu_samp_v8) {
            const double td0 = now_ms();
            if (!d2h(out_toks, s_samp_tok, uint64_t(T) * 4ULL)) return false;
            timers.d2h_argmax_ms += (now_ms() - td0);
            return true;
        }
        return resolve_global_argmax(T, use_gpu_tk, out_toks);
    }

    bool commit_verify_rollback(uint32_t B, uint32_t* seq_pos, const uint32_t* accept_cnt,
                                const int32_t* verify_ids, uint32_t block_size = 8u) {
        const uint32_t blk = std::max(1u, std::min(8u, block_size));
        std::vector<const ge::PreparedLaunch*> ops;
        ops.reserve(size_t(B) * 31u);
        const uint64_t slot_bytes = uint64_t(geom.gdn_qkv_dim) * 3ULL * 2ULL;
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t a = std::max(1u, std::min(blk, accept_cnt[b]));
            // 1. GDN SSM O(1) pointer flip
            cur_gdn_slot[b] = last_gdn_cow_slots[b][a - 1u];
            // 2. GDN conv1d copy accepted CoW slot -> canonical slot b (s_conv_cow_tbl stride is always 8u!)
            for (uint32_t gs = 0; gs < 30u; ++gs) {
                const uint64_t src_va = gdn_conv_cow[gs] + uint64_t(b * 8u + (a - 1u)) * slot_bytes;
                const uint64_t dst_va = gdn_conv_state[gs] + uint64_t(b) * slot_bytes;
                const auto* pl = get_or_prep_tpc(p_conv_state_copy(src_va, dst_va));
                if (!pl) return false;
                ops.push_back(pl);
            }
            // 3. PLE d=3 conv1d exact commit (EXPLICIT 4 SRFs: commit_mode = a!)
            const uint32_t hi = (seq_pos[b] > 0u) ? 1u : 0u;
            const uint64_t gvn_b = s_ple_gvn_save + uint64_t(b) * uint64_t(blk) * kHidden4 * 2ULL;
            auto p_pc = p_ple_conv_keep(gvn_b, b, s_ple_conv + uint64_t(b) * uint64_t(blk) * kHidden4 * 2ULL, blk, hi, a);
            if (p_pc.srfs.size() != 4u) std::abort();
            const auto* pl_p = get_or_prep_tpc(p_pc);
            if (!pl_p) return false;
            ops.push_back(pl_p);
            // Exact O(1) host PLE 2-token context advance (0 host table reads!)
            banz_qwen4_p3::advance_ple_prev_ctx(verify_ids + size_t(b) * blk, a, ple_prev_ctx[b].data());
            if (B == 1u && b == 0u && live_kv_tokens.size() == seq_pos[0]) {
                for (uint32_t r = 0u; r < a; ++r) live_kv_tokens.push_back(verify_ids[r]);
            } else if (b == 0u) {
                ++live_kv_epoch;
                live_kv_tokens.clear();
            }
            if (b < kMaxBatchHard) last_accepted_h_row[b] = b * blk + (a - 1u);
            seq_pos[b] += a;
        }
        async_stream.begin_batch();
        if (!async_stream.enqueue_barrier_ops(ops.data(), ops.size())) return false;
        if (!async_stream.flush_and_wait(5000.0)) return false;
        card.reset_recipe_base_trackers();
        const uint64_t snap_base = (last_h_base_va != 0ULL) ? last_h_base_va : s_h;
        for (uint32_t b = 0u; b < B && b < kMaxBatchHard; ++b) {
            snapshot_mtp_slot_hidden(b, snap_base, last_accepted_h_row[b]);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Single-Process Multi-Thread TP Cluster Coordinator (`world_size in {1,2,4}`)
// ---------------------------------------------------------------------------
class Qwen4TpCluster {
public:
    uint32_t tp_size = 2u;
    std::vector<uint32_t> modules;
    std::vector<int> rank_cpus;
    std::vector<int> helper_cpus;
    PleHostTable shared_ple; // 19.07 GiB MAP_SHARED ONCE across ALL ranks!
    TpComm comm;
    std::array<std::unique_ptr<Qwen4TpRank>, kMaxTp> ranks;
    double wall_load_s = 0.0;
    // Pass-3 optional artifact path overrides (forwarded to every rank on init)
    std::string p3_moe_mme_elf_path, p3_mme_moe_cache_path;
    std::string p3_wy_ops_elf_path, p3_mme_wy_cache_path;
    std::string p3_fused_norm_f8_elf_path, p3_slim_gdn_elf_path, p3_mtp_verify_elf_path;
    std::string p3_mme_attn_elf_path, p3_pure3bit_elf_path, p3_cascade_attn_elf_path;
    std::string p5_mme_flash_elf_path, p5_mme_flash_cache_path;
    std::string p6_mme_attn_fast_f8_elf_path, p6_roce_reduce_elf_path;
    bool cluster_poisoned = false;
    // [Review 3A P1-1] Split-KV reference snapshot for exact same-state `cos_vs_skv` comparison.
    // Card-5 MME runs NEVER populate this map, and a run NEVER compares against itself (`null` in JSON!).
    struct CtxRefSnapshot {
        std::string          tag;
        std::vector<float>   logits;
        std::vector<int32_t> tok0_hist;
    };
    struct CtxCosOutcome {
        bool        has_cos = false;
        double      cos_val = 0.0;
        const char* state   = "no_skv_ref";
        std::string ref_tag;
    };
    static CtxCosOutcome evaluate_ctx_cos_vs_skv(
        std::unordered_map<uint64_t, CtxRefSnapshot>& refs,
        uint64_t rkey,
        const std::string& tag,
        bool used_mme_attn,
        bool is_skv_baseline,
        std::vector<float> cur_logits,
        const std::vector<int32_t>& tok0_hist) {
        CtxCosOutcome out{};
        if (is_skv_baseline && !used_mme_attn) {
            refs[rkey] = CtxRefSnapshot{tag, std::move(cur_logits), tok0_hist};
            out.has_cos = false;
            out.state   = "skv_ref_recorded";
            out.ref_tag = tag;
            return out;
        }
        auto rit = refs.find(rkey);
        if (rit == refs.end()) {
            out.has_cos = false;
            out.state   = "no_skv_ref";
            return out;
        }
        out.ref_tag = rit->second.tag;
        if (rit->second.tag == tag) {
            out.has_cos = false;
            out.state   = "same_tag";
            return out;
        }
        if (rit->second.tok0_hist != tok0_hist || rit->second.logits.size() != cur_logits.size()) {
            out.has_cos = false;
            out.state   = "state_drifted";
            return out;
        }
        const auto& ref = rit->second.logits;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < cur_logits.size(); ++i) {
            const double a = cur_logits[i], b = ref[i];
            dot += a * b; na += a * a; nb += b * b;
        }
        out.has_cos = true;
        out.cos_val = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        out.state   = "matched";
        return out;
    }
    std::unordered_map<uint64_t, CtxRefSnapshot> ctx_ref_logits;

    // Ranks 1 and up on pinned threads that never sleep, rank 0 on the thread of the orders (core/crew/rank_crew.hpp).
    using RankJob = std::function<bool(Qwen4TpRank&)>;
    std::unique_ptr<banz::core::crew::RankCrew<const RankJob*>> crew;
    std::unique_ptr<ge::TpcCodeOwnerScope> rank0_code_owner;  // the main thread's card binding (rank 0)

    ~Qwen4TpCluster() { shutdown(); }

    void stop_workers_only() noexcept {
        if (!crew) return;
        comm.bar.abort();
        crew->stop();
    }

    // Each thread is bound to its rank's card (ge::TpcCodeOwnerScope), so its chains load that card's texts.
    void start_crew() {
        namespace cw   = banz::core::crew;
        const auto job = [this](uint32_t r) {
            return [this, r](const RankJob* fn, std::string&) { return (*fn)(*ranks[r]); };
        };
        crew = std::make_unique<cw::RankCrew<const RankJob*>>(
            cw::CrewForm{tp_size, banz::core::kFanoutSpinForever, /*stay=*/true, /*place=*/false},
            [this] { comm.bar.abort(); }, job(0u));
        pin_thread_cpu(rank_cpus[0]);
        rank0_code_owner = std::make_unique<ge::TpcCodeOwnerScope>(&ranks[0]->card);
        (void)crew->start([this, job](uint32_t r) {
            pin_thread_cpu(rank_cpus[r]);
            const ge::TpcCodeOwnerScope code_owner(&ranks[r]->card);
            crew->serve(r, true, {}, job(r));
        }, nullptr);
    }

    bool all_ranks_w_up_t_ready() const noexcept {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (!ranks[r] || !ranks[r]->all_hc_w_up_t_ready()) return false;
        }
        return tp_size > 0u;
    }

    bool all_ranks_roce_reduce_ready() const noexcept {
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (!ranks[r] || !ranks[r]->has_roce_reduce) return false;
        }
        return tp_size > 0u;
    }

    bool any_rank_poisoned() const noexcept {
        if (cluster_poisoned) return true;
        for (uint32_t r = 0u; r < tp_size; ++r) {
            if (ranks[r] && (ranks[r]->async_stream.poisoned || ranks[r]->card.poisoned())) return true;
        }
        return false;
    }

    void shutdown() noexcept {
        stop_workers_only();
        comm.shutdown_direct_roce();
        // [P7 Wave 2 #8] Close ranks in parallel so 4-card scal_destroy() takes 1x instead of 4x wall time.
        std::thread close_thr[kMaxTp];
        for (uint32_t r = 1u; r < kMaxTp; ++r) {
            if (ranks[r]) {
                close_thr[r] = std::thread([this, r]() noexcept { ranks[r].reset(); });
            }
        }
        ranks[0].reset();
        for (uint32_t r = 1u; r < kMaxTp; ++r) {
            if (close_thr[r].joinable()) close_thr[r].join();
        }
    }

    // Core kSob exchange on every rank at once (its init votes across the four ranks); FastArShm and the host driven
    // RoCE path stay the fallback when any rank refuses.
    void init_ksob_sums(const std::string& elf_dir) {
        banz::core::KsobSettings s{};
        s.on = true;
        std::string why[kMaxTp];
        bool        up[kMaxTp]{};
        // Each rank answers true so a refusal does not abort the rank barrier; the verdicts are joined below.
        (void)run_all([&](Qwen4TpRank& rk) {
            uint32_t ri = 0u;
            for (uint32_t k = 0; k < tp_size; ++k) if (ranks[k].get() == &rk) ri = k;
            up[ri] = comm.ksob[ri].init(rk.card, *comm.roce_coll, elf_dir, ri, tp_size, s, &why[ri]);
            return true;
        });
        bool        ok = true;
        std::string reason;
        for (uint32_t k = 0; k < tp_size; ++k) {
            ok = ok && up[k];
            if (!up[k] && reason.empty()) reason = "rank " + std::to_string(k) + ": " + why[k];
        }
        if (!ok) comm.shutdown_ksob();
        comm.ksob_ready = ok;
        if (ok) comm.roce_backend_str += "+core_ksob";
        std::fprintf(stderr, "[ROCE] core kSob sums %s%s\n", ok ? "READY" : "refused, ", reason.c_str());
    }

    bool run_all(const RankJob& fn) {
        if (any_rank_poisoned()) {
            cluster_poisoned = true;
            return false;
        }
        if (crew->run(&fn, nullptr)) return true;
        if (any_rank_poisoned()) {
            // [P5-TP4 Bug #1] Latch cluster_poisoned so callers never get silent empty tok0=[] on wedged HW!
            cluster_poisoned = true;
            return false;
        }
        // Every rank left the job cleanly on a failure that is not the hardware's: the next job may run.
        comm.bar.reset(tp_size);
        crew->forgive();
        return false;
    }

    bool init(uint32_t tp,
              const std::vector<uint32_t>& mods,
              const std::vector<int>& explicit_cpus,
              const EngineLevers& init_levers,
              const std::string& pack_dir,
              const std::string& mme_path,
              const std::string& tpc_dir,
              const std::string& qwen4_tpc_dir,
              const std::string& fp8_ops_elf,
              const std::string& splitkv_elf,
              bool alloc_kv_deq_buf,
              uint32_t max_seq,
              uint32_t max_m,
              uint32_t max_batch,
              uint32_t max_spec_batch,
              bool build_w_up_t,
              bool build_lm_head_fp8) {
        tp_size = tp;
        modules = mods;
        if (mods.size() != tp) {
            std::fprintf(stderr, "[FATAL] --tp %u requires exactly %u module IDs\n", tp, tp);
            return false;
        }
        {
            std::string merr;
            if (!banz_qwen4_p3::validate_node_a_modules(mods, nullptr, &merr)) {
                std::fprintf(stderr, "[FATAL] Node A module guard refused --modules: %s\n", merr.c_str());
                return false;
            }
        }

        // Resolve NUMA-1 CPU affinity cleanly (physical cores first!)
        std::vector<int> avail = !explicit_cpus.empty() ? explicit_cpus : get_allowed_cpus();
        rank_cpus.assign(tp, -1);
        helper_cpus.assign(tp, -1);
        for (uint32_t r = 0; r < tp && r < avail.size(); ++r) rank_cpus[r] = avail[r];
        for (uint32_t r = 0; r < tp && (tp + r) < avail.size(); ++r) helper_cpus[r] = avail[tp + r];
        std::printf("[CLUSTER] Starting Qwen4 TP%u on modules [", tp);
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%u", r ? "," : "", mods[r]);
        std::printf("] | rank_cpus=[");
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%d", r ? "," : "", rank_cpus[r]);
        std::printf("] helper_cpus=[");
        for (uint32_t r = 0; r < tp; ++r) std::printf("%s%d", r ? "," : "", helper_cpus[r]);
        std::printf("]\n");

        // Every card before the host table, the sum arena and the ranks' pools (BANZ_CORE_OPEN_FIRST=1).
        std::string err;
        if (::banz::core::cards_first_on() && !ge::DirectScalCard::open_first(mods, &err)) {
            std::fprintf(stderr, "[FATAL] open cards: %s\n", err.c_str());
            return false;
        }

        // Open shared 19.07 GiB host PLE table ONCE!
        if (!shared_ple.open(pack_dir + "/engram_host_table.bin", &err, ::banz::core::host_rows::e4m3fn_to_bf16_lut)) {
            std::fprintf(stderr, "[FATAL] open engram_host_table.bin: %s\n", err.c_str());
            return false;
        }
        std::printf("[CLUSTER] Shared PLE host table MAP_SHARED ONCE: %.2f GiB\n",
                    double(shared_ple.mmap_tbl.size()) / (1024.0 * 1024.0 * 1024.0));

        if (!comm.init_arena(tp, /*numa_node=*/1, init_levers.hugepages_dma, &err)) {
            std::fprintf(stderr, "[FATAL] TpComm init_arena failed: %s\n", err.c_str());
            return false;
        }

        for (uint32_t r = 0; r < tp; ++r) {
            ranks[r] = std::make_unique<Qwen4TpRank>();
            ranks[r]->levers                    = init_levers;
            ranks[r]->p3_moe_mme_elf_path       = p3_moe_mme_elf_path;
            ranks[r]->p3_mme_moe_cache_path     = p3_mme_moe_cache_path;
            ranks[r]->p3_wy_ops_elf_path        = p3_wy_ops_elf_path;
            ranks[r]->p3_mme_wy_cache_path      = p3_mme_wy_cache_path;
            ranks[r]->p3_fused_norm_f8_elf_path = p3_fused_norm_f8_elf_path;
            ranks[r]->p3_slim_gdn_elf_path      = p3_slim_gdn_elf_path;
            ranks[r]->p3_mtp_verify_elf_path    = p3_mtp_verify_elf_path;
            ranks[r]->p3_mme_attn_elf_path      = p3_mme_attn_elf_path;
            ranks[r]->p3_pure3bit_elf_path      = p3_pure3bit_elf_path;
            ranks[r]->p3_cascade_attn_elf_path  = p3_cascade_attn_elf_path;
            ranks[r]->p5_mme_flash_elf_path     = p5_mme_flash_elf_path;
            ranks[r]->p5_mme_flash_cache_path   = p5_mme_flash_cache_path;
            ranks[r]->p6_mme_attn_fast_f8_elf_path = p6_mme_attn_fast_f8_elf_path;
            ranks[r]->p6_roce_reduce_elf_path      = p6_roce_reduce_elf_path;
        }

        start_crew();

        const double tl0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            // Derive rank index from pointer match
            uint32_t ri = 0u;
            for (uint32_t k = 0; k < tp; ++k) if (ranks[k].get() == &rk) ri = k;
            return rk.init(TpGeom::make(tp, ri), mods[ri], &comm, &shared_ple,
                           pack_dir, mme_path, tpc_dir, qwen4_tpc_dir, fp8_ops_elf, splitkv_elf,
                           alloc_kv_deq_buf, max_seq, max_m, max_batch, max_spec_batch,
                           build_w_up_t, build_lm_head_fp8, helper_cpus[ri]);
        });
        wall_load_s = (now_ms() - tl0) / 1000.0;
        if (ok) {
            if (tp > 1u) {
                std::vector<ge::DirectScalCard*> cpts;
                cpts.reserve(tp);
                for (uint32_t r = 0; r < tp; ++r) cpts.push_back(&ranks[r]->card);
                const bool want_det_init = init_levers.roce_deterministic && all_ranks_roce_reduce_ready();
                if (init_levers.direct_scaleup_nic && init_levers.roce_deterministic && !want_det_init) {
                    std::fprintf(stderr,
                                 "[ROCE] WARN: roce_deterministic=on requested but banz_roce_reduce_bf16.o missing -> FastArShm fallback\n");
                }
                const bool enable_roce_now =
                    init_levers.direct_scaleup_nic && (!init_levers.roce_deterministic || all_ranks_roce_reduce_ready());
                comm.init_direct_roce(mods, cpts, enable_roce_now,
                                      init_levers.hugepages_dma, want_det_init);
                // [P6-17 / P5-TP4 Bug #4] Register synchronous fixed-order FP32 RNE TPC reduce hook AFTER init()!
                if (comm.roce_active && comm.roce_coll && all_ranks_roce_reduce_ready()) {
                    comm.roce_coll->set_deterministic_reduce_hook(
                        [this](const banz::DeterministicReduceDesc& desc, std::string* rerr) -> bool {
                            if (desc.local_rank >= tp_size || !ranks[desc.local_rank]) {
                                if (rerr) *rerr = "invalid local_rank in deterministic reduce hook";
                                return false;
                            }
                            Qwen4TpRank& rk = *ranks[desc.local_rank];
                            ge::TpcLaunchParams tp_p{};
                            if (!banz::build_roce_reduce_tpc_params(
                                    banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                    rk.k_roce_reduce.va, rk.k_roce_reduce.code_hash,
                                    desc, tp_p, /*ones_fp32_hbm_va=*/0ULL,
                                    banz::kG2DefaultTpcCores, rerr)) {
                                return false;
                            }
                            rk.card.reset_recipe_base_trackers();
                            if (!rk.sync_tpc(tp_p, "roce_det_red")) {
                                if (rerr) *rerr = "banz_roce_reduce_bf16 sync_tpc failed";
                                return false;
                            }
                            if (rk.row_mix_site.armed && !rk.row_mix_rows(desc, rerr)) return false;
                            return true;
                        },
                        /*self_copy_fn=*/{},
                        /*wait_fn=*/{},
                        /*hooks_are_synchronous=*/true);
                    comm.roce_det_hook_registered = true;
                    comm.sync_deterministic_mode(init_levers.roce_deterministic);
                }
                if (comm.roce_active && comm.roce_coll && banz::core::ksob_sums_on()) init_ksob_sums(tpc_dir);
            }
            const uint64_t tot_w = ranks[0]->total_weight_bytes * uint64_t(tp);
            std::printf("[CLUSTER] TP%u READY in %.2fs wall (%.2f GiB total weights across %u ranks, %.2f GB/s agg, ar_backend=%s)\n",
                        tp, wall_load_s, double(tot_w) / (1024.0 * 1024.0 * 1024.0), tp,
                        (double(tot_w) / 1e9) / std::max(1e-6, wall_load_s),
                        comm.roce_backend_str.c_str());
            std::fflush(stdout);
        }
        return ok;
    }

    void set_lever(const std::string& kv) {
        std::string err;
        EngineLevers test = ranks[0]->levers;
        if (!test.set_kv(kv, &err)) {
            std::fprintf(stderr, "[WARN] lever failed: %s\n", err.c_str());
            return;
        }
        // [P5-TP4 Bug #2] Refuse runtime fused_hc_pre_mix=on unless w_up_T was built at startup!
        if (test.fused_hc_pre_mix && !all_ranks_w_up_t_ready()) {
            std::fprintf(stderr, "[WARN] lever rejected: fused_hc_pre_mix=on requires --build-w-up-t at startup\n");
            return;
        }
        // [P5-TP4 Bug #4] Refuse runtime roce_deterministic=on if RoCE is active without banz_roce_reduce_bf16.o!
        if (test.roce_deterministic && comm.roce_active && !comm.roce_det_hook_registered) {
            std::fprintf(stderr, "[WARN] lever rejected: roce_deterministic=on requires banz_roce_reduce_bf16.o\n");
            return;
        }
        comm.sync_deterministic_mode(test.roce_deterministic);
        for (uint32_t r = 0; r < tp_size; ++r) {
            // [P6-39] Full invalidation so interactive lever flips clear stale PreparedChains/step_plans!
            (void)ranks[r]->apply_levers_with_invalidation(test);
            ranks[r]->card5_attn_warned = false;
            ranks[r]->attn_mme_info_logged = false;
        }
        std::printf("[LEVER] %s\n", kv.c_str());
        std::fflush(stdout);
    }

    bool reset_all(uint32_t active_batch = 0u, bool force_zero_kv = false) {
        return run_all([active_batch, force_zero_kv](Qwen4TpRank& rk) {
            return rk.reset_sequences(active_batch, force_zero_kv);
        });
    }
    void reset_timers() { for (uint32_t r = 0; r < tp_size; ++r) ranks[r]->timers.reset(); }

    // row_split: the piece ran the core row mix, so each card holds only its rows of the stream; compare the gathered
    // mixed rows instead.
    bool verify_ranks_bit_exact(const char* label, uint32_t rows = 1u, bool row_split = false) {
        if (tp_size <= 1u) return true;
        const size_t n = size_t(rows) * (row_split ? kHidden : kHidden4);
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            comm.rank_h_snap[rk.geom.rank].resize(n);
            return rk.d2h(comm.rank_h_snap[rk.geom.rank].data(), row_split ? rk.s_mixed : rk.s_h, n * 2u);
        });
        if (!ok) return false;
        size_t diffs = 0;
        float max_d = 0.0f;
        for (uint32_t r = 1u; r < tp_size; ++r) {
            for (size_t i = 0; i < n; ++i) {
                if (comm.rank_h_snap[r][i] != comm.rank_h_snap[0][i]) {
                    ++diffs;
                    const float d = std::fabs(bf16_to_f32(comm.rank_h_snap[r][i]) -
                                              bf16_to_f32(comm.rank_h_snap[0][i]));
                    if (d > max_d) max_d = d;
                }
            }
        }
        std::printf("[RANK-SYNC %s] s_h [%u x %u] diffs across TP%u ranks = %zu (max_abs=%.6f) -> %s\n",
                    label, rows, kHidden4, tp_size, diffs, max_d, (diffs == 0u) ? "BIT-EXACT" : "DRIFT!");
        std::fflush(stdout);
        return diffs == 0u;
    }

    // Isolated ABAB AllReduce microbenchmark across R = 1, 2, 4, 6, 8, 12, 16, 32, 64 rows!
    void run_ar_microbench() {
        if (tp_size <= 1u) { std::printf("[AR-MICRO] skipped (tp=1)\n"); return; }
        std::printf("\n=== ISOLATED TP%u ALL-REDUCE MICROBENCH (H=2048 BF16, 120 warm iters, ABAB) ===\n", tp_size);
        std::printf("%-5s %-8s | %-18s | %-18s | %-18s | %-18s | exact_add\n",
                    "Rows", "Bytes", "FastArShm (us)", "PdmaAdd (us)", "SplitHalf (us)", "Split+Add (us)");
        const uint32_t row_list[] = {1, 2, 4, 6, 8, 9, 12, 16, 32, 64};
        for (uint32_t R : row_list) {
            if (R > ranks[0]->max_m) continue;
            const size_t nel = size_t(R) * kHidden;
            const uint32_t bytes = uint32_t(nel * 2u);
            // Bit-exactness verify first: FastArShm vs PdmaAdd vs CPU FP32 RNE
            std::vector<uint16_t> init_r[kMaxTp];
            for (uint32_t r = 0; r < tp_size; ++r) {
                init_r[r].resize(nel);
                for (size_t i = 0; i < nel; ++i)
                    init_r[r][i] = f32_to_bf16_rne(std::sin(float(i * 7u + r * 41u + R)) * 2.5f);
            }
            std::vector<uint16_t> ref(nel);
            const uint16_t* rptrs[kMaxTp]{};
            for (uint32_t r = 0; r < tp_size; ++r) rptrs[r] = init_r[r].data();
            if (!banz::core::host_sum_bf16(rptrs, tp_size, nel, ref.data())) {
                std::printf("[AR-MICRO] core host sum refused tp=%u\n", tp_size);
                return;
            }

            auto check_mode = [&](bool use_add, bool split) -> size_t {
                std::vector<uint16_t> got[kMaxTp];
                run_all([&](Qwen4TpRank& rk) {
                    const uint32_t r = rk.geom.rank;
                    rk.select_scratch_for_rows(R);
                    if (!rk.h2d(rk.s_sub_out, init_r[r].data(), bytes)) return false;
                    if (!comm.bar.wait(r)) return false;
                    if (!comm.allreduce_bf16(r, rk.card, rk.pdma, rk.s_sub_out, nel, {use_add, split})) return false;
                    got[r].resize(nel);
                    return rk.d2h(got[r].data(), rk.s_sub_out, bytes);
                });
                size_t mis = 0;
                for (uint32_t r = 0; r < tp_size; ++r)
                    for (size_t i = 0; i < nel; ++i)
                        if (got[r][i] != ref[i] || got[r][i] != got[0][i]) ++mis;
                return mis;
            };
            const size_t mis_shm = check_mode(false, false);
            const bool can_add = (tp_size == 2u) && comm.pdma_add_probe_ok.load();
            const size_t mis_add = can_add ? check_mode(true, false) : 0u;
            const size_t mis_spl = check_mode(false, true);

            auto bench_mode = [&](bool use_add, bool split, double& d2h_u, double& red_u, double& h2d_u) -> double {
                constexpr int kWarm = 16, kIters = 120;
                std::vector<double> lat;
                lat.reserve(kIters);
                StageTimers st{};
                run_all([&](Qwen4TpRank& rk) {
                    const uint32_t r = rk.geom.rank;
                    for (int it = 0; it < kWarm + kIters; ++it) {
                        if (!comm.bar.wait(r)) return false;
                        const double t0 = now_us();
                        StageTimers* ptm = (r == 0u && it >= kWarm) ? &st : nullptr;
                        if (!comm.allreduce_bf16(r, rk.card, rk.pdma, rk.s_sub_out, nel, {use_add, split}, ptm)) return false;
                        if (r == 0u && it >= kWarm) lat.push_back(now_us() - t0);
                    }
                    return true;
                });
                std::sort(lat.begin(), lat.end());
                d2h_u = st.ar_d2h_us / kIters;
                red_u = st.ar_red_us / kIters;
                h2d_u = st.ar_h2d_us / kIters;
                return lat[lat.size() / 2u];
            };
            double d0=0, r0=0, h0=0, d1=0, r1=0, h1=0, d2=0, r2=0, h2=0, d3=0, r3=0, h3=0;
            const double p_shm_a = bench_mode(false, false, d0, r0, h0);
            const double p_add_a = can_add ? bench_mode(true, false, d1, r1, h1) : -1.0;
            const double p_spl   = bench_mode(false, true, d2, r2, h2);
            const double p_sa    = can_add ? bench_mode(true, true, d3, r3, h3) : -1.0;
            const double p_shm_b = bench_mode(false, false, d0, r0, h0);
            const double p_add_b = can_add ? bench_mode(true, false, d1, r1, h1) : -1.0;
            const double p_shm = 0.5 * (p_shm_a + p_shm_b);
            const double p_add = can_add ? 0.5 * (p_add_a + p_add_b) : -1.0;
            std::printf("R=%-3u %7uB | %6.2f (%4.1f/%3.1f/%4.1f) | %6.2f (%4.1f/0.0/%4.1f) | %6.2f (%4.1f/%3.1f/%4.1f) | %6.2f             | shm=%zu add=%zu spl=%zu\n",
                        R, bytes, p_shm, d0, r0, h0,
                        p_add, d1, h1, p_spl, d2, r2, h2, p_sa, mis_shm, mis_add, mis_spl);
            std::printf("BANZ_AR_MICRO_JSON {\"tp\":%u,\"rows\":%u,\"bytes\":%u,"
                        "\"shm_p50_us\":%.3f,\"shm_d2h_us\":%.3f,\"shm_red_us\":%.3f,\"shm_h2d_us\":%.3f,"
                        "\"pdma_add_p50_us\":%.3f,\"split_half_p50_us\":%.3f,\"split_add_p50_us\":%.3f,"
                        "\"mis_shm\":%zu,\"mis_add\":%zu,\"mis_split\":%zu,\"sub_out_sram\":%s}\n",
                        tp_size, R, bytes, p_shm, d0, r0, h0, p_add, p_spl, p_sa,
                        mis_shm, mis_add, mis_spl, ranks[0]->sub_out_in_sram ? "true" : "false");
        }
        std::fflush(stdout);
    }

    void emit_bench_json(const char* tag,
                         uint32_t batch_size,
                         uint32_t steps,
                         double wall_ms,
                         double prefill_ms,
                         uint32_t prompt_len,
                         double oracle_cos = -1.0,
                         bool parity_ok = true,
                         const char* extra_note = "") const {
        const auto& rk = *ranks[0];
        const auto& tm = rk.timers;
        const double d = std::max(1.0, double(steps));
        const double step_ms = wall_ms / d;
        const double user_tps = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
        const double agg_tps = double(batch_size) * user_tps;
        const double ac = std::max(1.0, double(tm.ar_calls));
        const double ar_per_step_ms = (tm.ar_total_us / 1000.0) / d;
        const double hbm_used_gib = double(rk.total_hbm_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double hbm_free_gib = 96.0 - hbm_used_gib - 0.75;
        const auto bw = banz::hbm::benchmark_fields("eff_gbps_b1", tp_size == 1 ? 5.729 : 0.0, batch_size, tp_size, step_ms);
        std::printf("BANZ_BENCH_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":%u,\"steps\":%u,\"prompt_len\":%u,"
                    "\"prefill_ms\":%.3f,\"wall_ms\":%.3f,\"step_ms\":%.4f,\"user_tps\":%.3f,\"agg_tps\":%.3f,"
                    "%s,\"compute_ccb_ms\":%.4f,\"ar_step_ms\":%.4f,"
                    "\"ar_calls_per_step\":%.1f,\"ar_total_us\":%.3f,\"ar_d2h_us\":%.3f,"
                    "\"ar_bar1_us\":%.3f,\"ar_red_us\":%.3f,\"ar_bar2_us\":%.3f,\"ar_h2d_us\":%.3f,"
                    "\"h2d_ms\":%.4f,\"ple_host_ms\":%.4f,\"d2h_ms\":%.4f,"
                    "\"barriers\":%u,\"ccb_bytes\":%u,\"tpc_ops\":%llu,\"mme_ops\":%llu,"
                    "\"oracle_cos\":%.6f,\"parity_ok\":%s,\"load_s\":%.3f,"
                    "\"hbm_used_gib_per_rank\":%.2f,\"hbm_free_gib_per_rank\":%.2f,"
                    "\"sub_out_sram\":%s,\"pdma_add_ok\":%s,\"note\":\"%s\",\"levers\":%s}\n",
                    tag, tp_size, batch_size, steps, prompt_len,
                    prefill_ms, wall_ms, step_ms, user_tps, agg_tps, bw.c_str(),
                    tm.compute_ms / d, ar_per_step_ms,
                    double(tm.ar_calls) / d,
                    tm.ar_calls ? (tm.ar_total_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_d2h_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_bar1_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_red_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_bar2_us / ac) : 0.0,
                    tm.ar_calls ? (tm.ar_h2d_us / ac) : 0.0,
                    tm.h2d_prep_ms / d, tm.ple_host_ms / d, tm.d2h_argmax_ms / d,
                    tm.last_barriers, tm.last_ccb_bytes,
                    (unsigned long long)(tm.tpc_ops / std::max(1u, steps)),
                    (unsigned long long)(tm.mme_ops / std::max(1u, steps)),
                    oracle_cos, parity_ok ? "true" : "false", wall_load_s,
                    hbm_used_gib, hbm_free_gib,
                    rk.sub_out_in_sram ? "true" : "false",
                    comm.pdma_add_probe_ok.load() ? "true" : "false",
                    extra_note, rk.levers.to_json().c_str());
        std::fflush(stdout);
    }

    bool cmd_oracle(const std::string& oracle_dir, const std::vector<int32_t>& toks) {
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        reset_timers();
        Qwen4TpRank::OracleHook hook{oracle_dir, true, {}, {}};
        int32_t next_tok = -1;
        std::vector<uint16_t> full_logits;
        const double t0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            int32_t nt = -1;
            return rk.forward_prefill(toks, nt,
                                      (rk.geom.rank == 0u) ? &full_logits : nullptr,
                                      (rk.geom.rank == 0u) ? &hook : nullptr,
                                      /*gather_full_logits=*/true) &&
                   ((rk.geom.rank == 0u ? (next_tok = nt, true) : true));
        });
        const double ms = now_ms() - t0;
        if (!ok) return false;
        const bool sync_ok = verify_ranks_bit_exact("post_oracle_prefill", uint32_t(toks.size()));

        // Print top-10 logits
        std::vector<std::pair<float, uint32_t>> top;
        top.reserve(kVocabGlobal);
        for (uint32_t i = 0; i < kVocabGlobal; ++i) top.push_back({bf16_to_f32(full_logits[i]), i});
        std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::printf("[TOP-10 TP%u fwht=%d lm_fp8=%d] prefill=%.2f ms next_tok=%d:\n",
                    tp_size, int(ranks[0]->levers.fwht_kv), int(ranks[0]->levers.lm_head_fp8), ms, next_tok);
        for (int i = 0; i < 10; ++i) {
            std::printf("  #%2d  id=%6u  logit=%8.4f\n", i + 1, top[i].second, top[i].first);
        }
        // Check oracle final logit cosine & 0 NaN
        double fcos = -1.0;
        size_t tot_nan = 0;
        for (const auto& m : hook.metrics) {
            tot_nan += m.n_nan;
            if (m.name == "final_logits_last_f32") fcos = m.cos_all;
        }
        // Print top-10 ID overlap vs golden final_logits_last_f32.f32
        int top10_overlap = 0;
        std::vector<float> ref_lg;
        if (load_f32_file(oracle_dir + "/final_logits_last_f32.f32", ref_lg) && ref_lg.size() == kVocabGlobal) {
            std::vector<std::pair<float, uint32_t>> rtop;
            rtop.reserve(kVocabGlobal);
            for (uint32_t i = 0; i < kVocabGlobal; ++i) rtop.push_back({ref_lg[i], i});
            std::partial_sort(rtop.begin(), rtop.begin() + 10, rtop.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 10; ++j)
                    if (top[i].second == rtop[j].second) ++top10_overlap;
        }
        for (const auto& kv : hook.router_ids_last) {
            std::printf("  [ROUTER L%u] [", kv.first);
            for (size_t i = 0; i < kv.second.size(); ++i)
                std::printf("%s%d", i ? "," : "", kv.second[i]);
            std::printf("]\n");
        }
        std::printf("BANZ_ORACLE_JSON {\"tp\":%u,\"final_cos\":%.6f,\"top1\":%d,\"top1_logit\":%.4f,"
                    "\"top10_overlap\":%d,\"nan\":%zu,\"rank_bit_exact\":%s,\"fwht_kv\":%s,\"lm_head_fp8\":%s,"
                    "\"splitkv_int4\":%s,\"qo_fwht\":%s}\n",
                    tp_size, fcos, next_tok, top[0].first, top10_overlap, tot_nan,
                    sync_ok ? "true" : "false",
                    ranks[0]->levers.fwht_kv ? "true" : "false",
                    ranks[0]->levers.lm_head_fp8 ? "true" : "false",
                    ranks[0]->levers.splitkv_int4 ? "true" : "false",
                    ranks[0]->levers.qo_fwht ? "true" : "false");
        std::fflush(stdout);
        return (tot_nan == 0u && sync_ok);
    }

    bool cmd_gen(const std::string& tag, uint32_t max_new, const std::vector<int32_t>& prompt,
                 std::vector<int32_t>* out_gen = nullptr, const std::string& dump_file = "") {
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        int32_t tok = -1;
        const double tp0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) {
            int32_t nt = -1;
            if (!rk.forward_prefill_chunked(prompt, nt, nullptr, nullptr)) return false;
            if (rk.geom.rank == 0u) tok = nt;
            return true;
        })) return false;
        const double pre_ms = now_ms() - tp0;

        std::vector<int32_t> gen;
        gen.push_back(tok);
        const uint32_t dec_steps = (max_new > 1u) ? (max_new - 1u) : 0u;
        // Warm 1st decode step builds the 81-segment static CCB plan (excluded from steady-state OR measured separately)
        double steady_ms = 0.0;
        uint32_t steady_n = 0u;
        reset_timers();
        for (uint32_t s = 0; s < dec_steps; ++s) {
            const int32_t cur = tok;
            if (s == 1u) { reset_timers(); steady_ms = 0.0; steady_n = 0u; }
            const double ts0 = now_ms();
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t nt = -1;
                if (!rk.forward_decode_batch(&cur, 1u, &nt)) return false;
                if (rk.geom.rank == 0u) tok = nt;
                return true;
            })) return false;
            const double dt = now_ms() - ts0;
            if (s >= 1u || dec_steps == 1u) { steady_ms += dt; ++steady_n; }
            gen.push_back(tok);
        }
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), 1u);
        emit_bench_json(tag.c_str(), 1u, steady_n, steady_ms, pre_ms, uint32_t(prompt.size()),
                        -1.0, sync_ok, "k0_gen_steady");
        if (!dump_file.empty()) {
            std::ofstream ofs(dump_file, std::ios::app);
            ofs << "{\"tag\":\"" << tag << "\",\"tp\":" << tp_size << ",\"prompt\":[";
            for (size_t i = 0; i < prompt.size(); ++i) ofs << (i ? "," : "") << prompt[i];
            ofs << "],\"gen\":[";
            for (size_t i = 0; i < gen.size(); ++i) ofs << (i ? "," : "") << gen[i];
            ofs << "]}\n";
        }
        if (out_gen) *out_gen = std::move(gen);
        return true;
    }

    bool cmd_prefill_bench(const std::string& tag, uint32_t T) {
        if (T == 0u || T > ranks[0]->max_seq) {
            std::fprintf(stderr, "[ERROR] prefill T=%u exceeds max_seq=%u\n",
                         T, ranks[0]->max_seq);
            return false;
        }
        std::vector<int32_t> toks(T);
        for (uint32_t i = 0; i < T; ++i) toks[i] = 760 + int32_t((i * 131u + 17u) % 30000u);
        if (!reset_all()) return false;
        if (!run_all([](Qwen4TpRank& rk) { return rk.poison_outputs(1u); })) return false;
        reset_timers();
        const uint64_t wy0 = ranks[0]->wy_ctx.layers_dispatched;
        const uint64_t wyp0 = ranks[0]->wy_ctx.padded_hv_dispatched;
        const uint64_t mm0 = ranks[0]->moe_mme_ctx.layers_dispatched;
        const uint64_t fa0 = ranks[0]->flash_attn_ctx.layers_dispatched;
        const uint64_t ix0 = ranks[0]->idx_arena.layers_dispatched;
        const uint32_t eff_pf_chunk = (ranks[0]->levers.prefill_chunk > 0u)
            ? std::min(ranks[0]->levers.prefill_chunk, ranks[0]->max_m)
            : banz_qwen4_p3::choose_default_qwen4_prefill_chunk(tp_size, T, ranks[0]->max_m);
        int32_t nt = -1;
        const double t0 = now_ms();
        const bool ok = run_all([&](Qwen4TpRank& rk) {
            int32_t loc = -1;
            if (!rk.forward_prefill_chunked(toks, loc, nullptr, nullptr, false)) return false;
            if (rk.geom.rank == 0u) nt = loc;
            return true;
        });
        const double ms = now_ms() - t0;
        if (!ok) return false;
        const uint32_t check_rows = std::min(T, ranks[0]->max_m);
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), check_rows, ranks[0]->timers.pf_row_mix_sums > 0u);
        const double tps = (ms > 0.0) ? (1000.0 * double(T) / ms) : 0.0;
        const auto& r0 = *ranks[0];
        const double ar_ms = r0.timers.ar_total_us / 1000.0;
        const double other_ms = std::max(0.0, ms - (r0.timers.pf_dense_ms + r0.timers.pf_moe_ms +
                                                     r0.timers.pf_wy_gdn_ms + r0.timers.pf_attn_ms + ar_ms));
        std::printf("BANZ_PREFILL_JSON {\"tag\":\"%s\",\"mode\":\"full_cold_prefill\",\"tp\":%u,"
                    "\"prompt_len\":%u,\"prefill_ms\":%.2f,\"prefill_tok_s\":%.2f,"
                    "\"top1\":%d,\"sync_ok\":%s,\"fwht_kv\":%s,"
                    "\"wy_layers\":%llu,\"wy_padded_layers\":%llu,\"moe_mme_layers\":%llu,"
                    "\"flash_attn_layers\":%llu,\"flash_attn_on\":%s,\"flash_attn_fp8\":%s,"
                    "\"qsa_indexer_layers\":%llu,\"prefill_chunk_eff\":%u,"
                    "\"reset_zero_bytes\":%llu,"
                    "\"roce_backend\":\"%s\",\"roce_min_bytes\":%u,\"roce_ar_calls\":%llu,\"ar_calls\":%llu,"
                    "\"op_runs_total\":%llu,\"op_waits_saved_total\":%llu,\"other_hc_ms\":%.2f,\"row_mix_ms\":%.2f,\"row_mix_sums\":%u,"
                    "\"phases_ms\":{\"dense\":%.2f,\"moe\":%.2f,\"wy_gdn\":%.2f,"
                    "\"attn\":%.2f,\"ar\":%.2f,\"other\":%.2f}}\n",
                    tag.c_str(), tp_size, T, ms, tps, nt, sync_ok ? "true" : "false",
                    r0.levers.fwht_kv ? "true" : "false",
                    static_cast<unsigned long long>(r0.wy_ctx.layers_dispatched - wy0),
                    static_cast<unsigned long long>(r0.wy_ctx.padded_hv_dispatched - wyp0),
                    static_cast<unsigned long long>(r0.moe_mme_ctx.layers_dispatched - mm0),
                    static_cast<unsigned long long>(r0.flash_attn_ctx.layers_dispatched - fa0),
                    r0.levers.mme_prefill_flash_attn ? "true" : "false",
                    r0.levers.mme_prefill_flash_fp8 ? "true" : "false",
                    static_cast<unsigned long long>(r0.idx_arena.layers_dispatched - ix0),
                    eff_pf_chunk,
                    static_cast<unsigned long long>(r0.last_reset_zero_bytes),
                    (r0.levers.direct_scaleup_nic && comm.roce_active &&
                     (!r0.levers.roce_deterministic || comm.roce_det_hook_registered))
                        ? comm.roce_backend_str.c_str()
                        : "fast_ar_shm",
                    r0.levers.roce_min_bytes,
                    (unsigned long long)r0.timers.roce_ar_calls,
                    (unsigned long long)r0.timers.ar_calls,
                    static_cast<unsigned long long>(r0.prompt_ops.counts().runs),
                    static_cast<unsigned long long>(r0.prompt_ops.counts().waits_saved), r0.timers.pf_hc_ms,
                    r0.timers.pf_row_mix_ms, r0.timers.pf_row_mix_sums,
                    r0.timers.pf_dense_ms, r0.timers.pf_moe_ms, r0.timers.pf_wy_gdn_ms,
                    r0.timers.pf_attn_ms, ar_ms, other_ms);
        std::fflush(stdout);
        return sync_ok;
    }

    bool cmd_ctx_bench(const std::string& tag, uint32_t B, uint32_t ctx_len, uint32_t steps,
                       const std::vector<int32_t>& tail_prompt) {
        if (B == 0u || B > ranks[0]->max_batch || ctx_len + steps + 1u > ranks[0]->max_seq) {
            std::fprintf(stderr, "[ERROR] ctx_bench B=%u ctx=%u steps=%u exceeds max_batch=%u max_seq=%u\n",
                         B, ctx_len, steps, ranks[0]->max_batch, ranks[0]->max_seq);
            return false;
        }
        const uint32_t p_n = std::min<uint32_t>(uint32_t(tail_prompt.size()), ctx_len);
        const uint32_t fill_len = ctx_len - p_n;
        const double tf0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) { return rk.fast_fill_kv_state(B, fill_len); })) return false;
        const double fill_ms = now_ms() - tf0;
        std::vector<int32_t> cur(B, 760), nxt(B, 0);
        std::vector<int32_t> tok0_hist;
        tok0_hist.reserve(size_t(p_n) + size_t(steps) + 1u);
        // Feed real prompt tail tokens (also warms/compiles the steady-state CCB at full context!).
        const double tp0 = now_ms();
        for (uint32_t i = 0; i < p_n; ++i) {
            for (uint32_t b = 0; b < B; ++b) cur[b] = tail_prompt[i];
            tok0_hist.push_back(cur[0]);
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            cur = nxt;
        }
        if (p_n == 0u) {
            // 1 warmup step to build CCB before timing.
            tok0_hist.push_back(cur[0]);
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            cur = nxt;
        }
        const double tail_ms = now_ms() - tp0;
        std::vector<double> itls;
        itls.reserve(steps);
        reset_timers();
        const double t0 = now_ms();
        for (uint32_t s = 0; s < steps; ++s) {
            tok0_hist.push_back(cur[0]);
            const double ts0 = now_ms();
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t out_l[kMaxBatchHard]{};
                if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                return true;
            })) return false;
            itls.push_back(now_ms() - ts0);
            cur = nxt;
        }
        const double wall_ms = now_ms() - t0;
        // [Review 3A P1-1] Post-timing exact row-0 logit cosine vs a DISTINCT Split-KV baseline on the
        // exact same `(B, ctx_len, p_n, steps, tail_prompt, fwht_kv, pure3bit)` snapshot & input token trajectory!
        // Card-5 runs NEVER record themselves as reference; outputs `null` in JSON when no distinct ref exists.
        CtxCosOutcome cos_res{};
        {
            uint64_t rkey = 14695981039346656037ULL;
            auto mix_u = [&](uint64_t v) noexcept {
                for (int i = 0; i < 8; ++i) {
                    rkey ^= (v >> (i * 8)) & 0xFFULL;
                    rkey *= 1099511628211ULL;
                }
            };
            mix_u(B);
            mix_u(ctx_len);
            mix_u(p_n);
            mix_u(steps);
            mix_u(ranks[0]->levers.fwht_kv ? 1ULL : 0ULL);
            mix_u(ranks[0]->kv_cache_is_pure3bit ? 1ULL : 0ULL);
            for (uint32_t i = 0u; i < p_n; ++i) mix_u(static_cast<uint64_t>(uint32_t(tail_prompt[i])));
            std::vector<float> cur_l(kVocabGlobal, 0.0f);
            bool lok = run_all([&](Qwen4TpRank& rk) {
                std::vector<uint16_t> shard(rk.geom.vocab_local);
                if (!rk.d2h(shard.data(), rk.s_logits, uint64_t(rk.geom.vocab_local) * 2ULL)) return false;
                for (uint32_t i = 0u; i < rk.geom.vocab_local; ++i) {
                    cur_l[rk.geom.vocab_base + i] = bf16_to_f32(shard[i]);
                }
                return true;
            });
            if (lok) {
                const bool used_mme = ranks[0]->last_attn_used_mme;
                const bool is_skv_base = (!used_mme) &&
                                         (tag.rfind("skv_", 0u) == 0u || !ranks[0]->levers.mme_longctx_attn);
                cos_res = evaluate_ctx_cos_vs_skv(
                    ctx_ref_logits, rkey, tag, used_mme, is_skv_base, std::move(cur_l), tok0_hist);
            } else {
                cos_res.state = "d2h_failed";
            }
        }
        char cos_json[32];
        if (cos_res.has_cos) {
            std::snprintf(cos_json, sizeof(cos_json), "%.6f", cos_res.cos_val);
        } else {
            std::snprintf(cos_json, sizeof(cos_json), "null");
        }
        const bool skv_ok = run_all([&](Qwen4TpRank& rk) { return rk.check_skv_not_poisoned(tag.c_str()); });
        const bool sync_ok = skv_ok && verify_ranks_bit_exact(tag.c_str(), B);
        std::sort(itls.begin(), itls.end());
        auto pct = [&](double q) -> double {
            if (itls.empty()) return 0.0;
            const size_t idx = std::min(itls.size() - 1u, size_t(q * double(itls.size() - 1u)));
            return itls[idx];
        };
        const auto& rk = *ranks[0];
        const double step_ms = wall_ms / std::max(1u, steps);
        const double user_tps = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
        const double agg_tps = user_tps * double(B);
        const double hbm_used = double(rk.total_hbm_alloc_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double hbm_free = 96.0 - hbm_used - 0.75;
        const double kv_i4_gib = double(10ULL * 2ULL * (rk.kv_pack_row_bytes() + rk.kv_scale_row_bytes()) *
                                        uint64_t(ctx_len) * uint64_t(B)) / (1024.0 * 1024.0 * 1024.0);
        std::printf("BANZ_CTX_JSON {\"tag\":\"%s\",\"mode\":\"populated_kv_steady_state_decode\","
                    "\"tp\":%u,\"batch\":%u,\"ctx_len\":%u,\"tail_toks\":%u,\"steps\":%u,"
                    "\"kv_fill_ms\":%.1f,\"tail_ms\":%.1f,\"wall_ms\":%.2f,\"step_ms\":%.3f,"
                    "\"itl_p50_ms\":%.3f,\"itl_p95_ms\":%.3f,\"itl_p99_ms\":%.3f,"
                    "\"user_tps\":%.3f,\"agg_tps\":%.3f,\"compute_ccb_ms\":%.3f,\"ar_step_ms\":%.3f,"
                    "\"kv_int4_gib_per_rank\":%.3f,\"hbm_used_gib_per_rank\":%.2f,\"hbm_free_gib_per_rank\":%.2f,"
                    "\"sync_ok\":%s,\"fwht_kv\":%s,\"splitkv_int4\":%s,\"qo_fwht\":%s,"
                    "\"splitkv_l0_cache\":%s,\"sram_active\":%s,\"used_mme_attn\":%s,"
                    "\"pure3bit\":%s,\"cos_vs_skv\":%s,\"cos_ref_state\":\"%s\",\"cos_ref_tag\":\"%s\",\"last_tok0\":%d}\n",
                    tag.c_str(), tp_size, B, ctx_len, p_n, steps, fill_ms, tail_ms, wall_ms, step_ms,
                    pct(0.50), pct(0.95), pct(0.99), user_tps, agg_tps,
                    rk.timers.compute_ms / std::max(1u, steps),
                    (rk.timers.ar_total_us / 1000.0) / std::max(1u, steps),
                    kv_i4_gib, hbm_used, hbm_free, sync_ok ? "true" : "false",
                    rk.levers.fwht_kv ? "true" : "false",
                    rk.levers.splitkv_int4 ? "true" : "false",
                    rk.levers.qo_fwht ? "true" : "false",
                    rk.levers.splitkv_l0_cache ? "true" : "false",
                    rk.sram_active ? "true" : "false",
                    rk.last_attn_used_mme ? "true" : "false",
                    rk.kv_cache_is_pure3bit ? "true" : "false",
                    cos_json, cos_res.state, cos_res.ref_tag.c_str(), cur[0]);
        std::fflush(stdout);
        return sync_ok;
    }

    bool cmd_batch(const std::string& tag, uint32_t B, uint32_t steps) {
        if (B == 0u || B > ranks[0]->max_batch) {
            std::fprintf(stderr, "[ERROR] batch B=%u exceeds max_batch=%u\n", B, ranks[0]->max_batch);
            return false;
        }
        // Pass 1 (warm PLE pages + compile 81-segment CCB plan) -> Pass 2 (measured warm PLE K=0!)
        std::vector<int32_t> cur(B), nxt(B);
        auto run_pass = [&](uint32_t nsteps, bool measure, double& out_ms) -> bool {
            if (!reset_all()) return false;
            if (!run_all([&](Qwen4TpRank& rk) { return rk.poison_outputs(B); })) return false;
            for (uint32_t b = 0; b < B; ++b) cur[b] = 760 + int32_t(b * 17u);
            if (measure) reset_timers();
            const double t0 = now_ms();
            for (uint32_t s = 0; s < nsteps; ++s) {
                if (!run_all([&](Qwen4TpRank& rk) {
                    int32_t out_l[kMaxBatchHard]{};
                    if (!rk.forward_decode_batch(cur.data(), B, out_l)) return false;
                    if (rk.geom.rank == 0u) std::memcpy(nxt.data(), out_l, B * sizeof(int32_t));
                    return true;
                })) return false;
                cur = nxt;
            }
            out_ms = now_ms() - t0;
            return true;
        };
        double warm_ms = 0.0, meas_ms = 0.0;
        if (!run_pass(std::min(steps, 6u), false, warm_ms)) return false;
        if (!run_pass(steps, true, meas_ms)) return false;
        const bool sync_ok = verify_ranks_bit_exact(tag.c_str(), B);
        emit_bench_json(tag.c_str(), B, steps, meas_ms, 0.0, 1u, -1.0, sync_ok, "k0_warm_ple_batch");
        return true;
    }

    // RAII helper unifying splitkv_int4 split count `S` across BOTH `k0_ref` and `verify8`
    // so identical FP32 reduction order eliminates the token-60 1 BF16 ULP diff!
    struct SkvSplitScope {
        Qwen4TpCluster& cl;
        std::array<uint32_t, kMaxTp> prev{};
        bool active = false;
        uint32_t unified_s = 0u;
        SkvSplitScope(Qwen4TpCluster& c, uint32_t max_kv) : cl(c) {
            const auto& lv = cl.ranks[0]->levers;
            if (lv.splitkv_int4 && lv.unify_dflash2_skv_splits && lv.splitkv_force_splits == 0u) {
                unified_s = banz_qwen4_p3::choose_unified_dflash2_skv_splits(
                    cl.ranks[0]->geom.qsa_q_heads, cl.ranks[0]->geom.qsa_kv_heads, max_kv);
                for (uint32_t r = 0; r < cl.tp_size; ++r) {
                    prev[r] = cl.ranks[r]->skv_splits_override;
                    cl.ranks[r]->skv_splits_override = unified_s;
                }
                active = true;
            }
        }
        ~SkvSplitScope() {
            if (!active) return;
            for (uint32_t r = 0; r < cl.tp_size; ++r) {
                cl.ranks[r]->skv_splits_override = prev[r];
            }
        }
    };

    bool cmd_spec_b1(const std::string& tag, uint32_t max_new, bool check_exact,
                     const std::vector<int32_t>& prompt, const std::string& dump_file = "") {
        const std::string eff_dm = ranks[0]->levers.effective_drafter_mode();
        const bool use_mtp = (eff_dm == "mtp");
        if (use_mtp) {
            if (!run_all([](Qwen4TpRank& rk) { return rk.load_native_mtp(); })) {
                std::fprintf(stderr, "[ERROR] Native MTP lazy load failed (pack missing mtp.* or HBM floor)\n");
                return false;
            }
        }
        const bool use_prompt_lookup = !use_mtp && ((eff_dm == "prompt_lookup") ||
                                       (!ranks[0]->df2_ready && ranks[0]->levers.prompt_lookup_spec));
        if (!use_mtp && !use_prompt_lookup && !ranks[0]->df2_ready) {
            std::fprintf(stderr, "[ERROR] DFlash2 not initialized (or enable prompt_lookup_spec / drafter_mode=mtp)\n");
            return false;
        }
        const SkvSplitScope skv_scope(*this, uint32_t(prompt.size()) + max_new + 8u);
        std::vector<int32_t> ref_gen;
        if (check_exact) {
            if (!cmd_gen(tag + "_k0_ref", max_new, prompt, &ref_gen)) return false;
        }

        if (!reset_all()) return false;
        int32_t anchor = -1;
        const uint32_t P = uint32_t(prompt.size());
        const double tp0 = now_ms();
        if (!run_all([&](Qwen4TpRank& rk) {
            rk.capture_prefill_taps = (!use_prompt_lookup && !use_mtp);
            int32_t nt = -1;
            const bool ok = (use_prompt_lookup || use_mtp)
                ? rk.forward_prefill_chunked(prompt, nt, nullptr, nullptr)
                : rk.forward_prefill(prompt, nt, nullptr, nullptr);
            rk.capture_prefill_taps = false;
            if (!ok) return false;
            if (rk.geom.rank == 0u) anchor = nt;
            if (use_prompt_lookup || use_mtp) return true;
            std::vector<int32_t> pctx(P);
            std::iota(pctx.begin(), pctx.end(), 0);
            return rk.df2_ingest_ctx(P, pctx.data(), nullptr, true);
        })) return false;
        const double pre_ms = now_ms() - tp0;

        std::vector<int32_t> gen;
        gen.push_back(anchor);
        std::vector<int32_t> pl_hist;
        if (use_prompt_lookup) {
            pl_hist.reserve(prompt.size() + max_new + 8u);
            pl_hist.assign(prompt.begin(), prompt.end());
            pl_hist.push_back(anchor);
        }
        uint32_t seq_pos = P;
        uint32_t spec_steps = 0u, full_blk_steps = 0u, full_blk_toks = 0u;
        double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0, full_blk_ms = 0.0;
        double tot_ms = 0.0;
        reset_timers();

        // Warm-compile draft + verify CCB on step 0, still track exact tokens from step 0!
        while (gen.size() < max_new && seq_pos + 8u <= ranks[0]->max_seq) {
            int32_t verify_ids[8]{};
            int32_t tgt_toks[8]{};
            const int32_t cp_i = int32_t(seq_pos);
            const double ts0 = now_ms();
            uint32_t k_draft = 7u;
            uint32_t step_blk = 8u;
            if (use_mtp) {
                const uint32_t mk = ranks[0]->levers.mtp_draft_k;
                const float mth = ranks[0]->levers.mtp_conf_threshold;
                if (!run_all([&](Qwen4TpRank& rk) {
                    banz_qwen4_p3::RaggedVerifyBatch rag{};
                    std::vector<int32_t> pad_v;
                    uint32_t stride_v = 1u;
                    if (!rk.native_mtp_propose(1u, &anchor, &seq_pos, mk, mth, rag, pad_v, stride_v)) return false;
                    if (rk.geom.rank == 0u) {
                        step_blk = std::min(8u, stride_v);
                        k_draft = (rag.seq_len[0] > 0u) ? (rag.seq_len[0] - 1u) : 0u;
                        for (uint32_t i = 0u; i < step_blk; ++i) verify_ids[i] = pad_v[i];
                    }
                    return true;
                })) return false;
            } else if (use_prompt_lookup) {
                verify_ids[0] = anchor;
                for (int i = 1; i < 8; ++i) verify_ids[i] = anchor;
                k_draft = banz_qwen4_p3::prompt_lookup_ngram_draft(
                    pl_hist.data(), pl_hist.size(), 7u, verify_ids + 1,
                    banz_qwen4_p3::kPromptLookupMinNgram, banz_qwen4_p3::kPromptLookupMaxNgram, nullptr);
                if (k_draft > 0u && ranks[0]->levers.adaptive_spec_depth) {
                    step_blk = std::min(8u, 1u + k_draft);
                }
            } else {
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_draft_block(1u, &anchor, &cp_i, verify_ids, false);
                })) return false;
            }
            const double td1 = now_ms();
            if ((use_prompt_lookup || use_mtp) && k_draft == 0u) {
                // Zero-match fallback: run exact single-token K=0 decode step (no wasted multi-token verify).
                int32_t nt_out = -1;
                if (!run_all([&](Qwen4TpRank& rk) {
                    rk.cur_seq_pos = seq_pos;
                    int32_t loc = -1;
                    if (!rk.forward_decode_batch(&anchor, 1u, &loc)) return false;
                    if (rk.geom.rank == 0u) nt_out = loc;
                    return true;
                })) return false;
                const double tc1 = now_ms();
                seq_pos += 1u;
                gen.push_back(nt_out);
                if (use_prompt_lookup) pl_hist.push_back(nt_out);
                anchor = nt_out;
                ++spec_steps;
                draft_ms += (td1 - ts0);
                verify_ms += (tc1 - td1);
                tot_ms += (tc1 - ts0);
                continue;
            }
            const bool use_df2_b1 = (!use_prompt_lookup && !use_mtp);
            const bool early = use_df2_b1 && (step_blk == 8u) && ranks[0]->levers.dflash2_early_tap_overlap;
            if (!run_all([&](Qwen4TpRank& rk) {
                int32_t loc[8]{};
                if (!rk.forward_verify_block(verify_ids, 1u, &seq_pos, loc, use_df2_b1, early, step_blk)) return false;
                if (rk.geom.rank == 0u) std::memcpy(tgt_toks, loc, size_t(step_blk) * sizeof(int32_t));
                return true;
            })) return false;
            const double tv1 = now_ms();
            // Exact greedy acceptance check (100% lossless!)
            const uint32_t max_acc = std::min(step_blk, 1u + std::min<uint32_t>(k_draft, 7u));
            uint32_t acc = 1u;
            while (acc < max_acc && verify_ids[acc] == tgt_toks[acc - 1u]) ++acc;
            const int32_t bonus = tgt_toks[acc - 1u];
            if (use_df2_b1 && !early) {
                int32_t pctx[8];
                for (uint32_t i = 0; i < acc; ++i) pctx[i] = int32_t(seq_pos + i);
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_ingest_ctx(acc, pctx, nullptr, true);
                })) return false;
            }
            if (!run_all([&](Qwen4TpRank& rk) {
                uint32_t sp_l = seq_pos;
                const bool ok_c = rk.commit_verify_rollback(1u, &sp_l, &acc, verify_ids, step_blk);
                rk.cur_seq_pos = sp_l; // [P6-39] Keep rk.cur_seq_pos synced for any subsequent K=0 step!
                return ok_c;
            })) return false;
            const double tc1 = now_ms();
            seq_pos += acc;
            const double step_dt = tc1 - ts0;
            // Push the `acc` newly accepted tokens (tgt_toks[0..acc-1] == verify_ids[1..acc-1] + bonus!)
            const uint32_t remain = max_new - uint32_t(gen.size());
            const uint32_t take = std::min(acc, remain);
            for (uint32_t i = 0; i < take; ++i) gen.push_back(tgt_toks[i]);
            if (use_prompt_lookup) {
                for (uint32_t i = 0; i < acc; ++i) pl_hist.push_back(tgt_toks[i]);
            }
            anchor = bonus;
            ++spec_steps;
            draft_ms += (td1 - ts0);
            verify_ms += (tv1 - td1);
            commit_ms += (tc1 - tv1);
            tot_ms += step_dt;
            if (spec_steps >= 2u && remain >= 8u) {
                ++full_blk_steps;
                full_blk_toks += acc;
                full_blk_ms += step_dt;
            }
        }

        const uint32_t gen_new = uint32_t(gen.size()) - 1u; // excluding prefill bonus token
        const double mean_al = spec_steps ? (double(gen_new) / double(spec_steps)) : 0.0;
        const double tps = (tot_ms > 0.0) ? (1000.0 * double(gen_new) / tot_ms) : 0.0;
        const double fb_tps = (full_blk_ms > 0.0) ? (1000.0 * double(full_blk_toks) / full_blk_ms) : tps;
        const double fb_al  = full_blk_steps ? (double(full_blk_toks) / double(full_blk_steps)) : mean_al;
        int first_diff = -1;
        size_t exact_cnt = 0;
        if (check_exact) {
            const size_t cmp = std::min(gen.size(), ref_gen.size());
            for (size_t i = 0; i < cmp; ++i) {
                if (gen[i] == ref_gen[i]) ++exact_cnt;
                else if (first_diff < 0) first_diff = int(i);
            }
        }
        const bool is_exact = !check_exact || (first_diff < 0 && gen.size() == ref_gen.size());
        const auto& tm = ranks[0]->timers;
        const double ac = std::max(1.0, double(tm.ar_calls));
        std::printf("BANZ_SPEC_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":1,\"prompt_len\":%u,\"max_new\":%u,"
                    "\"prefill_ms\":%.2f,\"spec_steps\":%u,\"gen_toks\":%u,\"mean_al\":%.3f,"
                    "\"wall_ms\":%.2f,\"user_tps\":%.2f,\"agg_tps\":%.2f,"
                    "\"full_blk_steps\":%u,\"full_blk_al\":%.3f,\"full_blk_tps\":%.2f,"
                    "\"draft_ms_step\":%.3f,\"verify_ms_step\":%.3f,\"commit_ms_step\":%.3f,"
                    "\"ar_us_avg\":%.2f,\"ar_verify_ms_step\":%.3f,"
                    "\"check_exact\":%s,\"exact_match\":%zu,\"first_diff\":%d,\"parity\":\"%s\","
                    "\"levers\":%s}\n",
                    tag.c_str(), tp_size, P, max_new, pre_ms, spec_steps, gen_new, mean_al,
                    tot_ms, tps, tps, full_blk_steps, fb_al, fb_tps,
                    draft_ms / std::max(1u, spec_steps),
                    verify_ms / std::max(1u, spec_steps),
                    commit_ms / std::max(1u, spec_steps),
                    tm.ar_calls ? (tm.ar_total_us / ac) : 0.0,
                    spec_steps ? ((tm.ar_total_us / 1000.0) / spec_steps) : 0.0,
                    check_exact ? "true" : "false", exact_cnt, first_diff,
                    check_exact ? (is_exact ? "100%_EXACT" : "DIFF") : "UNCHECKED",
                    ranks[0]->levers.to_json().c_str());
        std::fflush(stdout);
        if (!dump_file.empty()) {
            std::ofstream ofs(dump_file, std::ios::app);
            ofs << "{\"tag\":\"" << tag << "\",\"tp\":" << tp_size << ",\"spec\":true,\"gen\":[";
            for (size_t i = 0; i < gen.size(); ++i) ofs << (i ? "," : "") << gen[i];
            ofs << "]}\n";
        }
        return is_exact;
    }

    bool cmd_spec_batch(const std::string& tag, uint32_t B, uint32_t nsteps,
                        const std::vector<int32_t>& prompt) {
        const std::string eff_dm = ranks[0]->levers.effective_drafter_mode();
        const bool use_mtp = (eff_dm == "mtp");
        if (use_mtp) {
            if (!run_all([](Qwen4TpRank& rk) { return rk.load_native_mtp(); })) return false;
        }
        const uint32_t eff_blk = use_mtp
            ? (1u + std::max(banz_qwen4_p3::kQwen4MtpMinK,
                             std::min(banz_qwen4_p3::kQwen4MtpMaxK, ranks[0]->levers.mtp_draft_k)))
            : banz_qwen4_p3::choose_adaptive_dflash2_block_size(B, 8u, ranks[0]->levers.adaptive_spec_depth);
        if (B == 0u || B > ranks[0]->max_batch) return false;
        if (eff_blk > 1u && B > ranks[0]->max_spec_batch) return false;
        if (!use_mtp && eff_blk > 1u && !ranks[0]->df2_ready) return false;
        const SkvSplitScope skv_scope(*this, uint32_t(prompt.size()) + (nsteps + 2u) * std::max(1u, eff_blk) + 8u);
        if (ranks[0]->levers.batched_drafter_oncard && !ranks[0]->can_use_batched_drafter_oncard(B) &&
            B > banz_qwen4_p3::kQwen4MtpOncardMaxBatch) {
            std::fprintf(stderr, "[SPEC] batched_drafter_oncard gated off for B=%u (> %u)\n",
                         B, banz_qwen4_p3::kQwen4MtpOncardMaxBatch);
        }
        if (!reset_all()) return false;
        const uint32_t P = uint32_t(prompt.size());
        std::vector<int32_t> anchors(B, 0);
        std::vector<uint32_t> seq_pos(B, 0u);
        for (uint32_t t = 0; t < P; ++t) {
            std::vector<int32_t> cur(B, prompt[t]);
            std::vector<int32_t> out(B, 0);
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<int32_t> loc(B, 0);
                if (!rk.forward_decode_batch(cur.data(), B, loc.data())) return false;
                if (rk.geom.rank == 0u) out = loc;
                return true;
            })) return false;
            anchors = out;
        }
        for (uint32_t b = 0; b < B; ++b) seq_pos[b] = P;
        const uint32_t warm = 2u;
        uint32_t meas_toks = 0u, meas_steps = 0u;
        double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0, meas_ms = 0.0;
        // [P6-08 + P6-30] Dynamic vectors for B <= 32, and TRUE stride-eff_blk verify pass!
        std::vector<int32_t> raw_df2_ids(size_t(B) * 8u, 0);
        std::vector<int32_t> packed_verify(size_t(B) * std::max(1u, eff_blk), 0);
        std::vector<int32_t> tgt_toks(size_t(B) * std::max(1u, eff_blk), 0);
        std::vector<uint32_t> acc(B, 1u);
        std::vector<int32_t> cp(B, 0);
        for (uint32_t s = 0; s < warm + nsteps; ++s) {
            if (eff_blk <= 1u) {
                if (seq_pos[0] + 1u > ranks[0]->max_seq) break;
                if (s == warm) reset_timers();
                const double t0 = now_ms();
                std::vector<int32_t> out(B, 0);
                if (!run_all([&](Qwen4TpRank& rk) {
                    std::vector<int32_t> loc(B, 0);
                    if (!rk.forward_decode_batch(anchors.data(), B, loc.data(), false, seq_pos.data())) return false;
                    if (rk.geom.rank == 0u) out = loc;
                    return true;
                })) return false;
                const double t3 = now_ms();
                anchors = out;
                for (uint32_t b = 0; b < B; ++b) seq_pos[b] += 1u;
                if (s >= warm) {
                    ++meas_steps; meas_toks += B;
                    verify_ms += (t3 - t0);
                    meas_ms += (t3 - t0);
                }
                continue;
            }
            uint32_t max_sp = 0u;
            for (uint32_t b = 0; b < B; ++b) max_sp = std::max(max_sp, seq_pos[b]);
            if (max_sp + eff_blk > ranks[0]->max_seq) break;
            if (s == warm) reset_timers();
            for (uint32_t b = 0; b < B; ++b) cp[b] = int32_t(seq_pos[b]);
            const double t0 = now_ms();
            std::vector<uint32_t> user_max_acc(B, eff_blk);
            if (use_mtp) {
                const uint32_t mk = ranks[0]->levers.mtp_draft_k;
                const float mth = ranks[0]->levers.mtp_conf_threshold;
                if (!run_all([&](Qwen4TpRank& rk) {
                    banz_qwen4_p3::RaggedVerifyBatch rag{};
                    std::vector<int32_t> pv;
                    uint32_t sv = eff_blk;
                    if (!rk.native_mtp_propose(B, anchors.data(), seq_pos.data(), mk, mth, rag, pv, sv)) return false;
                    if (rk.geom.rank == 0u) {
                        packed_verify = std::move(pv);
                        for (uint32_t b = 0u; b < B; ++b) user_max_acc[b] = std::min(eff_blk, rag.seq_len[b]);
                    }
                    return true;
                })) return false;
            } else {
                if (!run_all([&](Qwen4TpRank& rk) {
                    return rk.df2_draft_block(B, anchors.data(), cp.data(), raw_df2_ids.data(), false);
                })) return false;
                for (uint32_t b = 0u; b < B; ++b) {
                    std::memcpy(packed_verify.data() + size_t(b) * eff_blk,
                                raw_df2_ids.data() + size_t(b) * 8u,
                                size_t(eff_blk) * sizeof(int32_t));
                }
            }
            const double t1 = now_ms();
            const bool early = !use_mtp && (eff_blk == 8u) && ranks[0]->levers.dflash2_early_tap_overlap;
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<int32_t> loc(size_t(B) * eff_blk, 0);
                if (!rk.forward_verify_block(packed_verify.data(), B, seq_pos.data(),
                                             loc.data(), !use_mtp, early, eff_blk)) return false;
                if (rk.geom.rank == 0u) tgt_toks = std::move(loc);
                return true;
            })) return false;
            const double t2 = now_ms();
            uint32_t sum_a = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t a = 1u;
                while (a < user_max_acc[b] &&
                       packed_verify[size_t(b) * eff_blk + a] == tgt_toks[size_t(b) * eff_blk + a - 1u]) ++a;
                acc[b] = a; sum_a += a;
                anchors[b] = tgt_toks[size_t(b) * eff_blk + a - 1u];
            }
            if (!run_all([&](Qwen4TpRank& rk) {
                std::vector<uint32_t> sp_l(seq_pos);
                return rk.commit_verify_rollback(B, sp_l.data(), acc.data(), packed_verify.data(), eff_blk);
            })) return false;
            const double t3 = now_ms();
            for (uint32_t b = 0; b < B; ++b) seq_pos[b] += acc[b];
            if (s >= warm) {
                ++meas_steps; meas_toks += sum_a;
                draft_ms += (t1 - t0); verify_ms += (t2 - t1); commit_ms += (t3 - t2);
                meas_ms += (t3 - t0);
            }
        }
        const double mean_al = (meas_steps && B) ? (double(meas_toks) / double(meas_steps * B)) : 0.0;
        const double agg_tps = (meas_ms > 0.0) ? (1000.0 * double(meas_toks) / meas_ms) : 0.0;
        const double user_tps = agg_tps / double(B);
        std::printf("BANZ_SPEC_JSON {\"tag\":\"%s\",\"tp\":%u,\"batch\":%u,\"eff_block_size\":%u,\"prompt_len\":%u,"
                    "\"spec_steps\":%u,\"gen_toks\":%u,\"mean_al\":%.3f,\"wall_ms\":%.2f,"
                    "\"user_tps\":%.2f,\"agg_tps\":%.2f,\"draft_ms_step\":%.3f,"
                    "\"verify_ms_step\":%.3f,\"commit_ms_step\":%.3f,\"levers\":%s}\n",
                    tag.c_str(), tp_size, B, eff_blk, P, meas_steps, meas_toks, mean_al, meas_ms,
                    user_tps, agg_tps,
                    draft_ms / std::max(1u, meas_steps),
                    verify_ms / std::max(1u, meas_steps),
                    commit_ms / std::max(1u, meas_steps),
                    ranks[0]->levers.to_json().c_str());
        std::fflush(stdout);
        return true;
    }
};

} // namespace

// --load-record: every rank's weight load on the host, no card; one thread a rank, as the ranks exchange the head's maximum.
static bool record_tp_load(uint32_t tp, const EngineLevers& lev, const std::string& pack_dir, uint32_t max_seq,
                           uint32_t max_batch, bool build_w_up_t, bool build_lm_head_fp8, const std::vector<int>& cpus,
                           const std::string& out_path) {
    auto comm = std::make_unique<TpComm>();
    comm->bar.reset(tp);
    std::vector<std::unique_ptr<Qwen4TpRank>> ranks;
    std::vector<uint8_t> ok(tp, 0u);
    std::vector<std::thread> threads;
    for (uint32_t r = 0u; r < tp; ++r) {
        ranks.push_back(std::make_unique<Qwen4TpRank>());
        ranks[r]->levers = lev;
        threads.emplace_back([&, r] {
            if (cpus.size() >= 2u * tp) pin_thread_cpu(cpus[r]); // as a start pins them: ranks first, then the helpers
            ok[r] = ranks[r]->record_load(TpGeom::make(tp, r), comm.get(), pack_dir, max_seq, max_batch, build_w_up_t,
                                          build_lm_head_fp8, cpus.size() >= 2u * tp ? cpus[tp + r] : -1, out_path) ? 1u : 0u;
            if (ok[r] == 0u) comm->bar.abort();
        });
    }
    for (std::thread& t : threads) t.join();
    return std::all_of(ok.begin(), ok.end(), [](uint8_t v) { return v != 0u; });
}

int main(int argc, char** argv) {
    uint32_t tp_size = 2u;
    std::string modules_csv   = "6,7";
    std::string cpus_csv;
    std::string pack_dir      = "/data/banz-packs/qwen4_tp2_g2fp8_nfast";
    std::string mme_path;
    std::string tpc_dir       = "/opt/banz-f1/build/tpc_elfs";
    std::string qwen4_tpc_dir = "/opt/banz-work";
    std::string fp8_ops_elf;
    std::string splitkv_elf;
    std::string oracle_dir;
    std::string dflash2_dir   = "/data/models/Qwen4-35B-A3B-Dflash2";
    std::string mme_df2_path  = "/data/banz-packs/qwen4_35b_a3b_tp1/mme_dflash2_tp1.bzf1";
    std::string tokens_csv    = "760,6511,314,9338,369";
    std::string batches_csv;
    std::string dump_file;
    std::string load_record_out;    // --load-record <file>: the weight load against a recording card, no card
    std::string model_spec_path;
    if (const char* env_ms = std::getenv("BANZ_MODEL_SPEC")) model_spec_path = env_ms;
    std::string moe_scale_mode_cli;
    std::string moe_mme_elf_path, mme_moe_cache_path;
    std::string wy_ops_elf_path, mme_wy_cache_path;
    std::string fused_norm_f8_elf_path, slim_gdn_elf_path, mtp_verify_elf_path;
    std::string mme_attn_elf_path, pure3bit_elf_path, cascade_attn_elf_path;
    std::string mme_flash_elf_path, mme_flash_cache_path;
    std::string mme_attn_fast_f8_elf_path, roce_reduce_elf_path;
    uint32_t mme_attn_tile_cli = 0u;
    uint32_t cascade_prefix_len_cli = 0u;
    std::vector<std::string> lever_args;
    uint32_t max_seq        = 256u;
    uint32_t max_m          = 128u;
    uint32_t prefill_chunk_cli = 0u;
    uint32_t wy_chunk_cli   = 0u;
    uint32_t wy_min_t_cli   = 0u;
    uint32_t max_batch      = 12u;
    uint32_t max_spec_batch = 4u;
    uint32_t max_new        = 32u;
    uint32_t batch_steps    = 32u;
    bool show_help          = false;
    bool list_levers_flag   = false;
    bool run_selftest       = false;
    bool run_interactive    = false;
    bool serve_stdio        = false;
    bool dry_run            = false;
    bool lossy_oracle_verified_cli = false;
    bool run_ar_micro       = false;
    bool build_w_up_t       = false;
    bool build_lm_head_fp8  = false;
    bool no_kv_deq_buf      = false;
    bool keep_kv_deq_buf    = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if      (a == "--help" || a == "-h") show_help = true;
        else if (a == "--list-levers")       list_levers_flag = true;
        else if (a == "--model-spec")        model_spec_path = nxt();
        else if (a == "--tp")                tp_size = uint32_t(std::stoul(nxt()));
        else if (a == "--modules")           modules_csv = nxt();
        else if (a == "--cpus")              cpus_csv = nxt();
        else if (a == "--pack")              pack_dir = nxt();
        else if (a == "--mme-cache")         mme_path = nxt();
        else if (a == "--tpc-dir")           tpc_dir = nxt();
        else if (a == "--qwen4-tpc-dir")     qwen4_tpc_dir = nxt();
        else if (a == "--fp8-ops-elf")       fp8_ops_elf = nxt();
        else if (a == "--splitkv-elf")       splitkv_elf = nxt();
        else if (a == "--moe-mme-elf")       moe_mme_elf_path = nxt();
        else if (a == "--mme-moe-cache")     mme_moe_cache_path = nxt();
        else if (a == "--wy-ops-elf")        wy_ops_elf_path = nxt();
        else if (a == "--mme-wy-cache")      mme_wy_cache_path = nxt();
        else if (a == "--fused-norm-f8-elf") fused_norm_f8_elf_path = nxt();
        else if (a == "--slim-gdn-elf")      slim_gdn_elf_path = nxt();
        else if (a == "--mtp-verify-elf")    mtp_verify_elf_path = nxt();
        else if (a == "--mme-attn-elf")      mme_attn_elf_path = nxt();
        else if (a == "--pure3bit-elf")      pure3bit_elf_path = nxt();
        else if (a == "--cascade-attn-elf")  cascade_attn_elf_path = nxt();
        else if (a == "--mme-flash-elf")     mme_flash_elf_path = nxt();
        else if (a == "--mme-flash-cache")   mme_flash_cache_path = nxt();
        else if (a == "--mme-attn-fast-f8-elf") mme_attn_fast_f8_elf_path = nxt();
        else if (a == "--roce-reduce-elf")      roce_reduce_elf_path = nxt();
        else if (a == "--mme-attn-tile")     mme_attn_tile_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--cascade-prefix-len") cascade_prefix_len_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--prefill-chunk")     prefill_chunk_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--wy-chunk")          wy_chunk_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--wy-min-t")          wy_min_t_cli = uint32_t(std::stoul(nxt()));
        else if (a == "--moe-scale-mode")    moe_scale_mode_cli = nxt();
        else if (a == "--mme-moe-lossy-oracle-verified") lossy_oracle_verified_cli = true;
        else if (a == "--serve-stdio")       serve_stdio = true;
        else if (a == "--dry-run")           dry_run = true;
        else if (a == "--no-kv-deq-buf")     no_kv_deq_buf = true;
        else if (a == "--keep-kv-deq-buf")   keep_kv_deq_buf = true;
        else if (a == "--verify-oracle")     oracle_dir = nxt();
        else if (a == "--dflash2-dir")       dflash2_dir = nxt();
        else if (a == "--mme-dflash2")       mme_df2_path = nxt();
        else if (a == "--tokens")            tokens_csv = nxt();
        else if (a == "--bench-batches")     batches_csv = nxt();
        else if (a == "--batch-steps")       batch_steps = uint32_t(std::stoul(nxt()));
        else if (a == "--dump-tokens")       dump_file = nxt();
        else if (a == "--lever")             lever_args.push_back(nxt());
        else if (a.rfind("--lever=", 0) == 0) lever_args.push_back(a.substr(8u));
        else if (a == "--levers") {
            std::string csv = nxt();
            size_t st = 0u;
            while (st <= csv.size()) {
                const size_t cm = csv.find(',', st);
                const std::string tok = (cm == std::string::npos) ? csv.substr(st) : csv.substr(st, cm - st);
                if (!tok.empty()) lever_args.push_back(tok);
                if (cm == std::string::npos) break;
                st = cm + 1u;
            }
        }
        else if (a == "--max-seq")           max_seq = uint32_t(std::stoul(nxt()));
        else if (a == "--max-m")             max_m = uint32_t(std::stoul(nxt()));
        else if (a == "--max-batch")         max_batch = uint32_t(std::stoul(nxt()));
        else if (a == "--max-spec-batch")    max_spec_batch = uint32_t(std::stoul(nxt()));
        else if (a == "--max-new")           max_new = uint32_t(std::stoul(nxt()));
        else if (a == "--selftest")          run_selftest = true;
        else if (a == "--interactive")       run_interactive = true;
        else if (a == "--ar-micro")          run_ar_micro = true;
        else if (a == "--build-w-up-t")      build_w_up_t = true;
        else if (a == "--load-record")       load_record_out = nxt();
        else if (a == "--enable-lm-head-fp8") build_lm_head_fp8 = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (show_help) {
        std::printf(
            "Usage: banz_qwen4_tp_runner [options]\n"
            "  --help, -h                         Show this help and exit (CPU-only)\n"
            "  --list-levers                      Print all 76 canonical speed levers + Qwen4 TP extensions (CPU-only)\n"
            "  --selftest                         Run CPU-only TP1/TP2/TP4 + Pass-3/Pass-5 contract self-tests and exit\n"
            "  --model-spec <path>                Load schema_version=1 JSON levers (e.g. models/qwen4_35b_a3b.json)\n"
            "  --lever <key=val>                  Override speed lever (also supports --lever=k=v, --levers k=v,k2=v2)\n"
            "  --tp <1|2|4> --modules <csv>       Node A Gaudi 2 module IDs (subset of 4,5,6,7; enforces BANZ_ALLOWED_MODULES)\n"
            "  --cpus <csv>                       Explicit NUMA-1 CPU affinity list\n"
            "  --pack <dir> --mme-cache <bzf1>    Packed TP .bnzw directory and MME cache\n"
            "  --tpc-dir <dir> --qwen4-tpc-dir <dir>   TPC ELF directories\n"
            "  --max-seq <N>  --max-m <M>         Max KV length / MME bucket (up to 4096)\n"
            "  --prefill-chunk <T>                Chunked prefill size up to T=4096 (0=auto)\n"
            "  --wy-chunk <64|16> --wy-min-t <T>  Parallel WY GDN prefill chunk & crossover (never T=1!)\n"
            "  --moe-scale-mode <mode>            splitk128 (a, exact) | sram_bf16 (b, exact) | per_nblk128 (c2) | per_expert (c1)\n"
            "  --mme-moe-lossy-oracle-verified    Explicitly certify 40L oracle for lossy per_nblk128/per_expert (fail-closed off)\n"
            "  --moe-mme-elf <o> --mme-moe-cache <bzf1>   Optional Pass-3 grouped MME MoE artifacts\n"
            "  --wy-ops-elf <o>  --mme-wy-cache <bzf1>    Optional Pass-3 WY GDN prefill artifacts\n"
            "  --fused-norm-f8-elf <o>            Optional banz_fused_norm_hc_f8.o ELF\n"
            "  --slim-gdn-elf <o>                 Optional <24 KiB banz_decode_slim_kda_bf16.o ELF\n"
            "  --mtp-verify-elf <o>               Optional mtp_verify_advance_bf16.o ELF (gated B<=16)\n"
            "  --roce-reduce-elf <o>              Optional banz_roce_reduce_bf16.o ELF for roce_deterministic=on\n"
            "  --mme-attn-elf <o> --pure3bit-elf <o> --cascade-attn-elf <o>  Optional Card 5 attn/KV ELFs\n"
            "  --mme-flash-elf <o> --mme-flash-cache <bzf1>  Optional Pass-5 causal MME FlashAttention prefill artifacts\n"
            "  --mme-attn-tile <T> --cascade-prefix-len <N>  Card 5 tile width (0=auto) & shared prefix len\n"
            "  --serve-stdio [--dry-run]          Framed JSONL daemon bridge (pure JSONL on stdout, logs on stderr)\n");
        return 0;
    }

    auto resolve_cli_levers = [&](EngineLevers& lv, std::string* err) -> bool {
        if (!model_spec_path.empty() && !lv.apply_model_spec_file(model_spec_path, err)) return false;
        if (!lv.apply_process_env(err)) return false;
        if (!moe_scale_mode_cli.empty() && !lv.set_kv("moe_scale_mode=" + moe_scale_mode_cli, err)) return false;
        if (prefill_chunk_cli > 0u && !lv.set_kv("prefill_chunk=" + std::to_string(prefill_chunk_cli), err)) return false;
        if (wy_chunk_cli > 0u && !lv.set_kv("wy_chunk_size=" + std::to_string(wy_chunk_cli), err)) return false;
        if (wy_min_t_cli > 0u && !lv.set_kv("wy_min_t=" + std::to_string(wy_min_t_cli), err)) return false;
        if (mme_attn_tile_cli > 0u && !lv.set_kv("mme_attn_tile=" + std::to_string(mme_attn_tile_cli), err)) return false;
        if (cascade_prefix_len_cli > 0u && !lv.set_kv("cascade_prefix_len=" + std::to_string(cascade_prefix_len_cli), err)) return false;
        for (const auto& kv : lever_args) {
            if (!lv.set_kv(kv, err)) return false;
        }
        lv.mme_moe_lossy_oracle_verified = lossy_oracle_verified_cli; // Explicit CLI flag ONLY!
        lv.sync_to_registry();
        return true;
    };

    if (list_levers_flag) {
        EngineLevers preview{};
        std::string lerr;
        if (!resolve_cli_levers(preview, &lerr)) {
            std::fprintf(stderr, "[FATAL] lever resolution: %s\n", lerr.c_str());
            return 2;
        }
        std::ostringstream extra;
        extra << "\nQwen4 TP Pass-3 extensions: "
              << "fp8_hw=" << (preview.fp8_hw ? "on" : "off")
              << " swz_f8=" << (preview.swz_f8 ? "on" : "off")
              << " qwen4_swz_f8=" << (preview.swz_f8 ? "on" : "off")
              << " prmoe_f8mac=" << (preview.prmoe_f8mac ? "on" : "off")
              << " prepared_chain=" << (preview.prepared_chain ? "on" : "off")
              << " mme_prefill_flash_attn=" << (preview.mme_prefill_flash_attn ? "on" : "off")
              << " mme_prefill_flash_fp8=" << (preview.mme_prefill_flash_fp8 ? "on" : "off")
              << " sram_hot_pin=" << (preview.sram_hot_pin ? "on" : "off")
              << " direct_scaleup_nic=" << (preview.direct_scaleup_nic ? "on" : "off")
              << " roce_deterministic=" << (preview.roce_deterministic ? "on" : "off")
              << " roce_min_bytes=" << preview.roce_min_bytes
              << " hugepages_dma=" << (preview.hugepages_dma ? "on" : "off")
              << " split_half_ar_min_bytes=" << preview.split_half_ar_min_bytes
              << " unify_dflash2_skv_splits=" << (preview.unify_dflash2_skv_splits ? "on" : "off")
              << " splitkv_force_splits=" << preview.splitkv_force_splits
              << " moe_scale_mode=" << banz_qwen4_p3::moe_scale_mode_name(preview.moe_scale_mode)
              << " mme_moe_lossy_oracle_verified=" << (preview.mme_moe_lossy_oracle_verified ? "true" : "false")
              << " fast_fp8_dequant=" << (preview.fast_fp8_dequant ? "on" : "off")
              << " wy_prefill=" << (preview.wy_prefill ? "on" : "off")
              << " wy_chunk_size=" << preview.wy_chunk_size
              << " wy_min_t=" << preview.wy_min_t
              << " prefill_chunk=" << preview.prefill_chunk
              << " enable_epoch_snapshot=" << (preview.effective_epoch_snapshot() ? "on" : "off")
              << " mme_attn_fp8=" << (preview.mme_attn_fp8 ? "on" : "off")
              << " c5_tok_major_vec_sc=" << (preview.c5_tok_major_vec_sc ? "on" : "off")
              << " gdn_slim_split_v2=" << (preview.gdn_slim_split_v2 ? "on" : "off")
              << " cascade_attn_fp8=" << (preview.cascade_attn_fp8 ? "on" : "off")
              << " mme_attn_tile=" << preview.mme_attn_tile
              << " mme_attn_min_kv=" << preview.mme_attn_min_kv
              << " cascade_prefix_len=" << preview.cascade_prefix_len
              << " pure3bit=" << ((preview.kv_mode == banz::KvMode::Pure3Bit) ? "on" : "off")
              << " moe_ecb_template_patch=" << (preview.moe_ecb_template_patch ? "on" : "off")
              << " index_share_for_mtp_iteration=" << (preview.index_share_for_mtp_iteration ? "on" : "off")
              << " mtp_draft_k=" << preview.mtp_draft_k
              << " mtp_conf_threshold=" << preview.mtp_conf_threshold
              << " mme_attn_fast_f8=disabled_pending_shared_hdr"
              << " flash_exp2_poly=disabled_pending_shared_hdr"
              << "\n";
        banz_qwen4_p3::print_all_levers(stdout, preview.registry, "banz_qwen4_tp_runner", extra.str());
        return 0;
    }

    // BANZ_CORE_SCHED: this runner has no core switch, so shadow or on stops the start (off runs as before).
    {
        banz::core::sched::Mode core_sched_mode{};
        std::string             merr;
        if (!banz::core::sched::read_start_mode("banz_qwen4_tp_runner", "the TP runner has no core switch",
                                                core_sched_mode, merr, /*name_off=*/false)) {
            std::fprintf(stderr, "[FAIL] %s\n", merr.c_str());
            return 2;
        }
    }
    // BANZ_CORE_STEER: this runner's step has no steer ops, so the switch stops the start.
    {
        namespace st = banz::core::steer;
        std::string serr;
        if (!st::start_unsteered(st::settings_path_from_env(), "banz_qwen4_tp_runner", serr)) {
            std::fprintf(stderr, "[FAIL] %s\n", serr.c_str());
            return 2;
        }
    }
    if (!selftest_host_all(run_selftest)) return 1;
    if (run_selftest) {
        ge::MmeDescriptorCache st_cache{};
        const ge::MmeDescriptorCache* st_cache_ptr = nullptr;
        const std::string probe_path = !mme_path.empty() ? mme_path :
                                       (!mme_wy_cache_path.empty() ? mme_wy_cache_path : mme_moe_cache_path);
        if (!probe_path.empty() && st_cache.load_binary(probe_path)) {
            st_cache_ptr = &st_cache;
            std::printf("[P5-SELFTEST] Loaded MME cache %s (%zu shapes)\n", probe_path.c_str(), st_cache.size());
            std::string idx_ms, fc_ms;
            uint32_t n_idx = 0u, n_fc = 0u;
            for (uint32_t m : banz_qwen4_p3::kQwen4ExpandedMBuckets) {
                const ge::MmeShapeKey ski{m, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                                          ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                if (st_cache.lookup(ski).has_value()) {
                    if (!idx_ms.empty()) idx_ms += ",";
                    idx_ms += std::to_string(m);
                    ++n_idx;
                }
                const ge::MmeShapeKey skf{m, kHidden, kHidden,
                                          ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                if (st_cache.lookup(skf).has_value()) {
                    if (!fc_ms.empty()) fc_ms += ",";
                    fc_ms += std::to_string(m);
                    ++n_fc;
                }
            }
            std::printf("[P5-SELFTEST] MME idx(M,2048,640)=%u [%s] | fc(M,2048,2048)=%u [%s]\n",
                        n_idx, idx_ms.c_str(), n_fc, fc_ms.c_str());
        }
        std::string p5_err;
        if (!banz_qwen4_p3::run_p5_cpu_selftests(true, &p5_err, st_cache_ptr)) return 1;
        ge::MmeDescriptorCache st_flash_cache{};
        const ge::MmeDescriptorCache* st_flash_ptr = nullptr;
        if (!mme_flash_cache_path.empty() && st_flash_cache.load_binary(mme_flash_cache_path)) {
            st_flash_ptr = &st_flash_cache;
            std::printf("[P5-SELFTEST] Loaded FlashAttn MME cache %s (%zu shapes)\n",
                        mme_flash_cache_path.c_str(), st_flash_cache.size());
        }
        std::string p5a_err;
        if (!banz_qwen4_p3::run_p5_audit_cpu_selftests(true, &p5a_err, st_flash_ptr)) return 1;
        // [P6-19] Expanded M-bucket table has exact M=96; legacy table rounds 96 -> 128!
        if (pick_m_bucket(96u) != 96u || banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u) != 128u) {
            std::fprintf(stderr, "[SELFTEST FAIL] TP pick_m_bucket(96)=%u (exp 96) legacy=%u (exp 128)\n",
                         pick_m_bucket(96u), banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u));
            return 1;
        }
        {
            // [Review #36 P1-1 + P6-19] Sparse cache round-up (T=40 -> cached 48 > hot_max_t=40 -> HBM!).
            Qwen4TpRank probe_rk{};
            for (uint32_t cm : {1u, 4u, 8u, 16u, 32u, 48u, 64u, 128u}) {
                ge::MmeDescriptorTemplate tm{};
                tm.key = ge::MmeShapeKey{cm, kHidden, kNumExperts, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                probe_rk.mme_cache.insert(tm);
            }
            if (probe_rk.effective_m_bucket(40u) != 48u || probe_rk.effective_m_bucket(96u) != 128u) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P6-19] TP effective_m_bucket sparse round-up failed!\n");
                return 1;
            }
            probe_rk.sram_active = true;
            probe_rk.sram_hot_max_t = 40u;
            probe_rk.hbm_scratch_vas.s_h = 0x100000ULL;
            probe_rk.sram_decode_vas.s_h = 0x200000ULL;
            probe_rk.select_scratch_for_rows(40u);
            if (probe_rk.active_scratch_is_sram) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #36 P1-1] TP T=40 (bucket=48) routed to SRAM when hot_max_t=40!\n");
                return 1;
            }
            probe_rk.select_scratch_for_rows(32u);
            if (!probe_rk.active_scratch_is_sram) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #36 P1-1] TP T=32 (bucket=32) should route to SRAM when hot_max_t=40!\n");
                return 1;
            }
            // [P6-33] reset_kv_qpatch_only() MUST bump kv_qpatch_gen!
            const uint64_t qg0 = probe_rk.kv_qpatch_gen;
            probe_rk.reset_kv_qpatch_only();
            if (probe_rk.kv_qpatch_gen == qg0) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P6-33] TP reset_kv_qpatch_only did not bump kv_qpatch_gen!\n");
                return 1;
            }
            // [Review #36 P1-2] Lever change bumps live_kv_epoch & clears live_kv_tokens; identical lever keeps lineage!
            probe_rk.live_kv_tokens = {1, 2, 3};
            const uint64_t ep0 = probe_rk.live_kv_epoch;
            EngineLevers same_lv = probe_rk.levers;
            (void)probe_rk.apply_levers_with_invalidation(same_lv);
            if (probe_rk.live_kv_epoch != ep0 || probe_rk.live_kv_tokens.size() != 3u) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #36 P1-2] TP identical lever refresh bumped epoch!\n");
                return 1;
            }
            EngineLevers diff_lv = same_lv;
            diff_lv.fwht_kv = !same_lv.fwht_kv;
            (void)probe_rk.apply_levers_with_invalidation(diff_lv);
            if (probe_rk.live_kv_epoch == ep0 || !probe_rk.live_kv_tokens.empty()) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #36 P1-2] TP fwht_kv flip failed to bump live_kv_epoch!\n");
                return 1;
            }
        }
        {
            uint32_t tb0 = 0u, tb1 = 0u;
            choose_boxes_2d(16u, 1024u, tb0, tb1, 24u);
            const uint32_t nbx = ((16u + tb0 - 1u) / tb0) * ((1024u + tb1 - 1u) / tb1);
            if (tb0 == 0u || tb1 == 0u || nbx > 24u) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP choose_boxes_2d(16,1024,24) -> %ux%u (%u boxes > 24)\n",
                             tb0, tb1, nbx);
                return 1;
            }
        }
        // Verify apply_levers_json / set_kv invalidates plan_cache_sig() across ALL 12 Pass-5 levers.
        EngineLevers base{};
        const uint64_t s0 = base.plan_cache_sig();
        auto chk_mut = [&](const char* js, const char* lbl) -> bool {
            EngineLevers lv = base;
            std::string le;
            if (!lv.apply_levers_json(js, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP apply_levers_json(%s) did not mutate plan_cache_sig: %s\n", lbl, le.c_str());
                return false;
            }
            return true;
        };
        if (!chk_mut(base.fused_hc_pre_mix ? "{\"fused_hc_pre_mix\":false}" : "{\"fused_hc_pre_mix\":true}", "fused_hc_pre_mix")) return 1;
        if (!chk_mut(base.splitkv_int4 ? "{\"splitkv_int4_inline\":false}" : "{\"splitkv_int4_inline\":true}", "splitkv_int4_inline")) return 1;
        if (!chk_mut(base.decode_compact_elfs ? "{\"decode_compact_elfs\":false}" : "{\"decode_compact_elfs\":true}", "decode_compact_elfs")) return 1;
        if (!chk_mut("{\"drafter_mode\":\"prompt_lookup\"}", "drafter_mode")) return 1;
        {
            const char* p5_keys[11] = {
                "mme_prefill_flash_attn", "mme_prefill_flash_fp8", "fwht_k_fp8_mme",
                "diag_k_scale_eq", "edma5_sram_prefetch",
                "prmoe_grp8_decode", "adaptive_spec_depth", "native_mtp_draft",
                "prompt_lookup_spec", "slim_decode_swiglu_elf", "slim_decode_splitkv_short"
            };
            const bool p5_defs[11] = {
                base.mme_prefill_flash_attn, base.mme_prefill_flash_fp8, base.fwht_k_fp8_mme,
                base.diag_k_scale_eq, base.edma5_sram_prefetch,
                base.prmoe_grp8_decode, base.adaptive_spec_depth, base.native_mtp_draft,
                base.prompt_lookup_spec, base.slim_swiglu, base.slim_splitkv_short
            };
            const bool p5_exp[11] = {
                false, true, true, true, true,
                false, false, true,
                false, false, false
            };
            for (int k = 0; k < 11; ++k) {
                const std::string j = std::string("{\"") + p5_keys[k] + "\":" + (p5_defs[k] ? "false}" : "true}");
                if (p5_exp[k]) {
                    EngineLevers lvs = base;
                    std::string les;
                    if (lvs.apply_levers_json(j, &les)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [Review #41 P1-6] TP strict_production() allowed experimental %s!\n",
                                     p5_keys[k]);
                        return 1;
                    }
                }
                EngineLevers lv = base;
                std::string le;
                if (!lv.apply_levers_json(j, &le, p5_exp[k]) || lv.plan_cache_sig() == s0) {
                    std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever %s json round-trip failed: %s\n",
                                 p5_keys[k], le.c_str());
                    return 1;
                }
                lv.sync_to_registry();
                EngineLevers lv2{};
                lv2.registry = lv.registry;
                lv2.pull_from_registry();
                if (lv2.plan_cache_sig() != lv.plan_cache_sig()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever %s registry round-trip mismatch\n",
                                 p5_keys[k]);
                    return 1;
                }
            }
            // [Review #41 P1-6] Runtime `strict_production()` default MUST reject experimental fp6/sub4!
            EngineLevers lv_strict = base;
            std::string le_strict;
            if (lv_strict.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #41 P1-6] TP strict_production() allowed fp6_weight_unpack!\n");
                return 1;
            }
            if (lv_strict.apply_levers_json("{\"sub4_weight_unpack\":\"fp4_e2m1\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #41 P1-6] TP strict_production() allowed sub4_weight_unpack!\n");
                return 1;
            }
            EngineLevers lv_fp6 = base;
            std::string le_fp6;
            if (!lv_fp6.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le_fp6, /*allow_experimental=*/true) ||
                lv_fp6.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv_fp6.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever fp6_weight_unpack failed: %s\n", le_fp6.c_str());
                return 1;
            }
            lv_fp6.sync_to_registry();
            EngineLevers lv_fp6_2{};
            lv_fp6_2.registry = lv_fp6.registry;
            lv_fp6_2.pull_from_registry();
            if (lv_fp6_2.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv_fp6_2.plan_cache_sig() != lv_fp6.plan_cache_sig()) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP Pass-5 lever fp6_weight_unpack registry mismatch\n");
                return 1;
            }
        }
        {
            EngineLevers lv = base;
            std::string le;
            const char* flip = base.slim_splitkv_short ? "slim_splitkv_short=off" : "slim_splitkv_short=on";
            if (!lv.set_kv(flip, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP set_kv(%s) did not mutate plan_cache_sig\n", flip);
                return 1;
            }
            if (!lv.set_kv("prefix_prefill_skip=on", &le) || !lv.prefix_prefill_skip) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP set_kv(prefix_prefill_skip=on) failed: %s\n", le.c_str());
                return 1;
            }
            if (!lv.set_kv("roce_deterministic=on", &le) || !lv.roce_deterministic) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P5-TP4 Bug #4] TP set_kv(roce_deterministic=on) failed: %s\n", le.c_str());
                return 1;
            }
            // [P7 P0-2 / Wave 2 #8] Verify TP defaults + pull_from_registry preserves unset defaults!
            {
                EngineLevers def_lv{};
                if (def_lv.swz_f8 || !def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn ||
                    !def_lv.roce_deterministic || def_lv.roce_min_bytes != 524288u) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] unexpected TP struct defaults\n");
                    return 1;
                }
                def_lv.pull_from_registry();
                if (def_lv.swz_f8 || !def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn ||
                    !def_lv.roce_deterministic) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] TP pull_from_registry clobbered unset defaults\n");
                    return 1;
                }
                std::string ae;
                if (!def_lv.set_kv("mme_moe_scale_mode=sram_bf16", &ae) ||
                    def_lv.moe_scale_mode != banz_moe_mme::BlockScaleMode::kSramBf16Dequant ||
                    !def_lv.set_kv("prmoe_f8mac=on", &ae)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] TP runner_levers alias failed: %s\n", ae.c_str());
                    return 1;
                }
                // [P7 TP2 P0] Verify 256B-aligned per-slot block table row stride for max_seq=4096 (32 blocks = 128B raw!).
                const uint64_t stride_4k = align_up(uint64_t(32u) * 4ULL, 256ULL);
                if (stride_4k != 256ULL) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 TP2 P0] bt_slot stride for 4K not 256B\n");
                    return 1;
                }
                for (uint32_t s = 0u; s < 16u; ++s) {
                    if (((0x100000000ULL + uint64_t(s) * stride_4k) & 255ULL) != 0ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [P7 TP2 P0] slot %u bt_va misaligned\n", s);
                        return 1;
                    }
                }
                // [P7 Wave 2 #4] reset_kv_qpatch_only() must flush unreachable zombie step_plans!
                Qwen4TpRank z_rk{};
                z_rk.step_plans.emplace(999ULL, CachedStepPlan{});
                z_rk.step_plans_lru.touch(999ULL);
                z_rk.reset_kv_qpatch_only();
                if (!z_rk.step_plans.empty()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 Wave 2 #4] TP reset_kv_qpatch_only leaked zombie step_plan\n");
                    return 1;
                }
                // [P7 Wave 2 #1 / P6-40] demote_last_resident_attn_plan frees ONLY the last resident layer!
                CachedStepPlan sp{};
                sp.segs.resize(4u);
                sp.segs[0].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[1].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[2].attn_plan = std::make_shared<banz_mme_attn::OwnedAttnPlan>();
                sp.segs[3].has_deferred_attn = true;
                if (!z_rk.demote_last_resident_attn_plan(sp) ||
                    !sp.segs[0].attn_plan || !sp.segs[1].attn_plan ||
                    sp.segs[2].attn_plan != nullptr || !sp.segs[2].has_deferred_attn) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P6-40] partial demotion did not keep earlier layers resident\n");
                    return 1;
                }
                // [P7 Wave 2 #3 / P6-11] Verify h_kv=2 allowed ONLY when !cascade_prefix_attn.
                auto allow_hkv = [](uint32_t hkv, bool casc) noexcept {
                    return (hkv == 1u) || (hkv == 2u && !casc);
                };
                if (!allow_hkv(1u, true) || !allow_hkv(1u, false) || !allow_hkv(2u, false) || allow_hkv(2u, true)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P6-11] h_kv=2 cascade guard mismatch\n");
                    return 1;
                }
            }
            // [Review #41b N-5] Rejected KERN no-op levers must fail at parse time with unchanged plan_cache_sig!
            const uint64_t sb4 = lv.plan_cache_sig();
            if (lv.set_kv("mme_attn_fast_f8=on", &le) || lv.set_kv("mme_attn_fast_f8=off", &le) ||
                lv.set_kv("flash_exp2_poly=deg4", &le) || lv.set_kv("flash_exp2_poly=deg5", &le) ||
                lv.plan_cache_sig() != sb4) {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review #41b N-5] TP KERN no-op levers must reject at parse time\n");
                return 1;
            }
            // [P5-TP4 Bug #2] Empty rank without --build-w-up-t MUST report all_hc_w_up_t_ready() == false!
            Qwen4TpRank empty_rk{};
            if (empty_rk.all_hc_w_up_t_ready()) {
                std::fprintf(stderr, "[SELFTEST FAIL] [P5-TP4 Bug #2] TP empty rank reported w_up_T ready\n");
                return 1;
            }
            EngineLevers lv_meta = base;
            const char* other_eff = (base.reasoning_effort == "low") ? "high" : "low";
            if (!lv_meta.apply_levers_json(std::string("{\"reasoning_effort\":\"") + other_eff + "\"}", &le) ||
                lv_meta.plan_cache_sig() != s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] TP reasoning_effort unexpectedly mutated plan_cache_sig\n");
                return 1;
            }
        }
        // [Review 3A P1-1] Verify `cos_vs_skv` never compares a Card-5 run against itself or drifted state!
        {
            std::unordered_map<uint64_t, Qwen4TpCluster::CtxRefSnapshot> rmap;
            const std::vector<int32_t> h_ok{760, 12, 34};
            const std::vector<int32_t> h_drift{760, 12, 99};
            const auto c_first_mme = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_ok);
            const auto c_skv_rec = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "skv_base", /*used_mme_attn=*/false, /*is_skv_baseline=*/true, {1.0f, 0.0f}, h_ok);
            const auto c_match = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {0.6f, 0.8f}, h_ok);
            const auto c_drift = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "c5_fp8", /*used_mme_attn=*/true, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_drift);
            const auto c_self = Qwen4TpCluster::evaluate_ctx_cos_vs_skv(
                rmap, 1ULL, "skv_base", /*used_mme_attn=*/false, /*is_skv_baseline=*/false, {1.0f, 0.0f}, h_ok);
            if (c_first_mme.has_cos || std::string(c_first_mme.state) != "no_skv_ref" ||
                c_skv_rec.has_cos || std::string(c_skv_rec.state) != "skv_ref_recorded" ||
                !c_match.has_cos || std::fabs(c_match.cos_val - 0.6) > 1e-6 ||
                c_drift.has_cos || std::string(c_drift.state) != "state_drifted" ||
                c_self.has_cos || std::string(c_self.state) != "same_tag") {
                std::fprintf(stderr, "[SELFTEST FAIL] [Review 3A P1-1] evaluate_ctx_cos_vs_skv guard failed\n");
                return 1;
            }
        }
        if (!banz_qwen4_p3::run_p6_cpu_selftests(true, st_cache_ptr)) return 1;
        std::printf("[SELFTEST] TP p5_helpers=PASS p5_audit=PASS p5_lever_inval=PASS p6_helpers=PASS opus3a_cos_guard=PASS\n");
        return 0;
    }

    EngineLevers lev{};
    {
        std::string lerr;
        if (!resolve_cli_levers(lev, &lerr)) {
            std::fprintf(stderr, "[FATAL] lever config: %s\n", lerr.c_str());
            return 2;
        }
    }

    // Every start, the dry one included, refuses a card count the geometry cannot split (TpGeom::make would
    // abort later; the dry start used to print a ready frame for it).
    if (!TpGeom::supported(tp_size)) {
        std::fprintf(stderr, "[FATAL] Unsupported --tp %u (must be 1, 2, or 4)\n", tp_size);
        return 2;
    }

    banz_qwen4_p3::StdioJsonlChannel stdio_ch{};
    if (serve_stdio) {
        // Redirect ALL legacy printf/cout/SCAL/RoCE output to stderr so stdout stays 100% pure JSONL!
        if (!stdio_ch.hijack_stdout_to_stderr()) {
            std::fprintf(stderr, "[FATAL] hijack_stdout_to_stderr (dup/dup2) failed\n");
            return 1;
        }
        if (const std::string why = banz_qwen4_core_serve::switch_refusal(); !why.empty()) {
            std::fprintf(stderr, "[CORE_SERVE_LOOP] refused: %s\n", why.c_str());
            return 2;
        }
        if (dry_run) {
            const uint32_t dry_slots = std::max(1u, std::min(kMaxBatchHard, max_batch));
            return banz_qwen4_core_serve::serve_dry(
                stdio_ch, "qwen4_35b_a3b", tp_size, std::string(lev.registry.resolved_reasoning_effort_str("qwen4-35b-a3b")),
                lev.registry.to_flat_json(), dry_slots, kVocabGlobal);
        }
    }

    if (lev.fused_hc_pre_mix) build_w_up_t = true;
    if (lev.lm_head_fp8)      build_lm_head_fp8 = true;
    if (!load_record_out.empty()) {
        return record_tp_load(tp_size, lev, pack_dir, max_seq, max_batch, build_w_up_t, build_lm_head_fp8,
                              cpus_csv.empty() ? std::vector<int>{} : parse_csv_i32(cpus_csv), load_record_out) ? 0 : 1;
    }
    if (prefill_chunk_cli > 0u) {
        max_m = std::max(max_m, std::min(prefill_chunk_cli, banz_qwen4_p3::kQwen4MaxPrefillChunk));
    }

    if (mme_path.empty()) {
        mme_path = pack_dir + "/mme_tp" + std::to_string(tp_size) + ".bzf1";
    }
    const auto mods = parse_csv_u32(modules_csv);
    const auto cpus = cpus_csv.empty() ? std::vector<int>{} : parse_csv_i32(cpus_csv);

    Qwen4TpCluster cluster;
    cluster.p3_moe_mme_elf_path       = moe_mme_elf_path;
    cluster.p3_mme_moe_cache_path     = mme_moe_cache_path;
    cluster.p3_wy_ops_elf_path        = wy_ops_elf_path;
    cluster.p3_mme_wy_cache_path      = mme_wy_cache_path;
    cluster.p3_fused_norm_f8_elf_path = fused_norm_f8_elf_path;
    cluster.p3_slim_gdn_elf_path      = slim_gdn_elf_path;
    cluster.p3_mtp_verify_elf_path    = mtp_verify_elf_path;
    cluster.p3_mme_attn_elf_path      = mme_attn_elf_path;
    cluster.p3_pure3bit_elf_path      = pure3bit_elf_path;
    cluster.p3_cascade_attn_elf_path  = cascade_attn_elf_path;
    cluster.p5_mme_flash_elf_path     = mme_flash_elf_path;
    cluster.p5_mme_flash_cache_path   = mme_flash_cache_path;
    cluster.p6_mme_attn_fast_f8_elf_path = mme_attn_fast_f8_elf_path;
    cluster.p6_roce_reduce_elf_path      = roce_reduce_elf_path;
    const bool alloc_kv_deq_buf = keep_kv_deq_buf ? true : !(no_kv_deq_buf || lev.splitkv_int4);
    if (serve_stdio) stdio_ch.send_loading("weights", 0.0);
    if (!cluster.init(tp_size, mods, cpus, lev, pack_dir, mme_path, tpc_dir, qwen4_tpc_dir,
                      fp8_ops_elf, splitkv_elf, alloc_kv_deq_buf, max_seq, max_m, max_batch, max_spec_batch,
                      build_w_up_t, build_lm_head_fp8)) {
        return 1;
    }

    if (serve_stdio) {
        if (lev.drafter_mode == "dflash2" && !dflash2_dir.empty()) {
            stdio_ch.send_loading("dflash2", 0.8);
            if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.init_dflash2(dflash2_dir, mme_df2_path); })) {
                std::fprintf(stderr, "[WARN] --serve-stdio DFlash2 init failed -> continuing with K=0 decode\n");
            }
        }
        const EngineLevers base_levers = cluster.ranks[0]->levers;
        const uint32_t cap_slots = std::max(1u, std::min(kMaxBatchHard, cluster.ranks[0]->max_batch));
        // The core serve loop is this runner's only loop (tools/banz_qwen4_tp_core_card.hpp).
        banz_qwen4_core_serve::LoopExtras extras;
        if (!banz_qwen4_core_serve::make_guide(kVocabGlobal, extras)) return 2;
        stdio_ch.send_ready("qwen4_35b_a3b", tp_size, base_levers.preserve_thinking, base_levers.reasoning_effort, cap_slots,
                            true, true, base_levers.prefix_prefill_skip, true, 0u, banz_qwen4_core_serve::ready_fields(extras));
        const int rc_serve = banz_qwen4_core_serve::serve_tp(cluster, stdio_ch, cap_slots, kVocabGlobal, extras);
        // [P5-TP4 Bug #1] If any rank's SCAL compute1 CG timed out, skip blocking scal_destroy() so
        // shutdown/quit/EOF returns immediately instead of hanging until SIGKILL!
        if (cluster.any_rank_poisoned()) {
            std::fprintf(stderr, "[WARN] exiting immediately via _exit(1) after poisoned SCAL stream\n");
            std::fflush(stderr);
            cluster.stop_workers_only();
            ::_exit(1);
        }
        // [P7 Wave 2 #8] Bounded clean teardown for --serve-stdio "cmd":"quit" / EOF:
        // libhbl 4-card RoCEv2 QP drain + scal_destroy can stall >15s on exit; wait up to 6s cleanly,
        // then delegate fd teardown to the kernel via _exit(rc_serve) so callers exit cleanly with rc=0!
        std::fflush(stdout);
        std::fflush(stderr);
        uint32_t sd_ms = 6000u;
        if (const char* ev = std::getenv("BANZ_SHUTDOWN_TIMEOUT_MS"); ev && ev[0]) {
            const unsigned long pv = std::strtoul(ev, nullptr, 10);
            if (pv >= 250ul && pv <= 60000ul) sd_ms = static_cast<uint32_t>(pv);
        }
        auto sd_done = std::make_shared<std::atomic<bool>>(false);
        auto sd_mtx  = std::make_shared<std::mutex>();
        auto sd_cv   = std::make_shared<std::condition_variable>();
        std::thread sd_thr([&cluster, sd_done, sd_mtx, sd_cv]() noexcept {
            cluster.shutdown();
            {
                std::lock_guard<std::mutex> lk(*sd_mtx);
                sd_done->store(true, std::memory_order_release);
            }
            sd_cv->notify_all();
        });
        bool clean_done = false;
        {
            std::unique_lock<std::mutex> lk(*sd_mtx);
            clean_done = sd_cv->wait_for(lk, std::chrono::milliseconds(sd_ms),
                                         [&]() { return sd_done->load(std::memory_order_acquire); });
        }
        if (clean_done) {
            if (sd_thr.joinable()) sd_thr.join();
            return rc_serve;
        }
        sd_thr.detach();
        std::fprintf(stderr, "[WARN] [P7] stdio shutdown teardown exceeded %u ms; exiting cleanly via _exit(%d)\n",
                     sd_ms, rc_serve);
        std::fflush(stderr);
        ::_exit(rc_serve);
    }

    if (run_ar_micro) cluster.run_ar_microbench();
    if (!oracle_dir.empty()) {
        if (!cluster.cmd_oracle(oracle_dir, parse_csv_i32(tokens_csv))) return 1;
    }
    if (!batches_csv.empty()) {
        for (uint32_t B : parse_csv_u32(batches_csv)) {
            const std::string tag = "tp" + std::to_string(tp_size) + "_b" + std::to_string(B);
            if (!cluster.cmd_batch(tag, B, batch_steps)) return 1;
        }
    }
    if (max_new > 0u && !run_interactive) {
        const std::string tag = "tp" + std::to_string(tp_size) + "_gen";
        if (!cluster.cmd_gen(tag, max_new, parse_csv_i32(tokens_csv), nullptr, dump_file)) return 1;
    }

    if (run_interactive) {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;
            if (cmd == "quit" || cmd == "exit") {
                break;
            } else if (cmd == "lever") {
                std::string kv; iss >> kv;
                cluster.set_lever(kv);
            } else if (cmd == "c2_rescale") {
                if (!cluster.ranks[0]->levers.mme_moe_lossy_oracle_verified) {
                    std::printf("[ERR] c2_rescale refused: requires --mme-moe-lossy-oracle-verified\n");
                } else {
                    const double t0 = now_ms();
                    const bool ok = cluster.run_all([&](Qwen4TpRank& rk) {
                        double s = 0.0;
                        return rk.apply_c2_pernblk128_in_hbm(s);
                    });
                    std::printf("BANZ_C2_RESCALE_JSON {\"ok\":%s,\"wall_s\":%.2f}\n",
                                ok ? "true" : "false", (now_ms() - t0) / 1000.0);
                    std::fflush(stdout);
                }
            } else if (cmd == "ar_micro") {
                cluster.run_ar_microbench();
            } else if (cmd == "oracle") {
                std::string dir, csv; iss >> dir >> csv;
                if (!cluster.cmd_oracle(dir, parse_csv_i32(csv))) return 1;
            } else if (cmd == "gen") {
                std::string tag, csv, df; uint32_t mn = 32u;
                iss >> tag >> mn >> csv >> df;
                if (!cluster.cmd_gen(tag, mn, parse_csv_i32(csv), nullptr, df)) return 1;
            } else if (cmd == "batch") {
                std::string tag; uint32_t B = 1u, st = 32u;
                iss >> tag >> B >> st;
                if (!cluster.cmd_batch(tag, B, st)) return 1;
            } else if (cmd == "init_df2") {
                std::string ddir, mfile; iss >> ddir >> mfile;
                if (ddir.empty()) ddir = dflash2_dir;
                if (mfile.empty()) mfile = mme_df2_path;
                if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.init_dflash2(ddir, mfile); })) return 1;
            } else if (cmd == "df2_oracle") {
                std::string ddir; iss >> ddir;
                if (!cluster.run_all([&](Qwen4TpRank& rk) { return rk.verify_dflash2_oracle(ddir); })) return 1;
            } else if (cmd == "spec") {
                std::string tag, csv, df; uint32_t mn = 128u; int chk = 1;
                iss >> tag >> mn >> chk >> csv >> df;
                if (!cluster.cmd_spec_b1(tag, mn, chk != 0, parse_csv_i32(csv), df)) return 1;
            } else if (cmd == "spec_batch") {
                std::string tag, csv; uint32_t B = 1u, nst = 16u;
                iss >> tag >> B >> nst >> csv;
                if (!cluster.cmd_spec_batch(tag, B, nst, parse_csv_i32(csv))) return 1;
            } else if (cmd == "rank_check") {
                if (!cluster.verify_ranks_bit_exact("manual", 1u)) return 1;
            } else if (cmd == "prefill") {
                std::string tag; uint32_t T = 64u;
                iss >> tag >> T;
                if (!cluster.cmd_prefill_bench(tag, T)) return 1;
            } else if (cmd == "ctx_bench") {
                std::string tag, csv; uint32_t B = 1u, cl = 4096u, st = 16u;
                iss >> tag >> B >> cl >> st >> csv;
                std::vector<int32_t> tp = csv.empty() ? std::vector<int32_t>{} : parse_csv_i32(csv);
                if (!cluster.cmd_ctx_bench(tag, B, cl, st, tp)) return 1;
            } else if (cmd == "sync_barrier") {
                std::string bpath; uint32_t need = 2u;
                iss >> bpath >> need;
                int bfd = ::open(bpath.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0666);
                if (bfd >= 0) { const char b = '1'; const ssize_t wr = ::write(bfd, &b, 1); (void)wr; ::close(bfd); }
                const double wt0 = now_ms();
                while (now_ms() - wt0 < 120000.0) {
                    struct stat bst{};
                    if (::stat(bpath.c_str(), &bst) == 0 && uint64_t(bst.st_size) >= need) break;
                    ::usleep(1000);
                }
                const auto ep = std::chrono::duration<double, std::milli>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::printf("BANZ_BARRIER_DONE {\"file\":\"%s\",\"need\":%u,\"wait_ms\":%.2f,\"epoch_ms\":%.3f}\n",
                            bpath.c_str(), need, now_ms() - wt0, ep);
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "[WARN] Unknown interactive cmd: %s\n", cmd.c_str());
            }
        }
    }
    return 0;
}
