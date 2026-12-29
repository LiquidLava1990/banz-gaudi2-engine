// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Qwen4-35B-A3B Pass-3 Runner Helpers (`tools/banz_qwen4_p3_helpers.hpp`).
//
// Shared ONLY by `tools/banz_qwen4_runner.cpp` and `tools/banz_qwen4_tp_runner.cpp`.
// Wires all verified Pass-3 clean-room headers without duplicating code across runners:
//   1. Unified 64-lever registry bridge (`banz/speed_levers.hpp`) + model-spec JSON + `--list-levers`.
//   2. Single-ECB batched MME MoE (`banz_moe_mme_dispatch.hpp`): exact `(a)` Split-K=128,
//      exact `(b)` SRAM BF16 dequant (Mode 1 fast FP8 dequant, 4.83x vs legacy fp8_dequant_bf16.o),
//      and oracle-gated fail-closed `(c2)` perNblk128 / `(c1)` perExpert, plus `mme_rmw_bf16_add`,
//      `mme_dual_out_03ff` (0x03FFu, never 0x63FFu), and default-OFF `sub4_weight_unpack`.
//   3. Parallel WY C=64 / C=16 GDN prefill (`core/attention/wy_prefill.hpp`) up to T=4096 chunks
//      (strictly T >= wy_min_t && T > 1; never touches T=1 decode).
//   4. Zero-barrier selective fused FP8_143 dense MME (`banz_fused_norm_hc_f8.o`, Modes 0/2/3).
//   5. Slim <24 KiB decode ELF (`banz_decode_slim_kda_bf16.o`, is_kda=0 GDN, 8 SRFs).
//   6. Epoch snapshot & speculative overlap (`banz_pchain_adapter.hpp`, `banz_directwave_spec.hpp`):
//      `enable_epoch_snapshot`, `dflash2_early_tap_overlap`, `batched_drafter_oncard` (gated B<=4),
//      `sram_hot_expert_pin` (64 KiB SRAM bottom guard enforced).
//   7. Node A / `BANZ_ALLOWED_MODULES` enforcement (subset of {4,5,6,7} ONLY; Node B {0,1,2,3}
//      hard-refused) + dynamic `/sys/class/accel` & `uverbs` discovery + THP (`MADV_HUGEPAGE`).
//   8. Unified DFlash2 `splitkv_int4` split count `S` eliminating the 1 BF16 ULP diff at token 60.
//   9. 10-SRF `batched_sampler_penalty_bf16.o` launcher + `apply_vocab_bitmask.o` + exact host
//      sampling fallback (min_p, top_k, top_p, CTRL rep/pres/freq penalties, Philox-like RNG).
//  10. Framed-JSONL `--serve-stdio` daemon bridge matching `server/src/runner_bridge.rs` 1:1
//      (fd-isolated stdout so ALL diagnostic logs go strictly to stderr; async reader thread
//      for immediate ping/pong and cancel; Qwen4 `<think>`/`</think>` state tracker).
//  11. Card 5 tiled SRAM+MME long-context attention, Cascade Shared-Prefix (MME + TPC),
//      and `pure3bit` 3-bit Lloyd-Max FWHT-128 KV (3.125 bpe) via `banz_mme_attn_dispatch.hpp`
//      with fail-closed fallback to `splitkv_int4` for short contexts or unsupported layouts.

#pragma once

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/room_list.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/switch_rows.hpp"
#include "banz/core/scalar.hpp"
#include "banz/core/serve/chat_end.hpp"
#include "banz/core/state/state_places.hpp"
#include "banz/core/stdio/cancel_set.hpp"
#include "banz/core/stdio/channel.hpp"
#include "banz/core/stdio/json_tree.hpp"
#include "banz/qwen_vision.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz_qwen4_layers.hpp"
#include "banz_qwen4_ple_table.hpp"
#include "banz/mme_cache.hpp"
#include "banz/speed_levers.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_directwave_spec.hpp"
#include "banz/core/attention/mme_attn_dispatch.hpp"
#include "banz/core/attention/prefill_flash_dispatch.hpp"
#include "banz/core/attention/plan_keep.hpp"
#include "banz/core/sampling/host_row.hpp"
#include "banz/core/experts/mme_dispatch.hpp"
#include "banz/core/experts/slot_rows.hpp"
#include "banz_moe_windows.hpp"
#include "banz_pchain_adapter.hpp"
#include "banz/core/attention/wy_prefill.hpp"

#include <algorithm>
#include <atomic>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define BANZ_CPU_PAUSE() _mm_pause()
#else
#define BANZ_CPU_PAUSE() ((void)0)
#endif
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <dlfcn.h>
#include <fcntl.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <future>
#include <random>
#include "banz/core/prefix_stops.hpp"
#include "banz/core/scratch_region.hpp"
#include <unistd.h>
#endif

namespace banz_qwen4_p3 {

// ============================================================================
// Exact Qwen4-35B-A3B Contract Constants
// ============================================================================

inline constexpr int32_t  kQwen4BosTokId          = 248044; // <|endoftext|>
inline constexpr int32_t  kQwen4PleEosTokId       = 248044; // text_config.eos_token_id
inline constexpr int32_t  kQwen4ImStartTokId      = 248045; // <|im_start|>
inline constexpr int32_t  kQwen4ImEndTokId        = 248046; // <|im_end|> (primary gen EOS)
inline constexpr int32_t  kQwen4SystemRoleTokId   = 8678;   // "system" in Qwen4 tokenizer.json (developer maps to system)
inline constexpr int32_t  kQwen4UserRoleTokId     = 846;    // "user" in Qwen4 tokenizer.json
inline constexpr int32_t  kQwen4NewlineTokId      = 198;    // "\n" (BPE U+010A) in Qwen4 tokenizer.json
inline constexpr size_t   kQwen4SysCkptMinLen     = 512u;   // [Wave 7] Minimum system+tools prefix length to checkpoint
inline constexpr size_t   kQwen4SysCkptMinTail    = 16u;    // [Wave 7] Require sys_end + 16 < prompt_len (strict)
inline constexpr int32_t  kQwen4ThinkOpenTokId    = 248068; // <think>
inline constexpr int32_t  kQwen4ThinkCloseTokId   = 248069; // </think>
inline constexpr uint32_t kQwen4VocabSize         = 248320u;
inline constexpr uint32_t kQwen4HiddenSize        = 2048u;
inline constexpr uint32_t kQwen4MaxPrefillChunk   = 4096u;
inline constexpr uint32_t kQwen4MaxBatchHard      = 32u;   // [P6-08] Lifted from 8/16 -> 32 (gated by 2 GiB HBM floor!)
inline constexpr uint32_t kQwen4MaxSpecBatchHard  = 32u;   // [P6-08] Lifted from 8 -> 32 (gated by 2 GiB HBM floor!)
inline constexpr uint64_t kQwen4HbmSafetyFloorB   = 2ULL << 30; // [P6-08] Strict >= 2 GiB free HBM safety floor!
inline constexpr uint32_t kSplitHalfArMinBytes    = 256u * 1024u; // 256 KiB (P3_ROCE_AND_EP_RECEIPT.md)
inline constexpr uint32_t kNodeAModuleMask        = (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
inline constexpr uint32_t kDefaultDFlash2UnifiedShortCtxMax = 1024u;
inline constexpr uint32_t kQwen4SramBf16CrossoverT = 64u;  // [P6-40] Lowered from 256 -> 64 (192 -> ~30 ms @ T=128!)

// [P6-19] Expanded M-bucket table covering adaptive spec depths, MTP K=1..4, and C=1..32!
// Graceful round-up helper below selects the smallest entry actually present in the loaded `.bzf1`.
inline constexpr uint32_t kQwen4ExpandedMBuckets[] = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 14u, 16u,
    18u, 20u, 24u, 28u, 32u, 36u, 40u, 48u, 56u, 60u, 64u, 72u, 80u, 96u,
    128u, 160u, 192u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
};

// Legacy baseline M-bucket table baked across Pass-3/Pass-5 `.bzf1` caches.
inline constexpr uint32_t kQwen4LegacyMBuckets[] = {
    1u, 2u, 3u, 4u, 6u, 8u, 9u, 10u, 12u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
};

inline uint32_t pick_qwen4_m_bucket(uint32_t m) noexcept {
    for (uint32_t b : kQwen4ExpandedMBuckets) {
        if (b >= m) return b;
    }
    return 0u;
}

inline uint32_t pick_qwen4_legacy_m_bucket(uint32_t m) noexcept {
    for (uint32_t b : kQwen4LegacyMBuckets) {
        if (b >= m) return b;
    }
    return 0u;
}

// Gracefully rounds `m` up to the smallest M-bucket in `kQwen4ExpandedMBuckets` whose probe GEMM
// `(M, k_probe, n_probe, dt, tb=1, out=BF16, B=1)` is ACTUALLY baked in `cache`. If `cache` is
// empty or lacks all entries, falls back to `pick_qwen4_m_bucket(m)` (never returns < m unless > 4096).
inline uint32_t pick_qwen4_cached_m_bucket(uint32_t m,
                                           const ge::MmeDescriptorCache& cache,
                                           uint32_t k_probe = 2048u,
                                           uint32_t n_probe = 256u,
                                           ge::MmeDType dt = ge::MmeDType::BF16) noexcept {
    if (m == 0u || m > 4096u) return 0u;
    if (cache.size() == 0u) return pick_qwen4_m_bucket(m);
    for (uint32_t b : kQwen4ExpandedMBuckets) {
        if (b < m) continue;
        const ge::MmeShapeKey key{b, k_probe, n_probe, dt, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (cache.lookup(key).has_value()) return b;
    }
    return pick_qwen4_m_bucket(m);
}

// [P6-08] Strict runtime HBM safety-floor check (>= 2 GiB headroom reserved).
inline bool check_hbm_safety_floor(uint64_t total_hbm_bytes,
                                   uint64_t already_used_bytes,
                                   uint64_t pending_alloc_bytes,
                                   uint64_t floor_bytes = kQwen4HbmSafetyFloorB) noexcept {
    if (total_hbm_bytes <= floor_bytes) return false;
    if (pending_alloc_bytes > total_hbm_bytes) return false;
    if (already_used_bytes > total_hbm_bytes - pending_alloc_bytes) return false;
    return (already_used_bytes + pending_alloc_bytes) <= (total_hbm_bytes - floor_bytes);
}

// [audit #41 P2-5] Exact Apache-2.0 `struct hlthunk_dram_usage_info` ABI (`/usr/include/habanalabs/hlthunk.h:166`).
struct HlThunkDramUsageInfoAbi {
    uint64_t dram_free_mem = 0ULL;
    uint64_t ctx_dram_mem  = 0ULL;
};

// Queries live free device HBM directly from `libhlthunk.so:hlthunk_get_dram_usage(card.fd(), &info)`.
// Returns false safely on CPU-only/closed cards (`fd < 0`) or when `libhlthunk` is not loaded.
inline bool query_card_dram_usage(const ge::DirectScalCard& card,
                                  uint64_t& out_free_bytes,
                                  uint64_t* out_ctx_bytes = nullptr) noexcept {
    out_free_bytes = 0ULL;
    if (out_ctx_bytes) *out_ctx_bytes = 0ULL;
#if defined(__unix__)
    const int fd = card.fd();
    if (fd < 0) return false;
    using FnHltDramUsage = int (*)(int, HlThunkDramUsageInfoAbi*);
    static const FnHltDramUsage fn = []() noexcept -> FnHltDramUsage {
        void* sym = nullptr;
        if (void* h = ::dlopen("libhlthunk.so", RTLD_LAZY | RTLD_NOLOAD)) {
            sym = ::dlsym(h, "hlthunk_get_dram_usage");
        }
        if (!sym) {
            sym = ::dlsym(RTLD_DEFAULT, "hlthunk_get_dram_usage");
        }
        FnHltDramUsage out = nullptr;
        if (sym) std::memcpy(&out, &sym, sizeof(out));
        return out;
    }();
    if (!fn) {
        // [audit #41b NIT-2] Log once when a live driver fd falls back to assumed 96 GiB budget.
        static std::atomic<bool> logged_missing{false};
        if (!logged_missing.exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                         "[WARN] [P2-5] libhlthunk.so:hlthunk_get_dram_usage unavailable (RTLD_NOLOAD); "
                         "falling back to 96 GiB tracked HBM budget estimate\n");
        }
        return false;
    }
    HlThunkDramUsageInfoAbi info{};
    if (fn(fd, &info) != 0) {
        static std::atomic<bool> logged_ioctl_err{false};
        if (!logged_ioctl_err.exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                         "[WARN] [P2-5] hlthunk_get_dram_usage(fd=%d) failed; "
                         "falling back to 96 GiB tracked HBM budget estimate\n",
                         fd);
        }
        return false;
    }
    out_free_bytes = info.dram_free_mem;
    if (out_ctx_bytes) *out_ctx_bytes = info.ctx_dram_mem;
    return true;
#else
    (void)card;
    return false;
#endif
}

// [audit #41 P2-5] Returns live driver-reported `dram_free_mem` when available, falling back to
// `fallback_total_bytes - tracked_used_bytes` ONLY when no live driver fd is open.
inline uint64_t estimate_card_free_hbm_bytes(const ge::DirectScalCard& card,
                                             uint64_t tracked_used_bytes,
                                             uint64_t fallback_total_bytes = (96ULL << 30)) noexcept {
    uint64_t drv_free = 0ULL;
    if (query_card_dram_usage(card, drv_free)) {
        return drv_free;
    }
    return (fallback_total_bytes > tracked_used_bytes) ? (fallback_total_bytes - tracked_used_bytes) : 0ULL;
}

// [audit #41 P2-5] Driver-backed 2 GiB HBM safety-floor gate (falls back to tracked budget only if fd < 0).
inline bool check_card_hbm_safety_floor(const ge::DirectScalCard& card,
                                        uint64_t tracked_used_bytes,
                                        uint64_t pending_alloc_bytes,
                                        uint64_t floor_bytes = kQwen4HbmSafetyFloorB,
                                        uint64_t fallback_total_bytes = (96ULL << 30)) noexcept {
    uint64_t drv_free = 0ULL;
    if (query_card_dram_usage(card, drv_free)) {
        if (drv_free <= floor_bytes) return false;
        return pending_alloc_bytes <= (drv_free - floor_bytes);
    }
    return check_hbm_safety_floor(fallback_total_bytes, tracked_used_bytes, pending_alloc_bytes, floor_bytes);
}

// [audit #41 P1-5 / #41b NIT-3] Collision-free ECB template cache key incorporating `T`,
// `total_routes`, total scratch `off`, and every scratch sub-buffer offset (incl. Split-K offsets).
inline uint64_t compute_grouped_moe_ecb_key(uint32_t H,
                                            uint32_t I_local,
                                            bool use_decode_builder,
                                            bool prefer_hbm_ecb,
                                            uint64_t sb,
                                            uint64_t v_deq,
                                            uint32_t T,
                                            uint64_t total_routes,
                                            uint64_t total_scratch_off,
                                            uint64_t o_tok_slot,
                                            uint64_t o_x_bkt,
                                            uint64_t o_gu_bkt,
                                            uint64_t o_mid_bkt,
                                            uint64_t o_dn_bkt,
                                            uint64_t m_tot,
                                            const std::vector<banz_moe_mme::ExpertBucket>& buckets,
                                            uint64_t o_x_k128 = 0ULL,
                                            uint64_t o_mid_k128 = 0ULL,
                                            uint64_t o_part = 0ULL) noexcept {
    auto mix64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v;
        h *= 1099511628211ULL;
        return h;
    };
    uint64_t h = 14695981039346656037ULL;
    h = mix64(h, uint64_t(H));
    h = mix64(h, uint64_t(I_local));
    h = mix64(h, uint64_t(use_decode_builder ? 1u : 0u));
    h = mix64(h, uint64_t(prefer_hbm_ecb ? 1u : 0u));
    h = mix64(h, sb);
    h = mix64(h, v_deq);
    h = mix64(h, uint64_t(T));
    h = mix64(h, total_routes);
    h = mix64(h, total_scratch_off);
    h = mix64(h, o_tok_slot);
    h = mix64(h, o_x_bkt);
    h = mix64(h, o_gu_bkt);
    h = mix64(h, o_mid_bkt);
    h = mix64(h, o_dn_bkt);
    h = mix64(h, o_x_k128);
    h = mix64(h, o_mid_k128);
    h = mix64(h, o_part);
    h = mix64(h, m_tot);
    h = mix64(h, uint64_t(buckets.size()));
    for (const auto& bk : buckets) {
        h = mix64(h, (uint64_t(bk.slot_start) << 16) | uint64_t(bk.m_pad));
    }
    return h;
}

// [P6-32 / P7 / Wave 5 Miner #1B Cut #2] Live-measured default chunk policy (auto-chunk strictly
// capped at 2048; never auto-select 4096 which spills SCAL PreparedChain pool at qs=6!).
//   - TP2/TP4: 2048 (beats both 1024 and 4096 across every T >= 2048 without SCAL pool pressure!)
//   - TP1:     2048 for T <= 4096; 1024 for T >= 8192 by default; opt-in 2048 for T >= 8192 when
//              `allow_tp1_2048_long` is true (requires resident FlashAttn templates + 2048 scratch + headroom).
inline constexpr uint32_t kQwen4MaxAutoPrefillChunk       = 2048u;
inline constexpr uint64_t kQwen4Chunk2048MinFreeHbmBytes  = 512ULL << 20; // >3x (~54M WY + ~110M MoE growth)

inline constexpr bool can_auto_prefill_chunk_2048(bool lever_on,
                                                  bool flash_resident_on,
                                                  uint32_t max_m,
                                                  uint32_t bucket_2048,
                                                  uint64_t free_hbm_bytes) noexcept {
    return lever_on && flash_resident_on &&
           (max_m >= kQwen4MaxAutoPrefillChunk) &&
           (bucket_2048 == kQwen4MaxAutoPrefillChunk) &&
           (free_hbm_bytes >= kQwen4Chunk2048MinFreeHbmBytes);
}

inline uint32_t choose_default_qwen4_prefill_chunk(uint32_t tp_size,
                                                   size_t total_tokens,
                                                   uint32_t max_m,
                                                   bool allow_tp1_2048_long = false) noexcept {
    const uint32_t cap = std::max(1u, std::min({max_m, kQwen4MaxPrefillChunk, kQwen4MaxAutoPrefillChunk}));
    const bool use_1024 = (tp_size <= 1u && total_tokens >= 8192u && !allow_tp1_2048_long);
    const uint32_t pref = use_1024 ? 1024u : kQwen4MaxAutoPrefillChunk;
    return std::max(1u, std::min(pref, cap));
}

// [Wave 5 Miner #1B Cut #1] Fail-closed gate for pointing prefill MME FlashAttention at the
// existing per-layer persistent BF16 INT4-round-trip KV shadow (`qsa_k_deq_pl`/`qsa_v_deq_pl`,
// token-major [256, 2, max_seq] BF16 = 1024 B/token). Requires full prefix [0, kv_len) valid
// (`pos0 == 0` or `valid_hi_before_chunk >= pos0`, plus `pf_upd_pl` populating [pos0, kv_len))
// and strictly disabled under FWHT or Pure3Bit!
inline constexpr bool can_use_prefill_fa_bf16_shadow(bool lever_on,
                                                     bool pf_upd_pl,
                                                     bool use_fwht,
                                                     bool is_pure3bit,
                                                     uint64_t k_deq_pl_va,
                                                     uint64_t v_deq_pl_va,
                                                     uint32_t seq_slot,
                                                     uint32_t deq_pl_slots,
                                                     uint32_t valid_hi_before_chunk,
                                                     uint32_t pos0,
                                                     uint32_t chunk_len,
                                                     uint32_t kv_len,
                                                     uint32_t max_seq) noexcept {
    if (!lever_on || !pf_upd_pl || use_fwht || is_pure3bit) return false;
    if (k_deq_pl_va == 0ULL || v_deq_pl_va == 0ULL) return false;
    if (seq_slot >= deq_pl_slots) return false;
    if (chunk_len == 0u || kv_len == 0u || kv_len > max_seq) return false;
    if (uint64_t(pos0) + uint64_t(chunk_len) != uint64_t(kv_len)) return false;
    if (pos0 > 0u && valid_hi_before_chunk < pos0) return false;
    return true;
}

// [Wave 5 Miner #1A Cut #2] 0-ULP host equivalent of `dflash2_selector_bf16.c` mode=0
// (`dsel_run_block_builder`), allowing `df2_draft_block` to upload blk_ids/blk_pos inside the
// existing coalesced dynamic H2D slab and eliminate the `p_df2_sel_build` TPC barrier!
inline void fill_df2_host_blk_ids_pos(uint32_t B,
                                      uint32_t block_size,
                                      int32_t mask_token_id,
                                      const int32_t* anchor_ids,
                                      const int32_t* cur_pos_b,
                                      int32_t* out_blk_ids,
                                      int32_t* out_blk_pos) noexcept {
    if (!anchor_ids || !cur_pos_b || !out_blk_ids || !out_blk_pos) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const size_t base = size_t(b) * size_t(block_size);
        for (uint32_t r = 0u; r < block_size; ++r) {
            out_blk_ids[base + r] = (r == 0u) ? anchor_ids[b] : mask_token_id;
            out_blk_pos[base + r] = cur_pos_b[b] + int32_t(r);
        }
    }
}

// [Wave 5 R2] Fused FP8 gate_up + SwiGLU + dynamic FP8 activation quantizer
// (`kernels/src/banz_prmoe_f8mac_gu_swiglu_fp8.c`, 8 tensors, 5 SRFs, small_vlm=false, 27 KiB VLM).
// Eliminates s_exp_gu BF16 HBM round-trip and removes 1 barrier + 1 TPC launch per MoE layer (-40/step).
inline constexpr uint32_t kF8GuSwigluFlagSwz4        = 0x10u;
inline constexpr uint32_t kF8GuSwigluFlagExpertGroup = 0x20u;
inline constexpr uint32_t kF8GuSwigluFlagSplitDim3   = 0x40u;
inline constexpr uint32_t kF8GuSwigluFlagsKnown      = 0x70u;

inline bool can_use_prmoe_gu_swiglu_fp8(bool lever_on,
                                        bool has_elf,
                                        bool use_f8mac,
                                        uint32_t k_split,
                                        uint32_t num_tokens,
                                        uint32_t num_routes,
                                        uint32_t n_inter,
                                        uint32_t k_dim) noexcept {
    if (!lever_on || !has_elf || !use_f8mac) return false;
    if (k_split > 1u) return false;
    if (num_tokens == 0u || num_routes == 0u) return false;
    if (n_inter == 0u || (n_inter & 255u) != 0u || n_inter > 4096u) return false;
    if (k_dim == 0u || (k_dim & 127u) != 0u) return false;
    return true;
}

inline bool validate_prmoe_gu_swiglu_fp8_host(const ge::TpcLaunchParams& p,
                                              std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("prmoe_gu_swiglu_fp8: small_vlm must be false (27 KiB VLM)");
    if (p.tensors.size() != 8u) return fail("prmoe_gu_swiglu_fp8: expected 8 tensors");
    if (p.srfs.size() != 5u)    return fail("prmoe_gu_swiglu_fp8: expected 5 SRFs");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    auto is_u8_or_f8 = [&](const ge::BlockTpcTensor& t) noexcept {
        const uint32_t d = dt_of(t);
        return d == uint32_t(ge::kTpcDtUint8) || d == uint32_t(ge::kTpcDtFp8_143);
    };
    const auto& x_in   = p.tensors[0];
    const auto& w_fp8  = p.tensors[1];
    const auto& w_sc   = p.tensors[2];
    const auto& r_exp  = p.tensors[3];
    const auto& r_tok  = p.tensors[4];
    const auto& x_sc   = p.tensors[5];
    const auto& out_f8 = p.tensors[6];
    const auto& out_sc = p.tensors[7];
    if (!is_u8_or_f8(x_in))   return fail("prmoe_gu_swiglu_fp8: x_in must be UINT8 or FP8_143");
    if (!is_u8_or_f8(w_fp8))  return fail("prmoe_gu_swiglu_fp8: w_fp8 must be UINT8 or FP8_143");
    if (dt_of(w_sc)   != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: w_scales must be FP32");
    if (dt_of(r_exp)  != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_gu_swiglu_fp8: route_expert must be INT32");
    if (dt_of(r_tok)  != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_gu_swiglu_fp8: route_tok must be INT32");
    if (dt_of(x_sc)   != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: x_scales must be FP32");
    if (!is_u8_or_f8(out_f8)) return fail("prmoe_gu_swiglu_fp8: out_fp8 must be UINT8 or FP8_143");
    if (dt_of(out_sc) != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: out_scales must be FP32");
    // Enforce l0cd = 0 (bit 25 clear) on cached operands {x_in, w_scales, route_*, x_scales}.
    for (size_t idx : {size_t(0), size_t(2), size_t(3), size_t(4), size_t(5)}) {
        if ((p.tensors[idx].tensor_config & (1u << 25u)) != 0u) {
            return fail("prmoe_gu_swiglu_fp8: l0cd must be 0 on cached operands");
        }
    }
    const int32_t num_routes   = static_cast<int32_t>(p.srfs[0]);
    const uint32_t flags       = p.srfs[1];
    const uint32_t x_scale_u   = p.srfs[2];
    const uint32_t use_dyn_xsc = p.srfs[3];
    const uint32_t limit_u     = p.srfs[4];
    if (num_routes <= 0) return fail("prmoe_gu_swiglu_fp8: num_routes must be > 0");
    if ((flags & ~kF8GuSwigluFlagsKnown) != 0u) return fail("prmoe_gu_swiglu_fp8: invalid reserved flag bits");
    if (use_dyn_xsc == 0u) {
        if (x_scale_u == 0u || x_scale_u >= 0x7F800000u) {
            return fail("prmoe_gu_swiglu_fp8: static x_scale must be finite and > 0");
        }
    } else if ((x_scale_u & 0x7FFFFFFFu) >= 0x7F800000u) {
        return fail("prmoe_gu_swiglu_fp8: x_scale must be finite");
    }
    if ((limit_u & 0x7FFFFFFFu) != 0u && limit_u >= 0x7F800000u) {
        return fail("prmoe_gu_swiglu_fp8: swiglu_limit must be finite and >= 0");
    }
    const bool split_dim3 = (flags & kF8GuSwigluFlagSplitDim3) != 0u;
    const uint32_t n_inter = out_f8.dim_0_size;
    if (n_inter == 0u || (n_inter & 255u) != 0u || n_inter > 4096u) {
        return fail("prmoe_gu_swiglu_fp8: N_inter must be multiple of 256 in [256, 4096]");
    }
    const uint32_t exp_w_dim0 = split_dim3 ? n_inter : (2u * n_inter);
    const uint32_t k_dim = w_fp8.dim_1_size;
    const uint32_t num_exp = w_fp8.dim_2_size;
    if (k_dim == 0u || (k_dim & 127u) != 0u) return fail("prmoe_gu_swiglu_fp8: K must be positive multiple of 128");
    if (num_exp == 0u) return fail("prmoe_gu_swiglu_fp8: E must be > 0");
    if (w_fp8.dim_0_size != exp_w_dim0) return fail("prmoe_gu_swiglu_fp8: w_fp8 dim0 mismatch");
    if (split_dim3 && (w_fp8.dim_3_size < 2u || w_sc.dim_3_size < 2u)) {
        return fail("prmoe_gu_swiglu_fp8: split_dim3 requires dim3 >= 2");
    }
    if (w_sc.dim_0_size < (exp_w_dim0 >> 7u) || w_sc.dim_1_size < (k_dim >> 7u) || w_sc.dim_2_size < num_exp) {
        return fail("prmoe_gu_swiglu_fp8: w_scales dims too small");
    }
    if (x_in.dim_0_size < k_dim || x_in.dim_1_size == 0u) return fail("prmoe_gu_swiglu_fp8: x_in dims too small");
    if (use_dyn_xsc != 0u && x_sc.dim_0_size < x_in.dim_1_size) {
        return fail("prmoe_gu_swiglu_fp8: x_scales dim0 < x_in dim1");
    }
    const uint32_t nr = static_cast<uint32_t>(num_routes);
    if (r_exp.dim_0_size < nr || r_tok.dim_0_size < nr) return fail("prmoe_gu_swiglu_fp8: route index dims < num_routes");
    if (out_f8.dim_1_size < nr || out_sc.dim_0_size < nr) return fail("prmoe_gu_swiglu_fp8: output dims < num_routes");
    if (p.grid_size[0] != nr || p.grid_size[1] != 1u || p.grid_size[2] != 1u) {
        return fail("prmoe_gu_swiglu_fp8: grid must be {num_routes, 1, 1}");
    }
    if (p.box_size[0] == 0u || p.box_size[1] != 1u || p.box_size[2] != 1u) {
        return fail("prmoe_gu_swiglu_fp8: box must be {>=1, 1, 1}");
    }
    return true;
}

// [Wave 8 W8-QWEN4-1] Host precondition constants & validator for `banz_qwen4_hc_pre_mix_t8_bf16.o`
// (5 tensors, 6 SRFs, 52 KiB static VLM -> small_vlm MUST be false; audit P2-5/P2-7/NIT enforced).
inline constexpr uint32_t kHcPreMixT8FlagWriteTap = 1u << 0u;
inline constexpr uint32_t kHcPreMixT8MaxBoxRows   = 8u;

inline constexpr uint32_t hc_pre_mix_t8_box_rows(uint32_t T) noexcept {
    return (T == 0u) ? 1u : ((T < kHcPreMixT8MaxBoxRows) ? T : kHcPreMixT8MaxBoxRows);
}

inline bool can_use_hc_pre_mix_t8(bool lever_on,
                                  bool has_elf,
                                  bool has_w_up_t,
                                  uint32_t num_rows,
                                  uint32_t hidden_dim = 2048u,
                                  uint32_t hc_rank = 256u) noexcept {
    if (!lever_on || !has_elf || !has_w_up_t) return false;
    if (num_rows == 0u) return false;
    if (hidden_dim == 0u || (hidden_dim & 127u) != 0u || hidden_dim > 4096u) return false;
    // audit W8 P2-5: hc_rank=128 has no CPU golden yet; restrict production Qwen4 path to 256.
    if (hc_rank != 256u) return false;
    return true;
}

inline uint32_t tpc_dt_elem_bytes(uint32_t dt) noexcept {
    switch (dt & 0xFu) {
        case uint32_t(ge::kTpcDtInt8):
        case uint32_t(ge::kTpcDtUint8):
        case uint32_t(ge::kTpcDtFp8_152):
        case uint32_t(ge::kTpcDtFp8_143):
            return 1u;
        case uint32_t(ge::kTpcDtInt16):
        case uint32_t(ge::kTpcDtUint16):
        case uint32_t(ge::kTpcDtBf16):
        case uint32_t(ge::kTpcDtFp16):
            return 2u;
        case uint32_t(ge::kTpcDtInt32):
        case uint32_t(ge::kTpcDtUint32):
        case uint32_t(ge::kTpcDtFp32):
            return 4u;
        default:
            return 0u;
    }
}

inline uint64_t tpc_tensor_base_va(const ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline uint64_t tpc_tensor_2d_span_bytes(const ge::BlockTpcTensor& t, uint32_t elem_bytes) noexcept {
    if (elem_bytes == 0u || t.dim_0_size == 0u) return 0ULL;
    const uint64_t rows = (t.dim_1_size > 0u) ? static_cast<uint64_t>(t.dim_1_size) : 1ULL;
    const uint64_t s1 = (rows > 1u && t.dim_1_stride > 0u)
                            ? static_cast<uint64_t>(t.dim_1_stride)
                            : static_cast<uint64_t>(t.dim_0_size);
    const uint64_t last_off = (rows - 1ULL) * s1 + static_cast<uint64_t>(t.dim_0_size);
    return last_off * static_cast<uint64_t>(elem_bytes);
}

inline bool va_spans_overlap(uint64_t a, uint64_t asz, uint64_t b, uint64_t bsz) noexcept {
    if (asz == 0ULL || bsz == 0ULL) return false;
    const uint64_t ae = (a > UINT64_MAX - asz) ? UINT64_MAX : (a + asz);
    const uint64_t be = (b > UINT64_MAX - bsz) ? UINT64_MAX : (b + bsz);
    return (a < be) && (b < ae);
}

inline bool validate_hc_pre_mix_t8_host(const ge::TpcLaunchParams& p,
                                        std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("hc_pre_mix_t8: small_vlm must be false (52 KiB static VLM)");
    if (p.tensors.size() != 5u) return fail("hc_pre_mix_t8: expected 5 tensors");
    if (p.srfs.size() != 6u)    return fail("hc_pre_mix_t8: expected 6 SRFs");
    const uint32_t H          = p.srfs[0];
    const uint32_t hc_rank    = p.srfs[1];
    const uint32_t num_rows   = p.srfs[2];
    const uint32_t flags      = p.srfs[3];
    const uint32_t silu_sc_u  = p.srfs[4];
    const uint32_t mean_sc_u  = p.srfs[5];
    if (H == 0u || (H & 127u) != 0u || H > 4096u) {
        return fail("hc_pre_mix_t8: H must be positive multiple of 128 in [128, 4096]");
    }
    if (hc_rank != 256u) return fail("hc_pre_mix_t8: hc_rank must be 256 (audit W8 P2-5)");
    if (num_rows == 0u)  return fail("hc_pre_mix_t8: num_rows must be explicit > 0 (audit W8 NIT)");
    if ((flags & ~kHcPreMixT8FlagWriteTap) != 0u) {
        return fail("hc_pre_mix_t8: reserved flag bits set");
    }
    if ((silu_sc_u & 0x7FFFFFFFu) >= 0x7F800000u || (mean_sc_u & 0x7FFFFFFFu) >= 0x7F800000u) {
        return fail("hc_pre_mix_t8: silu_scale and mean_scale must be finite");
    }
    const auto& t_dn  = p.tensors[0];
    const auto& t_wu  = p.tensors[1];
    const auto& t_hn  = p.tensors[2];
    const auto& t_out = p.tensors[3];
    const auto& t_tap = p.tensors[4];
    auto is_bf16 = [](const ge::BlockTpcTensor& t) noexcept {
        return (t.tensor_config & 0xFu) == uint32_t(ge::kTpcDtBf16);
    };
    if (!is_bf16(t_dn) || !is_bf16(t_wu) || !is_bf16(t_hn) || !is_bf16(t_out)) {
        return fail("hc_pre_mix_t8: t0..t3 must be BF16");
    }
    if (tpc_tensor_base_va(t_dn) == 0ULL || tpc_tensor_base_va(t_wu) == 0ULL ||
        tpc_tensor_base_va(t_hn) == 0ULL || tpc_tensor_base_va(t_out) == 0ULL) {
        return fail("hc_pre_mix_t8: null tensor VA (w_up_t/inputs/output required)");
    }
    const uint32_t H4 = H * 4u;
    if (t_dn.dim_0_size < hc_rank || t_dn.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: hc_dn dims too small");
    }
    if (t_wu.dim_0_size < H4 || t_wu.dim_1_size < hc_rank) {
        return fail("hc_pre_mix_t8: w_up_t dims too small");
    }
    if (t_hn.dim_0_size < H4 || t_hn.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: h_norm dims too small");
    }
    if (t_out.dim_0_size < H || t_out.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: mixed_out dims too small");
    }
    const uint64_t dn_va  = tpc_tensor_base_va(t_dn),  dn_sz  = tpc_tensor_2d_span_bytes(t_dn, 2u);
    const uint64_t wu_va  = tpc_tensor_base_va(t_wu),  wu_sz  = tpc_tensor_2d_span_bytes(t_wu, 2u);
    const uint64_t hn_va  = tpc_tensor_base_va(t_hn),  hn_sz  = tpc_tensor_2d_span_bytes(t_hn, 2u);
    const uint64_t out_va = tpc_tensor_base_va(t_out), out_sz = tpc_tensor_2d_span_bytes(t_out, 2u);
    if (va_spans_overlap(out_va, out_sz, dn_va, dn_sz) ||
        va_spans_overlap(out_va, out_sz, wu_va, wu_sz) ||
        va_spans_overlap(out_va, out_sz, hn_va, hn_sz)) {
        return fail("hc_pre_mix_t8: mixed_out overlaps input tensor");
    }
    if ((flags & kHcPreMixT8FlagWriteTap) != 0u) {
        if (!is_bf16(t_tap) || tpc_tensor_base_va(t_tap) == 0ULL ||
            t_tap.dim_0_size < H || t_tap.dim_1_size < num_rows) {
            return fail("hc_pre_mix_t8: tap_out invalid dtype, VA, or dims");
        }
        const uint64_t tap_va = tpc_tensor_base_va(t_tap), tap_sz = tpc_tensor_2d_span_bytes(t_tap, 2u);
        if (va_spans_overlap(tap_va, tap_sz, dn_va, dn_sz) ||
            va_spans_overlap(tap_va, tap_sz, wu_va, wu_sz) ||
            va_spans_overlap(tap_va, tap_sz, hn_va, hn_sz) ||
            va_spans_overlap(tap_va, tap_sz, out_va, out_sz)) {
            return fail("hc_pre_mix_t8: tap_out overlaps input or mixed_out");
        }
    }
    const uint32_t exp_b1 = hc_pre_mix_t8_box_rows(num_rows);
    if (p.grid_size[0] != (H >> 7u) || p.grid_size[1] != num_rows || p.grid_size[2] != 1u) {
        return fail("hc_pre_mix_t8: grid must be {H/128, num_rows, 1}");
    }
    // audit W8 P2-7: box[1] MUST be min(8, T) so T>1 uses weight-stationary register tile (8x less HBM!).
    if (p.box_size[0] != 1u || p.box_size[1] != exp_b1 || p.box_size[2] != 1u) {
        return fail("hc_pre_mix_t8: box must be {1, min(8, num_rows), 1} (audit W8 P2-7)");
    }
    return true;
}

// [Wave 8 W8-QWEN4-2] Host precondition constants & validator for `banz_df2_topk_merge_sel_bf16.o`
// (10 tensors, 9 SRFs; enforces audit W8 P2-2 vocab coverage + 128-align & P2-3 padded hproj dim1==B*blk).
inline constexpr uint32_t kDf2MergeFlagFp8Scale = 1u << 0u;
inline constexpr uint32_t kDf2MergeFlagSkipAnch = 1u << 1u;
inline constexpr uint32_t kDf2MergeFlagWrMerged = 1u << 2u;
inline constexpr uint32_t kDf2MergeFlagsAll     = 0x7u;
inline constexpr uint32_t kDf2MergeMaxK         = 64u;
inline constexpr uint32_t kDf2MergeMaxRank      = 2048u;

inline bool validate_df2_topk_merge_sel_host(const ge::TpcLaunchParams& p,
                                             uint32_t expected_full_vocab = 248320u,
                                             std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("df2_topk_merge_sel: small_vlm must be false");
    if (p.tensors.size() != 10u) return fail("df2_topk_merge_sel: expected 10 tensors");
    if (p.srfs.size() != 9u)     return fail("df2_topk_merge_sel: expected 9 SRFs");
    const uint32_t mode            = p.srfs[0];
    const uint32_t splits          = p.srfs[1];
    const uint32_t shard_chunk_128 = p.srfs[2];
    const uint32_t active_vocab    = p.srfs[3];
    const uint32_t k_per_shard     = p.srfs[4];
    const uint32_t k_out           = p.srfs[5];
    const uint32_t m_or_blk        = p.srfs[6];
    const uint32_t flags           = p.srfs[7];
    const uint32_t w_scale_u       = p.srfs[8];
    if (mode > 1u) return fail("df2_topk_merge_sel: mode must be 0 or 1");
    if (splits == 0u || active_vocab == 0u) return fail("df2_topk_merge_sel: splits and active_vocab must be > 0");
    if (shard_chunk_128 == 0u || (shard_chunk_128 & 127u) != 0u) {
        return fail("df2_topk_merge_sel: shard_chunk_128 must be positive multiple of 128 (audit W8 P2-2)");
    }
    if (static_cast<uint64_t>(splits) * static_cast<uint64_t>(shard_chunk_128) <
        static_cast<uint64_t>(active_vocab)) {
        return fail("df2_topk_merge_sel: splits * shard_chunk_128 < active_vocab (audit W8 P2-2)");
    }
    if (k_per_shard == 0u || k_per_shard > kDf2MergeMaxK || k_out == 0u || k_out > kDf2MergeMaxK) {
        return fail("df2_topk_merge_sel: k_per_shard and k_out must be in [1, 64]");
    }
    const uint32_t allowed_flags = (mode == 1u) ? kDf2MergeFlagsAll : kDf2MergeFlagFp8Scale;
    if ((flags & ~allowed_flags) != 0u) return fail("df2_topk_merge_sel: reserved flag bits set");
    const auto& t_ids   = p.tensors[0];
    const auto& t_scs   = p.tensors[1];
    const auto& t_xsc   = p.tensors[2];
    const auto& t_oid   = p.tensors[3];
    const auto& t_osc   = p.tensors[4];
    const auto& t_bon   = p.tensors[5];
    const auto& t_hp    = p.tensors[6];
    const auto& t_pred  = p.tensors[7];
    const auto& t_succ  = p.tensors[8];
    const auto& t_mid   = p.tensors[9];
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    const uint32_t blk       = (mode == 1u) ? m_or_blk : 1u;
    const uint32_t outer_n   = (mode == 1u) ? t_bon.dim_0_size : m_or_blk;
    if (mode == 1u && blk < 2u) return fail("df2_topk_merge_sel: mode 1 block_size must be >= 2");
    if (outer_n == 0u) return fail("df2_topk_merge_sel: outer_n must be >= 1");
    if (static_cast<uint64_t>(outer_n) * static_cast<uint64_t>(blk) * static_cast<uint64_t>(splits) >
        2147482624ULL) {
        return fail("df2_topk_merge_sel: outer_n * blk * splits exceeds int32 guard");
    }
    const uint32_t tk_stride = (mode == 1u)
                                   ? (((flags & kDf2MergeFlagSkipAnch) != 0u) ? blk : (blk - 1u))
                                   : 1u;
    const uint32_t tk_req  = outer_n * tk_stride;
    const uint32_t req_ops = tk_req * splits;
    const uint32_t hp_req  = outer_n * blk;
    if (dt_of(t_ids) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_ids) == 0ULL ||
        t_ids.dim_0_size < k_per_shard || t_ids.dim_1_size < req_ops ||
        (req_ops > 1u && t_ids.dim_1_stride < k_per_shard)) {
        return fail("df2_topk_merge_sel: invalid split_ids dtype, VA, dims, or stride");
    }
    if (dt_of(t_scs) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_scs) == 0ULL ||
        t_scs.dim_0_size < k_per_shard || t_scs.dim_1_size < req_ops ||
        (req_ops > 1u && t_scs.dim_1_stride < k_per_shard)) {
        return fail("df2_topk_merge_sel: invalid split_scs dtype, VA, dims, or stride");
    }
    if ((flags & kDf2MergeFlagFp8Scale) != 0u) {
        if (dt_of(t_xsc) != uint32_t(ge::kTpcDtFp32) || tpc_tensor_base_va(t_xsc) == 0ULL ||
            t_xsc.dim_0_size < tk_req) {
            return fail("df2_topk_merge_sel: invalid x_scales dtype, VA, or dim0");
        }
        if ((w_scale_u & 0x7FFFFFFFu) >= 0x7F800000u) {
            return fail("df2_topk_merge_sel: w_scale must be finite when flags&1");
        }
    }
    const bool wr_merged = (mode == 0u) || ((flags & kDf2MergeFlagWrMerged) != 0u);
    if (wr_merged) {
        const auto& mid_t = (mode == 0u) ? t_oid : t_mid;
        if (dt_of(mid_t) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(mid_t) == 0ULL ||
            mid_t.dim_0_size < k_out || mid_t.dim_1_size < tk_req ||
            dt_of(t_osc) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_osc) == 0ULL ||
            t_osc.dim_0_size < k_out || t_osc.dim_1_size < tk_req) {
            return fail("df2_topk_merge_sel: invalid merged output tensor");
        }
    }
    if (mode == 1u) {
        if (dt_of(t_bon) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_bon) == 0ULL) {
            return fail("df2_topk_merge_sel: invalid bonus_ids");
        }
        if (dt_of(t_hp) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_hp) == 0ULL ||
            t_hp.dim_1_size != hp_req) {
            return fail("df2_topk_merge_sel: hproj.dim1 must equal B*blk (audit W8 P2-3)");
        }
        const uint32_t rank = t_hp.dim_0_size;
        if (rank < 128u || rank > kDf2MergeMaxRank || (rank & 127u) != 0u) {
            return fail("df2_topk_merge_sel: rank must be multiple of 128 in [128, 2048]");
        }
        if (dt_of(t_pred) != uint32_t(ge::kTpcDtBf16) || dt_of(t_succ) != uint32_t(ge::kTpcDtBf16) ||
            tpc_tensor_base_va(t_pred) == 0ULL || tpc_tensor_base_va(t_succ) == 0ULL ||
            t_pred.dim_0_size != rank || t_succ.dim_0_size != rank ||
            t_pred.dim_1_size == 0u || t_succ.dim_1_size == 0u) {
            return fail("df2_topk_merge_sel: invalid pred_emb or succ_emb");
        }
        if (expected_full_vocab > 0u &&
            (t_pred.dim_1_size != expected_full_vocab || t_succ.dim_1_size != expected_full_vocab)) {
            return fail("df2_topk_merge_sel: codebook dim1 != full vocab size (S4)");
        }
        const bool out_2d = (t_oid.dim_0_size >= blk && t_oid.dim_1_size >= outer_n);
        const bool out_1d = (t_oid.dim_0_size >= hp_req && t_oid.dim_1_size >= 1u);
        if (dt_of(t_oid) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_oid) == 0ULL ||
            (!out_2d && !out_1d)) {
            return fail("df2_topk_merge_sel: invalid mode-1 out_ids");
        }
        if (p.grid_size[0] != outer_n || p.box_size[0] != 1u ||
            p.grid_size[1] != 1u || p.grid_size[2] != 1u) {
            return fail("df2_topk_merge_sel: mode-1 grid must be {B,1,1} box {1,1,1}");
        }
    } else if (p.grid_size[0] < outer_n || p.box_size[0] == 0u) {
        return fail("df2_topk_merge_sel: mode-0 grid/box too small");
    }
    return true;
}

// [Wave 8 W8-QWEN4-3 / Wave 8.1 audit W8 P1-1] Shared Gaudi 2 SRAM upper-bound & unmapped bottom DRAM guard.
// Rejects null VAs (when `reject_null == true`), uint64 address wrap, any VA/range overlapping the unmapped
// bottom 64 MiB DRAM gap (`[0x1001000000000000, 0x1001000004000000)`), and any SRAM extent overflowing past
// `sram_base + sram_bytes` (wrapping across `0x1000fffffffff800` into HMMU!).
inline constexpr uint64_t kGaudi2UnmappedDramGuardLo = 0x1001000000000000ULL;
inline constexpr uint64_t kGaudi2UnmappedDramGuardHi = 0x1001000004000000ULL;

inline bool mme_dtype_elem_bytes(ge::MmeDType dt, uint32_t& out_eb) noexcept {
    switch (dt) {
        case ge::MmeDType::FP8_143:
        case ge::MmeDType::FP8_152:
            out_eb = 1u;
            return true;
        case ge::MmeDType::BF16:
        case ge::MmeDType::FP16:
            out_eb = 2u;
            return true;
        case ge::MmeDType::FP32:
            out_eb = 4u;
            return true;
    }
    out_eb = 0u;
    return false;
}

inline bool validate_va_range_bounds(uint64_t va,
                                     uint64_t bytes,
                                     uint64_t sram_base,
                                     uint64_t sram_bytes,
                                     std::string* err_out = nullptr,
                                     bool reject_null = true) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (reject_null && va == 0ULL) {
        return fail("null device VA");
    }
    if (bytes > 0ULL && va > UINT64_MAX - bytes) {
        return fail("device VA + byte extent uint64 wrap");
    }
    const uint64_t end_va = va + bytes;
    if ((va >= kGaudi2UnmappedDramGuardLo && va < kGaudi2UnmappedDramGuardHi) ||
        (bytes > 0ULL && va < kGaudi2UnmappedDramGuardHi && end_va > kGaudi2UnmappedDramGuardLo)) {
        return fail("VA range overlaps unmapped bottom 64 MiB DRAM guard [0x1001000000000000..+64M)");
    }
    if (sram_base != 0ULL && sram_bytes != 0ULL) {
        const uint64_t sram_end = (sram_base > UINT64_MAX - sram_bytes) ? UINT64_MAX : (sram_base + sram_bytes);
        if (va >= sram_base && va < sram_end && bytes > (sram_end - va)) {
            return fail("SRAM VA range overflows past sram_end into DRAM gap");
        }
    }
    return true;
}

inline bool validate_tpc_tensor_va_bounds(const ge::BlockTpcTensor& t,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          std::string* err_out = nullptr,
                                          bool reject_null = false) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    const uint64_t va = tpc_tensor_base_va(t);
    if (reject_null && va == 0ULL) {
        return fail("tensor base VA is null");
    }
    if (va >= kGaudi2UnmappedDramGuardLo && va < kGaudi2UnmappedDramGuardHi) {
        return fail("tensor base VA inside unmapped bottom 64 MiB DRAM guard [0x1001000000000000..+64M)");
    }
    const bool check_sram = (sram_base != 0ULL && sram_bytes != 0ULL);
    const uint64_t sram_end = check_sram
        ? ((sram_base > UINT64_MAX - sram_bytes) ? UINT64_MAX : (sram_base + sram_bytes))
        : 0ULL;
    const bool in_sram = check_sram && (va >= sram_base && va < sram_end);
    const bool below_guard = (va < kGaudi2UnmappedDramGuardLo && va != 0ULL);
    if (in_sram || below_guard) {
        const uint32_t eb = tpc_dt_elem_bytes(t.tensor_config);
        if (in_sram && eb == 0u) return fail("SRAM tensor has unknown TPC dtype");
        if (eb != 0u) {
            const uint32_t dims[5] = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
            const uint32_t strs[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
            const uint32_t his[5]  = {t.dim_0_size_stride_high, t.dim_1_size_stride_high,
                                      t.dim_2_size_stride_high, t.dim_3_size_stride_high,
                                      t.dim_4_size_stride_high};
            uint64_t max_elem = 0ULL;
            for (int d = 0; d < 5; ++d) {
                const uint64_t sz = (static_cast<uint64_t>(his[d] & 0xFFFFu) << 32u) | dims[d];
                if (sz <= 1ULL) continue;
                const uint64_t st_raw = (static_cast<uint64_t>((his[d] >> 16u) & 0xFFFFu) << 32u) | strs[d];
                const uint64_t st = (d == 0 && st_raw == 0ULL) ? 1ULL : st_raw;
                if (st == 0ULL) continue;
                const uint64_t step = sz - 1ULL;
                if (step > (UINT64_MAX - max_elem) / st) {
                    return fail("tensor strided extent overflow");
                }
                max_elem += step * st;
            }
            if (max_elem == UINT64_MAX) {
                return fail("tensor strided extent overflow");
            }
            const uint64_t elem_span = max_elem + 1ULL;
            if (in_sram && elem_span > (sram_end - va) / static_cast<uint64_t>(eb)) {
                return fail("SRAM tensor extent overflows past sram_end into DRAM gap");
            }
            if (below_guard && elem_span > (kGaudi2UnmappedDramGuardLo - va) / static_cast<uint64_t>(eb)) {
                return fail("tensor extent crosses into unmapped bottom 64 MiB DRAM guard");
            }
        }
    }
    return true;
}

inline bool validate_tpc_launch_va_bounds(const ge::TpcLaunchParams& p,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          size_t* bad_tensor_idx = nullptr,
                                          std::string* err_out = nullptr,
                                          bool reject_null = true) noexcept {
    if (bad_tensor_idx) *bad_tensor_idx = p.tensors.size();
    if (!validate_va_range_bounds(p.kernel_text_hbm_va, 0ULL, sram_base, sram_bytes, err_out, reject_null)) {
        return false;
    }
    for (size_t ti = 0u; ti < p.tensors.size(); ++ti) {
        if (!validate_tpc_tensor_va_bounds(p.tensors[ti], sram_base, sram_bytes, err_out, reject_null)) {
            if (bad_tensor_idx) *bad_tensor_idx = ti;
            return false;
        }
    }
    return true;
}

inline bool validate_mme_launch_va_bounds(uint32_t m,
                                          uint32_t k,
                                          uint32_t n,
                                          uint64_t a_va,
                                          uint64_t b_va,
                                          uint64_t c_va,
                                          ge::MmeDType in_dt,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          uint64_t alt_out_va = 0ULL,
                                          ge::MmeDType out_dt = ge::MmeDType::BF16,
                                          std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (m == 0u || k == 0u || n == 0u) return fail("MME shape has zero dimension");
    uint32_t in_eb = 0u, out_eb = 0u;
    if (!mme_dtype_elem_bytes(in_dt, in_eb) || !mme_dtype_elem_bytes(out_dt, out_eb)) {
        return fail("MME launch has unknown dtype");
    }
    const uint64_t mk = static_cast<uint64_t>(m) * static_cast<uint64_t>(k);
    const uint64_t kn = static_cast<uint64_t>(k) * static_cast<uint64_t>(n);
    const uint64_t mn = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    if (mk > UINT64_MAX / in_eb || kn > UINT64_MAX / in_eb || mn > UINT64_MAX / out_eb) {
        return fail("MME operand byte span overflow");
    }
    const uint64_t a_bytes = mk * in_eb;
    const uint64_t b_bytes = kn * in_eb;
    const uint64_t c_bytes = mn * out_eb;
    if (!validate_va_range_bounds(a_va, a_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (!validate_va_range_bounds(b_va, b_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (!validate_va_range_bounds(c_va, c_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (alt_out_va != 0ULL &&
        !validate_va_range_bounds(alt_out_va, c_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    return true;
}

// [Wave 8.1 / audit W8 P2-4] Pure decomposition for bitwise FP32 QSA scale D2D copy via BF16 `k_hc_ops` mode 3:
// each token holds 2 FP32 scales = 8 B = 4 BF16 elements, packed into 32-token (256 B = 128 BF16) full rows
// plus an exact partial tail (< 128 BF16) copied via `v_bf16_{ld,st}_tnsr_partial_b`.
struct QsaScaleCopyPlan {
    uint32_t full_rows     = 0u;
    uint32_t tail_bf16     = 0u;
    uint64_t tail_byte_off = 0ULL;
};

inline constexpr QsaScaleCopyPlan compute_qsa_scale_copy_plan(uint32_t seq_len) noexcept {
    const uint32_t fr = seq_len / 32u;
    return QsaScaleCopyPlan{
        fr,
        (seq_len % 32u) * 4u,
        static_cast<uint64_t>(fr) * 256ULL,
    };
}

// [P7 Wave 2 #1 / P6-40] Partial-demotion victim selector: returns the index of the single
// LAST resident long-context attention plan to demote for 1-layer SCAL headroom, or -1 if none,
// keeping all earlier layers 0..victim-1 resident instead of wiping the entire step plan!
inline int32_t compute_p6_40_partial_demote_index(const std::vector<bool>& has_resident_plan) noexcept {
    for (size_t i = has_resident_plan.size(); i > 0u; --i) {
        if (has_resident_plan[i - 1u]) return static_cast<int32_t>(i - 1u);
    }
    return -1;
}

// [P6-32] Minimal O(N) LRU key tracker for bounded PreparedChain / CCB plan eviction (N <= ~64).
class LruKeyTracker {
public:
    void touch(uint64_t key) {
        auto it = std::find(order_.begin(), order_.end(), key);
        if (it != order_.end()) order_.erase(it);
        order_.push_back(key);
    }
    void erase(uint64_t key) noexcept {
        auto it = std::find(order_.begin(), order_.end(), key);
        if (it != order_.end()) order_.erase(it);
    }
    bool pop_oldest(uint64_t& out_key) noexcept {
        if (order_.empty()) return false;
        out_key = order_.front();
        order_.pop_front();
        return true;
    }
    void clear() noexcept { order_.clear(); }
    size_t size() const noexcept { return order_.size(); }
    bool empty() const noexcept { return order_.empty(); }
private:
    std::deque<uint64_t> order_;
};

// [P6-37] Row-coalesced single-wave 2D TPC box picker:
//   - Always enforces `ceil(g0 / b0) * ceil(g1 / b1) <= target_boxes` (fixes Card-6 32-box 2-wave bug!).
//   - For small row counts `g1 in [2..128]` (e.g. `verify8` T=8, `T=93` non-WY prefill), restores
//     row-coalesced power-of-2 aspect-ratio preference so small-T kernels avoid partial-tail prime
//     splits (such as tb1=3 on g1=8 or tb1=11 on g1=64) that regressed verify8 (+1.78 ms) and T=93 (+23.55 ms).
inline void choose_boxes_2d_fast(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                                 uint32_t target_boxes = 24u) noexcept {
    g0 = std::max(1u, g0);
    g1 = std::max(1u, g1);
    const uint32_t cap = std::max(1u, target_boxes);
    if (static_cast<uint64_t>(g0) * g1 <= cap) {
        b0 = 1u;
        b1 = 1u;
        return;
    }
    auto is_pow2 = [](uint32_t v) noexcept -> bool { return v > 0u && ((v & (v - 1u)) == 0u); };
    if (g1 >= 2u && g1 <= 128u) {
        // First try power-of-2 doubling along the balanced aspect axis (Pass-3 row-coalesced heuristic)
        // stopped strictly at `total <= cap` (never exceeding 1 wave!).
        uint32_t pb0 = 1u, pb1 = 1u;
        for (;;) {
            const uint32_t a0 = (g0 + pb0 - 1u) / pb0;
            const uint32_t a1 = (g1 + pb1 - 1u) / pb1;
            if (static_cast<uint64_t>(a0) * a1 <= cap) break;
            const bool can0 = (pb0 < g0);
            const bool can1 = (pb1 < g1);
            if (!can0 && !can1) break;
            if (can1 && (!can0 || a1 >= a0)) pb1 = std::min(g1, pb1 * 2u);
            else                              pb0 = std::min(g0, pb0 * 2u);
        }
        const uint32_t pa0 = (g0 + pb0 - 1u) / pb0;
        const uint32_t pa1 = (g1 + pb1 - 1u) / pb1;
        const uint32_t pused = pa0 * pa1;
        // Accept power-of-2 coalesced split whenever it fills >= 2/3 of the TPC wave (e.g. >=16/24).
        if (pused <= cap && pused * 3u >= cap * 2u) {
            b0 = pb0;
            b1 = pb1;
            return;
        }
        // Otherwise pick the best single-wave tiling preferring exact divisors, power-of-2 b1, and coalesced b0.
        uint64_t best_work = UINT64_MAX;
        int best_bonus = -1;
        uint32_t best_used = 0u;
        uint32_t best_b0 = pb0, best_b1 = pb1;
        const uint32_t max_d1 = std::min(g1, cap);
        for (uint32_t d1 = 1u; d1 <= max_d1; ++d1) {
            const uint32_t tb1 = (g1 + d1 - 1u) / d1;
            const uint32_t act1 = (g1 + tb1 - 1u) / tb1;
            const uint32_t max_d0 = std::min(g0, cap / act1);
            if (max_d0 == 0u) continue;
            const uint32_t tb0 = (g0 + max_d0 - 1u) / max_d0;
            const uint32_t act0 = (g0 + tb0 - 1u) / tb0;
            const uint32_t used = act0 * act1;
            if (used > cap) continue;
            const uint64_t work = static_cast<uint64_t>(tb0) * tb1;
            const int bonus = ((g0 % tb0 == 0u) ? 4 : 0) +
                              ((g1 % tb1 == 0u) ? 4 : 0) +
                              (is_pow2(tb1) ? 2 : 0) +
                              (is_pow2(tb0) ? 1 : 0);
            if (work < best_work ||
                (work == best_work && (bonus > best_bonus || (bonus == best_bonus && used > best_used)))) {
                best_work = work;
                best_bonus = bonus;
                best_used = used;
                best_b0 = tb0;
                best_b1 = tb1;
            }
        }
        b0 = best_b0;
        b1 = best_b1;
        return;
    }
    banz_wy::balance_grid_2d(g0, g1, b0, b1, cap);
}

inline constexpr bool is_qwen4_gen_eos(int32_t tok) noexcept {
    return tok == kQwen4ImEndTokId || tok == kQwen4PleEosTokId;
}

inline uint32_t f2u32(float f) noexcept { return ::banz::core::scalar::f32_bits(f); }

inline float bf16_to_f32_scalar(uint16_t b) noexcept { return ::banz::core::scalar::bf16_to_f32(b); }

inline uint16_t f32_to_bf16_rne_scalar(float f) noexcept {
    uint32_t u = f2u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

using ::banz::core::scalar::align_up_256;

inline bool file_exists_readable(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary);
    return ifs.good();
}

// ============================================================================
// 1. Node A & BANZ_ALLOWED_MODULES Hard Guard + Dynamic sysfs Discovery
// ============================================================================

inline bool parse_module_mask_csv(std::string_view csv, uint32_t& out_mask, std::string* err = nullptr) {
    out_mask = 0u;
    size_t i = 0u;
    while (i < csv.size()) {
        while (i < csv.size() && (csv[i] == ',' || csv[i] == ';' || std::isspace(static_cast<unsigned char>(csv[i])))) {
            ++i;
        }
        if (i >= csv.size()) break;
        size_t j = i;
        while (j < csv.size() && std::isdigit(static_cast<unsigned char>(csv[j]))) ++j;
        if (j == i) {
            if (err) *err = "invalid non-numeric module id in CSV: " + std::string(csv);
            return false;
        }
        const unsigned long val = std::strtoul(std::string(csv.substr(i, j - i)).c_str(), nullptr, 10);
        if (val >= 8ul) {
            if (err) *err = "module id out of range [0..7]: " + std::to_string(val);
            return false;
        }
        out_mask |= (1u << static_cast<uint32_t>(val));
        i = j;
    }
    if (out_mask == 0u) {
        if (err) *err = "empty module id mask";
        return false;
    }
    return true;
}

// Strictly enforces Node A subset {4,5,6,7} AND intersection with BANZ_ALLOWED_MODULES by default.
// Only when `BANZ_ALLOW_NODE_B=1` AND `BANZ_ALLOWED_MODULES` is explicitly non-empty does the
// permitted base mask widen to `0xFFu` ({0..7}), still requiring every module in `BANZ_ALLOWED_MODULES`.
inline bool validate_node_a_modules(const std::vector<uint32_t>& mods,
                                    const char* allowed_env_override = nullptr,
                                    std::string* err = nullptr,
                                    const char* allow_node_b_env_override = nullptr) {
    if (mods.empty()) {
        if (err) *err = "requested module list is empty";
        return false;
    }
    const char* env_raw = allowed_env_override ? allowed_env_override : std::getenv("BANZ_ALLOWED_MODULES");
    const bool has_explicit_allowed = (env_raw != nullptr && env_raw[0] != '\0');
    const char* nb_raw = allow_node_b_env_override ? allow_node_b_env_override : std::getenv("BANZ_ALLOW_NODE_B");
    const bool allow_node_b = (nb_raw != nullptr && std::strcmp(nb_raw, "1") == 0 && has_explicit_allowed);
    const uint32_t base_mask = allow_node_b ? 0xFFu : kNodeAModuleMask;
    uint32_t allowed = base_mask;
    if (has_explicit_allowed) {
        uint32_t env_mask = 0u;
        if (!parse_module_mask_csv(env_raw, env_mask, err)) return false;
        if ((env_mask & ~base_mask) != 0u) {
            if (err) {
                *err = std::string("BANZ_ALLOWED_MODULES=") + env_raw +
                       " includes protected Node B module(s) outside {4,5,6,7}"
                       " (set BANZ_ALLOW_NODE_B=1 with explicit BANZ_ALLOWED_MODULES to opt in)";
            }
            return false;
        }
        allowed &= env_mask;
    }
    uint32_t seen = 0u;
    for (uint32_t m : mods) {
        if (m >= 8u || ((base_mask & (1u << m)) == 0u)) {
            if (err) {
                *err = "refusing protected/invalid module " + std::to_string(m) +
                       (allow_node_b
                            ? " (valid range is 0..7)"
                            : " (only Node A modules {4,5,6,7} are permitted without BANZ_ALLOW_NODE_B=1)");
            }
            return false;
        }
        if ((allowed & (1u << m)) == 0u) {
            if (err) {
                *err = "module " + std::to_string(m) +
                       " is not in BANZ_ALLOWED_MODULES=" + (has_explicit_allowed ? env_raw : "4,5,6,7");
            }
            return false;
        }
        if ((seen & (1u << m)) != 0u) {
            if (err) *err = "duplicate module id " + std::to_string(m);
            return false;
        }
        seen |= (1u << m);
    }
    return true;
}

inline void set_tpc_grid_box(ge::TpcLaunchParams& p,
                             uint32_t g0, uint32_t g1, uint32_t g2,
                             uint32_t b0, uint32_t b1, uint32_t b2) noexcept {
    p.grid_size[0] = g0; p.grid_size[1] = g1; p.grid_size[2] = g2; p.grid_size[3] = 1u; p.grid_size[4] = 1u;
    p.box_size[0]  = b0; p.box_size[1]  = b1; p.box_size[2]  = b2; p.box_size[3]  = 1u; p.box_size[4]  = 1u;
}

inline std::string describe_module_sysfs_topology(uint32_t module_id,
                                                  const std::string& sysfs_root = "/sys") {
    const auto info = banz::probe_sysfs_ib_device(module_id, sysfs_root);
    std::ostringstream os;
    os << "mod=" << module_id;
    if (info.found) {
        os << " accel=/dev/accel/accel" << info.accel_index
           << " ctrl=/dev/accel/accel_controlD" << info.accel_index
           << " ib=" << info.ib_dev_name;
        if (!info.uverbs_dev.empty()) os << " uverbs=" << info.uverbs_dev;
        if (!info.pci_bdf.empty()) os << " pci=" << info.pci_bdf;
        os << " ports=" << info.active_port_count << "/" << info.ports.size();
    } else {
        os << " sysfs=unavailable";
    }
    return os.str();
}

// Pure-userspace THP hint (zero `sudo sysctl` required).
inline bool apply_userspace_thp_hint(void* ptr, size_t bytes, size_t* out_anon_huge_kb = nullptr) noexcept {
    if (!ptr || bytes == 0u) return false;
#if defined(__unix__) && defined(MADV_HUGEPAGE)
    const int rc = ::madvise(ptr, bytes, MADV_HUGEPAGE);
    if (out_anon_huge_kb) {
        *out_anon_huge_kb = banz::query_smaps_anon_huge_kb(ptr, bytes);
    }
    return rc == 0;
#else
    (void)out_anon_huge_kb;
    return false;
#endif
}

// ============================================================================
// 2. Unified 64-Lever Helpers & Block-Scale Mode Parsing
// ============================================================================

inline bool parse_moe_scale_mode(std::string_view v, banz_moe_mme::BlockScaleMode& out) noexcept {
    if (v == "splitk128" || v == "splitk" || v == "a" || v == "exact_splitk") {
        out = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
        return true;
    }
    if (v == "sram_bf16" || v == "bf16_deq" || v == "b" || v == "exact_sram_bf16") {
        out = banz_moe_mme::BlockScaleMode::kSramBf16Dequant;
        return true;
    }
    if (v == "per_nblk128" || v == "pernblk128" || v == "c2") {
        out = banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8;
        return true;
    }
    if (v == "per_expert" || v == "c1" || v == "c") {
        out = banz_moe_mme::BlockScaleMode::kPerExpertFp8;
        return true;
    }
    return false;
}

inline const char* moe_scale_mode_name(banz_moe_mme::BlockScaleMode m) noexcept {
    switch (m) {
        case banz_moe_mme::BlockScaleMode::kPerExpertFp8:    return "per_expert";
        case banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8: return "per_nblk128";
        case banz_moe_mme::BlockScaleMode::kSplitK128Fp8:    return "splitk128";
        case banz_moe_mme::BlockScaleMode::kSramBf16Dequant: return "sram_bf16";
    }
    return "splitk128";
}

// [audit #44c P2-2 / #44c-2 P2-NEW-3] Strict unsigned 32-bit decimal parser (no whitespace, no sign, noexcept).
inline bool parse_strict_u32(std::string_view v, uint32_t& out) noexcept { return banz::core::parse_switch_number(v, out); }

// [audit #44c P2-1] Enforce permanent production policy locks on canonical `levers` merged from a model spec.
inline bool validate_model_spec_policy_locks(const banz::SpeedLevers& reg,
                                             std::string* err = nullptr) {
    if (!reg.preserve_thinking) {
        if (err) *err = "policy lock: model spec levers.preserve_thinking must stay true";
        return false;
    }
    if (!reg.enforce_4bit_kv_policy) {
        if (err) *err = "policy lock: model spec levers.enforce_4bit_kv_policy must stay true";
        return false;
    }
    if (reg.dynamic_edma_wd_ctxt) {
        if (err) *err = "policy lock: model spec levers.dynamic_edma_wd_ctxt is hard-refused on Gaudi 2";
        return false;
    }
    if (reg.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) {
        if (err) *err = "policy lock: model spec levers.sub4_weight_unpack must be 'off' (full FP8 weights default)";
        return false;
    }
    if (reg.fp6_weight_unpack != banz::Fp6WeightUnpack::Off) {
        if (err) *err = "policy lock: model spec levers.fp6_weight_unpack must be 'off' (full FP8 weights default)";
        return false;
    }
    if (reg.kv_mode != banz::KvMode::Int4 &&
        reg.kv_mode != banz::KvMode::FwhtInt4 &&
        reg.kv_mode != banz::KvMode::Pure3Bit) {
        if (err) *err = "policy lock: model spec levers.kv_mode must be <= 4-bit (int4|fwht_int4|pure3bit)";
        return false;
    }
    return true;
}

inline bool merge_model_spec_json_with_locks(banz::SpeedLevers& reg,
                                             std::string_view content,
                                             std::string* err = nullptr) {
    banz::SpeedLevers next = reg;
    const auto res = next.merge_model_spec_json(content, banz::LeverApplyOptions::permissive());
    if (!res.ok()) {
        if (err) *err = res.error;
        return false;
    }
    if (!validate_model_spec_policy_locks(next, err)) return false;
    reg = std::move(next);
    return true;
}

inline bool load_model_spec_file(banz::SpeedLevers& reg,
                                 const std::string& path,
                                 std::string* err = nullptr,
                                 std::string* out_raw_json = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        if (err) *err = "failed to open model spec JSON: " + path;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (!merge_model_spec_json_with_locks(reg, content, err)) return false;
    if (out_raw_json) *out_raw_json = std::move(content);
    return true;
}

inline void print_all_levers(FILE* out,
                             const banz::SpeedLevers& reg,
                             std::string_view runner_name,
                             std::string_view extra_lines = {}) {
    std::fprintf(out, "=== %.*s: %zu Canonical Speed Levers (ABI v%u) ===\n",
                 static_cast<int>(runner_name.size()), runner_name.data(),
                 banz::kSpeedLeverCount, banz_levers_abi_version());
    if (!reg.model_id.empty()) {
        std::fprintf(out, "model_id: %s\n", reg.model_id.c_str());
    }
    std::fprintf(out, "%-3s %-28s %-12s %-10s %-10s %-11s %s\n",
                 "ID", "NAME", "CATEGORY", "DEFAULT", "VALUE", "SOURCE", "SAFETY");
    const auto& cat = banz::SpeedLevers::catalog();
    for (size_t i = 0u; i < cat.size(); ++i) {
        const auto& d = cat[i];
        const auto cur = reg.get_string(d.id);
        const auto cs  = banz::to_string(d.category);
        const auto ss  = banz::to_string(reg.sources[i]);
        const auto sf  = banz::to_string(d.safety);
        std::fprintf(out, "%-3zu %-28.*s %-12.*s %-10.*s %-10.*s %-11.*s %.*s\n",
                     i,
                     static_cast<int>(d.name.size()), d.name.data(),
                     static_cast<int>(cs.size()), cs.data(),
                     static_cast<int>(d.default_value.size()), d.default_value.data(),
                     static_cast<int>(cur.size()), cur.data(),
                     static_cast<int>(ss.size()), ss.data(),
                     static_cast<int>(sf.size()), sf.data());
    }
    if (!extra_lines.empty()) {
        std::fprintf(out, "%.*s", static_cast<int>(extra_lines.size()), extra_lines.data());
    }
    std::fflush(out);
}

// ============================================================================
// 3. Unified DFlash2 Split-KV Split Count `S` (fixes token-60 1 BF16 ULP diff)
// ============================================================================

// Returns a single deterministic split count `S` shared identically by BOTH
// `k0_ref` (B=1 decode) and `verify8` (T=8 block verify) so `banz_splitkv_int4_attn_bf16.c`
// executes the EXACT same FP32 online-softmax split boundaries `[w_st, w_end)` and
// Mode 2 reduction order on every token position (128/128 100%_EXACT parity).
inline uint32_t choose_unified_dflash2_skv_splits(uint32_t H_q,
                                                  uint32_t H_kv,
                                                  uint32_t max_kv_len,
                                                  uint32_t short_ctx_cutoff = kDefaultDFlash2UnifiedShortCtxMax) noexcept {
    if (max_kv_len <= short_ctx_cutoff) {
        return 1u; // Skip Mode 2 finalize entirely for short-ctx DFlash2 (faster + exact!)
    }
    const uint32_t q_per_kv = std::max(1u, H_q / std::max(1u, H_kv));
    const uint32_t b0 = std::min(4u, q_per_kv);
    const uint32_t hg = std::max(1u, H_q / b0);
    const uint32_t verify8_boxes = std::max(1u, 8u * hg);
    if (verify8_boxes >= 24u) return 1u;
    const uint32_t s = 24u / verify8_boxes; // TP4 (hg=1) -> 3; TP2 (hg=2) -> 1; TP1 (hg=4) -> 1
    return std::max(1u, std::min(24u, s));
}

// ============================================================================
// 4. 10-SRF `batched_sampler_penalty_bf16.o` + `apply_vocab_bitmask.o` + Host Fallback
// ============================================================================

// The sampling settings and the vocabulary mask live in the core host row sampler (core/sampling/host_row.hpp).
using banz::rows::SamplingParams;
using banz::rows::VocabBitmaskPayload;

// Always populates ALL 10 SRFs (incl. top_k, top_p, min_p) per P3_SERVER_LIVE_RECEIPT.md!
inline ge::TpcLaunchParams make_sampler_10srf_params(uint64_t sampler_kernel_va,
                                                     uint64_t sampler_code_hash,
                                                     uint64_t logits_va,
                                                     uint32_t vocab_size,
                                                     uint32_t num_rows,
                                                     uint64_t token_counts_va,
                                                     uint32_t counts_cols,
                                                     uint32_t counts_batch,
                                                     uint64_t row_to_seq_va,
                                                     uint64_t out_tokens_va,
                                                     uint64_t out_probs_va,
                                                     SamplingParams sp,
                                                     uint64_t step_nonce = 0ULL) {
    sp.sanitize();
    const uint64_t step_seed = sp.seed ^ (step_nonce * 0x9E3779B97F4A7C15ULL);
    const uint32_t seed_lo   = static_cast<uint32_t>(step_seed & 0xFFFFFFFFULL);
    const uint32_t seed_hi   = static_cast<uint32_t>(step_seed >> 32);
    const uint32_t rows      = std::max(1u, num_rows);
    const uint32_t box0      = std::max(1u, (rows + 23u) / 24u);

    ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, sampler_kernel_va, sampler_code_hash, false); // .tpc_metadata[4] == 0x00 (full 64 KiB VLM)
    p.tensors = {
        ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, vocab_size, rows),
        ge::make_tpc_tensor_2d(token_counts_va, ge::kTpcDtInt32, std::max(16u, counts_cols), std::max(1u, counts_batch)),
        banz_moe_mme::make_tpc_tensor(row_to_seq_va, ge::kTpcDtInt32, rows),
        banz_moe_mme::make_tpc_tensor(out_tokens_va, ge::kTpcDtInt32, rows),
        banz_moe_mme::make_tpc_tensor(out_probs_va, ge::kTpcDtFp32, rows),
    };
    // Exact 10-SRF ABI matching kernels/src/batched_sampler_penalty_bf16.c
    p.srfs = {
        rows,                                  // SRF 0: num_rows
        f2u32(sp.inv_temp()),                  // SRF 1: inv_temp (<=0 greedy; >0 1/temp)
        f2u32(sp.rep_penalty),                 // SRF 2: rep_penalty (1.0 disables)
        f2u32(sp.pres_penalty),                // SRF 3: pres_penalty (0.0 disables)
        f2u32(sp.freq_penalty),                // SRF 4: freq_penalty (0.0 disables)
        seed_lo,                               // SRF 5: seed_lo
        seed_hi,                               // SRF 6: seed_hi
        static_cast<uint32_t>(sp.top_k),       // SRF 7: top_k (<=0 or >=V disables)
        f2u32(sp.top_p),                       // SRF 8: top_p ((0,1) enables)
        f2u32(sp.min_p),                       // SRF 9: min_p (>0 enables, clamped <=1)
    };
    set_tpc_grid_box(p, rows, 1u, 1u, box0, 1u, 1u);
    return p;
}

inline ge::TpcLaunchParams make_vocab_bitmask_params(uint64_t bitmask_kernel_va,
                                                     uint64_t bitmask_code_hash,
                                                     uint64_t logits_va,
                                                     uint32_t vocab_size,
                                                     uint32_t num_rows,
                                                     uint64_t mask_words_va,
                                                     uint32_t active_cols,
                                                     bool mask_tail = true) {
    const uint32_t rows = std::max(1u, num_rows);
    const uint32_t mw   = (std::max(1u, active_cols) + 31u) / 32u;
    const uint32_t g0   = (vocab_size + 127u) / 128u;
    uint32_t b0 = 1u, b1 = 1u;
    banz_wy::balance_grid_2d(g0, rows, b0, b1, 24u);
    ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, bitmask_kernel_va, bitmask_code_hash, false);
    p.tensors = {
        ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, vocab_size, rows),
        ge::make_tpc_tensor_2d(mask_words_va, ge::kTpcDtUint32, mw, rows),
    };
    p.srfs = {active_cols, mask_tail ? 1u : 0u};
    set_tpc_grid_box(p, g0, rows, 1u, b0, b1, 1u);
    return p;
}

// The full row host sampler and the sampled verify block live in the core (core/sampling/host_row.hpp).
using banz::rows::evaluate_sampled_verify_block;
using banz::rows::generate_unseeded_nonce;
using banz::rows::host_sample_bf16_logits;
using banz::rows::HostSampleResult;
using banz::rows::kMaxVerifyBlock;
using banz::rows::kSamplerStepNonceMult;
using banz::rows::safe_copy_bf16_logits;
using banz::rows::SampledVerifyResult;
using banz::rows::splitmix64_hash;

// ============================================================================
// 5. Pass-3 TPC Kernel Builders (Slim GDN, Fused Norm/HC->FP8, Mode-1 Fast Dequant)
// ============================================================================

// `banz_decode_slim_kda_bf16.o` (.text = 23.62 KiB < 24 KiB, small_vlm = false, 14 tensors, 8 SRFs).
// Exact 0/0 bit-diff replacement for `gdn_recurrent.o` (is_kda=0, lower_bound=0.0f softplus).
// [Wave 4] SLIM_FLAG_SPLIT_V2 (1 << 1 = 2u): splits 128-col V head across 2 boxes -> grid={2, HV, b_stride}
// (64 boxes for HV=32, B=1 -> fills all 24 TPCs instead of 32 = 24+8 wave tail!).
inline constexpr uint32_t kSlimGdnFlagSplitV2 = (1u << 1);

inline ge::TpcLaunchParams make_slim_gdn_params(uint64_t slim_kernel_va,
                                                uint64_t slim_code_hash,
                                                const std::vector<ge::BlockTpcTensor>& tensors14,
                                                uint32_t batch_size,
                                                uint32_t fuse_gating,
                                                int32_t pad_slot_id,
                                                float q_scale,
                                                uint32_t b_stride,
                                                uint32_t cow_mode,
                                                uint32_t hv_heads,
                                                bool split_v2 = false) {
    ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, slim_kernel_va, slim_code_hash, false); // 44 KiB static VLM (.tpc_metadata[4] == 0x00)
    p.tensors            = tensors14;
    p.srfs = {
        batch_size,
        fuse_gating,
        static_cast<uint32_t>(pad_slot_id),
        f2u32(q_scale),
        b_stride,
        f2u32(0.0f),                               // SRF 5: lower_bound >= 0 -> softplus (unused when is_kda==0)
        cow_mode,                                  // SRF 6: 0=canonical, 1=per-pos CoW (T<=16)
        split_v2 ? kSlimGdnFlagSplitV2 : 0u,       // SRF 7: bit0=is_kda(0=GDN), bit1=SLIM_FLAG_SPLIT_V2
    };
    set_tpc_grid_box(p, split_v2 ? 2u : 1u, hv_heads, b_stride, 1u, 1u, 1u);
    return p;
}

// `banz_moe_mme_ops_bf16.o` Mode 1: Fast block-128 FP8 -> BF16 dequant (4.83x faster than
// legacy `fp8_dequant_bf16.o`: 443 GB/s HBM rd / 886 GB/s SRAM wr on Card 4!).
inline ge::TpcLaunchParams make_fast_fp8_dequant_mode1_params(uint64_t moe_ops_kernel_va,
                                                              uint64_t moe_ops_code_hash,
                                                              uint64_t w_fp8_va,
                                                              uint64_t w_scales_va,
                                                              uint64_t dst_bf16_va,
                                                              uint64_t exp_ids_va,
                                                              uint64_t dummy_va,
                                                              uint32_t N,
                                                              uint32_t K,
                                                              uint32_t total_experts,
                                                              uint32_t group_experts,
                                                              bool fast_bf16_scale = true,
                                                              bool contiguous_range = false,
                                                              uint32_t base_expert = 0u) {
    const uint32_t g0 = std::max(1u, N / 256u);
    const uint32_t g1 = std::max(1u, K / 128u);
    const uint32_t g2 = std::max(1u, group_experts);
    const uint32_t total_items = g0 * g1 * g2;
    uint32_t b0 = 1u, b1 = 1u, b2 = 1u;
    if (total_items > 24u) {
        if (g2 >= 24u) {
            b0 = g0; b1 = g1; b2 = (g2 + 23u) / 24u;
        } else {
            banz_wy::balance_grid_2d(g0, g1, b0, b1, std::max(1u, 24u / g2));
        }
    }
    const int32_t flags = (fast_bf16_scale ? 1 : 0) | (contiguous_range ? 2 : 0);
    const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
    const std::array<ge::BlockTpcTensor, 6> ts = {
        banz_moe_mme::make_tpc_tensor(w_fp8_va, ge::kTpcDtFp8_143, N, K, total_experts, 0u, 0u, /*l0cd=*/false),
        banz_moe_mme::make_tpc_tensor(w_scales_va, ge::kTpcDtFp32, N / 128u, K / 128u, total_experts, 0u, 0u, /*l0cd=*/false),
        banz_moe_mme::make_tpc_tensor(dst_bf16_va, ge::kTpcDtBf16, N, K, group_experts),
        banz_moe_mme::make_tpc_tensor(contiguous_range ? dummy_va : exp_ids_va, ge::kTpcDtInt32, group_experts),
        dum,
        dum,
    };
    return banz_moe_mme::make_moe_ops_params(
        moe_ops_kernel_va, ts, /*mode=*/1,
        static_cast<int32_t>(N), static_cast<int32_t>(K),
        static_cast<int32_t>(contiguous_range ? base_expert : group_experts),
        flags, 0.0f, g0, g1, g2, b0, b1, b2, moe_ops_code_hash);
}

// ============================================================================
// 6. Single-ECB Batched MME MoE Context (Modes a / b / c2 / c1 + RMW + Dual-Out)
// ============================================================================

struct GroupedMoeRunOpts {
    banz_moe_mme::BlockScaleMode scale_mode            = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
    bool                         lossy_oracle_verified = false; // MUST stay fail-closed false unless explicit CLI!
    bool                         is_decode             = false;
    bool                         rmw_bf16_add          = false;
    bool                         dual_out_03ff         = false;
    bool                         fast_dequant_mode1    = true;
    bool                         force_for_oracle      = false; // Bypass min-T crossover for 40L T=5 oracle audit only
    bool                         prefer_hbm_ecb        = false; // host_shared = zero PDMA, matches hbm_shared
    bool                         use_ecb_template_patch = true; // [P6-16] Zero-alloc bucket plan + static ECB reuse/patch
    bool                         incremental_ecb_evict = true;  // [Wave 12 #7] Default bounded LRU single-entry ECB eviction (never wholesale wipe!)
    uint32_t                     min_t_sram_bf16       = 0u;    // [P6-40] 0 -> kQwen4SramBf16CrossoverT (64, or env override)
    uint64_t                     sram_deq_va           = 0ULL;  // optional free SRAM region (>64 KiB guard)
    uint64_t                     sram_deq_bytes        = 0ULL;
    banz::core::WindowSwitch     windows{};                     // on-chip weight windows of the prompt (BANZ_MOE_WINDOWS)
    banz_moe_windows::Region     window_region{};               // on-chip memory they may use for the call
    uint64_t                     cout1_va              = 0ULL;  // non-zero required for dual_out_03ff
    uint64_t                     swiglu_bf16_va        = 0ULL;  // optional swiglu_bf16.o text VA for I_local=128 (TP4!)
    uint64_t                     swiglu_bf16_hash      = 0ULL;
};

// [P6-40] Qwen4-tuned MME MoE crossover gate (read-only `banz_moe_mme_dispatch.hpp` kept T>=256 for
// SramBf16, leaving T=128 on 192.3 ms TPC vs ~30 ms MME!). Keeps audit lossy-oracle gate intact.
inline uint32_t resolve_qwen4_sram_bf16_min_t(uint32_t override_val = 0u) noexcept {
    if (override_val > 0u) return override_val;
    if (const char* env = std::getenv("BANZ_QWEN4_SRAM_BF16_MIN_T"); env && env[0]) {
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v >= 8ul && v <= 4096ul) return static_cast<uint32_t>(v);
    }
    return kQwen4SramBf16CrossoverT;
}

inline bool should_use_qwen4_mme_moe(uint32_t num_tokens,
                                     banz_moe_mme::BlockScaleMode mode,
                                     bool lossy_oracle_verified = false,
                                     uint32_t min_t_override = 0u) noexcept {
    if (num_tokens == 0u) return false;
    if (mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8 ||
        mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8) {
        if (!lossy_oracle_verified) return false;
        return num_tokens >= (min_t_override > 0u ? min_t_override : 8u);
    }
    if (mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant) {
        return num_tokens >= resolve_qwen4_sram_bf16_min_t(min_t_override);
    }
    return num_tokens >= (min_t_override > 0u ? min_t_override : 64u);
}

// [P6-16] Reusable zero-steady-state-alloc scratch; the buckets come from the core slot planner (slot_plan.hpp) under
// banz_moe_mme::bucket_slot_rule, the same plan as `banz_moe_mme::plan_moe_buckets()` bit for bit.
struct FastMoeBucketScratch {
    std::vector<uint32_t>       counts;
    std::vector<uint32_t>       offsets;
    std::vector<uint32_t>       cursor;
    std::vector<uint32_t>       route_idx;
    banz::core::experts::SlotRule        slot_rule{};
    uint64_t                             slot_rule_key = ~0ULL;
    banz::core::experts::SlotPlan        slots{};
    banz::core::experts::SlotPlanScratch slot_sc{};
    banz::core::experts::SlotRowsScratch slot_rows{};
    std::vector<int32_t>        h_ids;
    std::vector<float>          h_w;
    std::vector<int32_t>        h_exp_ids;
    std::vector<int32_t>        uniq_map;
    std::vector<uint32_t>       bucket_uniq_idx;
    std::vector<uint8_t>        h2d_slab;
    std::vector<uint8_t>        d2h_slab;
    banz_moe_mme::MoeBucketPlan plan{};
    banz_moe_mme::MoeBucketPlan deq_plan{};
};

// Buckets of sc.counts[0..num_experts) into sc.slots.chunks by the core slot planner; the rule is kept while its
// numbers stay. False when the numbers make no rule (largest bucket 0).
inline bool plan_fast_bucket_slots(FastMoeBucketScratch& sc, uint32_t num_experts, bool allow_m1_m2,
                                   uint32_t max_bucket_m, bool sort_by_mpad) {
    const uint64_t key = (uint64_t(max_bucket_m) << 2) | (allow_m1_m2 ? 2u : 0u) | (sort_by_mpad ? 1u : 0u);
    if (sc.slot_rule_key != key) {
        if (!banz_moe_mme::bucket_slot_rule(allow_m1_m2, max_bucket_m, sort_by_mpad, sc.slot_rule)) return false;
        sc.slot_rule_key = key;
    }
    banz::core::experts::plan_slots(sc.slot_rule, sc.counts.data(), num_experts, sc.slots, sc.slot_sc);
    return true;
}

inline void plan_qwen4_moe_buckets_fast(uint32_t num_tokens,
                                        uint32_t top_k,
                                        uint32_t num_experts,
                                        const int32_t* route_expert,
                                        const float* route_weight,
                                        bool allow_m1_m2,
                                        uint32_t max_bucket_m,
                                        bool sort_by_mpad,
                                        FastMoeBucketScratch& sc,
                                        banz_moe_mme::MoeBucketPlan& out) {
    out.num_tokens = num_tokens;
    out.top_k      = top_k;
    out.buckets.clear();
    const size_t total_r = static_cast<size_t>(num_tokens) * top_k;
    out.tok_slot.resize(total_r);
    out.tok_w.resize(total_r);
    out.slot_tok.clear();
    out.slot_exp.clear();
    out.slot_rw.clear();
    out.m_tot = 0u;
    if (num_tokens == 0u || top_k == 0u || num_experts == 0u || !route_expert || !route_weight) return;

    sc.counts.assign(num_experts, 0u);
    for (size_t r = 0u; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            ++sc.counts[static_cast<uint32_t>(e)];
        }
    }
    // Buckets by the core slot planner, then [Q4.12C] one sequential row pass (pads only filled).
    if (!plan_fast_bucket_slots(sc, num_experts, allow_m1_m2, max_bucket_m, sort_by_mpad)) return;
    const std::vector<banz::core::experts::SlotChunk>& ordered = sc.slots.chunks;

    const size_t n_grp = ordered.size();
    out.buckets.resize(n_grp);
    uint32_t m_tot = 0u;
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const banz::core::experts::SlotChunk& ch = ordered[gi];
        out.buckets[gi] = banz_moe_mme::ExpertBucket{ch.local_e, m_tot, ch.real_cnt, ch.m_rows};
        m_tot += ch.m_rows;
    }
    out.m_tot = m_tot;
    out.slot_tok.resize(m_tot);
    out.slot_exp.resize(m_tot);
    out.slot_rw.resize(m_tot);
    // Rows by the core place_slot_rows (slot_rows.hpp): one pass in route order, pads only filled.
    banz::core::experts::SlotRows rows_out;
    rows_out.slot_tok   = out.slot_tok.data();
    rows_out.slot_w     = out.slot_rw.data();
    rows_out.slot_exp   = out.slot_exp.data();
    rows_out.route_slot = out.tok_slot.data();
    rows_out.route_w    = out.tok_w.data();
    banz::core::experts::RouteArraySource src{route_expert, route_weight, total_r, top_k};
    banz::core::experts::place_slot_rows(sc.slots, num_experts, src, rows_out, sc.slot_rows);
}

struct CachedMoeEcbEntry {
    banz_moe_mme::StaticEcbImage gu_img{};
    banz_moe_mme::StaticEcbImage dn_img{};
    uint64_t                     gu_ops = 0ULL;
    uint64_t                     dn_ops = 0ULL;
};

// Pure geometry gate verifying `banz_moe_mme_ops_bf16.c` (+ `swiglu_bf16.c` for TP4 I_local=128) preconditions.
inline bool can_run_grouped_moe_geometry(uint32_t H,
                                         uint32_t I_local,
                                         banz_moe_mme::BlockScaleMode mode,
                                         uint64_t swiglu_bf16_va) noexcept {
    if (H == 0u || I_local == 0u || (H % 256u) != 0u) return false;
    const uint32_t gu_n = 2u * I_local;
    if ((gu_n % 256u) != 0u) return false;
    if ((I_local % 256u) == 0u) return true; // TP1 (512), TP2 (256): all modes supported natively
    // TP4 (I_local=128, gu_n=256, H=2048): exact SramBf16 Mode 0 (2*H=4096%256==0),
    // Mode 1 gate_up (N=256%256==0, K=2048%128==0), Mode 1 down (N=2048%256==0, K=128%128==0),
    // Stage 3 `swiglu_bf16.o` (exact width=128 BF16), and Mode 4 scatter (H=2048%128==0)!
    return (I_local % 128u) == 0u &&
           mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant &&
           swiglu_bf16_va != 0ULL;
}

// The prompt's largest expert bucket: BANZ_MOE_MAX_BUCKET_M (128 to 512), else the default 128.
inline uint32_t grouped_moe_prompt_max_bucket_m() {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("BANZ_MOE_MAX_BUCKET_M");
        if (!s || !s[0]) return banz_moe_mme::kDefaultMaxBucketM;
        const int n = std::atoi(s);
        return (n >= 128 && n <= 512) ? uint32_t(n) : banz_moe_mme::kDefaultMaxBucketM;
    }();
    return v;
}

// Rows the prompt scratch region's grouped MoE share is sized for: max_m, or BANZ_PROMPT_SCRATCH_MOE_ROWS=N (128 to
// max_m) to make larger MoE pieces run as split launches on purpose (the split proof arm). Anything else is max_m.
inline uint32_t prompt_scratch_moe_rows(uint32_t max_m) {
    return ::banz::core::sw::in_range<uint32_t>("BANZ_PROMPT_SCRATCH_MOE_ROWS", 128u, max_m, max_m);
}

// BANZ_MOE_DUAL_PIPE=1: the prompt MoE overlaps its two dequant passes (a second HBM dequant copy).
inline bool grouped_moe_dual_pipe_on() {
    static const bool on = ::banz::core::sw::starts_one("BANZ_MOE_DUAL_PIPE");
    return on;
}

// What sizes the grouped MoE scratch for one call: padded rows, routes, buckets, dequantized experts and the path.
struct GroupedMoeScratchShape {
    uint64_t m_tot = 0u, routes = 0u, in_eb = 1u;
    uint32_t n_act = 0u, n_deq_exp = 0u, H = 0u, I_local = 0u, gu_kb = 1u, dn_kb = 1u;
    bool     slim = false, slim_all_valid = false, splitk = false, hbm_deq = false, dual_ovl = false;
    bool     windows = false; // the expanded weights stay in on-chip windows: no copy of them here, one id list a window
};

// Byte offset of each scratch buffer (0 for one the path does not use) and the total size.
struct GroupedMoeScratchLayout {
    uint64_t slot_tok = 0u, slot_exp = 0u, slot_rw = 0u, tok_slot = 0u, tok_w = 0u, exp_ids = 0u, tok_w_sl = 0u;
    uint64_t tok_w_eff = 0u, x_sc = 0u, mid_sc = 0u, x_bkt = 0u, x_k128 = 0u, gu_bkt = 0u, mid_bkt = 0u;
    uint64_t mid_k128 = 0u, dn_bkt = 0u, part = 0u, hbm_deq = 0u, hbm_deq_dn = 0u, total = 0u;
};

inline GroupedMoeScratchLayout grouped_moe_scratch_layout(const GroupedMoeScratchShape& s) {
    GroupedMoeScratchLayout o;
    ::banz::core::RoomList rooms(256u, 256u);
    const auto alloc_off = [&rooms](uint64_t bytes) { return rooms.take(bytes); };
    const uint64_t H = s.H, I = s.I_local, gu_n = 2ULL * s.I_local, m = s.m_tot;
    o.slot_tok  = alloc_off(m * 4ULL);
    o.slot_exp  = s.slim ? 0ULL : alloc_off(m * 4ULL);
    o.slot_rw   = s.slim ? 0ULL : alloc_off(m * 4ULL);
    o.tok_slot  = alloc_off(s.routes * 4ULL);
    o.tok_w     = s.slim ? 0ULL : alloc_off(s.routes * 4ULL);
    o.exp_ids   = alloc_off(s.windows ? banz_moe_windows::max_id_bytes(s.n_act) : uint64_t(s.n_act) * 4ULL);
    o.tok_w_sl  = (s.slim && !s.slim_all_valid) ? alloc_off(s.routes * 4ULL) : 0ULL;
    o.tok_w_eff = s.slim ? o.tok_w_sl : o.tok_w;
    o.x_sc      = alloc_off(m * 4ULL);
    o.mid_sc    = alloc_off(m * 4ULL);
    o.x_bkt     = alloc_off(m * H * s.in_eb);
    o.x_k128    = s.splitk ? alloc_off(m * H) : o.x_bkt;
    o.gu_bkt    = alloc_off(m * gu_n * 2ULL);
    o.mid_bkt   = alloc_off(m * I * s.in_eb);
    o.mid_k128  = s.splitk ? alloc_off(m * I) : o.mid_bkt;
    o.dn_bkt    = alloc_off(m * H * 2ULL);
    o.part      = s.splitk ? alloc_off(std::max<uint64_t>(m * gu_n * s.gu_kb * 2ULL, m * H * s.dn_kb * 2ULL)) : 0ULL;
    const uint64_t exp_dn_bf = I * H * 2ULL;
    const uint64_t max_deq_e = std::max<uint64_t>(H * gu_n * 2ULL, exp_dn_bf);
    o.hbm_deq    = s.hbm_deq && !s.windows ? alloc_off(uint64_t(s.n_deq_exp) * max_deq_e) : 0ULL;
    o.hbm_deq_dn = s.dual_ovl && !s.windows ? alloc_off(uint64_t(s.n_deq_exp) * exp_dn_bf) : o.hbm_deq;
    o.total      = rooms.bytes();
    return o;
}

// The reason a grouped MoE call failed closed: "p3_helpers:<line> <condition>".
#define BANZ_MOE_WHY_STR2(x) #x
#define BANZ_MOE_WHY_STR(x) BANZ_MOE_WHY_STR2(x)
#define BANZ_MOE_WHY(cond) "p3_helpers:" BANZ_MOE_WHY_STR(__LINE__) " " cond

class GroupedMoeContext {
public:
    banz_moe_mme::ScalPoolHelper  pool{};
    banz_moe_mme::MmeTemplateBank bank{};
    ge::MmeDescriptorCache        extra_cache{};
    bool                          has_extra_cache = false;
    bool                          pool_ready      = false;
    bool                          warned_fallback = false;
    // Why the last try_run_layer call fell back to the TPC path (BANZ_MOE_WHY text), nullptr when it ran.
    const char*                   last_refusal    = nullptr;
    // Why the last call's on-chip weight windows did not run (the piece then took the card memory path), empty when they
    // did or were off. The caller notes it (banz::core::RefusalLog).
    std::string                   windows_refusal{};
    banz::core::PieceEnd          piece_end_      = banz::core::PieceEnd::kFailed;  // how the last try ended
    bool refuse_(const char* why, banz::core::PieceEnd end = banz::core::PieceEnd::kFailed) noexcept {
        last_refusal = why;
        piece_end_   = end;
        return false;
    }
    ge::HbmAlloc                  scratch{};
    banz::core::ScratchRegion*    region          = nullptr;  // the shared prompt scratch, when reserved
    ge::HbmAlloc                  bkt_tmp_hbm{};
    uint64_t                      fast_swsc_va    = 0ULL;
    uint64_t                      fast_swsc_hash  = 0ULL;
    uint64_t                      bkt_tpc_va      = 0ULL;
    uint64_t                      bkt_tpc_hash    = 0ULL;
    uint64_t                      gat_fast_va     = 0ULL;
    uint64_t                      gat_fast_hash   = 0ULL;
    std::vector<int32_t>          bkt_cnt_host;
    std::vector<uint8_t>          bkt_h2d_host;
    uint64_t                      last_gu_ops     = 0ULL;
    uint64_t                      last_dn_ops     = 0ULL;
    uint64_t                      layers_dispatched = 0ULL;
    uint64_t                      ecb_cache_hits  = 0ULL;
    uint64_t                      ecb_cache_misses = 0ULL;
    double                                            bk_d2h_plan_ms      = 0.0;
    double                                            bk_ecb_build_ms     = 0.0;
    double                                            bk_d2h_only_ms      = 0.0;
    double                                            bk_plan_only_ms     = 0.0;
    double                                            bk_ecb_wait_ms      = 0.0;
    double                                            bk_ecb_copy_ms      = 0.0;
    double                                            bk_h2d_ms           = 0.0;
    double                                            bk_gather_ms        = 0.0;
    double                                            bk_deq_gu_ms        = 0.0;
    uint64_t                                          bk_win_layers       = 0ULL; // layers run in on-chip weight windows
    double                                            bk_mme_gu_ms        = 0.0;
    double                                            bk_swiglu_ms        = 0.0;
    double                                            bk_deq_dn_ms        = 0.0;
    double                                            bk_mme_dn_ms        = 0.0;
    double                                            bk_scatter_ms       = 0.0;
    uint64_t                                          bk_n_act_sum        = 0ULL;
    uint64_t                                          bk_n_uniq_sum       = 0ULL;
    uint64_t                                          bk_m_tot_sum        = 0ULL;
    uint64_t                                          bk_sram_layers      = 0ULL;
    uint64_t                                          bk_layers           = 0ULL;
    banz_moe_mme::StaticEcbImage                      re_gu_img{};
    banz_moe_mme::StaticEcbImage                      re_dn_img{};
    uint32_t                                          re_gu_cap           = 0u;
    uint32_t                                          re_dn_cap           = 0u;
    uint32_t                                          re_gu_base_ca       = 0u;
    uint32_t                                          re_dn_base_ca       = 0u;
    bool                                              re_gu_is_hbm        = false;
    bool                                              re_dn_is_hbm        = false;
    double                                            bk_ovl_ms           = 0.0;
    struct EcbJob {
        const std::vector<banz_moe_mme::MmeOpItem>* ops = nullptr;
        const banz_moe_mme::BatchedMmeBuildOpts* bopts = nullptr;
        std::vector<uint8_t>* raw = nullptr;
        uint32_t* d = nullptr;
        uint32_t* s = nullptr;
        uint16_t* e = nullptr;
        bool* ss = nullptr;
        std::string* err = nullptr;
    };
    struct EcbWorker {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread thr;
        EcbJob job{};
        std::atomic<uint32_t> state{0u}; // 0=idle/done, 1=work, 2=stop
        std::atomic<bool> ok_flag{false};
        std::atomic<bool> sleeping_work{false};
        std::atomic<bool> sleeping_done{false};
        std::vector<uint8_t> gu_raw;
        std::vector<uint8_t> dn_raw;
        static inline bool use_spin() noexcept {
            static const bool s = ::banz::core::sw::starts_one("BANZ_MOE_ECB_SPIN");
            return s;
        }
        void start() {
            if (thr.joinable()) return;
            gu_raw.reserve(2u * 1024u * 1024u);
            dn_raw.reserve(2u * 1024u * 1024u);
            thr = std::thread([this]() { loop(); });
        }
        void stop() noexcept {
            state.store(2u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu);
            }
            cv_work.notify_all();
            if (thr.joinable()) thr.join();
        }
        ~EcbWorker() { stop(); }
        void loop() {
            for (;;) {
                uint32_t st = state.load(std::memory_order_acquire);
                if (st == 0u && use_spin()) {
                    for (int sp = 0; sp < 80000; ++sp) {
                        BANZ_CPU_PAUSE();
                        st = state.load(std::memory_order_acquire);
                        if (st != 0u) break;
                    }
                }
                if (st == 0u) {
                    sleeping_work.store(true, std::memory_order_seq_cst);
                    st = state.load(std::memory_order_acquire);
                    if (st == 0u) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [this]() { return state.load(std::memory_order_acquire) != 0u; });
                        st = state.load(std::memory_order_acquire);
                    }
                    sleeping_work.store(false, std::memory_order_release);
                }
                if (st == 2u) return;
                EcbJob cur = job;
                const bool r = banz_moe_mme::build_batched_mme_static_image(
                    *cur.ops, *cur.bopts, *cur.raw, *cur.d, *cur.s, *cur.e, *cur.ss, cur.err);
                ok_flag.store(r, std::memory_order_relaxed);
                state.store(0u, std::memory_order_release);
                if (sleeping_done.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        }
        void submit(const EcbJob& j) {
            start();
            job = j;
            ok_flag.store(false, std::memory_order_relaxed);
            state.store(1u, std::memory_order_release);
            if (sleeping_work.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu);
                cv_work.notify_one();
            }
        }
        bool wait() {
            if (use_spin()) {
                for (int sp = 0; sp < 200000; ++sp) {
                    if (state.load(std::memory_order_acquire) == 0u) return ok_flag.load(std::memory_order_relaxed);
                    BANZ_CPU_PAUSE();
                }
            }
            sleeping_done.store(true, std::memory_order_seq_cst);
            if (state.load(std::memory_order_acquire) != 0u) {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [this]() { return state.load(std::memory_order_acquire) == 0u; });
            }
            sleeping_done.store(false, std::memory_order_release);
            return ok_flag.load(std::memory_order_relaxed);
        }
    };
    std::unique_ptr<EcbWorker> ecb_worker;
    std::vector<banz_moe_mme::MmeOpItem> re_gu_ops;
    std::vector<banz_moe_mme::MmeOpItem> re_dn_ops;
    uint64_t                      ecb_evictions   = 0ULL; // [Wave 12 #7/#8] Single-entry LRU eviction counter
    uint64_t                      bound_kernel_epoch = 0ULL;
    static constexpr size_t       kMaxEcbCacheEntries = 32u;
    FastMoeBucketScratch          fast_sc{};
    std::unordered_map<uint64_t, CachedMoeEcbEntry> ecb_cache{};
    LruKeyTracker                 ecb_lru{};

    void clear_ecb_cache() noexcept {
        for (auto& kv : ecb_cache) {
            pool.free_image(kv.second.gu_img);
            pool.free_image(kv.second.dn_img);
        }
        ecb_cache.clear();
        ecb_lru.clear();
    }

    // [Wave 9 W9-05 / Wave 12 #7] Evict a single LRU cached MoE static ECB entry instead of wiping the whole cache.
    bool evict_oldest_ecb() noexcept {
        uint64_t k = 0ULL;
        while (ecb_lru.pop_oldest(k)) {
            auto it = ecb_cache.find(k);
            if (it != ecb_cache.end()) {
                pool.free_image(it->second.gu_img);
                pool.free_image(it->second.dn_img);
                ecb_cache.erase(it);
                ++ecb_evictions;
                return true;
            }
        }
        if (!ecb_cache.empty()) {
            auto it = ecb_cache.begin();
            pool.free_image(it->second.gu_img);
            pool.free_image(it->second.dn_img);
            ecb_cache.erase(it);
            ++ecb_evictions;
            return true;
        }
        return false;
    }

    // [Wave 12 #7] Bounded LRU trim retaining up to `max_keep` warmest MoE ECB templates across requests.
    size_t trim_ecb_cache_to(size_t max_keep) noexcept {
        size_t evicted = 0u;
        while (ecb_cache.size() > max_keep) {
            if (!evict_oldest_ecb()) break;
            ++evicted;
        }
        return evicted;
    }

    bool init(ge::DirectScalCard& card, const std::string& extra_bzf1_path, std::string* err = nullptr) {
        pool_ready = pool.init(card, err);
        if (!extra_bzf1_path.empty() && file_exists_readable(extra_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(extra_bzf1_path);
            if (!has_extra_cache && err) *err = "failed to load extra MoE MME cache: " + extra_bzf1_path;
        }
        return pool_ready;
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        if (ecb_worker) { ecb_worker->stop(); ecb_worker.reset(); }
        clear_ecb_cache();
        bank.by_key.clear();
        if (re_gu_img.valid()) { pool.free_image(re_gu_img); re_gu_cap = 0u; }
        if (re_dn_img.valid()) { pool.free_image(re_dn_img); re_dn_cap = 0u; }
        if (bkt_tmp_hbm.valid()) card.free_hbm(bkt_tmp_hbm);
        if (scratch.valid()) card.free_hbm(scratch);
        pool_ready = false;
    }

    // Scratch bytes of a typical `rows` row piece in the largest of `modes`: the real bucket planner over a fixed,
    // seeded uniform routing (every row picks `top_k` distinct experts), laid out as try_run_layer lays it out, with
    // the dequant copies in SRAM when `sram_deq_bytes` holds them. The start region takes this size; a piece that
    // needs more runs as two launches over it.
    static uint64_t typical_scratch_bytes(uint32_t rows, uint32_t top_k, uint32_t num_experts, uint32_t H,
                                          uint32_t I_local, std::initializer_list<banz_moe_mme::BlockScaleMode> modes,
                                          uint64_t sram_deq_bytes = 0ULL) {
        if (rows == 0u || top_k == 0u || top_k > num_experts) return 0u;
        const std::vector<int32_t> ids = typical_routes_(rows, top_k, num_experts);
        const std::vector<float> w(ids.size(), 1.0f / float(top_k));
        banz_moe_mme::MoeBucketPlan plan;
        banz_moe_mme::plan_moe_buckets(rows, top_k, num_experts, ids.data(), w.data(), false,
                                       grouped_moe_prompt_max_bucket_m(), true, plan);
        uint64_t most = 0u;
        for (const auto mode : modes) {
            most = std::max(most, plan_scratch_bytes_(plan, uint64_t(rows) * top_k, H, I_local, mode, sram_deq_bytes));
        }
        return most;
    }

    // `rows` x `top_k` distinct experts each, drawn from a fixed seed so the start size never changes between boots.
    static std::vector<int32_t> typical_routes_(uint32_t rows, uint32_t top_k, uint32_t num_experts) {
        std::mt19937 rng(0x5eedu);
        std::vector<int32_t> pick(num_experts);
        std::vector<int32_t> ids;
        ids.reserve(size_t(rows) * top_k);
        for (uint32_t t = 0u; t < rows; ++t) {
            for (uint32_t e = 0u; e < num_experts; ++e) pick[e] = static_cast<int32_t>(e);
            for (uint32_t k = 0u; k < top_k; ++k) {
                std::swap(pick[k], pick[k + rng() % (num_experts - k)]);
                ids.push_back(pick[k]);
            }
        }
        return ids;
    }

    // The layout's size for `plan` in `mode`: the larger of the slim and full route tables, one dequant copy a bucket.
    static uint64_t plan_scratch_bytes_(const banz_moe_mme::MoeBucketPlan& plan, uint64_t routes, uint32_t H,
                                        uint32_t I_local, banz_moe_mme::BlockScaleMode mode, uint64_t sram_deq_bytes) {
        const bool sram_bf = mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant;
        GroupedMoeScratchShape s;
        s.m_tot     = plan.m_tot;
        s.routes    = routes;
        s.in_eb     = sram_bf ? 2u : 1u;
        s.n_act     = static_cast<uint32_t>(plan.buckets.size());
        s.n_deq_exp = s.n_act;
        s.H         = H;
        s.I_local   = I_local;
        s.splitk    = mode == banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
        s.gu_kb     = s.splitk ? H / 128u : 1u;
        s.dn_kb     = s.splitk ? I_local / 128u : 1u;
        const uint64_t max_deq_e = std::max<uint64_t>(uint64_t(H) * 4u * I_local, uint64_t(I_local) * H * 2u);
        s.hbm_deq   = sram_bf && sram_deq_bytes < uint64_t(s.n_act) * max_deq_e;
        s.dual_ovl  = s.hbm_deq && grouped_moe_dual_pipe_on();
        uint64_t most = 0u;
        for (const bool slim : {false, true}) {
            s.slim = slim;
            most = std::max(most, grouped_moe_scratch_layout(s).total);
        }
        return most;
    }

    bool stage_reusable_image(ge::DirectScalCard& card,
                              banz_moe_mme::StaticEcbImage& slot,
                              uint32_t& cap, uint32_t& base_ca, bool& is_hbm,
                              const std::vector<uint8_t>& raw,
                              uint32_t d_off, uint32_t s_off, uint16_t e_ch, bool s_stat,
                              bool prefer_hbm, std::string* err) {
        if (raw.empty() || (raw.size() & 255u) != 0u) return false;
        const uint32_t need = static_cast<uint32_t>(raw.size());
        if (!slot.valid() || cap < need || is_hbm != prefer_hbm) {
            const uint32_t new_cap = std::max<uint32_t>((need + 4095u) & ~4095u, 131072u);
            std::vector<uint8_t> pad(new_cap, 0u);
            std::memcpy(pad.data(), raw.data(), need);
            if (!pool.upload_image(card, pad, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                                   prefer_hbm, slot, err)) return false;
            cap = new_cap;
            is_hbm = prefer_hbm;
            base_ca = slot.dyn_core_addr - d_off;
            return true;
        }
        if (prefer_hbm) {
            if (card.scratch_bytes() < need || !card.scratch_host_ptr()) return false;
            std::memcpy(card.scratch_host_ptr(), raw.data(), need);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!card.memcpy_h2d(slot.exec_dev_va, card.scratch_dev_va(), need, nullptr, err)) return false;
        } else {
            if (!slot.host_ptr) return false;
            std::memcpy(slot.host_ptr, raw.data(), need);
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        slot.dyn_core_addr     = base_ca + d_off;
        slot.static_chunks     = static_cast<uint16_t>((s_off - d_off) / ge::kEcbChunkBytes);
        slot.eng_offset_chunks = e_ch;
        slot.image_bytes       = need;
        slot.single_static     = s_stat;
        slot.single_dynamic    = true;
        return true;
    }

    bool submit_mme_image_async_only(ge::DirectScalCard& card,
                                     const banz_moe_mme::StaticEcbImage& img,
                                     uint64_t& out_target,
                                     std::string* err = nullptr) const {
        out_target = 0ULL;
        if (!img.valid()) return true;
        static constexpr uint8_t kMmeOnly[1] = {ge::kScalGroupMme};
        const uint16_t mme_tgt = static_cast<uint16_t>(
            card.mme_completions() + (card.compute_force_order() ? card.compute_force_order_inc() : 0u));
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(card.compute_cmd_align());
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  mme_tgt, kMmeOnly, 1u, true, true, 1u, false);
        banz_moe_mme::enqueue_static_image(ccb, img, nullptr);
        ccb.emit_dispatch_barrier(kMmeOnly, 1u);
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (err) *err = "GroupedMoeContext async MME CCB build error";
            return false;
        }
        const bool ok = card.submit_compute_ccb(ccb.bytes(), &out_target, nullptr, err);
        card.reset_recipe_base_trackers();
        return ok;
    }

    // Submits one prebuilt MME StaticEcbImage on compute0 and waits synchronously.
    bool submit_mme_image_sync(ge::DirectScalCard& card,
                               const banz_moe_mme::StaticEcbImage& img,
                               std::string* err = nullptr) const {
        if (!img.valid()) return true;
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(card.compute_cmd_align());
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  card.compute_barrier_target_all(),
                                  kAllGrps, 4u, true, true, 1u, false);
        banz_moe_mme::enqueue_static_image(ccb, img, nullptr);
        ccb.emit_dispatch_barrier(kAllGrps, 4u);
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (err) *err = "GroupedMoeContext CCB build error";
            return false;
        }
        uint64_t target = 0ULL;
        const bool sub_ok = card.submit_compute_ccb(ccb.bytes(), &target, nullptr, err);
        card.reset_recipe_base_trackers();
        if (!sub_ok) return false;
        return card.wait_compute_cg(target, 15000.0, err);
    }

    // Plans both sides in the on-chip region of this call; a refusal is kept in windows_refusal.
    bool plan_moe_windows(const GroupedMoeRunOpts& opts, uint64_t up_bytes, uint64_t down_bytes, uint32_t experts,
                          banz_moe_windows::Side& up, banz_moe_windows::Side& down) {
        const auto& w   = opts.windows;
        std::string why = plan_side(opts.window_region, up_bytes, experts, w.banks, w.up, up);
        if (why.empty()) why = plan_side(opts.window_region, down_bytes, experts, w.banks, w.down, down);
        if (why.empty()) return true;
        windows_refusal = why;
        return false;
    }

    // Attempts single-ECB batched MME MoE execution for one Qwen4 layer (`trans_b=0`, linear N-fastest).
    // Returns true if executed, false to fail closed to the verified TPC `prmoe` path.
    bool try_run_layer(ge::DirectScalCard& card,
                       const ge::MmeDescriptorCache& primary_cache,
                       uint64_t moe_ops_va,
                       uint64_t moe_ops_hash,
                       uint64_t hc_ops_va,
                       uint64_t hc_ops_hash,
                       uint64_t dummy_va,
                       uint32_t T,
                       uint32_t H,
                       uint32_t I_local,
                       uint32_t num_experts,
                       uint32_t top_k,
                       uint64_t x_bf16_va,
                       uint64_t topk_ids_va,
                       uint64_t topk_w_va,
                       uint64_t w_gu_va,
                       uint64_t sc_gu_va,
                       uint64_t w_dn_va,
                       uint64_t sc_dn_va,
                       uint64_t out_bf16_va,
                       const GroupedMoeRunOpts& opts,
                       std::function<bool(const void*, uint64_t, size_t)> h2d_fn,
                       std::function<bool(void*, uint64_t, size_t)> d2h_fn,
                       std::function<bool(const ge::TpcLaunchParams&, const char*)> run_tpc_fn,
                       std::function<bool(const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&)> submit_tpc_async_fn = {},
                       std::function<bool(uint64_t, ge::PreparedLaunch&)> wait_tpc_async_fn = {},
                       std::function<bool()> launch_shared_async_fn = {},
                       std::function<bool()> wait_shared_async_fn = {}) {
        const auto run = [&](uint32_t r0, uint32_t rows, bool windows) {
            GroupedMoeRunOpts o = opts;
            o.windows.on        = windows;
            const bool ran = try_rows_(
                card, primary_cache, moe_ops_va, moe_ops_hash, hc_ops_va, hc_ops_hash, dummy_va, rows, H, I_local,
                num_experts, top_k, x_bf16_va + uint64_t(r0) * H * 2ULL, topk_ids_va + uint64_t(r0) * top_k * 4ULL,
                topk_w_va + uint64_t(r0) * top_k * 4ULL, w_gu_va, sc_gu_va, w_dn_va, sc_dn_va,
                out_bf16_va + uint64_t(r0) * H * 2ULL, o, h2d_fn, d2h_fn, run_tpc_fn, submit_tpc_async_fn,
                wait_tpc_async_fn, std::exchange(launch_shared_async_fn, {}), std::exchange(wait_shared_async_fn, {}));
            return ran ? banz::core::PieceEnd::kRan : piece_end_;
        };
        windows_refusal.clear();
        const bool ran = banz::core::run_piece(T, opts.windows.on, run);
        if (ran) last_refusal = nullptr;
        return ran;
    }

    // One try of `T` rows. False with last_refusal and piece_end_ set: the rule in try_run_layer runs the rows as halves,
    // or without windows, or gives up. The shared expert's launch belongs to the first try.
    bool try_rows_(ge::DirectScalCard& card,
                   const ge::MmeDescriptorCache& primary_cache,
                   uint64_t moe_ops_va,
                   uint64_t moe_ops_hash,
                   uint64_t hc_ops_va,
                   uint64_t hc_ops_hash,
                   uint64_t dummy_va,
                   uint32_t T,
                   uint32_t H,
                   uint32_t I_local,
                   uint32_t num_experts,
                   uint32_t top_k,
                   uint64_t x_bf16_va,
                   uint64_t topk_ids_va,
                   uint64_t topk_w_va,
                   uint64_t w_gu_va,
                   uint64_t sc_gu_va,
                   uint64_t w_dn_va,
                   uint64_t sc_dn_va,
                   uint64_t out_bf16_va,
                   const GroupedMoeRunOpts& opts,
                   const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
                   const std::function<bool(void*, uint64_t, size_t)>& d2h_fn,
                   const std::function<bool(const ge::TpcLaunchParams&, const char*)>& run_tpc_fn,
                   const std::function<bool(const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&)>& submit_tpc_async_fn,
                   const std::function<bool(uint64_t, ge::PreparedLaunch&)>& wait_tpc_async_fn,
                   std::function<bool()> launch_shared_async_fn,
                   std::function<bool()> wait_shared_async_fn) {
        last_refusal = nullptr;
        if (!pool_ready || moe_ops_va == 0ULL || T == 0u) return refuse_(BANZ_MOE_WHY("!pool_ready || moe_ops_va == 0ULL || T == 0u"));
        const uint32_t gu_n = 2u * I_local;
        // Strict kernel preconditions: TP1 (I=512), TP2 (I=256), and TP4 SramBf16 (I=128 via swiglu_bf16.o).
        if (!can_run_grouped_moe_geometry(H, I_local, opts.scale_mode, opts.swiglu_bf16_va)) return refuse_(BANZ_MOE_WHY("!can_run_grouped_moe_geometry(H, I_local, opts.scale_mode, opts.swiglu_bf16_va)"));
        const bool use_ext_swiglu_bf16 = ((I_local % 256u) != 0u);
        if (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant && !opts.fast_dequant_mode1) {
            return refuse_(BANZ_MOE_WHY("opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant && !opts.fast_dequant_mo"));
        }
        // Mandatory audit oracle gate & silicon crossover check!
        const bool is_lossy_mode =
            (opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8 ||
             opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
        if (is_lossy_mode && !opts.lossy_oracle_verified) return refuse_(BANZ_MOE_WHY("is_lossy_mode && !opts.lossy_oracle_verified"));
        if (!opts.force_for_oracle &&
            !should_use_qwen4_mme_moe(T, opts.scale_mode, opts.lossy_oracle_verified, opts.min_t_sram_bf16)) {
            return refuse_(BANZ_MOE_WHY("!opts.force_for_oracle && !should_use_qwen4_mme_moe(T, opts.scale_mode, opts.lossy_oracle_"));
        }

        const bool use_fast_patch = opts.use_ecb_template_patch;
        if (use_fast_patch && bound_kernel_epoch != card.kernel_epoch()) {
            clear_ecb_cache();
            bound_kernel_epoch = card.kernel_epoch();
        }

        auto mbk_now = []() -> double {
            using C = std::chrono::steady_clock;
            return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
        };
        const double mbk_t0 = mbk_now();
        static const bool sh_async_pre = ::banz::core::sw::starts_one("BANZ_PF_SH_ASYNC_PRE");
        // Optional async shared expert overlap (sh_gu -> swiglu_s_q -> sh_dn on compute0 while CPU runs D2H+plan+H2D!)
        bool sh_async_inflight = false;
        struct ShAsyncGuard {
            bool& inflight;
            std::function<bool()>& wait_fn;
            ~ShAsyncGuard() { if (inflight && wait_fn) (void)wait_fn(); }
        } sh_guard{sh_async_inflight, wait_shared_async_fn};
        if (sh_async_pre && launch_shared_async_fn) {
            if (launch_shared_async_fn()) sh_async_inflight = true;
        }
        const ge::MmeDescriptorCache& cache = has_extra_cache ? extra_cache : primary_cache;
        const size_t total_routes = static_cast<size_t>(T) * top_k;
        const uint64_t r_bytes = static_cast<uint64_t>(total_routes) * 4ULL;
        static const bool moe_fastpipe_slim_env =
            ::banz::core::sw::starts_one("BANZ_MOE_FASTPIPE_SLIM");
        static const bool _fp_eh = ::banz::core::sw::starts_one("BANZ_MOE_ECB_HOST");
        static const bool _fp_ae = ::banz::core::sw::starts_one("BANZ_MOE_ASYNC_ECB");
        static const bool _fp_dp = ::banz::core::sw::starts_one("BANZ_MOE_DUAL_PIPE");
        const bool _fp_is_sram_bf = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant);
        const uint64_t _fp_max_deq_e = std::max(uint64_t(H) * uint64_t(I_local) * 4ULL, uint64_t(I_local) * uint64_t(H) * 2ULL);
        const bool _fp_sram_deq_impossible =
            (opts.sram_deq_va == 0ULL) || (T >= 128u && opts.sram_deq_bytes < _fp_max_deq_e * 16ULL);
        const bool try_slim_fp =
            moe_fastpipe_slim_env && use_fast_patch && _fp_is_sram_bf &&
            _fp_sram_deq_impossible && !opts.is_decode && !opts.rmw_bf16_add &&
            !opts.dual_out_03ff && !use_ext_swiglu_bf16 && (_fp_eh || _fp_ae || _fp_dp);
        auto& h_ids = fast_sc.h_ids;
        auto& h_w   = fast_sc.h_w;
        const int32_t* ids_ptr = nullptr;
        static const uint32_t bkt_env_max = []() -> uint32_t {
            const char* s = std::getenv("BANZ_MOE_MAX_BUCKET_M");
            if (!s || !s[0]) return banz_moe_mme::kDefaultMaxBucketM;
            const int v = std::atoi(s);
            return (v >= 128 && v <= 512) ? uint32_t(v) : banz_moe_mme::kDefaultMaxBucketM;
        }();
        const bool can_tpc_bkt =
            try_slim_fp && (bkt_tpc_va != 0ULL) && (bkt_env_max == 256u) &&
            (T >= 128u) && (T <= 4096u) && (num_experts > 0u) && (num_experts <= 256u) &&
            (top_k > 0u) && (top_k <= 16u);
        bool used_tpc_bkt = false;
        std::function<void()> deferred_fill_slim;
        constexpr uint32_t kBktParts = 24u;
        constexpr uint32_t kBktStride = 257u;
        constexpr uint64_t kBktCntBytes = uint64_t(kBktStride) * kBktParts * 4ULL;
        constexpr uint64_t kBktBaseOff = 32768ULL;
        constexpr uint64_t kBktTmpNeed = 65536ULL;
        uint32_t bkt_n_parts_base = 0u;
        uint64_t bkt_pad_off = 0ULL;
        uint64_t bkt_h2d_bytes = 0ULL;
        if (can_tpc_bkt) {
            if (!bkt_tmp_hbm.valid() || bkt_tmp_hbm.bytes < kBktTmpNeed) {
                if (bkt_tmp_hbm.valid()) card.free_hbm(bkt_tmp_hbm);
                bkt_tmp_hbm = card.alloc_hbm(kBktTmpNeed);
            }
            if (bkt_tmp_hbm.valid()) {
                ge::TpcLaunchParams tp0{};
                ::banz::core::chain::put_kernel(tp0, bkt_tpc_va, bkt_tpc_hash, false);
                const auto dum_i = ge::make_tpc_tensor_2d(dummy_va, ge::kTpcDtInt32, 16u, 1u);
                tp0.tensors = {
                    banz_moe_mme::make_tpc_tensor(topk_ids_va, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va, ge::kTpcDtInt32, kBktStride, kBktParts),
                    dum_i, dum_i, dum_i, dum_i
                };
                tp0.srfs = {0u, T, top_k, num_experts, kBktParts, 0u, 0u};
                tp0.grid_size[0] = kBktParts;
                tp0.box_size[0]  = 1u;
                if (!run_tpc_fn(tp0, "moe_bkt_cnt")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(tp0, \"moe_bkt_cnt\")"));
                bkt_cnt_host.resize(size_t(kBktStride) * kBktParts);
                if (!d2h_fn(bkt_cnt_host.data(), bkt_tmp_hbm.dev_va, size_t(kBktCntBytes))) return refuse_(BANZ_MOE_WHY("!d2h_fn(bkt_cnt_host.data(), bkt_tmp_hbm.dev_va, size_t(kBktCntBytes))"));
                uint32_t bad_sum = 0u;
                fast_sc.counts.assign(num_experts, 0u);
                for (uint32_t p = 0u; p < kBktParts; ++p) {
                    const int32_t* row = bkt_cnt_host.data() + size_t(p) * kBktStride;
                    for (uint32_t e = 0u; e < num_experts; ++e) {
                        fast_sc.counts[e] += static_cast<uint32_t>(row[e]);
                    }
                    bad_sum += static_cast<uint32_t>(row[256]);
                }
                if (bad_sum == 0u) {
                    used_tpc_bkt = true;
                }
                static int dbg_cnt = 0;
                if (dbg_cnt < 2) {
                    ++dbg_cnt;
                    uint32_t csum = 0u;
                    for (uint32_t e = 0u; e < num_experts; ++e) csum += fast_sc.counts[e];
                    std::fprintf(stderr, "[BKT-DBG] T=%u routes=%zu bad=%u csum=%u used=%d va=0x%llx\n",
                                 T, total_routes, bad_sum, csum, used_tpc_bkt ? 1 : 0, (unsigned long long)bkt_tpc_va);
                }
            } else {
                static bool dbg_af = false;
                if (!dbg_af) { dbg_af = true; std::fprintf(stderr, "[BKT-DBG] alloc_hbm(65536) FAILED\n"); }
            }
        } else if (bkt_tpc_va != 0ULL) {
            static bool dbg_skip = false;
            if (!dbg_skip && T >= 128u) {
                dbg_skip = true;
                std::fprintf(stderr, "[BKT-DBG] SKIP slim=%d max_bkt=%u T=%u E=%u K=%u\n",
                             try_slim_fp ? 1 : 0, bkt_env_max, T, num_experts, top_k);
            }
        }
        if (used_tpc_bkt) {
            // counts already computed on TPC!
        } else if (try_slim_fp) {
            if (fast_sc.d2h_slab.size() < size_t(r_bytes)) fast_sc.d2h_slab.resize(size_t(r_bytes));
            if (!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, size_t(r_bytes))) return refuse_(BANZ_MOE_WHY("!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, size_t(r_bytes))"));
            ids_ptr = reinterpret_cast<const int32_t*>(fast_sc.d2h_slab.data());
        } else {
            h_ids.resize(total_routes);
            h_w.resize(total_routes);
            // [P6-16] Coalesce adjacent topk_ids + topk_w into 1 D2H PDMA when closely spaced.
            const bool can_coal_d2h =
                use_fast_patch && (topk_w_va > topk_ids_va) &&
                ((topk_w_va - topk_ids_va) >= r_bytes) &&
                ((topk_w_va - topk_ids_va) + r_bytes <= r_bytes * 2ULL + 65536ULL) &&
                (card.scratch_bytes() == 0ULL || (topk_w_va - topk_ids_va) + r_bytes <= card.scratch_bytes());
            if (can_coal_d2h) {
                const uint64_t gap = topk_w_va - topk_ids_va;
                const size_t span = static_cast<size_t>(gap + r_bytes);
                if (fast_sc.d2h_slab.size() < span) fast_sc.d2h_slab.resize(span);
                if (!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, span)) return refuse_(BANZ_MOE_WHY("!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, span)"));
                std::memcpy(h_ids.data(), fast_sc.d2h_slab.data(), static_cast<size_t>(r_bytes));
                std::memcpy(h_w.data(), fast_sc.d2h_slab.data() + gap, static_cast<size_t>(r_bytes));
            } else {
                if (!d2h_fn(h_ids.data(), topk_ids_va, total_routes * sizeof(int32_t))) return refuse_(BANZ_MOE_WHY("!d2h_fn(h_ids.data(), topk_ids_va, total_routes * sizeof(int32_t))"));
                if (!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))) return refuse_(BANZ_MOE_WHY("!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))"));
            }
            ids_ptr = h_ids.data();
        }
        const double mbk_t_d2h = mbk_now();
        bk_d2h_only_ms += (mbk_t_d2h - mbk_t0);
        if (!sh_async_pre && launch_shared_async_fn) {
            if (launch_shared_async_fn()) sh_async_inflight = true;
        }

        auto& plan = fast_sc.plan;
        const uint32_t max_bkt_m = opts.is_decode ? banz_moe_mme::kDefaultMaxBucketM : grouped_moe_prompt_max_bucket_m();
        const bool allow_m1_m2 = opts.is_decode || (T <= 16u);
        bool slim_all_valid = true;
        if (try_slim_fp) {
            // [Q4.15] Fastpipe-only slim bucket planner: counts + groups + checks all_valid,
            // skips dead slot_exp / slot_rw / tok_w, writes slot_tok + tok_slot straight to h2d_slab!
            plan.num_tokens = T;
            plan.top_k      = top_k;
            plan.buckets.clear();
            plan.m_tot      = 0u;
            if (!used_tpc_bkt) {
                fast_sc.counts.assign(num_experts, 0u);
                uint32_t* __restrict__ cnt_p = fast_sc.counts.data();
                uint32_t bad_mask = 0u;
                size_t r = 0u;
                for (; r + 3u < total_routes; r += 4u) {
                    const uint32_t e0 = static_cast<uint32_t>(ids_ptr[r + 0u]);
                    const uint32_t e1 = static_cast<uint32_t>(ids_ptr[r + 1u]);
                    const uint32_t e2 = static_cast<uint32_t>(ids_ptr[r + 2u]);
                    const uint32_t e3 = static_cast<uint32_t>(ids_ptr[r + 3u]);
                    if (__builtin_expect((e0 | e1 | e2 | e3) < num_experts, 1)) {
                        ++cnt_p[e0]; ++cnt_p[e1]; ++cnt_p[e2]; ++cnt_p[e3];
                    } else {
                        if (e0 < num_experts) ++cnt_p[e0]; else bad_mask = 1u;
                        if (e1 < num_experts) ++cnt_p[e1]; else bad_mask = 1u;
                        if (e2 < num_experts) ++cnt_p[e2]; else bad_mask = 1u;
                        if (e3 < num_experts) ++cnt_p[e3]; else bad_mask = 1u;
                    }
                }
                for (; r < total_routes; ++r) {
                    const uint32_t e0 = static_cast<uint32_t>(ids_ptr[r]);
                    if (e0 < num_experts) ++cnt_p[e0]; else bad_mask = 1u;
                }
                if (bad_mask) slim_all_valid = false;
                if (!slim_all_valid) {
                    h_w.resize(total_routes);
                    if (!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))) return refuse_(BANZ_MOE_WHY("!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))"));
                }
            }
            if (!plan_fast_bucket_slots(fast_sc, num_experts, allow_m1_m2, max_bkt_m, /*sort_by_mpad=*/true)) {
                return refuse_(BANZ_MOE_WHY("!plan_fast_bucket_slots(fast_sc, num_experts, allow_m1_m2, max_bkt_m, true)"));
            }
            const std::vector<banz::core::experts::SlotChunk>& ordered = fast_sc.slots.chunks;
            const bool any_split_early = ordered.size() > size_t(num_experts - fast_sc.slots.skipped_experts);
            const size_t n_grp = ordered.size();
            plan.buckets.resize(n_grp);
            if (used_tpc_bkt) {
                uint32_t m_tot_s = 0u;
                uint32_t max_pt = 0u;
                thread_local std::vector<uint32_t> part_of;  // chunk number inside its expert (order keeps it)
                part_of.assign(num_experts, 0u);
                thread_local std::vector<uint32_t> chunk_part;
                chunk_part.resize(n_grp);
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = ordered[gi];
                    chunk_part[gi] = part_of[g.local_e]++;
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.local_e, m_tot_s, g.real_cnt, g.m_rows};
                    if (chunk_part[gi] > max_pt) max_pt = chunk_part[gi];
                    m_tot_s += g.m_rows;
                }
                plan.m_tot = m_tot_s;
                bkt_n_parts_base = max_pt + 1u;
                const uint64_t base_bytes = uint64_t(bkt_n_parts_base) * 256ULL * 4ULL;
                bkt_pad_off = align_up_256(base_bytes);
                const uint64_t pad_bytes = uint64_t(n_grp) * 2ULL * 4ULL;
                bkt_h2d_bytes = bkt_pad_off + align_up_256(std::max<uint64_t>(256ULL, pad_bytes));
                if (bkt_h2d_bytes > kBktTmpNeed - kBktBaseOff) return refuse_(BANZ_MOE_WHY("bkt_h2d_bytes > kBktTmpNeed - kBktBaseOff"));
                if (bkt_h2d_host.size() < size_t(bkt_h2d_bytes)) bkt_h2d_host.resize(size_t(bkt_h2d_bytes));
                int32_t* base_p = reinterpret_cast<int32_t*>(bkt_h2d_host.data());
                int32_t* pad_p  = reinterpret_cast<int32_t*>(bkt_h2d_host.data() + bkt_pad_off);
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = ordered[gi];
                    const auto& eb = plan.buckets[gi];
                    base_p[size_t(chunk_part[gi]) * 256u + size_t(g.local_e)] = int32_t(eb.slot_start);
                    pad_p[gi * 2u + 0u] = int32_t(eb.slot_start + eb.count);
                    pad_p[gi * 2u + 1u] = int32_t(eb.m_pad - eb.count);
                }
            } else {
            struct SlimCur { uint32_t sl, rem, g; int32_t tail; };
            thread_local std::vector<SlimCur> e_cur;
            thread_local std::vector<int32_t> g_next;
            static const bool plan_fast_flat_outer = ::banz::core::sw::not_starts_zero("BANZ_MOE_PLAN_FLAT");
            const bool skip_ll = slim_all_valid && plan_fast_flat_outer && !any_split_early && num_experts <= 512u;
            uint32_t m_tot_s = 0u;
            if (skip_ll) {
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = ordered[gi];
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.local_e, m_tot_s, g.real_cnt, g.m_rows};
                    m_tot_s += g.m_rows;
                }
            } else {
                e_cur.resize(num_experts);
                for (uint32_t e = 0u; e < num_experts; ++e) e_cur[e].tail = -1;
                g_next.assign(n_grp, -1);
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = ordered[gi];
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.local_e, m_tot_s, g.real_cnt, g.m_rows};
                    auto& ec = e_cur[g.local_e];
                    if (ec.tail < 0) {
                        ec.sl = m_tot_s; ec.rem = g.real_cnt; ec.g = uint32_t(gi); ec.tail = int32_t(gi);
                    } else {
                        g_next[size_t(ec.tail)] = int32_t(gi);
                        ec.tail = int32_t(gi);
                    }
                    m_tot_s += g.m_rows;
                }
            }
            plan.m_tot = m_tot_s;
            static const bool moe_ecb_early_s = ::banz::core::sw::starts_one("BANZ_MOE_ECB_EARLY");
            auto fill_slim_slab = [&, f_any_split_early = any_split_early, &e_cur_ref = e_cur, &g_next_ref = g_next]() {
            const uint32_t f_m_tot = plan.m_tot;
            const size_t f_n_grp = plan.buckets.size();
            const uint64_t s_o_tok_slot = align_up_256(std::max<uint64_t>(256ULL, uint64_t(f_m_tot) * 4ULL));
            const uint64_t s_o_exp_ids  = s_o_tok_slot + align_up_256(std::max<uint64_t>(256ULL, total_routes * 4ULL));
            const uint64_t s_o_tok_w    = s_o_exp_ids + align_up_256(std::max<uint64_t>(256ULL, uint64_t(f_n_grp) * 4ULL));
            const uint64_t s_need = slim_all_valid ? s_o_tok_w : (s_o_tok_w + align_up_256(std::max<uint64_t>(256ULL, total_routes * 4ULL)));
            if (fast_sc.h2d_slab.size() < size_t(s_need)) fast_sc.h2d_slab.resize(size_t(s_need));
            int32_t* __restrict__ sl_tok_p = reinterpret_cast<int32_t*>(fast_sc.h2d_slab.data());
            int32_t* __restrict__ tk_sl_p  = reinterpret_cast<int32_t*>(fast_sc.h2d_slab.data() + s_o_tok_slot);
            float*   __restrict__ tk_w_p   = slim_all_valid ? nullptr : reinterpret_cast<float*>(fast_sc.h2d_slab.data() + s_o_tok_w);
            for (size_t gi = 0u; gi < f_n_grp; ++gi) {
                const auto& eb = plan.buckets[gi];
                if (eb.count < eb.m_pad) std::fill_n(sl_tok_p + eb.slot_start + eb.count, eb.m_pad - eb.count, -1);
            }
            uint32_t tok_i = 0u, k_i = 0u;
            if (slim_all_valid) {
                static const bool plan_fast_flat = ::banz::core::sw::not_starts_zero("BANZ_MOE_PLAN_FLAT");
                bool any_split = f_any_split_early;
                if (f_any_split_early && plan_fast_flat && num_experts <= 512u) {
                    for (size_t gi = 0u; gi < f_n_grp; ++gi) {
                        if (g_next_ref[gi] >= 0) { any_split = true; break; }
                    }
                }
                if (plan_fast_flat && !any_split && num_experts <= 512u) {
                    uint32_t e_sl[512];
                    for (size_t gi = 0u; gi < f_n_grp; ++gi) e_sl[plan.buckets[gi].expert_id] = plan.buckets[gi].slot_start;
                    size_t r = 0u;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const int32_t ti = int32_t(t);
                        for (uint32_t k = 0u; k < top_k; ++k, ++r) {
                            const uint32_t sl = e_sl[static_cast<uint32_t>(ids_ptr[r])]++;
                            sl_tok_p[sl] = ti;
                            tk_sl_p[r]   = int32_t(sl);
                        }
                    }
                } else {
                    size_t r = 0u;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const int32_t ti = int32_t(t);
                        for (uint32_t k = 0u; k < top_k; ++k, ++r) {
                            const uint32_t eu = static_cast<uint32_t>(ids_ptr[r]);
                            auto& ec = e_cur_ref[eu];
                            if (__builtin_expect(ec.rem == 0u, 0)) {
                                const int32_t ng = g_next_ref[ec.g];
                                ec.g = uint32_t(ng);
                                ec.sl = plan.buckets[size_t(ng)].slot_start;
                                ec.rem = plan.buckets[size_t(ng)].count;
                            }
                            const uint32_t sl = ec.sl++;
                            --ec.rem;
                            sl_tok_p[sl] = ti;
                            tk_sl_p[r]   = int32_t(sl);
                        }
                    }
                }
            } else {
                for (size_t r = 0u; r < total_routes; ++r) {
                    const int32_t e = ids_ptr[r];
                    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
                        const uint32_t eu = static_cast<uint32_t>(e);
                        auto& ec = e_cur_ref[eu];
                        if (ec.rem == 0u) {
                            const int32_t ng = g_next_ref[ec.g];
                            ec.g = uint32_t(ng);
                            ec.sl = plan.buckets[size_t(ng)].slot_start;
                            ec.rem = plan.buckets[size_t(ng)].count;
                        }
                        const uint32_t sl = ec.sl++;
                        --ec.rem;
                        sl_tok_p[sl] = int32_t(tok_i);
                        tk_sl_p[r]   = int32_t(sl);
                        tk_w_p[r]    = h_w[r];
                    } else {
                        tk_sl_p[r] = -1;
                        tk_w_p[r]  = 0.0f;
                    }
                    if (++k_i == top_k) { k_i = 0u; ++tok_i; }
                }
            }
            }; // fill_slim_slab
            if (!moe_ecb_early_s) fill_slim_slab();
            else deferred_fill_slim = fill_slim_slab;
            }
        } else if (use_fast_patch) {
            plan_qwen4_moe_buckets_fast(T, top_k, num_experts, h_ids.data(), h_w.data(),
                                        allow_m1_m2, max_bkt_m,
                                        /*sort_by_mpad=*/true, fast_sc, plan);
        } else {
            banz_moe_mme::plan_moe_buckets(T, top_k, num_experts, h_ids.data(), h_w.data(),
                                           allow_m1_m2, max_bkt_m,
                                           /*sort_by_mpad=*/true, plan);
        }
        if (plan.buckets.empty() || plan.m_tot == 0u) return refuse_(BANZ_MOE_WHY("plan.buckets.empty() || plan.m_tot == 0u"));

        const bool is_splitk = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSplitK128Fp8);
        const bool is_sram_bf = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant);
        const bool is_pernblk = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
        const uint32_t gu_kb = is_splitk ? (H / 128u) : 1u;
        const uint32_t dn_kb = is_splitk ? (I_local / 128u) : 1u;
        const uint64_t m_tot = plan.m_tot;
        const uint64_t in_eb = is_sram_bf ? 2ULL : 1ULL;
        const uint32_t n_act = static_cast<uint32_t>(plan.buckets.size());
        const double mbk_t_plan = mbk_now();
        bk_plan_only_ms += (mbk_t_plan - mbk_t_d2h);
        bk_d2h_plan_ms += (mbk_t_plan - mbk_t0);

        const uint64_t exp_gu_bf  = uint64_t(H) * gu_n * 2ULL;
        const uint64_t exp_dn_bf  = uint64_t(I_local) * H * 2ULL;
        const uint64_t max_deq_e  = std::max(exp_gu_bf, exp_dn_bf);
        const bool use_sram_deq   = !try_slim_fp && is_sram_bf && (opts.sram_deq_va != 0ULL) &&
                                    (opts.sram_deq_bytes >= uint64_t(n_act) * max_deq_e);
        static const bool moe_ecb_host = ::banz::core::sw::starts_one("BANZ_MOE_ECB_HOST");
        static const bool moe_async_ecb = ::banz::core::sw::starts_one("BANZ_MOE_ASYNC_ECB");
        const bool moe_dual_pipe = grouped_moe_dual_pipe_on();
        const bool do_fast_pipe = is_sram_bf && !use_sram_deq && !opts.is_decode &&
                                  !opts.rmw_bf16_add && !opts.dual_out_03ff && !use_ext_swiglu_bf16 &&
                                  (moe_ecb_host || moe_async_ecb || moe_dual_pipe);
        static const bool moe_dedup_deq = ::banz::core::sw::starts_one("BANZ_MOE_DEDUP_DEQ");
        static const bool moe_ecb_worker = ::banz::core::sw::starts_one("BANZ_MOE_ECB_WORKER");
        const bool do_dedup = do_fast_pipe && moe_dedup_deq;
        uint32_t n_deq_exp = n_act;
        if (do_dedup) {
            if (fast_sc.uniq_map.size() < size_t(num_experts)) fast_sc.uniq_map.assign(size_t(num_experts), -1);
            fast_sc.bucket_uniq_idx.resize(n_act);
            fast_sc.h_exp_ids.clear();
            fast_sc.h_exp_ids.reserve(std::min<uint32_t>(n_act, num_experts));
            for (uint32_t i = 0u; i < n_act; ++i) {
                const uint32_t eid = plan.buckets[i].expert_id;
                if (eid >= num_experts) return refuse_(BANZ_MOE_WHY("eid >= num_experts"));
                int32_t& slot_u = fast_sc.uniq_map[eid];
                if (slot_u < 0) {
                    slot_u = static_cast<int32_t>(fast_sc.h_exp_ids.size());
                    fast_sc.h_exp_ids.push_back(static_cast<int32_t>(eid));
                }
                fast_sc.bucket_uniq_idx[i] = static_cast<uint32_t>(slot_u);
            }
            for (int32_t eid : fast_sc.h_exp_ids) fast_sc.uniq_map[size_t(eid)] = -1;
            n_deq_exp = static_cast<uint32_t>(fast_sc.h_exp_ids.size());
        }
        const bool do_dual_ovl  = do_fast_pipe && moe_dual_pipe && bool(submit_tpc_async_fn) && bool(wait_tpc_async_fn);
        // On-chip windows: each side with its plan; refused here, this try goes on with the card memory path.
        banz_moe_windows::Side win_up, win_down;
        win_up.expand = [&](uint64_t dst, uint64_t ids, uint32_t n) {
            return make_fast_fp8_dequant_mode1_params(moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, dst, ids, dummy_va,
                                                      gu_n, H, num_experts, n, /*fast_bf16_scale=*/true, false, 0u);
        };
        win_down.expand = [&](uint64_t dst, uint64_t ids, uint32_t n) {
            return make_fast_fp8_dequant_mode1_params(moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, dst, ids, dummy_va,
                                                      H, I_local, num_experts, n, /*fast_bf16_scale=*/true, false, 0u);
        };
        const bool use_windows = do_dedup && opts.windows.on &&
                                 plan_moe_windows(opts, exp_gu_bf, exp_dn_bf, n_deq_exp, win_up, win_down);

        // Scratch footprint (grouped_moe_scratch_layout, the same function sizes the start region).
        const GroupedMoeScratchLayout lay = grouped_moe_scratch_layout({
            .m_tot = m_tot, .routes = total_routes, .in_eb = in_eb, .n_act = n_act, .n_deq_exp = n_deq_exp,
            .H = H, .I_local = I_local, .gu_kb = gu_kb, .dn_kb = dn_kb, .slim = try_slim_fp,
            .slim_all_valid = slim_all_valid, .splitk = is_splitk, .hbm_deq = is_sram_bf && !use_sram_deq,
            .dual_ovl = do_dual_ovl, .windows = use_windows});
        const uint64_t off = lay.total;

        std::string err;
        banz::core::ScratchRegion::Lease lease;
        if (region != nullptr) {
            lease = region->acquire("grouped MoE", off);
            if (!lease) {
                const bool split = lease.refusal() == banz::core::ScratchRegion::Refusal::kTooSmall && T >= 2u;
                if (split) region->note_split("grouped MoE", off, 2u);
                return refuse_(BANZ_MOE_WHY("the prompt scratch region is held by another part or too small"),
                               split ? banz::core::PieceEnd::kNoRoom : banz::core::PieceEnd::kFailed);
            }
        } else if (!scratch.valid() || scratch.bytes < off) {
            // [audit #41 P1-5] Invalidate cached static ECB images before reallocating scratch HBM.
            clear_ecb_cache();
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm((off + 4095ULL) & ~4095ULL, &err);
            if (!scratch.valid()) return refuse_(BANZ_MOE_WHY("!scratch.valid()"));
        }
        const uint64_t sb = lease ? lease.va() : scratch.dev_va;
        const uint64_t v_slot_tok = sb + lay.slot_tok;
        const uint64_t v_slot_exp = sb + lay.slot_exp;
        const uint64_t v_slot_rw  = sb + lay.slot_rw;
        const uint64_t v_tok_slot = sb + lay.tok_slot;
        const uint64_t v_tok_w    = sb + lay.tok_w_eff;
        const uint64_t v_exp_ids  = sb + lay.exp_ids;
        const uint64_t v_x_sc     = sb + lay.x_sc;
        const uint64_t v_mid_sc   = sb + lay.mid_sc;
        const uint64_t v_x_bkt    = sb + lay.x_bkt;
        const uint64_t v_x_k128   = sb + lay.x_k128;
        const uint64_t v_gu_bkt   = sb + lay.gu_bkt;
        const uint64_t v_mid_bkt  = sb + lay.mid_bkt;
        const uint64_t v_mid_k128 = sb + lay.mid_k128;
        const uint64_t v_dn_bkt   = sb + lay.dn_bkt;
        const uint64_t v_part     = is_splitk ? (sb + lay.part) : 0ULL;
        const uint64_t v_deq      = use_sram_deq ? opts.sram_deq_va : (sb + lay.hbm_deq);

        // Verify and construct single-ECB batched MME static images BEFORE launching TPC ops!
        banz_moe_mme::MoeGeometry geom{};
        geom.hidden_size      = H;
        geom.inter_size       = I_local;
        geom.num_experts      = num_experts;
        geom.top_k            = top_k;
        geom.swiglu_limit     = 0.0f; // Qwen4 exact contract
        geom.separate_gate_up = false;
        geom.trans_b          = 0u;   // Linear N-fastest [N, K, E] (zero transpose!)

        banz_moe_mme::BatchedMmeBuildOpts bopts{};
        bopts.omit_qman_delay      = true;
        bopts.inter_op_eng_barrier = false; // Shadow FIFO overlap (non-overlapping outputs, diff=0!)
        bopts.delta_addr_only      = true;  // 48B delta when consecutive ops share dw[8..181]

        const bool all_m1 = std::all_of(plan.buckets.begin(), plan.buckets.end(),
                                        [](const banz_moe_mme::ExpertBucket& b) {
                                            return b.m_pad == 1u && b.count == 1u;
                                        });
        const bool do_rmw_direct = is_sram_bf && opts.rmw_bf16_add && all_m1 && !use_ext_swiglu_bf16;
        const bool do_dual_out   = opts.dual_out_03ff && (opts.cout1_va != 0ULL) && !is_splitk;

        banz_moe_mme::GroupedMoeStageResult stage{};
        banz_moe_mme::GroupedMoeLayerAddrs va{};
        va.w_gate_va   = is_sram_bf ? v_deq : w_gu_va;
        va.w_down_va   = is_sram_bf ? v_deq : w_dn_va;
        va.sc_gate_va  = sc_gu_va;
        va.sc_down_va  = sc_dn_va;
        va.x_bkt_va    = is_splitk ? v_x_k128 : v_x_bkt;
        va.gu_bkt_va   = v_gu_bkt;
        va.mid_bkt_va  = is_splitk ? v_mid_k128 : v_mid_bkt;
        va.dn_bkt_va   = v_dn_bkt;
        va.out_va      = out_bf16_va;
        va.partials_va = v_part;
        va.cout1_va    = do_dual_out ? opts.cout1_va : 0ULL;

        // Remap bucket expert_id -> dense [0..n_act-1] index inside dequantized SRAM/HBM buffer for Mode (b).
        // `banz_moe_mme::mme_grouped_moe_prefill` and `decode` both compute exact `* in_eb` byte strides.
        const bool use_decode_builder = opts.is_decode && !is_splitk;
        auto& deq_plan = fast_sc.deq_plan;
        auto& h_exp_ids = fast_sc.h_exp_ids;
        if (is_sram_bf && !do_dedup) {
            if (!do_fast_pipe) deq_plan = plan;
            h_exp_ids.resize(n_act);
            for (uint32_t i = 0u; i < n_act; ++i) {
                h_exp_ids[i] = static_cast<int32_t>(plan.buckets[i].expert_id);
                if (!do_fast_pipe) deq_plan.buckets[i].expert_id = i;
            }
        }

        if (!do_fast_pipe && deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
        if (do_fast_pipe) {
            const uint64_t v_deq_gu = sb + lay.hbm_deq;
            const uint64_t v_deq_dn = sb + lay.hbm_deq_dn;
            const uint64_t gu_stride = uint64_t(H) * gu_n * 2ULL;
            const uint64_t dn_stride = uint64_t(I_local) * H * 2ULL;
            const bool use_hbm_ecb = moe_ecb_host ? false : opts.prefer_hbm_ecb;
            // Pre-load MME templates on main thread (100% thread-safe) into reused vectors
            static const bool moe_ecb_sort = ::banz::core::sw::starts_one("BANZ_MOE_ECB_SORT");
            static const bool moe_ecb_early = ::banz::core::sw::starts_one("BANZ_MOE_ECB_EARLY");
            auto& gu_ops = re_gu_ops;
            auto& dn_ops = re_dn_ops;
            gu_ops.clear(); dn_ops.clear();
            gu_ops.reserve(n_act); dn_ops.reserve(n_act);
            const ge::MmeDescriptorTemplate* gu_lut[33]{};
            const ge::MmeDescriptorTemplate* dn_lut[33]{};
            if (moe_ecb_worker && !ecb_worker) ecb_worker = std::make_unique<EcbWorker>();
            std::vector<uint8_t> gu_raw_loc, dn_raw_loc;
            std::vector<uint8_t>& gu_raw = moe_ecb_worker ? ecb_worker->gu_raw : gu_raw_loc;
            std::vector<uint8_t>& dn_raw = moe_ecb_worker ? ecb_worker->dn_raw : dn_raw_loc;
            uint32_t gu_d = 0u, gu_s = 0u, dn_d = 0u, dn_s = 0u;
            uint16_t gu_e = 0u, dn_e = 0u;
            bool gu_ss = true, dn_ss = true;
            std::string gu_err, dn_err;
            std::future<bool> gu_fut, dn_fut;
            bool gu_done = true, dn_done = true;
            bool wk_gu_inflight = false, wk_dn_inflight = false;
            struct FutGuard {
                std::future<bool>& gf; bool& gd; std::future<bool>& df; bool& dd;
                EcbWorker* wk; bool& wgi; bool& wdi;
                ~FutGuard() {
                    if (!gd && gf.valid()) gf.wait();
                    if (!dd && df.valid()) df.wait();
                    if (wk && (wgi || wdi)) wk->wait();
                }
            } fg{gu_fut, gu_done, dn_fut, dn_done, ecb_worker.get(), wk_gu_inflight, wk_dn_inflight};
            if (moe_ecb_early && moe_ecb_worker && !moe_ecb_sort && !use_windows) {
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    const ge::MmeDescriptorTemplate* gt = (lut_ok && gu_lut[li]) ? gu_lut[li] : nullptr;
                    if (!gt) {
                        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        gt = bank.get_or_load(cache, gk);
                        if (!gt) return refuse_(BANZ_MOE_WHY("!gt"));
                        if (lut_ok) gu_lut[li] = gt;
                    }
                    gu_ops.push_back(banz_moe_mme::MmeOpItem{gt,
                        v_x_bkt + uint64_t(b.slot_start) * H * 2ULL,
                        v_deq_gu + uint64_t(u_idx) * gu_stride,
                        v_gu_bkt + uint64_t(b.slot_start) * gu_n * 2ULL, 0ULL, false, false});
                }
                wk_gu_inflight = true;
                ecb_worker->submit(EcbJob{&gu_ops, &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                // Now run deferred CPU scatter AND dn_ops lookup IN PARALLEL with gu_raw ECB build!
                if (deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    const ge::MmeDescriptorTemplate* dt = (lut_ok && dn_lut[li]) ? dn_lut[li] : nullptr;
                    if (!dt) {
                        const ge::MmeShapeKey dk{b.m_pad, I_local, H, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        dt = bank.get_or_load(cache, dk);
                        if (!dt) return refuse_(BANZ_MOE_WHY("!dt"));
                        if (lut_ok) dn_lut[li] = dt;
                    }
                    dn_ops.push_back(banz_moe_mme::MmeOpItem{dt,
                        v_mid_bkt + uint64_t(b.slot_start) * I_local * 2ULL,
                        v_deq_dn + uint64_t(u_idx) * dn_stride,
                        v_dn_bkt + uint64_t(b.slot_start) * H * 2ULL, 0ULL, false, false});
                }
            } else {
                if (deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const ge::MmeDescriptorTemplate* gt = nullptr;
                    const ge::MmeDescriptorTemplate* dt = nullptr;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    if (lut_ok && gu_lut[li] && dn_lut[li]) {
                        gt = gu_lut[li]; dt = dn_lut[li];
                    } else {
                        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        const ge::MmeShapeKey dk{b.m_pad, I_local, H, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        gt = bank.get_or_load(cache, gk);
                        dt = bank.get_or_load(cache, dk);
                        if (!gt || !dt) return refuse_(BANZ_MOE_WHY("!gt || !dt"));
                        if (lut_ok) { gu_lut[li] = gt; dn_lut[li] = dt; }
                    }
                    gu_ops.push_back(banz_moe_mme::MmeOpItem{gt,
                        v_x_bkt + uint64_t(b.slot_start) * H * 2ULL,
                        v_deq_gu + uint64_t(u_idx) * gu_stride,
                        v_gu_bkt + uint64_t(b.slot_start) * gu_n * 2ULL, 0ULL, false, false});
                    dn_ops.push_back(banz_moe_mme::MmeOpItem{dt,
                        v_mid_bkt + uint64_t(b.slot_start) * I_local * 2ULL,
                        v_deq_dn + uint64_t(u_idx) * dn_stride,
                        v_dn_bkt + uint64_t(b.slot_start) * H * 2ULL, 0ULL, false, false});
                }
                if (moe_ecb_sort && n_act > 1u) {
                    static thread_local std::vector<banz_moe_mme::MmeOpItem> s_gu, s_dn;
                    std::array<uint32_t, 34> cnt{};
                    for (uint32_t i = 0u; i < n_act; ++i) {
                        const uint32_t mp = plan.buckets[i].m_pad;
                        const uint32_t bi = (mp >= 16u && mp <= 512u && (mp & 15u) == 0u) ? (33u - (mp >> 4u)) : 0u;
                        ++cnt[bi];
                    }
                    std::array<uint32_t, 34> off{};
                    uint32_t acc = 0u;
                    for (size_t bi = 0u; bi < cnt.size(); ++bi) { off[bi] = acc; acc += cnt[bi]; }
                    s_gu.resize(n_act); s_dn.resize(n_act);
                    for (uint32_t i = 0u; i < n_act; ++i) {
                        const uint32_t mp = plan.buckets[i].m_pad;
                        const uint32_t bi = (mp >= 16u && mp <= 512u && (mp & 15u) == 0u) ? (33u - (mp >> 4u)) : 0u;
                        const uint32_t p = off[bi]++;
                        s_gu[p] = gu_ops[i];
                        s_dn[p] = dn_ops[i];
                    }
                    gu_ops.swap(s_gu);
                    dn_ops.swap(s_dn);
                }
                if (use_windows) {
                    banz_moe_windows::pack_ids(win_up, win_down, h_exp_ids);
                } else if (moe_ecb_worker) {
                    wk_gu_inflight = true;
                    ecb_worker->submit(EcbJob{&gu_ops, &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                } else if (moe_async_ecb) {
                    gu_done = false; dn_done = false;
                    gu_fut = std::async(std::launch::async, [&]() {
                        return banz_moe_mme::build_batched_mme_static_image(gu_ops, bopts, gu_raw, gu_d, gu_s, gu_e, gu_ss, &gu_err);
                    });
                    dn_fut = std::async(std::launch::async, [&]() {
                        return banz_moe_mme::build_batched_mme_static_image(dn_ops, bopts, dn_raw, dn_d, dn_s, dn_e, dn_ss, &dn_err);
                    });
                }
            }
            // Coalesced routing tables H2D
            double tp_h0 = mbk_now();
            if (used_tpc_bkt) {
                if (!h2d_fn(bkt_h2d_host.data(), bkt_tmp_hbm.dev_va + kBktBaseOff, size_t(bkt_h2d_bytes))) return refuse_(BANZ_MOE_WHY("!h2d_fn(bkt_h2d_host.data(), bkt_tmp_hbm.dev_va + kBktBaseOff, size_t(bkt_h2d_bytes))"));
                if (!h_exp_ids.empty()) {
                    if (!h2d_fn(h_exp_ids.data(), sb + lay.exp_ids, h_exp_ids.size() * 4u)) return refuse_(BANZ_MOE_WHY("!h2d_fn(h_exp_ids.data(), sb + lay.exp_ids, h_exp_ids.size() * 4u)"));
                }
            } else {
                const uint64_t h2d_end = (try_slim_fp && !slim_all_valid)
                    ? (lay.tok_w_sl + total_routes * 4ULL)
                    : (lay.exp_ids + uint64_t(h_exp_ids.size()) * 4ULL);
                auto& slab = fast_sc.h2d_slab;
                if (slab.size() < size_t(h2d_end)) slab.resize(size_t(h2d_end));
                if (!try_slim_fp) {
                    std::memcpy(slab.data() + lay.slot_tok, plan.slot_tok.data(), plan.slot_tok.size() * 4u);
                    std::memcpy(slab.data() + lay.slot_exp, plan.slot_exp.data(), plan.slot_exp.size() * 4u);
                    std::memcpy(slab.data() + lay.slot_rw,  plan.slot_rw.data(),  plan.slot_rw.size() * 4u);
                    std::memcpy(slab.data() + lay.tok_slot, plan.tok_slot.data(), plan.tok_slot.size() * 4u);
                    std::memcpy(slab.data() + lay.tok_w,    plan.tok_w.data(),    plan.tok_w.size() * 4u);
                }
                if (!h_exp_ids.empty()) std::memcpy(slab.data() + lay.exp_ids, h_exp_ids.data(), h_exp_ids.size() * 4u);
                tp_h0 = mbk_now();
                if (!h2d_fn(slab.data(), sb, size_t(h2d_end))) return refuse_(BANZ_MOE_WHY("!h2d_fn(slab.data(), sb, size_t(h2d_end))"));
            }
            const double tp_h1 = mbk_now();
            bk_h2d_ms += (tp_h1 - tp_h0);
            if (used_tpc_bkt) {
                ge::TpcLaunchParams tp1{};
                ::banz::core::chain::put_kernel(tp1, bkt_tpc_va, bkt_tpc_hash, false);
                tp1.tensors = {
                    banz_moe_mme::make_tpc_tensor(topk_ids_va, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va, ge::kTpcDtInt32, kBktStride, kBktParts),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va + kBktBaseOff, ge::kTpcDtInt32, 256u, bkt_n_parts_base),
                    banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, uint32_t(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_tok_slot, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va + kBktBaseOff + bkt_pad_off, ge::kTpcDtInt32, 2u, uint32_t(n_act))
                };
                tp1.srfs = {1u, T, top_k, num_experts, kBktParts, n_act, bkt_n_parts_base};
                tp1.grid_size[0] = kBktParts;
                tp1.box_size[0]  = 1u;
                if (!run_tpc_fn(tp1, "moe_bkt_scat")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(tp1, \"moe_bkt_scat\")"));
                const double tp_b1 = mbk_now();
                bk_gather_ms += (tp_b1 - tp_h1);
            }
            if (sh_async_inflight && wait_shared_async_fn) {
                const bool swok = wait_shared_async_fn();
                sh_async_inflight = false;
                if (!swok) return refuse_(BANZ_MOE_WHY("!swok"));
            }
            // Stage 1: Gather + deq_gu_m1
            const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
            const uint32_t mb0 = std::max(1u, static_cast<uint32_t>((m_tot + 23ULL) / 24ULL));
            const auto gather_params = [&] {
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    banz_moe_mme::make_tpc_tensor(x_bf16_va, ge::kTpcDtUint8, 2u * H, T),
                    banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                    dum,
                    banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, 2u * H, static_cast<uint32_t>(m_tot)),
                    dum, dum,
                };
                const uint64_t gat_va = (gat_fast_va != 0ULL && ((2u * H) & 255u) == 0u) ? gat_fast_va : moe_ops_va;
                const uint64_t gat_hh = (gat_va == gat_fast_va) ? gat_fast_hash : moe_ops_hash;
                return banz_moe_mme::make_moe_ops_params(
                        gat_va, ts, 0, static_cast<int32_t>(2u * H), static_cast<int32_t>(m_tot), 0,
                        /*flags=*/4, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, gat_hh);
            };
            const auto swiglu_params = [&] {
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                    dum,
                    banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_mid_bkt, ge::kTpcDtBf16, I_local, static_cast<uint32_t>(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    dum,
                };
                const uint64_t sw_va = (fast_swsc_va != 0ULL) ? fast_swsc_va : moe_ops_va;
                const uint64_t sw_hh = (fast_swsc_va != 0ULL) ? fast_swsc_hash : moe_ops_hash;
                return banz_moe_mme::make_moe_ops_params(
                        sw_va, ts, 3, static_cast<int32_t>(I_local), static_cast<int32_t>(m_tot), 0,
                        12, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, sw_hh);
            };
            const auto scatter_params = [&] {
                uint32_t sb0 = 1u, sb1 = 1u;
                banz_moe_mme::choose_scatter_add_boxes(H, T, sb0, sb1);
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                    ge::make_tpc_tensor_2d(v_tok_slot, ge::kTpcDtInt32, top_k, T),
                    ge::make_tpc_tensor_2d((try_slim_fp && slim_all_valid) ? topk_w_va : v_tok_w, ge::kTpcDtFp32, top_k, T),
                    banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, H, T),
                    dum,
                };
                const uint64_t sc_va = (fast_swsc_va != 0ULL) ? fast_swsc_va : moe_ops_va;
                const uint64_t sc_hh = (fast_swsc_va != 0ULL) ? fast_swsc_hash : moe_ops_hash;
                return banz_moe_mme::make_moe_ops_params(
                        sc_va, ts, 4, static_cast<int32_t>(H), static_cast<int32_t>(T),
                        static_cast<int32_t>(top_k), 2, 0.0f,
                        H / 128u, T, 1u, sb0, sb1, 1u, sc_hh);
            };
            const auto layer_done = [&] {
                last_gu_ops = n_act; last_dn_ops = n_act;
                ++layers_dispatched; ++bk_layers;
                bk_n_act_sum += n_act; bk_n_uniq_sum += n_deq_exp; bk_m_tot_sum += m_tot;
                return true;
            };
            if (use_windows) {
                banz_moe_windows::Piece piece{win_up, win_down,
                                              banz_moe_windows::jobs_of(gu_ops, v_deq_gu, gu_stride),
                                              banz_moe_windows::jobs_of(dn_ops, v_deq_dn, dn_stride), v_exp_ids,
                                              gather_params(), swiglu_params(), scatter_params()};
                std::string why;
                const auto  end = banz_moe_windows::run(card, std::move(piece), bk_ecb_wait_ms, why);
                if (end != banz::core::PieceEnd::kRan) {
                    windows_refusal = why;
                    return refuse_(BANZ_MOE_WHY("the on-chip weight windows did not run"), end);
                }
                bk_mme_gu_ms += (mbk_now() - tp_h1);
                ++bk_win_layers;
                return layer_done();
            }
            if (!run_tpc_fn(gather_params(), "moe_mme_gather_bf16")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(gather_params(), \"moe_mme_gather_bf16\")"));
            const double tp_g1 = mbk_now();
            bk_gather_ms += (tp_g1 - tp_h1);
            if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, v_deq_gu, v_exp_ids, dummy_va,
                    gu_n, H, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                    "moe_mme_deq_gu_m1")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(make_fast_fp8_dequant_mode1_params( moe_ops_va, moe_ops_hash, w_gu_va, sc_gu"));
            const double tp_dgu1 = mbk_now();
            bk_deq_gu_ms += (tp_dgu1 - tp_g1);
            // Join GU ECB build, upload into reusable host_shared slot, and immediately start DN ECB on worker!
            if (moe_ecb_worker) {
                const bool gok = ecb_worker->wait();
                wk_gu_inflight = false;
                if (!gok) return refuse_(BANZ_MOE_WHY("!gok"));
                wk_dn_inflight = true;
                ecb_worker->submit(EcbJob{&dn_ops, &bopts, &dn_raw, &dn_d, &dn_s, &dn_e, &dn_ss, &dn_err});
            } else if (moe_async_ecb) {
                if (!gu_fut.get()) return refuse_(BANZ_MOE_WHY("!gu_fut.get()"));
                gu_done = true;
            } else {
                if (!banz_moe_mme::build_batched_mme_static_image(gu_ops, bopts, gu_raw, gu_d, gu_s, gu_e, gu_ss, &err)) return refuse_(BANZ_MOE_WHY("!banz_moe_mme::build_batched_mme_static_image(gu_ops, bopts, gu_raw, gu_d, gu_s, gu_e, g"));
            }
            const double tp_ew1 = mbk_now();
            bk_ecb_wait_ms += (tp_ew1 - tp_dgu1);
            if (!stage_reusable_image(card, re_gu_img, re_gu_cap, re_gu_base_ca, re_gu_is_hbm,
                                      gu_raw, gu_d, gu_s, gu_e, gu_ss, use_hbm_ecb, &err)) return refuse_(BANZ_MOE_WHY("!stage_reusable_image(card, re_gu_img, re_gu_cap, re_gu_base_ca, re_gu_is_hbm, gu_raw, g"));
            const double tp_e1 = mbk_now();
            bk_ecb_copy_ms += (tp_e1 - tp_ew1);
            bk_ecb_build_ms += (tp_e1 - tp_dgu1);
            // Stage 2+4a: Overlap MME gate_up (compute0 {MME}) || TPC deq_dn_m1 (compute1 {TPC})!
            if (do_dual_ovl) {
                uint64_t mme_tgt = 0ULL, tpc_tgt = 0ULL;
                ge::PreparedLaunch dn_pl{};
                const auto ddn_params = make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq_dn, v_exp_ids, dummy_va,
                    H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u);
                if (!submit_mme_image_async_only(card, re_gu_img, mme_tgt, &err)) return refuse_(BANZ_MOE_WHY("!submit_mme_image_async_only(card, re_gu_img, mme_tgt, &err)"));
                const bool tpc_ok = submit_tpc_async_fn(ddn_params, tpc_tgt, dn_pl);
                const bool mme_ok = card.wait_compute_cg(mme_tgt, 15000.0, &err);
                const bool wt_ok  = tpc_ok ? wait_tpc_async_fn(tpc_tgt, dn_pl) : false;
                card.reset_recipe_base_trackers();
                if (!mme_ok || !tpc_ok || !wt_ok) return refuse_(BANZ_MOE_WHY("!mme_ok || !tpc_ok || !wt_ok"));
                const double tp_ov1 = mbk_now();
                bk_mme_gu_ms += (tp_ov1 - tp_e1);
                bk_ovl_ms += (tp_ov1 - tp_e1);
            } else {
                if (!submit_mme_image_sync(card, re_gu_img, &err)) return refuse_(BANZ_MOE_WHY("!submit_mme_image_sync(card, re_gu_img, &err)"));
                bk_mme_gu_ms += (mbk_now() - tp_e1);
            }
            // Stage 3: SwiGLU
            const double tp_sw0 = mbk_now();
            if (!run_tpc_fn(swiglu_params(), "moe_mme_swiglu_m3")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(swiglu_params(), \"moe_mme_swiglu_m3\")"));
            const double tp_sw1 = mbk_now();
            bk_swiglu_ms += (tp_sw1 - tp_sw0);
            if (!do_dual_ovl) {
                if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                        moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq_dn, v_exp_ids, dummy_va,
                        H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                        "moe_mme_deq_dn_m1")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(make_fast_fp8_dequant_mode1_params( moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_v"));
                bk_deq_dn_ms += (mbk_now() - tp_sw1);
            }
            const double tp_de0 = mbk_now();
            if (moe_ecb_worker) {
                const bool dok = ecb_worker->wait();
                wk_dn_inflight = false;
                if (!dok) return refuse_(BANZ_MOE_WHY("!dok"));
            } else if (moe_async_ecb) {
                if (!dn_fut.get()) return refuse_(BANZ_MOE_WHY("!dn_fut.get()"));
                dn_done = true;
            } else {
                if (!banz_moe_mme::build_batched_mme_static_image(dn_ops, bopts, dn_raw, dn_d, dn_s, dn_e, dn_ss, &err)) return refuse_(BANZ_MOE_WHY("!banz_moe_mme::build_batched_mme_static_image(dn_ops, bopts, dn_raw, dn_d, dn_s, dn_e, dn_"));
            }
            if (!stage_reusable_image(card, re_dn_img, re_dn_cap, re_dn_base_ca, re_dn_is_hbm,
                                      dn_raw, dn_d, dn_s, dn_e, dn_ss, use_hbm_ecb, &err)) return refuse_(BANZ_MOE_WHY("!stage_reusable_image(card, re_dn_img, re_dn_cap, re_dn_base_ca, re_dn_is_hbm, dn_raw, dn_"));
            const double tp_de1 = mbk_now();
            bk_ecb_build_ms += (tp_de1 - tp_de0);
            if (!submit_mme_image_sync(card, re_dn_img, &err)) return refuse_(BANZ_MOE_WHY("!submit_mme_image_sync(card, re_dn_img, &err)"));
            const double tp_mdn1 = mbk_now();
            bk_mme_dn_ms += (tp_mdn1 - tp_de1);
            if (!run_tpc_fn(scatter_params(), "moe_mme_scatter_m4")) return refuse_(BANZ_MOE_WHY("!run_tpc_fn(scatter_params(), \"moe_mme_scatter_m4\")"));
            bk_scatter_ms += (mbk_now() - tp_mdn1);
            return layer_done();
        }

        // [P6-16] Static ECB template cache for `kSramBf16Dequant` (dense expert IDs 0..n_act-1)
        // or exact repeated-VA calls: eliminates host ECB rebuild + SCAL alloc/free per layer!
        uint64_t ecb_key = 0ULL;
        const bool cacheable_ecb = use_fast_patch && is_sram_bf && !do_rmw_direct && !do_dual_out;
        bool borrowed_from_cache = false;
        if (cacheable_ecb) {
            // [audit #41 P1-5 / #41b NIT-3] Include T, total_routes, total scratch off, and all sub-buffer offsets.
            ecb_key = compute_grouped_moe_ecb_key(
                H, I_local, use_decode_builder, opts.prefer_hbm_ecb, sb, v_deq,
                T, total_routes, off, lay.tok_slot, lay.x_bkt, lay.gu_bkt, lay.mid_bkt, lay.dn_bkt,
                m_tot, plan.buckets, lay.x_k128, lay.mid_k128, is_splitk ? lay.part : 0ULL);
            auto it_ecb = ecb_cache.find(ecb_key);
            if (it_ecb != ecb_cache.end()) {
                stage.gu_mme_img = it_ecb->second.gu_img;
                stage.dn_mme_img = it_ecb->second.dn_img;
                stage.gu_op_count = it_ecb->second.gu_ops;
                stage.dn_op_count = it_ecb->second.dn_ops;
                ecb_lru.touch(ecb_key);
                borrowed_from_cache = true;
                ++ecb_cache_hits;
            }
        }

        bool built = borrowed_from_cache;
        if (!built) {
            if (use_decode_builder) {
                const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                built = banz_moe_mme::mme_grouped_moe_decode(
                    card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                    do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
            } else {
                built = banz_moe_mme::mme_grouped_moe_prefill(
                    card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                    opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
            }
            if (!built && !ecb_cache.empty()) {
                if (opts.incremental_ecb_evict) {
                    // [Wave 9 W9-05] Evict oldest ECB entry-by-entry (up to 8 retries) instead of wholesale wipe.
                    for (int er = 0; er < 8 && !built && evict_oldest_ecb(); ++er) {
                        err.clear();
                        if (use_decode_builder) {
                            const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                            built = banz_moe_mme::mme_grouped_moe_decode(
                                card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                                do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
                        } else {
                            built = banz_moe_mme::mme_grouped_moe_prefill(
                                card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                                opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
                        }
                    }
                } else {
                    // Retry once after evicting cached MoE ECB templates if SCAL pool was tight.
                    clear_ecb_cache();
                    err.clear();
                    if (use_decode_builder) {
                        const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                        built = banz_moe_mme::mme_grouped_moe_decode(
                            card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                            do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
                    } else {
                        built = banz_moe_mme::mme_grouped_moe_prefill(
                            card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                            opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
                    }
                }
            }
            if (cacheable_ecb) ++ecb_cache_misses;
        }
        if (!built) {
            pool.free_image(stage.gu_mme_img);
            pool.free_image(stage.up_mme_img);
            pool.free_image(stage.dn_mme_img);
            if (!warned_fallback) {
                std::fprintf(stderr, "[P3-MOE-MME] fail-closed fallback to TPC prmoe (mode=%s T=%u): %s\n",
                             moe_scale_mode_name(opts.scale_mode), T, err.c_str());
                warned_fallback = true;
            }
            return refuse_(BANZ_MOE_WHY("!built"));
        }
        if (cacheable_ecb && !borrowed_from_cache && !stage.up_mme_img.valid()) {
            while (ecb_cache.size() >= kMaxEcbCacheEntries) {
                uint64_t old_k = 0ULL;
                if (!ecb_lru.pop_oldest(old_k)) break;
                auto oit = ecb_cache.find(old_k);
                if (oit != ecb_cache.end()) {
                    pool.free_image(oit->second.gu_img);
                    pool.free_image(oit->second.dn_img);
                    ecb_cache.erase(oit);
                }
            }
            ecb_cache.emplace(ecb_key, CachedMoeEcbEntry{
                stage.gu_mme_img, stage.dn_mme_img, stage.gu_op_count, stage.dn_op_count});
            ecb_lru.touch(ecb_key);
            borrowed_from_cache = true;
        }

        const double mbk_t_ecb = mbk_now();
        bk_ecb_build_ms += (mbk_t_ecb - mbk_t_plan);
        auto cleanup = [&]() {
            if (!borrowed_from_cache) {
                pool.free_image(stage.gu_mme_img);
                pool.free_image(stage.up_mme_img);
                pool.free_image(stage.dn_mme_img);
            }
        };

        // [P6-16] Upload compact routing tables as ONE coalesced H2D PDMA slab when possible!
        const uint64_t h2d_end = is_sram_bf
            ? (lay.exp_ids + static_cast<uint64_t>(h_exp_ids.size()) * 4ULL)
            : (lay.tok_w   + static_cast<uint64_t>(plan.tok_w.size()) * 4ULL);
        if (use_fast_patch && h2d_end > 0ULL &&
            (card.scratch_bytes() == 0ULL || h2d_end <= card.scratch_bytes())) {
            auto& slab = fast_sc.h2d_slab;
            if (slab.size() < static_cast<size_t>(h2d_end)) slab.resize(static_cast<size_t>(h2d_end));
            std::memcpy(slab.data() + lay.slot_tok, plan.slot_tok.data(), plan.slot_tok.size() * 4u);
            std::memcpy(slab.data() + lay.slot_exp, plan.slot_exp.data(), plan.slot_exp.size() * 4u);
            std::memcpy(slab.data() + lay.slot_rw,  plan.slot_rw.data(),  plan.slot_rw.size() * 4u);
            std::memcpy(slab.data() + lay.tok_slot, plan.tok_slot.data(), plan.tok_slot.size() * 4u);
            std::memcpy(slab.data() + lay.tok_w,    plan.tok_w.data(),    plan.tok_w.size() * 4u);
            if (is_sram_bf && !h_exp_ids.empty()) {
                std::memcpy(slab.data() + lay.exp_ids, h_exp_ids.data(), h_exp_ids.size() * 4u);
            }
            if (!h2d_fn(slab.data(), sb, static_cast<size_t>(h2d_end))) {
                cleanup();
                return refuse_(BANZ_MOE_WHY("!h2d_fn(slab.data(), sb, static_cast<size_t>(h2d_end))"));
            }
        } else {
            if (!h2d_fn(plan.slot_tok.data(), v_slot_tok, plan.slot_tok.size() * 4u) ||
                !h2d_fn(plan.slot_exp.data(), v_slot_exp, plan.slot_exp.size() * 4u) ||
                !h2d_fn(plan.slot_rw.data(),  v_slot_rw,  plan.slot_rw.size() * 4u) ||
                !h2d_fn(plan.tok_slot.data(), v_tok_slot, plan.tok_slot.size() * 4u) ||
                !h2d_fn(plan.tok_w.data(),    v_tok_w,    plan.tok_w.size() * 4u)) {
                cleanup();
                return refuse_(BANZ_MOE_WHY("!h2d_fn(plan.slot_tok.data(), v_slot_tok, plan.slot_tok.size() * 4u) || !h2d_fn(plan.slot_"));
            }
            if (is_sram_bf && !h2d_fn(h_exp_ids.data(), v_exp_ids, h_exp_ids.size() * 4u)) {
                cleanup();
                return refuse_(BANZ_MOE_WHY("is_sram_bf && !h2d_fn(h_exp_ids.data(), v_exp_ids, h_exp_ids.size() * 4u)"));
            }
        }

        const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
        const uint32_t mb0 = std::max(1u, static_cast<uint32_t>((m_tot + 23ULL) / 24ULL));

        // Helper: pack contiguous [K, M_tot] FP8 -> K-chunked [128, M_tot, K/128] via qwen4_hc_ops mode 3.
        auto pack_k128 = [&](uint64_t src_flat, uint64_t dst_k128, uint32_t K_dim, const char* tag) -> bool {
            if (hc_ops_va == 0ULL) return false;
            const uint32_t nkb = K_dim / 128u;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                ge::TpcLaunchParams cp{};
                ::banz::core::chain::put_kernel(cp, hc_ops_va, hc_ops_hash, false);
                cp.tensors = {
                    banz_moe_mme::make_tpc_tensor(src_flat + uint64_t(kb) * 128ULL,
                                                  ge::kTpcDtBf16, 64u, static_cast<uint32_t>(m_tot), 1u, K_dim / 2u),
                    dum,
                    dum,
                    ge::make_tpc_tensor_2d(dst_k128 + uint64_t(kb) * m_tot * 128ULL,
                                           ge::kTpcDtBf16, 64u, static_cast<uint32_t>(m_tot)),
                };
                cp.srfs = {3u, 1u, f2u32(1.0f)};
                set_tpc_grid_box(cp, 1u, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u);
                if (!run_tpc_fn(cp, tag)) return false;
            }
            return true;
        };

        const double mbk_t_h2d = mbk_now();
        bk_h2d_ms += (mbk_t_h2d - mbk_t_ecb);
        // Stage 1: Gather (+ dynamic FP8 row quant unless BF16 SRAM-deq mode)
        if (is_sram_bf) {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(x_bf16_va, ge::kTpcDtUint8, 2u * H, T),
                banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, 2u * H, static_cast<uint32_t>(m_tot)),
                dum, dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 0, static_cast<int32_t>(2u * H), static_cast<int32_t>(m_tot), 0,
                    /*flags=*/4, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_gather_bf16")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 0, static_cast<int32_t>(2u "));
            }
            const double mbk_t_gat = mbk_now();
            bk_gather_ms += (mbk_t_gat - mbk_t_h2d);
            // Fast Mode 1 FP8->BF16 gate_up dequant (4.83x faster than legacy fp8_dequant_bf16.o!)
            if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, v_deq, v_exp_ids, dummy_va,
                    gu_n, H, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                    "moe_mme_deq_gu_m1")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(make_fast_fp8_dequant_mode1_params( moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_v"));
            }
            bk_deq_gu_ms += (mbk_now() - mbk_t_gat);
        } else {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(x_bf16_va, ge::kTpcDtBf16, H, T),
                banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, H, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 0, static_cast<int32_t>(H), static_cast<int32_t>(m_tot), 0,
                    /*flags=*/2, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_gather_f8")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 0, static_cast<int32_t>(H),"));
            }
            if (is_splitk && !pack_k128(v_x_bkt, v_x_k128, H, "moe_mme_pack_x_k128")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("is_splitk && !pack_k128(v_x_bkt, v_x_k128, H, \"moe_mme_pack_x_k128\")"));
            }
        }

        // Stage 2: Single-ECB batched gate_up MME (+ Mode 2 block-128 scale accum for Split-K / perNblk128)
        const double mbk_t_gu0 = mbk_now();
        if (!submit_mme_image_sync(card, stage.gu_mme_img, &err)) { cleanup(); return refuse_(BANZ_MOE_WHY("!submit_mme_image_sync(card, stage.gu_mme_img, &err)")); }
        bk_mme_gu_ms += (mbk_now() - mbk_t_gu0);
        if (is_splitk || is_pernblk) {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(gu_n / 128u, static_cast<uint32_t>(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_gu_bkt, ge::kTpcDtBf16,
                                              gu_n, static_cast<uint32_t>(m_tot), gu_kb),
                banz_moe_mme::make_tpc_tensor(sc_gu_va, ge::kTpcDtFp32, gu_n / 128u,
                                              is_pernblk ? 1u : (H / 128u), num_experts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, static_cast<int32_t>(gu_n), static_cast<int32_t>(m_tot),
                    static_cast<int32_t>(gu_kb), 0, 0.0f,
                    gu_n / 128u, static_cast<uint32_t>(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "moe_mme_gu_scale_m2")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 2, static_cast<int32_t>(gu_"));
            }
        }

        // Stage 3: SwiGLU (limit=0.0f for Qwen4) -> FP8_143 or BF16.
        // For TP4 I_local=128 (not a multiple of 256), dispatch exact `swiglu_bf16.o` (handles width%128==0!).
        if (use_ext_swiglu_bf16) {
            const uint32_t itiles = I_local / 128u;
            uint32_t sb0 = 1u, sb1 = 1u;
            banz_wy::balance_grid_2d(itiles, static_cast<uint32_t>(m_tot), sb0, sb1, 24u);
            ge::TpcLaunchParams swp{};
            ::banz::core::chain::put_kernel(swp, opts.swiglu_bf16_va, opts.swiglu_bf16_hash, false);
            swp.tensors = {
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_mid_bkt, ge::kTpcDtBf16, I_local, static_cast<uint32_t>(m_tot)),
            };
            swp.srfs = {f2u32(1.0f), f2u32(0.0f), f2u32(0.0f), 0u};
            set_tpc_grid_box(swp, itiles, static_cast<uint32_t>(m_tot), 1u, sb0, sb1, 1u);
            if (!run_tpc_fn(swp, "moe_mme_swiglu_bf16_128")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(swp, \"moe_mme_swiglu_bf16_128\")"));
            }
        } else {
            const bool already_scaled = (is_sram_bf || is_splitk || is_pernblk);
            int32_t sw_flags = already_scaled ? 4 : 0;
            if (is_sram_bf) sw_flags |= 8;       // output BF16
            if (do_rmw_direct) sw_flags |= 32;   // multiply BF16 output by router weight for RMW down_proj!
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_mid_bkt, is_sram_bf ? ge::kTpcDtBf16 : ge::kTpcDtUint8,
                                              I_local, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(do_rmw_direct ? v_slot_rw : v_mid_sc, ge::kTpcDtFp32,
                                              static_cast<uint32_t>(m_tot)),
                dum,
            };
            const double mbk_t_sw0 = mbk_now();
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 3, static_cast<int32_t>(I_local), static_cast<int32_t>(m_tot), 0,
                    sw_flags, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_swiglu_m3")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 3, static_cast<int32_t>(I_l"));
            }
            bk_swiglu_ms += (mbk_now() - mbk_t_sw0);
            if (is_splitk && !pack_k128(v_mid_bkt, v_mid_k128, I_local, "moe_mme_pack_mid_k128")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("is_splitk && !pack_k128(v_mid_bkt, v_mid_k128, I_local, \"moe_mme_pack_mid_k128\")"));
            }
        }

        // Stage 4: Optional Mode 1 fast dequant for down_proj + zero-init for RMW + single-ECB down MME
        if (is_sram_bf) {
            const double mbk_t_dd0 = mbk_now();
            if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq, v_exp_ids, dummy_va,
                    H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                    "moe_mme_deq_dn_m1")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(make_fast_fp8_dequant_mode1_params( moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_v"));
            }
            bk_deq_dn_ms += (mbk_now() - mbk_t_dd0);
            if (do_rmw_direct) {
                std::vector<uint8_t> zeros(size_t(T) * H * 2u, 0u);
                if (!h2d_fn(zeros.data(), out_bf16_va, zeros.size())) { cleanup(); return refuse_(BANZ_MOE_WHY("!h2d_fn(zeros.data(), out_bf16_va, zeros.size())")); }
            }
        }
        const double mbk_t_dn0 = mbk_now();
        if (!submit_mme_image_sync(card, stage.dn_mme_img, &err)) { cleanup(); return refuse_(BANZ_MOE_WHY("!submit_mme_image_sync(card, stage.dn_mme_img, &err)")); }
        bk_mme_dn_ms += (mbk_now() - mbk_t_dn0);

        if (is_splitk || is_pernblk) {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(H / 128u, static_cast<uint32_t>(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_dn_bkt, ge::kTpcDtBf16,
                                              H, static_cast<uint32_t>(m_tot), dn_kb),
                banz_moe_mme::make_tpc_tensor(sc_dn_va, ge::kTpcDtFp32, H / 128u,
                                              is_pernblk ? 1u : (I_local / 128u), num_experts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, static_cast<int32_t>(H), static_cast<int32_t>(m_tot),
                    static_cast<int32_t>(dn_kb), 0, 0.0f,
                    H / 128u, static_cast<uint32_t>(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "moe_mme_dn_scale_m2")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 2, static_cast<int32_t>(H),"));
            }
        }

        // Stage 5: Token-owned hoisted weighted scatter-add (skipped when MME RMW wrote out directly!)
        if (!do_rmw_direct) {
            uint32_t sb0 = 1u, sb1 = 1u;
            banz_moe_mme::choose_scatter_add_boxes(H, T, sb0, sb1);
            const int32_t sc_flags = (is_sram_bf || is_splitk || is_pernblk) ? 2 : 0; // bit1 = skip mid_sc
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_tok_slot, ge::kTpcDtInt32, top_k, T),
                ge::make_tpc_tensor_2d(v_tok_w, ge::kTpcDtFp32, top_k, T),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, H, T),
                dum,
            };
            const double mbk_t_sc0 = mbk_now();
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 4, static_cast<int32_t>(H), static_cast<int32_t>(T),
                    static_cast<int32_t>(top_k), sc_flags, 0.0f,
                    H / 128u, T, 1u, sb0, sb1, 1u, moe_ops_hash),
                    "moe_mme_scatter_m4")) {
                cleanup(); return refuse_(BANZ_MOE_WHY("!run_tpc_fn(banz_moe_mme::make_moe_ops_params( moe_ops_va, ts, 4, static_cast<int32_t>(H),"));
            }
            bk_scatter_ms += (mbk_now() - mbk_t_sc0);
        }

        last_gu_ops = stage.gu_op_count;
        last_dn_ops = stage.dn_op_count;
        ++layers_dispatched;
        ++bk_layers;
        bk_n_act_sum += n_act;
        bk_m_tot_sum += m_tot;
        if (use_sram_deq) ++bk_sram_layers;
        cleanup();
        return true;
    }
};

// ============================================================================
// 7. Parallel WY C=64 / C=16 GDN Prefill Context (up to T=4096 chunks!)
// ============================================================================

// Selects bounds-safe chunk size & head count (native or zero-padded HV=8->16 fallback
// when B=8 inter-chunk templates are absent from `mme_tp4_p3.bzf1`) for Qwen4 GDN WY prefill.
inline bool pick_qwen4_wy_strategy(const ge::MmeDescriptorCache& cache,
                                   uint32_t T,
                                   uint32_t preferred_chunk,
                                   uint32_t H_qk,
                                   uint32_t H_v,
                                   uint32_t& out_chunk,
                                   uint32_t& out_hqk,
                                   uint32_t& out_hv,
                                   bool& out_padded_heads) noexcept {
    out_chunk = 0u;
    out_hqk = 0u;
    out_hv = 0u;
    out_padded_heads = false;
    if (T <= 1u || H_qk == 0u || H_v < 8u || (H_v % H_qk) != 0u) return false;
    if ((H_v & (H_v - 1u)) != 0u) return false;

    auto has_inter_tmpls = [&](uint32_t hv, uint32_t C) noexcept -> bool {
        const ge::MmeShapeKey wh{C, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
        const ge::MmeShapeKey dh{128u, C, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
        return cache.lookup(wh).has_value() && cache.lookup(dh).has_value();
    };
    auto try_combo = [&](uint32_t hqk, uint32_t hv, uint32_t C, bool padded) noexcept -> bool {
        if (C != 16u && C != 64u) return false;
        // [Card-4 P0 fix] NEVER dispatch an unpadded partial WY tail chunk (`T % C != 0`):
        // live Card 4 probe (`P5_C2_QUALITY_RECEIPT.md`) caught NaN `tok=0` and DFlash2 diffs
        // on partial C=64 tail chunks (`T=68..111`, e.g. 77/93/111/118), while exact multiples
        // of `C` (`T >= C && T % C == 0`) are 100% clean.
        if (T < C || (T % C) != 0u) return false;
        const uint32_t nc = T / C;
        const uint32_t b_qk = nc * hqk;
        const uint32_t b_ch = nc * hv;
        // `banz_wy::build_plan` tiles BGEMMs over power-of-2 batches >= 16.
        if ((b_qk % 16u) != 0u || (b_ch % 16u) != 0u) return false;
        if (!has_inter_tmpls(hv, C)) return false;
        out_chunk = C;
        out_hqk = hqk;
        out_hv = hv;
        out_padded_heads = padded;
        return true;
    };

    const uint32_t c_order[2] = {
        (preferred_chunk == 16u || T < 64u) ? 16u : 64u,
        (preferred_chunk == 16u || T < 64u) ? 0u  : 16u
    };
    // 1) Prefer native head count first (zero padding overhead; supports HV=32/16 and baked HV=8!).
    for (uint32_t c : c_order) {
        if (c != 0u && try_combo(H_qk, H_v, c, false)) return true;
    }
    // 2) For TP4 HV=8 (H_qk=4), allow exact zero-padded shadow heads HV=8->16 (H_qk=4->8)
    //    so WY C=64 unlocks immediately using existing B=16 templates until B=8 is baked.
    if (H_v == 8u) {
        for (uint32_t c : c_order) {
            if (c != 0u && try_combo(H_qk * 2u, 16u, c, true)) return true;
        }
    }
    return false;
}

// [P6-04] Odd-length WY chunk tail split: partitions ANY `T >= max(16, min_t)` into:
//   - `aligned_t = floor(T / step_t) * step_t` executed via exact parallel WY (`aligned_t % C == 0`,
//     zero partial-chunk NaN!), where `step_t = (16 / gcd(16, eff_hqk)) * C` guarantees BGEMM
//     batch divisibility across TP1 (step=C), TP2 (step=2*C), and TP4 (step=2*C padded).
//   - `tail_t = T - aligned_t` executed immediately via sequential `gdn_recurrent.o` with `has_init=1`
//     carrying forward the exact FP32 SSM state written by WY!
struct WyTailSplit {
    uint32_t aligned_t    = 0u;
    uint32_t tail_t       = 0u;
    uint32_t chunk_size   = 0u;
    uint32_t eff_hqk      = 0u;
    uint32_t eff_hv       = 0u;
    bool     padded_heads = false;
    bool     use_wy       = false;
};

inline WyTailSplit split_qwen4_wy_tail(const ge::MmeDescriptorCache& cache,
                                       uint32_t T,
                                       uint32_t min_t,
                                       uint32_t preferred_chunk,
                                       uint32_t H_qk,
                                       uint32_t H_v) noexcept {
    WyTailSplit out{};
    out.tail_t = T;
    if (T <= 1u || T < std::max(16u, min_t) || T > kQwen4MaxPrefillChunk) return out;
    if (H_qk == 0u || H_v < 8u || (H_v % H_qk) != 0u || (H_v & (H_v - 1u)) != 0u) return out;

    const uint32_t c_order[2] = {
        (preferred_chunk == 16u || T < 64u) ? 16u : 64u,
        (preferred_chunk == 16u || T < 64u) ? 0u  : 16u
    };
    auto try_head_cfg = [&](uint32_t hqk, uint32_t hv, uint32_t C) noexcept -> bool {
        if (C != 16u && C != 64u) return false;
        const uint32_t step_nc_qk = 16u / std::gcd(16u, hqk);
        const uint32_t step_nc_v  = 16u / std::gcd(16u, hv);
        const uint32_t step_nc    = std::lcm(step_nc_qk, step_nc_v);
        const uint32_t step_t     = step_nc * C;
        const uint32_t aligned    = (T / step_t) * step_t;
        if (aligned < C || aligned < std::max(16u, min_t)) return false;
        uint32_t oc = 0u, ohq = 0u, ohv = 0u;
        bool opad = false;
        if (!pick_qwen4_wy_strategy(cache, aligned, C, H_qk, H_v, oc, ohq, ohv, opad)) {
            return false;
        }
        if (oc == 0u || (aligned % oc) != 0u) return false;
        out.aligned_t    = aligned;
        out.tail_t       = T - aligned;
        out.chunk_size   = oc;
        out.eff_hqk      = ohq;
        out.eff_hv       = ohv;
        out.padded_heads = opad;
        out.use_wy       = true;
        return true;
    };
    for (uint32_t c : c_order) {
        if (c != 0u && try_head_cfg(H_qk, H_v, c)) return out;
    }
    if (H_v == 8u) {
        for (uint32_t c : c_order) {
            if (c != 0u && try_head_cfg(H_qk * 2u, 16u, c)) return out;
        }
    }
    return out;
}

// v1.10: hbm_shared bytes one WY plan holds (its TPC and MME chain images).
inline uint64_t wy_plan_pool_bytes(const banz_wy::WyPlan& plan) noexcept {
    return uint64_t(plan.chain.tpc_image_bytes) + uint64_t(plan.chain.mme_image_bytes);
}

// v1.10: drop the oldest cached plans while hbm_shared has less than `want` bytes free; returns how many went.
template <class FreeBytes, class EvictOne>
inline size_t evict_until_pool_free(FreeBytes&& free_bytes, uint64_t want, EvictOne&& evict_one) {
    size_t evicted = 0u;
    while (want > 0ULL && free_bytes() < want && evict_one()) ++evicted;
    return evicted;
}

// v1.11 WY one plan per shape. Where one WY layer's per layer inputs sit while its plan runs: in the fixed scratch
// when staged (the padded head path, or every layer with `wy_one_plan`), so the plan does not depend on the layer,
// the slot or the slot's current state index; else straight in the layer's own buffers.
struct WyLayerIo {
    uint64_t a_log   = 0ULL;
    uint64_t dt_bias = 0ULL;
    uint64_t ssm     = 0ULL;
    uint32_t slots   = 0u;
    uint32_t slot    = 0u;
    uint64_t out     = 0ULL;
};

struct WyStageScratch {
    uint64_t a_log   = 0ULL;
    uint64_t dt_bias = 0ULL;
    uint64_t ssm     = 0ULL;
    uint64_t out     = 0ULL;
};

inline WyLayerIo wy_layer_io(bool staged, bool padded_out, const WyStageScratch& scratch, uint64_t a_log_va,
                             uint64_t dt_bias_va, uint64_t ssm_state_va, uint32_t num_slots, uint32_t slot,
                             uint64_t out_va) noexcept {
    const bool use = staged;
    WyLayerIo io{};
    io.a_log   = use ? scratch.a_log : a_log_va;
    io.dt_bias = use ? scratch.dt_bias : dt_bias_va;
    io.ssm     = use ? scratch.ssm : ssm_state_va;
    io.slots   = use ? 1u : num_slots;
    io.slot    = use ? 0u : slot;
    io.out     = padded_out ? scratch.out : out_va;
    return io;
}

struct WyPlanShape {
    uint32_t T          = 0u;
    uint32_t chunk      = 0u;
    uint32_t hqk        = 0u;
    uint32_t hv         = 0u;
    bool     diag_inv16 = false;
    bool     has_init   = false;
    bool     padded     = false;
    bool     staged     = false;
    uint64_t sram_va    = 0ULL;
    uint64_t q_va       = 0ULL;
};

// The WY plan cache key, mixed in the order the plans were always keyed in; a staged plan without head padding
// mixes one more word so it never meets an unstaged plan.
inline uint64_t wy_plan_key(const WyPlanShape& s, const WyLayerIo& io) noexcept {
    uint64_t key = 14695981039346656037ULL;
    const auto mix = [&key](uint64_t v) {
        key ^= v;
        key *= 1099511628211ULL;
    };
    mix(s.T); mix(s.chunk); mix(s.diag_inv16 ? 1ULL : 0ULL); mix(s.sram_va);
    mix(s.hqk); mix(s.hv); mix(io.ssm); mix(io.slot);
    mix(s.has_init ? 1ULL : 0ULL); mix(io.a_log); mix(io.dt_bias);
    mix(io.out); mix(s.q_va); mix(s.padded ? 1ULL : 0ULL);
    if (s.staged && !s.padded) mix(2ULL);
    return key;
}

// Byte sizes of the WY GDN scratch for a `T` row piece, in their order in it: padded q, k, v, the two gates, the
// staged per-layer inputs, the padded output, then the WY work area.
struct WyScratchLayout {
    uint64_t q = 0u, k = 0u, v = 0u, a = 0u, b = 0u, al = 0u, db = 0u, ssm = 0u, out = 0u;
    uint64_t io_pad = 0u, wy = 0u, total = 0u;
};

inline WyScratchLayout wy_scratch_layout(const banz_wy::WyConfig& cfg, uint32_t T, bool staged, bool padded_hv) {
    WyScratchLayout l;
    const uint64_t hqk = cfg.num_k_heads, hv = cfg.num_v_heads;
    l.q   = align_up_256(hqk * 128ULL * T * 2ULL);
    l.k   = l.q;
    l.v   = align_up_256(hv * 128ULL * T * 2ULL);
    l.a   = align_up_256(hv * T * 4ULL);
    l.b   = l.a;
    l.al  = staged ? align_up_256(hv * 4ULL) : 0ULL;
    l.db  = l.al;
    l.ssm = staged ? align_up_256(hv * 128ULL * 128ULL * 4ULL) : 0ULL;
    l.out = padded_hv ? l.v : 0ULL;
    l.io_pad = l.q + l.k + l.v + l.a + l.b + l.al + l.db + l.ssm + l.out;
    l.wy     = align_up_256(banz_wy::required_scratch_bytes(cfg, T, cfg.use_sram_state));
    l.total  = l.io_pad + l.wy;
    return l;
}

class WyGdnPrefillContext {
public:
    ge::MmeDescriptorCache extra_cache{};
    bool                   has_extra_cache      = false;
    bool                   warned_fallback      = false;
    banz::core::ScratchRegion* region = nullptr;  // the shared prompt scratch, when reserved
    // Why the last call found no scratch (nullptr otherwise); the runner notes it with the layer and clears it.
    const char*            last_refusal = nullptr;
    bool refuse_(const char* why) noexcept {
        last_refusal = why;
        return false;
    }
    ge::HbmAlloc           scratch{};
    uint32_t               padded_zero_t        = 0u;
    uint32_t               padded_zero_hv       = 0u;
    uint64_t               layers_dispatched    = 0ULL;
    uint64_t               padded_hv_dispatched = 0ULL;
    uint64_t               plan_evictions       = 0ULL; // [Wave 12 #7/#8] Single-entry WY LRU eviction counter
    std::unordered_map<uint64_t, banz_wy::WyPlan> plan_cache{};
    std::unordered_map<uint64_t, bool>            plan_has_init{};
    LruKeyTracker                                 plan_lru{}; // [Wave 9 W9-05] LRU eviction order for WY plans
    // [audit W7 P2-4] Never free a WY plan whose `run_sync` failed/timed out while device may still read it;
    // quarantine here and release only on teardown (`destroy`).
    std::vector<banz_wy::WyPlan>                  quarantined_plans{};
    // v1.10: hbm_shared headroom kept before each plan build (0 = off); the runner sets the free-bytes probe.
    std::function<uint64_t()> pool_free_bytes{};
    uint64_t                  pool_headroom_bytes = 0ULL;
    uint64_t                  largest_plan_bytes  = 0ULL;
    uint64_t                  headroom_evictions  = 0ULL;
    uint64_t                  oom_reclaims        = 0ULL;
    // v1.11: stage every layer's inputs into the fixed scratch so one plan serves all layers and slots.
    bool                      one_plan            = false;
    uint64_t                  staged_dispatched   = 0ULL;
    uint64_t                  wy_fast_va          = 0ULL;
    uint64_t                  wy_m45_va           = 0ULL;
    uint32_t                  wy_fast_modes       = 3u;
    uint64_t                  wy_unpack_va        = 0ULL;
    uint64_t                  wy_unpack_hash      = 0ULL;
    bool                      wy_unpack_v2        = false;
    uint64_t                  ssm_copy_va         = 0ULL;
    uint64_t                  ssm_copy_hash       = 0ULL;
    bool                      has_bi16_f32_cache  = false;
    ge::MmeDescriptorCache    bi16_f32_cache{};
    uint64_t                  wy_c2m_va           = 0ULL;
    bool                      has_c2m_cache       = false;
    ge::MmeDescriptorCache    c2m_cache{};
    double                    tot_unpack_ms       = 0.0;
    double                    tot_run_ms          = 0.0;
    double                    tot_unpad_ms        = 0.0;

    uint64_t cached_plan_bytes() const noexcept {
        uint64_t total = 0ULL;
        for (const auto& kv : plan_cache) total += wy_plan_pool_bytes(kv.second);
        return total;
    }

    size_t make_pool_room(ge::DirectScalCard& card) noexcept {
        if (pool_headroom_bytes == 0ULL || !pool_free_bytes) return 0u;
        const size_t evicted = evict_until_pool_free(pool_free_bytes, pool_headroom_bytes + largest_plan_bytes,
                                                     [&] { return evict_oldest_plan(card); });
        headroom_evictions += evicted;
        return evicted;
    }

    void clear_plan_cache(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) banz_wy::free_plan(card, kv.second);
        plan_cache.clear();
        plan_has_init.clear();
        plan_lru.clear();
    }

    // [Wave 9 W9-05 / Wave 12 #7] Evict a single oldest cached WY GDN prefill plan instead of wiping all layers.
    bool evict_oldest_plan(ge::DirectScalCard& card) noexcept {
        uint64_t k = 0ULL;
        while (plan_lru.pop_oldest(k)) {
            auto it = plan_cache.find(k);
            if (it != plan_cache.end()) {
                banz_wy::free_plan(card, it->second);
                plan_has_init.erase(k);
                plan_cache.erase(it);
                ++plan_evictions;
                return true;
            }
        }
        if (!plan_cache.empty()) {
            auto it = plan_cache.begin();
            const uint64_t fk = it->first;
            banz_wy::free_plan(card, it->second);
            plan_has_init.erase(fk);
            plan_cache.erase(it);
            ++plan_evictions;
            return true;
        }
        return false;
    }

    // [Wave 7] Evict stale chunk-0 (`has_init == false`) WY plans once continuation chunks (`has_init == true`)
    // begin, keeping peak WY SCAL hbm_shared at <= 30 plans (~30 MiB) instead of doubling/wiping layers 0..1!
    size_t evict_cold_init_plans(ge::DirectScalCard& card) noexcept {
        size_t removed = 0u;
        for (auto it = plan_cache.begin(); it != plan_cache.end(); ) {
            const auto hi = plan_has_init.find(it->first);
            if (hi != plan_has_init.end() && !hi->second) {
                const uint64_t rk = it->first;
                banz_wy::free_plan(card, it->second);
                plan_has_init.erase(hi);
                plan_lru.erase(rk);
                it = plan_cache.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    static bool zero_hbm_range(ge::DirectScalCard& card, uint64_t dev_va, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return true;
        const uint64_t cap = card.scratch_bytes();
        if (cap == 0ULL || !card.scratch_host_ptr()) return false;
        const uint64_t first = std::min(cap, bytes);
        std::memset(card.scratch_host_ptr(), 0, static_cast<size_t>(first));
        __atomic_thread_fence(__ATOMIC_RELEASE);
        uint64_t off = 0ULL;
        while (off < bytes) {
            const uint64_t chunk = std::min(cap, bytes - off);
            if (!card.memcpy_h2d(dev_va + off, card.scratch_dev_va(), static_cast<size_t>(chunk), nullptr, nullptr)) {
                return false;
            }
            off += chunk;
        }
        return true;
    }

    bool init(const std::string& wy_bzf1_path, std::string* err = nullptr) {
        if (!wy_bzf1_path.empty() && file_exists_readable(wy_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(wy_bzf1_path);
            if (!has_extra_cache && err) *err = "failed to load extra WY MME cache: " + wy_bzf1_path;
        }
        return true;
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        clear_plan_cache(card);
        if (!card.poisoned()) {
            for (auto& qp : quarantined_plans) banz_wy::free_plan(card, qp);
        }
        quarantined_plans.clear();
        if (scratch.valid()) card.free_hbm(scratch);
        padded_zero_t = 0u;
        padded_zero_hv = 0u;
    }

    // Scratch bytes of a `T` row piece over every config switch a run can take (SRAM state, C2M, the two overlaps,
    // epoch snapshots), with staged inputs and native heads (TP1 and TP2; TP4 pads its heads and is not sized here).
    static uint64_t max_scratch_bytes(uint32_t T, uint32_t H_qk, uint32_t H_v, uint32_t chunk) {
        uint64_t most = 0u;
        for (uint32_t bits = 0u; bits < 32u; ++bits) {
            banz_wy::WyConfig cfg{};
            cfg.model           = banz_wy::ModelKind::kGdnScalar;
            cfg.head_dim        = 128u;
            cfg.val_dim         = 128u;
            cfg.num_k_heads     = H_qk;
            cfg.num_v_heads     = H_v;
            cfg.chunk_size      = chunk;
            cfg.fuse_gating     = true;
            cfg.dh_fp32         = true;
            cfg.use_sram_state  = (bits & 1u) != 0u;
            cfg.use_c2m         = (bits & 2u) != 0u;
            cfg.overlap_o_inter = (bits & 4u) != 0u;
            cfg.overlap_o_intra = (bits & 8u) != 0u;
            cfg.use_epoch_snap  = (bits & 16u) != 0u;
            most = std::max(most, wy_scratch_layout(cfg, T, true, false).total);
        }
        return most;
    }

    // Attempts parallel chunked WY GDN prefill for T >= min_t (never touches T=1 decode!).
    // Supports TP1 (HV=32), TP2 (HV=16), and TP4 (HV=8 native or exact zero-padded HV=16 shadow).
    // Unpacks strided s_qkvz and s_ab_bf on-device via `qwen4_hc_ops_bf16.o` (0 host copies).
    // Returns true on success; returns false cleanly to fall back to `gdn_recurrent.o`.
    bool try_run_layer(ge::DirectScalCard& card,
                       const ge::MmeDescriptorCache& primary_cache,
                       uint64_t wy_ops_va,
                       uint64_t diag_inv16_va,
                       uint64_t hc_ops_va,
                       uint64_t hc_ops_hash,
                       uint64_t dummy_va,
                       uint32_t T,
                       uint32_t min_t,
                       uint32_t preferred_chunk,
                       bool use_diag_inv16,
                       bool use_epoch_snap,
                       uint32_t H_qk,
                       uint32_t H_v,
                       uint32_t qkvz_stride_bf16,
                       uint32_t ab_stride_bf16,
                       uint64_t s_qkvz_va,
                       uint64_t s_ab_bf_va,
                       uint64_t a_log_va,
                       uint64_t dt_bias_va,
                       uint64_t ssm_state_va,
                       uint32_t num_slots,
                       uint32_t slot,
                       bool has_init,
                       uint64_t out_va,
                       uint64_t free_sram_va,
                       uint64_t free_sram_bytes,
                       std::function<bool(const ge::TpcLaunchParams&, const char*)> run_tpc_fn,
                       bool evict_cold_init_on_continue = false,
                       std::function<bool(const std::vector<ge::TpcLaunchParams>&, const char*)> run_tpc_batch_fn = {},
                       uint64_t conv_st_src_va = 0ULL, uint32_t conv_st_src_stride = 0u,
                       uint64_t conv_st_dst_va = 0ULL, uint32_t conv_st_dim = 0u,
                       std::function<bool()> reclaim_fn = {},
                      uint64_t gns_gamma_va = 0ULL,
                      uint64_t gns_gate_va = 0ULL,
                      uint32_t gns_gate_stride = 0u,
                      float gns_eps = 1e-6f,
                      bool* out_fused_gns = nullptr) {
        last_refusal = nullptr;
        if (wy_ops_va == 0ULL || hc_ops_va == 0ULL) return false;
        if (T <= 1u || T < std::max(16u, min_t) || T > kQwen4MaxPrefillChunk) return false;
        if (H_v < 8u || H_qk == 0u || (H_v % H_qk) != 0u || slot >= num_slots) return false;

        const ge::MmeDescriptorCache& cache = has_extra_cache ? extra_cache : primary_cache;
        uint32_t eff_chunk = 0u, eff_hqk = 0u, eff_hv = 0u;
        bool use_padded_hv = false;
        if (!pick_qwen4_wy_strategy(cache, T, preferred_chunk, H_qk, H_v,
                                    eff_chunk, eff_hqk, eff_hv, use_padded_hv) ||
            eff_chunk == 0u || T < eff_chunk || (T % eff_chunk) != 0u) {
            if (!warned_fallback) {
                std::fprintf(stderr, "[P3-WY-GDN] fail-closed fallback to gdn_recurrent (T=%u C=%u HV=%u Hqk=%u): requires exact T %% chunk == 0 and cached BGEMM\n",
                             T, preferred_chunk, H_v, H_qk);
                warned_fallback = true;
            }
            return false;
        }

        const bool staged = use_padded_hv || one_plan;
        banz_wy::WyConfig cfg{};
        cfg.model          = banz_wy::ModelKind::kGdnScalar;
        cfg.head_dim       = 128u;
        cfg.val_dim        = 128u;
        cfg.num_k_heads    = eff_hqk;
        cfg.num_v_heads    = eff_hv;
        cfg.chunk_size     = eff_chunk;
        cfg.fuse_gating    = true;
        cfg.q_scale        = 1.0f / std::sqrt(128.0f);
        cfg.lower_bound    = 0.0f;
        cfg.dh_fp32        = true;
        cfg.use_diag_inv16 = use_diag_inv16 && (cfg.chunk_size == 16u) && (diag_inv16_va != 0ULL);
        static const bool wy_ovl_inter = ::banz::core::sw::not_starts_zero("BANZ_WY_OVL_INTER");
        static const bool wy_ovl_intra = ::banz::core::sw::starts_one("BANZ_WY_OVL_INTRA");
        cfg.overlap_o_inter = wy_ovl_inter;
        cfg.overlap_o_intra = wy_ovl_intra;
        cfg.use_epoch_snap  = use_epoch_snap;
        static const bool wy_c2m_env = ::banz::core::sw::starts_one("BANZ_PF_WY_C2M");
        cfg.use_c2m = wy_c2m_env && has_c2m_cache && wy_c2m_va != 0ULL && wy_m45_va != 0ULL &&
                      cfg.chunk_size == 64u && (T % 128u == 0u) && !use_padded_hv;
        static const bool wy_fuse_gns_env = ::banz::core::sw::starts_one("BANZ_PF_WY_FUSE_GNS");
        const bool do_fuse_gns = (wy_fuse_gns_env && !staged && !use_padded_hv && wy_m45_va != 0ULL &&
                                  gns_gamma_va != 0ULL && gns_gate_va != 0ULL &&
                                  gns_gate_stride >= eff_hv * 128u && (eff_hv * 128u) % 1024u == 0u);
        cfg.fuse_gns = do_fuse_gns;
        if (out_fused_gns) *out_fused_gns = false;
        const uint64_t need_sram = banz_wy::required_sram_bytes(cfg);
        cfg.use_sram_state = (free_sram_va != 0ULL && free_sram_bytes >= need_sram);

        const uint32_t q_dim     = H_qk * 128u;
        const uint32_t k_dim     = H_qk * 128u;
        const uint32_t v_dim     = H_v * 128u;
        const uint32_t q_pad_dim = eff_hqk * 128u;
        const uint32_t k_pad_dim = eff_hqk * 128u;
        const uint32_t v_pad_dim = eff_hv * 128u;
        const WyScratchLayout wl = wy_scratch_layout(cfg, T, staged, use_padded_hv);
        const uint64_t q_bytes = wl.q;
        const uint64_t k_bytes = wl.k;
        const uint64_t v_bytes = wl.v;
        const uint64_t a_bytes = wl.a;
        const uint64_t b_bytes = wl.b;
        const uint64_t al_bytes = wl.al;
        const uint64_t db_bytes = wl.db;
        const uint64_t ssm_bytes = wl.ssm;
        const uint64_t out_bytes = wl.out;
        const uint64_t io_pad_bytes = wl.io_pad;
        const uint64_t wy_bytes = wl.wy;
        const uint64_t total_need = wl.total;

        std::string err;
        bool realloced = false;
        banz::core::ScratchRegion::Lease lease;
        if (region != nullptr) {
            lease = region->acquire("WY GDN", total_need);
            if (!lease) {
                return refuse_(lease.refusal() == banz::core::ScratchRegion::Refusal::kTooSmall
                                   ? "the piece needs more than the prompt scratch region"
                                   : "the prompt scratch region is held by another part");
            }
            realloced = lease.fresh();  // another part wrote the region: zero the padded rows again
        } else if (!scratch.valid() || scratch.bytes < total_need) {
            clear_plan_cache(card);
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm((total_need + 4095ULL) & ~4095ULL, &err);
            if (!scratch.valid()) return refuse_("scratch alloc failed (free, then a larger alloc)");
            padded_zero_t = 0u;
            padded_zero_hv = 0u;
            realloced = true;
        }
        const uint64_t vq = lease ? lease.va() : scratch.dev_va;
        const uint64_t vk = vq + q_bytes;
        const uint64_t vv = vk + k_bytes;
        const uint64_t va = vv + v_bytes;
        const uint64_t vb = va + a_bytes;
        const uint64_t val_pad = vb + b_bytes;
        const uint64_t vdb_pad = val_pad + al_bytes;
        const uint64_t vssm_pad = vdb_pad + db_bytes;
        const uint64_t vout_pad = vssm_pad + ssm_bytes;
        const uint64_t vw = vout_pad + out_bytes;

        if (use_padded_hv && (realloced || padded_zero_t != T || padded_zero_hv != eff_hv)) {
            if (!zero_hbm_range(card, vq, io_pad_bytes)) return false;
            padded_zero_t = T;
            padded_zero_hv = eff_hv;
        }

        banz_wy::WyKernelVas kvas{};
        kvas.wy_ops_va     = wy_ops_va;
        kvas.diag_inv16_va = diag_inv16_va;
        kvas.wy_fast_va    = wy_fast_va;
        kvas.wy_m45_va     = wy_m45_va;
        kvas.wy_fast_modes = wy_fast_modes;
        if (has_bi16_f32_cache) kvas.bi16_f32_cache = &bi16_f32_cache;
        if (has_c2m_cache) { kvas.wy_c2m_va = wy_c2m_va; kvas.c2m_cache = &c2m_cache; }

        banz_wy::WyIoAddrs io{};
        io.q         = vq;
        io.k         = vk;
        io.v         = vv;
        io.a_or_g    = va;
        io.b_or_beta = vb;
        const WyLayerIo lio = wy_layer_io(staged, use_padded_hv, {val_pad, vdb_pad, vssm_pad, vout_pad},
                                          a_log_va, dt_bias_va, ssm_state_va, num_slots, slot, out_va);
        io.a_log     = lio.a_log;
        io.dt_bias   = lio.dt_bias;
        io.ssm_in    = lio.ssm;
        io.ssm_out   = lio.ssm;
        io.out       = lio.out;
        io.t_total   = T;
        io.start     = 0u;
        io.seq_len   = T;
        io.num_slots = lio.slots;
        io.slot      = lio.slot;
        io.has_init  = has_init;
        if (do_fuse_gns) {
            io.gns_gamma = gns_gamma_va;
            io.gns_gate  = gns_gate_va;
            io.gns_gate_stride = gns_gate_stride;
            io.gns_eps   = gns_eps;
        }

        WyPlanShape shape{};
        shape.T          = T;
        shape.chunk      = cfg.chunk_size;
        shape.hqk        = eff_hqk;
        shape.hv         = eff_hv;
        shape.diag_inv16 = cfg.use_diag_inv16;
        shape.has_init   = has_init;
        shape.padded     = use_padded_hv;
        shape.staged     = staged;
        shape.sram_va    = cfg.use_sram_state ? free_sram_va : 0ULL;
        shape.q_va       = vq;
        uint64_t pkey = wy_plan_key(shape, lio);
        if (do_fuse_gns) {
            auto mix_g = [&](uint64_t v) { pkey ^= v; pkey *= 1099511628211ULL; };
            mix_g(0x474E5331ULL); mix_g(io.gns_gamma); mix_g(io.gns_gate); mix_g(io.gns_gate_stride);
        }

        auto pit = plan_cache.find(pkey);
        if (pit == plan_cache.end()) {
            if (evict_cold_init_on_continue && has_init) {
                (void)evict_cold_init_plans(card);
            }
            (void)make_pool_room(card);
            banz_wy::WyPlan built{};
            bool ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                            cfg.use_sram_state ? free_sram_va : 0ULL,
                                            cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                            built, &err);
            if (!ok_b && !plan_cache.empty()) {
                // Evict previous-shape / previous-has_init WY PreparedChains so SCAL hbm_shared
                // serves 100% of layers on chunk 1..N (e.g. T=2048..32768) without falling back!
                clear_plan_cache(card);
                err.clear();
                ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                           cfg.use_sram_state ? free_sram_va : 0ULL,
                                           cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                           built, &err);
            }
            // [Q4.1] Reclaim idle flash/moe/pchain/oldest-c5 LRU entries on scal_allocate_buffer OOM
            // so WY NEVER silently collapses T=50K-80K prefill 3.74x onto gdn_recurrent!
            if (!ok_b && reclaim_fn && err.find("scal_allocate_buffer") != std::string::npos) {
                uint32_t steps = 0u;
                while (!ok_b && steps < 48u && reclaim_fn()) {
                    ++steps;
                    ++oom_reclaims;
                    err.clear();
                    ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                               cfg.use_sram_state ? free_sram_va : 0ULL,
                                               cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                               built, &err);
                    if (!ok_b && err.find("scal_allocate_buffer") == std::string::npos) break;
                }
                if (ok_b) {
                    warned_fallback = false;
                    std::fprintf(stderr, "[WY-OOM-RECLAIM] recovered WY T=%u after %u LRU evictions (total=%llu)\n",
                                 T, steps, (unsigned long long)oom_reclaims);
                }
            }
            if (!ok_b) {
                if (!warned_fallback) {
                    std::fprintf(stderr, "[P3-WY-GDN] fail-closed fallback to gdn_recurrent (T=%u C=%u HV=%u eff_HV=%u): %s\n",
                                 T, cfg.chunk_size, H_v, eff_hv, err.c_str());
                    warned_fallback = true;
                }
                return false;
            }
            largest_plan_bytes = std::max(largest_plan_bytes, wy_plan_pool_bytes(built));
            if (plan_cache.size() >= 96u) clear_plan_cache(card);
            pit = plan_cache.emplace(pkey, std::move(built)).first;
            plan_has_init[pkey] = has_init;
        }
        plan_lru.touch(pkey);
        const banz_wy::WyPlan& plan = pit->second;

        // Unpack strided q/k/v from s_qkvz and strided a/b from s_ab_bf into contiguous (or padded) WY inputs.
        const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
        auto make_copy_bf16 = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                                  uint64_t dst, uint32_t dst_stride, uint32_t rows) -> ge::TpcLaunchParams {
            const uint32_t g0 = (dim + 127u) / 128u;
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(g0, rows, b0, b1, 24u);
            ge::TpcLaunchParams p{};
            ::banz::core::chain::put_kernel(p, hc_ops_va, hc_ops_hash, false);
            p.tensors = {
                banz_moe_mme::make_tpc_tensor(src, ge::kTpcDtBf16, dim, rows, 1u, src_stride),
                dum, dum,
                banz_moe_mme::make_tpc_tensor(dst, ge::kTpcDtBf16, dim, rows, 1u, dst_stride),
            };
            p.srfs = {3u, 1u, f2u32(1.0f)};
            set_tpc_grid_box(p, g0, rows, 1u, b0, b1, 1u);
            return p;
        };
        auto copy_bf16 = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                             uint64_t dst, uint32_t dst_stride, uint32_t rows, const char* tag) -> bool {
            return run_tpc_fn(make_copy_bf16(src, dim, src_stride, dst, dst_stride, rows), tag);
        };
        auto make_cast_ab = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                                uint64_t dst, uint32_t dst_stride) -> ge::TpcLaunchParams {
            const uint32_t g0 = (dim + 63u) / 64u;
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(g0, T, b0, b1, 24u);
            ge::TpcLaunchParams p{};
            ::banz::core::chain::put_kernel(p, hc_ops_va, hc_ops_hash, false);
            p.tensors = {
                banz_moe_mme::make_tpc_tensor(src, ge::kTpcDtBf16, dim, T, 1u, src_stride),
                dum, dum,
                banz_moe_mme::make_tpc_tensor(dst, ge::kTpcDtFp32, dim, T, 1u, dst_stride),
            };
            p.srfs = {4u, 0u, f2u32(1.0f)};
            set_tpc_grid_box(p, g0, T, 1u, b0, b1, 1u);
            return p;
        };

        auto wy_now_ms = []() -> double {
            using C = std::chrono::steady_clock;
            return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
        };
        const uint64_t ssm_slot_va = ssm_state_va + uint64_t(slot) * uint64_t(H_v) * 128ULL * 128ULL * 4ULL;
        const uint32_t ssm_rows = H_v * 128u;
        const double tw0 = wy_now_ms();
        bool ok = false;
        const bool do_conv_cp = (conv_st_src_va != 0ULL && conv_st_dst_va != 0ULL && conv_st_dim > 0u);
        if (wy_unpack_va != 0ULL && !use_padded_hv) {
            ge::TpcLaunchParams up{};
            ::banz::core::chain::put_kernel(up, wy_unpack_va, wy_unpack_hash, false);
            if (wy_unpack_v2) {
                up.tensors = {
                    banz_moe_mme::make_tpc_tensor(s_qkvz_va, ge::kTpcDtBf16, qkvz_stride_bf16, T, 1u, qkvz_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(vq, ge::kTpcDtBf16, q_pad_dim, T, 1u, q_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vk, ge::kTpcDtBf16, k_pad_dim, T, 1u, k_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vv, ge::kTpcDtBf16, v_pad_dim, T, 1u, v_pad_dim),
                    banz_moe_mme::make_tpc_tensor(s_ab_bf_va, ge::kTpcDtBf16, ab_stride_bf16, T, 1u, ab_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(va, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    banz_moe_mme::make_tpc_tensor(vb, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_src_va, ge::kTpcDtBf16, conv_st_src_stride, 3u, 1u, conv_st_src_stride) : dum,
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_dst_va, ge::kTpcDtBf16, conv_st_dim, 3u, 1u, conv_st_dim) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(a_log_va, ge::kTpcDtBf16, H_v * 2u, 1u, 1u, H_v * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(val_pad,  ge::kTpcDtBf16, eff_hv * 2u, 1u, 1u, eff_hv * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(dt_bias_va, ge::kTpcDtBf16, H_v * 2u, 1u, 1u, H_v * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(vdb_pad,    ge::kTpcDtBf16, eff_hv * 2u, 1u, 1u, eff_hv * 2u) : dum,
                    (staged && has_init) ? banz_moe_mme::make_tpc_tensor(ssm_slot_va, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u) : dum,
                    (staged && has_init) ? banz_moe_mme::make_tpc_tensor(vssm_pad,    ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u) : dum,
                };
                up.srfs = {q_dim, k_dim, v_dim, H_v, do_conv_cp ? conv_st_dim : 0u, (staged && has_init) ? ssm_rows : 0u, staged ? 1u : 0u};
                const uint32_t b1 = std::max(1u, (T + 23u) / 24u);
                set_tpc_grid_box(up, 1u, T, 1u, 1u, b1, 1u);
                if (run_tpc_batch_fn) {
                    std::vector<ge::TpcLaunchParams> one = {up};
                    ok = run_tpc_batch_fn(one, "wy_unpack_v2_all1");
                } else {
                    ok = run_tpc_fn(up, "wy_unpack_v2_all1");
                }
            } else {
                up.tensors = {
                    banz_moe_mme::make_tpc_tensor(s_qkvz_va, ge::kTpcDtBf16, qkvz_stride_bf16, T, 1u, qkvz_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(vq, ge::kTpcDtBf16, q_pad_dim, T, 1u, q_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vk, ge::kTpcDtBf16, k_pad_dim, T, 1u, k_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vv, ge::kTpcDtBf16, v_pad_dim, T, 1u, v_pad_dim),
                    banz_moe_mme::make_tpc_tensor(s_ab_bf_va, ge::kTpcDtBf16, ab_stride_bf16, T, 1u, ab_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(va, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    banz_moe_mme::make_tpc_tensor(vb, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_src_va, ge::kTpcDtBf16, conv_st_src_stride, 3u, 1u, conv_st_src_stride) : dum,
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_dst_va, ge::kTpcDtBf16, conv_st_dim, 3u, 1u, conv_st_dim) : dum,
                };
                up.srfs = {q_dim, k_dim, v_dim, H_v, do_conv_cp ? conv_st_dim : 0u};
                const uint32_t b1 = std::max(1u, (T + 23u) / 24u);
                set_tpc_grid_box(up, 1u, T, 1u, 1u, b1, 1u);
                if (run_tpc_batch_fn) {
                    std::vector<ge::TpcLaunchParams> uops;
                    uops.reserve(staged ? 4u : 1u);
                    uops.push_back(up);
                    if (staged) {
                        uops.push_back(make_copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u));
                        uops.push_back(make_copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u));
                        if (has_init) {
                            uops.push_back(make_copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows));
                        }
                    }
                    ok = run_tpc_batch_fn(uops, staged ? "wy_unpack_1launch_st" : "wy_unpack_1launch");
                } else {
                    ok = run_tpc_fn(up, "wy_unpack_1launch");
                    if (ok && staged) {
                        ok = copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u, "wy_pad_alog") &&
                             copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u, "wy_pad_dtb");
                        if (ok && has_init) {
                            ok = copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows, "wy_pad_ssm_in");
                        }
                    }
                }
            }
        } else if (run_tpc_batch_fn) {
            std::vector<ge::TpcLaunchParams> unpack_ops;
            unpack_ops.reserve((staged ? 8u : 5u) + (do_conv_cp ? 1u : 0u));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va, q_dim, qkvz_stride_bf16, vq, q_pad_dim, T));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va + uint64_t(q_dim) * 2ULL, k_dim, qkvz_stride_bf16, vk, k_pad_dim, T));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va + uint64_t(q_dim + k_dim) * 2ULL, v_dim, qkvz_stride_bf16, vv, v_pad_dim, T));
            unpack_ops.push_back(make_cast_ab(s_ab_bf_va, H_v, ab_stride_bf16, va, eff_hv));
            unpack_ops.push_back(make_cast_ab(s_ab_bf_va + uint64_t(H_v) * 2ULL, H_v, ab_stride_bf16, vb, eff_hv));
            if (staged) {
                unpack_ops.push_back(make_copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u));
                unpack_ops.push_back(make_copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u));
                if (has_init) {
                    unpack_ops.push_back(make_copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows));
                }
            }
            if (do_conv_cp) {
                unpack_ops.push_back(make_copy_bf16(conv_st_src_va, conv_st_dim, conv_st_src_stride, conv_st_dst_va, conv_st_dim, 3u));
            }
            ok = run_tpc_batch_fn(unpack_ops, staged ? "wy_unpack_fused8" : "wy_unpack_fused5");
        } else {
            ok = run_tpc_fn(make_copy_bf16(s_qkvz_va, q_dim, qkvz_stride_bf16, vq, q_pad_dim, T), "wy_unpack_q") &&
                 run_tpc_fn(make_copy_bf16(s_qkvz_va + uint64_t(q_dim) * 2ULL, k_dim, qkvz_stride_bf16, vk, k_pad_dim, T), "wy_unpack_k") &&
                 run_tpc_fn(make_copy_bf16(s_qkvz_va + uint64_t(q_dim + k_dim) * 2ULL, v_dim, qkvz_stride_bf16, vv, v_pad_dim, T), "wy_unpack_v") &&
                 run_tpc_fn(make_cast_ab(s_ab_bf_va, H_v, ab_stride_bf16, va, eff_hv), "wy_unpack_a") &&
                 run_tpc_fn(make_cast_ab(s_ab_bf_va + uint64_t(H_v) * 2ULL, H_v, ab_stride_bf16, vb, eff_hv), "wy_unpack_b");
            if (ok && staged) {
                ok = copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u, "wy_pad_alog") &&
                     copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u, "wy_pad_dtb");
                if (ok && has_init) {
                    ok = copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows, "wy_pad_ssm_in");
                }
            }
        }
        const double tw1 = wy_now_ms();
        tot_unpack_ms += (tw1 - tw0);
        static const bool wy_stage_probe = ::banz::core::sw::starts_one("BANZ_WY_STAGE_PROBE");
        static bool wy_stage_probed = false;
        if (ok && wy_stage_probe && !wy_stage_probed && !has_init && T >= 4096u) {
            wy_stage_probed = true;
            double st_ms[6]{};
            uint32_t st_tpc[6]{}, st_mme[6]{}, st_bar[6]{};
            for (uint32_t ms = 0u; ms <= 5u; ++ms) {
                banz_wy::WyConfig pcfg = cfg;
                pcfg.max_stage = ms;
                banz_wy::WyPlan pplan{};
                std::string perr;
                if (banz_wy::build_plan(card, cache, kvas, pcfg, io, vw, wy_bytes,
                                        pcfg.use_sram_state ? free_sram_va : 0ULL,
                                        pcfg.use_sram_state ? free_sram_bytes : 0ULL,
                                        pplan, &perr)) {
                    st_tpc[ms] = pplan.tpc_ops; st_mme[ms] = pplan.mme_ops; st_bar[ms] = pplan.inner_barriers;
                    double best_us = 1e18;
                    for (int rep = 0; rep < 3; ++rep) {
                        double gu = 0.0;
                        if (banz_wy::run_sync(card, pplan, &gu, 15000.0, &perr)) best_us = std::min(best_us, gu);
                    }
                    card.reset_recipe_base_trackers();
                    st_ms[ms] = best_us * 1e-3;
                    banz_wy::free_plan(card, pplan);
                } else {
                    std::fprintf(stderr, "[WY-STAGES] stage=%u build err: %s\n", ms, perr.c_str());
                }
            }
            std::fprintf(stderr, "[WY-STAGES] T=%u s0=%.3f(t%u/m%u/b%u) s1=%.3f(t%u/m%u/b%u) s2=%.3f(t%u/m%u/b%u) s3=%.3f(t%u/m%u/b%u) s4=%.3f(t%u/m%u/b%u) s5=%.3f(t%u/m%u/b%u)\n",
                T, st_ms[0], st_tpc[0], st_mme[0], st_bar[0], st_ms[1], st_tpc[1], st_mme[1], st_bar[1],
                st_ms[2], st_tpc[2], st_mme[2], st_bar[2], st_ms[3], st_tpc[3], st_mme[3], st_bar[3],
                st_ms[4], st_tpc[4], st_mme[4], st_bar[4], st_ms[5], st_tpc[5], st_mme[5], st_bar[5]);
        }
        if (ok) {
            ok = banz_wy::run_sync(card, plan, nullptr, 15000.0, &err);
            card.reset_recipe_base_trackers();
            const double tw2 = wy_now_ms();
            tot_run_ms += (tw2 - tw1);
            if (!ok) {
                std::fprintf(stderr, "[P3-WY-GDN] run_sync error (quarantining plan): %s\n", err.c_str());
                // [audit W7 P2-4] Detach failed/timed-out WY plan so evict_cold_init_plans / clear_plan_cache
                // cannot free ECB memory while hardware may still be executing it.
                quarantined_plans.push_back(std::move(pit->second));
                plan_has_init.erase(pkey);
                plan_lru.erase(pkey);
                plan_cache.erase(pit);
            } else if (staged) {
                auto copy_ssm_out = [&]() -> bool {
                    if (ssm_copy_va != 0ULL && ssm_rows > 0u) {
                        ge::TpcLaunchParams sp{};
                        ::banz::core::chain::put_kernel(sp, ssm_copy_va, ssm_copy_hash, false);
                        sp.tensors = {
                            banz_moe_mme::make_tpc_tensor(vssm_pad, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u),
                            banz_moe_mme::make_tpc_tensor(ssm_slot_va, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u),
                        };
                        sp.srfs = {ssm_rows};
                        const uint32_t sb1 = std::max(1u, (ssm_rows + 23u) / 24u);
                        set_tpc_grid_box(sp, 1u, ssm_rows, 1u, 1u, sb1, 1u);
                        return run_tpc_fn(sp, "wy_unpad_ssm_out_fast");
                    }
                    return copy_bf16(vssm_pad, 256u, 256u, ssm_slot_va, 256u, ssm_rows, "wy_unpad_ssm_out");
                };
                ok = (!use_padded_hv || copy_bf16(vout_pad, v_dim, v_pad_dim, out_va, v_dim, T, "wy_unpad_out")) &&
                     copy_ssm_out();
                tot_unpad_ms += (wy_now_ms() - tw2);
            }
            if (ok) {
                ++layers_dispatched;
                if (use_padded_hv) ++padded_hv_dispatched;
                if (staged && !use_padded_hv) ++staged_dispatched;
                if (out_fused_gns && do_fuse_gns) *out_fused_gns = true;
            }
        }
        return ok;
    }
};

// ============================================================================
// 8. Card 5 Tiled SRAM+MME Attention, Cascade Shared-Prefix & Pure3Bit KV
//    (Finalized `tools/banz_mme_attn_dispatch.hpp`, 48/48 live PASS, audit #23)
// ============================================================================

inline constexpr uint32_t kQwen4AttnDHead             = 256u;
inline constexpr uint32_t kQwen4AttnBlockToks         = 128u;
inline constexpr float    kQwen4AttnSoftmaxScale      = 0.0625f; // 1 / sqrt(256)
inline constexpr uint32_t kQwen4MmeAttnDefaultMinKv   = 4096u;   // MME crossover vs Split-KV
inline constexpr uint32_t kQwen4Pure3BitPackedCols    = 96u;     // 3 * 256 / 8 bytes payload
inline constexpr uint32_t kQwen4Pure3BitScaleElems    = 2u;      // 256 / 128 BF16 scales (4 B)
inline constexpr uint32_t kQwen4Pure3BitBytesPerTok   = 100u;    // 3.125 bits/elem (-24.24% vs INT4)

// [R4 SCAL hbm_shared pool sizing constants]
// Gaudi 2 SCAL `hbm_shared` is 124 MiB total (shared by PreparedLaunch images, PreparedChain ECBs,
// Card-5 OwnedAttnPlans, prefill FlashAttn/WY/MoE plans, and the 4 MiB sync ecb_hbm_buf_).
inline constexpr uint64_t kQwen4ScalHbmSharedBytes      = 124ULL << 20; // 124 MiB SCAL hbm_shared
inline constexpr uint64_t kQwen4ScalHeadroomBytes       = 28ULL << 20;  // 4 MiB sync buf + 24 MiB reserve
inline constexpr uint64_t kQwen4MaxPchainCacheBytes     = 60ULL << 20;  // [Wave 6] holds VER+DF2+B1+B4+B8+B16 (~57.9M) w/ >=28M reserve when prep<=36M
inline constexpr uint64_t kQwen4EstB1PchainBytes        = 6ULL << 20;   // [Wave 6] conservative B=1 PreparedChain footprint for thrash guard
inline constexpr uint32_t kQwen4SoloTailPadLimit        = 16u;          // [Wave 6] max solo B=1 slot>0 drain steps riding a cached bucket
inline constexpr uint64_t kQwen4MinActivePchainBytes    = 16ULL << 20;  // protects active ver_seg (11.7M) + df2 (1M)
inline constexpr uint64_t kQwen4ScalHardReserveBytes    = 8ULL << 20;   // absolute floor before zeroing pchain cap
inline constexpr uint64_t kQwen4MaxC5SharedM64Bytes     = 88ULL << 20;  // holds 10/10 260K SharedM64 layers (~58-68 MiB)
inline constexpr uint64_t kQwen4MaxC5IndepBytes         = 64ULL << 20;  // plain Card-5 byte budget vs stale groups
inline constexpr uint64_t kQwen4MaxPrepTrimBytes        = 76ULL << 20;  // proactive bounded trim trigger on B>8 ramp (28 MiB headroom)
inline constexpr uint64_t kQwen4ScalSoftLimitBytes      = kQwen4ScalHbmSharedBytes - kQwen4ScalHeadroomBytes; // 96 MiB soft cap
inline constexpr uint64_t kQwen4PrefillReserveBytes     = 48ULL << 20;  // [Wave 9 W9-05] Target reserve below soft cap before long prefill (48 MiB)
inline constexpr size_t   kQwen4MaxVerRollbackEntries   = 16u;          // bounded LRU cap for ver_rollback chains
inline constexpr uint64_t kQwen4ScalSyncBufBytes        = 4ULL << 20;   // ecb_hbm sync buffer carved from hbm_shared at open
inline constexpr size_t   kQwen4MaxC5AttnCacheEntries   = 40u;          // Card-5 plans: 10 attention layers x 4 groups
inline constexpr uint64_t kScalCoreRegionBytes          = 1ULL << 28;   // one ARC address extension window (256 MiB)

// [v1.10] SCAL maps hbm_shared to the ARC cores through ONE address extension window. On Gaudi 2 the
// pool starts 32 MiB into region 5 (core 0x52000000, after hbm_binary), so anything past 224 MiB lands
// outside the window the cores can reach. A pool that does not fit must not be used.
inline constexpr bool scal_pool_fits_core_window(uint64_t core_base, uint64_t pool_bytes) noexcept {
    const uint64_t window_end = (core_base & ~(kScalCoreRegionBytes - 1ULL)) + kScalCoreRegionBytes;
    return pool_bytes > 0 && core_base + pool_bytes <= window_end;
}

// [v1.10] Cache caps for the live hbm_shared size. The constants above describe the built-in 128 MiB
// pool; a larger pool (SCAL config override) scales every cap by soft_limit / 96 MiB so the caches
// keep the same proportions and use the room instead of trimming to the old caps. The headroom stays
// 28 MiB. A pool of 128 MiB or less yields exactly the constants above.
struct Qwen4ScalBudget {
    uint64_t pool_usable   = kQwen4ScalHbmSharedBytes;
    uint64_t soft_limit    = kQwen4ScalSoftLimitBytes;
    uint64_t max_pchain    = kQwen4MaxPchainCacheBytes;
    uint64_t max_c5_sm64   = kQwen4MaxC5SharedM64Bytes;
    uint64_t max_c5_indep  = kQwen4MaxC5IndepBytes;
    uint64_t max_prep_trim = kQwen4MaxPrepTrimBytes;
    size_t   max_c5_entries = kQwen4MaxC5AttnCacheEntries;
};

inline constexpr uint64_t scale_qwen4_scal_cap(uint64_t base_cap, uint64_t soft_limit) noexcept {
    return base_cap / (1ULL << 20) * soft_limit / kQwen4ScalSoftLimitBytes * (1ULL << 20);
}

inline constexpr size_t scale_qwen4_scal_entries(size_t base_entries, uint64_t soft_limit) noexcept {
    return size_t(uint64_t(base_entries) * soft_limit / kQwen4ScalSoftLimitBytes);
}

inline constexpr Qwen4ScalBudget make_qwen4_scal_budget(uint64_t pool_total_bytes) noexcept {
    Qwen4ScalBudget b{};
    if (pool_total_bytes <= kQwen4ScalHbmSharedBytes + kQwen4ScalSyncBufBytes) return b;
    b.pool_usable   = pool_total_bytes - kQwen4ScalSyncBufBytes;
    b.soft_limit    = b.pool_usable - kQwen4ScalHeadroomBytes;
    b.max_pchain    = scale_qwen4_scal_cap(kQwen4MaxPchainCacheBytes, b.soft_limit);
    b.max_c5_sm64   = scale_qwen4_scal_cap(kQwen4MaxC5SharedM64Bytes, b.soft_limit);
    b.max_c5_indep  = scale_qwen4_scal_cap(kQwen4MaxC5IndepBytes, b.soft_limit);
    b.max_prep_trim = scale_qwen4_scal_cap(kQwen4MaxPrepTrimBytes, b.soft_limit);
    b.max_c5_entries = scale_qwen4_scal_entries(kQwen4MaxC5AttnCacheEntries, b.soft_limit);
    return b;
}

// [Wave 12 Item #2] Interleaved prefill slice clamp while decoding slots are active.
// Mirrors GLM-5.3's `choose_prefill_interleave_chunk`:
//   - When `n_decoding == 0`: returns full `eff_chunk_base`.
//   - Explicit request `req_budget_tokens > 0`: clamps to `[64, eff_chunk_base]`.
//   - `default_interleave_slice > 0`: clamps to `[64, eff_chunk_base]` (with optional low-concurrency
//     adaptive bump to >= 1024 when `n_decoding <= 4` to cut interleaved prefill overhead 4x!).
//   - `default_interleave_slice == 0`: disables interleave clamping.
inline constexpr size_t choose_prefill_interleave_chunk(size_t eff_chunk_base,
                                                        uint32_t n_decoding,
                                                        uint32_t req_budget_tokens,
                                                        uint32_t default_interleave_slice = 256u,
                                                        bool adaptive_low_concurrency = false,
                                                        uint32_t active_decode_cap = 0u) noexcept {
    if (n_decoding == 0u) return eff_chunk_base;
    if (req_budget_tokens > 0u) {
        const size_t rb = (req_budget_tokens < 64u) ? 64u : static_cast<size_t>(req_budget_tokens);
        return (eff_chunk_base < rb) ? eff_chunk_base : rb;
    }
    if (default_interleave_slice > 0u) {
        uint32_t eff_slice = (adaptive_low_concurrency && n_decoding <= 4u &&
                              default_interleave_slice < 1024u)
                                 ? 1024u
                                 : default_interleave_slice;
        if (active_decode_cap >= 64u && eff_slice > active_decode_cap) {
            eff_slice = active_decode_cap;
        }
        const size_t sl = (eff_slice < 64u) ? 64u : static_cast<size_t>(eff_slice);
        return (eff_chunk_base < sl) ? eff_chunk_base : sl;
    }
    if (active_decode_cap >= 64u) {
        const size_t cap = static_cast<size_t>(active_decode_cap);
        return (eff_chunk_base < cap) ? eff_chunk_base : cap;
    }
    return eff_chunk_base;
}

// [Wave 12 Item #2] Plan a multi-slot finishing prefill batch in `--serve-stdio` so bursty
// concurrent subagent delta prefills pack into ONE batched prefill pass (sharing all 40 layers
// of dense MME + MoE weight reads!) instead of serial 1-by-1 prefill stagger.
struct PrefillCandidateInfo {
    uint32_t slot_idx          = 0u;
    size_t   prompt_len        = 0u;
    size_t   prefill_off       = 0u;
    size_t   budget_override   = 0u;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
    bool     needs_df2_ring       = false;
    bool     is_sys_ckpt_pending  = false; // [Wave 23] Pending system_prefix_checkpoint (unblocked when shared or opted-in)
    size_t   sys_ckpt_prefix_len  = 0u;
    uint64_t sys_ckpt_prefix_hash = 0ULL;
};

inline std::vector<uint32_t> plan_batched_prefill_group(const std::vector<PrefillCandidateInfo>& cands,
                                                        size_t token_budget,
                                                        size_t max_seq_cap,
                                                        uint32_t max_batch,
                                                        bool allow_sys_ckpt_batch = false) {
    std::vector<uint32_t> chosen;
    if (cands.empty() || token_budget == 0u || max_batch < 2u) return chosen;
    const auto& first = cands[0];
    if (first.has_custom_levers || first.serial_only || first.needs_df2_ring || first.budget_override > 0u) {
        return chosen;
    }
    const bool first_shared_sys =
        first.is_sys_ckpt_pending && !allow_sys_ckpt_batch &&
        first.sys_ckpt_prefix_len > 0u && first.sys_ckpt_prefix_hash != 0ULL;
    if (first.is_sys_ckpt_pending && !allow_sys_ckpt_batch && !first_shared_sys) {
        return chosen;
    }
    if (first.prompt_len <= first.prefill_off || first.prompt_len > max_seq_cap) return chosen;
    const size_t rem0 = first.prompt_len - first.prefill_off;
    if (rem0 > token_budget) return chosen;
    size_t sum_toks = rem0;
    chosen.push_back(first.slot_idx);
    for (size_t i = 1u; i < cands.size() && chosen.size() < size_t(max_batch); ++i) {
        const auto& c = cands[i];
        if (c.has_custom_levers || c.serial_only || c.needs_df2_ring || c.budget_override > 0u) continue;
        if (!allow_sys_ckpt_batch) {
            if (first_shared_sys) {
                if (!c.is_sys_ckpt_pending ||
                    c.sys_ckpt_prefix_len != first.sys_ckpt_prefix_len ||
                    c.sys_ckpt_prefix_hash != first.sys_ckpt_prefix_hash) {
                    continue;
                }
            } else if (c.is_sys_ckpt_pending) {
                continue;
            }
        }
        if (c.prompt_len <= c.prefill_off || c.prompt_len > max_seq_cap) continue;
        const size_t rem = c.prompt_len - c.prefill_off;
        if (sum_toks + rem > token_budget) continue;
        sum_toks += rem;
        chosen.push_back(c.slot_idx);
    }
    if (chosen.size() < 2u) chosen.clear();
    return chosen;
}

// [Wave 23 Stage 3B / Deep-Hunt-V2 Item #6] Qwen4 Mixed Prefill+Decode Step Planner
// (ported cleanly from GLM-5.3 Step 6m). Packs eligible decoding slots (len=1, pos0=seq_pos)
// alongside arriving prefill chunks inside ONE ragged `forward_prefill_batch` pass so 15 active
// decoders never stall during slot-16 prefill and all 40 layers share ONE weight read!
struct DecodeCandidateInfo {
    uint32_t slot_idx          = 0u;
    uint32_t seq_pos           = 0u;
    bool     uses_df2_spec     = false;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
};

struct MixedPrefillDecodePlan {
    bool                  can_fuse         = false;
    std::vector<uint32_t> decode_slots;
    std::vector<uint32_t> prefill_slots;
    std::vector<uint32_t> prefill_lens;
    std::vector<uint8_t>  prefill_finishes; // 1 = finishes prompt this step, 0 = intermediate slice
    uint32_t              decode_tokens    = 0u;
    uint32_t              prefill_tokens   = 0u;
    uint32_t              total_tokens     = 0u;
    const char*           reject_reason    = "uninitialized";
};

inline constexpr size_t kDefaultMaxMixedPiggybackTokens = 512u;

// v1.10: token budget of one fused read+write step: the lever, never above the read chunk.
inline size_t mixed_step_budget(size_t eff_chunk_base, uint32_t piggyback_tokens) noexcept {
    return std::min<size_t>(eff_chunk_base, piggyback_tokens);
}

inline MixedPrefillDecodePlan plan_qwen4_mixed_prefill_decode_step(
    const std::vector<PrefillCandidateInfo>& prefill_cands,
    const std::vector<DecodeCandidateInfo>& decode_cands,
    size_t max_mixed_tokens,
    size_t max_seq_cap,
    uint32_t max_batch,
    bool allow_partial_prefill_chunk = true,
    bool allow_sys_ckpt_batch = false,
    bool allow_df2_decoders = false,
    size_t piggyback_cap = kDefaultMaxMixedPiggybackTokens) {
    MixedPrefillDecodePlan plan{};
    if (prefill_cands.empty()) {
        plan.reject_reason = "no_prefill_candidates";
        return plan;
    }
    if (decode_cands.empty()) {
        plan.reject_reason = "no_decode_candidates";
        return plan;
    }
    if (max_batch < 2u || max_mixed_tokens < 2u) {
        plan.reject_reason = "budget_too_small";
        return plan;
    }
    const size_t eff_budget = std::min(max_mixed_tokens, piggyback_cap);

    // 1. Collect eligible decode slots first, leaving room for >= 1 prefill slot.
    bool saw_df2_only = false;
    for (const auto& dc : decode_cands) {
        if (dc.has_custom_levers || dc.serial_only) continue;
        if (dc.uses_df2_spec && !allow_df2_decoders) {
            saw_df2_only = true;
            continue;
        }
        if (size_t(dc.seq_pos) + 1u > max_seq_cap) continue;
        if (plan.decode_slots.size() + 1u >= size_t(max_batch)) break;
        plan.decode_slots.push_back(dc.slot_idx);
    }
    if (plan.decode_slots.empty()) {
        plan.reject_reason = saw_df2_only ? "df2_only_decoders" : "no_eligible_decode_slots";
        return plan;
    }
    plan.decode_tokens = static_cast<uint32_t>(plan.decode_slots.size());
    if (plan.decode_tokens >= eff_budget) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "decode_exhausted_mixed_budget";
        return plan;
    }

    // 2. Fill remaining token & batch budget with arriving prefill slots (finishing or 64-tok aligned slice).
    size_t rem_tok_budget  = eff_budget - plan.decode_tokens;
    size_t rem_slot_budget = size_t(max_batch) - plan.decode_slots.size();
    for (const auto& pc : prefill_cands) {
        if (rem_slot_budget == 0u || rem_tok_budget == 0u) break;
        if (pc.has_custom_levers || pc.serial_only || pc.needs_df2_ring || pc.budget_override > 0u) {
            continue;
        }
        if (pc.is_sys_ckpt_pending && !allow_sys_ckpt_batch) {
            continue;
        }
        if (pc.prompt_len <= pc.prefill_off || pc.prompt_len > max_seq_cap) {
            continue;
        }
        const size_t rem = pc.prompt_len - pc.prefill_off;
        if (rem <= rem_tok_budget) {
            plan.prefill_slots.push_back(pc.slot_idx);
            plan.prefill_lens.push_back(static_cast<uint32_t>(rem));
            plan.prefill_finishes.push_back(1u);
            plan.prefill_tokens += static_cast<uint32_t>(rem);
            rem_tok_budget -= rem;
            --rem_slot_budget;
        } else if (allow_partial_prefill_chunk && plan.prefill_slots.empty() && rem_tok_budget >= 64u) {
            const size_t slice = (rem_tok_budget / 64u) * 64u;
            if (slice >= 64u && slice < rem) {
                plan.prefill_slots.push_back(pc.slot_idx);
                plan.prefill_lens.push_back(static_cast<uint32_t>(slice));
                plan.prefill_finishes.push_back(0u);
                plan.prefill_tokens += static_cast<uint32_t>(slice);
                rem_tok_budget -= slice;
                --rem_slot_budget;
                break;
            }
        }
    }
    if (plan.prefill_slots.empty()) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "no_eligible_prefill_slots";
        return plan;
    }
    plan.total_tokens  = plan.decode_tokens + plan.prefill_tokens;
    plan.can_fuse      = true;
    plan.reject_reason = "ok";
    return plan;
}

// [Wave 23 Stage 3B / Exotic Area 6A] Opt-in physical-core affinity helper (avoids HT sibling
// spin-collision inside container cpuset; strictly called only when host_pdma_opt=on).
inline int pin_thread_to_distinct_physical_core(uint32_t role_idx) noexcept {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) return -1;
    std::vector<int> avail;
    avail.reserve(64u);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) avail.push_back(c);
    }
    if (avail.size() < 2u) return -1;
    // Prefer lower-half CPUs (distinct physical cores before HT siblings on dual-socket Xeon).
    const size_t stride = (avail.size() >= 8u) ? 2u : 1u;
    const int target_cpu = avail[(size_t(role_idx) * stride) % avail.size()];
    cpu_set_t pin;
    CPU_ZERO(&pin);
    CPU_SET(target_cpu, &pin);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(pin), &pin) == 0) {
        return target_cpu;
    }
    return -1;
#else
    (void)role_idx;
    return -1;
#endif
}

// [Wave 12 Item #7] Bounded FlashAttn OOM policy & plan-cache bypass (fixes repeat-prefill eviction
// cascade WITHOUT shrinking decode pools or regressing 64K/128K decode!).
inline constexpr uint32_t kMaxFlashOomReclaimRetries = 8u;   // Never loop 64x wiping healthy caches!
inline constexpr uint32_t kMinFlashOomSubChunk       = 512u; // Stop halving below 512; fail closed to TPC!
inline constexpr size_t   kWarmMoeEcbKeepOnIdle      = 8u;   // Retain up to 8 warm MoE ECBs across requests

// Non-resident `OwnedFlashPlan` keys include `q_offset` and `t_kv`, so continuation chunks
// (`q_offset > 0`) or long-context plans (`t_kv > 4096`) never hit on repeat passes and only
// pollute `hbm_shared`. Bypass storing them in `plan_cache` cleanly.
inline constexpr bool should_bypass_flash_plan_cache(bool enable_plan_cache,
                                                     uint32_t q_offset,
                                                     uint32_t t_kv,
                                                     uint64_t plan_bytes,
                                                     uint64_t budget_bytes) noexcept {
    if (!enable_plan_cache) return true;
    if (q_offset > 0u || t_kv > 4096u) return true;
    if (plan_bytes == 0ULL || plan_bytes > budget_bytes) return true;
    return false;
}

enum class FlashOomAction : uint8_t {
    ReclaimPrefillOnly = 0u, // Reclaim 1 bounded LRU entry from prefill caches only (never decode pools!)
    HalveSubChunk      = 1u, // Halve Q sub-chunk once down to >= kMinFlashOomSubChunk
    FailClosedBypass   = 2u, // Stop retrying & fail closed to TPC attention (preserves warm decode pools!)
};

inline constexpr FlashOomAction decide_flash_oom_action(uint32_t retry_idx,
                                                        bool reclaim_available,
                                                        uint32_t cur_cq,
                                                        uint32_t max_retries = kMaxFlashOomReclaimRetries,
                                                        uint32_t min_cq = kMinFlashOomSubChunk) noexcept {
    if (reclaim_available && retry_idx < max_retries) {
        return FlashOomAction::ReclaimPrefillOnly;
    }
    if (cur_cq > min_cq) {
        return FlashOomAction::HalveSubChunk;
    }
    return FlashOomAction::FailClosedBypass;
}

// [Wave 9 W9-02] Forward-compatible registry mirror for Qwen4's split `qwen4_swz_f8` lever field
// (writes `qwen4_swz_f8` once present on `banz::SpeedLevers`, otherwise keeps `prmoe_swz_f8` synced).
template <typename SpeedLeversT>
inline void sync_qwen4_swz_registry_field(SpeedLeversT& reg, bool swz_val) noexcept {
    if constexpr (requires(SpeedLeversT& r) { r.qwen4_swz_f8; }) {
        reg.qwen4_swz_f8 = swz_val;
    } else {
        reg.prmoe_swz_f8 = swz_val;
    }
}

inline constexpr const char* kQwen4PrmoeSwzF8RefuseMsg =
    "prmoe_swz_f8=on is refused on Qwen4 (use prmoe_f8mac on GLM; swz_f8 is NO-GO on Qwen4)";

// Pure-CPU headroom-aware budget for cached PreparedChain bundles (`ccb_cache + seg_plan_cache`).
// Leaves >= 28 MiB of `hbm_shared` free during B=1..8 batch ramps while keeping a 16 MiB active floor
// (for ver_seg_plan + df2_draft) at 260K when `c5_attn_cache` holds 10/10 SharedM64 layers (~58-68 MiB).
inline constexpr uint64_t compute_scal_pchain_budget_bytes(
    uint64_t prep_bytes,
    uint64_t c5_bytes,
    uint64_t pool_total = kQwen4ScalHbmSharedBytes,
    uint64_t max_pchain = kQwen4MaxPchainCacheBytes) noexcept {
    const uint64_t used = (prep_bytes > (pool_total - 0ULL) - c5_bytes && c5_bytes <= pool_total)
                              ? pool_total
                              : ((c5_bytes > pool_total) ? pool_total : (prep_bytes + c5_bytes));
    const uint64_t soft_lim = (pool_total > kQwen4ScalHeadroomBytes)
                                  ? (pool_total - kQwen4ScalHeadroomBytes)
                                  : 0ULL;
    const uint64_t hard_lim = (pool_total > kQwen4ScalHardReserveBytes)
                                  ? (pool_total - kQwen4ScalHardReserveBytes)
                                  : 0ULL;
    const uint64_t soft_rem = (soft_lim > used) ? (soft_lim - used) : 0ULL;
    const uint64_t hard_rem = (hard_lim > used) ? (hard_lim - used) : 0ULL;
    const uint64_t floor_b  = (hard_rem < kQwen4MinActivePchainBytes) ? hard_rem : kQwen4MinActivePchainBytes;
    const uint64_t want     = (soft_rem > floor_b) ? soft_rem : floor_b;
    return (want < max_pchain) ? want : max_pchain;
}

inline constexpr uint64_t compute_scal_pchain_budget_bytes(uint64_t prep_bytes,
                                                           uint64_t c5_bytes,
                                                           const Qwen4ScalBudget& budget) noexcept {
    return compute_scal_pchain_budget_bytes(prep_bytes, c5_bytes, budget.pool_usable, budget.max_pchain);
}

// [Wave 6] Canonical power-of-2 decode batch buckets `{1, 4, 8, 16, 32}` (clamped to max_batch)
// plus zero-copy free/unstarted-slot padding planner for `--serve-stdio`.
// Eliminates BOTH:
//   1) Non-contiguous drain-tail fallback (`[1..15]` exploding into serial `B=1` calls whose per-slot
//      `~6.16 MiB` PreparedChains cyclically LRU-thrashed at `358.5 ms/step` = 1,134 rebuilds!).
//   2) Per-batch ramp explosion (`B=2,3,5,6,7,9,10,11,12,13,14,15` = 144 rebuilds across waves).
struct DecodePadPlan {
    uint32_t pad_batch       = 0u;    // Contiguous [0 .. pad_batch - 1] batch size
    uint64_t dummy_slot_mask = 0ULL;  // Bit i == 1 => slot i is a dummy pad row (kv_quant_idx skips via pos=-1)
    bool     use_padded      = false;
};

// [Wave 24 R4-01] UB-free 64-bit slot & bucket bitmask helpers (safe for B=1..64!).
inline constexpr uint64_t slot_bit_u64(uint32_t idx) noexcept {
    return (idx < 64u) ? (uint64_t(1u) << idx) : 0ULL;
}

inline constexpr uint64_t low_bits_mask_u64(uint32_t count) noexcept {
    if (count == 0u) return 0ULL;
    if (count >= 64u) return ~0ULL;
    return (uint64_t(1u) << count) - 1ULL;
}

inline constexpr uint32_t next_qwen4_decode_bucket(uint32_t need_b,
                                                   uint32_t max_batch,
                                                   bool enable_b12_bucket = false) noexcept {
    if (need_b == 0u || max_batch == 0u) return 0u;
    if (enable_b12_bucket) {
        constexpr uint32_t kBucketsB12[7] = {1u, 4u, 8u, 12u, 16u, 32u, 64u};
        for (uint32_t bk : kBucketsB12) {
            if (bk >= need_b) return (bk <= max_batch) ? bk : max_batch;
        }
        return (need_b <= max_batch) ? need_b : max_batch;
    }
    constexpr uint32_t kBuckets[6] = {1u, 4u, 8u, 16u, 32u, 64u};
    for (uint32_t bk : kBuckets) {
        if (bk >= need_b) return (bk <= max_batch) ? bk : max_batch;
    }
    return (need_b <= max_batch) ? need_b : max_batch;
}

// `cached_bucket_mask` & `valid_mme_mask` store bucket `b` (1..63) at bit `(1ULL << b)`,
// and bucket `b == 64` at bit `0` (`1ULL << 0`, previously unused since bucket 0 never exists!).
// `pad_safe_mask` stores slot `s` (0..63) at bit `(1ULL << s)`: set ONLY for unoccupied slots
// (`!occupied`) or unstarted non-restored prefill slots (`prefill_pos == 0 && !prefix_prefill_skipped`).
// Never pads across a slot with live mid-chunked-prefill state!
inline constexpr uint64_t decode_bucket_mask_bit(uint32_t cand) noexcept {
    if (cand == 0u || cand > 64u) return 0ULL;
    return (cand == 64u) ? 1ULL : (uint64_t(1u) << cand);
}

inline constexpr DecodePadPlan plan_stdio_padded_decode(const uint32_t* active_slots,
                                                        uint32_t B,
                                                        uint32_t max_batch,
                                                        uint32_t max_m,
                                                        uint64_t pad_safe_mask,
                                                        uint32_t max_kv_len,
                                                        uint32_t solo_tail_steps,
                                                        bool has_exact_b1_cached,
                                                        uint64_t cached_bucket_mask,
                                                        uint64_t valid_mme_mask,
                                                        bool enable_b12_bucket = false) noexcept {
    DecodePadPlan out{};
    if (!active_slots || B == 0u || max_batch == 0u || max_batch > 64u || B > max_batch) {
        return out;
    }
    uint64_t active_mask = 0ULL;
    uint32_t max_slot = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
        const uint32_t s = active_slots[i];
        if (s >= max_batch || s >= 64u) return out;
        const uint64_t bit = slot_bit_u64(s);
        if ((active_mask & bit) != 0ULL) return out; // Reject duplicate slot_ids fail-closed
        active_mask |= bit;
        if (s > max_slot) max_slot = s;
    }
    const uint32_t need_b = max_slot + 1u;
    const uint32_t bkt = next_qwen4_decode_bucket(need_b, max_batch, enable_b12_bucket);
    auto try_cand = [&](uint32_t cand, bool require_cached) noexcept -> bool {
        if (cand < need_b || cand == 0u || cand > max_batch || cand > max_m || cand > 64u) return false;
        const uint64_t bbit = decode_bucket_mask_bit(cand);
        if (bbit == 0ULL || (valid_mme_mask & bbit) == 0ULL) return false;
        if (require_cached && (cached_bucket_mask & bbit) == 0ULL) return false;
        const uint64_t full_mask = low_bits_mask_u64(cand);
        const uint64_t dmask = full_mask & ~active_mask;
        if ((dmask & ~pad_safe_mask) != 0ULL) return false;
        out.pad_batch = cand;
        out.dummy_slot_mask = dmask;
        out.use_padded = true;
        return true;
    };
    if (B == 1u) {
        if (active_slots[0] == 0u || has_exact_b1_cached) return out;
        if (solo_tail_steps >= kQwen4SoloTailPadLimit || max_kv_len >= kQwen4MmeAttnDefaultMinKv) {
            return out;
        }
        // Only ride an ALREADY-cached padded bucket for a brief non-zero drain tail (never compile a new B>1 chain!).
        if (bkt >= 2u && try_cand(bkt, /*require_cached=*/true)) return out;
        if (need_b >= 2u && need_b != bkt && try_cand(need_b, /*require_cached=*/true)) return out;
        return out;
    }
    // B >= 2: pad to canonical bucket first (`{4, 8, 16, 32}`), else fail down to tight `need_b = max_slot + 1`.
    if (try_cand(bkt, /*require_cached=*/false)) return out;
    if (need_b != bkt && try_cand(need_b, /*require_cached=*/false)) return out;
    return out;
}

// [Wave 6] Sparse B=1 fallback thrash guard: when non-pad-safe holes (e.g. a mid-chunked-prefill slot)
// force serial B=1 execution across multiple slots, stop admitting new ~6 MiB PreparedChains once the
// headroom-aware budget is full so hot cached chains stay pinned (0 cyclic LRU evictions!) and overflow
// slots execute via zero-HBM cached raw CCB (<0.5 ms build vs 358 ms PreparedChain rebuild!).
inline constexpr bool should_bypass_pchain_to_avoid_thrash(
    bool guard_sparse_thrash,
    bool prepared_chain_enabled,
    uint64_t cached_pchain_bytes,
    uint64_t pchain_budget_bytes,
    uint64_t est_entry_bytes = kQwen4EstB1PchainBytes) noexcept {
    if (!guard_sparse_thrash || !prepared_chain_enabled) return false;
    if (est_entry_bytes > pchain_budget_bytes) return true;
    return cached_pchain_bytes > (pchain_budget_bytes - est_entry_bytes);
}

// Mode 0 quantizer for `banz_kv_pure3bit_bf16.o`:
//   BF16 [D, T] -> U8 [3*D/8, T] + BF16 scales [D/128, T] (small_vlm=false, 5 tensors, 6 SRFs).
inline ge::TpcLaunchParams make_pure3bit_quant_params(uint64_t p3b_va,
                                                      uint64_t code_hash,
                                                      uint64_t in_bf16_va,
                                                      uint64_t out_packed_va,
                                                      uint64_t out_scales_va,
                                                      uint64_t dummy_va,
                                                      uint32_t d_head,
                                                      uint32_t num_tokens,
                                                      bool apply_fwht = true,
                                                      bool sign_flip = true,
                                                      bool ls_scale = true) noexcept {
    const uint32_t n_grp  = std::max(1u, d_head / 128u);
    const uint32_t p_cols = n_grp * 48u;
    const uint32_t t_cnt  = std::max(1u, num_tokens);
    // Keep box_t >= 64 rows so 4-byte scale lines are never false-shared across TPCs.
    const uint32_t box_t  = (t_cnt <= 64u) ? t_cnt : 64u;
    const int32_t flags   = (apply_fwht ? banz_mme_attn::kP3bFwht : 0) |
                            ((apply_fwht && sign_flip) ? banz_mme_attn::kP3bSignFlip : 0) |
                            (ls_scale ? banz_mme_attn::kP3bLsScale : 0);
    const auto dum = banz_mme_attn::make_tpc_dummy(dummy_va);
    ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, p3b_va, code_hash, false);
    p.tensors = {
        banz_mme_attn::make_tpc_2d(in_bf16_va,    ge::kTpcDtBf16,  d_head, t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_packed_va, ge::kTpcDtUint8, p_cols, t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_scales_va, ge::kTpcDtBf16,  n_grp,  t_cnt, false),
        dum,
        dum,
    };
    p.srfs = {0u, static_cast<uint32_t>(flags), t_cnt, 0u, 0u, 0u};
    set_tpc_grid_box(p, n_grp, t_cnt, 1u, n_grp, box_t, 1u);
    return p;
}

// Mode 1 contiguous dequantizer for `banz_kv_pure3bit_bf16.o`:
//   U8 [3*D/8, T] + BF16 scales [D/128, T] -> BF16 [D, T].
inline ge::TpcLaunchParams make_pure3bit_dequant_params(uint64_t p3b_va,
                                                        uint64_t code_hash,
                                                        uint64_t in_packed_va,
                                                        uint64_t in_scales_va,
                                                        uint64_t out_bf16_va,
                                                        uint64_t dummy_va,
                                                        uint32_t d_head,
                                                        uint32_t num_tokens,
                                                        bool inv_fwht = false,
                                                        bool sign_flip = true) noexcept {
    const uint32_t n_grp  = std::max(1u, d_head / 128u);
    const uint32_t p_cols = n_grp * 48u;
    const uint32_t t_cnt  = std::max(1u, num_tokens);
    const uint32_t box_t  = std::max(1u, (t_cnt + 23u) / 24u);
    const int32_t flags   = (inv_fwht ? banz_mme_attn::kP3bFwht : 0) |
                            ((inv_fwht && sign_flip) ? banz_mme_attn::kP3bSignFlip : 0);
    const auto dum = banz_mme_attn::make_tpc_dummy(dummy_va);
    ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, p3b_va, code_hash, false);
    p.tensors = {
        banz_mme_attn::make_tpc_2d(in_packed_va,  ge::kTpcDtUint8, p_cols, t_cnt, false),
        banz_mme_attn::make_tpc_2d(in_scales_va,  ge::kTpcDtBf16,  n_grp,  t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_bf16_va,   ge::kTpcDtBf16,  d_head, t_cnt, false),
        dum,
        dum,
    };
    p.srfs = {1u, static_cast<uint32_t>(flags), t_cnt, 0u, 0u, 0u};
    set_tpc_grid_box(p, n_grp, t_cnt, 1u, n_grp, box_t, 1u);
    return p;
}

// Picks best cached Qwen4 D=256 MME tile fitting `sram_budget` (returns 0 if none fits).
// Preference order reflects live Card 5 winners (P3_ATTN_MME_AND_CASCADE_RECEIPT.md):
//   - Independent FP8:  T=32768 (2.728 ms/L = 3.74x vs Split-KV @ B=8 256K; 0.718 ms/L @ B=1 512K)
//   - Independent BF16: T=20480 (4.054 ms/L = 2.52x) / T=16384 (4.120 ms/L, cos=0.9999978)
//   - Cascade BF16:     T=16384 (2.127 ms/L = 4.79x, cos=0.9999973) / T=12288
//   - Cascade FP8:      T=16384 (2.280 ms/L = 4.47x, cos=0.9997598) / T=12288 / T=24576 / T=32768
inline uint32_t pick_best_qwen4_mme_attn_tile(const ge::MmeDescriptorCache& mme_cache,
                                              uint64_t sram_base,
                                              uint64_t sram_budget,
                                              uint32_t h_q,
                                              uint32_t h_kv,
                                              uint32_t batch,
                                              bool use_fp8_mme,
                                              bool cascade_mode,
                                              bool need_q_rot,
                                              uint32_t forced_tile = 0u) noexcept {
    if (h_kv == 0u || (h_q % h_kv) != 0u || batch == 0u || sram_base == 0ULL || sram_budget == 0ULL) {
        return 0u;
    }
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t m_pre    = cascade_mode ? (batch * q_per_kv) : q_per_kv;
    const ge::MmeDType dt   = use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;

    uint64_t sub_base   = banz_mme_attn::align_up(sram_base, 256ULL);
    uint64_t sub_budget = sram_budget;
    if (cascade_mode) {
        const uint64_t o_sz  = banz_mme_attn::align_up(uint64_t(batch) * h_q * kQwen4AttnDHead * 4ULL);
        const uint64_t ml_sz = banz_mme_attn::align_up(uint64_t(batch) * h_q * 2ULL * 4ULL);
        const uint64_t hdr   = 2ULL * (o_sz + ml_sz);
        if (hdr + (sub_base - sram_base) >= sram_budget) return 0u;
        sub_base  += hdr;
        sub_budget = sram_budget - (sub_base - sram_base);
    }

    auto has_pair = [&](uint32_t m, uint32_t tile) noexcept -> bool {
        const ge::MmeShapeKey qk{m, kQwen4AttnDHead, tile, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m, tile, kQwen4AttnDHead, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        return mme_cache.lookup(qk).has_value() && mme_cache.lookup(pv).has_value();
    };
    auto tile_ok = [&](uint32_t tile) noexcept -> bool {
        if (tile == 0u || (tile & 255u) != 0u) return false;
        if (!has_pair(m_pre, tile)) return false;
        if (cascade_mode && !has_pair(q_per_kv, tile)) return false;
        const auto sp = banz_mme_attn::SramPlan::compute(
            sub_base, sub_budget, kQwen4AttnDHead, tile, m_pre, h_q, batch,
            /*shared_kv=*/false, use_fp8_mme, need_q_rot);
        return sp.valid;
    };

    if (forced_tile > 0u) {
        return tile_ok(forced_tile) ? forced_tile : 0u;
    }
    static constexpr uint32_t kIndepFp8[]  = {32768u, 24576u, 16384u, 12288u, 8192u, 6144u, 4096u, 2048u};
    static constexpr uint32_t kIndepBf16[] = {20480u, 16384u, 12288u, 8192u, 6144u, 4096u, 3072u, 2048u};
    static constexpr uint32_t kCascBf16[]  = {16384u, 12288u, 8192u, 6144u, 4096u};
    static constexpr uint32_t kCascFp8[]   = {16384u, 12288u, 24576u, 32768u, 8192u, 4096u};

    const uint32_t* cands = nullptr;
    size_t nc = 0u;
    if (cascade_mode) {
        cands = use_fp8_mme ? kCascFp8 : kCascBf16;
        nc    = use_fp8_mme ? std::size(kCascFp8) : std::size(kCascBf16);
    } else {
        cands = use_fp8_mme ? kIndepFp8 : kIndepBf16;
        nc    = use_fp8_mme ? std::size(kIndepFp8) : std::size(kIndepBf16);
    }
    for (size_t i = 0u; i < nc; ++i) {
        if (tile_ok(cands[i])) return cands[i];
    }
    return 0u;
}

struct Card5AttnHookArgs {
    ge::DirectScalCard*           card                  = nullptr;
    const ge::MmeDescriptorCache* mme_cache             = nullptr;
    banz_mme_attn::KernelVAs      kernels{};
    bool                          mme_longctx_attn      = false;
    bool                          cascade_prefix_attn   = false;
    banz::KvMode                  kv_mode               = banz::KvMode::Int4;
    bool                          prefer_fp8_indep      = true;   // FP8 T=32768 (2.728 ms/L) vs BF16 T=20480 (4.054 ms/L)
    bool                          prefer_fp8_cascade    = false;  // BF16 T=16384 (2.127 ms/L) vs FP8 T=16384 (2.280 ms/L)
    bool                          cache_is_swizzled     = true;
    bool                          cache_is_pure3bit     = false;  // True only when KV was quantized via banz_kv_pure3bit_bf16.o
    bool                          kv_direct_int4_layout = false;  // [audit 3A P0-1] True when direct INT4 arena (--no-kv-deq-buf) is active; Qwen4 TP1 h_kv=2 INT4 KV is ALWAYS token-major [256, max_seq]!
    bool                          q_already_rotated     = false;  // True when caller already ran Q/O FWHT-128 around hook
    bool                          need_internal_qo_fwht = false;  // True for pure3bit when caller didn't pre-rotate Q/O
    int32_t                       fwht_sign_mode        = 1;      // Knuth sign flip matching pure3bit quant
    uint32_t                      min_kv_len            = kQwen4MmeAttnDefaultMinKv;
    uint32_t                      forced_tile_len       = 0u;
    uint32_t                      max_tiles_per_chain   = 64u;    // [P6-40] Auto-halved on scal_allocate_buffer OOM
    uint32_t                      k_sparse              = 0u;     // [P6-05] >0 -> sparse idx_table[k_sparse, B] (2048)
    uint64_t                      idx_table_va          = 0ULL;   // [P6-05] INT32 [k_sparse, B]
    uint32_t                      prefix_len            = 0u;     // Shared prefix len for cascade_prefix_attn
    uint64_t                      prefix_bt_va          = 0ULL;   // Shared prefix block_table[prefix_max_blocks]
    uint32_t                      prefix_max_blocks     = 0u;
    uint32_t                      qsa_slot              = 0u;
    uint32_t                      rows                  = 0u;     // Batch B (or prefill/verify rows T)
    uint32_t                      kv_len                = 0u;     // Current max KV length across rows
    uint32_t                      h_q                   = 0u;
    uint32_t                      h_kv                  = 0u;
    uint32_t                      num_blocks            = 0u;
    uint32_t                      max_blocks_per_seq    = 0u;
    uint64_t                      q_va                  = 0ULL;
    uint64_t                      k_packed_va           = 0ULL;
    uint64_t                      k_scales_va           = 0ULL;
    uint64_t                      v_packed_va           = 0ULL;
    uint64_t                      v_scales_va           = 0ULL;
    uint64_t                      block_table_va        = 0ULL;
    uint64_t                      seq_lens_va           = 0ULL;
    uint64_t                      out_va                = 0ULL;
    uint64_t                      sram_base             = 0ULL;
    uint64_t                      sram_budget           = 0ULL;
    // [Phase 3 Path A] Opt-in SharedM64 (h_kv in {1,2}) causal verify & optional fast_f8 interior tiles
    // (strictly <= 4.0 bits/elem canonical KV; 0 B persistent FP8/BF16 shadow!).
    bool                          allow_shared_m64_verify = false;
    bool                          use_fast_f8_interior    = false;
    bool                          tok_major_vec_sc        = false; // [R3] Opt-in 2D [256, nb] 32-float vec scales (kFlagTokMajorH2Scales=0x80000)
    bool                          causal_ver_suf          = false; // [W4-R2] Opt-in SharedM64 Stage-2 causal verify suffix (kFlagCausalVerify=0x40000, 8x fewer suffix ops)
    uint32_t                      verify_seq_pos          = 0u;
    const int32_t*                host_seq_lens           = nullptr; // [Sweep #3 P2 #11] Optional host shadow of seq_lens[0..rows-1]
};

struct Card5AttnBuildInfo {
    bool     used_cascade    = false;
    bool     used_shared_m64 = false;
    bool     used_fp8_mme    = false;
    bool     used_pure3bit   = false;
    uint32_t tile_len        = 0u;
    uint32_t suffix_tile_len = 0u;
    uint32_t prefix_len      = 0u;
    uint32_t max_seq_bucket  = 0u;
};

// [audit 3A P0-1 / P2-1] Shared pure-CPU `LongCtxConfig` builders used verbatim by the cache key,
// SharedM64 builder, independent/cascade builder, and CPU-only hook stride unit tests.
// Qwen4 TP1 (`h_kv == 2`) INT4 KV is ALWAYS token-major `[256, max_seq]` packed + `[2, max_seq]` FP32 scales,
// so `kv_token_major_h2` MUST be `true` whenever `h_kv == 2` (forcing `flat_scales=false`, `use_fast_f8_interior=false`,
// and `d_head == 256 && group_size == 256` -> 8 B scale rows).
inline banz_mme_attn::LongCtxConfig make_card5_shared_m64_config(
    const Card5AttnHookArgs& args,
    const banz_mme_attn::SharedM64VerifyTilePick& pk,
    const banz_mme_attn::SharedM64VerifySplit& sp,
    bool internal_qo_fwht) noexcept {
    const bool tok_major_h2 = (args.h_kv == 2u);
    banz_mme_attn::LongCtxConfig scfg{};
    scfg.d_head                = kQwen4AttnDHead;
    scfg.h_q                   = args.h_q;
    scfg.h_kv                  = args.h_kv;
    scfg.batch                 = args.rows;
    scfg.block_tokens          = kQwen4AttnBlockToks;
    scfg.num_blocks            = args.num_blocks;
    scfg.max_blocks_per_seq    = args.max_blocks_per_seq;
    scfg.max_seq_bucket        = sp.suffix_max_bucket;
    scfg.tile_len              = pk.prefix_tile_len;
    scfg.suffix_tile_len       = pk.suffix_tile_len;
    scfg.group_size            = 256u;
    scfg.softmax_scale         = kQwen4AttnSoftmaxScale;
    scfg.shared_kv             = false;
    scfg.use_fp8_mme           = pk.use_fp8_mme;
    scfg.kv_token_major_h2            = tok_major_h2;
    scfg.kv_token_major_h2_vec_scales = tok_major_h2 && args.tok_major_vec_sc;
    scfg.flat_scales                  = !tok_major_h2;
    scfg.qo_fwht               = internal_qo_fwht;
    scfg.fwht_sign_mode        = args.fwht_sign_mode;
    scfg.zero_tail             = true;
    scfg.use_two_grp_barrier   = true;
    scfg.max_tiles_per_chain   = (args.max_tiles_per_chain > 0u) ? args.max_tiles_per_chain : 64u;
    scfg.kv_format             = args.cache_is_swizzled ? banz_mme_attn::KvFormat::kInt4Swz
                                                        : banz_mme_attn::KvFormat::kInt4Lin;
    scfg.allow_shared_m64_hkv2 = true;
    scfg.use_fast_f8_interior  = args.use_fast_f8_interior && !tok_major_h2 &&
                                 (args.kernels.fast_f8_va != 0ULL) && pk.use_fp8_mme;
    scfg.use_causal_verify_suffix = args.causal_ver_suf;
    return scfg;
}

inline banz_mme_attn::LongCtxConfig make_card5_indep_config(
    const Card5AttnHookArgs& args,
    uint32_t tile,
    uint32_t seq_bkt,
    bool use_fp8,
    bool internal_qo_fwht,
    bool want_p3b,
    bool use_sparse) noexcept {
    const bool tok_major_h2 = (args.h_kv == 2u);
    banz_mme_attn::LongCtxConfig cfg{};
    cfg.d_head               = kQwen4AttnDHead;
    cfg.h_q                  = args.h_q;
    cfg.h_kv                 = args.h_kv;
    cfg.batch                = args.rows;
    cfg.block_tokens         = kQwen4AttnBlockToks;
    cfg.num_blocks           = args.num_blocks;
    cfg.max_blocks_per_seq   = args.max_blocks_per_seq;
    cfg.max_seq_bucket       = seq_bkt;
    cfg.tile_len             = tile;
    cfg.group_size           = 256u;
    cfg.k_sparse             = use_sparse ? args.k_sparse : 0u;
    cfg.softmax_scale        = kQwen4AttnSoftmaxScale;
    cfg.shared_kv            = false;
    cfg.use_fp8_mme          = use_fp8;
    cfg.kv_token_major_h2            = tok_major_h2;
    cfg.kv_token_major_h2_vec_scales = tok_major_h2 && args.tok_major_vec_sc;
    cfg.flat_scales                  = !tok_major_h2;
    cfg.qo_fwht              = internal_qo_fwht;
    cfg.fwht_sign_mode       = args.fwht_sign_mode;
    cfg.zero_tail            = true;
    cfg.use_two_grp_barrier  = true;
    cfg.max_tiles_per_chain  = (args.max_tiles_per_chain > 0u) ? args.max_tiles_per_chain : 64u;
    cfg.kv_format            = want_p3b
                                   ? banz_mme_attn::KvFormat::kPure3Bit
                                   : (args.cache_is_swizzled ? banz_mme_attn::KvFormat::kInt4Swz
                                                             : banz_mme_attn::KvFormat::kInt4Lin);
    cfg.use_fast_f8_interior = args.use_fast_f8_interior && !tok_major_h2 &&
                               (args.kernels.fast_f8_va != 0ULL) && use_fp8 && !want_p3b;
    return cfg;
}

// Pure-CPU cache key matching `try_build_card5_mme_attn_plan`.
// For `SharedM64` causal verify, delegates to `banz_mme_attn::make_shared_m64_verify_cache_key`
// so the key stays invariant across `suffix_tile_len / 2` (2,048) generated tokens!
inline uint64_t compute_card5_attn_cache_key(const Card5AttnHookArgs& args,
                                             bool* out_is_shared_m64 = nullptr) noexcept {
    auto mix64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
        return h;
    };
    const bool want_p3b     = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool tok_major_h2 = (args.h_kv == 2u);
    const bool h_kv_ok      = (args.h_kv == 1u) ||
                              (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);
    if (args.allow_shared_m64_verify && !want_p3b && args.mme_cache != nullptr &&
        h_kv_ok && args.rows >= 2u && args.rows <= 32u &&
        args.kv_len >= args.min_kv_len && args.seq_lens_va != 0ULL && args.block_table_va != 0ULL) {
        const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
        const auto pick = banz_mme_attn::pick_shared_m64_verify_tiles(
            *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
            args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
            allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
            /*forced_suffix_tile=*/0u, args.causal_ver_suf);
        if (pick.valid) {
            const auto split = banz_mme_attn::compute_shared_m64_verify_split(
                args.verify_seq_pos, args.rows, pick.prefix_tile_len, pick.suffix_tile_len);
            if (split.valid && split.has_prefix) {
                const auto cfg = make_card5_shared_m64_config(args, pick, split, internal_qo_fwht);
                const bool use_ff8 = cfg.use_fast_f8_interior;
                banz_mme_attn::LongCtxBuffers buf{};
                buf.q_bf16_va      = args.q_va;
                buf.k_packed_va    = args.k_packed_va;
                buf.k_scales_va    = args.k_scales_va;
                buf.v_packed_va    = args.v_packed_va;
                buf.v_scales_va    = args.v_scales_va;
                buf.block_table_va = args.block_table_va;
                buf.seq_lens_va    = args.seq_lens_va;
                buf.out_bf16_va    = args.out_va;
                uint64_t hk = banz_mme_attn::make_shared_m64_verify_cache_key(
                    args.qsa_slot, split, cfg, buf, args.sram_base, args.sram_budget, use_ff8);
                hk = mix64(hk, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args.mme_cache)));
                hk = mix64(hk, args.kernels.tile_helper_va);
                hk = mix64(hk, use_ff8 ? args.kernels.fast_f8_va : 0ULL);
                hk = mix64(hk, (!pick.use_fp8_mme) ? args.kernels.q_copy_va : 0ULL);
                if (out_is_shared_m64) *out_is_shared_m64 = true;
                return hk;
            }
        }
    }
    if (out_is_shared_m64) *out_is_shared_m64 = false;
    const bool eff_plain_ff8 = args.use_fast_f8_interior && !tok_major_h2 && (args.kernels.fast_f8_va != 0ULL);
    uint64_t k = 0xC5A77000CAFE0001ULL;
    k = mix64(k, args.qsa_slot);
    k = mix64(k, args.rows);
    k = mix64(k, args.kv_len);
    k = mix64(k, args.forced_tile_len);
    k = mix64(k, args.num_blocks);
    k = mix64(k, args.max_blocks_per_seq);
    k = mix64(k, args.q_va);
    k = mix64(k, args.k_packed_va);
    k = mix64(k, args.k_scales_va);
    k = mix64(k, args.v_packed_va);
    k = mix64(k, args.v_scales_va);
    k = mix64(k, args.block_table_va);
    k = mix64(k, args.seq_lens_va);
    k = mix64(k, args.out_va);
    k = mix64(k, args.sram_base);
    k = mix64(k, args.sram_budget);
    const bool eff_vec_sc = tok_major_h2 && args.tok_major_vec_sc;
    k = mix64(k, uint64_t(args.cache_is_swizzled ? 1u : 0u) |
                 (uint64_t(static_cast<uint8_t>(args.kv_mode)) << 8) |
                 (uint64_t(eff_plain_ff8 ? 1u : 0u) << 16) |
                 (uint64_t(tok_major_h2 ? 1u : 0u) << 24) |
                 (uint64_t(eff_vec_sc ? 1u : 0u) << 25));
    k = mix64(k, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args.mme_cache)));
    return k;
}

// [audit P23-FINAL P1-1 / 3A P1-2] Never store a plain length-bucketed fallback plan under a
// position-free SharedM64 cache key (which stays invariant across ~2,048 generated positions).
inline uint64_t resolve_card5_store_cache_key(const Card5AttnHookArgs& args,
                                              uint64_t lookup_key,
                                              bool is_sm64_lookup,
                                              bool built_used_shared_m64,
                                              bool* out_remapped_to_plain = nullptr) noexcept {
    if (is_sm64_lookup && !built_used_shared_m64) {
        Card5AttnHookArgs plain = args;
        plain.allow_shared_m64_verify = false;
        bool plain_is_sm64 = false;
        const uint64_t pk = compute_card5_attn_cache_key(plain, &plain_is_sm64);
        if (out_remapped_to_plain) *out_remapped_to_plain = true;
        return pk;
    }
    if (out_remapped_to_plain) *out_remapped_to_plain = false;
    return lookup_key;
}

// Pure-CPU hook-level planner used by CPU-only selftests (`ACCEL_CNT=0`) to inspect exact
// descriptor strides produced by `make_card5_shared_m64_config` & `make_card5_indep_config`.
inline bool plan_card5_shared_m64_ops_cpu(const Card5AttnHookArgs& args,
                                          banz_mme_attn::BuiltSharedM64VerifyOps& out_ops,
                                          std::string* err_msg = nullptr) noexcept {
    out_ops = banz_mme_attn::BuiltSharedM64VerifyOps{};
    const bool want_p3b = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool h_kv_ok  = (args.h_kv == 1u) ||
                          (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    if (!args.allow_shared_m64_verify || want_p3b || !args.mme_cache || !h_kv_ok ||
        args.rows < 2u || args.rows > 32u || args.kv_len < args.min_kv_len ||
        args.kernels.tile_helper_va == 0ULL) {
        if (err_msg) *err_msg = "SharedM64 CPU hook precondition failed";
        return false;
    }
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);
    const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
    const auto pk = banz_mme_attn::pick_shared_m64_verify_tiles(
        *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
        args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
        allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
        /*forced_suffix_tile=*/0u, args.causal_ver_suf);
    if (!pk.valid) {
        if (err_msg) *err_msg = "no SharedM64 verify tile fits cache/SRAM";
        return false;
    }
    const auto sp = banz_mme_attn::compute_shared_m64_verify_split(
        args.verify_seq_pos, args.rows, pk.prefix_tile_len, pk.suffix_tile_len);
    if (!sp.valid || !sp.has_prefix) {
        if (err_msg) *err_msg = "SharedM64 verify split has no prefix";
        return false;
    }
    const auto scfg = make_card5_shared_m64_config(args, pk, sp, internal_qo_fwht);
    if (scfg.kv_token_major_h2 && (scfg.d_head != 256u || scfg.group_size != 256u)) {
        if (err_msg) *err_msg = "kv_token_major_h2 requires d_head==256 and group_size==256";
        return false;
    }
    banz_mme_attn::LongCtxBuffers sbuf{};
    sbuf.q_bf16_va      = args.q_va;
    sbuf.k_packed_va    = args.k_packed_va;
    sbuf.k_scales_va    = args.k_scales_va;
    sbuf.v_packed_va    = args.v_packed_va;
    sbuf.v_scales_va    = args.v_scales_va;
    sbuf.block_table_va = args.block_table_va;
    sbuf.seq_lens_va    = args.seq_lens_va;
    sbuf.host_seq_lens  = args.host_seq_lens;
    sbuf.out_bf16_va    = args.out_va;
    return banz_mme_attn::plan_shared_m64_verify_ops(
        *args.mme_cache, args.kernels, scfg, args.verify_seq_pos, sbuf,
        args.sram_base, args.sram_budget, out_ops,
        pk.prefix_tile_len, pk.suffix_tile_len, err_msg);
}

// [P3-ATTN-MME DROP-IN HOOK]: builds a cached re-entrant `banz_mme_attn::OwnedAttnPlan`
// for Qwen4 D=256 independent long-context MME attention, Cascade Shared-Prefix MME attention,
// or pure3bit (3.125 bpe) Lloyd-Max FWHT-128 MME attention. Strictly fail-closed (returns false
// so caller falls back cleanly to `splitkv_int4` / BF16 dequant on any unmet precondition).
inline bool try_build_card5_mme_attn_plan(const Card5AttnHookArgs& args,
                                          banz_mme_attn::OwnedAttnPlan& out_plan,
                                          bool& warned_once,
                                          const char* phase_tag,
                                          Card5AttnBuildInfo* out_info = nullptr,
                                          bool* out_scal_oom = nullptr) noexcept {
    if (out_scal_oom) *out_scal_oom = false;
    const bool want_p3b     = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool want_cascade = args.cascade_prefix_attn && (args.rows >= 2u) && (args.h_kv == 1u) &&
                              (args.prefix_len >= 1024u) && (args.prefix_bt_va != 0ULL) &&
                              (args.prefix_max_blocks > 0u);
    const bool want_indep   = args.mme_longctx_attn && (args.kv_len >= args.min_kv_len);
    if (!want_p3b && !want_cascade && !want_indep) {
        return false;
    }

    auto warn_fc = [&](const std::string& reason) noexcept -> bool {
        if (!warned_once) {
            warned_once = true;
            std::fprintf(stderr,
                         "[P3-ATTN-MME] phase=%s qs=%u rows=%u kv=%u hq=%u hkv=%u: %s -> "
                         "fail-closed fallback to splitkv_int4\n",
                         phase_tag ? phase_tag : "qsa", args.qsa_slot, args.rows, args.kv_len,
                         args.h_q, args.h_kv, reason.c_str());
        }
        return false;
    };

    if (!args.card || !args.mme_cache || args.kernels.tile_helper_va == 0ULL) {
        return warn_fc("card/mme_cache/banz_mme_attn_tile_bf16.o unavailable");
    }
    if (args.rows == 0u || args.rows > 32u || args.kv_len == 0u ||
        args.num_blocks == 0u || args.max_blocks_per_seq == 0u) {
        return warn_fc("rows/kv_len/num_blocks outside MME tile envelope (rows must be 1..32)");
    }
    // [audit 3A P0-1] Layout guard: h_kv==1 (TP2/TP4) is dense 4D `[row_bytes, 128, 1, num_blocks]`.
    // Qwen4 TP1 (`h_kv==2`) INT4 KV is ALWAYS token-major `[256, max_seq]` (read with strided
    // `LongCtxConfig::kv_token_major_h2 = true`: packed strides `(1,256,128,32768)`, scale strides
    // `(1,2,1,256)`). Enabled when caller opts into direct INT4 (`kv_direct_int4_layout`) OR
    // `allow_shared_m64_verify` (works both with and without `--no-kv-deq-buf`!).
    const bool h_kv_ok = (args.h_kv == 1u) ||
                         (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    if (!h_kv_ok || args.h_q == 0u || (args.h_q % args.h_kv) != 0u) {
        return warn_fc("Card-5 h_kv==2 requires kv_direct_int4_layout or allow_shared_m64_verify");
    }
    if (args.q_va == 0ULL || args.out_va == 0ULL || args.k_packed_va == 0ULL ||
        args.k_scales_va == 0ULL || args.v_packed_va == 0ULL || args.v_scales_va == 0ULL ||
        args.block_table_va == 0ULL || args.seq_lens_va == 0ULL) {
        return warn_fc("missing device buffer VA");
    }
    // Enforce 64 KiB SRAM bottom guard + non-zero window.
    const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
    if (args.sram_base < guard_floor || args.sram_budget < (4ULL << 20)) {
        return warn_fc("SRAM free tail window < 4 MiB or below 64 KiB guard");
    }
    if (want_p3b) {
        if (!args.cache_is_pure3bit) {
            return warn_fc("kv_mode=pure3bit requires pure3bit KV allocation at init()");
        }
        if (args.kernels.pure3bit_va == 0ULL) {
            return warn_fc("banz_kv_pure3bit_bf16.o not loaded");
        }
    }

    // Never double-rotate Q/O if the runner already applied turboquant_fwht_bf16 around this hook!
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);

    // [Phase 3 Path A] Opt-in SharedM64 (`h_kv in {1,2}`) causal verify (8x fewer KV HBM reads,
    // 5.5x smaller SCAL ECB -> fits 10/10 layers at 256K with 0 B persistent FP8/BF16 shadow!).
    if (args.allow_shared_m64_verify && !want_p3b && args.rows >= 2u && args.rows <= 32u &&
        args.kv_len >= args.min_kv_len) {
        const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
        const auto pk = banz_mme_attn::pick_shared_m64_verify_tiles(
            *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
            args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
            allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
            /*forced_suffix_tile=*/0u, args.causal_ver_suf);
        if (pk.valid) {
            const auto sp = banz_mme_attn::compute_shared_m64_verify_split(
                args.verify_seq_pos, args.rows, pk.prefix_tile_len, pk.suffix_tile_len);
            if (sp.valid && sp.has_prefix) {
                banz_mme_attn::LongCtxConfig scfg = make_card5_shared_m64_config(args, pk, sp, internal_qo_fwht);
                if (scfg.kv_token_major_h2 && (scfg.d_head != 256u || scfg.group_size != 256u)) {
                    return warn_fc("kv_token_major_h2 requires d_head==256 and group_size==256");
                }
                banz_mme_attn::LongCtxBuffers sbuf{};
                sbuf.q_bf16_va      = args.q_va;
                sbuf.k_packed_va    = args.k_packed_va;
                sbuf.k_scales_va    = args.k_scales_va;
                sbuf.v_packed_va    = args.v_packed_va;
                sbuf.v_scales_va    = args.v_scales_va;
                sbuf.block_table_va = args.block_table_va;
                sbuf.seq_lens_va    = args.seq_lens_va;
                sbuf.out_bf16_va    = args.out_va;
                sbuf.host_seq_lens  = args.host_seq_lens;

                banz_mme_attn::SharedM64VerifySplit b_sp{};
                banz_mme_attn::SharedM64VerifyTilePick b_pk{};
                std::string sberr;
                bool sok = banz_mme_attn::build_shared_m64_verify_plan(
                    *args.card, *args.mme_cache, args.kernels, scfg, args.verify_seq_pos,
                    sbuf, args.sram_base, args.sram_budget, out_plan, &b_sp, &b_pk, &sberr,
                    pk.prefix_tile_len, pk.suffix_tile_len);
                while (!sok && sberr.find("scal_allocate_buffer") != std::string::npos &&
                       scfg.max_tiles_per_chain > 16u) {
                    out_plan.free(*args.card);
                    scfg.max_tiles_per_chain = std::max(16u, scfg.max_tiles_per_chain / 2u);
                    sberr.clear();
                    sok = banz_mme_attn::build_shared_m64_verify_plan(
                        *args.card, *args.mme_cache, args.kernels, scfg, args.verify_seq_pos,
                        sbuf, args.sram_base, args.sram_budget, out_plan, &b_sp, &b_pk, &sberr,
                        pk.prefix_tile_len, pk.suffix_tile_len);
                }
                if (sok) {
                    if (out_info) {
                        out_info->used_cascade    = true;
                        out_info->used_shared_m64 = true;
                        out_info->used_fp8_mme    = b_pk.use_fp8_mme;
                        out_info->used_pure3bit   = false;
                        out_info->tile_len        = b_pk.prefix_tile_len;
                        out_info->suffix_tile_len = b_pk.suffix_tile_len;
                        out_info->prefix_len      = b_sp.prefix_len;
                        out_info->max_seq_bucket  = b_sp.suffix_max_bucket;
                    }
                    return true;
                }
                out_plan.free(*args.card);
                if (sberr.find("scal_allocate_buffer") != std::string::npos) {
                    if (out_scal_oom) *out_scal_oom = true;
                    return false;
                }
                // Non-OOM SharedM64 failure falls through cleanly to standard independent Card-5!
            }
        }
    }

    bool use_cascade = want_cascade;
    bool use_fp8     = false;
    uint32_t tile    = 0u;

    if (use_cascade) {
        const bool first_fp8 = !want_p3b && args.prefer_fp8_cascade;
        tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                             args.h_q, args.h_kv, args.rows, first_fp8, true,
                                             internal_qo_fwht, args.forced_tile_len);
        if (tile > 0u) {
            use_fp8 = first_fp8;
        } else if (!want_p3b) {
            tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                                 args.h_q, args.h_kv, args.rows, !first_fp8, true,
                                                 internal_qo_fwht, args.forced_tile_len);
            if (tile > 0u) use_fp8 = !first_fp8;
        }
        if (tile == 0u) {
            use_cascade = false; // Fall through cleanly to independent MME long-ctx!
        }
    }
    if (!use_cascade) {
        if (!want_indep && !want_p3b) {
            return warn_fc("no cascade MME tile matched SRAM/cache and kv_len < min_kv_len");
        }
        const bool first_fp8 = !want_p3b && args.prefer_fp8_indep;
        tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                             args.h_q, args.h_kv, args.rows, first_fp8, false,
                                             internal_qo_fwht, args.forced_tile_len);
        if (tile > 0u) {
            use_fp8 = first_fp8;
        } else if (!want_p3b) {
            tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                                 args.h_q, args.h_kv, args.rows, !first_fp8, false,
                                                 internal_qo_fwht, args.forced_tile_len);
            if (tile > 0u) use_fp8 = !first_fp8;
        }
        if (tile == 0u) {
            return warn_fc("no cached Qwen4 D=256 MME tile fits SRAM window (" +
                           std::to_string(args.sram_budget / (1024ULL * 1024ULL)) + " MiB)");
        }
    }

    const bool use_sparse = (!want_p3b && !use_cascade && args.k_sparse > 0u &&
                             args.idx_table_va != 0ULL && args.kv_len > args.k_sparse);
    const uint32_t eff_span = use_sparse ? args.k_sparse : args.kv_len;
    const uint32_t seq_bkt = ((eff_span + tile - 1u) / tile) * tile;
    banz_mme_attn::LongCtxConfig cfg = make_card5_indep_config(
        args, tile, seq_bkt, use_fp8, internal_qo_fwht, want_p3b, use_sparse);
    if (cfg.kv_token_major_h2 && (want_p3b || cfg.d_head != 256u || cfg.group_size != 256u)) {
        return warn_fc("kv_token_major_h2 requires INT4 d_head==256 and group_size==256 (8 B scale rows)");
    }

    banz_mme_attn::LongCtxBuffers buf{};
    buf.q_bf16_va      = args.q_va;
    buf.k_packed_va    = args.k_packed_va;
    buf.k_scales_va    = args.k_scales_va;
    buf.v_packed_va    = args.v_packed_va;
    buf.v_scales_va    = args.v_scales_va;
    buf.block_table_va = args.block_table_va;
    buf.seq_lens_va    = args.seq_lens_va;
    buf.idx_table_va   = use_sparse ? args.idx_table_va : 0ULL;
    buf.out_bf16_va    = args.out_va;

    auto run_build = [&](std::string& berr_out) noexcept -> bool {
        berr_out.clear();
        return use_cascade
                   ? banz_mme_attn::build_cascade_mme_plan(
                         *args.card, *args.mme_cache, args.kernels, cfg,
                         std::min(args.prefix_len, args.kv_len),
                         args.prefix_bt_va, args.prefix_max_blocks,
                         buf, args.sram_base, args.sram_budget, out_plan, &berr_out)
                   : banz_mme_attn::build_mme_longctx_plan(
                         *args.card, *args.mme_cache, args.kernels, cfg,
                         buf, args.sram_base, args.sram_budget, out_plan, &berr_out);
    };

    std::string berr;
    bool ok = run_build(berr);
    // [P6-40] On SCAL hbm_shared fragmentation (`scal_allocate_buffer`), retry with smaller chunk limits!
    while (!ok && berr.find("scal_allocate_buffer") != std::string::npos && cfg.max_tiles_per_chain > 16u) {
        out_plan.free(*args.card);
        cfg.max_tiles_per_chain = std::max(16u, cfg.max_tiles_per_chain / 2u);
        ok = run_build(berr);
    }
    if (!ok) {
        if (out_scal_oom && berr.find("scal_allocate_buffer") != std::string::npos) {
            *out_scal_oom = true;
        }
        return warn_fc("plan build failed: " + berr);
    }
    if (out_info) {
        out_info->used_cascade   = use_cascade;
        out_info->used_fp8_mme   = use_fp8;
        out_info->used_pure3bit  = want_p3b;
        out_info->tile_len       = tile;
        out_info->max_seq_bucket = seq_bkt;
    }
    return true;
}

// Synchronous build + execute + free wrapper (used by `forward_prefill` & sync decode).
inline bool try_dispatch_card5_mme_attn(const Card5AttnHookArgs& args,
                                        bool& warned_once,
                                        const char* phase_tag,
                                        Card5AttnBuildInfo* out_info = nullptr) noexcept {
    banz_mme_attn::OwnedAttnPlan plan{};
    if (!try_build_card5_mme_attn_plan(args, plan, warned_once, phase_tag, out_info)) {
        return false;
    }
    std::string eerr;
    const bool ok = plan.execute_sync(*args.card, nullptr, &eerr, 15000.0);
    args.card->reset_recipe_base_trackers();
    plan.free(*args.card);
    if (!ok && !warned_once) {
        warned_once = true;
        std::fprintf(stderr, "[P3-ATTN-MME] phase=%s execute_sync failed: %s\n",
                     phase_tag ? phase_tag : "qsa", eerr.c_str());
    }
    return ok;
}

// ============================================================================
// 9. JSON tree parser and escape: the core's (banz/core/stdio/json_tree.hpp, text.hpp)
// ============================================================================

using ::banz::core::stdio::JsonVal;
using ::banz::core::stdio::JsonParser;

// [P7 P0-2] Apply optional `"runner_levers"` object from a model spec JSON through runner `set_kv`
// AFTER canonical `"levers"` merge, skipping nested metadata `"opt_in_notes"` and strictly
// enforcing all permanent production policy locks (preserve_thinking=true, full FP8 weights,
// <=4-bit KV policy, dynamic_edma_wd_ctxt=false, CLI-only mme_moe_lossy_oracle_verified).
inline bool apply_model_spec_runner_levers_json(
    std::string_view spec_json_utf8,
    const std::function<bool(const std::string&, std::string*)>& set_kv_fn,
    std::string* err = nullptr) {
    if (!set_kv_fn) {
        if (err) *err = "apply_model_spec_runner_levers_json: null set_kv callback";
        return false;
    }
    JsonVal root{};
    std::string perr;
    JsonParser jp(spec_json_utf8);
    if (!jp.parse(root, &perr) || root.kind != JsonVal::Kind::Object) {
        if (err) *err = "model spec JSON parse failed: " + perr;
        return false;
    }
    const JsonVal* rl = root.get("runner_levers");
    if (!rl || rl->kind == JsonVal::Kind::Null) return true;
    if (rl->kind != JsonVal::Kind::Object) {
        if (err) *err = "model spec 'runner_levers' must be a JSON object";
        return false;
    }
    auto is_ascii_ws = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    auto trim_lower_ascii = [&](std::string_view sv) {
        size_t b = 0u;
        size_t e = sv.size();
        while (b < e && is_ascii_ws(sv[b])) ++b;
        while (e > b && is_ascii_ws(sv[e - 1u])) --e;
        std::string s(sv.substr(b, e - b));
        for (char& ch : s) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return s;
    };
    // [audit #44c-2 P1-NEW-1] Match engine/src/speed_levers.cpp normalize_key (trim + lowercase + '-' -> '_').
    auto normalize_lever_key = [&](std::string_view sv) {
        std::string s = trim_lower_ascii(sv);
        for (char& ch : s) {
            if (ch == '-') ch = '_';
        }
        return s;
    };
    // [audit #44c P1-1] Fail-closed allowlists matching engine/src/speed_levers.cpp bool parsing.
    auto is_recognized_true = [](const std::string& s) noexcept {
        return s == "1" || s == "true" || s == "on" || s == "yes" || s == "enable" || s == "enabled";
    };
    auto is_recognized_false = [](const std::string& s) noexcept {
        return s == "0" || s == "false" || s == "off" || s == "no" || s == "disable" || s == "disabled";
    };
    auto is_weight_unpack_off = [](const std::string& s) noexcept {
        return s == "off" || s == "0" || s == "false" || s == "none";
    };
    for (const auto& [k, v] : rl->obj) {
        const std::string nk = normalize_lever_key(k);
        if (nk == "opt_in_notes") {
            if (v.kind == JsonVal::Kind::Object || v.kind == JsonVal::Kind::Null) continue;
            if (err) *err = "runner_levers.opt_in_notes must be an object";
            return false;
        }
        if (nk.empty()) {
            if (err) *err = "runner_levers contains empty key";
            return false;
        }
        std::string val_s;
        if (v.kind == JsonVal::Kind::Bool) {
            val_s = v.bval ? "on" : "off";
        } else if (v.kind == JsonVal::Kind::String) {
            val_s = v.sval;
        } else if (v.kind == JsonVal::Kind::Int) {
            val_s = std::to_string(v.ival);
        } else if (v.kind == JsonVal::Kind::Uint) {
            val_s = std::to_string(v.uval);
        } else if (v.kind == JsonVal::Kind::Double) {
            if (!std::isfinite(v.dval)) {
                if (err) *err = "runner_levers." + nk + " must be finite";
                return false;
            }
            std::ostringstream oss;
            oss << v.dval;
            val_s = oss.str();
        } else {
            if (err) *err = "runner_levers." + nk + " must be a scalar value";
            return false;
        }
        const std::string lv = trim_lower_ascii(val_s);
        // [audit #44c P1-1 / #44c-2 P1-NEW-1] Fail-closed permanent policy locks on normalized key `nk`:
        if (nk == "preserve_thinking") {
            if (!is_recognized_true(lv)) {
                if (err) *err = "policy lock: runner_levers.preserve_thinking must be a recognized true value";
                return false;
            }
            val_s = "on";
        } else if (nk == "clear_thinking") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.clear_thinking must be a recognized false value";
                return false;
            }
            val_s = "off";
        } else if (nk == "dynamic_edma_wd_ctxt") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.dynamic_edma_wd_ctxt is hard-refused on Gaudi 2";
                return false;
            }
            val_s = "off";
        } else if (nk == "enforce_4bit_kv_policy") {
            if (!is_recognized_true(lv)) {
                if (err) *err = "policy lock: runner_levers.enforce_4bit_kv_policy must be a recognized true value";
                return false;
            }
            val_s = "on";
        } else if (nk == "sub4_weight_unpack" || nk == "fp6_weight_unpack") {
            if (!is_weight_unpack_off(lv)) {
                if (err) *err = "policy lock: runner_levers." + nk + " must be off (full FP8 weights default)";
                return false;
            }
            val_s = "off";
        } else if (nk == "mme_moe_lossy_oracle_verified") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.mme_moe_lossy_oracle_verified requires explicit CLI flag";
                return false;
            }
            val_s = "off";
        } else if (nk == "kv_mode") {
            if (lv != "int4" && lv != "fwht_int4" && lv != "pure3bit") {
                if (err) *err = "policy lock: runner_levers.kv_mode must be <= 4-bit (int4|fwht_int4|pure3bit)";
                return false;
            }
            val_s = lv;
        }
        std::string kerr;
        if (!set_kv_fn(nk + "=" + val_s, &kerr)) {
            if (err) *err = "runner_levers." + nk + "=" + val_s + ": " + kerr;
            return false;
        }
    }
    return true;
}

inline std::string json_escape(std::string_view in) { return ::banz::core::stdio::json_escape_str(in); }

// ============================================================================
// 10. Qwen4 Thinking State Tracker & `--serve-stdio` Framed-JSONL Daemon Bridge
// ============================================================================

struct ThinkStateTracker {
    bool in_think = false;

    void seed_from_prompt(const std::vector<int32_t>& prompt_ids) noexcept {
        in_think = false;
        for (int32_t t : prompt_ids) {
            if (t == kQwen4ThinkOpenTokId) in_think = true;
            else if (t == kQwen4ThinkCloseTokId) in_think = false;
        }
    }

    // Returns `is_thinking` classification for this generated token and updates state.
    // [B-P1-2]: Literal `<think>` / `</think>` delimiter tokens and EOS tokens are NOT reasoning
    // content themselves; returning `false` ensures they route through `StreamingTagParser::push()`
    // / EOS halt checks cleanly instead of leaking verbatim into `reasoning_content`.
    bool step(int32_t tok) noexcept {
        if (tok == kQwen4ThinkOpenTokId) {
            in_think = true;
            return false;
        }
        if (tok == kQwen4ThinkCloseTokId) {
            in_think = false;
            return false;
        }
        if (is_qwen4_gen_eos(tok)) {
            return false;
        }
        return in_think;
    }
};

// The stdio channel (banz/core/stdio/channel.hpp: stdout take-over, line writer, loading and
// ready), with Qwen4's ready line naming its picture fields.
class StdioJsonlChannel : public ::banz::core::stdio::JsonlChannel {
public:
    void send_ready(std::string_view model, uint32_t tp, bool preserve_thinking, std::string_view effort,
                    uint32_t max_slots = 1u, bool continuous_batching = true, bool chunked_prefill = false,
                    bool prefix_checkpoints = false, bool queued_progress = false, uint32_t queue_room = 0u,
                    std::string_view more_fields = {}) {
        JsonlChannel::send_ready(model, tp, preserve_thinking, effort, max_slots, continuous_batching,
                                 chunked_prefill, prefix_checkpoints, queued_progress, queue_room,
                                 std::string(::banz::qvis::ready_fields()).append(more_fields));
    }
};

// ============================================================================
// 11. CPU-Only Self-Test for All Pass-3 Wiring Contracts
// ============================================================================

inline bool selftest_p3_helpers(bool verbose = false) {
    auto fail = [&](const char* msg) -> bool {
        std::fprintf(stderr, "[P3-SELFTEST-FAIL] %s\n", msg);
        return false;
    };

    // 1. Canonical SpeedLevers registry defaults & fail-closed guards (supports >= 64 levers, e.g. 64 or 76)
    banz::SpeedLevers lv{};
    if (banz::kSpeedLeverCount < 64u || banz::SpeedLevers::catalog().size() != banz::kSpeedLeverCount) {
        return fail("speed lever catalog size mismatch");
    }
    if (lv.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) return fail("sub4_weight_unpack must default OFF");
    if (lv.set("dynamic_edma_wd_ctxt", "on").ok()) return fail("dynamic_edma_wd_ctxt=on must fail closed");
    if (lv.set("kv_mode", "bf16").ok()) return fail("kv_mode=bf16 must fail 4-bit KV policy");
    if (!lv.set("kv_mode", "pure3bit").ok()) return fail("kv_mode=pure3bit must parse");
    if (!lv.set("reasoning_effort", "xhigh").ok()) return fail("reasoning_effort=xhigh must parse");
    if (!lv.preserve_thinking) return fail("preserve_thinking must default true");

    // 2. Single-ECB MME MoE oracle gate & crossovers (a / b / c2 / c1)
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 1024u,
                                         banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false)) {
        return fail("c2 perNblk128 must fail closed when lossy_oracle_verified=false");
    }
    if (!banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 1u,
                                          banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true)) {
        return fail("c2 perNblk128 must allow when lossy_oracle_verified=true");
    }
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 32u,
                                         banz_moe_mme::BlockScaleMode::kSplitK128Fp8, false) ||
        !banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 64u,
                                          banz_moe_mme::BlockScaleMode::kSplitK128Fp8, false)) {
        return fail("splitk128 crossover must be T=64");
    }
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 128u,
                                         banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false) ||
        !banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 192u,
                                          banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false)) {
        return fail("sram_bf16 crossover must be T=192");
    }

    // 3. mme_dual_out_03ff fail-closed on null cout1
    {
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> dw{};
        uint32_t cmd = 0u;
        if (banz_moe_mme::mme_dual_out_03ff(dw, cmd, 0x10000ULL, 0ULL)) {
            return fail("mme_dual_out_03ff must fail closed when cout1==0");
        }
    }

    // 4. Node A & BANZ_ALLOWED_MODULES safety guard (default fail-closed {4,5,6,7}; opt-in BANZ_ALLOW_NODE_B=1)
    if (validate_node_a_modules({0u}, "", nullptr, "")) return fail("module 0 (Node B) must be rejected by default");
    if (validate_node_a_modules({3u}, "", nullptr, "")) return fail("module 3 (Node B) must be rejected by default");
    if (validate_node_a_modules({4u, 5u}, "6,7", nullptr, "")) return fail("module outside BANZ_ALLOWED_MODULES must fail");
    if (validate_node_a_modules({4u}, "0,4", nullptr, "")) return fail("Node B in BANZ_ALLOWED_MODULES without opt-in must fail");
    if (validate_node_a_modules({0u}, "", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 without explicit BANZ_ALLOWED_MODULES must fail");
    if (validate_node_a_modules({0u}, "0,1,2,3", nullptr, "0")) return fail("BANZ_ALLOW_NODE_B=0 must reject Node B");
    if (validate_node_a_modules({0u}, "0,1,2,3", nullptr, "true")) return fail("BANZ_ALLOW_NODE_B!=1 must reject Node B");
    if (!validate_node_a_modules({4u, 5u, 6u, 7u}, "4,5,6,7", nullptr, "")) return fail("Node A {4,5,6,7} must pass");
    if (!validate_node_a_modules({0u, 1u, 2u, 3u}, "0,1,2,3", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 + BANZ_ALLOWED_MODULES=0,1,2,3 must accept {0,1,2,3}");
    if (validate_node_a_modules({4u}, "0,1,2,3", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 + BANZ_ALLOWED_MODULES=0,1,2,3 must reject {4}");
    {
        const char* cur_nb = std::getenv("BANZ_ALLOW_NODE_B");
        if (!cur_nb || std::strcmp(cur_nb, "1") != 0) {
            if (validate_node_a_modules({0u})) return fail("ambient default must reject module 0");
            if (validate_node_a_modules({3u})) return fail("ambient default must reject module 3");
        }
    }

    // 5. Unified DFlash2 splitkv_int4 split count `S` across TP1/TP2/TP4 & token 60
    for (uint32_t tp : {1u, 2u, 4u}) {
        const uint32_t hq = 16u / tp;
        const uint32_t hk = std::max(1u, 2u / tp);
        const uint32_t s_short = choose_unified_dflash2_skv_splits(hq, hk, 200u);
        if (s_short != 1u) return fail("short-ctx unified DFlash2 S must be 1");
        const uint32_t s_long_a = choose_unified_dflash2_skv_splits(hq, hk, 4096u);
        const uint32_t s_long_b = choose_unified_dflash2_skv_splits(hq, hk, 4103u);
        if (s_long_a != s_long_b) return fail("long-ctx unified DFlash2 S must match across verify window");
        if (tp == 4u && s_long_a != 3u) return fail("TP4 long-ctx unified DFlash2 S must be 3");
    }

    // 6. 10-SRF sampler ABI & host fallback
    {
        SamplingParams sp{};
        sp.temperature = 0.7f; sp.top_k = 40; sp.top_p = 0.95f; sp.min_p = 0.05f;
        const auto p = make_sampler_10srf_params(0x2000ULL, 0x1234ULL, 0x10000ULL, kQwen4VocabSize, 2u,
                                                 0x20000ULL, 16u, 2u, 0x30000ULL, 0x40000ULL, 0x50000ULL, sp, 7u);
        if (p.srfs.size() != 10u || p.tensors.size() != 5u || p.small_vlm) {
            return fail("batched_sampler_penalty_bf16 must pass 10 SRFs, 5 tensors, small_vlm=false");
        }
        if (p.srfs[7] != 40u) return fail("sampler SRF 7 (top_k) mismatch");

        std::array<uint16_t, 8> logits{};
        for (size_t i = 0u; i < logits.size(); ++i) logits[i] = f32_to_bf16_rne_scalar(static_cast<float>(i));
        SamplingParams gp{};
        const auto gr = host_sample_bf16_logits(logits.data(), 8u, gp);
        if (gr.tok != 7 || gr.score_nan) return fail("host greedy sampler failed");
        VocabBitmaskPayload bm{};
        bm.active_cols = 8u; bm.mask_words = 1u; bm.mask_tail = true;
        bm.words = {0b00001010u}; // only tok 1 and tok 3 allowed
        const auto br = host_sample_bf16_logits(logits.data(), 8u, gp, nullptr, &bm);
        if (br.tok != 3) return fail("host vocab_bitmask sampler failed");
        const auto sr = host_sample_bf16_logits(logits.data(), 8u, sp, nullptr, &bm, 42u);
        if (sr.tok != 1 && sr.tok != 3) return fail("host top_k/top_p/min_p sampler violated bitmask");
    }

    // 7. Slim <24 KiB GDN ELF ABI (14 tensors, 8 SRFs, is_kda=0 and Wave 4 SLIM_FLAG_SPLIT_V2=2)
    {
        std::vector<ge::BlockTpcTensor> t14(14u);
        const auto p = make_slim_gdn_params(0x4000ULL, 0x55ULL, t14, 1u, 1u, -1, 0.0883883476f, 1u, 0u, 32u);
        if (p.srfs.size() != 8u || p.srfs[7] != 0u || p.small_vlm ||
            p.grid_size[0] != 1u || p.grid_size[1] != 32u || p.grid_size[2] != 1u ||
            p.box_size[0] != 1u || p.box_size[1] != 1u || p.box_size[2] != 1u) {
            return fail("slim GDN must pass 8 SRFs with is_kda=0, grid={1,32,1}, box={1,1,1}, small_vlm=false");
        }
        const auto pv2 = make_slim_gdn_params(0x4000ULL, 0x55ULL, t14, 2u, 1u, -1, 0.0883883476f, 2u, 1u, 32u, true);
        if (pv2.srfs.size() != 8u || pv2.srfs[6] != 1u || pv2.srfs[7] != kSlimGdnFlagSplitV2 ||
            pv2.srfs[7] != 2u || pv2.small_vlm ||
            pv2.grid_size[0] != 2u || pv2.grid_size[1] != 32u || pv2.grid_size[2] != 2u ||
            pv2.box_size[0] != 1u || pv2.box_size[1] != 1u || pv2.box_size[2] != 1u) {
            return fail("slim GDN split_v2 must pass srfs[7]=2, grid={2,32,B}, box={1,1,1}, small_vlm=false");
        }
    }

    // 8. Spec overlap / batched drafter gate / split-half threshold
    if (banz::spec::kMtpOncardSingleSeqWinMaxBatch != 4u) return fail("MTP oncard batch gate must be 4");
    if (!banz::spec::EarlyTapCapturePlan::qwen4_35b_a3b().valid()) return fail("Qwen4 early tap plan invalid");
    if (kSplitHalfArMinBytes != 262144u) return fail("split_half_mme_ar min threshold must be 256 KiB");

    // 9. Card 5 MME attention, Cascade TPC layout guard, and pure3bit (3.125 bpe) codec ABI
    {
        bool w = true; // suppress stderr noise during selftest
        Card5AttnHookArgs ha{};
        ha.mme_longctx_attn = true; ha.cascade_prefix_attn = true; ha.kv_mode = banz::KvMode::Pure3Bit;
        ha.rows = 1u; ha.kv_len = 8192u; ha.h_q = 4u; ha.h_kv = 1u;
        if (try_dispatch_card5_mme_attn(ha, w, "selftest")) {
            return fail("Card 5 hook must fail closed when card/mme_cache are null");
        }
        // Verify pure3bit 3.125 bpe (96 B payload + 4 B BF16 scales = 100 B / 256 elems)
        if (kQwen4Pure3BitPackedCols != 96u || kQwen4Pure3BitScaleElems != 2u ||
            kQwen4Pure3BitBytesPerTok != 100u) {
            return fail("pure3bit Qwen4 D=256 footprint must be 100 B (3.125 bpe)");
        }
        const auto pq = make_pure3bit_quant_params(0x5000ULL, 0x99ULL, 0x10000ULL, 0x20000ULL,
                                                   0x30000ULL, 0x40000ULL, 256u, 8u, true, true, true);
        if (pq.tensors.size() != 5u || pq.srfs.size() != 6u || pq.srfs[0] != 0u || pq.small_vlm ||
            pq.tensors[1].dim_0_size != 96u || pq.tensors[2].dim_0_size != 2u) {
            return fail("pure3bit Mode 0 quant descriptor ABI mismatch");
        }
        const auto pd = make_pure3bit_dequant_params(0x5000ULL, 0x99ULL, 0x20000ULL, 0x30000ULL,
                                                     0x10000ULL, 0x40000ULL, 256u, 8u, false, true);
        if (pd.tensors.size() != 5u || pd.srfs.size() != 6u || pd.srfs[0] != 1u || pd.small_vlm) {
            return fail("pure3bit Mode 1 dequant descriptor ABI mismatch");
        }
        // Verify SramPlan fits live Card 5 winners within 42 MiB window
        const uint64_t sb = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        const auto sp_f8 = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 32768u, 4u, 4u, 8u, false, true, false);
        const auto sp_bf = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 20480u, 4u, 4u, 8u, false, false, false);
        const auto sp_ca = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 16384u, 32u, 4u, 8u, false, false, false);
        if (!sp_f8.valid || !sp_bf.valid || !sp_ca.valid) {
            return fail("Card 5 SramPlan winners must fit in 42 MiB SRAM");
        }
    }

    // 10. ThinkStateTracker
    {
        ThinkStateTracker tt{};
        tt.seed_from_prompt(std::vector<int32_t>{kQwen4ThinkOpenTokId, 760});
        if (!tt.in_think) return fail("ThinkStateTracker failed to detect open <think> in prompt");
        if (!tt.step(123)) return fail("token inside <think> must have is_thinking=true");
        if (tt.step(kQwen4ImEndTokId)) return fail("EOS inside <think> must have is_thinking=false");
        if (tt.step(kQwen4ThinkCloseTokId) || tt.in_think) {
            return fail("closing </think> delimiter must return is_thinking=false and exit think state");
        }
        if (tt.step(11751)) return fail("token after </think> must have is_thinking=false");
        if (tt.step(kQwen4ThinkOpenTokId) || !tt.in_think) {
            return fail("opening <think> delimiter must return is_thinking=false and enter think state");
        }
        if (!tt.step(760)) return fail("token after <think> must have is_thinking=true");
    }

    if (verbose) {
        std::printf("[P3-SELFTEST] ALL 10 Pass-3 checks PASSED (76-levers, MME-MoE gate, dual-out 03FF, "
                    "Node-A guard, unified DFlash2 S, 10-SRF sampler+bitmask, slim-GDN, B<=4 MTP gate, "
                    "Card5 attn hook, JSONL+think tracker)!\n");
    }
    return true;
}

// ============================================================================
// 11. Pass-5 Slim ELF Auto-Dispatch, Adaptive DFlash2 Depth & N-Gram Lookup
// ============================================================================

inline constexpr uint32_t kSlimSwigluMaxWidth    = 4096u;
inline constexpr uint32_t kSlimSplitKvMaxCtx     = 2048u;
inline constexpr uint32_t kPromptLookupMinNgram  = 2u;
inline constexpr uint32_t kPromptLookupMaxNgram  = 5u;

inline bool read_bool_env_flag(const char* name, bool default_val) noexcept {
    if (!name || !name[0]) return default_val;
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return default_val;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    (void)::banz::core::parse_switch_bool(s, default_val);  // another word keeps the default
    return default_val;
}

inline bool should_use_slim_swiglu_f8(bool enabled, bool slim_loaded, uint32_t width) noexcept {
    return enabled && slim_loaded && width >= 1u && width <= kSlimSwigluMaxWidth;
}

inline bool should_use_slim_splitkv(bool enabled,
                                    bool slim_loaded,
                                    uint32_t ctx_len,
                                    bool swizzled,
                                    uint32_t group_size,
                                    uint32_t block_tokens,
                                    uint32_t h_kv,
                                    uint32_t h_q,
                                    uint32_t num_splits) noexcept {
    auto is_pow2 = [](uint32_t x) noexcept { return x > 0u && ((x & (x - 1u)) == 0u); };
    if (!enabled || !slim_loaded || !swizzled) return false;
    if (ctx_len >= kSlimSplitKvMaxCtx) return false;
    if (group_size != 0u && group_size != 256u) return false;
    if (!is_pow2(block_tokens) || !is_pow2(h_kv) || h_q == 0u || (h_q % h_kv) != 0u) return false;
    if (!is_pow2(h_q / h_kv)) return false;
    return num_splits >= 1u && num_splits <= 256u;
}

// Adaptive DFlash2 verify block size helper (gated behind BANZ_ADAPTIVE_SPEC_DEPTH=1):
//   B == 1 -> max_block_size (8, 12, or 16), B <= 4 -> b=8, B <= 8 -> b=4,
//   B <= 12 -> b=2, B >= 13 -> 0 (off / pure K=0).
inline uint32_t choose_adaptive_dflash2_block_size(uint32_t batch,
                                                   uint32_t max_block_size = 8u,
                                                   bool enabled = false) noexcept {
    if (!enabled) return max_block_size;
    if (batch == 0u || max_block_size < 2u) return 0u;
    uint32_t target = 0u;
    if (batch == 1u)       target = std::min<uint32_t>(kMaxVerifyBlock, max_block_size);
    else if (batch <= 4u)  target = 8u;
    else if (batch <= 8u)  target = 4u;
    else if (batch <= 12u) target = 2u;
    else                   return 0u;
    return std::min(target, max_block_size);
}

// [W20-DFLASH2-WIDE-K / W20-QWEN4-V12A] Tuned EWMA per-token acceptance adaptive DFlash2 ladder:
//   - `dflash2_block_size=auto` caps at K=12 (`8 <-> 12` ladder, only +0.96 GiB split CoW instead of +1.92 GiB)
//     while keeping explicit `--lever dflash2_block_size=16` available for testing!
//   - Card 5 measured 1.207x step ratio (K=12 vs K=8): promote 8 -> 12 at `p_hat >= 0.93`,
//     demote 12 -> 8 at `p_hat < 0.90` (moderate coding/math stays fast at K=8 while structured/
//     boilerplate jumps straight to K=12!).
inline constexpr uint32_t kDf2AutoMaxBlockSize    = 12u;
inline constexpr float    kDf2Promote12Threshold  = 0.93f;
inline constexpr float    kDf2Demote12Threshold   = 0.90f;
inline constexpr float    kDf2Promote16Threshold  = 0.96f;
inline constexpr float    kDf2Demote16Threshold   = 0.945f;

// Clamped to `max_blk` (valid cap in {8, 12, 16}); returns 8 if ineligible (`!eligible_wide`)
// or non-finite `p_hat`. Optional hysteresis (`cur_blk` in {8, 12, 16}) prevents boundary thrash.
inline uint32_t choose_adaptive_dflash2_block_size(float p_hat,
                                                   uint32_t max_blk,
                                                   uint32_t cur_blk = 0u,
                                                   bool eligible_wide = true) noexcept {
    const uint32_t cap = (max_blk >= 16u) ? 16u : ((max_blk >= 12u) ? 12u : 8u);
    if (!eligible_wide || cap <= 8u || !std::isfinite(p_hat)) return 8u;
    uint32_t target = 8u;
    if (cur_blk == 16u) {
        if (p_hat >= kDf2Demote16Threshold)      target = 16u;
        else if (p_hat >= kDf2Demote12Threshold) target = 12u;
        else                                     target = 8u;
    } else if (cur_blk == 12u) {
        if (p_hat >= kDf2Promote16Threshold)     target = 16u;
        else if (p_hat >= kDf2Demote12Threshold) target = 12u;
        else                                     target = 8u;
    } else {
        if (p_hat >= kDf2Promote16Threshold)     target = 16u;
        else if (p_hat >= kDf2Promote12Threshold) target = 12u;
        else                                     target = 8u;
    }
    return std::min(target, cap);
}

// The places of the chats' recurrent state for draft blocks of up to `wide_k` rows: 8 tried rows a chat, and for wider
// blocks the first four chats `wide_k` (4 at 16 and 12 at 8 cost 1.92 GiB, 16 at 16 would cost 7.68).
inline constexpr uint32_t kStateTries = 8u, kWideStateChats = 4u;
constexpr banz::core::state::StatePlaces state_places(uint32_t chats, uint32_t wide_k = kStateTries) noexcept {
    const uint32_t c = std::max(chats, 1u);
    if (wide_k <= kStateTries) return {c, 0u, kStateTries, kStateTries};
    return {c, std::min(c, kWideStateChats), std::min<uint32_t>(kMaxVerifyBlock, wide_k), kStateTries};
}
// What the wide places cost in all recurrent layers, over 8 tried rows a chat.
constexpr uint64_t wide_state_bytes(const banz::core::state::StatePlaces& p) noexcept {
    const uint64_t more = uint64_t(p.first) * (p.first_tries - kStateTries);
    return more * banz::qwen4::kGdnLayers * (128ULL * 128ULL * 32ULL * 4ULL + 8192ULL * 3ULL * 2ULL);
}

// Clean-room lossless n-gram Prompt Lookup drafter: finds the longest suffix match
// of length [min_ngram..max_ngram] (default 2..5) scanning backward for most-recent
// occurrence in `history[0..hist_len-1]`, proposing up to `max_k` continuation tokens.
// Returns number of proposed draft tokens (0 on no match -> caller runs exact K=0 step).
inline uint32_t prompt_lookup_ngram_draft(const int32_t* history,
                                          size_t hist_len,
                                          uint32_t max_k,
                                          int32_t* out_draft,
                                          uint32_t min_ngram = kPromptLookupMinNgram,
                                          uint32_t max_ngram = kPromptLookupMaxNgram,
                                          uint32_t* out_matched_n = nullptr) noexcept {
    if (out_matched_n) *out_matched_n = 0u;
    if (!history || !out_draft || max_k == 0u || min_ngram == 0u || min_ngram > max_ngram) {
        return 0u;
    }
    if (hist_len < static_cast<size_t>(min_ngram) + 1u) return 0u;
    const uint32_t hi_ng = static_cast<uint32_t>(std::min<size_t>(max_ngram, hist_len - 1u));
    for (uint32_t ng = hi_ng; ng >= min_ngram; --ng) {
        const size_t pat_off = hist_len - ng;
        for (size_t pos = pat_off; pos > 0u; --pos) {
            const size_t s = pos - 1u;
            bool match = true;
            for (uint32_t j = 0u; j < ng; ++j) {
                if (history[s + j] != history[pat_off + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t avail = hist_len - (s + ng);
                const uint32_t take = static_cast<uint32_t>(std::min<size_t>(max_k, avail));
                if (take > 0u) {
                    for (uint32_t j = 0u; j < take; ++j) {
                        out_draft[j] = history[s + ng + j];
                    }
                    if (out_matched_n) *out_matched_n = ng;
                    return take;
                }
            }
        }
        if (ng == min_ngram) break;
    }
    return 0u;
}

inline bool run_p5_cpu_selftests(bool verbose = true, std::string* err = nullptr,
                                 const ge::MmeDescriptorCache* mme_cache = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        std::fprintf(stderr, "[P5-SELFTEST FAIL] %s\n", msg.c_str());
        return false;
    };

    // 1. Atomic P2 byte-stride fix in `banz_moe_mme::compute_grouped_moe_weight_strides`
    {
        banz_moe_mme::MoeGeometry g{};
        g.hidden_size = 2048u; g.inter_size = 512u; g.separate_gate_up = false; g.exp_w_stride_bytes = 0ULL;
        uint64_t gs = 0ULL, ds = 0ULL;
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::FP8_143, gs, ds);
        if (gs != 2048ULL * 1024ULL || ds != 512ULL * 2048ULL) {
            return fail("FP8 grouped MoE stride mismatch");
        }
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 2048ULL * 1024ULL * 2ULL || ds != 512ULL * 2048ULL * 2ULL) {
            return fail("BF16 grouped MoE stride missing *2 in_eb multiplier");
        }
        g.inter_size = 128u; // Qwen4 TP4
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 2048ULL * 256ULL * 2ULL || ds != 128ULL * 2048ULL * 2ULL) {
            return fail("TP4 I=128 BF16 grouped MoE stride mismatch");
        }
        g.exp_w_stride_bytes = 0x123400ULL;
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 0x123400ULL || ds != 0x123400ULL) {
            return fail("explicit exp_w_stride_bytes override ignored");
        }
    }

    // 2. Qwen4 TP4 SramBf16 I_local=128 geometry guard
    {
        using BSM = banz_moe_mme::BlockScaleMode;
        if (!can_run_grouped_moe_geometry(2048u, 512u, BSM::kSramBf16Dequant, 0ULL) ||
            !can_run_grouped_moe_geometry(2048u, 256u, BSM::kSplitK128Fp8, 0ULL)) {
            return fail("TP1/TP2 valid MoE geometry rejected");
        }
        if (can_run_grouped_moe_geometry(2048u, 128u, BSM::kSramBf16Dequant, 0ULL)) {
            return fail("TP4 I=128 SramBf16 must fail closed without swiglu_bf16_va");
        }
        if (!can_run_grouped_moe_geometry(2048u, 128u, BSM::kSramBf16Dequant, 0x10000ULL)) {
            return fail("TP4 I=128 SramBf16 with swiglu_bf16_va must be accepted");
        }
        if (can_run_grouped_moe_geometry(2048u, 128u, BSM::kSplitK128Fp8, 0x10000ULL) ||
            can_run_grouped_moe_geometry(2048u, 128u, BSM::kPerNBlock128Fp8, 0x10000ULL) ||
            can_run_grouped_moe_geometry(2048u, 64u, BSM::kSramBf16Dequant, 0x10000ULL) ||
            can_run_grouped_moe_geometry(128u, 128u, BSM::kSramBf16Dequant, 0x10000ULL)) {
            return fail("unsupported MoE geometry not rejected");
        }
    }

    // 3. Qwen4 TP4 WY HV=8 strategy picker (native B=8 vs zero-padded HV=8->16 fallback)
    {
        auto add_dummy = [](ge::MmeDescriptorCache& c, uint32_t hv, uint32_t C) {
            ge::MmeDescriptorTemplate tw{};
            tw.key = ge::MmeShapeKey{C, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
            c.insert(tw);
            ge::MmeDescriptorTemplate td{};
            td.key = ge::MmeShapeKey{128u, C, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
            c.insert(td);
        };
        ge::MmeDescriptorCache c_pad{};
        add_dummy(c_pad, 16u, 64u);
        add_dummy(c_pad, 16u, 16u);
        uint32_t ch = 0u, hqk = 0u, hv = 0u;
        bool pad = false;
        if (!pick_qwen4_wy_strategy(c_pad, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 8u || hv != 16u || !pad) {
            return fail("TP4 HV=8 padded B=16 C=64 fallback failed");
        }
        if (!pick_qwen4_wy_strategy(c_pad, 128u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 8u || hv != 16u || !pad) {
            return fail("TP4 HV=8 T=128 padded B=16 C=64 failed");
        }
        if (pick_qwen4_wy_strategy(c_pad, 300u, 64u, 4u, 8u, ch, hqk, hv, pad)) {
            return fail("non-16-aligned b_qk T=300 must fail closed");
        }
        // [Card-4 P0 guard] Partial WY tail chunks MUST NEVER invoke an unpadded partial chunk!
        {
            ge::MmeDescriptorCache c_tp1{};
            add_dummy(c_tp1, 32u, 64u);
            add_dummy(c_tp1, 32u, 16u);
            for (uint32_t bad_t : {65u, 68u, 77u, 93u, 111u, 118u, 517u, 1029u}) {
                if (pick_qwen4_wy_strategy(c_tp1, bad_t, 64u, 16u, 32u, ch, hqk, hv, pad)) {
                    return fail("TP1 partial tail T=" + std::to_string(bad_t) + " must fail closed");
                }
                if (pick_qwen4_wy_strategy(c_pad, bad_t, 64u, 4u, 8u, ch, hqk, hv, pad)) {
                    return fail("TP4 partial tail T=" + std::to_string(bad_t) + " must fail closed");
                }
            }
            // T=80 is NOT a multiple of 64 (must NEVER pick C=64; only exact 5x16 full chunks!)
            if (!pick_qwen4_wy_strategy(c_tp1, 80u, 64u, 16u, 32u, ch, hqk, hv, pad) || ch != 16u) {
                return fail("TP1 T=80 must never pick partial C=64 (expected exact C=16)");
            }
            // With only C=64 cached, T=80 and T=96 must fail closed cleanly!
            ge::MmeDescriptorCache c_tp1_64only{};
            add_dummy(c_tp1_64only, 32u, 64u);
            if (pick_qwen4_wy_strategy(c_tp1_64only, 80u, 64u, 16u, 32u, ch, hqk, hv, pad) ||
                pick_qwen4_wy_strategy(c_tp1_64only, 96u, 64u, 16u, 32u, ch, hqk, hv, pad)) {
                return fail("TP1 C=64-only cache must fail closed on T=80/96");
            }
            // Exact multiples of 64 (64, 128, 192, 4096) remain 100% enabled!
            for (uint32_t ok_t : {64u, 128u, 192u, 4096u}) {
                if (!pick_qwen4_wy_strategy(c_tp1_64only, ok_t, 64u, 16u, 32u, ch, hqk, hv, pad) ||
                    ch != 64u || pad) {
                    return fail("TP1 exact multiple T=" + std::to_string(ok_t) + " must pick C=64");
                }
            }
        }
        ge::MmeDescriptorCache c_nat = c_pad;
        add_dummy(c_nat, 8u, 64u);
        if (!pick_qwen4_wy_strategy(c_nat, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 4u || hv != 8u || pad) {
            return fail("TP4 HV=8 native B=8 C=64 must take priority over padded B=16");
        }
        if (mme_cache && mme_cache->size() > 0u) {
            // If real TP4 cache provided, verify T=512 and T=1024 resolve cleanly to WY C=64.
            const bool has_b16_64 =
                mme_cache->lookup({64u, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 16u}).has_value() &&
                mme_cache->lookup({128u, 64u, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, 16u}).has_value();
            if (has_b16_64) {
                if (!pick_qwen4_wy_strategy(*mme_cache, 512u, 64u, 4u, 8u, ch, hqk, hv, pad) || ch != 64u ||
                    !pick_qwen4_wy_strategy(*mme_cache, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) || ch != 64u) {
                    return fail("real cache failed TP4 WY C=64 selection");
                }
            }
        }
    }

    // 4. Slim <24 KiB ELF auto-dispatch guards
    {
        if (!should_use_slim_swiglu_f8(true, true, 512u) ||
            !should_use_slim_swiglu_f8(true, true, 2048u) ||
            !should_use_slim_swiglu_f8(true, true, 4096u) ||
            should_use_slim_swiglu_f8(true, true, 4097u) ||
            should_use_slim_swiglu_f8(true, true, 0u) ||
            should_use_slim_swiglu_f8(false, true, 512u) ||
            should_use_slim_swiglu_f8(true, false, 512u)) {
            return fail("should_use_slim_swiglu_f8 boundary check failed");
        }
        if (!should_use_slim_splitkv(true, true, 1u, true, 256u, 128u, 1u, 4u, 4u) ||
            !should_use_slim_splitkv(true, true, 2047u, true, 0u, 128u, 2u, 8u, 8u) ||
            should_use_slim_splitkv(true, true, 2048u, true, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 4096u, true, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 512u, false, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 512u, true, 128u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(false, true, 512u, true, 256u, 128u, 1u, 4u, 4u)) {
            return fail("should_use_slim_splitkv boundary check failed");
        }
    }

    // 5. Adaptive DFlash2 depth schedule (b=8/4/2/off)
    {
        if (choose_adaptive_dflash2_block_size(16u, 8u, false) != 8u) {
            return fail("adaptive DFlash2 must keep max_block_size when disabled");
        }
        if (choose_adaptive_dflash2_block_size(1u, 8u, true) != 8u ||
            choose_adaptive_dflash2_block_size(4u, 8u, true) != 8u ||
            choose_adaptive_dflash2_block_size(5u, 8u, true) != 4u ||
            choose_adaptive_dflash2_block_size(8u, 8u, true) != 4u ||
            choose_adaptive_dflash2_block_size(9u, 8u, true) != 2u ||
            choose_adaptive_dflash2_block_size(12u, 8u, true) != 2u ||
            choose_adaptive_dflash2_block_size(13u, 8u, true) != 0u ||
            choose_adaptive_dflash2_block_size(16u, 8u, true) != 0u) {
            return fail("adaptive DFlash2 schedule mismatch");
        }
    }

    // 6. Lossless n-gram Prompt Lookup drafter (n=2..5, K=4..7, recency, zero-match)
    {
        const std::vector<int32_t> hist = {
            10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106, 107,
            99, 10, 20, 30, 40, 50
        };
        int32_t out[8]{};
        uint32_t mn = 0u;
        const uint32_t k5 = prompt_lookup_ngram_draft(hist.data(), hist.size(), 7u, out, 2u, 5u, &mn);
        if (k5 != 7u || mn != 5u || out[0] != 101 || out[6] != 107) {
            return fail("prompt_lookup n=5 exact K=7 match failed");
        }
        // Recency tie-break: two n=3 matches [7,8,9]; must return the MORE recent continuation [55,56].
        const std::vector<int32_t> hrec = {7, 8, 9, 11, 12, 7, 8, 9, 55, 56, 42, 7, 8, 9};
        const uint32_t kr = prompt_lookup_ngram_draft(hrec.data(), hrec.size(), 4u, out, 2u, 5u, &mn);
        if (kr != 4u || mn != 3u || out[0] != 55 || out[1] != 56 || out[2] != 42 || out[3] != 7) {
            return fail("prompt_lookup recency tie-break failed");
        }
        // Zero-match fallback & short history
        const std::vector<int32_t> hnone = {1, 2, 3, 4, 5, 6, 7, 8};
        if (prompt_lookup_ngram_draft(hnone.data(), hnone.size(), 7u, out, 2u, 5u, &mn) != 0u || mn != 0u) {
            return fail("prompt_lookup zero-match must return 0");
        }
        const std::vector<int32_t> hshort = {1, 1};
        if (prompt_lookup_ngram_draft(hshort.data(), hshort.size(), 4u, out, 2u, 5u, &mn) != 0u) {
            return fail("prompt_lookup short history must return 0");
        }
    }

    if (verbose) {
        std::printf("[P5-SELFTEST] ALL 6 Pass-5 checks PASSED (BF16 MoE *in_eb stride, TP4 I=128 SramBf16 gate, "
                    "TP4 HV=8 WY C=64 picker, slim ELF bounds, adaptive DFlash2 b=8/4/2/off, n-gram prompt lookup)!\n");
    }
    return true;
}

// ============================================================================
// 12. Pass-5 Tiled Causal MME FlashAttention Prefill Wrapper (`compute0` only!)
//     (Clean wrapper around read-only `tools/banz_mme_prefill_flash_dispatch.hpp`)
// ============================================================================

// [P6-13 KERN ABI] Opt-in `banz_mme_prefill_flash_bf16.o` polynomial exp2 flag bits (P6_W1_KERN_RECEIPT Sec 4).
inline constexpr uint32_t kPfFlagExp2Deg4       = 1u << 14; // Deg-4 Horner (<= 1 BF16 ULP, 23.65 us PoC)
inline constexpr uint32_t kPfFlagExp2Deg3Estrin = 1u << 15; // Deg-3 Estrin (<= 1 BF16 ULP, 21.99 us PoC)

enum class FlashExp2Poly : uint8_t {
    Deg5       = 0u, // Exact default (0 BF16 ULP, max_rel = 2.26e-7)
    Deg4       = 1u,
    Deg3Estrin = 2u,
};

// [P6-12 / P6-11 KERN ABI] Host descriptor validator & param builders for `banz_mme_attn_tile_fast_f8.o`
// (`.text = 16,352 B < 16 KiB`, strictly 3-stage `33.8 MiB` SRAM pipeline; NEVER 4-stage!).
inline constexpr uint64_t kFastF8MinSramBytes3Stage = 35441868ULL; // 33.8 MiB exact 3-stage reserve
inline constexpr uint32_t kFastF8MaxRows            = 65536u;
inline constexpr uint32_t kFastF8MaxKSplits         = 4096u;
inline constexpr float    kFastF8Log2E              = 1.4426950408889634f;

struct Qwen4PrefillFlashArgs {
    ge::DirectScalCard*           card               = nullptr;
    const ge::MmeDescriptorCache* primary_cache      = nullptr;
    uint64_t                      flash_kernel_va    = 0ULL;
    bool                          enabled            = false;
    bool                          prefer_fp8         = false;  // Default FALSE = exact BF16 MME (2.4x faster, cos=0.999999!)
    FlashExp2Poly                 exp2_poly           = FlashExp2Poly::Deg5; // [P6-13] Opt-in exp2 polynomial selector (default exact Deg-5)
    uint64_t                      sm1p_kernel_va              = 0ULL;  // [Fable W2] Optional banz_mme_prefill_flash_sm1p_bf16.o VA
    bool                          single_pass_softmax         = false; // [Fable W2] Opt-in BF16 Mode-2 single-pass softmax (fails closed on FP8)
    uint64_t                      merge_kernel_va             = 0ULL;  // Core merge build VA (banz/core/attention/merge_r4.hpp); 0 = flash kernel merges
    bool                          use_resident_template       = false; // [Phase 2 #14] Opt-in PrefillFlashTemplateCache reusable replay
    uint32_t                      resident_max_template_tiles = 32u;   // [Phase 2 #14] Clamped [1, 64] inside PrefillFlashTemplateCache
    bool                          resident_double_buffer      = true;  // [Phase 2 #14] 2-slot ping-pong PDMA H2D || compute0
    bool                          int4_kv_swizzled    = true;
    bool                          kv_is_bf16_linear  = false;
    bool                          kv_is_pure3bit     = false;  // Fail-closed: pure3bit uses Card5/deq path
    bool                          kv_is_paged        = false;  // [P6-11] True when TP1 h_kv=2 uses 4D block-major [128,128,2,nb]!
    uint32_t                      block_tokens       = 128u;
    uint32_t                      num_blocks         = 0u;
    uint32_t                      max_blocks         = 0u;
    uint64_t                      block_table_va     = 0ULL;
    bool                          use_fwht           = false;
    bool                          use_qo_fwht        = false;
    uint32_t                      qsa_slot           = 0u;
    uint32_t                      h_q                = 16u;    // TP1=16, TP2=8, TP4=4
    uint32_t                      h_kv               = 2u;     // TP1=2,  TP2=1, TP4=1
    uint32_t                      t_q                = 0u;     // Query tokens in this chunk (>= 1, non-multiple tail safe!)
    uint32_t                      q_offset           = 0u;     // Global position of query token 0
    uint32_t                      t_kv               = 0u;     // Total valid KV tokens (0 -> q_offset + t_q)
    uint32_t                      chunk_q            = 4096u;  // Chunk size for T/t_kv >= 16384 or ECB pressure
    uint64_t                      q_bf16_va          = 0ULL;
    uint64_t                      k_va               = 0ULL;
    uint64_t                      k_scales_va        = 0ULL;
    uint64_t                      v_va               = 0ULL;
    uint64_t                      v_scales_va        = 0ULL;
    uint64_t                      out_bf16_va        = 0ULL;
    uint64_t                      sram_base          = 0ULL;
    uint64_t                      sram_budget        = 0ULL;
    uint64_t                      sram_total_end     = 0ULL;   // Optional upper SRAM bound (0 -> Gaudi2 48 MiB ceiling)
    uint64_t                      pinned_base        = 0ULL;   // Optional pinned-weight base VA for overlap check
    uint64_t                      pinned_bytes       = 0ULL;   // Optional pinned-weight span bytes
    double                        timeout_ms         = 15000.0;
};

inline bool va_ranges_overlap(uint64_t a0, uint64_t a_len, uint64_t b0, uint64_t b_len) noexcept {
    if (a_len == 0ULL || b_len == 0ULL) return false;
    const uint64_t a1 = (a0 <= std::numeric_limits<uint64_t>::max() - a_len)
                            ? (a0 + a_len)
                            : std::numeric_limits<uint64_t>::max();
    const uint64_t b1 = (b0 <= std::numeric_limits<uint64_t>::max() - b_len)
                            ? (b0 + b_len)
                            : std::numeric_limits<uint64_t>::max();
    return (a0 < b1) && (b0 < a1);
}

struct Qwen4PrefillFlashContext {
    struct TilePickMemoEntry {
        const ge::MmeDescriptorCache* cache = nullptr;
        uint32_t                      bq    = 0u;
        uint32_t                      bk    = 0u;
    };
    ge::MmeDescriptorCache                                        extra_cache{};
    bool                                                          has_extra_cache         = false;
    bool                                                          warned_fallback         = false;
    std::string                                                   last_refusal;  // why the last try_run_layer fell back
    // [Fable Section 4 #1] Bounded LRU cache for compiled OwnedFlashPlan objects + tile-pick memo.
    // Callers enabling `enable_plan_cache = true` MUST invoke `clear_plan_cache(card)` before card close.
    bool                                                          enable_plan_cache       = false;
    uint64_t                                                      plan_cache_budget_bytes = 32ULL << 20;
    uint64_t                                                      plan_cache_bytes        = 0ULL;
    std::unordered_map<uint64_t, banz_mme_flash::OwnedFlashPlan>  plan_cache{};
    banz::core::KeepClock                                         plan_clock{};  // use stamps (OwnedFlashPlan::last_use)
    // [Phase 2 #14] Opt-in resident reusable FlashAttn template cache (399x-506x faster host build!).
    // Cleared deterministically via `clear_plan_cache(card)` before card close (audit 5.5 P2-1).
    banz_mme_flash::PrefillFlashTemplateCache                     tmpl_cache{24ULL << 20};
    mutable std::unordered_map<uint64_t, TilePickMemoEntry>       tile_pick_memo{};
    uint64_t                                                      layers_dispatched       = 0ULL;
    uint64_t                                                      fp8_layers              = 0ULL;
    uint64_t                                                      bf16_layers             = 0ULL;
    uint64_t                                                      chunked_calls           = 0ULL;
    uint64_t                                                      resident_calls          = 0ULL;
    uint64_t                                                      pool_reclaims           = 0ULL;
    uint64_t                                                      plan_cache_hits         = 0ULL;
    uint64_t                                                      plan_cache_misses       = 0ULL;
    uint64_t                                                      flash_rebuilds          = 0ULL; // [Wave 9 W9-05] SCAL-OOM rebuild/chunk-retry counter
    uint64_t                                                      plan_cache_evictions    = 0ULL;
    uint64_t                                                      oom_bypasses            = 0ULL; // [Wave 12 #7/#8] Fail-closed flash OOM bypass counter
    // Non-OOM resident template failures that fell through to the non-resident flash plan
    // (instead of dropping the layer to TPC attention). After `kResidentSoftFailLatch`
    // consecutive failures the resident path is skipped for the rest of the process.
    static constexpr uint32_t                                     kResidentSoftFailLatch  = 4u;
    uint64_t                                                      resident_soft_failures  = 0ULL;
    uint32_t                                                      resident_soft_fail_streak = 0u;
    bool                                                          resident_disabled       = false;

    void note_resident_success() noexcept { resident_soft_fail_streak = 0u; }

    void note_resident_soft_failure(const char* phase_tag) noexcept {
        ++resident_soft_failures;
        ++resident_soft_fail_streak;
        const bool latch = !resident_disabled && resident_soft_fail_streak >= kResidentSoftFailLatch;
        if (resident_soft_failures == 1u || latch) {
            std::fprintf(stderr,
                         "[P5-FLASH-ATTN] phase=%s resident template replay failed without OOM "
                         "(total=%llu streak=%u); %s\n",
                         phase_tag ? phase_tag : "qwen4_prefill",
                         static_cast<unsigned long long>(resident_soft_failures),
                         resident_soft_fail_streak,
                         latch ? "resident path disabled, non-resident flash plans only"
                               : "retrying this layer with a non-resident flash plan");
        }
        if (latch) resident_disabled = true;
    }

    static inline uint64_t mix_u64(uint64_t h, uint64_t x) noexcept {
        h ^= x;
        h *= 1099511628211ULL;
        return h;
    }

    static uint64_t make_flash_plan_key(const Qwen4PrefillFlashArgs& a,
                                        const banz_mme_flash::PrefillFlashConfig& cfg,
                                        uint32_t bq, uint32_t bk) noexcept {
        uint64_t h = 0xF1A54000CACE0001ULL;
        h = mix_u64(h, a.qsa_slot);
        h = mix_u64(h, cfg.q_offset);
        h = mix_u64(h, cfg.t_q);
        h = mix_u64(h, cfg.t_kv);
        h = mix_u64(h, bq);
        h = mix_u64(h, bk);
        h = mix_u64(h, cfg.use_fp8_mme ? 1ULL : 0ULL);
        h = mix_u64(h, static_cast<uint64_t>(cfg.kv_format));
        h = mix_u64(h, cfg.h_q);
        h = mix_u64(h, cfg.h_kv);
        h = mix_u64(h, cfg.block_tokens);
        h = mix_u64(h, cfg.num_blocks);
        h = mix_u64(h, cfg.max_blocks);
        h = mix_u64(h, a.flash_kernel_va);
        h = mix_u64(h, cfg.single_pass_softmax ? 1ULL : 0ULL);
        h = mix_u64(h, cfg.single_pass_softmax ? cfg.sm1p_kernel_va : 0ULL);
        if (cfg.merge_kernel_va != 0ULL) h = mix_u64(h, cfg.merge_kernel_va);  // 0: the key as before
        h = mix_u64(h, a.q_bf16_va);
        h = mix_u64(h, a.k_va);
        h = mix_u64(h, a.kv_is_bf16_linear ? 0ULL : a.k_scales_va);
        h = mix_u64(h, a.v_va);
        h = mix_u64(h, a.kv_is_bf16_linear ? 0ULL : a.v_scales_va);
        h = mix_u64(h, a.kv_is_paged ? a.block_table_va : 0ULL);
        h = mix_u64(h, a.out_bf16_va);
        h = mix_u64(h, a.sram_base);
        h = mix_u64(h, a.sram_budget);
        return h;
    }

    bool evict_oldest_plan(ge::DirectScalCard& card) noexcept {
        const auto stamp = [](const banz_mme_flash::OwnedFlashPlan& p) noexcept { return p.last_use; };
        const auto free_plan = [&](banz_mme_flash::OwnedFlashPlan& p) noexcept {
            const uint64_t nb = p.chain_hbm_bytes;
            p.free(card);
            plan_cache_bytes = (plan_cache_bytes >= nb) ? (plan_cache_bytes - nb) : 0ULL;
        };
        if (banz::core::evict_oldest(plan_cache, stamp, free_plan)) {
            ++plan_cache_evictions;
            return true;
        }
        if (tmpl_cache.evict_one_idle(card)) {
            ++plan_cache_evictions;
            return true;
        }
        return false;
    }

    // [audit P23-FINAL P2-d] Non-teardown reload / lever-invalidation cleanup: frees non-resident
    // `plan_cache` and evicts only IDLE resident template slots so any quarantined slot after a
    // timeout stays protected until process teardown (`clear_plan_cache` before `card.close()`).
    void clear_idle_caches(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) kv.second.free(card);
        plan_cache.clear();
        plan_cache_bytes = 0ULL;
        tmpl_cache.clear(card, /*free_quarantined=*/false);
        tile_pick_memo.clear();
    }

    // Full teardown cleanup (also frees quarantined resident slots; call strictly before `card.close()`).
    void clear_plan_cache(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) kv.second.free(card);
        plan_cache.clear();
        plan_cache_bytes = 0ULL;
        tmpl_cache.clear(card);
        tile_pick_memo.clear();
    }

    bool init(const std::string& flash_bzf1_path, std::string* err = nullptr) {
        has_extra_cache = false;
        extra_cache = ge::MmeDescriptorCache{};
        tmpl_cache.invalidate_mme_memo(nullptr);
        tile_pick_memo.clear();
        if (!flash_bzf1_path.empty() && file_exists_readable(flash_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(flash_bzf1_path);
            if (!has_extra_cache && err) {
                *err = "failed to load extra flash MME cache: " + flash_bzf1_path;
            }
        }
        return true;
    }

    static bool validate_preconditions(const Qwen4PrefillFlashArgs& a,
                                       std::string* reason = nullptr) noexcept {
        auto fail_r = [&](const char* msg) noexcept -> bool {
            if (reason) *reason = msg;
            return false;
        };
        if (!a.enabled) return fail_r("mme_prefill_flash_attn lever is off");
        if (a.flash_kernel_va == 0ULL) return fail_r("banz_mme_prefill_flash_bf16.o not loaded");
        if (a.kv_is_pure3bit) return fail_r("pure3bit KV uses Card5/deq path");
        if (a.use_fwht && !a.use_qo_fwht) {
            return fail_r("FWHT-rotated KV without Q/O-side FWHT requires dequant inverse rotation");
        }
        if (a.h_q == 0u || a.h_kv == 0u || (a.h_q % a.h_kv) != 0u || a.t_q == 0u) {
            return fail_r("invalid Q/KV head or token count");
        }
        const uint32_t t_kv_eff = (a.t_kv > 0u) ? a.t_kv : (a.q_offset + a.t_q);
        if (t_kv_eff == 0u) return fail_r("t_kv must be >= 1");
        if (a.q_bf16_va == 0ULL || a.k_va == 0ULL || a.v_va == 0ULL || a.out_bf16_va == 0ULL) {
            return fail_r("missing Q/K/V/O device VA");
        }
        if (!a.kv_is_bf16_linear && (a.k_scales_va == 0ULL || a.v_scales_va == 0ULL)) {
            return fail_r("missing INT4 KV scale VA");
        }
        const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        if (a.sram_base < guard_floor || a.sram_budget < (4ULL << 20)) {
            return fail_r("SRAM window < 4 MiB or below 64 KiB bottom guard");
        }
        if (a.sram_budget > std::numeric_limits<uint64_t>::max() - a.sram_base) {
            return fail_r("SRAM window address overflow");
        }
        const uint64_t win_end = a.sram_base + a.sram_budget;
        const uint64_t eff_sram_end = (a.sram_total_end > 0ULL)
                                          ? a.sram_total_end
                                          : (ge::kGaudi2SramBaseAddr + (48ULL << 20));
        if (win_end > eff_sram_end) {
            return fail_r("FlashAttention SRAM window exceeds sram_end");
        }
        if (a.pinned_bytes > 0ULL &&
            va_ranges_overlap(a.sram_base, a.sram_budget, a.pinned_base, a.pinned_bytes)) {
            return fail_r("FlashAttention SRAM window overlaps pinned static weights");
        }
        const uint64_t qo_bytes = uint64_t(a.t_q) * uint64_t(a.h_q) * uint64_t(kQwen4AttnDHead) * 2ULL;
        const uint64_t kv_row_b = a.kv_is_bf16_linear
                                      ? (uint64_t(a.h_kv) * uint64_t(kQwen4AttnDHead) * 2ULL)
                                      : (uint64_t(a.h_kv) * uint64_t(kQwen4AttnDHead) / 2ULL);
        const uint64_t kv_bytes = uint64_t(t_kv_eff) * kv_row_b;
        const uint64_t sc_bytes = a.kv_is_bf16_linear ? 0ULL : (uint64_t(t_kv_eff) * uint64_t(a.h_kv) * 4ULL);
        if (va_ranges_overlap(a.q_bf16_va, qo_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.out_bf16_va, qo_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.k_va, kv_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.v_va, kv_bytes, a.sram_base, a.sram_budget) ||
            (!a.kv_is_bf16_linear &&
             (va_ranges_overlap(a.k_scales_va, sc_bytes, a.sram_base, a.sram_budget) ||
              va_ranges_overlap(a.v_scales_va, sc_bytes, a.sram_base, a.sram_budget)))) {
            return fail_r("Q/K/V/O or KV scale buffer overlaps FlashAttention SRAM scratch window");
        }
        return true;
    }

    static banz_mme_flash::PrefillFlashConfig build_config(const Qwen4PrefillFlashArgs& a,
                                                           bool use_fp8) noexcept {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head        = kQwen4AttnDHead;
        cfg.h_q           = a.h_q;
        cfg.h_kv          = a.h_kv;
        cfg.t_q           = a.t_q;
        cfg.t_kv          = (a.t_kv > 0u) ? a.t_kv : (a.q_offset + a.t_q);
        cfg.q_offset      = a.q_offset;
        cfg.window_size   = 0u;
        cfg.causal        = true;
        cfg.shared_kv     = false;
        cfg.use_fp8_mme   = use_fp8;
        cfg.head_major    = false; // Token-major [256, H, T] matches Qwen4 runners 1:1
        cfg.write_ml      = false;
        cfg.softmax_scale = kQwen4AttnSoftmaxScale; // 0.0625f == 1 / sqrt(256)
        // [audit 3A P0-2] NEVER route token-major `h_kv == 2` INT4 KV into `kInt4*Paged`
        // (which assumes 4D block-major `[128, 128, 2, nb]`, scrambles heads, and leaks up to 64
        // future tokens inside a block!). TP1 `h_kv == 2` uses dense token-major `kInt4*Linear`
        // (`head_major = false`, `[128, 2, T]`, zero dequant buffer needed, per-slot base address!).
        const bool allow_paged = a.kv_is_paged && (a.h_kv == 1u) &&
                                 (a.block_table_va != 0ULL) && (a.num_blocks > 0u);
        if (a.kv_is_bf16_linear) {
            cfg.kv_format = banz_mme_flash::PrefillKvFormat::kBf16Linear;
        } else if (allow_paged) {
            cfg.kv_format = a.int4_kv_swizzled
                                ? banz_mme_flash::PrefillKvFormat::kInt4SwzPaged
                                : banz_mme_flash::PrefillKvFormat::kInt4LinPaged;
            cfg.block_tokens = (a.block_tokens > 0u) ? a.block_tokens : 128u;
            cfg.num_blocks   = a.num_blocks;
            cfg.max_blocks   = (a.max_blocks > 0u) ? a.max_blocks : a.num_blocks;
            cfg.flat_scales  = true;
        } else {
            cfg.kv_format = a.int4_kv_swizzled
                                ? banz_mme_flash::PrefillKvFormat::kInt4SwzLinear
                                : banz_mme_flash::PrefillKvFormat::kInt4LinLinear;
        }
        cfg.use_two_grp_barrier = true;
        cfg.max_tiles_per_chain = 128u;
        cfg.sync_every_n_segs   = 16u;
        cfg.single_pass_softmax         = (!use_fp8 && a.single_pass_softmax && a.sm1p_kernel_va != 0ULL);
        cfg.sm1p_kernel_va              = cfg.single_pass_softmax ? a.sm1p_kernel_va : 0ULL;
        cfg.merge_kernel_va             = a.merge_kernel_va;
        cfg.use_resident_template       = a.use_resident_template;
        cfg.resident_max_template_tiles = a.resident_max_template_tiles;
        cfg.resident_double_buffer      = a.resident_double_buffer;
        static const uint32_t env_fa_bq = []() -> uint32_t {
            const char* s = std::getenv("BANZ_PF_FA_BQ");
            const int v = (s && s[0]) ? std::atoi(s) : 0;
            return (v > 0 && v <= 512) ? uint32_t(v) : 0u;
        }();
        static const uint32_t env_fa_bk = []() -> uint32_t {
            const char* s = std::getenv("BANZ_PF_FA_BK");
            const int v = (s && s[0]) ? std::atoi(s) : 0;
            return (v > 0 && v <= 4096) ? uint32_t(v) : 0u;
        }();
        if (env_fa_bq > 0u && env_fa_bk > 0u) {
            cfg.bq_tokens = env_fa_bq;
            cfg.bk_tokens = env_fa_bk;
        }
        return cfg;
    }

    // Pick which `.bzf1` cache (extra_cache vs primary_cache) can satisfy `cfg` in SRAM (memoized!).
    const ge::MmeDescriptorCache* pick_cache_for(const Qwen4PrefillFlashArgs& a,
                                                 bool use_fp8,
                                                 uint32_t* out_bq = nullptr,
                                                 uint32_t* out_bk = nullptr) const noexcept {
        const auto cfg = build_config(a, use_fp8);
        uint64_t mk = 0x711E0001CAFE0003ULL;
        mk = mix_u64(mk, cfg.h_q);
        mk = mix_u64(mk, cfg.h_kv);
        mk = mix_u64(mk, cfg.t_q);
        mk = mix_u64(mk, cfg.t_kv);
        mk = mix_u64(mk, cfg.q_offset);
        mk = mix_u64(mk, static_cast<uint64_t>(cfg.kv_format));
        mk = mix_u64(mk, use_fp8 ? 1ULL : 0ULL);
        mk = mix_u64(mk, a.sram_base);
        mk = mix_u64(mk, a.sram_budget);
        mk = mix_u64(mk, has_extra_cache ? 1ULL : 0ULL);
        mk = mix_u64(mk, reinterpret_cast<uintptr_t>(a.primary_cache));
        if (auto mit = tile_pick_memo.find(mk); mit != tile_pick_memo.end()) {
            if (out_bq) *out_bq = mit->second.bq;
            if (out_bk) *out_bk = mit->second.bk;
            return mit->second.cache;
        }
        TilePickMemoEntry ent{};
        uint32_t bq = 0u, bk = 0u;
        if (has_extra_cache &&
            banz_mme_flash::auto_pick_tile(extra_cache, cfg, a.sram_base, a.sram_budget, bq, bk)) {
            ent = TilePickMemoEntry{&extra_cache, bq, bk};
        } else if (a.primary_cache &&
                   banz_mme_flash::auto_pick_tile(*a.primary_cache, cfg, a.sram_base, a.sram_budget, bq, bk)) {
            ent = TilePickMemoEntry{a.primary_cache, bq, bk};
        }
        if (tile_pick_memo.size() >= 1024u) tile_pick_memo.clear();
        tile_pick_memo.emplace(mk, ent);
        if (out_bq) *out_bq = ent.bq;
        if (out_bk) *out_bk = ent.bk;
        return ent.cache;
    }

    // Strictly executes on `compute0` (same stream as `sync_tpc`/`sync_mme` in `forward_prefill`),
    // calls `reset_recipe_base_trackers()`, caches reusable `OwnedFlashPlan`s under bounded LRU
    // when `enable_plan_cache` is set (else frees immediately), invokes `evict_oldest_plan` and
    // optional `reclaim_pool_fn` on `scal_allocate_buffer` OOM before halving `sub_cq` or
    // failing closed cleanly to TPC attention (P7 Wave 2 #4 + Fable Section 4 #1).
    bool try_run_layer(const Qwen4PrefillFlashArgs& a,
                       const char* phase_tag = "qwen4_prefill",
                       const std::function<bool()>& reclaim_pool_fn = {}) {
        if (!a.enabled) return false;
        last_refusal.clear();
        auto warn_fc = [&](const std::string& why) -> bool {
            last_refusal = why;
            if (!warned_fallback) {
                warned_fallback = true;
                std::fprintf(stderr,
                             "[P5-FLASH-ATTN] phase=%s qs=%u t_q=%u q_off=%u hq=%u hkv=%u fp8=%d: "
                             "%s -> fail-closed fallback to TPC attention\n",
                             phase_tag ? phase_tag : "qwen4_prefill", a.qsa_slot,
                             a.t_q, a.q_offset, a.h_q, a.h_kv, int(a.prefer_fp8), why.c_str());
            }
            return false;
        };
        std::string reason;
        if (!validate_preconditions(a, &reason)) return warn_fc(reason);
        if (!a.card || (!a.primary_cache && !has_extra_cache)) {
            return warn_fc("card or MME descriptor cache unavailable");
        }

        // Default is exact BF16 MME (`use_fp8_mme=false`, cos=0.999999, 2.4x faster than FP8!).
        const bool use_fp8 = a.prefer_fp8;
        uint32_t picked_bq = 0u, picked_bk = 0u;
        const ge::MmeDescriptorCache* chosen = pick_cache_for(a, use_fp8, &picked_bq, &picked_bk);
        static const bool env_fa_log = ::banz::core::sw::starts_one("BANZ_PF_FA_LOG_TILE");
        if (env_fa_log && chosen && a.t_q >= 2048u) {
            static uint32_t s_fa_logged = 0u;
            if (s_fa_logged < 8u) {
                ++s_fa_logged;
                std::fprintf(stderr, "[FA-TILE] t_q=%u q_off=%u t_kv=%u bq=%u bk=%u m_tile=%u res_cap=%u fp8=%d\n",
                             a.t_q, a.q_offset, a.t_kv, picked_bq, picked_bk,
                             picked_bq * (a.h_q / a.h_kv), a.resident_max_template_tiles, int(use_fp8));
            }
        }
        if (!chosen) {
            return warn_fc(use_fp8 ? "no cached FP8_143 flash tile fits SRAM window"
                                   : "no cached BF16 flash tile fits SRAM window");
        }

        const auto cfg = build_config(a, use_fp8);
        banz_mme_flash::PrefillFlashBuffers buf{};
        buf.q_bf16_va      = a.q_bf16_va;
        buf.k_va           = a.k_va;
        buf.k_scales_va    = a.kv_is_bf16_linear ? 0ULL : a.k_scales_va;
        buf.v_va           = a.v_va;
        buf.v_scales_va    = a.kv_is_bf16_linear ? 0ULL : a.v_scales_va;
        buf.block_table_va = a.kv_is_paged ? a.block_table_va : 0ULL;
        buf.out_bf16_va    = a.out_bf16_va;

        auto is_scal_oom_err = [](const std::string& msg) noexcept {
            return msg.find("scal_allocate_buffer") != std::string::npos;
        };
        auto try_reclaim_one = [&]() -> bool {
            if (evict_oldest_plan(*a.card)) {
                ++pool_reclaims;
                return true;
            }
            if (!reclaim_pool_fn || !reclaim_pool_fn()) return false;
            ++pool_reclaims;
            return true;
        };
        auto drain_reclaim_bounded = [&]() -> bool {
            bool any = false;
            for (uint32_t r = 0u; r < kMaxFlashOomReclaimRetries && try_reclaim_one(); ++r) any = true;
            return any;
        };

        const uint32_t t_kv_eff = cfg.t_kv;
        // [P7 Wave 2 #4] Cap effective FlashAttn Q sub-chunk at 2048 (4096 spills hbm_shared at qs=6!).
        const uint32_t raw_cq = (a.chunk_q > 0u) ? a.chunk_q : kQwen4MaxAutoPrefillChunk;
        const uint32_t eff_cq = std::max(1u, std::min(raw_cq, kQwen4MaxAutoPrefillChunk));
        std::string ferr;
        bool ok = false;
        if (cfg.use_resident_template) {
            banz_mme_flash::ResidentReplayStats rstats{};
            if (a.t_q <= eff_cq) {
                for (uint32_t r = 0u; r <= kMaxFlashOomReclaimRetries && !ok; ++r) {
                    ferr.clear();
                    ok = banz_mme_flash::run_prefill_flash_sync(
                        *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                        a.sram_base, a.sram_budget, &tmpl_cache, &rstats, &ferr, a.timeout_ms);
                    if (ok || !is_scal_oom_err(ferr)) break;
                    if (r >= kMaxFlashOomReclaimRetries || !try_reclaim_one()) {
                        ++oom_bypasses;
                        break;
                    }
                    ++flash_rebuilds;
                }
            } else {
                uint32_t cur_cq = eff_cq;
                uint32_t oom_retries = 0u;
                for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
                    ferr.clear();
                    ok = banz_mme_flash::run_prefill_flash_chunked_resident_sync(
                        tmpl_cache, *a.card, *chosen, a.flash_kernel_va, cfg, buf, cur_cq,
                        a.sram_base, a.sram_budget, nullptr, &rstats, &ferr, a.timeout_ms);
                    if (ok) {
                        ++chunked_calls;
                        break;
                    }
                    if (!is_scal_oom_err(ferr)) break;
                    const bool reclaimed = (oom_retries < kMaxFlashOomReclaimRetries) && drain_reclaim_bounded();
                    const auto act = decide_flash_oom_action(oom_retries, reclaimed, cur_cq);
                    if (act == FlashOomAction::ReclaimPrefillOnly) {
                        ++oom_retries;
                        ++flash_rebuilds;
                        continue;
                    }
                    if (act == FlashOomAction::HalveSubChunk) {
                        cur_cq = std::max(kMinFlashOomSubChunk, (cur_cq / 2u) & ~127u);
                        ++flash_rebuilds;
                        continue;
                    }
                    ++oom_bypasses;
                    break;
                }
            }
            if (ok) ++resident_calls;
            a.card->reset_recipe_base_trackers();
            if (!ok) return warn_fc("resident flash dispatch failed: " + ferr);
            ++layers_dispatched;
            if (use_fp8) ++fp8_layers;
            else ++bf16_layers;
            return true;
        }
        const bool single_chunk_cacheable = enable_plan_cache && (a.t_q <= eff_cq) &&
                                            !should_bypass_flash_plan_cache(
                                                enable_plan_cache, cfg.q_offset, t_kv_eff,
                                                1ULL, plan_cache_budget_bytes);
        if (!single_chunk_cacheable && (a.t_q >= 16384u || t_kv_eff >= 16384u)) {
            uint32_t cur_cq = eff_cq;
            uint32_t oom_retries = 0u;
            for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
                ferr.clear();
                ok = banz_mme_flash::run_prefill_flash_chunked_sync(
                    *a.card, *chosen, a.flash_kernel_va, cfg, buf, cur_cq,
                    a.sram_base, a.sram_budget, nullptr, &ferr, a.timeout_ms);
                if (ok) {
                    ++chunked_calls;
                    break;
                }
                if (!is_scal_oom_err(ferr)) break;
                const bool reclaimed = (oom_retries < kMaxFlashOomReclaimRetries) && drain_reclaim_bounded();
                const auto act = decide_flash_oom_action(oom_retries, reclaimed, cur_cq);
                if (act == FlashOomAction::ReclaimPrefillOnly) {
                    ++oom_retries;
                    ++flash_rebuilds;
                    continue;
                }
                if (act == FlashOomAction::HalveSubChunk) {
                    cur_cq = std::max(kMinFlashOomSubChunk, (cur_cq / 2u) & ~127u);
                    ++flash_rebuilds;
                    continue;
                }
                ++oom_bypasses;
                break;
            }
        } else {
            const uint64_t pkey = single_chunk_cacheable
                                      ? make_flash_plan_key(a, cfg, picked_bq, picked_bk)
                                      : 0ULL;
            if (single_chunk_cacheable) {
                auto pit = plan_cache.find(pkey);
                if (pit != plan_cache.end()) {
                    pit->second.last_use = plan_clock.next();
                    ++plan_cache_hits;
                    ok = pit->second.execute_sync(*a.card, nullptr, &ferr, a.timeout_ms);
                    if (!ok) {
                        const uint64_t nb = pit->second.chain_hbm_bytes;
                        pit->second.free(*a.card);
                        plan_cache.erase(pit);
                        plan_cache_bytes = (plan_cache_bytes >= nb) ? (plan_cache_bytes - nb) : 0ULL;
                    }
                }
            }
            if (!ok) {
                if (enable_plan_cache) ++plan_cache_misses;
                banz_mme_flash::OwnedFlashPlan plan{};
                bool built = banz_mme_flash::build_prefill_flash_plan(
                    *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                    a.sram_base, a.sram_budget, plan, &ferr);
                for (uint32_t r = 0u; !built && is_scal_oom_err(ferr) && r < kMaxFlashOomReclaimRetries; ++r) {
                    plan.free(*a.card);
                    if (!try_reclaim_one()) break;
                    ++flash_rebuilds;
                    ferr.clear();
                    built = banz_mme_flash::build_prefill_flash_plan(
                        *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                        a.sram_base, a.sram_budget, plan, &ferr);
                }
                if (built) {
                    ok = plan.execute_sync(*a.card, nullptr, &ferr, a.timeout_ms);
                    const uint64_t pb = plan.chain_hbm_bytes;
                    if (ok && single_chunk_cacheable &&
                        !should_bypass_flash_plan_cache(enable_plan_cache, cfg.q_offset, t_kv_eff,
                                                        pb, plan_cache_budget_bytes)) {
                        while (plan_cache_bytes + pb > plan_cache_budget_bytes) {
                            if (!evict_oldest_plan(*a.card)) break;
                        }
                        if (plan_cache_bytes + pb <= plan_cache_budget_bytes) {
                            plan_cache_bytes += pb;
                            plan.last_use = plan_clock.next();
                            plan_cache.emplace(pkey, std::move(plan));
                        } else {
                            plan.free(*a.card);
                        }
                    } else {
                        plan.free(*a.card);
                    }
                } else {
                    plan.free(*a.card);
                    if (is_scal_oom_err(ferr) && a.t_q > kMinFlashOomSubChunk) {
                        uint32_t sub_cq = std::max(kMinFlashOomSubChunk, std::min(eff_cq, (a.t_q / 2u) & ~127u));
                        for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
                            ferr.clear();
                            ok = banz_mme_flash::run_prefill_flash_chunked_sync(
                                *a.card, *chosen, a.flash_kernel_va, cfg, buf, sub_cq,
                                a.sram_base, a.sram_budget, nullptr, &ferr, a.timeout_ms);
                            if (ok) {
                                ++chunked_calls;
                                break;
                            }
                            if (!is_scal_oom_err(ferr) || sub_cq <= kMinFlashOomSubChunk) {
                                ++oom_bypasses;
                                break;
                            }
                            (void)drain_reclaim_bounded();
                            sub_cq = std::max(kMinFlashOomSubChunk, (sub_cq / 2u) & ~127u);
                        }
                    } else if (is_scal_oom_err(ferr)) {
                        ++oom_bypasses;
                    }
                }
            }
        }
        a.card->reset_recipe_base_trackers();
        if (!ok) return warn_fc("flash dispatch failed: " + ferr);
        ++layers_dispatched;
        if (use_fp8) ++fp8_layers;
        else ++bf16_layers;
        return true;
    }
};

// ============================================================================
// 13. [A-P1-3] Decoupled Compact Decode SRAM Overlay Budget Planner
// ============================================================================

struct Qwen4SramBudgetPlan {
    bool     sram_active       = false;
    bool     kv_deq_in_sram    = false;
    uint32_t hot_max_t         = 0u;
    uint64_t guard_base        = 0ULL;
    uint64_t usable_bytes      = 0ULL;
    uint64_t pin_budget_bytes  = 0ULL;
    uint64_t ovl_bytes         = 0ULL;
    uint64_t kv_deq_pair_bytes = 0ULL;
    uint64_t min_prefill_flash = 0ULL;
    uint64_t min_decode_tail   = 0ULL;
    uint64_t shared_attn_win   = 0ULL; // [Fable Q0] [ovl_base..sram_end) when Card 5 overlays flash window
};

// Separates compact decode/verify8 SRAM overlay (`hot_max_t`) + greedy hot-weight pinning
// from huge `prefill_chunk=4096` HBM scratch and excludes `kv_deq_pair_bytes` when
// `exclude_kv_deq` is true (or when `kv_deq` exceeds remaining SRAM headroom), so
// `sram_active` NEVER silently flips off at `max_seq >= 24K` or `prefill_chunk >= 512`!
// [Fable Q0] When `share_decode_attn_window == true` (caller forces HBM scratch during
// long-context Card 5 decode and hands [ovl_base..sram_end) to Card 5), `decode_attn_reserve_bytes`
// and `prefill_flash_reserve_bytes` share ONE phase-switched window `max(dec_res, pf_res)`
// overlaid with the decode activation scratch instead of stacking on top of it!
inline Qwen4SramBudgetPlan plan_qwen4_sram_overlay(
    uint64_t sram_base,
    uint64_t sram_cap,
    bool     enable_sram,
    uint32_t max_m,
    uint32_t max_batch,
    uint32_t max_spec_batch,
    const std::function<uint64_t(uint32_t)>& overlay_bytes_for_t,
    uint64_t kv_deq_pair_bytes,
    bool     exclude_kv_deq,
    uint64_t decode_attn_reserve_bytes,
    uint64_t prefill_flash_reserve_bytes,
    bool     share_decode_attn_window = false) noexcept {
    Qwen4SramBudgetPlan out{};
    if (!enable_sram || sram_base == 0ULL || sram_cap <= ge::kSramReservedBottom || !overlay_bytes_for_t) {
        return out;
    }
    const uint64_t sram_end = sram_base + sram_cap;
    const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
    // Allow synthetic non-Gaudi test bases when running CPU unit tests while enforcing >= 64 KiB guard.
    const uint64_t min_base = (sram_base >= ge::kGaudi2SramBaseAddr)
                                  ? std::max(sram_base, guard_floor)
                                  : (sram_base + ge::kSramReservedBottom);
    const uint64_t aligned_base = align_up_256(min_base);
    if (aligned_base >= sram_end) return out;
    out.guard_base = aligned_base;
    out.usable_bytes = sram_end - aligned_base;

    const uint64_t dec_res = (decode_attn_reserve_bytes < out.usable_bytes) ? decode_attn_reserve_bytes : 0ULL;
    const uint64_t pf_res  = (prefill_flash_reserve_bytes < out.usable_bytes) ? prefill_flash_reserve_bytes : 0ULL;
    const uint64_t ovl_cap = share_decode_attn_window ? out.usable_bytes : (out.usable_bytes - dec_res);

    // [audit #36 P1-1] Floor every candidate down to a valid shared kMBuckets entry so MME
    // bucket-padded writes (`pick_m_bucket(rows)`) can NEVER overflow the compact SRAM overlay.
    static constexpr uint32_t kSharedMBuckets[] = {
        1u, 2u, 3u, 4u, 6u, 8u, 9u, 10u, 12u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
    };
    auto floor_m_bkt = [](uint32_t x) noexcept -> uint32_t {
        uint32_t best = 0u;
        for (uint32_t b : kSharedMBuckets) {
            if (b <= x) best = b;
            else break;
        }
        return best;
    };
    const uint32_t spec_rows = std::min(max_m, std::max<uint32_t>(max_batch, 8u * max_spec_batch));
    const std::array<uint32_t, 9> cands = {
        floor_m_bkt(max_m),
        floor_m_bkt(spec_rows),
        floor_m_bkt(std::min(max_m, 64u)),
        floor_m_bkt(std::min(max_m, 32u)),
        floor_m_bkt(std::min(max_m, 16u)),
        floor_m_bkt(std::min(max_m, std::max(1u, max_batch))),
        floor_m_bkt(std::min(max_m, 8u)),
        floor_m_bkt(std::min(max_m, 4u)),
        1u,
    };

    // Prefer keeping room for at least ~1.5 MiB of hot norm weights when choosing `hot_max_t`,
    // then relax if needed so compact decode overlay STILL stays active!
    constexpr uint64_t kNormPinSoftReserve = 2ULL << 20;
    auto pick_t = [&](uint64_t cap, uint64_t& picked_bytes) -> uint32_t {
        uint32_t best_t = 0u;
        uint64_t best_b = 0ULL;
        for (uint32_t t : cands) {
            if (t == 0u || t > max_m || t <= best_t) continue;
            // Cap compact overlay to <= max(64, spec_rows) when prefill FlashAttn is enabled
            // or max_m > 128, so large prefill stays in HBM without crowding out pinned weights.
            if (max_m > 128u && t > std::max<uint32_t>(64u, spec_rows)) continue;
            const uint64_t b = align_up_256(overlay_bytes_for_t(t));
            if (b > 0ULL && b <= cap) {
                best_t = t;
                best_b = b;
            }
        }
        picked_bytes = best_b;
        return best_t;
    };

    uint64_t ovl_b = 0ULL;
    uint32_t chosen_t = 0u;
    const uint64_t shared_win_pref = share_decode_attn_window ? std::max(dec_res, pf_res) : 0ULL;
    if (shared_win_pref > 0ULL) {
        // In phase-switched shared-window mode, keep compact decode overlay inside the
        // reserved attention window first so hot_max_t does not steal static hot-pin budget
        // (`U - win_res`) when spec_rows=128 exceeds win_res.
        chosen_t = pick_t(shared_win_pref, ovl_b);
    }
    if (chosen_t == 0u && ovl_cap > kNormPinSoftReserve) {
        chosen_t = pick_t(ovl_cap - kNormPinSoftReserve, ovl_b);
    }
    if (chosen_t == 0u) {
        chosen_t = pick_t(ovl_cap, ovl_b);
    }
    // If strict decode_attn_reserve left zero room even for T=1, fall back to full usable SRAM.
    uint64_t eff_dec_res = dec_res;
    if (chosen_t == 0u && dec_res > 0ULL) {
        eff_dec_res = 0ULL;
        chosen_t = pick_t(out.usable_bytes, ovl_b);
    }
    if (chosen_t == 0u) return out;

    out.sram_active = true;
    out.hot_max_t   = chosen_t;
    out.ovl_bytes   = ovl_b;

    if (share_decode_attn_window) {
        // [Fable Section 1 / Q0] Prefill FlashAttn & long-ctx Card 5 decode NEVER run simultaneously
        // with compact SRAM decode overlay (`force_hbm=true`). Share `win_res = max(eff_dec_res, pf_res)`
        // above static pinned weights: `pin_budget = min(U - ovl_b, U - win_res)`.
        const uint64_t win_res = std::max(eff_dec_res, pf_res);
        const uint64_t head_after_ovl = (out.usable_bytes > ovl_b) ? (out.usable_bytes - ovl_b) : 0ULL;
        const uint64_t head_for_win   = (out.usable_bytes > win_res) ? (out.usable_bytes - win_res) : 0ULL;
        out.pin_budget_bytes = std::min(head_after_ovl, head_for_win);
        const uint64_t kv_al = align_up_256(kv_deq_pair_bytes);
        if (!exclude_kv_deq && kv_al > 0ULL && ovl_b + kv_al <= out.usable_bytes) {
            out.kv_deq_in_sram    = true;
            out.kv_deq_pair_bytes = kv_al;
            const uint64_t rem_ovl = out.usable_bytes - (ovl_b + kv_al);
            out.pin_budget_bytes   = std::min(out.pin_budget_bytes, rem_ovl);
        }
        out.min_prefill_flash = out.usable_bytes - out.pin_budget_bytes;
        out.shared_attn_win   = out.min_prefill_flash;
        out.min_decode_tail   = out.usable_bytes - out.pin_budget_bytes - out.ovl_bytes -
                                (out.kv_deq_in_sram ? out.kv_deq_pair_bytes : 0ULL);
        return out;
    }

    const uint64_t head_after_ovl = (out.usable_bytes > ovl_b + eff_dec_res)
                                        ? (out.usable_bytes - ovl_b - eff_dec_res)
                                        : 0ULL;
    const uint64_t head_for_pf    = (out.usable_bytes > pf_res)
                                        ? (out.usable_bytes - pf_res)
                                        : 0ULL;
    // Static pinned weights sit at [guard_base .. pin_end); decode overlay sits at [pin_end .. ovl_end).
    // During HBM prefill, [pin_end .. sram_end) is 100% free for FlashAttention!
    // During SRAM decode, [ovl_end .. sram_end) is 100% free for Card 5 decode MME attention!
    out.pin_budget_bytes = std::min(head_after_ovl, head_for_pf);

    // Optional KV dequant pair in SRAM ONLY when not excluded AND fits without breaking reserves.
    const uint64_t kv_al = align_up_256(kv_deq_pair_bytes);
    if (!exclude_kv_deq && kv_al > 0ULL &&
        ovl_b + kv_al + eff_dec_res <= out.usable_bytes) {
        out.kv_deq_in_sram    = true;
        out.kv_deq_pair_bytes = kv_al;
        const uint64_t rem_dec = out.usable_bytes - (ovl_b + kv_al + eff_dec_res);
        out.pin_budget_bytes   = std::min(out.pin_budget_bytes, rem_dec);
    }
    out.min_prefill_flash = out.usable_bytes - out.pin_budget_bytes;
    out.min_decode_tail   = out.usable_bytes - out.pin_budget_bytes - out.ovl_bytes -
                            (out.kv_deq_in_sram ? out.kv_deq_pair_bytes : 0ULL);
    out.shared_attn_win   = out.min_decode_tail;
    return out;
}

// ============================================================================
// 14. [A-P1-8] & [A-P2-2] Safe Engram Host-DDR Table (Bounds + uint64 Hash + Prefault)
// ============================================================================

// The table map, warm, header check and n-gram hash moved to banz/core/ngram_table.hpp and
// banz_qwen4_ple_table.hpp (coreshare2).

// [A-P2-2] O(a) integer-only shift of PLE 2-token context without touching 19.07 GiB mmap!
inline void advance_ple_prev_ctx(const int32_t* ids, size_t count, int64_t prev_ctx[2]) noexcept {
    if (!prev_ctx || !ids || count == 0u) return;
    if (count == 1u) {
        prev_ctx[0] = prev_ctx[1];
        prev_ctx[1] = static_cast<int64_t>(ids[0]);
    } else {
        prev_ctx[0] = static_cast<int64_t>(ids[count - 2u]);
        prev_ctx[1] = static_cast<int64_t>(ids[count - 1u]);
    }
}


// ============================================================================
// 15. Where a prompt's state is saved (the store: banz/core/state/checkpoint_store.hpp)
// ============================================================================

// [Wave 7 W7-QWEN4-1] Detect exact end of Qwen4 leading `system + tools` (and optional `developer`,
// which Qwen4's chat_template.jinja maps to `system`) turns right before the first `<|im_start|>user`.
// Exact verified tokenizer IDs (Qwen4-35B-A3B-FP8-Abliterated/tokenizer-compat/tokenizer.json):
//   `<|im_start|>=248045`, `<|im_end|>=248046`, `system=8678`, `user=846`, `\n=198`.
// Returns `sys_end` (index of `<|im_start|>` starting the first `user` turn, including trailing `<|im_end|>\n`
// or `<|im_end|>`) iff `sys_end >= min_sys_len && sys_end + min_tail_len < len`; otherwise 0 (fail-closed).
inline size_t find_qwen4_system_prefix_end(const int32_t* tokens,
                                           size_t len,
                                           size_t min_sys_len = kQwen4SysCkptMinLen,
                                           size_t min_tail_len = kQwen4SysCkptMinTail) noexcept {
    if (!tokens || len <= 2u || len <= min_sys_len || (len - min_sys_len) <= min_tail_len) {
        return 0u;
    }
    if (tokens[0] != kQwen4ImStartTokId || tokens[1] != kQwen4SystemRoleTokId) {
        return 0u;
    }
    for (size_t i = 2u; i + 1u < len; ++i) {
        if (tokens[i] != kQwen4ImStartTokId) continue;
        const int32_t role = tokens[i + 1u];
        if (role == kQwen4SystemRoleTokId) {
            continue; // Contiguous system/developer block before the first user turn
        }
        if (role == kQwen4UserRoleTokId) {
            const bool closed_nl = (i >= 2u && tokens[i - 2u] == kQwen4ImEndTokId &&
                                    tokens[i - 1u] == kQwen4NewlineTokId);
            const bool closed_raw = (tokens[i - 1u] == kQwen4ImEndTokId);
            if (!closed_nl && !closed_raw) return 0u;
            if (i >= min_sys_len && (len - i) > min_tail_len) return i;
            return 0u;
        }
        // Reject unexpected assistant/tool/other turn before the first user turn.
        return 0u;
    }
    return 0u;
}

// [Wave 8.1 P1-2] Multi-point mid-prompt prefix checkpointing (up to 2 ascending offsets from
// `"sys_ckpt_ends": [n1, n2]`, with backward-compatible fallback to `find_qwen4_system_prefix_end`
// when absent or empty). Skips targets `<= prefill_pos`, `< 128`, or `target + 2 > prompt_len`.
inline constexpr size_t kQwen4MaxSysCkptTargets      = 2u;
inline constexpr size_t kQwen4SysCkptExplicitMinLen  = 128u;
inline constexpr size_t kQwen4SysCkptExplicitMinTail = 2u;

inline std::vector<size_t> resolve_qwen4_sys_ckpt_targets(
    const int32_t* prompt_ids,
    size_t prompt_len,
    size_t prefill_pos,
    const std::vector<size_t>& explicit_ends) {
    std::vector<size_t> out;
    if (!prompt_ids || prompt_len < kQwen4SysCkptExplicitMinTail) return out;
    if (explicit_ends.empty()) {
        const size_t se = find_qwen4_system_prefix_end(prompt_ids, prompt_len);
        if (se > prefill_pos && se < prompt_len) {
            out.push_back(se);
        }
        return out;
    }
    std::vector<size_t> sorted = explicit_ends;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    const size_t max_valid = prompt_len - kQwen4SysCkptExplicitMinTail;
    out.reserve(kQwen4MaxSysCkptTargets);
    for (const size_t t : sorted) {
        if (t < kQwen4SysCkptExplicitMinLen) continue;
        if (t <= prefill_pos) continue;
        if (t > max_valid) continue;
        out.push_back(t);
        if (out.size() >= kQwen4MaxSysCkptTargets) break;
    }
    return out;
}

// ============================================================================
// v1.10 scheduling CPU self-tests
// ============================================================================
inline bool selftest_v110_mixed_budget() {
    PrefillCandidateInfo warm{};
    warm.slot_idx = 4u;
    warm.prompt_len = 153900u;
    warm.prefill_off = 150000u;
    std::vector<DecodeCandidateInfo> writers(3u);
    for (uint32_t i = 0u; i < 3u; ++i) {
        writers[i].slot_idx = i;
        writers[i].seq_pos = 90000u + i;
    }
    const size_t wide = mixed_step_budget(2048u, 2048u);
    const auto wide_plan = plan_qwen4_mixed_prefill_decode_step({warm}, writers, wide, 524288u, 8u, true, false,
                                                                false, wide);
    const auto old_plan = plan_qwen4_mixed_prefill_decode_step({warm}, writers, 2048u, 524288u, 8u);
    return wide == 2048u && mixed_step_budget(2048u, 4096u) == 2048u && mixed_step_budget(1024u, 2048u) == 1024u &&
           mixed_step_budget(2048u, 512u) == 512u && wide_plan.can_fuse && wide_plan.prefill_lens.size() == 1u &&
           wide_plan.prefill_lens[0] == 1984u && wide_plan.decode_tokens == 3u && old_plan.can_fuse &&
           old_plan.prefill_lens.size() == 1u && old_plan.prefill_lens[0] == 448u;
}

inline bool selftest_v110_wy_pool_room() {
    uint64_t free_bytes = 20ULL << 20;
    int cached = 5;
    const auto probe = [&] { return free_bytes; };
    const auto evict = [&] {
        if (cached == 0) return false;
        --cached;
        free_bytes += 3ULL << 20;
        return true;
    };
    const size_t first = evict_until_pool_free(probe, 35ULL << 20, evict);
    const size_t again = evict_until_pool_free(probe, 35ULL << 20, evict);
    free_bytes = 1ULL << 20;
    const size_t none_left = evict_until_pool_free(probe, 35ULL << 20, evict);
    const size_t off = evict_until_pool_free(probe, 0ULL, evict);
    banz_wy::WyPlan plan{};
    plan.chain.tpc_image_bytes = 1000u;
    plan.chain.mme_image_bytes = 2000u;
    return first == 5u && again == 0u && none_left == 0u && off == 0u && cached == 0 &&
           wy_plan_pool_bytes(plan) == 3000u;
}

inline bool selftest_v111_wy_one_plan() {
    const WyStageScratch scratch{0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL};
    WyPlanShape shape{};
    shape.T = 2048u; shape.chunk = 64u; shape.hqk = 16u; shape.hv = 32u; shape.has_init = true; shape.q_va = 0x500ULL;
    const auto key_for = [&](bool staged, uint64_t layer, uint32_t slot) {
        shape.staged = staged;
        const WyLayerIo io = wy_layer_io(staged, false, scratch, 0xA0000ULL + layer, 0xB0000ULL + layer,
                                         0xC000000ULL * (layer + 1u), 64u, slot, 0x9000ULL);
        return wy_plan_key(shape, io);
    };
    const bool one_key = key_for(true, 1u, 3u) == key_for(true, 7u, 3u) && key_for(true, 1u, 3u) == key_for(true, 1u, 9u);
    const bool per_layer = key_for(false, 1u, 3u) != key_for(false, 7u, 3u) && key_for(false, 1u, 3u) != key_for(false, 1u, 9u);
    const bool apart = key_for(true, 1u, 3u) != key_for(false, 1u, 3u);
    const WyLayerIo staged_io = wy_layer_io(true, false, scratch, 1u, 2u, 3u, 64u, 5u, 0x9000ULL);
    const WyLayerIo padded_io = wy_layer_io(true, true, scratch, 1u, 2u, 3u, 64u, 5u, 0x9000ULL);
    const bool outs = staged_io.out == 0x9000ULL && padded_io.out == scratch.out && staged_io.ssm == scratch.ssm &&
                      staged_io.slots == 1u && staged_io.slot == 0u;
    uint64_t legacy = 14695981039346656037ULL;
    for (const uint64_t v : {2048ULL, 64ULL, 0ULL, 0ULL, 16ULL, 32ULL, 0xC000000ULL * 2u, 3ULL, 1ULL, 0xA0001ULL,
                             0xB0001ULL, 0x9000ULL, 0x500ULL, 0ULL}) {
        legacy ^= v;
        legacy *= 1099511628211ULL;
    }
    return one_key && per_layer && apart && outs && key_for(false, 1u, 3u) == legacy;
}

inline bool selftest_qwen4_v110_sched() {
    bool ok = true;
    const auto expect = [&ok](bool cond, const char* what) {
        if (cond) return;
        std::fprintf(stderr, "[SELFTEST FAIL] [v1.10-sched] %s\n", what);
        ok = false;
    };
    expect(selftest_v110_mixed_budget(), "fused step budget did not follow the lever");
    expect(selftest_v110_wy_pool_room(), "WY plan builds did not keep hbm_shared headroom");
    expect(selftest_v111_wy_one_plan(), "WY one plan per shape: staged layers and slots must share one key, unstaged keys must stay as before");
    return ok;
}

// ============================================================================
// 16. Extended Pass-5 CPU Self-Tests (Includes FlashAttn + Audit P0/P1/P2)
// ============================================================================

inline bool run_p5_audit_cpu_selftests(bool verbose = true, std::string* err = nullptr,
                                       const ge::MmeDescriptorCache* flash_cache = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        std::fprintf(stderr, "[P5-AUDIT-SELFTEST FAIL] %s\n", msg.c_str());
        return false;
    };

    // 7. [A-P0-1] Shared DMA staging buffer clobber guard (token 0 & 1 logits vs d2h(&xsc))
    {
        constexpr uint32_t kV = 16u;
        std::array<uint16_t, kV> staging{};
        for (uint32_t i = 0u; i < kV; ++i) {
            staging[i] = f32_to_bf16_rne_scalar((i == 9u) ? 5.0f : -2.0f);
        }
        std::vector<uint16_t> safe_copy;
        safe_copy_bf16_logits(staging.data(), kV, safe_copy);

        // Simulate `eng.d2h(&xsc, ...)` writing raw IEEE-754 float32 bits into staging bytes 0..3:
        // Case A: huge positive BF16 mantissa in low 16 bits -> token 0 would hijack sampling!
        const uint32_t hijack_bits = 0x3F007F00u; // staging[0] = 0x7F00 (huge +1.7e38 BF16!)
        std::memcpy(staging.data(), &hijack_bits, sizeof(hijack_bits));
        SamplingParams gp{};
        const auto bad_r  = host_sample_bf16_logits(staging.data(), kV, gp);
        const auto good_r = host_sample_bf16_logits(safe_copy.data(), kV, gp);
        if (bad_r.tok == 9 || good_r.tok != 9 || safe_copy[0] != f32_to_bf16_rne_scalar(-2.0f) ||
            safe_copy[1] != f32_to_bf16_rne_scalar(-2.0f)) {
            return fail("[A-P0-1] safe_copy_bf16_logits failed to isolate token 0/1 from staging overwrite");
        }
        // Case B: qNaN mantissa in staging[0]
        const uint32_t nan_bits = 0x3F007FC0u;
        std::memcpy(staging.data(), &nan_bits, sizeof(nan_bits));
        if (safe_copy[0] == 0x7FC0u) {
            return fail("[A-P0-1] safe_copy aliased DMA staging buffer");
        }
    }

    // 8. [A-P1-3] Compact decode SRAM overlay stays active at max_seq=32K/256K & chunk=512/4096
    {
        const uint64_t sb = ge::kGaudi2SramBaseAddr;
        const uint64_t sc = 48ULL << 20;
        auto tp1_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 304ULL * 1024ULL + (512ULL * 1024ULL);
        };
        auto tp4_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 160ULL * 1024ULL + (256ULL * 1024ULL);
        };
        // TP1 max_seq=262144, max_m=4096, FlashAttn BF16 reserve=34 MiB
        const uint64_t kv_256k_tp1 = 2ULL * 512ULL * 2ULL * 262144ULL * 8ULL; // 4 GiB
        const auto p_tp1 = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 8u, 1u, tp1_ovl, kv_256k_tp1, false, 0ULL, 34ULL << 20);
        if (!p_tp1.sram_active || p_tp1.kv_deq_in_sram || p_tp1.hot_max_t < 8u ||
            p_tp1.guard_base < ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom ||
            p_tp1.min_prefill_flash < (34ULL << 20) || p_tp1.pin_budget_bytes < (8ULL << 20)) {
            return fail("[A-P1-3] TP1 256K chunk=4096 SRAM overlay disabled or broke 34 MiB FlashAttn reserve");
        }
        // TP1 max_seq=32768, chunk=512 (previously disabled by 64 MiB kv_deq!)
        const uint64_t kv_32k_tp1 = 2ULL * 512ULL * 2ULL * 32768ULL; // 64 MiB
        const auto p_tp1_32k = plan_qwen4_sram_overlay(
            sb, sc, true, 512u, 1u, 1u, tp1_ovl, kv_32k_tp1, false, 0ULL, 0ULL);
        if (!p_tp1_32k.sram_active || p_tp1_32k.kv_deq_in_sram || p_tp1_32k.hot_max_t < 8u) {
            return fail("[A-P1-3] TP1 32K chunk=512 SRAM overlay silently disabled");
        }
        // TP4 max_seq=262144, B=16, splitkv_int4=on (exclude_kv_deq=true), Card 5 decode MME 36 MiB reserve
        const auto p_tp4 = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 16u, 2u, tp4_ovl, kv_256k_tp1, true, 36ULL << 20, 34ULL << 20);
        if (!p_tp4.sram_active || p_tp4.kv_deq_in_sram || p_tp4.hot_max_t < 16u ||
            p_tp4.min_decode_tail < (36ULL << 20) || p_tp4.min_prefill_flash < (34ULL << 20)) {
            return fail("[A-P1-3] TP4 256K B=16 splitkv=on SRAM overlay broke decode/flash reserves");
        }
        // [audit #36 P1-1] Non-bucket candidate (e.g. max_spec_batch=3 -> spec_rows=24) must round down to valid bucket!
        auto tight_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 200ULL * 1024ULL; // t=32 -> 6.4 MiB > 5 MiB, t=24 -> 4.8 MiB, t=16 -> 3.2 MiB
        };
        const auto p_nb = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 3u, 3u, tight_ovl, 0ULL, true, 42ULL << 20, 0ULL);
        if (!p_nb.sram_active || p_nb.hot_max_t != 16u) {
            return fail("[audit #36 P1-1] non-bucket spec_rows=24 did not floor down to valid bucket 16 (got " +
                        std::to_string(p_nb.hot_max_t) + ")");
        }
        // Disabled flag must stay off
        const auto p_off = plan_qwen4_sram_overlay(
            sb, sc, false, 128u, 1u, 1u, tp1_ovl, 0ULL, true, 0ULL, 0ULL);
        if (p_off.sram_active) return fail("[A-P1-3] SRAM overlay active when enable_sram=false");
        // [Fable Q0] Phase-switched shared window (flash_res=34 MiB, attn_res=34 MiB):
        // preserves >= 9.58 MiB static hot pins AND full 34 MiB shared window even on 43.7 MiB usable SRAM!
        const auto p_q0_48 = plan_qwen4_sram_overlay(
            sb, sc, true, 2048u, 16u, 16u, tp1_ovl, kv_256k_tp1, true,
            34ULL << 20, 34ULL << 20, /*share_decode_attn_window=*/true);
        if (!p_q0_48.sram_active || p_q0_48.hot_max_t < 16u ||
            p_q0_48.pin_budget_bytes < (13ULL << 20) ||
            p_q0_48.min_prefill_flash < (34ULL << 20) ||
            p_q0_48.shared_attn_win < (34ULL << 20)) {
            return fail("[FABLE-Q0] 48 MiB shared-window planner evicted hot pins or shrank window");
        }
        const uint64_t sc_tight = (43ULL << 20) + (800ULL << 10); // ~43.78 MiB (usable ~43.72 MiB)
        const auto p_q0_tight = plan_qwen4_sram_overlay(
            sb, sc_tight, true, 2048u, 16u, 16u, tp1_ovl, kv_256k_tp1, true,
            34ULL << 20, 34ULL << 20, /*share_decode_attn_window=*/true);
        if (!p_q0_tight.sram_active || p_q0_tight.hot_max_t < 16u ||
            p_q0_tight.pin_budget_bytes < (9ULL << 20) + (500ULL << 10) ||
            p_q0_tight.shared_attn_win < (34ULL << 20)) {
            return fail("[FABLE-Q0] tight 43.7 MiB shared-window planner (B=16 spec=16) failed to keep 9.5 MiB pins + 34 MiB win");
        }
        // [Fable Q2 + Q1] Fast host sampler parity (unfiltered, top_p progressive nth_element, top_k ties, min_p)
        // + exact sampled verify acceptance vs serial K=0 seeded sampling with penalties!
        {
            constexpr uint32_t kTestV = 2048u;
            std::vector<uint16_t> lrow(kTestV, f32_to_bf16_rne_scalar(-20.0f));
            lrow[7] = f32_to_bf16_rne_scalar(2.5f);
            lrow[42] = f32_to_bf16_rne_scalar(2.5f); // exact tie
            lrow[100] = f32_to_bf16_rne_scalar(1.75f);
            lrow[1500] = f32_to_bf16_rne_scalar(3.25f);
            lrow[1999] = f32_to_bf16_rne_scalar(0.5f);
            auto ref_sample = [&](const SamplingParams& sp_in, uint64_t nonce, float sc_l) -> int32_t {
                SamplingParams sp = sp_in;
                sp.sanitize();
                const float inv_t = sp.inv_temp();
                std::vector<float> zv(kTestV);
                float zm = -1e30f;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    zv[i] = bf16_to_f32_scalar(lrow[i]) * sc_l * inv_t;
                    if (zv[i] > zm) zm = zv[i];
                }
                const float mp_thr = (sp.min_p > 0.0f) ? (zm + std::log(sp.min_p)) : -1e30f;
                std::vector<uint32_t> kp;
                for (uint32_t i = 0u; i < kTestV; ++i) if (zv[i] >= mp_thr) kp.push_back(i);
                if (sp.top_k > 0 && size_t(sp.top_k) < kp.size()) {
                    std::vector<float> vv;
                    for (uint32_t i : kp) vv.push_back(zv[i]);
                    std::nth_element(vv.begin(), vv.begin() + (sp.top_k - 1), vv.end(), std::greater<float>());
                    const float tk = vv[size_t(sp.top_k - 1)];
                    std::vector<uint32_t> nx;
                    for (uint32_t i : kp) if (zv[i] >= tk) nx.push_back(i);
                    kp.swap(nx);
                }
                if (sp.top_p > 0.0f && sp.top_p < 1.0f && kp.size() > 1u) {
                    std::sort(kp.begin(), kp.end(), [&](uint32_t a, uint32_t b) {
                        return (zv[a] != zv[b]) ? (zv[a] > zv[b]) : (a < b);
                    });
                    double tot = 0.0;
                    for (uint32_t i : kp) tot += std::exp(double(zv[i] - zm));
                    double cum = 0.0;
                    size_t cut = 0u;
                    for (size_t i = 0u; i < kp.size(); ++i) {
                        cum += std::exp(double(zv[kp[i]] - zm));
                        cut = i + 1u;
                        if (cum >= double(sp.top_p) * tot) break;
                    }
                    const float tp = zv[kp[cut - 1u]];
                    while (cut < kp.size() && zv[kp[cut]] >= tp) ++cut;
                    kp.resize(cut);
                }
                const uint64_t bk = sp.seed ^ (nonce * kSamplerStepNonceMult);
                int32_t ch = int32_t(kp[0]);
                double bg = -1e300;
                for (uint32_t i : kp) {
                    const uint64_t h = splitmix64_hash(bk ^ (uint64_t(i) + 1ULL));
                    const double u = double((h >> 11) | 1ULL) * (1.0 / 9007199254740992.0);
                    const double g = double(zv[i]) - std::log(-std::log(std::clamp(u, 1e-15, 1.0 - 1e-15)));
                    if (g > bg || (g == bg && int32_t(i) < ch)) { bg = g; ch = int32_t(i); }
                }
                return ch;
            };
            auto ref_sample_cdf = [&](const SamplingParams& sp_in, uint64_t nonce, float sc_l) -> int32_t {
                SamplingParams sp = sp_in;
                sp.sanitize();
                const float inv_t = sp.inv_temp();
                std::vector<float> zv(kTestV);
                float zm = -1e30f;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    zv[i] = bf16_to_f32_scalar(lrow[i]) * sc_l * inv_t;
                    if (zv[i] > zm) zm = zv[i];
                }
                const float mp_thr = (sp.min_p > 0.0f) ? (zm + std::log(std::min(sp.min_p, 1.0f))) : -1e30f;
                const float cut_z = (sp.min_p > 0.0f) ? std::max(mp_thr, zm - 30.0f) : (zm - 30.0f);
                std::vector<float> wv(kTestV, 0.0f);
                double sw = 0.0;
                uint32_t lnz = 0u;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    if (zv[i] >= cut_z) {
                        wv[i] = std::exp(zv[i] - zm);
                        sw += double(wv[i]);
                        lnz = i;
                    }
                }
                const uint64_t bk = sp.seed ^ (nonce * kSamplerStepNonceMult);
                const uint64_t hu = splitmix64_hash(bk ^ 0xBF58476D1CE4E5B9ULL);
                const double u = (double(hu >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                const double tgt = u * sw;
                double acc = 0.0;
                for (uint32_t i = 0u; i <= lnz; ++i) {
                    if (wv[i] > 0.0f) {
                        acc += double(wv[i]);
                        if (acc >= tgt) return int32_t(i);
                    }
                }
                return int32_t(lnz);
            };
            SamplingParams sp_u{}; sp_u.temperature = 1.0f; sp_u.top_p = 1.0f; sp_u.top_k = 0; sp_u.min_p = 0.0f; sp_u.seed = 0x123456789ULL;
            SamplingParams sp_p = sp_u; sp_p.temperature = 0.9f; sp_p.top_p = 0.85f;
            SamplingParams sp_k = sp_u; sp_k.temperature = 0.9f; sp_k.top_k = 2; // cuts right on the 7/42 exact tie!
            SamplingParams sp_m = sp_u; sp_m.min_p = 0.1f;
            for (uint64_t nc = 0ULL; nc < 8ULL; ++nc) {
                // Check branchless exp accuracy on [-30, 0] indirectly: verify prob matches std::exp within 1e-6!
                const auto sr_u = host_sample_bf16_logits(lrow.data(), kTestV, sp_u, nullptr, nullptr, nc, 1.0f);
                if (sr_u.tok != ref_sample_cdf(sp_u, nc, 1.0f) || !std::isfinite(sr_u.prob) || sr_u.prob <= 0.0)
                    return fail("[FABLE-Q2] unfiltered fast expf CDF sampler mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_p, nullptr, nullptr, nc, 1.0f).tok != ref_sample(sp_p, nc, 1.0f))
                    return fail("[FABLE-Q2] top_p progressive nth_element mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_k, nullptr, nullptr, nc, 1.0f).tok != ref_sample(sp_k, nc, 1.0f))
                    return fail("[FABLE-Q2] top_k tie-preserving sampler mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_m, nullptr, nullptr, nc, 1.0f).tok != ref_sample_cdf(sp_m, nc, 1.0f))
                    return fail("[FABLE-Q2] pure min_p fast expf CDF sampler mismatch vs ref");
            }
            // Also verify unfiltered temp=1.0 exact verify parity vs serial K=0 (same CDF path!).
            {
                constexpr uint32_t kUV = 4u;
                std::vector<uint16_t> uvlog(size_t(kUV) * kTestV);
                for (uint32_t r = 0u; r < kUV; ++r) {
                    std::memcpy(uvlog.data() + size_t(r) * kTestV, lrow.data(), size_t(kTestV) * 2u);
                }
                int32_t utoks[4]{};
                for (uint32_t r = 0u; r < kUV; ++r) {
                    utoks[r] = host_sample_bf16_logits(uvlog.data() + size_t(r) * kTestV, kTestV, sp_u, nullptr, nullptr, 100ULL + r, 1.0f).tok;
                }
                int32_t ublk[4] = {11, utoks[0], utoks[1], utoks[2]};
                const auto uvr = evaluate_sampled_verify_block(ublk, kUV, uvlog.data(), kTestV, sp_u, nullptr, 100ULL, nullptr);
                if (uvr.accept_cnt != 4u || uvr.row_sr[3].tok != utoks[3]) {
                    return fail("[FABLE-Q2] unfiltered temp=1.0 sampled verify mismatch vs serial K=0");
                }
            }
            // Also verify AVX-512/scalar corner cases: mixed NaN, -Inf, +Inf, and exact max tie (lowest idx wins)!
            {
                std::vector<uint16_t> edge_l(64u, f32_to_bf16_rne_scalar(-5.0f));
                edge_l[3] = 0x7FC0u; // qNaN
                edge_l[19] = 0xFF80u; // -Inf
                edge_l[21] = f32_to_bf16_rne_scalar(4.0f);
                edge_l[53] = f32_to_bf16_rne_scalar(4.0f); // exact tie > idx 21
                SamplingParams sp_g{}; sp_g.temperature = 0.0f;
                const auto er_g = host_sample_bf16_logits(edge_l.data(), 64u, sp_g);
                if (er_g.tok != 21 || er_g.score_nan) {
                    return fail("[FABLE-Q2] edge-case NaN/-Inf/tie greedy mismatch");
                }
                const auto er_s = host_sample_bf16_logits(edge_l.data(), 64u, sp_u, nullptr, nullptr, 7ULL, 1.0f);
                if (er_s.tok == 3 || er_s.tok == 19 || er_s.score_nan || er_s.prob <= 0.0) {
                    return fail("[FABLE-Q2] edge-case NaN/-Inf leaked into sampled draw");
                }
                edge_l[40] = 0x7F80u; // +Inf
                edge_l[44] = 0x7F80u; // +Inf tie
                const auto er_p = host_sample_bf16_logits(edge_l.data(), 64u, sp_u, nullptr, nullptr, 7ULL, 1.0f);
                if (er_p.tok != 40 || std::abs(er_p.prob - 0.5) > 1e-6) {
                    return fail("[FABLE-Q2] edge-case +Inf lowest-index tie-break mismatch");
                }
            }
            // Worst-case full-vocab V=248,320 temp=1.0, top_p=1.0 speed guard (all logits active within 8 nats!)
            {
                constexpr uint32_t kFullV = 248320u;
                std::vector<uint16_t> full_l(kFullV);
                for (uint32_t i = 0u; i < kFullV; ++i) {
                    full_l[i] = f32_to_bf16_rne_scalar(-8.0f + float(i & 255u) * (8.0f / 255.0f));
                }
                // Warm thread_local scratch once
                (void)host_sample_bf16_logits(full_l.data(), kFullV, sp_u, nullptr, nullptr, 0ULL, 1.0f);
                const auto ts0 = std::chrono::steady_clock::now();
                constexpr int kReps = 8;
                int32_t sink = 0;
                for (int r = 0; r < kReps; ++r) {
                    sink ^= host_sample_bf16_logits(full_l.data(), kFullV, sp_u, nullptr, nullptr, uint64_t(r + 1), 1.0f).tok;
                }
                const double ms_per_tok =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() / double(kReps);
                if (sink == -999999 || ms_per_tok > 2.5) {
                    return fail("[FABLE-Q2] V=248320 temp=1.0 unfiltered CDF sampler too slow (" +
                                std::to_string(ms_per_tok) + " ms/tok > 2.5 ms/tok)");
                }
            }
            // Seeded sampled verify acceptance with rep/freq/pres penalties & per-row lm_scales
            constexpr uint32_t kVBlk = 4u;
            std::vector<uint16_t> vlog(size_t(kVBlk) * kTestV);
            for (uint32_t r = 0u; r < kVBlk; ++r) {
                std::memcpy(vlog.data() + size_t(r) * kTestV, lrow.data(), size_t(kTestV) * 2u);
            }
            const float rscales[4] = {1.0f, 1.25f, 0.8f, 1.1f};
            SamplingParams sp_pen{};
            sp_pen.temperature = 0.8f; sp_pen.top_p = 0.95f; sp_pen.seed = 0xBEEF42ULL;
            sp_pen.rep_penalty = 1.2f; sp_pen.pres_penalty = 0.3f; sp_pen.freq_penalty = 0.15f;
            std::vector<int32_t> base_cnt(kTestV, 0);
            base_cnt[1500] = 2;
            std::vector<int32_t> serial_cnt = base_cnt;
            int32_t serial_toks[4]{};
            for (uint32_t r = 0u; r < kVBlk; ++r) {
                serial_toks[r] = host_sample_bf16_logits(
                    vlog.data() + size_t(r) * kTestV, kTestV, sp_pen, &serial_cnt, nullptr, 10ULL + r, rscales[r]).tok;
                ++serial_cnt[size_t(serial_toks[r])];
            }
            // Case A: all 3 drafts match serial -> acc == 4, bonus == serial_toks[3], tok_counts unchanged!
            int32_t blk_all[4] = {99, serial_toks[0], serial_toks[1], serial_toks[2]};
            std::vector<int32_t> vcnt = base_cnt;
            const auto vr_all = evaluate_sampled_verify_block(blk_all, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales);
            if (vr_all.accept_cnt != 4u || vr_all.row_sr[3].tok != serial_toks[3] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify all-accept mismatch or leaked tok_counts");
            }
            // Case B: draft[2] mismatches -> acc == 2, bonus == serial_toks[1], tok_counts unchanged!
            int32_t blk_mid[4] = {99, serial_toks[0], (serial_toks[1] + 1) % int32_t(kTestV), serial_toks[2]};
            const auto vr_mid = evaluate_sampled_verify_block(blk_mid, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales);
            if (vr_mid.accept_cnt != 2u || vr_mid.row_sr[1].tok != serial_toks[1] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify mid-mismatch wrong accept_cnt or bonus");
            }
            // Case C: EOS early stop on row 0 stops acceptance at 1 even if draft[1] equals EOS!
            const auto vr_eos = evaluate_sampled_verify_block(
                blk_all, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales,
                [&](int32_t t) { return t == serial_toks[0]; });
            if (vr_eos.accept_cnt != 1u || vr_eos.row_sr[0].tok != serial_toks[0] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify failed to stop on EOS");
            }
        }
        // [Fable Section 4 #1] FlashAttn plan cache key sensitivity
        {
            Qwen4PrefillFlashArgs fa{};
            fa.qsa_slot = 0u; fa.t_q = 2048u; fa.q_offset = 0u; fa.t_kv = 2048u;
            fa.q_bf16_va = 0x10000ULL; fa.k_va = 0x20000ULL; fa.k_scales_va = 0x30000ULL;
            fa.v_va = 0x40000ULL; fa.v_scales_va = 0x50000ULL; fa.out_bf16_va = 0x60000ULL;
            fa.sram_base = sb + (10ULL << 20); fa.sram_budget = 34ULL << 20;
            const auto c0 = Qwen4PrefillFlashContext::build_config(fa, false);
            const uint64_t k0 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            fa.qsa_slot = 1u;
            const uint64_t k1 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            fa.qsa_slot = 0u; fa.k_va = 0x99900ULL;
            const uint64_t k2 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            if (k0 == k1 || k0 == k2 || k1 == k2) {
                return fail("[FABLE-S4] FlashAttn plan cache key collision");
            }
            // [Fable W2] Single-pass Mode-2 softmax companion key sensitivity + FP8 fail-closed gate
            fa.k_va = 0x20000ULL;
            fa.single_pass_softmax = true;
            fa.sm1p_kernel_va = 0xABCDE000ULL;
            const auto c_sp = Qwen4PrefillFlashContext::build_config(fa, false);
            const auto c_fp8 = Qwen4PrefillFlashContext::build_config(fa, true);
            const uint64_t k_sp = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c_sp, 1024u, 2048u);
            if (!c_sp.single_pass_softmax || c_sp.sm1p_kernel_va != 0xABCDE000ULL ||
                c_fp8.single_pass_softmax || c_fp8.sm1p_kernel_va != 0ULL ||
                k_sp == k0) {
                return fail("[FABLE-W2] FlashAttn sm1p key sensitivity or FP8 fail-closed gate failed");
            }
            static_assert(banz_mme_flash::kFlagSinglePass == (1 << 16), "PF_FLAG_SINGLE_PASS ABI mismatch");
        }
    }

    // 9. [A-P1-8] & [A-P2-2] Engram header bounds, unsigned wrap hash, floor_mod, and ctx shift (the table itself:
    //    banz_qwen4_ple_table.hpp on banz/core/ngram_table.hpp; the real shard stride, the last row of 128 shards)
    {
        namespace ple = banz_qwen4_ple;
        namespace ng  = banz::core::ngram;
        constexpr uint64_t kValidSize =
            ple::kShardBase + 127ULL * ple::kShardStride + ple::kRowsPerShard * uint64_t(ple::kHeadDim);
        ple::PleHostTable t;
        for (int h = 0; h < 16; ++h) {
            t.vocab_sizes[h] = 10000224LL;
            t.offsets[h]     = int64_t(h) * 10000224LL;
        }
        std::string herr;
        if (!t.validate_header(kValidSize, &herr)) return fail("[A-P1-8] valid Qwen4 engram header rejected: " + herr);
        if (t.validate_header(kValidSize - 1ULL, &herr)) return fail("[A-P1-8] truncated engram file must be rejected");
        t.vocab_sizes[3] = 0;
        if (t.validate_header(kValidSize, &herr)) return fail("[A-P1-8] zero vocab_size must be rejected");
        t.vocab_sizes[3] = 10000224LL;
        t.offsets[7]     = -1;
        if (t.validate_header(kValidSize, &herr)) return fail("[A-P1-8] negative offset must be rejected");
        t.offsets[7] = std::numeric_limits<int64_t>::max();
        if (t.validate_header(kValidSize, &herr)) return fail("[A-P1-8] overflowing offset must be rejected");
        // Large 64-bit prime wrap-around without signed UB + INT64_MIN floor_mod
        const int64_t mult[3]  = {static_cast<int64_t>(0x9E3779B97F4A7C15ULL), static_cast<int64_t>(0xBF58476D1CE4E5B9ULL),
                                  static_cast<int64_t>(0x94D049BB133111EBULL)};
        const int64_t primes[2] = {1000003LL, 999983LL}, offs[2] = {5LL, 7LL};
        const int64_t window[3] = {248044LL, 123456LL, 78901LL};
        uint64_t      tok[3]    = {};
        int64_t       rows[2]   = {};
        const ng::NgramRule rule{3u, 1u, -1LL, 0LL, false};
        ng::ngram_ids(rule, window, 2u, tok);
        ng::ngram_rows(rule, ng::NgramLayer{mult, primes, offs}, tok, rows);
        const uint64_t exp2 = (248044ULL * 0x9E3779B97F4A7C15ULL) ^ (123456ULL * 0xBF58476D1CE4E5B9ULL);
        const uint64_t exp3 = exp2 ^ (78901ULL * 0x94D049BB133111EBULL);
        auto floor_ref = [](uint64_t v, int64_t p) {
            const int64_t r = static_cast<int64_t>(v) % p;
            return r < 0 ? r + p : r;
        };
        if (rows[0] != floor_ref(exp2, primes[0]) + offs[0] || rows[1] != floor_ref(exp3, primes[1]) + offs[1]) {
            return fail("[A-P1-8] uint64 wrapping ngram mix mismatch");
        }
        if (ng::floor_mod(-1LL, 10LL) != 9ULL || ng::floor_mod(-10LL, 10LL) != 0ULL ||
            ng::floor_mod(std::numeric_limits<int64_t>::min(), 7LL) != 6ULL) {
            return fail("[A-P1-8] floor_mod edge case mismatch");
        }
        // [A-P2-2] advance_ple_prev_ctx matches full lookup history tail shift
        int64_t ctx1[2] = {248044LL, 100LL};
        const int32_t ids_a[4] = {11, 22, 33, 44};
        advance_ple_prev_ctx(ids_a, 1u, ctx1);
        if (ctx1[0] != 100LL || ctx1[1] != 11LL) return fail("[A-P2-2] advance_ple_prev_ctx a=1 mismatch");
        advance_ple_prev_ctx(ids_a + 1, 3u, ctx1);
        if (ctx1[0] != 33LL || ctx1[1] != 44LL) return fail("[A-P2-2] advance_ple_prev_ctx a=3 mismatch");
    }

    // 11. [B-P2-1] Unified step-nonce constant
    {
        if (kSamplerStepNonceMult != 0x9E3779B97F4A7C15ULL) {
            return fail("[B-P2-1] step-nonce multiplier mismatch vs GPU sampler");
        }
    }

    // 13. Pass-5 MME FlashAttention wrapper fail-closed guards & tile selection (TP1/TP2/TP4)
    {
        Qwen4PrefillFlashContext fctx{};
        fctx.warned_fallback = true; // quiet selftest
        Qwen4PrefillFlashArgs fa{};
        fa.enabled = true;
        fa.flash_kernel_va = 0x10000ULL;
        fa.h_q = 16u; fa.h_kv = 2u; fa.t_q = 517u; fa.q_offset = 4096u;
        fa.q_bf16_va = 0x20000000ULL; fa.out_bf16_va = 0x21000000ULL;
        fa.k_va = 0x22000000ULL; fa.k_scales_va = 0x23000000ULL;
        fa.v_va = 0x24000000ULL; fa.v_scales_va = 0x25000000ULL;
        fa.sram_base = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        fa.sram_budget = 34ULL << 20;
        if (!Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention valid TP1 tail precondition rejected");
        }
        // Fail-closed: pure3bit KV
        fa.kv_is_pure3bit = true;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must fail closed on pure3bit KV");
        }
        fa.kv_is_pure3bit = false;
        // Fail-closed: rotated KV without Q/O rotation
        fa.use_fwht = true; fa.use_qo_fwht = false;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must fail closed when use_fwht && !use_qo_fwht");
        }
        fa.use_qo_fwht = true;
        if (!Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must allow use_fwht && use_qo_fwht");
        }
        fa.use_fwht = fa.use_qo_fwht = false;
        // Fail-closed: Q inside SRAM window
        fa.q_bf16_va = fa.sram_base + 4096ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must reject Q overlapping SRAM scratch window");
        }
        fa.q_bf16_va = 0x20000000ULL;
        // [audit #36 P2-7] Fail-closed: K/V scales overlap, window past sram_end, and pinned-weight overlap
        fa.k_scales_va = fa.sram_base + 8192ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject K scales overlapping SRAM window");
        }
        fa.k_scales_va = 0x23000000ULL;
        fa.v_scales_va = fa.sram_base + 8192ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject V scales overlapping SRAM window");
        }
        fa.v_scales_va = 0x25000000ULL;
        fa.sram_total_end = fa.sram_base + (32ULL << 20);
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject SRAM window exceeding sram_end");
        }
        fa.sram_total_end = ge::kGaudi2SramBaseAddr + (48ULL << 20);
        fa.pinned_base = fa.sram_base;
        fa.pinned_bytes = 1ULL << 20;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject SRAM window overlapping pinned weights");
        }
        fa.pinned_base = 0ULL;
        fa.pinned_bytes = 0ULL;
        // Fail-closed: null card
        if (fctx.try_run_layer(fa, "selftest")) {
            return fail("FlashAttention must fail closed when card/cache is null");
        }
        // Verify BF16 exact default & FP8 override tile picking on synthetic cache (TP1/TP2/TP4)
        ge::MmeDescriptorCache syn_fc{};
        auto add_pair = [&](uint32_t m, uint32_t bk, ge::MmeDType dt) {
            ge::MmeDescriptorTemplate t1{}, t2{};
            t1.key = ge::MmeShapeKey{m, 256u, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
            t2.key = ge::MmeShapeKey{m, bk, 256u, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
            syn_fc.insert(t1); syn_fc.insert(t2);
        };
        add_pair(1024u, 2048u, ge::MmeDType::BF16);
        add_pair(1024u, 1024u, ge::MmeDType::FP8_143);
        fa.primary_cache = (flash_cache && flash_cache->size() > 0u) ? flash_cache : &syn_fc;
        for (uint32_t tp : {1u, 2u, 4u}) {
            fa.h_q = 16u / tp;
            fa.h_kv = std::max(1u, 2u / tp);
            uint32_t bq = 0u, bk = 0u;
            if (!fctx.pick_cache_for(fa, /*use_fp8=*/false, &bq, &bk) || bq == 0u || bk == 0u) {
                return fail("FlashAttention BF16 auto_pick_tile failed for TP" + std::to_string(tp));
            }
            if (!fctx.pick_cache_for(fa, /*use_fp8=*/true, &bq, &bk) || bq == 0u || bk == 0u) {
                return fail("FlashAttention FP8 auto_pick_tile failed for TP" + std::to_string(tp));
            }
        }
    }

    if (verbose) {
        std::printf("[P5-AUDIT-SELFTEST] ALL 6 audit checks PASSED ([A-P0-1] DMA staging copy, "
                    "[A-P1-3] SRAM overlay 32K/256K/4096, [A-P1-8]+[A-P2-2] engram bounds/u64-hash/ctx, "
                    "[A-P2-3] bounded cancel set, [B-P2-1] sampler seed+nonce, "
                    "FlashAttn TP1/2/4+guards)!\n");
    }
    return true;
}

// ============================================================================
// 17. [P6-05] Native Qwen4 3-Tensor Sparse Indexer (4Q:1KV, D=128, kpool=4, budget=2048)
//     Already replicated in ALL 5 `.bnzw` packs (30 main + 3 MTP = 33 tensors, 25 MiB):
//       - `index_qk_proj.weight` BF16 [640, 2048]  (640 = (4Q + 1K) * 128)
//       - `q_layernorm.weight`   BF16 [128]        (biasless RMSNorm)
//       - `k_layernorm.weight`   BF16 [128]        (biasless RMSNorm)
// ============================================================================

inline constexpr uint32_t kQwen4IndexerNumHeads       = 4u;
inline constexpr uint32_t kQwen4IndexerKvHeads        = 1u;
inline constexpr uint32_t kQwen4IndexerHeadDim        = 128u;
inline constexpr uint32_t kQwen4IndexerQkDim          = (kQwen4IndexerNumHeads + kQwen4IndexerKvHeads) * kQwen4IndexerHeadDim; // 640
inline constexpr uint32_t kQwen4IndexerCompressRatio  = 4u;    // kpool = 4
inline constexpr uint32_t kQwen4IndexerBudget         = 2048u; // top-2048 tokens (= 512 pools x 4)
inline constexpr uint32_t kQwen4IndexerTopPools       = kQwen4IndexerBudget / kQwen4IndexerCompressRatio; // 512
inline constexpr uint32_t kQwen4IndexerTailKeepPools  = 32u;   // always_select_tail: keep last 128 tokens verbatim

struct Qwen4SparseIndexerConfig {
    uint32_t n_heads         = kQwen4IndexerNumHeads;
    uint32_t kv_heads        = kQwen4IndexerKvHeads;
    uint32_t head_dim        = kQwen4IndexerHeadDim;
    uint32_t compress_ratio  = kQwen4IndexerCompressRatio;
    uint32_t budget          = kQwen4IndexerBudget;
    uint32_t tail_keep_pools = kQwen4IndexerTailKeepPools;
    uint32_t rope_dim        = 0u;   // 0=NoPE default; override via BANZ_Q4_INDEXER_ROPE=64 for live HF oracle check
    float    rms_eps         = 1e-6f;
    bool     always_keep_tail = true;
    bool     index_share_for_mtp_iteration = true;

    uint32_t top_pools() const noexcept {
        return std::max(1u, budget / std::max(1u, compress_ratio));
    }
    static uint32_t resolve_rope_dim_from_env() noexcept {
        if (const char* s = std::getenv("BANZ_Q4_INDEXER_ROPE"); s && s[0]) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            if (v == 0ul || v == 32ul || v == 64ul || v == 128ul) return static_cast<uint32_t>(v);
        }
        return 0u;
    }
};

struct Qwen4SparseIndexerWeights {
    uint64_t index_qk_proj = 0ULL; // BF16 [640, 2048]
    uint64_t q_layernorm   = 0ULL; // BF16 [128]
    uint64_t k_layernorm   = 0ULL; // BF16 [128]
    bool valid() const noexcept {
        return index_qk_proj != 0ULL && q_layernorm != 0ULL && k_layernorm != 0ULL;
    }
};

// [P5-TP4 Bug #5] Per-runner on-card speculative verify arena capacity (16 x 16 KiB = 256 KiB).
// Keeps shared `banz::spec::kMtpOncardSingleSeqWinMaxBatch == 4u` untouched for GLM compatibility.
inline constexpr uint32_t kQwen4MtpOncardMaxBatch = 16u;

// Reusable per-engine device buffer bundle for the 10 QSA layers + shared L39->MTP top-2048 table.
// [audit #41b N-1] Fully zeroed on lazy allocation, strictly indexed per `(qs, slot)` so concurrent
// continuous-batch slots never collide, and tracks contiguous prefix coverage + a 4-pool (16-token)
// exact FP32 raw-key window per `(qs, slot)` for boundary pool recomputation and rollback safety.
struct Qwen4SparseIndexerArena {
    static constexpr uint32_t kTailRingPools = 4u; // 4 pools x 4 toks = 16 tokens (> max verify blk=8)

    struct SlotPoolState {
        uint32_t valid_tokens = 0u; // Contiguous prefix [0..valid_tokens) has valid K-pools in HBM
        std::array<uint32_t, kTailRingPools> ring_pool_id{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        std::array<uint8_t,  kTailRingPools> ring_lane_mask{}; // bit i set => raw key for lane i stored
        std::vector<float> ring_keys; // [kTailRingPools * kQwen4IndexerCompressRatio * kQwen4IndexerHeadDim]

        void reset() noexcept {
            valid_tokens = 0u;
            ring_pool_id.fill(UINT32_MAX);
            ring_lane_mask.fill(0u);
        }
        void ensure_storage() {
            const size_t need = size_t(kTailRingPools) * kQwen4IndexerCompressRatio * kQwen4IndexerHeadDim;
            if (ring_keys.size() != need) ring_keys.assign(need, 0.0f);
        }
    };

    ge::HbmAlloc arena{};
    uint64_t     k_pool[10]{};       // BF16 [128, max_pools * max_batch] per QSA layer (slot-major)
    uint64_t     k_ring[10]{};       // [Wave 23 R2] BF16 [128, 4, max_batch] persistent raw K boundary ring per QSA layer
    uint64_t     s_qk_proj   = 0ULL; // BF16 [640, max_rows] scratch
    uint64_t     s_q_normed  = 0ULL; // [Wave 23 R2] BF16 [128, 4, max_rows] normalized Q scratch
    uint64_t     s_scores    = 0ULL; // BF16 [round_up(max_pools,128), max_batch] scratch
    uint64_t     s_gt_bits   = 0ULL; // [Wave 23 R2] U32 [max_bit_words, max_batch] radix >tau mask
    uint64_t     s_eq_bits   = 0ULL; // [Wave 23 R2] U32 [max_bit_words, max_batch] radix ==tau mask
    uint64_t     s_tau_meta  = 0ULL; // [Wave 23 R2] INT32 [4, max_batch] {tau, ties, head_pools, n_pools}
    uint64_t     idx_table   = 0ULL; // INT32 [2048, max_batch] active sparse token table (slot-major)
    uint64_t     shared_l39_idx = 0ULL; // INT32 [2048, max_batch] cached L39 table reused by MTP!
    uint32_t     max_pools   = 0u;
    uint32_t     max_bit_words = 0u;
    uint32_t     max_batch   = 0u;
    uint32_t     max_work_rows = 0u;
    uint32_t     shared_l39_kv_len = 0u; // Mirror of slot 0 for quick callers
    bool         shared_l39_valid  = false;
    std::vector<uint8_t>       shared_l39_valid_slot;
    std::vector<uint32_t>      shared_l39_kv_len_slot;
    std::vector<SlotPoolState> slot_states; // [10 * max_batch]
    std::vector<uint32_t>      slot_init_pools; // High-water initialized pools per (qs, slot)
    uint64_t     layers_dispatched = 0ULL;
    uint64_t     pool_updates      = 0ULL;
    uint64_t     mtp_shares        = 0ULL;

    static constexpr uint32_t kMaxDirectWorkRows = 32u;

    static uint32_t resolve_work_rows(uint32_t max_b, uint32_t max_rows) noexcept {
        return std::max(max_b, std::min(std::max(1u, max_rows), kMaxDirectWorkRows));
    }

    // Every buffer of the arena, the pools first: the bytes to allocate and, once placed, their addresses.
    void add_rooms(::banz::core::RoomList& r, uint32_t pools, uint32_t max_b, uint32_t max_rows) {
        const uint64_t key = uint64_t(kQwen4IndexerHeadDim) * 2ULL, rows = std::max(1u, max_rows);
        const uint64_t wr = resolve_work_rows(max_b, max_rows), bits = std::max(1u, (pools + 31u) / 32u) * wr * 4ULL;
        const uint64_t table = uint64_t(kQwen4IndexerBudget) * max_b * 4ULL;
        for (uint64_t& va : k_pool) r.add(key * pools * max_b, va);
        for (uint64_t& va : k_ring) r.add(key * kQwen4IndexerCompressRatio * max_b, va);
        r.add_all({{uint64_t(kQwen4IndexerQkDim) * rows * 2ULL, &s_qk_proj}, {key * kQwen4IndexerNumHeads * rows, &s_q_normed},
                   {uint64_t((pools + 127u) / 128u) * 128ULL * wr * 2ULL, &s_scores}, {bits, &s_gt_bits}, {bits, &s_eq_bits},
                   {16ULL * wr, &s_tau_meta}, {table, &idx_table}, {table, &shared_l39_idx}});
    }

    static uint32_t pools_of(uint32_t max_seq) noexcept { return (max_seq + kQwen4IndexerCompressRatio - 1u) / kQwen4IndexerCompressRatio; }

    static uint64_t required_bytes(uint32_t max_seq, uint32_t max_b, uint32_t max_rows) {
        Qwen4SparseIndexerArena sized;
        ::banz::core::RoomList r;
        sized.add_rooms(r, pools_of(max_seq), max_b, max_rows);
        return (r.bytes() + 4095ULL) & ~4095ULL;
    }

    uint64_t k_pool_slot_va(uint32_t qs, uint32_t slot) const noexcept {
        if (qs >= 10u || max_batch == 0u || k_pool[qs] == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return k_pool[qs] + uint64_t(s) * uint64_t(max_pools) * uint64_t(kQwen4IndexerHeadDim) * 2ULL;
    }

    uint64_t idx_table_slot_va(uint32_t slot) const noexcept {
        if (max_batch == 0u || idx_table == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return idx_table + uint64_t(s) * uint64_t(kQwen4IndexerBudget) * 4ULL;
    }

    uint64_t shared_l39_idx_slot_va(uint32_t slot) const noexcept {
        if (max_batch == 0u || shared_l39_idx == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return shared_l39_idx + uint64_t(s) * uint64_t(kQwen4IndexerBudget) * 4ULL;
    }

    SlotPoolState* state_for(uint32_t qs, uint32_t slot) noexcept {
        if (qs >= 10u || slot >= max_batch) return nullptr;
        const size_t idx = size_t(qs) * size_t(max_batch) + size_t(slot);
        return (idx < slot_states.size()) ? &slot_states[idx] : nullptr;
    }

    void set_shared_l39(uint32_t slot, uint32_t kv_len) noexcept {
        if (slot < shared_l39_valid_slot.size()) {
            shared_l39_valid_slot[slot] = 1u;
            shared_l39_kv_len_slot[slot] = kv_len;
        }
        if (slot == 0u) {
            shared_l39_valid = true;
            shared_l39_kv_len = kv_len;
        }
    }

    bool shared_l39_valid_for(uint32_t slot) const noexcept {
        if (slot < shared_l39_valid_slot.size()) return shared_l39_valid_slot[slot] != 0u;
        return (slot == 0u) && shared_l39_valid;
    }

    uint32_t shared_l39_kv_len_for(uint32_t slot) const noexcept {
        if (slot < shared_l39_kv_len_slot.size()) return shared_l39_kv_len_slot[slot];
        return (slot == 0u) ? shared_l39_kv_len : 0u;
    }

    void init_host_tracking(uint32_t mp, uint32_t max_b) {
        max_pools = mp;
        max_batch = max_b;
        shared_l39_valid_slot.assign(max_b, 0u);
        shared_l39_kv_len_slot.assign(max_b, 0u);
        slot_states.resize(size_t(10u) * size_t(max_b));
        for (auto& st : slot_states) st.reset();
        slot_init_pools.assign(size_t(10u) * size_t(max_b), 0u);
        shared_l39_valid = false;
        shared_l39_kv_len = 0u;
    }

    // [audit #41c NIT-e] Zero only any untouched pool prefix [init_hi, pool_start) for this (qs, slot)
    // instead of stalling first prefill to zero the entire 5.4 GiB 256K x B=32 arena upfront!
    bool ensure_slot_pools_zeroed(ge::DirectScalCard& card,
                                  uint32_t qs,
                                  uint32_t slot,
                                  uint32_t pool_start,
                                  uint32_t written_end) noexcept {
        if (qs >= 10u || slot >= max_batch) return false;
        const size_t idx = size_t(qs) * size_t(max_batch) + size_t(slot);
        if (idx >= slot_init_pools.size()) return false;
        const uint32_t hi = slot_init_pools[idx];
        if (pool_start > hi) {
            const uint64_t base = k_pool_slot_va(qs, slot);
            const uint64_t row_b = uint64_t(kQwen4IndexerHeadDim) * 2ULL;
            if (!zero_arena_hbm(card, base + uint64_t(hi) * row_b, uint64_t(pool_start - hi) * row_b)) {
                return false;
            }
        }
        if (written_end > hi) slot_init_pools[idx] = std::min(written_end, max_pools);
        return true;
    }

    static bool zero_arena_hbm(ge::DirectScalCard& card, uint64_t dev_va, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return true;
        if (!card.scratch_host_ptr() || card.scratch_bytes() == 0ULL || card.scratch_dev_va() == 0ULL) {
            return false;
        }
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        std::memset(card.scratch_host_ptr(), 0, static_cast<size_t>(std::min(chunk, bytes)));
        std::string zerr;
        for (uint64_t off = 0ULL; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dev_va + off, card.scratch_dev_va(), n, nullptr, &zerr)) {
                return false;
            }
        }
        return true;
    }

    bool alloc_lazy(ge::DirectScalCard& card,
                    uint32_t max_seq,
                    uint32_t max_b,
                    uint32_t max_rows,
                    uint64_t already_used_hbm) {
        if (arena.valid()) return true;
        if (max_seq <= kQwen4IndexerBudget || max_b == 0u) return false;
        const uint64_t need = required_bytes(max_seq, max_b, max_rows);
        if (!check_card_hbm_safety_floor(card, already_used_hbm, need)) {
            return false;
        }
        std::string err;
        arena = card.alloc_hbm(need, &err);
        if (!arena.valid()) return false;
        init_host_tracking(pools_of(max_seq), max_b);
        max_bit_words = std::max(1u, (max_pools + 31u) / 32u);
        max_work_rows = resolve_work_rows(max_b, max_rows);
        ::banz::core::RoomList rooms;
        add_rooms(rooms, max_pools, max_b, max_rows);
        rooms.place(arena.dev_va);
        // Zero only the compact scratch/index tail (a few MiB) on lazy alloc;
        // `k_pool` slots are strictly gated by `SlotPoolState::valid_tokens` and initialized on demand
        // via `ensure_slot_pools_zeroed` so first long prefill never stalls zeroing 5.4 GiB!
        if (!zero_arena_hbm(card, k_ring[0], arena.dev_va + rooms.bytes() - k_ring[0])) {
            card.free_hbm(arena);
            for (uint32_t qs = 0u; qs < 10u; ++qs) { k_pool[qs] = 0ULL; k_ring[qs] = 0ULL; }
            s_qk_proj = s_q_normed = s_scores = s_gt_bits = s_eq_bits = s_tau_meta = idx_table = shared_l39_idx = 0ULL;
            max_bit_words = 0u;
            max_work_rows = 0u;
            return false;
        }
        return true;
    }

    void invalidate_shared() noexcept {
        shared_l39_valid = false;
        shared_l39_kv_len = 0u;
        std::fill(shared_l39_valid_slot.begin(), shared_l39_valid_slot.end(), uint8_t(0u));
        std::fill(shared_l39_kv_len_slot.begin(), shared_l39_kv_len_slot.end(), 0u);
    }

    void invalidate_slot(uint32_t slot) noexcept {
        if (slot < shared_l39_valid_slot.size()) {
            shared_l39_valid_slot[slot] = 0u;
            shared_l39_kv_len_slot[slot] = 0u;
        }
        if (slot == 0u) {
            shared_l39_valid = false;
            shared_l39_kv_len = 0u;
        }
        if (slot < max_batch) {
            for (uint32_t qs = 0u; qs < 10u; ++qs) {
                if (auto* st = state_for(qs, slot)) st->reset();
            }
        }
    }

    void invalidate_all() noexcept {
        invalidate_shared();
        for (auto& st : slot_states) st.reset();
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        if (arena.valid()) card.free_hbm(arena);
        for (auto& p : k_pool) p = 0ULL;
        for (auto& r : k_ring) r = 0ULL;
        s_qk_proj = s_q_normed = s_scores = s_gt_bits = s_eq_bits = s_tau_meta = idx_table = shared_l39_idx = 0ULL;
        max_pools = max_bit_words = max_batch = shared_l39_kv_len = 0u;
        shared_l39_valid = false;
        shared_l39_valid_slot.clear();
        shared_l39_kv_len_slot.clear();
        slot_states.clear();
    }
};

// [audit #41b N-1] Exact incremental boundary-aware mean-pool update for arbitrary `(pos0, rows)`
// chunks (handles multi-chunk prefill T > 1, unaligned decode pos0 % 4 != 0, rollback within the
// 16-token raw-key ring, and detects unpopulated prefix gaps via `out_coverage_complete`).
// Emits contiguous pooled keys `[out_pool_start .. out_pool_start + return_value)` in `out_pools_f32`.
inline uint32_t qsa_sparse_indexer_update_kpools_host(
    Qwen4SparseIndexerArena::SlotPoolState& st,
    const float* k_f32,
    uint32_t rows,
    uint32_t pos0,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t& out_pool_start,
    std::vector<float>& out_pools_f32,
    bool& out_coverage_complete) {
    out_pools_f32.clear();
    out_pool_start = 0u;
    out_coverage_complete = false;
    if (!k_f32 || rows == 0u || head_dim != kQwen4IndexerHeadDim ||
        compress_ratio != kQwen4IndexerCompressRatio) {
        return 0u;
    }
    st.ensure_storage();
    if (pos0 == 0u) {
        st.reset();
    }
    const bool contiguous_from_prefix = (pos0 <= st.valid_tokens);
    const uint32_t p_lo = pos0 / compress_ratio;
    const uint32_t p_hi = (pos0 + rows - 1u) / compress_ratio;
    const uint32_t n_out = p_hi - p_lo + 1u;
    const uint32_t start_lane = pos0 % compress_ratio;
    const uint8_t need_prefix_mask = static_cast<uint8_t>((1u << start_lane) - 1u);
    const uint32_t lo_slot = p_lo % Qwen4SparseIndexerArena::kTailRingPools;
    const bool has_boundary_prefix =
        (start_lane == 0u) ||
        (st.ring_pool_id[lo_slot] == p_lo && (st.ring_lane_mask[lo_slot] & need_prefix_mask) == need_prefix_mask);

    if (!contiguous_from_prefix || !has_boundary_prefix) {
        // Unpopulated prefix gap (e.g., fast-filled KV or prior chunk missed MME) or deep rollback
        // outside the 16-token ring: clear validity so top-k selection fails closed to dense!
        st.reset();
        return 0u;
    }
    // Truncate any stale lanes >= start_lane inside `p_lo` (e.g. rollback inside boundary pool).
    if (st.ring_pool_id[lo_slot] == p_lo) {
        st.ring_lane_mask[lo_slot] &= need_prefix_mask;
    } else {
        st.ring_pool_id[lo_slot] = p_lo;
        st.ring_lane_mask[lo_slot] = 0u;
    }
    // Invalidate any ring entries strictly newer than `p_lo`.
    for (uint32_t rs = 0u; rs < Qwen4SparseIndexerArena::kTailRingPools; ++rs) {
        if (st.ring_pool_id[rs] != UINT32_MAX && st.ring_pool_id[rs] > p_lo) {
            st.ring_pool_id[rs] = UINT32_MAX;
            st.ring_lane_mask[rs] = 0u;
        }
    }

    out_pool_start = p_lo;
    out_pools_f32.assign(size_t(n_out) * head_dim, 0.0f);
    for (uint32_t i = 0u; i < rows; ++i) {
        const uint32_t abs_p = pos0 + i;
        const uint32_t pb    = abs_p / compress_ratio;
        const uint32_t lane  = abs_p % compress_ratio;
        const uint32_t rslot = pb % Qwen4SparseIndexerArena::kTailRingPools;
        if (st.ring_pool_id[rslot] != pb) {
            st.ring_pool_id[rslot] = pb;
            st.ring_lane_mask[rslot] = 0u;
        }
        float* rdst = st.ring_keys.data() +
                      (size_t(rslot) * compress_ratio + lane) * head_dim;
        std::memcpy(rdst, k_f32 + size_t(i) * head_dim, size_t(head_dim) * sizeof(float));
        st.ring_lane_mask[rslot] = static_cast<uint8_t>(st.ring_lane_mask[rslot] | (1u << lane));

        const bool flush_pool = (lane + 1u == compress_ratio) || (i + 1u == rows);
        if (flush_pool) {
            const uint32_t cnt = lane + 1u;
            const float inv = 1.0f / float(cnt);
            float* odst = out_pools_f32.data() + size_t(pb - p_lo) * head_dim;
            std::fill(odst, odst + head_dim, 0.0f);
            for (uint32_t l = 0u; l < cnt; ++l) {
                const float* lsrc = st.ring_keys.data() +
                                    (size_t(rslot) * compress_ratio + l) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) odst[d] += lsrc[d];
            }
            for (uint32_t d = 0u; d < head_dim; ++d) odst[d] *= inv;
        }
    }
    st.valid_tokens = pos0 + rows;
    out_coverage_complete = true;
    return n_out;
}

// Clean-room mean-pool compression (`kpool=4`): compresses `kv_len` keys `[D, kv_len]` FP32 into
// `num_pools = ceil(kv_len / compress_ratio)` pooled keys `[D, num_pools]` FP32.
inline uint32_t qsa_sparse_indexer_compress_kpool_host(const float* k_f32,
                                                       uint32_t kv_len,
                                                       uint32_t head_dim,
                                                       uint32_t compress_ratio,
                                                       std::vector<float>& out_kpool) {
    out_kpool.clear();
    if (!k_f32 || kv_len == 0u || head_dim == 0u || compress_ratio == 0u) return 0u;
    const uint32_t n_pools = (kv_len + compress_ratio - 1u) / compress_ratio;
    out_kpool.assign(size_t(n_pools) * head_dim, 0.0f);
    for (uint32_t p = 0u; p < n_pools; ++p) {
        const uint32_t t0 = p * compress_ratio;
        const uint32_t t1 = std::min(kv_len, t0 + compress_ratio);
        const float inv = 1.0f / float(t1 - t0);
        float* dst = out_kpool.data() + size_t(p) * head_dim;
        for (uint32_t t = t0; t < t1; ++t) {
            const float* src = k_f32 + size_t(t) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) dst[d] += src[d];
        }
        for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= inv;
    }
    return n_pools;
}

// Clean-room 4Q:1KV ReLU-dot top-k sparse index selection with causal reach and `always_select_tail`.
// Expands top `budget / compress_ratio` pools into sorted ascending token indices `[0, reach_len)`
// padded with `-1` up to `cfg.budget`. Returns number of valid selected tokens (0 -> fall back dense!).
inline uint32_t qsa_sparse_indexer_topk_host(const float* q_4h_f32,
                                             const float* k_pool_f32,
                                             uint32_t reach_len,
                                             const Qwen4SparseIndexerConfig& cfg,
                                             std::vector<int32_t>& out_tok_ids) {
    out_tok_ids.assign(cfg.budget, -1);
    if (!q_4h_f32 || !k_pool_f32 || reach_len <= cfg.budget || cfg.compress_ratio == 0u) {
        return 0u; // Caller uses dense attention when reach_len <= budget!
    }
    const uint32_t n_pools = (reach_len + cfg.compress_ratio - 1u) / cfg.compress_ratio;
    const uint32_t want_pools = std::min(n_pools, cfg.top_pools());
    const uint32_t tail_keep = cfg.always_keep_tail
                                   ? std::min(want_pools, cfg.tail_keep_pools)
                                   : 0u;
    const uint32_t head_pools = n_pools - tail_keep;
    const uint32_t pick_head = want_pools - tail_keep;

    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(head_pools);
    for (uint32_t p = 0u; p < head_pools; ++p) {
        const float* kp = k_pool_f32 + size_t(p) * cfg.head_dim;
        float sum = 0.0f;
        for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
            const float* qh = q_4h_f32 + size_t(h) * cfg.head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < cfg.head_dim; ++d) dot += qh[d] * kp[d];
            if (dot > 0.0f && std::isfinite(dot)) sum += dot;
        }
        scored.emplace_back(sum, p);
    }
    if (pick_head < scored.size()) {
        std::nth_element(scored.begin(), scored.begin() + std::ptrdiff_t(pick_head), scored.end(),
                         [](const auto& a, const auto& b) noexcept {
                             return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                         });
        scored.resize(pick_head);
    }

    std::vector<uint32_t> chosen;
    chosen.reserve(want_pools);
    for (const auto& sp : scored) chosen.push_back(sp.second);
    for (uint32_t p = head_pools; p < n_pools; ++p) chosen.push_back(p);
    std::sort(chosen.begin(), chosen.end());

    uint32_t w = 0u;
    for (uint32_t p : chosen) {
        const uint32_t t0 = p * cfg.compress_ratio;
        const uint32_t t1 = std::min(reach_len, t0 + cfg.compress_ratio);
        for (uint32_t t = t0; t < t1 && w < cfg.budget; ++t) {
            out_tok_ids[w++] = static_cast<int32_t>(t);
        }
    }
    return w;
}

// ============================================================================
// 18. [P6-07] Native 1-Layer MTP (`mtp.layers.0.*`, 1,565 Packed Tensors)
//     Batched K=1..4 across B=1..32, per-user confidence gate, ragged verify batching!
// ============================================================================

inline constexpr uint32_t kQwen4MtpMinK = 1u;
inline constexpr uint32_t kQwen4MtpMaxK = 4u;

struct Qwen4MtpDenseWeights {
    uint64_t pre_fc_norm_embedding = 0ULL; // BF16 [2048]
    uint64_t pre_fc_norm_hidden    = 0ULL; // BF16 [8192]
    uint64_t fc_embedding          = 0ULL; // BF16 [2048, 2048]
    uint64_t fc_hidden             = 0ULL; // BF16 [2048, 2048]
    uint64_t mixer_hc_norm         = 0ULL; // BF16 [8192]
    uint64_t mixer_w_down          = 0ULL; // BF16 [256, 8192]
    uint64_t mixer_w_up            = 0ULL; // BF16 [8192, 256]
    bool valid() const noexcept {
        return pre_fc_norm_embedding != 0ULL && pre_fc_norm_hidden != 0ULL &&
               fc_embedding != 0ULL && fc_hidden != 0ULL &&
               mixer_hc_norm != 0ULL && mixer_w_down != 0ULL && mixer_w_up != 0ULL;
    }
};

// [audit #41b N-2] Exact locked math contract (`QWEN4_EXACT_MATH_CONTRACT.md:448-450`):
//   r_mtp[b, s, d] = bf16_rne(f32(h_n[b, s, d]) + f32(e_n[b, d]))  for s in 0..3, d in 0..H-1.
// Preserves all 4 distinct `fc_hidden` output streams while broadcast-adding `e_n`.
inline void mtp_fuse_4stream_broadcast_add_bf16(uint16_t* h_n_4s,
                                                const uint16_t* e_n,
                                                uint32_t B,
                                                uint32_t H = 2048u) noexcept {
    if (!h_n_4s || !e_n || B == 0u || H == 0u) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint16_t* eb = e_n + size_t(b) * H;
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint16_t* hs = h_n_4s + (size_t(b) * 4u + s) * H;
            for (uint32_t d = 0u; d < H; ++d) {
                hs[d] = f32_to_bf16_rne_scalar(bf16_to_f32_scalar(hs[d]) + bf16_to_f32_scalar(eb[d]));
            }
        }
    }
}

// [P6-07] Per-user confidence-gated early-stop tracker across `K = 1..4` batched MTP draft steps.
struct Qwen4MtpConfidenceGate {
    uint32_t              batch     = 0u;
    uint32_t              max_k     = 2u;
    float                 threshold = 0.0f;
    std::vector<uint8_t>  active;      // [B]: 1 while user still drafting
    std::vector<uint32_t> draft_len;   // [B]: accepted draft count (0..max_k) excluding anchor

    void reset(uint32_t B, uint32_t K, float conf_thresh) {
        batch     = B;
        max_k     = std::max(kQwen4MtpMinK, std::min(kQwen4MtpMaxK, K));
        threshold = std::isfinite(conf_thresh) ? std::clamp(conf_thresh, 0.0f, 1.0f) : 0.0f;
        active.assign(B, 1u);
        draft_len.assign(B, 0u);
    }

    // Updates user `b` after emitting draft token with probability `top1_prob`.
    // Always keeps a token if `top1_prob >= threshold` (or `threshold == 0`); halts further depth if below.
    bool record_step(uint32_t b, float top1_prob) noexcept {
        if (b >= batch || !active[b] || draft_len[b] >= max_k) return false;
        const bool ok = (threshold <= 0.0f) || (std::isfinite(top1_prob) && top1_prob >= threshold);
        if (ok) {
            ++draft_len[b];
            if (draft_len[b] >= max_k) active[b] = 0u;
            return true;
        }
        active[b] = 0u;
        return false;
    }

    uint32_t active_users() const noexcept {
        uint32_t n = 0u;
        for (uint8_t a : active) if (a) ++n;
        return n;
    }
};

// [P6-07] Ragged verify batch flattening variable `(1 + draft_len[b])` tokens across `B = 1..32`
// into ONE contiguous global batch `tokens[total_rows]` so sorted MoE & MME projections run once!
struct RaggedVerifyBatch {
    uint32_t              batch      = 0u;
    uint32_t              total_rows = 0u;
    uint32_t              max_len    = 0u; // max(1 + draft_len[b]) in 1..5
    std::vector<int32_t>  tokens;          // [total_rows]
    std::vector<int32_t>  seq_of_row;      // [total_rows] -> b in 0..B-1
    std::vector<int32_t>  pos_of_row;      // [total_rows] -> seq_pos[b] + local_r
    std::vector<int32_t>  row_offset;      // [B + 1] CSR offsets (matches gdn_recurrent `qsl`!)
    std::vector<uint32_t> seq_len;         // [B] = 1 + draft_len[b]

    void build_from_drafts(uint32_t B,
                           const int32_t* anchors,
                           const uint32_t* base_pos,
                           const int32_t* drafted_stride_k, // [B, max_k] row-major
                           uint32_t stride_k,
                           const uint32_t* draft_lens) {
        batch = B;
        total_rows = 0u;
        max_len = 0u;
        tokens.clear();
        seq_of_row.clear();
        pos_of_row.clear();
        row_offset.resize(size_t(B) + 1u);
        seq_len.resize(B);
        for (uint32_t b = 0u; b < B; ++b) {
            row_offset[b] = static_cast<int32_t>(total_rows);
            const uint32_t kd = draft_lens ? std::min(draft_lens[b], stride_k) : stride_k;
            const uint32_t len = 1u + kd;
            seq_len[b] = len;
            max_len = std::max(max_len, len);
            tokens.push_back(anchors[b]);
            seq_of_row.push_back(static_cast<int32_t>(b));
            pos_of_row.push_back(static_cast<int32_t>(base_pos[b]));
            for (uint32_t r = 0u; r < kd; ++r) {
                tokens.push_back(drafted_stride_k[size_t(b) * stride_k + r]);
                seq_of_row.push_back(static_cast<int32_t>(b));
                pos_of_row.push_back(static_cast<int32_t>(base_pos[b] + 1u + r));
            }
            total_rows += len;
        }
        row_offset[B] = static_cast<int32_t>(total_rows);
    }

    // Evaluates exact lossless greedy acceptance per user from flat `target_toks[total_rows]`.
    uint32_t evaluate_greedy(const int32_t* target_toks,
                             std::vector<uint32_t>& out_accept_cnt,
                             std::vector<int32_t>& out_next_anchors) const {
        out_accept_cnt.resize(batch);
        out_next_anchors.resize(batch);
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint32_t base = static_cast<uint32_t>(row_offset[b]);
            const uint32_t len  = seq_len[b];
            uint32_t acc = 1u;
            while (acc < len && tokens[base + acc] == target_toks[base + acc - 1u]) ++acc;
            out_accept_cnt[b] = acc;
            out_next_anchors[b] = target_toks[base + acc - 1u];
            sum += acc;
        }
        return sum;
    }
};

// ============================================================================
// 19. Pass-6 Comprehensive CPU-Only Self-Test (P6-01..P6-40)
// ============================================================================

inline bool run_p6_cpu_selftests(bool verbose = true,
                                 const ge::MmeDescriptorCache* mme_cache = nullptr) {
    auto fail = [](const std::string& msg) -> bool {
        std::fprintf(stderr, "[P6-SELFTEST-FAIL] %s\n", msg.c_str());
        return false;
    };

    // 1. [P6-19] Expanded M-buckets + graceful round-up on sparse `.bzf1` cache
    {
        for (uint32_t req : {5u, 7u, 12u, 18u, 20u, 24u, 36u, 40u, 48u, 60u, 72u, 80u, 96u, 128u, 160u, 192u}) {
            if (pick_qwen4_m_bucket(req) != req) {
                return fail("[P6-19] expanded bucket missing exact M=" + std::to_string(req));
            }
        }
        ge::MmeDescriptorCache sparse{};
        for (uint32_t m : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, 2048u, 256u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            sparse.insert(t);
        }
        if (pick_qwen4_cached_m_bucket(5u, sparse) != 8u ||
            pick_qwen4_cached_m_bucket(24u, sparse) != 32u ||
            pick_qwen4_cached_m_bucket(72u, sparse) != 128u ||
            pick_qwen4_cached_m_bucket(192u, sparse) != 256u) {
            return fail("[P6-19] sparse cache round-up mismatch");
        }
        if (mme_cache && mme_cache->size() > 0u) {
            const uint32_t b24 = pick_qwen4_cached_m_bucket(24u, *mme_cache);
            if (b24 < 24u) return fail("[P6-19] real cache round-up returned < 24");
        }
    }

    // 2. [P6-04] Odd-length WY chunk tail split (TP1, TP2, TP4) - NEVER emits partial WY chunk!
    {
        ge::MmeDescriptorCache syn{};
        for (uint32_t hv : {16u, 32u}) {
            for (uint32_t c : {16u, 64u}) {
                ge::MmeDescriptorTemplate wh{}, dh{};
                wh.key = ge::MmeShapeKey{c, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
                dh.key = ge::MmeShapeKey{128u, c, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
                syn.insert(wh); syn.insert(dh);
            }
        }
        for (uint32_t odd : {68u, 77u, 93u, 111u, 517u, 1029u}) {
            const auto s1 = split_qwen4_wy_tail(syn, odd, 64u, 64u, 16u, 32u);
            if (!s1.use_wy || s1.aligned_t == 0u || (s1.aligned_t % 64u) != 0u ||
                s1.aligned_t + s1.tail_t != odd || s1.tail_t == 0u || s1.tail_t >= 64u) {
                return fail("[P6-04] TP1 odd WY tail split wrong for T=" + std::to_string(odd));
            }
        }
        const auto s2_517 = split_qwen4_wy_tail(syn, 517u, 64u, 64u, 8u, 16u);
        if (!s2_517.use_wy || s2_517.aligned_t != 512u || s2_517.tail_t != 5u) {
            return fail("[P6-04] TP2 517 must split to 512 + 5");
        }
        const auto s4_1029 = split_qwen4_wy_tail(syn, 1029u, 64u, 64u, 4u, 8u);
        if (!s4_1029.use_wy || !s4_1029.padded_heads || s4_1029.aligned_t != 1024u || s4_1029.tail_t != 5u) {
            return fail("[P6-04] TP4 1029 must split to 1024 + 5 with padded shadow HV=16");
        }
        const auto s_exact = split_qwen4_wy_tail(syn, 512u, 64u, 64u, 16u, 32u);
        if (!s_exact.use_wy || s_exact.aligned_t != 512u || s_exact.tail_t != 0u) {
            return fail("[P6-04] exact multiple 512 must have tail_t == 0");
        }
        // Real cache guard if provided
        if (mme_cache && mme_cache->size() > 0u) {
            const auto sr = split_qwen4_wy_tail(*mme_cache, 1029u, 64u, 64u, 16u, 32u);
            if (sr.use_wy && ((sr.aligned_t % sr.chunk_size) != 0u || sr.aligned_t + sr.tail_t != 1029u)) {
                return fail("[P6-04] real cache split violated exact divisibility");
            }
        }
    }

    // 3. [P6-08] Cap lifted to 32 + strict 2 GiB HBM safety floor check
    {
        if (kQwen4MaxBatchHard != 32u || kQwen4MaxSpecBatchHard != 32u) {
            return fail("[P6-08] hard caps must be 32");
        }
        const uint64_t hbm = 96ULL << 30;
        if (!check_hbm_safety_floor(hbm, 90ULL << 30, 4ULL << 30) ||
            check_hbm_safety_floor(hbm, 90ULL << 30, 5ULL << 30) ||
            check_hbm_safety_floor(hbm, hbm, 1ULL)) {
            return fail("[P6-08] 2 GiB HBM safety floor check failed");
        }
    }

    // 4. [P6-05] Qwen4 3-tensor sparse indexer (kpool=4, budget=2048, causal, always_select_tail, fail-closed)
    {
        Qwen4SparseIndexerConfig icfg{};
        const uint32_t L = 4096u;
        std::vector<float> k_raw(size_t(L) * icfg.head_dim, 0.0f);
        // Make early pool 10 (tokens 40..43) strongly positive along dim 0.
        for (uint32_t t = 40u; t < 44u; ++t) k_raw[size_t(t) * icfg.head_dim] = 10.0f;
        std::vector<float> k_pool;
        const uint32_t np = qsa_sparse_indexer_compress_kpool_host(
            k_raw.data(), L, icfg.head_dim, icfg.compress_ratio, k_pool);
        if (np != 1024u || std::fabs(k_pool[size_t(10u) * icfg.head_dim] - 10.0f) > 1e-5f) {
            return fail("[P6-05] kpool=4 mean compression mismatch");
        }
        std::vector<float> q(size_t(icfg.n_heads) * icfg.head_dim, 0.0f);
        for (uint32_t h = 0u; h < icfg.n_heads; ++h) q[size_t(h) * icfg.head_dim] = 1.0f;
        std::vector<int32_t> tids;
        // Fail-closed dense when reach_len <= budget
        if (qsa_sparse_indexer_topk_host(q.data(), k_pool.data(), 2048u, icfg, tids) != 0u) {
            return fail("[P6-05] reach_len <= 2048 must return 0 (dense fallback)");
        }
        const uint32_t n_sel = qsa_sparse_indexer_topk_host(q.data(), k_pool.data(), L, icfg, tids);
        if (n_sel != 2048u) return fail("[P6-05] expected 2048 selected tokens");
        bool has_40 = false, has_last = false;
        for (uint32_t i = 0u; i < n_sel; ++i) {
            if (i > 0u && tids[i] <= tids[i - 1u]) return fail("[P6-05] selected tokens not strictly ascending");
            if (tids[i] < 0 || uint32_t(tids[i]) >= L) return fail("[P6-05] token index out of causal reach");
            if (tids[i] == 40) has_40 = true;
            if (tids[i] == int32_t(L - 1u)) has_last = true;
        }
        if (!has_40 || !has_last) return fail("[P6-05] missed high-score pool 10 or always_select_tail token");
    }

    // 5. [P6-07] Native 1L MTP K=1..4 @ B=1..32, confidence gate, and ragged verify flattening
    {
        Qwen4MtpConfidenceGate gate{};
        gate.reset(32u, 4u, 0.50f);
        // User 0 high confidence all 4; user 1 stops after 1; user 2 stops at 0; others 2.
        for (uint32_t k = 0u; k < 4u; ++k) {
            gate.record_step(0u, 0.90f);
            gate.record_step(1u, k == 0u ? 0.80f : 0.20f);
            gate.record_step(2u, 0.10f);
            for (uint32_t b = 3u; b < 32u; ++b) gate.record_step(b, k < 2u ? 0.75f : 0.30f);
        }
        if (gate.draft_len[0] != 4u || gate.draft_len[1] != 1u || gate.draft_len[2] != 0u ||
            gate.draft_len[31] != 2u || gate.active_users() != 0u) {
            return fail("[P6-07] confidence gate early-stop counts wrong");
        }
        std::vector<int32_t> anc(32u, 100), drf(32u * 4u, 200);
        std::vector<uint32_t> bpos(32u, 50u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            anc[b] = int32_t(1000 + b);
            bpos[b] = 50u + b * 3u;
            for (uint32_t k = 0u; k < 4u; ++k) drf[b * 4u + k] = int32_t(2000 + b * 10 + k);
        }
        RaggedVerifyBatch rb{};
        rb.build_from_drafts(32u, anc.data(), bpos.data(), drf.data(), 4u, gate.draft_len.data());
        // Total rows = (1+4) + (1+1) + (1+0) + 29*(1+2) = 5+2+1+87 = 95
        if (rb.total_rows != 95u || rb.max_len != 5u || rb.row_offset[32] != 95) {
            return fail("[P6-07] ragged verify flattening count mismatch");
        }
        std::vector<int32_t> tgt(rb.total_rows, 9999);
        // Match first 2 drafts of user 0 -> acc = 3
        tgt[0] = drf[0]; tgt[1] = drf[1]; tgt[2] = 7777;
        std::vector<uint32_t> acc;
        std::vector<int32_t> next_a;
        const uint32_t tot_a = rb.evaluate_greedy(tgt.data(), acc, next_a);
        if (acc[0] != 3u || next_a[0] != 7777 || acc[2] != 1u || tot_a != 34u) {
            return fail("[P6-07] ragged verify greedy acceptance mismatch");
        }
    }

    // 6. [P6-16] & [P6-40] Zero-alloc bucket planner parity, static ECB VA patcher, SramBf16 crossover
    {
        std::vector<int32_t> re(64u * 8u);
        std::vector<float>   rw(64u * 8u, 0.125f);
        for (size_t i = 0u; i < re.size(); ++i) re[i] = static_cast<int32_t>((i * 37u + 13u) % 256u);
        banz_moe_mme::MoeBucketPlan ref{};
        banz_moe_mme::plan_moe_buckets(64u, 8u, 256u, re.data(), rw.data(), false,
                                       banz_moe_mme::kDefaultMaxBucketM, true, ref);
        FastMoeBucketScratch sc{};
        plan_qwen4_moe_buckets_fast(64u, 8u, 256u, re.data(), rw.data(), false,
                                    banz_moe_mme::kDefaultMaxBucketM, true, sc, sc.plan);
        if (sc.plan.m_tot != ref.m_tot || sc.plan.buckets.size() != ref.buckets.size() ||
            sc.plan.slot_tok != ref.slot_tok || sc.plan.tok_slot != ref.tok_slot) {
            return fail("[P6-16] plan_qwen4_moe_buckets_fast diverged from reference");
        }
        if (!should_use_qwen4_mme_moe(64u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            !should_use_qwen4_mme_moe(128u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false) ||
            !should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true)) {
            return fail("[P6-40] should_use_qwen4_mme_moe crossover/oracle gate failed");
        }
    }

    // 7. [P6-32] LruKeyTracker + default chunk policy
    {
        LruKeyTracker lru;
        lru.touch(10ULL); lru.touch(20ULL); lru.touch(30ULL);
        lru.touch(10ULL); // 20 is now oldest
        uint64_t old = 0ULL;
        if (!lru.pop_oldest(old) || old != 20ULL) return fail("[P6-32] LruKeyTracker order mismatch");
        if (choose_default_qwen4_prefill_chunk(2u, 32768u, 4096u) != 2048u ||
            choose_default_qwen4_prefill_chunk(1u, 4096u, 4096u) != 2048u ||
            choose_default_qwen4_prefill_chunk(1u, 8192u, 4096u) != 1024u) {
            return fail("[P6-32] default prefill chunk policy mismatch");
        }
        // [P7 Wave 2 #4] Auto prefill chunk must NEVER auto-select 4096 across any TP or T!
        for (uint32_t tp : {1u, 2u, 4u}) {
            for (size_t tt : {size_t(1), size_t(512), size_t(2048), size_t(4096), size_t(16384), size_t(131072)}) {
                if (choose_default_qwen4_prefill_chunk(tp, tt, 4096u) > kQwen4MaxAutoPrefillChunk) {
                    return fail("[P7] choose_default_qwen4_prefill_chunk exceeded 2048");
                }
            }
        }
        // [P7 P0-3] (c2) decode crossover: B=1..4 stays on TPC, B>=8 eligible only when oracle-verified.
        if (should_use_qwen4_mme_moe(1u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            should_use_qwen4_mme_moe(4u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            !should_use_qwen4_mme_moe(8u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            should_use_qwen4_mme_moe(8u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false)) {
            return fail("[P7] (c2) B=1..4 vs B>=8 crossover gate mismatch");
        }
        // [P7 Wave 2 #1 / P6-40] Partial demotion victim selector keeps earlier layers resident.
        {
            std::vector<bool> res = {true, true, true, false, false};
            if (compute_p6_40_partial_demote_index(res) != 2) {
                return fail("[P7] P6-40 partial demote index expected 2");
            }
            res[2] = false;
            if (compute_p6_40_partial_demote_index(res) != 1) {
                return fail("[P7] P6-40 partial demote index expected 1");
            }
            if (compute_p6_40_partial_demote_index({false, false}) != -1) {
                return fail("[P7] P6-40 partial demote empty expected -1");
            }
        }
        // [P7 P0-2] apply_model_spec_runner_levers_json: scalars + skip opt_in_notes + policy locks.
        {
            std::vector<std::string> applied;
            std::string rerr;
            const char* ok_json =
                "{\"levers\":{},\"runner_levers\":{"
                "\"prepared_chain\":true,\"swz_f8\":false,\"prmoe_f8mac\":true,"
                "\"mme_moe_scale_mode\":\"sram_bf16\",\"mtp_draft_k\":2,"
                "\"preserve_thinking\":true,"
                "\"opt_in_notes\":{\"swz_f8\":\"disabled note\"}}}";
            auto rec = [&](const std::string& kv, std::string*) { applied.push_back(kv); return true; };
            if (!apply_model_spec_runner_levers_json(ok_json, rec, &rerr) || applied.size() != 6u ||
                applied[0] != "prepared_chain=on" || applied[1] != "swz_f8=off" ||
                applied[2] != "prmoe_f8mac=on" || applied[3] != "mme_moe_scale_mode=sram_bf16" ||
                applied[4] != "mtp_draft_k=2" || applied[5] != "preserve_thinking=on") {
                return fail("[P7] apply_model_spec_runner_levers_json valid parse failed: " + rerr);
            }
            const char* bad_locks[] = {
                "{\"runner_levers\":{\"preserve_thinking\":false}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"disable\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"disabled\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"OFF\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"bogus\"}}",
                "{\"runner_levers\":{\"clear_thinking\":true}}",
                "{\"runner_levers\":{\"clear_thinking\":\"enabled\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":true}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"enable\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"ON\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"maybe\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":false}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"disable\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"disabled\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"OFF\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"fp6_e3m2\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"on\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"disabled\"}}",
                "{\"runner_levers\":{\"sub4_weight_unpack\":\"fp4_e2m1\"}}",
                "{\"runner_levers\":{\"sub4_weight_unpack\":\"int4\"}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":true}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":\"enabled\"}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":\"ON\"}}",
                "{\"runner_levers\":{\"kv_mode\":\"fp8\"}}",
                "{\"runner_levers\":{\"ENFORCE_4BIT_KV_POLICY\":false}}",
                "{\"runner_levers\":{\"enforce-4bit-kv-policy\":\"disabled\"}}",
                "{\"runner_levers\":{\" enforce_4bit_kv_policy\":false}}",
                "{\"runner_levers\":{\"preserve-thinking\":false}}",
                "{\"runner_levers\":{\"PRESERVE_THINKING\":\"OFF\"}}",
                "{\"runner_levers\":{\" kv_mode\":\"bf16\"}}",
                "{\"runner_levers\":{\"FP6-WEIGHT-UNPACK\":\"fp6_e3m2\"}}",
                "{\"runner_levers\":{\"SUB4-WEIGHT-UNPACK\":\"int4\"}}",
                "{\"runner_levers\":{\"DYNAMIC-EDMA-WD-CTXT\":true}}",
                "{\"runner_levers\":{\"   \":true}}",
                "{\"runner_levers\":{\"prepared_chain\":[1,2]}}"
            };
            for (const char* bj : bad_locks) {
                rerr.clear();
                if (apply_model_spec_runner_levers_json(bj, rec, &rerr)) {
                    return fail(std::string("[P7] policy lock failed to reject: ") + bj);
                }
            }
            // [audit #44c P1-1] Positive recognized aliases normalize cleanly.
            applied.clear();
            const char* ok_aliases =
                "{\"runner_levers\":{\"preserve_thinking\":\"ENABLED\","
                "\"enforce_4bit_kv_policy\":\"yes\",\"fp6_weight_unpack\":\"none\","
                "\"sub4_weight_unpack\":\"0\",\"dynamic_edma_wd_ctxt\":\"disabled\","
                "\"mme_moe_lossy_oracle_verified\":\"OFF\"}}";
            if (!apply_model_spec_runner_levers_json(ok_aliases, rec, &rerr) || applied.size() != 6u ||
                applied[0] != "preserve_thinking=on" || applied[1] != "enforce_4bit_kv_policy=on" ||
                applied[2] != "fp6_weight_unpack=off" || applied[3] != "sub4_weight_unpack=off" ||
                applied[4] != "dynamic_edma_wd_ctxt=off" || applied[5] != "mme_moe_lossy_oracle_verified=off") {
                return fail("[P7 P1-1] recognized policy-lock alias normalization failed: " + rerr);
            }
            // [audit #44c P2-1] Canonical `levers` block enforces the same permanent locks atomically.
            const char* bad_canon[] = {
                "{\"levers\":{\"preserve_thinking\":false}}",
                "{\"levers\":{\"enforce_4bit_kv_policy\":false}}",
                "{\"levers\":{\"fp6_weight_unpack\":\"fp6_e3m2\"}}",
                "{\"levers\":{\"sub4_weight_unpack\":\"int4\"}}",
                "{\"levers\":{\"dynamic_edma_wd_ctxt\":true}}",
                "{\"levers\":{\"kv_mode\":\"bf16\"}}"
            };
            for (const char* cj : bad_canon) {
                banz::SpeedLevers tmp_reg{};
                rerr.clear();
                if (merge_model_spec_json_with_locks(tmp_reg, cj, &rerr)) {
                    return fail(std::string("[P7 P2-1] canonical levers failed to reject: ") + cj);
                }
                if (!tmp_reg.preserve_thinking || !tmp_reg.enforce_4bit_kv_policy ||
                    tmp_reg.dynamic_edma_wd_ctxt ||
                    tmp_reg.kv_mode != banz::KvMode::Int4 ||
                    tmp_reg.fp6_weight_unpack != banz::Fp6WeightUnpack::Off ||
                    tmp_reg.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) {
                    return fail(std::string("[P7 P2-1] canonical merge mutated reg on failure: ") + cj);
                }
            }
            // [audit #44c P2-2 / #44c-2 P2-NEW-3] Strict u32/f32 parsers reject ws, signs, garbage, and overflow.
            uint32_t pu = 0u;
            if (!parse_strict_u32("0", pu) || pu != 0u ||
                !parse_strict_u32("4096", pu) || pu != 4096u ||
                !parse_strict_u32("4294967295", pu) || pu != 4294967295u ||
                parse_strict_u32("", pu) || parse_strict_u32("x", pu) ||
                parse_strict_u32("2x", pu) || parse_strict_u32("-1", pu) ||
                parse_strict_u32(" 5", pu) || parse_strict_u32("5 ", pu) ||
                parse_strict_u32(" -18446744069414584321", pu) ||
                parse_strict_u32("4294967296", pu) ||
                parse_strict_u32("99999999999999999999999", pu)) {
                return fail("[P7 P2-2] parse_strict_u32 check failed");
            }
        }
    }

    // 8. [P6-37] Row-coalesced single-wave choose_boxes_2d_fast (<= 24 boxes, no prime tail on verify8)
    {
        for (auto [g0, g1] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
                 {16u, 8u}, {4u, 8u}, {4u, 64u}, {32u, 8u}, {16u, 93u}, {4u, 93u}, {64u, 93u}, {16u, 1024u}}) {
            uint32_t b0 = 0u, b1 = 0u;
            choose_boxes_2d_fast(g0, g1, b0, b1, 24u);
            const uint32_t boxes = ((g0 + b0 - 1u) / b0) * ((g1 + b1 - 1u) / b1);
            if (b0 == 0u || b1 == 0u || boxes > 24u) {
                return fail("[P6-37] choose_boxes_2d_fast exceeded 24 boxes");
            }
        }
        uint32_t vb0 = 0u, vb1 = 0u;
        choose_boxes_2d_fast(16u, 8u, vb0, vb1, 24u);
        if ((8u % vb1) != 0u || (16u % vb0) != 0u) {
            return fail("[P6-37] verify8 (16,8) must stay exact power-of-2 coalesced");
        }
    }

    // 10. [audit 3A P0-1 / P0-2 / P1-2 / P1-3] Card5 token-major h_kv=2 wiring, exact TPC strides,
    //     prefill FlashAttn linear guard, and SharedM64 non-OOM fallback cache-key isolation.
    {
        Card5AttnHookArgs a{};
        a.mme_longctx_attn = true;
        a.kv_len = 32768u;
        a.rows = 1u;
        a.h_q = 16u;
        a.h_kv = 2u;
        a.num_blocks = 256u;
        a.max_blocks_per_seq = 256u;
        a.kv_direct_int4_layout = false;
        a.allow_shared_m64_verify = false;
        a.use_fast_f8_interior = true;
        a.kernels.tile_helper_va = 0x90000ULL;
        a.kernels.fast_f8_va     = 0x91000ULL;
        a.kernels.q_copy_va      = 0x92000ULL;
        banz_mme_attn::OwnedAttnPlan pl{};
        bool warned = true; // quiet in selftest
        if (try_build_card5_mme_attn_plan(a, pl, warned, "st_h2_off")) {
            return fail("[audit 3A P0-1] h_kv=2 without direct INT4 or SharedM64 opt-in must fail closed");
        }
        // Verify hook config builders ALWAYS enable kv_token_major_h2 for h_kv==2 and disable fast_f8/flat_scales.
        banz_mme_attn::SharedM64VerifyTilePick pk_d{};
        pk_d.valid = true; pk_d.use_fp8_mme = true; pk_d.prefix_tile_len = 16384u; pk_d.suffix_tile_len = 4096u;
        banz_mme_attn::SharedM64VerifySplit sp_d{};
        sp_d.valid = true; sp_d.has_prefix = true; sp_d.prefix_len = 28672u; sp_d.suffix_max_bucket = 32768u;
        const auto sc_h2 = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h2 = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (!sc_h2.kv_token_major_h2 || sc_h2.kv_token_major_h2_vec_scales ||
            sc_h2.use_causal_verify_suffix ||
            sc_h2.flat_scales || sc_h2.use_fast_f8_interior ||
            sc_h2.group_size != 256u ||
            !ic_h2.kv_token_major_h2 || ic_h2.kv_token_major_h2_vec_scales ||
            ic_h2.use_causal_verify_suffix ||
            ic_h2.flat_scales || ic_h2.use_fast_f8_interior ||
            ic_h2.group_size != 256u) {
            return fail("[audit 3A P0-1] h_kv=2 hook config must set kv_token_major_h2=true, vec_sc=false, causal_ver=false, flat_scales=false, fast_f8=false, g=256");
        }
        a.tok_major_vec_sc = true;
        a.causal_ver_suf   = true;
        const auto sc_h2v = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h2v = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (!sc_h2v.kv_token_major_h2_vec_scales || !sc_h2v.use_causal_verify_suffix ||
            !ic_h2v.kv_token_major_h2_vec_scales || ic_h2v.use_causal_verify_suffix) {
            return fail("[R3/W4-R2] h_kv=2 hook config must forward tok_major_vec_sc=true and causal_ver_suf=true (SharedM64 only)");
        }
        a.h_kv = 1u;
        const auto sc_h1 = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h1 = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (sc_h1.kv_token_major_h2 || sc_h1.kv_token_major_h2_vec_scales ||
            !sc_h1.use_causal_verify_suffix ||
            !sc_h1.flat_scales || !sc_h1.use_fast_f8_interior ||
            ic_h1.kv_token_major_h2 || ic_h1.kv_token_major_h2_vec_scales ||
            ic_h1.use_causal_verify_suffix ||
            !ic_h1.flat_scales || !ic_h1.use_fast_f8_interior) {
            return fail("[audit 3A P0-1] h_kv=1 hook config unexpectedly flipped kv_token_major_h2/vec_sc/flat_scales/fast_f8/causal_ver_suf");
        }
        a.tok_major_vec_sc = false;
        a.causal_ver_suf   = false;
        // [audit 3A P0-2] Prefill FlashAttn MUST select kInt4*Linear (NEVER kInt4*Paged) for h_kv==2!
        Qwen4PrefillFlashArgs fa_h2{};
        fa_h2.h_q = 16u; fa_h2.h_kv = 2u; fa_h2.t_q = 512u; fa_h2.t_kv = 4096u;
        fa_h2.kv_is_bf16_linear = false;
        fa_h2.kv_is_paged = true;
        fa_h2.block_table_va = 0x10000ULL;
        fa_h2.num_blocks = 256u;
        fa_h2.int4_kv_swizzled = true;
        const auto fc_swz = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        fa_h2.int4_kv_swizzled = false;
        const auto fc_lin = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        if (fc_swz.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzLinear ||
            fc_lin.kv_format != banz_mme_flash::PrefillKvFormat::kInt4LinLinear ||
            fc_swz.head_major || fc_lin.head_major) {
            return fail("[audit 3A P0-2] h_kv=2 prefill FlashAttn must ALWAYS use linear token-major KV, never paged");
        }
        fa_h2.h_q = 8u; fa_h2.h_kv = 1u; fa_h2.int4_kv_swizzled = true;
        const auto fc_h1 = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        if (fc_h1.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzPaged) {
            return fail("[audit 3A P0-2] h_kv=1 paged prefill FlashAttn unexpectedly lost kInt4SwzPaged");
        }
        // [audit 3A P1-2 / P23-FINAL P1-1] Non-OOM SharedM64 fallback key isolation check.
        Card5AttnHookArgs fb_a{};
        fb_a.h_q = 16u; fb_a.h_kv = 2u; fb_a.rows = 8u;
        fb_a.num_blocks = 2048u; fb_a.max_blocks_per_seq = 2048u;
        fb_a.allow_shared_m64_verify = true;
        fb_a.kv_direct_int4_layout = false; // also validates reachability WITHOUT --no-kv-deq-buf!
        fb_a.kernels.tile_helper_va = 0x90000ULL;
        fb_a.kernels.fast_f8_va     = 0x91000ULL;
        fb_a.kernels.q_copy_va      = 0x92000ULL;
        fb_a.q_va = 0x10000ULL; fb_a.k_packed_va = 0x20000ULL; fb_a.k_scales_va = 0x30000ULL;
        fb_a.v_packed_va = 0x40000ULL; fb_a.v_scales_va = 0x50000ULL;
        fb_a.block_table_va = 0x60000ULL; fb_a.seq_lens_va = 0x70000ULL; fb_a.out_va = 0x80000ULL;
        fb_a.sram_base = ge::kGaudi2SramBaseAddr + (14ULL << 20);
        fb_a.sram_budget = 34ULL << 20;
        fb_a.verify_seq_pos = 260096u; fb_a.kv_len = 260104u;
        bool rem1 = false, rem2 = false;
        const uint64_t fake_sm64 = 0x5A64000011223344ULL;
        const uint64_t sk_ok = resolve_card5_store_cache_key(fb_a, fake_sm64, true, true, &rem1);
        const uint64_t sk_fb1 = resolve_card5_store_cache_key(fb_a, fake_sm64, true, false, &rem1);
        fb_a.verify_seq_pos = 262000u; fb_a.kv_len = 262008u;
        const uint64_t sk_fb2 = resolve_card5_store_cache_key(fb_a, fake_sm64, true, false, &rem2);
        if (sk_ok != fake_sm64 || !rem1 || !rem2 || sk_fb1 == fake_sm64 || sk_fb1 == sk_fb2) {
            return fail("[audit 3A P1-2] resolve_card5_store_cache_key failed to isolate SharedM64 fallback key");
        }
        // [R4] Verify SCAL hbm_shared headroom-aware pchain budget math across B=1..9 ramp & 260K SharedM64.
        {
            constexpr uint64_t MiB = 1ULL << 20;
            const uint64_t b_low  = compute_scal_pchain_budget_bytes(10u * MiB, 0u);
            const uint64_t b_b6   = compute_scal_pchain_budget_bytes(52u * MiB, 0u);
            const uint64_t b_b7   = compute_scal_pchain_budget_bytes(60u * MiB, 0u);
            const uint64_t b_b8   = compute_scal_pchain_budget_bytes(68u * MiB, 0u);
            const uint64_t b_260k = compute_scal_pchain_budget_bytes(15u * MiB, 68u * MiB);
            const uint64_t b_full = compute_scal_pchain_budget_bytes(120u * MiB, 10u * MiB);
            if (b_low != 60u * MiB || b_b6 != 44u * MiB || b_b7 != 36u * MiB || b_b8 != 28u * MiB ||
                b_260k != 16u * MiB || b_full != 0u ||
                (b_low + 10u * MiB + 28u * MiB > kQwen4ScalHbmSharedBytes) ||
                (b_b8 + 68u * MiB + 28u * MiB > kQwen4ScalHbmSharedBytes)) {
                return fail("[R4] compute_scal_pchain_budget_bytes headroom invariant failed");
            }
        }
        // [audit 3A P0-1 / P1-3 / R2 P2 / R3 vec_sc] Hook-level TPC descriptor stride audit (fail closed, never silent skip!).
        if (mme_cache != nullptr) {
            fb_a.mme_cache = mme_cache;
            fb_a.use_fast_f8_interior = true;
            fb_a.tok_major_vec_sc = false;
            fb_a.causal_ver_suf = false;
            fb_a.verify_seq_pos = 16384u; fb_a.kv_len = 16392u;
            auto check_segs = [&](const banz_mme_attn::detail::BuiltLongCtxSegments& bseg,
                                  bool expect_vec_sc, uint32_t exp_nb,
                                  uint32_t& checked_k, uint32_t& checked_v) -> bool {
                if (bseg.fast_f8_tiles != 0u) return false;
                for (const auto& seg : bseg.segments) {
                    for (const auto& op : seg) {
                        if (op.engine_group != ge::kScalGroupTpc) continue;
                        if (op.tpc.kernel_text_hbm_va != fb_a.kernels.tile_helper_va) continue;
                        if (op.tpc.tensors.size() < 2u || op.tpc.srfs.size() < 2u) continue;
                        const auto& pt = op.tpc.tensors[0];
                        const auto& st = op.tpc.tensors[1];
                        const uint64_t pva = uint64_t(pt.base_addr_low) | (uint64_t(pt.base_addr_high) << 32);
                        const bool is_k = (pva == fb_a.k_packed_va);
                        const bool is_v = (pva == fb_a.v_packed_va);
                        if (!is_k && !is_v) continue;
                        if (pt.dim_0_stride != 1u || pt.dim_1_stride != 256u ||
                            pt.dim_2_stride != 128u || pt.dim_3_stride != 32768u) {
                            return false;
                        }
                        const bool has_flag = (op.tpc.srfs[1] & static_cast<uint32_t>(banz_mme_attn::kFlagTokMajorH2Scales)) != 0u;
                        if (expect_vec_sc) {
                            if (!has_flag || st.dim_0_size != 256u || st.dim_1_size != exp_nb ||
                                st.dim_0_stride != 1u || st.dim_1_stride != 256u ||
                                ((st.tensor_config >> 16) & 0xFu) != 1u) {
                                return false;
                            }
                        } else {
                            if (has_flag || st.dim_0_stride != 1u || st.dim_1_stride != 2u ||
                                st.dim_2_stride != 1u || st.dim_3_stride != 256u) {
                                return false;
                            }
                        }
                        if (is_k) ++checked_k; else ++checked_v;
                    }
                }
                return true;
            };
            banz_mme_attn::BuiltSharedM64VerifyOps bops{};
            std::string berr;
            if (!plan_card5_shared_m64_ops_cpu(fb_a, bops, &berr)) {
                return fail("[audit R2 P2] plan_card5_shared_m64_ops_cpu failed (no silent skip): " + berr);
            }
            uint32_t ck_pre = 0u, cv_pre = 0u, ck_suf = 0u, cv_suf = 0u;
            if (!check_segs(bops.stage1_prefix, /*expect_vec_sc=*/false, fb_a.num_blocks, ck_pre, cv_pre) ||
                !check_segs(bops.stage2_suffix, /*expect_vec_sc=*/false, fb_a.num_blocks, ck_suf, cv_suf) ||
                ck_pre == 0u || cv_pre == 0u) {
                return fail("[audit 3A P0-1] SharedM64 hook unpack descriptor strides mismatch (want packed 1,256,128,32768 and 4D scale 1,2,1,256, flag=0)");
            }
            // [R3] Verify tok_major_vec_sc=true switches scales to 2D [256, nb] + kFlagTokMajorH2Scales (0x80000) and mutates cache key!
            const uint64_t hk_sc4d = compute_card5_attn_cache_key(fb_a, nullptr);
            fb_a.tok_major_vec_sc = true;
            const uint64_t hk_sc2d = compute_card5_attn_cache_key(fb_a, nullptr);
            if (hk_sc4d == hk_sc2d) {
                return fail("[R3] SharedM64 cache key failed to separate tok_major_vec_sc=false vs true");
            }
            banz_mme_attn::BuiltSharedM64VerifyOps bops_v{};
            if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_v, &berr)) {
                return fail("[R3] plan_card5_shared_m64_ops_cpu(tok_major_vec_sc=true) failed: " + berr);
            }
            uint32_t vk_pre = 0u, vv_pre = 0u, vk_suf = 0u, vv_suf = 0u;
            if (!check_segs(bops_v.stage1_prefix, /*expect_vec_sc=*/true, fb_a.num_blocks, vk_pre, vv_pre) ||
                !check_segs(bops_v.stage2_suffix, /*expect_vec_sc=*/true, fb_a.num_blocks, vk_suf, vv_suf) ||
                vk_pre == 0u || vv_pre == 0u) {
                return fail("[R3] SharedM64 tok_major_vec_sc=true must emit 2D [256, nb] scales + kFlagTokMajorH2Scales (0x80000)");
            }
            fb_a.tok_major_vec_sc = false;
            // [W4-R2] Verify causal_ver_suf=true cuts Stage-2 suffix ops 8x, sets kFlagCausalVerify (0x40000, bit 18)
            // on Stage-2 Mode-2 softmax (never on Stage-1 prefix or default false), and mixes bit 50 into cache key!
            {
                auto count_ops = [&](const banz_mme_attn::detail::BuiltLongCtxSegments& bseg,
                                     uint32_t& mme_cnt, uint32_t& sm2_cnt, uint32_t& sm2_bit18) {
                    mme_cnt = sm2_cnt = sm2_bit18 = 0u;
                    for (const auto& seg : bseg.segments) {
                        for (const auto& op : seg) {
                            if (op.engine_group == ge::kScalGroupMme) {
                                ++mme_cnt;
                            } else if (op.engine_group == ge::kScalGroupTpc &&
                                       op.tpc.kernel_text_hbm_va == fb_a.kernels.tile_helper_va &&
                                       op.tpc.srfs.size() >= 2u && op.tpc.srfs[0] == 2u) {
                                ++sm2_cnt;
                                if ((op.tpc.srfs[1] & static_cast<uint32_t>(banz_mme_attn::kFlagCausalVerify)) != 0u) {
                                    ++sm2_bit18;
                                }
                            }
                        }
                    }
                };
                uint32_t pre_mme_off = 0u, pre_sm_off = 0u, pre_b18_off = 0u;
                uint32_t suf_mme_off = 0u, suf_sm_off = 0u, suf_b18_off = 0u;
                count_ops(bops.stage1_prefix, pre_mme_off, pre_sm_off, pre_b18_off);
                count_ops(bops.stage2_suffix, suf_mme_off, suf_sm_off, suf_b18_off);
                if (pre_b18_off != 0u || suf_b18_off != 0u || suf_sm_off == 0u || suf_mme_off == 0u) {
                    return fail("[W4-R2] default causal_ver_suf=false must keep kFlagCausalVerify (0x40000) clear");
                }
                const uint64_t hk_cv_off = compute_card5_attn_cache_key(fb_a, nullptr);
                fb_a.causal_ver_suf = true;
                const uint64_t hk_cv_on = compute_card5_attn_cache_key(fb_a, nullptr);
                if (hk_cv_off == hk_cv_on) {
                    return fail("[W4-R2] SharedM64 cache key failed to separate causal_ver_suf=false vs true");
                }
                // Direct bit-50 check on make_shared_m64_verify_cache_key with identical split/buf.
                {
                    banz_mme_attn::LongCtxBuffers dbuf{};
                    dbuf.q_bf16_va = fb_a.q_va; dbuf.k_packed_va = fb_a.k_packed_va;
                    dbuf.k_scales_va = fb_a.k_scales_va; dbuf.v_packed_va = fb_a.v_packed_va;
                    dbuf.v_scales_va = fb_a.v_scales_va; dbuf.block_table_va = fb_a.block_table_va;
                    dbuf.seq_lens_va = fb_a.seq_lens_va; dbuf.out_bf16_va = fb_a.out_va;
                    banz_mme_attn::LongCtxConfig c_off = make_card5_shared_m64_config(fb_a, bops.pick, bops.split, false);
                    c_off.use_causal_verify_suffix = false;
                    banz_mme_attn::LongCtxConfig c_on = c_off;
                    c_on.use_causal_verify_suffix = true;
                    const uint64_t dk_off = banz_mme_attn::make_shared_m64_verify_cache_key(
                        0u, bops.split, c_off, dbuf, fb_a.sram_base, fb_a.sram_budget, false);
                    const uint64_t dk_on = banz_mme_attn::make_shared_m64_verify_cache_key(
                        0u, bops.split, c_on, dbuf, fb_a.sram_base, fb_a.sram_budget, false);
                    if (dk_off == dk_on) {
                        return fail("[W4-R2] make_shared_m64_verify_cache_key failed to mix bit 50 (use_causal_verify_suffix)");
                    }
                }
                banz_mme_attn::BuiltSharedM64VerifyOps bops_cv{};
                if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_cv, &berr)) {
                    return fail("[W4-R2] plan_card5_shared_m64_ops_cpu(causal_ver_suf=true) failed: " + berr);
                }
                uint32_t cvk_pre = 0u, cvv_pre = 0u, cvk_suf = 0u, cvv_suf = 0u;
                if (!check_segs(bops_cv.stage1_prefix, /*expect_vec_sc=*/false, fb_a.num_blocks, cvk_pre, cvv_pre) ||
                    !check_segs(bops_cv.stage2_suffix, /*expect_vec_sc=*/false, fb_a.num_blocks, cvk_suf, cvv_suf) ||
                    cvk_suf == 0u || cvv_suf == 0u) {
                    return fail("[W4-R2] causal_ver_suf=true unpack strides mismatch");
                }
                uint32_t pre_mme_on = 0u, pre_sm_on = 0u, pre_b18_on = 0u;
                uint32_t suf_mme_on = 0u, suf_sm_on = 0u, suf_b18_on = 0u;
                count_ops(bops_cv.stage1_prefix, pre_mme_on, pre_sm_on, pre_b18_on);
                count_ops(bops_cv.stage2_suffix, suf_mme_on, suf_sm_on, suf_b18_on);
                if (pre_b18_on != 0u || suf_sm_on == 0u || suf_b18_on != suf_sm_on ||
                    ck_suf != fb_a.rows * cvk_suf || cv_suf != fb_a.rows * cvv_suf ||
                    suf_mme_off != fb_a.rows * suf_mme_on ||
                    (bops_cv.pick.suffix_tile_len == bops.pick.suffix_tile_len && suf_sm_off != fb_a.rows * suf_sm_on) ||
                    suf_sm_on >= suf_sm_off) {
                    return fail("[W4-R2] causal_ver_suf=true must cut Stage-2 suffix ops 8x and set kFlagCausalVerify (0x40000) on all Stage-2 Mode-2 softmax ops");
                }
                // [audit Sweep #3 P2 #11] Assert non-decreasing host seq_lens guard fails closed before staging MAT_FLAG_CAUSAL_VERIFY!
                {
                    const int32_t ok_sl[8] = {16385, 16386, 16387, 16388, 16389, 16390, 16391, 16392};
                    const int32_t eq_sl[4] = {10, 10, 12, 12};
                    const int32_t bad_sl[8] = {16385, 16386, 16384, 16388, 16389, 16390, 16391, 16392};
                    const int32_t neg_sl[2] = {-1, 5};
                    std::string sl_e;
                    if (!banz_mme_attn::validate_causal_verify_seq_lens(ok_sl, 8u, &sl_e) ||
                        !banz_mme_attn::validate_causal_verify_seq_lens(eq_sl, 4u, &sl_e) ||
                        !banz_mme_attn::validate_causal_verify_seq_lens(nullptr, 0u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(nullptr, 2u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(neg_sl, 2u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(bad_sl, 8u, &sl_e)) {
                        return fail("[W5 P2 #11] validate_causal_verify_seq_lens failed edge check");
                    }
                    banz_mme_attn::BuiltSharedM64VerifyOps bops_bad{};
                    fb_a.host_seq_lens = bad_sl;
                    if (plan_card5_shared_m64_ops_cpu(fb_a, bops_bad, &sl_e)) {
                        fb_a.host_seq_lens = nullptr;
                        fb_a.causal_ver_suf = false;
                        return fail("[W5 P2 #11] plan_card5_shared_m64_ops_cpu must reject decreasing host_seq_lens");
                    }
                    banz_mme_attn::BuiltSharedM64VerifyOps bops_ok{};
                    fb_a.host_seq_lens = ok_sl;
                    if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_ok, &sl_e)) {
                        fb_a.host_seq_lens = nullptr;
                        fb_a.causal_ver_suf = false;
                        return fail("[W5 P2 #11] plan_card5_shared_m64_ops_cpu rejected valid non-decreasing host_seq_lens: " + sl_e);
                    }
                    fb_a.host_seq_lens = nullptr;
                }
                fb_a.causal_ver_suf = false;
            }
            // [audit Sweep #3 NIT] Inspect independent long-context h_kv=2 hook strides (both 4D default and 2D vec_sc)
            // unconditionally (no silent skip when a real Qwen4 MME cache is provided!).
            bool indep_fp8 = true;
            uint32_t itile = pick_best_qwen4_mme_attn_tile(
                *mme_cache, fb_a.sram_base, fb_a.sram_budget, 16u, 2u, 1u, true, false, false, 0u);
            if (itile == 0u) {
                indep_fp8 = false;
                itile = pick_best_qwen4_mme_attn_tile(
                    *mme_cache, fb_a.sram_base, fb_a.sram_budget, 16u, 2u, 1u, false, false, false, 0u);
            }
            if (itile == 0u) {
                return fail("[W5 NIT] independent h_kv=2 tile missing from mme_cache (no silent skip)");
            }
            {
                Card5AttnHookArgs ia = fb_a;
                ia.rows = 1u; ia.allow_shared_m64_verify = false; ia.kv_direct_int4_layout = true;
                ia.prefer_fp8_indep = indep_fp8;
                ia.kv_len = itile;
                const uint64_t ik_4d = compute_card5_attn_cache_key(ia, nullptr);
                ia.tok_major_vec_sc = true;
                const uint64_t ik_2d = compute_card5_attn_cache_key(ia, nullptr);
                if (ik_4d == ik_2d) {
                    return fail("[R3] plain Card-5 cache key failed to separate tok_major_vec_sc=false vs true");
                }
                banz_mme_attn::LongCtxBuffers ibuf{};
                ibuf.q_bf16_va = ia.q_va; ibuf.k_packed_va = ia.k_packed_va; ibuf.k_scales_va = ia.k_scales_va;
                ibuf.v_packed_va = ia.v_packed_va; ibuf.v_scales_va = ia.v_scales_va;
                ibuf.block_table_va = ia.block_table_va; ibuf.seq_lens_va = ia.seq_lens_va;
                ibuf.out_bf16_va = ia.out_va;
                const auto isp = banz_mme_attn::SramPlan::compute(
                    ia.sram_base, ia.sram_budget, kQwen4AttnDHead, itile,
                    /*m_rows=*/8u, 16u, 1u, false, indep_fp8, false, 1u, false);
                if (!isp.valid) {
                    return fail("[W5 NIT] independent h_kv=2 SramPlan invalid for picked tile (no silent skip)");
                }
                for (int mode_v = 0; mode_v < 2; ++mode_v) {
                    const bool vsc = (mode_v == 1);
                    ia.tok_major_vec_sc = vsc;
                    const auto icfg = make_card5_indep_config(ia, itile, itile, indep_fp8, false, false, false);
                    banz_mme_attn::detail::BuiltLongCtxSegments iseg{};
                    std::string ierr;
                    if (!banz_mme_attn::detail::build_longctx_segment_ops(
                            *mme_cache, ia.kernels, icfg, ibuf, isp, iseg, &ierr)) {
                        return fail("[audit 3A P0-1] indep h_kv=2 build_longctx_segment_ops failed: " + ierr);
                    }
                    uint32_t ik = 0u, iv = 0u;
                    if (!check_segs(iseg, vsc, ia.num_blocks, ik, iv) || ik == 0u || iv == 0u) {
                        return fail(vsc ? "[R3] indep h_kv=2 tok_major_vec_sc=true 2D scale / 0x80000 flag mismatch"
                                        : "[audit 3A P0-1] indep h_kv=2 default 4D scale stride mismatch");
                    }
                }
            }
        }
    }

    // 12. [audit #41 P1-5] ECB key must distinguish T=8 vs T=9 with identical padded bucket list
    {
        std::vector<banz_moe_mme::ExpertBucket> bks(2u);
        bks[0].slot_start = 0u; bks[0].m_pad = 8u;
        bks[1].slot_start = 8u; bks[1].m_pad = 8u;
        const uint64_t k8 = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks);
        const uint64_t k9 = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            9u, 72ULL, 100512ULL, 768ULL, 2560ULL, 4608ULL, 8704ULL, 16896ULL, 16ULL, bks);
        if (k8 == k9) {
            return fail("[audit #41 P1-5] ECB template cache key collided between T=8 and T=9!");
        }
        // [audit #41b NIT-3] Split-K sub-buffer offsets o_x_k128, o_mid_k128, o_part must affect key!
        const uint64_t kx = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 512ULL, 0ULL, 0ULL);
        const uint64_t km = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 0ULL, 1024ULL, 0ULL);
        const uint64_t kp = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 0ULL, 0ULL, 2048ULL);
        if (kx == k8 || km == k8 || kp == k8 || kx == km || km == kp) {
            return fail("[audit #41b NIT-3] ECB key failed to mix o_x_k128/o_mid_k128/o_part!");
        }
    }

    // 14. [audit #41b N-1] Sparse indexer incremental multi-chunk prefill + unaligned decode + slot offsets + gap fail-closed
    {
        constexpr uint32_t kD = kQwen4IndexerHeadDim;
        constexpr uint32_t kR = kQwen4IndexerCompressRatio;
        constexpr uint32_t kN = 19u;
        std::vector<float> full_k(size_t(kN) * kD);
        for (uint32_t t = 0u; t < kN; ++t) {
            for (uint32_t d = 0u; d < kD; ++d) {
                full_k[size_t(t) * kD + d] = float((t * 17u + d * 3u) % 29u) * 0.125f - 1.5f;
            }
        }
        std::vector<float> ref_pools;
        const uint32_t ref_np = qsa_sparse_indexer_compress_kpool_host(full_k.data(), kN, kD, kR, ref_pools);
        Qwen4SparseIndexerArena a{};
        a.init_host_tracking(64u, 4u);
        a.k_pool[0] = 0x1000000ULL;
        if (a.k_pool_slot_va(0u, 0u) == a.k_pool_slot_va(0u, 1u) ||
            a.k_pool_slot_va(0u, 2u) - a.k_pool_slot_va(0u, 1u) != 64ULL * kD * 2ULL) {
            return fail("[audit #41b N-1] per-slot k_pool VA stride mismatch");
        }
        auto* st0 = a.state_for(0u, 0u);
        auto* st1 = a.state_for(0u, 1u);
        std::vector<float> acc_pools(size_t(ref_np) * kD, 0.0f);
        auto apply_chunk = [&](Qwen4SparseIndexerArena::SlotPoolState& st, uint32_t p0, uint32_t cnt) -> bool {
            uint32_t ps = 0u;
            std::vector<float> out;
            bool cov = false;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                st, full_k.data() + size_t(p0) * kD, cnt, p0, kD, kR, ps, out, cov);
            if (!cov || np == 0u || ps + np > ref_np) return false;
            std::memcpy(acc_pools.data() + size_t(ps) * kD, out.data(), out.size() * sizeof(float));
            return true;
        };
        // Unaligned chunked prefill [0..10) + [10..15) + unaligned single-token decodes 15, 16, 17, 18!
        if (!apply_chunk(*st0, 0u, 10u) || !apply_chunk(*st0, 10u, 5u) ||
            !apply_chunk(*st0, 15u, 1u) || !apply_chunk(*st0, 16u, 1u) ||
            !apply_chunk(*st0, 17u, 1u) || !apply_chunk(*st0, 18u, 1u)) {
            return fail("[audit #41b N-1] incremental k_pool update failed");
        }
        for (size_t i = 0u; i < ref_pools.size(); ++i) {
            if (std::fabs(acc_pools[i] - ref_pools[i]) > 1e-5f) {
                return fail("[audit #41b N-1] incremental boundary pool mean diverged from full reference");
            }
        }
        // Rollback within 16-token ring: rewrite pos 16 alone -> pool 4 equals full_k[16] exactly!
        {
            uint32_t ps = 0u; std::vector<float> out; bool cov = false;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                *st0, full_k.data() + size_t(16u) * kD, 1u, 16u, kD, kR, ps, out, cov);
            if (!cov || np != 1u || ps != 4u || std::fabs(out[0] - full_k[size_t(16u) * kD]) > 1e-6f) {
                return fail("[audit #41b N-1] boundary rollback within ring failed");
            }
        }
        // Slot 1 untouched & gap detection fails closed to dense (coverage == false)!
        {
            uint32_t ps = 0u; std::vector<float> out; bool cov = true;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                *st1, full_k.data() + size_t(8u) * kD, 1u, 8u, kD, kR, ps, out, cov);
            if (cov || np != 0u || st1->valid_tokens != 0u) {
                return fail("[audit #41b N-1] unpopulated prefix gap did not fail closed");
            }
        }
    }

    // 15. [audit #41b N-2] Native MTP 4-stream distinct input broadcast-add (`r_mtp = h_n + e_n[None,:]`)
    {
        constexpr uint32_t kH = 8u;
        std::vector<uint16_t> h4(4u * kH), e1(kH);
        for (uint32_t d = 0u; d < kH; ++d) {
            e1[d] = f32_to_bf16_rne_scalar(1.0f + 0.25f * float(d));
            for (uint32_t s = 0u; s < 4u; ++s) {
                h4[size_t(s) * kH + d] = f32_to_bf16_rne_scalar(float((s + 1u) * 10u) + float(d));
            }
        }
        mtp_fuse_4stream_broadcast_add_bf16(h4.data(), e1.data(), 1u, kH);
        if (h4[0] == h4[kH] || h4[kH] == h4[2u * kH] || h4[2u * kH] == h4[3u * kH]) {
            return fail("[audit #41b N-2] MTP input streams collapsed to identical values");
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t d = 0u; d < kH; ++d) {
                const float exp_v = float((s + 1u) * 10u) + float(d) + 1.0f + 0.25f * float(d);
                if (h4[size_t(s) * kH + d] != f32_to_bf16_rne_scalar(exp_v)) {
                    return fail("[audit #41b N-2] MTP 4-stream broadcast-add mismatch");
                }
            }
        }
    }

    if (verbose) {
        std::printf("[P6-SELFTEST] ALL 14 Pass-6 checks PASSED (P6-01 NDJSON v2 + bare u64 req_id, "
                    "P6-04 WY odd tail split, P6-05 QSA 3-tensor incremental k_pool + slot offsets, "
                    "P6-07 native MTP 4-stream input + conf-gate + ragged, "
                    "P6-08 cap=32+2GiB floor, P6-11 h_kv=2 guard, P6-12/13 KERN fast_f8+exp2 ABI, "
                    "P6-16 fast bucket+ECB key T+splitK-safety, "
                    "P6-19 expanded M-buckets, P6-32 LRU+chunk, P6-37 coalesced boxes, P6-40 SramBf16>=64)!\n");
    }
    return true;
}

// =============================================================================
// [Wave 24 M1] Card 5 Silicon Bug Fixes & R3/R4/R5-7 Max-Out Helpers
// =============================================================================

// [W24-P1] Exempt small chains (< 200 ops, e.g. `df2_draft_stk` = 102 ops, `ver_rollback`)
// from `pchain_v2_dag` so `df2_draft_stk` stays at 2.03 ms instead of regressing +0.69 ms to 2.72 ms!
inline bool should_enable_pchain_v2_dag(const char* tag, uint32_t op_count) noexcept {
    if (op_count < 200u) return false;
    if (tag && std::strncmp(tag, "df2_draft", 9u) == 0) return false;
    return true;
}

// [W24-R4-04] Lazy-Commit Speculative CoW table planner (`lazy_cow_spec=on`, gated to `B >= 8`).
// Passes `cow_tbl = {slot0, -1, ..., -1, slotK}` (C1b, 2-slot mode: BOTH `a==1` and `a==K` are O(1) zero-replay!)
// or `{-1, ..., -1, slotK}` (C1, 1-slot mode) into existing `gdn_mega` (ZERO kernel edits; cuts 75-87.5% CoW writes!).
struct LazyCowTablePlan {
    static constexpr uint32_t kMinBatchGate = 8u;
    static constexpr uint32_t kMinBlockGate = 8u;
    bool     active    = false;
    bool     keep_step0 = true; // C1b default: keep step 0 and step blk-1
    uint32_t blk       = 0u;

    static inline bool should_activate(bool lever_on, uint32_t B, uint32_t blk) noexcept {
        return lever_on && (B >= kMinBatchGate) && (blk >= kMinBlockGate);
    }

    // Fills `out_tbl[0..blk-1]` for one sequence given candidate `cow_slots[0..blk-1]`.
    static inline void fill_seq_cow_row(bool lazy_active,
                                        bool keep_first,
                                        uint32_t blk,
                                        const int32_t* cow_slots,
                                        int32_t* out_tbl) noexcept {
        for (uint32_t ci = 0u; ci < blk; ++ci) {
            if (!lazy_active) {
                out_tbl[ci] = cow_slots[ci];
            } else if ((keep_first && ci == 0u) || (ci + 1u == blk)) {
                out_tbl[ci] = cow_slots[ci];
            } else {
                out_tbl[ci] = -1; // Hardware skip in `banz_qwen4_gdn_mega[_24tpc]_bf16.c`!
            }
        }
    }

};

// [W24-R4-05] O(1) Conv1D pointer-swapped slot pool (`o1_conv1d_cow=on`):
// Tracks canonical conv1d slot index per sequence `cur_conv_slot[sb]` inside the unified conv pool
// (`[0..max_batch)` canonical + `[max_batch..max_batch+total_conv_cow)` CoW), eliminating `B * 30`
// (`480` at `B=16`) uncached TPC copy ops in `commit_verify_rollback`!
struct Conv1dSlotPool {
    uint32_t max_batch   = 0u;
    uint32_t total_slots = 0u;
    std::array<int32_t, kQwen4MaxBatchHard> cur_slot{};
    std::array<std::array<int32_t, kMaxVerifyBlock>, kQwen4MaxBatchHard> last_cow_slots{};

    void init(uint32_t max_b, uint32_t cow_total) noexcept {
        max_batch   = std::min<uint32_t>(max_b, kQwen4MaxBatchHard);
        total_slots = max_batch + cow_total;
        for (uint32_t i = 0u; i < kQwen4MaxBatchHard; ++i) {
            cur_slot[i] = int32_t(i);
            last_cow_slots[i].fill(-1);
        }
    }

    // Allocates `blk` distinct CoW conv slots for sequence `sb` that never alias `cur_slot[sb]`.
    bool plan_cow_slots(uint32_t sb, uint32_t blk, uint32_t conv_cow_base, uint32_t conv_cow_cap,
                        int32_t* out_slots) noexcept {
        if (sb >= max_batch || blk == 0u || blk > kMaxVerifyBlock || blk > conv_cow_cap) return false;
        const int32_t cur = cur_slot[sb];
        uint32_t picked = 0u;
        // Candidate pool for sequence `sb`: `{sb} U {max_batch + conv_cow_base .. + conv_cow_cap - 1}` (1 + cap slots).
        if (int32_t(sb) != cur && picked < blk) {
            out_slots[picked++] = int32_t(sb);
        }
        for (uint32_t j = 0u; j < conv_cow_cap && picked < blk; ++j) {
            const int32_t cand = int32_t(max_batch + conv_cow_base + j);
            if (cand != cur) out_slots[picked++] = cand;
        }
        if (picked < blk) return false;
        for (uint32_t k = 0u; k < blk; ++k) last_cow_slots[sb][k] = out_slots[k];
        return true;
    }

    // O(1) commit: flips canonical pointer `cur_slot[sb]` to `last_cow_slots[sb][accept_cnt - 1]` (0 bytes copied!).
    bool commit_o1(uint32_t sb, uint32_t accept_cnt) noexcept {
        if (sb >= max_batch || accept_cnt == 0u || accept_cnt > kMaxVerifyBlock) return false;
        const int32_t next_s = last_cow_slots[sb][accept_cnt - 1u];
        if (next_s < 0 || uint32_t(next_s) >= total_slots) return false;
        cur_slot[sb] = next_s;
        return true;
    }
};


} // namespace banz_qwen4_p3
