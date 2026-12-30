// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_session: one DeepSeek V4.1 1214 sequence on the cards, a rank at a time (e2 HANDOFF C3e9a), shared by
// banz_dsv41_chain (golden runs) and banz_dsv41_runner (serving). A Rank owns its card from the thread that opened
// it (DirectScalCard accepts launches only there). setup compiles every layer, uploads the rank's weights and
// kernels, the RoPE tables, one KV pool (every sink layer's window ring of ring_rows rows, each kv source's compressed
// rows; dw::kv_pool_layout, widen_rings) and the compressor tails (tail_rows), then plans the step once (every step
// reuses the plan, its MME templates and its arena). A step runs one row: every sink layer's seq_meta and model.py
// list (dw::decode_list), the
// step inputs, then the live step with the collectives summed in rank order on the host (banz::RankOrderReduce).
// reset puts a rank back at a sequence's start: KV zeros, the compressor tails at model.py's start, no n-gram history.
// While a source's compressed rows fit the indexer's top-k, the indexer is the identity (model.py re-sorts its picks
// into position order); past it a step refuses, unless Config::indexer runs P9's indexer on the cards (P9W): then the
// host writes each list's window ring part and seq_meta, the card its top-k part, and readers share their source's list.
// Config::max_slots chat slots share the plan and its bound launches: the KV pool, key pools and compressor tails hold
// a slice a slot (dw::page_slots), step_slot points the block tables at its slot and reset_slot clears its slice alone.
// Every sink layer's seq_meta and list live in one slab (meta::MetaSlab), copied to the card in one H2D copy a step;
// they are step state, rewritten every step for the slot being stepped, so no slot's state lives there.
// step_batch runs several rows in one launch (BANZ_DSV41_BATCH_STEP=1): a plan a padded row bucket (BucketPlan, made
// on first use) shares the rank's weights, kernels, KV pool, key pools and compressor tails and holds its own tables,
// seq_meta, lists and arena; every launch row reaches its own slot, padding rows none. One row stays on step_slot.
// Row buckets go up to BANZ_DSV41_MAX_BATCH_BUCKET (max_batch_bucket); BANZ_DSV41_KERNEL_MODE=hybrid mixes the routed
// expert kernels by bucket (Kernels, bucket_kernels).
// BANZ_CORE_DUAL_MICROBATCH=1 (off by default) splits an even SRAM tier bucket of 32 or 48 rows into two half-bucket
// microbatches on compute0 and compute1 once every rank votes yes (dual_wire, try_dual_launch); unset or 0 leaves
// every launch exactly as before.
#pragma once

#include "banz/core/chain/dual_microbatch_live.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/pingpong_bank.hpp"
#include "banz/core/chain/sum_chain_card.hpp"
#include "banz/core/experts/even_spacing.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/pinned_host.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/runtime_session.hpp"
#include "banz_dsv41_experts.hpp"
#include "banz/activation_plan.hpp"
#include "banz/core/finite_finder.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/step_executor.hpp"
#include "banz_dsv41_cm_slut_lu.hpp"
#include "banz_dsv41_dense_fp8.hpp"
#include "banz/core/key_search/wide_rank.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_multistep.hpp"
#include "banz/core/direct/overflow_latch.hpp"
#include "banz/core/direct/step_hooks.hpp"
#include "banz/core/attention/dd_mme_attn.hpp"
#include "banz/core/exchange_host_sum.hpp"
#include "banz/core/step_rerun.hpp"
#include "banz/core/steer/steer_session.hpp"
#include "banz/core/direct/index_scores.hpp"
#include "banz/core/key_search/idx_score_mme_card.hpp"
#include "banz/core/session/gather_pool.hpp"
#include "banz_dsv41_ep4_join6.hpp"
#include "banz/core/sampling/fast_logits.hpp"
#include "banz/core/sampling/read_switches.hpp"
#include "banz_dsv41_hc_mixes_mme.hpp"
#include "banz_dsv41_kv_prep_fused.hpp"
#include "banz/core/session/chat_places.hpp"
#include "banz/core/session/rank_mesh.hpp"
#include "banz_dsv41_serve.hpp"
#include "banz/core/experts/hot_budget.hpp"
#include "banz/core/prompt_dump.hpp"
#include "banz/core/room_list.hpp"
#include "banz/core/session/position_redirect.hpp"
#include "banz/core/session/prompt_files.hpp"
#include "banz/core/session/chain_index.hpp"
#include "banz/core/session/host_key_lists.hpp"
#include "banz/core/session/key_index_hooks.hpp"
#include "banz/core/session/expert_sum_hooks.hpp"
#include "banz/core/session/layer_hooks.hpp"
#include "banz/core/session/live_step.hpp"
#include "banz/core/session/attention_step.hpp"
#include "banz/core/session/expert_loops.hpp"
#include "banz/core/ffn/dense_job_hooks.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/core/session/row_inputs.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/step_tables.hpp"
#include "banz/core/session/card_start.hpp"
#include "banz/core/session/card_walk.hpp"
#include "banz/core/session/chat_copies.hpp"
#include "banz/core/session/direct_start.hpp"
#include "banz/core/session/sum_cast.hpp"
#include "banz/core/session/chat_memory.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/core/session/launch_steps.hpp"
#include "banz/core/session/session_direct_step.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/serve/solo_piece.hpp"
#include "banz/core/attention/card_attn_chains.hpp"
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/key_search/mme_idx.hpp"
#include "banz/core/key_search/mme_indexer.hpp"
#include "banz/core/key_search/idx_trace.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/core/key_search/idx_real_rows.hpp"
#include "banz/core/launch_keep.hpp"
#include "banz/core/session/step_slab.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz/core/session/behind_books.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/core/drafts/wide_walk.hpp"
#include "banz/core/drafts/full_walk.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz/core/exchange_ksob.hpp"
#include "banz/core/exchange_ksob_hold.hpp"
#include "banz_dsv41_shared_mid_fused.hpp"
#include "banz_dsv41_vision.hpp"
#include "banz/core/experts/few_rows_loop.hpp"
#include "banz/core/experts/shared_in_route.hpp"

#include "banz/core/prompt_pass.hpp"
#include "banz/core/attention/row_meta.hpp"
#include "banz/core/host_pages.hpp"
#include "banz/core/setup_watch.hpp"
#include "banz/core/step_head_clock.hpp"
#include "banz/dsv41_engram.hpp"
#include "banz/dsv41_head_facts.hpp"
#include "banz/dsv41_kv_quant.hpp"
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz/core/drafts/dspine2_sidecar.hpp"
#include "banz_dsv41_dspine2_target.hpp"  // Rank::dspine2_target (target::DirectLane)
#include "banz_dsv41_dspine2_committed.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <optional>
#include <span>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// This runner's names of the core logits read switches (banz/core/sampling/read_switches.hpp).
namespace banz::core {

inline const LogitsReadSwitches& logits_read_switches() noexcept {
    static constexpr LogitsReadSwitches kNames{"BANZ_DSV41_FAST_LOGITS_PIPE", "BANZ_DSV41_FAST_LOGITS_CHUNK_ROWS",
                                               "BANZ_DSV41_DRAFT_TOPK_THREADS"};
    return kNames;
}

}  // namespace banz::core

// The rank card and the step's bytes (banz/core/session/host_card.hpp) under this session's short name, with the RoPE
// tables and compressor tails a graph names.
namespace banz::dsv41::cardtool {
using namespace ::banz::core::session;

inline bool upload_rope(Card& card, const ge::LayerGraph& graph, uint32_t positions, std::vector<RopeTableVa>& out,
                        std::string& err) {
    return ::banz::core::session::upload_rope(card, rope_keys(graph), positions, out, err);
}
}  // namespace banz::dsv41::cardtool

// The step slab (banz/core/session/step_slab.hpp).
namespace banz::dsv41::meta {
using banz::core::session::kMetaAlignment;
using banz::core::session::LayerBytes;
using banz::core::session::LayerSlice;
using banz::core::session::MetaSlab;
}  // namespace banz::dsv41::meta

// The commit behind the check (banz/core/session/commit_behind.hpp): rows reused modulo 160, a draft reads back 128
// positions; the commit plans of 8 rows and more.
namespace banz::dsv41::draft_behind {
using namespace ::banz::core::session::behind;
inline constexpr Behind kBehind{{mtp::kDefaultMtpRingSize, mtp::kDefaultMtpSlidingWindow}, {8u, 16u, 32u, 64u, 128u}};
}  // namespace banz::dsv41::draft_behind

namespace banz::dsv41 {

// The core's key index and attention caches and the kernels they run for this model.
using namespace ::banz::core::key_search;
using namespace ::banz::core::attention;
namespace boot_kernels = ::banz::core::boot_kernels;

inline constexpr MmeIdxKernels kMmeIdxKernels{{"banz_dsv41_idx_q_to_f8", "banz_dsv41_idx_q_to_f8.o"},
                                              {"banz_dsv41_idx_mme_reduce_f32", "banz_dsv41_idx_mme_reduce_f32.o"}};

inline MmeIndexerKernels mme_indexer_kernels() noexcept {
    const bool fp4 = kv_quant_on();
    return {fp4 ? core::KernelFile{"banz_dsv41_idx_k_gather_fp4", "banz_dsv41_idx_k_gather_fp4.o"}
                : core::KernelFile{"banz_dsv41_idx_k_gather_bf16", "banz_dsv41_idx_k_gather_bf16.o"},
            {"banz_dsv41_idx_mme_reduce_bf16", "banz_dsv41_idx_mme_reduce_bf16.o"},
            {"banz_dsv41_idx_cand_gather_bf16", "banz_dsv41_idx_cand_gather_bf16.o"},
            fp4};
}

// The gather of a chat's stored rows into BF16 key tiles, by what its pages hold: FP4 codes or BF16 rows.
constexpr core::KernelFile kv_gather_kernel(bool fp4_pages) noexcept {
    return fp4_pages ? core::KernelFile{"banz_dsv4_kv_gather_fp4", "banz_dsv4_kv_gather_fp4.o"}
                     : core::KernelFile{"banz_dsv4_kv_gather_bf16", "banz_dsv4_kv_gather_bf16.o"};
}

// BANZ_CORE_KV_UNPACK_FP4_FAST: the faster build tried before it (banz/core/attention/key_gather.hpp).
inline core::attention::GatherBuild fast_kv_gather() noexcept {
    return core::attention::fast_gather_for(core::attention::kv_unpack_fp4_fast_on(), kv_quant_on());
}

inline MmeAttnKernels mme_attn_kernels() noexcept {
    return {kv_gather_kernel(kv_quant_on()), {kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile}, fast_kv_gather()};
}

// Writing step attention on the card: the merge and the scalar key list, and what the stored pages hold.
inline core::direct::CardAttnFacts card_attn_facts() noexcept {
    return {kDdMmeAttnMergeElf, kDdMmeAttnKeylistElf, kv_quant_on()};
}

// BANZ_CORE_FINITE_FINDER on this family's step plan (banz/core/session/session_finder.hpp).
inline constexpr core::session::FinderNames kFinderNames{"moe_route", {"mhc_pre_attn_collapse|", "mhc_pre_ffn_collapse|"},
                                                         {kHcMixesPreAttnOpName, kHcMixesPreFfnOpName}, "dsv4_moe_gate", "router_logits"};

// The names of the ops whose sums the core starts early, and the readers of the sums that end at the wire
// (banz/core/session/session_sum_readers.hpp).
inline constexpr core::session::ExpertOps    kExpertOps{"moe_route", "moe_combine", ksob_early::kSendAfterOp, "ffn_allreduce"};
inline constexpr core::session::DeferredLane kMixerSum{
    "mixer_allreduce", {"mhc_post_mixer_scatter/mhc_ms_post_bf16", "mhc_post_attn_scatter/mhc_ms_post_bf16"}};
inline constexpr std::string_view            kExpertSumReader = "moe_combine_shared";

using SumReaders = core::session::WireSumReaders<HcMixesMmeCache, DenseFp8Cache::SkipQuantPlan, DeferredReduceInfo>;

}  // namespace banz::dsv41

namespace banz::dsv41::session {

namespace act  = banz::act;
namespace cs   = banz::core::session;
namespace dw   = banz::dsv41;
namespace ct   = banz::dsv41::cardtool;
namespace meta = banz::dsv41::meta;
namespace idx_rows = banz::dsv41::idx_rows;
namespace idx_wide = banz::core::idx_wide;
using namespace ::banz::core::session;  // the core's session parts (runtime_session.hpp) under this session's names

constexpr uint32_t kWindow   = 128u; // window list entries of every sink layer (the 1214's window)
constexpr uint32_t kTailRows = 18u;  // compressor tail rows a chat slot at least (B12 INTERFACE.md section 3)
constexpr uint32_t kTailAlign = 4u;  // tail rows round up to the largest pooling ratio of the 1214 family
// The indexer's top-k (512 unless BANZ_DSV41_DSA_TOPK says 256 or 384): a list past it needs the indexer.
inline const uint32_t kTopK  = ::banz::core::key_search::cand_check::use_dsa_topk(std::getenv("BANZ_DSV41_DSA_TOPK"));
constexpr uint32_t kPrefillChunk    = 32u;                             // default prefill chunk rows when unset
constexpr uint32_t kMaxPrefillChunk = banz::kPaddedRowBuckets.back();  // largest padded row bucket (128)
constexpr size_t   kSeqMetaBytes     = 16u;    // a sink layer's seq_meta (dw::compressed_seq_meta: 4 int32)

// The routed expert kernels of a rank's plans (BANZ_DSV41_KERNEL_MODE):
//   UnpackSram  unset, empty or "unpack_sram": the expanded MME experts on every plan;
//   Rgemv       "rgemv": the compact experts on every plan;
//   Hybrid      "hybrid" (opt-in): the expanded MME experts on the one row plan and the 16 row bucket (one row decode
//               and the 16 row MME prefill chunk, the fast ones live), the compact experts on the 4 and 8 row decode
//               buckets (2,544 records each instead of 37,024 and 52,384) and on 24 and 32 when
//               BANZ_DSV41_MAX_BATCH_BUCKET allows them.
enum class Kernels : uint8_t { UnpackSram, Rgemv, Hybrid };

// ---- BANZ_DSV41_DSA_TOPK=256 or 384: the spec the graphs compile from ----
// The select launches, the short lists and the list widths all follow topk_tokens of the spec file, so a smaller top-k is
// a copy of that file in memory with this one number changed. At 512 the graphs read the model's own file, as before.
namespace dsa_spec {

// Sets topk_tokens of a spec's text to `keys`; refused unless the text names it once, with the model's own count.
inline bool set_topk(std::string& text, uint32_t keys, std::string& err) {
    static constexpr std::string_view kKey = "\"topk_tokens\"";
    const std::string own = std::to_string(::banz::core::key_search::cand_check::kTopK);
    const size_t      at  = text.find(kKey);
    if (at == std::string::npos || text.find(kKey, at + 1u) != std::string::npos) {
        return (err = "the spec does not name topk_tokens exactly once", false);
    }
    const size_t from = text.find_first_not_of(" \t\r\n:", at + kKey.size());
    const size_t to   = from == std::string::npos ? from : text.find_first_not_of("0123456789", from);
    if (to == std::string::npos || text.compare(from, to - from, own) != 0) {
        return (err = "the spec's topk_tokens is not " + own, false);
    }
    text.replace(from, to - from, std::to_string(keys));
    return true;
}

// `text` as a file of this process alone, there until the process ends; "" when the system gives none.
inline std::string memory_file(const std::string& text) {
    const int fd = ::memfd_create("banz_dsa_spec", MFD_CLOEXEC);
    if (fd < 0) return {};
    for (size_t done = 0u; done < text.size();) {
        const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
        if (n <= 0) return (::close(fd), std::string{});
        done += static_cast<size_t>(n);
    }
    return "/proc/self/fd/" + std::to_string(fd);
}

struct File {
    std::string path;  // empty: refused, `err` says why
    std::string err;
};

inline File make_file(const std::string& spec_path, uint32_t keys) {
    std::ifstream in(spec_path, std::ios::binary);
    std::string   text((std::istreambuf_iterator<char>(in)), {}), err;
    if (!in.is_open() || text.empty()) return {{}, "BANZ_DSV41_DSA_TOPK: cannot read " + spec_path};
    if (!set_topk(text, keys, err)) return {{}, "BANZ_DSV41_DSA_TOPK: " + err};
    File out{memory_file(text), {}};
    if (out.path.empty()) out.err = "BANZ_DSV41_DSA_TOPK: no memory file for the spec";
    return out;
}

// The file the graphs of the spec at `spec_path` compile from: itself at the model's own top-k, else its one copy,
// made at the first call.
inline File file_of(const std::string& spec_path) {
    if (kTopK == ::banz::core::key_search::cand_check::kTopK) return {spec_path, {}};
    static std::mutex                  lock;
    static std::map<std::string, File> made;
    const std::lock_guard<std::mutex>  hold(lock);
    const auto                         it = made.find(spec_path);
    return it != made.end() ? it->second : made.emplace(spec_path, make_file(spec_path, kTopK)).first->second;
}

}  // namespace dsa_spec

// ---- BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB, BANZ_DSV41_MOE_MIN_TOPK: tail pruning of the expert router's picks ----
// Off by default. On, banz_dsv4_router_prune_f32 runs behind the router of every layer the compact expert loop takes: a
// row's trailing picks go (id -1, weight 0) once the ones before them hold `cumprob` of its weight, never below
// `min_topk` picks, and the rest are scaled up to the row's routed scale. The loop skips negative ids.
namespace tail_prune {

inline constexpr const char* kFile = "banz_route_rows4_prune_f32.o";

struct Rule {
    float    cumprob  = 0.0f;  // 0: off
    uint32_t min_topk = 4u;
    bool     on() const noexcept { return cumprob > 0.0f; }
};

// cumprob: a plain decimal from 0.85 to 0.99, else off. min_topk: one digit from 2 to 6, else 4.
inline Rule rule_of(const char* cumprob, const char* min_topk) noexcept {
    Rule rule;
    if (min_topk != nullptr && min_topk[0] >= '2' && min_topk[0] <= '6' && min_topk[1] == '\0') {
        rule.min_topk = static_cast<uint32_t>(min_topk[0] - '0');
    }
    if (cumprob == nullptr) return rule;
    const char* const end = cumprob + std::strlen(cumprob);
    double            v   = 0.0;
    const auto        got = std::from_chars(cumprob, end, v, std::chars_format::fixed);
    if (got.ec == std::errc{} && got.ptr == end && v >= 0.85 && v <= 0.99) rule.cumprob = static_cast<float>(v);
    return rule;
}
inline const Rule& rule() noexcept {
    static const Rule r = rule_of(std::getenv("BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB"), std::getenv("BANZ_DSV41_MOE_MIN_TOPK"));
    return r;
}

// The launch over a layer's picks, ids I32 and weights FP32 [top_k, rows], in place.
inline ::ge::TpcLaunchParams launch_of(const dw::RoceFp32Kernel& kernel, uint64_t ids_va, uint64_t w_va, uint32_t top_k,
                                       uint32_t rows, const Rule& rule) {
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, kernel);
    ::banz::core::chain::put_grid(p, {rows, 1u}, {std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores), 1u});
    p.tensors = {::ge::make_tpc_tensor_2d(ids_va, ::ge::kTpcDtInt32, top_k, rows),
                 ::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, top_k, rows)};
    p.srfs    = {std::bit_cast<uint32_t>(rule.cumprob), rule.min_topk};
    return p;
}

}  // namespace tail_prune

inline const char* kernels_name(Kernels k) {
    return k == Kernels::Rgemv ? "rgemv" : k == Kernels::Hybrid ? "hybrid" : "unpack_sram";
}

// BANZ_DSV41_KERNEL_MODE as Kernels; another value is refused naming it.
inline bool kernels_from_env(Kernels& out, std::string& err) {
    const char* v = std::getenv("BANZ_DSV41_KERNEL_MODE");
    out           = Kernels::UnpackSram;
    if (v == nullptr || *v == '\0' || std::strcmp(v, "unpack_sram") == 0) return true;
    if (std::strcmp(v, "rgemv") == 0 || std::strcmp(v, "hybrid") == 0) {
        out = v[0] == 'r' ? Kernels::Rgemv : Kernels::Hybrid;
        return true;
    }
    return (err = std::string("BANZ_DSV41_KERNEL_MODE=") + v + " is neither unpack_sram, rgemv nor hybrid", false);
}

// The kernel mode a plan of `rows` launch rows compiles with: as the environment says outside hybrid; under hybrid the
// compact experts on the 4, 8, 24 and 32 row buckets, the expanded MME experts on the one row plan and the 16 row
// bucket.
inline dw::KernelMode bucket_kernels(Kernels k, uint32_t rows) {
    if (k != Kernels::Hybrid) return dw::KernelMode::Env;
    return rows == 1u || rows == 16u ? dw::KernelMode::UnpackSram : dw::KernelMode::Rgemv;
}

// The largest padded row bucket a launch may take unless BANZ_DSV41_MAX_BATCH_BUCKET says: 32 under rgemv, 16 under
// unpack_sram and hybrid (unpack_sram plans 37,024 to 144,544 records a bucket from 4 to 32 rows; every bucket to 32
// overflowed the card's SCAL pool live on the first B=4 step).
inline uint32_t default_max_bucket(Kernels k) {
    return k == Kernels::Rgemv ? kPrefillChunk : 16u;
}

// BANZ_DSV41_MAX_BATCH_BUCKET: the rows of the largest launch (a whole count from 1, its largest padded row bucket at
// most it, capped at 32), default_max_bucket(k) when unset; 0 or anything else is refused naming it.
inline bool max_batch_bucket(Kernels k, uint32_t& out, std::string& err) {
    const cs::RowSetting s{"BANZ_DSV41_MAX_BATCH_BUCKET", default_max_bucket(k), std::string(" under ") + kernels_name(k),
                           banz::kPaddedRowBuckets.back()};
    if (!cs::rows_from_env(s, out, err)) return false;
    if (std::getenv(s.name) != nullptr) out = bucket_at_most(out);
    return true;
}

// What every rank of a run reads (core::session::RunConfig): the 1214 spec, the TP pack folder (rank<r>.bnzw), the DeepSeek
// TPC ELF folder; `mtp` is BANZ_DSV41_NEXTN above 0 (every plan pins the DSpark hidden tap, dw::kMtpTapLayers), kv_pages
// BANZ_UNIFIED_KV_POOL=1, host_kv_bytes BANZ_DSV41_HOST_KV_GIB, host_kv_restore_bytes BANZ_DSV41_HOST_KV_RESTORE_MIB and
// kv_card_bytes BANZ_CORE_KV_POOL=1.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
struct CommittedDevice {
    ct::Card& card;
    dspine2::OwnedVA allocate(uint64_t n, std::string& err) {
        using Block = dspine2::target::Allocation<::ge::DirectScalCard>;
        auto owner = std::make_shared<Block>(card.dev());
        if (!owner->create(n, err)) return {};
        return {owner->block.dev_va, owner->block.bytes, owner};
    }
    bool read(uint64_t va, void* bytes, uint64_t n, std::string& err) {
        return dspine2::target::transfer(card.dev(), va, bytes, n, false, err);
    }
    bool write(uint64_t va, void* bytes, uint64_t n, std::string& err) {
        return dspine2::target::transfer(card.dev(), va, bytes, n, true, err);
    }
};

// The committed store as the serve loop feeds it. The loop names a picture's rows by content, with ids below 0
// (PictureRows::match_ids) no token table holds; the cards were fed the picture token there. Those rows are kept under
// that token, always the first one seen, so the text of a chat's kept rows never changes. Before any picture an id below
// 0 is refused as ever.
template <class Device>
class PictureStore final : public dspine2::CommittedStore<Device> {
    using Base = dspine2::CommittedStore<Device>;
    int32_t              picture_ = -1;
    std::vector<int32_t> ids_;

public:
    explicit PictureStore(Base&& rows) : Base(std::move(rows)) {}
    void saw_picture(int32_t token) noexcept {
        if (picture_ < 0) picture_ = token;
    }
    bool commit(unsigned slot, uint64_t generation, uint32_t first, std::span<const int32_t> history,
                const dspine2::producer::Directory& src, std::string& err) {
        const auto by_content = [](int32_t id) { return id < 0; };
        if (picture_ < 0 || std::none_of(history.begin(), history.end(), by_content))
            return Base::commit(slot, generation, first, history, src, err);
        ids_.assign(history.begin(), history.end());
        std::replace_if(ids_.begin(), ids_.end(), by_content, picture_);
        return Base::commit(slot, generation, first, ids_, src, err);
    }
};

// A rank's store, set from a plain one (dspine2_prepare_store).
template <class Device>
struct PictureStorePtr : std::unique_ptr<PictureStore<Device>> {
    PictureStorePtr& operator=(std::unique_ptr<dspine2::CommittedStore<Device>> rows) {
        this->reset(rows != nullptr ? new PictureStore<Device>(std::move(*rows)) : nullptr);
        return *this;
    }
};

#endif
using Config = cs::RunConfig<dw::EngramHost, dw::KvPages>;

using BucketPlan = cs::BucketPlan<dw::StepViews, dw::RankDriver, dw::TableWrite>;

// ---- DSpark / MTP on the cards (Config::mtp; BANZ_DSV41_NEXTN above 0) ----

// The commit plans' launch rows (a commit of n rows runs on the smallest that holds it) and the draft plans'
// (5 rows for single-slot, plus batched multi-slot plans 20 and 40 for up to 8 concurrent decode slots).
inline constexpr std::array<uint32_t, 7> kMtpCommitRows     = {1u, 4u, 8u, 16u, 32u, 64u, 128u};
inline constexpr std::array<uint32_t, 6> kMtpDraftBatchRows = {20u, 40u, 48u, 72u, 80u, 120u};
inline constexpr uint32_t                kMtpDraftRows      = dw::mtp::kDefaultMtpBlockSize;
// The draft list (dw::MtpRing::draft_lists): the window's ring rows, then every draft row.
inline constexpr uint32_t kMtpListWidth = dw::mtp::kDefaultMtpSlidingWindow + kMtpDraftRows;

using MtpPlan      = cs::DraftPlan<dw::StepViews, dw::RankDriver, dw::TableWrite>;
using MtpRank      = cs::DraftRings<dw::StepViews, dw::KvPoolLayout, MtpPlan>;
using MtpCand      = cs::DraftCand;
using RankMtpTopK  = cs::RankDraftTop;
using TapWbBuf     = cs::TapStage<dw::RoceFp32Kernel>;
inline constexpr cs::StreamMean kTapMean{"mhc_collapse_bf16", "mhc_collapse_bf16.o", 4u};

// Called after every backbone step that has a sink (rank 0 of a DSpark run): the step's driver and arena and the rows
// it fed. Empty: no step reads its tap.
using TapSink = std::function<bool(const dw::RankDriver&, uint64_t arena, const std::vector<TapRow>&, std::string&)>;

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
// ---- BANZ_CORE_DSPINE2=1: the block draft sidecar in DSpark's place (banz/core/drafts/dspine2_sidecar.hpp) ----
namespace dspine2_host {
namespace dsc = ::banz::core::drafts::sidecar;

// The switch and every rank's pack, checked whole (manifest, TOC CRC-32, SHA-256, dtypes, card budget, freed HBM) by
// the runner before any card opens and read only after. Off (unset or anything but the literal 1): empty.
struct Packs {
    dsc::DSpine2Config                    config;
    std::vector<dsc::DSpine2SidecarState> ranks;  // one a rank, alive until the process ends
};

inline Packs& packs() noexcept {
    static Packs p;
    return p;
}

// True when the sidecar replaces DSpark: no DSpark weight, plan or ring goes on any card.
inline bool replaces_mtp() noexcept { return packs().config.enabled; }
}  // namespace dspine2_host
#endif

// Dynamic active-slot indexer trimming (BANZ_DSV41_ACTIVE_IDX_SLOTS=1, default on).
// Both banz_dsv41_idx_score_bf16 and banz_dsv41_idx_select_bf16 read S = get_dim_size(scores, 0)
// dynamically (multiple of 128), while bits/summ only require >= the size for S. Shrinking scores
// from full compiled ip.slots (up to 65536) to the smallest power-of-2 multiple of 128 covering
// the launch's max active compressed slot cuts idx_allreduce bytes and packs idx_score onto all 24 TPCs.
inline bool active_idx_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_ACTIVE_IDX_SLOTS");
    return on;
}

inline bool skip_slot_zero_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_SKIP_SLOT_ZERO");
    return on;
}

// Controls epilogue (`final_norm` + `lm_head_sram_shortlist`) pruning when no rows or only a narrow
// subset of rows request logits/greedy/topk (`BANZ_DSV41_SKIP_PREFILL_LM_HEAD`, default 1).
inline bool skip_prefill_lm_head_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_SKIP_PREFILL_LM_HEAD"); }

// Decides whether CompactMoE should claim `rows` ahead of VMOE when both are enabled, preventing VMOE's
// default max_rows (32) from stealing buckets >= compact_moe_min_rows (e.g. b=24/32 with MIN_ROWS=24).
inline bool compact_moe_claims_rows(uint32_t rows) noexcept {
    return dw::compact_moe_mme_on() && rows >= dw::compact_moe_min_rows();
}

// Enables CompactMoE / VMOE routed-expert acceleration on DSpark MtpDraft graphs (`rows` in 5..120)
// using isolated per-rank caches (`r.mtp_compact_moe` / `r.mtp_vmoe`) so backbone caches (`n_local=96`,
// L0..L39) and MTP stage caches (`n_local=32`, L40..L42) never share FP8 scale or scratch allocations.
// Default ON (`1`); set `BANZ_DSV41_MTP_COMPACT_MOE=0` to revert MtpDraft to sparse host-skip MoE.
inline bool mtp_compact_moe_on() noexcept {
    static const bool on = ::banz::core::sw::not_zero("BANZ_DSV41_MTP_COMPACT_MOE");
    return on;
}

inline size_t fast_shm_ar_max_bytes() noexcept {
    return std::min<size_t>(switch_bytes("BANZ_DSV41_FAST_SHM_AR_MAX_BYTES", 0u), cs::kShmSlotBytes);
}

using DirectDecodeLiveRuntime = cs::DirectLive<ct::Card, dw::MoeChanScaleTable, cs::DirectHookIndex>;

// ---- BANZ_CORE_DUAL_MICROBATCH=1: one launch as two half-bucket microbatches on compute0 and compute1 ----

// BEGIN dual_mb_wire core (host only: test_dual_mb_runner_wire.cpp compiles this block by itself)
namespace dual_wire {

namespace dmb = ::banz::core::chain::dual_mb;

inline constexpr const char* kSobsEnv       = "BANZ_CORE_DUAL_MICROBATCH_SOBS";
inline constexpr double      kVoteTimeoutMs = 2000.0;
inline constexpr uint32_t    kMaxVoters     = 64u;
inline constexpr uint32_t    kForbiddenSob  = 8184u;  // the SCAL long-monitor WA SOB (LBU 0xFC107FE0)

// One BF16 hidden row: 10 KiB at DeepSeek V4.1's 5120.
inline constexpr uint64_t row_bytes_bf16(uint32_t hidden) noexcept { return uint64_t{hidden} * 2u; }

// A bucket's split verdict: the half rows and bytes, or the reason it stays whole.
struct Admit {
    dmb::SplitReason reason     = dmb::SplitReason::disabled;
    uint32_t         half       = 0u;
    uint64_t         half_bytes = 0u;
    explicit operator bool() const noexcept { return reason == dmb::SplitReason::ok; }
};

// Splits `rows` 50/50 only with the switch on, on the SRAM tier (rows <= 48) and with each half strictly below the
// 256 KiB fused kSob RS+AG threshold: at 10 KiB rows 32 -> 16+16 (160 KiB) and 48 -> 24+24 (240 KiB); 16 and 24 are
// below 32 rows, 33 is odd, 52 gives 260 KiB halves, so they stay whole.
inline Admit admit_rows(uint32_t rows, uint64_t row_bytes, bool switch_on) noexcept {
    Admit a{};
    if (!switch_on) return a;
    const dmb::SplitCheck sc = dmb::check_split(rows, row_bytes);
    a.reason                 = sc.reason;
    if (!sc) return a;
    if (rows > dmb::last_sram_rows || !sc.all_halves_one_hop) {
        a.reason = dmb::SplitReason::half_exceeds_rs_ag;
        return a;
    }
    a.half       = sc.slice_a_rows;
    a.half_bytes = sc.slice_a_bytes;
    return a;
}

// The buckets a boot may split, ascending and unique; empty with the switch off.
inline std::vector<uint32_t> split_buckets(std::span<const uint32_t> buckets, uint64_t row_bytes, bool switch_on) {
    std::vector<uint32_t> out;
    for (const uint32_t b : buckets) {
        if (admit_rows(b, row_bytes, switch_on)) out.push_back(b);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// BANZ_CORE_DUAL_MICROBATCH_SOBS="<sm_dcore>:<first_sob>": the scheduler SOBs first .. first + 3 on that dcore.
struct SobSpan {
    uint32_t sm_dcore = 0u, first = 0u;
    bool     set      = false;
};

inline bool parse_u32(const char* s, const char* end, uint32_t& out) noexcept {
    if (s == nullptr || s >= end) return false;
    uint64_t v = 0u;
    for (const char* p = s; p != end; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10u + uint64_t(*p - '0');
        if (v > 0xFFFFFFFFull) return false;
    }
    out = uint32_t(v);
    return true;
}

// Unset or empty: true with set=false (every rank then votes single). A malformed value, a dcore above 3, a quartet
// past SOB 8191, across a 2048 SOB bank group or holding SOB 8184: false with the reason.
inline bool parse_sobs(const char* raw, SobSpan& out, std::string& why) {
    out = SobSpan{};
    if (raw == nullptr || raw[0] == '\0') return true;
    const char* colon = std::strchr(raw, ':');
    const char* end   = raw + std::strlen(raw);
    uint32_t    dcore = 0u, first = 0u;
    if (colon == nullptr || !parse_u32(raw, colon, dcore) || !parse_u32(colon + 1, end, first)) {
        return (why = std::string(kSobsEnv) + "=" + raw + " is not <sm_dcore>:<first_sob>", false);
    }
    const bool in_range = first <= dmb::kMaxSobId - 3u;
    const bool hits_wa  = in_range && first <= kForbiddenSob && kForbiddenSob <= first + 3u;
    if (!in_range || hits_wa || !dmb::validate_quartet({first, first + 1u, first + 2u, first + 3u}, dcore)) {
        return (why = std::string(kSobsEnv) + "=" + raw +
                      " names no usable quartet (dcore 0 to 3, first_sob to 8188, one 2048 SOB bank group, not SOB 8184)",
                false);
    }
    out = SobSpan{dcore, first, true};
    return true;
}

// What one rank holds for a split launch; missing() names the first absent part, "" when it may vote yes.
struct Ready {
    bool sram_tail_free = true;   // BANZ_CORE_ROCE_INCHAIN_SRAM off: the SRAM tail is not kSob's receive slots
    bool sobs           = false;  // BANZ_CORE_DUAL_MICROBATCH_SOBS names a usable quartet
    bool encoder        = false;  // the engine's RankDriver::encode_dual_slice (the per-layer half-plan segments)
    bool compute1       = false;  // the second compute queue opened, ready and not poisoned
    bool slots          = false;  // the SRAM tail the two slices' slots take
    bool mons           = true;   // BANZ_CORE_DUAL_MICROBATCH_MONS names the queue waits' monitors and fence
};

inline const char* missing(const Ready& r) noexcept {
    if (!r.sram_tail_free) return "BANZ_CORE_ROCE_INCHAIN_SRAM=1 holds the SRAM tail the slices need";
    if (!r.sobs) return "BANZ_CORE_DUAL_MICROBATCH_SOBS names no SOB quartet";
    if (!r.mons) return "BANZ_CORE_DUAL_MICROBATCH_MONS names no monitors and fence for the queue waits";
    if (!r.encoder) return "this engine has no RankDriver::encode_dual_slice";
    if (!r.compute1) return "compute1 (OwnComputeStream) is not open";
    if (!r.slots) return "the SRAM window leaves no tail for the slice slots";
    return "";
}

// The slots' SRAM tail: the largest split bucket's rows, 256 B aligned, off the top of the window; the half plans
// compile on the window below it, so no half plan's tiles ever overlap a slot.
struct Carve {
    dmb::Arena slots{};
    uint64_t   half_window_bytes = 0u;
};

inline Carve carve_tail(uint64_t base, uint64_t bytes, uint32_t max_rows, uint64_t row_bytes) noexcept {
    Carve c{};
    if (max_rows == 0u || row_bytes == 0u || row_bytes > (UINT64_MAX - 255u) / max_rows) return c;
    const uint64_t need = (uint64_t{max_rows} * row_bytes + 255u) & ~uint64_t{255u};
    if (need >= bytes || base > UINT64_MAX - bytes) return c;
    const uint64_t top = (base + bytes - need) & ~uint64_t{255u};
    if (top < base) return c;
    c.slots             = dmb::Arena{top, need};
    c.half_window_bytes = top - base;
    return c;
}

// The all-rank vote of the crew's in-process ranks: dual only when all `world` ranks say yes for one epoch before the
// deadline. A rank that times out vetoes its epoch, so a late rank never reads dual alone (fail closed).
class VoteBoard {
public:
    explicit VoteBoard(uint32_t world) noexcept : world_(world) {}

    dmb::Admission vote(uint32_t rank, uint64_t epoch, bool local_ok, double timeout_ms) {
        if (world_ == 0u || world_ > kMaxVoters || rank >= world_) return dmb::Admission::single;
        std::unique_lock<std::mutex> lk(mu_);
        Tally&                       t   = tallies_[epoch];
        const uint64_t               bit = uint64_t{1} << rank;
        if ((t.seen & bit) != 0u) {
            t.veto = true;  // one rank twice in one epoch: no rank of it may split
            return dmb::Admission::single;
        }
        t.seen |= bit;
        t.all_ok = t.all_ok && local_ok;
        if (++t.arrived == world_) cv_.notify_all();
        const auto wait = std::chrono::duration<double, std::milli>(timeout_ms > 0.0 ? timeout_ms : 0.0);
        const bool done = cv_.wait_for(lk, wait, [&t, this] { return t.arrived == world_; });
        if (!done) t.veto = true;
        const bool dual = done && t.all_ok && !t.veto;
        if (++t.left == world_) tallies_.erase(epoch);
        return dual ? dmb::Admission::dual : dmb::Admission::single;
    }

    uint32_t world() const noexcept { return world_; }
    size_t   open_epochs() const {
        const std::lock_guard<std::mutex> lk(mu_);
        return tallies_.size();
    }

private:
    struct Tally {
        uint64_t seen    = 0u;
        uint32_t arrived = 0u, left = 0u;
        bool     all_ok  = true, veto = false;
    };
    const uint32_t             world_;
    mutable std::mutex         mu_;
    std::condition_variable    cv_;
    std::map<uint64_t, Tally>  tallies_;
};

// The crew's board (key: the Config every rank of the run shares).
inline std::shared_ptr<VoteBoard> board_for(const void* crew, uint32_t world) {
    static std::mutex                                        mu;
    static std::map<const void*, std::shared_ptr<VoteBoard>> boards;
    const std::lock_guard<std::mutex>                        lock(mu);
    std::shared_ptr<VoteBoard>&                              b = boards[crew];
    if (b == nullptr || b->world() != world) b = std::make_shared<VoteBoard>(world);
    return b;
}

// The port's vote callback (DualMbLivePort::set_vote_fn): each call a new epoch on this rank; every rank reaches the
// same launches in the same order, so epochs line up.
template <class Request>
auto vote_fn(std::shared_ptr<VoteBoard> board, uint32_t rank, uint64_t& epoch, double timeout_ms = kVoteTimeoutMs) {
    return [board = std::move(board), rank, &epoch, timeout_ms](const Request&, bool local_ok, const dmb::Plan&,
                                                                 std::string*) {
        if (board == nullptr) return dmb::Admission::single;
        return board->vote(rank, ++epoch, local_ok, timeout_ms);
    };
}

// Where a launch goes after dmb::execute: declined to the normal walk, completed done, failed stops the step.
enum class Route : uint8_t { single, dual_done, failed };

inline Route route_of(dmb::Result r) noexcept {
    if (r == dmb::Result::completed) return Route::dual_done;
    return r == dmb::Result::failed ? Route::failed : Route::single;
}

// The quartet slot of SOB `id` (A_MME, A_ROCE, B_MME, B_ROCE), -1 outside it.
inline int sob_index(const dmb::Fences& f, uint32_t id) noexcept {
    const std::array<uint32_t, 4> ids{f.SOB_A_MME_DONE, f.SOB_A_ROCE_DONE, f.SOB_B_MME_DONE, f.SOB_B_ROCE_DONE};
    for (size_t i = 0u; i < ids.size(); ++i) {
        if (ids[i] == id) return int(i);
    }
    return -1;
}

inline bool refuse_with(std::string* err, const char* msg) {
    if (err != nullptr) *err = msg;
    return false;
}

// One queue's packet: a signal is an LBW write of its target to its SOB; a wait, a work and a CG advance come from
// `encode` (the half plan's segment of that layer and slice); padded to 256 B. `bars`: the CG advances it makes plus
// any barrier `encode` adds.
template <class Builder, class Encode>
bool build_queue(const std::vector<dmb::QueueCommand>& q, const dmb::Plan& p, const std::array<uint32_t, 4>& lbu,
                 Builder& cb, Encode&& encode, uint32_t& bars, std::string* err) {
    bars = 0u;
    for (const dmb::QueueCommand& c : q) {
        const int idx = sob_index(p.sob, c.sob_id);
        if ((c.op == dmb::Op::signal || c.op == dmb::Op::wait) && idx < 0) {
            return refuse_with(err, "dual_mb: a queue command names a SOB outside the quartet");
        }
        if (c.op == dmb::Op::signal) {
            cb.emit_lbw_write(lbu[size_t(idx)], c.target);
            continue;
        }
        if (!encode(c, idx, cb, bars, err)) return false;
        if (c.op == dmb::Op::advance_cg) ++bars;
    }
    cb.pad_to_256();
    if (cb.size() == 0u || cb.size() % 256u != 0u) return refuse_with(err, "dual_mb: a queue packet is not 256 B whole");
    return true;
}

// A row-fastest F32 tensor ({rows, values}: value c of row j at j + rows * c) split by rows.
template <class Bytes>
bool split_row_fastest(const Bytes& src, uint32_t rows, Bytes& a, Bytes& b) {
    constexpr size_t kF32 = 4u;
    if (rows < 2u || src.size() % (size_t(rows) * kF32) != 0u) return false;
    const size_t values = src.size() / (size_t(rows) * kF32), h = rows / 2u;
    a.assign(h * values * kF32, 0u);
    b.assign(h * values * kF32, 0u);
    for (size_t c = 0u; c < values; ++c) {
        for (size_t j = 0u; j < h; ++j) {
            std::memcpy(&a[(j + h * c) * kF32], &src[(j + rows * c) * kF32], kF32);
            std::memcpy(&b[(j + h * c) * kF32], &src[(h + j + rows * c) * kF32], kF32);
        }
    }
    return true;
}

// The two halves of a merged launch's inputs: a row-major tensor splits at its middle byte, a row-fastest one by
// rows. A tensor that is not whole rows refuses the split (the rank then votes single).
template <class Map, class RowFastest>
bool split_rows(const Map& in, uint32_t rows, RowFastest&& row_fastest, Map& a, Map& b, std::string& why) {
    a.clear();
    b.clear();
    if (rows < 2u || (rows & 1u) != 0u) return (why = "dual_mb: a split needs even rows", false);
    for (const auto& [name, bytes] : in) {
        const bool ok = row_fastest(name) ? split_row_fastest(bytes, rows, a[name], b[name])
                                          : bytes.size() % rows == 0u;
        if (!ok) return (why = "dual_mb: input " + std::string(name) + " is not whole rows", false);
        if (row_fastest(name)) continue;
        const size_t mid = bytes.size() / 2u;
        a[name].assign(bytes.begin(), bytes.begin() + std::ptrdiff_t(mid));
        b[name].assign(bytes.begin() + std::ptrdiff_t(mid), bytes.end());
    }
    return true;
}

// A step input of int32 rows (step.positions) as values.
template <class Bytes>
std::vector<int32_t> int32_rows(const Bytes& bytes) {
    std::vector<int32_t> v(bytes.size() / sizeof(int32_t));
    if (!v.empty()) std::memcpy(v.data(), bytes.data(), v.size() * sizeof(int32_t));
    return v;
}

inline dmb::Resources resources_of(const SobSpan& s) noexcept {
    dmb::Resources r{};
    if (!s.set) return r;
    r.first_sob = s.first;
    r.sob_count = 4u;
    r.sm_dcore  = s.sm_dcore;
    return r;
}

// What dmb::execute asks of the exchange in this wire: the quartet, an abort note, and the SRAM tier's slots (the HBM
// tier, rows above 48, is never admitted here and is refused if it ever arrives).
struct SramExchange {
    dmb::Resources                   res{};
    std::function<void(const char*)> note;
    uint32_t                         aborts = 0u;

    dmb::Resources dual_mb_resources() const { return res; }
    void           signal_external_abort(const char* why) {
        ++aborts;
        if (note) note(why);
    }
    template <class F>
    bool with_dual_mb_slots(bool hbm, F&& f) {
        if (hbm) {
            signal_external_abort("dual_mb: the HBM tier is not wired");
            return false;
        }
        return f();
    }
};

}  // namespace dual_wire
// END dual_mb_wire core

namespace dmb = ::banz::core::chain::dual_mb;

// What dmb::execute reads of a launch.
struct DualMbRequest {
    uint32_t bucket_rows = 0u, active_rows = 0u;
};

using DualMbPort    = dmb::DualMbLivePort<DualMbRequest, dmb::EncoderStats>;
using DualMbEncoder = dmb::DualMicrobatchEncoder<DualMbPort>;
using Compute1      = ::banz::core::chain::OwnComputeStream;

// A bucket plan's host maps on the card (the bucket plans' and the dual halves' teardown).
inline void release_plan_maps(ct::Card& card, BucketPlan& b) {
    if (b.spare_dev_va != 0ULL) {
        card.dev().unmap_host(b.spare_dev_va);
        b.spare_dev_va = 0ULL;
    }
    if (b.slab_dev_va != 0ULL) {
        card.dev().unmap_host(b.slab_dev_va);
        b.slab_dev_va = 0ULL;
    }
    b.table_host.unmap(card.dev());
}

// The half plans' persistent launch images (their DualSliceBinding segments); the deque keeps every image's address.
struct SegmentLaunches {
    std::deque<::ge::PreparedLaunch> held;

    void release(::ge::DirectScalCard& dev) noexcept {
        for (::ge::PreparedLaunch& pl : held) dev.free_prepared_launch(pl);
        held.clear();
    }
};

// One rank's dual-microbatch state (start_dual_mb); Rank::dual_mb stays null unless BANZ_CORE_DUAL_MICROBATCH=1.
struct DualMbRank {
    struct Halves {
        std::unique_ptr<BucketPlan> a, b;      // slices A and B: their own views, tables, seq_meta and arena
        SegmentLaunches             launches;  // both halves' segment images; the drivers' bindings point into it
    };
    std::unique_ptr<Compute1>                    compute1;  // the second compute queue; null: this rank votes single
    std::unique_ptr<DualMbPort>                  port;      // compute0 (the rank's card) + compute1
    std::shared_ptr<dual_wire::VoteBoard>        board;
    dual_wire::SobSpan                           sobs;
    dw::DualSliceSync                            sync;  // BANZ_CORE_DUAL_MICROBATCH_MONS
    dual_wire::Ready                             ready;
    dual_wire::Carve                             carve;
    ge::SramWindow                               half_window{};  // the window below the slots' tail
    uint64_t                                     row_bytes = 0u;
    uint64_t                                     epoch     = 0u;
    std::unordered_map<uint32_t, Halves>         halves;   // by full bucket rows, built on first use
    std::unordered_map<uint32_t, std::string>    refused;  // a bucket whose halves failed to build, and why
    std::string                                  why_single;  // dual_wire::missing; empty: this rank may vote yes
    BucketPlan*                                  full     = nullptr;  // the launch's own plan while it splits
    bool                                         said     = false;

    // A bucket's halves: segment images and host maps go back while the card is open (compute1 already drained).
    static void release_halves(ct::Card& card, Halves& h) {
        if (!card.dev().is_open()) return;
        if (h.a) h.a->driver.clear_dual_slice_binding();
        if (h.b) h.b->driver.clear_dual_slice_binding();
        h.launches.release(card.dev());
        if (h.a) release_plan_maps(card, *h.a);
        if (h.b) release_plan_maps(card, *h.b);
    }

    void release(ct::Card& card) {
        if (port != nullptr) port->abort_and_drain();
        port.reset();
        for (auto& kv : halves) release_halves(card, kv.second);
        halves.clear();
        compute1.reset();
    }
};

struct Rank;

// The engram table as the core's row feed reads it (core/session/row_feed.hpp).
struct EngramRows {
    using Host  = dw::EngramHost;
    using State = dw::NgramState;
    static bool hash(const dw::EngramTables& t, State& state, const int64_t* tokens, size_t n, int64_t* out,
                     std::string* err) {
        return dw::engram_hash(t, state, tokens, nullptr, n, out, err);
    }
    static bool state_at(const dw::EngramTables& t, const int64_t* tokens, size_t n, State& state, std::string* err) {
        return dw::engram_state_at(t, tokens, nullptr, n, state, err);
    }
};

using EngramCrew = cs::RowCrew<EngramRows>;

struct Rank {
    static inline const cs::ChatSpec kChat{kWindow, ge::kDsv41KvBlockTokens, kTailRows, kTailAlign, kTopK, kSeqMetaBytes,
                                           prefix_stops::kDenseOnly};
    using TableWrite = dw::TableWrite;
    static constexpr cs::FeedSpec   kFeed{kPrefillChunk, {1u, 14u}, "ffn_allreduce"};  // the two engram layers
    static constexpr cs::HeadSpec   kHead{-2, "final_norm", "lm_head_sram_shortlist"};
    static constexpr cs::RedirectSpec kRopeRows{{{{"rope_tail_bf16", 1u}, {"banz_dsv4_kv_prep_fused_bf16", 2u}}},
                                                0x524F5045504F5331ULL, 0x524F5045504F5332ULL};
    static constexpr cs::InputNames kInputs{};
    static constexpr cs::DraftSpec  kDraft{"DSpark", kMtpDraftRows, mtp::kDefaultNoiseId,
                                           dw::mtp::kDefaultMtpConcatHidden, dw::mtp::kDefaultMtpSlidingWindow,
                                           dw::mtp::kDefaultMtpRingSize, kMtpListWidth};
    static constexpr cs::behind::Behind kBehind = draft_behind::kBehind;
    static constexpr cs::RowSwitches kRows{"BANZ_DSV41_MAX_BATCH_BUCKET", "BANZ_DSV41_BUCKETS"};
    using FeedCrew = EngramCrew;

    bool fp32_by_wire() const noexcept;  // this rank's FP32 sums go over the cards' links (roce_fp32_on)

    Rank() = default;
    Rank(const Rank&)            = delete;
    Rank& operator=(const Rank&) = delete;
    // The FP32 hook slot is let go first (it reads the collective), then this rank's share of the collective: the last
    // rank's share closes it.
    ~Rank() {
        if (rank == 0u && reduce != nullptr && feed.join != nullptr) feed.join(reduce);
        if (dual_mb != nullptr) dual_mb->release(card);  // compute1 drained before any plan it reads goes
        direct_decode_live.clear(card.dev(), direct_decode);
        mme_idx.clear(card.dev());
        mme_indexer.clear(card.dev());
        mme_attn.clear(card.dev());
        card_attn.clear(card.dev());
        kv_prep_fused.clear(card.dev());
        shared_mid_fused.clear(card.dev());
        hc_mixes_mme.clear(card.dev());
        dense_fp8.clear(card.dev());
        vmoe.clear(card.dev());
        compact_moe.clear(card.dev());
        mtp_vmoe.clear(card.dev());
        mtp_compact_moe.clear(card.dev());
        active_idx.clear(card.dev());
        wide_idx.clear(card.dev());
        sum_cast.clear(card.dev());
        reader_chains.clear(card.dev());
        slim_lm_head_tmpls.clear();
        if (meta_prep != nullptr) meta_prep->cancel();
        if (card.dev().is_open()) {
            rope_pos.clear(card.dev());
            for (auto& kv : buckets) {
                if (kv.second) release_plan_maps(card, *kv.second);
            }
        }
        wb_ar.unmap(card.dev());
        cs::shm_sum_detach(*this);
        tap_wb.clear(card.dev());
        if (steer_buf.valid() && card.dev().is_open()) card.dev().free_hbm(steer_buf);
        feed.unmap(card.dev());
        wb_ar.release();
        roce_ksob.clear();
        roce_fp32.reset();
        roce = nullptr;
        roce_mesh.reset();
    }

    const Config*          cfg    = nullptr;
    uint32_t               rank   = 0u;
    dw::MoePackLayout      moe_layout;  // the pack's routed expert layout (detect_moe_layout; EP until read)
    banz::RankOrderReduce* reduce = nullptr;
    ct::Card               card;
    dw::RankDriver         driver;
    dw::WeightAddrs        addrs;
    dw::StepViews          views;
    dw::KvPoolLayout       pool;
    std::vector<dw::NgramState> ngram;      // one n-gram history a chat slot (slots_of)
    // The crew's step rerun (banz/core/step_rerun.hpp, step_watch_begin): while a step order runs, a guard refusal
    // is noted here and the step goes on; ngram_before is the n-gram history before the order's first run.
    banz::core::rerun::StepRefusal step_refusal;
    bool                        defer_step_refusal = false;
    std::vector<dw::NgramState> ngram_before;
    uint32_t               table_slot = 0u; // the chat slot the block tables point at (step_slot)
    uint32_t               table_epoch = 0u; // that slot's KvPages::epoch when they were written
    uint32_t               chunk      = kPrefillChunk; // a slot's rows one launch holds at most (prefill_chunk)
    uint32_t               piece      = kPrefillChunk; // a slot's shared piece (prefill_chunk); chunk is larger only
                                                       // under BANZ_CORE_SOLO_PIECE (solo_piece_shape)
    Kernels                kernels    = Kernels::UnpackSram;  // the routed expert kernels of the plans (setup)
    uint32_t               max_bucket = kPrefillChunk;  // the largest padded row bucket a launch takes (max_batch_bucket)
    uint64_t               arena                    = 0u;
    uint64_t               shared_bucket_arena      = 0u;
    uint64_t               shared_bucket_arena_size = 0u;
    uint64_t               pool_va    = 0u; // the KV pool, zeros at a sequence's start
    uint64_t               pool_bytes = 0u; // every slot's
    uint64_t               slot_bytes = 0u; // one slot's slice: slot s at pool_va + s * slot_bytes
    uint64_t               chat_bytes = 0u; // card bytes of every slot's chat memory (alloc_chat)
    std::vector<std::pair<uint64_t, uint64_t>> key_pools; // each index key pool's VA and bytes (every slot's)
    dw::KvPageLayout       page;            // BANZ_DSV41_KV_QUANT=1: one FP4 page (every kv source's latents and keys)
    uint64_t               page_va    = 0u; // page 0 on the card; page p is p * page.bytes further on
    uint32_t               page_count = 0u; // every slot's
    HostFrames             host_frames;     // BANZ_DSV41_HOST_KV_GIB: this rank's share of the host tier
    uint32_t               host_misses = 0u; // orders in a row that found the card still computing (HostIo::idle)
    std::unique_ptr<meta::MetaSlab> meta_slab;  // every sink layer's seq_meta and list on the host (write_meta)
    uint64_t               meta_va    = 0u;     // the slab on the card
    std::vector<size_t>    list_slice;          // the slab slice holding sink layer i's list (its source's if shared)
    std::unordered_map<uint32_t, std::unique_ptr<BucketPlan>> buckets;  // step_batch's plans by padded row bucket
    std::unique_ptr<DualMbRank>   dual_mb;  // BANZ_CORE_DUAL_MICROBATCH=1 only (start_dual_mb); null: every launch as before
    std::unique_ptr<cs::MetaPrep> meta_prep;  // BANZ_CORE_ASYNC_HOST_PIPE: the next launch's tables; after the buckets it reads
    ::banz::core::pipe::trace::StepHost host_trace;  // BANZ_CORE_STEP_HOST_TRACE=1: host time a launch (cs::host_trace_of)
    banz::RoceOrShmCollective*    roce = nullptr;  // FP32 collectives' Direct-RoCE (BANZ_DSV41_ROCE_FP32=1), else none
    dw::RoceFp32State             roce_fp32;       // this rank's resident FP32 sum kernel and hook slot
    std::shared_ptr<cs::CardMesh> roce_mesh;       // keeps the shared collective open while the rank may use it
    dw::Dsv41KsobAllReduce        roce_ksob;       // opt-in in-chain HW kSob RoCEv2 driver (BANZ_DSV41_ROCE_KSOB=1)
    std::unique_ptr<MtpRank>      mtp;             // Config::mtp: the DSpark plans and rings (setup_mtp), else none
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    std::shared_ptr<dspine2::target::Group> dspine2_owner;
    void dspine2_reuse(unsigned slot) {
        if (!committed) return;
        dspine2::target::Group::Guard lock(*dspine2_owner);
        committed->reset(slot);
        if (!rank) dspine2_owner->epochs.reset(slot);
    }
    CommittedDevice committed_device{card};
    PictureStorePtr<CommittedDevice> committed;
    ::banz::dsv41::dspine2::target::DirectLane dspine2_target;  // the sidecar's view of this rank's target (target.hpp)
#endif
    TapSink                       tap_sink;        // the DSpark hidden tap logger, set on rank 0 of a DSpark run
    TapSink                       behind_sink;     // commit behind the check (BANZ_CORE_DRAFT_BEHIND=1), every rank
    cs::RowFeed<EngramRows>       feed;            // the engram rows of a launch, one gather for the crew
    dw::ActiveIdxCache                    active_idx;   // cached active-slot indexer prepared launches
    std::shared_ptr<const ::banz::core::experts::GuestRecords> guests;  // this card's second copies (find_guests)
    dw::CompactMoeCache                   compact_moe;  // cached bucketed compact MoE MME chains (prefill)
    multistep::LiveLane<::ge::DirectScalCard, dw::Dsv41KsobAllReduce> flat;  // BANZ_CORE_MULTISTEP_CHAIN: a step's kept chains under one doorbell
    dw::DirectDecodeEngine                direct_decode;      // opt-in unbroken-chain Direct-SCAL decode (BANZ_DSV41_DIRECT_DECODE=1)
    cs::DdShortMlaDispatch*               short_mla = nullptr; // scoped to a synchronous, opted-in step
    DirectDecodeLiveRuntime               direct_decode_live; // Gaudi 2 live Direct-Decode kernels, workspace & PCIe mailbox
    dw::VmoeCache                         vmoe;         // opt-in zero-host-sync C=1..8 Vector-MoE (BANZ_DSV41_VMOE=1)
    dw::CompactMoeCache                   mtp_compact_moe; // isolated MtpDraft (L40..L42, n_local=32) CompactMoE cache
    dw::VmoeCache                         mtp_vmoe;        // isolated MtpDraft (L40..L42, n_local=32) VMOE cache
    dw::DenseFp8Cache                     dense_fp8;    // opt-in boot-time PoT FP8_143 dense GEMMs (BANZ_DSV41_DENSE_FP8=1)
    dw::HcMixesMmeCache                   hc_mixes_mme; // opt-in MME hc_mixes_f32 replacement (BANZ_DSV41_HC_MIXES_MME=1)
    dw::KvPrepFusedCache                  kv_prep_fused; // fused KV norm+rope+quant & attn_o inv-rope+quant (BANZ_DSV41_KV_PREP_FUSED=1)
    dw::SharedMidFusedCache               shared_mid_fused; // fused shared-expert rescale+SwiGLU/Q32+FP8 quant (BANZ_DSV41_SHARED_MID_FUSED=1)
    dw::MmeAttnCache                      mme_attn{dw::mme_attn_kernels()};    // cached MME FlashAttention chains (prefill)
    dw::CardAttnCache                     card_attn{dw::card_attn_facts()};  // writing step attention on the card (BANZ_CORE_CARD_ATTN)
    dw::MmeIdxCache                       mme_idx{dw::kMmeIdxKernels};     // cached FP8 MME DSA indexer chains (prefill)
    dw::MmeIndexerCache                   mme_indexer{dw::mme_indexer_kernels()};  // opt-in exact BF16 MME DSA indexer (BANZ_DSV41_MME_INDEXER=1)
    dw::DdIdxHook                         dd_idx;       // Direct Decode score on the matrix engine (BANZ_DECODE_IDX_MME)
    dw::RoceFp32Kernel                    dd_pick_k;    // banz_idx_pick_bf16 when not in the step registry (BANZ_DECODE_IDX_PICK)
    ::banz::core::key_search::ListFormProof dd_list_form{"direct_decode"};  // BANZ_KEY_LIST_SQUEEZE
    idx_wide::RankState                   wide_idx;     // wide decode key search (BANZ_DECODE_IDX_MME_WIDE=1)
    cs::SumPairs                          sum_pairs;    // each plan's sums right before the launch that reads them
    std::unordered_map<uint64_t, cs::ExpertSumPlan> expert_sum_plans;  // where each plan's expert sums start early
    cs::SumCast                                  sum_cast;       // opt-in prefill BF16 ffn_allreduce staging
    banz::core::chain::KeptChains                reader_chains;  // the readers of sums that end at the wire (W19B)
    cs::PositionRows                             rope_pos;           // logical RoPE positions for branched MTP_TREE steps
    banz::core::PinnedHost                wb_ar;                  // NUMA-local WB-cached THP host AR staging
    std::shared_ptr<cs::ShmSums>          shm_sums;               // the crew's 2 MiB arena for small sums
    banz::core::steer::Card               steer_card;             // BANZ_CORE_STEER: this card's tables; off: empty
    dw::RoceFp32Kernel                    steer_kern;
    dw::RoceFp32Kernel                    steer_stage_kern;       // direct decode: the stage kernel's steered build
    ::ge::HbmAlloc                        steer_buf;
    dw::RoceFp32Kernel                    tail_prune_kern;        // BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB; off: not loaded
    TapWbBuf                              tap_wb{kTapMean};                 // NUMA-local WB-cached THP host D2H tap staging
    Inputs                                cached_batch_in;        // persistent StepIn buffers (zero mmap/munmap churn)
    Inputs                                cached_leg_in;          // the same of a launch's later legs (BANZ_CORE_LADDER_ROWS)
    std::unordered_map<std::string, uint64_t> step_in_dev_va;     // optional zero-copy dev VA overrides for fill_inputs
    std::unordered_map<SlimLmHeadKey, ::ge::MmeDescriptorTemplate, SlimLmHeadKeyHash> slim_lm_head_tmpls;
};

// BANZ_DSV41_PREFILL_CHUNK: the rows of one slot a launch holds at most (a prefill chunk), kPrefillChunk when unset,
// a whole count above kPrefillChunk capped there (no padded row bucket holds more); 0 or anything else is refused.
inline bool prefill_chunk(uint32_t& out, std::string& err) {
    return cs::rows_from_env({"BANZ_DSV41_PREFILL_CHUNK", kPrefillChunk, "", kMaxPrefillChunk}, out, err);
}

// A suffix run's record pass: no embedding (the golden streams come in) and, on an engram first layer, no engram.
inline banz::StepExecutor::RecordPass suffix_pass(int32_t first) {
    return [first](banz::StepExecTrace& trace, std::string*) {
        const auto out = [first](const banz::OpDispatchRecord& r) {
            return r.op_name.rfind("embedding_lookup", 0) == 0u ||
                   (r.layer_idx == first && r.op_name.rfind("engram_", 0) == 0u);
        };
        trace.ops.erase(std::remove_if(trace.ops.begin(), trace.ops.end(), out), trace.ops.end());
        return true;
    };
}

// The driver options of the rank's plan of `rows` launch rows (its kernels by bucket_kernels).
inline dw::DriverOptions options(const Rank& r, const ge::SramWindow& sram, uint32_t rows = 1u) {
    dw::DriverOptions o;
    o.spec_path  = dsa_spec::file_of(r.cfg->spec_path).path;  // launch_shape refused an empty one
    o.world      = r.cfg->world;
    o.rank       = r.rank;
    o.rows       = rows;
    o.kernel_mode = bucket_kernels(r.kernels, rows);
    o.sram_base  = sram.base;
    o.sram_bytes = sram.bytes;
    o.budget.buffer_bytes = 0u;  // the auto tile buffer of the card's window (dw::tile_buffer_bytes)
    o.indexer_on_card = r.cfg->indexer;
    o.tp_sharded_moe  = r.moe_layout.tp_sharded_moe;
    o.returns_before_sent = dw::ksob_returns_before_sent();  // the plan holds only what kSob may still be sending
    o.kv_card_bytes   = r.cfg->kv_card_bytes;
    if (r.cfg->indexer) o.context_len = std::max(o.context_len, r.cfg->positions); // the indexer's score slots
    for (uint32_t l = r.cfg->first; l < r.cfg->layers; ++l) o.layers.push_back(l);

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (r.cfg->mtp && dspine2_host::replaces_mtp())
        o.hidden_tap = {21u, 37u, 38u, 39u};
    else
#endif
    if (r.cfg->mtp) o.hidden_tap.assign(dw::kMtpTapLayers.begin(), dw::kMtpTapLayers.end());
    if (r.cfg->first > 0u) {
        o.window      = suffix_pass(int32_t(r.cfg->first));
        o.step_inputs = {"step.hc"};
    }
    return o;
}

inline std::string expert_prefix(uint32_t layer) { return "layers." + std::to_string(layer) + ".ffn.experts."; }

// BANZ_CORE_HOLDER_LIST: the copy list of the main expert set where it is on for this pack; null otherwise (the list
// check gives the reason and refuses a bad one before the weights are read).
inline std::shared_ptr<const ::banz::core::experts::HolderTable> holder_table_of(const Rank& r) {
    namespace ex = ::banz::core::experts;
    if (!ex::eplb_applies(r.moe_layout.tp_sharded_moe, r.cfg->world)) return nullptr;
    const ex::EplbGeometry g     = ex::EplbGeometry::from_driver(r.driver);
    ex::HolderState        state = ex::HolderState::kOff;
    std::string            why;
    return ex::shared_holder_table(g.num_layers, g.num_experts, g.world, state, why);
}

// The room behind each layer's own expert records, with this card's second copies in it, in the list's slot order.
inline std::vector<banz::weights::RecordRoom> guest_rooms(const Rank& r) {
    std::vector<banz::weights::RecordRoom> rooms;
    const auto table = holder_table_of(r);
    for (uint32_t l = r.cfg->first; table != nullptr && l < r.cfg->layers; ++l) {
        std::vector<uint32_t> guests = ::banz::core::experts::guests_of(*table, l, r.rank);
        if (!guests.empty()) rooms.push_back({expert_prefix(l), std::move(guests)});
    }
    return rooms;
}

inline void add_guest_slots(const Rank& r, const ge::LayerGraph& graph, std::vector<dw::WeightSlot>& out) {
    const std::vector<banz::weights::RecordRoom> rooms = guest_rooms(r);
    if (rooms.empty()) return;
    cs::add_copy_slots(rooms, r.rank, dw::weight_slots(graph), [](const dw::WeightSlot& s) { return s.use == dw::SlotUse::Source; }, out);
}

inline dw::CardUpload upload_of(const Rank& r) {
    dw::CardUpload up;
    up.pack                  = r.cfg->pack;
    up.rank                  = r.rank;
    up.world                 = r.cfg->world;
    up.budget.capacity_bytes = ge::kGaudi2UsableHbmBytes;
    for (uint32_t l = r.cfg->first; l < r.cfg->layers; ++l) up.layers.push_back(static_cast<int32_t>(l));
    up.rooms = guest_rooms(r);
    return dw::with_moe_layout(std::move(up), r.moe_layout);
}

// Reads how the pack stores the routed experts of the layers into `r.moe_layout`, before anything is compiled: the
// graph, the upload check and Direct Decode all follow it. A pack given as one .bnzw file has no manifest to tag it
// and is read as B4 writes it (EP). Refuses a tag it does not know: such a pack must never be read as EP.
inline bool detect_moe_layout(Rank& r, std::string& err) {
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(r.cfg->spec_path, spec, &err)) return (err = "spec: " + err, false);
    const dw::MoeModelDims m = dw::moe_model_dims(spec, r.cfg->world);
    std::error_code        ec;
    const bool             ok = std::filesystem::is_directory(r.cfg->pack, ec)
                                    ? dw::read_moe_pack_layout(r.cfg->pack, m, r.moe_layout, &err, int32_t(r.rank))
                                    : dw::parse_moe_layout({}, m, r.moe_layout, &err);
    if (ok && r.rank == 0u) {
        std::printf("[INFO] dsv41 pack moe_layout=%s: %s, %lld experts x %lld a rank%s\n",
                    r.moe_layout.tag.empty() ? "(none)" : r.moe_layout.tag.c_str(),
                    r.moe_layout.tp_sharded_moe ? "TP-sharded" : "EP",
                    static_cast<long long>(r.moe_layout.moe_local_experts),
                    static_cast<long long>(r.moe_layout.moe_local_inter),
                    r.moe_layout.contiguous_w13 ? ", contiguous w1||w3" : "");
    }
    return ok;
}

// Chat slot `slot`'s block tables over `views` (dw::slot_tables): its shared pages, or its own slice.
inline bool chat_tables(const Rank& r, const dw::StepViews& views, uint32_t slot, std::vector<dw::TableWrite>& out,
                        std::string& err) {
    const dw::KvPages* kp = r.cfg->kv_pages;
    if (kp == nullptr) return dw::slot_tables(views, r.pool, slot, out, &err);
    const dw::SlotPages pages{kp->map(slot), kp->slot_pages()};
    return dw::slot_tables(views, r.pool, slot, out, &err, &pages);
}

// This model's sizes and layers for the core's chat memory (core/session/chat_memory.hpp).
inline uint32_t tail_rows(uint32_t chunk) { return cs::tail_rows(chunk, kTailRows, kTailAlign); }

inline std::vector<meta::LayerBytes> meta_layout(const std::vector<dw::DenseKvVa>& kv, const std::vector<size_t>& lists) {
    return cs::meta_layout(kv, lists, kSeqMetaBytes);
}

inline bool widen_rings(dw::KvPoolLayout& pool, const std::vector<dw::DenseKvVa>& layers, uint32_t ring,
                        std::string& err) {
    return cs::widen_rings(pool, layers, ring, ge::kDsv41KvBlockTokens, err);
}

inline bool alloc_kv(Rank& r, std::string& err) {
    const auto lay_out = [&](const std::vector<dw::DenseKvVa>& layers, uint32_t tokens) {
        return dw::kv_pool_layout(layers, tokens, false, r.pool, &err, dw::KvRoom::Tokens);
    };
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (dspine2_host::replaces_mtp()) {
        if (!dspine2::producer::bf16_only(dw::kv_quant_on(),err) ||
            !cs::alloc_kv(r,dw::sink_layers(r.driver.graph()),false,lay_out,err)) return false;
        return dspine2::producer::enforce_rings(r.views,r.pool,r.pool_va,r.slot_bytes,err);
    }
#endif
    return cs::alloc_kv(r, dw::sink_layers(r.driver.graph()), dw::kv_quant_on(), lay_out, err);
}

inline bool alloc_indexer(Rank& r, std::string& err) {
    return !r.cfg->indexer || cs::alloc_indexer(r, dw::indexer_layers(r.driver.graph()), err);
}

inline bool alloc_slot_tails(Rank& r, std::string& err) {
    return cs::alloc_slot_tails(r, dw::compressor_layers(r.driver.graph()), err);
}

// A new sequence: every KV row to zeros, the compressor tails to model.py's start, no n-gram history.
inline bool reset(Rank& r, std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (r.committed) {
        dspine2::target::Group::Guard lock(*r.dspine2_owner);
        r.committed->clear();
        if (!r.rank) r.dspine2_owner->epochs.clear();
    }
#endif
    r.ngram.assign(slots_of(r), dw::NgramState{});
    return cs::zero_chats(r, err);
}

// A new sequence on chat slot `slot` alone (cs::zero_slot), its n-gram history cleared.
inline bool reset_slot(Rank& r, uint32_t slot, std::string& err) {
    const bool skip = skip_slot_zero_on();
    if (slots_of(r) == 1u && slot == 0u) return reset(r, err);
    if (r.rank == 0u && (skip || r.cfg->kv_pages != nullptr) && !r.active_idx.logged_skip_zero) {
        r.active_idx.logged_skip_zero = true;
        std::fprintf(stderr, "[INFO] dsv41 reset_slot: skipping KV/key_pool H2D zero (BANZ_DSV41_SKIP_SLOT_ZERO=1)\n");
    }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    r.dspine2_reuse(slot);
#endif
    if (slot < r.ngram.size()) r.ngram[slot] = dw::NgramState{};
    return cs::zero_slot(r, slot, skip, err);
}

// The chat memory of every slot (KV pool, index keys, compressor tails); r.chat_bytes counts what it took on the card.
inline bool alloc_chat(Rank& r, std::string& err) {
    const uint64_t before = held_bytes(r.card);
    if (!alloc_kv(r, err) || !alloc_indexer(r, err) || !alloc_slot_tails(r, err)) return false;
    r.chat_bytes = held_bytes(r.card) - before;
    if (r.cfg->kv_card_bytes == 0u || ge::kv_mapped_fits(r.driver.graph().verification().hbm, r.chat_bytes, &err)) {
        return true;
    }
    return (err = "rank " + std::to_string(r.rank) + ": " + err, false);
}

// BANZ_DSV41_HOT_CHAT_FIRST=1, after the rank's setup: the auto FP8 hot set leaves the chat memory owed to the owner's
// floor and the fixed scratch free (banz/core/experts/hot_budget.hpp); second expert copies came with the weights and are
// no longer free here. A card where the floor and the scratch do not fit refuses the start.
inline bool hot_chat_first(Rank& r, std::string& err) {
    if (!dw::hot_budget::on(std::getenv(dw::hot_budget::kEnvSwitch))) return true;
    dw::hot_budget::Card c = dw::hot_budget::card(dw::core_kv::layout(r.cfg->world), dw::core_kv::serve_shape(),
                                                  slots_of(r), r.chat_bytes);
    if (!dw::hot_budget::scratch_from_env(c.scratch, err)) return false;
    c.free                 = dw::hot_budget::probe_free(r.card.dev());
    if (!dw::hot_budget::fits(c)) return (err = dw::hot_budget::refusal(c, r.rank), false);
    if (r.guests != nullptr && r.compact_moe.hot_fp8_cache.want_hot_fp8()) {  // every layer keeps its hot slot beside the guests
        const auto     g     = ::banz::core::experts::EplbGeometry::from_driver(r.driver);
        const uint64_t slots = g.num_layers * ::banz::core::experts::hot_fp8_slot_bytes(g.hidden, g.inter);
        if (!dw::hot_budget::slots_fit(c, slots)) return (err = dw::hot_budget::slots_refusal(c, r.rank, slots), false);
    }
    r.compact_moe.hot_fp8_cache.set_chat_guard(dw::hot_budget::guard(c), c.floor_tokens);
    if (r.rank == 0u) std::fprintf(stderr, "%s\n", dw::hot_budget::plan_line(c).c_str());
    return true;
}

inline bool holder_list_check(const dw::RankDriver& driver, uint32_t rank, std::string& err) {
    return cs::check_holder_list(driver, rank, err);
}

inline bool holder_list_ok(Rank& r, std::string& err) { return holder_list_check(r.driver, r.rank, err); }

inline ::banz::core::experts::ExpertRecordVas expert_record(const Rank& r, uint32_t layer, uint32_t expert) {
    return cs::expert_pieces(r.addrs.sources, expert_prefix(layer) + std::to_string(expert) + ".");
}

// After the upload: where this card's second copies lie, for the expert loops of every chat count.
inline bool find_guests(Rank& r, std::string& err) {
    auto table = holder_table_of(r);
    if (table == nullptr) return true;
    std::vector<uint32_t> layers;
    for (uint32_t l = r.cfg->first; l < r.cfg->layers; ++l) layers.push_back(l);
    r.guests = ::banz::core::experts::find_guest_records(
        std::move(table), r.rank, layers, [&](uint32_t l, uint32_t e) { return expert_record(r, l, e); }, err);
    r.compact_moe.guests = r.guests;
    return r.guests != nullptr;
}

// BANZ_DSV41_CM_SLUT_LU: a bad value or a switch that would mix K orders refuses the rank's setup naming it.
inline bool slut_lu_env_ok(std::string& err) {
    const std::string why = dw::cm_slut_lu_conflict_from_env();
    return why.empty() || (err = why, false);
}

// BANZ_DSV41_CM_SLUT_LU=1, after the kernels are ready: the backbone and drafter CompactMoE hold the whole K-permuted
// kernel set; refused naming the first piece that is not. Their plans are built later, each checked as it is built
// (CompactMoeCache::slut_lu_admit).
inline bool slut_lu_rank_ok(const Rank& r, std::string& err) {
    if (!dw::cm_slut_lu_on() || !dw::compact_moe_mme_on() || !dw::fp8_moe_mme_on()) return true;
    std::string why = r.compact_moe.slut_lu_check("backbone CompactMoE");
    if (why.empty() && r.mtp != nullptr && mtp_compact_moe_on()) {
        why = r.mtp_compact_moe.slut_lu_check("drafter CompactMoE");
    }
    return why.empty() || (err = why, false);
}

inline const std::vector<uint32_t>& allowed_buckets();
inline const std::vector<uint32_t>& named_rows(const Rank& r);
inline const std::vector<uint32_t>& tight_rows(const Rank& r);

// The rank's launch shape from the environment: its kernels (kernels_from_env), its largest row bucket
// (max_batch_bucket) and its prefill chunk (prefill_chunk), at most that bucket: a chunk fills a launch of its own.
inline bool launch_shape(Rank& r, std::string& err) {
    if (const dsa_spec::File spec = dsa_spec::file_of(r.cfg->spec_path); spec.path.empty()) return (err = spec.err, false);
    if (!prefill_chunk(r.chunk, err) || !kernels_from_env(r.kernels, err) ||
        !max_batch_bucket(r.kernels, r.max_bucket, err) || !slut_lu_env_ok(err)) {
        return false;
    }
    r.chunk = std::min(r.chunk, r.max_bucket);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (dspine2_host::replaces_mtp()) {
        if (r.max_bucket < 9u) return (err = "DSpine2 requires a nine-row bucket", false);
        r.chunk = std::max(9u,r.chunk);
    }
#endif
    r.piece = r.chunk;
    std::printf("[INFO] rank %u kernels %s, row buckets up to %u, %u row prefill chunks\n", r.rank,
                kernels_name(r.kernels), r.max_bucket, r.chunk);
    return solo_piece_shape(r, err);
}

// The options of a DSpark plan of `kind` at `rows` launch rows from the rank's one row options `one`: every stage
// layer, no tap, no record window, the expanded MME experts whatever BANZ_DSV41_KERNEL_MODE says (the stages' experts
// bind from the one upload as stored pieces; their compact windows are never uploaded).
inline dw::DriverOptions mtp_options(const dw::DriverOptions& one, dw::GraphKind kind, uint32_t rows) {
    dw::DriverOptions o = one;
    o.graph             = kind;
    o.rows              = rows;
    o.kernel_mode       = dw::KernelMode::UnpackSram;
    o.layers.clear();
    o.hidden_tap.clear();
    o.step_inputs.clear();
    o.window = banz::StepExecutor::RecordPass{};
    return o;
}

// Config::mtp: every slot of the DSpark commit and draft graphs (dw::mtp_weight_slots), bound from the rank's one
// upload; none otherwise.
inline bool mtp_slots(const Rank& r, const dw::DriverOptions& one, std::vector<dw::WeightSlot>& out, std::string& err) {
    out.clear();
    if (!r.cfg->mtp) return true;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (dspine2_host::replaces_mtp()) return true;  // the sidecar's own pack replaces every DSpark slot: none uploaded
#endif
    for (const dw::GraphKind kind : {dw::GraphKind::MtpCommit, dw::GraphKind::MtpDraft}) {
        ge::LayerGraph g;
        if (!dw::compile_graph(mtp_options(one, kind, 1u), g, &err)) return (err = "DSpark graph: " + err, false);
        const std::vector<dw::WeightSlot> s = dw::mtp_weight_slots(g);
        out.insert(out.end(), s.begin(), s.end());
    }
    return true;
}

// The rank's weights on the card, bound for the one row plan; under hybrid also for the compact experts' buckets (a
// compact graph of the same layers binds its expert windows and owner table from the same upload); under Config::mtp
// also every DSpark slot (mtp_slots), and with a copy list this card's second expert copies (add_guest_slots).
inline bool upload_weights(Rank& r, const dw::DriverOptions& one, std::string& err) {
    std::optional<ge::LayerGraph> compact;
    if (r.kernels == Kernels::Hybrid) {
        dw::DriverOptions o = one;
        o.kernel_mode       = dw::KernelMode::Rgemv;
        compact.emplace();
        if (!dw::compile_graph(o, *compact, &err)) return (err = "hybrid compact expert graph: " + err, false);
    }
    std::vector<dw::WeightSlot> mtp;
    if (!mtp_slots(r, one, mtp, err)) return false;
    add_guest_slots(r, r.driver.graph(), mtp);
    const ge::LayerGraph*              extra = compact.has_value() ? &*compact : nullptr;
    const std::vector<dw::WeightSlot>* more  = mtp.empty() ? nullptr : &mtp;
    if (!dw::upload_card_weights(r.card.dev(), upload_of(r), r.driver.graph(), r.addrs, r.card.held(), &err, extra,
                                 more)) {
        return false;
    }
    std::printf("[INFO] rank %u weights on the card, %zu pieces\n", r.rank, r.addrs.sources.size());
    return find_guests(r, err);
}

// The DSpark hidden tap of the one row plan (Config::mtp only).
inline void log_tap(const Rank& r) {
    if (r.cfg->mtp) cs::say_tap(r, "DSpark");
}

// Pre-expand dense Fp8Block32 GEMMs into contiguous BF16 HBM weights once at boot using the exact
// banz_dsv4_fp8b32_expand_bf16 kernel (eliminates ~960 expand + split-MME ops per token, ~5 GiB HBM).
inline bool cache_dense_bf16_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_CACHE_DENSE_BF16"); }

inline bool is_cached_dense_op_key(const std::string& key) noexcept {
    const size_t dot = key.find('.');
    if (dot == std::string::npos || dot + 1u >= key.size()) return false;
    const std::string_view op(key.data() + dot + 1u, key.size() - dot - 1u);
    return op == "dsv4_shared_up" || op == "dsv4_shared_down" || op == "mla_qkv_a_proj" ||
           op == "mla_q_b_proj" || op == "attn_o_b_proj" || op == "engram_wkv" || op == "idx_wq_b";
}

inline bool preexpand_dense_bf16(Rank& r, std::string& err) {
    if (dw::dense_fp8_on() || !cache_dense_bf16_on()) return true;
    const auto wanted = [](const dw::GemmSource& g) {
        return g.expand == dw::Expand::Fp8Block32 && is_cached_dense_op_key(g.key);
    };
    return cs::expand_dense(r, dw::kFp8ExpandKernel, dw::gemm_sources(r.driver.graph()), wanted, "BANZ_DSV41_CACHE_DENSE_BF16", err);
}

inline bool swz_weights_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_SWZ_WEIGHTS"); }

// A routed expert's matrix, stored as FP4 nibbles.
inline bool routed_fp4(const dw::GemmSource& g) {
    const std::string_view op = cs::op_of(g.key);
    return g.expand == dw::Expand::Fp4K32 && (op == "dsv4_moe_up" || op == "dsv4_moe_down");
}

inline bool swizzle_routed_fp4_weights(Rank& r, std::string& err) {
    const bool keep_backbone_linear = dw::a2_sram_unpack_on();
    const bool use_fast_swz_compact = !keep_backbone_linear && dw::fast5_swz_on() && !dw::fast5_swz_ep4_only_on();
    r.compact_moe.fp8_scales.prefer_fast_linear_unpack = keep_backbone_linear;
    r.compact_moe.fp8_scales.prefer_fast_swz_unpack    = use_fast_swz_compact;
    r.mtp_compact_moe.fp8_scales.prefer_fast_swz_unpack = use_fast_swz_compact;
    if (!swz_weights_on()) return true;
    if (r.kernels != Kernels::UnpackSram) {
        return (err = "BANZ_DSV41_SWZ_WEIGHTS=1 requires BANZ_DSV41_KERNEL_MODE=unpack_sram (rgemv reads linear nibbles)", false);
    }
    if (r.cfg == nullptr) return true;
    const auto t0 = std::chrono::steady_clock::now();
    dw::RoceFp32Kernel kern{};
    if (!dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, "banz_mxfp4_swizzle_inplace_u8.o", kern, err)) {
        return (err = "BANZ_DSV41_SWZ_WEIGHTS: " + err, false);
    }
    std::unordered_set<uint64_t> seen;
    cs::PassCount n;
    bool ok = true;
    if (keep_backbone_linear) {
        // Reserve every backbone routed FP4 VA in `seen` without launching the SWZ-0x100 kernel
        // so the MTP swizzle loop below ONLY swizzles MTP experts (~288 pieces) and NEVER touches
        // the 40-layer backbone routed experts (which stay native linear `.bnzw`).
        const size_t skipped_backbone_pieces = cs::keep_pieces(r, dw::gemm_sources(r.driver.graph()), routed_fp4, seen);
        if (r.rank == 0u) {
            std::printf("[INFO] rank 0 BANZ_DSV41_A2_SRAM_UNPACK=1: kept %zu backbone routed FP4 pieces native linear (0 ms repack, 0 extra HBM)\n",
                        skipped_backbone_pieces);
        }
    } else {
        // Whole 256 wide tiles, or those plus the 64 wide tail of a TP4-sharded w2 (K = 576, bytes_k = 288): the
        // kernel swizzles `bytes_k & ~127` and leaves the 32 B tail in linear nibbles, as its readers expect.
        ok = cs::swizzle_matrices(r, kern, dw::gemm_sources(r.driver.graph()), routed_fp4,
                                  [](uint32_t cols) { return dw::swizzle_k_ok(cols); }, "n x 256 or n x 256 + 64",
                                  "BANZ_DSV41_SWZ_WEIGHTS", seen, n, err);
    }
    if (keep_backbone_linear && r.guests != nullptr) {  // the copies as the experts they copy
        for (const auto& layer : r.guests->layers) {
            for (const auto& g : layer) seen.insert({g.w1_weight_va, g.w3_weight_va, g.w2_weight_va});
        }
    }
    if (ok && (r.mtp != nullptr || r.guests != nullptr)) {  // the drafter's experts and the second copies
        size_t mtp_pieces = 0u;
        ok = cs::swizzle_other_experts(r, kern, seen, "BANZ_DSV41_SWZ_WEIGHTS", n, mtp_pieces, err);
        if (r.rank == 0u) std::printf("[INFO] rank 0 swizzle MTP and copies added %zu FP4 pieces\n", mtp_pieces);
    }
    if (kern.text_alloc.valid()) r.card.dev().free_hbm(kern.text_alloc);
    if (!ok) return false;
    std::printf("[INFO] rank %u swizzled %zu FP4 GEMMs (%zu pieces) to SWZ 0x100 in-place (%.2f GiB, %.1f ms)\n",
                r.rank, n.matrices, n.launches, static_cast<double>(n.bytes) / double(1ull << 30u), cs::ms_since(t0));
    return true;
}

inline bool setup_mtp(Rank& r, const ge::SramWindow& win, std::string& err);

// BANZ_DSV41_DENSE_FP8: the dense GEMMs in FP8 with their scratch, the plan reading the FP8 weights.
inline bool setup_dense_fp8(Rank& r, std::string& err) { return !dw::dense_fp8_on() || cs::start_dense_fp8(r, 2048u, err); }

// The pruning kernel on this card. A card without it refuses the start: every card must drop the same picks.
inline bool load_tail_prune(Rank& r, std::string& err) {
    const tail_prune::Rule& rule = tail_prune::rule();
    if (!rule.on()) return true;
    std::string why;
    if (!dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, tail_prune::kFile, r.tail_prune_kern, why)) {
        return (err = std::string("BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB: ") + tail_prune::kFile + ": " + why, false);
    }
    if (r.rank == 0u) {
        std::fprintf(stderr, "[INFO] dsv41 moe_tail_prune: cumprob %.2f, at least %u experts a row, in the compact expert "
                             "loop only; direct decode and the few rows loop keep every pick\n",
                     static_cast<double>(rule.cumprob), rule.min_topk);
    }
    return true;
}

// Compiles every layer, uploads the rank's weights and kernels, the RoPE tables, the KV and the compressor tails of
// every chat slot (paged: one slot keeps every view as it was), then plans the step once; under Config::mtp then the
// DSpark plans and rings (setup_mtp).
inline bool setup_rank(Rank& r, std::string& err) {
    if (!banz::attn_softmax4_ready(r.cfg->elfs, err)) return false;
    if (!banz::core::softmax_deal_ready(r.cfg->elfs, banz::core::attn_deal_on(), err)) return false;
    if (!launch_shape(r, err)) return false;
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value() || !win->valid()) return (err = "the card reports no SRAM window", false);
    if (!detect_moe_layout(r, err)) return false;
    const dw::DriverOptions o = options(r, *win);
    if (!r.driver.compile(o, &err) || !holder_list_ok(r, err) || !upload_weights(r, o, err)) return false;
    r.mme_attn.shape = banz::core::mme_attn_shape_from_spec(r.driver.graph().spec().attention, r.cfg->world,
                                                            dw::kMmeAttnBk);
    r.card.held().emplace_back();
    if (!dw::load_card_kernels(r.card.dev(), r.cfg->elfs, r.driver.registry(), r.card.held().back(), &err,
                               dw::kv_quant_on())) {
        return false;
    }
    if (!load_tail_prune(r, err) || !preexpand_dense_bf16(r, err) || !setup_dense_fp8(r, err)) return false;
    if (dw::hc_mixes_mme_on()) {
        if (!r.hc_mixes_mme.init(r.card.dev(), r.driver, r.addrs, r.cfg->elfs, r.rank, &err)) {
            return false;
        }
    }
    if (!ct::upload_rope(r.card, r.driver.graph(), o.context_len, r.views.rope, err) || !alloc_chat(r, err)) {
        return false;
    }
    dw::page_slots(r.views, slots_of(r));
    r.ngram.assign(slots_of(r), dw::NgramState{});
    if (!r.driver.plan(r.addrs, dw::external_views(r.views), &err) || !r.driver.cache_mme(&err)) return false;
    r.arena = r.card.alloc(r.driver.activation_plan().arena_bytes, err);
    if (r.arena == 0u) return (err = "arena: " + err, false);
    std::printf("[INFO] rank %u planned: %zu records, arena %llu B, tile buffers 2 x %llu KiB, tile overlap %s\n",
                r.rank, r.driver.trace().ops.size(),
                static_cast<unsigned long long>(r.driver.activation_plan().arena_bytes),
                static_cast<unsigned long long>(r.driver.budget().buffer_bytes >> 10u),
                r.driver.tile_overlap() ? "on" : "off");
    log_tap(r);
    if (r.cfg->mtp && !setup_mtp(r, *win, err)) return false;
    return swizzle_routed_fp4_weights(r, err);
}

// Chained launches are wanted unless BANZ_DSV41_CHAIN=0 (dw::FastPath::chained reads the same switch).
inline bool chain_wanted() {
    return ::banz::core::sw::not_zero("BANZ_DSV41_CHAIN");
}

// ---- FP32 collectives on Direct-RoCE (BANZ_DSV41_ROCE_FP32=1) ----

// BANZ_DSV41_ROCE_FP32=1 asks for FP32 collectives on Direct-RoCE; unset, empty, 0 or anything else leaves every
// collective on the host rank order reduce, untouched.
inline bool roce_fp32_on() {
    return ::banz::core::sw::is_one("BANZ_DSV41_ROCE_FP32");
}
inline bool Rank::fp32_by_wire() const noexcept { return roce_fp32_on(); }

// Minimum payload bytes for in-chain HW `kSob` RoCEv2 AllReduce (`BANZ_DSV41_ROCE_KSOB_MIN_BYTES`).
// Defaults to 4096 B when `BANZ_DSV41_ROCE_KSOB=1` so `b=1` decode (`10 KiB` BF16 `mixer_allreduce`,
// `20 KiB` FP32 `ffn_allreduce`) stays on in-chain `kSob` even when `BANZ_DSV41_ROCE_MIN_BYTES=65536`
// guards host-doorbell Direct-RoCE.
inline size_t roce_ksob_min_bytes() noexcept {
    return switch_bytes("BANZ_DSV41_ROCE_KSOB_MIN_BYTES", dw::roce_ksob_on() ? 4096u : 0u);
}

inline size_t fast_shm_ar_effective_max_bytes(const Rank& r) noexcept {
    const size_t cap = fast_shm_ar_max_bytes();
    if (cap == 0u || !shm_sum_ready(r)) return 0u;
    return cap;
}

inline size_t effective_ksob_min_bytes(const Rank& r) noexcept {
    const size_t base = roce_ksob_min_bytes();
    const size_t fmax = fast_shm_ar_effective_max_bytes(r);
    return (fmax > 0u) ? std::max(base, fmax + 1u) : base;
}

// Opt-out lever (`BANZ_DSV41_MME_IDX_KSOB_AR`, default ON = `1`):
// Routes BF16 `idx_allreduce` (both trimmed `active_slots` and untrimmed full slots) through
// in-chain hardware `kSob` RoCEv2 (`roce_ksob.kick_allreduce_async` + `finish_allreduce_async`
// on split layers for RDMA overlap behind `mla_q_b_proj` + `kv_prep`, or `roce_ksob.allreduce_bf16`
// on non-split layers), allowing `mme_idx` (`score_async=true`) to launch with zero host drain.
inline bool mme_idx_ksob_ar_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_MME_IDX_KSOB_AR"); }

// Opt-in prefill BF16 AllReduce for FP32 `ffn_allreduce` (`moe_y`) on large prefill buckets:
// casts FP32 `moe_y` -> BF16 staging (`banz_dsv4_moe_combine_f32` mode 1), runs canonical TP4 BF16
// Direct-RoCE AllReduce (halving wire bytes), and casts BF16 -> FP32 `moe_y` (mode 0). Default off (`0`).
inline bool prefill_ar_bf16_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_PREFILL_AR_BF16"); }

inline uint32_t prefill_ar_bf16_min_rows() noexcept { return cs::switch_rows("BANZ_DSV41_PREFILL_AR_BF16_MIN_ROWS", 256u); }

// BANZ_DSV41_ROCE_FP32=1 only: the shared collective and this rank's FP32 sum kernel (cs::open_wire_sums).
inline void open_roce_fp32(Rank& r, bool setup_ok) {
    if (!roce_fp32_on()) return;
    cs::open_wire_sums(r, setup_ok, {"BANZ_DSV41_ROCE_FP32", "dsv41", dw::kRoceFp32WorldSize, dw::roce_ksob_on(),
                                     dw::roce_ksob_tx_sync_on(), dw::roce_ksob_async_on(), roce_ksob_min_bytes()});
}

// ---- Direct Decode inline on-card Vector-MoE (`BANZ_DSV41_DD_VMOE=1`) ----
// The engine binds the StepExecutor Vector-MoE ELFs with the same flag bits and metadata width.
static_assert(dw::detail_dag::kDdVmoeFlagAccumY == dw::kVmoeFlagAccumY &&
                  dw::detail_dag::kDdVmoeFlagQ32Act == dw::kVmoeFlagQ32Act &&
                  dw::detail_dag::kDdVmoeFlagMulWInMid == dw::kVmoeFlagMulWInMid &&
                  dw::detail_dag::kDdVmoeFlagBalancedN == dw::kVmoeFlagBalancedN &&
                  dw::detail_dag::kDdVmoeFlagM1SplitRem == dw::kVmoeFlagM1SplitRem &&
                  dw::detail_dag::kDdVmoeFlagFp8Mac == dw::kVmoeFlagFp8Mac &&
                  dw::detail_dag::kDdVmoeFlagHotFp8 == dw::kVmoeFlagHotFp8 &&
                  dw::detail_dag::kDdVmoeFlagLinearW == dw::kVmoeFlagLinearW &&
                  dw::detail_dag::kDdVmoeWorkerShift == dw::kVmoeWorkerCountShift &&
                  dw::detail_dag::kDdVmoeMetaInts == dw::kVmoeMetaInts,
              "Direct Decode's Vector-MoE flags must stay the StepExecutor Vector-MoE's");

// ---- Direct Decode (`BANZ_DSV41_DIRECT_DECODE=1`) ----
// DeepSeek's facts for the core's start of the direct decode (banz/core/session/direct_start.hpp).
struct DirectFacts {
    using Rank        = session::Rank;
    using Switches    = dw::DirectDecodeConfig;
    using Dims        = dw::DirectDecodeDims;
    using Scales      = dw::MoeChanScaleTable;
    using KernelNames = dw::DirectDecodeKernelNames;
    using PingPong    = dw::Ep4PingPongShape;
    static constexpr uint32_t    kWorld       = dw::kDirectDecodeWorldSize;
    static constexpr auto        kBuckets     = dw::kDirectDecodeSupportedBuckets;
    static constexpr const char* kTag         = "dsv41";
    static constexpr const char* kAttnKeysEnv = "BANZ_DSV41_DD_MME_ATTN_KEYS";

    static bool        on() { return dw::direct_decode_on(); }
    static std::string keep_refusal(const std::string& why) { return dw::dd_decline_refusal_from_env(why); }
    static bool        counts_wanted() { return dw::ep4_stage_counts_wanted(); }
    static bool        counts_check_wanted() { return dw::ep4_stage_counts_check_wanted(); }
    static uint32_t    fallback_ksram(uint32_t k) { return dw::ep4_pingpong_fallback_ksram(k); }
    static const char* unpack_name() { return dw::a2_sram_unpack_on() ? "fast5_lin" : (dw::fast5_swz_on() ? "fast5_swz" : "swz_batched"); }
    static core::KernelFile gather_kernel() { return dw::kv_gather_kernel(dw::kv_quant_on()); }
    static core::attention::GatherBuild fast_gather() { return dw::fast_kv_gather(); }
    static std::string expert_prefix(uint32_t li) { return session::expert_prefix(li); }
    static const char* pingpong_must() {
        return dw::a2_sram_unpack_on() ? "BANZ_DSV41_A2_SRAM_UNPACK=1 requires ep4_pingpong; refusing SWZ-only RMW fallback on linear weights"
                                       : nullptr;
    }
    template <class Load>
    static const char* load_stage_kernel(Load& load, dw::DirectDecodeKernelEntry& dst, bool log) { return dw::load_hc_stage_kernel(load, dst, log); }
    template <class Load>
    static bool load_slot_lists(Load& load, dw::DirectDecodeKernelBank& kb) { return dw::load_slot_list_kernels(load, kb); }

    static bool rank_ready(const Rank& r, bool& oa_is_fp8, std::string& why) {
        if (!r.dense_fp8.ready || !r.hc_mixes_mme.ready) {
            return (why = "requires BANZ_DSV41_DENSE_FP8=1 and BANZ_DSV41_HC_MIXES_MME=1", false);
        }
        oa_is_fp8 = r.dense_fp8.find(0, "attn_o_a_proj") != nullptr;
        if (!oa_is_fp8 && r.addrs.op_weight_vas.find("L0.attn_o_a_proj") == r.addrs.op_weight_vas.end()) {
            return (why = "missing attn_o_a_proj weight VA (neither FP8 nor BF16 present)", false);
        }
        const char* swz = std::getenv("BANZ_DSV41_SWZ_WEIGHTS");
        if (!dw::a2_sram_unpack_on() && swz != nullptr && std::strcmp(swz, "0") == 0) {
            return (why = "requires SWZ-0x100 FP4 routed expert weights (BANZ_DSV41_SWZ_WEIGHTS!=0)", false);
        }
        return true;
    }
    static bool model_fits(const Rank& r, std::string& why) {
        const auto& spec = r.driver.graph().spec();
        if (spec.num_hidden_layers != dw::kDirectDecodeNumLayers || spec.hidden_size != 5120u ||
            spec.residual.hc_mult != 4u || r.views.rope.empty() || r.views.kv.empty()) {
            return (why = "model geometry mismatch (requires 40L H=5120 hc=4 with RoPE+KV views)", false);
        }
        return true;
    }
    static bool pack_fits(const Switches& cfg, const Dims& dims, std::string& why) {
        if (dw::a2_sram_unpack_on() && (!cfg.ep4_pingpong || dims.moe_tp_sharded)) {
            return (why = "BANZ_DSV41_A2_SRAM_UNPACK=1 direct decode requires EP4 pack with BANZ_DSV41_DD_EP4_PINGPONG=1", false);
        }
        return true;
    }
    template <class Load>
    static void load_unpack(Load& load, dw::DirectDecodeKernelEntry& dst) {
        using EKN = dw::Ep4PingPongKernelNames;
        if (dw::a2_sram_unpack_on()) return void(load(EKN::kDeqFastF8, dst, false));
        if (!dw::fast5_swz_on()) return void(load(EKN::kDeqBatchedF8, dst, false));
        (void)load(dw::ep4_swz_deq_kernel(dw::deq_slut_mode()), dst, false);
    }
    template <class Load>
    static bool load_pingpong(Load& load, const Switches& cfg, const Dims& dims, bool copies, const dw::DirectDecodeKernelEntry& shared_mid,
                              dw::Ep4PingPongKernels& pingpong, std::string& why) {
        using EKN = dw::Ep4PingPongKernelNames;
        const bool want_counts = dw::ep4_stage_counts_wanted();  // BANZ_DSV41_STAGE_COUNTS
        const bool counts      = cs::load_ep4_pack_kernel(load, want_counts, dw::kPackQmanCounts, EKN::kPackQman, pingpong.pack_qman);
        load_unpack(load, pingpong.deq_batched_f8);
        (void)load(EKN::kSramSwigluF8, pingpong.sram_swiglu_f8, false);
        (void)load(EKN::kMmeReduceF8, pingpong.mme_reduce_f8, false);
        pingpong.stage_counts = counts;
        if (cfg.fused_sinkhorn) (void)load(EKN::kReduceSinkhorn, pingpong.reduce_sinkhorn_f8, false);
        const bool probe = dw::ep4_join6_skew_probe();
        if (probe && (!dw::ep4_join6_wanted() || !want_counts || !dw::ep4_stage_counts_check_wanted() ||
                      !counts || copies || dims.hidden_size != 5120u || dims.rank_moe_inter() != 2304u)) {
            why = "JOIN6_SKEW_PROBE requires Join6, counted pack + CHECK, H=5120 I=2304 and no holders";
            return false;
        }
        if (dw::ep4_join6_lu_wanted()) {  // BANZ_DSV41_EP4_JOIN6_LU: the K-permuted pair or no start
            const dw::Ep4LuFacts facts{dw::ep4_join6_wanted(), want_counts, copies, dims.hidden_size, dims.rank_moe_inter()};
            if (!dw::ep4_join6_lu_enable(load, facts, shared_mid, pingpong, why)) return false;
            if (probe && !pingpong.stage_counts) return (why = "Join6 LU lost stage counts", false);
            return true;
        }
        if (dw::ep4_join6_wanted()) {  // BANZ_DSV41_EP4_JOIN6: one program for the 6-row expert loop
            dw::DirectDecodeKernelEntry joined{};
            (void)load(dw::kEp4Join6Kernel, joined, false);
            const bool joined_ok = dw::ep4_join6_enable(joined, shared_mid, pingpong);
            if (probe && (!joined_ok || !pingpong.stage_counts)) return (why = "counted Join6 unavailable", false);
        }
        return true;
    }
    static bool dense_weights(const Rank& r, uint32_t li, bool oa_is_fp8, dw::DirectDecodeLayerWeights& lw) {
        const int32_t lid = static_cast<int32_t>(li);
        const auto    fp8 = [&](const char* op, uint64_t& weight, uint64_t& scale) {
            const auto* w = r.dense_fp8.find(lid, op);
            if (w == nullptr) return false;
            weight = w->weight_f8_va, scale = w->c_scale_va;
            return true;
        };
        const std::string lp   = "L" + std::to_string(li) + ".";
        const auto*       hc_a = r.hc_mixes_mme.find(lid, dw::kHcMixesPreAttnOpName);
        const auto*       hc_f = r.hc_mixes_mme.find(lid, dw::kHcMixesPreFfnOpName);
        const auto        gate = r.addrs.op_weight_vas.find(lp + "dsv4_moe_gate");
        if (hc_a == nullptr || hc_f == nullptr || gate == r.addrs.op_weight_vas.end() ||
            !fp8("mla_qkv_a_proj", lw.qkv_a_w_va, lw.qkv_a_s_va) || !fp8("mla_q_b_proj", lw.q_b_w_va, lw.q_b_s_va) ||
            !fp8("attn_o_b_proj", lw.o_b_w_va, lw.o_b_s_va) || !fp8("dsv4_shared_up", lw.shared_up_w_va, lw.shared_up_s_va) ||
            !fp8("dsv4_shared_down", lw.shared_down_w_va, lw.shared_down_s_va)) {
            return false;
        }
        lw.hc_attn_fn_va  = hc_a->weight_bf16_va;
        lw.hc_ffn_fn_va   = hc_f->weight_bf16_va;
        lw.gate_weight_va = gate->second;
        lw.o_a_is_fp8     = oa_is_fp8;
        if (oa_is_fp8) return fp8("attn_o_a_proj", lw.o_a_w_va, lw.o_a_s_va);
        lw.o_a_s_va = 0ULL;
        lw.o_a_w_va = cs::va_of(r.addrs.op_weight_vas, lp + "attn_o_a_proj");
        return lw.o_a_w_va != 0ULL;
    }
    static void param_weights(const Rank& r, uint32_t li, dw::DirectDecodeLayerWeights& lw) {
        const auto param = [&, lp = "L" + std::to_string(li) + "."](const char* key) { return cs::va_of(r.addrs.params, lp + key); };
        const auto either = [](uint64_t a, uint64_t b) { return a != 0ULL ? a : b; };
        lw.attn_norm_va     = param("mhc_pre_attn_collapse|weight");
        lw.q_norm_va        = param("mla_q_norm|weight");
        lw.kv_norm_va       = param("mla_kv_norm|weight");
        lw.attn_sink_va     = either(param("attn_causal_paged|attn_sink"), param("attn_mla_dsa_sparse|attn_sink"));
        lw.hc_attn_scale_va = param("mhc_pre_attn_collapse|scale");
        lw.hc_attn_base_va  = param("mhc_pre_attn_collapse|base");
        lw.hc_ffn_scale_va  = param("mhc_pre_ffn_collapse|scale");
        lw.hc_ffn_base_va   = param("mhc_pre_ffn_collapse|base");
        lw.ffn_norm_va      = param("mhc_pre_ffn_collapse|weight");
        lw.gate_bias_va     = param("moe_route|bias");
        lw.gate_bias_vl_va  = either(param("moe_route|bias_vl"), lw.gate_bias_va);
    }
};

inline void init_direct_decode(Rank& r, bool setup_ok) {
    cs::start_direct_decode<DirectFacts>(r, setup_ok);
    if (r.direct_decode_live.ready) r.flat.bind_live(r.card.dev(), r.roce_ksob, r.direct_decode);
}

// A Direct Decode decline under a switch of dw::kDdKeepSwitches refuses the rank's start, naming it.
inline bool direct_decode_kept(const Rank& r, std::string& err) {
    const std::string& why = r.direct_decode_live.keep_refusal;
    return why.empty() || (err = why, false);
}

inline void start_dual_mb(Rank& r);

// setup_rank, then (BANZ_DSV41_ROCE_FP32=1 only) the FP32 Direct-RoCE vote every rank takes part in, then
// (BANZ_CORE_DUAL_MICROBATCH=1 only) the rank's dual-microbatch port.
inline bool setup(Rank& r, std::string& err) {
    const bool ok = setup_rank(r, err) && hot_chat_first(r, err);
    if (ok && r.card.dev().is_open()) {
        const char* wb_env = std::getenv("BANZ_DSV41_WB_AR");
        const bool  wb_on  = (wb_env == nullptr || wb_env[0] != '0');
#if defined(__linux__)
        if (std::string merr; wb_on && r.wb_ar.host == nullptr &&
            r.wb_ar.open(r.card.dev(), 2u * 1024u * 1024u, 0u, banz::core::huge_hint(), merr) && r.rank == 0u) {
            std::fprintf(stderr, "[INFO] dsv41 wb_ar: enabled (2 MiB NUMA-local WB THP via map_host)\n");
        }
        const size_t fast_ar_cap  = fast_shm_ar_max_bytes();
        const bool   need_fast_ar = (fast_ar_cap > 0u || dw::direct_decode_on());
        if (need_fast_ar) cs::shm_sum_attach(r, fast_ar_cap, dw::direct_decode_on());
#else
        (void)wb_on;
#endif
        if (r.rank == 0u && r.cfg != nullptr && r.cfg->mtp) {
            r.tap_wb.elf_dir = r.cfg->elfs;
            if (r.tap_wb.ensure(r.card.dev())) {
                (void)r.tap_wb.ensure_mean(r.card, r.driver, r.driver.graph().spec().hidden_size);
            }
        }
    }
    open_roce_fp32(r, ok);
    init_direct_decode(r, ok);
    if (ok) start_dual_mb(r);
    return ok && direct_decode_kept(r, err) && cs::open_steer(r, err);
}

// The card's QMAN chain sync, so the executor may chain launches (the Qwen4 and GLM-5.3 runners do the same right
// after open); without it every chain request falls back to single launches and counts no_chain_sync.
inline bool init_chain(Rank& r, std::string& err) {
    return cs::start_chains(r, chain_wanted(), "BANZ_DSV41_CHAIN_SLAB_MIB", err);
}

// The rank's card on its module (one open at a time across ranks) with its chain sync; the calling thread owns it
// until shut.
inline bool open_card(Rank& r, std::string& err) {
    static std::mutex                 open_mu;
    const std::lock_guard<std::mutex> lock(open_mu);
    return r.card.open(r.rank, err) && init_chain(r, err);
}

// ---- Host RAM tier (banz/core/kv_host.hpp): this rank's memory and addresses ----

// ---- BANZ_DSV41_PREFIX_STOPS (banz/core/serve/stops.hpp): one stop on this rank ----

// seq_meta and the attention list of sink layer `kv` at decode position `p` (dw::decode_list): a window layer lists
// its ring (its newest 128 positions); a compressed layer its ring and every complete group of its source,
// (p + 1) / ratio of them (model.py _compress_kv compress_len), inside the indexer's top-k. With the card's indexer
// (`card_topk`) a compressed layer's mask is its ring part alone (the card writes the rest) and its meta counts
// min(top-k, groups) indexer entries.
inline bool kv_meta(const dw::DenseKvVa& kv, int32_t p, bool card_topk, std::vector<int32_t>& meta,
                    std::vector<int32_t>& mask, std::string& err) {
    const uint32_t groups = dw::reads_compressed(kv) ? uint32_t(p + 1) / kv.read_ratio : 0u;
    if (card_topk && dw::reads_compressed(kv)) {
        mask = dw::window_ring_list(kv.window, p);
        meta = dw::compressed_seq_meta(kv.window, groups, p, std::min(groups, kTopK));
        return true;
    }
    if (groups > kTopK) return (err = "past the top-k " + std::to_string(kTopK) + " a step needs the indexer", false);
    std::vector<int32_t> rows(groups);
    for (uint32_t g = 0; g < groups; ++g) rows[g] = int32_t(kv.window + g);
    return dw::decode_list(kv, p, groups, rows, meta, mask, &err);
}

struct MetaRules {
    bool row(const dw::DenseKvVa& kv, int32_t p, bool card_topk, std::vector<int32_t>& seq, std::vector<int32_t>& list,
             std::string& err) const {
        return kv_meta(kv, p, card_topk, seq, list, err);
    }
};

// The whole slab goes to the card in one copy unless BANZ_DSV41_META_SLAB=0 (a copy a buffer, as before).
inline bool meta_slab_on() {
    static const bool on = ::banz::core::sw::not_zero("BANZ_DSV41_META_SLAB");
    return on;
}

// The step tables of the core (core/session/step_tables.hpp) with this model's row rules and input names.
inline bool write_meta(Rank& r, int32_t p, std::string& err) {
    return cs::write_meta(r, p, meta_slab_on(), MetaRules{}, err);
}

inline bool bucket_views(const dw::StepViews& one, const std::vector<size_t>& lists, uint32_t rows,
                         const TakeFn& take, BucketPlan& b, std::string& err) {
    return cs::bucket_views(one, lists, rows, take, kSeqMetaBytes, b, err);
}

inline bool layer_meta(const dw::DenseKvVa& kv, const std::vector<int32_t>& positions, bool card_topk,
                       std::vector<int32_t>& seq, std::vector<int32_t>& list, size_t& host_len, std::string& err,
                       bool need_list = true) {
    return cs::layer_meta(MetaRules{}, kTopK, kv, positions, card_topk, seq, list, host_len, err, need_list);
}

inline bool write_batch_meta(Rank& r, BucketPlan& b, const std::vector<int32_t>& positions, std::string& err,
                             bool defer_h2d = false, const std::vector<uint32_t>* tree_metas = nullptr) {
    return cs::write_batch_meta(r, b, positions, meta_slab_on(), MetaRules{}, err, defer_h2d, tree_metas);
}

inline Inputs padding_row(const Inputs& real, uint32_t slots) {
    static constexpr const char* kSame[] = {"step.ffn_pre"};
    return cs::padding_row(real, slots, kSame);
}

// The engram rows of `token` for every engram layer (L<n>.eg_rows), the n-gram history of slot `slot` moved on.
inline bool engram_rows(Rank& r, int32_t token, uint32_t slot, Inputs& in, std::string& err) {
    return cs::table_rows<EngramRows>(r, token, slot, in, err);
}

inline Inputs text_row(const dw::StepViews& views, uint32_t hc, int32_t p, int32_t token, uint32_t slot) {
    return cs::text_row(views, Rank::kInputs, hc, p, token, slot);
}

// The step inputs of one text row at position `p` on chat slot `slot`: text_row, then the engram rows.
inline bool step_inputs(Rank& r, int32_t p, int32_t token, Inputs& in, std::string& err, uint32_t slot = 0u) {
    in = text_row(r.views, r.driver.graph().spec().residual.hc_mult, p, token, slot);
    return engram_rows(r, token, slot, in, err);
}

// One text row's attention lists and step inputs on chat slot `slot` at position `p`. The plan and its bound launches
// serve every slot: step.row_slots picks the slot's window ring and compressor tails on the card (their views carry
// the slot dim), the block tables point at its compressed rows and index keys (point_tables), and its n-gram history
// feeds the engram. Slot 0 of one slot is write_meta then step_inputs, as before. With several slots step every slot
// here (a direct write_meta or step_inputs runs on the slot the tables last pointed at).
inline bool step_slot(Rank& r, uint32_t slot, int32_t p, int32_t token, Inputs& in, std::string& err) {
    if (slot >= slots_of(r)) {
        return (err = "slot " + std::to_string(slot) + " is past max_slots " + std::to_string(slots_of(r)), false);
    }
    return position_mapped(r, slot, p, err) && point_tables(r, slot, err) && write_meta(r, p, err) &&
           step_inputs(r, p, token, in, err, slot);
}

inline size_t mesh_min_bytes() noexcept {
    static const size_t n = switch_bytes("BANZ_DSV41_ROCE_MIN_BYTES", 0u);
    return n;
}

// What this rank's switches say about its sums (core/session/rank_sums.hpp).
inline cs::SumRoute sum_route(const Rank& r) {
    cs::SumRoute s;
    s.shm_max     = fast_shm_ar_effective_max_bytes(r);
    s.chain_min   = effective_ksob_min_bytes(r);
    s.mesh_min    = mesh_min_bytes();
    s.no_mesh     = "BANZ_DSV41_ROCE_FP32=1 but FP32 Direct-RoCE is not ready";
    s.chain_takes = [](const std::string& op) { return op != "idx_allreduce" || mme_idx_ksob_ar_on(); };
    return s;
}

inline dw::CollectiveCb roce_fp32_collective(Rank& r, const act::ActivationPlan& plan, uint64_t arena,
                                             dw::CollectiveCb host) {
    return cs::mesh_collective(r, plan, arena, sum_route(r), std::move(host));
}

// The collective of driver `d`'s plan at `arena` on the rank: every all-reduce summed in rank order on the host
// through the card's staging buffer; under BANZ_DSV41_ROCE_FP32=1 the FP32 ones on Direct-RoCE instead.
inline dw::CollectiveCb collective_on(Rank& r, const dw::RankDriver& d, uint64_t arena) {
    const act::ActivationPlan& plan = d.activation_plan();
    dw::CollectiveCb           host = cs::host_collective(
        r, plan, arena, sum_route(r), dw::rank_order_collective(plan, arena, r.rank, *r.reduce, ct::host_copy(r.card)));
    return roce_fp32_on() ? roce_fp32_collective(r, plan, arena, std::move(host)) : host;
}

// The rank's collective (its one row plan's).
inline dw::CollectiveCb collective(Rank& r) {
    return collective_on(r, r.driver, r.arena);
}

// This step's steering on a backbone plan (cs::steer_step); the drafter's own graphs only guess and are not steered.
inline bool steer_step(Rank& r, dw::RankDriver& d, uint64_t arena, const Inputs& in, cs::LiveStep& s, std::string& err) {
    return d.kind() != dw::GraphKind::Backbone || cs::steer_step(r, d, arena, in, s, err);
}

// BANZ_CORE_FINITE_FINDER: what the step guard calls when it trips; empty while the switch is off.
inline std::function<void(int32_t)> finite_finder_hook(Rank& r, const dw::RankDriver& d, uint64_t arena) {
    return cs::finite_finder_hook(r, d, arena, dw::kFinderNames, [](auto& dev, uint64_t va, void* dst, size_t n, std::string* e) {
        return dw::CompactMoeCache::copy_d2h(dev, va, dst, n, e);
    });
}

// What the switches and the crew say of the key index's sums in a step of `d` (core/session/key_index_hooks.hpp).
inline cs::KeyIndexFacts key_index_facts(Rank& r, const dw::RankDriver& d) {
    static const bool   mesh_early = ::banz::core::sw::not_starts_zero("BANZ_DSV41_ASYNC_IDX_AR") &&
                                     ::banz::core::sw::not_starts_zero("BANZ_DSV41_ROCE_BF16");
    static const size_t early_min  = [] {
        const size_t n = switch_bytes("BANZ_DSV41_ASYNC_IDX_MIN_BYTES", 4096u);
        return n >= 1024u ? n : size_t{4096u};
    }();
    cs::KeyIndexFacts f;
    f.shm_max     = fast_shm_ar_effective_max_bytes(r);
    f.chain_min   = effective_ksob_min_bytes(r);
    f.early_min   = early_min;
    f.mesh_early  = mesh_early;
    f.chain       = mme_idx_ksob_ar_on() && roce_fp32_on() && r.roce_ksob.ready() && r.cfg->world > 1u;
    f.chain_async = dw::roce_ksob_async_on();
    f.chain_split = f.chain && f.chain_async && !dw::ksob_detail::step_family_timing_on();
    f.main_graph  = d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone;
    // A plan fact (core plan facts): kept beside the plan under BANZ_PLAN_FACTS=1, else worked out here.
    constexpr size_t kSplit = static_cast<size_t>(dw::HeadFact::kSplitIdxLayers);
    f.split = banz::core::plan_layer_chain_of(d.plan_facts(), kSplit, d.trace().ops, d.plan_gen(),
                                              dw::kHeadFactChains[kSplit], banz::core::plan_facts_on());
    return f;
}

// What they say of the experts' sum (core/session/expert_sum_hooks.hpp).
inline cs::ExpertSumFacts expert_sum_facts(const Rank& r) {
    static const bool   early     = ::banz::core::sw::not_starts_zero("BANZ_DSV41_ASYNC_FFN_AR");
    static const size_t early_min = switch_bytes("BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES", 131072u);
    cs::ExpertSumFacts f;
    f.chain_min      = effective_ksob_min_bytes(r);
    f.shm_max        = fast_shm_ar_effective_max_bytes(r);
    f.mesh_min       = mesh_min_bytes();
    f.early_min      = early_min;
    f.early          = early;
    f.by_wire        = roce_fp32_on();
    f.chain_async    = dw::roce_ksob_async_on();
    f.index_by_chain = mme_idx_ksob_ar_on();
    f.step_times     = dw::ksob_detail::step_family_timing_on();
    f.say_halved     = [](uint32_t rows, uint32_t hidden, size_t elems, bool started_early) {
        std::fprintf(stderr,
                     "[INFO] dsv41 prefill_ar_bf16: active for ffn_allreduce "
                     "(rows=%u hidden=%u, %.2f MiB FP32 -> %.2f MiB BF16, %sBANZ_DSV41_PREFILL_AR_BF16=1)\n",
                     rows, hidden, static_cast<double>(elems * sizeof(float)) / (1024.0 * 1024.0),
                     static_cast<double>(elems * sizeof(uint16_t)) / (1024.0 * 1024.0), started_early ? "async=1, " : "");
    };
    return f;
}

// The two way cast that takes the experts' sum of a large prompt piece at half the wire bytes (`BANZ_DSV41_PREFILL_AR_BF16`),
// nullptr: whole. The in-kSob BF16 wire (`BANZ_DSV41_KSOB_FFN_AR_BF16=1`, default) does it in the chain instead, for
// every bucket.
inline const ::ge::TpcKernelSlot* sum_halver(Rank& r, dw::RankDriver& d) {
    const bool in_chain = dw::roce_ksob_ffn_ar_bf16_on() && r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready() &&
                          roce_fp32_on() && r.cfg != nullptr && r.cfg->world == 4u;
    const bool wanted   = !in_chain && prefill_ar_bf16_on() && roce_fp32_on() && d.rows() >= prefill_ar_bf16_min_rows() &&
                        r.roce != nullptr && r.roce->has_deterministic_reduce_hook() && r.card.dev().is_open() &&
                        !r.card.dev().poisoned();
    return wanted ? d.executor().tpc_registry().find("banz_dsv4_moe_combine_f32") : nullptr;
}

// ---- One live step (the walk: core/session/live_step.hpp): the parts that are this model's own, in their order ----

// This model's facts for the parts that fuse or move launches (core/session/session_fused_step.hpp).
struct StepFacts {
    using Few       = dw::VmoeCache;
    using FewPlan   = dw::VmoePlanIndex;
    using Loop      = dw::CompactMoeCache;
    using LoopPlan  = dw::CompactMoePlanIndex;
    using Dense     = dw::DenseFp8Cache;
    using MovedPlan = dw::SharedMidFusedPlanIndex;
    using Token     = dw::KsobInflightToken;
    using Deferred  = dw::DeferredReduceInfo;
    using Readers   = dw::SumReaders;
    static constexpr const auto& kOps        = dw::kExpertOps;
    static constexpr const auto& kMixer      = dw::kMixerSum;
    static constexpr const auto& kReader     = dw::kExpertSumReader;
    static constexpr uint32_t    kSharedRows = dw::kSharedMidPreallocRows;
    static constexpr uint32_t    kMovedInner = 2304u, kMovedWidth = 5120u;

    static bool draft_loops(const dw::RankDriver& d) {
        return d.graph().options().dspark_graph == ::ge::DsparkGraph::MtpDraft && mtp_compact_moe_on();
    }
    static bool     loop_first(uint32_t rows) { return compact_moe_claims_rows(rows); }
    static bool     dense_on() { return dw::dense_fp8_on(); }
    static bool     skip_quant_on() { return dw::dense_fp8_skip_in_quant_on(); }
    static bool     shared_on() { return dw::shared_mid_fused_on(); }
    static bool     key_prep_on() { return dw::kv_prep_fused_on(); }
    static bool     few_on() { return dw::vmoe_on(); }
    static bool     loop_on() { return dw::compact_moe_mme_on(); }
    static bool     mixes_on() { return dw::hc_mixes_mme_on(); }
    static bool     dual_on() { return dw::dual_mme_on(); }
    static bool     step_times() { return dw::ksob_detail::step_family_timing_on(); }
    static uint32_t mixes_rows() { return dw::hc_mixes_mme_min_rows(); }
    static uint32_t inline_rows() { return dw::dense_fp8_inline_min_rows(); }
    static auto     sum_facts(const Rank& r) { return expert_sum_facts(r); }
    // `BANZ_DSV41_ROCE_KSOB_SPLIT_FFN`: 0 nowhere, unset or 1 where the few rows loop runs the experts, 2 in every bucket.
    static bool sum_split(uint32_t rows, bool few_runs, uint32_t world) { return dw::roce_ksob_split_ffn_active(rows, few_runs, world); }
    static bool sum_split_turns() { return dw::g_split_ffn_min_rows.live(); }
};

struct OwnStep : cs::FusedStep<StepFacts, Rank, dw::RankDriver> {
    static constexpr const char* kGuarded = "router weights";

    std::optional<cs::KeyIndexStep<Rank, dw::RankDriver, dw::KsobInflightToken>> key_index{};

    ~OwnStep() { r.compact_moe.on_route_wait = nullptr; }  // the index hung it for this step only

    bool fill(std::string& err) {
        const ::banz::core::pipe::trace::Span h2d(cs::host_trace_of(r), ::banz::core::pipe::trace::kH2d);
        return ct::fill_inputs(r.card, d.activation_plan(), arena, in, err, r.step_in_dev_va.empty() ? nullptr : &r.step_in_dev_va);
    }

    bool hang(cs::LiveStep& s, dw::CollectiveCb& cb, std::string& err) {
        r.mme_attn.clear_list_rows();
        hang_index(s, cb);
        BucketPlan* const plan = cs::plan_of_driver(r, d);
        cs::AttentionStep attn;
        if (dw::mme_attn_on() && card_open && !cs::step_in_tree(plan, d.rows(), in_tree)) {
            attn = cs::hang_attention(s, r, d, arena, plan, in, /*lists_on_host=*/key_index->mi == nullptr);
        }
        if (!cs::send_row_meta(r, plan, attn, in, err)) return false;
        banz::core::head_mark("attn");
        if (!hang_fused(s, err)) return false;
        banz::core::head_mark("fused_plans");
        if (r.steer_card.on() && !steer_step(r, d, arena, in, s, err)) return false;  // ahead of the mixes
        hang_mixes(s);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (!r.committed && skip_prefill_lm_head_on()) cs::hang_head(s, r, d, ask.head);
#else
        if (skip_prefill_lm_head_on()) cs::hang_head(s, r, d, ask.head);
#endif
        expert_sum->halver = sum_halver(r, d);
        expert_sum->halve(cb);
        expert_sum->sum_undrained(s.bufs, key_index->chain_mode, key_index->handled, s.saved, s.wrapped);
        banz::core::head_mark("lm_ar");
        if (main_graph) cs::fuse_tail_prune(s.bufs, StepFacts::kOps.route, r.tail_prune_kern, tail_prune::rule().cumprob, tail_prune::rule().min_topk);
        hang_loop(s);
        banz::core::head_mark("moe");
        hang_expert_sum(s, cb);
        banz::core::head_mark("reduce");
        if (r.feed.hook[0] || r.feed.hook[1]) cs::install_late_hooks(s.own_hooks(), Rank::kFeed, arena, r.feed.hook);
        if (!cs::hang_turned_rows(s, r, d, arena, ask.turned, "step.positions", err)) return false;
        cs::hang_given_rows(s, r, d, arena, ask.given, "step.hc", "embedding_lookup/hc3");
        banz::core::head_mark("rope");
        return true;
    }

    void starts() {
        if (r.roce_ksob.ready()) r.roce_ksob.reset_step_fused_stats();
        bad_values().reset();  // BANZ_CORE_FINITE_GUARD: this step's finding only
        loops.loop.on_bad_layer = finite_finder_hook(r, d, arena);
    }
    void ran(bool ok) {
        if (ok && r.roce_ksob.ready()) r.roce_ksob.log_step_fused_stats_once(d.rows());
    }
    template <class F>
    void each_sum(const F& f) {
        f("idx_allreduce", *key_index);
        f("ffn_allreduce", *expert_sum);
    }
    static bool chain_sums_async() { return dw::roce_ksob_async_on(); }
    void ended() {
        dw::print_last_ar(expert_sum->rx.last_count, r.rank, d.rows());
        r.mme_indexer.end_cand_check_step(r.rank);  // BANZ_DSV41_IDX_CAND_DENSE_CHECK: nothing left uncounted
        r.mme_indexer.say_prebuild(r.rank);         // BANZ_DSV41_IDX_PREBUILD: built and used chain counters
    }
    banz::core::finite::StepLatch& bad_values() { return loops.loop.finite_latch; }

private:
    // Tail pruning goes in front of whatever the compact loop does behind the route, so the loop, its on card placing
    // and the combine all read the pruned picks.
    void hang_tail_prune(cs::LiveStep& s) {
        if (!tail_prune::rule().on() || !main_graph || loops.loop_plan == nullptr) return;
        banz::StepOpHooks& h = s.own_hooks();
        h.after = [this, orig = std::move(h.after)](const banz::OpDispatchRecord& op, std::string* e) {
            if (op.op_name == StepFacts::kOps.route && !prune_picks(op.layer_idx, e)) return false;
            return !orig || orig(op, e);
        };
    }
    // One layer's launch, with a wait on both sides: the router's writes before it, the loop's reads after it.
    bool prune_picks(int32_t layer, std::string* e) {
        const auto it = loops.loop_plan->layers.find(layer);
        if (it == loops.loop_plan->layers.end() || !cs::LayerPart::on(loops.loop_plan->layer_mask, layer)) return true;
        const auto& lp  = it->second;
        auto&       dev = r.card.dev();
        std::vector<::ge::ChainOpSpec> ops(1u);
        ops[0].engine_group = ::ge::kScalGroupTpc;
        ops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
        ops[0].tpc = tail_prune::launch_of(r.tail_prune_kern, lp.topk_ids_va, lp.topk_w_va, lp.top_k, lp.rows, tail_prune::rule());
        return dev.wait_compute_cg(dev.compute_cg_target(), 10000.0, e) &&
               dev.launch_temp_chain_sync(ops, ::banz::core::chain::step_chain_opts(), e, 5000.0);
    }

    // Before every part that prepares chains: a kernel loaded here moves the kernel epoch.
    void hang_index(cs::LiveStep& s, dw::CollectiveCb& cb) {
        key_index.emplace(r, d, arena, s.bufs);
        key_index->plan(in, s.bufs);
        banz::core::head_mark("idx_plans");
        const bool hung = key_index->install(in, s.bufs, active_idx_on(), [this] { return key_index_facts(r, d); }, s.saved,
                                             s.wrapped, cb);
        if (hung && key_index->cut_to != 0u && r.rank == 0u && !r.active_idx.logged_active) {
            r.active_idx.logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 active_idx: trimming indexer scores (max_pos=%d, e.g. %u -> %u slots, "
                         "BANZ_DSV41_ACTIVE_IDX_SLOTS=1)\n",
                         key_index->max_pos, key_index->cut_from, key_index->cut_to);
        }
        banz::core::head_mark("active_idx");
    }
};

// One live step of driver `d`'s plan on `in` with `cb` as its collective. The buffers are the driver's kept ones (built
// once an arena), so a step builds no binder and the executor reuses its bound launches, kept chains and pre-flight
// (LiveStepBuffers::tpc_bind_key). `rope_positions`: rows of a branched draft tree turn by these, the KV and the index
// keep "step.positions". `lm_hint`: BANZ_DSV41_SKIP_PREFILL_LM_HEAD.
inline bool execute_on(Rank& r, dw::RankDriver& d, uint64_t arena, const Inputs& in, dw::CollectiveCb cb,
                       std::string& err, const LmHeadHint* lm_hint = nullptr,
                       const std::vector<int32_t>* rope_positions = nullptr, bool has_tree_meta = false,
                       const std::vector<std::pair<uint32_t, const uint16_t*>>* vision_embeds = nullptr) {
    OwnStep own{{r, d, arena, in, {lm_hint, rope_positions, vision_embeds}, has_tree_meta}};
    return cs::run_live_step(r, d, arena, std::move(cb), own, err);
}

// One live step of the rank's one row plan (execute_on).
inline bool execute(Rank& r, const Inputs& in, dw::CollectiveCb cb, std::string& err,
                    const LmHeadHint* lm_hint = nullptr,
                    const std::vector<int32_t>* rope_positions = nullptr,
                    const std::vector<std::pair<uint32_t, const uint16_t*>>* vision_embeds = nullptr) {
    return execute_on(r, r.driver, r.arena, in, std::move(cb), err, lm_hint, rope_positions, false, vision_embeds);
}

// ---- Batched steps of several rows (step_batch) ----

// Several rows in one launch only under BANZ_DSV41_BATCH_STEP=1; otherwise every row steps alone (step_slot).
inline bool batch_step_on() {
    return ::banz::core::sw::is_one("BANZ_DSV41_BATCH_STEP");
}

// The padded row bucket of one launch of `n` rows: the smallest of banz::kPaddedRowBuckets holding both `n` and the
// scheduler's `padded`; 0 when none does up to `cap` (the rank's max_bucket, a padded row bucket).
// Optional BANZ_DSV41_BUCKETS (e.g. "1,8,32") restricts active buckets to a sorted subset of kPaddedRowBuckets
// so every cached bucket fits simultaneously in hbm_shared with zero SCAL evictions.
inline const std::vector<uint32_t>& allowed_buckets() {
    static const std::vector<uint32_t> vals = cs::named_buckets(std::getenv("BANZ_DSV41_BUCKETS"), banz::kPaddedRowBuckets);
    return vals;
}

inline const std::vector<uint32_t>& named_rows(const Rank&) { return allowed_buckets(); }

// A switch of exact decimal digits from `lo` to `hi`; 0 when unset, empty, out of range or not digits.
inline uint64_t digits_switch(const char* name, uint64_t lo, uint64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return 0u;
    uint64_t val = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (hi - d) / 10u) return 0u;
        val = val * 10u + d;
    }
    return (val >= lo && val <= hi) ? val : 0u;
}

// The values one row of a step's sums carries (hidden_size; setup refuses any other for the direct decode), and the
// wire bytes of such a row as FP32 and as BF16: a byte switch of the sums turns at these row counts.
inline constexpr uint64_t kSumRowValues   = 5120u;
inline constexpr uint64_t kSumRowBytes[2] = {kSumRowValues * 4u, kSumRowValues * 2u};

// A launch row switch of the step: the rows (or sum bytes) where a path turns. `upto`: the path runs up to the value.
struct RowEdgeSwitch {
    const char* name;
    bool        bytes;
    bool        upto;
};

// Every switch whose path a launch picks by its padded rows. A finer rung must sit on the same side of each as the
// bucket it takes rows from, or those rows would run another path than before (same bytes not proven).
inline constexpr RowEdgeSwitch kTightEdgeSwitches[] = {
    {"BANZ_DSV41_MME_ATTN_MIN_ROWS", false, false},          {"BANZ_DSV41_COMPACT_MOE_MIN_ROWS", false, false},
    {"BANZ_DSV41_HC_MIXES_MME_MIN_ROWS", false, false},      {"BANZ_CORE_SHARED_IN_ROUTE_ROWS", false, true},
    {"BANZ_DSV41_ROCE_MIN_BYTES", true, false},              {"BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES", true, false},
    {"BANZ_DSV41_ROCE_SINGLE_LINK_BYTES", true, false},      {"BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES", true, false},
    {"BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES", true, false},   {"BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES", true, false},
    {"BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES", true, true},
};

// The row counts where switch `s` set to `v` turns a path: the first row on the new side. A byte value is taken both
// as "at least" and "more than" at both wire widths, so whichever compare the engine makes is covered.
inline void add_row_edges(const RowEdgeSwitch& s, uint64_t v, std::vector<uint32_t>& out) {
    if (!s.bytes) {
        out.push_back(static_cast<uint32_t>(s.upto ? v + 1u : v));
        return;
    }
    for (const uint64_t rb : kSumRowBytes) {
        out.push_back(static_cast<uint32_t>(std::min<uint64_t>((v + rb - 1u) / rb, 1u << 20u)));
        out.push_back(static_cast<uint32_t>(std::min<uint64_t>(v / rb + 1u, 1u << 20u)));
    }
}

// The row edges of this start's switches. BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS counts unless the split is off (0).
inline constexpr uint64_t kTightBucketEstChainBytes = 16ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kTightBucketMinHeadroomBytes = 64ULL * 1024ULL * 1024ULL;
// Safe cap on extra fine buckets given free hbm_shared bytes.
inline size_t tight_extra_cap_for_hbm(uint64_t hbm_shared_free_bytes,
                                      uint64_t est_bytes_per_bucket = kTightBucketEstChainBytes) noexcept {
    if (hbm_shared_free_bytes <= kTightBucketMinHeadroomBytes || est_bytes_per_bucket == 0ULL) return 0u;
    const uint64_t usable = hbm_shared_free_bytes - kTightBucketMinHeadroomBytes;
    return static_cast<size_t>(std::min<uint64_t>(usable / est_bytes_per_bucket, ::banz::core::tight::kMostExtra));
}

// The chain slab this start sets aside, as init_chain and reserve_chain_slabs read it (BANZ_CHAIN_SLAB_MIB goes over
// BANZ_DSV41_CHAIN_SLAB_MIB, which must be set for any slab); 0: none.
inline uint64_t chain_slab_bytes() noexcept {
    const uint64_t own  = digits_switch("BANZ_DSV41_CHAIN_SLAB_MIB", 1u, 2048u);
    const uint64_t over = digits_switch("BANZ_CHAIN_SLAB_MIB", 1u, 2048u);
    return (own == 0u || over == 0u ? own : over) << 20u;
}

// The finer buckets that fit the slab beside the decode buckets of `base`, whose chains stay on the card (hbm_slab); a
// larger bucket gives its room back and takes none here. Without a slab: as many as the ladder has.
inline size_t tight_extra_cap(std::span<const uint32_t> base, uint64_t slab_bytes) {
    if (slab_bytes == 0u) return ::banz::core::tight::kMostExtra;
    const auto     hot  = std::count_if(base.begin(), base.end(), ::banz::core::hbm_slab::is_hot);
    const uint64_t held = static_cast<uint64_t>(hot) * kTightBucketEstChainBytes;
    return tight_extra_cap_for_hbm(slab_bytes - std::min(slab_bytes, held));
}
inline std::vector<uint32_t> tight_row_edges() {
    std::vector<uint32_t> edges;
    for (const RowEdgeSwitch& s : kTightEdgeSwitches) {
        const uint64_t v = digits_switch(s.name, 1u, s.bytes ? (1ull << 40u) : 4096u);
        if (v != 0u) add_row_edges(s, v, edges);
    }
    const char* split = std::getenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN");
    if (split == nullptr || std::strcmp(split, "0") != 0) {
        const uint64_t v = digits_switch("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS", 1u, 4096u);
        if (v != 0u) edges.push_back(static_cast<uint32_t>(v));
    }
    return edges;
}

// Whether a launch of `rung` rows and one of `today` rows (rung < today) sit on two sides of some edge.
inline bool crosses_edge(const std::vector<uint32_t>& edges, uint32_t rung, uint32_t today) noexcept {
    return std::any_of(edges.begin(), edges.end(), [&](uint32_t e) { return rung < e && e <= today; });
}

// Builds tight step buckets respecting the direct-decode guard and every row edge in `edges` (tight_row_edges).
inline std::vector<uint32_t> tight_buckets_for(const std::vector<uint32_t>& edges,
                                               size_t max_extra = ::banz::core::tight::kMostExtra) {
    const uint32_t most   = dw::direct_decode_on() ? dw::direct_decode_max_rows() : 0u;
    const auto     direct = [most](uint32_t rows) { return most > 0u && dw::is_direct_decode_bucket(rows, most); };
    return ::banz::core::tight::ladder(cs::row_buckets(allowed_buckets()), max_extra,
                                       [&](uint32_t today, uint32_t rung) {
                                           if (crosses_edge(edges, rung, today)) return false;
                                           return !direct(today) || direct(rung);
                                       });
}

// BANZ_CORE_TIGHT_STEP_BUCKETS=1: those buckets with a few finer ones between. A bucket the direct decode runs keeps the
// rows a finer one would take off it, unless the direct decode runs that one too. A finer rung that would put its rows
// on the other side of a row switch than their bucket today (matrix attention, split expert sum, compact experts, the
// sums' wire byte limits) is left out, so every launch keeps its path and only its padding shrinks. The chain slab caps
// how many there are (tight_extra_cap).
inline const std::vector<uint32_t>& tight_buckets() {
    static const std::vector<uint32_t> vals =
        tight_buckets_for(tight_row_edges(), tight_extra_cap(cs::row_buckets(allowed_buckets()), chain_slab_bytes()));
    return vals;
}

inline const std::vector<uint32_t>& tight_rows(const Rank&) { return tight_buckets(); }

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
// The largest bucket a check of the sidecar runs at (hbm_slab): 9 rows a chat, for the chats the port takes
// (BANZ_CORE_DSPINE2_MAX_CHATS, 8 to 16, 8 when unset) and the slots there are. 0 without the sidecar.
inline uint32_t check_rows_most(uint64_t set_chats, uint32_t slots, std::span<const uint32_t> sizes, uint32_t max_bucket) {
    const uint64_t rows = 9u * std::min<uint64_t>(set_chats == 0u ? 8u : set_chats, slots);
    uint32_t       most = 0u;
    for (const uint32_t b : sizes) {
        if (b <= max_bucket && (most < rows || most == 0u)) most = b;
    }
    return most;
}
inline uint32_t check_most_rows(const Rank& r) {
    if (!dspine2_host::replaces_mtp() || r.cfg == nullptr) return 0u;
    static const uint64_t set = digits_switch("BANZ_CORE_DSPINE2_MAX_CHATS", 8u, 16u);
    return check_rows_most(set, r.cfg->max_slots, cs::launch_sizes(r), r.max_bucket);
}
#endif

inline std::span<const uint32_t> row_buckets() {
    return ::banz::core::tight::on() ? std::span<const uint32_t>(tight_buckets()) : cs::row_buckets(allowed_buckets());
}

inline uint32_t bucket_for(size_t n, uint32_t padded, uint32_t cap = banz::kPaddedRowBuckets.back()) {
    return cs::bucket_for(row_buckets(), n, padded, cap);
}

// The launch rules (core/session/launch_rows.hpp) with this model's window and the buckets the environment allows.
inline ChunkLimits chunk_limits(const dw::StepViews& v, uint32_t chunk, uint32_t launch = kMaxPrefillChunk) {
    return cs::chunk_limits(v, chunk, launch, kWindow);
}

inline std::vector<Launch> launches(const BatchRow* rows, const std::vector<size_t>& batched, uint32_t padded,
                                    const ChunkLimits& l) {
    return cs::launches(rows, batched, padded, l, row_buckets());
}

// The largest bucket plan_buckets plans for `max_rows` decode rows (cs::top_bucket).
inline uint32_t top_bucket(uint32_t max_rows, uint32_t chunk, uint32_t max_bucket) {
    return cs::top_bucket(row_buckets(), max_rows, chunk, max_bucket);
}

// What the core's bucket plans (core/session/bucket_plans.hpp) ask this rank for.
inline auto serving_path(Rank& r) { return dw::fast_path_from_env(ct::host_copy(r.card)); }

inline bool shares_arena(const Rank&) {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_SHARED_BUCKET_ARENA");
    return on;
}

inline const char* bucket_note(const Rank& r, const dw::DriverOptions& o) {
    if (r.kernels != Kernels::Hybrid) return "";
    return o.kernel_mode == dw::KernelMode::Rgemv ? ", rgemv experts" : ", unpack_sram experts";
}

inline void warm_rank(Rank& r, uint32_t top);

inline void warm_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena);

inline bool plans_ok(Rank& r, std::string& err) { return slut_lu_rank_ok(r, err); }

inline void buckets_planned(Rank& r) { dw::boot_kernels::late_load::watch(r.card.dev().module_id()); }

// VmoeCache's hot experts lent to CompactMoeCache (0 duplicate HBM).
inline dw::ExternalHotFp8Provider make_vmoe_hot_fp8_provider(dw::VmoeCache& vmoe) noexcept {
    return cs::lend_hot_experts<dw::RankDriver, dw::ExternalHotFp8Provider, dw::ExternalHotFp8LayerView, dw::HotFp8ExpertSlot>(vmoe);
}

// Every optional kernel once a rank before anything is planned (cs::prewarm_kernels).
inline void prewarm_rank_kernels(Rank& r, uint32_t top_rows) {
    cs::WarmParts on;
    on.key_index   = dw::mme_idx_on();
    on.attention   = dw::mme_attn_on();
    on.key_prep    = dw::kv_prep_fused_on();
    on.shared_mid  = dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready;
    on.shared_rows = dw::kSharedMidPreallocRows;
    on.loop        = dw::compact_moe_mme_on();
    on.loop_fp8    = dw::fp8_moe_mme_on();
    on.linear      = dw::a2_sram_unpack_on();
    on.swizzled    = !on.linear && dw::fast5_swz_on() && !dw::fast5_swz_ep4_only_on();
    on.few         = dw::vmoe_on();
    on.lends       = !dw::cm_slut_lu_on();  // VMoE's hot slots are natural order: never borrowed under BANZ_DSV41_CM_SLUT_LU=1
    on.drafter     = mtp_compact_moe_on();
    cs::prewarm_kernels(r, top_rows, on, make_vmoe_hot_fp8_provider);
}

// After the warm-up: with second expert copies a card without its hot expert slots refuses the start, for they are worth
// more than the copies that took their room. True without copies.
inline bool hot_slots_kept(const Rank& r, std::string& err) {
    if (r.guests == nullptr) return true;
    const std::string why = r.compact_moe.hot_fp8_cache.slot_missing();
    return why.empty() || (err = "BANZ_CORE_HOLDER_LIST: rank " + std::to_string(r.rank) + " has no hot expert slots beside the second "
                                 "expert copies (" + why + "); use a shorter list or a smaller BANZ_CORE_HOT_SCRATCH_MIB", false);
}

inline void warm_rank(Rank& r, uint32_t top) {
    prewarm_rank_kernels(r, top);
    // BANZ_DSV41_BOOT_KERNELS=1, and the first use sets at 2.
    cs::load_boot_kernels(r, dw::compact_moe_mme_on(), mtp_compact_moe_on(), dw::mme_indexer_on(), banz::core::card_attn_on() && dw::mme_attn_on());
}

inline bool ensure_direct_decode_paged_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena,
                                              std::string* err = nullptr);

// One planned bucket's matrix templates and plan indices at the start (cs::warm_planned_bucket).
inline void warm_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena) {
    cs::BucketWarm on;
    on.dense      = dw::dense_fp8_on();
    on.dual       = dw::dual_mme_on();
    on.mixes      = dw::hc_mixes_mme_on();
    on.mixes_rows = dw::hc_mixes_mme_min_rows();
    on.head       = skip_prefill_lm_head_on();
    on.key_index  = dw::mme_idx_on();
    on.attention  = dw::mme_attn_on();
    on.key_prep   = dw::kv_prep_fused_on();
    cs::warm_planned_bucket(r, rows, d, arena, on, [&](std::string* err) { return ensure_direct_decode_paged_bucket(r, rows, d, arena, err); });
}

// Step inputs a kernel reads with the row fastest, F32 {rows, values}: step.ffn_pre, the first layer's attention
// collapse pre mix (banz_dsv4_hc_norm_q32_bf16 binds pre {R, 4}: value c of row j at j + R * c). Merged row after
// row, launch row 0 read {1, 1, 1, 1} and every other row zeros, so batched rows past the first ran layer 0 on a zero
// stream and wrote zero keys.
inline bool row_fastest(const std::string& name) {
    return name == "step.ffn_pre";
}

inline bool merge_rows(const std::vector<Inputs>& per_row, const act::ActivationPlan& plan, Inputs& in,
                       std::string& err) {
    return cs::merge_rows(per_row, plan, row_fastest, in, err);
}

// The launch's step inputs: each real row's (step_inputs on its slot, so its n-gram history moves as a one row step
// moves it, rows of one slot in order), each padding row's (padding_row), merged for the bucket's plan.
inline bool feed_shared_on(const Rank&) {
    return ::banz::core::sw::not_starts_zero("BANZ_DSV41_SHARED_ENGRAM");
}

inline bool late_copies_on(const Rank&) noexcept {
    static const bool on = ::banz::core::sw::not_zero("BANZ_DSV41_ENGRAM_ASYNC_H2D");
    return on;
}

inline uint32_t feed_threads(const Rank&) {
    if (const char* v = std::getenv("BANZ_DSV41_ENGRAM_THREADS")) {
        const unsigned long n = std::strtoul(v, nullptr, 10);
        return n == 0ul ? 1u : uint32_t(std::min<unsigned long>(n, 32ul));
    }
    return 4u;
}

// What the core's input builder (core/session/row_inputs.hpp) asks this rank for.
inline const dw::EngramHost* row_table(const Rank& r) { return r.cfg == nullptr ? nullptr : r.cfg->engram; }

inline bool one_row(Rank& r, const BatchRow& w, Inputs& in, std::string& err) {
    return step_inputs(r, w.position, w.token, in, err, w.slot_id);
}

inline bool finish_rows(const Rank& r, std::vector<Inputs>& per_row, size_t n, const act::ActivationPlan& plan, Inputs& in,
                        std::string& err) {
    for (size_t j = n; j < per_row.size(); ++j) per_row[j] = padding_row(per_row.front(), slots_of(r));
    return merge_rows(per_row, plan, in, err);
}

// ---- Direct-SCAL Decode Boundary Hook Helpers (`BANZ_DSV41_DIRECT_DECODE=1`) ----

namespace dh = ::banz::core::direct::hooks;

inline bool dd_hook_stage_enabled() noexcept {
    static const bool stage_on = ::banz::core::sw::not_zero("BANZ_DSV41_DIRECT_DECODE_HOOK_STAGE");
    return stage_on;
}

// The kept hook chains (core/session/staged_chains.hpp) of this rank's direct step.
using DdDirectHookKey = cs::HookKey;

// One hook chain: the kept image of `key`, else what `build(ops, last_group, err)` lists, kept under it.
template <class Build>
inline bool dd_run_hook(Rank& r, const DdDirectHookKey& key, bool async, Build&& build, std::string* err) {
    const auto on = [&](auto& dev, auto&& make) {
        return cs::run_hook_chain(dev, r.direct_decode_live.hook_chains, dd_hook_stage_enabled(), r.rank, key, async, make, err);
    };
    return r.flat.holding() ? on(r.flat.card(), r.flat.card().ahead_of(build)) : on(r.card.dev(), build);
}

// The hooks the whole step's chain is built for on this rank.
inline dw::DirectDecodeSingleChainArBinding dd_whole_chain_hooks(const Rank& r) {
    dw::DirectDecodeSingleChainArBinding b{};
    b.has_engram        = true;
    b.has_kv_sources    = true;
    b.has_index_sources = r.cfg->indexer;
    b.has_target_taps   = dw::dd_single_chain_plans_target_taps(
        static_cast<bool>(r.tap_sink) || (draft_behind::any_on() && r.cfg->mtp), r.rank == 0u && r.cfg->mtp, r.direct_decode.config());
    return b;
}

// The bucket's lists as the core's host side (core/session/host_key_lists.hpp) counts them.
inline cs::KeyListShape dd_key_list_shape(const dw::DirectDecodeBucketState& bs) {
    return {bs.rows, bs.mme_attn_plan.shape.keys_per_row, bs.mme_attn_ondev_keylist, bs.mme_attn_keylist_mode == dw::kDdKvKeylistModeDense};
}

// Fail-closed pre-check before launching `try_step`: verifies host metadata buffers are present and every
// active row's key count on every sink layer fits inside the bucket's planned `keys_per_row`.
inline bool dd_check_mme_attn_step_fits(const Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs,
                                        const int32_t* row_slots) noexcept {
    return meta_slab_on() && row_slots != nullptr && r.cfg != nullptr && r.cfg->split && cs::key_lists_fit(bp, dd_key_list_shape(bs), kSeqMetaBytes);
}

inline bool dd_stage_mme_attn_key_lists(Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs,
                                        uint32_t layer_id, const int32_t* row_slots, std::string* err) {
    const auto& ws = r.direct_decode.workspace();
    return r.direct_decode_live.host_key_lists.stage<dw::DdMmeAttnKeyLists>(
        r, bp, dd_key_list_shape(bs), {ws.dd_mme_attn_pb_va, ws.dd_mme_attn_sl_va, ws.dd_mme_attn_mask_va}, layer_id, row_slots, err);
}

inline bool dd_is_kv_idx_hook_op(std::string_view name) noexcept {
    return name == "csa_wkv_r1" || name == "csa_wkv" || name == "csa_wgate" || name == "csa_pool" ||
           name == "csa_norm" || name == "idx_wk" || name == "idx_k_norm" || name == "idx_k_rope" ||
           name == "idx_k_fp4" || name == "idx_k_write" || name == "csa_kv_rope" || name == "csa_kv_fp4" ||
           name == "csa_kv_write" || cs::is_search_op(name);
}

// The EP4 overflow latch after a direct decode step (banz/core/direct/overflow_latch.hpp): true when the step stands; false
// with `err` empty reruns it on execute_on (an overflow, a plain failed read, or an abort of the rank mesh with no
// reason on some rank: every chain finished, and the ranks clear that abort together); false with `err` set stops every
// rank (a failed chain wait or a poisoned card on some rank, or an abort that could not be cleared: that chain may still
// write the cards, so no rank runs again; the crew stops and the server restarts the runner).
inline bool dd_ep4_latch_gate(Rank& r, uint32_t R, bool use_async_hooks, std::string& err) {
    const uint64_t            latch_va = r.direct_decode_live.ep4_pp_overflow_flag_va;
    const dw::LatchVerdict latch    = dw::latch_verdict(
        use_async_hooks,
        [&r](std::string* e) { return r.card.dev().wait_chain(e, r.direct_decode.config().chain_timeout_ms); },
        [&r, latch_va](int32_t* word, std::string* e) {
            const ::banz::core::pipe::trace::Span d2h(cs::host_trace_of(r), ::banz::core::pipe::trace::kD2h);
            return r.card.get(latch_va, word, sizeof(*word), *e);
        },
        [&r]() { return r.card.dev().poisoned(); });
    if (!latch.ok()) std::fputs(dw::latch_warn_line(latch, r.rank).c_str(), stderr);
    const auto               mesh = cs::rank_mesh_of(r.cfg, r.cfg == nullptr ? 0u : r.cfg->world);
    const dw::LatchAction act  = dw::latch_gate(latch, r.rank, mesh.get(), &err);
    if (act == dw::LatchAction::kProceed) return true;
    if (act == dw::LatchAction::kStop) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return false;
    }
    // Rerun: always clear the sticky latch so later steps stay on the fast primary k_sram; promote to the wider
    // fallback k_sram tier only when opted in (BANZ_DSV41_DD_EP4_PP_FALLBACK_LATCH=1).
    const int32_t zero_ovf = 0;
    std::string   zerr;
    (void)r.card.put(latch_va, &zero_ovf, sizeof(zero_ovf), zerr);
    if (dw::dd_env_flag("BANZ_DSV41_DD_EP4_PP_FALLBACK_LATCH", false) && r.direct_decode_live.ep4_pp_fb_on &&
        !r.direct_decode.ep4_pingpong_using_fallback(R)) {
        if (r.direct_decode.promote_ep4_pingpong_to_fallback(R) && r.rank == 0u) {
            std::fprintf(stderr, "[INFO] ep4_pingpong promoted bucket R=%u to fallback k_sram tier after spike\n", R);
        }
    }
    return false;
}

// The rank's card side of the Direct Decode score hook (cs::index_score_card).
inline dw::DdIdxCard dd_idx_card(Rank& r, BucketPlan& bp, const dw::DirectDecodeBucketState& bs) {
    return cs::index_score_card<dw::DdIdxCard>(r, bp, bs, "banz_idx_pick_bf16", [&bp](const auto& state, uint64_t base, uint64_t tile) {
        return dw::dd_idx_live_regions(state, base, {{bp.driver.slots()[0], tile}, {bp.driver.slots()[1], tile}});
    });
}

// Check mode after phase 1 of a layer the matrix score took (BANZ_DECODE_IDX_MME_CHECK=1, card sessions only): the
// scores against today's TPC scores read back, and the q and key spread count of the bound idx_score.
inline bool dd_idx_check_layer(Rank& r, dw::DdIdxHook& h, const dw::DdIdxCard& c, uint32_t rows, uint32_t li,
                               uint32_t slots, std::string* e) {
    if (!banz::idx_score_mme_check_on()) return true;
    dw::dd_idx_verify(h, c, rows, li, slots);
    const auto it = h.layers.find({rows, li, slots});
    return it == h.layers.end() || banz::idx_mme_check_launch(r.card.dev(), r.rank, li, it->second.tpc,
                                                              &tpc_tensor_va, e);
}

// Phase 3 pick hook: at a bound select (post_recs[oi]) followed by its emit, the pick ops in place of both (true; the
// caller skips the emit), else false and today's two launches stay.
inline bool dd_take_pick(Rank& r, BucketPlan& bp, const banz::LiveStepBuffers& bufs,
                         const std::vector<const banz::OpDispatchRecord*>& post_recs, size_t oi, uint32_t li,
                         const ::ge::TpcLaunchParams& sel, const dw::DdIdxCard& card,
                         std::vector<::ge::ChainOpSpec>& chain_ops, uint8_t& last_group) {
    const banz::OpDispatchRecord& op = *post_recs[oi];
    const char* emit_name = op.op_name == "idx_select" ? "idx_emit" : op.op_name == "idx_cand_select" ? "idx_cand_emit" : "";
    if (emit_name[0] == '\0' || oi + 1u >= post_recs.size() || post_recs[oi + 1u]->op_name != emit_name ||
        post_recs[oi + 1u]->op_kind != banz::StepOpKind::TPC) {
        return false;
    }
    ::ge::TpcLaunchParams          emit{};
    std::vector<::ge::ChainOpSpec> ops;
    if (!cs::bind_tpc_op(bp.driver, bufs, *post_recs[oi + 1u], emit, nullptr) ||
        !dw::dd_pick_ops(r.dd_idx, card, li, sel, emit, ops)) {
        return false;
    }
    for (::ge::ChainOpSpec& o : ops) chain_ops.push_back(std::move(o));
    last_group = chain_ops.back().engine_group;
    return true;
}

// The parts DeepSeek gives the core's key index of a chain step (core/session/chain_index.hpp): its first projection reads
// the query rows the attention left in SRAM, moved row positions, and the matrix score or pick in place of a launch.
struct DdIndexParts {
    using Ops = std::vector<::ge::ChainOpSpec>;
    using Rec = banz::OpDispatchRecord;
    Rank&                              r;
    BucketPlan&                        bp;
    const banz::LiveStepBuffers&       bufs;
    const dw::DirectDecodeBucketState& bs;
    uint32_t                           rows;
    bool                               moved_positions;
    dw::DdIdxCard                      score_card{}, pick_card{};
    uint64_t                           score_sig = 0ULL;

    DdDirectHookKey key(bool after, uint32_t li, uint32_t slots, bool searched) const {
        if (after) return {bufs.tpc_bind_key, ::banz::core::key_search::list_form(), rows, li, slots, static_cast<uint8_t>(cs::DirectHook::kKvPost), 0u};
        const uint8_t flags = static_cast<uint8_t>((searched ? 0u : 1u) | (moved_positions ? 2u : 0u));
        return {bufs.tpc_bind_key, bs.attn_sram.qr_fp8, rows, li, slots, static_cast<uint8_t>(cs::DirectHook::kKvPre), flags};
    }
    template <class Build>
    bool run(const DdDirectHookKey& k, bool async, Build&& build, std::string* err) {
        return dd_run_hook(r, k, async, std::forward<Build>(build), err);
    }
    decltype(Rank::tap_wb)& wide() { return r.tap_wb; }

    void begin(uint32_t li, const cs::ScoreSlots& at, bool searched, DdDirectHookKey& k) {
        if (!dw::dd_idx_on() || !searched || at.va == 0ULL) return;
        score_card = dd_idx_card(r, bp, bs);
        score_sig  = dw::dd_idx_prepare(r.dd_idx, score_card, rows, li, at.slots);
        k.idx_sig  = score_sig;
    }

    bool append(const Rec& op, uint32_t li, const cs::ScoreSlots& at, Ops& ops, uint8_t& last_group, DdDirectHookKey& k, std::string* e) {
        if (op.op_name == "idx_wq_b") {
            uint64_t a_va = 0ULL, c_va = 0ULL;
            if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(op, a_va, c_va, e)) return false;
            // Reuse SRAM-resident `qr_fp8` + `qr_s` emitted by `attn_glue_bf16` Mode 0!
            return cs::append_dense_fp8_op(r, op, rows, bs.attn_sram.qr_fp8, c_va, bs.attn_sram.qr_fp8, bs.attn_sram.qr_s,
                                           ::ge::MmeMemorySpace::SRAM, dw::dual_mme_on(), /*skip_input_quant=*/true, ops, last_group, e);
        }
        if (op.op_kind == banz::StepOpKind::MME) return cs::append_mme_op(r.direct_decode_live.aux_bf16_tmpls, bufs, op, ops, last_group, e);
        if (op.op_kind != banz::StepOpKind::TPC) return true;
        ::ge::TpcLaunchParams tp{};
        if (!cs::bind_tpc_op(bp.driver, bufs, op, tp, e)) return false;
        if (moved_positions && op.tpc_kernel_name == "rope_tail_bf16" && tp.tensors.size() >= 2u) {
            dd_set_tensor_va(tp.tensors[1], r.direct_decode.workspace().rope_pos_va);
        }
        if (op.op_name == "idx_score") {
            if (!cs::cut_to_slots(at, rows, /*select=*/false, tp, e)) return false;
            Ops      score;
            uint64_t sig = 0ULL;
            if (dw::dd_idx_on() && score_card.put && dw::dd_idx_score_ops(r.dd_idx, score_card, rows, li, tp, score_sig, score, sig)) {
                for (::ge::ChainOpSpec& o : score) ops.push_back(std::move(o));
                last_group = ops.back().engine_group;
                k.idx_sig  = sig;
                return true;
            }
        }
        cs::append_tpc_op(ops, last_group, std::move(tp));
        return true;
    }

    bool scored(uint32_t li, const cs::ScoreSlots& at, const DdDirectHookKey& k, std::string* e) {
        return k.idx_sig == 0ULL || !score_card.put || dd_idx_check_layer(r, r.dd_idx, score_card, rows, li, at.slots, e);
    }

    bool append_after(const std::vector<const Rec*>& recs, size_t& i, uint32_t li, const cs::ScoreSlots& at, Ops& ops, uint8_t& last_group, std::string* e) {
        const Rec&            op = *recs[i];
        ::ge::TpcLaunchParams tp{};
        if (!cs::bind_tpc_op(bp.driver, bufs, op, tp, e)) return false;
        const bool select = op.op_name == "idx_cand_select" || op.op_name == "idx_select";
        if (select && !cs::cut_to_slots(at, rows, /*select=*/true, tp, e)) return false;
        if (dw::dd_pick_on() && !pick_card.put) pick_card = dd_idx_card(r, bp, bs);
        if (pick_card.put && dd_take_pick(r, bp, bufs, recs, i, li, tp, pick_card, ops, last_group)) {
            ++i;  // the emit went into the pick
            return true;
        }
        cs::append_tpc_op(ops, last_group, std::move(tp));
        return true;
    }
    void listed(const std::vector<const Rec*>& recs) {
        if (!dw::dd_pick_on()) cs::note_list_emits(r, recs, rows);  // the pick has no emit launch
    }
};

inline bool prof_step_on() {
    static const bool on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// This model's facts for a direct decode step (core/session/session_direct_step.hpp).
struct DirectStepFacts {
    using Parts = DdIndexParts;
    static constexpr cs::DirectHookNames kNames{"embedding_lookup/hc", "step.hc", "final_norm", "lm_head_sram_shortlist", "engram_wkv", "engram_gate"};
    static constexpr uint32_t            kWorld          = dw::kDirectDecodeWorldSize;
    static constexpr uint32_t            kPingPongRows   = dw::kEp4PingPongMaxRows;
    static constexpr uint32_t            kScratchColumns = 6144u;
    static constexpr const char*         kTag            = "dsv41";
    static constexpr const char*         kPagedKernel    = "mla_dsa_attn_decode_sink_bf16";
    static constexpr const char*         kIndexWeight    = "idx_wq_b";
    static constexpr const char*         kRowWriteKernel = ::ge::kDsv41KvWriteKernel;

    static bool dual_mme() { return dw::dual_mme_on(); }
    static bool keeps_chains() { return dd_hook_stage_enabled(); }
    static bool prunes_head() { return skip_prefill_lm_head_on(); }
    static bool cuts_index() { return active_idx_on(); }
    static bool step_times() { return prof_step_on(); }
    static bool skips_short_lists() {  // BANZ_DSV41_DD_SHORT_IDX_SKIP, default 1
        static const bool on = dw::dd_env_flag("BANZ_DSV41_DD_SHORT_IDX_SKIP", true);
        return on;
    }
    static bool is_key_source_op(std::string_view name) { return dd_is_kv_idx_hook_op(name); }
    static auto whole_chain_hooks(const Rank& r) { return dd_whole_chain_hooks(r); }
    static std::vector<uint16_t> picture_rows(const uint16_t* values, uint32_t hidden, uint32_t streams) {
        return banz::dsv41::vision_cpu::hc_payload(values, 1u, hidden, streams);
    }
    static bool lists_fit(const Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs, const int32_t* row_slots) {
        const bool fit = dd_check_mme_attn_step_fits(r, bp, bs, row_slots);
        static const bool probe = ::banz::core::sw::is_one("BANZ_DSV41_DD_SHORT_MLA_PROBE");
        if (probe) {
            // Capacity alone cannot certify masks, unique keys or the emitted device plan.
            const auto keys = bs.mme_attn_plan.shape.keys_per_row;
            const bool candidate = fit && bs.rows > 0u && bs.rows <= kPingPongRows &&
                keys > 0u && keys <= 128u && !bs.mme_attn_ondev_keylist &&
                bs.mme_attn_keylist_mode == dw::kDdKvKeylistModeDense;
            std::fprintf(stderr, "[SHORT_MLA] rank=%u rows=%u capacity=%u fit=%d host_candidate=%d\n",
                         unsigned(r.rank), unsigned(bs.rows), unsigned(keys), int(fit), int(candidate));
        }
        return fit;
    }
    static bool stage_key_lists(Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs, uint32_t li, const int32_t* row_slots,
                                std::string* err) {
        return dd_stage_mme_attn_key_lists(r, bp, bs, li, row_slots, err);
    }
    static void note_rows(Rank& r, const Inputs& in, const Launch& l, const int32_t* row_slots) {
        if (!dw::dd_idx_on()) return;
        const auto pit    = in.find("step.positions");
        const bool pos_ok = pit != in.end() && pit->second.size() >= size_t(l.bucket) * sizeof(int32_t);
        dw::dd_idx_note_step(r.dd_idx, pos_ok ? reinterpret_cast<const int32_t*>(pit->second.data()) : nullptr,
                             row_slots, l.bucket, dw::dd_idx_max_rows(), r.rank);
    }
    // Behind a step whose experts ran as a ping pong: the overflow latch, then the counters under check.
    static bool experts_ran(Rank& r, uint32_t R, const dw::DirectDecodeStepStats& stats, const Launch& l, bool use_async_hooks, std::string& err) {
        if (stats.ep4_pp_layers > 0u) {
            if (r.direct_decode_live.ep4_pp_overflow_flag_va != 0ULL) {
                if (!dd_ep4_latch_gate(r, R, use_async_hooks, err)) return false;
                if (r.direct_decode_live.ep4_counts.check && !r.direct_decode.ep4_pingpong_using_fallback(R)) {
                    const auto& c = r.direct_decode_live.ep4_counts;
                    const auto prior = c.steps_checked;
                    cs::check_ep4_stage_counts(r);  // BANZ_DSV41_STAGE_COUNTS_CHECK: primary tier steps only
                    if (dw::ep4_join6_skew_probe()) {
                        // Re-read the last pack only after the latch and the normal row check.
                        // Reject the sample locally, never change one rank's replay decision.
                        int32_t hits[64u * 36u]{};
                        std::string read_err;
                        const bool ok = c.on && prior < c.steps_checked && c.steps_checked == prior + 1u && c.steps_bad == 0u &&
                            R > 0u && R <= 6u && r.rank < 4u && c.layout.slots == 40u &&
                            stats.ep4_pp_layers == 40u && c.k_sram >= 8u && c.k_sram <= 36u && c.k_sram % 2u == 0u &&
                            c.exp_cnt_va != 0u && r.card.get(c.exp_cnt_va, hits, 64u * c.k_sram * sizeof(*hits), read_err);
                        const uint32_t n = ok ? ::banz::core::active_from_hits(hits, c.k_sram, 64u) : 37u;
                        if (ok && n <= c.k_sram && n <= 6u * R) {
                            std::fprintf(stderr, "[JOIN6_SKEW] rank=%u checked=%llu rows=%u layer=39 slots=%u "
                                         "active=%u w13=%u w2=%u odd=%u\n", unsigned(r.rank),
                                         static_cast<unsigned long long>(c.steps_checked), R, c.k_sram,
                                         n, n, (n + 1u) / 2u, n % 2u);
                        } else {
                            std::fprintf(stderr, "[JOIN6_SKEW] rank=%u invalid=1\n", unsigned(r.rank));
                        }
                    }
                }
            }
            if (!r.direct_decode_live.ep4_pp_logged) {
                r.direct_decode_live.ep4_pp_logged = true;
                if (r.rank == 0u) {
                    std::fprintf(stderr, "[DIRECT] ep4_pingpong=on rows=%u active=%zu layers=%u route_reads=%u\n",
                                 R, l.at.size(), stats.ep4_pp_layers, stats.route_reads);
                }
            }
        }
        return true;
    }
};

inline bool ensure_direct_decode_paged_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena, std::string* err) {
    if (!r.flat.live()) return cs::ensure_paged_bucket<DirectStepFacts>(r, rows, d, arena, err);
    auto held = r.flat.view(r);
    return cs::ensure_paged_bucket<DirectStepFacts>(held, rows, d, arena, err);
}

// The disabled specialization retains the original host hook and engine walk.
struct ShortMlaFacts : DirectStepFacts {
    using ShortMla = cs::DdShortMlaDispatch;
    static bool stage_key_lists(Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs,
                                uint32_t li, const int32_t* slots, std::string* err) {
        if (!r.short_mla) return DirectStepFacts::stage_key_lists(r, bp, bs, li, slots, err);
        return r.short_mla->stage(r, bp, bs, li, slots, dd_key_list_shape(bs), err);
    }
};

// One launch through Direct Decode (`BANZ_DSV41_DIRECT_DECODE=1`, cs::try_direct_step): false with an empty `err` leaves it
// to execute_on (an unsupported bucket, tree or draft request, an unattached bucket), false with one stops the step.
inline bool try_step_launch_direct_decode(Rank& r, BucketPlan& bp, const Inputs& in, const BatchRow* rows,
                                          const Launch& l, const LmHeadHint* lm_hint, bool has_tree_meta,
                                          bool has_custom_rope_pos, const std::vector<int32_t>* rope_positions,
                                          std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // DSpine2 reads the taps of layers 21, 37, 38 and 39 on every rank. This path copies taps on rank 0 only and takes the
    // tapped layers for neighbours, so the drafter would read an earlier step's rows. The planned step writes them all.
    if (r.committed) return false;
#endif
    static const bool short_mla = dw::dd_short_mla_enabled() && !dw::kv_quant_on();
    if (short_mla && l.bucket == 6u)
        return cs::try_direct_step<ShortMlaFacts>(r, bp, in, rows, l, lm_hint, has_tree_meta, has_custom_rope_pos, rope_positions, err);
    const auto run = [&](auto& rank) {
        return cs::try_direct_step<DirectStepFacts>(rank, bp, in, rows, l, lm_hint, has_tree_meta, has_custom_rope_pos, rope_positions, err);
    };
    // The check of the key index scores reads the card between two chains of the step.
    return !banz::idx_score_mme_check_on() && r.flat.takes(l.bucket) ? r.flat.step(r, l.bucket, err, run) : run(r);
}

// Invoke at proposal time, before building physical batch rows or writing
// any live slot. A disabled result goes to the existing linear verifier.
template<class Port>
inline ::banz::core::drafts::direct_chain::Result verify_direct_chain(
        const ::banz::core::drafts::DraftTree& proposal,
        ::banz::core::drafts::direct_chain::Options opts, Port& port) {
    namespace dc = ::banz::core::drafts::direct_chain;
    if (!opts.allow_branches) return {dc::Status::disabled};
    auto tree = ::banz::core::drafts::direct_chain_plan(proposal);
    if (!tree) return {dc::Status::invalid};
    return dc::run(*tree, opts, port.live(),
        [&](const auto& parent) { return port.fork(parent); },
        [&](auto& view, dc::Row row, int32_t& next) {
            return cs::append_private_direct(port, view, row, next);
        },
        [&](const auto& view, const dc::Result& path) { return port.ready(view, path); });
}

// ---- DSpark / MTP verify: the rollback seam and the hidden tap read (Config::mtp) ----
//
// A verify launch feeds a slot's anchor and `depth` drafts at consecutive positions p .. p + depth (a prefill piece,
// exact as any chunk) and keeps rows p .. p + accepted. The rejected rows wrote card state the kept sequence must
// never read:
//   window ring  row q mod ring of position q (mla_dsa_attn_decode_sink_bf16) overwrote position q - ring, which a
//                later step reads only while q - ring >= c - window + 2 (c the last kept position): never when
//                depth <= ring - window + 1 (ChunkLimits::ring_room);
//   tails        one row a position, row q mod S, overwrote position q - S, read only while it is a member of the
//                incomplete group at c + 1 (q - S >= c + 2 - ratio): never when depth <= S - ratio + 1 (tail_room);
//   compressed   a group a rejected row completed is written again, from kept rows, when the kept sequence
//   rows, keys   completes it; no step reads a group before it completes;
//   n-gram       host state, moved back by rollback_slot.
// So a slot takes back a verify of at most max_verify_depth drafts with no card write.

// What the core's launch and step flow (core/session/launch_steps.hpp) asks this rank for.
inline bool steps_batched(const Rank&) { return batch_step_on(); }

inline bool step_timed(const Rank&) { return prof_step_on(); }

inline bool prunes_head(const Rank&) noexcept { return skip_prefill_lm_head_on(); }

// The matrix attention reads the host slab from 256 rows on: the copy to the card is left out.
inline bool reads_host_meta(const Rank& r, uint32_t rows) {
    return dw::mme_attn_on() && rows >= 256u && r.cfg != nullptr && r.cfg->indexer;
}

inline dw::TraceRows trace_rows(const BatchRow* rows, const Launch& l) { return cs::trace_rows<dw::TraceRows>(rows, l); }

inline void before_tables(Rank&, BucketPlan& b, const BatchRow* rows, const Launch& l) {
    if (b.driver.traces_batch_diff()) b.driver.set_trace_rows(trace_rows(rows, l));
}

inline void after_tables(Rank&, const BucketPlan& b) {
    if (idx_wide::on()) idx_wide::note_tables(idx_wide::bucket_tables(b));
}

// ---- What a launch's later legs ask for (BANZ_CORE_LADDER_ROWS, core/session/launch_legs.hpp) ----

using LadderLeg = cs::LadderLeg<BucketPlan>;

// The lanes of a carried buffer (core/ladder_carry.hpp): the mixing weights of the layer before run row fastest, as
// step.ffn_pre does for the first layer (row_fastest); every other buffer holds a row's values together.
inline uint32_t carried_lanes(const Rank& r, const std::string& name) {
    return name.ends_with(".ffn_pre") ? std::max(1u, r.driver.graph().spec().residual.hc_mult) : 1u;
}

// The candidate block list a layer below the change made and later layers search in: each plan holds its own.
inline void carry_block_list(const Rank&, const BucketPlan& a, const BucketPlan& b, std::vector<banz::core::CarriedBuffer>& out) {
    if (a.views.indexer.empty() || b.views.indexer.empty()) return;
    const dw::IndexerVa &from = a.views.indexer.front(), &to = b.views.indexer.front();
    if (from.cand > 0u) out.push_back({"block list", from.cand_va, to.cand_va, uint64_t(from.cand) * 4u, 1u});
}

inline bool card_copy(Rank& r, BucketPlan& b, uint64_t to, uint64_t from, uint64_t bytes, std::string& err) {
    ::ge::TpcLaunchParams tp{};
    return cs::card_copy_launch(r, b, ::ge::kDsv41KvWriteKernel, to, from, bytes, tp)
               ? r.card.dev().launch_tpc_sync(tp, nullptr, &err)
               : cs::copy_through_host(r.card.dev(), r.tap_wb, to, from, bytes, &err);
}

inline std::vector<TapRow> launch_tap_rows(const BatchRow* rows, const Launch& l) {
    return cs::launch_tap_rows(rows, l, Rank::kDraft.ring);
}

// ---- BANZ_CORE_DUAL_MICROBATCH=1: a launch split in two half-bucket microbatches (dual_wire) ----

// compute1's open on this engine: OwnComputeStream::open(card, err). Without it every rank votes single.
template <class S, class Dev>
concept OpensOnCard = requires(S& s, Dev& dev, std::string* e) {
    { s.open(dev, e) } -> std::convertible_to<bool>;
};

// The per-layer half-plan segments: RankDriver::encode_dual_slice appends `c`'s wait, work or CG advance for its
// layer and slice (the half plan at `arena`; the last layer's slice tail writes its rows of the full plan `full` at
// `full_arena`, from c.row_offset) to `cb`, adding any barrier it emits to `bars`. Without it every rank votes single.
template <class D>
concept EncodesDualSlice = requires(D& d, const dmb::QueueCommand& c, uint64_t arena, const D& full, uint64_t full_arena,
                                    int sob, ::ge::CommandStreamBuilder& cb, uint32_t& bars, std::string* e) {
    { d.encode_dual_slice(c, arena, full, full_arena, sob, cb, bars, e) } -> std::convertible_to<bool>;
};

inline constexpr bool kDualSliceEncoder = EncodesDualSlice<dw::RankDriver>;

template <class S, class Dev>
std::unique_ptr<S> open_compute1(Dev& dev, std::string& why) {
    if constexpr (std::is_default_constructible_v<S> && OpensOnCard<S, Dev>) {
        auto s = std::make_unique<S>();
        if (s->open(dev, &why) && s->ready && !s->poisoned) return s;
        if (why.empty()) why = "compute1 opened but is not ready";
        return nullptr;
    } else {
        why = "this engine's OwnComputeStream has no open(card, err)";
        return nullptr;
    }
}

template <class D>
bool encode_slice(D& d, const dmb::QueueCommand& c, uint64_t arena, const D& full, uint64_t full_arena, int sob,
                  ::ge::CommandStreamBuilder& cb, uint32_t& bars, std::string* err) {
    if constexpr (EncodesDualSlice<D>) {
        return d.encode_dual_slice(c, arena, full, full_arena, sob, cb, bars, err);
    } else {
        return dual_wire::refuse_with(err, "dual_mb: this engine has no RankDriver::encode_dual_slice");
    }
}

// One half plan of `half` rows on the window below the slots (its own views, tables, seq_meta and arena; the rank's
// weights, kernels, KV pool, key pools and tails shared as every bucket plan shares them).
inline bool build_half(Rank& r, uint32_t half, BucketPlan& b, std::string& err) {
    const TakeFn take = [&r, &err](uint64_t bytes) { return ct::put_new(r.card, Bytes(size_t(bytes), 0u), err); };
    if (!bucket_views(r.views, r.list_slice, half, take, b, err)) return false;
    if (!b.driver.compile(options(r, r.dual_mb->half_window, half), &err)) return false;
    if (!b.driver.plan(r.addrs, dw::external_views(b.views), &err) || !b.driver.cache_mme(&err)) return false;
    b.arena = r.card.alloc(b.driver.activation_plan().arena_bytes, err);
    if (b.arena == 0u) return (err = "dual_mb half arena: " + err, false);
    return b.driver.enable_fast_path(serving_path(r), &err);
}

// The op kinds a queue segment holds: MME and TPC launches; any other (a host collective or copy) refuses the split.
inline dw::DualSegKind seg_kind(banz::StepOpKind k) noexcept {
    if (k == banz::StepOpKind::MME) return dw::DualSegKind::Mme;
    return k == banz::StepOpKind::TPC ? dw::DualSegKind::Tpc : dw::DualSegKind::Other;
}

// Why half plan `d` cannot run as queue segments ("" when it can): a host step inside a layer.
inline std::string segment_blocker(const dw::RankDriver& d) {
    if (d.skips() != nullptr) {
        return "the half plan's sparse expert skips read the router picks back inside a layer "
               "(BANZ_DSV41_PREFILL_DENSE_MOE=1 with BANZ_DSV41_PREFILL_DENSE_MIN_ROWS at most the half rows keeps "
               "it dense)";
    }
    if (d.traces_batch_diff()) return "BANZ_DSV41_TRACE_BATCH_DIFF reads rows back inside a layer";
    return "";
}

// One op of half plan `half` as a persistent launch image at the half's own arena: TPC through the plan binder, MME
// through the plan's MME cache.
inline bool prepare_segment_launch(Rank& r, BucketPlan& half, const banz::LiveStepBuffers& bufs,
                                   const banz::OpDispatchRecord& op, ::ge::PreparedLaunch& pl, std::string& why) {
    if (op.op_kind == banz::StepOpKind::MME) return half.driver.prepare_mme_launch(r.card.dev(), bufs, op, pl, &why);
    ::ge::TpcLaunchParams tp{};
    return cs::bind_tpc_op(half.driver, bufs, op, tp, &why) && r.card.dev().prepare_tpc_launch(tp, pl, &why);
}

// Every op of `half` prepared into `held` and split per executed layer (dw::plan_dual_segments) into `out`.
inline bool prepare_half_segments(Rank& r, BucketPlan& half, SegmentLaunches& held, dw::DualSliceSegments& out,
                                  std::string& why) {
    why = segment_blocker(half.driver);
    if (!why.empty()) return false;
    const banz::StepExecTrace& trace = half.driver.trace();
    const std::vector<int32_t> ids(trace.executed_layer_ids.begin(), trace.executed_layer_ids.end());
    std::vector<dw::DualSegOp> kinds;
    kinds.reserve(trace.ops.size());
    for (size_t i = 0u; i < trace.ops.size(); ++i) {
        const banz::OpDispatchRecord& op = trace.ops[i];
        if (op.op_kind == banz::StepOpKind::ALLREDUCE_SHM || op.op_kind == banz::StepOpKind::ALLREDUCE_NIC) {
            why = "dual_mb segments: op " + std::to_string(i) + " (layer " + std::to_string(op.layer_idx) +
                  ") is host collective " + banz::step_op_kind_name(op.op_kind) +
                  " outside StepExecTrace queue segments; TP4 collectives require in-chain queue lowering";
            return false;
        }
        kinds.push_back(dw::DualSegOp{static_cast<int32_t>(op.layer_idx), seg_kind(op.op_kind)});
    }
    std::vector<dw::DualSegPick> picks;
    if (!dw::plan_dual_segments(kinds, ids, picks, &why)) return false;
    out = dw::DualSliceSegments{};
    out.mme.resize(ids.size());
    out.roce_tpc.resize(ids.size());
    const banz::LiveStepBuffers bufs = half.driver.buffers(half.arena);
    for (size_t i = 0u; i < trace.ops.size(); ++i) {
        ::ge::PreparedLaunch& pl = held.held.emplace_back();
        if (!prepare_segment_launch(r, half, bufs, trace.ops[i], pl, why)) {
            held.held.pop_back();
            return false;
        }
        (picks[i].mme_queue ? out.mme : out.roce_tpc)[picks[i].slot].push_back(&pl);
    }
    return true;
}

// Both halves of a bucket bound as queue segments (dw::bind_dual_slice): each half plan's ops prepared at its own
// arena, the quartet of BANZ_CORE_DUAL_MICROBATCH_SOBS, the monitors and fence of BANZ_CORE_DUAL_MICROBATCH_MONS, and
// compute0 + compute1. False with the reason; ensure_halves then drops the halves and the bucket stays whole.
inline bool bind_halves(Rank& r, DualMbRank::Halves& h, std::string& why) {
    DualMbRank&           m   = *r.dual_mb;
    ::ge::DirectScalCard& dev = r.card.dev();
    ::ge::ChainSyncConfig chain{};
    if (m.compute1 == nullptr) return (why = "compute1 is not open", false);
    if (m.compute1->cmd_align != dev.compute_cmd_align()) {
        return (why = "compute0 and compute1 command alignments differ", false);
    }
    if (!dev.get_chain_sync_config(chain, &why)) {
        return (why = "the card's PreparedChain Sync Manager map: " + why, false);
    }
    dw::DualSliceInputs in{};
    in.sobs     = dmb::Fences{m.sobs.first, m.sobs.first + 1u, m.sobs.first + 2u, m.sobs.first + 3u};
    in.sm_dcore = m.sobs.sm_dcore;
    in.sync     = m.sync;
    in.chain    = &chain;
    in.queues   = dw::DualSliceQueues{dev.compute_cg_index(), m.compute1->cg_index, dev.compute_barrier_target_all(),
                                      m.compute1->all_target, dev.compute_cmd_align()};
    for (BucketPlan* half : {h.a.get(), h.b.get()}) {
        if (!prepare_half_segments(r, *half, h.launches, in.segments, why) ||
            !dw::bind_dual_slice(half->driver, in, dmb::enabled(), &why)) {
            return false;
        }
    }
    return true;
}

// Bucket `rows`'s two half plans, built and bound on its first split launch (the prewarm's, when it warms that
// bucket). A build or binding that fails is kept with its reason: the rank votes single for that bucket from then on.
inline bool ensure_halves(Rank& r, uint32_t rows, uint32_t half, std::string& why) {
    DualMbRank& m = *r.dual_mb;
    if (!m.why_single.empty()) return (why = m.why_single, false);
    if (const auto no = m.refused.find(rows); no != m.refused.end()) return (why = no->second, false);
    if (m.halves.count(rows) != 0u) return true;
    DualMbRank::Halves h{std::make_unique<BucketPlan>(), std::make_unique<BucketPlan>(), {}};
    if (!build_half(r, half, *h.a, why) || !build_half(r, half, *h.b, why) || !bind_halves(r, h, why)) {
        DualMbRank::release_halves(r.card, h);
        m.refused[rows] = "dual_mb: bucket " + std::to_string(rows) + " halves: " + why;
        why             = m.refused[rows];
        std::fprintf(stderr, "[WARN] dual_mb rank %u: %s; the bucket runs as one slice\n", r.rank, why.c_str());
        return false;
    }
    std::fprintf(stderr,
                 "[INFO] dual_mb rank %u: bucket %u split %u+%u, half arenas %llu B each, %zu launch images bound\n",
                 r.rank, rows, half, half, static_cast<unsigned long long>(h.a->driver.activation_plan().arena_bytes),
                 h.launches.held.size());
    m.halves.emplace(rows, std::move(h));
    return true;
}

inline bool stage_half(Rank& r, BucketPlan& p, const Inputs& in, std::string& why) {
    const auto pos = in.find("step.positions");
    if (pos == in.end()) return (why = "dual_mb: the launch has no step.positions", false);
    return ct::fill_inputs(r.card, p.driver.activation_plan(), p.arena, in, why, nullptr) &&
           write_batch_meta(r, p, dual_wire::int32_rows(pos->second), why);
}

// The launch's merged inputs split by rows into slice A's and slice B's plans, with each half's seq_meta and lists.
// Done before the vote: a staging failure makes this rank vote single, never a split that hangs its peers.
inline bool stage_halves(Rank& r, DualMbRank::Halves& h, uint32_t rows, const Inputs& in, std::string& why) {
    Inputs a, b;
    return dual_wire::split_rows(in, rows, row_fastest, a, b, why) && stage_half(r, *h.a, a, why) &&
           stage_half(r, *h.b, b, why);
}

template <class Encode>
bool one_queue(Rank& r, const std::vector<dmb::QueueCommand>& cmds, const dmb::Plan& p,
               const std::array<uint32_t, 4>& lbu, Encode& encode, std::vector<uint8_t>& out, uint32_t& bars,
               std::string* err) {
    ::ge::CommandStreamBuilder cb;
    cb.set_command_alignment(r.card.dev().compute_cmd_align());
    if (!dual_wire::build_queue(cmds, p, lbu, cb, encode, bars, err)) return false;
    out = cb.bytes();
    return true;
}

// DualMbLivePort's queue builder: compute0 takes the MME+unpack queue, compute1 the RoCE+TPC queue, both from the
// launch's two half plans.
inline bool build_queues(Rank& r, const dmb::QueueBuffers& q, const dmb::Plan& p, const std::array<uint32_t, 4>& lbu,
                         std::vector<uint8_t>& q0, uint32_t& b0, std::vector<uint8_t>& q1, uint32_t& b1,
                         std::string* err) {
    DualMbRank& m  = *r.dual_mb;
    const auto  it = m.halves.find(p.batch[0].rows + p.batch[1].rows);
    if (m.full == nullptr || it == m.halves.end() || !it->second.a || !it->second.b) {
        return dual_wire::refuse_with(err, "dual_mb: the launch's half plans are not built");
    }
    DualMbRank::Halves& h      = it->second;
    BucketPlan&         full   = *m.full;
    const auto          encode = [&h, &full](const dmb::QueueCommand& c, int sob, ::ge::CommandStreamBuilder& cb,
                                    uint32_t& bars, std::string* e) {
        BucketPlan& half = c.batch == dmb::Batch::A ? *h.a : *h.b;
        return encode_slice(half.driver, c, half.arena, full.driver, full.arena, sob, cb, bars, e);
    };
    return one_queue(r, q.mme_unpack, p, lbu, encode, q0, b0, err) &&
           one_queue(r, q.roce_tpc, p, lbu, encode, q1, b1, err);
}

// The port's callbacks: the slots' SRAM tail, the all-rank vote, and (only when this rank holds every part) the queue
// builder on compute0 + compute1. An unbound builder makes the port's own check vote single on this rank.
inline void bind_port(Rank& r, DualMbRank& m) {
    m.port->set_free_sram_fn([&m] { return m.ready.slots ? m.carve.slots : dmb::Arena{}; });
    m.port->set_vote_fn(dual_wire::vote_fn<DualMbRequest>(m.board, r.rank, m.epoch));
    if (!m.why_single.empty()) return;
    m.port->set_build_queues_fn([&r](const dmb::QueueBuffers& q, const dmb::Plan& p, const std::array<uint32_t, 4>& lbu,
                                     std::vector<uint8_t>& q0, uint32_t& b0, std::vector<uint8_t>& q1, uint32_t& b1,
                                     dmb::EncoderStats&, std::string* err) {
        return build_queues(r, q, p, lbu, q0, b0, q1, b1, err);
    });
}

// The slots' tail off the top of the card's SRAM window, sized for the largest split bucket this rank launches.
inline void carve_slots(Rank& r, DualMbRank& m) {
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    uint32_t                            top = 0u;
    for (const uint32_t b : dual_wire::split_buckets(row_buckets(), m.row_bytes, true)) {
        if (b <= r.max_bucket) top = std::max(top, b);
    }
    if (!win.has_value() || !win->valid() || top == 0u) return;
    m.carve             = dual_wire::carve_tail(win->base, win->bytes, top, m.row_bytes);
    m.half_window       = *win;
    m.half_window.bytes = m.carve.half_window_bytes;
    m.ready.slots       = m.carve.slots.bytes != 0u;
}

// BANZ_CORE_DUAL_MICROBATCH=1 at the end of setup: the vote board, the SOB quartet, the slots' SRAM tail, compute1 and
// the port on compute0 + compute1. Unset or 0: nothing (Rank::dual_mb stays null). A missing part never refuses the
// start: the rank votes single at every split launch and says why once.
inline void start_dual_mb(Rank& r) {
    if (!dmb::enabled() || r.cfg == nullptr) return;
    auto        m = std::make_unique<DualMbRank>();
    std::string why;
    m->board            = dual_wire::board_for(r.cfg, r.cfg->world);
    m->row_bytes        = dual_wire::row_bytes_bf16(r.driver.graph().spec().hidden_size);
    m->ready.sram_tail_free = !::banz::core::sw::is_one("BANZ_CORE_ROCE_INCHAIN_SRAM");
    m->ready.sobs       = dual_wire::parse_sobs(std::getenv(dual_wire::kSobsEnv), m->sobs, why) && m->sobs.set;
    std::string mons_why;
    m->ready.mons = dw::parse_dual_slice_sync(std::getenv(dw::kDualSyncEnv), m->sync, mons_why) && m->sync.set;
    if (why.empty()) why = mons_why;
    m->ready.encoder    = kDualSliceEncoder;
    carve_slots(r, *m);
    if (m->ready.sram_tail_free && m->ready.sobs && m->ready.mons && m->ready.encoder && m->ready.slots) {
        m->compute1 = open_compute1<Compute1>(r.card.dev(), why);
    }
    m->ready.compute1 = m->compute1 != nullptr;
    m->why_single     = dual_wire::missing(m->ready);
    m->port           = std::make_unique<DualMbPort>(r.card.dev(), m->compute1.get());
    bind_port(r, *m);
    if (!m->why_single.empty() && !why.empty()) m->why_single += " (" + why + ")";
    std::fprintf(stderr, "[INFO] dual_mb rank %u: %s\n", r.rank,
                 m->why_single.empty() ? "ready to split (compute0 + compute1)" : ("votes single: " + m->why_single).c_str());
    r.dual_mb = std::move(m);
}

// One launch of an admitted bucket (dual_wire::admit_rows reads only the rows, so every rank gets here together):
// halves built and staged or this rank votes no; every rank votes (dmb::execute). single leaves the launch to the
// normal walk untouched, dual_done ran it on both queues, failed stops the step with `err`.
inline dual_wire::Route try_dual_launch(Rank& r, BucketPlan& b, const Inputs& in, const Launch& l, std::string& err) {
    DualMbRank&            m     = *r.dual_mb;
    const uint32_t         rows  = uint32_t(l.bucket);
    const dual_wire::Admit admit = dual_wire::admit_rows(rows, m.row_bytes, dmb::enabled());
    if (!admit) return dual_wire::Route::single;
    std::string why;
    const bool  eligible = l.at.size() == rows && ensure_halves(r, rows, admit.half, why) &&
                          stage_halves(r, m.halves.at(rows), rows, in, why);
    if (!eligible && !m.said && !why.empty()) {
        m.said = true;
        std::fprintf(stderr, "[INFO] dual_mb rank %u: bucket %u stays whole: %s\n", r.rank, rows, why.c_str());
    }
    dual_wire::SramExchange ex{dual_wire::resources_of(m.sobs),
                               [&r](const char* w) { std::fprintf(stderr, "[ERROR] dual_mb rank %u: %s\n", r.rank, w); },
                               0u};
    DualMbEncoder        enc(*m.port);
    const DualMbRequest  req{rows, uint32_t(l.at.size())};
    dmb::EncoderStats    stats{};
    m.full = &b;
    const dmb::Result res = dmb::execute(ex, enc, req, r.cfg->layers - r.cfg->first,
                                         r.driver.graph().spec().hidden_size, stats, &err, eligible);
    m.full = nullptr;
    return dual_wire::route_of(res);
}

// BANZ_CORE_STEP_HOST_TRACE=1: the rank's host time a launch, a [DS_HOST_BREAKDOWN] line every 256 launches.
inline constexpr const char* kHostTraceTag = "DS_HOST_BREAKDOWN";

inline ::banz::core::pipe::trace::PrepCounts prep_counts(const Rank& r) noexcept {
    if (r.meta_prep == nullptr) return {};
    return {r.meta_prep->hits(), r.meta_prep->misses()};
}

// A launch of `rows` real rows in a bucket of `padded` ended on the rank (nothing while the switch is off).
inline void host_launch_done(Rank& r, size_t rows, uint32_t padded) {
    if (!::banz::core::pipe::trace::on()) return;
    r.host_trace.launch_done(kHostTraceTag, r.rank, static_cast<uint32_t>(rows), padded, prep_counts(r));
}

// The rank's line over the whole run, for the end of the serve (the runner leaves without destructors).
inline void say_host_breakdown(const Rank& r) {
    if (::banz::core::pipe::trace::on()) r.host_trace.say_end(kHostTraceTag, r.rank, prep_counts(r));
}

// The one row step (cs::step_one_row) and a launch's live step (cs::step_launch).
inline bool run_row(Rank& r, const BatchRow& w, const LmHeadHint& head, std::string& err) {
    namespace tr = ::banz::core::pipe::trace;
    tr::StepHost* const host = cs::host_trace_of(r);
    bool                ok   = false;
    {
        const tr::Span run(host, tr::kRunWait);
        ok = cs::step_one_row(
            w, head,
            [&](Inputs& in, std::string& e) {
                const tr::Span prep(host, tr::kPrep);
                return step_slot(r, w.slot_id, w.position, w.token, in, e);
            },
            [&r](const Inputs& in, const LmHeadHint* hint, const std::vector<int32_t>* rope, const cs::GivenRows* given,
                 std::string& e) { return execute(r, in, collective(r), e, hint, rope, given); },
            err);
    }
    host_launch_done(r, 1u, 1u);
    return ok;
}

inline bool run_launch_body(Rank& r, BucketPlan& b, const Inputs& in, cs::LaunchRun& run, std::string& err);

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
inline bool reads_back(const BatchRow& w) noexcept { return w.want_logits || w.want_greedy || w.want_topk; }

// Before a launch of the sidecar's target. A chat whose rows here are prompt text (nothing read back), a picture's or
// turned by another position starts anew for the drafter: what its slot kept, captured and published before goes, and the
// last piece of its prompt publishes it again. A writer's rows all read back at their own positions, so it keeps its state.
template <class R>
inline void forget_prompt_chats(R& r, const cs::LaunchRun& run) {
    uint32_t last = std::numeric_limits<uint32_t>::max();
    for (const size_t i : run.l.at) {
        const BatchRow& w      = run.rows[i];
        const bool      turned = w.rope_position >= 0 && w.rope_position != w.position;
        if (w.embed != nullptr) r.committed->saw_picture(w.token);
        if ((reads_back(w) && w.embed == nullptr && !turned) || w.slot_id == last) continue;
        last = w.slot_id;
        r.dspine2_reuse(last);
    }
}

// One launch under the sidecar, always on the generic plan: `planned` (cs::step_launch) gets the turned positions and the
// pictures' rows. The direct decode, the flat chain and the dual halves go past the taps and lists the capture reads.
template <class R, class Planned>
inline bool sidecar_launch(R& r, cs::LaunchRun& run, const Planned& planned, std::string& err) {
    forget_prompt_chats(r, run);
    const auto no_direct = [](const LmHeadHint*, bool, const std::vector<int32_t>*, std::string&) { return false; };
    return cs::step_launch(run, no_direct, planned, err);
}

// The legs of a launch (cs::launch_row_steps). Under the sidecar one with a row that is read back stays whole: the
// capture reads the taps of layers 21 to 39 from one plan, and a later leg's plan holds an old tap of a layer below it.
template <class R>
inline bool whole_for_capture(const R& r, const BatchRow* rows, const Launch& l) {
    return r.committed && std::any_of(l.at.begin(), l.at.end(), [&](size_t i) { return reads_back(rows[i]); });
}
inline std::vector<banz::core::LadderRowStep> launch_row_steps(const Rank& r, const BatchRow* rows, const Launch& l) {
    if (whole_for_capture(r, rows, l)) return {{0u, l.bucket, 0u}};
    return cs::launch_row_steps<Rank>(r, rows, l);
}
#endif

// One launch timed as run_wait (BANZ_CORE_STEP_HOST_TRACE=1), its prep and copies inside taken out.
inline bool run_launch(Rank& r, BucketPlan& b, const Inputs& in, cs::LaunchRun& run, std::string& err) {
    namespace tr = ::banz::core::pipe::trace;
    bool ok = false;
    {
        const tr::Span span(cs::host_trace_of(r), tr::kRunWait);
        ok = run_launch_body(r, b, in, run, err);
    }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (dspine2_host::replaces_mtp()) ::banz::core::hbm_slab::leave(r);  // the sidecar makes its own chains between launches
#endif
    host_launch_done(r, run.l.at.size(), static_cast<uint32_t>(run.l.bucket));
    return ok;
}

inline bool run_launch_body(Rank& r, BucketPlan& b, const Inputs& in, cs::LaunchRun& run, std::string& err) {
    // Refuse before either direct decode or the generic executor can pool
    // physical siblings. The transactional path uses private linear rows.
    if (run.tree) {
        err = "unsafe flat tree launch on a compressed slot";
        return false;
    }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // A cut launch or a later leg (a prompt piece) reads nothing back, so step_leg captures nothing of it.
    if (r.committed) {
        return sidecar_launch(
            r, run,
            [&](const LmHeadHint*, const std::vector<int32_t>* rope, const cs::GivenRows* given, std::string& e) {
                return execute_on(r, b.driver, b.arena, in, collective_on(r, b.driver, b.arena), e, nullptr, rope, false, given);
            },
            err);
    }
#endif
    if (r.dual_mb != nullptr) {
        const dual_wire::Route route = try_dual_launch(r, b, in, run.l, err);
        if (route != dual_wire::Route::single) return route == dual_wire::Route::dual_done;
    }
    if (r.flat.on()) {
        const multistep::Flat end = r.flat.launch(r.card.dev(), run.l.bucket, err);
        if (end != multistep::Flat::declined) return end == multistep::Flat::ran;
    }
    return cs::step_launch(
        run,
        [&](const LmHeadHint* head, bool custom, const std::vector<int32_t>* rope, std::string& why) {
            return try_step_launch_direct_decode(r, b, in, run.rows, run.l, head, run.tree, custom, rope, why);
        },
        [&](const LmHeadHint* head, const std::vector<int32_t>* rope, const cs::GivenRows* given, std::string& e) {
            return execute_on(r, b.driver, b.arena, in, collective_on(r, b.driver, b.arena), e, head, rope, run.tree, given);
        },
        err);
}

// The n-gram history after `committed` positions whose last ones are `tail` (cs::history_after).
inline bool ngram_after(const dw::EngramTables& t, std::span<const int32_t> tail, uint64_t committed,
                        dw::NgramState& out, std::string& err) {
    return cs::history_after<EngramRows>(t, tail, committed, out, err);
}

inline bool rollback_slot(Rank& r, uint32_t slot, std::span<const int32_t> tail, uint64_t committed,
                          std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (r.committed) {
        if (!cs::roll_history_back<EngramRows>(r, slot, tail, committed, err)) return false;
        dspine2::target::Group::Guard lock(*r.dspine2_owner);
        r.committed->rollback(slot, committed);
        if (!r.rank) r.dspine2_owner->epochs.rollback(slot, committed);
        return true;
    }
#endif
    return cs::roll_history_back<EngramRows>(r, slot, tail, committed, err);
}

// ---- DSpark / MTP plans and steps (Config::mtp; banz/core/session/block_draft.hpp, tap_stage.hpp) ----

inline MtpRank* drafter(Rank& r) noexcept { return r.mtp.get(); }

// Every DSpark plan of the rank (`one` its one row options) and the rings on its stage layers.
inline bool build_mtp(Rank& r, const dw::DriverOptions& one, const TakeFn& take, MtpRank& m, std::string& err) {
    const auto graph = [&one](bool draft, uint32_t rows) {
        return mtp_options(one, draft ? dw::GraphKind::MtpDraft : dw::GraphKind::MtpCommit, rows);
    };
    const auto lay = [](const ge::LayerGraph& g, std::vector<dw::DenseKvVa>& layers, dw::KvPoolLayout& pool,
                        std::string* why) { return dw::mtp_kv_layout(g, dw::mtp::kDefaultMtpRingSize, layers, pool, why); };
    return cs::build_drafter(r, kMtpDraftBatchRows, kMtpCommitRows, graph, lay, take, m, err);
}

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
// BANZ_CORE_DSPINE2=1: no DSpark plan, ring or arena on this rank (its weights were never uploaded: mtp_slots). The
// rank's sidecar pack must have passed the runner's check; a rank without one stops the start, never a silent drafter.
inline bool skip_mtp_for_sidecar(Rank& r, std::string& err) {
    namespace dh       = dspine2_host;
    const dh::Packs& p = dh::packs();
    if (r.rank >= p.ranks.size() || !p.ranks[r.rank].loaded) {
        return (err = std::string(dh::dsc::kSwitch) + "=1: rank " + std::to_string(r.rank) + " has no verified pack in " +
                      dh::dsc::kDirSwitch + "=" + p.config.dir + "; the start stops rather than run without a drafter",
                false);
    }
    const dh::dsc::HbmLedger& h = p.ranks[r.rank].hbm;
    r.mtp.reset();
    std::fprintf(stderr,
                 "[DSPINE2] rank %u built-in DSpark skipped (no weights, plans, rings or arena): freed_bytes=%lld "
                 "freed_aligned_bytes=%lld replaced=%llu sidecar=%llu B\n",
                 r.rank, static_cast<long long>(h.freed_bytes), static_cast<long long>(h.freed_aligned_bytes),
                 static_cast<unsigned long long>(h.replaced_card_bytes), static_cast<unsigned long long>(h.sidecar_card_bytes));
    return true;
}
#endif

inline bool setup_mtp(Rank& r, const ge::SramWindow& win, std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    if (dspine2_host::replaces_mtp()) return skip_mtp_for_sidecar(r, err);
#endif
    auto         m    = std::make_unique<MtpRank>();
    const TakeFn take = [&r, &err](uint64_t bytes) { return ct::put_new(r.card, Bytes(size_t(bytes), 0u), err); };
    const auto   fast = [&r](dw::RankDriver& d, std::string& why) {
        return d.enable_fast_path(dw::fast_path_from_env(ct::host_copy(r.card)), &why);
    };
    if (!build_mtp(r, options(r, win), take, *m, err) || !cs::arm_drafter(r, *m, fast, err)) return false;
    r.mtp = std::move(m);
    return true;
}

// The hidden tap of launch rows [first, first + n) of `d` (cs::read_taps): the card takes the mean from 8 rows on, or
// from 1 under BANZ_DSV41_DRAFT_CHAIN bit 2.
inline bool read_hidden_tap_card(ct::Card& card, const dw::RankDriver& d, uint64_t arena, uint32_t first, uint32_t n,
                                 std::vector<uint16_t>& out, std::string& err, TapWbBuf* wb = nullptr) {
    return cs::read_taps(card, d, arena, first, n, out, err, wb, draft_chain::tap_collapse_min_rows(draft_chain::bits()));
}

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz_dsv41_dspine2_session.inc"
#endif
} // namespace banz::dsv41::session
