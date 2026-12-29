// SPDX-License-Identifier: Apache-2.0
#pragma once
// The expert tiers of a rank's direct decode, attached once its engine stands: the few rows' Vector-MoE in one launch, and
// the expert ping pong in SRAM with its wider second tier and its stage counts. A tier that declines says why and leaves the
// engine's own expert rows. `M`: the model's facts (direct_start.hpp); `M::PingPong`: the ping pong's sizes; a rank's
// `guests`: its second expert copies (experts/guest_records.hpp), null without.
#include "banz/core/direct/pingpong_rows.hpp"
#include "banz/core/experts/guest_records.hpp"
#include "banz/core/session/chat_memory.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

template <class M>
using PingPongOf = direct::PingPongBinding<typename M::PingPong>;

// Says once why the inline Vector-MoE stays off (Direct Decode then keeps its RMW-MoE path).
template <class Rank>
void log_direct_decode_vmoe_off(const Rank& r, const char* layout, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] vmoe=off layout=%s reason=%s\n", layout, why.c_str());
}

// Binds the planner and FP8 MAC ELFs in `b`, a zeroed scratch slab and the expert windows of `layers` (weights
// stay MXFP4 in HBM, no extra copy), and attaches them to every Direct Decode bucket of at most 16 rows. The
// layout follows the pack: whole experts, one planner set, or every expert's slice, a strided planner set a card's worth,
// the down projection's K ending in the 64 wide tail.
template <class M>
void attach_direct_decode_vmoe(typename M::Rank& r, const direct::Dims& dims,
                               const std::vector<direct::DirectDecodeLayerWeights>& layers,
                               direct::DirectDecodeVmoeBinding b) {
    namespace dag = direct::launches;
    b.layout      = direct::DdVmoeLayout::of(dims);
    b.weights_swz = true; // the start refuses linear nibbles
    b.f8_k_tail64 = true;
    b.layers.resize(dims.num_layers);
    std::string why;
    bool ok = b.kernels_loaded();
    if (!ok) why = std::string(M::KernelNames::kMoeActivePlanI32) + ".o / " + M::KernelNames::kVmoeF8 + ".o not loaded";
    for (uint32_t li = 0u; ok && li < dims.num_layers; ++li) {
        ok = dag::build_vmoe_layer_weights(layers[li], dims, b.layout, b.layers[li], &why);
    }
    if (ok) {
        const uint64_t bytes = dag::dd_vmoe_scratch_bytes(b.layout, dag::kDdVmoeMaxRows, dims.topk);
        r.direct_decode_live.vmoe_scratch = r.card.dev().alloc_hbm(bytes, &why);
        ok = r.direct_decode_live.vmoe_scratch.valid() &&
             zero_device(r, r.direct_decode_live.vmoe_scratch.dev_va, bytes, why);
        b.scratch_va    = r.direct_decode_live.vmoe_scratch.dev_va;
        b.scratch_bytes = bytes;
    }
    ok = ok && r.direct_decode.attach_vmoe(b, &why);
    r.direct_decode_live.vmoe_on = ok;
    if (ok) return;
    if (r.direct_decode_live.vmoe_scratch.valid()) r.card.dev().free_hbm(r.direct_decode_live.vmoe_scratch);
    r.direct_decode_live.vmoe_scratch = {};
    log_direct_decode_vmoe_off(r, b.layout.name(), why);
}

template <class Rank>
void log_direct_decode_ep4_pp_off(const Rank& r, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] ep4_pingpong=off reason=%s\n", why.c_str());
}

template <class Rank>
void log_stage_counts(const Rank& r, const std::string& what) {
    if (r.rank == 0u) std::fprintf(stderr, "[COUNTS] %s\n", what.c_str());
}

// Loads `counting` (a pack kernel's second build, which also writes the stage counts) when `want`, else or when it
// does not load the plain build, in the plain build's load order; true when the counting build is loaded.
template <typename LoadKern>
bool load_ep4_pack_kernel(LoadKern& load_kern, bool want, const char* counting, const char* plain,
                                 direct::DirectDecodeKernelEntry& dst) {
    if (want) (void)load_kern(counting, dst, false);
    const bool counted = want && dst.valid();
    if (!counted) (void)load_kern(plain, dst, false);
    return counted;
}

// Uploads every layer's config copy and the latch tensor with the count rows into one allocation; `region_va` is set to
// the rows' place.
template <class Rank>
bool upload_ep4_stage_counts(Rank& r, const std::vector<uint32_t>& copies, const std::vector<uint32_t>& rows,
                             uint64_t copies_bytes, uint64_t& region_va, std::string& why) {
    auto&          live  = r.direct_decode_live;
    const uint64_t total = copies_bytes + rows.size() * sizeof(uint32_t);
    live.ep4_counts_slab = r.card.dev().alloc_hbm(total, &why);
    const uint64_t base  = live.ep4_counts_slab.valid() ? live.ep4_counts_slab.dev_va : 0ULL;
    region_va            = base + copies_bytes;
    const bool ok = base != 0ULL && zero_device(r, base, total, why) &&
                    r.card.put(base, copies.data(), copies.size() * sizeof(uint32_t), why) &&
                    r.card.put(region_va, rows.data(), rows.size() * sizeof(uint32_t), why);
    if (!ok && live.ep4_counts_slab.valid()) r.card.dev().free_hbm(live.ep4_counts_slab);
    if (!ok) live.ep4_counts_slab = {};
    return ok;
}

// Stage counts (direct/pingpong_counts.hpp): every layer gets its config copy with its count
// block, and the pack launch the longer latch tensor with the count rows. A decline (a counting build not loaded, a
// refused layout, no memory) leaves the chain as with the switch off; a counting build writes nothing without the
// block.
template <class M>
void attach_ep4_stage_counts(typename M::Rank& r, const direct::Dims& dims, PingPongOf<M>& bind) {
    if (!M::counts_wanted()) return;
    std::string why;
    if (!bind.kernels.stage_counts) why = "the counting builds of the pack kernels are not loaded";
    const CountLayout layout = direct::pingpong_count_layout(dims.num_layers, bind.plan.n_w13_stages,
                                                                bind.plan.n_w2_stages, bind.plan.swiglu_wave_a);
    const std::vector<uint32_t> cfg(bind.plan.cfg_u32.begin(), bind.plan.cfg_u32.end());
    std::vector<uint32_t>       copies;
    const std::vector<uint32_t> rows = direct::pingpong_count_region_fill(layout);
    // 1 KiB past the last copy: the kernel's vector loads of the block may read past word 255.
    const uint64_t copies_bytes = direct::dd_align_up(uint64_t(layout.slots) * direct::kPingPongCountCfgWords * 4u + 1024u, 256u);
    uint64_t region_va = 0ULL;
    if (why.empty() && direct::pingpong_count_cfg_copies(cfg, layout, copies, &why) &&
        upload_ep4_stage_counts(r, copies, rows, copies_bytes, region_va, why)) {
        direct::PingPongCounts& c = bind.counts;
        c.on            = true;
        c.check         = M::counts_check_wanted();
        c.cfg_copies_va = r.direct_decode_live.ep4_counts_slab.dev_va;
        c.region_va     = region_va;
        c.region_words  = uint32_t(rows.size());
        c.exp_cnt_va    = bind.ws.exp_cnt_va;
        c.k_sram        = bind.plan.k_sram;
        c.layout        = layout;
        bind.ws.overflow_flag_va    = c.region_va;
        r.direct_decode_live.ep4_counts = c;
        return log_stage_counts(r, "on: " + std::to_string(layout.slots) + " layers x " +
                                       std::to_string(layout.sections.size()) + " sections, k_sram " +
                                       std::to_string(c.k_sram) + (c.check ? ", checked every step" : ""));
    }
    log_stage_counts(r, "off: " + why);
}

// The stage counts' check: the count rows and exp_cnt read back after a step and checked against the host's
// own counts; one [COUNTS] line a step and rank.
template <class Rank>
void check_ep4_stage_counts(Rank& r) {
    direct::PingPongCounts&   c = r.direct_decode_live.ep4_counts;
    std::vector<uint32_t> rows(c.region_words, 0u);
    std::vector<int32_t>  hits(size_t(64u) * c.k_sram, 0);
    std::string           err, why;
    uint32_t              active = 0u;
    const bool read = r.card.get(c.region_va, rows.data(), rows.size() * sizeof(uint32_t), err) &&
                      r.card.get(c.exp_cnt_va, hits.data(), hits.size() * sizeof(int32_t), err);
    const bool ok   = read && direct::pingpong_count_check(c, rows, hits, &active, &why);
    ++c.steps_checked;
    c.steps_bad += ok ? 0u : 1u;
    const std::string note = ok ? std::string() : (" why=" + (read ? why : "read failed: " + err));
    std::fprintf(stderr, "[COUNTS] rank=%u step=%llu %s last_layer_active=%u bad_steps=%llu%s\n", r.rank,
                 static_cast<unsigned long long>(c.steps_checked), ok ? "ok" : "MISMATCH", active,
                 static_cast<unsigned long long>(c.steps_bad), note.c_str());
}

// The largest prepared bucket the ping pong chains fit, with its templates; none: nullptr.
template <class M>
std::pair<decltype(std::declval<const typename M::Rank&>().direct_decode.bucket_state(0u)), const direct::DirectDecodeMmeBank*>
ep4_pp_bucket(const typename M::Rank& r) {
    for (uint32_t rows = M::PingPong::kMaxRows; rows >= 1u; --rows) {
        const auto* bs = r.direct_decode.bucket_state(rows);
        const auto* mb = r.direct_decode.mme_bank(rows);
        if (bs != nullptr && bs->ready && mb != nullptr && mb->moe_cap8_ready()) return {bs, mb};
    }
    return {nullptr, nullptr};
}

// The stage queue zeroed, then the plan's static queue headers and its `cfg_u32[256]`.
template <class Rank, class Binding>
bool upload_ep4_pp_plan(Rank& r, const Binding& b, std::string& why) {
    return zero_device(r, b.ws.qman_hbm_va, b.ws.qman_hbm_bytes, why) &&
           r.card.put(b.ws.qman_hbm_va, b.plan.qman_init_bytes.data(), b.plan.qman_init_bytes.size(), why) &&
           r.card.put(b.ws.cfg_u32_va, b.plan.cfg_u32.data(), b.plan.cfg_u32.size() * sizeof(uint32_t), why);
}

// The wider tier for steps whose experts overflow the first (`M::fallback_ksram`): a stage
// queue and a config of its own. Returns its k_sram, 0 when it is off or declines (the first tier then stands alone).
template <class M>
uint32_t attach_ep4_pp_fallback(typename M::Rank& r, uint32_t world, const direct::DirectDecodeMmeBank& mb,
                                PingPongOf<M> bind) {
    const uint32_t k = M::fallback_ksram(bind.plan.k_sram);
    if (k <= bind.plan.k_sram) return 0u;
    auto&       live = r.direct_decode_live;
    std::string why;
    bind.counts = {};  // this tier reads its own config without the count block: it writes no rows
    bool ok     = live.ep4_pp_fb_room.take(r.card.dev(), 4096ULL, M::PingPong::kQmanBytes, &why);
    if (ok) {
        bind.ws.qman_hbm_va = live.ep4_pp_fb_room.queue_va;
        bind.ws.cfg_u32_va  = live.ep4_pp_fb_room.slab.dev_va;
        ok = direct::PingPongStagePlan<typename M::PingPong>::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, r.rank, bind.plan, &why,
                                            /*ep_strided=*/true, world, /*k_sram_override=*/k) &&
             upload_ep4_pp_plan(r, bind, why) && r.direct_decode.attach_ep4_pingpong_fallback(bind, &why);
    }
    live.ep4_pp_fb_on = ok;
    if (ok) return k;
    live.ep4_pp_fb_room.give_back(r.card.dev());
    if (r.rank == 0u) {
        std::fprintf(stderr, "[WARN] %s ep4_pingpong: fallback k_sram=%u declined (%s)\n", M::kTag, k, why.c_str());
    }
    return 0u;
}

template <class M, class State>
void log_ep4_pp_attached(const State& bs, const PingPongOf<M>& bind,
                         uint32_t fb_k, uint64_t slab_bytes) {
    const uint64_t mme_base0_va = !bs.ep4_pp_chains.empty() ? bs.ep4_pp_chains[0].prepared.mme_exec_dev_va : 0ULL;
    std::fprintf(stderr,
                 "[INFO] %s ep4_pingpong: attached (R<=%u, k_sram=%u, fb_k=%u, deq=%s, slim_qman=%d, hbm=%.2f MiB, "
                 "qman=%zu B, sram_disjoint=%d, mme_base0_hi32=0x%08x recipe_base1=0x%llx)\n",
                 M::kTag, bs.rows, bind.plan.k_sram, fb_k,
                 M::unpack_name(),
                 M::PingPong::slim_on() ? 1 : 0, double(slab_bytes) / double(1ULL << 20u),
                 bind.plan.qman_init_bytes.size(), bind.sram.disjoint_from_attn ? 1 : 0,
                 static_cast<unsigned int>(mme_base0_va >> 32u), static_cast<unsigned long long>(bind.ws.qman_hbm_va));
}

// The words of the second copies that take part (BANZ_CORE_HOLDER_ROUTE) for this step. Rank 0 alone runs the shared expert,
// counted as one expert of its work, where the ranks share it that way.
template <class Rank>
void fill_ep4_copy_words(Rank& r) {
    auto& live          = r.direct_decode_live;
    live.ep4_copy_depth = experts::holder_route_depth();
    live.ep4_copy_words = experts::holder_device_words(*r.guests->holders, live.ep4_copy_depth,
                                                  {r.direct_decode.config().shared_rank0_only ? 1u : 0u});
}

// The pack's words on the card, for the few row chains of a start with second copies.
template <class Rank, class Binding>
bool attach_ep4_copies(Rank& r, Binding& bind, std::string& why) {
    if (!bind.kernels.copies) return true;
    auto& live = r.direct_decode_live;
    if (!experts::holder_device_fits(*r.guests->holders)) return (why = "the copy list does not fit the pack's words", false);
    fill_ep4_copy_words(r);
    const uint64_t bytes = live.ep4_copy_words.size() * sizeof(uint32_t);
    live.ep4_copy_slab   = r.card.dev().alloc_hbm(bytes + 1024u, &why);  // the kernel's loads may read past the last word
    if (!live.ep4_copy_slab.valid() || !r.card.put(live.ep4_copy_slab.dev_va, live.ep4_copy_words.data(), bytes, why)) return false;
    bind.copies = {live.ep4_copy_slab.dev_va, r.guests->most};
    if (r.rank == 0u) {
        std::fprintf(stderr, "[core holder] few rows: the pack picks the card of a copied expert, %llu B of words, up to %u records behind the layers' own\n",
                     static_cast<unsigned long long>(bytes), r.guests->most);
    }
    return true;
}

// The workspace slab and the stage queue in hbm_shared (the hi32 of `mme_exec_dev_va`, for
// `recipe_base[1]`), the plan of both stages in them, and the chains of all layers for the shape's rows.
template <class M, class State>
bool bind_ep4_pp(typename M::Rank& r, const direct::Dims& dims, const State& bs,
                 const direct::DirectDecodeMmeBank& mb, const chain::PingPongWorkspaceLayout<typename M::PingPong>& lay,
                 PingPongOf<M>& bind, std::string& why) {
    auto& dev  = r.card.dev();
    auto& room = r.direct_decode_live.ep4_pp_room;
    if (!chain::PingPongSram<typename M::PingPong>::build(dev.sram_base_addr(), dev.sram_size_bytes(), bs.attn_sram, bind.sram, &why) ||
        !room.take(dev, lay.total_bytes, M::PingPong::kQmanBytes, &why)) {
        return false;
    }
    bind.ws = lay.bind(room.slab.dev_va, /*with_tok_active=*/true, room.queue_va);
    if (!direct::PingPongStagePlan<typename M::PingPong>::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, r.rank, bind.plan, &why,
                                        /*ep_strided=*/true) ||
        !zero_device(r, room.slab.dev_va, lay.total_bytes, why) || !upload_ep4_pp_plan(r, bind, why) ||
        !attach_ep4_copies(r, bind, why)) {
        return false;
    }
    attach_ep4_stage_counts<M>(r, dims, bind);  // declines leave the chain as is
    return r.direct_decode.attach_ep4_pingpong(bind, &why);
}

template <class M>
void attach_direct_decode_ep4_pingpong(typename M::Rank& r, const direct::Dims& dims, direct::PingPongKernels kernels) {
    if (dims.moe_tp_sharded || dims.rank_moe_inter() != M::PingPong::kInter ||
        dims.rank_experts() != M::PingPong::kLocalExperts) {
        return log_direct_decode_ep4_pp_off(r, "requires EP4 MoE pack (I_rank=" + std::to_string(M::PingPong::kInter) +
                                                   ", E_local=" + std::to_string(M::PingPong::kLocalExperts) + ")");
    }
    if (!kernels.complete()) {
        return log_direct_decode_ep4_pp_off(
            r, "missing EP4 Ping-Pong ELFs (pack_qman / deq_ep4_batched_f8 / sram_swiglu_f8 / mme_reduce_f8)");
    }
    const auto [bs, mb] = ep4_pp_bucket<M>(r);
    if (bs == nullptr) return log_direct_decode_ep4_pp_off(r, "no prepared bucket R<=" + std::to_string(M::PingPong::kMaxRows) + " with cap=8 MME templates");

    PingPongOf<M> bind{};
    bind.kernels   = std::move(kernels);
    const auto lay = chain::PingPongWorkspaceLayout<typename M::PingPong>::compute(bs->rows, /*include_qman_in_slab=*/false);
    auto&      live = r.direct_decode_live;
    std::string why;
    live.ep4_pp_on = bind_ep4_pp<M>(r, dims, *bs, *mb, lay, bind, why);
    if (live.ep4_pp_on) {
        live.ep4_pp_tok_active_va    = bind.ws.tok_active_va;
        live.ep4_pp_overflow_flag_va = bind.ws.overflow_flag_va;
        const uint32_t fb_k          = attach_ep4_pp_fallback<M>(r, dims.world_size, *mb, bind);
        if (r.rank == 0u) log_ep4_pp_attached<M>(*bs, bind, fb_k, lay.total_bytes);
        return;
    }
    live.ep4_pp_tok_active_va = live.ep4_pp_overflow_flag_va = 0ULL;
    live.ep4_pp_room.give_back(r.card.dev());
    if (live.ep4_counts_slab.valid()) r.card.dev().free_hbm(live.ep4_counts_slab);
    live.ep4_counts_slab = {};
    live.ep4_counts      = {};
    log_direct_decode_ep4_pp_off(r, why);
}

}  // namespace banz::core::session
