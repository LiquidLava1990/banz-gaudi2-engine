// SPDX-License-Identifier: Apache-2.0
#pragma once
// A rank's kernels and templates before its first request, any model: every kernel is loaded before anything is planned, so
// the card's kernel epoch stands still from then on and no kept chain is built twice; a bucket's matrix templates and plan
// indices are made at its start. The caller says which of its parts are on; `R` holds them by their field names. None of
// it takes chain memory. Header only, no switch of its own.
#include "banz/core/boot_kernels.hpp"
#include "banz/core/drafts/full_walk.hpp"
#include "banz/core/experts/hot_set.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/session/card_walk.hpp"
#include "banz/core/session/logits_rows.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The few rows loop's hot experts lent to the compact loop, so no expert lies on the card twice. `D`: the compact loop's
// driver, `Provider` and `Slot` its hot set's types (banz/core/experts/hot_set.hpp).
template <class D, class Provider, class View, class Slot, class Few>
Provider lend_hot_experts(Few& few) noexcept {
    Provider p{};
    p.ctx                 = &few;
    p.is_enabled          = [](const void*) noexcept -> bool { return Few::hot_bank_feature_enabled(); };
    p.is_active           = [](const void* c) noexcept -> bool { return static_cast<const Few*>(c)->hot_bank.active(); };
    p.k_per_layer         = [](const void* c) noexcept -> uint32_t { return static_cast<const Few*>(c)->hot_bank.k_slots; };
    p.ensure_ready        = [](void* c, ::ge::DirectScalCard& dev, void* driver, const banz::LiveStepBuffers& bufs,
                               const std::string& elfs, uint32_t rank, uint32_t world, std::string* err) -> bool {
        return static_cast<Few*>(c)->ensure_hot_bank_initialized(dev, *static_cast<D*>(driver), bufs, elfs, rank, world, err);
    };
    p.lookup              = [](const void* c, int32_t lid, uint32_t e, Slot* out) noexcept -> bool {
        if (out == nullptr) return false;
        out->local_e = static_cast<int32_t>(e);
        return static_cast<const Few*>(c)->hot_bank.lookup_for_compact(lid, e, &out->w1_va, &out->w3_va, &out->w2_va);
    };
    p.layer_view          = [](const void* c, int32_t lid, View* v) noexcept -> bool {
        return v != nullptr && static_cast<const Few*>(c)->hot_bank.get_layer_view_for_compact(
            lid, &v->slot_of, &v->n_local, &v->k_slots, &v->w_va, &v->slot_bytes, &v->mat_bytes);
    };
    p.record_layer_counts = [](void* c, int32_t lid, const uint32_t* cnt, uint32_t n) noexcept {
        static_cast<Few*>(c)->hot_bank.record_external_layer_counts(lid, cnt, n);
    };
    p.on_step_complete    = [](void* c) noexcept { static_cast<Few*>(c)->hot_bank.on_external_step_complete(); };
    p.maybe_adapt         = [](void* c, ::ge::DirectScalCard& dev, uint32_t rank, std::string* err) -> bool {
        return static_cast<Few*>(c)->maybe_adapt_hot_bank_external(dev, rank, err);
    };
    return p;
}

// Which of a rank's parts are on.
struct WarmParts {
    bool     key_index   = false;  // the matrix key index
    bool     attention   = false;  // the matrix attention
    bool     key_prep    = false;  // the fused key norm, turn and quant
    bool     shared_mid  = false;  // the fused middle of the shared expert
    uint32_t shared_rows = 0u;     // its rows at least
    bool     loop        = false;  // the compact expert loop
    bool     loop_fp8    = false;  // its experts in FP8
    bool     linear      = false;  // the stored experts unpack linear
    bool     swizzled    = false;  // or swizzled
    bool     few         = false;  // the few rows expert loop
    bool     lends       = false;  // it lends its hot experts to the compact loop
    bool     drafter     = false;  // the drafter's own expert loops
};

// Every kernel the parts load by themselves, once a rank. `lend(few)` gives a compact loop the few rows loop's hot experts.
template <class R, class Lend>
void prewarm_kernels(R& r, uint32_t top_rows, const WarmParts& on, const Lend& lend) {
    auto& dev = r.card.dev();
    if (!dev.is_open() || r.cfg == nullptr) return;
    std::string        ign;
    const std::string& elfs = r.cfg->elfs;
    if (on.key_index && r.cfg->indexer) (void)r.mme_idx.ensure_resources(dev, r.driver, elfs, &ign);
    if (on.attention) (void)r.mme_attn.ensure_resources(dev, r.driver, elfs, &ign);
    if (on.key_prep) (void)r.kv_prep_fused.ensure_kernel(dev, r.driver, elfs, &ign);
    if (on.shared_mid) (void)r.shared_mid_fused.init(dev, r.driver, elfs, std::max(top_rows, on.shared_rows), &ign);
    if (on.loop) {
        (void)r.compact_moe.ensure_gather_kernel(dev, r.driver, elfs, &ign);
        if (on.loop_fp8) {
            r.compact_moe.fp8_scales.prefer_fast_linear_unpack = on.linear;
            r.compact_moe.fp8_scales.prefer_fast_swz_unpack    = on.swizzled;
            (void)r.compact_moe.fp8_scales.ensure_kernels(dev, r.driver, elfs, &ign);
        }
    }
    if (on.few) {
        (void)r.vmoe.ensure_kernels(dev, r.driver, elfs, &ign);
        if (on.lends) r.compact_moe.hot_fp8_cache.attach_external(lend(r.vmoe));
    }
    if (r.mtp == nullptr || !on.drafter) return;
    if (on.loop) {
        (void)r.mtp_compact_moe.ensure_gather_kernel(dev, r.driver, elfs, &ign);
        if (on.loop_fp8) {
            r.mtp_compact_moe.fp8_scales.prefer_fast_swz_unpack = on.swizzled;
            (void)r.mtp_compact_moe.fp8_scales.ensure_kernels(dev, r.driver, elfs, &ign);
        }
    }
    if (on.few) {
        (void)r.mtp_vmoe.ensure_kernels(dev, r.driver, elfs, &ign);
        r.mtp_compact_moe.hot_fp8_cache.attach_external(lend(r.mtp_vmoe));
    }
}

// The sets this rank's switches will ask for later: the card attention of the writing steps and the drafter's walk on the
// cards. Rank 0 says how many and how long.
template <class R>
void load_first_use_kernels(R& r, bool card_attention) {
    std::vector<boot_kernels::FirstUse> sets;
    if (card_attention) {
        sets.push_back({"card attention", [&r](std::string& why) {
                            return r.card_attn.ensure_kernels(r.card.dev(), r.driver, r.mme_attn, r.cfg->elfs, &why);
                        }});
    }
    bool        walk = false;
    std::string err;
    if (r.mtp != nullptr && drafts::full_walk_from_env(walk, &err) && walk) {
        sets.push_back({"draft walk", [&r](std::string& why) { return card_walk::load_kernels(r, why); }});
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!boot_kernels::load_first_use(sets, err)) std::fprintf(stderr, "[WARN] rank %u boot kernels: %s\n", r.rank, err.c_str());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r.rank == 0u) {
        std::fprintf(stderr, "[INFO] boot kernels: %zu first use sets loaded at boot in %.1f ms\n", sets.size(), ms);
    }
}

// The kernels prewarm_kernels leaves to their first use (banz/core/boot_kernels.hpp).
template <class R>
void load_boot_kernels(R& r, bool loop, bool drafter_loop, bool indexer, bool card_attention) {
    auto& dev = r.card.dev();
    if (!boot_kernels::on() || !dev.is_open() || r.cfg == nullptr) return;
    std::string err;
    if (!boot_kernels::load(dev, r.driver, r.cfg->elfs, r.rank, loop ? &r.compact_moe : nullptr,
                            loop && drafter_loop && r.mtp != nullptr ? &r.mtp_compact_moe : nullptr,
                            indexer && r.cfg->indexer ? &r.mme_indexer : nullptr, err)) {
        std::fprintf(stderr, "[WARN] rank %u boot kernels: %s\n", r.rank, err.c_str());
    }
    if (boot_kernels::first_use_on()) load_first_use_kernels(r, card_attention);
}

// The head's sliced templates of the plan `ops` for 1, 2, 4 and 8 rows.
template <class Ops, class Kept>
void warm_head_slices(const Ops& ops, const HeadSpec& names, Kept& kept) {
    if (!kept.empty()) return;
    for (size_t i = ops.size(); i-- > 0u;) {
        const auto& op = ops[i];
        if (op.layer_idx != names.layer || op.op_name != names.head || op.op_kind != banz::StepOpKind::MME || op.rmw_fused) continue;
        const ge::MmeShapeKey& s = op.mme_shape;
        if (s.k == 0u || s.n == 0u || s.batch > 1u || s.trans_a != 0u || s.trans_b != 1u || s.dtype != ge::MmeDType::BF16 ||
            s.out_dtype != ge::MmeDType::FP32) {
            return;
        }
        for (const uint32_t rows : {1u, 2u, 4u, 8u}) {
            const SlimLmHeadKey key{rows, s.k, s.n};
            if (kept.find(key) != kept.end()) continue;
            auto made = mme::build_template(mme::bf16_shape(rows, s.k, s.n, ::ge::MmeDType::FP32), {}, nullptr);
            if (made) kept.emplace(key, std::move(*made));
        }
        return;
    }
}

// What a planned bucket warms.
struct BucketWarm {
    bool     dense     = false, dual = false;  // the FP8 dense jobs, over both matrix engines
    bool     mixes     = false;                // the mixing stages' matrix jobs, from `mixes_rows` rows on
    uint32_t mixes_rows = 0u;
    bool     head      = false;  // the head's slices
    bool     key_index = false, attention = false, key_prep = false;  // plan indices
};

// One planned bucket at the start: matrix templates and plan indices without a chain, so no large prompt bucket pushes a
// writing step's chains out. `direct(err)` attaches the bucket to the direct decode.
template <class R, class D, class Direct>
void warm_planned_bucket(R& r, uint32_t rows, D& d, uint64_t arena, const BucketWarm& on, const Direct& direct) {
    auto& dev = r.card.dev();
    if (!dev.is_open()) return;
    std::string ign;
    if (on.dense && r.dense_fp8.ready) (void)r.dense_fp8.precompile_bucket(rows, ::ge::MmeMemorySpace::HBM, on.dual, &ign);
    if (on.mixes && r.hc_mixes_mme.ready && rows >= on.mixes_rows) (void)r.hc_mixes_mme.precompile_bucket(rows, &ign);
    if (on.head) warm_head_slices(d.trace().ops, R::kHead, r.slim_lm_head_tmpls);
    if (r.cfg == nullptr || arena == 0ULL) return;
    banz::LiveStepBuffers& bufs = d.step_buffers(arena);
    if (on.key_index && r.cfg->indexer) (void)r.mme_idx.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
    if (on.attention) (void)r.mme_attn.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
    if (on.key_prep) (void)r.kv_prep_fused.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
    if (r.direct_decode_live.ready && r.direct_decode.supports_bucket(rows)) (void)direct(&ign);
}

}  // namespace banz::core::session
