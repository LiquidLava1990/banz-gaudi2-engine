// SPDX-License-Identifier: Apache-2.0
#pragma once
// Writing step attention wholly on the card for a step path (switch BANZ_CORE_CARD_ATTN, off by default;
// the decisions live in banz/core/attention/card_attn.hpp, the design in core/sheets/card_attention.md). For every
// layer the host planned path covers, one chain is prepared once per row count and launched behind the layer's q_rope
// with no host work in between: the on-card key list on the first layer of each run of layers with the same list
// inputs (the others read its lists), then route b over the step's rows (gather the row's 640 keys, QK, softmax, PV,
// merge with the sink; DdBatchedMmeAttn). No host tile plan and no read back of the picks. The binder
// reads the host path's layer bindings; a model gives its two kernel files and its page format (CardAttnFacts).

#include "banz/attn_softmax4.hpp"
#include "banz/core/attention/card_attn.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/attention/kv_group_keys.hpp"
#include "banz/core/attention/kv_slot_list.hpp"
#include "banz/core/attention/kv_slot_list_check.hpp"
#include "banz/core/attention/dd_mme_attn.hpp"
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/direct/ops.hpp"
#include "banz/core/key_search/idx_score_mme_card.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace banz::core::direct {

using attention::MmeAttnCache;
using attention::MmeAttnLayerPlan;
using attention::MmeAttnPlanIndex;

// What a model gives: the kernel files of the merge and the scalar key list, and whether its stored pages hold 4 bits.
struct CardAttnFacts {
    const char* merge_file   = "";
    const char* keylist_file = "";
    bool        fp4_pages    = false;
};

inline constexpr uint32_t kCardAttnMaxRows = 144u;          // 24 chats of 6 rows
inline constexpr uint64_t kCardAttnSramCap = 43ULL << 20u;  // the host path's own prompt tiles reach 43.08 MiB of it

// The lists one run of layers shares: [keys, rows] I32 page and slot, [keys / 32, rows] U32 mask.
struct CardAttnLists {
    uint64_t pb   = 0ULL;
    uint64_t sl   = 0ULL;
    uint64_t mask = 0ULL;
};

inline uint64_t card_attn_list_bytes(uint32_t rows, uint32_t keys) noexcept {
    const uint64_t one = dd_align_up(uint64_t(rows) * keys * 4ULL, 256ULL);
    return one * 2ULL + dd_align_up(uint64_t(rows) * (keys / 32u) * 4ULL, 256ULL);
}

inline CardAttnLists card_attn_lists_at(uint64_t base, uint32_t rows, uint32_t keys) noexcept {
    const uint64_t one = dd_align_up(uint64_t(rows) * keys * 4ULL, 256ULL);
    return CardAttnLists{base, base + one, base + 2ULL * one};
}

inline ::banz::core::CardAttnListKey card_attn_list_key(const MmeAttnLayerPlan& lp) noexcept {
    ::banz::core::CardAttnListKey k{};
    k.list_va          = tpc_tensor_va(lp.list_t);
    k.seq_meta_va      = tpc_tensor_va(lp.seq_meta_t);
    k.block_table_va   = tpc_tensor_va(lp.block_table_t);
    k.row_slots_va     = tpc_tensor_va(lp.row_slots_t);
    k.window           = lp.sliding_window;
    k.ring_rows        = lp.ring_rows;
    k.ring_slots       = lp.ring_slots;
    k.block_tokens     = lp.block_tokens;
    k.num_cache_blocks = lp.num_cache_blocks;
    k.list_width       = lp.list_width;
    return k;
}

// Everything one row count needs: route b's plan (shape, tiles, kernels, templates), the key list kernel, the covered
// layers in chain order, the layer each one reads its lists from, and those lists.
struct CardAttnRowsPlan {
    uint32_t                              rows = 0u;
    DdMmeAttnPlan                         plan{};
    DdShortMlaTemplates                   short_mla_tmpls{};
    DirectDecodeKernelEntry               keylist{};
    std::vector<const MmeAttnLayerPlan*>  layers;
    std::vector<uint32_t>                 sources;
    std::vector<CardAttnLists>            lists; // by layer: its source's lists
};

// Covered layers of `pi` in chain order.
inline std::vector<const MmeAttnLayerPlan*> card_attn_layers(const MmeAttnPlanIndex& pi) {
    std::vector<const MmeAttnLayerPlan*> out;
    for (size_t lid = 0u; lid < pi.layer_mask.size(); ++lid) {
        const auto it = pi.layers.find(static_cast<int32_t>(lid));
        if (pi.layer_mask[lid] != 0u && it != pi.layers.end()) out.push_back(&it->second);
    }
    return out;
}

// Groups the layers and places each run's lists in the HBM block at `lists_base`; false when a layer misses a key
// list input or holds more list entries than a row's keys.
inline bool card_attn_bind_layers(CardAttnRowsPlan& rp, std::vector<const MmeAttnLayerPlan*> layers,
                                  uint64_t lists_base, std::string* err) {
    std::vector<::banz::core::CardAttnListKey> keys;
    for (const MmeAttnLayerPlan* lp : layers) {
        const ::banz::core::CardAttnListKey k = card_attn_list_key(*lp);
        if (k.list_va == 0ULL || k.seq_meta_va == 0ULL || k.block_table_va == 0ULL || k.row_slots_va == 0ULL ||
            lp->list_width > rp.plan.shape.keys_per_row) {
            if (err != nullptr) *err = "card_attn: layer " + std::to_string(lp->layer_idx) + " has no full key list input";
            return false;
        }
        keys.push_back(k);
    }
    rp.layers  = std::move(layers);
    rp.sources = ::banz::core::kv_group_card_sources(keys);
    rp.lists.assign(rp.layers.size(), CardAttnLists{});
    const uint64_t step = card_attn_list_bytes(rp.rows, rp.plan.shape.keys_per_row);
    uint64_t       next = lists_base;
    for (size_t i = 0u; i < rp.layers.size(); ++i) {
        if (rp.sources[i] == i) {
            rp.lists[i] = card_attn_lists_at(next, rp.rows, rp.plan.shape.keys_per_row);
            next += step;
        } else {
            rp.lists[i] = rp.lists[rp.sources[i]];
        }
    }
    return true;
}

// The key list launch of layer `i` (a run's first layer): its lists from the sink launch's own inputs.
inline bool card_attn_keylist_op(const CardAttnRowsPlan& rp, size_t i, ::ge::ChainOpSpec& op, std::string* err) {
    const MmeAttnLayerPlan& lp = *rp.layers[i];
    DdKvKeylistParams       kp{};
    kp.kernel           = rp.keylist;
    kp.row_slots        = lp.row_slots_t;
    kp.seq_meta         = lp.seq_meta_t;
    kp.sparse_list      = lp.list_t;
    kp.block_table      = lp.block_table_t;
    kp.out_pb_va        = rp.lists[i].pb;
    kp.out_sl_va        = rp.lists[i].sl;
    kp.out_mask_va      = rp.lists[i].mask;
    kp.rows             = rp.rows;
    kp.keys_per_row     = rp.plan.shape.keys_per_row;
    kp.mode             = kDdKvKeylistModeSparse;
    kp.win_size         = lp.sliding_window;
    kp.ring_rows        = lp.ring_rows;
    kp.ring_slots       = lp.ring_slots;
    kp.block_tokens     = lp.block_tokens;
    kp.num_cache_blocks = lp.num_cache_blocks;
    kp.wait_mask        = 0u;
    kp.signal_slot      = rp.plan.keylist_slot();
    return build_dd_kv_keylist_tpc_op(kp, op, err);
}

// Layer `i`'s whole chain: the key list (run starts only), then route b on the run's lists, q and out of the layer.
// When `short_mla` is supplied on a host-list layer (`!src`) with BANZ_CORE_DD_SHORT_MLA=1, resolves missing
// 6x128 QK/PV templates from `rp.short_mla_tmpls` without weakening `exact_image_verified` and fails closed otherwise.
inline bool card_attn_layer_ops(const CardAttnRowsPlan& rp, size_t i, std::vector<::ge::ChainOpSpec>& ops,
                                std::string* err, DdShortMlaStep* short_mla = nullptr,
                                bool* out_used_short_mla = nullptr) {
    ops.clear();
    if (out_used_short_mla != nullptr) *out_used_short_mla = false;
    if (i >= rp.layers.size()) {
        if (err != nullptr) *err = "card_attn: no such layer";
        return false;
    }
    const MmeAttnLayerPlan& lp  = *rp.layers[i];
    const CardAttnLists&    ls  = rp.lists[i];
    const bool              src = rp.sources[i] == i;
    DdMmeAttnPlan           plan = rp.plan;
    plan.gather_pb_va            = ls.pb;
    plan.gather_sl_va            = ls.sl;
    plan.mask_va                 = ls.mask;
    DdMmeAttnBindings b{};
    b.k_cache          = lp.k_cache_t;
    b.win_cache        = lp.win_cache_t;
    b.out              = lp.out_t;
    b.attn_sink        = lp.attn_sink_t;
    b.q_va             = lp.q_va;
    b.gather_pb_va     = ls.pb;
    b.gather_sl_va     = ls.sl;
    b.mask_va          = ls.mask;
    b.scale_log2e_bits = lp.scale_log2e_bits;
    // The producer and G0 must use the same window, including when the
    // caller reserves the upper slots for an in-chain collective.
    const DdMmeAttnChainSlots slots =
        src ? DdMmeAttnChainSlots::paged_with_keylist(true, plan.tpc_slot_end)
            : DdMmeAttnChainSlots::paged(true, plan.tpc_slot_end);
    if (slots.tpc_slots.empty()) {
        if (err != nullptr) *err = "card_attn: insufficient TPC signal slots";
        return false;
    }
    if (src) {
        ::ge::ChainOpSpec kl{};
        if (!card_attn_keylist_op(rp, i, kl, err)) return false;
        ops.push_back(std::move(kl));
    }
    // Split form: the chain starts after q_rope's own chain, so the first QK needs no q wait inside it.
    DdMmeAttnChain ch{};
    DdShortMlaStep* live = nullptr;
    std::optional<DdShortMlaStep> local_live;
    if (!src && short_mla != nullptr && dd_short_mla_enabled()) {
        local_live.emplace(*short_mla);
        if (local_live->qk128 == nullptr && local_live->pv128 == nullptr &&
            rp.short_mla_tmpls.ready(plan.shape.heads, plan.shape.head_dim)) {
            local_live->qk128 = rp.short_mla_tmpls.qk_ptr();
            local_live->pv128 = rp.short_mla_tmpls.pv_ptr();
        }
        live = &*local_live;
    }
    if (!DdBatchedMmeAttn::emit_batched_mme_attn(plan, b, slots, ch, err, live)) return false;
    if (live != nullptr && out_used_short_mla != nullptr) {
        *out_used_short_mla = dd_short_mla_chain_selected(plan, ch);
    }
    ops.insert(ops.end(), ch.ops.begin(), ch.ops.end());
    return true;
}

// Row split and tiles of `rows` on the host path's attention scratch [sram_base, sram_base + sram_free).
inline bool card_attn_plan_rows(const ::banz::core::MmeAttnShape& attn, uint32_t rows, uint32_t keys,
                                uint64_t sram_base, uint64_t sram_free, CardAttnRowsPlan& rp, std::string* err) {
    rp.rows          = rows;
    rp.plan.any_rows = true;
    if (!DdMmeAttnShape::plan_rows(attn, rows, keys, sram_free, rp.plan.shape, err)) return false;
    return DdMmeAttnSramLayout::build_at(sram_base, sram_free, rp.plan.shape, rp.plan.sram, err);
}

// The keys a row needs over the covered layers: the widest list as route b's key bucket.
inline uint32_t card_attn_keys(const std::vector<const MmeAttnLayerPlan*>& layers) noexcept {
    uint32_t widest = 0u;
    for (const MmeAttnLayerPlan* lp : layers) widest = std::max(widest, lp->list_width);
    return widest == 0u ? 0u : DdMmeAttnShape::select_key_bucket(widest);
}

// The gather build of this page format reads the layer's pool view (a layer that lists no stored row keeps a BF16 view).
inline bool card_attn_reads_pages(const MmeAttnLayerPlan& lp, uint32_t head_dim, bool fp4_pages) noexcept {
    return attention::kv_gather_reads(lp.k_cache_t.dim_0_size, lp.k_cache_t.dim_1_size, head_dim, fp4_pages);
}

inline uint32_t card_attn_window(const std::vector<const MmeAttnLayerPlan*>& layers) noexcept {
    uint32_t w = 0u;
    for (const MmeAttnLayerPlan* lp : layers) w = std::max(w, lp->sliding_window);
    return w;
}

// Card side: kernels, templates, lists and prepared chains per (host plan, row count), and the per layer launch.
class CardAttnCache {
public:
    explicit CardAttnCache(const CardAttnFacts& facts) : model_(facts) {}

    // The plan this step runs on the card, or nullptr when the host path serves it; every step counts one reason.
    template <class Driver>
    CardAttnRowsPlan* admit(::ge::DirectScalCard& dev, Driver& d, MmeAttnCache& host, const MmeAttnPlanIndex& pi,
                            const std::string& elfs, ::banz::core::CardAttnStepFacts facts, uint32_t rank) {
        const std::vector<const MmeAttnLayerPlan*> layers = card_attn_layers(pi);
        facts.bucket_rows = pi.rows;
        facts.max_rows    = kCardAttnMaxRows;
        facts.window      = card_attn_window(layers);
        ::banz::core::CardAttnRefusal why = ::banz::core::card_attn_admit(facts);
        Built* chosen = nullptr;
        if (why == ::banz::core::CardAttnRefusal::kNone) {
            why = ::banz::core::CardAttnRefusal::kNoPlan;
            for (uint32_t rows : ::banz::core::card_attn_row_tries(facts.active_rows, facts.bucket_rows)) {
                Built* b = built_for(dev, d, host, pi, layers, elfs, rows, rank);
                if (b != nullptr) {
                    if (rank == 0u) list_proof_.step(rows, ::banz::core::slot_list_vector());
                    begin_check(*b, rank);
                    chosen = b;
                    why    = ::banz::core::CardAttnRefusal::kNone;
                    break;
                }
            }
        }
        counts_.add(why);
        report(rank);
        return chosen != nullptr ? &chosen->rp : nullptr;
    }

    // The kernels, once; false with the reason, also on later calls. Called at boot or
    // by the first plan: a load after the boot plans voids every bucket's plans.
    template <class Driver>
    bool ensure_kernels(::ge::DirectScalCard& dev, Driver& d, MmeAttnCache& host, const std::string& elfs,
                        std::string* err) {
        if (!kernels_tried_) {
            kernels_tried_ = true;
            kernels_ok_    = load_kernels(dev, d, host, elfs, &kernels_why_);
        }
        if (!kernels_ok_ && err != nullptr) *err = kernels_why_;
        return kernels_ok_;
    }

    // Launches layer `lid`'s prepared chain behind what the step has launched so far; no wait, no host work.
    bool launch_layer(::ge::DirectScalCard& dev, CardAttnRowsPlan& rp, int32_t lid, std::string* err) {
        Built* b = owner_of(rp);
        if (b == nullptr || lid < 0 || static_cast<size_t>(lid) >= b->chain_of.size() || b->chain_of[size_t(lid)] < 0) {
            if (err != nullptr) *err = "card_attn: layer " + std::to_string(lid) + " has no prepared chain";
            return false;
        }
        const ::ge::PreparedChain* ch = &b->chains[size_t(b->chain_of[size_t(lid)])];
        return dev.launch_chains_batch_async(&ch, 1u, err) && (!b->checking || check_layer(dev, *b, lid, err));
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : built_) free_built(dev, *kv.second);
        built_.clear();
        for (OwnedKernel& k : owned_) {
            if (dev.is_open() && !k.borrowed && k.kern.text_alloc.valid()) dev.free_hbm(k.kern.text_alloc);
            k = OwnedKernel{};
        }
        kernels_tried_ = kernels_ok_ = false;
        kernels_why_.clear();
    }

    const ::banz::core::CardAttnCounts& counts() const noexcept { return counts_; }

private:
    struct Built {
        CardAttnRowsPlan                 rp{};
        ::ge::MmeDescriptorTemplate      qk{};
        ::ge::MmeDescriptorTemplate      pv{};
        ::ge::HbmAlloc                   lists{};
        std::vector<::ge::PreparedChain> chains;
        std::array<int32_t, 128>         chain_of{};
        bool                             ok = false;
        // Check mode (BANZ_KV_SLOT_LIST_CHECK): the lists of the scalar kernel, this step's tally.
        bool                         vector = false, checking = false;
        uint32_t                     checked = 0u;
        ::ge::HbmAlloc               check{};
        ::banz::core::SlotListTally  tally{};
    };
    struct OwnedKernel {
        KernelText     kern{};
        bool           borrowed = false;
    };
    using Key = std::tuple<const MmeAttnPlanIndex*, uint64_t, uint32_t, bool>;  // plan, epoch, rows, vector key lists

    Built* owner_of(const CardAttnRowsPlan& rp) noexcept {
        for (auto& kv : built_) {
            if (&kv.second->rp == &rp) return kv.second->ok ? kv.second.get() : nullptr;
        }
        return nullptr;
    }

    template <class Driver>
    Built* built_for(::ge::DirectScalCard& dev, Driver& d, MmeAttnCache& host, const MmeAttnPlanIndex& pi,
                     const std::vector<const MmeAttnLayerPlan*>& layers, const std::string& elfs, uint32_t rows,
                     uint32_t rank) {
        const bool vector = ::banz::core::slot_list_vector();
        const Key  key{&pi, pi.epoch, rows, vector};
        auto      it = built_.find(key);
        if (it == built_.end()) {
            auto        b   = std::make_unique<Built>();
            std::string err;
            const auto  t0  = std::chrono::steady_clock::now();
            b->ok           = build(dev, d, host, layers, elfs, rows, vector, *b, &err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!b->ok) free_built(dev, *b);
            if (rank == 0u) print_build(*b, rows, ms, err);
            it = built_.emplace(key, std::move(b)).first;
        }
        return it->second->ok ? it->second.get() : nullptr;
    }

    template <class Driver>
    bool load_kernels(::ge::DirectScalCard& dev, Driver& d, MmeAttnCache& host, const std::string& elfs,
                      std::string* err) {
        const std::array<std::string, 5> names = {host.names.gather.file,
                                                 std::string(banz::attn_softmax_kernel()) + ".o", model_.merge_file,
                                                 model_.keylist_file, std::string(::banz::core::kSlotListVectorKernel) + ".o"};
        std::array<DirectDecodeKernelEntry, 5> got{};
        uint32_t                               gather_vectors = 1u;
        const auto wanted = [](size_t i) { return i < 3u || ::banz::core::slot_list_needs(i == 4u); };
        for (size_t i = 0u; i < names.size(); ++i) {
            if (!wanted(i)) continue;
            const std::string& file = names[i];
            const std::string sym  = file.substr(0u, file.size() - 2u);
            uint64_t          va = 0ULL, hash = 0ULL;
            bool              sv = false;
            const auto load = [&](const ::banz::core::KernelFile& from, std::string* why) {
                return host.load_one(dev, d, elfs, from, owned_[i].kern, owned_[i].borrowed, va, hash, sv, why);
            };
            const ::banz::core::KernelFile plain{sym.c_str(), file.c_str()};
            if (!(i == 0u ? attention::load_gather(plain, host.names.fast_gather, gather_vectors, load, err)
                          : load(plain, err))) {
                return false;
            }
            got[i] = DirectDecodeKernelEntry{va, hash, sv, -1};
        }
        kernels_ = DdMmeAttnKernels{got[0], got[1], got[2], gather_vectors};
        keylists_ = {got[3], got[4]};
        return kernels_.loaded() && (!wanted(3u) || got[3].valid()) && (!wanted(4u) || got[4].valid());
    }

    static bool compile(const ::ge::MmeShapeKey& key, ::ge::MmeMemorySpace a, ::ge::MmeDescriptorTemplate& dst,
                        std::string* err) {
        constexpr auto kSram = ::ge::MmeMemorySpace::SRAM;
        std::string    why;
        if (::banz::core::mme::build_into(dst, key, a, kSram, kSram, &why)) return true;
        if (err != nullptr) *err = "card_attn: MME template refused: " + why;
        return false;
    }

    static bool in_window(uint64_t va, uint64_t base, uint64_t bytes) noexcept {
        return va >= base && va < base + bytes;
    }

    template <class Driver>
    bool build(::ge::DirectScalCard& dev, Driver& d, MmeAttnCache& host,
               const std::vector<const MmeAttnLayerPlan*>& layers, const std::string& elfs, uint32_t rows, bool vector,
               Built& b, std::string* err) {
        const uint32_t keys = card_attn_keys(layers);
        if (layers.empty() || keys == 0u || !ensure_kernels(dev, d, host, elfs, err)) return false;
        const MmeAttnCache::SramSpan sp = MmeAttnCache::sram_span(dev, d.slots()[0]);
        const uint64_t               free_b = std::min(sp.avail, kCardAttnSramCap);
        if (sp.base == 0ULL || !card_attn_plan_rows(host.shape, rows, keys, sp.base, free_b, b.rp, err)) return false;
        const uint64_t sram_end = sp.base + b.rp.plan.sram.total_bytes;
        bool           q_sram   = false;
        for (const MmeAttnLayerPlan* lp : layers) {
            const bool here = in_window(lp->q_va, dev.sram_base_addr(), dev.sram_size_bytes());
            if (lp != layers.front() && here != q_sram) return fail(err, "card_attn: q of the layers in two memories");
            q_sram = here;
            if (in_window(lp->q_va, sp.base, sram_end - sp.base) ||
                in_window(tpc_tensor_va(lp->out_t), sp.base, sram_end - sp.base) ||
                !card_attn_reads_pages(*lp, host.shape.head_dim, model_.fp4_pages) || lp->rows < rows) {
                return fail(err, "card_attn: a layer's q, output or pages do not fit the card form");
            }
        }
        const auto mem_q = q_sram ? ::ge::MmeMemorySpace::SRAM : ::ge::MmeMemorySpace::HBM;
        if (!compile(b.rp.plan.shape.qk_key(), mem_q, b.qk, err) ||
            !compile(b.rp.plan.shape.pv_key(), ::ge::MmeMemorySpace::SRAM, b.pv, err)) {
            return false;
        }
        b.rp.plan.qk_tmpl = &b.qk;
        b.rp.plan.pv_tmpl = &b.pv;
        if (dd_short_mla_enabled() && rows == kDdMmeAttnMinRows) {
            const DdMmeAttnShape s128 = dd_short_mla_shape(host.shape.heads, host.shape.head_dim);
            std::string          ign;
            b.rp.short_mla_tmpls.qk_ready = compile(s128.qk_key(), mem_q, b.rp.short_mla_tmpls.qk, &ign);
            b.rp.short_mla_tmpls.pv_ready = compile(s128.pv_key(), ::ge::MmeMemorySpace::SRAM, b.rp.short_mla_tmpls.pv, &ign);
            b.rp.short_mla_tmpls.exact_image_verified = false;
        }
        b.rp.plan.kernels = kernels_;
        b.rp.keylist      = keylists_[vector ? 1u : 0u];
        b.vector          = vector;
        std::vector<::banz::core::CardAttnListKey> probe;
        for (const MmeAttnLayerPlan* lp : layers) probe.push_back(card_attn_list_key(*lp));
        const uint32_t runs = ::banz::core::card_attn_source_count(::banz::core::kv_group_card_sources(probe));
        b.lists = dev.alloc_hbm(uint64_t(runs) * card_attn_list_bytes(rows, keys), err);
        if (!b.lists.valid() || !card_attn_bind_layers(b.rp, layers, b.lists.dev_va, err)) return false;
        return prepare_chains(dev, b, err);
    }

    static bool fail(std::string* err, const char* why) {
        if (err != nullptr) *err = why;
        return false;
    }

    static bool prepare_chains(::ge::DirectScalCard& dev, Built& b, std::string* err) {
        b.chain_of.fill(-1);
        const ::ge::ChainBuildOptions opts = MmeAttnCache::mme_attn_chain_opts();
        std::vector<::ge::ChainOpSpec> ops;
        for (size_t i = 0u; i < b.rp.layers.size(); ++i) {
            const int32_t lid = b.rp.layers[i]->layer_idx;
            if (lid < 0 || static_cast<size_t>(lid) >= b.chain_of.size()) return fail(err, "card_attn: layer id");
            if (!card_attn_layer_ops(b.rp, i, ops, err)) return false;
            ::ge::PreparedChain ch{};
            if (!dev.prepare_chain(ops, ch, opts, err)) return false;
            b.chain_of[size_t(lid)] = static_cast<int32_t>(b.chains.size());
            b.chains.push_back(std::move(ch));
        }
        return true;
    }

    static void free_built(::ge::DirectScalCard& dev, Built& b) noexcept {
        if (!dev.is_open()) return;
        for (auto& ch : b.chains) {
            if (ch.valid()) dev.free_prepared_chain(ch);
        }
        b.chains.clear();
        if (b.lists.valid()) dev.free_hbm(b.lists);
        b.lists = ::ge::HbmAlloc{};
        if (b.check.valid()) dev.free_hbm(b.check);
        b.check = ::ge::HbmAlloc{};
    }

    // ---- Check mode of the key lists (banz/core/attention/kv_slot_list_check.hpp), card sessions only ----

    // Whether this step's lists are held against the scalar kernel's: the first vector steps of a plan, both kernels loaded.
    void begin_check(Built& b, uint32_t rank) {
        b.checking = b.vector && keylists_[0].valid() && b.checked < ::banz::core::slot_list_check_steps();
        if (!b.checking) return;
        ++b.checked;
        rank_   = rank;
        b.tally = ::banz::core::SlotListTally{};
    }

    // Layer `lid`'s chain is launched: a run's first layer makes its lists again with the scalar kernel and
    // compares; the last layer says the step's tally.
    bool check_layer(::ge::DirectScalCard& dev, Built& b, int32_t lid, std::string* err) {
        const size_t   i     = size_t(b.chain_of[size_t(lid)]);
        const uint32_t rows  = b.rp.rows;
        if (b.rp.sources[i] == i && !check_lists(dev, b, i, err)) return false;
        if (i + 1u != b.rp.layers.size()) return true;
        std::fprintf(stderr, "%s\n", b.tally.line(::banz::core::kSlotListVectorKernel, rank_, rows).c_str());
        return true;
    }

    // A wrong kernel may write up to one row past its lists: room behind each.
    static constexpr uint64_t kCheckRoom = 64ULL << 10u;

    bool check_lists(::ge::DirectScalCard& dev, Built& b, size_t i, std::string* err) {
        const uint32_t rows = b.rp.rows, keys = b.rp.plan.shape.keys_per_row, box = dd_ceil_div(rows, kDirectDecodeDefaultTpcCores);
        if (!b.check.valid()) b.check = dev.alloc_hbm(card_attn_list_bytes(rows, keys) + kCheckRoom, err);
        ::banz::core::SlotLists want(rows, keys), got(rows, keys);
        const CardAttnLists     scalar = card_attn_lists_at(b.check.dev_va, rows, keys);
        if (!b.check.valid() || !dev.wait_chain(err, 5000.0) || !run_list(dev, b, i, keylists_[0], scalar, err) ||
            !read_lists(dev, scalar, want, err) || !read_lists(dev, b.rp.lists[i], got, err)) {
            return false;
        }
        const int32_t lid = b.rp.layers[i]->layer_idx;
        b.tally.add(lid, ::banz::core::slot_list_diff(want, got, rows, keys, box));
        return true;
    }

    // Layer `i`'s key list launch alone, by `kernel` into `to`.
    static bool run_list(::ge::DirectScalCard& dev, const Built& b, size_t i, const DirectDecodeKernelEntry& kernel,
                         const CardAttnLists& to, std::string* err) {
        CardAttnRowsPlan rp = b.rp;
        rp.keylist          = kernel;
        rp.lists[i]         = to;
        std::vector<::ge::ChainOpSpec> ops(1u);
        if (!card_attn_keylist_op(rp, i, ops[0], err)) return false;
        ops[0].signal_sob_slot = 3;  // the slot a paged attention chain ends on
        return dev.launch_temp_chain_sync(ops, MmeAttnCache::mme_attn_chain_opts(), err, 10000.0);
    }

    static bool read_lists(::ge::DirectScalCard& dev, const CardAttnLists& at, ::banz::core::SlotLists& out, std::string* err) {
        return idx_mme_read_card(dev, at.pb, out.page.data(), out.page.size() * 4u, err) &&
               idx_mme_read_card(dev, at.sl, out.slot.data(), out.slot.size() * 4u, err) &&
               idx_mme_read_card(dev, at.mask, out.mask.data(), out.mask.size() * 4u, err);
    }

    static void print_build(const Built& b, uint32_t rows, double ms, const std::string& err) {
        const DdMmeAttnShape& sh = b.rp.plan.shape;
        if (!b.ok) {
            std::fprintf(stderr, "[CARD_ATTN] rows=%u refused: %s\n", rows, err.c_str());
            return;
        }
        std::fprintf(stderr,
                     "[CARD_ATTN] rows=%u groups=%u group_rows=%u keys=%u heads=%u layers=%zu sources=%u "
                     "sram_mib=%.1f build_ms=%.1f\n",
                     rows, sh.groups(), sh.group_rows, sh.keys_per_row, sh.heads, b.rp.layers.size(),
                     ::banz::core::card_attn_source_count(b.rp.sources),
                     double(b.rp.plan.sram.total_bytes) / 1048576.0, ms);
    }

    void report(uint32_t rank) const {
        uint64_t all = 0u;
        for (uint64_t n : counts_.by_reason) all += n;
        if (rank != 0u || all == 0u || (all & 1023u) != 1u) return;
        std::string line;
        for (size_t i = 0u; i < counts_.by_reason.size(); ++i) {
            line += std::string(" ") +
                    ::banz::core::card_attn_refusal_name(static_cast<::banz::core::CardAttnRefusal>(i)) + "=" +
                    std::to_string(counts_.by_reason[i]);
        }
        std::fprintf(stderr, "[CARD_ATTN] steps%s\n", line.c_str());
    }

    CardAttnFacts                         model_;
    std::map<Key, std::unique_ptr<Built>> built_;
    std::array<OwnedKernel, 5>            owned_{};
    DdMmeAttnKernels                      kernels_{};
    std::array<DirectDecodeKernelEntry, 2> keylists_{};  // the scalar key list kernel, the vector one
    uint32_t                              rank_ = 0u;    // for the check's lines
    ::banz::core::SlotListProof           list_proof_{"card_attn"};
    bool                                  kernels_tried_ = false;
    std::string                           kernels_why_;  // why the kernels did not load
    bool                                  kernels_ok_    = false;
    ::banz::core::CardAttnCounts          counts_{};
};

} // namespace banz::core::direct
