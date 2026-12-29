// SPDX-License-Identifier: Apache-2.0
#pragma once
// A step part that runs an op group of whole layers itself: on the layers of its mask the planned ops it stands for do
// not run, and its own launch goes out right behind the op before them. No model: names come in as tests on an op's name.
#include "banz/core/session/step_hooks.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

namespace banz::core::session {

struct LayerPart {
    using NameTest = bool (*)(const std::string& op);

    std::span<const uint8_t> layers;    // by layer: the part runs it. The plan that owns it outlives the step
    std::span<const uint8_t> no_drain;  // of these, the layers whose launch does not wait for the op before it
    NameTest                 replaces = nullptr;  // the planned ops the part stands for
    NameTest                 behind   = nullptr;  // the op its launch follows
    bool                     alone    = false;    // hooks set before the part's are not asked behind that op

    static bool on(std::span<const uint8_t> mask, int32_t layer) noexcept {
        return layer >= 0 && static_cast<size_t>(layer) < mask.size() && mask[static_cast<size_t>(layer)] != 0u;
    }
    bool skips(const banz::OpDispatchRecord& rec) const { return on(layers, rec.layer_idx) && replaces(rec.op_name); }
    bool launches(const banz::OpDispatchRecord& rec) const { return on(layers, rec.layer_idx) && behind(rec.op_name); }
    // The mask first: most ops are asked about and few are the part's.
    bool drains(const banz::OpDispatchRecord& rec) const { return !on(no_drain, rec.layer_idx) && launches(rec); }
    bool overlaps(const banz::OpDispatchRecord& rec) const { return on(no_drain, rec.layer_idx) && launches(rec); }
    // Whether a layer's launch waits for the op before it (`waits`), or does not.
    bool any(bool waits) const noexcept {
        for (size_t l = 0u; l < layers.size(); ++l) {
            if (layers[l] != 0u && on(no_drain, static_cast<int32_t>(l)) != waits) return true;
        }
        return false;
    }
};

// Hangs `part` on `h`; `launch(rec, err)` runs a layer. The caller has kept the hooks (keep_hooks).
template <class Launch>
inline void take_layers(banz::StepOpHooks& h, const LayerPart& part, Launch launch) {
    using Rec = banz::OpDispatchRecord;
    h.skip = [orig = std::move(h.skip), part](const Rec& rec) { return (orig && orig(rec)) || part.skips(rec); };
    if (part.any(/*waits=*/true)) {
        h.sync_after = [orig = std::move(h.sync_after), part](const Rec& rec) { return (orig && orig(rec)) || part.drains(rec); };
    }
    if (part.any(/*waits=*/false)) {
        h.async_after = [orig = std::move(h.async_after), part](const Rec& rec) {
            return (orig && orig(rec)) || part.overlaps(rec);
        };
    }
    h.after = [orig = std::move(h.after), part, launch = std::move(launch)](const Rec& rec, std::string* e) -> bool {
        const bool mine = part.launches(rec);
        if (orig && !(mine && part.alone) && !orig(rec, e)) return false;
        return !mine || launch(rec, e);
    };
}

// Whether a row of the step hangs in a draft tree: the third word of its row meta (four a row), as the host wrote it.
template <class Slab>
inline bool rows_in_tree(const Slab& slab, uint32_t rows) {
    const auto&  s = slab.slice(0u);
    const size_t n = std::min<size_t>(s.seq_meta_bytes / 16u, rows);
    const auto*  m = reinterpret_cast<const int32_t*>(slab.data() + s.seq_meta_offset);
    for (size_t j = 0u; j < n; ++j) {
        if (m[j * 4u + 2u] != 0) return true;
    }
    return false;
}

// The attention's step: its rows' slots and every layer's row meta as the host wrote them, and the key list of each
// layer that owns one (`list_slice[i] == i`), so its planner reads no card memory for them.
template <class Attn, class BucketPlan, class ListSlices>
inline void begin_attention_step(Attn& attn, const BucketPlan* bp, const ListSlices& list_slice, StepInts row_slots) {
    attn.begin_step();
    if (row_slots.there) attn.set_host_row_slots(row_slots.at, row_slots.n);
    if (bp == nullptr || bp->slab == nullptr) return;
    const auto* base = bp->slab->data();
    for (size_t i = 0u; i < bp->views.kv.size(); ++i) {
        const auto& s = bp->slab->slice(i);
        attn.set_host_seq_meta(bp->views.kv[i].meta_va, reinterpret_cast<const int32_t*>(base + s.seq_meta_offset),
                               s.seq_meta_bytes / sizeof(int32_t));
        if (i >= list_slice.size() || list_slice[i] != i || s.mask_bytes == 0u) continue;
        attn.set_host_mask_list(bp->views.kv[i].mask_va, reinterpret_cast<const int32_t*>(base + s.mask_offset),
                                s.mask_bytes / sizeof(int32_t));
    }
}

}  // namespace banz::core::session
