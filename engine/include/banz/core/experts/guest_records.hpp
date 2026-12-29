// SPDX-License-Identifier: Apache-2.0
#pragma once
// Where a card's second expert copies lie (BANZ_CORE_HOLDER_LIST): the weight loader reads each copy, a guest, from its
// owner's pack file into the room behind the layer's own expert records, at their stride (load/weight_upload.hpp
// RecordRoom). So copy k of a layer on a card is record n_local + k, which is its slot in the copy list too, and every
// reader of the layer's experts, at any chat count, reaches it as one more expert of the same tensor. No model names.

#include "banz/core/experts/holder_route.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::experts {

// One expert record's six parts on the card; 0 = not there.
struct ExpertRecordVas {
    uint64_t w1_weight_va = 0ULL;
    uint64_t w1_scale_va  = 0ULL;
    uint64_t w3_weight_va = 0ULL;
    uint64_t w3_scale_va  = 0ULL;
    uint64_t w2_weight_va = 0ULL;
    uint64_t w2_scale_va  = 0ULL;

    bool valid() const noexcept {
        return w1_weight_va != 0ULL && w1_scale_va != 0ULL && w3_weight_va != 0ULL && w3_scale_va != 0ULL &&
               w2_weight_va != 0ULL && w2_scale_va != 0ULL;
    }
};

// The experts `card` holds a copy of in `layer`, in slot order: the guests of the layer's room.
inline std::vector<uint32_t> guests_of(const HolderTable& t, uint32_t layer, uint32_t card) {
    std::vector<uint32_t> out;
    if (layer >= t.list.layers) return out;
    for (uint32_t i = t.list.layer_begin[layer]; i < t.list.layer_begin[layer + 1u]; ++i) {
        if (t.list.entries[i].extra == card) out.push_back(t.list.entries[i].expert);
    }
    return out;
}

// One card's guests, layer by layer in slot order, with the list they come from.
struct GuestRecords {
    std::shared_ptr<const HolderTable>        holders;
    std::vector<std::vector<ExpertRecordVas>> layers;  // [layer][k]: record n_local + k
    uint32_t                                  most = 0u;  // guests of the layer that has the most: rows a table adds

    const std::vector<ExpertRecordVas>& of(int32_t layer) const noexcept {
        static const std::vector<ExpertRecordVas> none;
        return layer >= 0 && size_t(layer) < layers.size() ? layers[size_t(layer)] : none;
    }
};

// The scale addresses of a layer's guests behind its own experts' (up: w1 then w3 an expert), `g.most` rows, 0 where the
// layer has fewer.
inline void add_guest_scales(const GuestRecords& g, int32_t layer, std::vector<uint64_t>& up, std::vector<uint64_t>& dn) {
    const std::vector<ExpertRecordVas>& rec = g.of(layer);
    for (uint32_t k = 0u; k < g.most; ++k) {
        const ExpertRecordVas v = k < rec.size() ? rec[k] : ExpertRecordVas{};
        up.insert(up.end(), {v.w1_scale_va, v.w3_scale_va});
        dn.push_back(v.w2_scale_va);
    }
}

// Whether record `i` lies `i` strides behind the first of two neighbours, part by part: one tensor then reaches it.
inline bool in_record_row(const ExpertRecordVas& first, const ExpertRecordVas& second, const ExpertRecordVas& r, uint64_t i) {
    for (uint64_t ExpertRecordVas::*part : {&ExpertRecordVas::w1_weight_va, &ExpertRecordVas::w1_scale_va, &ExpertRecordVas::w3_weight_va,
                                            &ExpertRecordVas::w3_scale_va, &ExpertRecordVas::w2_weight_va, &ExpertRecordVas::w2_scale_va}) {
        if (r.*part != first.*part + i * (second.*part - first.*part)) return false;
    }
    return true;
}

// The guests of `card` in the layers named, each looked up by `find(layer, expert)`; null with the reason when one is
// not on the card or not in the row of the layer's own records.
template <class Find>
inline std::shared_ptr<const GuestRecords> find_guest_records(std::shared_ptr<const HolderTable> t, uint32_t card,
                                                              const std::vector<uint32_t>& layers, Find&& find,
                                                              std::string& why) {
    auto out = std::make_shared<GuestRecords>();
    out->layers.resize(t->list.layers);
    for (uint32_t l : layers) {
        if (l >= t->list.layers) continue;
        const std::vector<uint32_t> guests = guests_of(*t, l, card);
        if (guests.empty()) continue;
        const ExpertRecordVas own[2] = {find(l, card), find(l, card + t->list.cards)};
        for (uint32_t e : guests) {
            const ExpertRecordVas v = find(l, e);
            if (!v.valid()) {
                why = std::string(kHolderListEnv) + ": the copy of expert " + std::to_string(e) + " of layer " +
                      std::to_string(l) + " is not on card " + std::to_string(card);
                return nullptr;
            }
            if (!in_record_row(own[0], own[1], v, t->n_local + out->layers[l].size())) {
                why = std::string(kHolderListEnv) + ": the copy of expert " + std::to_string(e) + " of layer " + std::to_string(l) +
                      " does not lie behind the layer's own records on card " + std::to_string(card);
                return nullptr;
            }
            out->layers[l].push_back(v);
        }
        out->most = std::max(out->most, static_cast<uint32_t>(out->layers[l].size()));
    }
    out->holders = std::move(t);
    return out;
}

}  // namespace banz::core::experts
