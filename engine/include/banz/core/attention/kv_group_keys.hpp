// SPDX-License-Identifier: Apache-2.0
#pragma once
// Key lists once a KV group (switch BANZ_ATTN_GROUP_KEYS, off by default; core/GROUPKEYS_RESULT.md). Layers that read
// the same compressed rows (kv source), attend the same pick list (list source) at the same ratio get byte equal key
// lists in a step: the first layer of such a run makes them on the card, the rest read them. Group facts come from the
// model spec; the bound launches are checked too, and a layer whose picks or tables differ from its run's makes its
// own list. A layer's seq_meta is a slice of its own, but its bytes follow the window and the ratio only, so its
// address is left out of the check while the window is in it. Nothing here names a model.

#include "banz/core/switch_text.hpp"
#include "banz/core/attention/card_attn.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace banz::core {

inline constexpr const char* kEnvAttnGroupKeys = "BANZ_ATTN_GROUP_KEYS";

// Exactly "1" turns it on; unset or anything else keeps a key list on every layer.
inline bool attn_group_keys_on() noexcept { return ::banz::core::sw::is_one(kEnvAttnGroupKeys); }

// What the spec says about one layer's list inputs (-1: none; a layer without both sources lists alone).
struct KvGroupSpecFacts {
    int32_t  kv_source   = -1;
    int32_t  list_source = -1;
    uint32_t ratio       = 0u;

    bool shares() const noexcept { return kv_source >= 0 && list_source >= 0 && ratio > 0u; }
    bool same_group(const KvGroupSpecFacts& o) const noexcept {
        return kv_source == o.kv_source && list_source == o.list_source && ratio == o.ratio;
    }
};

// Facts of layers [0, n) from a spec with kv_source_of, list_source_of and compress_ratio (ModelGraphSpec). Without
// shared lists (no on card indexer) every layer attends a list of its own, so nothing is shared.
template <typename Spec>
std::vector<KvGroupSpecFacts> kv_group_facts_from_spec(const Spec& spec, uint32_t n, bool shared_lists) {
    std::vector<KvGroupSpecFacts> f(n);
    for (uint32_t l = 0u; l < n; ++l) {
        f[l].kv_source   = spec.kv_source_of(l);
        f[l].list_source = shared_lists ? spec.list_source_of(l) : -1;
        f[l].ratio       = spec.compress_ratio(l);
    }
    return f;
}

enum class KvGroupRole : uint8_t {
    kOwn = 0u, // no group (window only layer, or no shared list): makes its own list
    kFirst,    // makes the list its run reads
    kReuse,    // reads the list of `source`
    kRefused,  // the spec puts it in its neighbour's group, the bound launch disagrees: makes its own list
};

enum class KvGroupRefusal : uint8_t {
    kNone = 0u,
    kPicksDiffer,    // another pick list than its group's
    kBindingDiffers, // block table, row slots, window, ring or pool differ
    kUnbound,        // a list input is not bound (address 0)
    kCount
};

inline const char* kv_group_refusal_name(KvGroupRefusal r) noexcept {
    static constexpr std::array<const char*, static_cast<size_t>(KvGroupRefusal::kCount)> kNames = {
        "none", "picks_differ", "binding_differs", "unbound"};
    const size_t i = static_cast<size_t>(r);
    return i < kNames.size() ? kNames[i] : "unknown";
}

struct KvGroupPlan {
    std::vector<uint32_t>       source;  // per layer: the layer whose list it reads (itself when it makes one)
    std::vector<KvGroupRole>    role;
    std::vector<KvGroupRefusal> why;
    uint32_t                    groups  = 0u; // list makers that serve a group (kFirst)
    uint32_t                    reuse   = 0u;
    uint32_t                    refused = 0u;
};

// Equal list inputs apart from the seq_meta address (see the header note).
inline bool kv_group_same_binding(const CardAttnListKey& a, const CardAttnListKey& b) noexcept {
    CardAttnListKey x = a;
    x.seq_meta_va     = b.seq_meta_va;
    return x.same_list(b);
}

inline bool kv_group_bound(const CardAttnListKey& k) noexcept {
    return k.list_va != 0ULL && k.block_table_va != 0ULL && k.row_slots_va != 0ULL && k.seq_meta_va != 0ULL;
}

inline KvGroupRefusal kv_group_refusal(const CardAttnListKey& k, const CardAttnListKey& prev) noexcept {
    if (!kv_group_bound(k) || !kv_group_bound(prev)) return KvGroupRefusal::kUnbound;
    if (k.list_va != prev.list_va) return KvGroupRefusal::kPicksDiffer;
    return kv_group_same_binding(k, prev) ? KvGroupRefusal::kNone : KvGroupRefusal::kBindingDiffers;
}

// Role of layer `l` against layer l - 1 (already placed). A layer joins only its direct predecessor's run, so a list is
// read in the step and run it was made, before another maker overwrites the shared list buffer.
inline KvGroupRole kv_group_role_of(const std::vector<KvGroupSpecFacts>& f, const std::vector<CardAttnListKey>& k,
                                    const KvGroupPlan& p, size_t l, KvGroupRefusal& why) noexcept {
    why = KvGroupRefusal::kNone;
    if (!f[l].shares()) return KvGroupRole::kOwn;
    const bool joins_spec = l > 0u && f[l - 1u].shares() && f[l].same_group(f[l - 1u]);
    if (!joins_spec) return KvGroupRole::kFirst;
    why = kv_group_refusal(k[l], k[l - 1u]);
    if (why == KvGroupRefusal::kNone) return KvGroupRole::kReuse;
    if (p.role[l - 1u] == KvGroupRole::kRefused && why != KvGroupRefusal::kUnbound) {
        why = KvGroupRefusal::kNone; // its refused predecessor wrote other lists: this one starts over
        return KvGroupRole::kFirst;
    }
    return KvGroupRole::kRefused;
}

// The plan for layers in chain order. Mismatched lengths share nothing (every layer its own list).
inline KvGroupPlan kv_group_plan(const std::vector<KvGroupSpecFacts>& facts, const std::vector<CardAttnListKey>& keys) {
    KvGroupPlan  p{};
    const size_t n = facts.size();
    p.source.resize(n);
    p.role.assign(n, KvGroupRole::kOwn);
    p.why.assign(n, KvGroupRefusal::kNone);
    for (size_t l = 0u; l < n; ++l) {
        p.source[l] = static_cast<uint32_t>(l);
        if (keys.size() != n) continue;
        p.role[l] = kv_group_role_of(facts, keys, p, l, p.why[l]);
        if (p.role[l] == KvGroupRole::kReuse) p.source[l] = p.source[l - 1u];
        p.groups += p.role[l] == KvGroupRole::kFirst ? 1u : 0u;
        p.reuse += p.role[l] == KvGroupRole::kReuse ? 1u : 0u;
        p.refused += p.role[l] == KvGroupRole::kRefused ? 1u : 0u;
    }
    return p;
}

// Layer `l`'s maker did not make its list on the card (its launch fell back): `l` makes the lists and the rest of its
// run reads `l`'s instead.
inline void kv_group_restart(std::vector<uint32_t>& source, uint32_t l) noexcept {
    if (l >= source.size() || source[l] == l) return;
    const uint32_t old = source[l];
    for (size_t j = l; j < source.size() && source[j] == old; ++j) source[j] = l;
}

// The card form's list runs (card_attn.hpp keys a run by the seq_meta address as well, and every bound layer has a
// seq_meta slice of its own, so no run holds two layers). With the switch on a layer joins its predecessor's run on
// equal bound inputs apart from that address: its seq_meta bytes follow the window (in the key) and the ratio, and the
// binding shares a block table only between layers of one kv source and ratio (the bucket tables of the session).
// Off: card_attn_list_sources as before.
inline std::vector<uint32_t> kv_group_card_sources(const std::vector<CardAttnListKey>& keys) {
    if (!attn_group_keys_on()) return card_attn_list_sources(keys);
    std::vector<uint32_t> src(keys.size(), 0u);
    for (size_t i = 0u; i < keys.size(); ++i) {
        const bool joins = i > 0u && kv_group_bound(keys[i]) && kv_group_same_binding(keys[i], keys[i - 1u]);
        src[i]           = joins ? src[i - 1u] : static_cast<uint32_t>(i);
    }
    return src;
}

// Whether layer `l` reads another layer's list under `source` (empty: switch off, every layer makes its own).
inline bool kv_group_reads_list(const std::vector<uint32_t>& source, uint32_t l) noexcept {
    return l < source.size() && source[l] != l;
}

} // namespace banz::core
