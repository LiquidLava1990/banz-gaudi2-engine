#pragma once
// The patch vocabulary of a step chain whose sites carry one flat tag: the site record, the values by tag, the table
// of found sites, the stand-in addresses a chain is compiled with, and the codec that finds them again in the
// compiled image (ecb_scan.hpp). A step chain names its tags (an enum from kNone = 0 to kCount) and its marks.
//
// A tag may stand for an expert weight instead of one address: such a site also names a slot of the step's expert
// list and a weight kind, and its stand-in addresses lie in a second range, `kinds` places a slot.
#include "banz/core/chain/patch_apply.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::core {

// The six weight tables of a gated expert: packed values and scales of its two up and one down matrix.
enum class ExpertWeightKind : uint8_t {
    kW1Pk  = 0u,
    kW1St  = 1u,
    kW3Pk  = 2u,
    kW3St  = 3u,
    kW2Pk  = 4u,
    kW2St  = 5u,
    kCount = 6u,
};
inline constexpr uint32_t kExpertWeightKinds = static_cast<uint32_t>(ExpertWeightKind::kCount);

template <class Tag>
struct SlotPatchSite {
    Tag      tag       = Tag::kNone;
    uint32_t offset_lo = kPatchInvalidOffset;
    uint32_t offset_hi = kPatchInvalidOffset;
    int64_t  addend    = 0LL;
    bool     is_srf    = false;
    uint8_t  exp_slot  = 0u;  // Slot of the step's expert list, for the expert weight tag
    uint8_t  exp_kind  = 0u;  // ExpertWeightKind, for the expert weight tag
};

template <class Tag>
struct TagPatchValues {
    static constexpr size_t kN = static_cast<size_t>(Tag::kCount);
    std::array<uint64_t, kN> va{};
    std::array<bool, kN>     has{};
    std::array<uint32_t, kN> srf{};  // Last: a chain without SRF sites reads the two above only

    bool operator==(const TagPatchValues&) const = default;

    void set_va(Tag tag, uint64_t v) noexcept { put(va, tag, v); }
    void set_srf(Tag tag, uint32_t v) noexcept { put(srf, tag, v); }

private:
    template <class T>
    void put(std::array<T, kN>& to, Tag tag, T v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx >= kN) return;
        to[idx]  = v;
        has[idx] = true;
    }
};

// The values by tag plus the expert weight addresses pick_slot_va reads: one table a kind, by expert id.
template <class Tag, Tag kSlotTag, size_t kMaxSlots>
struct SlotPatchValues : TagPatchValues<Tag> {
    static constexpr size_t kKinds = kExpertWeightKinds;
    std::array<const uint64_t*, kKinds> per_expert_vas{};
    uint32_t                            per_expert_count = 0u;
    std::array<int32_t, kMaxSlots>      slot_eids{};
    uint32_t                            num_slot_eids = 0u;

    // The tag is held only with all six tables and at least one expert.
    void set_per_expert_tables(const uint64_t* w1_pk, const uint64_t* w1_st, const uint64_t* w3_pk,
                               const uint64_t* w3_st, const uint64_t* w2_pk, const uint64_t* w2_st,
                               uint32_t n_local) noexcept {
        per_expert_vas   = {w1_pk, w1_st, w3_pk, w3_st, w2_pk, w2_st};
        per_expert_count = n_local;
        bool all         = n_local > 0u;
        for (const uint64_t* table : per_expert_vas) all = all && table != nullptr;
        this->has[static_cast<size_t>(kSlotTag)] = all;
    }
};

// The sites the scanner found in a chain's two images, and their patch. `Pick` is made from the values.
template <class Site, class Values, class Pick>
struct PatchTable {
    std::vector<Site> tpc_sites;
    std::vector<Site> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    bool apply(uint8_t* tpc_img, size_t tpc_bytes, uint8_t* mme_img, size_t mme_bytes, const Values& vals,
               size_t* patched_count = nullptr) const noexcept {
        return apply_patch_images(tpc_img, tpc_bytes, tpc_sites, mme_img, mme_bytes, mme_sites, Pick{vals},
                                  patched_count);
    }
    // The same after an earlier patch from `prev` (null: none): a site whose value is unchanged is left as it is.
    bool apply(uint8_t* tpc_img, size_t tpc_bytes, uint8_t* mme_img, size_t mme_bytes, const Values& vals,
               size_t* patched_count, const Values* prev) const noexcept {
        const Pick            old{prev != nullptr ? *prev : vals};
        const DeltaPick<Pick> pick{Pick{vals}, prev != nullptr ? &old : nullptr};
        return apply_patch_images(tpc_img, tpc_bytes, tpc_sites, mme_img, mme_bytes, mme_sites, pick, patched_count);
    }
};

// Evenly spaced stand-in addresses. A scanned address within `reach` of one (both ends in) is that one, and the
// distance is the site's addend. `reach` stays under half the stride.
struct MarkRange {
    uint64_t base   = 0ULL;
    uint64_t stride = 1ULL;
    uint64_t reach  = 0ULL;

    constexpr uint64_t at(uint64_t idx) const noexcept { return base + idx * stride; }

    // The mark among [first, end) that `observed` lies at.
    constexpr bool match(uint64_t observed, uint64_t first, uint64_t end, uint64_t& idx,
                         int64_t& addend) const noexcept {
        const uint64_t low = at(first) - reach;
        if (observed < low) return false;
        const uint64_t i = first + (observed - low) / stride;
        if (i >= end) return false;
        const int64_t diff = static_cast<int64_t>(observed - at(i));
        if (diff > static_cast<int64_t>(reach)) return false;
        idx    = i;
        addend = diff;
        return true;
    }
};

// A chain's marks: addresses by tag, SRF words by tag (0: this chain patches none), expert weights by slot and kind.
struct PatchMarks {
    MarkRange tags{};
    uint32_t  srf_base = 0u;
    MarkRange weights{};
    uint32_t  slots = 0u;

    template <class Tag>
    constexpr uint64_t va(Tag tag) const noexcept {
        return tags.at(static_cast<uint64_t>(tag));
    }
    template <class Tag>
    constexpr uint32_t srf(Tag tag) const noexcept {
        return srf_base + static_cast<uint32_t>(tag);
    }
    constexpr uint64_t weight_va(uint32_t slot, ExpertWeightKind kind) const noexcept {
        return weights.at(static_cast<uint64_t>(slot) * kExpertWeightKinds + static_cast<uint64_t>(kind));
    }
};

// Finds a chain's marks again. Address tags run from 1 up to `kVaEnd`; with slots, `kVaEnd` is the expert weight tag.
template <class SiteT, class Tag, Tag kVaEnd, PatchMarks marks>
struct MarkCodec {
    using Site = SiteT;

    bool srf(uint32_t word, uint32_t off, Site& out) const noexcept {
        if constexpr (requires { out.is_srf; }) {
            const uint32_t idx = word - marks.srf_base;
            if (marks.srf_base == 0u || idx == 0u || idx >= static_cast<uint32_t>(Tag::kCount)) return false;
            out           = Site{};
            out.tag       = static_cast<Tag>(idx);
            out.offset_lo = off;
            out.is_srf    = true;
            return true;
        } else {
            return false;
        }
    }

    bool va(uint64_t va, uint32_t off_lo, uint32_t off_hi, Site& out) const noexcept {
        uint64_t idx = 0ULL;
        Site     site{};
        if (marks.tags.match(va, 1ULL, static_cast<uint64_t>(kVaEnd), idx, site.addend)) {
            site.tag = static_cast<Tag>(idx);
        } else if (!weight(va, site)) {
            return false;
        }
        site.offset_lo = off_lo;
        site.offset_hi = off_hi;
        out            = site;
        return true;
    }

private:
    bool weight(uint64_t va, Site& site) const noexcept {
        if constexpr (requires { site.exp_slot; }) {
            const uint64_t end = static_cast<uint64_t>(marks.slots) * kExpertWeightKinds;
            uint64_t       idx = 0ULL;
            if (!marks.weights.match(va, 0ULL, end, idx, site.addend)) return false;
            site.tag      = kVaEnd;
            site.exp_slot = static_cast<uint8_t>(idx / kExpertWeightKinds);
            site.exp_kind = static_cast<uint8_t>(idx % kExpertWeightKinds);
            return true;
        } else {
            return false;
        }
    }
};

}  // namespace banz::core
