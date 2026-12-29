#pragma once
// One writer of prepared chain patches for every step chain. A patch site is a byte place in a TPC or MME command
// image (`offset_lo`, `offset_hi`) found by the image scanner (ecb_scan.hpp); before a launch the step chain writes
// its value there: an address (base + the site's addend, two 32 bit words, low then high) or an SRF word (one
// 32 bit word, only sites with `is_srf`). Which value a site takes is the step chain's own rule, handed in as a
// pick object:
//
//   PatchPick va(const Site&, uint64_t& base) const noexcept;    // address sites
//   PatchPick srf(const Site&, uint32_t& word) const noexcept;   // SRF sites (only when Site has is_srf)
//
// kSkip leaves the site as it is, kWrite writes the value, kFail refuses the whole patch (an expert slot without an
// address, say). A site whose offset is unset or past the image refuses the patch too. Sites are written in list
// order; a refused patch keeps what it wrote before the refusal and reports no count. The image pointers are
// __restrict__ (an image never overlaps the site list or the values): without it every 4 byte write through
// uint8_t* reloads the site and value fields; and the per site steps are forced inline (not inlined, the TP4 expert
// chain patch took 3.0 against 1.5 us, 12-24; inlined 2.46 against 2.12 us).
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kPatchInvalidOffset = 0xFFFFFFFFu;

enum class PatchPick : uint8_t {
    kSkip  = 0u,
    kWrite = 1u,
    kFail  = 2u,
};

constexpr bool patch_word_fits(uint32_t off, size_t img_bytes) noexcept {
    return off != kPatchInvalidOffset && static_cast<size_t>(off) + 4u <= img_bytes;
}

// One SRF site: kSkip leaves it, else the word is written (true) or the patch is refused (false).
template <class Site, class Pick>
[[gnu::always_inline]] inline bool write_srf_site(uint8_t* __restrict__ img, size_t img_bytes, const Site& site,
                                                  const Pick& pick, PatchPick& p) noexcept {
    uint32_t word = 0u;
    p             = pick.srf(site, word);
    if (p == PatchPick::kSkip) return true;
    if (p == PatchPick::kFail || !patch_word_fits(site.offset_lo, img_bytes)) return false;
    std::memcpy(img + site.offset_lo, &word, sizeof(word));
    return true;
}

// One address site, as write_srf_site.
template <class Site, class Pick>
[[gnu::always_inline]] inline bool write_va_site(uint8_t* __restrict__ img, size_t img_bytes, const Site& site,
                                                 const Pick& pick, PatchPick& p) noexcept {
    uint64_t base = 0ULL;
    p             = pick.va(site, base);
    if (p == PatchPick::kSkip) return true;
    if (p == PatchPick::kFail || !patch_word_fits(site.offset_lo, img_bytes) ||
        !patch_word_fits(site.offset_hi, img_bytes)) {
        return false;
    }
    const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base) + site.addend);
    const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
    const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
    std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
    std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
    return true;
}

// Writes the sites of one image. False on a refused patch.
template <class Site, class Pick>
bool apply_patch_sites(uint8_t* __restrict__ img, size_t img_bytes, const std::vector<Site>& sites, const Pick& pick,
                       size_t& written) noexcept {
    size_t n = 0u;
    for (const Site& site : sites) {
        PatchPick p  = PatchPick::kSkip;
        bool      ok = false;
        if constexpr (requires { site.is_srf; }) {
            ok = site.is_srf ? write_srf_site(img, img_bytes, site, pick, p)
                             : write_va_site(img, img_bytes, site, pick, p);
        } else {
            ok = write_va_site(img, img_bytes, site, pick, p);
        }
        if (!ok) return false;
        n += (p == PatchPick::kWrite) ? 1u : 0u;
    }
    written += n;
    return true;
}

// Writes the TPC sites, then the MME sites (an image that is null or has no sites is passed by), then publishes
// the writes with a release fence. Adds the sites written to `patched_count` only when the patch went through.
template <class Site, class Pick>
bool apply_patch_images(uint8_t* tpc_img, size_t tpc_bytes, const std::vector<Site>& tpc_sites, uint8_t* mme_img,
                        size_t mme_bytes, const std::vector<Site>& mme_sites, const Pick& pick,
                        size_t* patched_count = nullptr) noexcept {
    size_t written = 0u;
    if (tpc_img != nullptr && !tpc_sites.empty() &&
        !apply_patch_sites(tpc_img, tpc_bytes, tpc_sites, pick, written)) {
        return false;
    }
    if (mme_img != nullptr && !mme_sites.empty() &&
        !apply_patch_sites(mme_img, mme_bytes, mme_sites, pick, written)) {
        return false;
    }
    if (patched_count != nullptr) *patched_count += written;
    if (written > 0u) std::atomic_thread_fence(std::memory_order_release);
    return true;
}

// The flat tag table most step chains patch from: `va`, `srf` and `has` indexed by the site's tag, `kN` entries.
template <class Values, class Site>
[[gnu::always_inline]] inline PatchPick pick_tag_va(const Values& v, const Site& site, uint64_t& out) noexcept {
    const size_t idx = static_cast<size_t>(site.tag);
    if (idx >= Values::kN || !v.has[idx]) return PatchPick::kSkip;
    out = v.va[idx];
    return PatchPick::kWrite;
}

template <class Values, class Site>
[[gnu::always_inline]] inline PatchPick pick_tag_srf(const Values& v, const Site& site, uint32_t& out) noexcept {
    const size_t idx = static_cast<size_t>(site.tag);
    if (idx >= Values::kN || !v.has[idx]) return PatchPick::kSkip;
    out = v.srf[idx];
    return PatchPick::kWrite;
}

// An expert weight address by slot: the site names a slot of the step's expert list and a weight kind; the values
// hold one address table a kind (`per_expert_vas`, `per_expert_count` entries) and the expert id of every slot
// (`slot_eids`, `num_slot_eids`). A slot, kind or expert outside the tables, or an address 0, refuses the patch.
template <class Values, class Site>
PatchPick pick_slot_va(const Values& v, const Site& site, uint64_t& out) noexcept {
    if (site.exp_slot >= v.num_slot_eids || site.exp_kind >= Values::kKinds ||
        v.per_expert_vas[site.exp_kind] == nullptr) {
        return PatchPick::kFail;
    }
    const int32_t eid = v.slot_eids[site.exp_slot];
    if (eid < 0 || static_cast<uint32_t>(eid) >= v.per_expert_count) return PatchPick::kFail;
    out = v.per_expert_vas[site.exp_kind][static_cast<uint32_t>(eid)];
    return out == 0ULL ? PatchPick::kFail : PatchPick::kWrite;
}

// The flat tag table plus one tag whose address sites take an expert slot's weight address (pick_slot_va) once
// the table holds that tag.
template <class Values, auto kSlotTag>
struct TagSlotPick {
    const Values& v;

    template <class Site>
    PatchPick va(const Site& site, uint64_t& out) const noexcept {
        const PatchPick p = pick_tag_va(v, site, out);
        return (p == PatchPick::kWrite && site.tag == kSlotTag) ? pick_slot_va(v, site, out) : p;
    }
    template <class Site>
    PatchPick srf(const Site& site, uint32_t& out) const noexcept {
        return pick_tag_srf(v, site, out);
    }
};

// Delta patching: a site whose value equals the one the last patch wrote (`prev`, null for none) is left as it is.
template <class Pick>
struct DeltaPick {
    Pick        cur;
    const Pick* prev = nullptr;

    template <class Site>
    PatchPick va(const Site& site, uint64_t& out) const noexcept {
        const PatchPick p = cur.va(site, out);
        if (p != PatchPick::kWrite || prev == nullptr) return p;
        uint64_t old = 0ULL;
        return (prev->va(site, old) == PatchPick::kWrite && old == out) ? PatchPick::kSkip : p;
    }
    template <class Site>
    PatchPick srf(const Site& site, uint32_t& out) const noexcept {
        const PatchPick p = cur.srf(site, out);
        if (p != PatchPick::kWrite || prev == nullptr) return p;
        uint32_t old = 0u;
        return (prev->srf(site, old) == PatchPick::kWrite && old == out) ? PatchPick::kSkip : p;
    }
};

}  // namespace banz::core
