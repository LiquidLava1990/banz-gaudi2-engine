// Common core: the MME templates of every prompt flash attention tile a head ratio can pick, through the core lookup
// rule (banz/core/mme_template_find.hpp, BANZ_CORE_MME_BUILD_ON_MISS).
//
// The tile picker (prefill_flash_dispatch.hpp auto_pick_tile) takes only a tile whose QK and PV templates sit in the
// cache it is handed. A pack made for one head ratio carries that ratio's tiles; a run with another ratio (4 query heads
// a key head on 4 cards) found none, and every prompt piece fell back to the vector units ("no cached BF16 flash tile
// fits SRAM window", 12-24 card session q4b1). fill_flash_tiles puts each (rows, keys) pair of the ratio into the
// picker's cache: kept when it is there, copied from the first source cache that holds it (same bytes), else built
// natively and validated when the switch is on. What stays missing is counted with the first reason.
#pragma once

#include "banz/core/attention/prefill_flash_dispatch.hpp"
#include "banz/core/mme_template_find.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace banz::core::attention {

struct FlashTileFill {
    uint32_t    tiles   = 0u;  // (rows, keys) pairs of the head ratio
    uint32_t    held    = 0u;  // pairs the picker's cache held already
    uint32_t    copied  = 0u;  // templates copied from a source cache
    uint32_t    built   = 0u;  // templates built natively
    uint32_t    missing = 0u;  // pairs left without both templates
    std::string first_why;     // why the first missing pair has none
};

namespace detail {

inline bool holds(const ge::MmeDescriptorCache& cache, const ge::MmeShapeKey& key) {
    const auto hit = cache.lookup(key);
    return hit.has_value() && hit->key == key;
}

// One template into `dst`; false with `why` when no source holds it and the build is off or refused.
inline bool put_template(ge::MmeDescriptorCache& dst, std::initializer_list<const ge::MmeDescriptorCache*> sources,
                         const ge::MmeShapeKey& key, bool build_on_miss, FlashTileFill& out, std::string& why) {
    if (holds(dst, key)) return true;
    banz::core::mme::Found found = banz::core::mme::find_template(sources, key, build_on_miss);
    if (!found.tmpl.has_value()) {
        why = std::move(found.why);
        return false;
    }
    if (found.source == banz::core::mme::Source::kBuilt) {
        ++out.built;
    } else {
        ++out.copied;
    }
    dst.insert(*found.tmpl);
    return true;
}

}  // namespace detail

// Every tile of `heads_per_key_head` query heads a key head (rows divisible by it; FP8 tiles from 256 keys, BF16 from
// 128, as the picker) gets its QK and PV template in `dst`.
inline FlashTileFill fill_flash_tiles(ge::MmeDescriptorCache& dst,
                                      std::initializer_list<const ge::MmeDescriptorCache*> sources,
                                      uint32_t heads_per_key_head, uint32_t d_head, ge::MmeDType dt,
                                      bool build_on_miss) {
    namespace fl = banz_mme_flash::detail;
    FlashTileFill  out;
    if (heads_per_key_head == 0u) return out;
    const uint32_t bk_min = (dt == ge::MmeDType::FP8_143) ? 256u : 128u;
    for (uint32_t m : fl::kFlashTileMs) {
        if (m % heads_per_key_head != 0u) continue;
        for (uint32_t bk : fl::kFlashTileBks) {
            if (bk < bk_min) continue;
            ++out.tiles;
            const ge::MmeShapeKey qk = fl::flash_qk_key(m, d_head, bk, dt);
            const ge::MmeShapeKey pv = fl::flash_pv_key(m, d_head, bk, dt);
            if (detail::holds(dst, qk) && detail::holds(dst, pv)) {
                ++out.held;
                continue;
            }
            std::string why;
            const bool  ok = detail::put_template(dst, sources, qk, build_on_miss, out, why) &&
                            detail::put_template(dst, sources, pv, build_on_miss, out, why);
            if (ok) continue;
            ++out.missing;
            if (out.first_why.empty()) out.first_why = why;
        }
    }
    return out;
}

}  // namespace banz::core::attention
