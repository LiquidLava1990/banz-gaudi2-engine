// Common core: which loaded MME template cache a chunked linear attention prompt scan (WY chunk form) reads, and why
// none fits (BANZ_CORE_PROMPT_SCAN_CACHE, off unless 1 or on).
//
// A chunk scan plan runs batched GEMMs over chunks and heads; between two chunks it needs two batched templates whose
// batch is the card's value head count (state: C x 128 x 128, grad: 128 x C x 128 with FP32 out). A runner that asks
// a cache without them falls back to the one row at a time recurrence. 12-24 card session q4p1 (4 cards): the runner
// asked only its main pack cache (no batched template at all) while the batched chunk templates sat in the pack's
// second cache that nothing loaded; every 2,048 row piece ran the recurrence, 812 ms against about 67 on one card, and
// no line said so. pick_scan_cache names the first cache that holds a step for the card's heads (or twice them: the
// plan pads 8 heads to 16 when the 8 head step is missing), else the keys none holds, for one loud refusal line.
#pragma once

#include "banz/mme_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace banz::core::attention {

// "1" and "on" are on; unset, empty, "0", "off" and anything else are off.
inline bool parse_scan_cache_switch(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool scan_cache_from_env() noexcept {
    static const bool on = parse_scan_cache_switch(std::getenv("BANZ_CORE_PROMPT_SCAN_CACHE"));
    return on;
}

inline constexpr uint32_t kScanHeadDim = 128u;
inline constexpr uint32_t kScanChunks[2] = {64u, 16u};  // the chunk sizes a scan plan takes, preferred first

// State step: [C x 128] x [128 x 128]^T, BF16 out, one per value head.
inline ge::MmeShapeKey scan_state_key(uint32_t chunk, uint32_t v_heads) noexcept {
    return ge::MmeShapeKey{chunk, kScanHeadDim, kScanHeadDim, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, v_heads};
}

// Grad step: [C x 128]^T x [C x 128], FP32 out, one per value head.
inline ge::MmeShapeKey scan_grad_key(uint32_t chunk, uint32_t v_heads) noexcept {
    return ge::MmeShapeKey{kScanHeadDim, chunk, kScanHeadDim, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, v_heads};
}

struct ScanCachePick {
    const ge::MmeDescriptorCache* cache   = nullptr;  // the first cache holding a step, nullptr when none
    size_t                        index   = 0u;       // its place in the list handed (nullptr entries count)
    uint32_t                      v_heads = 0u;       // head count of the step found (the card's, or twice it)
    uint32_t                      chunk   = 0u;       // chunk size of the step found
    std::string                   why;                // none: which keys no cache holds
};

namespace detail {

inline bool holds_exact(const ge::MmeDescriptorCache& cache, const ge::MmeShapeKey& key) {
    const auto hit = cache.lookup(key);
    return hit.has_value() && hit->key == key;
}

inline bool holds_step(const ge::MmeDescriptorCache& cache, uint32_t chunk, uint32_t v_heads) {
    return holds_exact(cache, scan_state_key(chunk, v_heads)) && holds_exact(cache, scan_grad_key(chunk, v_heads));
}

}  // namespace detail

// The first cache (in the order handed, nullptr skipped) holding a chunk step for `v_heads`, at any chunk size; then
// the same for 2 x `v_heads` (padded heads). A cache's own head count wins over padding in any cache.
inline ScanCachePick pick_scan_cache(std::initializer_list<const ge::MmeDescriptorCache*> caches, uint32_t v_heads) {
    ScanCachePick out;
    if (v_heads == 0u) {
        out.why = "0 value heads";
        return out;
    }
    for (const uint32_t heads : {v_heads, 2u * v_heads}) {
        for (const uint32_t chunk : kScanChunks) {
            size_t i = 0u;
            for (const ge::MmeDescriptorCache* cache : caches) {
                if (cache != nullptr && detail::holds_step(*cache, chunk, heads)) {
                    out.cache   = cache;
                    out.index   = i;
                    out.v_heads = heads;
                    out.chunk   = chunk;
                    return out;
                }
                ++i;
            }
        }
    }
    out.why = "no loaded cache holds the chunk step templates M=" + std::to_string(kScanChunks[0]) +
              " K=128 N=128 and M=128 K=" + std::to_string(kScanChunks[0]) + " N=128 (or chunk " +
              std::to_string(kScanChunks[1]) + ") at batch " +
              std::to_string(v_heads) + " or batch " + std::to_string(2u * v_heads) + " (" +
              std::to_string(caches.size()) + " caches asked)";
    return out;
}

}  // namespace banz::core::attention
