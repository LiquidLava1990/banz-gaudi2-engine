#pragma once
// Common core: the greedy pick rule, one rule for the host and the card (owner decision 12-23: the host's rule).
// A shard of the vocabulary gives its best value and local id: only finite values win, a strictly greater value
// replaces the best, so the lowest id wins ties (-0 and +0 compare equal), and a NaN or +inf anywhere marks the shard
// (any_nan). Shards merge in rank order over ascending vocabulary ranges: a marked shard anywhere gives -1, no
// candidate in any shard (every value -inf) gives -1, else the global id of the strictly greatest value, the lower id
// on ties. The card form: each shard's pick as a record of byte pieces in its rank's place of a zeroed table. A BF16
// sum adds the byte values 0 to 255 to zeros exactly, so after the exchange every card holds every record and merges
// them alike. Moved here from a model's host path (its scalar, AVX2 and AVX-512 scans, their dispatch and its rank
// merge), which now calls these functions.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BANZ_CORE_PICK_X86 1
#endif

namespace banz::core::pick {

// One shard's pick; field names as the callers' per rank parts, so merge_in_rank_order takes either.
struct ShardPick {
    float    best_val      = -std::numeric_limits<float>::infinity();
    int32_t  best_local_id = -1;     // -1: no finite value in the shard
    bool     any_nan       = false;  // a NaN or +inf in the shard
    uint32_t shard_elems   = 0u;     // the shard's share of the vocabulary
};

// The rule for one value at local id `idx`.
inline void consider(float v, size_t idx, float& best, int32_t& best_id, bool& any_nan) noexcept {
    if (v <= best) return;
    if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
        any_nan = true;
        return;
    }
    if (!std::isfinite(v)) return;
    best    = v;
    best_id = static_cast<int32_t>(idx);
}

// The host rule over one shard of `n` logits.
inline void scan_shard(const float* p, size_t n, float& out_best_val, int32_t& out_best_local_id,
                       bool& out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    for (size_t i = 0u; i < n; ++i) consider(p[i], i, best, best_id, any_nan);
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}

#ifdef BANZ_CORE_PICK_X86
// This CPU's vector level: 2 AVX-512F, 1 AVX2, 0 neither.
inline int isa_level() noexcept {
    static const int level = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return level;
}

// The lanes of one vector whose value is not <= best (a NaN compares false, so it is visited) go through the rule.
inline void visit_lanes(const float* p, size_t base, uint32_t lanes, float& best, int32_t& best_id,
                        bool& any_nan) noexcept {
    while (lanes != 0u) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(lanes));
        lanes &= lanes - 1u;
        consider(p[base + lane], base + lane, best, best_id, any_nan);
    }
}

// The same rule, 16 lanes at a time; the vector compare only skips values that cannot win.
__attribute__((target("avx512f"))) inline void scan_shard_avx512(const float* p, size_t n, float& out_best_val,
                                                                 int32_t& out_best_local_id,
                                                                 bool&    out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    size_t  i       = 0u;
    __m512  vbest   = _mm512_set1_ps(best);
    for (; i + 64u <= n; i += 64u) {
        uint32_t lanes[4];
        for (size_t g = 0u; g < 4u; ++g) {
            const __m512 x = _mm512_loadu_ps(p + i + 16u * g);
            lanes[g]       = ~static_cast<uint32_t>(_mm512_cmp_ps_mask(x, vbest, _CMP_LE_OQ)) & 0xFFFFu;
        }
        if ((lanes[0] | lanes[1] | lanes[2] | lanes[3]) == 0u) continue;
        for (size_t g = 0u; g < 4u; ++g) visit_lanes(p, i + 16u * g, lanes[g], best, best_id, any_nan);
        vbest = _mm512_set1_ps(best);
    }
    for (; i + 16u <= n; i += 16u) {
        const uint32_t lanes = ~static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), vbest, _CMP_LE_OQ));
        visit_lanes(p, i, lanes & 0xFFFFu, best, best_id, any_nan);
        vbest = _mm512_set1_ps(best);
    }
    for (; i < n; ++i) consider(p[i], i, best, best_id, any_nan);
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}

// The same rule, 8 lanes at a time.
__attribute__((target("avx2"))) inline void scan_shard_avx2(const float* p, size_t n, float& out_best_val,
                                                            int32_t& out_best_local_id, bool& out_any_nan) noexcept {
    float   best    = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    bool    any_nan = false;
    size_t  i       = 0u;
    __m256  vbest   = _mm256_set1_ps(best);
    for (; i + 32u <= n; i += 32u) {
        uint32_t lanes[4];
        for (size_t g = 0u; g < 4u; ++g) {
            const __m256 le = _mm256_cmp_ps(_mm256_loadu_ps(p + i + 8u * g), vbest, _CMP_LE_OQ);
            lanes[g]        = ~static_cast<uint32_t>(_mm256_movemask_ps(le)) & 0xFFu;
        }
        if ((lanes[0] | lanes[1] | lanes[2] | lanes[3]) == 0u) continue;
        for (size_t g = 0u; g < 4u; ++g) visit_lanes(p, i + 8u * g, lanes[g], best, best_id, any_nan);
        vbest = _mm256_set1_ps(best);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 le = _mm256_cmp_ps(_mm256_loadu_ps(p + i), vbest, _CMP_LE_OQ);
        visit_lanes(p, i, ~static_cast<uint32_t>(_mm256_movemask_ps(le)) & 0xFFu, best, best_id, any_nan);
        vbest = _mm256_set1_ps(best);
    }
    for (; i < n; ++i) consider(p[i], i, best, best_id, any_nan);
    out_best_val      = best;
    out_best_local_id = best_id;
    out_any_nan       = any_nan;
}
#endif

// The rule over one shard on the widest vector path this CPU has; an empty shard has no candidate.
inline void scan_shard_fast(const float* p, size_t n, float& out_best_val, int32_t& out_best_local_id,
                            bool& out_any_nan) noexcept {
    if (n == 0u || p == nullptr) {
        out_best_val      = -std::numeric_limits<float>::infinity();
        out_best_local_id = -1;
        out_any_nan       = false;
        return;
    }
#ifdef BANZ_CORE_PICK_X86
    const int isa = isa_level();
    if (isa >= 2) return scan_shard_avx512(p, n, out_best_val, out_best_local_id, out_any_nan);
    if (isa >= 1) return scan_shard_avx2(p, n, out_best_val, out_best_local_id, out_any_nan);
#endif
    scan_shard(p, n, out_best_val, out_best_local_id, out_any_nan);
}

// Merges `ways` shard picks in rank order (fields best_val, best_local_id, any_nan, shard_elems); `vocab_seen` gets the
// sum of the shards' shares so the caller can check it against the vocabulary.
template <class Part>
inline int32_t merge_in_rank_order(const Part* parts, uint32_t ways, size_t& vocab_seen) noexcept {
    vocab_seen       = 0u;
    float   best_val = -std::numeric_limits<float>::infinity();
    int32_t best_id  = -1;
    bool    any_nan  = false;
    for (uint32_t rank = 0u; rank < ways; ++rank) {
        const Part& p = parts[rank];
        if (p.any_nan) any_nan = true;
        if (p.best_local_id >= 0 && (best_id < 0 || p.best_val > best_val)) {
            best_val = p.best_val;
            best_id  = static_cast<int32_t>(vocab_seen) + p.best_local_id;
        }
        vocab_seen += p.shard_elems;
    }
    return any_nan ? -1 : best_id;
}

// Record of one shard's pick in the exchange table: pieces 0 to 3 the order key, 4 to 7 the global id (low byte
// first), 8 the flags; the rest stay 0. Each piece travels as the BF16 value of its byte.
inline constexpr uint32_t kRecordPieces = 16u;
inline constexpr uint8_t  kFlagAnyNan   = 1u;
inline constexpr uint8_t  kFlagHas      = 2u;
using Record = std::array<uint8_t, kRecordPieces>;

// A key whose unsigned order is the IEEE order of finite values, with -0 and +0 on one key.
inline uint32_t order_key(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    if (bits == 0x80000000u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

inline void put_u32(uint8_t* out, uint32_t v) noexcept {
    for (uint32_t b = 0u; b < 4u; ++b) out[b] = static_cast<uint8_t>(v >> (8u * b));
}

inline uint32_t get_u32(const uint8_t* in) noexcept {
    uint32_t v = 0u;
    for (uint32_t b = 0u; b < 4u; ++b) v |= static_cast<uint32_t>(in[b]) << (8u * b);
    return v;
}

// The record of `s` for a shard whose first vocabulary id is `vocab_base`.
inline Record encode_record(const ShardPick& s, uint32_t vocab_base) noexcept {
    Record     r{};
    const bool has = s.best_local_id >= 0;
    put_u32(r.data(), has ? order_key(s.best_val) : 0u);
    put_u32(r.data() + 4u, has ? vocab_base + static_cast<uint32_t>(s.best_local_id) : 0u);
    r[8] = static_cast<uint8_t>((s.any_nan ? kFlagAnyNan : 0u) | (has ? kFlagHas : 0u));
    return r;
}

// The pick from `ways` records in rank order (`table` holds ways x kRecordPieces bytes): the same rule as
// merge_in_rank_order, on order keys.
inline int32_t merge_records(const uint8_t* table, uint32_t ways) noexcept {
    uint32_t best_key = 0u;
    int32_t  best_id  = -1;
    bool     any_nan  = false;
    for (uint32_t rank = 0u; rank < ways; ++rank) {
        const uint8_t* r   = table + static_cast<size_t>(rank) * kRecordPieces;
        const uint32_t key = get_u32(r);
        if ((r[8] & kFlagAnyNan) != 0u) any_nan = true;
        if ((r[8] & kFlagHas) != 0u && (best_id < 0 || key > best_key)) {
            best_key = key;
            best_id  = static_cast<int32_t>(get_u32(r + 4u));
        }
    }
    return any_nan ? -1 : best_id;
}

// The BF16 bits of a byte piece: every integer 0 to 255 is exact in BF16's 8 significant bits.
inline uint16_t piece_bf16(uint8_t b) noexcept {
    const float f    = static_cast<float>(b);
    uint32_t    bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16u);
}

// The byte a BF16 piece holds; false unless it is an integer 0 to 255.
inline bool piece_from_bf16(uint16_t h, uint8_t& out) noexcept {
    const uint32_t bits = static_cast<uint32_t>(h) << 16u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    if (!(f >= 0.0f && f <= 255.0f) || f != std::floor(f)) return false;
    out = static_cast<uint8_t>(f);
    return true;
}

}  // namespace banz::core::pick
