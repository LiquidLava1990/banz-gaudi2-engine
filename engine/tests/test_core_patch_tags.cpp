// The one patch codec (core/chain/patch_tags.hpp) against the hand written matchers it replaces: the loop over the
// tags and the slot and kind division, with every chain's old numbers. Addresses: every tag and every slot and kind at
// the edges of its window and around them, the ends of the number range, and random words.
#include "banz_dsv41_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace ds  = banz::dsv41;
using banz::core::kPatchInvalidOffset;

int      g_bad = 0;
uint64_t g_seen = 0, g_hits = 0;

struct Old {
    uint64_t base, stride, reach;
    uint32_t va_end;  // first tag the address loop leaves out
    uint64_t weight_base, weight_stride, weight_reach;
    uint32_t slots;
    uint32_t srf_base, tag_count;
};

struct Hit {
    bool     ok     = false;
    uint32_t tag    = 0u;
    int64_t  addend = 0;
    uint32_t slot = 0u, kind = 0u;
    bool operator==(const Hit&) const = default;
};

Hit old_va(const Old& o, uint64_t seen) {
    for (uint32_t t = 1u; t < o.va_end; ++t) {
        const int64_t diff = static_cast<int64_t>(seen) - static_cast<int64_t>(o.base + t * o.stride);
        if (diff >= -static_cast<int64_t>(o.reach) && diff <= static_cast<int64_t>(o.reach)) return {true, t, diff};
    }
    const int64_t rel = static_cast<int64_t>(seen) - static_cast<int64_t>(o.weight_base);
    if (o.slots == 0u || rel < -static_cast<int64_t>(o.weight_reach)) return {};
    const uint64_t idx = static_cast<uint64_t>(rel + static_cast<int64_t>(o.weight_reach)) / o.weight_stride;
    if (idx >= o.slots * 6u) return {};
    const int64_t diff = static_cast<int64_t>(seen) - static_cast<int64_t>(o.weight_base + idx * o.weight_stride);
    if (diff > static_cast<int64_t>(o.weight_reach)) return {};
    return {true, o.va_end, diff, static_cast<uint32_t>(idx / 6u), static_cast<uint32_t>(idx % 6u)};
}

Hit old_srf(const Old& o, uint32_t word) {
    if (o.srf_base == 0u) return {};
    for (uint32_t t = 1u; t < o.tag_count; ++t) {
        if (word == o.srf_base + t) return {true, t};
    }
    return {};
}

template <class Site>
Hit as_hit(bool ok, const Site& s, bool srf, uint32_t lo, uint32_t hi) {
    if (!ok) return {};
    Hit h{true, static_cast<uint32_t>(s.tag), s.addend};
    if constexpr (requires { s.exp_slot; }) h.slot = s.exp_slot, h.kind = s.exp_kind;
    if constexpr (requires { s.is_srf; }) h.ok = s.is_srf == srf;
    h.ok = h.ok && s.offset_lo == lo && s.offset_hi == hi;
    return h;
}

std::vector<uint64_t> addresses(const Old& o) {
    std::vector<uint64_t> a{0u, 1u, 0x7FFFFFFFFFFFFFFFull, ~0ull};
    const auto around = [&](uint64_t at, uint64_t reach, uint64_t stride) {
        for (uint64_t d : {uint64_t{0}, uint64_t{1}, uint64_t{0x80}, reach - 1u, reach, reach + 1u, stride / 2u}) {
            a.push_back(at + d);
            a.push_back(at - d);
        }
    };
    for (uint32_t t = 0u; t <= o.tag_count + 1u; ++t) around(o.base + t * o.stride, o.reach, o.stride);
    for (uint32_t i = 0u; o.slots != 0u && i <= o.slots * 6u + 1u; ++i) {
        around(o.weight_base + i * o.weight_stride, o.weight_reach, o.weight_stride);
    }
    std::mt19937_64 r(7u);
    for (int i = 0; i < 200000; ++i) a.push_back(o.base - 2u * o.stride + r() % ((o.tag_count + 40u) * o.stride));
    return a;
}

template <class Codec>
void check_chain(const char* name, const Old& o) {
    using Site = typename Codec::Site;
    int bad = 0;
    const auto same = [&](const Hit& want, const Hit& got) {
        ++g_seen;
        g_hits += want.ok ? 1u : 0u;
        if (!(want == got)) ++bad;
    };
    for (uint64_t va : addresses(o)) {
        Site s{};
        const bool ok = Codec{}.va(va, 8u, 12u, s);
        same(old_va(o, va), as_hit(ok, s, false, 8u, 12u));
    }
    for (uint32_t base : {0u, 0x5E710000u, 0x5E720000u, 0x5E730000u, 0xFFFFFFC0u}) {
        for (uint32_t d = 0u; d < 0x200u; ++d) {
            for (uint32_t word : {base + d, base - d}) {
                Site s{};
                const bool ok = Codec{}.srf(word, 16u, s);
                same(old_srf(o, word), as_hit(ok, s, true, 16u, kPatchInvalidOffset));
            }
        }
    }
    if (bad != 0) std::printf("FAIL %s: %d differ\n", name, bad);
    g_bad += bad;
}

// The stand-in addresses a chain is compiled with, by the old formulas.
template <class Tag, class VaOf>
void check_made(const char* name, const Old& o, VaOf&& va_of) {
    for (uint32_t t = 0u; t < o.tag_count; ++t) {
        ++g_seen;
        if (va_of(static_cast<Tag>(t)) == o.base + t * o.stride) continue;
        ++g_bad;
        std::printf("FAIL %s: tag %u made another address\n", name, t);
    }
}

template <class VaOf>
void check_weights(const char* name, const Old& o, VaOf&& va_of) {
    for (uint32_t i = 0u; i < o.slots * 6u; ++i) {
        ++g_seen;
        if (va_of(i / 6u, static_cast<banz::core::ExpertWeightKind>(i % 6u)) == o.weight_base + i * o.weight_stride) continue;
        ++g_bad;
        std::printf("FAIL %s: weight %u made another address\n", name, i);
    }
}

// The values: a tag past the end is dropped; the expert tag is held only with six tables and an expert.
void check_values() {
    ds::EcbPatchValues v{};
    v.set_va(ds::EcbPatchTag::kCount, 5u);
    v.set_srf(ds::EcbPatchTag::kCount, 5u);
    v.set_va(ds::EcbPatchTag::kWinKvAddr, 9u);
    v.set_srf(ds::EcbPatchTag::kKvPosSrf, 7u);
    size_t held = 0u;
    for (bool h : v.has) held += h ? 1u : 0u;
    const uint64_t t[6] = {1u, 2u, 3u, 4u, 5u, 6u};
    const auto     held_with = [&](int drop, uint32_t n) {
        const uint64_t* p[6];
        for (int i = 0; i < 6; ++i) p[i] = i == drop ? nullptr : &t[i];
        v.set_per_expert_tables(p[0], p[1], p[2], p[3], p[4], p[5], n);
        for (int i = 0; i < 6; ++i) g_bad += v.per_expert_vas[static_cast<size_t>(i)] == p[i] ? 0 : 1;
        return v.has[static_cast<size_t>(ds::EcbPatchTag::kPerExpertFp4)] && v.per_expert_count == n;
    };
    bool ok = held == 2u && v.va[1] == 9u && v.srf[5] == 7u && held_with(-1, 3u) && !held_with(-1, 0u);
    for (int i = 0; i < 6; ++i) ok = ok && !held_with(i, 3u);
    if (!ok) std::printf("FAIL values\n");
    g_bad += ok ? 0 : 1;
}

// A patch after an earlier one writes only the sites whose value changed; without an earlier one it writes them all.
void check_delta() {
    ds::EcbPatchTable t;
    for (uint32_t k = 1u; k <= 3u; ++k) {
        ds::EcbPatchSite s;
        s.tag = static_cast<ds::EcbPatchTag>(k), s.offset_lo = k * 8u, s.offset_hi = k * 8u + 4u;
        t.tpc_sites.push_back(s);
    }
    ds::EcbPatchValues a, b;
    for (uint32_t k = 1u; k <= 3u; ++k) a.set_va(static_cast<ds::EcbPatchTag>(k), k), b.set_va(static_cast<ds::EcbPatchTag>(k), k == 2u ? 9u : k);
    const ds::EcbPatchValues c = a;
    uint8_t    img[40] = {};
    size_t     n = 0u;
    const bool all = t.apply(img, sizeof img, nullptr, 0u, a, &n, nullptr) && n == 3u && img[8] == 1u && img[16] == 2u && img[24] == 3u;
    img[8] = 77u, n = 0u;
    const bool one = t.apply(img, sizeof img, nullptr, 0u, b, &n, &a) && n == 1u && img[8] == 77u && img[16] == 9u && !(a == b) && c == a;
    if (!all || !one) std::printf("FAIL delta\n"), ++g_bad;
}

}  // namespace

int main() {
    constexpr uint64_t kM = 1ull << 20;
    const Old decode{0xD57400000000ull, 256u * kM, 64u * kM, 24u, 0xD57800000000ull, 16u * kM, 4u * kM, 22u, 0x5E710000u, 25u};
    check_chain<ds::detail_ecb::EcbSentinelCodec>("decode", decode);
    check_made<ds::EcbPatchTag>("decode", decode, ds::make_ecb_sentinel_va);
    check_weights("decode", decode, ds::make_per_expert_sentinel_va);
    check_values();
    check_delta();
    std::printf("core_patch_tags: %llu words, %llu found, %d differ\n", static_cast<unsigned long long>(g_seen),
                static_cast<unsigned long long>(g_hits), g_bad);
    return g_bad == 0 && g_hits > 10000u ? 0 : 1;
}
