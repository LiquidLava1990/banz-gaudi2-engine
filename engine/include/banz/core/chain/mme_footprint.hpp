#pragma once
// The bytes one MME op may read and write, from the descriptor dwords the card runs (every engine and activation of the
// template), not from the shape key. The MME AGU checks each dimension's coordinate on its own against
// validElements[d] (native_mme_desc.cpp: "each dim d holds size[d] * stride[d], checked independently by MME AGU") and
// an address is the patched base plus the sum of the coordinates, so the last element a tensor can touch is the sum
// over dimensions of the largest coordinate a walk reaches: below validElements[d], and in dimensions 1 to 4 a multiple
// of every step the walk takes there (loop stride, spatial stride, start offset, ROI size, AGU base offsets). That
// bound holds for any layout (strided A or C, BGEMM, interleaved batch). A reads, B reads, C written (and read when the
// descriptor adds into C), Cout1 written when the op has one. A dtype that disagrees with the key, an empty dimension or
// a zero base is "unknown". Rows (pitch and row from the shape key) are set only when every engine's walk keeps to them:
// dim 0 at most a row, every dim 1 to 4 step a multiple of the pitch, and its base inside a row with room for dim 0.
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"

#include <array>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace ge::mme_footprint {

struct Span {
    uint64_t lo    = 0u;
    uint64_t hi    = 0u;
    bool     exact = false;  // the bound equals the span the shape key's layout gives (two derivations agree)
    uint64_t pitch = 0u;     // exact strided rows: only the first `row` bytes of every `pitch` from lo on are touched
    uint64_t row   = 0u;
};

struct Footprint {
    std::vector<Span> reads;
    std::vector<Span> writes;
    std::string       unknown;  // empty: every span is a sound bound
};

// Elements of A, B and C the shape key's layout spans (native_mme_desc.cpp compile_mme_impl: A rows a_pitch apart or
// B x K apart interleaved, B dense, C rows c_pitch apart or B x N apart interleaved, B x m rows of a BGEMM stacked).
inline std::array<uint64_t, 3> layout_elems(const MmeShapeKey& k) noexcept {
    const uint64_t m = k.m, kk = k.k, n = k.n, b = k.batch == 0u ? 1u : k.batch;
    const uint64_t a = k.a_strided() ? (m - 1u) * k.a_pitch() + kk : m * kk * b;
    const uint64_t c = k.c_strided() && !k.is_batch_interleaved() ? (b * m - 1u) * k.c_pitch() + n : m * n * b;
    return {a, kk * n * b, c};
}

using AguPorts = std::vector<std::array<int32_t, 5>>;

inline uint64_t step_gcd(uint64_t g, int64_t v) noexcept { return std::gcd(g, static_cast<uint64_t>(v < 0 ? -v : v)); }

// The common step of every way a walk moves dimension d (1..4) of tensor t; 0 when it never moves.
inline uint64_t dim_step(const DecodedMmeTensor& t, const AguPorts& agu, uint32_t d) noexcept {
    uint64_t g = step_gcd(0u, t.loop_stride[d]);
    g          = step_gcd(g, t.spatial_strides[d - 1u]);
    g          = step_gcd(g, t.start_offset[d - 1u]);
    if (d < 4u) g = step_gcd(g, static_cast<int64_t>(t.roi_size[d]));
    for (const auto& port : agu) g = step_gcd(g, port[d]);
    return g;
}

// The largest element offset tensor t can touch; false when a dimension holds no element.
inline bool last_offset(const DecodedMmeTensor& t, const AguPorts& agu, uint64_t& out) noexcept {
    if (t.valid_elements[0] == 0u) return false;
    uint64_t last = t.valid_elements[0] - 1u;
    for (uint32_t d = 1u; d < 5u; ++d) {
        if (t.valid_elements[d] == 0u) return false;
        const uint64_t g = dim_step(t, agu, d);
        if (g != 0u) last += (static_cast<uint64_t>(t.valid_elements[d] - 1u) / g) * g;
    }
    out = last;
    return true;
}

inline void widen(Span& hull, bool& has, uint64_t lo, uint64_t hi) noexcept {
    if (!has) {
        hull = {lo, hi};
        has  = true;
        return;
    }
    if (lo < hull.lo) hull.lo = lo;
    if (hi > hull.hi) hull.hi = hi;
}

// One engine's walk of one tensor, in bytes: its base, dim 0 extent and the step of each of dims 1 to 4.
struct Walk {
    uint64_t                base = 0u;
    uint64_t                dim0 = 0u;
    std::array<uint64_t, 4> step{};
};

struct Hulls {
    std::array<Span, 4>              span{};  // A, B, C, Cout1
    std::array<bool, 4>              has{};
    std::array<std::vector<Walk>, 4> walks{};
    bool                             rmw = false;
};

inline Walk walk_of(const DecodedMmeTensor& t, const AguPorts& agu, uint64_t base, uint64_t eb) noexcept {
    Walk w{base, uint64_t(t.valid_elements[0]) * eb, {}};
    for (uint32_t d = 1u; d < 5u; ++d) w.step[d - 1u] = dim_step(t, agu, d) * eb;
    return w;
}

// True when every walk touches only the first `row` bytes of each `pitch` from lo on.
inline bool walks_keep_rows(const std::vector<Walk>& walks, uint64_t lo, uint64_t pitch, uint64_t row) noexcept {
    if (pitch == 0u || row == 0u || row > pitch || walks.empty()) return false;
    for (const Walk& w : walks) {
        if (w.base < lo || w.dim0 > row || (w.base - lo) % pitch + w.dim0 > row) return false;
        for (const uint64_t s : w.step) {
            if (s % pitch != 0u) return false;
        }
    }
    return true;
}

inline void set_rows(Span& s, const std::vector<Walk>& walks, uint64_t pitch, uint64_t row) noexcept {
    if (!s.exact) return;
    if (walks_keep_rows(walks, s.lo, pitch, row)) {
        s.pitch = pitch;
        s.row   = row;
        return;
    }
    s.exact = false;  // the hull is a sound bound, but the key's rows are not what the card walks
}

inline bool desc_is_rmw(uint32_t user_data) noexcept {
    return (user_data & 0x3Fu) == 0x0Du || ((user_data >> 10u) & 0x3Fu) == 0x0Du;
}

// The input AGU ports the header says read a tensor (agu_reads_a or _b, one bit a port); every port when none is set.
inline AguPorts in_ports(const DecodedMmeDesc& d, uint8_t mask) {
    AguPorts out;
    for (size_t p = 0u; p < d.agu_in.size(); ++p) {
        if (mask == 0u || ((mask >> p) & 1u) != 0u) out.insert(out.end(), d.agu_in[p].begin(), d.agu_in[p].end());
    }
    return out;
}

inline AguPorts out_ports(const DecodedMmeDesc& d) {
    AguPorts out;
    for (const auto& port : d.agu_out) out.insert(out.end(), port.begin(), port.end());
    return out;
}

// Adds one engine descriptor's tensors, based at addr[i] + delta[i] (the patch the chain applies), to the hulls.
inline std::string add_desc(const MmeDescriptorTemplate& t, const std::array<uint32_t, kGaudi2MmeDescDwords>& dw,
                            const std::array<uint64_t, 4>& base, Hulls& h) {
    const DecodedMmeDesc d = decode_gaudi2_mme_desc(dw);
    if (d.dtype_in_hw != gaudi2_mme_hw_dtype(t.key.dtype) || d.dtype_out_hw != gaudi2_mme_hw_dtype(t.key.out_dtype)) {
        return "descriptor dtype differs from the shape key";
    }
    const uint64_t                         in_eb = gaudi2_mme_dtype_bytes(t.key.dtype);
    const uint64_t                         out_eb = gaudi2_mme_dtype_bytes(t.key.out_dtype);
    const AguPorts ports[4] = {in_ports(d, d.agu_reads_a), in_ports(d, d.agu_reads_b), out_ports(d), out_ports(d)};
    const std::array<const DecodedMmeTensor*, 4> tensors = {&d.tensor_a, &d.tensor_b, &d.tensor_c, &d.tensor_c};
    for (size_t i = 0u; i < 4u; ++i) {
        if (i == 3u && base[3] == 0u) {
            if (d.store_en1) return "the descriptor stores Cout1 but the op has no Cout1 address";
            continue;
        }
        uint64_t last = 0u;
        if (!last_offset(*tensors[i], ports[i], last)) return "a descriptor dimension holds no element";
        const uint64_t eb = i < 2u ? in_eb : out_eb;
        widen(h.span[i], h.has[i], base[i], base[i] + (last + 1u) * eb);
        h.walks[i].push_back(walk_of(*tensors[i], ports[i], base[i], eb));
    }
    h.rmw = h.rmw || desc_is_rmw(d.user_data);
    return "";
}

inline Footprint footprint(const MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, uint64_t cout1 = 0u) {
    Footprint fp;
    if (a == 0u || b == 0u || c == 0u) return (fp.unknown = "an MME base address is 0", fp);
    if (gaudi2_mme_dtype_bytes(t.key.dtype) == 0u || gaudi2_mme_dtype_bytes(t.key.out_dtype) == 0u) {
        return (fp.unknown = "MME dtype without an element size", fp);
    }
    Hulls h;
    const auto at = [&](uint64_t addr, int64_t d1, int64_t d2) {
        return addr == 0u ? 0u : addr + static_cast<uint64_t>(d1) + static_cast<uint64_t>(d2);
    };
    if (t.descs.empty()) {
        fp.unknown = add_desc(t, t.dwords, {at(a, t.delta_a, 0), at(b, t.delta_b, 0), at(c, t.delta_c, 0),
                                            at(cout1, t.delta_cout1, 0)}, h);
    }
    for (size_t i = 0u; i < t.descs.size() && fp.unknown.empty(); ++i) {
        const MmeEngineDesc& e = t.descs[i];
        fp.unknown = add_desc(t, e.dwords, {at(a, t.delta_a, e.delta_a), at(b, t.delta_b, e.delta_b),
                                            at(c, t.delta_c, e.delta_c), at(cout1, t.delta_cout1, e.delta_cout1)}, h);
    }
    if (!fp.unknown.empty()) return fp;
    const std::array<uint64_t, 3> el = layout_elems(t.key);
    const uint64_t in_eb = gaudi2_mme_dtype_bytes(t.key.dtype), out_eb = gaudi2_mme_dtype_bytes(t.key.out_dtype);
    const std::array<uint64_t, 4> want = {el[0] * in_eb, el[1] * in_eb, el[2] * out_eb, el[2] * out_eb};
    for (size_t i = 0u; i < 4u; ++i) h.span[i].exact = h.span[i].hi - h.span[i].lo == want[i];
    if (t.key.a_strided()) set_rows(h.span[0], h.walks[0], t.key.a_pitch() * in_eb, t.key.k * in_eb);
    for (size_t i = 2u; i < 4u && t.key.c_strided() && !t.key.is_batch_interleaved(); ++i) {
        set_rows(h.span[i], h.walks[i], t.key.c_pitch() * out_eb, t.key.n * out_eb);
    }
    fp.reads  = {h.span[0], h.span[1]};
    fp.writes = {h.span[2]};
    if (h.rmw) fp.reads.push_back(h.span[2]);
    if (h.has[3]) fp.writes.push_back(h.span[3]);
    if (h.has[3] && h.rmw) fp.reads.push_back(h.span[3]);
    return fp;
}

}  // namespace ge::mme_footprint
