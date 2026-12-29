// CTest core_part_ops: the core tools of the fused step parts (banz/core/chain/part_ops.hpp) give the same results as
// the copies the parts had before the move (kept below word for word as the oracle, one namespace a part): signatures,
// dense checks, tensor spans, barriers, MME footprints and the one or two engine matrix job, over random launches and
// tensors that are dense, nearly dense or random. Host only.
#include "banz/core/chain/part_ops.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Entry {
    uint32_t k            = 0u;
    uint32_t n            = 0u;
    uint64_t weight_f8_va = 0ULL;
};
struct Tmpls {
    ::ge::MmeDescriptorTemplate coop{};
    ::ge::MmeDescriptorTemplate dual_e0{};
    ::ge::MmeDescriptorTemplate dual_e1{};
    bool                        has_dual_split = false;
};

namespace old_shared {
inline uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

inline uint64_t hash_str(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : (a + b - 1u) / b;
}

inline uint64_t block_va(const ::ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline ::ge::TpcTensorDataType block_dtype(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
}

inline bool is_dense_2d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1) return false;
    if (t.dim_2_size > 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    return true;
}

inline bool family_timing_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline ::ge::ChainBarrierMode wait_for_prev_group(uint8_t prev_group) noexcept {
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group != 0xFFu) return ::ge::ChainBarrierMode::kWaitAll;
    return ::ge::ChainBarrierMode::kNone;
}

inline uint64_t hash_tpc_launch(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t h = mix_u64(14695981039346656037ULL, tag);
    h = mix_u64(h, p.kernel_text_hbm_va);
    h = mix_u64(h, p.code_hash);
    h = mix_u64(h, p.small_vlm ? 1ULL : 0ULL);
    for (uint32_t d = 0u; d < 5u; ++d) {
        h = mix_u64(h, (static_cast<uint64_t>(p.grid_size[d]) << 32u) | static_cast<uint64_t>(p.box_size[d]));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.tensors.size()));
    for (const ::ge::BlockTpcTensor& t : p.tensors) {
        h = mix_u64(h, block_va(t));
        h = mix_u64(h, static_cast<uint64_t>(t.tensor_config));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_0_size) << 32u) | static_cast<uint64_t>(t.dim_0_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_1_size) << 32u) | static_cast<uint64_t>(t.dim_1_stride));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
    for (uint32_t s : p.srfs) {
        h = mix_u64(h, static_cast<uint64_t>(s));
    }
    return h;
}

inline uint64_t hash_chain_ops(uint64_t h, const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    h = mix_u64(h, static_cast<uint64_t>(ops.size()));
    for (const ::ge::ChainOpSpec& op : ops) {
        h = mix_u64(h, static_cast<uint64_t>(op.engine_group) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(op.wait_before)) << 8u) |
                           (static_cast<uint64_t>(op.flags) << 16u));
        if (op.engine_group == ::ge::kScalGroupTpc) {
            h = hash_tpc_launch(h, op.tpc);
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            h = mix_u64(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.mme_tmpl)));
            h = mix_u64(h, op.mme_addr_a);
            h = mix_u64(h, op.mme_addr_b);
            h = mix_u64(h, op.mme_addr_c);
        }
    }
    return h;
}

inline void stamp_mme_b2b(::ge::ChainOpSpec& op,
                          uint64_t a_lo, uint64_t a_sz,
                          uint64_t b_lo, uint64_t b_sz,
                          uint64_t c_lo, uint64_t c_sz) noexcept {
    if (a_sz == 0ULL || b_sz == 0ULL || c_sz == 0ULL) return;
    op.mme_b2b_reads[0]        = {a_lo, a_lo + a_sz};
    op.mme_b2b_reads[1]        = {b_lo, b_lo + b_sz};
    op.mme_b2b_read_count      = 2u;
    op.mme_b2b_writes[0]       = {c_lo, c_lo + c_sz};
    op.mme_b2b_write_count     = 1u;
    op.mme_b2b_footprint_valid = true;
}

inline void append_fp8_mme_ops(const Entry& entry,
                               const Tmpls& tmpls,
                               bool use_dual_mme,
                               uint32_t rows,
                               uint64_t a_f8_va,
                               uint64_t c_bf16_va,
                               ::ge::ChainBarrierMode mme_wait,
                               std::vector<::ge::ChainOpSpec>& out) {
    const uint64_t a_bytes = uint64_t(rows) * uint64_t(entry.k);
    const uint64_t b_bytes = uint64_t(entry.n) * uint64_t(entry.k);
    const uint64_t c_bytes = uint64_t(rows) * uint64_t(entry.n) * sizeof(uint16_t);
    if (use_dual_mme && tmpls.has_dual_split) {
        const uint32_t half_n     = entry.n / 2u;
        const uint64_t b_half_off = uint64_t(half_n) * uint64_t(entry.k);
        const uint64_t c_half_off = uint64_t(half_n) * sizeof(uint16_t);

        ::ge::ChainOpSpec m0{};
        m0.engine_group = ::ge::kScalGroupMme;
        m0.wait_before  = mme_wait;
        m0.signal_after = true;
        m0.mme_tmpl     = &tmpls.dual_e0;
        m0.mme_addr_a   = a_f8_va;
        m0.mme_addr_b   = entry.weight_f8_va;
        m0.mme_addr_c   = c_bf16_va;
        stamp_mme_b2b(m0, a_f8_va, a_bytes,
                      entry.weight_f8_va, b_half_off,
                      c_bf16_va, (rows == 1u) ? c_half_off : c_bytes);
        out.push_back(std::move(m0));

        ::ge::ChainOpSpec m1{};
        m1.engine_group = ::ge::kScalGroupMme;
        m1.wait_before  = mme_wait;
        m1.signal_after = true;
        m1.flags        = static_cast<uint8_t>(m1.flags | ::ge::kChainOpSameGroupAsPrev);
        m1.mme_tmpl     = &tmpls.dual_e1;
        m1.mme_addr_a   = a_f8_va;
        m1.mme_addr_b   = entry.weight_f8_va + b_half_off;
        m1.mme_addr_c   = c_bf16_va + c_half_off;
        stamp_mme_b2b(m1, a_f8_va, a_bytes,
                      entry.weight_f8_va + b_half_off, b_bytes - b_half_off,
                      c_bf16_va + c_half_off, c_bytes - c_half_off);
        out.push_back(std::move(m1));
    } else {
        ::ge::ChainOpSpec mop{};
        mop.engine_group = ::ge::kScalGroupMme;
        mop.wait_before  = mme_wait;
        mop.signal_after = true;
        mop.mme_tmpl     = &tmpls.coop;
        mop.mme_addr_a   = a_f8_va;
        mop.mme_addr_b   = entry.weight_f8_va;
        mop.mme_addr_c   = c_bf16_va;
        stamp_mme_b2b(mop, a_f8_va, a_bytes,
                      entry.weight_f8_va, b_bytes,
                      c_bf16_va, c_bytes);
        out.push_back(std::move(mop));
    }
}

}  // namespace old_shared

namespace old_prep {
inline uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

inline uint64_t hash_str(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : (a + b - 1u) / b;
}

inline uint64_t block_va(const ::ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline ::ge::TpcTensorDataType block_dtype(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
}

inline bool same_block_layout(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) noexcept {
    return block_va(a) == block_va(b) &&
           block_dtype(a) == block_dtype(b) &&
           a.dim_0_size == b.dim_0_size && a.dim_0_stride == b.dim_0_stride &&
           a.dim_1_size == b.dim_1_size && a.dim_1_stride == b.dim_1_stride &&
           a.dim_2_size == b.dim_2_size && a.dim_2_stride == b.dim_2_stride &&
           a.dim_3_size == b.dim_3_size && a.dim_3_stride == b.dim_3_stride &&
           a.dim_4_size == b.dim_4_size && a.dim_4_stride == b.dim_4_stride;
}

inline bool is_dense_1d_or_2d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1) return false;
    if (t.dim_2_size > 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    return true;
}

inline bool is_dense_3d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1 || t.dim_2_size != d2) return false;
    if (t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    if (d2 > 1u && t.dim_2_stride != d0 * d1) return false;
    return true;
}

inline bool is_dense_4d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1 || t.dim_2_size != d2 || t.dim_3_size != d3) return false;
    if (t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    if (d2 > 1u && t.dim_2_stride != d0 * d1) return false;
    if (d3 > 1u && t.dim_3_stride != d0 * d1 * d2) return false;
    return true;
}

inline uint64_t hash_tpc_launch(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t h = mix_u64(14695981039346656037ULL, tag);
    h = mix_u64(h, p.kernel_text_hbm_va);
    h = mix_u64(h, p.code_hash);
    h = mix_u64(h, p.small_vlm ? 1ULL : 0ULL);
    for (uint32_t d = 0u; d < 5u; ++d) {
        h = mix_u64(h, (static_cast<uint64_t>(p.grid_size[d]) << 32u) | static_cast<uint64_t>(p.box_size[d]));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.tensors.size()));
    for (const ::ge::BlockTpcTensor& t : p.tensors) {
        h = mix_u64(h, block_va(t));
        h = mix_u64(h, static_cast<uint64_t>(t.tensor_config));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_0_size) << 32u) | static_cast<uint64_t>(t.dim_0_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_1_size) << 32u) | static_cast<uint64_t>(t.dim_1_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_2_size) << 32u) | static_cast<uint64_t>(t.dim_2_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_3_size) << 32u) | static_cast<uint64_t>(t.dim_3_stride));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
    for (uint32_t s : p.srfs) {
        h = mix_u64(h, static_cast<uint64_t>(s));
    }
    return h;
}

}  // namespace old_prep

struct OldMix {
    static ::ge::TpcTensorDataType tensor_dtype(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
    }

    static void set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
        t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    }

    static bool ranges_overlap(uint64_t a0, uint64_t a_sz, uint64_t b0, uint64_t b_sz) noexcept {
        return (a_sz > 0ULL && b_sz > 0ULL) && (a0 < b0 + b_sz) && (b0 < a0 + a_sz);
    }

    static uint64_t tensor_span_bytes(const ::ge::BlockTpcTensor& t) noexcept {
        uint64_t elem_b = 4ULL;
        const auto dt = tensor_dtype(t);
        if (dt == ::ge::kTpcDtBf16) elem_b = 2ULL;
        else if (dt == ::ge::kTpcDtFp8_143 || dt == ::ge::kTpcDtUint8) elem_b = 1ULL;
        uint64_t span = std::max<uint64_t>(1ULL, t.dim_0_size);
        if (t.dim_1_size > 1u) span += uint64_t(t.dim_1_size - 1u) * std::max<uint64_t>(1ULL, t.dim_1_stride);
        if (t.dim_2_size > 1u) span += uint64_t(t.dim_2_size - 1u) * std::max<uint64_t>(1ULL, t.dim_2_stride);
        if (t.dim_3_size > 1u) span += uint64_t(t.dim_3_size - 1u) * std::max<uint64_t>(1ULL, t.dim_3_stride);
        if (t.dim_4_size > 1u) span += uint64_t(t.dim_4_size - 1u) * std::max<uint64_t>(1ULL, t.dim_4_stride);
        return span * elem_b;
    }

    static uint64_t compute_tpc_sig(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
        uint64_t h = 14695981039346656037ULL;
        mix_sig(h, tag);
        mix_sig(h, p.kernel_text_hbm_va);
        mix_sig(h, p.code_hash);
        mix_sig(h, p.small_vlm ? 1ULL : 0ULL);
        for (uint32_t d = 0u; d < 5u; ++d) {
            mix_sig(h, (uint64_t(p.grid_size[d]) << 32u) | uint64_t(p.box_size[d]));
        }
        mix_sig(h, static_cast<uint64_t>(p.tensors.size()));
        for (const auto& t : p.tensors) {
            mix_sig(h, tensor_va(t));
            mix_sig(h, t.tensor_config);
            mix_sig(h, (uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
            mix_sig(h, (uint64_t(t.dim_2_size) << 32u) | uint64_t(t.dim_1_stride));
            mix_sig(h, static_cast<uint64_t>(t.dim_2_stride));
        }
        mix_sig(h, static_cast<uint64_t>(p.srfs.size()));
        for (uint32_t s : p.srfs) mix_sig(h, static_cast<uint64_t>(s));
        return h;
    }

    static void mix_sig(uint64_t& h, uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    }

    static void stamp_mme_b2b_footprint(::ge::ChainOpSpec& op,
                                        uint64_t a_lo, uint64_t a_bytes,
                                        uint64_t b_lo, uint64_t b_bytes,
                                        uint64_t c_lo, uint64_t c_bytes) noexcept {
        if (a_bytes == 0ULL || b_bytes == 0ULL || c_bytes == 0ULL) return;
        op.mme_b2b_reads[0]        = {a_lo, a_lo + a_bytes};
        op.mme_b2b_reads[1]        = {b_lo, b_lo + b_bytes};
        op.mme_b2b_read_count      = 2u;
        op.mme_b2b_writes[0]       = {c_lo, c_lo + c_bytes};
        op.mme_b2b_write_count     = 1u;
        op.mme_b2b_footprint_valid = true;
    }

};

namespace po = ::banz::core::part_ops;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    if (++g_failures <= 20) std::fprintf(stderr, "FAIL %s\n", what);
}

using Rng = std::mt19937_64;

uint32_t pick(Rng& r, uint32_t lo, uint32_t hi) { return lo + static_cast<uint32_t>(r() % (hi - lo + 1u)); }

// Dense most of the time, then one field changed, so both answers of the dense checks come up often.
::ge::BlockTpcTensor random_tensor(Rng& r) {
    ::ge::BlockTpcTensor t{};
    po::set_block_va(t, r());
    t.tensor_config = static_cast<uint32_t>(r());
    uint32_t d[4];
    for (uint32_t& v : d) v = pick(r, 0u, 5u);
    t.dim_0_size = d[0]; t.dim_0_stride = 1u;
    t.dim_1_size = d[1]; t.dim_1_stride = d[0];
    t.dim_2_size = d[2]; t.dim_2_stride = d[0] * d[1];
    t.dim_3_size = d[3]; t.dim_3_stride = d[0] * d[1] * d[2];
    t.dim_4_size = pick(r, 0u, 1u);
    uint32_t* const fields[] = {&t.dim_0_stride, &t.dim_1_stride, &t.dim_2_stride, &t.dim_3_stride,
                                &t.dim_4_size,   &t.dim_2_size,   &t.dim_3_size,   &t.dim_4_stride};
    if (r() % 2u == 0u) *fields[r() % 8u] = pick(r, 0u, 9u);
    return t;
}

::ge::TpcLaunchParams random_launch(Rng& r) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = r();
    p.code_hash          = r();
    p.small_vlm          = (r() & 1u) != 0u;
    for (uint32_t d = 0u; d < 5u; ++d) {
        p.grid_size[d] = static_cast<uint32_t>(r());
        p.box_size[d]  = static_cast<uint32_t>(r());
    }
    for (uint32_t i = pick(r, 0u, 6u); i > 0u; --i) p.tensors.push_back(random_tensor(r));
    for (uint32_t i = pick(r, 0u, 6u); i > 0u; --i) p.srfs.push_back(static_cast<uint32_t>(r()));
    return p;
}

bool same_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) {
    const auto same_range = [](const auto& x, const auto& y) { return std::memcmp(&x, &y, sizeof(x)) == 0; };
    return a.engine_group == b.engine_group && a.kind == b.kind && a.wait_before == b.wait_before &&
           a.signal_after == b.signal_after && a.flags == b.flags && a.wait_sob_mask == b.wait_sob_mask &&
           a.signal_sob_slot == b.signal_sob_slot && a.mme_tmpl == b.mme_tmpl && a.mme_addr_a == b.mme_addr_a &&
           a.mme_addr_b == b.mme_addr_b && a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1 &&
           same_range(a.mme_b2b_reads, b.mme_b2b_reads) && same_range(a.mme_b2b_writes, b.mme_b2b_writes) &&
           a.mme_b2b_read_count == b.mme_b2b_read_count && a.mme_b2b_write_count == b.mme_b2b_write_count &&
           a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid;
}

void test_signatures(Rng& r) {
    for (int i = 0; i < 20000; ++i) {
        const ::ge::TpcLaunchParams p   = random_launch(r);
        const uint64_t              tag = r();
        check(po::hash_tpc_launch(tag, p, po::mix_size_stride<2u>) == old_shared::hash_tpc_launch(tag, p), "launch 2");
        check(po::hash_tpc_launch(tag, p, po::mix_size_stride<4u>) == old_prep::hash_tpc_launch(tag, p), "launch 4");
        check(po::hash_tpc_launch(tag, p, po::mix_sizes_3d) == OldMix::compute_tpc_sig(tag, p), "launch 3");
        check(po::mix_u64(tag, r()) != tag, "mix");
    }
    for (const char* s : {"", "a", "mla_kv_norm", "a longer op name / with parts"}) {
        check(po::hash_text(s) == old_shared::hash_str(s) && po::hash_text(s) == old_prep::hash_str(s), "text");
    }
}

void test_tensors(Rng& r) {
    int dense = 0;
    for (int i = 0; i < 200000; ++i) {
        const ::ge::BlockTpcTensor t = random_tensor(r);
        const uint32_t d0 = t.dim_0_size, d1 = t.dim_1_size, d2 = pick(r, 0u, 5u), d3 = pick(r, 0u, 5u);
        const bool     two = old_shared::is_dense_2d(t, d0, d1);
        dense += two ? 1 : 0;
        check(po::is_dense_2d(t, d0, d1) == two && old_prep::is_dense_1d_or_2d(t, d0, d1) == two, "dense 2d");
        check(!po::is_dense_2d(t, d0 + 1u, d1) && !po::is_dense_2d(t, d0, d1 + 1u), "dense 2d other size");
        check(po::is_dense_3d(t, d0, d1, d2) == old_prep::is_dense_3d(t, d0, d1, d2), "dense 3d");
        check(po::is_dense_3d(t, d0, d1, t.dim_2_size) == old_prep::is_dense_3d(t, d0, d1, t.dim_2_size), "dense 3d b");
        check(po::is_dense_4d(t, d0, d1, t.dim_2_size, d3) == old_prep::is_dense_4d(t, d0, d1, t.dim_2_size, d3), "4d");
        check(po::is_dense_4d(t, d0, d1, t.dim_2_size, t.dim_3_size) ==
                  old_prep::is_dense_4d(t, d0, d1, t.dim_2_size, t.dim_3_size), "dense 4d b");
        check(po::tensor_span_bytes(t) == OldMix::tensor_span_bytes(t), "span");
        check(po::block_va(t) == old_shared::block_va(t) && po::block_dtype(t) == old_shared::block_dtype(t), "facts");
        const uint64_t a = pick(r, 0u, 40u), b = pick(r, 0u, 40u), x = pick(r, 0u, 20u), y = pick(r, 0u, 20u);
        check(po::ranges_overlap(a, x, b, y) == OldMix::ranges_overlap(a, x, b, y), "overlap");
    }
    check(dense > 1000 && dense < 199000, "both dense answers seen");
}

void test_barriers() {
    for (uint32_t g = 0u; g < 256u; ++g) {
        const uint8_t pg = static_cast<uint8_t>(g);
        check(po::wait_for_prev_group(pg) == old_shared::wait_for_prev_group(pg), "barrier");
        const auto     w   = po::wait_for_prev_group(pg);
        const uint64_t old = old_shared::mix_u64(old_shared::mix_u64(77ULL, 99ULL),
                                                 (static_cast<uint64_t>(static_cast<uint8_t>(w)) << 8u) | g);
        check(po::mix_entry(77ULL, 99ULL, w, pg) == old, "entry signature");
        ::ge::TpcLaunchParams p{};
        p.code_hash = g + 1u;
        std::vector<::ge::ChainOpSpec> ops(1u);
        uint64_t                       sig  = 77ULL;
        uint8_t                        last = 0u;
        po::add_tpc_op(p, 99ULL, pg, ops, sig, last);
        ::ge::ChainOpSpec top{};
        top.engine_group = ::ge::kScalGroupTpc;
        top.wait_before  = w;
        top.signal_after = true;
        top.tpc          = p;
        check(ops.size() == 2u && same_op(ops[1], top) && ops[1].tpc.code_hash == p.code_hash && sig == old &&
                  last == ::ge::kScalGroupTpc,
              "one added core launch");
    }
    for (uint32_t a = 0u; a < 60u; ++a) {
        for (uint32_t b = 0u; b < 9u; ++b) check(po::ceil_div_u32(a, b) == old_shared::ceil_div_u32(a, b), "ceil");
    }
}

void test_mme_jobs(Rng& r) {
    Tmpls t{};
    for (int i = 0; i < 20000; ++i) {
        t.has_dual_split    = (r() & 1u) != 0u;
        const bool     dual = (r() & 1u) != 0u;
        const uint32_t rows = pick(r, 0u, 3u);
        const Entry    e{pick(r, 0u, 3u) * 128u, pick(r, 0u, 3u) * 128u, r() >> 8u};
        const uint64_t a = r() >> 8u, c = r() >> 8u;
        const auto     w = static_cast<::ge::ChainBarrierMode>(r() % 4u);
        std::vector<::ge::ChainOpSpec> was, is;
        old_shared::append_fp8_mme_ops(e, t, dual, rows, a, c, w, was);
        po::append_fp8_mme_ops({a, e.weight_f8_va, c, rows, e.k, e.n}, t, dual, w, is);
        bool same = was.size() == is.size();
        for (size_t k = 0u; same && k < is.size(); ++k) same = same_op(was[k], is[k]);
        check(same, "matrix job");
    }
}

}  // namespace

int main() {
    Rng r(20261225ULL);
    test_signatures(r);
    test_tensors(r);
    test_barriers();
    test_mme_jobs(r);
    std::printf("core_part_ops: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
