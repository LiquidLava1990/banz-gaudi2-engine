// CTest core_chain_ops: the core TPC and MME op makers (banz/core/chain/chain_ops.hpp) give the same ops as the two
// step chains' own makers before the move (kept below word for word as the oracle, renamed old_dd_* for the four card
// step chain and old_q4_* for the other): one dim and three dim TPC ops with and without a fixed start engine, extra
// flags, a joined program's mode word, no signal; MME ops with and without Cout1, and the back to back footprint stamp
// over every input and output type, empty shapes, zero and sentinel addresses. Host only.
#include "banz/core/chain/chain_ops.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace cc = banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

struct OldDdKernel {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    int32_t  join_mode = -1;
};

struct OldQ4Kernel {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
};

inline constexpr uint64_t kOldQ4SentinelVaBase = 0x0000A40000000000ULL;

inline constexpr uint32_t old_ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline ::ge::ChainOpSpec old_dd_tpc_op_base(const OldDdKernel& k,
                                        std::vector<::ge::BlockTpcTensor> tensors,
                                        std::vector<uint32_t> srfs,
                                        uint32_t wait_mask,
                                        int32_t signal_slot,
                                        bool pin_tpc0,
                                        int32_t explicit_start_tpc,
                                        uint8_t extra_flags) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.kind         = ::ge::ChainOpKind::kNormal;
    op.wait_before  = ::ge::ChainBarrierMode::kNone;
    const bool has_explicit_start = pin_tpc0 || (explicit_start_tpc >= 0);
    op.flags        = static_cast<uint8_t>(::ge::kChainOpExplicitSobSlots |
                                           (has_explicit_start ? ::ge::kChainOpExplicitTpcStart : 0u) |
                                           extra_flags);
    op.tpc_start_engine = (explicit_start_tpc >= 0) ? static_cast<uint8_t>(explicit_start_tpc) : 0u;
    op.wait_sob_mask    = wait_mask;
    op.signal_after     = signal_slot >= 0;
    op.signal_sob_slot  = (signal_slot >= 0) ? static_cast<uint8_t>(signal_slot) : 0u;
    if (k.join_mode >= 0) srfs.insert(srfs.begin(), static_cast<uint32_t>(k.join_mode));
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    return op;
}

inline ::ge::ChainOpSpec old_dd_make_tpc_op(const OldDdKernel& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t grid0,
                                     uint32_t active_tpcs,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     bool pin_tpc0 = false,
                                     int32_t explicit_start_tpc = -1,
                                     uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op = old_dd_tpc_op_base(k, std::move(tensors), std::move(srfs), wait_mask, signal_slot, pin_tpc0,
                                          explicit_start_tpc, extra_flags);
    op.tpc.grid_size[0] = std::max(1u, grid0);
    op.tpc.box_size[0]  = std::max(1u, old_ceil_div(op.tpc.grid_size[0], std::max(1u, active_tpcs)));
    return op;
}

inline ::ge::ChainOpSpec old_dd_make_tpc_op_3d(const OldDdKernel& k,
                                         std::vector<::ge::BlockTpcTensor> tensors,
                                         std::vector<uint32_t> srfs,
                                         uint32_t grid0,
                                         uint32_t grid1,
                                         uint32_t grid2,
                                         uint32_t box0,
                                         uint32_t box1,
                                         uint32_t box2,
                                         uint32_t wait_mask,
                                         int32_t signal_slot,
                                         bool pin_tpc0 = false,
                                         int32_t explicit_start_tpc = -1,
                                         uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op = old_dd_tpc_op_base(k, std::move(tensors), std::move(srfs), wait_mask, signal_slot, pin_tpc0,
                                          explicit_start_tpc, extra_flags);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.grid_size[1]       = std::max(1u, grid1);
    op.tpc.grid_size[2]       = std::max(1u, grid2);
    op.tpc.box_size[0]        = std::max(1u, box0);
    op.tpc.box_size[1]        = std::max(1u, box1);
    op.tpc.box_size[2]        = std::max(1u, box2);
    return op;
}

inline ::ge::ChainOpSpec old_dd_make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     uint64_t addr_cout1 = 0ULL) {
    ::ge::ChainOpSpec op{};
    op.engine_group   = ::ge::kScalGroupMme;
    op.kind           = ::ge::ChainOpKind::kNormal;
    op.wait_before    = ::ge::ChainBarrierMode::kNone;
    op.flags          = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask  = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.mme_tmpl       = tmpl;
    op.mme_addr_a     = addr_a;
    op.mme_addr_b     = addr_b;
    op.mme_addr_c     = addr_c;
    op.mme_addr_cout1 = addr_cout1;
    return op;
}

inline constexpr uint32_t old_dd_tpc_sob_bit(uint32_t slot) noexcept {
    return 1u << (slot & 15u);
}

inline constexpr uint32_t old_dd_mme_sob_bit(uint32_t slot) noexcept {
    return 1u << (16u + (slot & 7u));
}

inline ::ge::ChainOpSpec old_q4_make_tpc_op_1d(const OldQ4Kernel& k,
                                        std::vector<::ge::BlockTpcTensor> tensors,
                                        std::vector<uint32_t> srfs,
                                        uint32_t grid0,
                                        uint32_t active_tpcs,
                                        uint32_t wait_mask,
                                        int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupTpc;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.box_size[0]        = std::max(1u, old_ceil_div(op.tpc.grid_size[0], std::max(1u, active_tpcs)));
    return op;
}

inline ::ge::ChainOpSpec old_q4_make_tpc_op_nd(const OldQ4Kernel& k,
                                        std::vector<::ge::BlockTpcTensor> tensors,
                                        std::vector<uint32_t> srfs,
                                        std::array<uint32_t, 3> grid,
                                        std::array<uint32_t, 3> box,
                                        uint32_t wait_mask,
                                        int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupTpc;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    for (size_t i = 0u; i < 3u; ++i) {
        op.tpc.grid_size[i] = std::max(1u, grid[i]);
        op.tpc.box_size[i]  = std::max(1u, box[i]);
    }
    return op;
}

inline ::ge::ChainOpSpec old_q4_make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group  = ::ge::kScalGroupMme;
    op.kind          = ::ge::ChainOpKind::kNormal;
    op.wait_before   = ::ge::ChainBarrierMode::kNone;
    op.flags         = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
    }
    op.mme_tmpl   = tmpl;
    op.mme_addr_a = addr_a;
    op.mme_addr_b = addr_b;
    op.mme_addr_c = addr_c;
    auto is_sentinel = [](uint64_t va) noexcept {
        return (va >> 41u) == (kOldQ4SentinelVaBase >> 41u);
    };
    if (tmpl != nullptr && tmpl->key.m > 0u && tmpl->key.k > 0u && tmpl->key.n > 0u &&
        addr_a != 0ULL && addr_b != 0ULL && addr_c != 0ULL &&
        !is_sentinel(addr_a) && !is_sentinel(addr_b) && !is_sentinel(addr_c)) {
        const uint64_t in_eb = (tmpl->key.dtype == ::ge::MmeDType::FP8_143 ||
                                tmpl->key.dtype == ::ge::MmeDType::FP8_152) ? 1ULL : 2ULL;
        const uint64_t out_eb = (tmpl->key.out_dtype == ::ge::MmeDType::FP32) ? 4ULL : 2ULL;
        const uint64_t bytes_a = uint64_t(tmpl->key.m) * uint64_t(tmpl->key.k) * in_eb;
        const uint64_t bytes_b = uint64_t(tmpl->key.k) * uint64_t(tmpl->key.n) * in_eb;
        const uint64_t bytes_c = uint64_t(tmpl->key.m) * uint64_t(tmpl->key.n) * out_eb;
        op.mme_b2b_reads[0]       = {addr_a, addr_a + bytes_a};
        op.mme_b2b_reads[1]       = {addr_b, addr_b + bytes_b};
        op.mme_b2b_read_count     = 2u;
        op.mme_b2b_writes[0]      = {addr_c, addr_c + bytes_c};
        op.mme_b2b_write_count    = 1u;
        op.mme_b2b_footprint_valid = true;
    }
    return op;
}

bool same_ranges(const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& a,
                 const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& b) {
    for (size_t i = 0u; i < a.size(); ++i) {
        if (a[i].lo != b[i].lo || a[i].hi != b[i].hi) return false;
    }
    return true;
}

bool same_tpc(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) {
    if (a.kernel_text_hbm_va != b.kernel_text_hbm_va || a.code_hash != b.code_hash || a.small_vlm != b.small_vlm) {
        return false;
    }
    if (a.srfs != b.srfs || a.tensors.size() != b.tensors.size()) return false;
    if (!a.tensors.empty() &&
        std::memcmp(a.tensors.data(), b.tensors.data(), a.tensors.size() * sizeof(::ge::BlockTpcTensor)) != 0) {
        return false;
    }
    for (size_t i = 0u; i < 5u; ++i) {
        if (a.grid_size[i] != b.grid_size[i] || a.box_size[i] != b.box_size[i] || a.base_cord[i] != b.base_cord[i]) {
            return false;
        }
    }
    return a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token &&
           a.rd_rate_limit_rst_token == b.rd_rate_limit_rst_token;
}

bool same_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) {
    const bool head = a.engine_group == b.engine_group && a.wait_before == b.wait_before &&
                      a.signal_after == b.signal_after && a.tpc_start_engine == b.tpc_start_engine &&
                      a.flags == b.flags && a.kind == b.kind && a.signal_sob_slot == b.signal_sob_slot &&
                      a.wait_sob_mask == b.wait_sob_mask;
    const bool mme = a.mme_tmpl == b.mme_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
                     a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1;
    const bool b2b = a.mme_b2b_read_count == b.mme_b2b_read_count &&
                     a.mme_b2b_write_count == b.mme_b2b_write_count &&
                     a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid &&
                     same_ranges(a.mme_b2b_reads, b.mme_b2b_reads) && same_ranges(a.mme_b2b_writes, b.mme_b2b_writes);
    return head && mme && b2b && same_tpc(a.tpc, b.tpc);
}

void same(const ::ge::ChainOpSpec& got, const ::ge::ChainOpSpec& want, const std::string& what) {
    ++g_checks;
    if (same_op(got, want)) return;
    ++g_failures;
    if (g_failures <= 20) std::printf("MISMATCH %s\n", what.c_str());
}

std::vector<::ge::BlockTpcTensor> sample_tensors(uint32_t n) {
    std::vector<::ge::BlockTpcTensor> t(n);
    for (uint32_t i = 0u; i < n; ++i) {
        t[i].base_addr_low = 0x1000u * (i + 1u);
        t[i].dim_0_size    = i + 3u;
    }
    return t;
}

cc::TpcKernelRef ref_of(const OldDdKernel& k) {
    return cc::TpcKernelRef{k.hbm_va, k.code_hash, k.small_vlm, k.join_mode};
}

void check_tpc(const OldDdKernel& dk, uint32_t grid, uint32_t tpcs, int32_t sig, const std::string& tag) {
    const OldQ4Kernel qk{dk.hbm_va, dk.code_hash, dk.small_vlm};
    const cc::TpcKernelRef q_ref{dk.hbm_va, dk.code_hash, dk.small_vlm, -1};
    const std::vector<uint32_t> srfs = {7u, 9u};
    const uint32_t wait = 0x00A5'0003u;
    for (const bool pin : {false, true}) {
        for (const int32_t start : {-1, 0, 5, 23}) {
            for (const uint8_t extra : {uint8_t{0u}, uint8_t{0x40u}, uint8_t{0x80u}}) {
                const std::string t = tag + " pin " + std::to_string(pin) + " start " + std::to_string(start) +
                                      " extra " + std::to_string(extra);
                same(cc::tpc_op(ref_of(dk), sample_tensors(3u), srfs, grid, tpcs, wait, sig, pin, start, extra),
                     old_dd_make_tpc_op(dk, sample_tensors(3u), srfs, grid, tpcs, wait, sig, pin, start, extra),
                     t + " tpc 1d");
                same(cc::tpc_op_3d(ref_of(dk), sample_tensors(2u), srfs, {grid, tpcs, 0u}, {tpcs, 0u, grid}, wait,
                                   sig, pin, start, extra),
                     old_dd_make_tpc_op_3d(dk, sample_tensors(2u), srfs, grid, tpcs, 0u, tpcs, 0u, grid, wait, sig,
                                           pin, start, extra),
                     t + " tpc 3d");
            }
        }
    }
    same(cc::tpc_op(q_ref, sample_tensors(4u), srfs, grid, tpcs, wait, sig),
         old_q4_make_tpc_op_1d(qk, sample_tensors(4u), srfs, grid, tpcs, wait, sig), tag + " q4 tpc 1d");
    same(cc::tpc_op_3d(q_ref, sample_tensors(1u), srfs, {grid, 2u, 0u}, {0u, tpcs, 3u}, wait, sig),
         old_q4_make_tpc_op_nd(qk, sample_tensors(1u), srfs, {grid, 2u, 0u}, {0u, tpcs, 3u}, wait, sig),
         tag + " q4 tpc nd");
}

void check_tpc_all() {
    for (const int32_t join : {-1, 0, 3}) {
        for (const bool svlm : {false, true}) {
            const OldDdKernel dk{0x7F00'1234'5000ULL, 0xDEAD'BEEF'0000'0001ULL, svlm, join};
            for (const uint32_t grid : {0u, 1u, 23u, 24u, 25u, 4096u}) {
                for (const uint32_t tpcs : {0u, 1u, 8u, 24u}) {
                    for (const int32_t sig : {-1, 0, 7, 15}) {
                        check_tpc(dk, grid, tpcs, sig, "join " + std::to_string(join) + " svlm " +
                                                           std::to_string(svlm) + " grid " + std::to_string(grid) +
                                                           " tpcs " + std::to_string(tpcs) + " sig " +
                                                           std::to_string(sig));
                    }
                }
            }
        }
    }
}

void check_mme_all() {
    const ::ge::MmeDType kTypes[] = {::ge::MmeDType::BF16, ::ge::MmeDType::FP8_143, ::ge::MmeDType::FP8_152,
                                     ::ge::MmeDType::FP16, ::ge::MmeDType::FP32};
    const uint64_t kAddrs[] = {0ULL, 0x0000'0100'0000'0000ULL, kOldQ4SentinelVaBase | 0x1000ULL,
                               kOldQ4SentinelVaBase + (1ULL << 41u), 0x0000'D574'0000'0000ULL};
    for (const ::ge::MmeDType in : kTypes) {
        for (const ::ge::MmeDType out : kTypes) {
            for (const uint32_t m : {0u, 1u, 64u}) {
                ::ge::MmeDescriptorTemplate tmpl{};
                tmpl.key.m = m;
                tmpl.key.k = 128u;
                tmpl.key.n = (m == 1u) ? 0u : 4096u;
                tmpl.key.dtype = in;
                tmpl.key.out_dtype = out;
                for (const ::ge::MmeDescriptorTemplate* t : {static_cast<const ::ge::MmeDescriptorTemplate*>(nullptr),
                                                            static_cast<const ::ge::MmeDescriptorTemplate*>(&tmpl)}) {
                    for (const uint64_t a : kAddrs) {
                        for (const uint64_t c : kAddrs) {
                            for (const int32_t sig : {-1, 0, 7}) {
                                const uint64_t b = 0x0000'0200'0000'0000ULL;
                                const std::string tag = "mme m " + std::to_string(m) + " a " + std::to_string(a) +
                                                        " c " + std::to_string(c) + " sig " + std::to_string(sig);
                                same(cc::mme_op(t, a, b, c, 0x10003u, sig),
                                     old_dd_make_mme_op(t, a, b, c, 0x10003u, sig), tag + " dd");
                                same(cc::mme_op(t, a, b, c, 0x10003u, sig, c + 64u),
                                     old_dd_make_mme_op(t, a, b, c, 0x10003u, sig, c + 64u), tag + " dd cout1");
                                ::ge::ChainOpSpec q = cc::mme_op(t, a, b, c, 0x10003u, sig);
                                cc::stamp_mme_footprint(q, kOldQ4SentinelVaBase);
                                same(q, old_q4_make_mme_op(t, a, b, c, 0x10003u, sig), tag + " q4 footprint");
                                ::ge::ChainOpSpec qb = cc::mme_op(t, a, a, c, 0x10003u, sig);
                                cc::stamp_mme_footprint(qb, kOldQ4SentinelVaBase);
                                same(qb, old_q4_make_mme_op(t, a, a, c, 0x10003u, sig), tag + " q4 footprint b=a");
                            }
                        }
                    }
                }
            }
        }
    }
}

void check_sob_bits() {
    for (uint32_t s = 0u; s < 64u; ++s) {
        ++g_checks;
        if (cc::tpc_sob_bit(s) != old_dd_tpc_sob_bit(s) || cc::mme_sob_bit(s) != old_dd_mme_sob_bit(s)) ++g_failures;
    }
}

}  // namespace

int main() {
    check_tpc_all();
    check_mme_all();
    check_sob_bits();
    ++g_checks;
    if (cc::TpcKernelRef{}.valid() || !cc::TpcKernelRef{1ULL, 0ULL, false, -1}.valid()) ++g_failures;
    std::printf("core_chain_ops: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
