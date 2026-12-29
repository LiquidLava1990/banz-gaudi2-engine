// Core step chain: the op list of one exact count MoE chunk on one kernel with three modes and two matrix jobs per
// expert. Per expert: gather the rows and expand w13, MME w13, SwiGLU with the previous expert's scatter add and the
// w2 expansion, MME w2. The last op adds the last expert, with or without the epilogue (shared expert, store, zero).
// Header only, no switch. All addresses are the caller's (real ones or patch sentinels).
#pragma once

#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace banz::core::chain {

// The six packed tables of one expert, when every expert has its own addresses.
enum class ExpertTable : uint8_t { kW1Pk = 0u, kW1St = 1u, kW3Pk = 2u, kW3St = 3u, kW2Pk = 4u, kW2St = 5u };

// Packed values and block scales of one matrix over all experts, bytes from one expert to the next.
struct PackedMatrix {
    uint64_t pk_va = 0ULL, st_va = 0ULL;
    uint32_t pk_stride = 0u, st_stride = 0u;
};

struct RmwMoeJob {
    uint32_t k_exp = 0u, start_slot = 0u, rows = 0u, cap = 0u, total_slots = 0u;
    uint32_t hidden = 0u, inter = 0u, experts = 0u;
    float    swiglu_limit = 0.0f;
    uint32_t tpc_cores = 24u;
    bool     epilogue            = false;  // The last op stores the result; else it only adds the last expert
    bool     epilogue_if_empty   = false;  // ... also when there is no expert at all
    bool     add_shared          = false;  // The epilogue adds the shared expert's output
    std::function<uint64_t(uint32_t rel_slot, ExpertTable table)> expert_va;  // Set: every expert has own addresses
    bool     halves_together     = false;  // With own addresses: w3 expands beside w1, not after it

    TpcKernelRef                       kernel{};
    const ::ge::MmeDescriptorTemplate* w13_tmpl = nullptr;
    const ::ge::MmeDescriptorTemplate* w2_tmpl  = nullptr;

    PackedMatrix w13{}, w2{};
    uint64_t     idle_pk_va = 0ULL, idle_st_va = 0ULL;  // Named by the add only launch, which reads no weight
    uint64_t     cc13_va = 0ULL, cs13_va = 0ULL, cc2_va = 0ULL, cs2_va = 0ULL;
    uint64_t     meta_va = 0ULL, weight_va = 0ULL, shared_scale_va = 0ULL, dst_va = 0ULL;
    uint64_t     x_va = 0ULL, x_scale_va = 0ULL, shared_out_va = 0ULL, shared_row_scale_va = 0ULL, acc_va = 0ULL;

    std::array<uint64_t, 2> w1_tile{}, w3_tile{}, w2_tile{};  // By bank; w3 lies behind w1, one w13 tile may serve both banks
    std::array<uint64_t, 2> x_tile{}, xs_tile{}, hq_tile{}, hs_tile{}, gu_raw{}, out_raw{};
};

// Takes the six tables of row tiles of an SRAM layout.
template <typename Layout>
void take_row_tiles(const Layout& s, RmwMoeJob& j) noexcept {
    for (size_t b = 0u; b < 2u; ++b) {
        j.x_tile[b]  = s.x_tile[b];
        j.xs_tile[b] = s.xs_tile[b];
        j.hq_tile[b] = s.hq_tile[b];
        j.hs_tile[b] = s.hs_tile[b];
        j.gu_raw[b]  = s.gu_raw[b];
        j.out_raw[b] = s.out_raw[b];
    }
}

// The same with the four weight tiles of a layout that expands w13 into one tile.
template <typename Layout>
void take_rmw_tiles(const Layout& s, RmwMoeJob& j) noexcept {
    take_row_tiles(s, j);
    j.w1_tile.fill(s.rmw_slot[0]);
    j.w3_tile.fill(s.rmw_slot[1]);
    j.w2_tile = {s.rmw_slot[2], s.rmw_slot[3]};
}

class RmwMoeChain {
public:
    explicit RmwMoeChain(const RmwMoeJob& job) : j_(job) {}

    std::vector<::ge::ChainOpSpec> build() {
        if (j_.k_exp == 0u) {
            if (j_.epilogue && j_.epilogue_if_empty) store(kNoSlot, 0u, 0u);
            return std::move(ops_);
        }
        ops_.reserve(static_cast<size_t>(j_.k_exp) * (j_.expert_va != nullptr ? 5u : 4u) + 2u);
        int32_t w13_done = next_mme();
        int32_t w2_prev  = kNoSlot;
        first_matrix(0u, 0u, 0u, w13_done);
        for (uint32_t k = 0u; k < j_.k_exp; ++k) {
            const uint32_t b        = k & 1u;
            const int32_t  expanded = next_tpc();
            const int32_t  w2_done  = next_mme();
            activate(k, b, mme_bit(w13_done) | mme_bit(w2_prev), expanded);
            ops_.push_back(mme_op(j_.w2_tmpl, j_.hq_tile[b], j_.w2_tile[b], j_.out_raw[b], tpc_bit(expanded),
                                  w2_done));
            if (k + 1u < j_.k_exp) {
                w13_done = next_mme();
                first_matrix(k + 1u, b ^ 1u, tpc_bit(expanded), w13_done);
            }
            w2_prev = w2_done;
        }
        const int32_t  last = slot(j_.k_exp - 1u);
        const uint32_t bank = (j_.k_exp - 1u) & 1u;
        if (j_.epilogue) store(last, bank, mme_bit(w2_prev));
        else expand_w13(last, bank, kNoSlot, 0u, mme_bit(w2_prev), kNoSlot);
        return std::move(ops_);
    }

private:
    static constexpr int32_t  kNoSlot       = -1;
    static constexpr uint32_t kGather       = 1u;
    static constexpr uint32_t kSwigluWeight = 4u;
    static constexpr uint32_t kQuantHidden  = 8u;
    static constexpr uint32_t kSkipShared   = 16u;
    static constexpr uint32_t kSharedScaled = 32u;
    static constexpr uint32_t kZeroAcc      = 64u;

    using Tensor = ::ge::BlockTpcTensor;

    struct Srfs {
        uint32_t mode;
        int32_t  swiglu_slot, add_slot, expert_slot;
        uint32_t cap_word, flags;
    };

    // Signals count up without a reset, so a slot may be used again in turn.
    int32_t next_tpc() noexcept { return static_cast<int32_t>((tpc_count_++) & 15u); }
    int32_t next_mme() noexcept { return static_cast<int32_t>((mme_count_++) & 7u); }
    static uint32_t tpc_bit(int32_t s) noexcept { return s < 0 ? 0u : tpc_sob_bit(static_cast<uint32_t>(s)); }
    static uint32_t mme_bit(int32_t s) noexcept { return s < 0 ? 0u : mme_sob_bit(static_cast<uint32_t>(s)); }
    int32_t slot(uint32_t k) const noexcept { return static_cast<int32_t>(j_.start_slot + k); }

    // The 15 tensors every mode has: weights (4), routes (2), scales (2), the mode's rows (4), the add (3).
    void launch(const std::array<Tensor, 4>& weights, const Tensor& scale, const std::array<Tensor, 4>& rows,
                uint32_t add_bank, const Srfs& s, uint32_t wait, int32_t signal) {
        std::vector<Tensor> t(weights.begin(), weights.end());
        t.reserve(15u);
        t.push_back(tpc_tensor_2d(j_.meta_va, ::ge::kTpcDtInt32, j_.cap + 1u, j_.total_slots));
        t.push_back(tpc_tensor_2d(j_.weight_va, ::ge::kTpcDtFp32, j_.cap, j_.total_slots));
        t.push_back(scale);
        t.push_back(tpc_tensor_2d(j_.cs2_va, ::ge::kTpcDtFp32, j_.hidden, j_.experts));
        t.insert(t.end(), rows.begin(), rows.end());
        t.push_back(tpc_tensor_2d(j_.out_raw[add_bank], ::ge::kTpcDtBf16, j_.hidden, j_.cap));
        t.push_back(tpc_tensor_1d(j_.hs_tile[add_bank], ::ge::kTpcDtFp32, j_.cap));
        t.push_back(tpc_tensor_2d(j_.acc_va, ::ge::kTpcDtFp32, j_.hidden, j_.rows));
        std::vector<uint32_t> srfs = {s.mode,
                                      static_cast<uint32_t>(s.swiglu_slot),
                                      static_cast<uint32_t>(s.add_slot),
                                      static_cast<uint32_t>(s.expert_slot),
                                      s.cap_word,
                                      scalar::f32_bits(j_.swiglu_limit),
                                      s.flags};
        ops_.push_back(tpc_op(j_.kernel, std::move(t), std::move(srfs), j_.tpc_cores, j_.tpc_cores, wait, signal));
    }

    Tensor scale13() const { return tpc_tensor_2d(j_.cs13_va, ::ge::kTpcDtFp32, 2u * j_.inter, j_.experts); }

    std::array<Tensor, 4> gather_rows(uint32_t bank) const {
        return {tpc_tensor_2d(j_.x_va, ::ge::kTpcDtFp8_143, j_.hidden, j_.rows),
                tpc_tensor_1d(j_.x_scale_va, ::ge::kTpcDtFp32, j_.rows),
                tpc_tensor_2d(j_.x_tile[bank], ::ge::kTpcDtFp8_143, j_.hidden, j_.cap),
                tpc_tensor_1d(j_.xs_tile[bank], ::ge::kTpcDtFp32, j_.cap)};
    }

    // w13 of expert k into its tile, then its MME job.
    void first_matrix(uint32_t k, uint32_t bank, uint32_t wait, int32_t signal) {
        uint32_t ready = 0u;
        if (j_.expert_va != nullptr) {
            const int32_t w1 = next_tpc();
            const int32_t w3 = next_tpc();
            expand_half(k, 0u, bank, kGather | kSwigluWeight, wait, w1);
            expand_half(k, 1u, bank, kSwigluWeight, j_.halves_together ? 0u : tpc_bit(w1), w3);
            ready = tpc_bit(w1) | tpc_bit(w3);
        } else {
            const int32_t w13 = next_tpc();
            expand_w13(kNoSlot, 0u, slot(k), bank, wait, w13);
            ready = tpc_bit(w13);
        }
        ops_.push_back(mme_op(j_.w13_tmpl, j_.x_tile[bank], j_.w1_tile[bank], j_.gu_raw[bank], ready, signal));
    }

    // Mode 0: gather and expand w1 with w3 in one table; without an expert only the add of `add_slot`.
    void expand_w13(int32_t add_slot, uint32_t add_bank, int32_t expert_slot, uint32_t bank, uint32_t wait,
                    int32_t signal) {
        const bool     idle = expert_slot < 0;
        const uint32_t H = j_.hidden, two_i = 2u * j_.inter;
        launch({tpc_tensor_3d_strided(idle ? j_.idle_pk_va : j_.w13.pk_va, ::ge::kTpcDtUint8, H / 2u, two_i, H / 2u,
                                      j_.experts, j_.w13.pk_stride),
                tpc_tensor_3d_strided(idle ? j_.idle_st_va : j_.w13.st_va, ::ge::kTpcDtUint8, H / 32u, two_i, H / 32u,
                                      j_.experts, j_.w13.st_stride),
                tpc_tensor_2d(j_.cc13_va, ::ge::kTpcDtUint8, two_i, j_.experts),
                tpc_tensor_2d(j_.w1_tile[bank], ::ge::kTpcDtFp8_143, H, two_i)},
               scale13(), gather_rows(bank), add_bank,
               {0u, kNoSlot, add_slot, expert_slot, j_.cap, (idle ? 0u : kGather) | kSwigluWeight}, wait, signal);
    }

    // Mode 0 for one of w1 (half 0) and w3 (half 1) from the expert's own table, side by side in the tile.
    void expand_half(uint32_t k, uint32_t half, uint32_t bank, uint32_t flags, uint32_t wait, int32_t signal) {
        const uint32_t H = j_.hidden, I = j_.inter;
        const uint64_t pk = j_.expert_va(k, half == 0u ? ExpertTable::kW1Pk : ExpertTable::kW3Pk);
        const uint64_t st = j_.expert_va(k, half == 0u ? ExpertTable::kW1St : ExpertTable::kW3St);
        launch({tpc_tensor_2d(pk, ::ge::kTpcDtUint8, H / 2u, I), tpc_tensor_2d(st, ::ge::kTpcDtUint8, H / 32u, I),
                tpc_tensor_2d_strided(j_.cc13_va + uint64_t(half) * I, ::ge::kTpcDtUint8, I, j_.experts, 2u * I),
                tpc_tensor_2d((half == 0u ? j_.w1_tile : j_.w3_tile)[bank], ::ge::kTpcDtFp8_143, H, I)},
               scale13(), gather_rows(bank), 0u, {0u, kNoSlot, kNoSlot, slot(k), j_.cap, flags}, wait, signal);
    }

    // One w2 table of expert k, `d0` bytes wide: its own address or its place in the table of all experts.
    Tensor w2_table(uint32_t k, ExpertTable own, uint64_t all_va, uint32_t stride, uint32_t d0) const {
        if (j_.expert_va != nullptr) return tpc_tensor_2d(j_.expert_va(k, own), ::ge::kTpcDtUint8, d0, j_.hidden);
        return tpc_tensor_3d_strided(all_va, ::ge::kTpcDtUint8, d0, j_.hidden, d0, j_.experts, stride);
    }

    // Mode 1: SwiGLU of expert k, the add of expert k - 1, w2 of expert k into its tile.
    void activate(uint32_t k, uint32_t bank, uint32_t wait, int32_t signal) {
        const uint32_t H = j_.hidden, I = j_.inter;
        launch({w2_table(k, ExpertTable::kW2Pk, j_.w2.pk_va, j_.w2.pk_stride, I / 2u),
                w2_table(k, ExpertTable::kW2St, j_.w2.st_va, j_.w2.st_stride, I / 32u),
                tpc_tensor_2d(j_.cc2_va, ::ge::kTpcDtUint8, H, j_.experts),
                tpc_tensor_2d(j_.w2_tile[bank], ::ge::kTpcDtFp8_143, I, H)},
               scale13(),
               {tpc_tensor_2d(j_.gu_raw[bank], ::ge::kTpcDtBf16, 2u * I, j_.cap),
                tpc_tensor_1d(j_.xs_tile[bank], ::ge::kTpcDtFp32, j_.cap),
                tpc_tensor_2d(j_.hq_tile[bank], ::ge::kTpcDtFp8_143, I, j_.cap),
                tpc_tensor_1d(j_.hs_tile[bank], ::ge::kTpcDtFp32, j_.cap)},
               bank ^ 1u,
               {1u, slot(k), k >= 1u ? slot(k - 1u) : kNoSlot, slot(k), j_.cap, kSwigluWeight | kQuantHidden}, wait,
               signal);
    }

    // Mode 2: the add of the last expert, the shared expert's output on the rank that has it, the store, acc to zero.
    void store(int32_t add_slot, uint32_t add_bank, uint32_t wait) {
        const uint32_t H = j_.hidden, I = j_.inter;
        const uint32_t flags = (add_slot >= 0 ? kSwigluWeight : 0u) | kZeroAcc |
                               (j_.add_shared ? kSharedScaled : kSkipShared);
        const Tensor   row_scale = tpc_tensor_1d(j_.shared_row_scale_va, ::ge::kTpcDtFp32, j_.rows);
        launch({tpc_tensor_2d(j_.w2_tile[0], ::ge::kTpcDtUint8, I / 2u, H),
                tpc_tensor_2d(j_.w2_tile[0], ::ge::kTpcDtUint8, I / 32u, H),
                tpc_tensor_2d(j_.cc2_va, ::ge::kTpcDtUint8, H, j_.experts),
                tpc_tensor_2d(j_.w2_tile[0], ::ge::kTpcDtFp8_143, I, H)},
               tpc_tensor_1d(j_.shared_scale_va, ::ge::kTpcDtFp32, H),
               {tpc_tensor_2d(j_.shared_out_va, ::ge::kTpcDtBf16, H, j_.rows), row_scale,
                tpc_tensor_2d(j_.dst_va, ::ge::kTpcDtBf16, H, j_.rows), row_scale},
               add_bank, {2u, kNoSlot, add_slot, kNoSlot, (j_.rows << 16u) | j_.cap, flags}, wait, kNoSlot);
    }

    RmwMoeJob                      j_;
    std::vector<::ge::ChainOpSpec> ops_;
    uint32_t                       tpc_count_ = 0u;
    uint32_t                       mme_count_ = 0u;
};

inline std::vector<::ge::ChainOpSpec> rmw_moe_ops(const RmwMoeJob& job) {
    return RmwMoeChain(job).build();
}

}  // namespace banz::core::chain
