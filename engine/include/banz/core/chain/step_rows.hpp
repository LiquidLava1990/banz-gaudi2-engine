// Core step chain: a model's step job as rows. A row is one launch: its kernel or matrix template, its tensors and
// scalar words, how far it spreads, and the rows it runs after. The model's file gives the rows in their order; this
// part does the rest for every model: the signal slots (round robin or fixed), the wait mask of each launch, the grid
// and box over the 24 engines, the start engine and cache flags, and the matrix footprints for back to back launches.
// Header only, no switch.
#pragma once

#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/scalar.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <vector>

namespace banz::core::chain {

// The chain's 24 signal slots, handed out round robin: 16 for vector launches, 8 for matrix launches.
struct SlotRing {
    uint32_t next_tpc = 0u;
    uint32_t next_mme = 0u;

    int32_t alloc_tpc() noexcept { return static_cast<int32_t>((next_tpc++) & 15u); }
    int32_t alloc_mme() noexcept { return static_cast<int32_t>((next_mme++) & 7u); }

    // The wait bit of a slot; none for a launch that signals nothing.
    static constexpr uint32_t tpc_bit(int32_t slot) noexcept {
        return slot >= 0 ? tpc_sob_bit(static_cast<uint32_t>(slot)) : 0u;
    }
    static constexpr uint32_t mme_bit(int32_t slot) noexcept {
        return slot >= 0 ? mme_sob_bit(static_cast<uint32_t>(slot)) : 0u;
    }
};

// A tensor in a row: `bf16(va, d0, d1)` is dense, `bf16.step(va, d0, d1, s1)` strided. FixedLast: the encoding that
// names the highest dim as the last one whatever its size (tpc_tensor.hpp).
template <bool FixedLast>
struct RowTensor {
    ::ge::TpcTensorDataType dt;
    using T = ::ge::BlockTpcTensor;

    T operator()(uint64_t va, uint32_t d0) const noexcept { return tpc_tensor_1d(va, dt, d0); }
    T operator()(uint64_t va, uint32_t d0, uint32_t d1) const noexcept { return tpc_tensor_2d(va, dt, d0, d1); }
    T operator()(uint64_t va, uint32_t d0, uint32_t d1, uint32_t d2) const noexcept {
        return FixedLast ? tpc_tensor_3d_fixed_last(va, dt, d0, d1, d2) : tpc_tensor_3d(va, dt, d0, d1, d2);
    }
    T operator()(uint64_t va, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) const noexcept {
        return FixedLast ? tpc_tensor_4d_fixed_last(va, dt, d0, d1, d2, d3) : tpc_tensor_4d(va, dt, d0, d1, d2, d3);
    }
    T step(uint64_t va, uint32_t d0, uint32_t d1, uint32_t s1) const noexcept {
        return tpc_tensor_2d_strided(va, dt, d0, d1, s1);
    }
    T step(uint64_t va, uint32_t d0, uint32_t d1, uint32_t s1, uint32_t d2, uint32_t s2) const noexcept {
        return FixedLast ? tpc_tensor_3d_strided_fixed_last(va, dt, d0, d1, d2, s1, s2)
                         : tpc_tensor_3d_strided(va, dt, d0, d1, s1, d2, s2);
    }
};

template <bool FixedLast>
struct RowTensors {
    static constexpr RowTensor<FixedLast> bf16{::ge::kTpcDtBf16};
    static constexpr RowTensor<FixedLast> fp32{::ge::kTpcDtFp32};
    static constexpr RowTensor<FixedLast> fp8{::ge::kTpcDtFp8_143};
    static constexpr RowTensor<FixedLast> i32{::ge::kTpcDtInt32};
    static constexpr RowTensor<FixedLast> u32{::ge::kTpcDtUint32};
    static constexpr RowTensor<FixedLast> u8{::ge::kTpcDtUint8};
};

// The scalar words of a row; a float goes in as its bits.
struct RowWord {
    uint32_t bits;
    RowWord(uint32_t v) noexcept : bits(v) {}
    RowWord(int32_t v) noexcept : bits(static_cast<uint32_t>(v)) {}
    RowWord(bool v) noexcept : bits(v ? 1u : 0u) {}
    RowWord(float v) noexcept : bits(scalar::f32_bits(v)) {}
    explicit operator uint32_t() const noexcept { return bits; }
};
struct RowWords {
    std::vector<uint32_t> words;
    RowWords(std::initializer_list<RowWord> w) : words(w.begin(), w.end()) {}
    RowWords(std::vector<uint32_t> w) noexcept : words(std::move(w)) {}
};

inline constexpr uint32_t kRowEngines = 24u;

inline constexpr uint32_t row_box(uint32_t items, uint32_t engines) noexcept {
    return std::max(1u, scalar::ceil_div_or_0(items, std::max(1u, engines)));
}

// How a row spreads over the engines: the index space and the box one engine takes at a time.
struct RowGrid {
    std::array<uint32_t, 3> size{1u, 1u, 1u};
    std::array<uint32_t, 3> box{1u, 1u, 1u};

    // `items` in one dim, an equal share an engine.
    static constexpr RowGrid over(uint32_t items) noexcept {
        const uint32_t n = std::max(1u, items);
        return {{n, 1u, 1u}, {row_box(n, std::min(n, kRowEngines)), 1u, 1u}};
    }
    // Every cell a box of its own.
    static constexpr RowGrid each(uint32_t a, uint32_t b = 1u, uint32_t c = 1u) noexcept { return {{a, b, c}, {1u, 1u, 1u}}; }
    // `units` by `rows`, the units split so that all cells share the engines.
    static constexpr RowGrid units(uint32_t units, uint32_t rows) noexcept {
        return {{units, rows, 1u}, {row_box(units * rows, kRowEngines), 1u, 1u}};
    }
    // `units` by `rows`, each unit's rows split over `engines`.
    static constexpr RowGrid rows_of(uint32_t units, uint32_t rows, uint32_t engines) noexcept {
        return {{units, rows, 1u}, {1u, row_box(rows, engines), 1u}};
    }
};

inline constexpr int32_t kRowNextSlot = -2;  // the ring's next slot
inline constexpr int32_t kRowQuiet    = -1;  // no signal: nothing waits for this launch

// Where a row runs and what it signals.
struct RowPlace {
    int32_t slot      = kRowNextSlot;
    int32_t start     = -1;     // first engine; -1: any
    uint8_t flags     = 0u;     // cache flags (kChainOpSkip*)
    bool    large_vlm = false;  // launched with the large vector memory whatever the kernel names
};

// A model's kernel entry as the op makers take it.
template <typename Kernel>
TpcKernelRef row_kernel(const Kernel& k) noexcept {
    TpcKernelRef r{k.hbm_va, k.code_hash, k.small_vlm, -1};
    if constexpr (requires { k.join_mode; }) r.join_mode = k.join_mode;
    return r;
}

// Writes rows as launches. Every call returns the bit later rows give in `after`.
class StepRows {
  public:
    // Fixed slots: every row names its own.
    explicit StepRows(std::vector<::ge::ChainOpSpec>& ops) noexcept : ops_(ops), ring_(own_) {}
    // Round robin slots, matrix launches without a footprint.
    StepRows(std::vector<::ge::ChainOpSpec>& ops, SlotRing& ring) noexcept : ops_(ops), ring_(ring) {}
    // Round robin slots; matrix launches carry their footprint unless an address lies in the sentinel range.
    StepRows(std::vector<::ge::ChainOpSpec>& ops, SlotRing& ring, uint64_t sentinel_va_base) noexcept
        : ops_(ops), ring_(ring), sentinel_va_base_(sentinel_va_base), footprints_(true) {}
    StepRows(const StepRows&)            = delete;
    StepRows& operator=(const StepRows&) = delete;

    template <typename Kernel>
    uint32_t tpc(const Kernel& kernel, std::vector<::ge::BlockTpcTensor> tensors, RowWords srfs, const RowGrid& grid,
                 uint32_t after, const RowPlace& at = {}) {
        const int32_t slot = at.slot == kRowNextSlot ? ring_.alloc_tpc() : at.slot;
        ::ge::ChainOpSpec& op = add([&] {
            return tpc_op_3d(row_kernel(kernel), std::move(tensors), std::move(srfs.words), grid.size, grid.box, after,
                             slot, false, at.start, at.flags);
        });
        if (at.large_vlm) op.tpc.small_vlm = false;
        return SlotRing::tpc_bit(slot);
    }

    // A launch made elsewhere, put in the step as it is.
    uint32_t launch(::ge::TpcLaunchParams params, uint32_t after, const RowPlace& at = {}) {
        const int32_t slot = at.slot == kRowNextSlot ? ring_.alloc_tpc() : at.slot;
        add([&] { return tpc_op_base({}, {}, {}, after, slot, false, at.start, at.flags); }).tpc = std::move(params);
        return SlotRing::tpc_bit(slot);
    }

    uint32_t mme(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c, uint32_t after,
                 int32_t at = kRowNextSlot) {
        const int32_t slot = at == kRowNextSlot ? ring_.alloc_mme() : at;
        ::ge::ChainOpSpec& op = add([&] { return mme_op(&tmpl, a, b, c, after, slot); });
        if (footprints_) stamp_mme_footprint(op, sentinel_va_base_);
        return SlotRing::mme_bit(slot);
    }

    std::vector<::ge::ChainOpSpec>& ops() noexcept { return ops_; }
    SlotRing&                       ring() noexcept { return ring_; }

  private:
    // Makes the launch right in its place at the list's end: the conversion is the one construction, nothing is moved.
    template <typename Make>
    struct InPlace {
        const Make& make;
        operator ::ge::ChainOpSpec() const { return make(); }
    };
    template <typename Make>
    ::ge::ChainOpSpec& add(const Make& make) {
        return ops_.emplace_back(InPlace<Make>{make});
    }

    std::vector<::ge::ChainOpSpec>& ops_;
    SlotRing                        own_{};
    SlotRing&                       ring_;
    uint64_t                        sentinel_va_base_ = 0ULL;
    bool                            footprints_       = false;
};

}  // namespace banz::core::chain
