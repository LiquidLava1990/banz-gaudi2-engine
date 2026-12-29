// CTest core_step_rows: the core part that writes a step's rows as launches (banz/core/chain/step_rows.hpp): slots,
// waits, grid and box, start engine, flags, words and footprints, against the op makers called by hand.
#include "banz/core/chain/step_rows.hpp"
#include "launch_list_hash.hpp"

#include <cstdio>

using namespace banz::core::chain;

namespace {

int  g_bad = 0;
void need(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), ++g_bad;
}

struct Entry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
};
struct JoinedEntry : Entry {
    int32_t join_mode = -1;
};

using rw   = RowTensors<false>;
using last = RowTensors<true>;

constexpr uint64_t kSentinel = 0x0000D57400000000ULL;

::ge::MmeDescriptorTemplate gemm() {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m = 4u, t.key.k = 256u, t.key.n = 512u;
    return t;
}

void slots_and_waits() {
    std::vector<::ge::ChainOpSpec> ops;
    SlotRing                       ring;
    StepRows                       r(ops, ring, kSentinel);
    const Entry                    k{0x1000ULL, 7ULL, true};
    const auto                     t = gemm();
    uint32_t                       last_bit = 0u;
    for (uint32_t i = 0u; i < 18u; ++i) {
        const uint32_t bit = r.tpc(k, {}, {}, RowGrid::over(1u), last_bit);
        need(bit == 1u << (i % 16u), "vector slots go round 16");
        need(ops.back().wait_sob_mask == last_bit, "a row waits for what it names");
        last_bit = bit;
    }
    for (uint32_t i = 0u; i < 10u; ++i) need(r.mme(t, 1u, 2u, 3u, 0u) == 1u << (16u + i % 8u), "matrix slots go round 8");
    need(r.tpc(k, {}, {}, RowGrid::over(1u), 0u, {.slot = kRowQuiet}) == 0u && !ops.back().signal_after, "a quiet row signals nothing");
    need(r.tpc(k, {}, {}, RowGrid::over(1u), 0u, {.slot = 9}) == 1u << 9u && ring.next_tpc == 18u, "a fixed slot leaves the ring");
}

void same_as_the_op_makers() {
    std::vector<::ge::ChainOpSpec> rows, hand;
    StepRows                       r(rows);
    const JoinedEntry              k{{0x2000ULL, 9ULL, true}, 3};
    const TpcKernelRef             ref{0x2000ULL, 9ULL, true, 3};
    const auto                     t = gemm();
    for (const uint32_t n : {0u, 1u, 5u, 24u, 25u, 96u}) {
        r.tpc(k, {rw::bf16(1u, 64u, n)}, {n, 0.5f, true, -1}, RowGrid::over(n), 6u, {.slot = 2, .start = 7, .flags = ::ge::kChainOpSkipDcacheInv});
        hand.push_back(tpc_op(ref, {tpc_tensor_2d(1u, ::ge::kTpcDtBf16, 64u, n)}, {n, 0x3F000000u, 1u, 0xFFFFFFFFu}, n,
                              std::max(1u, std::min(n, 24u)), 6u, 2, false, 7, ::ge::kChainOpSkipDcacheInv));
    }
    r.tpc(k, {}, {}, RowGrid::units(16u, 3u), 0u, {.slot = 0, .large_vlm = true});
    hand.push_back(tpc_op_3d(ref, {}, {}, {16u, 3u, 1u}, {2u, 1u, 1u}, 0u, 0));
    hand.back().tpc.small_vlm = false;
    r.tpc(k, {}, {}, RowGrid::rows_of(4u, 13u, 6u), 0u, {.slot = 0});
    hand.push_back(tpc_op_3d(ref, {}, {}, {4u, 13u, 1u}, {1u, 3u, 1u}, 0u, 0));
    r.mme(t, 1u, 2u, 3u, 5u, 6);
    hand.push_back(mme_op(&t, 1u, 2u, 3u, 5u, 6));
    r.launch(hand[1].tpc, 8u, {.slot = 4});
    hand.push_back(tpc_op(ref, {}, {}, 1u, 1u, 8u, 4));
    hand.back().tpc = hand[1].tpc;
    for (size_t i = 0u; i < hand.size(); ++i) {
        need(launch_hash::of({rows.at(i)}, &t) == launch_hash::of({hand[i]}, &t), "a row is the op maker's launch");
    }
    need(rows.size() == hand.size(), "one launch a row");
}

void tensors_and_footprints() {
    const auto same = [](const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
    need(same(rw::u8(5u, 8u, 4u, 1u), tpc_tensor_3d(5u, ::ge::kTpcDtUint8, 8u, 4u, 1u)), "3 dims, highest filled dim last");
    need(same(last::u8(5u, 8u, 4u, 1u), tpc_tensor_3d_fixed_last(5u, ::ge::kTpcDtUint8, 8u, 4u, 1u)), "3 dims, dim 2 last");
    need(same(last::fp32(5u, 8u, 4u, 2u, 1u), tpc_tensor_4d_fixed_last(5u, ::ge::kTpcDtFp32, 8u, 4u, 2u, 1u)), "4 dims, dim 3 last");
    need(same(rw::i32.step(5u, 8u, 4u, 9u, 2u, 40u), tpc_tensor_3d_strided(5u, ::ge::kTpcDtInt32, 8u, 4u, 9u, 2u, 40u)), "3 dims strided");
    need(same(last::i32.step(5u, 8u, 4u, 9u, 2u, 40u), tpc_tensor_3d_strided_fixed_last(5u, ::ge::kTpcDtInt32, 8u, 4u, 2u, 9u, 40u)),
         "3 dims strided, dim 2 last");
    std::vector<::ge::ChainOpSpec> ops;
    SlotRing                       ring;
    StepRows                       r(ops, ring, kSentinel);
    const auto                     t = gemm();
    r.mme(t, 0x1000u, 0x2000u, 0x3000u, 0u);
    r.mme(t, 0x1000u, kSentinel, 0x3000u, 0u);
    need(ops[0].mme_b2b_footprint_valid && !ops[1].mme_b2b_footprint_valid, "a patched address leaves no footprint");
    StepRows plain(ops);
    plain.mme(t, 0x1000u, 0x2000u, 0x3000u, 0u, 1);
    need(!ops[2].mme_b2b_footprint_valid, "fixed slots carry no footprint");
}

}  // namespace

int main() {
    slots_and_waits();
    same_as_the_op_makers();
    tensors_and_footprints();
    if (g_bad == 0) std::printf("core_step_rows: all checks pass\n");
    return g_bad == 0 ? 0 : 1;
}
