// Core step chain: the order of a ping-pong MoE chain, behind whatever the model's step runs before it. The pack kernel
// writes the queue; the up passes run bank by bank, each stage's weights expanded into the bank the stage before last
// has left; the middle step runs in two waves; the down passes take the banks over in the same turn; one reduce ends it.
// The counts (experts a bank, stages, waves) come from the plan, so that every split of the experts runs this one order.
// `Shape` as in pingpong_plan.hpp. Header only, no switch.
#pragma once

#include "banz/core/chain/pingpong_plan.hpp"
#include "banz/core/chain/step_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// Slots behind the model's own launches: vector 0 to 5 and matrix 0 to 3 are free for those.
inline constexpr int32_t kPingPongPack     = 6;
inline constexpr int32_t kPingPongUnpack   = 7;   // bank 0; bank 1 the slot after it
inline constexpr int32_t kPingPongWaveA    = 9;
inline constexpr int32_t kPingPongWaveB    = 10;
inline constexpr int32_t kPingPongBank     = 4;   // matrix: bank 0; bank 1 the slot after it
inline constexpr int32_t kPingPongUpWaveA  = 6;   // matrix: the up stage that completes wave A's experts
inline constexpr int32_t kPingPongDone     = 7;   // matrix: the last stage of a run

// One layer's packed expert weights.
struct PingPongWeights {
    ::ge::BlockTpcTensor up_pk, up_scale, down_pk, down_scale;
    uint64_t             up_class_va = 0ULL, up_col_scale_va = 0ULL, down_class_va = 0ULL, down_col_scale_va = 0ULL;
    uint32_t             experts = 0u;
};

// What the model's step gives the chain. Kernels: pack_qman, deq_batched_f8, sram_swiglu_f8, mme_reduce_f8.
template <typename Shape, typename Kernels>
struct PingPongJob {
    using rw = RowTensors<false>;
    static constexpr uint32_t H = Shape::kHidden, I = Shape::kInter, M = Shape::kMCap, J = Shape::kTopk;

    uint32_t                        rows;
    const PingPongWorkspace<Shape>& ws;
    const PingPongSram<Shape>&      sram;
    const PingPongPlan<Shape>&      plan;
    const Kernels&                  k;
    const PingPongWeights&          lw;
    uint64_t                        unread_rows_va   = 0ULL;  // bound where no row mask is given
    uint32_t                        flag_words       = 64u;   // words of the overflow flag's tensor
    uint32_t                        banks_free       = 0u;    // what the first up stages wait for beside the pack
    uint32_t                        banks_free_until = 0u;    // how many up stages wait for it
    int32_t                         wave_start[2]    = {-1, -1};
    uint8_t                         later_flags      = 0u;    // cache flags of every unpack after the first
    float                           act_limit        = 0.0f;
    uint64_t                        copy_words_va    = 0ULL;  // the layer's second copies (core/experts/holder_device.hpp)

    using Tensors = std::vector<::ge::BlockTpcTensor>;

    // The pack's tensors: `in` (what it routes from), then the row mask, the expert slots, the tables and the queue.
    Tensors pack_tensors(Tensors in) const {
        const uint32_t K = plan.k_sram;
        in.insert(in.end(), {rw::i32(ws.tok_active_va != 0ULL ? ws.tok_active_va : unread_rows_va, rows), rw::fp8(ws.moe_x_exp_va, H, M, K),
                             rw::i32(ws.exp_cnt_va, 64u, K), rw::fp32(ws.exp_tw_va, 64u, K), rw::fp32(ws.exp_sx_va, 64u, K),
                             rw::i32(ws.tok_em_va, 64u, J, rows), rw::i32(ws.exp_meta_va, 64u, 2u),
                             rw::i32(ws.qman_hbm_va, static_cast<uint32_t>(ws.qman_hbm_bytes / 4u)), rw::i32(ws.cfg_u32_va, Shape::kCfgWords)});
        if (Shape::kOverflowFlag) in.push_back(rw::i32(ws.overflow_flag_va, flag_words));
        if (copy_words_va != 0ULL) in.push_back(rw::i32(copy_words_va, 64u));
        return in;
    }
    // The reduce's tensors; `shared`: the shared expert's rows, their scales and its column scales.
    Tensors reduce_tensors(uint64_t out_va, uint64_t shared_va, uint64_t shared_scale_va, uint64_t shared_col_va) const {
        const uint32_t K = plan.k_sram;
        return {rw::bf16(ws.moe_y_w2_va, H, M, K), rw::fp32(lw.down_col_scale_va, H, lw.experts), rw::fp32(ws.exp_as_va, 64u, K),
                rw::i32(ws.tok_em_va, 64u, J, rows), rw::i32(ws.exp_meta_va, 64u, 2u), rw::bf16(out_va, H, rows),
                rw::bf16(shared_va, H, rows), rw::fp32(shared_scale_va, rows), rw::fp32(shared_col_va, H)};
    }
};

namespace detail_pingpong {

// The matrix slot an up stage signals: the last one and the one that completes wave A have their own.
template <typename Shape>
int32_t up_slot(const PingPongPlan<Shape>& p, uint32_t s) noexcept {
    if (s + 1u == p.n_w13_stages) return kPingPongDone;
    if (s + 1u == p.swiglu_wave_a / Shape::kW13Batch) return kPingPongUpWaveA;
    return kPingPongBank + static_cast<int32_t>(s & 1u);
}

// Expands stage `s`'s weights into its bank and runs its matrix pass from the queue.
template <typename Shape, typename Kernels>
void bank_stage(StepRows& r, const PingPongJob<Shape, Kernels>& j, bool up, uint32_t s, uint32_t bank_free, uint32_t rows_ready,
                int32_t signal) {
    using rw = RowTensors<false>;
    constexpr uint32_t H = Shape::kHidden, I = Shape::kInter;
    const uint32_t     per = up ? Shape::kW13Batch : Shape::kW2Batch, in = up ? H : I, out = up ? 2u * I : H;
    const auto&        w = j.lw;
    const auto&        p = j.plan;
    const uint32_t     unpacked =
        r.tpc(j.k.deq_batched_f8,
              {up ? w.up_pk : w.down_pk, up ? w.up_scale : w.down_scale, rw::u8(up ? w.up_class_va : w.down_class_va, out, w.experts),
               rw::i32(j.ws.exp_meta_va, 64u, 2u), rw::fp8(j.sram.bank[s & 1u], in, out, per)},
              {s * per, per}, RowGrid::over(kRowEngines), bank_free,
              {kPingPongUnpack + static_cast<int32_t>(s & 1u), -1, up && s == 0u ? uint8_t{0} : j.later_flags});
    r.ops().push_back(up ? qman_stage_op(p.w13_off[s], p.w13_size[s], unpacked, signal)
                         : qman_stage_op(p.w2_off[s], p.w2_size[s], unpacked | rows_ready, signal));
}

// The middle step of one wave of expert slots: gate times value, times each row's weight, as FP8 rows.
template <typename Shape, typename Kernels>
void wave_row(StepRows& r, const PingPongJob<Shape, Kernels>& j, bool second) {
    using rw = RowTensors<false>;
    constexpr uint32_t I = Shape::kInter, M = Shape::kMCap;
    const auto&        ws = j.ws;
    const auto&        p  = j.plan;
    const uint32_t     K = p.k_sram, first = second ? p.swiglu_wave_a : 0u, n = second ? p.swiglu_wave_b : p.swiglu_wave_a;
    r.tpc(j.k.sram_swiglu_f8,
          {rw::bf16(ws.moe_y_w13_va, 2u * I, M, K), rw::fp32(j.lw.up_col_scale_va, 2u * I, j.lw.experts), rw::i32(ws.exp_cnt_va, 64u, K),
           rw::fp32(ws.exp_tw_va, 64u, K), rw::fp32(ws.exp_sx_va, 64u, K), rw::i32(ws.exp_meta_va, 64u, 2u),
           rw::fp8(ws.moe_act_exp_va, I, M, K), rw::fp32(ws.exp_as_va, 64u, K)},
          {j.act_limit, first, n, 1u /*fake quant per 32*/}, RowGrid::each(n), SlotRing::mme_bit(second ? kPingPongDone : kPingPongUpWaveA),
          {second ? kPingPongWaveB : kPingPongWaveA, j.wave_start[second ? 1 : 0]});
}

// The up passes. Only the early fetch stages wait for the pack itself; a later one is behind it through the stage that
// left its bank (dyn_qman_fetch.hpp). Wave A follows two stages after the one that completes its experts.
template <typename Shape, typename Kernels>
bool up_run(StepRows& r, const PingPongJob<Shape, Kernels>& j, std::string* err) {
    const auto&       p = j.plan;
    std::vector<bool> on_pack;
    for (uint32_t s = 0u; s < p.n_w13_stages; ++s) {
        on_pack.push_back(s < kDynQmanEarlyFetchStages);
        uint32_t after = on_pack.back() ? SlotRing::tpc_bit(kPingPongPack) : 0u;
        if (s < j.banks_free_until) after |= j.banks_free;
        if (s >= 2u) after |= SlotRing::mme_bit(up_slot(p, s - 2u));
        bank_stage(r, j, true, s, after, 0u, up_slot(p, s));
        if (s == p.swiglu_wave_a / Shape::kW13Batch + 1u) wave_row(r, j, false);
    }
    return dyn_qman_check_early_fetch(on_pack, Shape::name, err);
}

// The down passes: the first two take the banks the last two up stages leave, a later one its own run's. A stage waits
// for the waves its experts are in; wave B runs beside the first two.
template <typename Shape, typename Kernels>
void down_run(StepRows& r, const PingPongJob<Shape, Kernels>& j) {
    const auto&    p  = j.plan;
    const uint32_t up = p.n_w13_stages;
    for (uint32_t s = 0u; s < p.n_w2_stages; ++s) {
        const int32_t  own  = kPingPongBank + static_cast<int32_t>(s & 1u);
        const int32_t  left = s >= 2u ? own : up_slot(p, ((up - 1u) & 1u) == s ? up - 1u : up - 2u);
        const uint32_t end  = std::min((s + 1u) * Shape::kW2Batch, p.k_sram);
        const uint32_t rows_ready = (s * Shape::kW2Batch < p.swiglu_wave_a ? SlotRing::tpc_bit(kPingPongWaveA) : 0u) |
                                    (end > p.swiglu_wave_a ? SlotRing::tpc_bit(kPingPongWaveB) : 0u);
        bank_stage(r, j, false, s, SlotRing::mme_bit(left), rows_ready, s + 1u == p.n_w2_stages ? kPingPongDone : own);
        if (s == 1u) wave_row(r, j, true);
    }
}

}  // namespace detail_pingpong

// Everything between the pack and the reduce; `between(r)` adds the model's own launches between the two runs. False
// (reason in err) when the order would let the queue run code fetched before the pack wrote it.
template <typename Shape, typename Kernels, typename Between>
bool pingpong_rows(StepRows& r, const PingPongJob<Shape, Kernels>& j, const Between& between, std::string* err) {
    if (!detail_pingpong::up_run(r, j, err)) return false;
    between(r);
    detail_pingpong::down_run(r, j);
    return true;
}

}  // namespace banz::core::chain
