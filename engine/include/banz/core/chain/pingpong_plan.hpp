// Core step chain: the stage queue of a ping-pong MoE chain. Two runs of matrix stages in card memory, the up passes
// (gate and value, one expert batch a stage) and the down passes, each stage once an engine with free slots that the
// pack kernel fills, and the words that tell the pack where those slots and the data lie. `Shape` names, beside the
// sizes of pingpong_bank.hpp:
//   kW13Batch, kW2Batch      experts in a bank for the up and the down pass
//   kW13Slots, kW2Slots      patch slots of a stage
//   kMaxW13Stages, kMaxW2Stages
//   kW13Word, kW2Word        first word of each engine's slot offsets, up and down
//   kAddrWord                first of the 24 address words (six addresses with their strides and the stage counts)
//   kEarlyWord               the count of early fetch stages
//   kAbsentWord, kAbsentEnd  words of a part the pack kernel knows and the plan never has (equal: none)
// Header only, no switch.
#pragma once

#include "banz/core/chain/pingpong_bank.hpp"
#include "banz/core/dyn_qman_fetch.hpp"
#include "banz/core/chain/dyn_hbm_qman.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr uint32_t kPingPongNone        = static_cast<uint32_t>(-1);  // a stage that is not there

// One plan's own choices: expert slots, how many run their middle step in the first wave, short stages.
struct PingPongForm {
    uint32_t slots  = 0u;
    uint32_t wave_a = 0u;
    bool     slim   = false;  // later stages leave out the matrix registers the first one set
};

template <typename Shape>
struct PingPongPlan {
    using PerEngine = std::array<uint32_t, 2>;
    std::array<PerEngine, Shape::kMaxW13Stages> w13_off{};
    std::array<PerEngine, Shape::kMaxW13Stages> w13_size{};
    std::array<PerEngine, Shape::kMaxW2Stages>  w2_off{};
    std::array<PerEngine, Shape::kMaxW2Stages>  w2_size{};
    std::vector<uint8_t>                        qman_init_bytes;
    std::array<uint32_t, Shape::kCfgWords>      cfg_u32{};
    uint32_t                                    k_sram        = 0u;
    uint32_t                                    n_w13_stages  = 0u;
    uint32_t                                    n_w2_stages   = 0u;
    uint32_t                                    swiglu_wave_a = 0u;
    uint32_t                                    swiglu_wave_b = 0u;
    bool                                        slim_qman     = false;
    bool                                        valid         = false;
};

namespace detail_pingpong {

using StagePair = std::array<::ge::DynHbmQmanStageTemplate, 2>;  // one an engine

template <typename Shape>
bool refuse(const std::string& why, std::string* err) {
    return pingpong_refuse(Shape::name, why.c_str(), err);
}

template <typename Shape>
bool key_ok(const ::ge::MmeDescriptorTemplate& t, uint32_t k, uint32_t n, const char* tag, std::string* err) {
    const auto& key = t.key;
    const bool  ok  = key.m == Shape::kMCap && key.k == k && key.n == n && key.dtype == ::ge::MmeDType::FP8_143 &&
                    key.out_dtype == ::ge::MmeDType::BF16 && key.trans_a == 0u && key.trans_b == 1u;
    return ok || refuse<Shape>(std::string("unexpected ") + tag + " MME shape/dtype", err);
}

// Both engines' stages of one pass. The chain itself arms the wait before a stage and signals after it.
inline bool stage_pair(::ge::DynHbmQmanStageConfig c, bool slim, StagePair& out, std::string* err) {
    c.include_entry_fence   = false;
    c.omit_static_wreg_bulk = slim;
    for (uint32_t e = 0u; e < 2u; ++e) {
        c.engine_id = e;
        if (!::ge::build_dyn_hbm_qman_stage_template(c, out[e], err)) return false;
    }
    return true;
}

// The pack writes the same slot words for both engines, so their address deltas must agree.
template <typename Shape>
bool deltas_ok(const StagePair& st, const char* tag, std::string* err) {
    if (st[0].eff_delta_a != st[1].eff_delta_a || st[0].eff_delta_b != st[1].eff_delta_b ||
        st[0].eff_delta_c != st[1].eff_delta_c || st[0].eff_delta_cout1 != 0 || st[1].eff_delta_cout1 != 0) {
        return refuse<Shape>(std::string("MME0/MME1 base delta mismatch on ") + tag, err);
    }
    if (((st[0].slots_base_offset | st[1].slots_base_offset) & 255u) != 0u) {
        return refuse<Shape>(std::string("patch slots must be 256B-aligned on ") + tag, err);
    }
    return true;
}

// Puts `bytes` on the queue's alignment and returns where they start.
inline uint32_t append_aligned(std::vector<uint8_t>& image, const std::vector<uint8_t>& bytes) {
    image.resize(static_cast<size_t>(pingpong_align(image.size(), ::ge::kDynHbmQmanOffsetAlignBytes)), 0u);
    const uint32_t at = static_cast<uint32_t>(image.size());
    image.insert(image.end(), bytes.begin(), bytes.end());
    return at;
}

// A run of `n` stages, both engines a stage; the first word of each stage's slots goes to words[e] + stage.
template <typename Plan, typename Stages>
void append_run(Plan& p, const StagePair& first, const StagePair& later, uint32_t n, const std::array<uint32_t, 2>& words,
                Stages& off, Stages& size) {
    for (uint32_t s = 0u; s < n; ++s) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            const auto& st            = s == 0u ? first[e] : later[e];
            off[s][e]                 = append_aligned(p.qman_init_bytes, st.bytes);
            size[s][e]                = st.size_bytes();
            p.cfg_u32[words[e] + s] = (off[s][e] + st.slots_base_offset) / 4u;
        }
    }
}

// The 24 address words: each pass's rows in and out with the step from one expert slot to the next, then each pass's
// two banks with the step from one expert to the next and the stage count.
template <typename Shape>
void address_words(PingPongPlan<Shape>& p, const PingPongWorkspace<Shape>& ws, const PingPongSram<Shape>& sram,
                   const StagePair& w13, const StagePair& w2) {
    uint32_t   at  = Shape::kAddrWord;
    const auto put = [&](uint64_t va, int64_t delta) {
        const uint64_t v = va + static_cast<uint64_t>(delta);
        p.cfg_u32[at++]  = static_cast<uint32_t>(v);
        p.cfg_u32[at++]  = static_cast<uint32_t>(v >> 32u);
    };
    const auto word = [&](uint64_t v) { p.cfg_u32[at++] = static_cast<uint32_t>(v); };
    constexpr uint32_t H = Shape::kHidden, I = Shape::kInter, M = Shape::kMCap;
    put(ws.moe_x_exp_va, w13[0].eff_delta_a), word(H * M);
    put(ws.moe_y_w13_va, w13[0].eff_delta_c), word(2u * I * M * 2u);
    put(ws.moe_act_exp_va, w2[0].eff_delta_a), word(I * M);
    put(ws.moe_y_w2_va, w2[0].eff_delta_c), word(H * M * 2u);
    put(sram.bank[0], w13[0].eff_delta_b), word(uint64_t(H) * 2u * I);
    put(sram.bank[1], w13[0].eff_delta_b), word(p.n_w13_stages);
    put(sram.bank[0], w2[0].eff_delta_b), word(uint64_t(I) * H);
    put(sram.bank[1], w2[0].eff_delta_b), word(p.n_w2_stages);
}

// The 256 bytes the pack writes for up stage `b` when all its experts run: slot s is expert slot k = b * batch + s.
template <typename Shape>
std::array<uint32_t, 64> active_window(const std::array<uint32_t, Shape::kCfgWords>& cfg, uint32_t b) {
    const uint32_t* a  = cfg.data() + Shape::kAddrWord;
    const auto      va = [a](uint32_t i) { return uint64_t(a[i]) | (uint64_t(a[i + 1u]) << 32u); };
    std::array<uint32_t, 64> w{};
    dyn_qman_fill_nop(w.data(), w.size());
    for (uint32_t s = 0u; s < Shape::kW13Batch; ++s) {
        const uint64_t k = uint64_t(b) * Shape::kW13Batch + s;
        dyn_qman_put_mme_exec(w.data() + 16u * s, va(3u) + k * a[5], va(0u) + k * a[2],
                              va((b & 1u) != 0u ? 15u : 12u) + uint64_t(s) * a[14]);
    }
    return w;
}

inline bool put_window(std::vector<uint8_t>& image, uint32_t word, const std::array<uint32_t, 64>& w) {
    if (word == kPingPongNone || size_t(word) * 4u + sizeof(w) > image.size()) return false;
    std::memcpy(image.data() + size_t(word) * 4u, w.data(), sizeof(w));
    return true;
}

// Writes the early fetch stages' active code (dyn_qman_fetch.hpp) into the image loaded before the first launch, so that
// code fetched before a pack equals what every pack writes. False when a window falls outside the image.
template <typename Shape>
bool seed_early_stages(PingPongPlan<Shape>& p) {
    bool ok = true;
    for (uint32_t s = 0u; s < std::min(p.n_w13_stages, kDynQmanEarlyFetchStages); ++s) {
        const auto w = active_window<Shape>(p.cfg_u32, s);
        for (const uint32_t first : Shape::kW13Word) ok = ok && put_window(p.qman_init_bytes, p.cfg_u32[first + s], w);
    }
    return ok;
}

// The facts of a form and every offset word on "not there".
template <typename Shape>
void start_plan(PingPongPlan<Shape>& p, const PingPongForm& f) {
    p.k_sram        = f.slots;
    p.n_w13_stages  = (f.slots + Shape::kW13Batch - 1u) / Shape::kW13Batch;
    p.n_w2_stages   = (f.slots + Shape::kW2Batch - 1u) / Shape::kW2Batch;
    p.swiglu_wave_a = f.wave_a;
    p.swiglu_wave_b = f.slots - f.wave_a;
    p.slim_qman     = f.slim;
    std::fill_n(p.cfg_u32.begin(), Shape::kAddrWord, kPingPongNone);
    std::fill(p.cfg_u32.begin() + Shape::kAbsentWord, p.cfg_u32.begin() + Shape::kAbsentEnd, kPingPongNone);
}

}  // namespace detail_pingpong

// The data of a plan and of its chain: the workspace in card memory and the two banks.
template <typename Shape>
bool pingpong_data_ok(const PingPongWorkspace<Shape>& ws, const PingPongSram<Shape>& sram, std::string* err) {
    return ws.valid_hbm_only(err) && (sram.valid() || pingpong_refuse(Shape::name, "invalid dual-bank SRAM layout", err));
}

// Builds the queue image, its offsets and the pack's common words; a shape's own words are the caller's.
template <typename Shape>
bool build_pingpong_plan(const ::ge::MmeDescriptorTemplate& up, const ::ge::MmeDescriptorTemplate& down,
                         const PingPongWorkspace<Shape>& ws, const PingPongSram<Shape>& sram, const PingPongForm& form,
                         PingPongPlan<Shape>& p, std::string* err) {
    using namespace detail_pingpong;
    if (!key_ok<Shape>(up, Shape::kHidden, 2u * Shape::kInter, "w13_cap8", err) ||
        !key_ok<Shape>(down, Shape::kInter, Shape::kHidden, "w2_cap8", err)) {
        return false;
    }
    ::ge::DynHbmQmanStageConfig c13{}, c2{};
    c13.mme_tmpl = &up, c13.num_patch_slots = Shape::kW13Slots;
    c13.default_addr_a = ws.moe_x_exp_va, c13.default_addr_b = sram.bank[0], c13.default_addr_c = ws.moe_y_w13_va;
    c2.mme_tmpl = &down, c2.num_patch_slots = Shape::kW2Slots;
    c2.default_addr_a = ws.moe_act_exp_va, c2.default_addr_b = sram.bank[0], c2.default_addr_c = ws.moe_y_w2_va;
    StagePair w13, w13_later, w2, w2_later;
    if (!stage_pair(c13, false, w13, err) || !stage_pair(c13, form.slim, w13_later, err) ||
        !stage_pair(c2, false, w2, err) || !stage_pair(c2, form.slim, w2_later, err) ||
        !deltas_ok<Shape>(w13, "w13_cap8", err) || !deltas_ok<Shape>(w2, "w2_cap8", err)) {
        return false;
    }
    start_plan(p, form);
    auto& image = p.qman_init_bytes;
    image.reserve(static_cast<size_t>(ws.qman_hbm_bytes));
    append_run(p, w13, w13_later, p.n_w13_stages, Shape::kW13Word, p.w13_off, p.w13_size);
    append_run(p, w2, w2_later, p.n_w2_stages, Shape::kW2Word, p.w2_off, p.w2_size);
    append_aligned(image, {});
    if (image.size() > ws.qman_hbm_bytes) {
        return refuse<Shape>("packed HBM QMAN buffer (" + std::to_string(image.size()) + " B) exceeds allocated qman_hbm_bytes (" +
                                 std::to_string(ws.qman_hbm_bytes) + " B)", err);
    }
    address_words(p, ws, sram, w13, w2);
    p.cfg_u32[Shape::kEarlyWord] = kDynQmanEarlyFetchStages;
    if (!seed_early_stages(p)) return refuse<Shape>("an early fetch stage window falls outside the QMAN image", err);
    p.valid = true;
    return true;
}

}  // namespace banz::core::chain
