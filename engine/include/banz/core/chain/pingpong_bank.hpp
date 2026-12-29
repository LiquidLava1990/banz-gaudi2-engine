// Core step chain: where a ping-pong MoE chain keeps its data. Two equal SRAM banks that hold the expanded weights in
// turn, the workspace in card memory (rows per expert, route tables, the stage queue) and the matrix op that runs one
// queue stage from card memory. `Shape` names the sizes and the part's name for its refusals:
//   name, kHidden, kInter, kTopk, kKSram, kMCap, kMaxRows, kCfgWords, kBankBytes, kQmanBytes, kOverflowFlag,
//   kSramBottom, kSramAlign, kSramMax.
// Header only, no switch.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace banz::core::chain {

inline bool pingpong_refuse(const char* part, const char* why, std::string* err) {
    if (err != nullptr) *err = std::string(part) + ": " + why;
    return false;
}

inline constexpr uint64_t pingpong_align(uint64_t v, uint64_t to) noexcept {
    return (v + to - 1ULL) & ~(to - 1ULL);
}

// The card memory of one tier: a slab for its tensors and a stage queue the matrix engine reads.
struct PingPongRoom {
    ::ge::HbmAlloc                  slab{};
    void*                           queue_buf = nullptr;
    ::ge::ChainSlabAllocator::Block queue_block{};  // set when the queue's own pool was full
    uint64_t                        queue_va        = 0ULL;
    uint32_t                        queue_core_addr = 0u;

    // False on the first refusal; what was taken by then stays for give_back.
    template <typename Card>
    bool take(Card& card, uint64_t slab_bytes, size_t queue_bytes, std::string* err) {
        slab = card.alloc_hbm(slab_bytes, err);
        return slab.valid() && card.alloc_hbm_shared_qman(queue_bytes, queue_buf, queue_block, queue_va, queue_core_addr, err);
    }
    template <typename Card>
    void give_back(Card& card) noexcept {
        if (card.is_open()) {
            if (queue_buf != nullptr || queue_block.valid()) card.free_hbm_shared_qman(queue_buf, queue_block);
            if (slab.valid()) card.free_hbm(slab);
        }
        *this = {};
    }
};

template <typename Shape>
struct PingPongSram {
    uint64_t bank[2]            = {0ULL, 0ULL};
    uint64_t total_bytes        = 0ULL;
    bool     disjoint_from_attn = false;  // The banks sit behind the attention tiles

    static constexpr uint64_t kTwoBanks = 2ULL * Shape::kBankBytes;

    bool valid() const noexcept {
        return bank[0] != 0ULL && bank[1] == bank[0] + Shape::kBankBytes && total_bytes == kTwoBanks;
    }

    // Behind the attention tiles `attn` (base, total_bytes) when both banks fit there, else over them.
    template <typename AttnTiles>
    static bool build(uint64_t sram_base, uint64_t sram_total_bytes, const AttnTiles& attn, PingPongSram& out,
                      std::string* err = nullptr) {
        out = PingPongSram{};
        if (sram_total_bytes <= Shape::kSramBottom) {
            return pingpong_refuse(Shape::name, "SRAM window too small for bottom guard", err);
        }
        const uint64_t usable = pingpong_align(sram_base + Shape::kSramBottom, Shape::kSramAlign);
        const uint64_t limit  = usable + std::min<uint64_t>(sram_total_bytes - Shape::kSramBottom, Shape::kSramMax);
        if (usable + kTwoBanks > limit) {
            return pingpong_refuse(Shape::name, "45 MiB dual-bank SRAM exceeds budget", err);
        }
        const uint64_t behind  = pingpong_align(attn.base + attn.total_bytes, Shape::kSramAlign);
        out.disjoint_from_attn = attn.base >= usable && behind >= attn.base && behind + kTwoBanks <= limit;
        out.bank[0]            = out.disjoint_from_attn ? behind : usable;
        out.bank[1]            = out.bank[0] + Shape::kBankBytes;
        out.total_bytes        = kTwoBanks;
        return true;
    }
};

// Card addresses. K expert slots of M rows each; H hidden, I the expert's inner width on this card, R rows, J experts
// per row.
template <typename Shape>
struct PingPongWorkspace {
    uint64_t slab_base_va     = 0ULL;
    uint64_t slab_bytes       = 0ULL;
    uint64_t moe_x_exp_va     = 0ULL;  // FP8  [H, M, K]
    uint64_t moe_y_w13_va     = 0ULL;  // BF16 [2 I, M, K]
    uint64_t moe_act_exp_va   = 0ULL;  // FP8  [I, M, K]
    uint64_t moe_y_w2_va      = 0ULL;  // BF16 [H, M, K]
    uint64_t exp_cnt_va       = 0ULL;  // I32  [64, K]
    uint64_t exp_tw_va        = 0ULL;  // F32  [64, K]
    uint64_t exp_sx_va        = 0ULL;  // F32  [64, K]
    uint64_t exp_as_va        = 0ULL;  // F32  [64, K]
    uint64_t tok_em_va        = 0ULL;  // I32  [64, J, R]
    uint64_t exp_meta_va      = 0ULL;  // I32  [64, 2]
    uint64_t tok_active_va    = 0ULL;  // I32  [R], optional: 0 means every row is active
    uint64_t cfg_u32_va       = 0ULL;  // I32  [kCfgWords]
    uint64_t overflow_flag_va = 0ULL;  // I32  [64], stays set once a layer had more experts than slots (kOverflowFlag)
    uint64_t qman_hbm_va      = 0ULL;  // I32  [qman_hbm_bytes / 4], the stage queue (recipe_base[1])
    uint64_t qman_hbm_bytes   = 0ULL;

    bool valid_hbm_only(std::string* err = nullptr) const {
        if (!::ge::validate_dyn_hbm_qman_va(qman_hbm_va, err)) return false;
        if (qman_hbm_bytes < 4096ULL || (qman_hbm_bytes & 255ULL) != 0ULL) {
            return pingpong_refuse(Shape::name, "qman_hbm_bytes must be >= 4096 and 256B-aligned", err);
        }
        bool ok = !Shape::kOverflowFlag || ::ge::is_valid_g2_hbm_qman_va(overflow_flag_va);
        for (uint64_t va : {moe_x_exp_va, moe_y_w13_va, moe_act_exp_va, moe_y_w2_va, exp_cnt_va, exp_tw_va, exp_sx_va,
                            exp_as_va, tok_em_va, exp_meta_va, cfg_u32_va, qman_hbm_va}) {
            ok = ok && ::ge::is_valid_g2_hbm_qman_va(va);
        }
        if (!ok) {
            return pingpong_refuse(Shape::name, "workspace VA is not a 256B-aligned Gaudi 2 HBM address", err);
        }
        if (tok_active_va != 0ULL && !::ge::is_valid_g2_hbm_qman_va(tok_active_va)) {
            return pingpong_refuse(Shape::name, "tok_active_va is not a 256B-aligned Gaudi 2 HBM address", err);
        }
        return true;
    }
};

// Offsets of the workspace in one slab, every part on 256 bytes.
template <typename Shape>
struct PingPongWorkspaceLayout {
    uint64_t off_moe_x_exp     = 0ULL;
    uint64_t off_moe_y_w13     = 0ULL;
    uint64_t off_moe_act_exp   = 0ULL;
    uint64_t off_moe_y_w2      = 0ULL;
    uint64_t off_exp_cnt       = 0ULL;
    uint64_t off_exp_tw        = 0ULL;
    uint64_t off_exp_sx        = 0ULL;
    uint64_t off_exp_as        = 0ULL;
    uint64_t off_tok_em        = 0ULL;
    uint64_t off_exp_meta      = 0ULL;
    uint64_t off_tok_active    = 0ULL;
    uint64_t off_cfg_u32       = 0ULL;
    uint64_t off_overflow_flag = 0ULL;
    uint64_t off_qman_hbm      = 0ULL;
    uint64_t qman_hbm_bytes    = Shape::kQmanBytes;
    uint64_t total_bytes       = 0ULL;

    static PingPongWorkspaceLayout compute(uint32_t max_rows = Shape::kMaxRows,
                                           bool include_qman_in_slab = true) noexcept {
        const uint64_t R  = std::clamp<uint64_t>(max_rows, 1ULL, Shape::kMaxRows);
        const uint64_t KM = uint64_t(Shape::kKSram) * Shape::kMCap;
        const uint64_t H = Shape::kHidden, I = Shape::kInter;
        PingPongWorkspaceLayout l{};
        const auto put = [&l](uint64_t bytes) noexcept {
            const uint64_t off = l.total_bytes;
            l.total_bytes      = pingpong_align(off + std::max<uint64_t>(256ULL, bytes), 256ULL);
            return off;
        };
        const uint64_t per_slot = 64ULL * Shape::kKSram * 4ULL;
        l.off_moe_x_exp     = put(H * KM);
        l.off_moe_y_w13     = put(2ULL * I * KM * 2ULL);
        l.off_moe_act_exp   = put(I * KM);
        l.off_moe_y_w2      = put(H * KM * 2ULL);
        l.off_exp_cnt       = put(per_slot);
        l.off_exp_tw        = put(per_slot);
        l.off_exp_sx        = put(per_slot);
        l.off_exp_as        = put(per_slot);
        l.off_tok_em        = put(64ULL * Shape::kTopk * R * 4ULL);
        l.off_exp_meta      = put(64ULL * 2ULL * 4ULL);
        l.off_tok_active    = put(R * 4ULL);
        l.off_cfg_u32       = put(uint64_t(Shape::kCfgWords) * 4ULL);
        l.off_overflow_flag = Shape::kOverflowFlag ? put(64ULL * 4ULL) : 0ULL;
        l.off_qman_hbm      = include_qman_in_slab ? put(Shape::kQmanBytes) : 0ULL;
        return l;
    }

    PingPongWorkspace<Shape> bind(uint64_t base, bool with_tok_active = true,
                                  uint64_t qman_hbm_va_override = 0ULL) const noexcept {
        PingPongWorkspace<Shape> v{};
        v.slab_base_va     = base;
        v.slab_bytes       = total_bytes;
        v.moe_x_exp_va     = base + off_moe_x_exp;
        v.moe_y_w13_va     = base + off_moe_y_w13;
        v.moe_act_exp_va   = base + off_moe_act_exp;
        v.moe_y_w2_va      = base + off_moe_y_w2;
        v.exp_cnt_va       = base + off_exp_cnt;
        v.exp_tw_va        = base + off_exp_tw;
        v.exp_sx_va        = base + off_exp_sx;
        v.exp_as_va        = base + off_exp_as;
        v.tok_em_va        = base + off_tok_em;
        v.exp_meta_va      = base + off_exp_meta;
        v.tok_active_va    = with_tok_active ? base + off_tok_active : 0ULL;
        v.cfg_u32_va       = base + off_cfg_u32;
        v.overflow_flag_va = Shape::kOverflowFlag ? base + off_overflow_flag : 0ULL;
        v.qman_hbm_va      = qman_hbm_va_override != 0ULL ? qman_hbm_va_override : base + off_qman_hbm;
        v.qman_hbm_bytes   = qman_hbm_bytes;
        return v;
    }
};

// The matrix op that runs one stage of the card resident queue on both engines; signal_slot below 0: no signal.
inline ::ge::ChainOpSpec qman_stage_op(const std::array<uint32_t, 2>& stage_off,
                                       const std::array<uint32_t, 2>& stage_bytes, uint32_t wait_mask,
                                       int32_t signal_slot) {
    ::ge::ChainOpSpec op{};
    op.engine_group    = ::ge::kScalGroupMme;
    op.kind            = ::ge::ChainOpKind::kDynHbmQmanMme;
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask   = wait_mask;
    op.mme_engine_mask = 0x3u;
    op.dyn_qman_off    = stage_off;
    op.dyn_qman_size   = stage_bytes;
    op.signal_after    = signal_slot >= 0;
    op.signal_sob_slot = signal_slot >= 0 ? static_cast<uint8_t>(signal_slot) : uint8_t{0};
    return op;
}

}  // namespace banz::core::chain
