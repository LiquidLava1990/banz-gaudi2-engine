#pragma once
// Qwen4 decode part: one decode step shape to the full decode chain ops, behind the core ChainPart interface
// (banz/core/parts_registry.hpp). The card layout is data: one card (TP1) builds; every other layout is refused
// with its reason until the head and expert splits exist. The chain itself is detail_dag::build_full_decode_chain_ops.
// Include through banz_qwen4_direct_decode.hpp: it needs the engine's types and is included before the engine class.
#include "banz/core/parts_registry.hpp"
#include "state_view.hpp"
#include "weights_view.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace banz::parts::qwen4 {

// What a step needs beyond its StepShape; the engine binds it before each build.
struct Qwen4DecodeStep {
    const ::banz::qwen4::Qwen4StepRequest*      plan     = nullptr;
    const ::banz::qwen4::Qwen4DirectOp9Session* op9      = nullptr;  // null: TPC MoE
    ::banz::qwen4::Qwen4ChainSectionCounts*     sections = nullptr;  // null: not counted
};

// Rows that carry a chat (the live prefix of the bucket).
inline uint32_t decode_live_rows(const ::banz::qwen4::Qwen4StepRequest& plan) noexcept {
    return plan.active_rows != 0u ? plan.active_rows : plan.bucket_rows;
}

// The core's view of a decode step: the padded bucket, the chats in it and the draft depth.
inline core::StepShape decode_shape(const ::banz::qwen4::Qwen4StepRequest& plan, const core::CardLayout& layout) {
    core::StepShape s{};
    s.rows    = plan.bucket_rows;
    s.chats   = plan.tokens_per_sequence != 0u ? decode_live_rows(plan) / plan.tokens_per_sequence : 0u;
    s.draft_k = plan.tokens_per_sequence != 0u ? plan.tokens_per_sequence - 1u : 0u;
    s.layout  = layout;
    return s;
}

class Qwen4DecodePart final : public core::ChainPart {
public:
    Qwen4DecodePart(Qwen4StateView state, Qwen4WeightsView weights) noexcept : state_(state), weights_(weights) {}

    void bind_step(const Qwen4DecodeStep& step) noexcept { step_ = step; }

    std::string_view name() const override { return "qwen4.decode"; }

    core::PartBounds bounds() const override {
        core::PartBounds b{};
        b.max_rows           = state_.cfg != nullptr ? state_.cfg->max_rows : 0u;
        b.layouts            = {core::LayoutKey{core::LayoutKind::kTensor, 1u}};
        b.exact_vs_reference = true;
        return b;
    }

    core::Refusal refuse(const core::StepShape& shape) const override {
        const core::CardLayout& l = shape.layout;
        if (l.world != 1u || l.tensor_ways != 1u || l.expert_ways != 1u) {
            return {"qwen4.decode: built for one card (TP1); this layout spans " + std::to_string(l.world) +
                    " cards, and the head and expert splits are not built"};
        }
        if (!state_.bound() || !weights_.bound()) return {"qwen4.decode: no model state or weights bound"};
        if (step_.plan == nullptr) return {"qwen4.decode: no step bound (bind_step before refuse or build)"};
        const auto& plan = *step_.plan;
        if (plan.tokens_per_sequence == 0u) return {"qwen4.decode: the step has 0 tokens a chat"};
        if (!::banz::qwen4::is_qwen4_decode_width(shape.rows, plan.tokens_per_sequence, plan.active_rows, *state_.cfg,
                                                  *state_.dims)) {
            return {"qwen4.decode: " + std::to_string(shape.rows) + " rows with " + std::to_string(plan.active_rows) +
                    " live is no decode width: 1 to " + std::to_string(state_.cfg->max_rows) +
                    " rows, a whole number of chats of " + std::to_string(plan.tokens_per_sequence) +
                    " tokens, at most " + std::to_string(state_.dims->max_batch) + " chats writing" +
                    (plan.tokens_per_sequence == 1u ? ", and a bucket of the prewarm list for one token a chat" : "")};
        }
        const core::StepShape want = decode_shape(plan, l);
        if (shape.rows != want.rows || shape.chats != want.chats || shape.draft_k != want.draft_k) {
            return {"qwen4.decode: the shape (rows " + std::to_string(shape.rows) + ", chats " +
                    std::to_string(shape.chats) + ", draft " + std::to_string(shape.draft_k) +
                    ") disagrees with the bound step (rows " + std::to_string(want.rows) + ", chats " +
                    std::to_string(want.chats) + ", draft " + std::to_string(want.draft_k) + ")"};
        }
        return {};
    }

    bool build(const core::StepShape& shape, std::vector<::ge::ChainOpSpec>& out, std::string* err) override {
        core::Refusal why = refuse(shape);
        if (!why.empty()) return fail(std::move(why.reason), err);
        auto ops = ::banz::qwen4::detail_dag::build_full_decode_chain_ops(
            decode_live_rows(*step_.plan), *state_.dims, *state_.cfg, *state_.sram, *weights_.kernels,
            *weights_.mme, *weights_.layers, *state_.ws, *step_.plan, step_.sections, step_.op9);
        if (ops.empty()) return fail("qwen4.decode: built empty chain ops", err);
        out = std::move(ops);
        return true;
    }

private:
    static bool fail(std::string why, std::string* err) {
        if (err != nullptr) *err = std::move(why);
        return false;
    }

    Qwen4StateView   state_;
    Qwen4WeightsView weights_;
    Qwen4DecodeStep  step_{};
};

}  // namespace banz::parts::qwen4
