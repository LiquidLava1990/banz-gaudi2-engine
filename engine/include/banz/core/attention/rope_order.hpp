// Which two values of a head turn together. The rope kernels (rope_tail_bf16 and the launches fused from it) turn value
// 2i with value 2i + 1, on the last values of a head row. A model says in its spec which two it turns
// (dimensions.attention.rope.interleaved): neighbours (true), or value i with the value half a turned part on (false).
// Every lowering asks this rule before it plans a launch: the rows fit as they are stored, or the weight loader lays
// the query and key rows out in pairs (paired_row), or the model is refused. Model free.
#pragma once

#include <cstdint>
#include <string>

namespace banz::core {

inline constexpr uint32_t kRopePairBlock = 128u;  // the rows one paired layout covers: a head, and one weight scale

// The stored row that lies at `row` of a matrix laid out in pairs: 0, 64, 1, 65, ... inside each head.
constexpr uint64_t paired_row(uint64_t row) noexcept {
    const uint64_t in_head = row % kRopePairBlock;
    return row - in_head + in_head / 2u + in_head % 2u * (kRopePairBlock / 2u);
}

struct RopeOrderInput {
    bool     rotates     = false;  // any layer turns its queries and keys
    bool     known       = false;  // the spec names the order
    bool     neighbours  = false;  // value 2i turns with value 2i + 1
    uint32_t head_dim    = 0u;
    uint32_t turned      = 0u;     // values of a head that turn; 0: all
    bool     own_part    = false;  // the turned values are a part of their own at the end of the row (latent attention)
    bool     head_weight = false;  // the head norms carry a weight a value
    bool     lays_out    = false;  // this lowering's weight loader can lay rows out in pairs
};

struct RopeOrderPlan {
    bool pair_rows = false;  // the query and key rows go to the card in the order 0, 64, 1, 65, ... inside each head
};

namespace rope_order_detail {

inline std::string halves_refusal(const RopeOrderInput& in) {
    const std::string halves = "false (value i turns with the value half a head on), the kernel turns neighbours: ";
    if (in.own_part) return halves + "the rope part of a latent row is not laid out in pairs";
    if (in.head_dim != kRopePairBlock) {
        return halves + "rows are laid out in pairs for heads of 128 only, not " + std::to_string(in.head_dim);
    }
    if (in.head_weight) return halves + "a head norm with a weight is not laid out in pairs yet";
    if (!in.lays_out) return halves + "this lowering's weight loader does not lay rows out in pairs";
    return "";
}

}  // namespace rope_order_detail

// The plan for `in`, or false with the reason: never a launch that turns the wrong values.
inline bool make_rope_order(const RopeOrderInput& in, RopeOrderPlan& plan, std::string& err) {
    plan = {};
    if (!in.rotates) return true;
    const std::string key = "dimensions.attention.rope.interleaved ";
    if (!in.known) return err = key + "is missing: a model with a rope must say which two values of a head turn", false;
    if (!in.own_part && in.turned != 0u && in.turned != in.head_dim) {
        err = "dimensions.attention.rope.rotary_dim: " + std::to_string(in.turned) + " of " +
              std::to_string(in.head_dim) + " values turn, the kernel turns the last ones of a head and the spec does "
              "not say which the model turns";
        return false;
    }
    if (in.neighbours) return true;
    const std::string why = rope_order_detail::halves_refusal(in);
    if (!why.empty()) return err = key + why, false;
    plan.pair_rows = true;
    return true;
}

}  // namespace banz::core
