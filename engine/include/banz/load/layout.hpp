// A load layout: how many cards share the model and how the routed experts are split between them.
//
//   TPn  every dense tensor follows the spec's sharding rules over n cards; the routed experts follow the spec's own
//        ep_mode (whole experts by id on one card, or every expert sliced over the n cards).
//   EPn  like TPn for the dense tensors, but the routed experts are always whole, expert e on card e % n.
//
// n is 1 to 8. The model spec's supported_tp says which n a model runs at; planning at another n is refused.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace banz::load {

enum class ExpertSplit : uint8_t {
    BySpec, // the spec's ep_mode decides
    Whole,  // expert e lives whole on card e % world
    Sliced, // every expert is cut over the cards (its intermediate dimension)
};

struct Layout {
    std::string name;  // "TP4", "EP8"
    uint32_t    world = 1u;
    ExpertSplit experts = ExpertSplit::BySpec;
};

// "TP1".."TP8" and "EP2".."EP8" (case does not matter); false with the accepted forms otherwise.
bool parse_layout(const std::string& text, Layout& out, std::string* err);

// The expert rule once the spec's ep_mode ("ep_local_experts", "tp_sharded_experts", anything else = whole) is applied.
ExpertSplit resolve_experts(const Layout& layout, const std::string& spec_ep_mode);

// False with the cause when `layout.world` is not among the spec's supported_tp.
bool layout_supported(const Layout& layout, const std::vector<uint32_t>& supported_tp, const std::string& model_id,
                      std::string* err);

} // namespace banz::load
