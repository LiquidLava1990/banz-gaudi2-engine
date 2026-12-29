// The layer list of a model's description (banz/core/layer_list.hpp).
#include "banz/core/layer_list.hpp"

#include "banz/layer_graph.hpp"

#include <algorithm>
#include <utility>

namespace banz::core {
namespace {

std::optional<LayerList> refuse(std::string* why, std::string text) {
    if (why != nullptr) *why = std::move(text);
    return std::nullopt;
}

// A sparse layer may also be named as attention or as a window: what it reads is the picked rows.
std::optional<Mixing> mixing_of(const ::ge::ModelGraphSpec& spec, uint32_t l) {
    const bool attends = spec.is_attention_layer(l) || spec.is_sliding_layer(l) || spec.is_sparse_layer(l);
    if (attends == spec.is_recurrent_layer(l)) return std::nullopt;
    if (!attends) return Mixing::kState;
    if (spec.is_sparse_layer(l)) return Mixing::kSparse;
    return spec.is_sliding_layer(l) ? Mixing::kWindow : Mixing::kFull;
}

std::optional<Feeding> feeding_of(const ::ge::ModelGraphSpec& spec, uint32_t l) {
    const auto& dense    = spec.layer_schedule.ffn_dense_layers;
    const bool  is_dense = std::find(dense.begin(), dense.end(), l) != dense.end();
    if (is_dense == spec.is_moe_layer(l)) return std::nullopt;
    return is_dense ? Feeding::kDense : Feeding::kExperts;
}

}  // namespace

std::optional<LayerList> LayerList::of(const ::ge::ModelGraphSpec& spec, std::string* why) {
    const uint32_t n = spec.num_hidden_layers;
    if (n == 0u || n > kMostLayers) return refuse(why, "a layer list holds 1 to 256 layers, not " + std::to_string(n));
    LayerList out;
    for (uint32_t l = 0u; l < n; ++l) {
        const auto mixing  = mixing_of(spec, l);
        const auto feeding = feeding_of(spec, l);
        const auto name    = "layer " + std::to_string(l);
        if (!mixing) return refuse(why, name + ": its token mixer is named in no list or both as attention and as recurrent");
        if (!feeding) return refuse(why, name + ": its feed forward is named in no list or both as dense and as experts");
        out.add({*mixing, *feeding});
    }
    return out;
}

}  // namespace banz::core
