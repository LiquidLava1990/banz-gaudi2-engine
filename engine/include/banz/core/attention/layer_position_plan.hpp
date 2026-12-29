// The position plan a layer: which layers rotate their queries and keys and with which theta, and which keep only a
// window. From the spec's dimensions.attention.layer_rope_theta (one value a layer, 0 = no position encoding; absent =
// every layer uses rope.theta), layer_schedule.sliding_attention_layers and attention.sliding_window_size. A layer with
// theta 0 gets no rope launch; layers of equal theta share one rope table. Model free.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kNoRopeTable = std::numeric_limits<uint32_t>::max();

struct LayerPositionInput {
    uint32_t              num_layers    = 0u;
    double                default_theta = 0.0;  // rope.theta
    std::vector<double>   layer_theta;          // empty, or one a layer
    std::vector<uint32_t> window_layers;
    uint32_t              window        = 0u;
};

struct LayerPosition {
    bool     rotate = false;
    uint32_t table  = kNoRopeTable;  // index into LayerPositionPlan::thetas
    uint32_t window = 0u;            // 0 = full attention
};

struct LayerPositionPlan {
    std::vector<LayerPosition> layers;
    std::vector<double>        thetas;  // one rope table a distinct theta, first use order

    uint32_t rope_launches() const noexcept {
        uint32_t n = 0u;
        for (const LayerPosition& l : layers) n += l.rotate ? 1u : 0u;
        return n;
    }
};

namespace layer_position_detail {

inline uint32_t table_of(std::vector<double>& thetas, double theta) {
    for (uint32_t i = 0u; i < thetas.size(); ++i) {
        if (thetas[i] == theta) return i;
    }
    thetas.push_back(theta);
    return static_cast<uint32_t>(thetas.size() - 1u);
}

inline bool check_input(const LayerPositionInput& in, std::string& err) {
    if (!in.layer_theta.empty() && in.layer_theta.size() != in.num_layers) {
        return (err = "position plan: layer_rope_theta has " + std::to_string(in.layer_theta.size()) + " values for " +
                      std::to_string(in.num_layers) + " layers", false);
    }
    for (size_t i = 0u; i < in.layer_theta.size(); ++i) {
        const double t = in.layer_theta[i];
        if (!std::isfinite(t) || t < 0.0) return (err = "position plan: theta of layer " + std::to_string(i) + " is not a finite value >= 0", false);
    }
    if (!std::isfinite(in.default_theta) || in.default_theta < 0.0) return (err = "position plan: rope.theta is not a finite value >= 0", false);
    if (!in.window_layers.empty() && in.window == 0u) return (err = "position plan: window layers with window 0", false);
    for (uint32_t layer : in.window_layers) {
        if (layer >= in.num_layers) return (err = "position plan: window layer " + std::to_string(layer) + " past the last layer", false);
    }
    return true;
}

}  // namespace layer_position_detail

// The plan of `in`. False with `err` for a list of the wrong length, a theta below 0 or not finite, or a window layer
// out of range or without a window.
inline bool make_layer_position_plan(const LayerPositionInput& in, LayerPositionPlan& out, std::string& err) {
    if (!layer_position_detail::check_input(in, err)) return false;
    LayerPositionPlan plan{};
    plan.layers.resize(in.num_layers);
    for (uint32_t i = 0u; i < in.num_layers; ++i) {
        const double theta = in.layer_theta.empty() ? in.default_theta : in.layer_theta[i];
        plan.layers[i].rotate = theta > 0.0;
        plan.layers[i].table  = theta > 0.0 ? layer_position_detail::table_of(plan.thetas, theta) : kNoRopeTable;
    }
    for (uint32_t layer : in.window_layers) plan.layers[layer].window = in.window;
    out = std::move(plan);
    return true;
}

}  // namespace banz::core
