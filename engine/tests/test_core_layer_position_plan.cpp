// SPDX-License-Identifier: Apache-2.0
// CPU test of the position plan a layer (engine/include/banz/core/attention/layer_position_plan.hpp): rope theta a
// layer from the spec (0 = no position encoding, no rope launch), one rope table a distinct theta, window a layer.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include engine/tests/test_core_layer_position_plan.cpp

#include "../include/banz/core/attention/layer_position_plan.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

using banz::core::LayerPositionInput;
using banz::core::LayerPositionPlan;

LayerPositionInput four_layers() {
    LayerPositionInput in{};
    in.num_layers    = 4u;
    in.default_theta = 500000.0;
    in.layer_theta   = {500000.0, 500000.0, 500000.0, 0.0};
    in.window_layers = {0u, 1u, 2u};
    in.window        = 2048u;
    return in;
}

void test_theta_zero_means_no_rope() {
    LayerPositionPlan p{};
    std::string err;
    CHECK(banz::core::make_layer_position_plan(four_layers(), p, err), err.c_str());
    CHECK(p.layers.size() == 4u, "one entry a layer");
    CHECK(p.layers[0].rotate && p.layers[2].rotate && !p.layers[3].rotate, "layers 0 to 2 rotate, layer 3 does not");
    CHECK(p.layers[0].window == 2048u && p.layers[3].window == 0u, "window a layer, 0 = full");
    CHECK(p.thetas.size() == 1u && p.thetas[0] == 500000.0, "one table for one theta");
    CHECK(p.layers[1].table == 0u && p.layers[3].table == banz::core::kNoRopeTable, "table index, none on layer 3");
    CHECK(p.rope_launches() == 3u, "three rope launches a step");
}

void test_no_list_means_every_layer_uses_the_default() {
    LayerPositionInput in = four_layers();
    in.layer_theta.clear();
    in.window_layers.clear();
    LayerPositionPlan p{};
    std::string err;
    CHECK(banz::core::make_layer_position_plan(in, p, err), err.c_str());
    CHECK(p.rope_launches() == 4u && p.thetas.size() == 1u && p.layers[3].window == 0u, "default theta on all layers");
}

void test_distinct_thetas_get_their_own_tables() {
    LayerPositionInput in = four_layers();
    in.layer_theta = {10000.0, 500000.0, 10000.0, 0.0};
    LayerPositionPlan p{};
    std::string err;
    CHECK(banz::core::make_layer_position_plan(in, p, err), err.c_str());
    CHECK(p.thetas.size() == 2u && p.layers[0].table == p.layers[2].table && p.layers[0].table != p.layers[1].table,
          "two thetas, two tables, shared by equal layers");
}

void test_refusals() {
    std::string err;
    LayerPositionPlan p{};
    LayerPositionInput len = four_layers();
    len.layer_theta.pop_back();
    CHECK(!banz::core::make_layer_position_plan(len, p, err) && err.find("4 layers") != std::string::npos, "length");
    LayerPositionInput neg = four_layers();
    neg.layer_theta[1] = -1.0;
    CHECK(!banz::core::make_layer_position_plan(neg, p, err) && err.find("layer 1") != std::string::npos, "negative");
    LayerPositionInput nan = four_layers();
    nan.layer_theta[2] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!banz::core::make_layer_position_plan(nan, p, err) && err.find("layer 2") != std::string::npos, "not finite");
    LayerPositionInput win = four_layers();
    win.window_layers.push_back(7u);
    CHECK(!banz::core::make_layer_position_plan(win, p, err) && err.find("window layer 7") != std::string::npos, "range");
    LayerPositionInput nowin = four_layers();
    nowin.window = 0u;
    CHECK(!banz::core::make_layer_position_plan(nowin, p, err) && err.find("window 0") != std::string::npos,
          "window layers without a window");
}

}  // namespace

int main() {
    test_theta_zero_means_no_rope();
    test_no_list_means_every_layer_uses_the_default();
    test_distinct_thetas_get_their_own_tables();
    test_refusals();
    std::printf("test_core_layer_position_plan: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
