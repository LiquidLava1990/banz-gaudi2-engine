// SPDX-License-Identifier: Apache-2.0
// A prompt piece of a tensor split in two lanes: the piece's rows are cut in two, and while the first half's sum over
// the cards is on the wire the engines work on the second half. Causal and exact: at every layer the second half's
// attention runs after the first half has written its keys. One lane is today's order, part by part.
// Two sums are then in flight, so receive slots live longer (piece_lane_banks). A card starts sum e + lanes only when
// its sum e is done. One hop: that says every peer has SENT e, so it has read e - lanes, not e: 2 x lanes banks.
// Scatter-gather: a card is done only after every peer has read its first phase slots of e: one bank a lane.
// Plan and price only: nothing here runs on a card, and a caller that asks for one lane keeps today's step.
#pragma once

#include "banz/core/exchange_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kMaxPieceLanes = 2u;

struct LaneRows {
    uint32_t begin = 0u;
    uint32_t count = 0u;
};

// The rows of each lane, cut on a multiple of `tile`; one lane when the piece holds a single tile.
inline std::vector<LaneRows> piece_lane_rows(uint32_t rows, uint32_t lanes, uint32_t tile) {
    if (rows == 0u) return {};
    if (lanes < 2u || tile == 0u || rows <= tile) return {{0u, rows}};
    const uint32_t tiles = (rows + tile - 1u) / tile;
    const uint32_t first = (tiles + 1u) / 2u * tile;
    return {{0u, first}, {first, rows - first}};
}

// The two parts of a layer that end in a sum over the cards.
enum class LanePart : uint8_t { kAttention = 0u, kFfn = 1u };

struct LaneStep {
    uint32_t layer = 0u;
    LanePart part  = LanePart::kAttention;
    uint32_t lane  = 0u;
    uint32_t sum   = 0u;  // number of the sum that ends this part, the same on every card

    uint32_t bank(uint32_t banks) const noexcept { return banks == 0u ? 0u : sum % banks; }
};

// The order in which every card launches the parts and starts their sums.
inline std::vector<LaneStep> piece_lane_order(uint32_t layers, uint32_t lanes) {
    const uint32_t        n = std::clamp(lanes, 1u, kMaxPieceLanes);
    std::vector<LaneStep> order;
    order.reserve(size_t(layers) * 2u * n);
    for (uint32_t layer = 0u; layer < layers; ++layer) {
        for (const LanePart part : {LanePart::kAttention, LanePart::kFfn}) {
            for (uint32_t lane = 0u; lane < n; ++lane) {
                order.push_back({layer, part, lane, static_cast<uint32_t>(order.size())});
            }
        }
    }
    return order;
}

// The fewest receive banks that keep a fast card's writes off a slot a slow card has not read yet.
constexpr uint32_t piece_lane_banks(uint32_t lanes, ExchangeAlgo algo) noexcept {
    return algo == ExchangeAlgo::kScatterGather ? lanes : kExchangeBanks * lanes;
}

// Times of one whole piece, a layer. The fixed parts are paid once a lane, the others split with the rows.
struct PieceTimes {
    uint32_t layers        = 0u;
    double   attention_us  = 0.0;  // engine work up to the attention sum
    double   ffn_us        = 0.0;  // engine work up to the FFN sum
    double   part_fixed_us = 0.0;  // launches of a part
    double   sum_us        = 0.0;  // wire time of one sum
    double   sum_fixed_us  = 0.0;  // doorbells, flight and wake of one sum
};

// Time of the piece when the lanes share the engines and the wire, each taken in the order above.
inline double piece_lane_us(const PieceTimes& t, uint32_t lanes) {
    const double                       share = 1.0 / std::clamp(lanes, 1u, kMaxPieceLanes);
    std::array<double, kMaxPieceLanes> ready{};
    double                             engine = 0.0, wire = 0.0;
    for (const LaneStep& s : piece_lane_order(t.layers, lanes)) {
        const double work = (s.part == LanePart::kAttention ? t.attention_us : t.ffn_us) * share + t.part_fixed_us;
        engine        = std::max(engine, ready[s.lane]) + work;
        wire          = std::max(engine, wire) + t.sum_us * share;
        ready[s.lane] = wire + t.sum_fixed_us;
    }
    return *std::max_element(ready.begin(), ready.end());
}

// The lane count with the shorter piece; one lane on a tie.
inline uint32_t piece_lanes_pay(const PieceTimes& t) { return piece_lane_us(t, 2u) < piece_lane_us(t, 1u) ? 2u : 1u; }

}  // namespace banz::core
