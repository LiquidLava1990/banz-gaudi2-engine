#pragma once
// Shape plan interface between the shape planner (graph compiler seat 1, autotune_shapes.hpp), the step builder
// (graph compiler seat 2, layer_graph.cpp and step_executor.cpp) and the scheduler. The planner hands over a
// ShapePlan for one layout; the step builder gives back StepCostPoint, BucketCost and ExchangeFigures. Plain
// structs, header only, no model names: a card layout, padded row buckets, attention paths, expert tiles, contexts
// and costs in ms and bytes.

#include <cstdint>
#include <vector>

namespace banz::shapes {

// One model copy on `cards` cards. Attention heads and dense matrices are split over `dense_split` cards (today
// always all cards); routed experts are spread whole over `expert_split` cards, each expert sliced over the
// dense_split / expert_split cards of its group (1: every card holds a slice of every expert). TP4 is {4, 4, 1},
// EP8 is {8, 8, 8}. Comes from the spec's deploy layout, never from a model name.
struct Layout {
    uint32_t cards        = 1u;
    uint32_t dense_split  = 1u;
    uint32_t expert_split = 1u;
};

enum class AttnPath : uint8_t { Tpc = 0, Mme = 1 };

// Planner -> step builder and scheduler, for one layout. `buckets` is the one sorted list of padded row counts; a
// step of `rows` real rows runs in the smallest bucket that holds it, a step larger than the largest bucket runs as
// ceil(rows / largest) launches of equal rows. `attn[i]` says where attention runs in `buckets[i]`.
struct ShapePlan {
    std::vector<uint32_t> buckets;                          // ascending padded row counts with a step plan
    std::vector<uint32_t> warm;                             // buckets built at boot, a subset of `buckets`
    uint32_t              attn_mme_min_rows          = 0u;  // buckets >= this run attention on the matrix
                                                            // engine where they can; 0: none
    uint32_t              large_expert_tile_min_rows = 0u;  // buckets >= this run the large expert batch
                                                            // tile; 0: none
    std::vector<AttnPath> attn;                             // one a bucket, same order as `buckets`
};

// Today's plan on one layout: buckets and thresholds are data a layout.
struct LayoutPlan {
    Layout    layout;
    ShapePlan plan;
};

// Step builder -> planner: the cost of one step at `rows` real rows in `bucket` on `layout`, on a card or
// estimated, at `positions` context a chat (0: the cost table's reference context).
struct StepCostPoint {
    Layout   layout;
    uint32_t bucket    = 0u;
    uint32_t rows      = 0u;
    uint32_t positions = 0u;
    AttnPath attn      = AttnPath::Tpc;
    double   ms        = 0.0;
    bool     measured  = true;  // false: the step builder's own estimate
};

// Step builder -> planner: what one bucket's plan costs to keep (per card) and to build at boot.
struct BucketCost {
    uint32_t bucket      = 0u;
    uint64_t arena_bytes = 0u;
    double   warm_ms     = 0.0;
};

// Step builder -> planner: the exchange between cards in one step, read from the graph.
struct ExchangeFigures {
    uint32_t per_step      = 0u;  // collective operations in one step
    uint64_t bytes_per_row = 0u;  // payload bytes each padded row adds to one operation
};

}  // namespace banz::shapes
