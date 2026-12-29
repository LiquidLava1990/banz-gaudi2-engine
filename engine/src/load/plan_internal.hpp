// Shared by the image planner's parts (plan_card.cpp, plan_experts.cpp, plan_prep.cpp); not public API.
#pragma once

#include "banz/bnzw_loader.hpp"
#include "banz/load/pack_table.hpp"
#include "banz/load/plan_card.hpp"

#include <string>
#include <vector>

namespace banz::load::detail {

// What one planning run works on: the input, the plan being filled and the rank file tables it reads.
struct Ctx {
    const PlanInput&       in;
    ImagePlan&             plan;
    std::string*           err;
    std::vector<PackTable> tables; // tables[i] reads plan.files[i]
};

bool fail(Ctx& c, const std::string& why);

// Plans the own rank file through the upload planner (its manifest, sharding and layout checks) and opens its table as
// file 0 of the plan.
bool open_own_file(Ctx& c, weights::PlacementPlan& p);

uint64_t round_up(uint64_t v, uint64_t a);

// Replaces "{L}" with `layer` and "{E}" with `expert` (a negative number leaves its token alone).
std::string expand(const std::string& text, int64_t layer, int64_t expert = -1);

// The layers the templates range over: rules.window_layers, else every spec layer.
std::vector<uint32_t> layers_of(const PlanInput& in);

// The tensor `name` of the own rank file; null with the cause in the plan error when it is missing.
const ge::BnzwTensorEntry* need(Ctx& c, const std::string& name);

Source source_of(const ge::BnzwLoader& table, uint32_t file, const ge::BnzwTensorEntry& e);

// A block of `op` at `offset` of `region`, with its sources; its CRC is set when it is one whole tensor copied.
Block make_block(const std::string& name, uint32_t region, uint64_t offset, uint64_t bytes, Op op,
                 std::vector<Source> srcs);

// The routed experts one card holds, per the layout: ids in slot order.
struct ExpertSlots {
    std::vector<uint32_t> ids;   // global expert id in slot order (expert_order applied)
    uint32_t              inter = 0u; // intermediate width one card holds
};

bool expert_slots(Ctx& c, ExpertSlots& out);

bool plan_stored(Ctx& c);
bool plan_dense_blocks(Ctx& c);
bool plan_experts(Ctx& c);
bool plan_prep(Ctx& c);
bool plan_pairs(Ctx& c);
bool plan_head(Ctx& c);

} // namespace banz::load::detail
