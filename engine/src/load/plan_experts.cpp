// The fused routed expert regions: per layer the gate and up matrices side by side, the down matrix, their scales, and
// the pre-packed block scales of the pack when it carries them (banz/load/plan_card.hpp).
#include "plan_internal.hpp"

#include <algorithm>

namespace banz::load::detail {
namespace {

constexpr uint64_t kScaleBlock = 128u; // the pack's FP8 weights carry one F32 scale per 128 x 128 block

// Byte sizes of one layer's parts and of one expert, as one card holds them.
struct ExpertGeometry {
    uint32_t hidden = 0u, inter = 0u, count = 0u;
    uint32_t elem = 1u;
    bool     n_fastest = true; // stored [hidden, inter] (true) or [inter, hidden]
    uint64_t gu_exp = 0u, dn_exp = 0u, gu_scale_exp = 0u, dn_scale_exp = 0u;
    uint64_t gu_w = 0u, gu_s = 0u, dn_w = 0u, dn_s = 0u, stride = 0u;
};

struct ExpertEntries {
    const ge::BnzwTensorEntry *gate = nullptr, *up = nullptr, *down = nullptr;
    const ge::BnzwTensorEntry *gate_s = nullptr, *up_s = nullptr, *down_s = nullptr;
};

void fill_sizes(ExpertGeometry& g) {
    const uint64_t kb = g.hidden / kScaleBlock, nb = g.inter / kScaleBlock;
    g.gu_exp       = static_cast<uint64_t>(g.hidden) * 2u * g.inter * g.elem;
    g.dn_exp       = static_cast<uint64_t>(g.inter) * g.hidden * g.elem;
    g.gu_scale_exp = kb * 2u * nb * 4u;
    g.dn_scale_exp = nb * kb * 4u;
    g.gu_w         = g.count * g.gu_exp;
    g.gu_s         = g.count * g.gu_scale_exp;
    g.dn_w         = g.count * g.dn_exp;
    g.dn_s         = g.count * g.dn_scale_exp;
    g.stride       = g.gu_w + g.gu_s + g.dn_w + g.dn_s;
}

bool same_dims(const std::vector<int64_t>& s, uint32_t a, uint32_t b) {
    return s.size() == 2u && s[0] == static_cast<int64_t>(a) && s[1] == static_cast<int64_t>(b);
}

// Dims from the spec and the layout; the pack's stored shape of expert 0's gate matrix says which way it is stored.
bool geometry_of(Ctx& c, const ExpertSlots& slots, uint32_t layer0, ExpertGeometry& g) {
    g.hidden = c.in.spec.hidden;
    g.inter  = slots.inter;
    g.count  = static_cast<uint32_t>(slots.ids.size());
    if (g.hidden % kScaleBlock != 0u || g.inter % kScaleBlock != 0u) {
        return fail(c, "expert dims " + std::to_string(g.hidden) + " x " + std::to_string(g.inter) +
                           " do not divide into 128 x 128 scale blocks at " + c.in.layout.name);
    }
    const ge::BnzwTensorEntry* gate = need(c, expand(c.in.rules.experts.gate, layer0, slots.ids.front()));
    if (gate == nullptr) return false;
    if (same_dims(gate->shape, g.hidden, g.inter)) g.n_fastest = true;
    else if (same_dims(gate->shape, g.inter, g.hidden)) g.n_fastest = false;
    else return fail(c, gate->name + " is not " + std::to_string(g.hidden) + " x " + std::to_string(g.inter) +
                            " or its transpose, as the spec and " + c.in.layout.name +
                            " want: the pack was cut for another layout");
    g.elem = static_cast<uint32_t>(gate->nbytes / (static_cast<uint64_t>(g.hidden) * g.inter));
    fill_sizes(g);
    return true;
}

bool fetch_expert(Ctx& c, uint32_t layer, uint32_t expert, ExpertEntries& e) {
    const ExpertNames& n = c.in.rules.experts;
    e.gate   = need(c, expand(n.gate, layer, expert));
    e.up     = e.gate ? need(c, expand(n.up, layer, expert)) : nullptr;
    e.down   = e.up ? need(c, expand(n.down, layer, expert)) : nullptr;
    e.gate_s = e.down ? need(c, expand(n.gate_scale, layer, expert)) : nullptr;
    e.up_s   = e.gate_s ? need(c, expand(n.up_scale, layer, expert)) : nullptr;
    e.down_s = e.up_s ? need(c, expand(n.down_scale, layer, expert)) : nullptr;
    return e.down_s != nullptr;
}

bool sizes_match(Ctx& c, const ExpertGeometry& g, const ExpertEntries& e) {
    const uint64_t w = static_cast<uint64_t>(g.hidden) * g.inter * g.elem;
    const uint64_t s = (g.hidden / kScaleBlock) * (g.inter / kScaleBlock) * 4u;
    const bool     ok = e.gate->nbytes == w && e.up->nbytes == w && e.down->nbytes == w && e.gate_s->nbytes == s &&
                    e.up_s->nbytes == s && e.down_s->nbytes == s;
    return ok || fail(c, e.gate->name + ": the expert tensors are not " + std::to_string(w) + " byte weights with " +
                             std::to_string(s) + " byte scales (the pack was cut for another layout)");
}

Block fused_block(const std::string& name, uint32_t region, uint64_t offset, uint64_t bytes, uint32_t rows,
                  const ge::BnzwTensorEntry& a, const ge::BnzwTensorEntry& b, const Ctx& c, bool n_fastest,
                  const char* legacy_recipe) {
    std::vector<Source> srcs{source_of(*c.tables[0], 0u, a), source_of(*c.tables[0], 0u, b)};
    Block               blk = make_block(name, region, offset, bytes, n_fastest ? Op::Interleave : Op::Computed, std::move(srcs));
    blk.rows                = rows;
    blk.w0                  = static_cast<uint32_t>(a.nbytes / rows);
    blk.w1                  = static_cast<uint32_t>(b.nbytes / rows);
    if (!n_fastest) blk.recipe = legacy_recipe;
    return blk;
}

void push_expert_blocks(Ctx& c, const ExpertGeometry& g, uint32_t region, uint64_t layer_base, uint32_t slot,
                        const std::string& tag, const ExpertEntries& e) {
    const uint32_t kb = g.hidden / kScaleBlock;
    ImagePlan&     p  = c.plan;
    p.blocks.push_back(fused_block(tag + ".gate_up", region, layer_base + slot * g.gu_exp, g.gu_exp, g.hidden, *e.gate,
                                   *e.up, c, g.n_fastest, "k_fastest_transpose_halve"));
    const uint64_t dn_at = layer_base + g.gu_w + g.gu_s + slot * g.dn_exp;
    p.blocks.push_back(make_block(tag + ".down", region, dn_at, g.dn_exp, g.n_fastest ? Op::Copy : Op::Computed,
                                  {source_of(*c.tables[0], 0u, *e.down)}));
    if (!g.n_fastest) p.blocks.back().recipe = "k_fastest_transpose_halve";
    p.blocks.push_back(fused_block(tag + ".gate_up_scale", region, layer_base + g.gu_w + slot * g.gu_scale_exp,
                                   g.gu_scale_exp, kb, *e.gate_s, *e.up_s, c, g.n_fastest, "scale_regroup"));
    const uint64_t ds_at = layer_base + g.gu_w + g.gu_s + g.dn_w + slot * g.dn_scale_exp;
    p.blocks.push_back(make_block(tag + ".down_scale", region, ds_at, g.dn_scale_exp, g.n_fastest ? Op::Copy : Op::Computed,
                                  {source_of(*c.tables[0], 0u, *e.down_s)}));
    if (!g.n_fastest) p.blocks.back().recipe = "scale_regroup";
}

bool plan_layer_experts(Ctx& c, const ExpertGeometry& g, const ExpertSlots& slots, uint32_t region, uint32_t li,
                        uint32_t layer) {
    for (uint32_t slot = 0; slot < slots.ids.size(); ++slot) {
        ExpertEntries e;
        if (!fetch_expert(c, layer, slots.ids[slot], e) || !sizes_match(c, g, e)) return false;
        const std::string tag = "L" + std::to_string(layer) + ".E" + std::to_string(slots.ids[slot]);
        push_expert_blocks(c, g, region, li * g.stride, slot, tag, e);
    }
    return true;
}

// The pack's pre-packed scales: one tensor a layer for the gate and up pair, one for the down matrix.
bool plan_c2_scales(Ctx& c, const ExpertGeometry& g, const std::vector<uint32_t>& layers) {
    const ExpertNames& n = c.in.rules.experts;
    const uint64_t gu    = round_up(g.count * (2u * g.inter / kScaleBlock) * 4u, kBlockAlign);
    const uint64_t dn    = round_up(g.count * (g.hidden / kScaleBlock) * 4u, kBlockAlign);
    const uint32_t reg   = add_region(c.plan, "expert_scales_c2", layers.size() * (gu + dn), RegionKind::Built);
    for (uint32_t li = 0; li < layers.size(); ++li) {
        const ge::BnzwTensorEntry* a = need(c, expand(n.c2_gate_up_scale, layers[li]));
        const ge::BnzwTensorEntry* b = a ? need(c, expand(n.c2_down_scale, layers[li])) : nullptr;
        if (b == nullptr) return false;
        const uint64_t at = li * (gu + dn);
        c.plan.blocks.push_back(make_block("L" + std::to_string(layers[li]) + ".c2_gate_up", reg, at, a->nbytes, Op::Copy,
                                           {source_of(*c.tables[0], 0u, *a)}));
        c.plan.blocks.push_back(make_block("L" + std::to_string(layers[li]) + ".c2_down", reg, at + gu, b->nbytes, Op::Copy,
                                           {source_of(*c.tables[0], 0u, *b)}));
    }
    return true;
}

bool pack_has_c2(Ctx& c, uint32_t layer0) {
    const ExpertNames& n = c.in.rules.experts;
    return c.in.opts.c2_scales && !n.c2_gate_up_scale.empty() &&
           c.tables[0]->find_entry(expand(n.c2_gate_up_scale, layer0)) != nullptr;
}

} // namespace

bool expert_slots(Ctx& c, ExpertSlots& out) {
    const LoadSpec& s = c.in.spec;
    const uint32_t  w = c.in.layout.world;
    const bool      whole = resolve_experts(c.in.layout, s.ep_mode) == ExpertSplit::Whole;
    const uint32_t  div   = whole ? s.experts : s.expert_inter;
    if (w == 0u || div % w != 0u) {
        return fail(c, std::string(whole ? "the " + std::to_string(s.experts) + " routed experts" :
                                           "the expert width " + std::to_string(s.expert_inter)) +
                           " do not divide over " + c.in.layout.name);
    }
    out.inter = whole ? s.expert_inter : s.expert_inter / w;
    out.ids.clear();
    for (uint32_t e = 0; e < s.experts; ++e) {
        if (!whole || e % w == c.in.rank % w) out.ids.push_back(e);
    }
    const std::vector<uint32_t>& order = c.in.opts.expert_order;
    if (order.empty()) return true;
    std::vector<uint32_t> a = order, b = out.ids;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) return fail(c, "expert_order is not a permutation of the " + std::to_string(b.size()) + " experts this card holds");
    out.ids = order;
    return true;
}

bool plan_experts(Ctx& c) {
    if (c.in.rules.experts.gate.empty()) return true;
    ExpertSlots slots;
    if (!expert_slots(c, slots)) return false;
    const std::vector<uint32_t> layers = layers_of(c.in);
    ExpertGeometry              g;
    if (!geometry_of(c, slots, layers.front(), g)) return false;
    const uint32_t region = add_region(c.plan, "experts", layers.size() * g.stride, RegionKind::Built);
    for (uint32_t li = 0; li < layers.size(); ++li) {
        if (!plan_layer_experts(c, g, slots, region, li, layers[li])) return false;
    }
    return !pack_has_c2(c, layers.front()) || plan_c2_scales(c, g, layers);
}

} // namespace banz::load::detail
