// The small built regions: the prep tables (transposed conv taps, F32 vectors, the rotary table), the hyper-connection
// mixer pairs (transposed, split, quantized) and the quantized head (banz/load/plan_card.hpp).
#include "plan_internal.hpp"

namespace banz::load::detail {
namespace {

constexpr uint64_t kScaleBlock = 128u;

uint64_t elems_of(const ge::BnzwTensorEntry& e) {
    uint64_t n = 0u;
    return e.checked_numel(n) ? n : 0u;
}

bool is_2d(const ge::BnzwTensorEntry& e) { return e.shape.size() == 2u && e.shape[0] > 0 && e.shape[1] > 0; }

// One prep item as a block at `offset`; the slot it takes is the block's bytes rounded to the 256 B grid.
bool prep_block(Ctx& c, const PrepItem& item, uint32_t layer, uint64_t offset, Block& out) {
    const std::string          name = expand(item.name, layer);
    const ge::BnzwTensorEntry* e    = need(c, name);
    if (e == nullptr) return false;
    Source src = source_of(*c.tables[0], 0u, *e);
    if (item.kind == PrepKind::ConvT) {
        if (!is_2d(*e)) return fail(c, name + " is not a [channels, taps] table");
        const bool stored_taps_first = e->shape[0] < e->shape[1];
        out = make_block(name, 0u, offset, e->nbytes, stored_taps_first ? Op::Copy : Op::Transpose16, {src});
        out.rows = static_cast<uint32_t>(e->shape[0]);
        out.w0   = static_cast<uint32_t>(e->shape[1]);
        return true;
    }
    uint64_t       n     = elems_of(*e);
    const uint32_t world = c.in.layout.world;
    if (item.per_card && world > 1u && e->shape == e->global_shape) { // stored whole on every card: take this card's part
        if (n % world != 0u) return fail(c, name + " has " + std::to_string(n) + " values, not a multiple of " + c.in.layout.name);
        n /= world;
        src.bytes /= world;
        src.offset += src.bytes * c.in.rank;
        src.has_crc = false;
    }
    if (e->dtype == ge::BnzwDType::F32) {
        out = make_block(name, 0u, offset, n * 4u, Op::Copy, {src});
    } else if (e->dtype == ge::BnzwDType::BF16) {
        out      = make_block(name, 0u, offset, n * 4u, Op::Widen16, {src});
        out.rows = 1u;
        out.w0   = static_cast<uint32_t>(n);
    } else {
        return fail(c, name + " is " + e->dtype_str + ", the vector table takes BF16 or F32");
    }
    return true;
}

// Items of the prep tables in the order they are placed: the once items, then every recurrent layer's.
bool collect_prep(Ctx& c, std::vector<Block>& blocks, uint64_t& end) {
    const LoadRules& r = c.in.rules;
    end                = 0u;
    const auto add = [&](const PrepItem& item, uint32_t layer) {
        Block b;
        if (!prep_block(c, item, layer, end, b)) return false;
        end = round_up(end + b.bytes, kBlockAlign);
        blocks.push_back(std::move(b));
        return true;
    };
    for (const PrepItem& item : r.prep_once) {
        if (!add(item, 0u)) return false;
    }
    for (uint32_t layer : c.in.spec.recurrent_layers) {
        for (const PrepItem& item : r.prep_recurrent) {
            if (!add(item, layer)) return false;
        }
    }
    return true;
}

} // namespace

bool plan_prep(Ctx& c) {
    const LoadRules& r = c.in.rules;
    if (r.prep_once.empty() && r.prep_recurrent.empty() && r.rope_row_bytes == 0u) return true;
    std::vector<Block> blocks;
    uint64_t           end = 0u;
    if (!collect_prep(c, blocks, end)) return false;
    const uint64_t rope = static_cast<uint64_t>(c.in.opts.rope_positions) * r.rope_row_bytes;
    const uint32_t reg  = add_region(c.plan, "prep", end + rope, RegionKind::Built);
    for (Block& b : blocks) {
        b.region = reg;
        c.plan.blocks.push_back(std::move(b));
    }
    if (rope == 0u) return true;
    Block table = make_block("rope_table", reg, end, rope, Op::Computed, {});
    table.recipe = "rope_cos_sin";
    c.plan.blocks.push_back(std::move(table));
    return true;
}

namespace {

// The mixer tensors in placement order: every layer's entries, then the final ones.
bool mixer_entries(Ctx& c, const std::vector<std::string>& per_layer, const std::vector<std::string>& finals,
                   std::vector<const ge::BnzwTensorEntry*>& out) {
    for (uint32_t layer : layers_of(c.in)) {
        for (const std::string& t : per_layer) {
            out.push_back(need(c, expand(t, layer)));
            if (out.back() == nullptr) return false;
        }
    }
    for (const std::string& t : finals) {
        out.push_back(need(c, t));
        if (out.back() == nullptr) return false;
    }
    return true;
}

// One region of equal-shaped blocks, each made by `op` from the matching entry (block i from entry i).
bool plan_pair_region(Ctx& c, const char* region_name, const std::vector<const ge::BnzwTensorEntry*>& entries, Op op,
                      uint32_t parts) {
    uint64_t at = 0u;
    for (const ge::BnzwTensorEntry* e : entries) {
        if (!is_2d(*e)) return fail(c, e->name + " is not a 2-D table");
        at += round_up(e->nbytes, kBlockAlign);
    }
    const uint32_t reg = add_region(c.plan, region_name, at, RegionKind::Built);
    uint64_t       off = 0u;
    for (const ge::BnzwTensorEntry* e : entries) {
        Block b = make_block(e->name, reg, off, e->nbytes, op, {source_of(*c.tables[0], 0u, *e)});
        b.rows  = static_cast<uint32_t>(e->shape[0]);
        b.w0    = op == Op::SplitCols ? static_cast<uint32_t>(e->nbytes / e->shape[0]) : static_cast<uint32_t>(e->shape[1]);
        b.w1    = parts;
        c.plan.blocks.push_back(std::move(b));
        off += round_up(e->nbytes, kBlockAlign);
    }
    return true;
}

// The FP8 pair: per mixer the quantized down and up bytes and their block scales behind each other, each a block of its
// own (`<tensor>:fp8` and `<tensor>:fp8_scale`), the next mixer on the 256 B grid.
bool plan_quantized_pairs(Ctx& c, const std::vector<const ge::BnzwTensorEntry*>& down,
                          const std::vector<const ge::BnzwTensorEntry*>& up) {
    if (down.size() != up.size()) return fail(c, "the down and up mixer lists differ in length");
    std::vector<Block> blocks;
    uint64_t           end = 0u;
    const auto add = [&](const ge::BnzwTensorEntry& e, const char* part, uint64_t bytes, const char* recipe) {
        if (bytes == 0u) return;
        blocks.push_back(make_block(e.name + part, 0u, end, bytes, Op::Computed, {source_of(*c.tables[0], 0u, e)}));
        blocks.back().recipe = recipe;
        end                  = round_up(end + bytes, kBlockAlign);
    };
    for (size_t i = 0; i < down.size(); ++i) {
        const ge::BnzwTensorEntry &d = *down[i], &u = *up[i];
        if (!is_2d(d) || !is_2d(u)) return fail(c, d.name + ": the mixer tables are not 2-D");
        add(d, ":fp8", elems_of(d), "pair_down_fp8");
        add(u, ":fp8", elems_of(u), "pair_up_fp8");
        add(d, ":fp8_scale", d.shape[0] / kScaleBlock * 4u, "pair_down_fp8_scale");
        add(u, ":fp8_scale", u.shape[0] / kScaleBlock * 4u, "pair_up_fp8_scale");
    }
    const uint32_t reg = add_region(c.plan, "pair_fp8", end, RegionKind::Derived);
    for (Block& b : blocks) {
        b.region = reg;
        c.plan.blocks.push_back(std::move(b));
    }
    return true;
}

} // namespace

namespace {

bool plan_up_pairs(Ctx& c) {
    const PairRules& p = c.in.rules.pairs;
    if (!c.in.opts.transpose_pairs || (p.per_layer_up.empty() && p.final_up.empty())) return true;
    std::vector<const ge::BnzwTensorEntry*> up;
    return mixer_entries(c, p.per_layer_up, p.final_up, up) && plan_pair_region(c, "pair_up_t", up, Op::Transpose16, 0u);
}

bool plan_down_pairs(Ctx& c) {
    const PairRules&   p = c.in.rules.pairs;
    const LoadOptions& o = c.in.opts;
    if (!(o.split_down_pairs || o.quantize_pairs) || (p.per_layer_down.empty() && p.final_down.empty())) return true;
    std::vector<const ge::BnzwTensorEntry*> down;
    if (!mixer_entries(c, p.per_layer_down, p.final_down, down)) return false;
    if (o.split_down_pairs && !plan_pair_region(c, "pair_down_split", down, Op::SplitCols, 2u)) return false;
    std::vector<const ge::BnzwTensorEntry*> up;
    return !o.quantize_pairs || (mixer_entries(c, p.per_layer_up, p.final_up, up) && plan_quantized_pairs(c, down, up));
}

} // namespace

bool plan_pairs(Ctx& c) { return plan_up_pairs(c) && plan_down_pairs(c); }

bool plan_head(Ctx& c) {
    if (!c.in.opts.quantize_head || c.in.rules.lm_head.empty()) return true;
    const ge::BnzwTensorEntry* e = need(c, c.in.rules.lm_head);
    if (e == nullptr) return false;
    const uint64_t bytes = elems_of(*e);
    const uint32_t reg   = add_region(c.plan, "head_fp8", bytes, RegionKind::Derived);
    Block          b     = make_block(e->name, reg, 0u, bytes, Op::Computed, {source_of(*c.tables[0], 0u, *e)});
    b.recipe             = "head_fp8_quantize";
    c.plan.blocks.push_back(std::move(b));
    return true;
}

} // namespace banz::load::detail
