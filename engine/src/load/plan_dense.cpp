// The dense tensors of the rank file as blocks a runner streams into its own memory (LoadOptions::dense_blocks): each on
// the 256 B grid, rules.dense_first ahead when asked, the rest in the order of the pack table, then the joined pairs the
// pack does not hold side by side (banz/load/plan_card.hpp).
#include "plan_internal.hpp"

#include <unordered_map>

namespace banz::load::detail {
namespace {

class DensePlacer {
public:
    explicit DensePlacer(Ctx& c) : c_(c) {}

    // Places `e` behind the blocks before it; a tensor already placed is passed over.
    void place(const ge::BnzwTensorEntry& e) {
        if (!at_.emplace(e.name, round_up(end_, kBlockAlign)).second) return;
        push(e.name, e.nbytes, {source_of(*c_.tables[0], 0u, e)});
    }

    // Both tables of `j` as one block unless they already lie side by side (or the pack lacks one).
    void join(const JoinRule& j, uint32_t layer) {
        const auto a = at_.find(expand(j.first, layer)), b = at_.find(expand(j.second, layer));
        if (a == at_.end() || b == at_.end()) return;
        const ge::BnzwTensorEntry *ea = c_.tables[0]->find_entry(a->first), *eb = c_.tables[0]->find_entry(b->first);
        if (b->second == a->second + ea->nbytes) return;
        push(expand(j.name, layer), ea->nbytes + eb->nbytes, {source_of(*c_.tables[0], 0u, *ea), source_of(*c_.tables[0], 0u, *eb)});
    }

    void finish() {
        const uint32_t region = add_region(c_.plan, "own", end_, RegionKind::Built);
        for (Block& b : blocks_) {
            b.region = region;
            c_.plan.blocks.push_back(std::move(b));
        }
    }

private:
    void push(const std::string& name, uint64_t bytes, std::vector<Source> srcs) {
        const uint64_t at = round_up(end_, kBlockAlign);
        blocks_.push_back(make_block(name, 0u, at, bytes, Op::Copy, std::move(srcs)));
        end_ = at + bytes;
    }

    Ctx&                                      c_;
    std::unordered_map<std::string, uint64_t> at_; // tensor name to its offset
    std::vector<Block>                        blocks_;
    uint64_t                                  end_ = 0u;
};

// rules.dense_first in placement order: the templates without a layer, then every layer's.
void place_first(Ctx& c, DensePlacer& out) {
    const auto place = [&](const std::string& name) {
        if (const ge::BnzwTensorEntry* e = c.tables[0]->find_entry(name)) out.place(*e);
    };
    for (const std::string& t : c.in.rules.dense_first) {
        if (t.find("{L}") == std::string::npos) place(t);
    }
    for (uint32_t layer : layers_of(c.in)) {
        for (const std::string& t : c.in.rules.dense_first) {
            if (t.find("{L}") != std::string::npos) place(expand(t, layer));
        }
    }
}

} // namespace

bool plan_dense_blocks(Ctx& c) {
    if (!c.in.rules.foreign_prefixes.empty()) return fail(c, "dense_blocks places the own rank file only");
    weights::PlacementPlan p;
    if (!open_own_file(c, p)) return false;
    DensePlacer out(c);
    if (c.in.opts.dense_first_on) place_first(c, out);
    for (const weights::TensorPlacement& t : p.tensors) out.place(*c.tables[0]->find_entry(t.name));
    for (uint32_t layer : layers_of(c.in)) {
        for (const JoinRule& j : c.in.rules.joins) out.join(j, layer);
    }
    out.finish();
    return true;
}

} // namespace banz::load::detail
