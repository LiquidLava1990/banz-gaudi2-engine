// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/launch_edit.hpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

namespace banz::core::player {
namespace {

constexpr uint64_t kPlaceStep = 4096u;  // moved buffers start on whole pages of this size

bool vector_launch(const ge::ChainOpSpec& op) noexcept { return op.engine_group == ge::kScalGroupTpc; }

template <typename Fn>
void each_launch(const std::vector<chain::StepListPiece>& step, Fn&& fn) {
    size_t at = 0u;
    for (const auto& piece : step) {
        for (const auto& group : piece.groups) {
            for (const auto& one : group) fn(at, one.op);
            ++at;  // launches of a group may run at the same time
        }
    }
}

const std::string* name_of(const Kernels& k, const ge::ChainOpSpec& op) {
    const auto it = vector_launch(op) ? k.names.find(op.tpc.kernel_text_hbm_va) : k.names.end();
    return it == k.names.end() ? nullptr : &it->second;
}

bool meet(uint64_t a, uint64_t b, uint64_t lo, uint64_t hi) noexcept { return a < hi && lo < b; }

struct Taken {
    size_t   first = 0u, last = 0u;  // the groups it is in use
    uint64_t lo = 0u, hi = 0u;
};

// Every launch's use of [lo, hi), and the groups in which each buffer is used.
bool uses(const std::vector<chain::StepListPiece>& step, uint64_t lo, uint64_t hi, const std::vector<Moved>& all,
          std::vector<Taken>& chip, std::vector<Taken>& own, std::string& why) {
    bool known = true;
    own.assign(all.size(), Taken{SIZE_MAX, 0u, 0u, 0u});
    each_launch(step, [&](size_t at, const ge::ChainOpSpec& op) {
        std::vector<chain::StepListRange> ranges;
        if (!touched(op, ranges)) known = false;
        for (const auto& r : ranges) {
            if (meet(r.lo, r.hi, lo, hi)) chip.push_back({at, at, r.lo, r.hi});
            for (size_t i = 0u; i < all.size(); ++i) {
                if (!meet(r.lo, r.hi, all[i].from, all[i].from + all[i].bytes)) continue;
                own[i].first = std::min(own[i].first, at);
                own[i].last  = std::max(own[i].last, at);
            }
        }
    });
    if (!known) why = "memory: a launch does not tell what it touches";
    return known;
}

// The highest free place under `hi` while `mine` is in use; 0: none.
uint64_t highest(const std::vector<Taken>& chip, const Taken& mine, uint64_t lo, uint64_t hi, uint64_t bytes) {
    for (uint64_t top = hi; top >= lo + bytes;) {
        const uint64_t at = (top - bytes) / kPlaceStep * kPlaceStep;
        if (at < lo) break;
        const auto in_the_way = std::find_if(chip.begin(), chip.end(), [&](const Taken& t) {
            return t.first <= mine.last && mine.first <= t.last && meet(t.lo, t.hi, at, at + bytes);
        });
        if (in_the_way == chip.end()) return at;
        top = in_the_way->lo;
    }
    return 0u;
}

}  // namespace

bool LaunchEdit::rebox(const Variant& v, ge::TpcLaunchParams& p) {
    const uint32_t grid = p.grid_size[v.dim], now = p.box_size[v.dim];
    const uint32_t want = v.up ? std::min(grid, now * 2u) : (now + 1u) / 2u;
    if (want == now || grid <= 1u) return false;
    p.box_size[v.dim] = want;
    return true;
}

bool LaunchEdit::mark(ge::ChainOpSpec& op) {
    if (vector_launch(op)) return false;
    const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
    if (!f.unknown.empty() || f.reads.size() > op.mme_b2b_reads.size() || f.writes.size() > op.mme_b2b_writes.size()) return false;
    for (size_t i = 0u; i < f.reads.size(); ++i) op.mme_b2b_reads[i] = {f.reads[i].lo, f.reads[i].hi};
    for (size_t i = 0u; i < f.writes.size(); ++i) op.mme_b2b_writes[i] = {f.writes[i].lo, f.writes[i].hi};
    op.mme_b2b_read_count  = static_cast<uint8_t>(f.reads.size());
    op.mme_b2b_write_count = static_cast<uint8_t>(f.writes.size());
    return op.mme_b2b_footprint_valid = true;
}

LaunchEdit::LaunchEdit(const Variant& v, const Kernels& kernels) : kernels_(kernels) {
    for (const Variant* p : parts_of(v)) if (edits(*p)) edits_.push_back({p, 0u});
}

uint32_t LaunchEdit::changed() const noexcept {
    uint32_t n = 0u;
    for (const Edit& e : edits_) n += e.changed;
    return n;
}

std::string LaunchEdit::idle() const {
    const auto it = std::find_if(edits_.begin(), edits_.end(), [](const Edit& e) { return e.changed == 0u; });
    return it == edits_.end() ? "" : it->v->text;
}

bool LaunchEdit::operator()(ge::ChainOpSpec& op) {
    return std::all_of(edits_.begin(), edits_.end(), [&](Edit& e) { return apply(e, op); });
}

bool LaunchEdit::apply(Edit& e, ge::ChainOpSpec& op) const {
    const Variant& v = *e.v;
    if (marks(v)) return e.changed += mark(op) ? 1u : 0u, true;
    const std::string* name = name_of(kernels_, op);
    if (name == nullptr || *name != v.what) return true;
    if (v.kind == Kind::kDrop) return e.changed++ > 0u;
    if (v.kind == Kind::kBox) return e.changed += rebox(v, op.tpc) ? 1u : 0u, true;
    const auto build = kernels_.builds.find({v.what, v.to});
    if (build == kernels_.builds.end()) return true;
    op.tpc.kernel_text_hbm_va = build->second.va;
    op.tpc.code_hash          = build->second.hash;
    op.tpc.small_vlm          = build->second.small_vlm;
    return ++e.changed, true;
}

bool touched(const ge::ChainOpSpec& op, std::vector<chain::StepListRange>& out) {
    out.clear();
    if (!vector_launch(op)) {
        const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        for (const auto* spans : {&f.reads, &f.writes}) {
            for (const auto& s : *spans) out.push_back({s.lo, s.hi});
        }
        return f.unknown.empty();
    }
    for (const ge::BlockTpcTensor& t : op.tpc.tensors) {
        chain::StepListRange r;
        if (!ge::chain_record::tpc_tensor_span(t, r.lo, r.hi)) return false;
        out.push_back(r);
    }
    return true;
}

bool place_moved(const std::vector<chain::StepListPiece>& step, uint64_t lo, uint64_t hi, std::vector<Moved>& all,
                 std::string& why) {
    std::vector<Taken> chip, own;
    if (!uses(step, lo, hi, all, chip, own, why)) return false;
    for (size_t i = 0u; i < all.size(); ++i) {
        if (own[i].first == SIZE_MAX) return why = "memory: no launch touches " + all[i].name, false;
        all[i].to = highest(chip, own[i], lo, hi, all[i].bytes);
        if (all[i].to == 0u) {
            char room[96];
            std::snprintf(room, sizeof(room), "memory: no %.2f MiB on chip while %s is in use", double(all[i].bytes) / (1u << 20u),
                          all[i].name.c_str());
            return why = room, false;
        }
        chip.push_back({own[i].first, own[i].last, all[i].to, all[i].to + all[i].bytes});
    }
    return true;
}

bool places_hold(const std::vector<chain::StepListPiece>& aside, const std::vector<chain::StepListPiece>& placed,
                 const std::vector<Moved>& all, std::string& why) {
    struct Use {
        size_t   buffer = SIZE_MAX, at = 0u;  // of `all`; SIZE_MAX: none of them
        uint64_t lo = 0u, hi = 0u;
    };
    std::vector<Use>                  uses;
    std::map<uint64_t, size_t>        by_from;
    std::vector<chain::StepListRange> ranges;
    bool                              known = true;
    for (size_t i = 0u; i < all.size(); ++i) by_from[all[i].from] = i;
    each_launch(aside, [&](size_t at, const ge::ChainOpSpec& op) {
        known = known && touched(op, ranges);
        for (const auto& r : ranges) {
            const auto it  = by_from.upper_bound(r.lo);
            const bool own = it != by_from.begin() && r.hi <= std::prev(it)->first + all[std::prev(it)->second].bytes;
            uses.push_back({own ? std::prev(it)->second : SIZE_MAX, at, 0u, 0u});
        }
    });
    size_t n = 0u;
    each_launch(placed, [&](size_t at, const ge::ChainOpSpec& op) {
        known = known && touched(op, ranges);
        for (const auto& r : ranges) {
            if (n >= uses.size() || uses[n].at != at) { known = false; return; }
            uses[n].lo = r.lo, uses[n++].hi = r.hi;
        }
    });
    if (!known || n != uses.size()) return why = "memory: a launch does not tell what it touches", false;
    std::vector<std::pair<size_t, size_t>> life(all.size(), {SIZE_MAX, 0u});  // the first and the last use, by their place in `uses`
    for (size_t u = 0u; u < uses.size(); ++u) {
        if (uses[u].buffer == SIZE_MAX) continue;
        auto& l = life[uses[u].buffer];
        l       = {std::min(l.first, u), u};
    }
    for (size_t i = 0u; i < all.size(); ++i) {
        if (life[i].first == SIZE_MAX) continue;
        size_t from = life[i].first, to = life[i].second;  // whole groups: their launches run side by side
        while (from > 0u && uses[from - 1u].at == uses[from].at) --from;
        while (to + 1u < uses.size() && uses[to + 1u].at == uses[to].at) ++to;
        for (size_t u = from; u <= to; ++u) {
            if (uses[u].buffer == i || !meet(uses[u].lo, uses[u].hi, all[i].to, all[i].to + all[i].bytes)) continue;
            return why = "memory: " + all[i].name + " shares its place with " + (uses[u].buffer == SIZE_MAX ? "another launch's memory" : all[uses[u].buffer].name) + " while it is in use", false;
        }
    }
    return true;
}

void note_boxes(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, LargestBoxes& largest) {
    each_launch(step, [&](size_t, const ge::ChainOpSpec& op) {
        const std::string* name = name_of(kernels, op);
        for (uint32_t d = 0u; name != nullptr && d < 5u; ++d) {
            uint32_t& most = largest[{*name, d}];
            most           = std::max(most, op.tpc.box_size[d]);
        }
    });
}

void read_facts(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, const LargestBoxes& largest,
                Facts& out) {
    std::map<std::pair<std::string, uint32_t>, Facts::Box> boxes;
    std::set<std::string>                                  names;
    std::set<ge::MmeShapeKey>                              shapes;
    each_launch(step, [&](size_t, const ge::ChainOpSpec& op) {
        if (!vector_launch(op)) shapes.insert(op.mme_tmpl->key);
        const std::string* name = name_of(kernels, op);
        if (name == nullptr) return;
        names.insert(*name);
        for (uint32_t d = 0u; d < 5u; ++d) {
            const uint32_t grid = op.tpc.grid_size[d], box = op.tpc.box_size[d];
            if (grid <= 1u) continue;
            Facts::Box& b = boxes.try_emplace({*name, d}, Facts::Box{*name, d, false, false}).first->second;
            b.half        = b.half || box > 1u;
            b.twice       = b.twice || (box < grid && std::min(grid, box * 2u) <= largest.at({*name, d}));
        }
    });
    for (const auto& [at, b] : boxes) {
        if (b.half || b.twice) out.boxes.push_back(b);
    }
    for (const auto& [at, build] : kernels.builds) {
        if (names.count(at.first) != 0u) out.builds.push_back(at);
    }
    out.products.assign(shapes.begin(), shapes.end());
    if (!names.empty()) out.first_kernel = *names.begin();
}

}  // namespace banz::core::player
