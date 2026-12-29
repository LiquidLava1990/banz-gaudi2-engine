// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/step_graph.hpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/core/player/kernel_spans.hpp"

#include <algorithm>
#include <unordered_map>

namespace banz::core::player {
namespace {

constexpr uint64_t kPageBits = 18u;
constexpr uint32_t kCores    = 24u;

uint32_t boxes_of(const ge::TpcLaunchParams& p) noexcept {
    uint32_t n = 1u;
    for (uint32_t d = 0u; d < 5u; ++d) n *= (std::max(1u, p.grid_size[d]) + std::max(1u, p.box_size[d]) - 1u) / std::max(1u, p.box_size[d]);
    return n;
}

bool overlap(const Area& a, const Area& b) noexcept { return a.lo < b.hi && b.lo < a.hi; }

bool any_meets(const std::vector<Area>& a, const std::vector<Area>& b) noexcept {
    for (const Area& x : a)
        for (const Area& y : b)
            if (!apart(x, y)) return true;
    return false;
}

struct Dims {
    uint64_t lo = 0u, elem = 0u;
    uint32_t size[5]{}, stride[5]{};
};
Dims dims_of(const ge::BlockTpcTensor& t) {
    return {uint64_t(t.base_addr_high) << 32u | t.base_addr_low, ge::chain_record::tpc_elem_bytes(t.tensor_config),
            {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size},
            {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride}};
}

Area area_of(const Dims& t) {
    Area     a{t.lo, 0u, 0u, 0u};
    uint64_t last = 0u;
    for (int d = 0; d < 5; ++d) last += uint64_t(t.size[d] - 1u) * t.stride[d];
    a.hi            = t.lo + (last + 1u) * t.elem;
    const bool flat = t.size[2] == 1u && t.size[3] == 1u && t.size[4] == 1u;
    if (flat && t.stride[0] == 1u && t.size[1] > 1u && t.size[0] < t.stride[1]) a.pitch = t.stride[1] * t.elem, a.row = t.size[0] * t.elem;
    return a;
}

// The span lines that hold for this launch along `grid`: the grid counts just the places of the tensors.
bool lines_hold(const ge::TpcLaunchParams& p, const KernelSpans& k, uint32_t grid) {
    bool some = false;
    for (const SpanOf& s : k.spans) {
        if (s.grid != grid) continue;
        if (s.tensor >= p.tensors.size()) return false;
        const Dims t = dims_of(p.tensors[s.tensor]);
        if (uint64_t(p.base_cord[grid] + p.grid_size[grid]) * s.step > (uint64_t(t.size[s.dim]) + s.step - 1u)) return false;
        some = true;
    }
    return some;
}

const std::string& name_of(const Kernels& kernels, const ge::ChainOpSpec& op) {
    static const std::string none;
    const auto               it = kernels.names.find(op.tpc.kernel_text_hbm_va);
    return it == kernels.names.end() ? none : it->second;
}

void matrix_areas(Job& j) {
    const auto f = ge::mme_footprint::footprint(*j.op.mme_tmpl, j.op.mme_addr_a, j.op.mme_addr_b, j.op.mme_addr_c);
    for (const auto& s : f.reads) j.reads.push_back({s.lo, s.hi, s.pitch, s.row});
    for (const auto& s : f.writes) j.writes.push_back({s.lo, s.hi, s.pitch, s.row});
    j.known = f.unknown.empty();
}

// Who touched a page of memory so far, the latest last.
struct Use {
    uint32_t job = 0u;
    Area     area;
    bool     write = false;
};

class Ledger {
public:
    void before(uint32_t me, const std::vector<Job>& jobs, const std::vector<Area>& areas, bool write, std::vector<uint32_t>& out) const {
        for (const Area& a : areas)
            for (uint64_t p = a.lo >> kPageBits; p <= (a.hi - 1u) >> kPageBits; ++p) page(me, jobs, a, write, p, out);
    }
    void note(uint32_t me, const std::vector<Area>& areas, bool write) {
        for (const Area& a : areas)
            for (uint64_t p = a.lo >> kPageBits; p <= (a.hi - 1u) >> kPageBits; ++p) pages_[p].push_back({me, a, write});
    }

private:
    void page(uint32_t me, const std::vector<Job>& jobs, const Area& a, bool write, uint64_t p, std::vector<uint32_t>& out) const {
        const auto it = pages_.find(p);
        if (it == pages_.end()) return;
        const uint64_t lo = std::max(a.lo, p << kPageBits), hi = std::min(a.hi, (p + 1u) << kPageBits);
        for (auto u = it->second.rbegin(); u != it->second.rend(); ++u) {
            if ((!write && !u->write) || jobs[u->job].origin == jobs[me].origin || apart(a, u->area)) continue;
            out.push_back(u->job);
            // All that touched these bytes before a writer of all of them waits for that writer's turn already, unless the
            // writer is a part of a launch: its sisters wrote the rest.
            if (u->write && u->area.pitch == 0u && u->area.lo <= lo && u->area.hi >= hi) break;
        }
    }
    std::unordered_map<uint64_t, std::vector<Use>> pages_;
};

// Reads of memory that no job writes never make anybody wait.
class Written {
public:
    explicit Written(const std::vector<Job>& jobs) {
        for (const Job& j : jobs)
            for (const Area& a : j.writes)
                for (uint64_t p = a.lo >> kPageBits; p <= (a.hi - 1u) >> kPageBits; ++p) pages_[p] = true;
    }
    std::vector<Area> of(const std::vector<Area>& reads) const {
        std::vector<Area> out;
        for (const Area& a : reads) {
            bool some = false;
            for (uint64_t p = a.lo >> kPageBits; !some && p <= (a.hi - 1u) >> kPageBits; ++p) some = pages_.count(p) != 0u;
            if (some) out.push_back(a);
        }
        return out;
    }

private:
    std::unordered_map<uint64_t, bool> pages_;
};

void once(std::vector<uint32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

}  // namespace

bool apart(const Area& a, const Area& b) noexcept {
    if (!overlap(a, b)) return true;
    if (a.pitch == 0u || a.pitch != b.pitch) return false;
    const uint64_t at = a.lo >= b.lo ? (a.lo - b.lo) % a.pitch : (a.pitch - (b.lo - a.lo) % a.pitch) % a.pitch;
    return at >= b.row && at + a.row <= a.pitch;
}

bool meets(const Job& a, const Job& b) noexcept {
    if (a.origin == b.origin) return false;
    return !a.known || !b.known || any_meets(a.writes, b.reads) || any_meets(a.reads, b.writes) || any_meets(a.writes, b.writes);
}

void find_areas(Job& j, const Kernels& kernels) {
    j.reads.clear(), j.writes.clear();
    if (j.matrix()) return matrix_areas(j);
    const ge::TpcLaunchParams& p = j.op.tpc;
    const KernelSpans*         k = kernel_spans(name_of(kernels, j.op), p.srfs);
    j.known                      = k != nullptr && (k->writes >> p.tensors.size()) == 0u;
    for (size_t i = 0u; j.known && i < p.tensors.size(); ++i) {
        uint64_t lo = 0u, hi = 0u;
        j.known = ge::chain_record::tpc_tensor_span(p.tensors[i], lo, hi);
        if (!j.known) break;
        Dims t = dims_of(p.tensors[i]);
        for (const SpanOf& s : k->spans) {
            if (s.tensor != i || !lines_hold(p, *k, s.grid)) continue;
            const uint64_t from = uint64_t(p.base_cord[s.grid]) * s.step, all = t.size[s.dim];
            t.lo += from * t.stride[s.dim] * t.elem;
            t.size[s.dim] = static_cast<uint32_t>(std::min(all - from, uint64_t(p.grid_size[s.grid]) * s.step));
        }
        (k->writes >> i & 1u ? j.writes : j.reads).push_back(area_of(t));
    }
}

std::vector<Job> jobs_of(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, std::vector<uint32_t>& groups) {
    std::vector<Job> out;
    groups.clear();
    for (const chain::StepListPiece& piece : step) {
        for (const auto& group : piece.groups) {
            groups.push_back(static_cast<uint32_t>(out.size()));
            for (const chain::StepListOp& one : group) {
                Job& j   = out.emplace_back();
                j.op     = one.op;
                j.origin = static_cast<uint32_t>(out.size() - 1u);
                find_areas(j, kernels);
            }
        }
    }
    groups.push_back(static_cast<uint32_t>(out.size()));
    return out;
}

Before before_of(const std::vector<Job>& jobs) {
    Before                out(jobs.size());
    Ledger                ledger;
    const Written         written(jobs);
    std::vector<uint32_t> since;  // the last job that may touch anything, and all behind it
    bool                  wall = false;
    for (uint32_t i = 0u; i < jobs.size(); ++i) {
        const Job& j = jobs[i];
        if (!j.known) {
            out[i] = since, since = {i}, wall = true;
            continue;
        }
        if (wall) out[i].push_back(since.front());
        const std::vector<Area> reads = written.of(j.reads);
        ledger.before(i, jobs, reads, false, out[i]);
        ledger.before(i, jobs, j.writes, true, out[i]);
        ledger.note(i, reads, false), ledger.note(i, j.writes, true);
        once(out[i]);
        since.push_back(i);
    }
    return out;
}

uint32_t rows_dim(const Job& j) noexcept {
    uint32_t dim = 0u;
    for (uint32_t d = 0u; d < 5u; ++d) if (j.op.tpc.grid_size[d] > 1u) dim = d;
    return dim;
}

bool split_job(const Job& j, uint32_t dim, uint32_t parts, const Kernels& kernels, std::vector<Job>& out, std::string& why) {
    if (j.matrix()) return why = "split: a matrix job is cut by 'cut'", false;
    const ge::TpcLaunchParams& p = j.op.tpc;
    const KernelSpans*         k = kernel_spans(name_of(kernels, j.op), p.srfs);
    if (k == nullptr || !j.known) return why = "split: nobody wrote down what the kernel touches", false;
    if (dim >= 5u || !lines_hold(p, *k, dim)) return why = "split: the kernel's tensors have no part of their own along this dimension", false;
    const uint32_t box = std::max(1u, p.box_size[dim]), boxes = (p.grid_size[dim] + box - 1u) / box;
    // A part has as many boxes as the launch had, each so much smaller, so it fills the same cores; else the parts take
    // turns on the cores.
    const uint32_t small = (box + parts - 1u) / parts, unit = boxes >= parts || small == box ? small : 1u;
    const uint32_t units = (p.grid_size[dim] + unit - 1u) / unit;
    if (parts < 2u || units < parts) return why = "split: fewer places than parts", false;
    for (uint32_t i = 0u; i < parts; ++i) {
        const uint32_t from = units * i / parts * unit, to = std::min(p.grid_size[dim], units * (i + 1u) / parts * unit);
        Job&           q = out.emplace_back(j);
        q.op.tpc.base_cord[dim] += from;
        q.op.tpc.grid_size[dim] = to - from;
        q.op.tpc.box_size[dim]  = std::min(small, to - from);
        const uint32_t each     = boxes_of(q.op.tpc);
        if (each < kCores) q.op.flags |= ge::kChainOpExplicitTpcStart, q.op.tpc_start_engine = static_cast<uint8_t>(i * each % kCores);
        find_areas(q, kernels);
    }
    return true;
}

}  // namespace banz::core::player
