// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/step_rules.hpp"

#include "banz/core/player/kernel_spans.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <queue>

namespace banz::core::player {
namespace {

// Bytes a microsecond of the memory of a job nobody timed, and what a launch costs with nothing to do.
constexpr double kBytesUs = 1.5e6, kLaunchUs = 1.5;

void do_splits(std::vector<Job>& jobs, std::vector<uint32_t>& groups, const Kernels& kernels, const RuleAsk& ask, RuleLog& log) {
    std::vector<Job>      out;
    std::vector<uint32_t> at;
    for (size_t g = 0u; g + 1u < groups.size(); ++g) {
        at.push_back(static_cast<uint32_t>(out.size()));
        for (uint32_t i = groups[g]; i < groups[g + 1u]; ++i) {
            const auto  s = std::find_if(ask.splits.begin(), ask.splits.end(), [&](const RuleAsk::Split& x) { return x.kind == jobs[i].kind; });
            std::string why;
            const bool  done = s != ask.splits.end() && split_job(jobs[i], s->dim < 0 ? rows_dim(jobs[i]) : uint32_t(s->dim), s->parts, kernels, out, why);
            if (done) ++log.applied["split " + jobs[i].kind];
            else out.push_back(jobs[i]);
            if (!why.empty()) ++log.refused["split " + jobs[i].kind + ": " + why];
        }
    }
    at.push_back(static_cast<uint32_t>(out.size()));
    jobs = std::move(out), groups = std::move(at);
}

// Two products of the same rows are one when the second one's weights and results go on where the first one's end.
bool joins(const Job& a, const Job& b, std::string& why) {
    const ge::MmeShapeKey &x = a.op.mme_tmpl->key, &y = b.op.mme_tmpl->key;
    if (a.op.mme_addr_a != b.op.mme_addr_a || x.m != y.m || x.k != y.k) return why = "other rows", false;
    if (a.reads.size() < 2u || b.reads.size() < 2u || a.reads[1].hi != b.reads[1].lo) return why = "the weights do not lie end to end", false;
    return why = "the readers of its results would need rows of another pitch, which no rule gives them yet", false;
}

void do_joins(const std::vector<Job>& jobs, const std::vector<uint32_t>& groups, RuleLog& log) {
    for (size_t g = 0u; g + 1u < groups.size(); ++g) {
        for (uint32_t i = groups[g]; i + 1u < groups[g + 1u]; ++i) {
            std::string why;
            if (!jobs[i].matrix() || !jobs[i + 1u].matrix() || joins(jobs[i], jobs[i + 1u], why)) continue;
            ++log.refused["join matrix: " + why];
        }
    }
}

using Levels = std::vector<uint32_t>;

Levels tight_levels(const Before& before) {
    Levels out(before.size(), 0u);
    for (size_t i = 0u; i < before.size(); ++i)
        for (const uint32_t b : before[i]) out[i] = std::max(out[i], out[b] + 1u);
    return out;
}

void make_late(Levels& level, const std::vector<Job>& jobs, const Before& before, const std::set<std::string>& kinds, RuleLog& log) {
    Levels first(jobs.size(), UINT32_MAX);  // the level of the first job that waits for it
    for (size_t i = jobs.size(); i-- > 0u;) {
        if (kinds.count(jobs[i].kind) != 0u && first[i] != UINT32_MAX) {
            if (first[i] - 1u > level[i]) level[i] = first[i] - 1u, ++log.applied["late " + jobs[i].kind];
            else ++log.refused["late " + jobs[i].kind + ": it is needed at once"];
        }
        for (const uint32_t b : before[i]) first[b] = std::min(first[b], level[i]);
    }
}

// List order over two engines: whenever one is free it takes the ready job with the longest way behind it.
std::vector<uint32_t> path_order(const std::vector<Job>& jobs, const Before& before, const Prices& prices) {
    const size_t                       n = jobs.size();
    std::vector<double>                price(n), behind(n, 0.0), ready(n, 0.0);
    std::vector<uint32_t>              open(n, 0u), order;
    std::vector<std::vector<uint32_t>> next(n);
    for (size_t i = 0u; i < n; ++i) price[i] = price_of(jobs[i], prices), open[i] = static_cast<uint32_t>(before[i].size());
    for (size_t i = n; i-- > 0u;) {
        behind[i] += price[i];
        for (const uint32_t b : before[i]) behind[b] = std::max(behind[b], behind[i] + kWaitUs), next[b].push_back(static_cast<uint32_t>(i));
    }
    using Waiting = std::pair<double, uint32_t>;  // by the way behind it; ready ones only
    std::vector<uint32_t> pool[2];
    double                clock[2] = {0.0, 0.0};
    for (uint32_t i = 0u; i < n; ++i) if (open[i] == 0u) pool[jobs[i].matrix()].push_back(i);
    while (order.size() < n) {
        const uint32_t e = pool[0].empty() ? 1u : pool[1].empty() ? 0u : (clock[1] < clock[0] ? 1u : 0u);
        Waiting        best{-1.0, UINT32_MAX};
        double         soon = 1e300;
        for (const uint32_t i : pool[e]) soon = std::min(soon, std::max(ready[i], clock[e]));
        for (const uint32_t i : pool[e]) if (std::max(ready[i], clock[e]) <= soon && behind[i] > best.first) best = {behind[i], i};
        const uint32_t at = best.second;
        pool[e].erase(std::find(pool[e].begin(), pool[e].end(), at));
        clock[e] = soon + price[at];
        order.push_back(at);
        for (const uint32_t f : next[at]) {
            ready[f] = std::max(ready[f], clock[e] + kWaitUs);
            if (--open[f] == 0u) pool[jobs[f].matrix()].push_back(f);
        }
    }
    return order;
}

// Groups that may wait apart: jobs of a level with the same earlier groups to wait for. `home` is each job's group.
class Grouper {
public:
    Grouper(StepPlan& plan, const Before& before, const RuleAsk& ask) : plan_(plan), before_(before), ask_(ask), home_(plan.jobs.size(), 0u) {}

    void level(const std::vector<uint32_t>& jobs) {
        std::map<std::vector<uint32_t>, uint32_t> made;  // the waits and the engine to the group
        const std::vector<uint32_t>               row = common_;
        std::vector<uint32_t>                     mine;
        for (const uint32_t i : jobs) {
            const bool            own = free(plan_.jobs[i]);
            std::vector<uint32_t> after = own ? std::vector<uint32_t>{} : row;
            for (const uint32_t b : before_[i]) if (own || free(plan_.jobs[b])) after.push_back(home_[b]);
            std::sort(after.begin(), after.end());
            after.erase(std::unique(after.begin(), after.end()), after.end());
            thin(after);
            std::vector<uint32_t> key = after;
            key.push_back(own ? (plan_.jobs[i].matrix() ? 2u + i : 1u) : 0u);  // the matrix engine takes its jobs one by one anyway
            const auto [at, fresh] = made.try_emplace(key, static_cast<uint32_t>(plan_.groups.size()));
            if (fresh) plan_.groups.push_back({{}, after}), note(after);
            if (fresh && !own) mine.push_back(at->second);
            plan_.groups[at->second].jobs.push_back(i);
            home_[i] = at->second;
        }
        if (!mine.empty()) common_ = mine;
    }

private:
    bool free(const Job& j) const { return j.known && (ask_.free.count("*") != 0u || ask_.free.count(j.kind) != 0u); }

    // Leaves out what a later one of the groups has waited for already.
    void thin(std::vector<uint32_t>& after) const {
        const std::vector<uint32_t> all = after;
        std::erase_if(after, [&](uint32_t g) { return std::any_of(all.begin(), all.end(), [&](uint32_t later) { return later > g && ended_[later][g]; }); });
    }
    void note(const std::vector<uint32_t>& after) {
        std::vector<bool> all(ended_.size(), false);
        for (const uint32_t a : after) {
            all[a] = true;
            for (size_t i = 0u; i < ended_[a].size(); ++i) if (ended_[a][i]) all[i] = true;
        }
        ended_.push_back(std::move(all));
    }

    StepPlan&             plan_;
    const Before&         before_;
    const RuleAsk&        ask_;
    std::vector<uint32_t> home_, common_;
    std::vector<std::vector<bool>> ended_;  // by group: the earlier ones that have ended when it starts
};

// What has ended once a slot's last signal is there: two bits a group, one for each engine.
class Slots {
public:
    explicit Slots(size_t groups) : words_((2u * groups + 63u) / 64u), ended_(kSlots, Bits(words_, 0u)), last_(kSlots, 0u) {}
    using Bits = std::vector<uint64_t>;

    static bool has(const Bits& b, uint32_t i) { return (b[i / 64u] >> (i % 64u) & 1u) != 0u; }
    Bits        none() const { return Bits(words_, 0u); }
    void        take(uint32_t slot, Bits& done) const { for (size_t w = 0u; w < words_; ++w) done[w] |= ended_[slot][w]; }
    // The first slot whose every signal so far is waited for already; else the one signalled longest ago.
    uint32_t pick(bool matrix, const Bits& done) const {
        const uint32_t from = matrix ? kMatrix : 0u, to = matrix ? kSlots : kMatrix;
        uint32_t       oldest = from;
        for (uint32_t s = from; s < to; ++s) {
            bool free = true;
            for (size_t w = 0u; free && w < words_; ++w) free = (ended_[s][w] & ~done[w]) == 0u;
            if (free) return s;
            if (last_[s] < last_[oldest]) oldest = s;
        }
        return oldest;
    }
    void signal(uint32_t slot, const Bits& done, uint32_t group) {
        for (size_t w = 0u; w < words_; ++w) ended_[slot][w] |= done[w];
        const uint32_t own = 2u * group + (slot >= kMatrix ? 1u : 0u);
        ended_[slot][own / 64u] |= uint64_t(1u) << (own % 64u);
        last_[slot] = ++clock_;
    }
    static constexpr uint32_t kMatrix = 16u, kSlots = 24u;

private:
    size_t            words_;
    std::vector<Bits> ended_;
    std::vector<uint32_t> last_;
    uint32_t          clock_ = 0u;
};

// One chain of the plan's groups [from, to): their slots and the fewest waits that cover what each has to wait for.
class ChainMaker {
public:
    ChainMaker(const StepPlan& plan, uint32_t from, uint32_t to) : plan_(plan), from_(from), slots_(to - from), slot_of_(to - from, {kNone, kNone}) {}

    void group(uint32_t g, chain::StepListChain& out, std::vector<uint32_t>& jobs) {
        Slots::Bits done = slots_.none();
        uint32_t    mask = 0u;
        const auto& after = plan_.groups[g].after;
        for (size_t i = after.size(); i-- > 0u;) {  // the latest first: it brings most of the others with it
            if (after[i] < from_) continue;         // a chain starts when the one before has ended
            const auto [vector, matrix] = slot_of_[after[i] - from_];
            for (const uint32_t s : {vector, matrix}) if (s != kNone) wait(s, after[i] - from_, done, mask);
        }
        uint32_t slot[2] = {kNone, kNone};
        for (const uint32_t j : plan_.groups[g].jobs) {
            uint32_t& s = slot[plan_.jobs[j].matrix()];
            if (s != kNone) continue;
            s = slots_.pick(plan_.jobs[j].matrix(), done);
        }
        // A slot counts: its next signal must not come before the ones it already owes.
        for (const uint32_t s : slot) if (s != kNone && !covered(s, done)) slots_.take(s, done), mask |= bit(s);
        bool first = true;
        for (const uint32_t j : plan_.groups[g].jobs) put(j, slot[plan_.jobs[j].matrix()], mask, first, out), jobs.push_back(j), first = false;
        for (const uint32_t s : slot) if (s != kNone) slots_.signal(s, done, g - from_);
        slot_of_[g - from_] = {slot[0], slot[1]};
    }

private:
    static constexpr uint32_t kNone = UINT32_MAX;
    static uint32_t bit(uint32_t slot) noexcept { return 1u << slot; }
    bool covered(uint32_t s, const Slots::Bits& done) const {
        Slots::Bits all = done;
        slots_.take(s, all);
        return all == done;
    }
    void wait(uint32_t s, uint32_t group, Slots::Bits& done, uint32_t& mask) const {
        if (Slots::has(done, 2u * group + (s >= Slots::kMatrix ? 1u : 0u))) return;
        slots_.take(s, done), mask |= bit(s);
    }
    void put(uint32_t j, uint32_t slot, uint32_t mask, bool first, chain::StepListChain& out) const {
        ge::ChainOpSpec op = plan_.jobs[j].op;
        op.wait_before     = ge::ChainBarrierMode::kNone;
        op.flags           = static_cast<uint8_t>(op.flags | ge::kChainOpExplicitSobSlots | (first ? 0u : ge::kChainOpSameGroupAsPrev));
        op.wait_sob_mask   = mask;
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(plan_.jobs[j].matrix() ? slot - Slots::kMatrix : slot);
        out.ops.push_back(std::move(op)), ++out.launches;
    }

    const StepPlan&                            plan_;
    uint32_t                                   from_;
    Slots                                      slots_;
    std::vector<std::pair<uint32_t, uint32_t>> slot_of_;
};

// The groups [first, last) of the chains.
std::vector<std::pair<uint32_t, uint32_t>> cuts_of(const StepPlan& plan, uint32_t launches) {
    std::vector<std::pair<uint32_t, uint32_t>> out{{0u, 0u}};
    uint32_t                                   held = 0u;
    for (uint32_t g = 0u; g < plan.groups.size(); ++g) {
        const auto n = static_cast<uint32_t>(plan.groups[g].jobs.size());
        if (launches > 0u && held > 0u && held + n > launches) out.push_back({g, g}), held = 0u;
        held += n, out.back().second = g + 1u;
    }
    return out;
}

}  // namespace

double price_of(const Job& j, const Prices& prices) {
    const auto it = prices.find(j.kind);
    double     bytes = 0.0;
    for (const auto* areas : {&j.reads, &j.writes}) for (const Area& a : *areas) bytes += double(a.pitch == 0u ? a.hi - a.lo : (a.hi - a.lo) / a.pitch * a.row);
    return it != prices.end() ? it->second : kLaunchUs + std::min(bytes / kBytesUs, 200.0);
}

bool plan_step(const std::vector<chain::StepListPiece>& step, const std::vector<std::string>& kinds, const Kernels& kernels, const RuleAsk& ask,
               const Prices& prices, StepPlan& out, RuleLog& log, std::string& why) {
    for (const chain::StepListPiece& p : step) if (p.sum_after) return why = "a sum over the cards inside: it needs all of them", false;
    std::vector<uint32_t> groups;
    out      = StepPlan{};
    out.jobs = jobs_of(step, kernels, groups);
    if (kinds.size() != out.jobs.size()) return why = "the launches changed their number between two recordings", false;
    for (size_t i = 0u; i < kinds.size(); ++i) out.jobs[i].kind = kinds[i];
    if (ask.join) do_joins(out.jobs, groups, log);
    if (!ask.splits.empty()) do_splits(out.jobs, groups, kernels, ask, log);
    Before before = before_of(out.jobs);
    if (ask.order == RuleAsk::Order::kPath) {
        const std::vector<uint32_t> order = path_order(out.jobs, before, prices);
        std::vector<uint32_t>       place(order.size());
        std::vector<Job>            jobs;
        for (uint32_t i = 0u; i < order.size(); ++i) place[order[i]] = i, jobs.push_back(std::move(out.jobs[order[i]]));
        Before moved(order.size());
        for (size_t i = 0u; i < order.size(); ++i)
            for (const uint32_t b : before[order[i]]) moved[i].push_back(place[b]);
        out.jobs = std::move(jobs), before = std::move(moved);
    }
    Levels level = tight_levels(before);
    if (!ask.late.empty()) make_late(level, out.jobs, before, ask.late, log);
    std::vector<uint32_t> rank(out.jobs.size());
    std::iota(rank.begin(), rank.end(), 0u);
    const bool by_path = ask.order == RuleAsk::Order::kPath && ask.free.count("*") != 0u;  // else a level is a group anyway
    if (!by_path) std::stable_sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) { return level[a] < level[b]; });
    Grouper grouper(out, before, ask);
    for (size_t i = 0u; i < rank.size();) {
        std::vector<uint32_t> some;
        const uint32_t        head = rank[i];
        // By path: neighbours of the vector engine that do not need each other.
        const auto beside = [&](uint32_t j) {
            if (!by_path) return level[j] == level[head];
            return !out.jobs[j].matrix() && !out.jobs[head].matrix() && std::none_of(before[j].begin(), before[j].end(), [&](uint32_t b) { return b >= head; });
        };
        do some.push_back(rank[i]); while (++i < rank.size() && beside(rank[i]));
        grouper.level(some);
    }
    return !out.jobs.empty() || (why = "a step without launches", false);
}

bool add_launch(StepPlan& plan, const Job& job, std::string& why) {
    std::vector<bool> meet(plan.groups.size(), false);
    uint32_t          from = 0u, to = static_cast<uint32_t>(plan.groups.size());
    for (uint32_t g = 0u; g < plan.groups.size(); ++g) {
        for (const uint32_t j : plan.groups[g].jobs) {
            const Job& other = plan.jobs[j];
            if (!meets(other, job)) continue;
            meet[g] = true;
            if (other.origin < job.origin) from = std::max(from, g + 1u);
            else to = std::min(to, g);
        }
    }
    if (from > to) return why = "launch " + std::to_string(job.origin) + " of this step finds no place in the form", false;
    PlanGroup own{{static_cast<uint32_t>(plan.jobs.size())}, {}};
    for (uint32_t g = 0u; g < from; ++g) if (meet[g]) own.after.push_back(g);
    for (uint32_t g = from; g < plan.groups.size(); ++g) {
        auto& after = plan.groups[g].after;
        for (uint32_t& a : after) if (a >= from) ++a;
        if (meet[g]) after.insert(std::lower_bound(after.begin(), after.end(), from), from);
    }
    plan.jobs.push_back(job);
    plan.groups.insert(plan.groups.begin() + from, std::move(own));
    return true;
}

bool chains_of_plan(const StepPlan& plan, uint32_t launches, std::vector<chain::StepListChain>& out, std::vector<std::vector<uint32_t>>& jobs,
                    std::string& why) {
    out.clear(), jobs.clear();
    for (const auto& [from, to] : cuts_of(plan, launches)) {
        ChainMaker maker(plan, from, to);
        out.emplace_back(), jobs.emplace_back();
        for (uint32_t g = from; g < to; ++g) maker.group(g, out.back(), jobs.back());
    }
    return waits_hold(plan, out, jobs, why);
}

bool waits_hold(const StepPlan& plan, const std::vector<chain::StepListChain>& chains, const std::vector<std::vector<uint32_t>>& jobs,
                std::string& why) {
    std::vector<bool> run(plan.jobs.size(), false);
    std::vector<uint32_t> chain_of(plan.jobs.size(), UINT32_MAX);
    for (uint32_t c = 0u; c < chains.size(); ++c) {
        const auto&       ops = chains[c].ops;
        const size_t      n   = ops.size();
        std::vector<std::vector<bool>> ended(24u, std::vector<bool>(n, false));  // by slot: what has ended at its last signal
        std::vector<bool> entry;                                                    // of the group's first launch
        const auto        said = [&](size_t i, const std::string& what) { return why = "launch " + std::to_string(i) + " of chain " + std::to_string(c) + " " + what, false; };
        std::vector<std::vector<bool>> own(24u);
        for (size_t i = 0u; i < n; ++i) {
            const bool sister = (ops[i].flags & ge::kChainOpSameGroupAsPrev) != 0u && i > 0u;
            if (!sister) {
                entry.assign(n, false);
                own = ended;
                for (uint32_t s = 0u; s < 24u; ++s)
                    if ((ops[i].wait_sob_mask >> s & 1u) != 0u) for (size_t k = 0u; k < i; ++k) if (ended[s][k]) entry[k] = true;
            } else if (ops[i].wait_sob_mask != ops[i - 1u].wait_sob_mask) return said(i, "waits for less than its group");
            const uint32_t slot = ops[i].signal_sob_slot + (ops[i].engine_group == ge::kScalGroupTpc ? 0u : 16u);
            if (slot >= 24u) return said(i, "signals a slot that is not there");
            for (size_t k = 0u; k < i; ++k) {
                if (own[slot][k] && !entry[k]) return said(i, "may signal before launch " + std::to_string(k) + " of its slot");
                const Job &a = plan.jobs[jobs[c][k]], &b = plan.jobs[jobs[c][i]];
                if ((!entry[k] || a.origin > b.origin) && meets(a, b)) return said(i, (entry[k] ? "runs behind launch " : "does not wait for launch ") + std::to_string(k));
            }
            for (size_t k = 0u; k < i; ++k) if (entry[k]) ended[slot][k] = true;
            ended[slot][i] = true;
            if (run[jobs[c][i]]) return said(i, "runs twice");
            run[jobs[c][i]] = true, chain_of[jobs[c][i]] = c;
        }
    }
    if (std::find(run.begin(), run.end(), false) != run.end()) return why = "a launch is lost", false;
    // Over the chains, in the order of the recorded step: a chain runs after the one before it.
    std::vector<uint32_t> rank(plan.jobs.size());
    std::iota(rank.begin(), rank.end(), 0u);
    std::stable_sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) { return plan.jobs[a].origin < plan.jobs[b].origin; });
    std::vector<Job> sorted;
    for (const uint32_t i : rank) sorted.push_back(plan.jobs[i]);
    const Before before = before_of(sorted);
    for (size_t i = 0u; i < before.size(); ++i)
        for (const uint32_t b : before[i]) if (chain_of[rank[b]] > chain_of[rank[i]]) return why = "a chain runs before one it needs", false;
    return true;
}

LongestPath longest_path(const StepPlan& plan, const Prices& prices) {
    LongestPath           out;
    std::vector<double>   end(plan.groups.size(), 0.0);
    std::vector<uint32_t> from(plan.groups.size(), UINT32_MAX);
    std::vector<uint32_t> most(plan.groups.size(), 0u);
    for (uint32_t g = 0u; g < plan.groups.size(); ++g) {
        double start = 0.0, vector = 0.0, matrix = 0.0, top = -1.0;
        for (const uint32_t a : plan.groups[g].after) if (end[a] + kWaitUs > start) start = end[a] + kWaitUs, from[g] = a;
        for (const uint32_t j : plan.groups[g].jobs) {
            const double p = price_of(plan.jobs[j], prices);
            (plan.jobs[j].matrix() ? matrix : vector) += p;
            if (p > top) top = p, most[g] = j;
        }
        end[g] = start + std::max(vector, matrix);
    }
    if (end.empty()) return out;
    uint32_t at = static_cast<uint32_t>(std::max_element(end.begin(), end.end()) - end.begin());
    out.us      = end[at];
    for (; at != UINT32_MAX; at = from[at]) {
        const double start = from[at] == UINT32_MAX ? 0.0 : end[from[at]] + kWaitUs;
        out.kinds[plan.jobs[most[at]].kind] += end[at] - start;
        if (from[at] != UINT32_MAX) out.waits_us += kWaitUs;
    }
    return out;
}

namespace {

// Why a group cannot start with the one before it.
std::string cause_of(const StepPlan& plan, uint32_t g) {
    if (g == 0u) return "starts the step";
    std::string wall;
    for (const uint32_t b : plan.groups[g].jobs) {
        for (const uint32_t a : plan.groups[g - 1u].jobs) {
            const Job &x = plan.jobs[a], &y = plan.jobs[b];
            if (!meets(x, y)) continue;
            if (x.known && y.known) return "memory of " + x.kind;
            wall = "a kernel nobody wrote down: " + (x.known ? y.kind : x.kind);
        }
    }
    return wall.empty() ? "nobody: no memory asks for it" : wall;
}

struct Sum {
    double   us = 0.0;
    uint32_t n  = 0u;
    void add(double more) { us += more, ++n; }
};
void sums(const std::map<std::string, Sum>& all, const char* what, double step_ms, std::string& out) {
    std::vector<std::pair<double, std::string>> most;
    for (const auto& [name, s] : all) most.emplace_back(s.us, name);
    std::sort(most.rbegin(), most.rend());
    for (const auto& [us, name] : most) {
        char line[96];
        std::snprintf(line, sizeof(line), "%s | %u times | %.3f ms | %.1f percent | ", what, all.at(name).n, us / 1e3, step_ms > 0.0 ? us / step_ms / 10.0 : 0.0);
        out += line + name + "\n";
    }
}

}  // namespace

std::string time_list(const StepPlan& plan, const Prices& prices, double step_ms) {
    std::string                groups, out;
    std::map<std::string, Sum> jobs, waits, beside;
    double                     told = 0.0;
    for (uint32_t g = 0u; g < plan.groups.size(); ++g) {
        const std::string cause = cause_of(plan, g);
        double            engine[2] = {0.0, 0.0};
        std::string       names;
        for (const uint32_t j : plan.groups[g].jobs) {
            const double us = price_of(plan.jobs[j], prices);
            engine[plan.jobs[j].matrix()] += us, jobs[plan.jobs[j].kind].add(us);
            names += (names.empty() ? "" : ", ") + plan.jobs[j].kind;
        }
        const double takes = std::max(engine[0], engine[1]), wait = g == 0u ? 0.0 : kWaitUs;
        if (g > 0u) waits[cause].add(wait);
        if (std::min(engine[0], engine[1]) > 0.0) beside["the other engine at the same time"].add(-std::min(engine[0], engine[1]));
        char line[96];
        std::snprintf(line, sizeof(line), "group %u | at %.1f us | wait %.1f | jobs %.1f | ", g, told, wait, takes);
        groups += line + names + " | waits for " + cause + "\n";
        told += takes + wait;
    }
    sums(jobs, "job", step_ms, out), sums(waits, "wait", step_ms, out), sums(beside, "beside", step_ms, out);
    char line[160];
    std::snprintf(line, sizeof(line), "unknown | %.3f ms | %.1f percent | the step less all lines above\nstep | %.3f ms\n", step_ms - told / 1e3,
                  step_ms > 0.0 ? 100.0 - told / step_ms / 10.0 : 0.0, step_ms);
    return out + line + groups;
}

}  // namespace banz::core::player
