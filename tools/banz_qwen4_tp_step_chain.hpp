// Qwen4 TP writing step as core step list chains (BANZ_CORE_TP_STEP_CHAIN, off by default). While the step plan is
// built, every command buffer segment's barrier groups are recorded as step list launches (the registry's chain op
// of each prepared launch, with its read and write ranges) and whether a sum follows. Three things stay host steps
// between the chains: the plan's attention plan and matrix MoE segments, and a barrier group with a launch the
// registry does not know (the KV write launches, whose command buffers the input upload patches each step: such a
// group is submitted as today). The core builds and stages the chains (step_list.hpp, step_list_run.hpp); a step runs
// them in order with the host steps between and drains once at the end. Thin: the model facts (sum buffer, rows,
// hidden width, card count) come from the runner. Value 3 (q4attn): a host step whose bytes are fixed before the step
// (a resident attention plan's packets) and a raw group (compiled once as an ordered compute0 group) go on the step
// chain's ordered queue with no drain; the next real stop (matrix MoE, a deferred plan, the end) waits once.
#pragma once

#include "banz/core/chain/ordered_group.hpp"
#include "banz/core/chain/step_list_run.hpp"
#include "banz/core/chain/sum_chain_card.hpp"
#include "banz/core/chain_pool_budget.hpp"
#include "banz_pchain_adapter.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz_qwen4_tp {

namespace scc = ::banz::core::chain;

// One part of a recorded segment: launches for a chain, or a group the host submits itself.
struct TpSegPart {
    bool                                   raw = false;
    scc::StepListPiece                     piece{};
    std::vector<const ::ge::PreparedLaunch*> raw_ops;
    uint8_t                                raw_mask = 0u;
};

// The command buffer segments of one step plan, in build order.
struct TpStepChainRecord {
    std::vector<std::vector<TpSegPart>> segs;
    bool                                ok      = true;
    std::string                         why;
    uint32_t                            unknown = 0u;  // launches with an unknown footprint
};

// Which footprints the dependency order may trust: the scratch every launch names (ignored), and the kernel text
// addresses of the TPC kernels whose source touches memory only through their tensors
// (tools/check_tensor_only_kernels.py). Every other TPC launch has an unknown footprint and waits on all before it.
struct TpFootprintRule {
    uint64_t                     ignore_va = 0ULL;
    std::unordered_set<uint64_t> tensor_only;
};

namespace detail_tp_step_chain {

inline std::vector<scc::StepListRange> ranges_of(const std::vector<banz_pchain::VaRange>& v) {
    std::vector<scc::StepListRange> out;
    out.reserve(v.size());
    for (const auto& r : v) out.push_back(scc::StepListRange{r.lo, r.hi});
    return out;
}

inline bool op_of(const banz_pchain::ChainRegistry::RegisteredOp& ro, const TpFootprintRule& rule,
                  scc::StepListOp& out) {
    out    = scc::StepListOp{};
    out.op = ro.spec;
    banz_pchain::OpMemFootprint fp{};
    if (ro.spec.engine_group == ::ge::kScalGroupMme) {
        if (ro.spec.mme_tmpl == nullptr) return false;
        fp = banz_pchain::detail::extract_mme_footprint(*ro.spec.mme_tmpl, ro.spec.mme_addr_a, ro.spec.mme_addr_b,
                                                        ro.spec.mme_addr_c, ro.spec.mme_addr_cout1);
    } else {
        const bool listed = rule.tensor_only.count(ro.spec.tpc.kernel_text_hbm_va) != 0u;
        fp = banz_pchain::detail::extract_tpc_footprint(ro.spec.tpc, ro.write_tensor_mask,
                                                        ro.opaque_memory || !listed, rule.ignore_va);
        fp.unknown = fp.unknown || !listed;
    }
    out.known  = !fp.unknown;
    out.reads  = ranges_of(fp.reads);
    out.writes = ranges_of(fp.writes);
    return true;
}

// The group's launches as step list ops; false when one is not a registered chain op (a raw group).
template <typename Barrier>
bool group_ops(const banz_pchain::ChainRegistry& reg, const Barrier& b, const TpFootprintRule& rule,
               std::vector<scc::StepListOp>& out, uint32_t& unknown) {
    out.clear();
    uint32_t unk = 0u;
    for (const auto* pl : b.ops) {
        if (pl == nullptr) continue;
        const auto*     ro = reg.find(pl);
        scc::StepListOp op{};
        if (ro == nullptr || !op_of(*ro, rule, op)) return false;
        unk += op.known ? 0u : 1u;
        out.push_back(std::move(op));
    }
    unknown += unk;
    return true;
}

}  // namespace detail_tp_step_chain

// Records one segment: its barrier groups (items with `.ops` and `.eng_mask`, bit 2 = a DMA op) and whether a sum
// follows. A group with a launch the registry does not know becomes a raw part; a DMA group refuses the record.
template <typename Barrier>
void record_tp_segment(const banz_pchain::ChainRegistry& reg, const std::vector<Barrier>& barriers, bool sum_after,
                       const TpFootprintRule& rule, TpStepChainRecord& rec) {
    std::vector<TpSegPart> parts(1u);
    for (const auto& b : barriers) {
        if ((b.eng_mask & 4u) != 0u) {
            rec.ok  = false;
            rec.why = "a DMA group";
        }
        std::vector<scc::StepListOp> group;
        if (detail_tp_step_chain::group_ops(reg, b, rule, group, rec.unknown)) {
            if (!group.empty()) parts.back().piece.groups.push_back(std::move(group));
            continue;
        }
        TpSegPart raw{};
        raw.raw     = true;
        raw.raw_ops = b.ops;
        raw.raw_mask = b.eng_mask;
        parts.push_back(std::move(raw));
        parts.emplace_back();
    }
    parts.back().piece.sum_after = sum_after;
    rec.segs.push_back(std::move(parts));
}

// A run of chains, a plan segment the host runs (attention plan, matrix MoE), or a raw group the host submits.
struct TpStepChainItem {
    uint32_t first_chain = 0u;
    uint32_t n_chains    = 0u;
    int32_t  host_seg    = -1;
    int32_t  raw         = -1;     // index into TpStepChain::raw
    bool     ordered     = false;  // goes on the ordered queue with no drain (value 3)
};

struct TpRawGroup {
    std::vector<const ::ge::PreparedLaunch*> ops;
    uint8_t                                  eng_mask = 0u;
    std::vector<uint8_t>                     pkt;
    uint32_t                                 barriers = 0u;
    bool                                     ordered  = false;  // pkt is an ordered compute0 group (value 3)
};

// The staged chains of one step plan (owned by the plan; the arena holds their host images, and the backend's
// HBM staged images go back when it goes).
struct TpStepChain {
    TpStepChain() = default;
    TpStepChain(const TpStepChain&)            = delete;
    TpStepChain& operator=(const TpStepChain&) = delete;
    ~TpStepChain() {
        if (backend == nullptr) return;
        for (auto& c : chains) scc::release_hbm_images(*backend, c.chain);
    }

    ::banz::core::HostEcbArena       arena;
    const scc::ChainBackend*         backend = nullptr;
    std::vector<scc::StepListStaged> chains;
    std::vector<TpRawGroup>          raw;
    std::vector<TpStepChainItem>     items;
    uint64_t                         use_step = 0u;  // the chain pool budget's step of its last run
    uint32_t                         sums     = 0u;
    uint32_t                         launches = 0u;
    uint32_t                         parts    = 1u;
    uint32_t                         unknown  = 0u;
    uint32_t                         host     = 0u;
    uint32_t                         ordered  = 0u;  // items on the ordered queue (no drain before them)
    uint32_t                         stops    = 1u;  // host waits a step as built: unordered host items plus the end
    uint32_t                         last_stops = 0u;  // host waits of the last run (a demoted plan adds one)
    bool                             ready    = false;
};

// Compiles one raw group into a command buffer packet (the runner's own segment compile).
using TpRawCompileFn = std::function<bool(TpRawGroup& g, std::string* err)>;

struct TpStepChainInputs {
    const TpStepChainRecord* rec      = nullptr;
    const std::vector<bool>* host_seg = nullptr;  // per plan segment: true for an attention plan or matrix MoE step
    const std::vector<bool>* ordered_seg = nullptr;  // value 3: per plan segment, a host step with fixed bytes
    bool                     ordered_raw = false;    // value 3: raw groups compile as ordered compute0 groups
    scc::SumChainPlan        plan{};
    const scc::SumChainCard* card     = nullptr;
    scc::StepListOptions     opts{};
    const scc::ChainBackend* backend  = nullptr;
    ::ge::ChainBuildOptions  chain_opts{};
    uint32_t                 world    = 1u;
    TpRawCompileFn           compile_raw;
};

namespace detail_tp_step_chain {

inline bool add_run(std::vector<scc::StepListPiece>& run, const TpStepChainInputs& in, TpStepChain& out,
                    std::string* err) {
    if (run.empty()) return true;
    std::vector<scc::StepListChain>  built;
    std::vector<scc::StepListStaged> staged;
    if (!scc::build_step_list_chains(run, in.plan, *in.card, in.opts, built, err) ||
        !scc::stage_step_list_chains(built, *in.backend, out.arena, in.chain_opts, in.world, staged, err)) {
        return false;
    }
    TpStepChainItem item{};
    item.first_chain = static_cast<uint32_t>(out.chains.size());
    item.n_chains    = static_cast<uint32_t>(staged.size());
    for (const auto& c : built) {
        out.sums += c.sums;
        out.launches += c.launches;
    }
    for (auto& s : staged) out.chains.push_back(std::move(s));
    out.items.push_back(item);
    run.clear();
    return true;
}

inline bool add_raw(const TpSegPart& part, const TpStepChainInputs& in, TpStepChain& out, std::string* err) {
    TpRawGroup g{};
    g.ops      = part.raw_ops;
    g.eng_mask = part.raw_mask;
    g.ordered  = in.ordered_raw;
    if (!in.compile_raw || !in.compile_raw(g, err)) {
        if (err != nullptr && err->empty()) *err = "tp step chain: a raw group did not compile";
        return false;
    }
    TpStepChainItem item{};
    item.raw     = static_cast<int32_t>(out.raw.size());
    item.ordered = g.ordered;
    out.raw.push_back(std::move(g));
    out.items.push_back(item);
    return true;
}

// One recorded segment into the run, raw parts as host steps; the step's last segment does not sum.
inline bool add_segment(const std::vector<TpSegPart>& parts, bool last, std::vector<scc::StepListPiece>& run,
                        const TpStepChainInputs& in, TpStepChain& out, std::string* err) {
    for (size_t i = 0u; i < parts.size(); ++i) {
        if (parts[i].raw) {
            if (!add_run(run, in, out, err) || !add_raw(parts[i], in, out, err)) return false;
            continue;
        }
        run.push_back(parts[i].piece);
        if (last && i + 1u == parts.size()) run.back().sum_after = false;
        if (run.back().groups.empty() && !run.back().sum_after) run.pop_back();
    }
    return true;
}

// Host steps, ordered items and the host waits a step as built (each unordered host item plus the end).
inline void count_items(TpStepChain& out) noexcept {
    out.host    = 0u;
    out.ordered = 0u;
    out.stops   = 1u;
    for (const auto& it : out.items) {
        out.host += (it.host_seg >= 0) ? 1u : 0u;
        if (it.host_seg < 0 && it.raw < 0) continue;
        out.ordered += it.ordered ? 1u : 0u;
        out.stops += it.ordered ? 0u : 1u;
    }
}

}  // namespace detail_tp_step_chain

// Builds and stages the chains of a step plan: consecutive recorded segments become one run of chains; each plan
// host segment and each raw group is a host step between runs.
inline bool build_tp_step_chain(const TpStepChainInputs& in, TpStepChain& out, std::string* err) {
    if (in.rec == nullptr || in.host_seg == nullptr || in.card == nullptr || in.backend == nullptr) {
        if (err != nullptr) *err = "tp step chain: missing inputs";
        return false;
    }
    out.backend = in.backend;
    if (!in.rec->ok) {
        if (err != nullptr) *err = "tp step chain: " + in.rec->why;
        return false;
    }
    const auto& hs     = *in.host_seg;
    size_t      normal = 0u;
    for (bool h : hs) normal += h ? 0u : 1u;
    if (normal != in.rec->segs.size()) {
        if (err != nullptr) *err = "tp step chain: recorded segments differ from the plan's";
        return false;
    }
    std::vector<scc::StepListPiece> run;
    size_t                          next = 0u;
    for (size_t s = 0u; s < hs.size(); ++s) {
        if (!hs[s]) {
            if (!detail_tp_step_chain::add_segment(in.rec->segs[next++], s + 1u == hs.size(), run, in, out, err)) {
                return false;
            }
            continue;
        }
        if (!detail_tp_step_chain::add_run(run, in, out, err)) return false;
        const bool ordered = in.ordered_seg != nullptr && s < in.ordered_seg->size() && (*in.ordered_seg)[s];
        out.items.push_back(TpStepChainItem{0u, 0u, static_cast<int32_t>(s), -1, ordered});
    }
    if (!detail_tp_step_chain::add_run(run, in, out, err)) return false;
    detail_tp_step_chain::count_items(out);
    out.parts   = (out.sums > 0u) ? scc::step_list_sum_parts(in.plan.sum_elems, in.plan.max_sum_bytes) : 1u;
    out.unknown = in.rec->unknown;
    out.ready   = true;
    return true;
}

// A run of `tc` in the budget's current step: the budget keeps it while that step runs.
inline void stamp_tp_step_chain(TpStepChain& tc, const ::banz::core::ChainPoolBudget* budget) noexcept {
    tc.use_step = budget != nullptr ? budget->step() : 0u;
}

// Ties the step chains of a plan map (key -> a plan with `step_chain`) to the card's chain pool budget: a chain last
// run in an earlier step is idle; the budget drops the least recently used idle ones when the pool fills (after the card
// finished every launch before the current step). `on_drop(key, chain)` runs before the chain goes; the plan keeps
// today's path until its chain is built again. No-op without a budget.
template <typename Map, typename OnDrop>
void tie_tp_step_chains(::banz::core::ChainHolderLink& link, const std::shared_ptr<::banz::core::ChainPoolBudget>& budget,
                        Map& plans, OnDrop on_drop) {
    if (budget == nullptr || link.attached_to(budget.get())) return;
    link.attach(
        budget,
        [&plans](uint64_t before, std::vector<::banz::core::IdleChain>& out) {
            for (const auto& [key, plan] : plans) {
                if (plan.step_chain && plan.step_chain->use_step < before) {
                    out.push_back(::banz::core::IdleChain{plan.step_chain->use_step, key, nullptr, nullptr});
                }
            }
        },
        [&plans, on_drop](uint64_t key) {
            const auto it = plans.find(key);
            if (it == plans.end() || !it->second.step_chain) return false;
            on_drop(key, *it->second.step_chain);
            it->second.step_chain.reset();
            return true;
        });
}

namespace detail_tp_step_chain {

// A failed drain: the peers stop (abort_collective_fn) and the error names the item, the last chain launched, its
// sum parts and their ring slots.
inline bool drain_or_abort(TpStepChain& tc, const scc::SumChainCard& card, scc::StepWalk& w, size_t item, uint32_t chain,
                           std::string* err) {
    std::string why;
    if (w.wait(&why)) return true;
    std::string text = "tp step chain: drain failed after item " + std::to_string(item) + ", chain " +
                       std::to_string(chain);
    if (chain < tc.chains.size()) {
        const auto& banks = tc.chains[chain].last_banks;
        text += ", sum parts " + std::to_string(banks.size()) + ", ring slots";
        for (uint32_t bank : banks) text += " " + std::to_string(bank);
    }
    text += ": " + why;
    if (card.abort_collective_fn) card.abort_collective_fn(text);
    if (err != nullptr) *err = text;
    return false;
}

// The packets of an ordered item on the queue with no host wait. A refused submit waits for what is in flight and
// stops the peers; the error names the item.
inline bool submit_ordered(const std::vector<uint8_t>* pkts, size_t n, const scc::SumChainCard& card,
                           scc::StepWalk& w, size_t item, std::string* err) {
    for (size_t k = 0u; k < n; ++k) {
        std::string why;
        if (w.launch_ordered(pkts[k], &why)) continue;
        w.give_up();
        const std::string text = "tp step chain: ordered submit refused at item " + std::to_string(item) + ": " + why;
        if (card.abort_collective_fn) card.abort_collective_fn(text);
        if (err != nullptr) *err = text;
        return false;
    }
    return true;
}

// The last item and chain launched (a drain's error names them).
struct RunAt {
    size_t   last_item  = 0u;
    uint32_t last_chain = static_cast<uint32_t>(-1);
};

// One host item: an ordered one's packets on the queue (ordered_pkts nullptr: not ready, it runs as a host step),
// else a drain and the host call.
template <typename HostStep, typename RunRaw, typename OrderedPkts>
bool host_item(TpStepChain& tc, size_t i, const scc::SumChainCard& card, scc::StepWalk& w, HostStep& host_step, RunRaw& run_raw, OrderedPkts& ordered_pkts, const RunAt& at,
               std::string* err) {
    const TpStepChainItem& item = tc.items[i];
    if (item.ordered && item.raw >= 0) {
        return submit_ordered(&tc.raw[size_t(item.raw)].pkt, 1u, card, w, i, err);
    }
    const std::vector<std::vector<uint8_t>>* pkts =
        (item.ordered && item.host_seg >= 0) ? ordered_pkts(size_t(item.host_seg)) : nullptr;
    if (pkts != nullptr) return submit_ordered(pkts->data(), pkts->size(), card, w, i, err);
    ++tc.last_stops;
    if (!drain_or_abort(tc, card, w, at.last_item, at.last_chain, err)) return false;
    return (item.host_seg >= 0) ? host_step(size_t(item.host_seg)) : run_raw(tc.raw[size_t(item.raw)]);
}

}  // namespace detail_tp_step_chain

// Runs one step: each run's chains in order (sends staged, patched, launched); an ordered item's packets (a raw group's
// own, or `ordered_pkts(seg)` for a host step; nullptr there: not ready, the host step runs) go on the queue with no
// drain; before any other host step (`host_step(seg)`) or raw group (`run_raw(group)`) the queue drains; one drain at
// the end (it waits for the ordered targets too). A failed drain or ordered submit stops the peers.
template <typename HostStep, typename RunRaw, typename OrderedPkts>
bool run_tp_step_chain(TpStepChain& tc, const scc::SumChainCard& card, scc::ChainQueue& q, const scc::ChainBackend& b,
                       double timeout_ms, HostStep&& host_step, RunRaw&& run_raw, OrderedPkts&& ordered_pkts,
                       std::string* err) {
    detail_tp_step_chain::RunAt at{};
    scc::StepWalkRules          rules{};
    rules.timeout_ms = timeout_ms;
    scc::StepWalk w(b, q, rules);
    tc.last_stops = 0u;
    for (size_t i = 0u; i < tc.items.size(); ++i) {
        const auto& item = tc.items[i];
        if (item.host_seg >= 0 || item.raw >= 0) {
            if (!detail_tp_step_chain::host_item(tc, i, card, w, host_step, run_raw, ordered_pkts, at, err)) {
                return false;
            }
            continue;
        }
        if (item.n_chains == 0u) continue;
        if (!scc::launch_step_list_chains(&tc.chains[item.first_chain], item.n_chains, card, w, err)) {
            w.give_up();
            return false;
        }
        at = detail_tp_step_chain::RunAt{i, item.first_chain + item.n_chains - 1u};
    }
    ++tc.last_stops;
    return detail_tp_step_chain::drain_or_abort(tc, card, w, at.last_item, at.last_chain, err);
}

// The q4chain form (values 1 and 2): no host step has ordered packets.
template <typename HostStep, typename RunRaw>
bool run_tp_step_chain(TpStepChain& tc, const scc::SumChainCard& card, scc::ChainQueue& q, const scc::ChainBackend& b,
                       double timeout_ms, HostStep&& host_step, RunRaw&& run_raw, std::string* err) {
    return run_tp_step_chain(tc, card, q, b, timeout_ms, std::forward<HostStep>(host_step),
                             std::forward<RunRaw>(run_raw),
                             [](size_t) -> const std::vector<std::vector<uint8_t>>* { return nullptr; }, err);
}

}  // namespace banz_qwen4_tp
