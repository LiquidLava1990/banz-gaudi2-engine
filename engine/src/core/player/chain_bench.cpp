// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/chain_bench.hpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"

#include <algorithm>
#include <chrono>

namespace banz::core::player {
namespace {

constexpr uint8_t kPattern = 0x5Au;

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "chain bench: " + why;
    return false;
}

bool meet(uint64_t a, uint64_t b, uint64_t lo, uint64_t hi) noexcept { return a < hi && lo < b; }

// "plain": every launch waits for all before it. Launches with named signals keep them.
void one_by_one(std::vector<ge::ChainOpSpec>& ops) {
    for (ge::ChainOpSpec& op : ops) {
        op.wait_before  = ge::ChainBarrierMode::kWaitAll;
        op.signal_after = true;
        op.flags &= static_cast<uint8_t>(~ge::kChainOpSameGroupAsPrev);
    }
}

bool alike(const std::vector<ge::ChainOpSpec>& a, const std::vector<ge::ChainOpSpec>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const ge::ChainOpSpec& x, const ge::ChainOpSpec& y) {
        return x.wait_before == y.wait_before && x.signal_after == y.signal_after && x.flags == y.flags;
    });
}

// Options of a "stream" variant; false when they are today's.
bool stream_of(const std::string& what, ge::ChainBuildOptions& o) {
    bool& field = what == "whole" ? o.enable_qman_delta_compaction : what == "b2b" ? o.enable_mme_b2b_no_eb : o.rotate_single_box_tpc;
    const bool want = what == "b2b", changes = field != want;
    field = want;
    return changes;
}

}  // namespace

ChainBench::~ChainBench() {
    port_.free_prepared_chain(base_);
    port_.free_prepared_chain(trial_);
}

void ChainBench::note(const chain::StepListRange& r, bool reads, bool writes) {
    if (r.hi <= r.lo) return;
    const bool own = std::any_of(spans_.begin(), spans_.end(), [&](const Span& s) { return s.lo <= r.lo && r.hi <= s.hi; });
    if (reads && !own) old_.push_back({r.lo, r.hi, false});
    if (writes) spans_.push_back({r.lo, r.hi, false});
}

bool ChainBench::spans_of(const HeldChain& chain, std::string* err) {
    old_.clear(), spans_.clear();
    for (const ge::ChainOpSpec& op : chain.ops) {
        if (op.engine_group != ge::kScalGroupTpc) {
            const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
            if (!f.unknown.empty()) return fail(err, "a matrix launch does not tell what it touches");
            for (const auto& s : f.reads) note({s.lo, s.hi}, true, false);
            for (const auto& s : f.writes) note({s.lo, s.hi}, false, true);
            continue;
        }
        const auto how = written_.find(op.tpc.kernel_text_hbm_va);
        std::vector<chain::StepListRange> late;  // reads first: a launch may write over what it reads
        for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
            chain::StepListRange r;
            if (!ge::chain_record::tpc_tensor_span(op.tpc.tensors[i], r.lo, r.hi)) return fail(err, "a tensor does not tell its memory");
            const bool known = how != written_.end() && i < how->second.size();
            if (known && how->second[i]) late.push_back(r);
            else note(r, true, !known);
        }
        for (const auto& r : late) note(r, false, true);
    }
    return settle(err);
}

// The written ranges in order and joined; fresh where nothing of the chain read the old bytes.
bool ChainBench::settle(std::string* err) {
    std::sort(spans_.begin(), spans_.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    std::vector<Span> joined;
    uint64_t          bytes = 0u;
    for (const Span& s : spans_) {
        if (!joined.empty() && s.lo <= joined.back().hi) joined.back().hi = std::max(joined.back().hi, s.hi);
        else joined.push_back(s);
    }
    for (Span& s : joined) {
        bytes += s.hi - s.lo;
        s.fresh = std::none_of(old_.begin(), old_.end(), [&](const Span& o) { return meet(o.lo, o.hi, s.lo, s.hi); });
    }
    spans_ = std::move(joined);
    if (spans_.empty()) return fail(err, "it writes nothing");
    return bytes <= kMostBytes || fail(err, "it may write " + std::to_string(bytes >> 20u) + " MiB, too much to compare");
}

bool ChainBench::outputs(Outputs& out, std::string* err) {
    out = Outputs{};
    if (!memory_.read) return true;  // no card: nothing to hold
    for (const Span& s : spans_) {
        const size_t at = out.memory.size();
        out.memory.resize(at + (s.hi - s.lo));
        if (!memory_.read(s.lo, out.memory.data() + at, s.hi - s.lo, err)) return false;
    }
    return true;
}

bool ChainBench::put_back(std::string* err) {
    if (!memory_.write) return true;
    std::vector<uint8_t> pattern;
    size_t               at = 0u;
    for (const Span& s : spans_) {
        const uint64_t bytes = s.hi - s.lo;
        if (s.fresh) pattern.assign(bytes, kPattern);
        if (!memory_.write(s.lo, s.fresh ? pattern.data() : before_.data() + at, bytes, err)) return false;
        at += bytes;
    }
    return true;
}

bool ChainBench::take(const HeldChain& chain, LargestBoxes& largest, std::string* err) {
    chain_ = nullptr;
    port_.free_prepared_chain(base_);
    if (!chain.refused.empty()) return fail(err, chain.refused);
    Outputs held;
    double  ms = 0.0;
    if (!spans_of(chain, err) || !outputs(held, err)) return false;
    before_ = std::move(held.memory);
    chain_  = &chain;
    chain::StepListPiece all;
    for (const ge::ChainOpSpec& op : chain.ops) {
        chain::StepListOp one;
        one.op = op;
        all.groups.push_back({std::move(one)});
    }
    facts_ = Facts{};
    note_boxes({all}, kernels_, largest);
    read_facts({all}, kernels_, largest, facts_);
    facts_.products.clear();  // cuts, tiles and moves are made where a step is recorded, not on a finished chain
    facts_.whole_step = false;
    return port_.prepare_chain(chain.ops, base_, chain.opts, err) && put_back(err) && run(false, ms, err) && outputs(want_, err);
}

bool ChainBench::build(const Variant& v, std::string& illegal, std::string* err) {
    illegal.clear();
    if (chain_ == nullptr) return fail(err, "a variant before a chain");
    port_.free_prepared_chain(trial_);
    const auto on_chain = [&](const Variant* p) {
        return p->kind == Kind::kSame || LaunchEdit(*p, kernels_).any() || (v.kind != Kind::kStack && (p->kind == Kind::kStream || (p->kind == Kind::kOrder && p->what == "plain")));
    };
    const auto parts = parts_of(v);
    const bool here  = std::all_of(parts.begin(), parts.end(), on_chain);
    if (!here) return illegal = "not on a finished chain: it needs the recorded step", true;
    std::vector<ge::ChainOpSpec> ops;
    LaunchEdit                   edit(v, kernels_);
    for (ge::ChainOpSpec op : chain_->ops) {
        if (edit(op)) ops.push_back(op);
    }
    ge::ChainBuildOptions opts    = chain_->opts;
    bool                  changed = v.kind == Kind::kSame || edit.changed() > 0u;
    if (v.kind == Kind::kStream) changed = stream_of(v.what, opts) && (v.what != "b2b" || edit.changed() > 1u);
    if (v.kind == Kind::kOrder) one_by_one(ops), changed = !alike(ops, chain_->ops);
    if (!changed) return illegal = "changes nothing in this chain", true;
    if (ops.empty()) return illegal = "no launch is left", true;
    std::string why;
    if (!port_.prepare_chain(ops, trial_, opts, &why)) illegal = why.empty() ? "its chain does not build" : why;
    return true;
}

bool ChainBench::run(bool trial, double& ms, std::string* err) {
    const auto from = std::chrono::steady_clock::now();
    if (!port_.launch_chain_sync(trial ? trial_ : base_, nullptr, err)) return false;
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    return true;
}

Bench ChainBench::bench() {
    Bench b;
    b.build   = [this](const Variant& v, std::string& illegal, std::string* err) { return build(v, illegal, err); };
    b.run     = [this](bool trial, double& ms, std::string* err) { return run(trial, ms, err); };
    b.dirty   = [this](std::string* err) { return put_back(err); };
    b.outputs = [this](Outputs& out, std::string* err) { return outputs(out, err); };
    return b;
}

}  // namespace banz::core::player
