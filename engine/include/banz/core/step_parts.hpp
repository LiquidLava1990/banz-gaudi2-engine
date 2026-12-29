// Parts in the step loop (WP-S, forge/NEW_MODEL_PLAN.md I.2). StepExecutor::install_parts checks a PartsSelection
// once (InstalledParts::make); each live step then turns the parts into StepOpHooks over that step's plan
// (InstalledParts::compose). A part's chain ops stand in at the first record of each run it claims (PartClaim) and
// the run's other records add none. A part that refuses a run leaves it to the general path and counts one fallback
// (note_fallback, site = the part's name). Records a part holds are never skipped or replaced by the caller's hooks;
// a record the caller's expand or replace hook also claims ends the step naming the part. Every rank's executor
// shares a registered part, so each refuse and build holds the part's use_lock. A part's build is a function of its
// StepShape and what it was installed with: under a bind key the chain kept for the step's plan launches unchecked,
// without one the ops it built are in the segment signature. A per record claim makes each record a run whose shape
// carries the record and the group before it, and its build may add no op (the record absorbed into another op).
// Header only: compiled into step_executor.cpp (no CMake line of its own) and the host tests.
#pragma once

#include "banz/core/parts_registry.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core {

inline bool parts_fail(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
    return false;
}

// A record's op name up to its first '/' ("dsv4_moe_up/t3" is "dsv4_moe_up").
inline std::string_view record_base_name(const std::string& op_name) noexcept {
    return std::string_view(op_name).substr(0u, op_name.find('/'));
}

inline bool claims_record(const PartClaim& claim, const OpDispatchRecord& rec) {
    if (claim.whole_step) {
        return true;
    }
    if (rec.layer_idx < claim.layer_begin || rec.layer_idx >= claim.layer_end) {
        return false;
    }
    const std::string_view base = record_base_name(rec.op_name);
    return std::any_of(claim.op_names.begin(), claim.op_names.end(),
                       [base](const std::string& n) { return n == base; }) &&
           (!claim.select || claim.select(rec));
}

// The op name two claims share in a layer they share ("the whole step" beside a whole step claim), empty when
// they share none.
inline std::string shared_claim(const PartClaim& a, const PartClaim& b) {
    if (a.whole_step || b.whole_step) {
        return "the whole step";
    }
    if (a.layer_end <= b.layer_begin || b.layer_end <= a.layer_begin) {
        return {};
    }
    for (const std::string& n : a.op_names) {
        if (std::find(b.op_names.begin(), b.op_names.end(), n) != b.op_names.end()) {
            return n;
        }
    }
    return {};
}

inline std::string layouts_text(const std::vector<LayoutKey>& keys) {
    std::string out;
    for (const LayoutKey& k : keys) {
        out += (out.empty() ? "" : ", ") + layout_name(k);
    }
    return out;
}

// One step's runs over its plan: the run of each plan record (-1: the general path), whether it heads its run, and
// what each run builds. Read through the hooks while the step runs; the plan is read in place, so a record is found
// by its address.
struct PartsStepTable {
    struct Run {
        ChainPart*            part = nullptr;
        const std::string*    name = nullptr;
        StepShape             shape;
        bool                  has_options = false;  // the part sets its chain's build options
        ::ge::ChainBuildOptions options{};
        bool                  may_absorb  = false;  // a per record run: its build may add no op
    };

    const OpDispatchRecord* first = nullptr;
    size_t                  count = 0u;
    std::vector<int32_t>    run_of;
    std::vector<uint8_t>    heads;
    std::vector<size_t>     next_held;  // the plan position of the next record a run holds, at or after each one
    std::vector<Run>        runs;

    // The plan position of `rec`, `count` when it is not a record of this plan.
    size_t position(const OpDispatchRecord& rec) const noexcept {
        const std::less<const OpDispatchRecord*> before;
        if (first == nullptr || before(&rec, first) || !before(&rec, first + count)) {
            return count;
        }
        return static_cast<size_t>(&rec - first);
    }
    bool held(const OpDispatchRecord& rec) const noexcept {
        const size_t pos = position(rec);
        return pos < count && run_of[pos] >= 0;
    }
    // The build options of the chain whose first record is `rec`, when the run holding it sets them.
    bool chain_options(const OpDispatchRecord& rec, ::ge::ChainBuildOptions& opts) const noexcept {
        const size_t pos = position(rec);
        if (pos >= count || run_of[pos] < 0 || !runs[static_cast<size_t>(run_of[pos])].has_options) {
            return false;
        }
        opts = runs[static_cast<size_t>(run_of[pos])].options;
        return true;
    }
    // A caller's skip block from `rec`, cut at the first record a run holds.
    uint32_t block_before_held(const OpDispatchRecord& rec, uint32_t len) const noexcept {
        const size_t pos = position(rec);
        return pos < count ? static_cast<uint32_t>(std::min<size_t>(len, next_held[pos] - pos)) : len;
    }
    // The run's chain ops at its head record (built with the group of the op before it), each mixed into the segment
    // signature `sig` (a kept chain is reused only while the part builds the same ops); none at its other records.
    // A per record run may build none: its record is absorbed into an op of another.
    bool expand(const OpDispatchRecord& rec, uint8_t prev_group, std::vector<::ge::ChainOpSpec>& out,
                uint64_t& sig, uint8_t& last_group, std::string* err) const {
        const size_t pos = position(rec);
        last_group       = prev_group;
        if (heads[pos] == 0u) {
            return true;
        }
        const Run&                     run   = runs[static_cast<size_t>(run_of[pos])];
        StepShape                      shape = run.shape;
        std::vector<::ge::ChainOpSpec> ops;
        std::string                    why;
        bool                           built = false;
        shape.prev_group                     = prev_group;
        {
            const std::lock_guard<std::mutex> lock(run.part->use_lock());  // other ranks share the part
            built = run.part->build(shape, ops, &why);
        }
        if (!built) {
            return parts_fail(err, "part " + *run.name + " failed at " + rec.op_name + ": " + why);
        }
        if (ops.empty()) {
            return run.may_absorb || parts_fail(err, "part " + *run.name + " built no chain ops for " + rec.op_name);
        }
        for (const ::ge::ChainOpSpec& op : ops) {
            mix_chain_op_signature(sig, op);
        }
        out.insert(out.end(), ops.begin(), ops.end());
        last_group = ops.back().engine_group;
        return true;
    }
};

// The caller's hooks with the table's runs in place of the records they hold.
inline void wrap_part_hooks(const std::shared_ptr<const PartsStepTable>& t, const StepOpHooks& base,
                            StepOpHooks& out) {
    out             = base;
    out.expand_pred = [t, pred = base.expand_pred](const OpDispatchRecord& rec) {
        return t->held(rec) || (pred && pred(rec));
    };
    out.expand_fn = [t, fn = base.expand_fn](const OpDispatchRecord& rec, uint8_t prev_group,
                                             std::vector<::ge::MmeDescriptorTemplate>& tmpls,
                                             std::vector<::ge::ChainOpSpec>& ops, uint64_t& sig, uint8_t& last,
                                             std::string* err) {
        if (t->held(rec)) {
            return t->expand(rec, prev_group, ops, sig, last, err);
        }
        return fn ? fn(rec, prev_group, tmpls, ops, sig, last, err)
                  : parts_fail(err, "no expand hook for " + rec.op_name);
    };
    out.chain_options_fn = [t, fn = base.chain_options_fn](const OpDispatchRecord& rec,
                                                           ::ge::ChainBuildOptions& opts) {
        return t->chain_options(rec, opts) || (!t->held(rec) && fn && fn(rec, opts));
    };
    if (base.replace_pred) {
        out.replace_pred = [t, pred = base.replace_pred](const OpDispatchRecord& rec) {
            return !t->held(rec) && pred(rec);
        };
    }
    if (base.replace_fn) {
        out.replace_fn = [t, fn = base.replace_fn](const OpDispatchRecord& rec, std::string* err) {
            return t->held(rec) ? parts_fail(err, rec.op_name + " is held by a part: parts need chained launches")
                                : fn(rec, err);
        };
    }
    if (base.skip) {
        out.skip = [t, fn = base.skip](const OpDispatchRecord& rec) { return !t->held(rec) && fn(rec); };
    }
    if (base.block) {
        out.block = [t, fn = base.block](const OpDispatchRecord& rec) -> uint32_t {
            return t->held(rec) ? 0u : t->block_before_held(rec, fn(rec));
        };
    }
}

// The parts StepExecutor::install_parts keeps: checked once, then composed over each step's plan.
class InstalledParts {
public:
    // `selection` for `rank`: the layout valid, every part registered under its own name and selected once, each
    // claiming records, no two claiming one record, each serving the layout. nullptr with the reason naming the part.
    static std::shared_ptr<const InstalledParts> make(const PartsSelection& selection, uint32_t rank,
                                                      std::string* err) {
        auto made = std::shared_ptr<InstalledParts>(new InstalledParts());
        std::string why;
        if (!make_layout(selection.layout, rank, made->layout_, &why)) {
            parts_fail(err, "parts of " + selection.family + ": " + why);
            return nullptr;
        }
        for (const SelectedPart& s : selection.parts) {
            if (!check_selected(selection, s, err) || !made->check_unique(selection.family, s, err)) {
                return nullptr;
            }
            made->parts_.push_back({s.name, s.part, s.claim, s.part->bounds()});
        }
        return made;
    }

    const CardLayout& layout() const noexcept { return layout_; }
    size_t            size() const noexcept { return parts_.size(); }

    // `out` = `base` with the runs the parts take over `plan` (the step's records, read in place while it runs);
    // `running` (when given) the name of the first part that runs, empty when none does. false with the reason
    // naming the part: a part that claims no record of the plan, or a record the caller's expand or replace hook
    // claims too.
    bool compose(const StepShape& shape, const std::vector<OpDispatchRecord>& plan, const StepOpHooks& base,
                 StepOpHooks& out, std::string* err, std::string* running = nullptr) const {
        auto t   = std::make_shared<PartsStepTable>();
        t->first = plan.data();
        t->count = plan.size();
        t->run_of.assign(plan.size(), -1);
        t->heads.assign(plan.size(), 0u);
        for (const Held& p : parts_) {
            if (!mark_runs(p, shape, plan, base, *t, err)) {
                return false;
            }
        }
        if (running != nullptr) {
            *running = t->runs.empty() ? std::string() : *t->runs.front().name;
        }
        if (t->runs.empty()) {
            out = base;  // every run refused: the general path, exactly as with no parts
            return true;
        }
        t->next_held.assign(plan.size() + 1u, plan.size());
        for (size_t i = plan.size(); i-- > 0u;) {
            t->next_held[i] = t->run_of[i] >= 0 ? i : t->next_held[i + 1u];
        }
        wrap_part_hooks(t, base, out);
        return true;
    }

private:
    struct Held {
        std::string name;
        ChainPart*  part = nullptr;
        PartClaim   claim;
        PartBounds  bounds;
    };

    InstalledParts() = default;

    static bool check_selected(const PartsSelection& sel, const SelectedPart& s, std::string* err) {
        const std::string who = "part " + s.name + " of " + sel.family;
        if (s.name.empty()) {
            return parts_fail(err, "a part of " + sel.family + " is selected with no name");
        }
        if (s.part == nullptr) {
            return parts_fail(err, who + " is not registered");
        }
        if (s.part->name() != s.name) {
            return parts_fail(err, who + " is registered as " + std::string(s.part->name()));
        }
        if (!s.claim.whole_step && (s.claim.layer_end <= s.claim.layer_begin || s.claim.op_names.empty())) {
            return parts_fail(err, who + " claims no records (layers " + std::to_string(s.claim.layer_begin) +
                                       " to " + std::to_string(s.claim.layer_end) + ", " +
                                       std::to_string(s.claim.op_names.size()) + " op names)");
        }
        if (s.claim.whole_step && (s.claim.per_record || s.claim.select)) {
            return parts_fail(err, who + " claims the whole step and selects records: a whole step takes them all");
        }
        if (::ge::ChainBuildOptions probe{}; !s.claim.whole_step && s.part->chain_options(probe)) {
            return parts_fail(err, who + " sets its chain's build options, so it must claim the whole step");
        }
        const PartBounds b = s.part->bounds();
        if (!b.layouts.empty() && std::find(b.layouts.begin(), b.layouts.end(), sel.layout) == b.layouts.end()) {
            return parts_fail(err, who + " does not serve " + layout_name(sel.layout) + " (it serves " +
                                       layouts_text(b.layouts) + ")");
        }
        return true;
    }

    bool check_unique(const std::string& family, const SelectedPart& s, std::string* err) const {
        for (const Held& h : parts_) {
            if (h.name == s.name || h.part == s.part) {
                return parts_fail(err, "part " + s.name + " of " + family + " is selected twice");
            }
            const std::string op = shared_claim(h.claim, s.claim);
            if (!op.empty()) {
                return parts_fail(err, "parts " + h.name + " and " + s.name + " of " + family + " both claim " + op);
            }
        }
        return true;
    }

    static Refusal refusal_of(const Held& p, const StepShape& shape) {
        if (p.bounds.max_rows != 0u && shape.rows > p.bounds.max_rows) {
            return {std::to_string(shape.rows) + " rows are past its limit of " + std::to_string(p.bounds.max_rows)};
        }
        const std::lock_guard<std::mutex> lock(p.part->use_lock());  // other ranks share the part
        return p.part->refuse(shape);
    }

    static bool hand_hook_claims(const StepOpHooks& base, const OpDispatchRecord& rec) {
        return (base.expand_pred && base.expand_pred(rec)) || (base.replace_pred && base.replace_pred(rec));
    }

    // Opens the run that starts at `rec`: the part's own if it takes the run's shape, else -1 and one fallback.
    static int32_t open_run(const Held& p, const StepShape& shape, const OpDispatchRecord& rec, PartsStepTable& t) {
        StepShape run_shape = shape;
        const bool one_layer = (p.claim.per_layer || p.claim.per_record) && !p.claim.whole_step;
        run_shape.layer      = one_layer ? rec.layer_idx : -1;
        run_shape.record     = p.claim.per_record ? &rec : nullptr;
        const Refusal r      = refusal_of(p, run_shape);
        if (!r.empty()) {
            note_fallback(p.name.c_str(), "part " + p.name + " refuses the run at " + rec.op_name + " (layer " +
                                              std::to_string(rec.layer_idx) + "): " + r.reason);
            return -1;
        }
        PartsStepTable::Run run{p.part, &p.name, run_shape};
        run.has_options = p.part->chain_options(run.options);
        run.may_absorb  = p.claim.per_record;
        t.runs.push_back(run);
        return static_cast<int32_t>(t.runs.size() - 1u);
    }

    static bool mark_runs(const Held& p, const StepShape& shape, const std::vector<OpDispatchRecord>& plan,
                          const StepOpHooks& base, PartsStepTable& t, std::string* err) {
        int32_t run = -1, run_layer = 0;
        bool    in_run = false;
        size_t  claimed = 0u;
        for (size_t i = 0; i < plan.size(); ++i) {
            const OpDispatchRecord& rec = plan[i];
            if (!claims_record(p.claim, rec)) {
                in_run = false;
                continue;
            }
            if (hand_hook_claims(base, rec)) {
                return parts_fail(err, rec.op_name + " (layer " + std::to_string(rec.layer_idx) +
                                           ") is claimed by part " + p.name + " and by a hand hook");
            }
            const bool new_layer = p.claim.per_layer && !p.claim.whole_step && rec.layer_idx != run_layer;
            const bool head      = !in_run || new_layer || p.claim.per_record;
            if (head) {
                run       = open_run(p, shape, rec, t);
                run_layer = rec.layer_idx;
                in_run    = true;
            }
            ++claimed;
            t.run_of[i] = run;
            t.heads[i]  = (head && run >= 0) ? 1u : 0u;
        }
        if (claimed == 0u) {
            return parts_fail(err, "part " + p.name + " claims no record of this step's plan");
        }
        return true;
    }

    CardLayout        layout_{};
    std::vector<Held> parts_;
};

}  // namespace banz::core
