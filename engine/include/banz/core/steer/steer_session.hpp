// Common core: optional steering in a model's session (BANZ_CORE_STEER, off by default; steer_hook.hpp has the rules
// and the launches). A session makes four calls, the same for every model and card count:
//   read_start     once at start, before a card opens: the settings, the refusals and the one [STEER] on or off line;
//   Chats::set     when a chat is seated: its "steer" field. Every row of the chat (prompt piece, decode row, draft
//                  row under check) takes this one value, so the draft's rows and the plain rows judge the same;
//   Card::open     once a card: the kernel, the tables' memory and their upload;
//   Card::begin    each step: the gate row of the step's rows (uploaded only when it differs from the last one) and
//                  the step's hooks with the steer ops in them. A step made of prepared chains calls send_rows
//                  instead: its chains hold the steering already (steer_stage, add_ops), and a step none of whose
//                  rows is steered runs the plain chains and sends nothing.
// Off, read_start leaves `plan` empty and the session makes none of the other calls: no byte of a step changes.
//
// Refused at start, never skipped later (session_refusal): a probe latch when a chat may have several rows a step
// (prompt pieces, drafts: the kernel keeps one latch a row group); a rule bound to the thinking state when the
// session has none a row; weight rules, which steering does not apply; and every path of the session that runs steps
// outside the step chain (ClosedPath), naming the switch that closes it.
#pragma once

#include "banz/core/steer/steer_chats.hpp"
#include "banz/core/steer/steer_hook.hpp"
#include "banz/core/steer/steer_stage.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::steer {

// A way this session can run rows that carries no steer op: refused at start while `on`; `fix` closes it.
struct ClosedPath {
    bool        on = false;
    std::string name;
    std::string fix;
};

struct SessionForm {
    bool                    one_row_a_chat = false;  // no step ever holds two rows of a chat
    bool                    row_thinking   = false;  // the session knows the thinking state of every row
    std::vector<ClosedPath> paths;
};

inline bool latches(const Rule& r) noexcept {
    return (r.k.flags & kFlagProbe) != 0u && (r.k.flags & kFlagRamp) == 0u;
}

// Why this session cannot run the plan exactly as written, or empty.
inline std::string session_refusal(const Plan& plan, const SessionForm& form) {
    if (plan.has_weight_rules()) return "the settings hold static_weights rules, which steering does not apply";
    for (const uint32_t l : plan.layers()) {
        for (const Rule& r : plan.rules(l)) {
            const std::string at = "layer " + std::to_string(l) + ": ";
            if (!form.one_row_a_chat && latches(r))
                return at + "a probe latch needs one row a chat a step, this session feeds prompt pieces and drafts; use a ramp";
            if (!form.row_thinking && r.scope != patch::RuleScope::Always)
                return at + "scope after_think or in_think needs the thinking state of each row, this session has none";
        }
    }
    std::string open;
    for (const ClosedPath& p : form.paths) {
        if (p.on) open += (open.empty() ? "" : "; ") + p.name + " runs steps without the steer ops, set " + p.fix;
    }
    return open;
}

struct Start {
    std::shared_ptr<const Plan> plan;  // empty: off
};

// The switch, read once: `line` is the start log's one line when on, empty when off. False with `err` when it is on and the
// settings, a vector or the session refuse it.
inline bool read_start(const std::string& path, const ModelShape& shape, const CardSplit& split,
                       const SessionForm& form, Start& out, std::string& line, std::string& err) {
    out.plan.reset();
    line.clear();
    if (path.empty()) return true;
    std::shared_ptr<const Plan> plan = Plan::load(path, shape, split, &err);
    if (plan != nullptr) {
        if (const std::string no = session_refusal(*plan, form); !no.empty()) {
            steer_fail(&err, path + ": " + no);
            plan.reset();
        }
    }
    if (plan == nullptr) {
        line.clear();
        err = "BANZ_CORE_STEER names " + path + ", which cannot steer (unset it to run without): " + err;
        return false;
    }
    line     = plan->proof_line();
    out.plan = std::move(plan);
    return true;
}

// The chat of each row group of a step, from the step's slots and positions as the card gets them: -1 for padding.
inline std::vector<int32_t> step_chats(const int32_t* slots, size_t n_slots, const int32_t* positions, size_t n_pos,
                                       uint32_t groups) {
    std::vector<int32_t> out(groups, -1);
    for (size_t g = 0; g < groups && g < n_slots && g < n_pos; ++g) out[g] = positions[g] >= 0 ? slots[g] : -1;
    return out;
}

struct CardPort {
    std::function<bool(uint64_t bytes, uint64_t& va, std::string* err)>                alloc;
    std::function<bool(uint64_t va, const void* data, uint64_t bytes, std::string* err)> put;
};

// One step as Card::begin takes it. `key` names the plan and arena the records and addresses belong to.
struct StepView {
    const std::vector<OpDispatchRecord>*     records = nullptr;
    uint64_t                                 key     = 0u;
    std::function<uint64_t(uint32_t layer)>  hidden_of;  // the layer's output rows [groups * hc_streams, hidden]
    std::vector<int32_t>                     chats;      // step_chats
};

class Card {
public:
    bool on() const noexcept { return plan_ != nullptr; }

    bool open(std::shared_ptr<const Plan> plan, part_launch::KernelRef kernel, uint32_t num_tpcs, CardPort port,
              std::string* err) {
        if (plan == nullptr) return true;
        if (!kernel.valid()) return steer_fail(err, std::string("kernel ") + kKernelName + " is not loaded");
        const uint64_t dirs = up256(plan->directions().size() * 2u), probes = up256(plan->probes().size() * 2u);
        const uint64_t rows = up256(uint64_t(plan->rule_count()) * plan->shape().max_groups * 4u);
        uint64_t va = 0u;
        if (!port.alloc(dirs + probes + 2u * rows, va, err)) return false;
        in_.kernel   = std::move(kernel);
        in_.num_tpcs = num_tpcs;
        in_.tables   = {va, probes > 0u ? va + dirs : 0u, va + dirs + probes, va + dirs + probes + rows};
        const std::vector<uint8_t> zeros(size_t(2u * rows), 0u);  // gates off, latches off
        if (!port.put(in_.tables.gates, zeros.data(), zeros.size(), err) ||
            !port.put(in_.tables.dirs, plan->directions().data(), plan->directions().size() * 2u, err) ||
            (probes > 0u && !port.put(in_.tables.probes, plan->probes().data(), plan->probes().size() * 2u, err)))
            return false;
        port_ = std::move(port);
        sent_.assign(plan->rule_count(), {});
        plan_ = std::move(plan);
        return true;
    }

    // `hooks` with the steer ops and the card's gates set for this step's rows.
    bool begin(const StepView& s, const Chats& chats, StepOpHooks& hooks, std::string* err) {
        if (!on()) return true;
        if (!send_gates(s.chats, chats, err)) return false;
        auto it = points_.find(s.key);
        if (it == points_.end()) {
            LeadPoints found;
            if (!lead_points(*plan_, *s.records, found, err)) return false;
            it = points_.emplace(s.key, std::make_shared<const LeadPoints>(std::move(found))).first;
        }
        StepInputs in   = in_;
        in.rows.groups  = uint32_t(s.chats.size());
        in.hidden_of    = s.hidden_of;
        StepOpHooks out;
        if (!install_leads(plan_, it->second, in, hooks, out, err)) return false;
        hooks = std::move(out);
        return true;
    }

    // For prepared chains: `any` = a row of the step (step_chats) belongs to a chat that is on, and then its gates
    // are on the card. None on: nothing is sent, the step runs its plain chains.
    bool send_rows(const std::vector<int32_t>& row_chats, const Chats& chats, bool& any, std::string* err) {
        any = on() && std::any_of(row_chats.begin(), row_chats.end(),
                                  [&chats](int32_t c) { return c >= 0 && chats.on(uint32_t(c)); });
        return !any || send_gates(row_chats, chats, err);
    }

    // The stage kernel's steered build, for chains that end a layer inside one launch (steer_stage.hpp).
    void set_stage_kernel(part_launch::KernelRef kernel) { stage_ = std::move(kernel); }

    bool steers(uint32_t layer) const noexcept { return on() && plan_->steers(layer); }

    // The plain stage launch that ends `layer`, steered; left alone with the reason when it cannot carry the rules.
    bool steer_stage(uint32_t layer, uint32_t groups, ::ge::TpcLaunchParams& stage, std::string* err) const {
        return !steers(layer) || steer::steer_stage(stage_, *plan_, in_.tables, layer, groups, stage, err);
    }

    // The steer launches of `layer` behind the ops already in a chain that ends the layer in a launch of its own.
    bool add_ops(uint32_t layer, const StepRows& rows, std::vector<::ge::ChainOpSpec>& ops, uint8_t& last,
                 std::string* err) const {
        if (!steers(layer)) return true;
        StepInputs in = in_;
        in.rows       = rows;
        return add_steer_ops(*plan_, in, layer, ops, last, err);
    }

private:
    static uint64_t up256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

    // Padding rows and chats that are off get gate 0, which leaves the row's bytes alone.
    bool send_gates(const std::vector<int32_t>& row_chats, const Chats& chats, std::string* err) {
        std::vector<ChatSteer> of(row_chats.size());
        std::vector<uint32_t>  group(row_chats.size());
        for (size_t g = 0; g < row_chats.size(); ++g) {
            of[g].steer_enabled = row_chats[g] >= 0 && chats.on(uint32_t(row_chats[g]));
            group[g]            = uint32_t(g);
        }
        for (const uint32_t l : plan_->layers()) {
            for (const Rule& r : plan_->rules(l)) {
                std::vector<float> now;
                if (!plan_->gates(r, of, group, true, now, err)) return false;
                std::vector<float>& had = sent_[r.table];
                if (had.size() >= now.size() && std::equal(now.begin(), now.end(), had.begin())) continue;
                const uint64_t at = in_.tables.gates + uint64_t(r.table) * plan_->shape().max_groups * 4u;
                if (!port_.put(at, now.data(), now.size() * 4u, err)) return (had.clear(), false);
                ++uploads_;
                if (had.size() < now.size()) had.resize(now.size());
                std::copy(now.begin(), now.end(), had.begin());
            }
        }
        return true;
    }

    std::shared_ptr<const Plan>                           plan_;
    StepInputs                                            in_{};
    part_launch::KernelRef                                stage_{};
    CardPort                                              port_{};
    std::vector<std::vector<float>>                       sent_;  // a rule's gate row as the card holds it
    std::map<uint64_t, std::shared_ptr<const LeadPoints>> points_;
    uint64_t                                              uploads_ = 0u;
};

}  // namespace banz::core::steer
