// One fused part inside the step hooks: the part answers for the records it owns, all others go to the hooks that were
// there before. Every fused part had its own copy of this wrapper; now a part gives three functions:
//   find(rec)                              what the part holds for the record (pointer or role), empty when not its own
//   expand(found, rec, out, err)           adds the record's chain ops to `out`
//   replace(found, rec, err)               runs the record alone, outside a chain
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "banz/core/chain/part_ops.hpp"
#include "banz/step_executor.hpp"

namespace banz::core {

// Who is asked first when both the part and the earlier hooks know a record.
enum class HookOrder : uint8_t { kEarlierFirst, kPartFirst };

// Where expand writes: the chain's ops, its signature and the group after the record.
struct HookChainOut {
    uint8_t                         prev_group;
    std::vector<::ge::ChainOpSpec>& ops;
    uint64_t&                       seg_sig;
    uint8_t&                        last_group;
};

// How many places a list by dispatch index needs for these ops.
inline size_t dispatch_slots(const std::vector<OpDispatchRecord>& ops) noexcept {
    uint32_t last = 0u;
    for (const OpDispatchRecord& op : ops) last = std::max(last, op.dispatch_idx);
    return static_cast<size_t>(last) + 1u;
}

// The action a part planned for `rec`, from its list by dispatch index: null when it planned none (kind 0) or planned
// it for another layer's or another op's record. Action: kind, layer_idx, name_hash.
template <class Action>
const Action* planned_action(const std::vector<Action>& actions, const OpDispatchRecord& rec) noexcept {
    if (rec.dispatch_idx >= actions.size()) return nullptr;
    const Action& act = actions[rec.dispatch_idx];
    const bool    own = act.kind != decltype(act.kind){} && act.layer_idx == rec.layer_idx;
    return own && act.name_hash == part_ops::hash_text(rec.op_name) ? &act : nullptr;
}

// Keeps the hooks as they were before the first part of this step went in.
inline void save_hooks_once(const StepOpHooks& hooks, StepOpHooks& saved, bool& wrapped) {
    if (wrapped) return;
    saved   = hooks;
    wrapped = true;
}

namespace hook_part_detail {

// The answer for one record: the part's own (own), the earlier hook's (earlier), or neither. The part is asked only
// where its answer counts.
template <HookOrder Order, class Find, class Pred, class Own, class Earlier>
bool route(const Find& find, const Pred& pred, bool has_earlier_fn, const OpDispatchRecord& rec, const char* who,
           const char* where, std::string* err, const Own& own, const Earlier& earlier) {
    if constexpr (Order == HookOrder::kPartFirst) {
        if (const auto found = find(rec)) return own(found);
    }
    if (pred && has_earlier_fn && pred(rec)) return earlier();
    if constexpr (Order == HookOrder::kEarlierFirst) {
        if (const auto found = find(rec)) return own(found);
    }
    if (err != nullptr) *err = std::string(who) + ": unexpected op in " + where + ": " + rec.op_name;
    return false;
}

// True when either side owns the record, asked in the part's order.
template <HookOrder Order, class Find, class Pred>
auto either_owns(Find find, Pred pred) {
    return [find = std::move(find), pred = std::move(pred)](const OpDispatchRecord& rec) -> bool {
        if constexpr (Order == HookOrder::kPartFirst) {
            return static_cast<bool>(find(rec)) || (pred && pred(rec));
        } else {
            return (pred && pred(rec)) || static_cast<bool>(find(rec));
        }
    };
}

}  // namespace hook_part_detail

// Puts the part into `hooks`, around whatever is there. `who` names the part in its errors (a string that stays alive).
// A part whose records are not the same inside and outside a chain gives a find for each.
template <HookOrder Order, class FindChained, class Expand, class FindAlone, class Replace>
void add_part_hooks(StepOpHooks& hooks, const char* who, FindChained chained, Expand expand, FindAlone alone, Replace replace) {
    namespace hd     = hook_part_detail;
    auto expand_pred = std::exchange(hooks.expand_pred, nullptr);
    auto expand_fn   = std::exchange(hooks.expand_fn, nullptr);
    auto run_pred    = std::exchange(hooks.replace_pred, nullptr);
    auto run_fn      = std::exchange(hooks.replace_fn, nullptr);

    hooks.expand_pred = hd::either_owns<Order>(chained, expand_pred);
    hooks.expand_fn   = [who, chained, expand = std::move(expand), pred = std::move(expand_pred), fn = std::move(expand_fn)](
                          const OpDispatchRecord& rec, uint8_t prev_group,
                          std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls, std::vector<::ge::ChainOpSpec>& out_ops,
                          uint64_t& seg_sig, uint8_t& out_last_group, std::string* err) -> bool {
        return hd::route<Order>(
            chained, pred, static_cast<bool>(fn), rec, who, "expand_fn", err,
            [&](const auto& found) { return expand(found, rec, HookChainOut{prev_group, out_ops, seg_sig, out_last_group}, err); },
            [&] { return fn(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, err); });
    };
    hooks.replace_pred = hd::either_owns<Order>(alone, run_pred);
    hooks.replace_fn   = [who, alone, replace = std::move(replace), pred = std::move(run_pred), fn = std::move(run_fn)](
                           const OpDispatchRecord& rec, std::string* err) -> bool {
        return hd::route<Order>(
            alone, pred, static_cast<bool>(fn), rec, who, "replace_fn", err,
            [&](const auto& found) { return replace(found, rec, err); }, [&] { return fn(rec, err); });
    };
}

template <HookOrder Order, class Find, class Expand, class Replace>
void add_part_hooks(StepOpHooks& hooks, const char* who, Find find, Expand expand, Replace replace) {
    add_part_hooks<Order>(hooks, who, find, std::move(expand), find, std::move(replace));
}

}  // namespace banz::core
