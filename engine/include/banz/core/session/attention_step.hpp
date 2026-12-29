// SPDX-License-Identifier: Apache-2.0
#pragma once
// The sink layers' attention of a step on the matrix engine: planned by the host (attention/mme_attn.hpp), or as kept
// chains that make their key lists on the card (attention/card_attn.hpp) when the step fits that form; and the row meta
// the step's kernels still read from the card. No model: `R` is the caller's rank and `D` its step driver.
#include "banz/core/attention/card_attn.hpp"
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/key_search/early_emit.hpp"
#include "banz/core/session/layer_hooks.hpp"
#include "banz/core/session/live_step.hpp"
#include "banz/core/session/step_tables.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <string>

namespace banz::core::session {

struct AttentionStep {
    bool every_layer = false;  // the host planned form covers every layer with a KV
    bool on_card     = false;  // the card form serves this step: its key list reads the card's row meta
};

// The chat plan whose driver runs the step, nullptr: a plan without one.
template <class R, class D>
inline auto* plan_of_driver(R& r, const D& d) {
    for (auto& [rows, plan] : r.buckets) {
        if (plan != nullptr && &plan->driver == &d) return plan.get();
    }
    return static_cast<decltype(r.buckets.begin()->second.get())>(nullptr);
}

// Whether a row of the step hangs in a draft tree, as the caller says or the plan's row meta.
template <class Plan>
inline bool step_in_tree(const Plan* plan, uint32_t rows, bool said) {
    return said || (plan != nullptr && plan->slab != nullptr && !plan->views.kv.empty() && rows_in_tree(*plan->slab, rows));
}

// Plans the step's attention before the expert loop, so that a kernel loaded here moves the kernel epoch before that
// loop prepares chains. `lists_on_host`: every reader of a key list builds it on the host.
template <class R, class D, class Plan, class Inputs>
inline AttentionStep hang_attention(LiveStep& s, R& r, D& d, uint64_t arena, const Plan* plan, const Inputs& in,
                                    bool lists_on_host) {
    namespace ks = ::banz::core::key_search;
    AttentionStep out;
    auto&         dev = r.card.dev();
    auto*         ma  = r.mme_attn.plan_for(dev, d, arena, s.bufs, r.cfg->elfs, r.rank);
    if (ma == nullptr) return out;
    out.every_layer = plan != nullptr && ma->layers.size() == plan->views.kv.size();
    auto&          hooks = s.own_hooks();
    const StepInts pos   = step_ints(in, "step.positions");
    const uint32_t rows  = rows_in_use(pos, ma->rows);  // the rows split plans with the same
    begin_attention_step(r.mme_attn, plan, r.list_slice, step_ints(in, "step.row_slots"));
    const auto facts = card_attn_step_facts(card_attn_on(), /*ladder=*/false, rows, pos.at, pos.n);
    auto* const card = facts.on ? r.card_attn.admit(dev, d, r.mme_attn, *ma, r.cfg->elfs, facts, r.rank) : nullptr;
    out.on_card      = card != nullptr;
    // Every covered layer launches behind its rotary op without a drain; run_layer drains only where the owner rank has
    // to read the card's mask.
    using Attn        = std::remove_reference_t<decltype(r.mme_attn)>;
    const auto& layers = ma->layer_mask;
    take_layers(hooks, {layers, layers, &Attn::is_sink_attn_op, &Attn::is_q_rope_op},
                [&r, ma, rows, card](const banz::OpDispatchRecord& rec, std::string* e) {
                    if (card != nullptr) return r.card_attn.launch_layer(r.card.dev(), *card, rec.layer_idx, e);
                    return r.mme_attn.run_layer(r.card.dev(), *ma, rec.layer_idx, rows, e, r.reduce, r.rank, r.cfg->world,
                                                /*prior_async=*/true);
                });
    if (card != nullptr) return out;
    ks::install_early_emit_hooks(r, d, s.bufs, layers, rows);
    // BANZ_CORE_LIST_NEED=2: only where the emit runs in parts.
    if (ks::list_need_mode() >= 2u && lists_on_host && out.every_layer && ks::trace_emit_split(ks::early_shard_list_on(), rows)) {
        r.mme_attn.note_list_rows(*ma, rows, r.reduce, r.rank, r.cfg->world);
    }
    return out;
}

// The row meta the caller left for later, where a kernel of this step reads it. The host's lists need their ring
// entries when a layer is left to the kernels' attention; the card form makes them itself.
template <class R, class Plan, class Inputs>
inline bool send_row_meta(R& r, Plan* plan, const AttentionStep& a, const Inputs& in, std::string& err) {
    if (plan == nullptr) return true;
    const StepInts pos = a.every_layer ? StepInts{} : step_ints(in, "step.positions");
    return put_deferred_meta(r, *plan, card_attn_meta_upload(a.every_layer, a.on_card), pos.at, pos.n, err);
}

}  // namespace banz::core::session
