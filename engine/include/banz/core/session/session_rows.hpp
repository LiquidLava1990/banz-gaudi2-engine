// SPDX-License-Identifier: Apache-2.0
#pragma once
// One row's or one launch's live step, any model, and the n-gram history behind the host table's rows. `Rows` is the
// table as the row feed reads it (banz/core/session/row_feed.hpp: Host, State, hash) with state_at(tables, tokens, n,
// state, err). Header only, no switch.
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/launch_steps.hpp"
#include "banz/core/session/logits_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

using GivenRows = std::vector<std::pair<uint32_t, const uint16_t*>>;  // launch rows whose hidden values the host has

// The table rows of `token` for every table layer (L<n>.eg_rows): the hash of slot `slot`'s sequence so far, then the
// rows gathered from the host table.
template <class Rows, class R>
bool table_rows(R& r, int32_t token, uint32_t slot, Inputs& in, std::string& err) {
    if (slot >= r.ngram.size()) return (err = "no n-gram history for slot " + std::to_string(slot), false);
    const auto&          t = r.cfg->engram->tables();
    std::vector<int64_t> ids(size_t(t.layers()) * t.cols());
    const int64_t        tok = token;
    if (!Rows::hash(t, r.ngram[slot], &tok, 1u, ids.data(), &err)) return false;
    for (uint32_t li = 0; li < t.layers(); ++li) {
        std::vector<uint16_t> row(t.width());
        if (!r.cfg->engram->gather(li, ids.data(), 1u, r.cfg->world, 1u, row.data(), &err)) return false;
        in["L" + std::to_string(t.layer_ids[li]) + ".eg_rows"] = raw_bytes(row);
    }
    return true;
}

// The n-gram history after `committed` positions whose last ones are `tail` (min(committed, max_ngram - 1) tokens, the
// latest last), with every position counted.
template <class Rows, class Tables>
bool history_after(const Tables& t, std::span<const int32_t> tail, uint64_t committed, typename Rows::State& out, std::string& err) {
    const size_t want = size_t(std::min<uint64_t>(committed, t.max_ngram > 0u ? t.max_ngram - 1u : 0u));
    if (t.max_ngram > 0u && tail.size() > want) tail = tail.last(want);
    if (t.max_ngram == 0u || tail.size() != want) {
        return (err = "n-gram rollback: " + std::to_string(tail.size()) + " tail tokens for " + std::to_string(committed) +
                      " positions (want " + std::to_string(want) + ")",
                false);
    }
    const std::vector<int64_t> ids(tail.begin(), tail.end());
    if (!Rows::state_at(t, ids.data(), ids.size(), out, &err)) return false;
    out.seen = committed;
    return true;
}

// Slot `slot`'s history moved back to `committed` positions.
template <class Rows, class R>
bool roll_history_back(R& r, uint32_t slot, std::span<const int32_t> tail, uint64_t committed, std::string& err) {
    if (slot >= r.ngram.size() || r.cfg == nullptr || r.cfg->engram == nullptr) {
        return (err = "rollback of slot " + std::to_string(slot) + ": no n-gram history or engram tables", false);
    }
    return history_after<Rows>(r.cfg->engram->tables(), tail, committed, r.ngram[slot], err);
}

// The one row step: the row's inputs on its slot (its n-gram history moves), a picture token's values, the live step.
// `inputs(in, err)` writes the row's tables and inputs, `step(in, head, rope, given, err)` runs the plan on them.
template <class Prepare, class Step>
bool step_one_row(const BatchRow& w, const LmHeadHint& head, const Prepare& inputs, const Step& step, std::string& err) {
    Inputs               in;
    std::vector<int32_t> rope;
    GivenRows            given;
    if (w.rope_position >= 0 && w.rope_position != w.position) rope.push_back(w.rope_position);
    if (!inputs(in, err)) return false;
    if (w.embed != nullptr) {
        in["step.is_image"] = raw_bytes(std::vector<int32_t>{1});
        in["step.eg_keep"]  = raw_bytes(std::vector<int32_t>{0});
        given.emplace_back(0u, w.embed);
    }
    return step(in, head.active ? &head : nullptr, rope.empty() ? nullptr : &rope, given.empty() ? nullptr : &given, err);
}

// A launch's live step: `direct(head, custom, rope, why)` when it takes the launch, else `planned(head, rope, given, err)`,
// the plan's ops.
template <class Direct, class Planned>
bool step_launch(LaunchRun& run, const Direct& direct, const Planned& planned, std::string& err) {
    bool                        custom = false;
    const std::vector<int32_t>  pos    = launch_rope_positions(run.rows, run.l, custom);
    const LmHeadHint*           head   = run.head.active ? &run.head : nullptr;
    const std::vector<int32_t>* rope   = custom ? &pos : nullptr;
    std::string                 why;
    run.direct = run.cut == 0u && !run.later && direct(head, custom, rope, why);
    if (run.direct) return true;
    if (!why.empty()) return (err = std::move(why), false);
    GivenRows given;
    for (size_t j = 0u; j < run.l.at.size() && !run.later; ++j) {  // a later leg starts past the pictures' rows
        if (const uint16_t* e = run.rows[run.l.at[j]].embed; e != nullptr) given.emplace_back(uint32_t(j), e);
    }
    return planned(head, rope, given.empty() ? nullptr : &given, err);
}

}  // namespace banz::core::session
