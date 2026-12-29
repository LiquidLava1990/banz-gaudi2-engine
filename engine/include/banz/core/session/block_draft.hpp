// SPDX-License-Identifier: Apache-2.0
#pragma once
// A block drafter that runs as plans of its own on every rank: the rings its stages keep a chat, one draft plan and one
// commit plan a row count, their step inputs (a commit's tap rows, a draft's anchor and noise ids) and the launches of
// one chat or many. No model: `R` names the block, the noise id, the tap's width and the ring in `R::kDraft` and the
// input names in `R::kInputs`; `drafter(r)` gives the rank's DraftRings (nullptr: none).
//
// Every stage keeps its own window ring a chat (position p at row p % ring), its KV committed from the tap of kept
// positions and read by the draft block through a list of ring rows: the window's committed rows, then every draft row,
// whose KV the draft step writes into the ring before its attention reads it. A draft row never commits: the host's
// books leave its row out of every later list until a commit of that position overwrites it, so taking a rejected
// draft back writes nothing on the card.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz/core/drafts/dspine2_stage_runner.hpp"
#endif
#include "banz/activation_plan.hpp"
#include "banz/core/sampling/fast_logits.hpp"
#include "banz/core/session/chat_memory.hpp"
#include "banz/core/session/draft_walk.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/row_inputs.hpp"
#include "banz/core/session/step_tables.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::session {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
// Created once by the owner of the rank allocations. Keep it alive until drain.
struct SidecarGroup {
    using State = drafts::sidecar::DSpine2SidecarState;
    struct Allocation {
        uint64_t payload, arena, arena_bytes;
        drafts::spine::Memory memory;
    };
    drafts::spine::DSpine2StageRunner runner;
    drafts::spine::Session session;
    explicit SidecarGroup(drafts::spine::TargetPort& target) : session{runner,target} {}

    bool bind(const std::array<State,4>& states, const std::array<Allocation,4>& alloc,
              drafts::spine::Settings settings, drafts::spine::LaunchPort& port, std::string& err) {
        std::array<drafts::spine::Rank,4> ranks{};
        for (unsigned i=0;i<4;++i) {
            const auto& a=alloc[i];
            ranks[i]=drafts::spine::Rank::loaded(states[i],a.payload,a.arena,a.arena_bytes,a.memory);
        }
        return runner.bind(ranks,settings,port,err);
    }
};
#endif

// What a model's block drafter fixes.
struct DraftSpec {
    const char* name;        // what texts call it
    uint32_t    block;       // rows of one chat's draft: the anchor, then the noise ids
    int32_t     noise;       // the token of a row not drafted yet
    uint32_t    tap_width;   // BF16 values of a commit row's tap
    uint32_t    window, ring, list_width;  // a stage's rows a chat, and the entries of a draft row's list
    const char* tap    = "step.tap";
    const char* logits = "step.logits";
};

// One plan of a drafter: its driver (a commit or the draft graph), its views (the rank's rings with this plan's own
// read tables, seq_meta and list), its arena and the chat slot(s) its tables were last written for.
template <class Views, class Driver, class TableWrite>
struct DraftPlan {
    Views                                                 views;  // before the driver: its provider points here
    Driver                                                driver;
    uint64_t                                              arena      = 0u;
    uint32_t                                              rows       = 0u;
    int64_t                                               table_slot = -1;
    std::vector<int32_t>                                  table_slots;
    std::vector<TableWrite>                               table_bufs;
    std::unordered_map<uint32_t, std::vector<TableWrite>> slot_tables_cache;
    Inputs                                                cached_in;
    std::vector<int32_t>                                  scratch_slots, scratch_meta, scratch_list;
    std::vector<uint8_t>                                  scratch_mask;
    std::vector<Card::PutSlice>                           scratch_slices;
};

// A rank's drafter: the stages' rings of every chat slot (one pool), the commit plans by rows, the draft plan of one
// chat and those of several.
template <class Views, class Pool, class Plan>
struct DraftRings {
    using PlanType = Plan;
    Views                              views;  // the rings paged for every slot; tables, meta and lists unset
    Pool                               pool;   // one slot's layout
    uint64_t                           pool_va = 0u;
    std::vector<std::unique_ptr<Plan>> commits;
    std::unique_ptr<Plan>              draft;
    std::vector<std::unique_ptr<Plan>> batch_drafts;
};

struct CommitRow {
    uint32_t        slot     = 0u;
    int32_t         position = 0;
    const uint16_t* tap      = nullptr;
};

struct DraftItem {
    uint32_t slot     = 0u;
    int32_t  position = 0;
    int32_t  anchor   = 0;
    uint32_t depth    = 0u;  // rows of the block to run, 1 .. DraftSpec::block
};

// ---- Boot: rings, plans, arenas ----

// The rings of every chat slot on the stage layers of the draft graph, one pool from `take`: `lay(graph, layers, pool,
// err)` gives one slot's layout, `page_slots` pages it; the positions' tables are the rank's own.
template <class R, class Rings, class Lay>
inline bool lay_rings(const R& r, const TakeFn& take, const Lay& lay, Rings& m, std::string& err) {
    decltype(m.views.kv) layers;
    if (!lay(m.draft->driver.graph(), layers, m.pool, &err)) return false;
    const uint64_t bytes = uint64_t(m.pool.rows) * layers.front().kv_row * 2u * slots_of(r);
    m.pool_va            = take(bytes);
    if (m.pool_va == 0u) {
        return (err = std::string(R::kDraft.name) + " rings of " + std::to_string(bytes) + " B: " + err, false);
    }
    m.views      = {};
    m.views.rope = r.views.rope;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto kv     = layers[i];
        kv.pool_va  = m.pool_va;
        kv.cache_va = m.pool_va + uint64_t(m.pool.ring_row[i]) * kv.kv_row * 2u;
        m.views.kv.push_back(kv);
    }
    page_slots(m.views, slots_of(r));
    return true;
}

// A plan's views of `rows` launch rows from the rings' `one`: its own read tables a stage, and one seq_meta and one
// list buffer every stage reads (the stages attend the same ring rows).
template <class R, class Views>
inline bool draft_views(const Views& one, uint32_t rows, const TakeFn& take, Views& out, std::string& err) {
    constexpr const DraftSpec& s = R::kDraft;
    out                          = one;
    if (out.kv.empty() || rows == 0u) return (err = std::string(s.name) + " plan views: no rings or no rows", false);
    const uint64_t meta = take(uint64_t(R::kChat.meta_bytes) * rows),
        list = take(uint64_t(out.kv.front().list_width) * 4u * rows);
    for (auto& kv : out.kv) {
        kv.table_rows = rows;
        kv.block_va   = take(uint64_t(kv.read_blocks) * 4u * rows);
        kv.meta_va    = meta;
        kv.mask_va    = list;
        if (kv.block_va == 0u || meta == 0u || list == 0u) {
            return (err = std::string(s.name) + " plan tables: " + err, false);
        }
    }
    return true;
}

// Plan `p` (its driver compiled) on the rank: the rank's kernels, its views, the step planned over the rank's weights
// and matrix templates.
template <class R, class Rings, class Plan>
inline bool plan_draft(const R& r, const Rings& m, const TakeFn& take, Plan& p, std::string& err) {
    p.rows = p.driver.rows();
    return p.driver.share_kernels(r.driver, &err) && draft_views<R>(m.views, p.rows, take, p.views, err) &&
           p.driver.plan(r.addrs, external_views(p.views), &err) && p.driver.cache_mme(&err);
}

// The rings as the host's books read them: every stage's window, ring rows and list width; refused naming the stage
// layer otherwise, at setup instead of on the first draft.
template <class Rings>
inline bool rings_ok(const DraftSpec& s, const Rings& m, std::string& err) {
    for (const auto& kv : m.views.kv) {
        if (kv.window != s.window || kv.ring != s.ring || kv.list_width != s.list_width) {
            return (err = std::string(s.name) + " stage layer " + std::to_string(kv.layer) + ": window " +
                          std::to_string(kv.window) + ", ring " + std::to_string(kv.ring) + ", list " +
                          std::to_string(kv.list_width) + "; the host drafter reads " + std::to_string(s.window) +
                          ", " + std::to_string(s.ring) + ", " + std::to_string(s.list_width),
                    false);
        }
    }
    return !m.views.kv.empty() || (err = std::string(s.name) + ": no stage ring", false);
}

// Every plan of the rank's drafter: the draft plan first (its graph lays out the rings), then the drafts of several
// chats by `batch_rows`, then the commits by `commit_rows`. `options(draft, rows)`: the driver options of a graph.
// `take` gives zeroed device memory.
template <class R, class Rings, class Options, class Lay>
inline bool build_drafter(R& r, std::span<const uint32_t> batch_rows, std::span<const uint32_t> commit_rows,
                          const Options& options, const Lay& lay, const TakeFn& take, Rings& m, std::string& err) {
    const std::string name = R::kDraft.name;
    const auto add = [&](std::vector<std::unique_ptr<typename Rings::PlanType>>& to, bool draft, uint32_t rows) {
        to.push_back(std::make_unique<typename Rings::PlanType>());
        return to.back()->driver.compile(options(draft, rows), &err) && plan_draft(r, m, take, *to.back(), err);
    };
    m.draft = std::make_unique<typename Rings::PlanType>();
    if (!m.draft->driver.compile(options(true, R::kDraft.block), &err) || !lay_rings(r, take, lay, m, err) ||
        !rings_ok(R::kDraft, m, err) || !plan_draft(r, m, take, *m.draft, err)) {
        return (err = name + " draft plan: " + err, false);
    }
    for (const uint32_t rows : batch_rows) {
        if (add(m.batch_drafts, true, rows)) continue;
        return (err = name + " " + std::to_string(rows) + " row batch draft plan: " + err, false);
    }
    for (const uint32_t rows : commit_rows) {
        if (add(m.commits, false, rows)) continue;
        return (err = name + " " + std::to_string(rows) + " row commit plan: " + err, false);
    }
    return true;
}

// Every plan's serving fast path (`fast(driver)` turns it on) and its arena on the card, then the boot line.
template <class R, class Rings, class Fast>
inline bool arm_drafter(R& r, Rings& m, const Fast& fast, std::string& err) {
    const auto arm = [&](auto& p) {
        if (!fast(p.driver, err)) return false;
        p.arena = r.card.alloc(p.driver.activation_plan().arena_bytes, err);
        return p.arena != 0u || (err = std::string(R::kDraft.name) + " arena: " + err, false);
    };
    if (!arm(*m.draft)) return false;
    for (const auto* plans : {&m.batch_drafts, &m.commits}) {
        for (const auto& p : *plans) {
            if (!arm(*p)) return false;
        }
    }
    const uint64_t rings = uint64_t(m.pool.rows) * m.views.kv.front().kv_row * 2u * slots_of(r);
    std::printf("[INFO] rank %u %s planned: draft %zu records (arena %llu B, batch drafts up to %u rows), commits of "
                "%u to %u rows, rings %llu B for %u slots\n",
                r.rank, R::kDraft.name, m.draft->driver.trace().ops.size(),
                static_cast<unsigned long long>(m.draft->driver.activation_plan().arena_bytes),
                m.batch_drafts.empty() ? m.draft->rows : m.batch_drafts.back()->rows, m.commits.front()->rows,
                m.commits.back()->rows, static_cast<unsigned long long>(rings), slots_of(r));
    return true;
}

// ---- Step inputs ----

// The plan of the fewest rows holding `rows`; nullptr past the largest.
template <class Plan>
inline Plan* plan_of_rows(const std::vector<std::unique_ptr<Plan>>& plans, uint32_t rows) {
    for (const std::unique_ptr<Plan>& p : plans) {
        if (p->rows >= rows) return p.get();
    }
    return nullptr;
}
template <class Rings>
inline auto* commit_plan(Rings& m, uint32_t rows) {
    return plan_of_rows(m.commits, rows);
}
template <class Rings>
inline auto* draft_plan(Rings& m, uint32_t rows) {
    return m.draft != nullptr && m.draft->rows >= rows ? m.draft.get() : plan_of_rows(m.batch_drafts, rows);
}

// The rows a plan's stream mix input holds: one shared row, or one a launch row.
inline size_t mix_rows(const act::PlannedBuffer* mix, uint32_t rows, uint32_t streams) {
    return mix != nullptr && mix->bytes == size_t(streams) * 4u ? 1u : size_t(rows);
}

// The identity mix of `rows` rows, row fastest {rows, streams}: copy 0 is 1, the others 0.
inline Bytes identity_mix(size_t rows, uint32_t streams) {
    Bytes b(rows * streams * 4u, 0u);
    std::fill_n(reinterpret_cast<float*>(b.data()), rows, 1.0f);
    return b;
}

// A commit plan's step inputs for `n` rows of `row_of(j)` (slot, position, tap) into `in`, whose buffers are reused:
// positions and slots (-1 past n), the identity mix; taps copied only when `copy_taps` (else the tap input stays as
// the card wrote it).
template <class Plan, class RowOf>
inline bool fill_commit(const DraftSpec& s, const InputNames& names, const Plan& p, uint32_t streams, size_t n,
                        const RowOf& row_of, bool copy_taps, Inputs& in, std::string& err) {
    const size_t   tap_bytes = size_t(s.tap_width) * 2u, rows = p.rows;
    const uint32_t copies    = std::max(1u, streams);
    const size_t   mixes     = mix_rows(p.driver.activation_plan().find(names.mix), p.rows, copies);
    Bytes &tap = in[s.tap], &pos = in[names.position], &slot = in[names.slot], &mix = in[names.mix];
    if (tap.size() != rows * tap_bytes) tap.assign(rows * tap_bytes, 0u);
    pos.resize(rows * 4u);
    slot.resize(rows * 4u);
    if (mix.size() != mixes * copies * 4u) mix = identity_mix(mixes, copies);
    auto* pos_i  = reinterpret_cast<int32_t*>(pos.data());
    auto* slot_i = reinterpret_cast<int32_t*>(slot.data());
    for (uint32_t j = 0; j < rows; ++j) {
        const CommitRow it = j < n ? row_of(j) : CommitRow{0u, -1, nullptr};
        if (j < n && copy_taps) {
            if (it.tap == nullptr) return (err = std::string(s.name) + " batch commit missing tap pointer", false);
            std::memcpy(tap.data() + size_t(j) * tap_bytes, it.tap, tap_bytes);
        }
        pos_i[j]  = j < n ? it.position : -1;
        slot_i[j] = j < n ? int32_t(it.slot) : -1;
    }
    return true;
}

// The step inputs of a commit of `n` rows (n >= 1) of chat slot `slot` from position `first` on plan `p`: rows past n
// repeat the last one.
template <class Plan>
inline bool commit_inputs(const DraftSpec& s, const InputNames& names, const Plan& p, uint32_t streams, uint32_t slot,
                          int32_t first, uint32_t n, const uint16_t* tap, Inputs& in, std::string& err) {
    if (n == 0u || n > p.rows || tap == nullptr) {
        return (err = std::string(s.name) + " commit of " + std::to_string(n) + " rows on a plan of " +
                      std::to_string(p.rows),
                false);
    }
    in.clear();
    const auto row_of = [&](uint32_t j) {
        const uint32_t k = std::min(j, n - 1u);
        return CommitRow{slot, first + int32_t(k), tap + size_t(k) * s.tap_width};
    };
    return fill_commit(s, names, p, streams, p.rows, row_of, true, in, err);
}

// The per row inputs of the draft block at position `p` of chat slot `slot`: the anchor then the noise ids, at
// positions p .. p + rows - 1, each a text row.
template <class Plan>
inline std::vector<Inputs> draft_rows(const DraftSpec& s, const InputNames& names, const Plan& d, uint32_t streams,
                                      uint32_t slot, int32_t p, int32_t anchor) {
    std::vector<Inputs> per_row(d.rows);
    for (uint32_t j = 0; j < d.rows; ++j) {
        per_row[j] = text_row(d.views, names, streams, p + int32_t(j), j == 0u ? anchor : s.noise, slot);
    }
    return per_row;
}

// How many of its block's rows chat `it` runs.
inline uint32_t rows_of(const DraftSpec& s, const DraftItem& it) { return std::clamp(it.depth, 1u, s.block); }

// The packed step inputs of a draft launch of several chats, each its anchor and noise ids; `row_slots`: the chat slot
// of every launch row, -1 past the last (those rows feed token 0 at position -1 on the slot past the chats).
template <class Plan>
inline void pack_drafts(const DraftSpec& s, const InputNames& names, const Plan& d, uint32_t streams, uint32_t slots,
                        const std::vector<DraftItem>& items, std::vector<int32_t>& row_slots, Inputs& in) {
    const uint32_t rows = d.rows, copies = std::max(1u, streams);
    std::vector<int32_t> tok(rows, 0), pos(rows, -1), slot(rows, int32_t(slots));
    row_slots.assign(rows, -1);
    size_t at = 0u;
    for (const DraftItem& it : items) {
        for (uint32_t j = 0u; j < rows_of(s, it); ++j, ++at) {
            tok[at] = j == 0u ? it.anchor : s.noise;
            pos[at] = it.position + int32_t(j);
            row_slots[at] = slot[at] = int32_t(it.slot);
        }
    }
    in.clear();
    for (const act::PlannedBuffer& pb : d.driver.activation_plan().buffers) {
        if (pb.kind != act::Role::StepIn) continue;
        if (pb.name == names.token) in[pb.name] = raw_bytes(tok);
        else if (pb.name == names.position) in[pb.name] = raw_bytes(pos);
        else if (pb.name == names.slot) in[pb.name] = raw_bytes(slot);
        else if (pb.name == names.mix) in[pb.name] = identity_mix(mix_rows(&pb, rows, copies), copies);
        else in[pb.name] = Bytes(pb.bytes, 0u);
    }
}

// ---- Launches ----

template <class TableWrite>
inline void add_table_slices(const std::vector<TableWrite>& writes, std::vector<Card::PutSlice>& out) {
    for (const TableWrite& w : writes) {
        if (!w.values.empty()) out.push_back(Card::PutSlice{w.va, w.values.data(), w.values.size() * 4u});
    }
}

// Plan `p`'s read tables pointed at chat slot `slot` for every launch row, kept a slot and uploaded in one batch.
template <class R, class Plan>
inline bool draft_tables(R& r, Plan& p, uint32_t slot, std::string& err) {
    if (p.table_slot == int64_t(slot)) return true;
    auto it = p.slot_tables_cache.find(slot);
    if (it == p.slot_tables_cache.end()) {
        std::vector<typename R::TableWrite> writes;
        const std::vector<int32_t>          rows(p.rows, int32_t(slot));
        if (!batch_slot_tables(p.views, drafter(r)->pool, rows, writes, &err)) return false;
        it = p.slot_tables_cache.emplace(slot, std::move(writes)).first;
    }
    std::vector<Card::PutSlice> slices;
    slices.reserve(it->second.size());
    add_table_slices(it->second, slices);
    if (!r.card.put_batch(slices, err)) return (err = std::string(R::kDraft.name) + " tables: " + err, false);
    p.table_slot = slot;
    p.table_slots.clear();
    return true;
}

template <class Plan>
inline uint32_t plan_streams(const Plan& p) {
    return p.driver.graph().spec().residual.hc_mult;
}

template <class R, class Plan>
inline bool run_draft_plan(R& r, Plan& p, const Inputs& in, std::string& err) {
    return execute_on(r, p.driver, p.arena, in, collective_on(r, p.driver, p.arena), err);
}

template <class R>
inline auto* commit_plan_of(R& r, size_t n, const char* what, std::string& err) {
    auto* m = drafter(r);
    auto* p = m == nullptr ? nullptr : commit_plan(*m, uint32_t(n));
    if (p == nullptr) {
        err = std::string(R::kDraft.name) + " " + what + " of " + std::to_string(n) + " rows has no plan";
    }
    return p;
}

// `n` tap rows ({n, tap_width} BF16) of chat slot `slot` from position `first` committed into every stage's ring: one
// launch of the smallest commit plan holding them (at most the largest).
template <class R>
inline bool commit_chat(R& r, uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap, std::string& err) {
    auto*  p = commit_plan_of(r, n, "commit", err);
    Inputs in;
    return p != nullptr && draft_tables(r, *p, slot, err) &&
           commit_inputs(R::kDraft, R::kInputs, *p, plan_streams(*p), slot, first, n, tap, in, err) &&
           run_draft_plan(r, *p, in, err);
}

// Rows of several chats committed in one launch (padding rows get position and slot -1, so nothing writes them).
template <class R>
inline bool commit_chats(R& r, const std::vector<CommitRow>& items, std::string& err) {
    if (items.empty()) return true;
    auto*      p      = commit_plan_of(r, items.size(), "batch commit", err);
    const auto row_of = [&items](uint32_t j) { return items[j]; };
    return p != nullptr &&
           fill_commit(R::kDraft, R::kInputs, *p, plan_streams(*p), items.size(), row_of, true, p->cached_in, err) &&
           run_draft_plan(r, *p, p->cached_in, err);
}

// The rank's best `k` words of the first `rows` draft rows of plan `d` after its launch, or the card's own walk when
// `top` asks for it (`full_walk_after_draft`).
template <class R, class Plan>
inline bool read_draft_rows(R& r, const Plan& d, uint32_t rows, std::span<const int32_t> anchors, uint32_t k,
                            const uint8_t* mask, const std::string& what, RankDraftTop& top, std::string& err) {
    const act::PlannedBuffer* buf = d.driver.activation_plan().find(R::kDraft.logits);
    if (buf == nullptr || d.rows == 0u || buf->bytes % (uint64_t(d.rows) * 4u) != 0u) {
        return (err = what + ": " + R::kDraft.logits + " not planned for " + std::to_string(d.rows) + " rows", false);
    }
    const uint64_t va = d.arena + buf->offset;
    if (top.walk_ask) return full_walk_after_draft(r, va, d.rows, anchors, top, err);
    return fast_logits::fast_read_mtp_topk_rows(r, va, rows, size_t(buf->bytes / d.rows / 4u), k, top, mask, err);
}

// Whether a draft launch of `rows` rows has its plan and its lists (`meta`: rows of 4, `list`: rows of the list width).
template <class Plan>
inline bool draft_ready(const Plan* d, uint32_t rows, const std::vector<int32_t>& meta,
                        const std::vector<int32_t>& list, const std::string& what, std::string& err) {
    if (d == nullptr || d->views.kv.empty()) {
        return (err = what + ": no plan for " + std::to_string(rows) + " rows", false);
    }
    if (meta.size() == 4u * size_t(rows) && list.size() == size_t(d->views.kv.front().list_width) * rows) return true;
    return (err = what + ": seq_meta or list off " + std::to_string(rows) + " rows", false);
}

// The draft block of chat slot `slot` at position `p` after `anchor`: every row's seq_meta and list, its step inputs,
// the live step (sums in rank order), then the rank's top `k` of every draft row.
template <class R>
inline bool draft_chat(R& r, uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                       const std::vector<int32_t>& list, uint32_t k, RankDraftTop& top, std::string& err) {
    const DraftSpec&  s    = R::kDraft;
    const std::string what = std::string(s.name) + " draft";
    top.walk_done          = false;
    auto* m = drafter(r);
    auto* d = m == nullptr ? nullptr : m->draft.get();
    if (!draft_ready(d, d == nullptr ? s.block : d->rows, meta, list, what, err)) return false;
    const auto&         kv      = d->views.kv.front();
    Inputs              in;
    std::vector<Inputs> per_row = draft_rows(s, R::kInputs, *d, plan_streams(*d), slot, p, anchor);
    const std::vector<Card::PutSlice> slices = {{kv.meta_va, meta.data(), meta.size() * 4u, 0ULL},
                                                {kv.mask_va, list.data(), list.size() * 4u, 0ULL}};
    return draft_tables(r, *d, slot, err) && r.card.put_batch(slices, err) &&
           finish_rows(r, per_row, per_row.size(), d->driver.activation_plan(), in, err) &&
           run_draft_plan(r, *d, in, err) &&
           read_draft_rows(r, *d, s.block, {&anchor, 1u}, k, nullptr, what, top, err);
}

// Plan `d`'s tables (when the rows' chats changed), seq_meta and lists for a launch of several chats, padded past
// their rows (seq_meta position -1, lists -1), in one batch.
template <class R, class Plan>
inline bool put_draft_lists(R& r, Plan& d, const std::vector<int32_t>& meta, const std::vector<int32_t>& list,
                            std::string& err) {
    const auto& kv = d.views.kv.front();
    d.scratch_meta.assign(4u * size_t(d.rows), 0);
    std::copy(meta.begin(), meta.end(), d.scratch_meta.begin());
    for (size_t row = meta.size() / 4u; row < d.rows; ++row) d.scratch_meta[row * 4u + 1u] = -1;
    d.scratch_list.assign(size_t(kv.list_width) * d.rows, -1);
    std::copy(list.begin(), list.end(), d.scratch_list.begin());
    d.scratch_slices.clear();
    const bool moved = d.table_slots != d.scratch_slots;
    if (moved) {
        if (!batch_slot_tables(d.views, drafter(r)->pool, d.scratch_slots, d.table_bufs, &err)) return false;
        add_table_slices(d.table_bufs, d.scratch_slices);
    }
    d.scratch_slices.push_back(Card::PutSlice{kv.meta_va, d.scratch_meta.data(), d.scratch_meta.size() * 4u});
    d.scratch_slices.push_back(Card::PutSlice{kv.mask_va, d.scratch_list.data(), d.scratch_list.size() * 4u});
    if (!r.card.put_batch(d.scratch_slices, err)) return false;
    if (moved) d.table_slots = d.scratch_slots, d.table_slot = -1;
    return true;
}

// Several chats' drafts in one launch, each chat its rows_of rows one after another (a short draft leaves its room to
// the next chat), then the rank's top `k` of every row.
template <class R>
inline bool draft_chats(R& r, const std::vector<DraftItem>& items, const std::vector<int32_t>& meta,
                        const std::vector<int32_t>& list, uint32_t k, RankDraftTop& top, std::string& err) {
    const DraftSpec&  s    = R::kDraft;
    const std::string what = std::string(s.name) + " packed batch draft";
    top.walk_done          = false;
    if (items.empty()) return (err = what + ": no items", false);
    uint32_t rows = 0u;
    for (const DraftItem& it : items) rows += rows_of(s, it);
    auto* m = drafter(r);
    auto* d = m == nullptr ? nullptr : draft_plan(*m, rows);
    if (!draft_ready(d, rows, meta, list, what, err)) return false;
    pack_drafts(s, R::kInputs, *d, plan_streams(*d), slots_of(r), items, d->scratch_slots, d->cached_in);
    if (!put_draft_lists(r, *d, meta, list, err) || !run_draft_plan(r, *d, d->cached_in, err)) return false;
    std::vector<int32_t> anchors;
    if (top.walk_ask) {
        for (const DraftItem& it : items) anchors.push_back(it.anchor);
    }
    d->scratch_mask.assign(rows, 1u);
    return read_draft_rows(r, *d, rows, anchors, k, d->scratch_mask.data(), what, top, err);
}

// The rows of a kept tree branch that is not the first moved to their final ring positions (root_pos + dst_slot) in
// every layer's ring, a row at a time through the pinned stage.
template <class R, class Move>
inline bool compact_tree_rows(R& r, uint32_t slot, int32_t root_pos, std::span<const Move> moves, std::string& err) {
    if (moves.empty()) return true;
    auto& dev = r.card.dev();
    if (!dev.is_open() || dev.poisoned()) return (err = "compact_tree_kv: card not open", false);
    if (!r.tap_wb.ensure(dev)) return (err = "compact_tree_kv: failed to ensure pinned bounce buffer", false);
    for (const auto& kv : r.views.kv) {
        if (kv.cache_va == 0ULL || kv.ring == 0u || kv.kv_row == 0u || slot >= std::max(1u, kv.slots)) continue;
        const size_t   row_bytes  = size_t(kv.kv_row) * sizeof(uint16_t);
        const uint64_t slot_bytes = (kv.slots > 1u) ? (uint64_t(kv.pool_rows / kv.slots) * row_bytes) : 0ULL;
        const uint64_t base_va    = kv.cache_va + uint64_t(slot) * slot_bytes;
        if (row_bytes > r.tap_wb.bytes) return (err = "compact_tree_kv: row exceeds bounce buffer", false);
        for (const Move& mv : moves) {
            const uint32_t src = static_cast<uint32_t>(root_pos + int32_t(mv.src_node)) % kv.ring;
            const uint32_t dst = static_cast<uint32_t>(root_pos + int32_t(mv.dst_slot)) % kv.ring;
            if (src == dst) continue;
            if (!dev.memcpy_d2h(r.tap_wb.dev_va, base_va + uint64_t(src) * row_bytes, row_bytes, nullptr, &err) ||
                !dev.memcpy_h2d(base_va + uint64_t(dst) * row_bytes, r.tap_wb.dev_va, row_bytes, nullptr, &err)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace banz::core::session
