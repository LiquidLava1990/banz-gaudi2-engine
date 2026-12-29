// SPDX-License-Identifier: Apache-2.0
#pragma once
// The runtime of one session on the cards, any model: a rank's parts under one include, and what every rank of a run reads.
// A model's session header (banz_<family>_session.hpp in tools) gives the names, switches and facts: its Rank holds the parts by
// their field names and hands itself to the templates below.
//   session_start.hpp         a rank's weights, second expert copies and sums over the cards' links
//   session_warm.hpp          kernels and templates before the first request
//   session_rows.hpp          one row's and one launch's step, the n-gram history
//   session_steer.hpp         steering on the plan's step and in direct decode
//   session_fused_step.hpp    the fused and moved parts of a live step
//   session_sum_readers.hpp   the launches that add a sum's parts themselves
//   session_direct_step.hpp   one launch through the direct decode engine (session_direct_hooks.hpp: its host hooks)
//   session_index_card.hpp    the card side of the direct decode's index scores
//   session_finder.hpp        which tensor of a layer went bad first
#include "banz/core/session/session_direct_hooks.hpp"
#include "banz/core/session/session_direct_step.hpp"
#include "banz/core/session/session_finder.hpp"
#include "banz/core/session/session_fused_step.hpp"
#include "banz/core/session/session_index_card.hpp"
#include "banz/core/session/session_rope.hpp"
#include "banz/core/session/session_rows.hpp"
#include "banz/core/session/session_start.hpp"
#include "banz/core/session/session_steer.hpp"
#include "banz/core/session/session_sum_readers.hpp"
#include "banz/core/session/session_warm.hpp"
#include "banz/core/steer/steer_session.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace banz::core::session {

// What every rank of a run reads and none writes; the caller fills it before the rank threads start. `TableHost` is the
// host table of the n-gram layers, `Pages` the pages every slot's keys share.
template <class TableHost, class Pages>
struct RunConfig {
    std::string      spec_path;         // the model spec
    std::string      pack;              // the pack folder, a file a rank
    std::string      elfs;              // the TPC kernel folder
    uint32_t         world     = 4u;
    uint32_t         layers    = 0u;    // the spec's layer count
    uint32_t         first     = 0u;    // above 0: a suffix run from layer `first` (no embedding)
    uint32_t         positions = 0u;    // KV room: the positions one sequence reaches
    bool             split     = false; // the read split
    const TableHost* engram    = nullptr;
    bool             indexer   = false; // the key index on the cards
    uint32_t         max_slots = 1u;    // chat slots of KV room; 0 counts as 1
    bool             mtp       = false; // a drafter: every plan pins the hidden rows it reads; false: every plan as before
    Pages*           kv_pages  = nullptr; // the pages every slot shares; else slot slices
    uint64_t         host_kv_bytes = 0u;  // pinned host RAM for KV pages, over all ranks
    uint64_t         host_kv_restore_bytes = 64ull << 20u;  // restores in flight
    uint64_t         kv_card_bytes = 0u;  // the pool's bytes a card, counted by the HBM estimate; 0: whole rooms
    uint32_t         draft_walk_width = 64u;   // the drafter walk's candidates a draft row (core walk_width.hpp)
    float            final_softcap    = 0.0f;  // the spec's final logit softcap (0: off)
    float            logit_multiplier = 1.0f;  // the spec's final logit multiplier (1: none)
    std::shared_ptr<const steer::Plan> steer{};        // BANZ_CORE_STEER; empty: off
    std::shared_ptr<steer::Chats>      steer_chats{};  // each slot's on or off; empty: off
};

}  // namespace banz::core::session
