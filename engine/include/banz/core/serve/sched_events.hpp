// SPDX-License-Identifier: Apache-2.0
// The serve loop's scheduler events as core scheduler trace lines (banz/core/sched_trace.hpp): the config line maps
// BatchScheduler's settings and the loop's own (launch rows, draft gate, draft slot cap) onto the core's SchedConfig,
// every other line is one call the loop made on its scheduler. A schedule recorder and the loop's core switch
// (sched_switch.hpp) both write these lines, so a recording and a live shadow are the same format and replay alike.
#pragma once

#include "banz/core/sched_lines.hpp"
#include "banz/core/sched_trace.hpp"
#include "banz/core/serve/batch_sched.hpp"

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace banz::core::serve::core_events {

namespace ln = banz::core::sched::lines;
using ln::admitted_line;
using ln::cancel_line;
using ln::drafts_line;
using ln::join;
using ln::piece_line;
using ln::slot_line;

// What the serve loop holds beside its scheduler's config.
struct LoopSettings {
    uint32_t launch_rows      = 0u;    // BatchLoop max_batch_rows; 0 = no cap
    bool     drafts_beside    = true;  // false when the loop stops drafts while a prompt reads
    uint32_t mtp_max          = 0u;    // most drafting chats; 0 = no cap
    uint32_t full_piece_every = 0u;    // core TimeShare.full_piece_every; 0 = as the loop today
    std::vector<uint32_t> fill_buckets;    // the loop's bucket fill (its decode buckets); empty = no fill
    uint32_t              fill_lane_rows = 0u;  // most rows a filled writer takes: 1 + SpecDecoder::lane_max_drafts
};

// The drain tail chat buckets and the zero sync cap the loop's plan_step uses (banz/core/serve/adaptive_zos.hpp).
inline std::vector<int64_t> chat_buckets() {
    return std::vector<int64_t>(sched::zos::kDrainBuckets.begin(), sched::zos::kDrainBuckets.end());
}

inline uint32_t zero_sync_max(const sched::SchedConfig& c) {
    return c.zos_policy.enabled ? c.zos_policy.max_decode_concurrency : 0u;
}

inline std::string config_line(const sched::SchedConfig& c, const LoopSettings& l) {
    std::ostringstream os;
    os << "{\"ev\":\"config\",\"max_slots\":" << c.max_slots << ",\"max_positions\":" << c.max_positions
       << ",\"max_launch_rows\":" << l.launch_rows << ",\"solo\":" << c.solo_prefill_budget
       << ",\"conc\":" << c.concurrent_prefill_budget << ",\"max_slot_piece\":" << c.max_slot_prefill_chunk
       << ",\"shortest_first\":" << (c.shortest_remaining_prefill_first ? 1 : 0)
       << ",\"solo_in_one_launch\":0,\"beside\":" << (l.drafts_beside ? 1 : 0) << ",\"batched_max\":" << l.mtp_max
       << ",\"chat_buckets\":" << join(chat_buckets()) << ",\"zero_sync_max\":" << zero_sync_max(c)
       << ",\"full_piece_every\":" << l.full_piece_every;
    if (!l.fill_buckets.empty()) {
        os << ",\"fill_buckets\":" << join(std::vector<int64_t>(l.fill_buckets.begin(), l.fill_buckets.end()))
           << ",\"fill_lane_rows\":" << l.fill_lane_rows << ",\"fill_max_writers\":" << sched::kFillMaxWriters
           << ",\"fill_max_rows\":" << sched::kFillMaxRows;
    }
    os << "}";
    return os.str();
}

// The core SchedConfig of the loop: the config line read back, so a recording, a shadow and this agree by
// construction.
inline banz::core::sched::SchedConfig core_config(const sched::SchedConfig& c, const LoopSettings& l) {
    banz::core::sched::trace::Record r;
    banz::core::sched::trace::parse_line(config_line(c, l), r);
    return banz::core::sched::trace::config_from(r);
}

// One admission call: `status` is the AdmitStatus number, 0 for a chat that got a slot.
struct Arrival {
    uint64_t req;
    uint32_t prompt, max, hint;
    int32_t  aff;
    uint32_t resume;
    int      status;
};

// Every chat of the loop asks one row at arrival; its drafts come in drafts lines.
inline std::string arrive_line(const Arrival& a) {
    return ln::arrive_line(ln::Arrival{a.req, a.prompt, a.max, a.hint, a.aff, a.resume, 1u, a.status});
}

inline std::string token_line(uint32_t slot, bool eos, sched::FinishKind f) {
    return ln::token_line(slot, eos, int(f));
}

// The loop's plan; `rows` holds the rows each planned writer asks for, in plan order.
inline std::string plan_line(const sched::StepPlan& p, const std::vector<int64_t>& rows) {
    std::vector<int64_t> dec, pf;
    for (const auto& d : p.decodes) dec.insert(dec.end(), {d.slot_id, int64_t(d.req_id), d.position});
    for (const auto& f : p.prefills) {
        pf.insert(pf.end(), {f.slot_id, int64_t(f.req_id), f.start_offset, f.chunk_len, f.is_final_chunk ? 1 : 0,
                             f.needs_reset ? 1 : 0});
    }
    std::ostringstream os;
    os << "{\"ev\":\"plan\",\"dec\":" << join(dec) << ",\"rows\":" << join(rows) << ",\"pf\":" << join(pf)
       << ",\"ndec\":" << p.active_decode_count << ",\"npf\":" << p.active_prefill_count
       << ",\"cb\":" << p.padded_decode_bucket << ",\"lower\":" << p.next_lower_bucket
       << ",\"budget\":" << p.effective_prefill_budget << ",\"tokens\":" << p.scheduled_prefill_tokens
       << ",\"zs\":" << (p.zos.zero_overhead_sync ? 1 : 0) << "}";
    return os.str();
}

}  // namespace banz::core::serve::core_events
