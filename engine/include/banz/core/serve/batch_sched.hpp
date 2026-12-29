// SPDX-License-Identifier: Apache-2.0
// The serve loop's slot table and prompt piece scheduler (BatchLoop, banz/core/serve/batch_loop.hpp). Host logic only:
// every writing chat is planned first each step, then the prompt piece budget goes to the reading chats (turn taking,
// or the fewest rows left first), so a long prompt never starves the writers; the writers' row bucket and the zero sync
// choice come from banz/core/serve/adaptive_zos.hpp. Model facts (the position ceiling, the budgets, the slot count)
// come in through SchedConfig from the runner.
#pragma once

#include "banz/core/read_write_order.hpp"
#include "banz/core/serve/adaptive_zos.hpp"
#include "banz/core/serve/prefill_thermal_guard.hpp"
#include "banz/core/tight_step_buckets.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace banz::core::serve::sched {

namespace zos = banz::core::zos;

inline constexpr uint32_t kMinSlots                 = 1u;
inline constexpr uint32_t kMaxSlots                 = 32u;
inline constexpr uint32_t kDefaultSlots             = 24u;
inline constexpr uint32_t kDefaultSoloPrefillBudget = 2048u;
inline constexpr uint32_t kDefaultConcurrentBudget  = 512u;
inline constexpr uint32_t kBaseMaxPositions         = 512u;  // SchedConfig's position ceiling unless the runner sets one
inline constexpr uint32_t kSoloPieceAnywhere        = 0xFFFFFFFFu;  // SlotInfo::solo_until: no cut edge

inline constexpr uint32_t clamp_slots(uint32_t requested) noexcept {
    if (requested < kMinSlots) return kMinSlots;
    if (requested > kMaxSlots) return kMaxSlots;
    return requested;
}

enum class SlotState : uint8_t {
    kFree    = 0u,
    kPrefill = 1u,
    kDecode  = 2u,
};

enum class AdmitStatus : uint8_t {
    kOk               = 0u,
    kFull             = 1u,
    kDuplicateId      = 2u,
    kInvalidPrompt    = 3u,
    kPromptTooLong    = 4u,
    kInvalidMaxTokens = 5u,
};

enum class FinishKind : uint8_t {
    kNone   = 0u,
    kStop   = 1u,
    kLength = 2u,
};

// The rows a read step takes at most while chats wait to write (their next token waits for it): `few_rows` beside up to
// `few` writers, `rows` beside more. 0: the step's whole budget.
struct BesideWriters {
    uint32_t few = 0u, few_rows = 0u, rows = 0u;
    uint32_t cut(uint32_t budget, size_t writers) const noexcept {
        const uint32_t most = writers == 0u ? 0u : writers <= few ? few_rows : rows;
        return most > 0u ? std::min(budget, most) : budget;
    }
};

struct SchedConfig {
    uint32_t               max_slots                 = kDefaultSlots;
    uint32_t               max_positions             = kBaseMaxPositions;
    uint32_t               solo_prefill_budget       = kDefaultSoloPrefillBudget;
    uint32_t               concurrent_prefill_budget = kDefaultConcurrentBudget;
    uint32_t               max_slot_prefill_chunk    = 0u;
    BesideWriters          beside{};
    uint32_t               solo_piece_rows           = 0u;  // BANZ_CORE_SOLO_PIECE (core/serve/solo_piece.hpp); 0: off
    bool                   shortest_remaining_prefill_first = false;
    uint32_t               shortest_beside = 0u;  // k: the same only while chats write, but every k-th step for the oldest
    bool                   ends_apart = false;  // shortest first: a step that ends a prompt starts no piece that does not
    // BANZ_CORE_TIGHT_STEP_BUCKETS: the launch sizes a step may take, rising. The prompt rows beside writers then end the
    // step on one of them (tight::beside_rows). Empty: the budget as it is.
    std::vector<uint32_t>  beside_sizes{};
    bool                                 prefill_chunk_isolate   = false;  // BANZ_CORE_PREFILL_CHUNK_ISOLATE
    uint32_t                             cold_prefill_chunk      = prefill_thermal::kDefaultColdPrefillChunk;
    uint32_t                             cold_prompt_threshold   = prefill_thermal::kDefaultColdPromptThreshold;
    uint32_t                             cold_decode_burst_steps = 1u;
    prefill_thermal::ThermalPolicyConfig thermal_guard{};  // BANZ_CORE_THERMAL_SPEC_GUARD
    zos::AdaptiveZosPolicy               zos_policy{};
};

// The prompts that are read, for a rule that weighs them against the writers (serve/owed_rate.hpp).
struct PromptLoad {
    uint64_t oldest       = 0u;  // the request that came first; 0: none reads
    uint32_t oldest_read  = 0u;  // its rows read so far
    uint32_t writers      = 0u;
    uint64_t rows_read    = 0u;  // of all prompts, since the start
    uint64_t tokens       = 0u;  // the writers wrote, since the start
    uint32_t piece        = 0u;  // prompt rows of a step beside writers by the settings
    struct Reader {
        uint64_t id   = 0u;
        uint32_t rows = 0u;  // in all
    };
    std::vector<Reader> reads{};
};
// Such a rule's word for one step beside writers: whose rows come first, and how many.
struct PromptTurn {
    uint64_t first        = 0u;     // this request before all others; 0: none
    bool     oldest_first = false;  // else the shortest
    uint32_t rows         = 0u;
    bool     one_prompt   = false;  // all from one: the end of a prompt is not filled up with another's rows
};

struct SlotInfo {
    uint32_t  slot_id             = 0u;
    uint64_t  req_id              = 0u;
    SlotState state               = SlotState::kFree;
    uint32_t  prompt_len          = 0u;
    uint32_t  prefilled           = 0u;
    uint32_t  output_tokens       = 0u;
    uint32_t  max_tokens          = 0u;
    uint32_t  prefill_budget_hint = 0u;
    uint32_t  piece_stop          = 0u;  // the slot's next piece ends here (a prefix store mark); 0: none
    uint32_t  solo_until          = kSoloPieceAnywhere;  // its solo pieces end at or below here (the ladder's cut edge)
    uint64_t  order               = 0u;  // of its admission
    uint32_t  first_piece         = 0u;  // the first piece's rows while it reads alone (BANZ_CORE_SHORT_FIRST); 0: full
    int32_t   last_pos            = -1;
    bool      needs_reset         = true;
    bool      cancelled           = false;
    bool      eos_pending         = false;
};

struct ScheduledDecode {
    uint32_t slot_id  = 0u;
    uint64_t req_id   = 0u;
    int32_t  position = 0;
    uint32_t rows     = 0u;  // rows the writer may take (the anchor and its drafts); 0 = the loop decides
};

struct ScheduledPrefill {
    uint32_t slot_id        = 0u;
    uint64_t req_id         = 0u;
    uint32_t start_offset   = 0u;
    uint32_t chunk_len      = 0u;
    bool     is_final_chunk = false;
    bool     needs_reset    = false;
};

// The serve loop's bucket fill (decode_rows): 2 to kFillMaxWriters writers, row buckets up to kFillMaxRows.
inline constexpr uint32_t kFillMaxWriters = 24u;
inline constexpr uint32_t kFillMaxRows    = 96u;

struct StepPlan {
    std::vector<ScheduledDecode>  decodes;
    std::vector<ScheduledPrefill> prefills;
    uint32_t                      fill_to                  = 0u;  // the core's filled row bucket; 0 = loop decides
    uint32_t                      active_decode_count      = 0u;
    uint32_t                      active_prefill_count     = 0u;
    uint32_t                      padded_decode_bucket     = 0u;
    uint32_t                      next_lower_bucket        = 0u;
    uint32_t                      effective_prefill_budget = 0u;
    uint32_t                      scheduled_prefill_tokens = 0u;
    bool                          cold_prefill_isolated    = false;
    bool                          spec_depth_throttled     = false;
    zos::AdaptiveZosDecision      zos{};

    bool empty() const noexcept { return decodes.empty() && prefills.empty(); }
};

class BatchScheduler {
public:
    explicit BatchScheduler(SchedConfig cfg = {}) : cfg_(normalize(cfg)), slots_(cfg_.max_slots) {
        for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
            slots_[i].slot_id = i;
        }
    }

    AdmitStatus admit(uint64_t req_id,
                      uint32_t prompt_len,
                      uint32_t max_tokens,
                      uint32_t prefill_budget_hint = 0u,
                      int32_t slot_affinity = -1,
                      uint32_t* out_slot = nullptr,
                      uint32_t resume_pos = 0u) noexcept {
        if (prompt_len == 0u) return AdmitStatus::kInvalidPrompt;
        if (max_tokens == 0u) return AdmitStatus::kInvalidMaxTokens;
        if (prompt_len >= cfg_.max_positions) return AdmitStatus::kPromptTooLong;
        if (find_slot(req_id).has_value()) return AdmitStatus::kDuplicateId;
        const std::optional<uint32_t> picked = pick_free_slot(slot_affinity);
        if (!picked.has_value()) return AdmitStatus::kFull;
        if (resume_pos > prompt_len) resume_pos = 0u;
        init_slot(*picked, req_id, prompt_len, max_tokens, prefill_budget_hint, resume_pos);
        if (out_slot != nullptr) *out_slot = *picked;
        return AdmitStatus::kOk;
    }

    bool cancel(uint64_t req_id, uint32_t* out_slot = nullptr) noexcept {
        const std::optional<uint32_t> sid = find_slot(req_id);
        if (!sid.has_value()) return false;
        slots_[*sid].cancelled = true;
        if (out_slot != nullptr) *out_slot = *sid;
        return true;
    }

    bool release(uint32_t slot_id) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state == SlotState::kFree) return false;
        SlotInfo fresh{};
        fresh.slot_id   = slot_id;
        slots_[slot_id] = fresh;
        if (active_count_ > 0u) --active_count_;
        return true;
    }

    // Commits `tokens_done` stepped prompt tokens for `slot_id`; promotes to kDecode at prompt end.
    void commit_prefill(uint32_t slot_id, uint32_t tokens_done) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state != SlotState::kPrefill) return;
        SlotInfo& s   = slots_[slot_id];
        const uint32_t rem = s.prompt_len > s.prefilled ? s.prompt_len - s.prefilled : 0u;
        const uint32_t adv = std::min(rem, tokens_done);
        s.prefilled += adv, rows_read_ += adv;
        s.needs_reset = false;
        if (s.prefilled > 0u) s.last_pos = static_cast<int32_t>(s.prefilled - 1u);
        if (s.prefilled >= s.prompt_len) s.state = SlotState::kDecode;
    }

    // The slot's pieces end at prompt position `pos` until it is read past it (0: no stop).
    void set_piece_stop(uint32_t slot_id, uint32_t pos) noexcept {
        if (slot_id < cfg_.max_slots) slots_[slot_id].piece_stop = pos;
    }

    // The slot's solo pieces end at or below prompt position `pos` (kSoloPieceAnywhere: no edge; 0: none).
    void set_solo_until(uint32_t slot_id, uint32_t pos) noexcept {
        if (slot_id < cfg_.max_slots) slots_[slot_id].solo_until = pos;
    }

    // The slot's first piece holds `rows` rows when it reads alone with a whole piece's room (0: a full piece).
    void set_first_piece(uint32_t slot_id, uint32_t rows) noexcept {
        if (slot_id < cfg_.max_slots) slots_[slot_id].first_piece = rows;
    }

    // The rows of a solo piece slot `slot_id` may read from position `from` by its own limits (its prompt, its cut
    // edge, its prefix stop, its piece hint); 0 when it may not or the switch is off. Whether other chats let it is
    // plan_step's part.
    uint32_t solo_piece_at(uint32_t slot_id, uint32_t from) const noexcept {
        const uint32_t rows = cfg_.solo_piece_rows;
        if (rows == 0u || slot_id >= cfg_.max_slots) return 0u;
        const SlotInfo& s = slots_[slot_id];
        if (s.prefill_budget_hint > 0u && s.prefill_budget_hint < rows) return 0u;
        uint64_t end = std::min<uint64_t>(s.prompt_len, s.solo_until);
        if (s.piece_stop > from) end = std::min<uint64_t>(end, s.piece_stop);
        return uint64_t(from) + rows <= end ? rows : 0u;
    }

    // Advances `last_pos` after a decode token at `last_pos + 1` has been executed on the device.
    void commit_decode(uint32_t slot_id) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state != SlotState::kDecode) return;
        ++slots_[slot_id].last_pos, ++tokens_;
    }

    // Records a newly sampled token (either after the final prefill chunk or after a decode step).
    FinishKind record_token(uint32_t slot_id, bool is_eos) noexcept {
        if (slot_id >= cfg_.max_slots || slots_[slot_id].state == SlotState::kFree) return FinishKind::kNone;
        SlotInfo& s = slots_[slot_id];
        ++s.output_tokens;
        if (is_eos) {
            s.eos_pending = true;
            return FinishKind::kStop;
        }
        const uint32_t next_pos = s.last_pos >= 0 ? static_cast<uint32_t>(s.last_pos) + 1u : 0u;
        if (s.output_tokens >= s.max_tokens || next_pos >= cfg_.max_positions) {
            return FinishKind::kLength;
        }
        return FinishKind::kNone;
    }

    PromptLoad prompt_load() const {
        PromptLoad      out;
        const SlotInfo* oldest = nullptr;
        out.rows_read = rows_read_, out.tokens = tokens_, out.piece = cfg_.concurrent_prefill_budget, out.writers = count_state(SlotState::kDecode);
        for (const SlotInfo& s : slots_) {
            if (s.state != SlotState::kPrefill || s.cancelled) continue;
            if (oldest == nullptr || s.order < oldest->order) oldest = &s;
            out.reads.push_back({s.req_id, s.prompt_len});
        }
        if (oldest != nullptr) out.oldest = oldest->req_id, out.oldest_read = oldest->prefilled;
        return out;
    }
    // The next steps beside writers follow `turn`, not shortest_beside and the budget; none: as set up.
    void set_prompt_turn(std::optional<PromptTurn> turn) noexcept { turn_ = turn; }

    void set_thermal_reading(prefill_thermal::ThermalReading reading) noexcept { thermal_reading_ = reading; }
    prefill_thermal::ThermalReading thermal_reading() const noexcept { return thermal_reading_; }
    prefill_thermal::ThermalGuardDecision guard_spec_depth(uint32_t requested_depth) const noexcept {
        return prefill_thermal::apply_thermal_spec_guard(requested_depth, thermal_reading_, cfg_.thermal_guard);
    }
    bool has_pending_cold_prefill() const noexcept {
        for (const SlotInfo& s : slots_) {
            if (s.state == SlotState::kPrefill && !s.cancelled && s.prefilled < s.prompt_len &&
                is_cold_prefill_slot(s)) {
                return true;
            }
        }
        return false;
    }
    bool has_pending_short_prefill() const noexcept {
        for (const SlotInfo& s : slots_) {
            if (s.state == SlotState::kPrefill && !s.cancelled && s.prefilled < s.prompt_len &&
                !is_cold_prefill_slot(s)) {
                return true;
            }
        }
        return false;
    }

    // Builds the next interleaved step: all active decode slots are scheduled first (zero starvation),
    // then remaining prefill budget is distributed round-robin across active prefill slots.
    // When max_launch_rows > 0 and decode slots are active, clamps prefill budget so
    // (reserved_decode_rows + scheduled_prefill_tokens) <= max_launch_rows (avoids 2-launch split).
    // `kind` (BANZ_CORE_RW_ORDER, banz/core/read_write_order.hpp): kMixed plans as above; kRead plans the pieces
    // alone (the writers sit out this one step; the solo budget within the launch rows); kWrite plans the writers
    // alone (no piece). With solo pieces on, a step no chat writes on or waits on and one chat reads gives that
    // reader a solo piece when its limits hold (plan_solo_piece); everything else is planned as above.
    StepPlan plan_step(uint32_t reserved_decode_rows = 0u, uint32_t max_launch_rows = 0u,
                       banz::core::rw::StepKind kind = banz::core::rw::StepKind::kMixed) {
        StepPlan plan{};
        uint32_t eos_pending = 0u;
        collect_decodes(plan, eos_pending);
        const bool nobody_writes = plan.decodes.empty() && eos_pending == 0u;
        if (nobody_writes && kind != banz::core::rw::StepKind::kWrite && plan_solo_piece(plan, max_launch_rows)) {
            apply_policy(plan, eos_pending);
            return plan;
        }
        const size_t writers = plan.decodes.size();
        if (kind == banz::core::rw::StepKind::kRead) {
            plan.decodes.clear();
            plan.active_decode_count = 0u;
        }
        const bool cold_pending = cfg_.prefill_chunk_isolate && has_pending_cold_prefill();
        const bool short_pending = cfg_.prefill_chunk_isolate && has_pending_short_prefill();
        if (cold_pending && kind == banz::core::rw::StepKind::kMixed && !plan.decodes.empty() && !short_pending) {
            plan.cold_prefill_isolated = true;
            if (cold_decode_streak_ < cfg_.cold_decode_burst_steps) {
                ++cold_decode_streak_;
                kind = banz::core::rw::StepKind::kWrite;
            } else {
                cold_decode_streak_ = 0u;
                plan.decodes.clear();
                plan.active_decode_count = 0u;
                kind = banz::core::rw::StepKind::kRead;
            }
        } else if (!cold_pending) {
            cold_decode_streak_ = 0u;
        }
        uint32_t budget = plan.decodes.empty() ? cfg_.solo_prefill_budget : turn_ ? turn_->rows : cfg_.concurrent_prefill_budget;
        if (max_launch_rows > 0u && !plan.decodes.empty()) {
            const uint32_t dec_rows = std::max<uint32_t>(reserved_decode_rows, static_cast<uint32_t>(plan.decodes.size()));
            const uint32_t room = max_launch_rows > dec_rows ? (max_launch_rows - dec_rows) : 0u;
            budget = std::min(budget, room);
        }
        if (!cfg_.beside_sizes.empty() && !plan.decodes.empty() && !turn_) {
            budget = tight::beside_rows(std::max(reserved_decode_rows, uint32_t(plan.decodes.size())), budget, cfg_.beside_sizes);
        }
        if (kind == banz::core::rw::StepKind::kRead && max_launch_rows > 0u) budget = std::min(budget, max_launch_rows);
        if (kind == banz::core::rw::StepKind::kRead) budget = cfg_.beside.cut(budget, writers);
        if (cold_pending && plan.decodes.empty() && kind != banz::core::rw::StepKind::kWrite && !short_pending) {
            budget = std::min(budget, prefill_thermal::clamp_cold_prefill_chunk(cfg_.cold_prefill_chunk));
            plan.cold_prefill_isolated = true;
            cold_decode_streak_ = 0u;
        }
        if (kind == banz::core::rw::StepKind::kWrite) budget = 0u;
        plan.effective_prefill_budget = budget;
        schedule_prefills(plan, budget);
        apply_policy(plan, eos_pending);
        return plan;
    }

    std::optional<uint32_t> find_slot(uint64_t req_id) const noexcept {
        for (const SlotInfo& s : slots_) {
            if (s.state != SlotState::kFree && s.req_id == req_id) return s.slot_id;
        }
        return std::nullopt;
    }

    const SlotInfo& slot(uint32_t slot_id) const noexcept { return slots_[slot_id]; }
    const SchedConfig& config() const noexcept { return cfg_; }
    uint32_t max_slots() const noexcept { return cfg_.max_slots; }
    uint32_t max_positions() const noexcept { return cfg_.max_positions; }
    uint32_t active_count() const noexcept { return active_count_; }
    uint32_t free_count() const noexcept { return cfg_.max_slots - active_count_; }
    bool empty() const noexcept { return active_count_ == 0u; }

    uint32_t count_state(SlotState st) const noexcept {
        uint32_t n = 0u;
        for (const SlotInfo& s : slots_) {
            if (s.state == st && !s.cancelled) ++n;
        }
        return n;
    }

private:
    static SchedConfig normalize(SchedConfig cfg) noexcept {
        cfg.max_slots = clamp_slots(cfg.max_slots);
        if (cfg.max_positions < 2u) cfg.max_positions = 2u;
        if (cfg.solo_prefill_budget == 0u) cfg.solo_prefill_budget = kDefaultSoloPrefillBudget;
        if (cfg.concurrent_prefill_budget == 0u) cfg.concurrent_prefill_budget = kDefaultConcurrentBudget;
        if (cfg.solo_piece_rows <= cfg.solo_prefill_budget) cfg.solo_piece_rows = 0u;  // not larger: off
        cfg.cold_prefill_chunk = prefill_thermal::clamp_cold_prefill_chunk(cfg.cold_prefill_chunk);
        if (cfg.cold_prompt_threshold == 0u) cfg.cold_prompt_threshold = prefill_thermal::kDefaultColdPromptThreshold;
        if (cfg.cold_decode_burst_steps == 0u) cfg.cold_decode_burst_steps = 1u;
        return cfg;
    }

    // The one reader of a step nobody writes or waits on reads a solo piece when the launch holds it and its own
    // limits do (solo_piece_at); false: today's pieces. A second reader, cancelled readers aside, is a chat waiting.
    bool plan_solo_piece(StepPlan& plan, uint32_t max_launch_rows) {
        const uint32_t rows = cfg_.solo_piece_rows;
        if (rows == 0u || plan.active_prefill_count != 1u) return false;
        if (max_launch_rows > 0u && max_launch_rows < rows) return false;
        for (uint32_t idx = 0u; idx < cfg_.max_slots; ++idx) {
            const SlotInfo& s = slots_[idx];
            if (s.state != SlotState::kPrefill || s.cancelled) continue;
            if (solo_piece_at(idx, s.prefilled) == 0u) return false;
            const bool final = s.prefilled + rows == s.prompt_len;
            plan.prefills.push_back(ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, rows, final, s.needs_reset});
            plan.effective_prefill_budget = rows;
            plan.scheduled_prefill_tokens = rows;
            prefill_cursor_               = (idx + 1u) % cfg_.max_slots;
            return true;
        }
        return false;
    }

    std::optional<uint32_t> pick_free_slot(int32_t affinity) const noexcept {
        if (affinity >= 0 && static_cast<uint32_t>(affinity) < cfg_.max_slots) {
            const uint32_t idx = static_cast<uint32_t>(affinity);
            if (slots_[idx].state == SlotState::kFree) return idx;
        }
        for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
            if (slots_[i].state == SlotState::kFree) return i;
        }
        return std::nullopt;
    }

    void init_slot(uint32_t sid,
                   uint64_t req_id,
                   uint32_t prompt_len,
                   uint32_t max_tokens,
                   uint32_t prefill_budget_hint,
                   uint32_t resume_pos = 0u) noexcept {
        SlotInfo& s           = slots_[sid];
        s                     = SlotInfo{};
        s.slot_id             = sid;
        s.req_id              = req_id;
        s.order               = ++admitted_;
        s.state               = (resume_pos >= prompt_len) ? SlotState::kDecode : SlotState::kPrefill;
        s.prompt_len          = prompt_len;
        s.prefilled           = resume_pos;
        s.last_pos            = resume_pos > 0u ? static_cast<int32_t>(resume_pos - 1u) : -1;
        s.needs_reset         = (resume_pos == 0u);
        s.max_tokens          = max_tokens;
        s.prefill_budget_hint = prefill_budget_hint;
        ++active_count_;
    }

    void collect_decodes(StepPlan& plan, uint32_t& eos_pending) const {
        for (const SlotInfo& s : slots_) {
            if (s.state == SlotState::kFree || s.cancelled) continue;
            if (s.state == SlotState::kPrefill) {
                ++plan.active_prefill_count;
                continue;
            }
            if (s.eos_pending) {
                ++eos_pending;
                continue;
            }
            ++plan.active_decode_count;
            plan.decodes.push_back(ScheduledDecode{s.slot_id, s.req_id, s.last_pos + 1, 0u});
        }
    }

    // Rows slot `s` may read this step out of `remaining`: the slot cap, its piece hint and its piece stop cut it.
    bool is_cold_prefill_slot(const SlotInfo& s) const noexcept {
        return s.prompt_len >= cfg_.cold_prompt_threshold;
    }

    uint32_t slot_cap(const SlotInfo& s, uint32_t remaining) const noexcept {
        uint32_t cap = remaining;
        if (cfg_.prefill_chunk_isolate && is_cold_prefill_slot(s)) {
            cap = std::min(cap, cfg_.cold_prefill_chunk);
        }
        if (cfg_.max_slot_prefill_chunk > 0u) cap = std::min(cap, cfg_.max_slot_prefill_chunk);
        if (s.prefill_budget_hint > 0u) cap = std::min(cap, s.prefill_budget_hint);
        if (s.piece_stop > s.prefilled) cap = std::min(cap, s.piece_stop - s.prefilled);
        return cap;
    }

    // slot_cap of a step with `readers` reading chats: a lone reader's first piece is its short one (set_first_piece)
    // when nothing else cuts it below a full piece.
    uint32_t reader_cap(const SlotInfo& s, uint32_t remaining, uint32_t readers) const noexcept {
        const uint32_t cap  = slot_cap(s, remaining);
        const uint32_t full = cfg_.max_slot_prefill_chunk > 0u
                                  ? std::min(cfg_.max_slot_prefill_chunk, cfg_.solo_prefill_budget)
                                  : cfg_.solo_prefill_budget;
        const bool first = s.first_piece > 0u && s.prefilled == 0u && readers == 1u && cap >= full;
        return first ? std::min(cap, s.first_piece) : cap;
    }

    // The slots that read, the fewest rows left first.
    std::vector<uint32_t> shortest_first(uint32_t readers) const {
        std::vector<uint32_t> order;
        order.reserve(readers);
        for (uint32_t idx = 0u; idx < cfg_.max_slots; ++idx) {
            const SlotInfo& s = slots_[idx];
            if (s.state == SlotState::kPrefill && !s.cancelled && s.prefilled < s.prompt_len) {
                order.push_back(idx);
            }
        }
        std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) noexcept {
            const uint32_t ra = slots_[a].prompt_len - slots_[a].prefilled;
            const uint32_t rb = slots_[b].prompt_len - slots_[b].prefilled;
            return ra != rb ? ra < rb : a < b;
        });
        return order;
    }
    // The same, but prompts of like length (the same power of two) in the order they came: by the exact count a seat with a
    // low number that asks again and again would hold back the questions of the others.
    std::vector<uint32_t> short_then_first_come(uint32_t readers) const {
        std::vector<uint32_t> order = shortest_first(readers);
        const auto key = [this](uint32_t i) noexcept { return std::pair{std::bit_width(slots_[i].prompt_len - slots_[i].prefilled - 1u), slots_[i].order}; };
        std::sort(order.begin(), order.end(), [&key](uint32_t a, uint32_t b) noexcept { return key(a) < key(b); });
        return order;
    }
    // Every shortest_beside-th step starts with the prompt that came first: chats that ask again and again do not hold a long
    // prompt back for good.
    void let_oldest_in(std::vector<uint32_t>& order) {
        if (turn_ && turn_->first != 0u) {
            const auto first = std::find_if(order.begin(), order.end(), [this](uint32_t i) noexcept { return slots_[i].req_id == turn_->first; });
            if (first != order.end()) return void(std::rotate(order.begin(), first, first + 1));
        }
        if (turn_ ? !turn_->oldest_first : ++beside_steps_ % cfg_.shortest_beside != 0u) return;
        const auto oldest = std::min_element(order.begin(), order.end(), [this](uint32_t a, uint32_t b) noexcept { return slots_[a].order < slots_[b].order; });
        std::rotate(order.begin(), oldest, oldest + 1);
    }

    void schedule_prefills(StepPlan& plan, uint32_t budget) {
        if (plan.active_prefill_count == 0u || budget == 0u) return;
        uint32_t remaining = budget;
        const bool beside = !cfg_.shortest_remaining_prefill_first && (cfg_.shortest_beside > 0u || turn_) && !plan.decodes.empty();
        if ((cfg_.shortest_remaining_prefill_first || beside) && plan.active_prefill_count > 1u) {
            std::vector<uint32_t> order = beside ? short_then_first_come(plan.active_prefill_count) : shortest_first(plan.active_prefill_count);
            if (beside) let_oldest_in(order);
            for (uint32_t idx : order) {
                if (remaining == 0u || (beside && turn_ && turn_->one_prompt && !plan.prefills.empty())) break;
                const SlotInfo& s = slots_[idx];
                if (cfg_.prefill_chunk_isolate && !plan.decodes.empty() && is_cold_prefill_slot(s)) {
                    plan.cold_prefill_isolated = true;
                    continue;
                }
                const uint32_t chunk = std::min(s.prompt_len - s.prefilled, slot_cap(s, remaining));
                const bool     final = (s.prefilled + chunk == s.prompt_len);
                if (cfg_.ends_apart && !final && !plan.prefills.empty()) break;  // that first token does not wait for it
                plan.prefills.push_back(ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, final, s.needs_reset});
                remaining -= chunk;
                plan.scheduled_prefill_tokens += chunk;
            }
            return;
        }
        uint32_t last_idx  = prefill_cursor_;
        bool     took_any  = false;
        for (uint32_t step = 0u; step < cfg_.max_slots && remaining > 0u; ++step) {
            const uint32_t idx = (prefill_cursor_ + step) % cfg_.max_slots;
            const SlotInfo& s  = slots_[idx];
            if (s.state != SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) continue;
            if (cfg_.prefill_chunk_isolate && !plan.decodes.empty() && is_cold_prefill_slot(s)) {
                plan.cold_prefill_isolated = true;
                continue;
            }
            const uint32_t cap   = reader_cap(s, remaining, plan.active_prefill_count);
            const uint32_t chunk = std::min(s.prompt_len - s.prefilled, cap);
            const bool     final = (s.prefilled + chunk == s.prompt_len);
            plan.prefills.push_back(ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, final, s.needs_reset});
            remaining -= chunk;
            plan.scheduled_prefill_tokens += chunk;
            last_idx = idx;
            took_any = true;
        }
        if (took_any) prefill_cursor_ = (last_idx + 1u) % cfg_.max_slots;
    }

    void apply_policy(StepPlan& plan, uint32_t eos_pending) const noexcept {
        const uint32_t total_dec   = plan.active_decode_count + eos_pending;
        const zos::DrainTailPlan d = zos::plan_drain_tail_buckets(total_dec, eos_pending);
        plan.padded_decode_bucket  = d.active_bucket;
        plan.next_lower_bucket     = d.next_lower_bucket;
        const zos::StepPhase phase = !plan.prefills.empty() ? zos::StepPhase::kPrefill
                                                            : zos::StepPhase::kDecode;
        const uint32_t seqs        = phase == zos::StepPhase::kDecode ? plan.active_decode_count : active_count_;
        plan.zos                   = zos::evaluate_zos(phase, seqs, cfg_.zos_policy);
        if (cfg_.thermal_guard.enabled) {
            plan.spec_depth_throttled = prefill_thermal::apply_thermal_spec_guard(
                                            1u, thermal_reading_, cfg_.thermal_guard).throttled;
        }
    }

    SchedConfig           cfg_;
    std::vector<SlotInfo> slots_;
    uint32_t              active_count_   = 0u;
    uint32_t              prefill_cursor_ = 0u;
    uint64_t              admitted_       = 0u;
    uint64_t              rows_read_      = 0u;  // PromptLoad::rows_read
    uint64_t              tokens_         = 0u;  // PromptLoad::tokens
    std::optional<PromptTurn> turn_;
    uint32_t                        beside_steps_       = 0u;  // planned under shortest_beside with two prompts or more
    uint32_t                        cold_decode_streak_ = 0u;
    prefill_thermal::ThermalReading thermal_reading_{};
};

}  // namespace banz::core::serve::sched

