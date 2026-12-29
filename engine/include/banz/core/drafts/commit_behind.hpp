// Common core: the drafter's commit queued on the cards right behind the check step (switch BANZ_CORE_DRAFT_BEHIND,
// level 1; sheet core/sheets/draft_behind_verify.md piece 1). Today the server reads the check's taps, accepts, and at
// the next draft flushes the kept rows into the drafter's ring. Behind the check, every card commits ALL rows the check
// just wrote, from its own taps, before the server has accepted anything; the accept then only moves the committed
// length. A row past the kept count is a loose row: it holds a rejected guess's state until the next commit writes the
// same position again, and no reader looks at it before that (the discard rule, banz/core/step_chain.hpp, ring rows).
// This file plans those commits and settles them; it knows no model: rows, positions, ring size and window come from
// the caller, and every card plans the same rows from the same inputs.
#pragma once

#include "banz/core/ab_switch.hpp"
#include "banz/core/step_chain.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::drafts::behind {

inline constexpr const char* kLever      = "BANZ_CORE_DRAFT_BEHIND";
inline constexpr uint32_t    kLevelOff   = 0u;
inline constexpr uint32_t    kLevelCommit = 1u;  // piece 1: the commit of all rows behind the check

// The lever's level: unset, empty or "0" is off, "1" is piece 1. Levels 2 to 4 (card accept, draft plan from card
// memory, card top k) are not built and are refused, as is any other text; false with `err` then.
inline bool parse_level(const char* text, uint32_t& level, std::string* err) {
    level = kLevelOff;
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "0") == 0) return true;
    if (std::strcmp(text, "1") == 0) return (level = kLevelCommit), true;
    if (err != nullptr) {
        *err = std::string(kLever) + "=" + text + ": only 0 (off) or 1 (commit behind the check) is built";
    }
    return false;
}

// Off and piece 1 may take turns in one start (core/ab_turns.hpp): a check's commit is planned and settled per check.
inline ab::Live<bool> g_turns{kLever, ab::parse_01};

inline bool level_from_env(uint32_t& level, std::string* err) { return parse_level(std::getenv(kLever), level, err); }

// The drafter's ring of one chat: rows reused modulo `ring_rows`, a draft reads back the newest `window` positions.
struct Ring {
    uint32_t ring_rows = 0u;
    uint32_t window    = 0u;
};

// One chat of the check: its drafter ring holds positions below `committed`; the check wrote `rows` rows at positions
// `first` .. first + rows - 1, each with its tap on every card.
struct Chat {
    uint32_t slot      = 0u;
    uint64_t committed = 0u;
    uint64_t first     = 0u;
    uint32_t rows      = 0u;
};

struct Row {
    uint32_t slot     = 0u;
    uint64_t position = 0u;
    uint32_t check_row = 0u;  // the row of the check whose tap it commits
};

struct Chunk {
    uint32_t offset    = 0u;  // into CommitPlan::rows
    uint32_t count     = 0u;
    uint32_t plan_rows = 0u;  // the commit plan size that takes it (smallest of the caller's sizes >= count)
};

struct Fallback {
    uint32_t    slot = 0u;
    std::string why;
};

struct CommitPlan {
    std::vector<Row>      rows;
    std::vector<Chunk>    chunks;
    std::vector<Fallback> fallbacks;  // chats the server flushes as today
};

// Why `chat` cannot take the commit behind the check in `ring`; empty when it can.
inline std::string refusal(const Chat& chat, const Ring& ring) {
    if (chat.rows == 0u) return "no rows";
    if (chat.first != chat.committed) return "rows between the committed length and the check are not committed";
    const step_chain::StateRegion region{step_chain::StateKind::kRing, ring.ring_rows, ring.window};
    const step_chain::QueuedWrite last{chat.first + chat.rows - 1u, 0u};
    const step_chain::Verdict     v = step_chain::check_write(region, last, chat.committed, 0u);
    return v == step_chain::Verdict::kAllowed ? std::string() : step_chain::verdict_name(v);
}

// The smallest of `plan_sizes` (ascending) that holds `count` rows; 0 when none does.
inline uint32_t plan_for(uint32_t count, const std::vector<uint32_t>& plan_sizes) {
    for (uint32_t size : plan_sizes) {
        if (size >= count) return size;
    }
    return 0u;
}

// Cuts `rows` into launches of at most the largest plan size, each on the smallest plan that holds it.
inline std::vector<Chunk> chunks_of(size_t rows, const std::vector<uint32_t>& plan_sizes) {
    std::vector<Chunk> out;
    if (plan_sizes.empty()) return out;
    const uint32_t most = plan_sizes.back();
    for (size_t off = 0u; off < rows; off += most) {
        const uint32_t n = static_cast<uint32_t>(rows - off < most ? rows - off : most);
        out.push_back(Chunk{static_cast<uint32_t>(off), n, plan_for(n, plan_sizes)});
    }
    return out;
}

// The commit of every check row of every chat that may take it, in chat order and position order; a chat that may
// not is listed in `fallbacks` with the reason and keeps today's flush. Rows of one chat stay in one run.
inline CommitPlan plan_commit(const std::vector<Chat>& chats, const Ring& ring, const std::vector<uint32_t>& plan_sizes) {
    CommitPlan plan;
    for (const Chat& chat : chats) {
        std::string why = refusal(chat, ring);
        if (why.empty() && plan_for(chat.rows, plan_sizes) == 0u) why = "more rows than the largest commit plan";
        if (!why.empty()) {
            plan.fallbacks.push_back(Fallback{chat.slot, std::move(why)});
            continue;
        }
        for (uint32_t r = 0u; r < chat.rows; ++r) plan.rows.push_back(Row{chat.slot, chat.first + r, r});
    }
    plan.chunks = chunks_of(plan.rows.size(), plan_sizes);
    return plan;
}

// After the accept: the ring holds `first` .. first + kept - 1 for good; rows from there to first + rows - 1 are
// loose until the next commit writes them again. `kept` counts the accepted rows (0 for a failed or dropped step).
struct Settled {
    uint64_t committed  = 0u;
    uint64_t loose_from = 0u;
    uint64_t loose_end  = 0u;  // one past the last loose position; equal to loose_from when none
};

inline bool settle(const Chat& chat, uint32_t kept, Settled& out, std::string* err) {
    if (kept > chat.rows) {
        if (err != nullptr) *err = "kept " + std::to_string(kept) + " of " + std::to_string(chat.rows) + " rows";
        return false;
    }
    out.committed  = chat.first + kept;
    out.loose_from = out.committed;
    out.loose_end  = chat.first + chat.rows;
    return true;
}

// Whether the next draft can meet no loose row: it computes position `committed` over the newest `window` positions,
// itself included; a loose position x shares its ring row with x - ring_rows, which that reader needs while
// x - ring_rows >= committed - window + 1 (the same bound as step_chain::ring_write_end).
inline bool reads_clean(const Ring& ring, const Settled& s) {
    if (ring.window == 0u || ring.ring_rows < ring.window) return false;
    return s.loose_end <= s.committed + (ring.ring_rows - ring.window) + 1u;
}

// ---- the tap rows on the card: which launch rows of the check feed which commit rows ----

// One row of a check launch that left a tap on the card: its row in the launch, chat slot and position.
struct LaunchRow {
    uint32_t row      = 0u;
    uint32_t slot     = 0u;
    uint64_t position = 0u;
};

// Launch rows `launch_first` .. + count - 1 feed commit rows `commit_first` .. + count - 1 of one chunk.
struct CopyRun {
    uint32_t launch_first = 0u;
    uint32_t commit_first = 0u;  // inside the chunk
    uint32_t count        = 0u;
};

// The copy runs of chunk `chunk` of `plan`: each planned row found in `launch` (by slot and position), consecutive
// launch rows that feed consecutive commit rows joined into one run. False with `err` when a planned row of the chunk
// has no launch row (the plan and the launch disagree: the caller must not commit).
inline bool copy_runs(const std::vector<LaunchRow>& launch, const CommitPlan& plan, size_t chunk,
                      std::vector<CopyRun>& out, std::string* err) {
    out.clear();
    if (chunk >= plan.chunks.size()) {
        if (err != nullptr) *err = "no chunk " + std::to_string(chunk);
        return false;
    }
    const Chunk& c = plan.chunks[chunk];
    for (uint32_t k = 0u; k < c.count; ++k) {
        const Row& want = plan.rows[c.offset + k];
        uint32_t   at   = UINT32_MAX;
        for (const LaunchRow& l : launch) {
            if (l.slot == want.slot && l.position == want.position) at = l.row;
        }
        if (at == UINT32_MAX) {
            if (err != nullptr) {
                *err = "slot " + std::to_string(want.slot) + " position " + std::to_string(want.position) +
                       " has no tap row in the launch";
            }
            return false;
        }
        if (!out.empty() && out.back().launch_first + out.back().count == at &&
            out.back().commit_first + out.back().count == k) {
            ++out.back().count;
        } else {
            out.push_back(CopyRun{at, k, 1u});
        }
    }
    return true;
}

// ---- the server's books: what the ring holds after a commit behind the check ----

// Per slot, the check rows a commit behind the check wrote and the accept has not settled yet. After the check the
// caller marks those positions as holding nothing committed (loose); the accept of the same check marks the kept ones
// committed; anything else (a failed step, a cancel, another position) leaves them loose and is dropped.
class Pending {
public:
    void wrote(uint32_t slot, uint64_t first, uint32_t rows) {
        if (slot >= open_.size()) open_.resize(slot + 1u);
        open_[slot] = Open{true, first, rows};
    }
    void drop(uint32_t slot) {
        if (slot < open_.size()) open_[slot] = Open{};
    }
    bool open(uint32_t slot) const { return slot < open_.size() && open_[slot].on; }
    // The settle of `slot` at check position `p` keeping `kept` rows: true with the positions to mark committed when
    // it is the open check of that slot; false when nothing is open or it is another check (the rows stay loose).
    bool take(uint32_t slot, uint64_t p, uint32_t kept, Settled& out, std::string* err) {
        if (!open(slot)) return false;
        const Open o = open_[slot];
        open_[slot]  = Open{};
        if (o.first != p) {
            if (err != nullptr) *err = "settle at " + std::to_string(p) + ", check at " + std::to_string(o.first);
            return false;
        }
        return settle(Chat{slot, o.first, o.first, o.rows}, kept, out, err);
    }

private:
    struct Open {
        bool     on    = false;
        uint64_t first = 0u;
        uint32_t rows  = 0u;
    };
    std::vector<Open> open_;
};

}  // namespace banz::core::drafts::behind
