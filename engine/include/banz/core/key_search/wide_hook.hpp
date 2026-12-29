// SPDX-License-Identifier: Apache-2.0
#pragma once
// Thin hook of the wide decode key search (banz/core/idx_wide_plan.hpp) in the step path's index score launch
// (launch_active_idx_op kind 0, after its launch cache). Off (BANZ_DECODE_IDX_MME_WIDE not exactly "1"):
// note_step_rows, note_tables and try_score return at once, nothing is read, kept, logged or launched, so the submits
// are today's byte for byte. On: the step's rows and host tables are kept a rank thread, each score launch is built
// from idx_score's bound launch (wide_launch.hpp), decided, and run by the executor call
// (wide_exec.hpp) in place of idx_score; every refusal keeps today's TPC idx_score and is noted in the
// refusal log, a card error fails the step.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "banz/core/cand_union.hpp"
#include "banz/core/idx_wide_plan.hpp"
#include "banz/core/refusal_log.hpp"
#include "banz/core/key_search/wide_run.hpp"
#include "banz/core/key_search/wide_launch.hpp"

namespace banz::core::idx_wide {

inline bool on() noexcept {
    static const bool v = banz::core::idx_wide_switch_value();
    return v;
}

// Candidate layers too (BANZ_DECODE_IDX_MME_WIDE_CAND exactly "1", under the main switch). Off: only the dense index
// layers (no candidate list) take the wide path, the first working version; the candidate layers keep the TPC score.
inline bool cand_on() noexcept {
    static const bool v = on() && [] {
        const char* s = std::getenv("BANZ_DECODE_IDX_MME_WIDE_CAND");
        return s != nullptr && std::string_view(s) == "1";
    }();
    return v;
}

// Candidate list read for card runs (BANZ_DECODE_IDX_LIST_READ exactly "1", alone or beside the wide switch): before
// a candidate layer's score, every 16th step at 24 rows or more, rank 0 reads the lists back and prints one
// [IDX_LISTS] line, the union size a chat over the row cap. Two syncs a read: never for speed.
inline bool lists_on() noexcept {
    static const bool v = [] {
        const char* s = std::getenv("BANZ_DECODE_IDX_LIST_READ");
        return s != nullptr && std::string_view(s) == "1";
    }();
    return v;
}

// The step's rows are kept for either switch.
inline bool rows_on() noexcept { return on() || lists_on(); }

inline std::vector<banz::core::IdxWideRow>& step_rows() {
    static thread_local std::vector<banz::core::IdxWideRow> rows;
    return rows;
}

// Steps of this rank thread seen with the switch on (the bound arrays' ring halves go by its parity).
inline uint64_t& step_counter() {
    static thread_local uint64_t n = 0ULL;
    return n;
}

inline uint64_t step_id() { return step_counter(); }

inline TableReader& step_tables() {
    static thread_local TableReader tables;
    return tables;
}

inline banz::core::RefusalLog& refusals() {
    static banz::core::RefusalLog log("wide key search");
    return log;
}

// Keeps this rank's launch rows (slot and position a row) for the step's score launches.
inline void note_step_rows(const int32_t* slots, size_t n_slots, const int32_t* pos, size_t n_pos) {
    if (!rows_on()) return;
    ++step_counter();
    std::vector<banz::core::IdxWideRow>& rows = step_rows();
    rows.clear();
    if (slots == nullptr || pos == nullptr) return;
    const size_t n = n_slots < n_pos ? n_slots : n_pos;
    rows.reserve(n);
    for (size_t i = 0u; i < n; ++i) rows.push_back({slots[i], pos[i]});
}

// Keeps this rank's host block table reader for the step's score launches (no card read back).
inline void note_tables(TableReader tables) {
    if (!on()) return;
    step_tables() = std::move(tables);
}

inline const char* form_label(Form f) noexcept {
    return f == Form::kBatches ? "batches" : (f == Form::kSets ? "sets" : "plain");
}

// "[IDX_WIDE] L<n> takes idx_score: rows=<R> groups=<G> form=<F>", G the chat groups of the launch rows.
inline std::string taken_line(uint32_t layer, const std::vector<banz::core::IdxWideRow>& rows, uint32_t ratio, Form f) {
    char b[128];
    std::snprintf(b, sizeof(b), "[IDX_WIDE] L%u takes idx_score: rows=%zu groups=%zu form=%s", layer, rows.size(),
                  banz::core::idx_wide_groups(rows, ratio).size(), form_label(f));
    return b;
}

struct TakenLog {
    std::mutex                              mu;
    std::set<std::pair<uint32_t, size_t>>   seen;  // (layer, launch rows) printed
    uint64_t                                n = 0u;
};

inline TakenLog& taken_log() {
    static TakenLog t;
    return t;
}

inline uint64_t taken_count() {
    std::lock_guard<std::mutex> g(taken_log().mu);
    return taken_log().n;
}

// Proof lines for card sessions: the first take of each layer and launch row count prints its taken_line, later ones
// are counted, and the count prints again at 1,024, 4,096, 16,384 ... takes. True when the taken line printed.
inline bool note_taken(uint32_t layer, const std::vector<banz::core::IdxWideRow>& rows, uint32_t ratio, Form f) {
    TakenLog&                   t = taken_log();
    std::lock_guard<std::mutex> g(t.mu);
    const uint64_t              n     = ++t.n;
    const bool                  first = t.seen.insert({layer, rows.size()}).second;
    if (first) std::fprintf(stderr, "%s\n", taken_line(layer, rows, ratio, f).c_str());
    if (n >= 1024u && (n & (n - 1u)) == 0u && (n & 0x5555555555555555ULL) != 0u)
        std::fprintf(stderr, "[IDX_WIDE] %llu launches taken\n", static_cast<unsigned long long>(n));
    return first;
}

struct ScoreLaunch {
    uint32_t                     layer   = 0u;
    uint32_t                     ratio   = 0u;
    uint32_t                     slots   = 0u;  // scored slots of the launch
    uint32_t                     heads   = 0u;  // index heads of the model
    uint32_t                     world   = 1u;
    uint32_t                     key_dim = 0u;
    const ::ge::TpcLaunchParams* bound   = nullptr;  // idx_score's launch as prepared (null: refused)
};

inline uint32_t launch_world(const ScoreLaunch& l) noexcept { return l.world == 0u ? 1u : l.world; }

// The core decision's refusal for this launch, empty when it may go on; an executor that is not ready gives its own
// reason when it has one.
inline std::string decide_why(const ScoreLaunch& l, const Exec* x) {
    const bool                 ready = x != nullptr && x->st != nullptr && x->st->ready;
    banz::core::IdxWideInput   in{};
    in.on             = true;
    in.rows           = &step_rows();
    in.ratio          = l.ratio;
    in.slots          = l.slots;
    in.shape          = {l.heads / launch_world(l), l.key_dim, banz::kIdxExecTileSlots, banz::kIdxMmeMaxM, 1u};
    in.sram_free      = exec_sram_bytes();
    in.executor_ready = ready;
    const banz::core::IdxWideRefuse why = banz::core::idx_wide_decide(in).why;
    if (why == banz::core::IdxWideRefuse::kNone) return {};
    const bool own = why == banz::core::IdxWideRefuse::kExecutor && x != nullptr && x->st != nullptr &&
                     !x->st->why.empty();
    return own ? x->st->why : std::string(banz::core::idx_wide_refuse_name(why));
}

// The executor's launch and stable records of a score launch; the refusal reason, empty when they are built.
inline std::string build_score(const ScoreLaunch& l, const Exec* x, banz::IdxMmeLaunch& launch, banz::IdxMmeJobs& j) {
    LaunchIn li{};
    li.bound      = l.bound;
    li.rows       = &step_rows();
    li.slots      = l.slots;
    li.heads      = l.heads;
    li.world      = launch_world(l);
    li.tables     = step_tables();
    std::string why = make_launch(li, launch);
    if (why.empty() && launch.use_cand && !cand_on()) why = "candidate layer";
    if (why.empty()) why = decide_why(l, x);
    if (why.empty()) stable_jobs(launch, j, why);
    return why;
}

// The last launch the wide path took on this rank thread, for the check mode.
struct LastTaken {
    banz::IdxMmeLaunch launch;
    uint32_t           layer = 0u;
};

inline LastTaken& last_taken() {
    static thread_local LastTaken t;
    return t;
}

// kTaken: the executor ran the score in place of idx_score. kRefused: today's TPC score runs (the reason is noted).
// kError: a card error, in `err`; the step fails.
inline Took try_score(const ScoreLaunch& l, Exec* x, std::string& err) {
    if (!on()) return Took::kRefused;
    banz::IdxMmeLaunch launch;
    banz::IdxMmeJobs   j;
    std::string        why = build_score(l, x, launch, j);
    const Took took = why.empty() ? run_score(launch, j, *l.bound, l.layer, *x, why, err) : Took::kRefused;
    if (took == Took::kRefused) refusals().note(why, l.layer);
    if (took == Took::kTaken) note_taken(l.layer, step_rows(), l.ratio, x->form);
    if (took == Took::kTaken) last_taken() = {std::move(launch), l.layer};
    return took;
}

// Check mode for card sessions (BANZ_DECODE_IDX_MME_WIDE_CHECK exactly "1", under the main switch): each taken
// launch's scores are compared on the card with today's TPC score of the same launch. Slow; never for speed.
inline bool check_on() noexcept {
    static const bool v = on() && [] {
        const char* s = std::getenv("BANZ_DECODE_IDX_MME_WIDE_CHECK");
        return s != nullptr && std::string_view(s) == "1";
    }();
    return v;
}

inline size_t score_bytes(uint32_t slots, uint32_t rows) noexcept { return size_t(slots) * rows * 2u; }

// Differing BF16 scores of two [S, R] score tensors (slot fastest): each scored row up to its tile end (what the TPC
// kernel writes), nothing past it, padding rows not at all.
inline uint64_t compare_scores(const uint16_t* a, const uint16_t* b, uint32_t slots, const banz::IdxMmeLaunch& l) {
    uint64_t n = 0u;
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) {
        const uint32_t end = std::min(banz::idx_row_end(l, r), slots);
        for (uint32_t s = 0u; s < end; ++s) n += a[size_t(r) * slots + s] != b[size_t(r) * slots + s] ? 1u : 0u;
    }
    return n;
}

inline banz::core::RefusalLog& checks() {
    static banz::core::RefusalLog log("wide key search check");
    return log;
}

inline constexpr uint32_t kListsMinRows = 24u;
inline constexpr uint64_t kListsEvery   = 16u;

// A candidate layer's launch (use_cand), rank 0, 24 rows or more, every 16th step.
inline bool lists_due(const ::ge::TpcLaunchParams& p, uint32_t rank, size_t rows, uint64_t step) noexcept {
    return p.tensors.size() >= kIdxScoreTensors && p.srfs.size() >= kIdxScoreSrfs && p.srfs[kSrfUseCand] != 0u &&
           rank == 0u && rows >= kListsMinRows && step % kListsEvery == 0u;
}

// "[IDX_LISTS] step S layer L chats C mc M union_over_cap max X min Y each a b c rows R own_max O".
inline std::string lists_line(uint64_t step, uint32_t layer, const std::vector<banz::core::CandUnionStat>& st,
                              uint32_t mc) {
    double   mx = 0.0, mn = st.empty() ? 0.0 : 1e30;
    uint32_t rows = 0u, own = 0u;
    std::string each;
    char        b[32];
    for (const banz::core::CandUnionStat& c : st) {
        const double x = banz::core::cand_union_over_cap(c, mc);
        mx = std::max(mx, x);
        mn = std::min(mn, x);
        rows += c.rows;
        own = std::max(own, c.max_own);
        std::snprintf(b, sizeof(b), " %.2f", x);
        each += b;
    }
    char head[160];
    std::snprintf(head, sizeof(head),
                  "[IDX_LISTS] step %llu layer %u chats %zu mc %u union_over_cap max %.2f min %.2f each",
                  static_cast<unsigned long long>(step), layer, st.size(), mc, mx, mn);
    return head + each + " rows " + std::to_string(rows) + " own_max " + std::to_string(own);
}

// Notes one checked launch: "scores equal" or "scores differ" on its layer.
inline void note_check(uint32_t layer, uint64_t differ) {
    checks().note(differ == 0u ? "scores equal" : "scores differ", layer);
}

}  // namespace banz::core::idx_wide
