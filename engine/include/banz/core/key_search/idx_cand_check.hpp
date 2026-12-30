#pragma once
// Key indexer past 16,384 positions: byte check of the dense candidate scores (idx_cand_dense.hpp,
// the matrix engine path) against today's TPC idx_score_bf16 fallback, BANZ_DSV41_IDX_CAND_DENSE_CHECK=1 with
// BANZ_DSV41_IDX_CAND_DENSE=1, default off. In check mode the dense chain gathers into its own scratch; the fallback
// still writes the layer's scores, so the step reads exactly today's bytes. One [CAND_CHECK] line a layer says whether
// the two score sets are the same bytes; SAME on every layer and piece is the proof the dense path may replace the
// fallback (about 336 ms a piece from 16K on, core round 13). Diagnostic: the check reads 2 x S x R x 2 B a layer.
#include "banz/core/switch_text.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

namespace banz::core::key_search::cand_check {

inline bool on() noexcept {
    static const bool v = [] {
        return ::banz::core::sw::is_one("BANZ_DSV41_IDX_CAND_DENSE_CHECK");
    }();
    return v;
}

// The reach arguments of the layer's select launch (idx_select_bf16 SRFs ratio, use_cand, mc).
struct Reach {
    uint32_t ratio    = 1u;
    uint32_t use_cand = 0u;
    uint32_t mc       = 0u;
};

// The slots idx_select_bf16 mode 0 reads of a row (kernels/src/banz_dsv41_idx_select_bf16.c:226-233): C = (pos + 1) /
// ratio, n = C or 8 x min(ceil(C / 8), mc) with candidates; 0 for a padding row (skipped) or a reach past S (no pick).
inline uint32_t row_reach(int32_t pos, uint32_t s, const Reach& rc) noexcept {
    if (pos < 0) return 0u;
    const uint32_t c = (static_cast<uint32_t>(pos) + 1u) / std::max(1u, rc.ratio);
    const uint32_t n = rc.use_cand != 0u ? 8u * std::min((c + 7u) / 8u, rc.mc) : c;
    return n > s ? 0u : n;
}

// The picks the kernel takes of a row: K = min(C, topk), 0 for a padding row.
inline uint32_t row_k(int32_t pos, uint32_t topk, const Reach& rc) noexcept {
    if (pos < 0) return 0u;
    return std::min((static_cast<uint32_t>(pos) + 1u) / std::max(1u, rc.ratio), topk);
}

// A step past 16K: some row's reach (pos + 1) is above 16,384, where the candidate lists start to differ across rows.
inline bool past_16k(const int32_t* positions, size_t count) noexcept {
    if (positions == nullptr) return false;
    for (size_t r = 0u; r < count; ++r)
        if (positions[r] >= 16384) return true;
    return false;
}

// The layer whose TPC fallback the check waits for, and where its scores are.
struct Pending {
    int32_t  lid       = -1;
    uint32_t s_d       = 0u;   // dense slots scored
    uint32_t s_act     = 0u;   // the layer's slots
    uint32_t rows      = 0u;
    uint64_t scores_va = 0ULL;
    uint64_t step      = 0u;   // the step the layer ran in (Tracker's count)
    uint64_t positions_va = 0ULL;   // positions I32 [rows], -1 a padding row (0: every row is real)
    Reach    reach{};               // the select launch's reach arguments
};

// A layer the check could not compare, with the reason (a refused dense path, an entry another path took or a later
// layer replaced, or the step ended first). The session's judge fails on any such line.
inline std::string not_compared(int32_t lid, uint64_t step, uint32_t s_act, const std::string& why) {
    return "[CAND_CHECK] L" + std::to_string(lid) + " step=" + std::to_string(step) + " s_act=" + std::to_string(s_act) +
           ": not compared (" + why + ")";
}

// The one layer whose TPC fallback the check waits for. Every entry ends as a compare (take) or as a not compared
// line (arm over a waiting entry, drop, end of the step); the returned line is "" when there is nothing to say.
class Tracker {
public:
    std::string arm(Pending p) {
        p.step = step_;
        seen(p.lid);
        std::string line = waiting_ ? not_compared(p_.lid, p_.step, p_.s_act, "replaced by L" + std::to_string(p.lid)) : "";
        p_       = p;
        waiting_ = true;
        return line;
    }
    bool    waiting(int32_t lid) const noexcept { return waiting_ && p_.lid == lid; }
    Pending take() noexcept {
        waiting_ = false;
        return p_;
    }
    std::string drop(int32_t lid, const std::string& why) {
        if (!waiting(lid)) return std::string();
        waiting_ = false;
        return not_compared(p_.lid, p_.step, p_.s_act, why);
    }
    std::string end_step() {
        std::string line = waiting_ ? not_compared(p_.lid, p_.step, p_.s_act, "the step ended before its fallback") : "";
        waiting_ = false;
        ++step_;
        return line;
    }
    uint64_t step() const noexcept { return step_; }
    void     reset() noexcept { waiting_ = false; }

    // A layer the check has armed or seen refused: from then on every fallback of it past 16,384 positions is expected
    // to end a waiting entry.
    void seen(int32_t lid) {
        if (std::find(seen_.begin(), seen_.end(), lid) == seen_.end()) seen_.push_back(lid);
    }
    // A refused dense path: the layer counts as checked and its fallback this step is already said.
    std::string refuse(int32_t lid, uint32_t s_act, const std::string& why) {
        seen(lid);
        refused_lid_ = lid, refused_step_ = step_;
        return not_compared(lid, step_, s_act, why);
    }
    // After a fallback of `lid` that ended no entry: the not compared line when one was expected, else "". past: the
    // step is past 16K where the matrix indexer covers the layer (past_16k); s_act cannot say it (8 x mc caps it).
    std::string missing(int32_t lid, uint32_t s_act, bool past) {
        if (refused_lid_ == lid && refused_step_ == step_) {
            refused_lid_ = -1;
            return std::string();
        }
        if (!past || std::find(seen_.begin(), seen_.end(), lid) == seen_.end()) return std::string();
        return not_compared(lid, step_, s_act, "the fallback ran with no dense entry");
    }

private:
    std::vector<int32_t> seen_{};
    int32_t  refused_lid_  = -1;
    uint64_t refused_step_ = 0u;
    Pending  p_{};
    bool     waiting_ = false;
    uint64_t step_    = 0u;
};

struct Diff {
    uint64_t values    = 0u;
    uint64_t differ    = 0u;   // values whose bits differ
    uint64_t one_step  = 0u;   // of them one BF16 step apart
    uint32_t max_steps = 0u;   // largest distance in BF16 steps (NaN pairs count 0)
    int64_t  first     = -1;   // first differing index
    uint32_t real      = 0u;   // rows compared (compare_read: the rows select reads)
};

// A BF16 value on one line of integers, so that neighbours differ by 1 (+0 and -0 both at 0x8000).
inline uint32_t ordered(uint16_t b) noexcept {
    return (b & 0x8000u) != 0u ? 0x8000u - (b & 0x7FFFu) : 0x8000u + b;
}

inline bool is_nan(uint16_t b) noexcept { return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u; }

// Counts one value pair at index i.
inline void note_pair(Diff& d, uint16_t want, uint16_t got, size_t i) noexcept {
    if (want == got) return;
    if (d.differ++ == 0u) d.first = static_cast<int64_t>(i);
    if (is_nan(want) || is_nan(got)) return;
    const uint32_t a = ordered(want), b = ordered(got);
    const uint32_t steps = a > b ? a - b : b - a;
    d.one_step += steps == 1u ? 1u : 0u;
    if (steps > d.max_steps) d.max_steps = steps;
}

inline Diff compare_bf16(const uint16_t* want, const uint16_t* got, size_t n) noexcept {
    Diff d;
    if (want == nullptr || got == nullptr) return d;
    d.values = n;
    for (size_t i = 0u; i < n; ++i) note_pair(d, want[i], got[i], i);
    return d;
}

// The scores select reads: [S, R] with the slot innermost (row r at r x S), each real row below its reach; padding
// rows and slots past the reach are never read. positions nullptr: every row, every slot.
inline Diff compare_read(const uint16_t* want, const uint16_t* got, uint32_t s, uint32_t rows,
                         const int32_t* positions, const Reach& rc) noexcept {
    Diff d;
    if (want == nullptr || got == nullptr) return d;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (positions != nullptr && positions[r] < 0) continue;
        const uint32_t n = positions == nullptr ? s : row_reach(positions[r], s, rc);
        ++d.real;
        d.values += n;
        const size_t base = size_t(r) * s;
        for (uint32_t i = 0u; i < n; ++i) note_pair(d, want[base + i], got[base + i], base + i);
    }
    return d;
}

// One log line; index i of the [S, R] scores is row i / S, slot i % S.
inline std::string report(int32_t lid, uint64_t step, uint32_t s_d, uint32_t s_act, uint32_t rows, const Diff& d) {
    std::string line = "[CAND_CHECK] L" + std::to_string(lid) + " step=" + std::to_string(step) + " s_act=" +
                       std::to_string(s_act) + " dense=" + std::to_string(s_d) + " rows=" + std::to_string(rows) +
                       " real=" + std::to_string(d.real) + ": " + std::to_string(d.differ) + " of " +
                       std::to_string(d.values) + " read scores differ, " + (d.differ == 0u ? "SAME" : "DIFF");
    if (d.differ == 0u || s_act == 0u) return line;
    const uint64_t f = static_cast<uint64_t>(d.first);
    return line + " (one step " + std::to_string(d.one_step) + ", at most " + std::to_string(d.max_steps) +
           " steps, first row " + std::to_string(f / s_act) + " slot " + std::to_string(f % s_act) + ")";
}

// ---- Picks: what the select kernel would take from each score set (banz_dsv41_idx_select_bf16.c mode 0) ----

constexpr uint16_t kNegInfBf16 = 0xFF80u;
constexpr uint32_t kTopK       = 512u;

// The keys a switch's text asks the indexer to keep a row, exactly "256" or "384". Unset or any other text: kTopK, the
// model's own count, and nothing changes.
inline uint32_t dsa_topk_of(const char* text) noexcept {
    if (text != nullptr && std::strcmp(text, "256") == 0) return 256u;
    if (text != nullptr && std::strcmp(text, "384") == 0) return 384u;
    return kTopK;
}
// The keys the indexer of this program keeps a row. The session that makes its graphs for fewer keys says so with
// use_dsa_topk, once, while the program starts; a program without one keeps kTopK.
inline uint32_t& dsa_topk_slot() noexcept {
    static uint32_t keys = kTopK;
    return keys;
}
inline uint32_t dsa_topk() noexcept { return dsa_topk_slot(); }
inline uint32_t use_dsa_topk(const char* text) noexcept { return dsa_topk_slot() = dsa_topk_of(text); }

// Rank key of the select order: NaN above +inf, then value (ordered() puts -0 and +0 both at 0x8000).
inline uint32_t select_key(uint16_t b) noexcept { return is_nan(b) ? 0x10000u : ordered(b); }

// Slots below n of one row (its scores at `row`) that are not -inf.
inline uint32_t valid_in_row(const uint16_t* row, uint32_t n) noexcept {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < n; ++i) v += row[i] != kNegInfBf16 ? 1u : 0u;
    return v;
}

// The k slots below n of one row the select keeps, ascending: key descending, the lowest slot first on equal keys.
inline std::vector<uint32_t> top_k_row(const uint16_t* row, uint32_t n, uint32_t k) {
    std::vector<uint32_t> idx(n);
    for (uint32_t i = 0u; i < n; ++i) idx[i] = i;
    const uint32_t take = std::min(k, n);
    auto before = [&](uint32_t a, uint32_t b) {
        const uint32_t ka = select_key(row[a]), kb = select_key(row[b]);
        return ka != kb ? ka > kb : a < b;
    };
    std::nth_element(idx.begin(), idx.begin() + take - (take > 0u ? 1 : 0), idx.end(), before);
    idx.resize(take);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Row r of [S, R] scores (slot innermost), every slot.
inline uint32_t valid_slots(const uint16_t* scores, uint32_t s, uint32_t /*rows*/, uint32_t r) noexcept {
    return valid_in_row(scores + size_t(r) * s, s);
}

inline std::vector<uint32_t> top_k(const uint16_t* scores, uint32_t s, uint32_t /*rows*/, uint32_t r, uint32_t k) {
    return top_k_row(scores + size_t(r) * s, s, k);
}

struct PickDiff {
    uint32_t row = 0u, slot = 0u;
    bool     in_today = false;   // picked by today's search only (else by the dense one only)
    uint16_t today = 0u, dense = 0u, cut_today = 0u, cut_dense = 0u;
    uint32_t gap = 0u;           // today against dense score of this key, BF16 steps
    bool     tie = false;
};

// A tie: the key sits at the cut value in both searches and both cuts are the same value, so only the order of
// equal scores can move it.
inline bool is_tie(const PickDiff& p) noexcept {
    return p.today == p.cut_today && p.dense == p.cut_dense && p.cut_today == p.cut_dense;
}

struct PickReport {
    uint32_t rows = 0u, rows_differ = 0u, rows_ties_only = 0u, rows_valid_differ = 0u, picks_differ = 0u;
    uint32_t max_gap = 0u;
    std::vector<PickDiff> diffs;
};

inline uint32_t steps(uint16_t a, uint16_t b) noexcept {
    if (is_nan(a) || is_nan(b)) return 0u;
    const uint32_t x = ordered(a), y = ordered(b);
    return x > y ? x - y : y - x;
}

// The k-th kept score of a row: the lowest key among the kept slots.
inline uint16_t cut_of(const uint16_t* row, const std::vector<uint32_t>& kept) {
    uint16_t cut = 0u;
    uint32_t low = UINT32_MAX;
    for (uint32_t sl : kept) {
        const uint16_t v = row[sl];
        if (select_key(v) < low) low = select_key(v), cut = v;
    }
    return cut;
}

// today and dense: row r's scores in each set.
inline void add_row_diffs(PickReport& rep, const uint16_t* today, const uint16_t* dense, uint32_t r,
                          const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    std::vector<uint32_t> only_a, only_b;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(only_a));
    std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(only_b));
    if (only_a.empty() && only_b.empty()) return;
    const uint16_t ca = cut_of(today, a), cb = cut_of(dense, b);
    bool all_ties = true;
    for (int side = 0; side < 2; ++side) {
        for (uint32_t sl : side == 0 ? only_a : only_b) {
            PickDiff p;
            p.row = r, p.slot = sl, p.in_today = side == 0;
            p.today = today[sl], p.dense = dense[sl];
            p.cut_today = ca, p.cut_dense = cb, p.gap = steps(p.today, p.dense), p.tie = is_tie(p);
            all_ties = all_ties && p.tie;
            rep.max_gap = std::max(rep.max_gap, p.gap);
            rep.diffs.push_back(p);
        }
    }
    std::sort(rep.diffs.end() - long(only_a.size() + only_b.size()), rep.diffs.end(),
              [](const PickDiff& x, const PickDiff& y) { return x.slot < y.slot; });
    ++rep.rows_differ;
    rep.rows_ties_only += all_ties ? 1u : 0u;
    rep.picks_differ += uint32_t(only_a.size() + only_b.size());
}

// Picks of both score sets as select takes them: every row that is not padding (positions -1; nullptr: every row
// is real and reads all s slots), K = min(C, topk) of the slots below the row's reach.
inline PickReport compare_picks(const uint16_t* today, const uint16_t* dense, uint32_t s, uint32_t rows,
                                const int32_t* positions, uint32_t topk = kTopK, const Reach& rc = Reach{}) {
    PickReport rep;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (positions != nullptr && positions[r] < 0) continue;
        ++rep.rows;
        const uint32_t n = positions == nullptr ? s : row_reach(positions[r], s, rc);
        const uint32_t k = std::min(n, positions == nullptr ? topk : row_k(positions[r], topk, rc));
        const uint16_t* tr = today + size_t(r) * s;
        const uint16_t* dr = dense + size_t(r) * s;
        rep.rows_valid_differ += valid_in_row(tr, n) != valid_in_row(dr, n) ? 1u : 0u;
        add_row_diffs(rep, tr, dr, r, top_k_row(tr, n, k), top_k_row(dr, n, k));
    }
    return rep;
}

inline std::string hex16(uint16_t v) {
    char b[8];
    std::snprintf(b, sizeof b, "0x%04x", unsigned(v));
    return b;
}

// One line a layer: AGREE (the same picks in every row) or LOSES.
inline std::string picks_report(int32_t lid, uint64_t step, const PickReport& p) {
    // The select order is fixed (key descending, lowest slot first): equal scores give equal picks, so any differing
    // pick, a tie one too, means attention reads another key. The tie count stays as information.
    const char* verdict = p.rows_differ == 0u && p.rows_valid_differ == 0u ? "AGREE" : "LOSES";
    return "[CAND_PICKS] L" + std::to_string(lid) + " step=" + std::to_string(step) + ": picks differ in " +
           std::to_string(p.rows_differ) + " of " + std::to_string(p.rows) + " rows (" + std::to_string(p.picks_differ) +
           " picks, " + std::to_string(p.rows_ties_only) + " rows ties only, valid slots differ in " +
           std::to_string(p.rows_valid_differ) + " rows), largest gap " + std::to_string(p.max_gap) + " steps, " +
           verdict;
}

inline std::string pick_line(int32_t lid, uint64_t step, const PickDiff& d) {
    return "[CAND_PICKS] L" + std::to_string(lid) + " step=" + std::to_string(step) + " row " + std::to_string(d.row) +
           " slot " + std::to_string(d.slot) + (d.in_today ? " today-only" : " dense-only") + " today=" +
           hex16(d.today) + " dense=" + hex16(d.dense) + " cut today=" + hex16(d.cut_today) + " dense=" +
           hex16(d.cut_dense) + " gap=" + std::to_string(d.gap) + " tie=" + (d.tie ? "1" : "0");
}

// A line of rank `rank`: the tag, then "r<rank>" ("[CAND_CHECK] r2 L28 ..."); "" stays "".
inline std::string rank_line(const std::string& line, uint32_t rank) {
    const size_t tag = line.find("] ");
    if (line.empty() || tag == std::string::npos) return line;
    return line.substr(0u, tag + 2u) + "r" + std::to_string(rank) + " " + line.substr(tag + 2u);
}

// Every line one rank says for one compared layer: the [CAND_CHECK] line, and on any score difference the
// [CAND_PICKS] summary and its first 8 differing picks, all over the scores select reads (compare_read). want:
// today's fallback scores, got: the dense ones, positions: I32 [rows] or nullptr, rc: the select launch's reach.
// No rank tag: the caller's say_check puts it in once.
inline std::vector<std::string> layer_lines(int32_t lid, uint64_t step, uint32_t s_d, uint32_t s_act, uint32_t rows,
                                            const uint16_t* want, const uint16_t* got, const int32_t* positions,
                                            const Reach& rc, uint32_t topk = kTopK, PickReport* picks_out = nullptr) {
    const Diff d = compare_read(want, got, s_act, rows, positions, rc);
    std::vector<std::string> out{report(lid, step, s_d, s_act, rows, d)};
    if (d.differ == 0u) return out;
    PickReport rep = compare_picks(want, got, s_act, rows, positions, topk, rc);
    out.push_back(picks_report(lid, step, rep));
    for (size_t i = 0u; i < rep.diffs.size() && i < 8u; ++i) out.push_back(pick_line(lid, step, rep.diffs[i]));
    if (picks_out != nullptr) *picks_out = std::move(rep);
    return out;
}

// Every differing pick as a tab separated line in $BANZ_DSV41_IDX_CAND_CHECK_DIR/picks_r<rank>.tsv (unset: no
// file); at most 2,000,000 lines a rank, then one line says the rest were cut.
inline void dump_picks(int32_t lid, uint64_t step, uint32_t rank, const PickReport& p) {
    thread_local uint64_t written = 0u;
    const char*           dir     = std::getenv("BANZ_DSV41_IDX_CAND_CHECK_DIR");
    if (dir == nullptr || dir[0] == '\0' || p.diffs.empty() || written > 2000000u) return;
    std::FILE* f = std::fopen((std::string(dir) + "/picks_r" + std::to_string(rank) + ".tsv").c_str(), "a");
    if (f == nullptr) return;
    for (const PickDiff& d : p.diffs) {
        if (++written > 2000000u) {
            std::fprintf(f, "# cut after 2000000 lines\n");
            break;
        }
        std::fprintf(f, "%u\t%d\t%llu\t%u\t%u\t%s\t%s\t%s\t%s\t%s\t%u\t%d\n", rank, lid, (unsigned long long)step, d.row, d.slot,
                     d.in_today ? "today" : "dense", hex16(d.today).c_str(), hex16(d.dense).c_str(),
                     hex16(d.cut_today).c_str(), hex16(d.cut_dense).c_str(), d.gap, d.tie ? 1 : 0);
    }
    std::fclose(f);
}

}  // namespace banz::core::key_search::cand_check
