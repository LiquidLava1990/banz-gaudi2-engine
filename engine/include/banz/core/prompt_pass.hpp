// The exact layer ladder of a fresh prompt, BANZ_PROMPT_LADDER (off by default, any model, any card count). Upper
// layers are the layers from the first one after which every layer keeps only a window of W rows of its own (no layer
// at or above it writes state a later row reads beyond W rows: no kv source, no full attention, no recurrent state).
// For the first token, a prompt row at position p of a prompt of P rows needs the upper layers only while it can still
// reach the rows that count through the windows: the last D rows of the top layer (the drafter's tap rows, 1 without a
// drafter) and the last W rows of every upper layer's window (the decode step reads them). Layer j >= a then needs the
// last D + W x (L - j) rows; rows before E = P - D - W x (L - a) run layers 0..a-1 only (they still write every key a
// later row reads from the lower layers). This module finishes the tree's CPU tested ladder (the YOCO retention
// helper exact_layer_window in tools, kept as a caller) with the tap term and reads a, W and L from the model
// spec, so a model without upper layers (full attention or recurrent layers up to the top) has an empty ladder and
// nothing changes.
// After a ladder prompt the upper windows are right only from resume_floor(E) on: a chat may go on from any position at
// or past it (a normal next turn goes on from the end), never from below it. A later chat sharing a beginning may go
// on from any point the runner's reuse reaches back to (its truncate room R from the rows it fed): with resume_rows R
// the tail grows to max(D, R) + W x (L - a), so the floor is never above P - R and the ladder never reads more than a
// read with it off; a stop saved inside the part that runs every layer moves the end down (ladder_end_keeping).
#pragma once

#include "banz/core/ab_switch.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/layer_graph.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr const char* kPromptLadderEnv = "BANZ_PROMPT_LADDER";

struct PromptLadder {
    uint32_t layers      = 0u;  // L
    uint32_t first_upper = 0u;  // a: layers a..L-1 keep only a window
    uint32_t window      = 0u;  // W
    uint32_t tap_rows    = 0u;  // D: rows of the top layers the drafter reads (at least 1: the last row's logits)
    uint32_t resume_rows = 0u;  // R: last prompt rows a later chat may go on from (the runner's truncate room)

    constexpr bool empty() const noexcept { return window == 0u || layers == 0u || first_upper >= layers; }
};

// Rows of the prompt's end layer `layer` must run (exact by dependency): every row below a, max(D, R) + W x (L - layer)
// from a on (the drafter's rows and every point a later chat may go on from). The YOCO retention helper is the case
// a = 0, D = R = 0.
constexpr uint64_t ladder_rows_at(const PromptLadder& l, uint32_t layer) noexcept {
    if (layer >= l.layers) return 0u;
    if (l.empty() || layer < l.first_upper) return std::numeric_limits<uint64_t>::max();
    return uint64_t(std::max(l.tap_rows, l.resume_rows)) + uint64_t(l.window) * uint64_t(l.layers - layer);
}

// Rows at the prompt's end that run every layer: the ladder's rows at its first upper layer; 0 when empty.
constexpr uint64_t ladder_tail_rows(const PromptLadder& l) noexcept {
    return l.empty() ? 0u : ladder_rows_at(l, l.first_upper);
}

// E: prompt rows before it run the lower layers only; aligned down to `align` rows (0: none) so a prompt read in
// pieces of `align` rows splits on a piece edge. 0: no row skips (an empty ladder or a prompt within the tail).
constexpr uint32_t ladder_end(const PromptLadder& l, uint32_t prompt_len, uint32_t align) noexcept {
    const uint64_t tail = ladder_tail_rows(l);
    if (tail == 0u || prompt_len <= tail) return 0u;
    const uint64_t e = uint64_t(prompt_len) - tail;
    return static_cast<uint32_t>(align > 0u ? e - e % align : e);
}

// The lowest position a chat whose prompt ran the ladder up to `end` may go on from: every upper window row it reads
// is right from there (each upper layer moves the first right row on by W). 0: no limit.
constexpr uint32_t resume_floor(const PromptLadder& l, uint32_t end) noexcept {
    if (end == 0u || l.empty()) return 0u;
    const uint64_t f = uint64_t(end) + uint64_t(l.window) * uint64_t(l.layers - l.first_upper);
    return f > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(f);
}

// The rows a kept point needs below it: the windows of every upper layer and the D drafter rows (the top layers'
// last D rows, whose windows reach W further back): D + W x (L - a).
constexpr uint64_t keep_back_rows(const PromptLadder& l) noexcept {
    return uint64_t(l.tap_rows) + uint64_t(l.window) * uint64_t(l.layers - std::min(l.first_upper, l.layers));
}

// The end of a prompt that keeps stops at `keeps` (picked before the read): a stop at or past the end whose upper
// windows and drafter rows reach below the end (keep_back_rows) moves the end down, on a piece edge, until they are
// right; a stop below the end is left (keeping it would run the upper layers far back). 0: no row skips.
inline uint32_t ladder_end_keeping(const PromptLadder& l, uint32_t prompt_len, uint32_t align,
                                   std::span<const uint32_t> keeps) noexcept {
    const uint32_t end  = ladder_end(l, prompt_len, align);
    const uint64_t back = keep_back_rows(l);
    uint64_t       e    = end;
    for (const uint32_t k : keeps) {
        const uint64_t want = k > back ? k - back : 0u;
        if (end == 0u || k < end || want >= end) continue;
        e = std::min(e, align > 0u ? want - want % align : want);
    }
    return static_cast<uint32_t>(e);
}

// BANZ_CORE_LADDER_LAYERS (off by default): a launch runs only the layers its rows need instead of all of them from E
// on. Upper layer j needs the rows from from + W x (j - a) on, where from (not aligned) is P - tail: the same rows
// ladder_rows_at gives, so every row a later read takes is computed as with the switch off. A row in a launch that
// runs a layer below that row's need writes that layer's window at its own position only, below every read of it.
inline constexpr const char* kLadderLayersEnv = "BANZ_CORE_LADDER_LAYERS";

// The switch value: 0 off; 1 per launch layers with the resume rows the serve gives (every start point kept); 2 the
// same with resume rows = the drafter's tap rows (a later chat may go on only from the last D prompt rows of a fresh
// ladder prompt); 3 value 2 plus the start of the prompt's last message kept (ladder_turn_point), so an edited last
// message, a retry or a side request without it goes on from there. Anything else is 0 and `bad` is set.
inline uint32_t ladder_layers_mode_of(const char* v, bool* bad) noexcept {
    if (bad != nullptr) *bad = false;
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0u;
    if (v[0] >= '1' && v[0] <= '3' && v[1] == '\0') return uint32_t(v[0] - '0');
    if (bad != nullptr) *bad = true;
    return 0u;
}

// The first row the first upper layer needs, not aligned (the end before alignment), for a ladder whose aligned end is
// `end` (ladder_end_keeping): P - tail, lowered so every planned stop at or past the floor of `end` keeps its upper
// windows and its drafter rows (the result is at most the stop less keep_back_rows), never below `end`. 0 when `end`
// is 0 (no row skips).
inline uint32_t ladder_from_keeping(const PromptLadder& l, uint32_t prompt_len, uint32_t end,
                                    std::span<const uint32_t> keeps) noexcept {
    const uint64_t tail = ladder_tail_rows(l);
    if (end == 0u || tail == 0u || prompt_len <= tail) return 0u;
    const uint64_t back  = keep_back_rows(l);
    const uint64_t floor = resume_floor(l, end);
    uint64_t       from  = uint64_t(prompt_len) - tail;
    for (const uint32_t k : keeps) {
        const uint64_t want = k > back ? k - back : 0u;
        if (k >= floor && want < from) from = want;
    }
    return static_cast<uint32_t>(std::max<uint64_t>(from, end));
}

// Layers a prompt row at `pos` must run under a ladder from `from` (ladder_from_keeping): the lower layers below from,
// then one upper layer more every W rows, all of them from from + W x (L - a - 1) on. `from` 0: all layers.
constexpr uint32_t ladder_layers_at(const PromptLadder& l, uint32_t from, uint64_t pos) noexcept {
    if (from == 0u || l.empty()) return l.layers;
    if (pos < from) return l.first_upper;
    const uint64_t k = uint64_t(l.first_upper) + 1u + (pos - from) / l.window;
    return k >= l.layers ? l.layers : static_cast<uint32_t>(k);
}

// A launch row as the per launch layer count sees it: its slot's ladder start, its position, and whether it reads
// anything back (logits, greedy, top k, a tree): such a row needs every layer.
struct LadderRow {
    uint32_t from       = 0u;
    uint64_t pos        = 0u;
    bool     reads_back = false;
};

// Layers a launch runs: the most any of its rows needs (L for an empty launch).
inline uint32_t ladder_launch_layers(const PromptLadder& l, std::span<const LadderRow> rows) noexcept {
    if (rows.empty()) return l.layers;
    uint32_t k = l.empty() ? l.layers : l.first_upper;
    for (const LadderRow& w : rows) {
        k = std::max(k, w.reads_back ? l.layers : ladder_layers_at(l, w.from, w.pos));
        if (k >= l.layers) return l.layers;
    }
    return k;
}

// BANZ_CORE_LADDER_ROWS (off by default, needs BANZ_CORE_LADDER_LAYERS): a launch goes on in a smaller row bucket once
// the rows its next layers need fit one. A launch runs one layer count for all of its rows, so without it the last
// upper layers also run every row the first ones needed.
inline constexpr const char* kLadderRowsEnv = "BANZ_CORE_LADDER_ROWS";
inline ab::Live<bool>        g_ladder_rows_turns{kLadderRowsEnv, ab::parse_01};  // read once a launch
inline bool ladder_rows_on() noexcept {
    static const bool own = sw::is_one(kLadderRowsEnv);
    return g_ladder_rows_turns.pick(own);
}
// The smallest bucket a launch goes on in: the ladder's top layer still needs window + tap rows, and a smaller plan
// would only add chains and a first use for the last layer or two.
inline constexpr uint32_t kLadderRowsMinBucket = 512u;

// One leg of a launch: from layer `first_layer` on (to the next leg's, the last leg to the launch's last layer) the
// launch's rows from `first_row` to its end run in the plan of `bucket` rows.
struct LadderRowStep {
    uint32_t first_layer = 0u;
    uint32_t bucket      = 0u;
    uint32_t first_row   = 0u;
    bool     operator==(const LadderRowStep&) const = default;
};

// Where a launch may go on in another plan: the row buckets it may take and the layers it may change at (both
// ascending). A layer that reads a list a lower layer made is no such place: the list stays in the plan that made it.
struct LadderPlaces {
    std::span<const uint32_t> buckets;
    std::span<const uint32_t> layers;
};

// The first of `rows` that upper layer `layer` must run; rows.size() when none does.
inline size_t ladder_first_row(const PromptLadder& l, std::span<const LadderRow> rows, uint32_t layer) noexcept {
    const auto needs = [&](const LadderRow& w) { return w.reads_back || ladder_layers_at(l, w.from, w.pos) > layer; };
    return size_t(std::find_if(rows.begin(), rows.end(), needs) - rows.begin());
}

// The legs of a launch of `rows` in the plan of `bucket` rows: at each place of `at` below the launch's last layer it
// goes on in the smallest bucket that holds the rows from the first one still needed on, when that is a smaller one.
// Every row a layer needs (ladder_layers_at) stays in its leg, so what a later read takes is as without the legs.
inline std::vector<LadderRowStep> ladder_row_steps(const PromptLadder& l, std::span<const LadderRow> rows,
                                                   uint32_t bucket, const LadderPlaces& at) {
    std::vector<LadderRowStep> steps{{0u, bucket, 0u}};
    const uint32_t             top = ladder_launch_layers(l, rows);
    for (const uint32_t layer : at.layers) {
        if (l.empty() || rows.empty() || layer < l.first_upper || layer >= top) continue;
        const size_t first = ladder_first_row(l, rows, layer);
        const auto   fits  = std::find_if(at.buckets.begin(), at.buckets.end(),
                                          [&](uint32_t b) { return b >= rows.size() - first; });
        if (fits == at.buckets.end() || *fits >= steps.back().bucket) continue;
        steps.push_back({layer, *fits, static_cast<uint32_t>(first)});
    }
    return steps;
}

// A point kept inside a ladder read (a stop saved at `keep`): the first row upper layer `layer` must also run so every
// upper window and the D drafter rows are right at the point, i.e. the rows a read ending at `keep` runs there. Pass
// tap_rows 1 when the point saves no drafter ring. 0 below a (lower layers run every row anyway).
constexpr uint64_t keep_point_from(const PromptLadder& l, uint32_t layer, uint64_t keep) noexcept {
    if (l.empty() || layer < l.first_upper) return 0u;
    const uint64_t rows = ladder_rows_at(l, layer);
    return rows >= keep ? 0u : keep - rows;
}

// A layer keeps only a window of its own: windowed attention (sliding, or sparse over a kv source below it) and no
// state of its own a later row reads past W rows (not a kv source, not recurrent). Layers without attention keep none.
inline bool keeps_window_only(const ::ge::ModelGraphSpec& spec, uint32_t j) {
    if (spec.is_recurrent_layer(j) || spec.is_kv_source_layer(j)) return false;
    if (spec.is_sparse_layer(j)) return spec.kv_source_of(j) >= 0;
    return spec.is_sliding_layer(j) || !spec.is_attention_layer(j);
}

// The ladder of `spec` with `tap_rows` drafter rows: a is the first layer from which every layer keeps only a window.
inline PromptLadder prompt_ladder_from(const ::ge::ModelGraphSpec& spec, uint32_t tap_rows) {
    PromptLadder l;
    l.layers   = spec.num_hidden_layers;
    l.window   = spec.attention.sliding_window_size;
    l.tap_rows = tap_rows > 0u ? tap_rows : 1u;
    uint32_t a = l.layers;
    while (a > 0u && keeps_window_only(spec, a - 1u)) --a;
    l.first_upper = a;
    return l;
}

// The graph's head (final_norm, lm_head_sram_shortlist on layer -2): it writes the step's logits scratch alone.
// Every launch whose rows want no logits skips it already, so a lower only launch (none wants any) may too.
inline bool head_op(const OpDispatchRecord& op) {
    return op.layer_idx == -2 && (op.op_name == "final_norm" || op.op_name == "lm_head_sram_shortlist");
}

// The first op of a compiled step at or above layer `first_upper`: running [0, cut) runs the lower layers and nothing
// after. 0 (run the whole step) when no op is that high, a lower layer's op comes after it, or an op without a layer
// other than the head (head_op) comes after it: its writes could be read later, so it is never cut away.
inline size_t ladder_cut_op(const std::vector<OpDispatchRecord>& ops, uint32_t first_upper) {
    size_t cut = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        const int32_t layer = ops[i].layer_idx;
        if (cut == 0u && layer >= 0 && uint32_t(layer) >= first_upper) cut = i;
        if (cut == 0u) continue;
        if (layer >= 0 ? uint32_t(layer) < first_upper : !head_op(ops[i])) return 0u;
    }
    return cut;
}

// All ranks take a cut or none: each rank's `cut` (found in its own plan, so op indices may differ) is met over the
// rank threads' reduce; when any rank has no clean cut (0) every rank's becomes 0 and runs the whole step, so the
// exchanges of the upper layers still pair. Every rank calls it at the same launch. No reduce or one rank: unchanged.
// false with `err` when the meeting fails (the reduce fails every rank alike; the caller then runs the whole step).
inline bool agree_ladder_cut(::banz::RankOrderReduce* reduce, uint32_t rank, uint32_t world, size_t& cut,
                             std::string* err) {
    if (reduce == nullptr || world <= 1u) return true;
    std::vector<float> votes(world, 0.0f);  // a rank's own slot: 1 with a clean cut
    if (rank < world) votes[rank] = cut > 0u ? 1.0f : 0.0f;
    if (!reduce->all_reduce(rank, votes.data(), votes.size() * sizeof(float), ::banz::ReduceDtype::Fp32, err)) {
        cut = 0u;
        return false;
    }
    for (const float v : votes) {
        if (v != 1.0f) cut = 0u;
    }
    return true;
}

// Value 3's kept point of a prompt of `prompt_len` rows whose last message starts at `turn`: that start on a page
// edge (`page` rows, 0: none; the host tier saves windows on page edges) and even (the serve goes on from even points),
// kept when it lies more than `rows` (value 2's resume rows) below the end and at most `room` (the window rings'
// truncate room: a start deeper than that is overwritten on the card by the prompt's own tail, in every value).
// 0: nothing more to keep (no turn start, within value 2's rows, past the room).
constexpr uint32_t ladder_turn_point(uint32_t prompt_len, uint32_t turn, uint32_t page, uint32_t rows,
                                     uint32_t room) noexcept {
    if (turn == 0u || turn >= prompt_len) return 0u;
    const uint32_t k = (page > 0u ? turn - turn % page : turn) & ~1u;
    const uint32_t g = prompt_len - k;
    return (k == 0u || g <= rows || g > room) ? 0u : k;
}

// The ladder a fresh prompt of a serve runs under BANZ_CORE_LADDER_LAYERS `mode` (ladder_layers_mode_of): the
// stepper's ladder, its own resume rows kept, with the serve's truncate room (modes 0 and 1), or (modes 2 and 3) the
// drafter's tap rows and a host page (`page_rows`: the host tier saves a chat's window at its prompt's last page edge,
// which must stay at or above the floor), whichever is most; mode 3 keeps every row from the last message's start
// `turn` of the `prompt_len` row prompt (ladder_turn_point; the floor is then that point). Each upper layer runs from
// the point less W x (L - j): its window and every layer's after it are right there; drafter rows are not kept for it
// (a reuse below the end truncates the drafter's rows; drafts are verified).
inline PromptLadder serve_ladder(PromptLadder l, uint32_t truncate_room, uint32_t mode, uint32_t page_rows,
                                 uint32_t prompt_len = 0u, uint32_t turn = 0u) noexcept {
    const uint32_t value2 = std::max(l.tap_rows, page_rows);
    const uint32_t kept   = mode == 3u ? ladder_turn_point(prompt_len, turn, page_rows, value2, truncate_room) : 0u;
    const uint32_t room   = mode >= 2u ? (kept > 0u ? prompt_len - kept : value2) : truncate_room;
    l.resume_rows         = std::max(l.resume_rows, room);
    return l;
}

// BANZ_PROMPT_LADDER=1 of this process, read once.
inline bool prompt_ladder_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv(kPromptLadderEnv);
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

}  // namespace banz::core
