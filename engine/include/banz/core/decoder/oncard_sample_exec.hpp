// SPDX-License-Identifier: Apache-2.0
// The launches that pick a step's greedy rows on the card, and the check of what the card picked against the whole
// logits read on the host.
//   build_oncard_argmax_ops: the argmax over this rank's part of the vocabulary, the exchange its lists need when there
//     are more ranks, and the merge that names the token of each row. Built from decoder/oncard_sample.hpp's plan;
//     false with the reason when the host has to pick. It launches nothing and allocates nothing.
//   verify_oncard_shadow_parity: for a run in which the host still reads the logits: the card's lists, candidates,
//     tokens and drawn numbers have to be those of a plain scan of the whole row.
// Switch: BANZ_CORE_ONCARD_SAMPLE=1 or on, off by default; the builder says no without it. DecoderRank calls the
// builder once a step size; nothing calls the check but its test.
// Pure header, model free; the caller hands in the loaded kernels.
#pragma once

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/decoder/oncard_sample.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace banz::core::oncard {

using namespace ::banz::core::decoder::oncard;

// ---------------------------------------------------------------------------------------- the launches

struct KernelAt {  // a kernel's text on the card; no address: not loaded
    uint64_t text_va   = 0u;
    uint64_t code_hash = 0u;
    bool     small_vlm = false;

    bool loaded() const noexcept { return text_va != 0u; }
};

struct ExecAsk {
    Shape                   shape;
    std::span<const RowAsk> rows;  // one a row of the step
    uint64_t                logits_va = 0u, logits_bytes = 0u;  // this rank's FP32 values [rows, pitch]
    uint32_t                pitch     = 0u;                     // values from one row to the next
    uint64_t                lists_va = 0u, lists_bytes = 0u;    // room for ArgmaxLayout::bytes
    KernelAt                argmax, finish, topk;
};

// What the ranks exchange between the two launches: of each list `rows` runs of `run_bytes`, one every `stride_bytes`,
// the first at the list's start plus `first_byte`. After it every rank holds the slots of all.
struct ListExchange {
    bool     needed       = false;
    uint64_t list_va[3]   = {0u, 0u, 0u};
    uint64_t first_byte   = 0u;
    uint32_t run_bytes    = 0u;
    uint64_t stride_bytes = 0u;
    uint32_t rows         = 0u;
};

struct ExecPlan {
    ArgmaxLayout          lists;
    std::vector<Pick>     picks;  // by row: the tokens of kArgmax rows are the card's, a kTopK row is another launch's
    ::ge::TpcLaunchParams argmax, finish;
    ListExchange          exchange;
    uint64_t              tokens_va = 0u;  // int32 [rows]
};

inline constexpr uint64_t kOffsetLimit = 1ull << 32u;  // the vector cores form 32 bit element offsets

// What is wrong with the places of a step's logits and lists, null when nothing is.
inline const char* places_fault(const ExecAsk& a, const ArgmaxLayout& l) noexcept {
    if (a.logits_va == 0u || a.lists_va == 0u) return "no address for the logits or the lists";
    if (a.logits_va % kListAlign != 0u || a.lists_va % kListAlign != 0u) return "logits or lists off a 256 byte line";
    if (a.pitch < l.own) return "rows closer than a row is long";
    if (l.rows > 1u && a.pitch % kBlockAlign != 0u) return "a row that does not start on a whole vector";
    const uint64_t values = uint64_t(l.rows - 1u) * a.pitch + l.own;
    if (values > kOffsetLimit || uint64_t(l.slots) * l.rows > kOffsetLimit) return "more values than 32 bit offsets reach";
    if (values * 4u > a.logits_bytes) return "logits past their buffer";
    if (l.bytes > a.lists_bytes) return "lists past their buffer";
    constexpr uint64_t kTop = std::numeric_limits<uint64_t>::max();
    if (a.logits_bytes > kTop - a.logits_va || a.lists_bytes > kTop - a.lists_va) return "a buffer past the address space";
    if (a.logits_va < a.lists_va + l.bytes && a.lists_va < a.logits_va + values * 4u) return "lists over the logits";
    return nullptr;
}

// The argmax and the merge for a step whose rows the card may pick. False: `why` says what leaves the step to the host,
// and `out` is empty. The switch is read here, so a caller cannot build the launches without it.
inline bool build_oncard_argmax_ops(const ExecAsk& a, ExecPlan& out, const char*& why) {
    out = {};
    why = nullptr;
    const auto   no = [&](const char* reason) { return out = {}, why = reason, false; };
    const Loaded has{a.argmax.loaded(), a.topk.loaded()};
    const bool   on    = oncard_sample_from_env();
    const bool   edits = std::any_of(a.rows.begin(), a.rows.end(), [](const RowAsk& r) { return r.host_edits; });
    const StepPlan step = plan_step(a.shape, has, edits, on);
    if (step.pick != Pick::kArgmax) return no(step.why);
    if (!a.finish.loaded()) return no("no merge kernel is loaded");
    if (a.rows.size() != a.shape.rows) return no("not one setting a row");
    for (const RowAsk& r : a.rows) {
        const Pick pick = pick_of(r, has, on);
        if (pick == Pick::kHost) return no(has.topk ? "a drawn row the candidates cannot hold" : "a drawn row and no top-k kernel is loaded");
        out.picks.push_back(pick);
    }
    if (std::find(out.picks.begin(), out.picks.end(), Pick::kArgmax) == out.picks.end()) return no("no greedy row");
    const ArgmaxLayout& l = step.lists;
    if (const char* bad = places_fault(a, l)) return no(bad);

    const auto list = [&](uint64_t at, ::ge::TpcTensorDataType type) { return chain::tpc_tensor_3d(a.lists_va + at, type, 1u, l.slots, l.rows); };
    const ::ge::BlockTpcTensor maxima = list(l.maxima, ::ge::kTpcDtFp32), indices = list(l.indices, ::ge::kTpcDtInt32), nan_ids = list(l.nan_ids, ::ge::kTpcDtInt32);
    out.lists     = l;
    out.tokens_va = a.lists_va + l.tokens;

    chain::put_kernel(out.argmax, a.argmax.text_va, a.argmax.code_hash, a.argmax.small_vlm);
    out.argmax.tensors      = {chain::tpc_tensor_2d_strided(a.logits_va, ::ge::kTpcDtFp32, l.own, l.rows, a.pitch), maxima, indices, nan_ids};
    out.argmax.srfs         = {l.parts, l.part_offset, l.vocab_offset};
    out.argmax.grid_size[0] = l.parts;
    out.argmax.grid_size[1] = l.rows;

    chain::put_kernel(out.finish, a.finish.text_va, a.finish.code_hash, a.finish.small_vlm);
    out.finish.tensors      = {maxima, indices, nan_ids, chain::tpc_tensor_1d(out.tokens_va, ::ge::kTpcDtInt32, l.rows)};
    out.finish.srfs         = {l.slots};
    out.finish.grid_size[0] = l.rows;
    out.finish.box_size[0]  = (l.rows + kCores - 1u) / kCores;

    out.exchange = {a.shape.ranks > 1u, {a.lists_va + l.maxima, a.lists_va + l.indices, a.lists_va + l.nan_ids},
                    uint64_t(l.part_offset) * 4u, l.parts * 4u, uint64_t(l.slots) * 4u, l.rows};
    return true;
}

// ---------------------------------------------------------------------------------------- the check on the host

struct Picked {  // a token, and how many numbers the row's stream has given once it is named
    int32_t  token = kNoId;
    uint64_t rng   = 0u;
};

struct ShadowRow {
    RowAsk                   ask;
    std::span<const float>   logits;             // the whole row as the host read it, before any edit
    Pick                     pick = Pick::kHost;  // who picked
    Picked                   card;               // what the card says; of kHost: its stream alone, which must not have moved
    uint64_t                 rng_before = 0u;
    std::span<const Peak>    slots;              // of kArgmax: the lists of all ranks, when they were read back too
    std::span<const float>   values;             // of kTopK: the candidates of all ranks merged, falling
    std::span<const int32_t> ids;
};

struct ShadowParity {
    uint32_t    argmax = 0u, topk = 0u, host = 0u;  // rows checked, by who picked
    size_t      bad_row = std::numeric_limits<size_t>::max();
    const char* why     = nullptr;
};

// Independent greedy reference. Scan in id order and keep the first maximum, including either infinity.
inline int32_t scan_token(std::span<const float> row) noexcept {
    int32_t best = kNoId;
    for (size_t i = 0u; i < row.size(); ++i) {
        if (std::isnan(row[i])) continue;
        if (best == kNoId || row[i] > row[size_t(best)]) best = int32_t(i);
    }
    return best == kNoId ? 0 : best;
}

// Preserve the first NaN for diagnostics. Only a numeric value can seed the winning id.
inline Peak scan_block(std::span<const float> block, uint32_t first_id) noexcept {
    Peak p;
    for (size_t i = 0u; i < block.size(); ++i) {
        const int32_t id = int32_t(first_id + i);
        if (std::isnan(block[i])) {
            p.nan_id = std::min(p.nan_id, id);
            continue;
        }
        if (p.id == kNoId || block[i] > p.value) p.value = block[i], p.id = id;
    }
    return p;
}

// The lists of all ranks against the row. A short last shard gives empty blocks, a rank past the vocabulary only those.
inline const char* slots_fault(std::span<const Peak> slots, std::span<const float> row, uint32_t shard, uint32_t ranks) noexcept {
    if (slots.size() % ranks != 0u || slots.size() / ranks > kIdLimit) return "slots that the ranks cannot share";
    const uint32_t parts = uint32_t(slots.size() / ranks);
    for (uint32_t rank = 0u; rank < ranks; ++rank) {
        const uint64_t first = std::min<uint64_t>(uint64_t(rank) * shard, row.size());
        const uint32_t own = uint32_t(std::min<uint64_t>(shard, row.size() - first)), block = block_of(own, parts);
        if (uint64_t(parts) * block < own) return "values that no block holds";
        for (uint32_t p = 0u; p < parts; ++p) {
            const uint64_t at = std::min<uint64_t>(uint64_t(p) * block, own), n = std::min<uint64_t>(block, own - at);
            const Peak     want = scan_block(row.subspan(first + at, n), uint32_t(first + at)), &got = slots[size_t(rank) * parts + p];
            if (got.nan_id != want.nan_id) return "a block with another first NaN";
            if (got.id != want.id || !(got.value == want.value)) return "a block with another largest value or id";
        }
    }
    return nullptr;
}

// The best values of a row and their ids, falling, the lower id first among equals; NaN and -inf are left out.
inline void best_of(std::span<const float> row, std::vector<int32_t>& ids, std::vector<float>& values) {
    ids.clear(), values.clear();
    for (size_t i = 0u; i < row.size(); ++i) if (row[i] > -std::numeric_limits<float>::infinity()) ids.push_back(int32_t(i));
    const size_t n = std::min<size_t>(ids.size(), kCandidates);
    std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(n), ids.end(),
                      [&](int32_t a, int32_t b) { return row[size_t(a)] != row[size_t(b)] ? row[size_t(a)] > row[size_t(b)] : a < b; });
    ids.resize(n);
    for (const int32_t id : ids) values.push_back(row[size_t(id)]);
}

// The card's candidates against the row's own best. Equal values may stand in any order.
inline const char* candidates_fault(const ShadowRow& r, std::span<const float> want) {
    if (r.values.size() != r.ids.size() || r.values.size() != want.size()) return "another number of candidates";
    for (size_t i = 0u; i < want.size(); ++i) {
        if (!(r.values[i] == want[i])) return "candidates that are not the row's best";
        if (r.ids[i] < 0 || size_t(r.ids[i]) >= r.logits.size() || !(r.logits[size_t(r.ids[i])] == r.values[i])) return "a candidate under another id";
    }
    std::vector<int32_t> ids(r.ids.begin(), r.ids.end());
    std::sort(ids.begin(), ids.end());
    return std::adjacent_find(ids.begin(), ids.end()) != ids.end() ? "a candidate twice" : nullptr;
}

// Every row of a step against its whole logits. False at the first row that differs, with its place and the reason in
// `out`; also when there is no row to check. `shape` as the step was planned (its rank is not read; a shard may be short
// or empty). A greedy row may take no number of its stream; a drawn one those that `draw` takes, which is the host
// sampler's own: Picked draw(const RowAsk&, std::span<const int32_t> ids, std::span<const float> values, uint64_t rng)
// on the values top_k keeps (with the ties at the k-th), falling, the lower id first.
template <class Draw>
bool verify_oncard_shadow_parity(const Shape& shape, std::span<const ShadowRow> rows, Draw&& draw, ShadowParity& out) {
    out = {};
    const auto no = [&](size_t row, const char* why) { return out.bad_row = row, out.why = why, false; };
    if (shape.vocab == 0u || shape.vocab > kIdLimit || shape.shard == 0u || shape.ranks == 0u || uint64_t(shape.shard) * shape.ranks < shape.vocab) {
        return no(0u, "the shards do not hold the vocabulary");
    }
    if (rows.empty() || rows.size() != shape.rows) return no(0u, "not the rows of the step");
    std::vector<int32_t> ids;
    std::vector<float>   values;
    for (size_t i = 0u; i < rows.size(); ++i) {
        const ShadowRow& r = rows[i];
        if (r.pick == Pick::kHost) {
            if (r.card.rng != r.rng_before) return no(i, "the card moved the stream of a row the host picks");
            ++out.host;
            continue;
        }
        if (r.ask.host_edits) return no(i, "a row the host edits was picked on the card");
        if (r.logits.size() != shape.vocab) return no(i, "logits that are not a whole row");
        if (r.pick != pick_of(r.ask, {true, true}, true)) return no(i, "a pick these settings do not allow");
        Picked want{kNoId, r.rng_before};
        if (r.pick == Pick::kArgmax) {
            want.token = scan_token(r.logits);
            if (!r.slots.empty()) {
                if (const char* why = slots_fault(r.slots, r.logits, shape.shard, shape.ranks)) return no(i, why);
                if (merge(r.slots).id != want.token) return no(i, "slot winner differs from whole row");
            }
            ++out.argmax;
        } else {
            best_of(r.logits, ids, values);
            const uint32_t k = uint32_t(r.ask.top_k);
            if (!candidates_decide(values, k)) return no(i, "candidates that do not decide the row");
            if (const char* why = candidates_fault(r, values)) return no(i, why);
            const size_t kept = size_t(std::count_if(values.begin(), values.end(), [&](float v) { return v >= values[k - 1u]; }));
            want = draw(r.ask, std::span<const int32_t>(ids).first(kept), std::span<const float>(values).first(kept), r.rng_before);
            ++out.topk;
        }
        if (r.card.token != want.token) return no(i, "another token");
        if (r.card.rng != want.rng) return no(i, "another count of drawn numbers");
    }
    return true;
}

}  // namespace banz::core::oncard
