// SPDX-License-Identifier: Apache-2.0
// Host check of core/decoder/oncard_sample.hpp: which rows stay on the card, the argmax lists against a plain scan of the
// whole row, and planted faults. Stands alone:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengine/include engine/tests/test_core_oncard_sample.cpp
#include "banz/core/decoder/oncard_sample.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace oc = banz::core::decoder::oncard;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();

int bad = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++bad, std::printf("[FAIL] %s\n", what.c_str());
}

void switch_text() {
    unsetenv("BANZ_CORE_ONCARD_SAMPLE");
    check(!oc::oncard_sample_from_env(), "off by default");
    for (const char* v : {"1", "on"}) setenv("BANZ_CORE_ONCARD_SAMPLE", v, 1), check(oc::oncard_sample_from_env(), std::string("on: ") + v);
    for (const char* v : {"", "0", "off", "ON", "yes", "2", "1 "}) setenv("BANZ_CORE_ONCARD_SAMPLE", v, 1), check(!oc::oncard_sample_from_env(), std::string("off: '") + v + "'");
    unsetenv("BANZ_CORE_ONCARD_SAMPLE");
}

void which_rows() {
    using oc::Pick;
    const oc::Loaded both{true, true};
    const auto pick = [&](oc::RowAsk r) { return oc::pick_of(r, both, true); };
    check(pick({0.0f, 0, false}) == Pick::kArgmax && pick({0.0f, 40, false}) == Pick::kArgmax && pick({kNan, 0, false}) == Pick::kArgmax, "greedy rows, as the host reads a temperature");
    check(pick({0.7f, 1, false}) == Pick::kTopK && pick({0.7f, 63, false}) == Pick::kTopK, "drawn from the best few");
    check(pick({0.7f, 64, false}) == Pick::kHost && pick({0.7f, 0, false}) == Pick::kHost && pick({0.7f, -1, false}) == Pick::kHost, "a kept set the candidates cannot bound");
    check(pick({0.0f, 0, true}) == Pick::kHost && pick({0.7f, 40, true}) == Pick::kHost, "logits the host changes or hands out");
    check(oc::pick_of({}, both, false) == Pick::kHost && oc::pick_of({0.7f, 40, false}, both, false) == Pick::kHost, "switch off: as before");
    check(oc::pick_of({}, {false, true}, true) == Pick::kHost && oc::pick_of({0.7f, 40, false}, {true, false}, true) == Pick::kHost, "a kernel that is not loaded");

    std::vector<float> falling(oc::kCandidates);
    for (uint32_t i = 0u; i < oc::kCandidates; ++i) falling[i] = 100.0f - float(i);
    check(oc::candidates_decide(falling, 40u) && oc::candidates_decide(falling, 63u) && !oc::candidates_decide(falling, 64u) && !oc::candidates_decide(falling, 0u), "candidates past the k-th value");
    std::fill(falling.begin() + 30, falling.end(), 7.0f);
    check(oc::candidates_decide(falling, 30u) && !oc::candidates_decide(falling, 31u), "a tie that reaches the last candidate needs the whole row");
    check(oc::candidates_decide(std::span(falling).first(50u), 31u), "fewer candidates than asked for are all there are");
}

// The kernel's launch on one rank: every slot of the grid, from its scalars and the rank's own values alone.
void launch(const oc::ArgmaxLayout& l, const std::vector<std::vector<float>>& rows, std::vector<oc::Peak>& lists) {
    for (uint32_t r = 0u; r < l.rows; ++r) {
        for (uint32_t p = 0u; p < l.parts; ++p) {
            oc::Peak       peak;
            const uint32_t first = std::min(p * l.block, l.own), last = std::min(first + l.block, l.own);
            for (uint32_t i = first; i < last; ++i) {
                const float   v  = rows[r][l.vocab_offset + i];
                const int32_t id = int32_t(l.vocab_offset + i);
                if (std::isnan(v)) {
                    peak.nan_id = std::min(peak.nan_id, id);
                } else if (peak.id == oc::kNoId || v > peak.value) {
                    peak.id = id, peak.value = v;
                }
            }
            lists.at(size_t(r) * l.slots + l.part_offset + p) = peak;
        }
    }
}

// The first id of the largest value that is a number, 0 when none is.
oc::Token plain(const std::vector<float>& row) {
    int32_t best = -1;
    for (size_t i = 0u; i < row.size(); ++i) if (!std::isnan(row[i]) && (best < 0 || row[i] > row[size_t(best)])) best = int32_t(i);
    return {std::max(best, 0), false};
}

bool step_agrees(uint32_t rows, uint32_t vocab, uint32_t shard, uint32_t ranks, const std::vector<std::vector<float>>& logits,
                 const std::function<void(uint32_t, oc::ArgmaxLayout&)>& twist = {}) {
    std::vector<oc::Peak> lists;
    uint32_t              slots = 0u;
    for (uint32_t rank = 0u; rank < ranks; ++rank) {
        oc::ArgmaxLayout l;
        const char*      why = nullptr;
        if (!oc::plan_argmax({rows, vocab, shard, rank, ranks}, l, why)) return check(false, std::string("plan: ") + why), false;
        if (rank == 0u) slots = l.slots, lists.resize(size_t(rows) * slots);
        if (twist) twist(rank, l);
        launch(l, logits, lists);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const oc::Token got = oc::merge(std::span(lists).subspan(size_t(r) * slots, slots)), want = plain(logits[r]);
        if (got.id != want.id || got.nan != want.nan) return false;
    }
    return true;
}

// Few values, so ties are everywhere; the largest, an infinity or a NaN also on the first and last id and on block edges.
std::vector<std::vector<float>> logits_of(std::mt19937& dice, uint32_t rows, uint32_t vocab) {
    std::vector<std::vector<float>> out(rows, std::vector<float>(vocab));
    for (auto& row : out) {
        for (float& v : row) v = float(dice() % 8u) - 9.0f;
        const uint32_t kind = dice() % 8u;
        const auto     at   = [&] { const uint32_t any = uint32_t(dice()) % vocab, e[] = {0u, vocab - 1u, any, any / 64u * 64u}; return e[dice() % 4u]; };
        if (kind == 1u) std::fill(row.begin(), row.end(), -kInf);
        if (kind == 2u) row[at()] = kNan, row[at()] = kNan;
        if (kind == 3u) row[at()] = kInf;
        if (kind == 4u || kind == 5u) row[at()] = 5.0f, row[at()] = 5.0f;
        if (kind >= 6u) std::fill(row.begin(), row.end(), kNan);
        if (kind == 7u) row[at()] = -kInf, row[at()] = -kInf;
    }
    return out;
}

void against_a_plain_scan() {
    std::mt19937 dice(11u);
    uint32_t     steps = 0u;
    for (const uint32_t ranks : {1u, 2u, 4u, 8u}) {
        for (const uint32_t rows : {1u, 2u, 5u, 8u, 24u, 33u}) {
            for (const uint32_t vocab : {64u * ranks, 1000u, 4097u, 20000u}) {
                const uint32_t least = (vocab + ranks - 1u) / ranks, padded = (least + 127u) / 128u * 128u;
                check(step_agrees(rows, vocab, least, ranks, logits_of(dice, rows, vocab)), "ranks " + std::to_string(ranks) + " rows " + std::to_string(rows) + " vocab " + std::to_string(vocab)), ++steps;
                if (uint64_t(padded) * (ranks - 1u) < vocab && padded <= vocab) check(step_agrees(rows, vocab, padded, ranks, logits_of(dice, rows, vocab)), "a short last shard"), ++steps;
            }
        }
    }
    check(step_agrees(2u, 262144u, 65536u, 4u, logits_of(dice, 2u, 262144u)), "256K values over four ranks"), ++steps;
    std::printf("[INFO] %u steps give the token of a plain scan\n", steps);
}

// NaNs never win: the slots of a row and its token, over one rank and over a rank a value.
void nan_contract() {
    struct Case { const char* name; std::vector<float> row; int32_t token; };
    const std::vector<Case> cases{
        {"[NaN, NaN]", {kNan, kNan}, 0},
        {"[NaN, -inf]", {kNan, -kInf}, 1},
        {"[NaN, +inf]", {kNan, kInf}, 1},
        {"[-0.0, +0.0]", {-0.0f, 0.0f}, 0},
        {"[+0.0, -0.0]", {0.0f, -0.0f}, 0},
        {"[-inf, -inf]", {-kInf, -kInf}, 0},
        {"[+inf, NaN]", {kInf, kNan}, 0},
        {"[1, NaN, 7, 7]", {1.0f, kNan, 7.0f, 7.0f}, 2},
        {"[NaN, NaN, -inf, -inf]", {kNan, kNan, -kInf, -kInf}, 2},
    };
    for (const Case& c : cases) {
        const uint32_t n = uint32_t(c.row.size());
        for (const uint32_t ranks : {1u, n}) {
            check(plain(c.row).id == c.token && step_agrees(1u, n, n / ranks, ranks, {c.row}), std::string(c.name) + " over " + std::to_string(ranks) + " ranks");
        }
    }
    const auto is = [](const std::vector<oc::Peak>& slots, int32_t id) { const oc::Token t = oc::merge(slots); return t.id == id && !t.nan; };
    const oc::Peak none{};
    check(none.value == -kInf && none.id == oc::kNoId && none.nan_id == oc::kNoId, "a slot nobody won");
    check(is({}, 0), "no slots: token 0");
    check(is({none, none, none}, 0), "all slots missing: token 0");
    check(is({{-kInf, oc::kNoId, 0}, {-kInf, oc::kNoId, 64}}, 0), "all blocks NaN: token 0");
    check(is({{-kInf, oc::kNoId, 0}, {-kInf, 64, oc::kNoId}}, 64), "a block of -inf beats one without a winner");
    check(is({none, {-3.0f, 70, 64}, none}, 70), "the first NaN of a block never names the token");
    check(is({{kNan, 3, 3}, {-5.0f, 64, oc::kNoId}}, 64), "a raw NaN maximum is skipped");
    check(is({{kInf, oc::kNoId, oc::kNoId}, {-5.0f, 64, oc::kNoId}}, 64), "a missing id is skipped whatever its value");
    check(is({{2.0f, 5, oc::kNoId}, {2.0f, 64, oc::kNoId}, {2.0f, 128, oc::kNoId}}, 5) && is({{2.0f, 128, oc::kNoId}, {2.0f, 64, oc::kNoId}, {2.0f, 5, oc::kNoId}}, 5), "a tie over shards: the lowest id in any slot order");
    check(is({{0.0f, 64, oc::kNoId}, {-0.0f, 0, oc::kNoId}}, 0), "signed zeros tie over shards");

    // The diagnostic stays in the lists of a row whose token is a number.
    oc::ArgmaxLayout l;
    const char*      why = nullptr;
    check(oc::plan_argmax({1u, 192u, 192u, 0u, 1u}, l, why) && l.parts == 3u, "three blocks");
    std::vector<float> row(192u, 1.0f);
    row[10] = row[20] = kNan, row[130] = 4.0f;
    std::fill(row.begin() + 64, row.begin() + 128, kNan);
    std::vector<oc::Peak> lists(l.slots);
    launch(l, {row}, lists);
    check(lists[0].id == 0 && lists[0].nan_id == 10, "a block with NaNs keeps its winner and its first NaN");
    check(lists[1].value == -kInf && lists[1].id == oc::kNoId && lists[1].nan_id == 64, "a block of NaNs has no winner and names its first NaN");
    check(lists[2].id == 130 && lists[2].nan_id == oc::kNoId && is(lists, 130), "the token of the row");
}

void layouts() {
    oc::ArgmaxLayout l;
    const char*      why = nullptr;
    check(oc::plan_argmax({1u, 131072u, 32768u, 3u, 4u}, l, why) && l.parts == 24u && l.block == 1408u && l.part_offset == 72u && l.slots == 96u && l.vocab_offset == 98304u, "one row over four ranks");
    check(l.indices == 512u && l.nan_ids == 1024u && l.tokens == 1536u && l.bytes == 1792u, "its lists, 96 slots of 4 bytes each on 256s");
    for (uint32_t rows = 1u; rows <= 256u; ++rows) {
        for (const uint32_t vocab : {1u, 63u, 64u, 65u, 1920u, 131072u, 262144u}) {
            if (!oc::plan_argmax({rows, vocab, vocab, 0u, 1u}, l, why)) { check(false, why); continue; }
            check((l.parts - 1u) * l.block < l.own && l.parts * l.block >= l.own, "blocks hold all values and none is empty");
            if (vocab >= 131072u) check(l.parts * rows % oc::kCores == 0u, "every core gets as many blocks");
        }
    }
}

void bytes() {
    using oc::Pick;
    check(oc::row_bytes(Pick::kHost, 131072u, 4u, 4u) == 524288u && oc::row_bytes(Pick::kHost, 262144u, 1u, 4u) == 1048576u, "a whole row: 512 KiB at 128K, 1 MiB at 256K");
    check(oc::row_bytes(Pick::kArgmax, 262144u, 4u, 4u) == 4u && oc::row_bytes(Pick::kTopK, 262144u, 4u, 2u) == 1536u, "one id; 64 candidates a rank");
}

void step_sizes() {
    using oc::Pick;
    const oc::Shape    s{5u, 131072u, 32768u, 1u, 4u};
    const oc::StepPlan p = oc::plan_step(s, {true, false}, false, true);
    check(p.pick == Pick::kArgmax && p.why == nullptr && oc::layout_fault(s, p.lists) == nullptr, "a step size with the switch on and the kernel loaded");
    const auto host = [](const oc::StepPlan& x, const char* why) { return x.pick == Pick::kHost && x.why != nullptr && std::string(x.why) == why && x.lists.bytes == 0u; };
    check(host(oc::plan_step(s, {true, true}, false, false), "the switch is off"), "switch off: the host");
    check(host(oc::plan_step(s, {false, true}, false, true), "no argmax kernel is loaded"), "no argmax kernel: the host");
    check(host(oc::plan_step(s, {true, true}, true, true), "the host changes the logits"), "changed logits: the host");
    const oc::StepPlan none = oc::plan_step({1u, 1000u, 1000u, 1u, 2u}, {true, false}, false, true);
    check(none.pick == Pick::kHost && none.why != nullptr, "a rank without values: the host, with the reason");
}

void planted() {
    const oc::Shape  s{5u, 131072u, 32768u, 1u, 4u};
    oc::ArgmaxLayout good;
    const char*      why = nullptr;
    check(oc::plan_argmax(s, good, why) && oc::layout_fault(s, good) == nullptr, "the layout without a fault");
    const std::vector<std::pair<const char*, std::function<void(oc::ArgmaxLayout&)>>> faults{
        {"a block too narrow", [](auto& l) { l.block -= 64u; }},
        {"a block off the vector", [](auto& l) { l.block += 1u; }},
        {"a part lost", [](auto& l) { l.parts -= 1u; }},
        {"no parts", [](auto& l) { l.parts = 0u; }},
        {"another rank's ids", [](auto& l) { l.vocab_offset += 32768u; }},
        {"a value past the shard", [](auto& l) { l.own += 1u; }},
        {"another rank's slots", [](auto& l) { l.part_offset = 0u; }},
        {"a slot too few", [](auto& l) { l.slots -= 1u; }},
        {"a row too few", [](auto& l) { l.rows -= 1u; }},
        {"indices over the maxima", [](auto& l) { l.indices = l.maxima; }},
        {"a list off its line", [](auto& l) { l.nan_ids += 4u; }},
        {"tokens over the last list", [](auto& l) { l.tokens -= 256u; }},
        {"a buffer too small", [](auto& l) { l.bytes -= 256u; }},
        {"list offset wraps u64", [](auto& l) { l.maxima = ~uint64_t(0u) - 255u; }},
        {"tokens offset wraps u64", [](auto& l) { l.tokens = ~uint64_t(0u) - 255u; }},
    };
    uint32_t called = 0u;
    for (const auto& [name, plant] : faults) {
        oc::ArgmaxLayout l = good;
        plant(l);
        const bool caught = oc::layout_fault(s, l) != nullptr;
        check(caught, std::string("planted: ") + name), called += caught ? 1u : 0u;
    }
    const std::vector<oc::Shape> shapes{{0u, 1000u, 1000u, 0u, 1u}, {1u, 0u, 0u, 0u, 1u}, {1u, 1000u, 500u, 2u, 2u}, {1u, 1000u, 499u, 0u, 2u},
                                        {1u, 1000u, 1000u, 0u, 2u}, {1u, (1u << 24u) + 1u, (1u << 24u) + 1u, 0u, 1u}, {1u, 1000u, 1000u, 0u, 0u}};
    for (const oc::Shape& x : shapes) {
        oc::ArgmaxLayout l;
        const bool       caught = !oc::plan_argmax(x, l, why) && why != nullptr;
        check(caught, "planted: a step that cannot be"), called += caught ? 1u : 0u;
    }
    // The same kind of fault, run: the token has to come out wrong, or the comparison above proves nothing.
    std::vector<std::vector<float>> logits(1u, std::vector<float>(4096u, 0.0f));
    logits[0][4095] = 9.0f;
    check(step_agrees(1u, 4096u, 1024u, 4u, logits), "the largest value on the last id");
    const std::vector<std::function<void(uint32_t, oc::ArgmaxLayout&)>> twists{
        [](uint32_t rank, auto& l) { if (rank == 3u) l.own -= 1u; },
        [](uint32_t rank, auto& l) { if (rank == 3u) l.part_offset = 0u, l.vocab_offset = 0u; },
        [](uint32_t rank, auto& l) { if (rank == 3u) l.parts -= 1u; },
    };
    for (const auto& twist : twists) {
        const bool caught = !step_agrees(1u, 4096u, 1024u, 4u, logits, twist);
        check(caught, "planted: a fault that changes the token"), called += caught ? 1u : 0u;
    }
    std::printf("[INFO] %u of %zu planted faults called\n", called, faults.size() + shapes.size() + twists.size());
}

}  // namespace

int main() {
    switch_text(), which_rows(), layouts(), against_a_plain_scan(), nan_contract(), bytes(), step_sizes(), planted();
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
