// SPDX-License-Identifier: Apache-2.0
// Host check of core/decoder/oncard_sample_exec.hpp: the built launches run on made up memory from their descriptors
// alone (argmax on every rank, exchange, merge) and have to name the tokens of a plain scan; then planted faults in what
// the builder is asked and in what the card says. Stands alone:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/include engine/tests/test_core_oncard_sample_exec.cpp
#include "banz/core/decoder/oncard_sample_exec.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace oc = banz::core::oncard;

namespace {

constexpr float    kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr uint64_t kLogitsVa = 0x1000000000ull, kListsVa = 0x2000000000ull;

int      bad    = 0;
uint32_t faults = 0u;  // planted and called

void check(bool ok, const std::string& what) {
    if (!ok) ++bad, std::printf("[FAIL] %s\n", what.c_str());
}
void planted(bool caught, const std::string& what) { check(caught, "planted: " + what), faults += caught ? 1u : 0u; }

void turn(bool on) { on ? setenv("BANZ_CORE_ONCARD_SAMPLE", "1", 1) : unsetenv("BANZ_CORE_ONCARD_SAMPLE"); }

using Rows = std::vector<std::vector<float>>;

// ---------------------------------------------------------------------------------------- a card of plain memory

struct Memory {
    std::vector<uint8_t> logits, lists;

    uint8_t* at(uint64_t va) {
        if (va >= kListsVa && va + 4u <= kListsVa + lists.size()) return lists.data() + (va - kListsVa);
        if (va >= kLogitsVa && va < kListsVa && va + 4u <= kLogitsVa + logits.size()) return logits.data() + (va - kLogitsVa);
        std::printf("[FAIL] a launch reads or writes outside its buffers\n");
        std::exit(1);
    }
    template <class T> T get(uint64_t va) { T v; std::memcpy(&v, at(va), 4u); return v; }
    template <class T> void put(uint64_t va, T v) { std::memcpy(at(va), &v, 4u); }
};

uint64_t place(const ge::BlockTpcTensor& t, uint64_t c0, uint64_t c1, uint64_t c2) {
    return banz::core::chain::tpc_tensor_va(t) + (c0 + c1 * t.dim_1_stride + c2 * t.dim_2_stride) * 4u;
}

void run_argmax(const ge::TpcLaunchParams& p, Memory& m) {
    const uint32_t vocab = p.tensors[0].dim_0_size, block = oc::block_of(vocab, p.srfs[0]);
    for (uint32_t row = 0u; row < p.grid_size[1]; ++row) {
        for (uint32_t part = 0u; part < p.grid_size[0]; ++part) {
            float   best = -kInf;
            int32_t id = oc::kNoId, nan = oc::kNoId;
            for (uint32_t i = part * block; i < std::min(vocab, (part + 1u) * block); ++i) {
                const float   v    = m.get<float>(place(p.tensors[0], i, row, 0u));
                const int32_t here = int32_t(p.srfs[2] + i);
                if (std::isnan(v)) {
                    nan = std::min(nan, here);
                } else if (id == oc::kNoId || v > best) {
                    id = here, best = v;
                }
            }
            const uint32_t slot = p.srfs[1] + part;
            m.put(place(p.tensors[1], 0u, slot, row), best), m.put(place(p.tensors[2], 0u, slot, row), id), m.put(place(p.tensors[3], 0u, slot, row), nan);
        }
    }
}

void swap_lists(const std::vector<oc::ExecPlan>& plans, std::vector<Memory>& ranks) {
    for (size_t from = 0u; from < plans.size(); ++from) {
        const oc::ListExchange& x = plans[from].exchange;
        check(x.needed == (plans.size() > 1u), "an exchange when there are more ranks, and only then");
        for (size_t to = 0u; to < plans.size(); ++to) {
            if (to == from) continue;
            for (const uint64_t list : x.list_va) for (uint32_t row = 0u; row < x.rows; ++row) for (uint32_t b = 0u; b < x.run_bytes; b += 4u) {
                const uint64_t va = list + x.first_byte + row * x.stride_bytes + b;
                ranks[to].put(va, ranks[from].get<uint32_t>(va));
            }
        }
    }
}

// As core_argmax_finish_i32: it never reads the list of first NaNs.
void run_finish(const ge::TpcLaunchParams& p, Memory& m) {
    for (uint32_t row = 0u; row < p.grid_size[0]; ++row) {
        float   best = 0.0f;
        int32_t id   = oc::kNoId;
        for (uint32_t part = 0u; part < p.srfs[0]; ++part) {
            const float   v = m.get<float>(place(p.tensors[0], 0u, part, row));
            const int32_t c = m.get<int32_t>(place(p.tensors[1], 0u, part, row));
            if (c == oc::kNoId || std::isnan(v)) continue;
            if (id == oc::kNoId || v > best || (v == best && c < id)) best = v, id = c;
        }
        m.put(place(p.tensors[3], row, 0u, 0u), id == oc::kNoId ? 0 : id);
    }
}

// ---------------------------------------------------------------------------------------- the builder

const std::vector<oc::RowAsk> kGreedy(64u);

oc::ExecAsk ask_of(const oc::Shape& s, uint32_t pitch) {
    oc::ExecAsk a;
    a.shape = s, a.rows = std::span(kGreedy).first(s.rows), a.pitch = pitch;
    a.logits_va = kLogitsVa, a.logits_bytes = uint64_t(pitch) * s.rows * 4u;
    a.lists_va = kListsVa, a.lists_bytes = 1u << 20u;
    a.argmax = {0x1000u, 11u, true}, a.finish = {0x2000u, 22u, false};
    return a;
}

struct Ran {
    std::vector<int32_t>               tokens;
    std::vector<std::vector<oc::Peak>> slots;  // by row
};

// The whole step on `ranks` cards; every rank has to end with the same tokens.
Ran run_step(const Rows& logits, uint32_t shard, uint32_t ranks) {
    const uint32_t rows = uint32_t(logits.size()), vocab = uint32_t(logits[0].size()), pitch = (shard + 63u) / 64u * 64u;
    std::vector<oc::ExecPlan> plans(ranks);
    std::vector<Memory>       cards(ranks);
    for (uint32_t r = 0u; r < ranks; ++r) {
        const oc::ExecAsk a = ask_of({rows, vocab, shard, r, ranks}, pitch);
        const char*       why = nullptr;
        check(oc::build_oncard_argmax_ops(a, plans[r], why) && why == nullptr, std::string("build: ") + (why ? why : ""));
        if (why != nullptr) return {};
        cards[r].logits.resize(a.logits_bytes), cards[r].lists.assign(plans[r].lists.bytes, 0xAAu);
        // Past the vocabulary the head's padding holds the largest values of all: they must never be picked.
        for (uint32_t row = 0u; row < rows; ++row) for (uint32_t i = 0u; i < pitch; ++i) {
            const uint64_t id = uint64_t(r) * shard + i;
            cards[r].put(kLogitsVa + (uint64_t(row) * pitch + i) * 4u, i < shard && id < vocab ? logits[row][id] : 1e30f);
        }
        run_argmax(plans[r].argmax, cards[r]);
    }
    swap_lists(plans, cards);
    Ran ran;
    for (uint32_t r = 0u; r < ranks; ++r) {
        run_finish(plans[r].finish, cards[r]);
        std::vector<int32_t> t;
        for (uint32_t row = 0u; row < rows; ++row) t.push_back(cards[r].get<int32_t>(plans[r].tokens_va + row * 4u));
        if (r == 0u) ran.tokens = t;
        check(t == ran.tokens, "every rank names the same tokens");
    }
    const oc::ArgmaxLayout& l = plans[0].lists;
    for (uint32_t row = 0u; row < rows; ++row) {
        ran.slots.emplace_back();
        for (uint32_t s = 0u; s < l.slots; ++s) {
            const uint64_t at = (uint64_t(row) * l.slots + s) * 4u;
            ran.slots.back().push_back({cards[0].get<float>(kListsVa + l.maxima + at), cards[0].get<int32_t>(kListsVa + l.indices + at), cards[0].get<int32_t>(kListsVa + l.nan_ids + at)});
        }
    }
    return ran;
}

// ---------------------------------------------------------------------------------------- the check

// Stands in for the host sampler: noise by id and stream place, the best sum wins, one number a token.
oc::Picked draw(const oc::RowAsk& ask, std::span<const int32_t> ids, std::span<const float> values, uint64_t rng) {
    int32_t best = oc::kNoId;
    double  top  = -1e300;
    for (size_t i = 0u; i < ids.size(); ++i) {
        std::mt19937_64 dice(rng * 1000003u + uint64_t(ids[i]));
        const double    u = (double(dice() >> 11u) + 0.5) / 9007199254740992.0, v = double(values[i]) / double(ask.temperature) - std::log(-std::log(u));
        if (v > top) top = v, best = ids[i];
    }
    return {best, rng + 1u};
}

// The candidates as a card leaves them: 64 of each shard, merged.
struct Best {
    std::vector<int32_t> ids;
    std::vector<float>   values;
};
Best card_best(const std::vector<float>& row, uint32_t shard) {
    const auto falls = [&](int32_t a, int32_t b) { return row[size_t(a)] != row[size_t(b)] ? row[size_t(a)] > row[size_t(b)] : a < b; };
    Best       b;
    for (size_t first = 0u; first < row.size(); first += shard) {
        std::vector<int32_t> mine;
        for (size_t i = first; i < std::min(row.size(), first + shard); ++i) if (!std::isnan(row[i]) && row[i] != -kInf) mine.push_back(int32_t(i));
        std::sort(mine.begin(), mine.end(), falls);
        mine.resize(std::min<size_t>(mine.size(), oc::kCandidates));
        b.ids.insert(b.ids.end(), mine.begin(), mine.end());
    }
    std::sort(b.ids.begin(), b.ids.end(), falls);
    b.ids.resize(std::min<size_t>(b.ids.size(), oc::kCandidates));
    for (const int32_t id : b.ids) b.values.push_back(row[size_t(id)]);
    return b;
}

std::vector<float> logits_of(std::mt19937& dice, uint32_t vocab, uint32_t kind) {
    std::vector<float> row(vocab);
    for (float& v : row) v = kind == 5u ? float(dice() % 100000u) * 1e-3f : float(dice() % 8u) - 9.0f;
    const auto at = [&] { const uint32_t e[] = {0u, vocab - 1u, uint32_t(dice()) % vocab, uint32_t(dice()) % vocab / 64u * 64u}; return e[dice() % 4u]; };
    if (kind == 1u) std::fill(row.begin(), row.end(), -kInf);
    if (kind == 2u) row[at()] = kNan, row[at()] = kNan;
    if (kind == 3u) row[at()] = kInf, row[at()] = kInf;
    if (kind == 4u) row[at()] = 5.0f, row[at()] = 5.0f;
    if (kind >= 6u) std::fill(row.begin(), row.end(), kNan);
    if (kind == 7u) row[at()] = -kInf, row[at()] = -kInf;
    return row;
}

bool verify(const oc::Shape& s, const std::vector<oc::ShadowRow>& rows, oc::ShadowParity& out) { return oc::verify_oncard_shadow_parity(s, std::span(rows), draw, out); }

void launches_against_the_check() {
    std::mt19937 dice(7u);
    uint32_t     steps = 0u;
    for (const uint32_t ranks : {1u, 2u, 4u, 8u}) for (const uint32_t n : {1u, 5u, 24u, 33u}) for (const uint32_t vocab : {64u * ranks, 1000u, 4097u}) {
        const uint32_t least = (vocab + ranks - 1u) / ranks, padded = (least + 127u) / 128u * 128u;
        for (const uint32_t shard : {least, padded}) {
            if (shard > vocab || uint64_t(shard) * (ranks - 1u) >= vocab) continue;
            Rows logits;
            for (uint32_t r = 0u; r < n; ++r) logits.push_back(logits_of(dice, vocab, dice() % 8u));
            const Ran                  ran = run_step(logits, shard, ranks);
            if (ran.tokens.size() != n) continue;
            std::vector<oc::ShadowRow> rows(n);
            for (uint32_t r = 0u; r < n; ++r) {
                rows[r].logits = logits[r], rows[r].pick = oc::Pick::kArgmax, rows[r].slots = ran.slots[r];
                rows[r].rng_before = rows[r].card.rng = 40u + r, rows[r].card.token = ran.tokens[r];
            }
            oc::ShadowParity p;
            const bool       ok = verify({n, vocab, shard, 0u, ranks}, rows, p);
            check(ok && p.argmax == n, "ranks " + std::to_string(ranks) + " rows " + std::to_string(n) + " vocab " + std::to_string(vocab) + " shard " + std::to_string(shard) + ": " + (p.why ? p.why : ""));
            ++steps;
        }
    }
    check(steps >= 48u, "steps were run");
    std::printf("[INFO] %u steps run from their descriptors give the tokens and lists of the whole rows\n", steps);
}

// NaNs never win: the launches, the scan of the whole row and the check have to agree on each token.
void nan_contract() {
    struct Case { const char* name; std::vector<float> row; int32_t token; };
    std::vector<Case> cases{
        {"[NaN, NaN]", {kNan, kNan}, 0},
        {"[NaN, -inf]", {kNan, -kInf}, 1},
        {"[NaN, +inf]", {kNan, kInf}, 1},
        {"[-0.0, +0.0]", {-0.0f, 0.0f}, 0},
        {"[+0.0, -0.0]", {0.0f, -0.0f}, 0},
        {"[-inf, -inf]", {-kInf, -kInf}, 0},
        {"[3, 9, 9, 9]", {3.0f, 9.0f, 9.0f, 9.0f}, 1},
        {"[NaN, NaN, -inf, -inf]", {kNan, kNan, -kInf, -kInf}, 2},
    };
    std::vector<float> wide(256u, kNan);
    cases.push_back({"256 NaNs", wide, 0});
    wide[200] = -kInf, cases.push_back({"one -inf behind 200 NaNs", wide, 200});
    wide.assign(256u, -1.0f), wide[70] = kNan, wide[90] = wide[250] = 6.0f;
    cases.push_back({"a tie over shards with a NaN between", wide, 90});
    for (const Case& c : cases) for (const uint32_t ranks : {1u, 2u}) {
        const uint32_t    n = uint32_t(c.row.size()), shard = n / ranks;
        const std::string name = std::string(c.name) + " over " + std::to_string(ranks) + " ranks";
        const Ran         ran  = run_step({c.row}, shard, ranks);
        if (ran.tokens.size() != 1u) { check(false, name); continue; }
        check(oc::scan_token(c.row) == c.token && ran.tokens[0] == c.token && oc::merge(ran.slots[0]).id == c.token && !oc::merge(ran.slots[0]).nan, name);
        oc::ShadowRow r;
        r.logits = c.row, r.pick = oc::Pick::kArgmax, r.slots = ran.slots[0], r.card = {c.token, 0u};
        oc::ShadowParity p;
        check(verify({1u, n, shard, 0u, ranks}, {r}, p), name + ": " + (p.why ? p.why : ""));
        int32_t first_nan = oc::kNoId, named = oc::kNoId;
        for (uint32_t i = 0u; i < n; ++i) if (std::isnan(c.row[i])) { first_nan = int32_t(i); break; }
        for (const oc::Peak& s : ran.slots[0]) named = std::min(named, s.nan_id);
        check(named == first_nan, name + ": the lists keep the first NaN");
    }
    const auto block = [](const std::vector<float>& v, float value, int32_t id, int32_t nan_id) {
        const oc::Peak p = oc::scan_block(v, 64u);
        return p.value == value && p.id == id && p.nan_id == nan_id;
    };
    check(block({}, -kInf, oc::kNoId, oc::kNoId), "an empty block");
    check(block({kNan, kNan}, -kInf, oc::kNoId, 64), "a block of NaNs: no winner, its first NaN");
    check(block({kNan, -kInf}, -kInf, 65, 64), "a -inf behind a NaN names its own id");
    check(block({-kInf, kNan, kInf}, kInf, 66, 65), "+inf wins, the NaN stays on record");
    check(oc::scan_token({}) == 0 && oc::merge({}).id == 0 && oc::merge(std::vector<oc::Peak>(4u)).id == 0, "nothing to pick from: token 0");
}

void descriptors() {
    oc::ExecPlan    p;
    const char*     why = nullptr;
    const oc::Shape s{5u, 131072u, 32768u, 3u, 4u};
    check(oc::build_oncard_argmax_ops(ask_of(s, 32768u), p, why) && why == nullptr, "a step of four ranks");
    check(p.argmax.kernel_text_hbm_va == 0x1000u && p.argmax.code_hash == 11u && p.argmax.small_vlm && p.argmax.srfs == std::vector<uint32_t>{24u, 72u, 98304u}, "the argmax: parts, part_offset, vocab_offset");
    check(p.argmax.grid_size[0] == 24u && p.argmax.grid_size[1] == 5u && p.argmax.tensors.size() == 4u && p.argmax.tensors[1].dim_1_size == 96u && p.argmax.tensors[1].dim_2_size == 5u, "its grid and lists");
    check(p.finish.kernel_text_hbm_va == 0x2000u && p.finish.srfs == std::vector<uint32_t>{96u} && p.finish.grid_size[0] == 5u && p.finish.box_size[0] == 1u && p.finish.tensors[3].dim_0_size == 5u, "the merge over all slots");
    check(p.tokens_va == kListsVa + p.lists.tokens && p.exchange.needed && p.exchange.first_byte == 288u && p.exchange.run_bytes == 96u && p.exchange.stride_bytes == 384u, "tokens and exchange");

    oc::ExecAsk                   a = ask_of(s, 32768u);
    const std::vector<oc::RowAsk> mixed{{}, {0.7f, 63, false}, {}, {0.7f, 1, false}, {kNan, 40, false}};
    a.rows = mixed, a.topk = {0x3000u, 33u, false};
    check(oc::build_oncard_argmax_ops(a, p, why) && p.picks == std::vector<oc::Pick>{oc::Pick::kArgmax, oc::Pick::kTopK, oc::Pick::kArgmax, oc::Pick::kTopK, oc::Pick::kArgmax}, "greedy and drawn rows in one step");
}

void builder_faults() {
    const oc::Shape               s{5u, 131072u, 32768u, 1u, 4u};
    const std::vector<oc::RowAsk> edited{{}, {}, {0.0f, 0, true}, {}, {}}, drawn{{}, {0.7f, 40, false}, {}, {}, {}}, wide{{}, {0.7f, 64, false}, {}, {}, {}}, all_drawn(5u, {0.7f, 40, false});
    const auto refused = [](const oc::ExecAsk& a, const std::string& name, const std::string& reason) {
        oc::ExecPlan p;
        p.tokens_va     = 1u;
        const char* why = nullptr;
        const bool  ok  = oc::build_oncard_argmax_ops(a, p, why);
        planted(!ok && why != nullptr && reason == why && p.tokens_va == 0u && p.picks.empty() && p.argmax.tensors.empty() && p.finish.tensors.empty(), name + " (" + (why ? why : "no reason") + ")");
    };
    turn(false), refused(ask_of(s, 32768u), "the switch off", "the switch is off"), turn(true);
    struct Case { const char *name, *reason; std::function<void(oc::ExecAsk&)> plant; };
    const std::vector<Case> cases{
        {"the host edits one row", "the host changes the logits", [&](auto& a) { a.rows = edited; }},
        {"no argmax kernel", "no argmax kernel is loaded", [](auto& a) { a.argmax = {}; }},
        {"no merge kernel", "no merge kernel is loaded", [](auto& a) { a.finish = {}; }},
        {"a drawn row without top-k", "a drawn row and no top-k kernel is loaded", [&](auto& a) { a.rows = drawn; }},
        {"top_k 64", "a drawn row the candidates cannot hold", [&](auto& a) { a.rows = wide, a.topk = {1u, 1u, false}; }},
        {"no greedy row", "no greedy row", [&](auto& a) { a.rows = all_drawn, a.topk = {1u, 1u, false}; }},
        {"a setting too few", "not one setting a row", [](auto& a) { a.rows = a.rows.first(4u); }},
        {"no rows", "an empty step", [](auto& a) { a.shape.rows = 0u, a.rows = {}; }},
        {"a rank without values", "a rank without values", [](auto& a) { a.shape.shard = 65536u; }},
        {"no logits address", "no address for the logits or the lists", [](auto& a) { a.logits_va = 0u; }},
        {"logits off a line", "logits or lists off a 256 byte line", [](auto& a) { a.logits_va += 128u; }},
        {"lists off a line", "logits or lists off a 256 byte line", [](auto& a) { a.lists_va += 4u; }},
        {"rows too close", "rows closer than a row is long", [](auto& a) { a.pitch -= 64u; }},
        {"rows off a vector", "a row that does not start on a whole vector", [](auto& a) { a.pitch += 1u; }},
        {"logits too short", "logits past their buffer", [](auto& a) { a.logits_bytes -= 4u; }},
        {"lists too short", "lists past their buffer", [](auto& a) { a.lists_bytes = 1024u; }},
        {"offsets past 32 bits", "more values than 32 bit offsets reach", [](auto& a) { a.pitch = 1u << 31u, a.logits_bytes = 1ull << 40u; }},
        {"lists over the logits", "lists over the logits", [](auto& a) { a.lists_va = a.logits_va + 256u; }},
        {"an address that wraps", "a buffer past the address space", [](auto& a) { a.lists_va = ~uint64_t(0u) - 255u; }},
    };
    for (const Case& c : cases) {
        oc::ExecAsk a = ask_of(s, 32768u);
        c.plant(a), refused(a, c.name, c.reason);
    }
}

void drawn_rows() {
    std::mt19937 dice(3u);
    for (const int32_t k : {1, 40, 63}) for (const uint32_t vocab : {200u, 4097u}) {
        std::vector<float> row(vocab);
        for (uint32_t i = 0u; i < vocab; ++i) row[i] = float(i) * 0.01f;
        std::shuffle(row.begin(), row.end(), dice);
        if (k == 40) row[3] = kNan, row[5] = -kInf, row[7] = row[9] = 1000.0f;
        const Best    b = card_best(row, (vocab + 3u) / 4u);
        oc::ShadowRow r;
        r.ask = {0.8f, k, false}, r.logits = row, r.pick = oc::Pick::kTopK, r.rng_before = 9u, r.values = b.values, r.ids = b.ids;
        size_t kept = 0u;
        while (kept < b.values.size() && b.values[kept] >= b.values[size_t(k) - 1u]) ++kept;
        r.card = draw(r.ask, std::span(b.ids).first(kept), std::span(b.values).first(kept), 9u);
        oc::ShadowParity p;
        check(verify({1u, vocab, (vocab + 3u) / 4u, 0u, 4u}, {r}, p) && p.topk == 1u, "drawn, top_k " + std::to_string(k) + ": " + (p.why ? p.why : ""));
    }
}

void short_and_empty_shards() {
    // 130 values over four ranks of 64: the third holds two, the fourth none.
    std::vector<float> row(130u, 1.0f);
    row[129] = 3.0f, row[64] = 3.0f;
    std::vector<oc::Peak> slots{{1.0f, 0, oc::kNoId}, {3.0f, 64, oc::kNoId}, {3.0f, 129, oc::kNoId}, {}};
    oc::ShadowRow         r;
    r.logits = row, r.pick = oc::Pick::kArgmax, r.slots = slots, r.card = {64, 0u};
    oc::ShadowParity p;
    const oc::Shape  s{1u, 130u, 64u, 0u, 4u};
    check(verify(s, {r}, p) && oc::merge(slots).id == 64, "a short and an empty shard, the lower id of a tie over ranks");
    slots[3].id = 0;
    planted(!verify(s, {r}, p) && std::string(p.why) == "a block with another largest value or id", "an empty shard that names an id");
}

void check_faults() {
    std::vector<float> row(1000u, 0.0f), nans = {}, tied(1000u, 2.0f);
    for (uint32_t i = 0u; i < 1000u; ++i) row[i] = float((i * 37u) % 1000u);
    row[100] = row[900] = 5000.0f;
    nans = row, nans[700] = nans[300] = kNan;
    const oc::Shape s{1u, 1000u, 250u, 0u, 4u};
    const Best      best = card_best(row, 250u);
    const Ran       ran  = run_step({row}, 250u, 4u), ran_nan = run_step({nans}, 250u, 4u);
    oc::ShadowRow   greedy, lost, drawn, host;
    greedy.logits = row, greedy.pick = oc::Pick::kArgmax, greedy.card = {100, 5u}, greedy.rng_before = 5u, greedy.slots = ran.slots[0];
    lost = greedy, lost.logits = nans, lost.card.token = 100, lost.slots = ran_nan.slots[0];
    drawn = greedy, drawn.ask = {0.8f, 40, false}, drawn.pick = oc::Pick::kTopK, drawn.slots = {}, drawn.values = best.values, drawn.ids = best.ids;
    drawn.card = draw(drawn.ask, std::span(best.ids).first(40u), std::span(best.values).first(40u), 5u);
    host = greedy, host.ask.host_edits = true, host.pick = oc::Pick::kHost, host.slots = {}, host.card = {oc::kNoId, 5u};
    oc::ShadowParity p;
    for (const oc::ShadowRow& r : {greedy, lost, drawn, host}) check(verify(s, {r}, p), std::string("without a fault: ") + (p.why ? p.why : ""));
    check(verify({4u, 1000u, 250u, 0u, 4u}, {greedy, lost, drawn, host}, p) && p.argmax == 2u && p.topk == 1u && p.host == 1u, "all kinds in one step");
    check(verify({2u, 1000u, 250u, 0u, 4u}, {greedy, host}, p), "the host's row beside the card's");

    const auto called = [&](oc::ShadowRow r, const char* name, const char* why, const std::function<void(oc::ShadowRow&)>& plant) {
        plant(r);
        planted(!verify({2u, 1000u, 250u, 0u, 4u}, {greedy, r}, p) && p.bad_row == 1u && std::string(p.why) == why, std::string(name) + " (" + (p.why ? p.why : "not called") + ")");
    };
    called(greedy, "the higher id of a tie", "another token", [](auto& r) { r.card.token = 900; });
    called(greedy, "no token", "another token", [](auto& r) { r.card.token = oc::kNoId; });
    called(greedy, "a greedy row that drew", "another count of drawn numbers", [](auto& r) { r.card.rng += 1u; });
    called(lost, "a NaN in place of the largest value", "another token", [](auto& r) { r.card.token = 300; });
    called(lost, "the later NaN", "another token", [](auto& r) { r.card.token = 700; });
    called(drawn, "a drawn row that did not draw", "another count of drawn numbers", [](auto& r) { r.card.rng = r.rng_before; });
    called(drawn, "another drawn token", "another token", [](auto& r) { r.card.token = r.card.token == 100 ? 900 : 100; });
    called(host, "a stream moved for the host's row", "the card moved the stream of a row the host picks", [](auto& r) { r.card.rng += 1u; });
    called(host, "a row the host edits, picked on the card", "a row the host edits was picked on the card", [](auto& r) { r.pick = oc::Pick::kArgmax, r.card.token = 100; });
    called(drawn, "a drawn row picked as greedy", "a pick these settings do not allow", [](auto& r) { r.pick = oc::Pick::kArgmax; });
    called(drawn, "top_k 64 on the card", "a pick these settings do not allow", [](auto& r) { r.ask.top_k = 64; });
    called(drawn, "a tie past the last candidate", "candidates that do not decide the row", [&](auto& r) { r.logits = tied; });
    called(greedy, "half a row to compare with", "logits that are not a whole row", [](auto& r) { r.logits = r.logits.first(500u); });

    std::vector<oc::Peak> slots = ran.slots[0], nan_slots = ran_nan.slots[0];
    std::swap(slots[0], slots[1]);
    called(greedy, "two slots changed over", "a block with another largest value or id", [&](auto& r) { r.slots = slots; });
    called(greedy, "a slot lost", "slots that the ranks cannot share", [&](auto& r) { r.slots = r.slots.first(r.slots.size() - 1u); });
    for (oc::Peak& peak : nan_slots) peak.nan_id = oc::kNoId;
    called(lost, "lists without the NaN", "a block with another first NaN", [&](auto& r) { r.slots = nan_slots; });
    // What a shard that seeds its id from a NaN leaves of [NaN, NaN].
    const std::vector<float>    all_nan(2u, kNan);
    const std::vector<oc::Peak> seeded{{-kInf, 0, 0}};
    oc::ShadowRow               old;
    old.logits = all_nan, old.pick = oc::Pick::kArgmax, old.slots = seeded, old.card = {0, 0u};
    planted(!verify({1u, 2u, 2u, 0u, 1u}, {old}, p) && std::string(p.why) == "a block with another largest value or id", "a NaN that names a winner");

    Best twice = best, moved = best, less = best;
    twice.ids[1] = twice.ids[0], std::swap(moved.ids[4], moved.ids[5]), less.values[9] = less.values[10];
    called(drawn, "a candidate twice", "a candidate twice", [&](auto& r) { r.ids = twice.ids; });
    called(drawn, "a candidate under another id", "a candidate under another id", [&](auto& r) { r.ids = moved.ids; });
    called(drawn, "a candidate lost", "another number of candidates", [&](auto& r) { r.ids = r.ids.first(63u), r.values = r.values.first(63u); });
    called(drawn, "a smaller value", "candidates that are not the row's best", [&](auto& r) { r.values = less.values; });
    planted(!verify({0u, 1000u, 250u, 0u, 4u}, {}, p), "no row to check");
    planted(!verify({2u, 1000u, 250u, 0u, 4u}, {greedy}, p), "a row that nobody checks");
    planted(!verify({1u, 1000u, 249u, 0u, 4u}, {greedy}, p), "shards that lose the last ids");
}

}  // namespace

int main() {
    turn(true);
    descriptors(), launches_against_the_check(), nan_contract(), drawn_rows(), short_and_empty_shards(), builder_faults(), check_faults();
    turn(false);
    std::printf("[INFO] %u planted faults called\n%s\n", faults, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
