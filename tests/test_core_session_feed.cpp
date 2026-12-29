// SPDX-License-Identifier: Apache-2.0
// The row feed and the packed step inputs of banz/core/session on four made up ranks and a made up table (2 layers of
// 6 values a row, a look back of two tokens, late layers 2 and 5): every rank's launch holds the rows a plain gather
// gives, mapped or not, late or not, gathered ahead or not, and every chat's look back ends as one token a time leaves
// it.
#include "banz/core/session/row_inputs.hpp"
#include "core_session_table_toy.hpp"
#include "core_session_toy.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <thread>

namespace cs = banz::core::session;
using toy::check;

namespace feedtoy {

constexpr uint32_t kRanks = 4u, kVocab = 50u;

using namespace tabletoy;

// Every address is the host's own: a mapped buffer is read in place, a copy lands in the arena at once.
struct Dev {
    bool     maps = true;
    uint32_t h2d = 0u, pdma = 0u;
    bool     is_open() const { return true; }
    uint64_t map_host(void* p, uint64_t, std::string* why) { return maps ? reinterpret_cast<uint64_t>(p)
                                                            : (*why = "toy", 0u); }
    void     unmap_host(uint64_t) {}
    static bool copy(uint64_t dst, uint64_t src, uint64_t n) {
        return (std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), n), true);
    }
    template <class Dir>
    bool submit_pdma_async(Dir, uint64_t dst, uint64_t src, uint64_t n, uint64_t* target, std::string*) {
        return (*target = ++pdma, copy(dst, src, n));
    }
    template <class Dir>
    bool wait_pdma_cg(Dir, uint64_t, double, std::string*) { return true; }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) { return ++h2d,
                                                                                           copy(dst, src, n); }
};

banz::OpDispatchRecord sum_op(int32_t layer) {
    banz::OpDispatchRecord rec;
    rec.layer_idx = layer, rec.op_name = "toy_sum";
    return rec;
}
struct Driver {
    struct {
        std::vector<banz::OpDispatchRecord> ops = {sum_op(1), sum_op(4)};
    } tr;
    struct G {
        struct S {
            uint32_t num_hidden_layers = 8u;
            struct {
                uint32_t hc_mult = 3u;
            } residual;
        } s;
        const S& spec() const { return s; }
    } g;
    const auto& trace() const { return tr; }
    const G&    graph() const { return g; }
};

struct Config {
    uint32_t max_slots = 3u, world = kRanks;
    bool     late = true, shared = true;
};

struct Rank {
    static constexpr cs::FeedSpec   kFeed{4u, {2u, 5u}, "toy_sum"};
    static constexpr cs::InputNames kInputs{.token = "tok", .position = "pos", .slot = "slot", .image = "img",
                                            .keep = "keep", .mix = "mix", .group = ".group", .rows = ".rows"};
    struct {
        Dev  d;
        Dev& dev() { return d; }
    } card;
    const Config*                             cfg   = nullptr;
    const Table*                              table = nullptr;
    const void*                               reduce = nullptr;
    uint32_t                                  rank = 0u, chunk = 8u, max_bucket = 256u;
    Driver                                    driver;
    toy::Views                                views;
    std::vector<State>                        ngram = std::vector<State>(3u);
    cs::RowFeed<Rows>                         feed;
    std::unordered_map<std::string, uint64_t> step_in_dev_va;
};

const Table* row_table(const Rank& r) { return r.table; }
uint32_t     feed_threads(const Rank&) { return 2u; }
bool         feed_shared_on(const Rank& r) { return r.cfg->shared; }
bool         late_copies_on(const Rank& r) { return r.cfg->late; }
bool one_row(Rank& r, const cs::BatchRow& w, cs::Inputs& in, std::string&) {
    in = cs::text_row(r.views, Rank::kInputs, 3u, w.position, w.token, w.slot_id);
    return true;
}
bool finish_rows(const Rank&, std::vector<cs::Inputs>& per_row, size_t n, const banz::act::ActivationPlan& plan,
                 cs::Inputs& in, std::string& err) {
    static constexpr const char* kSame[] = {"mix"};
    for (size_t j = n; j < per_row.size(); ++j) per_row[j] = cs::padding_row(per_row.front(), 3u, kSame);
    return cs::merge_rows(per_row, plan, [](const std::string& s) { return s == "mix"; }, in, err);
}

banz::act::ActivationPlan plan_of(uint32_t bucket) {
    banz::act::ActivationPlan plan;
    uint64_t                  off = 0u;
    const auto                add = [&](const char* name, uint64_t bytes) {
        banz::act::PlannedBuffer b;
        b.name = name, b.kind = banz::act::Role::StepIn, b.bytes = bytes, b.offset = off;
        off += bytes;
        plan.buffers.push_back(b);
    };
    for (const char* n : {"tok", "pos", "slot", "img", "keep"}) add(n, bucket * 4u);
    add("mix", bucket * 12u);
    add("L1.group", bucket * 4u);
    add("L2.rows", bucket * kWidth * 2u);
    add("L5.rows", bucket * kWidth * 2u);
    return plan;
}

// `n` rows of slot `slot` from position `from`, tokens by a rule; the launch of all of them in `bucket`.
std::vector<cs::BatchRow> piece(uint32_t slot, int32_t from, uint32_t n) {
    std::vector<cs::BatchRow> rows(n);
    for (uint32_t i = 0; i < n; ++i) {
        rows[i].slot_id = slot, rows[i].position = from + int32_t(i),
            rows[i].token = int32_t((from + 7 * i + slot) % kVocab);
    }
    return rows;
}
cs::Launch launch_of(size_t n, uint32_t bucket) {
    cs::Launch l;
    for (size_t i = 0; i < n; ++i) l.at.push_back(i);
    l.bucket = bucket;
    return l;
}

// The rows a gather a token gives, padding rows zeros; advances `states`.
std::vector<uint16_t> want_rows(const Table& t, std::vector<State>& states, const std::vector<cs::BatchRow>& rows,
                                uint32_t li, uint32_t bucket) {
    std::vector<uint16_t> out(size_t(bucket) * kWidth, 0u);
    for (size_t j = 0; j < rows.size(); ++j) {
        const int64_t tok = rows[j].token;
        int64_t       ids[4];
        std::string   e;
        (void)Rows::hash(t.t, states[rows[j].slot_id], &tok, 1u, ids, &e);
        for (uint32_t k = 0; k < kWidth; ++k) out[j * kWidth + k] = value(li, ids[li * 2u], ids[li * 2u + 1u], k);
    }
    return out;
}

// What the card reads for `name` once the step's hooks ran.
const void* landed(Rank& r, const banz::act::ActivationPlan& plan, const cs::Inputs& in, std::vector<uint8_t>& arena,
                   const std::string& name) {
    const auto it = r.step_in_dev_va.find(name);
    if (it == r.step_in_dev_va.end()) return in.at(name).data();
    if (it->second != ~0ULL) return reinterpret_cast<const void*>(it->second);
    return arena.data() + plan.find(name)->offset;
}

struct Case {
    std::string name;
    bool        maps = true, late = true, shared = true, ahead = false, on_host = false;
    uint32_t    n = 0u, bucket = 0u;
};

void run(const Case& c) {
    Config                   cfg;
    cfg.late = c.late, cfg.shared = c.shared;
    Table                    table;
    for (uint32_t i = 0; i < kVocab; ++i) table.t.token_map.push_back((i * 3u) % 11u);
    int                      crew = 0;
    std::array<Rank, kRanks> ranks;
    for (uint32_t i = 0; i < kRanks; ++i) {
        Rank& r = ranks[i];
        r.cfg = &cfg, r.table = &table, r.reduce = &crew, r.rank = i, r.card.d.maps = c.maps,
            r.views.kv = toy::layers();
        cs::prewarm_feed(r, 8u);
    }
    const auto        a = piece(1u, 0, c.n), b = piece(1u, int32_t(c.n), c.n);
    const cs::Launch  l = launch_of(c.n, c.bucket);
    const auto        plan = plan_of(c.bucket);
    std::barrier      step(kRanks);  // the ranks of a crew step together: their sums meet
    std::vector<std::thread> t;
    for (Rank& r : ranks) {
        t.emplace_back([&, &r = r] {
            std::vector<State>   states(3u);
            std::vector<uint8_t> arena(plan.buffers.back().offset + plan.buffers.back().bytes);
            for (const auto* rows : {&a, &b}) {
                cs::Inputs  in;
                std::string err;
                const bool  more = c.ahead && rows == &a;
                bool        ok   = cs::batch_inputs(r, rows->data(), l, plan, in, err, more ? b.data() : nullptr,
                                                    more ? &l : nullptr, c.on_host);
                const uint64_t va = reinterpret_cast<uint64_t>(arena.data());
                for (size_t p = 0; p < 2u; ++p) ok = ok && r.feed.try_submit(r.card.d, p, va, &err);
                for (auto& hook : r.feed.hook) ok = ok && (!hook || hook(va, &err));
                check(ok, c.name + ": " + err);
                if (!ok) return step.arrive_and_drop();
                std::vector<State> after = states;
                const auto         w2 = want_rows(table, after, *rows, 0u, c.bucket),
                    w5 = want_rows(table, states, *rows, 1u, c.bucket);
                check(std::memcmp(landed(r, plan, in, arena, "L2.rows"), w2.data(), w2.size() * 2u) == 0,
                      c.name + ": layer 2");
                check(std::memcmp(landed(r, plan, in, arena, "L5.rows"), w5.data(), w5.size() * 2u) == 0,
                      c.name + ": layer 5");
                const auto* pos = static_cast<const int32_t*>(landed(r, plan, in, arena, "pos"));
                const auto* grp = static_cast<const int32_t*>(landed(r, plan, in, arena, "L1.group"));
                check(pos[c.n - 1u] == rows->back().position && (c.n == c.bucket || pos[c.n] == -1),
                      c.name + ": positions");
                check(grp[1] == std::max(0, (*rows)[1].position - 1), c.name + ": group positions");
                const auto* mix = static_cast<const float*>(landed(r, plan, in, arena, "mix"));
                check(mix[0] == 1.0f && mix[c.bucket - 1u] == 1.0f && mix[c.bucket] == 0.0f,
                      c.name + ": mix, row fastest");
                check(!c.on_host || r.step_in_dev_va.empty(), c.name + ": all on the host");
                step.arrive_and_wait();
            }
            check(r.ngram == states, c.name + ": the look back");
        });
    }
    for (std::thread& x : t) x.join();
    if (c.shared && c.n >= 4u) check(table.gathered == 4u * c.n, c.name + ": one gather for the crew");
    cs::RowCrew<Rows>::join_for_crew(&crew);
}

void broken() {
    Config cfg;
    Table  table;
    table.t.token_map.assign(kVocab, 1u);
    table.broken = true;
    int  crew = 0;
    Rank r;
    r.cfg = &cfg, r.table = &table, r.reduce = &crew, r.views.kv = toy::layers();
    const auto  rows = piece(0u, 0, 40u);
    cs::Inputs  in;
    std::string err;
    bool        ok = cs::batch_inputs(r, rows.data(), launch_of(40u, 64u), plan_of(64u), in, err);
    std::vector<uint8_t> arena(1u << 16u);
    for (auto& hook : r.feed.hook) ok = ok && hook && hook(reinterpret_cast<uint64_t>(arena.data()), &err);
    check(!ok && err == "toy table is broken", "a late gather that fails ends the step with its reason: " + err);
    auto bad = rows;
    bad[3].token = int32_t(kVocab);
    check(!cs::batch_inputs(r, bad.data(), launch_of(40u, 64u), plan_of(64u), in, err) &&
              err.find("outside the tokenizer's 50 ids") != std::string::npos, "a token past the table: " + err);
    cs::RowCrew<Rows>::join_for_crew(&crew);
}

}  // namespace feedtoy

int main() {
    using feedtoy::run;
    run({.name = "late", .n = 40u, .bucket = 64u});
    run({.name = "late, ahead", .ahead = true, .n = 64u, .bucket = 64u});
    run({.name = "small, second late", .ahead = true, .n = 5u, .bucket = 8u});
    run({.name = "late by one copy", .late = false, .n = 130u, .bucket = 256u});
    run({.name = "not late", .late = false, .ahead = true, .n = 20u, .bucket = 32u});
    run({.name = "not mapped", .maps = false, .n = 40u, .bucket = 64u});
    run({.name = "on the host", .on_host = true, .n = 40u, .bucket = 64u});
    run({.name = "each alone", .shared = false, .n = 40u, .bucket = 64u});
    run({.name = "too few to share", .n = 3u, .bucket = 4u});
    feedtoy::broken();
    return toy::done("core session feed");
}
