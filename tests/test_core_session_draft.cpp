// SPDX-License-Identifier: Apache-2.0
// The block drafter of banz/core/session on a made up model (2 streams of 8 values, 2 taps, a block of 3 rows, noise id
// 9, rings of 12 rows): the walk over the ranks' lists, the plans, the packed inputs, the tap's mean on the card and on
// the host, the commit behind the check, the tree move and the prompt files, each against a plain reckoning.
#include "banz/core/session/commit_behind.hpp"
#include "banz/core/session/prompt_files.hpp"
#include "core_session_host_card.hpp"
#include "core_session_toy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>

namespace cs = banz::core::session;
namespace cd = banz::core::drafts;
using toy::check;

namespace drafttoy {

using hosttoy::kHidden, hosttoy::kStreams;
constexpr uint32_t kTaps = 2u, kVocab = 24u, kBlock = 3u, kRows = 4u;

using namespace hosttoy;

struct Spec {
    struct {
        uint32_t hc_mult = kStreams;
    } residual;
    uint32_t hidden_size = kHidden;
};
struct Graph {
    Spec        s;
    const Spec& spec() const { return s; }
};
struct GraphOf {
    bool     draft = false;
    uint32_t rows  = 0u;
};

struct Driver {
    Graph                     g;
    Registry                  reg;
    GraphOf                   of;
    banz::act::ActivationPlan plan_;
    std::vector<std::string>  taps;
    bool                      fast = false;
    struct {
        std::vector<int> ops = std::vector<int>(5u);
    } tr;
    const Graph&                     graph() const { return g; }
    Registry&                        registry() { return reg; }
    const auto&                      trace() const { return tr; }
    const std::vector<std::string>&  tap_buffers() const { return taps; }
    uint32_t                         rows() const { return of.rows; }
    const banz::act::ActivationPlan& activation_plan() const { return plan_; }
    void add(const char* name, uint64_t bytes, bool in = true) {
        banz::act::PlannedBuffer b;
        b.name = name, b.bytes = bytes, b.offset = plan_.arena_bytes;
        b.kind = in ? banz::act::Role::StepIn : banz::act::Role::Out;
        plan_.arena_bytes += (bytes + 255u) / 256u * 256u;
        plan_.buffers.push_back(b);
    }
    bool compile(const GraphOf& o, std::string* err) {
        if (o.rows == 13u) return (*err = "toy graph", false);
        of = o;
        add("pos", o.rows * 4u), add("slot", o.rows * 4u), add("mix", uint64_t(o.rows) * kStreams * 4u);
        if (o.draft) add("tok", o.rows * 4u), add("other", 12u),
            add("words", uint64_t(o.rows) * kVocab / 2u * 4u, false);
        else add("tap", uint64_t(o.rows) * kTaps * kHidden * 2u);
        return true;
    }
    bool share_kernels(const Driver&, std::string*) { return true; }
    bool plan(int, const auto&, std::string*) { return true; }
    bool cache_mme(std::string*) { return true; }
};

struct Views {
    std::vector<toy::Kv>    kv;
    std::vector<toy::Index> indexer;
    std::vector<toy::Tail>  tails;
    int                     rope = 0;
};
void page_slots(Views& v, uint32_t slots) {
    for (toy::Kv& kv : v.kv) kv.slots = slots;
}
int external_views(const Views&) { return 0; }
bool batch_slot_tables(const Views& v, const toy::Pool& pool, const std::vector<int32_t>& slots,
                       std::vector<toy::Write>& out,
                       std::string*) {
    out.clear();
    for (const toy::Kv& kv : v.kv) {
        toy::Write w{kv.block_va, {}};
        for (const int32_t s : slots) w.values.push_back(s < 0 ? -1 : s * int32_t(pool.rows));
        out.push_back(std::move(w));
    }
    return true;
}

using Plan  = cs::DraftPlan<Views, Driver, toy::Write>;
using Rings = cs::DraftRings<Views, toy::Pool, Plan>;
using Stage = cs::TapStage<Kernel>;

struct Config {
    uint32_t     max_slots = 3u, world = 2u;
    std::string  elfs = "toy";
    toy::Shared* kv_pages = nullptr;
};

struct Ran {
    cs::Inputs           in;
    uint32_t             rows = 0u;
    bool                 kept = false;  // the tap input was left as the card wrote it
    std::vector<uint8_t> tap;           // as the arena holds it
};

struct Rank {
    static constexpr cs::ChatSpec    kChat{8u, 16u, 3u, 2u, 5u, 16u, "toy: dense slices only"};
    static constexpr cs::InputNames  kInputs{"tok", "pos", "slot", "image", "keep", "mix", ".group", ".rows"};
    static constexpr cs::DraftSpec   kDraft{"Toy", kBlock, 9, kTaps * kHidden, 8u, 12u, 11u, "tap", "words"};
    static constexpr cs::behind::Behind kBehind{{12u, 8u}, {2u, 4u, 8u, 16u, 32u}};
    using TableWrite = toy::Write;
    using Sink = std::function<bool(const Driver&, uint64_t, const std::vector<cs::TapRow>&, std::string&)>;
    const Config*                             cfg = nullptr;
    Card                                      card;
    Driver                                    driver;
    Views                                     views;
    toy::Pool                                 pool;
    uint32_t                                  rank = 0u;
    int                                       addrs = 0;
    Stage                                     tap_wb{cs::StreamMean{"toy_mean", "toy_mean.o", kStreams, 4u}};
    std::unordered_map<std::string, uint64_t> step_in_dev_va;
    std::unique_ptr<Rings>                    rings;
    Sink                                      tap_sink;
    std::vector<Ran>                          ran;
    std::vector<float>                        words;  // what a draft launch leaves as its logits
    uint32_t                                  walked = 0u;
    struct {
        std::unique_ptr<Workers> build_pool;  // none: the reads scan alone
    } mme_attn;
};

Rings* drafter(Rank& r) { return r.rings.get(); }
int    collective_on(Rank&, const Driver&, uint64_t) { return 0; }

// The step: keeps its inputs, writes the logits it was told to.
bool execute_on(Rank& r, Driver& d, uint64_t arena, const cs::Inputs& in, int, std::string&) {
    Ran ran{in, d.rows(), r.step_in_dev_va.contains("tap"), {}};
    if (const auto* tap = d.plan_.find("tap"); tap != nullptr) ran.tap.assign(at(arena + tap->offset),
                                                                              at(arena + tap->offset) + tap->bytes);
    if (const auto* w = d.plan_.find("words"); w != nullptr) std::memcpy(at(arena + w->offset), r.words.data(),
                                                                         std::min<size_t>(w->bytes,
                                                                                          r.words.size() * 4u));
    r.ran.push_back(std::move(ran));
    return true;
}
bool finish_rows(const Rank&, std::vector<cs::Inputs>& per_row, size_t, const banz::act::ActivationPlan& plan,
                 cs::Inputs& in, std::string& err) {
    for (cs::Inputs& row : per_row) row["other"] = cs::Bytes(12u, 0u);
    return cs::merge_rows(per_row, plan, [](const std::string& name) { return name == "mix"; }, in, err);
}
bool full_walk_after_draft(Rank& r, uint64_t, uint32_t rows, std::span<const int32_t> anchors, cs::RankDraftTop& top,
                           std::string&) {
    top.walk_ask = false, top.walk_done = true, r.walked = rows * 100u + uint32_t(anchors.size());
    return true;
}
bool chat_tables(const Rank&, const Views&, uint32_t, std::vector<toy::Write>&, std::string&) { return true; }

uint16_t bf(float f) { return banz::core::scalar::f32_to_bf16_rne(f); }
std::vector<int32_t> ints(const cs::Bytes& b) {
    std::vector<int32_t> v(b.size() / 4u);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

bool open(Rank& r, const Config& cfg, std::string& err) {
    r.cfg   = &cfg;
    r.rings = std::make_unique<Rings>();
    const cs::TakeFn take  = [&](uint64_t bytes) { return r.card.alloc(bytes, err); };
    const auto       graph = [](bool draft, uint32_t rows) { return GraphOf{draft, rows}; };
    const auto       lay   = [](const Graph&, std::vector<toy::Kv>& layers, toy::Pool& pool, std::string*) {
        toy::Kv kv;
        kv.layer = 7, kv.kv_row = kRows, kv.list_width = 11u, kv.window = 8u, kv.ring = 12u, kv.read_blocks = 1u;
        layers = {kv, kv}, layers[1].layer = 8;
        pool.ring_row = {0u, 12u}, pool.rows = 24u;
        return true;
    };
    const std::vector<uint32_t> drafts = {6u, 9u}, commits = {2u, 4u, 8u, 40u};
    const auto fast = [](Driver& d, std::string&) { return d.fast = true; };
    return cs::build_drafter(r, drafts, commits, graph, lay, take, *r.rings, err) &&
        cs::arm_drafter(r, *r.rings, fast, err);
}

// ---- the walk ----

void walks() {
    std::mt19937                    rng(5u);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const uint32_t                  rank = 3u, width = kVocab / 2u;
    std::vector<float>              pred(kVocab * rank), succ(kVocab * rank);
    for (float& v : pred) v = g(rng);
    for (float& v : succ) v = g(rng);
    const banz::spec::PairTables pairs{pred.data(), succ.data(), rank, kVocab};
    cd::PairMax                  bound;
    check(bound.build(pairs, 0u), "the pair bound");
    cd::WalkPolicy cfg;
    for (uint32_t t = 0u; t < 40u; ++t) {
        std::vector<std::vector<float>> rows(kBlock, std::vector<float>(kVocab));
        cs::DraftParts                  parts(2u);
        for (uint32_t p = 0; p < 2u; ++p) {
            parts[p].shard_elems = width, parts[p].k = width, parts[p].num_rows = kBlock + 1u;
            parts[p].rows.assign(size_t(kBlock + 1u) * width, cs::DraftCand{});
        }
        for (uint32_t s = 0; s < kBlock; ++s) {
            for (uint32_t v = 0; v < kVocab; ++v) {
                rows[s][v] = std::round(g(rng) * 4.0f);  // ties
                parts[v / width].rows[size_t(s + 1u) * width + v % width] = {rows[s][v], int32_t(v % width)};
            }
            for (auto& part : parts) {  // best first is a heap by `worse` too
                const auto row = part.rows.begin() + std::ptrdiff_t(size_t(s + 1u) * width);
                std::sort(row, row + width, [](const auto& a, const auto& b) { return a.val > b.val ||
                                                                              (a.val == b.val && a.id < b.id); });
            }
        }
        std::vector<int32_t> want;
        for (int32_t prev = int32_t(t % kVocab), s = 0; s < int32_t(kBlock); ++s) {
            int32_t best = -1;
            float   top  = 0.0f;
            for (int32_t v = 0; v < int32_t(kVocab); ++v) {
                uint32_t before = 0u;  // the walk sees the best `width` words of the two ranks' lists
                for (int32_t w = 0; w < int32_t(kVocab); ++w) {
                    const float at = rows[size_t(s)][size_t(v)], is = rows[size_t(s)][size_t(w)];
                    before += is > at || (is == at && w < v);
                }
                if (before >= width) continue;
                float x = 0.0f;
                for (uint32_t k = 0; k < rank; ++k) x += pred[size_t(prev) * rank + k] * succ[size_t(v) * rank + k];
                x += rows[size_t(s)][size_t(v)];
                if (best < 0 || x > top) best = v, top = x;
            }
            want.push_back(prev = best);
        }
        std::string          err;
        cd::MarkovWalkResult plain, wide;
        const auto           walk = [&](uint32_t head, cd::MarkovWalkResult& out) {
            return cs::walk_draft_rows(cfg, {pairs, bound, kVocab, width, head}, parts, 1u, kBlock,
                                       int32_t(t % kVocab), {}, {}, 0u, out, err);
        };
        check(walk(width, plain) && walk(4u, wide), "both walks run: " + err);
        check(plain.tokens == want && wide.tokens == want, "both walks find the best word of every step");
    }
    cs::DraftParts       bad(1u);
    std::string          err;
    cd::MarkovWalkResult out;
    check(!cs::walk_draft_rows(cfg, {pairs, bound, kVocab, 2u, 4u}, bad, 0u, 1u, 0, {}, {}, 0u, out, err) &&
              err.find("rank 0") != std::string::npos, "a rank that read nothing is refused: " + err);
}

// ---- plans and launches ----

void plans(Rank& r) {
    Rings&      m = *r.rings;
    std::string err;
    check(m.draft->rows == kBlock && m.batch_drafts.size() == 2u && m.commits.size() == 4u &&
          m.commits[3]->arena != 0u &&
              m.commits[1]->driver.fast, "every plan is built and armed");
    check(m.views.kv[1].cache_va == m.pool_va + 12u * kRows * 2u && m.views.kv[0].slots == 3u,
          "one pool of rings, paged");
    check(m.draft->views.kv[0].meta_va == m.draft->views.kv[1].meta_va &&
          m.draft->views.kv[0].block_va != m.draft->views.kv[1].block_va,
          "one seq_meta for every stage, a read table each");
    check(cs::draft_plan(m, 3u) == m.draft.get() && cs::draft_plan(m, 4u)->rows == 6u &&
          cs::draft_plan(m, 10u) == nullptr &&
              cs::commit_plan(m, 5u)->rows == 8u && cs::commit_plan(m, 41u) == nullptr,
                  "the smallest plan that holds the rows");
    Rings off;
    off.views = m.views, off.views.kv[1].ring = 13u;
    check(!cs::rings_ok(Rank::kDraft, off, err) && err.find("Toy stage layer 8") == 0u,
          "a ring off the books is refused: " + err);
    Rank bad;
    bad.cfg = r.cfg;
    const cs::TakeFn            take = [&](uint64_t bytes) { return bad.card.alloc(bytes, err); };
    const std::vector<uint32_t> none, commits = {13u};
    const auto lay = [&](const Graph&, std::vector<toy::Kv>& layers, toy::Pool& pool,
                         std::string*) { return (layers = m.views.kv, pool = m.pool, true); };
    Rings two;
    check(!cs::build_drafter(bad, none, commits, [](bool d, uint32_t n) { return GraphOf{d, n}; }, lay, take, two,
                             err) &&
              err == "Toy 13 row commit plan: toy graph", "a plan that does not compile names itself: " + err);
}

// The rank's logits shard of `rows` rows: known values, so the best words are known.
void set_words(Rank& r, uint32_t rows) {
    r.words.assign(size_t(rows) * kVocab / 2u, 0.0f);
    for (size_t i = 0; i < r.words.size(); ++i) r.words[i] = float((i * 7u) % 31u);
}
void check_top(const Rank& r, const cs::RankDraftTop& top, uint32_t rows, uint32_t k, const std::string& what) {
    const uint32_t n  = kVocab / 2u;
    bool           ok = top.num_rows == rows && top.shard_elems == n && top.rows.size() == size_t(rows) * k;
    for (uint32_t j = 0; ok && j < rows; ++j) {
        std::vector<cs::DraftCand> all;
        for (uint32_t v = 0; v < n; ++v) all.push_back({r.words[size_t(j) * n + v], int32_t(v)});
        std::sort(all.begin(), all.end(),
                  [](const auto& a, const auto& b) { return a.val > b.val || (a.val == b.val && a.id < b.id); });
        std::vector<int32_t> got, want;  // the best k as a set: the merge over the ranks puts them in order
        for (uint32_t i = 0; i < k; ++i) got.push_back(top.rows[size_t(j) * k + i].id), want.push_back(all[i].id);
        std::sort(got.begin(), got.end()), std::sort(want.begin(), want.end());
        ok = ok && got == want;
    }
    check(ok, what + ": the rank's best words of every row");
}

void drafts(Rank& r) {
    const std::vector<cs::DraftItem> items = {{2u, 50, 11, 3u}, {0u, 7, 12, 1u}, {1u, 9, 13, 2u}};
    std::vector<int32_t>             meta(24u), list(66u);
    for (size_t i = 0; i < meta.size(); ++i) meta[i] = int32_t(100u + i);
    for (size_t i = 0; i < list.size(); ++i) list[i] = int32_t(i);
    std::string      err;
    cs::RankDraftTop top;
    set_words(r, 6u);
    r.ran.clear();
    check(cs::draft_chats(r, items, meta, list, 4u, top, err), "three chats in one launch: " + err);
    const Plan& d  = *r.rings->batch_drafts[0];
    const Ran&  a  = r.ran.back();
    const auto  in = [&](const char* n) { return ints(a.in.at(n)); };
    check(a.rows == 6u && in("tok") == std::vector<int32_t>{11, 9, 9, 12, 13, 9},
          "each chat its anchor, then the noise id");
    check(in("pos") == std::vector<int32_t>{50, 51, 52, 7, 9, 10} &&
          in("slot") == std::vector<int32_t>{2, 2, 2, 0, 1, 1}, "positions and slots");
    check(a.in.at("other") == cs::Bytes(12u, 0u) && a.in.size() == 5u, "an input it does not know is zeros");
    check(std::memcmp(at(d.views.kv[0].meta_va), meta.data(), 96u) == 0 &&
          std::memcmp(at(d.views.kv[0].mask_va), list.data(), 264u) == 0, "the lists are on the card");
    check(reinterpret_cast<const int32_t*>(at(d.views.kv[1].block_va))[0] == 48, "the tables point at each row's chat");
    check_top(r, top, 6u, 4u, "three chats");
    const std::vector<cs::DraftItem> five = {{0u, 1, 5, 3u}, {1u, 1, 6, 9u}, {2u, 1, 7, 0u}};
         // 3 + 3 + 1 = 7 rows on the plan of 9
    meta.resize(28u), list.resize(77u);
    set_words(r, 9u);
    check(cs::draft_chats(r, five, meta, list, 2u, top, err), "seven rows on the plan of nine: " + err);
    const Plan& nine = *r.rings->batch_drafts[1];
    const auto* pad  = reinterpret_cast<const int32_t*>(at(nine.views.kv[0].meta_va));
    check(r.ran.back().rows == 9u && ints(r.ran.back().in.at("pos"))[7] == -1 &&
          ints(r.ran.back().in.at("slot"))[8] == 3 && pad[7u * 4u + 1u] == -1 && pad[8u * 4u] == 0 &&
              reinterpret_cast<const int32_t*>(at(nine.views.kv[0].mask_va))[77] == -1 && nine.table_slots[8] == -1,
                  "rows past the chats are padding");
    check_top(r, top, 7u, 2u, "seven rows");
    meta.resize(12u), list.resize(33u);
    check(cs::draft_chat(r, 1u, 90, 17, meta, list, 3u, top, err), "one chat's block: " + err);
    check(ints(r.ran.back().in.at("tok")) == std::vector<int32_t>{17, 9, 9} &&
          ints(r.ran.back().in.at("pos")) == std::vector<int32_t>{90, 91, 92} && r.rings->draft->table_slot == 1,
              "anchor and noise at three positions");
    check_top(r, top, 3u, 3u, "one chat");
    const uint32_t before = r.card.batches;
    top.walk_ask = true;
    check(cs::draft_chat(r, 1u, 91, 18, meta, list, 3u, top, err) && top.walk_done && r.walked == 301u &&
          r.card.batches == before + 1u, "a walk on the cards takes the place of the read, the tables stay");
    check(!cs::draft_chats(r, items, meta, list, 4u, top, err) && err.find("off 6 rows") != std::string::npos,
          "lists of other rows are refused: " + err);
    check(!cs::draft_chats(r, {{0u, 1, 5, 3u}, {0u, 1, 5, 3u}, {0u, 1, 5, 3u}, {0u, 1, 5, 3u}}, meta, list, 4u, top,
                           err) && err.find("no plan for 12") != std::string::npos,
                               "rows past the largest plan: " + err);
}

void commits(Rank& r) {
    const size_t          width = Rank::kDraft.tap_width;
    std::vector<uint16_t> tap(3u * width);
    for (size_t i = 0; i < tap.size(); ++i) tap[i] = uint16_t(i);
    std::string err;
    check(cs::commit_chat(r, 2u, 50, 3u, tap.data(), err), "three rows on the plan of four: " + err);
    const Ran one = r.ran.back();
    check(one.rows == 4u && ints(one.in.at("pos")) == std::vector<int32_t>{50, 51, 52, 52} &&
          ints(one.in.at("slot")) == std::vector<int32_t>{2, 2, 2, 2} &&
              std::memcmp(one.in.at("tap").data() + 3u * width * 2u, tap.data() + 2u * width, width * 2u) == 0,
                  "the last row is repeated");
    const auto* mix = reinterpret_cast<const float*>(one.in.at("mix").data());
    check(mix[0] == 1.0f && mix[3] == 1.0f && mix[4] == 0.0f, "the identity mix, rows fastest");
    check(cs::commit_chats(r, {{1u, 5, tap.data() + width}, {0u, 6, tap.data()}, {2u, 7, tap.data()}}, err),
          "rows of three chats: " + err);
    const Ran& many = r.ran.back();
    check(ints(many.in.at("pos")) == std::vector<int32_t>{5, 6, 7, -1} &&
          ints(many.in.at("slot")) == std::vector<int32_t>{1, 0, 2, -1} &&
              std::memcmp(many.in.at("tap").data(), tap.data() + width, width * 2u) == 0, "padding rows write nothing");
    check(!cs::commit_chats(r, {{1u, 5, nullptr}}, err) && !cs::commit_chat(r, 0u, 1, 41u, tap.data(), err) &&
          err == "Toy commit of 41 rows has no plan", "no tap and no plan: " + err);
}

// ---- the tap ----

// A step's driver with its two taps in `arena`, every value known.
struct Step {
    Driver                d;
    std::vector<uint16_t> arena;
    explicit Step(uint32_t rows) {
        d.of.rows = rows, d.taps = {"L1.hc", "L2.hc"};
        for (const auto& t : d.taps) d.add(t.c_str(), uint64_t(rows) * kStreams * kHidden * 2u, false);
        arena.resize(d.plan_.arena_bytes / 2u);
        for (size_t i = 0; i < arena.size(); ++i) arena[i] = bf(float((i * 37u) % 113u) - 50.0f);
    }
    uint64_t va() const { return va_of(arena.data()); }
    std::vector<uint16_t> want(uint32_t row) const {  // the row a commit takes
        std::vector<uint16_t> out;
        for (const auto& t : d.taps) {
            const uint16_t* p = arena.data() + d.plan_.find(t)->offset / 2u + size_t(row) * kStreams * kHidden;
            for (uint32_t c = 0; c < kHidden;
                 ++c) out.push_back(bf((banz::core::scalar::bf16_to_f32(p[c]) + banz::core::scalar::bf16_to_f32(p[kHidden + c])) / 2.0f));
        }
        return out;
    }
};

void taps() {
    Step step(2500u);
    for (const auto& [name, maps, async, card_rows]
         : {std::tuple{"async chain", true, true, 8u}, std::tuple{"launches that wait", true, false, 8u},
                                                       std::tuple{"host mean", true, true, 9999u},
                                                           std::tuple{"scratch", false, true, 1u}}) {
        for (const uint32_t n : {1u, 9u, 1024u, 2400u}) {
            Card  card;
            Stage stage{cs::StreamMean{"toy_mean", "toy_mean.o", kStreams, 4u}};
            card.d.maps = maps, card.d.async = async, stage.elf_dir = "toy";
            std::vector<uint16_t> out;
            std::string           err;
            const std::string     what = std::string(name) + ", " + std::to_string(n) + " rows";
            bool ok = cs::read_taps(card, step.d, step.va(), 70u, n, out, err, &stage, card_rows) &&
                out.size() == size_t(n) * kTaps * kHidden;
            for (uint32_t j = 0; ok && j < n; ++j) {
                const auto w = step.want(70u + j);
                ok = std::equal(w.begin(), w.end(), out.begin() + std::ptrdiff_t(size_t(j) * w.size()));
            }
            check(ok, what + ": every row's means in tap order " + err);
            check(card.d.launches == (maps && n >= card_rows ? 2u * ((n + 1023u) / 1024u) : 0u), what + ": launches");
            stage.clear(card.d);
        }
    }
    for (int k = 0; k < 6; ++k) {
        Card  card;
        Stage stage{cs::StreamMean{"toy_mean", "toy_mean.o", kStreams, 4u}};
        stage.elf_dir = "toy", card.d.fail_launch = k, card.d.async = k % 2 == 0;
        std::vector<uint16_t> out;
        std::string           err;
        check(!cs::read_taps(card, step.d, step.va(), 0u, 2400u, out, err, &stage, 1u) &&
              err.find("tap collapse L") == 0u, "a failed launch ends the read: " + err);
        stage.clear(card.d);
    }
    Card                  card;
    std::vector<uint16_t> out;
    std::string           err;
    check(!cs::read_taps(card, step.d, step.va(), 2499u, 2u, out, err, static_cast<Stage*>(nullptr), 1u) &&
          !cs::read_taps(card, Driver{}, 0u, 0u, 1u, out, err, static_cast<Stage*>(nullptr), 1u),
              "rows past the launch and a driver with no tap are refused");
}

struct CheckRow {
    uint32_t        slot_id = 0u;
    int32_t         position = 0;
    bool            want_greedy = true, want_topk = false, want_logits = false, want_tap = true;
    int32_t         rope_position = -1;
    uint32_t        tree_meta = 0u;
    const uint16_t* embed = nullptr;
    int32_t         ladder_end = 0;
};

void behind(Rank& r) {
    std::vector<CheckRow>   rows;
    std::vector<cs::TapRow> fed;
    for (uint32_t j = 0; j < 3u; ++j) rows.push_back({.slot_id = 1u, .position = int32_t(20u + j)});
    rows.push_back({.slot_id = 0u, .position = 4});  // one row: no drafts, stays with the flush
    for (uint32_t j = 0; j < 2u; ++j) rows.push_back({.slot_id = 2u, .position = int32_t(j)});
    for (uint32_t j = 0; j < rows.size(); ++j) fed.push_back({j, rows[j].slot_id, rows[j].position});
    const auto plan = cs::behind::plan_step(Rank::kBehind, rows, [](uint32_t, int32_t) { return true; });
    check(plan.planned(1u) && !plan.planned(0u) && plan.planned(2u) && plan.chats.size() == 2u,
          "the chats with drafts are planned");
    Step                 step(8u);
    cs::behind::Counters ct;
    std::string          err;
    r.ran.clear();
    check(cs::behind::commit_behind_launch(r, step.d, step.va(), fed, plan, &ct, err),
          "the commit behind the check: " + err);
    size_t seen = 0u;
    for (const Ran& ran : r.ran) {
        const auto pos = ints(ran.in.at("pos")), slot = ints(ran.in.at("slot"));
        for (size_t j = 0; j < pos.size(); ++j) {
            if (pos[j] < 0) continue;
            const auto it = std::find_if(fed.begin(), fed.end(), [&](const auto& t) { return t.position == pos[j] &&
                                                                                     int32_t(t.slot) == slot[j]; });
            const auto w  = it == fed.end() ? std::vector<uint16_t>{} : step.want(it->row);
            seen += !w.empty() && std::memcmp(ran.tap.data() + j * w.size() * 2u, w.data(), w.size() * 2u) == 0 ? 1u
                : 0u;
        }
        check(ran.kept, "the tap input is left as the card wrote it");
    }
    check(seen == 5u && ct.rows == 5u && r.step_in_dev_va.empty(), "every planned row commits its own tap");
    check(cs::behind::commit_behind_launch(r, step.d, step.va(), fed, {}, nullptr, err), "no plan, nothing to do");
}

// ---- the tree and the files ----

struct Move {
    uint32_t src_node = 0u, dst_slot = 0u;
};

void backbone(Rank& r, std::vector<uint16_t>& mem) {
    toy::Kv a;
    a.layer = 1, a.kv_source = 1, a.ratio = 2u, a.kv_row = kRows, a.window = 8u, a.ring = 16u, a.slots = 3u,
        a.pool_rows = 120u;
    mem.resize(120u * kRows);
    for (size_t i = 0; i < mem.size(); ++i) mem[i] = uint16_t(i);
    a.pool_va = a.cache_va = va_of(mem.data());
    r.views.kv = {a};
    r.pool.rows = 40u, r.pool.write = {{2, 3, 4}};
}

void tree(Rank& r) {
    std::vector<uint16_t> mem;
    backbone(r, mem);
    const std::vector<uint16_t> was = mem;
    const std::vector<Move>     moves = {{3u, 1u}, {4u, 2u}, {5u, 5u}};
    std::string                 err;
    check(cs::compact_tree_rows(r, 1u, 14, std::span<const Move>(moves), err), "the kept branch moves: " + err);
    const auto row = [&](const std::vector<uint16_t>& m,
                         uint32_t i) { return std::vector<uint16_t>(m.begin() + (40u + i) * kRows,
                                                                    m.begin() + (41u + i) * kRows); };
    check(row(mem, 15u) == row(was, 1u) && row(mem, 0u) == row(was, 2u) && row(mem, 1u) == row(was, 1u) &&
          mem[0] == 0u, "node rows to their final ring rows, across the ring's end");
}

struct Top {
    static constexpr uint32_t    kMaxK = 2u;
    std::array<cs::DraftCand, 2> cands{};
    uint32_t                     count = 0u, shard_elems = 0u;
};

void files(Rank& r, const std::string& dir) {
    std::vector<uint16_t> mem;
    backbone(r, mem);
    struct Best {
        float    best_val = 2.0f;
        int32_t  best_local_id = 4;
        uint32_t shard_elems = 12u;
    };
    Step step(8u);
    r.tap_sink = [](const Driver&, uint64_t, const std::vector<cs::TapRow>&, std::string&) { return true; };
    cs::prompt_dump_wrap_taps(r);
    std::string                     err;
    const std::vector<cs::TapRow>   fed = {{2u, 1u, 18}, {3u, 1u, 19}};
    check(r.tap_sink(step.d, step.va(), fed, err), "the sink still runs: " + err);
    std::vector<cs::BatchRow> rows(20u);
    for (size_t j = 0; j < rows.size(); ++j) rows[j].slot_id = 1u, rows[j].position = int32_t(j);
    rows.back().want_greedy = true;
    const std::vector<std::vector<float>> out(20u);
    const std::vector<Best>               best(20u);
    check(cs::prompt_dump_after(r, rows.data(), rows.size(), out, &best,
                                static_cast<const std::vector<Top>*>(nullptr), err), "the prompt's files: " + err);
    const auto read = [&](const std::string& part) {
        std::ifstream f(dir + "/p0_w0_" + part + ".bin", std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    const std::string win = read("L1_window"), comp = read("L1_comp"), taps = read("drafter_taps");
    check(win.size() == 16u * kRows * 2u && reinterpret_cast<const uint16_t*>(win.data())[0] == (40u + 4u) * kRows,
          "the ring's rows, oldest first (position 4 of slot 1)");
    check(comp.size() == 10u * kRows * 2u && reinterpret_cast<const uint16_t*>(comp.data())[0] == (40u + 16u) * kRows,
          "ten compressed rows from the write table's blocks");
    check(taps.size() == 2u * kTaps * kHidden * 2u &&
          std::memcmp(taps.data(), step.want(2u).data(), kTaps * kHidden * 2u) == 0, "the drafter's input rows");
    check(read("answer").find("argmax 2.0") == 0u && read("meta").find("slot=1 end=20\n") == 0u,
          "the answer and the meta file");
}

}  // namespace drafttoy

int main() {
    using namespace drafttoy;
    const std::string dir = "draft_dump";
    std::filesystem::create_directories(dir);
    ::setenv("BANZ_CORE_PROMPT_DUMP", dir.c_str(), 1);
    ::setenv("BANZ_CORE_PROMPT_DUMP_MIN", "16", 1);
    const Config cfg;
    Rank         r;
    std::string  err;
    walks();
    check(open(r, cfg, err), "the drafter opens: " + err);
    plans(r), drafts(r), commits(r), taps(), behind(r), tree(r), files(r, dir);
    r.tap_wb.clear(r.card.d);
    return toy::done("core session draft");
}
