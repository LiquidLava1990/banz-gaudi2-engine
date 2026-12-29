// SPDX-License-Identifier: Apache-2.0
// The batched step of banz/core/session on a made up model (4 layers, the upper two with a window of 8, 3 chats, 16
// words): the launch sizes of the environment, the bucket plans largest first, the launches of a step with their
// tables, inputs, taps and logits, the prompt ladder's cut, the refusals and what a rerun puts back.
#include "banz/core/session/launch_steps.hpp"
#include "core_session_host_card.hpp"
#include "core_session_table_toy.hpp"
#include "core_session_toy.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>

namespace cs = banz::core::session;
using toy::check;

namespace steptoy {

using hosttoy::at, hosttoy::Kernel, hosttoy::kHidden, hosttoy::kStreams;
constexpr uint32_t kWords = 16u;

float word(int32_t token, int32_t position, uint32_t k) {
    return float((token * 7 + position * 3 + int32_t(k) * 5) % int32_t(kWords)) + float(k) * 0.01f;
}

struct Views {
    std::vector<toy::Kv>    kv;
    std::vector<toy::Index> indexer;
    std::vector<toy::Tail>  tails;
};
int external_views(const Views&) { return 0; }

struct Options {
    uint32_t rows = 0u;
};
struct Graph {
    ge::ModelGraphSpec        s;
    const ge::ModelGraphSpec& spec() const { return s; }
};
struct Executor {
    bool refuses = false;
    bool set_op_cut_layer(uint32_t, std::string* why) { return !refuses ||
                                                       (*why = "a step part runs across it", false); }
    size_t last_step_ops() const { return 6u; }
    size_t last_step_plan_ops() const { return 6u; }
};

banz::OpDispatchRecord op(int32_t layer, const char* name) {
    banz::OpDispatchRecord rec;
    rec.layer_idx = layer, rec.op_name = name;
    return rec;
}

inline std::vector<uint32_t> g_planned;  // every compile, in order

struct Driver {
    Graph                     g;
    hosttoy::Registry         reg;
    Executor                  exec;
    banz::act::ActivationPlan plan_;
    std::vector<std::string>  taps = {"tap"};
    uint32_t                  n    = 0u;
    size_t                    range_end = 0u, range_begin = 0u;
    bool                      leg_goes_on = false;
    bool                      fast = false;
    struct {
        std::vector<banz::OpDispatchRecord> ops = {op(0, "a"), op(1, "a"), op(1, "b"), op(2, "a"), op(3, "a"),
                                                   op(-2, "final_norm")};
    } tr;
    Driver() {
        auto& s = g.s;
        s.num_hidden_layers = 4u, s.hidden_size = kHidden, s.residual.hc_mult = kStreams;
        s.attention.sliding_window_size          = 8u;
        s.layer_schedule.attention_layers        = {0u, 1u, 2u, 3u};
        s.layer_schedule.sliding_attention_layers = {2u, 3u};
    }
    const Graph&                     graph() const { return g; }
    hosttoy::Registry&               registry() { return reg; }
    const auto&                      trace() const { return tr; }
    const std::vector<std::string>&  tap_buffers() const { return taps; }
    uint32_t                         rows() const { return n; }
    const banz::act::ActivationPlan& activation_plan() const { return plan_; }
    Executor&                        executor() { return exec; }
    void                             set_step_op_range_end(size_t end) { range_end = end; }
    void                             set_step_leg(size_t begin, bool goes_on) { range_begin = begin, leg_goes_on = goes_on; }
    void add(const char* name, uint64_t bytes, bool in = true) {
        banz::act::PlannedBuffer b;
        b.name = name, b.bytes = bytes, b.offset = plan_.arena_bytes;
        b.kind = in ? banz::act::Role::StepIn : banz::act::Role::Out;
        plan_.arena_bytes += (bytes + 255u) / 256u * 256u;
        plan_.buffers.push_back(b);
    }
    bool compile(const Options& o, std::string* err) {
        g_planned.push_back(o.rows);
        if (o.rows == 6u) return (*err = "toy graph", false);
        n = o.rows;
        for (const char* name : {"tok", "pos", "slot", "img", "keep", "L1.group"}) add(name, n * 4u);
        add("mix", uint64_t(n) * kStreams * 4u);
        add("tap", uint64_t(n) * kStreams * kHidden * 2u, false);
        add("step.logits", uint64_t(n) * kWords * 4u, false);
        return true;
    }
    bool share_kernels(const Driver&, std::string*) { return true; }
    bool plan(int, int, std::string*) { return true; }
    bool cache_mme(std::string*) { return true; }
    bool enable_fast_path(bool on, std::string*) { return (fast = on, true); }
};

struct Config {
    uint32_t     max_slots = 3u, positions = 128u, world = 1u;
    bool         mtp = false, indexer = false;
    toy::Shared* kv_pages = nullptr;
};

struct Ran {
    uint32_t                               bucket = 0u;
    size_t                                 rows = 0u, cut = 0u, range = 0u;
    bool                                   tree = false, deferred = false;
    std::vector<int32_t>                   token, position, slots;
    std::vector<std::pair<size_t, size_t>> head;
};

enum class Kernels { Toy };
struct Rank {
    static constexpr cs::ChatSpec    kChat{8u, 16u, 3u, 2u, 5u, 16u, "toy: dense slices only"};
    static constexpr cs::FeedSpec    kFeed{4u, {2u, 5u}, "toy_sum"};
    static constexpr cs::InputNames  kInputs{"tok", "pos", "slot", "img", "keep", "mix", ".group", ".rows"};
    static constexpr cs::RowSwitches kRows{"TOY_TOP", "TOY_LIST"};
    struct Draft {
        uint32_t ring;
    };
    static constexpr Draft kDraft{6u};
    using TableWrite = toy::Write;
    using FeedCrew = cs::RowCrew<tabletoy::Rows>;
    using Plan     = cs::BucketPlan<Views, Driver, toy::Write>;
    using Sink     = std::function<bool(const Driver&, uint64_t, const std::vector<cs::TapRow>&, std::string&)>;

    const Config*                                cfg = nullptr;
    hosttoy::Card                                card;
    Driver                                       driver;
    Views                                        views;
    toy::Pool                                    pool;
    std::vector<size_t>                          list_slice = {0u, 1u};
    uint64_t                                     arena = 0u, shared_bucket_arena = 0u, shared_bucket_arena_size = 0u;
    uint32_t                                     rank = 0u, chunk = 16u, piece = 16u, max_bucket = 32u;
    int                                          addrs = 0;
    Kernels                                      kernels = Kernels::Toy;
    banz::RankOrderReduce*                       reduce = nullptr;
    std::map<uint32_t, std::unique_ptr<Plan>>    buckets;
    cs::TapStage<Kernel>                         tap_wb{cs::StreamMean{"toy_mean", "toy_mean.o", kStreams, 4u}};
    std::unordered_map<std::string, uint64_t>    step_in_dev_va;
    cs::Inputs                                   cached_batch_in, cached_leg_in;
    std::vector<tabletoy::State>                 ngram = std::vector<tabletoy::State>(3u), ngram_before;
    cs::RowFeed<tabletoy::Rows>                  feed;
    Sink                                         tap_sink, behind_sink;
    std::optional<int>                           step_refusal;
    bool                                         defer_step_refusal = false;
    struct {
        std::unique_ptr<hosttoy::Workers> build_pool;  // none: the reads scan alone
    } mme_attn;
    // what the made up model is told to do, and what it saw
    std::vector<uint32_t>   named;
    bool                    batches = true, prunes = true, shares = true, timed = false;
    int                     fail_launch = -1;
    std::vector<Ran>        ran;
    std::vector<cs::BatchRow> alone;
    std::vector<uint32_t>   warmed;
    std::vector<cs::TapRow> taps, behind;
    uint32_t                warm_top = 0u, before = 0u, after = 0u, planned = 0u;
    Ran                     next;  // what the hooks before a launch noted
};

const tabletoy::Table*       row_table(const Rank&) { return nullptr; }
uint32_t                     feed_threads(const Rank&) { return 1u; }
bool                         feed_shared_on(const Rank&) { return false; }
bool                         late_copies_on(const Rank&) { return false; }
const std::vector<uint32_t>& named_rows(const Rank& r) { return r.named; }
const char*                  kernels_name(Kernels) { return "toy kernels"; }
Options                      options(const Rank&, const ge::SramWindow&, uint32_t rows) { return {rows}; }
bool                         serving_path(const Rank&) { return true; }
bool                         shares_arena(const Rank& r) { return r.shares; }
const char*                  bucket_note(const Rank&, const Options&) { return ""; }
void                         warm_rank(Rank& r, uint32_t top) { r.warm_top = top; }
void warm_bucket(Rank& r, uint32_t rows, Driver& d, uint64_t arena) {
    if (d.rows() == rows && arena != 0u) r.warmed.push_back(rows);
}
bool plans_ok(const Rank&, std::string&) { return true; }
void buckets_planned(Rank& r) { ++r.planned; }
bool steps_batched(const Rank& r) { return r.batches; }
bool step_timed(const Rank& r) { return r.timed; }
bool prunes_head(const Rank& r) { return r.prunes; }
bool reads_host_meta(const Rank&, uint32_t rows) { return rows == 8u; }
void before_tables(Rank& r, const Rank::Plan&, const cs::BatchRow*, const cs::Launch&) { ++r.before; }
void after_tables(Rank& r, const Rank::Plan&) { ++r.after; }
uint32_t carried_lanes(const Rank&, const std::string& name) { return name == "mix" ? kStreams : 1u; }
void carry_block_list(const Rank&, const Rank::Plan&, const Rank::Plan&, std::vector<banz::core::CarriedBuffer>&) {}
bool card_copy(Rank&, Rank::Plan&, uint64_t to, uint64_t from, uint64_t bytes, std::string&) {
    std::memcpy(at(to), at(from), bytes);
    return true;
}

bool chat_tables(const Rank&, const Views& v, uint32_t slot, std::vector<toy::Write>& out, std::string&) {
    for (const toy::Kv& kv : v.kv) out.push_back({kv.block_va, {int32_t(slot * 100u) + kv.layer}});
    return true;
}
bool write_batch_meta(Rank& r, const Rank::Plan&, const std::vector<int32_t>& positions, std::string&, bool defer,
                      const std::vector<uint32_t>* tree) {
    r.next.position = positions, r.next.deferred = defer;
    check(tree == nullptr || tree->size() == positions.size(), "a tree's words, one a launch row");
    return true;
}
bool one_row(Rank& r, const cs::BatchRow& w, cs::Inputs& in, std::string&) {
    in = cs::text_row(r.views, Rank::kInputs, kStreams, w.position, w.token, w.slot_id);
    return true;
}
bool finish_rows(const Rank&, std::vector<cs::Inputs>& per_row, size_t n, const banz::act::ActivationPlan& plan,
                 cs::Inputs& in, std::string& err) {
    static constexpr const char* kSame[] = {"mix"};
    for (size_t j = n; j < per_row.size(); ++j) per_row[j] = cs::padding_row(per_row.front(), 3u, kSame);
    return cs::merge_rows(per_row, plan, [](const std::string& s) { return s == "mix"; }, in, err);
}

std::vector<int32_t> ints(const void* p, size_t n) {
    std::vector<int32_t> v(n);
    std::memcpy(v.data(), p, n * 4u);
    return v;
}
void put_words(const Driver& d, uint64_t arena, size_t j, int32_t token, int32_t position) {
    auto* out = reinterpret_cast<float*>(at(arena + d.activation_plan().find("step.logits")->offset)) + j * kWords;
    for (uint32_t k = 0; k < kWords; ++k) out[k] = word(token, position, k);
}

bool run_row(Rank& r, const cs::BatchRow& w, const cs::LmHeadHint&, std::string&) {
    r.alone.push_back(w);
    put_words(r.driver, r.arena, 0u, w.token, w.position);
    return true;
}
bool run_launch(Rank& r, Rank::Plan& b, const cs::Inputs& in, cs::LaunchRun& run, std::string& err) {
    if (int(r.ran.size()) == r.fail_launch) return (err = "toy launch", false);
    Ran ran    = std::exchange(r.next, Ran{});
    ran.bucket = b.driver.rows(), ran.rows = run.l.at.size(), ran.cut = run.cut, ran.range = b.driver.range_end;
    ran.tree = run.tree, ran.head = run.head.runs;
    ran.token = ints(in.at("tok").data(), ran.bucket);
    ran.slots = ints(at(b.views.kv[0].block_va), ran.bucket);
    for (size_t j = 0; j < ran.rows && run.cut == 0u; ++j) put_words(b.driver, b.arena, j, ran.token[j],
                                                                     ran.position[j]);
    r.ran.push_back(std::move(ran));
    return true;
}

bool open(Rank& r, const Config& cfg, std::string& err) {
    r.cfg = &cfg;
    toy::Kv a, b;
    a.layer = 1, a.kv_source = 1, a.ratio = 2u, a.ring = 64u, a.read_blocks = 1u;
    b.layer = 2, b.list_width = 8u, b.ring = 64u, b.read_blocks = 1u;
    r.views.kv = {a, b};
    if (!r.driver.compile({1u}, &err)) return false;
    r.arena       = r.card.alloc(r.driver.activation_plan().arena_bytes, err);
    r.tap_sink    = [&r](const Driver&, uint64_t, const std::vector<cs::TapRow>& t, std::string&) {
        r.taps.insert(r.taps.end(), t.begin(), t.end());
        return true;
    };
    r.behind_sink = [&r](const Driver&, uint64_t, const std::vector<cs::TapRow>& t, std::string&) {
        r.behind.insert(r.behind.end(), t.begin(), t.end());
        return true;
    };
    g_planned.clear();
    return r.arena != 0u;
}

// ---- the launch sizes of the environment ----

void sizes() {
    uint32_t             rows = 0u;
    std::string          err;
    const cs::RowSetting top{"TOY_TOP", 24u, " (the toy's)", 32u};
    check(cs::rows_from_env(top, rows, err) && rows == 24u, "not set: the runner's size");
    setenv("TOY_TOP", "99999999999999999999999", 1);
    check(cs::rows_from_env(top, rows, err) && rows == 32u, "a huge size is capped");
    for (const char* bad : {"0", "", "8x", "-4"}) {
        setenv("TOY_TOP", bad, 1);
        check(!cs::rows_from_env(top, rows, err) && err.find("unset it for 24 (the toy's)") != std::string::npos,
              "refused: " + err);
    }
    unsetenv("TOY_TOP");
    const std::vector<uint32_t> none, named = {8u, 32u};
    check(cs::row_buckets(none).size() == banz::kPaddedRowBuckets.size() && cs::row_buckets(named).size() == 2u,
          "the named buckets, else all");
}

void solo() {
    Config      cfg;
    Rank        r;
    std::string err;
    const auto  shape = [&](const char* rows, std::vector<uint32_t> named) {
        setenv("BANZ_CORE_SOLO_PIECE", rows, 1);
        r.chunk = r.piece = 8u, r.max_bucket = 64u, r.named = std::move(named), err.clear();
        return cs::solo_piece_shape(r, err);
    };
    check(open(r, cfg, err), "open: " + err);
    check(shape("0", {}) && r.chunk == 8u, "off");
    check(shape("8", {}) && r.chunk == 8u, "the shared piece's rows change nothing");
    check(shape("32", {8u, 32u}) && r.chunk == 32u && r.piece == 8u, "the lone reader's piece");
    check(!shape("33", {}) && err.find("no padded row bucket") != std::string::npos, "no bucket: " + err);
    check(!shape("128", {}) && err.find("needs TOY_TOP of at least 128 (now 64)") != std::string::npos, "past: " + err);
    check(!shape("32", {8u, 64u}) && err.find("needs 32 in TOY_LIST") != std::string::npos, "not named: " + err);
    check(r.chunk == 8u, "a refused size leaves the piece");
    unsetenv("BANZ_CORE_SOLO_PIECE");
}

// ---- the plans ----

void plans() {
    Config      cfg;
    Rank        r;
    std::string err;
    r.named = {8u, 16u, 32u};
    check(open(r, cfg, err) && cs::plan_buckets(r, 3u, err), "the named buckets: " + err);
    check(g_planned == std::vector<uint32_t>{32u, 16u, 8u}, "largest first");
    check(r.buckets.at(8u)->arena == r.buckets.at(32u)->arena && r.shared_bucket_arena == r.buckets.at(32u)->arena,
          "the smaller buckets in the largest one's arena");
    check(r.warm_top == 32u && r.warmed == std::vector<uint32_t>{1u, 8u, 16u, 32u} && r.planned == 1u, "warmed");
    check(r.buckets.at(16u)->driver.fast && r.buckets.at(16u)->views.kv[1].table_rows == 16u, "its path and views");
    check(cs::bucket_of(r, 16u, err) == r.buckets.at(16u).get() && g_planned.size() == 3u, "made once");
    check(cs::bucket_of(r, 64u, err) == nullptr && err == "a 64 row bucket is past TOY_TOP's 32 rows", "past: " + err);
    check(cs::warm_bucket_tables(r, err) && r.buckets.at(8u)->table_slots == std::vector<int32_t>(8u, -1), "tables");
    Rank bad;
    bad.shares = false, bad.chunk = 8u;
    check(open(bad, cfg, err) && !cs::plan_buckets(bad, 3u, err) && err == "6 row bucket: toy graph", "fails: " + err);
    check(bad.buckets.at(8u)->arena != 0u && bad.shared_bucket_arena == 0u && bad.planned == 1u, "an arena each");
}

// ---- the steps ----

std::vector<cs::BatchRow> piece(uint32_t slot, int32_t from, uint32_t n) {
    std::vector<cs::BatchRow> rows(n);
    for (uint32_t i = 0; i < n; ++i) {
        rows[i].slot_id = slot, rows[i].position = from + int32_t(i);
        rows[i].token = int32_t((uint32_t(from) + 5u * i + slot) % 11u);
    }
    return rows;
}

struct Out {
    std::vector<std::vector<float>> logits;
    std::vector<cs::RankArgmax>     best;
    std::vector<cs::RankTopkRow>    top;
    std::string                     err;
    bool run(Rank& r, const std::vector<cs::BatchRow>& rows, uint32_t padded = 0u,
             const std::vector<cs::BatchRow>* next = nullptr) {
        r.ran.clear(), r.alone.clear(), r.taps.clear(), r.behind.clear(), logits.clear(), err.clear();
        return cs::step_batch(r, rows.data(), rows.size(), padded, false, logits, err, &best, &top,
                              next != nullptr ? next->data() : nullptr, next != nullptr ? next->size() : 0u);
    }
};

// Every row's answer against the made up model's words: the shard, its best word and its best 64 as asked, else none.
void answers(const std::vector<cs::BatchRow>& rows, const Out& o, const std::string& what) {
    for (size_t i = 0; i < rows.size(); ++i) {
        const cs::BatchRow& w  = rows[i];
        std::vector<float>  is(kWords);
        for (uint32_t k = 0; k < kWords; ++k) is[k] = word(w.token, w.position, k);
        const int32_t best = int32_t(std::max_element(is.begin(), is.end()) - is.begin());
        const std::string at = what + ", row " + std::to_string(i);
        check(o.logits[i] == (w.want_logits ? is : std::vector<float>{}), at + ": logits");
        check(o.best[i].best_local_id == (w.want_greedy ? best : -1), at + ": best word");
        const auto top = std::max_element(o.top[i].cands.begin(), o.top[i].cands.end(),
                                          [](const auto& a, const auto& b) { return a.val < b.val; });
        check(o.top[i].count == (w.want_topk ? kWords : 0u) && top->id == (w.want_topk ? best : -1), at + ": best 64");
    }
}

std::vector<cs::BatchRow> mixed() {  // a prompt of 40 rows on chat 0 and two writing chats
    std::vector<cs::BatchRow> rows = piece(0u, 0, 40u);
    rows.back().want_logits = rows.back().want_greedy = true;
    rows.push_back(piece(1u, 5, 1u)[0]), rows.back().want_greedy = rows.back().want_topk = true;
    rows.push_back(piece(2u, 9, 1u)[0]), rows.back().want_logits = true;
    return rows;
}

void steps() {
    Config      cfg;
    Rank        r;
    Out         o;
    r.named = {8u, 24u, 32u};
    check(open(r, cfg, o.err), "open: " + o.err);
    const auto rows = mixed();
    check(o.run(r, rows), "a prompt and two chats: " + o.err);
    answers(rows, o, "mixed");
    check(r.ran.size() == 3u && r.ran[0].bucket == 24u && r.ran[0].rows == 18u && r.ran[1].rows == 16u &&
              r.ran[2].bucket == 8u && r.ran[2].rows == 8u, "pieces of 16 and the chats with the first");
    check(r.ran[0].slots[15] == 1 && r.ran[0].slots[16] == 101 && r.ran[0].slots[17] == 201 && r.ran[0].slots[18] == -1,
          "each launch row's chat, padding rows none");
    check(r.ran[0].position[17] == 9 && r.ran[0].position[18] == -1 && r.ran[2].deferred && !r.ran[0].deferred,
          "positions, and the copy left out where the host's is read");
    check(r.ran[0].head == std::vector<std::pair<size_t, size_t>>{{16u, 2u}} && r.ran[1].head.empty() &&
              r.ran[2].head == std::vector<std::pair<size_t, size_t>>{{7u, 1u}}, "the head's rows");
    check(r.before == 3u && r.after == 3u, "the notes around the tables");
    check(r.taps.size() == 6u + 2u + 6u + 6u && r.taps[0].position == 10 && r.behind.size() == r.taps.size(),
          "each chat's rows within the ring of its newest");
    r.timed = true;
    const auto next = piece(1u, 6, 8u);
    check(o.run(r, rows, 32u, &next) && r.ran[0].bucket == 32u, "the scheduler's bucket, a hint of the next step");
    answers(rows, o, "padded");
    r.batches = false;
    check(o.run(r, rows) && r.ran.empty() && r.alone.size() == rows.size() && r.taps.size() == rows.size(),
          "one by one");
    answers(rows, o, "one by one");
    r.batches = true;
    check(o.run(r, {rows.back()}) && r.ran.empty() && r.alone.size() == 1u && r.alone[0].slot_id == 2u,
          "one row alone");
    answers({rows.back()}, o, "alone");
}

void apart() {  // a chat whose rows leave a gap runs alone, after the launches
    Config cfg;
    Rank   r;
    Out    o;
    check(open(r, cfg, o.err), "open: " + o.err);
    std::vector<cs::BatchRow> rows = piece(1u, 4, 6u);
    rows[3].position = 20, rows[4].position = 21, rows[5].position = 22;
    for (const cs::BatchRow& w : piece(0u, 0, 5u)) rows.push_back(w);
    for (cs::BatchRow& w : rows) w.want_logits = true;
    check(o.run(r, rows) && r.ran.size() == 1u && r.ran[0].rows == 5u && r.alone.size() == 6u, "a gap: " + o.err);
    answers(rows, o, "a gap");
}

void refused() {
    Config cfg;
    Rank   r;
    Out    o;
    r.named = {8u, 24u, 32u};
    check(open(r, cfg, o.err), "open: " + o.err);
    auto rows = mixed();
    r.fail_launch = 1;
    check(!o.run(r, rows) && o.err.find("toy launch") != std::string::npos && o.err != "toy launch",
          "names the launch: " + o.err);
    r.fail_launch = -1;
    rows[2].slot_id = 3u;
    check(!o.run(r, rows) && o.err.find("slot 3 of 3") != std::string::npos && r.ran.empty(), "no such chat: " + o.err);
    check(!cs::step_batch(r, nullptr, 0u, 0u, false, o.logits, o.err) &&
          o.err == "a batched step needs at least one row",
          "no rows");
    check(cs::batch_label(r, 5u, 8u) ==
              "batched step of 5 rows (scheduler bucket 8, launches of up to 32 rows, toy kernels)", "the header");
    cs::Launch l;
    l.at = {0u, 1u}, l.bucket = 1u;
    check(!cs::step_launch(r, rows.data(), l, o.logits, o.err) && o.err == "2 rows fit no padded row bucket", o.err);
}

// ---- the ladder ----

void ladder() {
    Config cfg;
    Rank   r;
    Out    o;
    r.chunk = 32u;
    check(open(r, cfg, o.err), "open: " + o.err);
    const banz::core::PromptLadder lad = cs::rank_ladder(r);
    check(lad.layers == 4u && lad.first_upper == 2u && lad.window == 8u, "the two upper layers keep a window");
    auto rows = piece(0u, 0, 32u);
    for (cs::BatchRow& w : rows) w.ladder_end = 64;
    check(o.run(r, rows) && r.ran.size() == 1u && r.ran[0].cut == 3u && r.ran[0].range == 3u,
          "stops before layer 2: " + o.err);
    check(r.taps.empty() && r.behind.empty() && r.buckets.at(32u)->driver.range_end == 0u,
          "no taps, the range put back");
    rows.back().want_greedy = true;
    check(o.run(r, rows) && r.ran[0].cut == 0u && !r.taps.empty(), "a row that answers runs all layers");
    answers(rows, o, "ladder's end");
    rows.back().want_greedy = false;
    r.buckets.at(32u)->ladder_cuts.clear(), r.buckets.at(32u)->driver.exec.refuses = true;
    check(o.run(r, rows) && r.ran[0].cut == 0u && r.ran[0].range == 0u, "no clean cut: the whole step");
    check(o.run(r, piece(1u, 0, 8u)) && r.ran[0].cut == 0u, "few rows of a chat: the whole step");
}

// ---- the small parts ----

struct Pair {
    bool     found = false;
    uint32_t lo = 0u, hi = 0u;
    int32_t  token = 0, position = 0;
};

void parts() {
    std::vector<cs::BatchRow> rows(4u);
    for (uint32_t i = 0; i < 4u; ++i) rows[i].slot_id = i, rows[i].position = 3, rows[i].token = int32_t(i % 2u);
    cs::Launch l;
    l.at = {0u, 1u, 2u, 3u}, l.bucket = 4u;
    const Pair p = cs::trace_rows<Pair>(rows.data(), l);
    check(p.found && p.lo == 0u && p.hi == 2u && p.position == 3, "two rows in step");
    rows[2].token = rows[3].token = 9;
    check(!cs::trace_rows<Pair>(rows.data(), l).found, "none in step");
    std::vector<uint32_t> metas;
    check(!cs::tree_metas_of(rows.data(), l, metas) && metas.empty(), "no tree");
    rows[1].tree_meta = 7u, l.bucket = 8u;
    check(cs::tree_metas_of(rows.data(), l, metas) && metas == std::vector<uint32_t>{0u, 7u, 0u, 0u, 0u, 0u, 0u, 0u},
          "a tree");
    rows[3].want_tap = false;
    check(cs::launch_tap_rows(rows.data(), l, 6u).size() == 3u, "a row the drafter does not want");
    check(cs::plan_slim_lm_head_slices(32u, {{31u, 1u}}).empty() &&
          cs::plan_slim_lm_head_slices(64u, {{63u, 1u}}).size() == 1u &&
              cs::plan_slim_lm_head_slices(128u, {{0u, 1u}, {127u, 1u}}).size() == 2u &&
              cs::plan_slim_lm_head_slices(128u, {{0u, 64u}}).empty() &&
              cs::plan_slim_lm_head_slices(128u, {{4u, 2u}, {5u, 1u}}).empty(), "the head's row slices");
    uint64_t off = 0u, len = 0u;
    check(cs::logit_row(320u, 5u, 2u, off, len) && off == 128u && len == 64u &&
          !cs::logit_row(321u, 5u, 2u, off, len) &&
              !cs::logit_row(320u, 5u, 5u, off, len), "a row of the words");
}

void rerun() {
    Config      cfg;
    Rank        r;
    std::string err;
    check(open(r, cfg, err), "open: " + err);
    check(cs::max_verify_depth(r) == 16u, "a check as deep as the piece");
    r.views.kv[0].ring = 18u;
    check(cs::max_verify_depth(r) == 11u, "a check as deep as the tightest ring lets it");
    r.ngram[1].seen = 4u, r.step_refusal = 1;
    cs::step_watch_begin(r, false);
    check(r.defer_step_refusal && !r.step_refusal, "the watch");
    r.ngram[1].seen = 9u;
    cs::step_put_back(r);
    check(r.ngram[1].seen == 4u, "the look back as before the step");
    r.ngram[1].seen = 6u;
    cs::step_watch_begin(r, true);
    cs::step_put_back(r);
    cs::step_watch_end(r);
    check(r.ngram[1].seen == 4u && !r.defer_step_refusal, "a rerun keeps the first run's");
}

}  // namespace steptoy

int main() {
    setenv("BANZ_PROMPT_LADDER", "1", 1);
    steptoy::sizes();
    steptoy::solo();
    steptoy::plans();
    steptoy::steps();
    steptoy::apart();
    steptoy::refused();
    steptoy::ladder();
    steptoy::parts();
    steptoy::rerun();
    return toy::done("core session steps");
}
