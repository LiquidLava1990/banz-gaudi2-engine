// SPDX-License-Identifier: Apache-2.0
// The walk of one live step (banz/core/session/live_step.hpp), the attention of a step (attention_step.hpp), the choice
// of the expert loop (expert_loops.hpp) and the dense FP8 jobs' hooks (core/ffn/dense_job_hooks.hpp) on a made up model:
// layers with "look", "pick", "blend" and "wide" ops and two sums, "scores" and "parts". Every call is written down.
#include "core_session_toy.hpp"

#include "banz/core/ffn/dense_job_hooks.hpp"
#include "banz/core/session/attention_step.hpp"
#include "banz/core/session/expert_loops.hpp"
#include "banz/core/session/live_step.hpp"

// The made up model's names for the switches of the logits read (the step hooks share its header).
inline const banz::core::LogitsReadSwitches& banz::core::logits_read_switches() noexcept {
    static const LogitsReadSwitches k{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return k;
}

namespace cs = banz::core::session;
using Rec    = banz::OpDispatchRecord;
using toy::check;

namespace {

std::string g_log;  // every call, one word each
void ev(const std::string& w) { g_log += w + " "; }
bool said(const std::string& w) { return g_log.find(w + " ") != std::string::npos; }

Rec op(int32_t layer, const char* name, banz::StepOpKind kind = banz::StepOpKind::TPC) {
    Rec r{};
    r.layer_idx = layer, r.op_name = name, r.op_kind = kind;
    return r;
}

// ---- The walk ----

struct Dev {
    uint64_t at = 100u;
    bool     is_open() const { return true; }
    uint64_t compute_cg_target() const { return at; }
    uint64_t kernel_epoch() const { return 1u; }
    uint64_t last_async_chain_target() const { return at; }
    bool     wait_compute_cg(uint64_t t, double, std::string*) { return ev("wait" + std::to_string(t)), true; }
    bool     memcpy_h2d(uint64_t, uint64_t, uint64_t, std::nullptr_t, std::string*) { return ev("copy"), true; }
};
struct Card {
    Dev  d;
    Dev& dev() { return d; }
    bool put(uint64_t va, const void*, size_t n, std::string&) { return ev("put" + std::to_string(va) + "x" + std::to_string(n)), true; }
};
struct Rank {
    uint32_t rank = 1u;
    Card     card;
    int      feed_fails = -1;
    struct Feed {
        Rank& r;
        bool  try_submit(Dev&, uint32_t part, uint64_t, std::string* e) {
            ev("feed" + std::to_string(part));
            if (int(part) == r.feed_fails) return *e = "no rows", false;
            return true;
        }
        void drain(Dev&) { ev("drain"); }
    } feed{*this};
    struct Exchange {
        bool on = true, stuck = false;
        bool ready() const { return on; }
        bool wait_inflight(double, std::string* e) { return ev("idle"), *e = stuck ? "stuck" : "", !stuck; }
    } roce_ksob;
    struct Reduce { void abort() { ev("abort"); } } crew;
    Reduce* reduce             = &crew;
    bool    defer_step_refusal = false;
    struct Refusal {
        std::string why;
        void        note(std::string w) { why = std::move(w); }
    } step_refusal;
};
struct Registry { const ::ge::TpcKernelSlot* find(const std::string&) const { return nullptr; } };
struct Driver {
    Registry              reg;
    const Registry&       registry() const { return reg; }
    banz::LiveStepBuffers bufs;
    bool                  runs = true;
    std::string           why;
    struct Executor {
        Driver& d;
        void set_card(Dev* c) { ev(c != nullptr ? "card" : "no_card"); }
        void execute_live_step_status(int, const banz::LiveStepBuffers& b, banz::LiveStepStatus* st) {
            std::string e;
            ev(b.op_hooks.skip && b.op_hooks.skip(op(1, "look")) ? "run_hooked" : "run_plain");
            if (b.collective_cb) b.collective_cb(op(1, "scores"), 0u, &e);
            st->ok = d.runs, st->error = d.why;
        }
    };
    Executor               executor() { return {*this}; }
    int                    request() const { return 0; }
    uint32_t               rows() const { return 8u; }
    banz::LiveStepBuffers& step_buffers(uint64_t) { return bufs; }
};
struct Sum {
    const char* name;
    bool        chain_done = true, mesh_done = true;
    bool        end_chain_sum() { return ev(std::string("chain_") + name), chain_done; }
    bool        end_mesh_sum() { return ev(std::string("mesh_") + name), mesh_done; }
};
struct Model {
    static constexpr const char* kGuarded = "pick weights";
    bool fills = true, hangs = true, async = true;
    Sum  scores{"scores"}, parts{"parts"};
    banz::core::finite::StepLatch latch;

    bool fill(std::string& err) { return ev("fill"), err = fills ? "" : "no input", fills; }
    bool hang(cs::LiveStep& s, cs::CollectiveCb& cb, std::string& err) {
        ev("hang");
        s.own_hooks().skip = [](const Rec& r) { return r.op_name == "look"; };
        cb = [inner = std::move(cb)](const Rec& r, uint64_t t, std::string* e) { return ev("wrapped"), inner(r, t, e); };
        return err = hangs ? "" : "no part", hangs;
    }
    void starts() { ev("starts"); }
    void ran(bool ok) { ev(ok ? "ran" : "ran_bad"); }
    template <class F> void each_sum(const F& f) { f("scores_sum", scores), f("parts_sum", parts); }
    bool chain_sums_async() const { return async; }
    void ended() { ev("ended"); }
    banz::core::finite::StepLatch& bad_values() { return latch; }
};
struct Step {
    Rank        r;
    Driver      d;
    Model       m;
    std::string err;
    bool        ok = false;
    void run() {
        g_log.clear(), err.clear();
        d.bufs.op_hooks = {};
        ok = cs::run_live_step(r, d, 0x1000u, [](const Rec&, uint64_t, std::string*) { return ev("sum"), true; }, m, err);
        check(!d.bufs.op_hooks.skip && !d.bufs.collective_cb, "the kept buffers hold nothing of the step");
        check(g_log.size() > 6u && g_log.compare(g_log.size() - 6u, 6u, "drain ") == 0, "no late row copy outlives the step");
    }
};

void test_walk() {
    Step s;
    s.run();
    check(s.ok && g_log == "fill feed0 feed1 hang starts card run_hooked wrapped sum no_card ran chain_scores chain_parts idle ended "
                           "mesh_scores mesh_parts drain ", "a step's calls in order: " + g_log);
    s.m.async = false;
    s.run();
    check(s.ok && !said("idle"), "no sum may still run: nothing to wait for");
    s.m.fills = false;
    s.run();
    check(!s.ok && s.err == "no input" && g_log == "fill drain ", "no input: nothing goes out");
    s.m.fills = true, s.r.feed_fails = 1;
    s.run();
    check(!s.ok && s.err == "no rows" && g_log == "fill feed0 feed1 drain ", "late rows that cannot go end it");
    s.r.feed_fails = -1, s.m.hangs = false;
    s.run();
    check(!s.ok && s.err == "no part" && g_log == "fill feed0 feed1 hang drain ", "a refused part ends it before a launch");
}

void test_walk_fails() {
    Step s;
    s.d.runs = false, s.d.why = "launch";
    s.m.scores.mesh_done = false;
    s.run();
    check(!s.ok && s.err == "live step: launch" && said("ran_bad") && said("mesh_scores") && said("mesh_parts") && said("abort"),
          "a failed step gives up both sums and frees the crew: " + s.err);
    s.d.why.clear();
    s.run();
    check(s.err == "live step: refused", "a refusal without a reason is still named");
    s.d.runs = true;
    s.run();
    check(!s.ok && s.err == "live step: async scores_sum handle was never finished" && !said("mesh_parts") && said("abort"),
          "a sum left on the mesh: " + s.err);
    s.m.scores.mesh_done = true, s.m.parts.chain_done = false, s.r.roce_ksob.stuck = true;
    s.run();
    check(!s.ok && s.err == "live step: ksob split parts_sum token was never finished" && said("idle"), "the first reason stays: " + s.err);
    s.m.parts.chain_done = true;
    s.run();
    check(!s.ok && s.err == "live step: roce_ksob wait_inflight: stuck", "an exchange that does not end: " + s.err);
}

void test_bad_values() {
    Step  s;
    float bad[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    s.m.latch.note(3, bad, 2u, 1u);
    s.run();
    check(!s.ok && s.err.find("non-finite pick weights on rank 1 at layer 3, row 1") != std::string::npos && !said("abort"),
          "refused after its sums: " + s.err);
    check(!s.m.latch.tripped(), "the finding is told once");
    s.m.latch.note(3, bad, 2u, 1u);
    s.r.defer_step_refusal = true;
    s.run();
    check(s.ok && s.err.empty() && s.r.step_refusal.why.find("row 1") != std::string::npos, "a crew that reruns steps goes on");
}

// ---- The expert loops ----

struct Few {
    struct Plan {} plan;
    bool  takes = true;
    void* gemms = nullptr;
    template <class D, class G>
    Plan* plan_for(Dev&, D&, uint64_t, const banz::LiveStepBuffers&, const std::string&, uint32_t, uint32_t, G* g) {
        return ev("few"), gemms = g, takes ? &plan : nullptr;
    }
    void install_hooks(Dev&, banz::LiveStepBuffers& b, Plan&, banz::StepOpHooks& saved, bool& wrapped) {
        ev("few_on"), cs::keep_hooks(b, saved, wrapped);
    }
};
struct Loop {
    struct Plan {
        std::vector<uint8_t> layer_mask{0u, 1u, 1u};
        uint32_t             rows = 8u;
    } plan;
    bool                         takes = true;
    std::function<void(int32_t)> on_route_wait;
    struct { void prepare(Dev&) { ev("images"); } } stage1_images;
    static bool is_routed_skip_op(const std::string& n) { return n == "blend"; }
    template <class D>
    Plan* plan_for(Dev&, D&, uint64_t, const banz::LiveStepBuffers&, const std::string&, uint32_t, uint32_t) {
        return ev("loop"), takes ? &plan : nullptr;
    }
    template <class D>
    bool run_layer(Dev&, D&, const Plan&, int32_t l, uint32_t, uint32_t, uint32_t rows, std::string*) {
        return ev("layer" + std::to_string(l) + "x" + std::to_string(rows)), true;
    }
};
struct LoopRank {
    struct Cfg { std::string elfs; uint32_t world = 4u; } c;
    Card       card;
    const Cfg* cfg  = &c;
    uint32_t   rank = 0u;
};
struct LoopStep {
    LoopRank              r;
    Driver                d;
    Few                   few;
    Loop                  loop;
    banz::LiveStepBuffers bufs;
    cs::LiveStep          s{bufs};
    cs::ExpertLoops<LoopRank, Driver, Few, Few::Plan, Loop, Loop::Plan> l{r, d, 0u, few, loop, true, true, false};
    std::vector<uint8_t>  moved{0u, 0u, 1u};
    int                   gemms    = 0;
    bool                  launches = true;
    void hang(std::vector<int32_t> pos) {
        l.hang_loop(s, {pos.data(), pos.size(), true}, &gemms, [](const std::string& o) { return o == "pick"; }, moved,
                    [this](int32_t layer, std::string*) { return ev("moved" + std::to_string(layer)), launches; });
    }
    bool after(int32_t layer) { std::string e; return bufs.op_hooks.after(op(layer, "pick"), &e); }
};

void test_loops() {
    g_log.clear();
    LoopStep a;
    a.l.ask_few_rows(a.s, &a.gemms);
    a.l.plan_loop(a.bufs);
    a.hang({1, 2, -1});
    check(a.l.few_runs && a.l.few_plan == &a.few.plan && a.few.gemms == &a.gemms && g_log == "few few_on ", "the few rows loop takes the step: " + g_log);
    g_log.clear();
    LoopStep b;
    b.few.takes = false;
    b.l.ask_few_rows(b.s, &b.gemms);
    b.l.plan_loop(b.bufs);
    b.hang({1, 2, -1});
    check(!b.l.few_runs && g_log == "few loop ", "declined: the compact loop, planned once: " + g_log);
    const auto& h = b.bufs.op_hooks;
    check(h.skip(op(1, "blend")) && !h.skip(op(0, "blend")) && h.sync_after(op(1, "pick")) && h.async_after(op(2, "pick")), "its layers and drains");
    g_log.clear();
    b.loop.on_route_wait = [](int32_t l) { ev("wait_work" + std::to_string(l)); };
    check(b.after(1) && b.after(2) && g_log == "layer1x2 moved2 wait_work2 images wait100 layer2x2 ", "a moved shared expert starts in the wait: " + g_log);
    g_log.clear(), b.launches = false;
    check(!b.after(2) && g_log == "moved2 ", "one that fails ends the step");
}

// A loop that has the card place the rows: every layer goes behind its route without a wait of its own, the kernel is the
// first launch behind it, then a moved shared expert, and one wait covers the kernel.
struct CardLoop : Loop {
    bool places = true;
    bool oncard_route_takes(Dev&, const Plan&) { return places; }
    void launch_oncard_route(Dev&, const Plan&, int32_t l, uint32_t rows) { ev("card" + std::to_string(l) + "x" + std::to_string(rows)); }
};

void test_loops_on_card() {
    LoopStep s;
    CardLoop loop;
    cs::ExpertLoops<LoopRank, Driver, Few, Few::Plan, CardLoop, CardLoop::Plan> l{s.r, s.d, 0u, s.few, loop, false, true, true};
    const std::vector<int32_t> pos{1, 2, -1};
    const auto hang = [&] {
        l.hang_loop(s.s, {pos.data(), pos.size(), true}, &s.gemms, [](const std::string& o) { return o == "pick"; }, s.moved,
                    [](int32_t layer, std::string*) { return ev("moved" + std::to_string(layer)), true; });
    };
    hang();
    const auto& h = s.bufs.op_hooks;
    check(h.async_after(op(1, "pick")) && h.async_after(op(2, "pick")) && !(h.sync_after && h.sync_after(op(1, "pick"))), "no layer drains for the route");
    g_log.clear();
    check(s.after(1) && s.after(2) && g_log == "card1x2 images wait100 layer1x2 card2x2 moved2 images wait100 layer2x2 ", "kernel, moved shared expert, one wait: " + g_log);
}

void test_loops_first() {
    LoopStep a;
    a.l.loop_first = true, a.loop.takes = false;
    g_log.clear();
    a.l.ask_few_rows(a.s, &a.gemms);
    a.l.plan_loop(a.bufs);
    a.hang({1});
    check(a.l.few_runs && a.l.few_plan == nullptr && g_log == "loop loop few few_on ", "the compact loop first, the few rows loop when it declines: " + g_log);
    LoopStep b;
    b.l.few_may = b.l.loop_may = false, b.l.loop_first = true;
    g_log.clear();
    b.l.ask_few_rows(b.s, &b.gemms);
    b.hang({1});
    check(!b.l.few_runs && !b.s.wrapped && g_log.empty(), "neither may run: the planned ops do");
}

// ---- The attention ----

struct Attn {
    struct Plan {
        std::vector<int>         layers{1, 2};
        std::array<uint8_t, 128> layer_mask{};
        uint32_t                 rows = 8u;
    } plan;
    bool takes = true;
    static bool is_sink_attn_op(const std::string& n) { return n == "look"; }
    static bool is_q_rope_op(const std::string& n) { return n == "turn"; }
    template <class D>
    Plan* plan_for(Dev&, D&, uint64_t, const banz::LiveStepBuffers&, const std::string&, uint32_t) { return ev("attn"), takes ? &plan : nullptr; }
    void begin_step() { ev("begin"); }
    void set_host_row_slots(const int32_t*, size_t n) { ev("slots" + std::to_string(n)); }
    void set_host_seq_meta(uint64_t, const int32_t*, size_t) { ev("meta"); }
    void set_host_mask_list(uint64_t, const int32_t*, size_t) { ev("list"); }
    template <class C> void note_list_rows(const Plan&, uint32_t, const C&, uint32_t, uint32_t) { ev("need"); }
    template <class C>
    bool run_layer(Dev&, const Plan&, int32_t l, uint32_t rows, std::string*, const C&, uint32_t, uint32_t, bool prior) {
        return ev("look" + std::to_string(l) + "x" + std::to_string(rows) + (prior ? "behind" : "")), true;
    }
    // What the prompt steps' early list rows ask for; no step here has that many rows.
    struct Tally {
        bool     note_cut() { return false; }
        bool     note(uint32_t) { return false; }
        uint64_t cut() const { return 0u; }
        uint64_t whole() const { return 0u; }
    } need_tally, emit_tally;
    banz::core::key_search::RowSpan list_rows_made(int32_t) const { return {}; }
    bool early_shard_rows(banz::core::key_search::RowSpan&) const { return false; }
    void record_mask_ready_target(int32_t, uint64_t, bool) {}
    void record_early_target(int32_t, uint64_t, banz::core::key_search::RowSpan) {}
};
struct CardAttn {
    int plan = 0;
    template <class D, class A, class F>
    int* admit(Dev&, D&, A&, const Attn::Plan&, const std::string&, const F&, uint32_t) { return ev("admit"), &plan; }
    bool launch_layer(Dev&, int&, int32_t l, std::string*) { return ev("card" + std::to_string(l)), true; }
};
struct Slab {
    struct Slice { size_t seq_meta_offset, seq_meta_bytes, mask_offset, mask_bytes; };
    std::vector<int32_t> words = std::vector<int32_t>(64u, 0);
    uint8_t*       data() { return reinterpret_cast<uint8_t*>(words.data()); }
    const uint8_t* data() const { return reinterpret_cast<const uint8_t*>(words.data()); }
    size_t         size() const { return words.size() * 4u; }
    Slice          slice(size_t i) const { return {i * 64u, 32u, 128u + i * 64u, 32u}; }
};
struct ChatPlan {
    struct Kv { uint64_t meta_va, mask_va; uint32_t window = 0u, list_width = 4u; };
    Driver driver;
    struct { std::vector<Kv> kv{{0x100u, 0x200u}, {0x300u, 0x400u}}; } views;
    std::unique_ptr<Slab> slab = std::make_unique<Slab>();
    uint64_t              slab_dev_va = 0u, meta_va = 0x500u;
    bool                  meta_h2d_deferred = true;
};
struct AttnRank : LoopRank {
    Attn                mme_attn;
    CardAttn            card_attn;
    std::vector<size_t> list_slice;
    int                 crew = 0;
    int*                reduce = &crew;
    struct Index { bool launch_cached_or_temp(Dev&, uint64_t, const std::vector<::ge::ChainOpSpec>&, std::string*) { return true; } } mme_idx;
    std::unordered_map<uint32_t, std::unique_ptr<ChatPlan>> buckets;
};

void test_attention() {
    AttnRank r;
    r.buckets[8u] = std::make_unique<ChatPlan>();
    Driver other;
    ChatPlan* const mine = cs::plan_of_driver(r, r.buckets[8u]->driver);
    check(mine == r.buckets[8u].get() && cs::plan_of_driver(r, other) == nullptr, "a step's plan is found by its driver");
    check(!cs::step_in_tree(mine, 2u, false) && cs::step_in_tree(mine, 2u, true), "the caller says it is a tree");
    mine->slab->words[6] = 1;
    check(cs::step_in_tree(mine, 2u, false) && !cs::step_in_tree(mine, 1u, false), "or a row of the step does");
    mine->slab->words[6] = 0;
    check(!cs::step_in_tree(static_cast<ChatPlan*>(nullptr), 2u, false), "a step without a plan has no row meta");
}

struct AttnStep {
    AttnRank                                    r;
    std::map<std::string, std::vector<uint8_t>> in;
    std::string                                 err;
    ChatPlan*                                   plan;
    AttnStep() {
        r.buckets[8u] = std::make_unique<ChatPlan>(), plan = r.buckets[8u].get();
        r.mme_attn.plan.layer_mask[1] = r.mme_attn.plan.layer_mask[2] = 1u;
        r.list_slice = {0u, 0u};
        const int32_t pos[4] = {5, 6, 7, -1};
        for (const char* n : {"step.positions", "step.row_slots"}) in[n].resize(16u), std::memcpy(in[n].data(), pos, 16u);
    }
    cs::AttentionStep run(banz::LiveStepBuffers& b) {
        g_log.clear();
        cs::LiveStep s{b};
        const auto   a = cs::hang_attention(s, r, plan->driver, 0u, plan, in, true);
        plan->meta_h2d_deferred = true;
        check(cs::send_row_meta(r, plan, a, in, err), "the row meta goes");
        return a;
    }
};

void test_attention_forms() {
    AttnStep    x;
    std::string e;
    ::unsetenv("BANZ_CORE_CARD_ATTN");
    banz::LiveStepBuffers host;
    auto                  a = x.run(host);
    check(a.every_layer && !a.on_card && g_log == "attn begin slots4 meta list meta ", "the host plans every layer, no row meta for the card: " + g_log);
    const auto& h = host.op_hooks;
    g_log.clear();
    check(h.skip(op(1, "look")) && !h.skip(op(0, "look")) && h.async_after(op(2, "turn")) && !h.sync_after && h.after(op(2, "turn"), &e) &&
              g_log == "look2x3behind ", "its launch goes behind the turn, for the rows in use: " + g_log);
    x.r.mme_attn.plan.layers = {1};
    banz::LiveStepBuffers part;
    a = x.run(part);
    check(!a.every_layer && said("put1280x256"), "a layer is left to the planned kernels: they read the row meta: " + g_log);
    x.r.mme_attn.takes = false;
    banz::LiveStepBuffers none;
    a = x.run(none);
    check(!a.every_layer && !none.op_hooks.skip && g_log == "attn put1280x256 ", "no plan: the planned ops run");
    x.r.mme_attn.takes = true, x.r.mme_attn.plan.layers = {1, 2};
    ::setenv("BANZ_CORE_CARD_ATTN", "1", 1);
    banz::LiveStepBuffers card;
    a = x.run(card);
    check(a.on_card && said("admit") && said("put1280x256"), "the card form reads the row meta: " + g_log);
    g_log.clear();
    check(card.op_hooks.after(op(1, "turn"), &e) && g_log == "card1 ", "and launches its own chains");
}

// A prompt step wide enough for early list rows: the host's form hangs them and notes which it needs, the card's neither.
void test_attention_lists() {
    ::setenv("BANZ_CORE_EARLY_SHARD_LIST", "1", 1), ::setenv("BANZ_CORE_LIST_NEED", "2", 1);
    AttnStep x;
    x.r.mme_attn.plan.rows = 600u;
    std::vector<int32_t> pos(600u, 9);
    for (const char* n : {"step.positions", "step.row_slots"}) x.in[n].resize(2400u), std::memcpy(x.in[n].data(), pos.data(), 2400u);
    ::unsetenv("BANZ_CORE_CARD_ATTN");
    banz::LiveStepBuffers host, card;
    check(!x.run(host).on_card && said("need") && host.op_hooks.replace_pred && host.op_hooks.replace_pred(op(1, "idx_emit")), "the host's early rows");
    ::setenv("BANZ_CORE_CARD_ATTN", "1", 1);
    check(x.run(card).on_card && !said("need") && !card.op_hooks.replace_pred, "the card makes its list itself");
    ::unsetenv("BANZ_CORE_CARD_ATTN");
}

// ---- The dense FP8 jobs ----

struct Gemms {
    uint32_t at_rows = 0u;
    bool     two     = false;
    const int* find(int32_t layer, std::string_view name) const { static const int w = 1; return layer == 1 && name == "wide" ? &w : nullptr; }
    using Args = banz::core::ffn::DenseFp8Gemms::DispatchArgs;
    bool expand_op_into_chain(Dev&, int32_t, std::string_view, const Args& a, uint8_t, std::vector<::ge::ChainOpSpec>& ops, uint64_t& sig,
                              uint8_t& last, std::string*) {
        return ev("expand"), at_rows = a.rows, two = a.allow_dual_mme, ops.emplace_back(), sig += a.a_bf16_va, last = 3u, true;
    }
    bool run_op(Dev&, uint64_t key, int32_t, std::string_view, const Args& a, std::string*, bool async) {
        return ev("alone" + std::to_string(key) + (async ? "async" : "")), at_rows = a.rows, a.c_bf16_va == 0x20u;
    }
};

void test_dense_jobs() {
    banz::LiveStepBuffers b;
    Dev                   dev;
    Gemms                 g;
    bool                  addrs = true;
    b.mme_addrs_cb = [&addrs](const Rec&, uint64_t& a, uint64_t& c, std::string* e) { return a = 0x10u, c = 0x20u, *e = addrs ? "" : "no place", addrs; };
    b.op_hooks.replace_pred = [](const Rec& r) { return r.layer_idx == 7; };
    b.op_hooks.replace_fn   = [](const Rec&, std::string*) { return ev("earlier"), true; };
    banz::core::ffn::hang_dense_jobs(b, dev, g, {nullptr, 5u, 8u, 6u, true});
    const auto&                              h = b.op_hooks;
    std::vector<::ge::MmeDescriptorTemplate> owned;
    std::vector<::ge::ChainOpSpec>           ops;
    uint64_t                                 sig  = 1u;
    uint8_t                                  last = 0u;
    std::string                              e;
    Rec                                      wide = op(1, "wide", banz::StepOpKind::MME);
    g_log.clear();
    check(h.expand_pred(wide) && h.replace_pred(wide) && h.expand_fn(wide, 0u, owned, ops, sig, last, &e) && g.at_rows == 8u && g.two &&
              sig == 0x11u && last == 3u && ops.size() == 1u, "a held job goes into the step's chain, with the step's rows");
    wide.mme_shape.m = 5u;
    check(!h.expand_pred(wide) && h.replace_pred(wide) && h.replace_fn(wide, &e) && g.at_rows == 5u, "one of few rows runs alone");
    check(!h.replace_pred(op(1, "wide")) && !h.replace_pred(op(2, "wide", banz::StepOpKind::MME)) && !h.replace_pred(op(-1, "wide", banz::StepOpKind::MME)),
          "other kinds, layers without FP8 weights and the head stay");
    Rec fused = wide;
    fused.rmw_fused = true;
    check(!h.replace_pred(fused) && h.replace_pred(op(7, "x")) && h.replace_fn(op(7, "x"), &e) && g_log == "expand alone5async earlier ",
          "earlier hooks keep their ops: " + g_log);
    addrs = false;
    check(!h.replace_fn(wide, &e) && e == "no place", "no address: refused");
}

}  // namespace

int main() {
    test_walk();
    test_walk_fails();
    test_bad_values();
    test_loops();
    test_loops_on_card();
    test_loops_first();
    test_attention();
    test_attention_lists();  // first: its switches are read once
    test_attention_forms();
    test_dense_jobs();
    return toy::done("core_session_live_step");
}
