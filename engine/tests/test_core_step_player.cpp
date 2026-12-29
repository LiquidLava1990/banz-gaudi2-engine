// SPDX-License-Identifier: Apache-2.0
// CTests core_step_player_rules, _decode, _piece1 to 4, _loss, _chain and _forge1 to 3: the step player (core/player). "rules": the list's text, the
// room on chip, the clock's rules and the table. The others: a decoder's step on the made up card of test_core_decoder_chain,
// every variant of the automatic list over real sums; a launch left out has to be called for every kernel of the step.
#define BANZ_DECODER_CHAIN_MAIN test_core_decoder_chain_main
#include "test_core_decoder_chain.cpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/decoder/step_bench.hpp"
#include "banz/core/player/chain_bench.hpp"
#include "banz/core/player/kernel_spans.hpp"
#include "banz/core/player/skeleton.hpp"

#include <bit>
#include <fstream>
#include <limits>
#include <set>

namespace {

namespace pl = banz::core::player;

pl::Variant variant(const std::string& line) {
    pl::Variant v;
    std::string err;
    check(pl::parse_variant(line, v, &err), "parses: " + line + " " + err);
    return v;
}

void list_text() {
    for (const char* good : {"same", "kernel a b", "box a 0 half", "box a 4 double", "order deps", "submit 80", "stream whole",
                             "cut 12:4096", "cut 12:4096:1", "tile 24", "move q", "drop a"}) check(variant(good).text == good, good);
    for (const char* good : {"room 2", "order tight", "order path", "split a/b 2", "split a/b 3:0", "late a/b", "waits memory", "waits a/b", "join matrix", "file /x/y"}) check(variant(good).text == good, good);
    const pl::Variant stack = variant("room 2 + order path  +  drop a");
    check(stack.kind == pl::Kind::kStack && stack.parts.size() == 3u && pl::parts_of(stack)[2]->what == "a" && stack.text == "room 2 + order path + drop a", "a stack: " + stack.text);
    check(pl::parts_of(variant("room 2")).size() == 1u, "a change alone is its own only part");
    pl::Variant v;
    for (const char* bad : {"", "same x", "room 1", "split a/b", "split a/b 1", "split a/b 2:5", "join tpc", "room 2 + ", "room 2 + sleep 3", "kernel a", "box a 5 half", "box a 0 third", "order", "order fast", "submit 0", "submit x",
                            "stream on", "cut 0", "cut 12:100", "tile", "tile -1", "move", "drop", "sleep 3"}) {
        check(!pl::parse_variant(bad, v, nullptr), std::string("refused: '") + bad + "'");
    }
    std::vector<pl::Variant> all;
    std::string              err;
    check(pl::parse_list("# head\n\n  same\nmove q\r\n", all, &err) && all.size() == 2u && all[1].what == "q", "a list");
    check(!pl::parse_list("same\nbad line\n", all, &err) && err.find("bad line") != std::string::npos, "a bad line is named: " + err);
}

// ---------------------------------------------------------------------------------------- room on chip

constexpr uint64_t kChip = 0x1000000000000000ull;

sc::StepListOp launch_over(std::vector<std::pair<uint64_t, uint32_t>> at) {
    sc::StepListOp one;
    one.op.engine_group = ge::kScalGroupTpc;
    for (const auto& [va, bytes] : at) {
        one.op.tpc.tensors.push_back(banz::binders::to_block(banz::binders::tensor_2d(va, ge::kTpcDtUint8, bytes, 1u)));
    }
    return one;
}

void room_on_chip() {
    constexpr uint64_t kA = 1ull << 44u, kB = kA + (1ull << 28u), kMiB = 1u << 20u;
    sc::StepListPiece  step;
    step.groups = {{launch_over({{kChip + 6u * kMiB, 2u * kMiB}})},                  // before a is in use
                   {launch_over({{kA, 1u * kMiB}})},                                  // a written
                   {launch_over({{kChip + 7u * kMiB, 1u * kMiB}})},                  // scratch at the top meanwhile
                   {launch_over({{kA, 1u * kMiB}}), launch_over({{kB, 6u * kMiB}})},  // a read, b written
                   {launch_over({{kB, 6u * kMiB}})}};
    std::vector<pl::Moved> all{{"a", kA, 1u * kMiB, 0u}, {"b", kB, 6u * kMiB, 0u}};
    std::string            why;
    check(pl::place_moved({step}, kChip, kChip + 8u * kMiB, all, why), "both find room: " + why);
    check(all[0].to == kChip + 6u * kMiB, "a lies under the scratch that is in use beside it");
    check(all[1].to == kChip, "b fills what a and the scratch leave");
    all = {{"b", kB, 9u * kMiB, 0u}};
    check(!pl::place_moved({step}, kChip, kChip + 8u * kMiB, all, why) && why.rfind("memory:", 0) == 0, "too large is a rule: " + why);
    all = {{"c", kB + (1ull << 30u), kMiB, 0u}};
    check(!pl::place_moved({step}, kChip, kChip + 8u * kMiB, all, why) && why.find("no launch") != std::string::npos, "an unused buffer: " + why);
}

// ---------------------------------------------------------------------------------------- clock and table

pl::Times times(double base, double trial, double drift, double jitter) {
    pl::Times t;
    double    now = 0.0;
    for (uint32_t i = 0u; i < 40u; ++i, now += drift) {
        const bool   on  = i % 4u == 1u || i % 4u == 2u;
        const double off = (i / 4u % 3u == 0u ? jitter : 0.0) * (on ? 1.0 : 0.0);
        (on ? t.trial : t.base).push_back((on ? trial : base) + now + off);
    }
    return t;
}

pl::Row row(const std::string& line, pl::Verdict v, double saved, double spread, bool beats, const std::string& why = "") {
    pl::Row r;
    r.step = "12", r.variant = variant(line), r.verdict = v, r.why = why;
    r.score.saved = saved, r.score.spread = spread, r.score.beats = beats, r.score.runs = 20u;
    return r;
}

void clock_and_table() {
    const pl::Score win = pl::score(times(30.0, 29.0, 0.5, 0.0));
    check(win.runs == 20u && win.beats && std::abs(win.saved - 1.0) < 1e-9, "a gain under a drift is seen, the drift is not");
    check(!pl::score(times(30.0, 30.0, 0.5, 0.0)).beats, "a drift alone is no gain");
    check(!pl::score(times(30.0, 29.9, 0.0, 2.0)).beats, "a gain under its spread does not count");
    std::vector<pl::Row> rows{row("same", pl::Verdict::kEqual, 0.05, 0.04, true), row("drop a", pl::Verdict::kDiffers, 0, 0, false, "off"),
                              row("move q", pl::Verdict::kEqual, 0.4, 0.1, true), row("submit 80", pl::Verdict::kEqual, 0.04, 0.01, true),
                              row("box a 0 half", pl::Verdict::kEqual, 0.9, 0.1, true), row("move v", pl::Verdict::kIllegal, 0, 0, false, "memory: full"),
                              row("kernel a b", pl::Verdict::kDiffers, 5.0, 0.1, true, "off")};
    std::string       why;
    const std::string t = pl::table(rows);
    check(pl::controls_hold(rows, why), "controls hold: " + why);
    check(t.find("| 12 | box a 0 half") < t.find("| 12 | move q") && t.find("| 12 | move q") != std::string::npos, "sorted by ms saved");
    check(t.find("| 12 | submit 80") == std::string::npos, "under the noise floor: not in the table");
    check(t.find("| 12 | kernel a b") == std::string::npos && t.find("- 12, kernel a b: NOT EQUAL") != std::string::npos, "a wrong result is no gain, however fast");
    check(t.find("- 12, move v: illegal, memory: full") != std::string::npos, "the rule is named");
    rows[1].verdict = pl::Verdict::kEqual;
    check(!pl::controls_hold(rows, why) && why.find("planted") != std::string::npos, "a missed fault spoils the play: " + why);
    rows.erase(rows.begin() + 1);
    check(!pl::controls_hold(rows, why), "no planted fault, no verdict");
    pl::Outputs a, b;
    a.width = 2u, a.values = {1.0f, 2.0f, 4.0f, 3.0f}, a.memory = {1u, 2u};
    b       = a;
    check(pl::compare(a, b).equal, "equal bytes");
    b.values[1] = 2.25f;
    check(!pl::compare(a, b).equal && pl::compare(a, b).worst == 0.25 && pl::compare(a, b).moved == 0u, "off by a quarter");
    b.values[1] = std::numeric_limits<float>::quiet_NaN();
    check(!std::isfinite(pl::compare(a, b).worst), "a value that is no number is not close");
    b = a, b.memory[0] = 7u;
    check(!pl::compare(a, b).equal && pl::compare(a, b).bytes_off == 1u, "a byte of the chat memory");
}

// ---------------------------------------------------------------------------------------- a real step on the made up card

// A card for chains: compiled by the engine's compiler, their launches run one after another by the functional port.
class ChainRunner final : public banz::LaunchPort {
public:
    explicit ChainRunner(banz::testing::FunctionalPort& p) : port_(p) {}
    bool               is_open() const noexcept override { return true; }
    bool               poisoned() const noexcept override { return false; }
    void               set_abort(ge::AbortCoordinator*, uint64_t) noexcept override {}
    uint64_t           kernel_epoch() const noexcept override { return 1u; }
    bool               has_qman_chain_sync() const noexcept override { return true; }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return {}; }
    uint32_t           chain_num_tpc() const noexcept override { return 24u; }
    std::shared_ptr<ge::ChainHome> chain_home() const noexcept override { return idle_.chain_home(); }
    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out, const ge::ChainBuildOptions& o, std::string* err) override {
        if (!idle_.prepare_chain(ops, out, o, err)) return false;
        chains_[out.tpc_exec_dev_va] = ops;
        return true;
    }
    bool launch_chain_sync(const ge::PreparedChain& c, ge::LaunchTimingUs*, std::string* err) override {
        for (const ge::ChainOpSpec& op : chains_.at(c.tpc_exec_dev_va)) {
            const bool ok = op.engine_group == ge::kScalGroupTpc ? port_.launch_tpc_sync(op.tpc, nullptr, err)
                                                                 : port_.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr, err);
            if (!ok) return false;
        }
        return true;
    }
    void free_prepared_chain(ge::PreparedChain& c) noexcept override { chains_.erase(c.tpc_exec_dev_va), c = ge::PreparedChain{}; }
    bool has_async_chain() const noexcept override { return false; }
    bool launch_chain_async(const ge::PreparedChain&, std::string*) override { return false; }
    bool wait_chain(std::string*) override { return true; }
    bool prepare_tpc_launch(const ge::TpcLaunchParams&, ge::PreparedLaunch&, std::string*, bool) override { return false; }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::PreparedLaunch&, std::string*) override { return false; }
    bool launch_prepared_sync(const ge::PreparedLaunch&, ge::LaunchTimingUs*, std::string*, uint64_t) override { return false; }
    void free_prepared_launch(ge::PreparedLaunch&) noexcept override {}
    bool launch_tpc_sync(const ge::TpcLaunchParams&, ge::LaunchTimingUs*, std::string*) override { return false; }
    bool launch_mme_sync(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::LaunchTimingUs*, std::string*) override { return false; }
    bool memcpy_h2d(uint64_t, uint64_t, uint64_t, double*, std::string*) override { return false; }

private:
    banz::testing::FunctionalPort&                   port_;
    pl::IdlePort                                     idle_;
    std::map<uint64_t, std::vector<ge::ChainOpSpec>> chains_;
};

struct Player {
    Shape                           m;
    Ranks                           ranks;
    std::unique_ptr<ChainCard>      base, trial;
    std::unique_ptr<dec::StepBench> bench;
    std::vector<int32_t>            text;
    std::unique_ptr<ChainRunner>    runner;  // the chains of the base's steps, held
    std::unique_ptr<pl::HoldingPort> holding;

    explicit Player(const Shape& shape) : m(shape), ranks(shape, {1u, sc::StepListMode::kBarrier}), text(text_of(120u, 5u, shape.vocab)) {
        base  = std::make_unique<ChainCard>(*ranks.rigs[0], ranks.reduce, ranks.how, 0u);
        trial = std::make_unique<ChainCard>(*ranks.rigs[0], ranks.reduce, ranks.how, 0u);
        runner  = std::make_unique<ChainRunner>(ranks.rigs[0]->port);
        holding = std::make_unique<pl::HoldingPort>(*runner);
        bench = std::make_unique<dec::StepBench>(ranks.rigs[0]->rank, ranks.rigs[0]->port, held(base->link()), trial->link());
        std::vector<Step> prompts;
        for (int32_t chat = 0; chat < 4; ++chat) prompts.push_back({rows_of(text, 0u, 20u + uint32_t(chat), chat), 1u});
        play(ranks, prompts, "prompts");
    }
    std::unique_ptr<dec::ChainLink> held(std::unique_ptr<dec::ChainLink> link) {
        link->backend.compile_fn = [this, inner = link->backend.compile_fn](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o,
                                                                            ge::CompiledChainImages& out, std::string* err) {
            ge::PreparedChain c;
            return holding->prepare_chain(ops, c, o, err) && inner(ops, o, out, err);
        };
        return link;
    }
    std::vector<dec::StepRow> decode() const {
        std::vector<dec::StepRow> rows;
        for (int32_t chat = 0; chat < 4; ++chat) rows.push_back(rows_of(text, 20u + uint32_t(chat), 21u + uint32_t(chat), chat).front());
        return rows;
    }
};

pl::Row play_line(Player& p, const std::string& line) {
    pl::Row     r;
    std::string err;
    check(pl::play_one(p.bench->bench(), variant(line), p.bench->base(), pl::Ask{2u, 0.0}, r, &err), line + ": " + err);
    return r;
}

// The automatic list in four shares that can run side by side: buffers, every second box, the other boxes, all else. The
// controls are in every share; 0: the whole list.
std::vector<pl::Variant> share_of(const std::vector<pl::Variant>& all, uint32_t share) {
    std::vector<pl::Variant> mine;
    uint32_t                 boxes = 0u;
    for (const pl::Variant& v : all) {
        const uint32_t its = v.kind == pl::Kind::kMove ? 1u : v.kind == pl::Kind::kBox ? 2u + boxes++ % 2u : 4u;
        if (share == 0u || its == share || v.kind == pl::Kind::kSame || v.kind == pl::Kind::kDrop) mine.push_back(v);
    }
    return mine;
}

void every_variant(Player& p, const std::string& at, uint32_t share = 0u) {
    std::vector<pl::Row> rows;
    size_t               equal = 0u;
    std::map<pl::Kind, size_t> kinds;
    const std::vector<pl::Variant> list = share_of(pl::automatic_list(p.bench->facts()), share);
    for (const pl::Variant& v : list) {
        const pl::Row r = play_line(p, v.text);
        if (v.kind == pl::Kind::kDrop) check(r.verdict == pl::Verdict::kDiffers, at + v.text + " is called");
        else check(r.verdict == pl::Verdict::kEqual || r.verdict == pl::Verdict::kIllegal, at + v.text + ": " + r.why);
        if (r.verdict == pl::Verdict::kIllegal) std::printf("[INFO] %s%s: %s\n", at.c_str(), v.text.c_str(), r.why.c_str());
        kinds[v.kind] += r.verdict == pl::Verdict::kEqual ? 1u : 0u;
        equal += r.verdict == pl::Verdict::kEqual ? 1u : 0u;
        rows.push_back(r);
        rows.back().step = at;
    }
    std::string why;
    check(pl::controls_hold(rows, why), at + "controls: " + why);
    std::printf("[INFO] %s%zu variants, %zu ran equal, of %zu kinds\n", at.c_str(), rows.size(), equal, kinds.size());
    for (const pl::Kind k : {pl::Kind::kMove, pl::Kind::kBox, pl::Kind::kKernel, pl::Kind::kStream}) {
        const bool here = share == 0u || std::any_of(list.begin(), list.end(), [k](const pl::Variant& v) { return v.kind == k; });
        check(!here || kinds[k] > 0u, at + "kind " + std::to_string(int(k)) + " has a variant that runs");
    }
}

// Whatever launch is lost, the bench sees it: the run over other tokens leaves nothing of the true step behind.
void every_loss(Player& p, const std::string& at) {
    std::set<std::string> kernels;
    for (const auto& b : p.bench->facts().boxes) kernels.insert(b.kernel);
    check(kernels.size() >= 5u, at + "kernels of the step");
    for (const std::string& k : kernels) {
        const pl::Row r = play_line(p, "drop " + k);
        check(r.verdict == pl::Verdict::kDiffers, at + "a lost " + k + " is called: " + pl::verdict_name(r.verdict));
    }
}

// A form that never runs leaves the good step's own bytes: only the run over other tokens before it gives it away.
void idle_form_is_called(Player& p) {
    pl::Bench b = p.bench->bench();
    b.run       = [inner = b.run](bool trial, double& ms, std::string* err) { return trial ? (ms = 1.0, true) : inner(false, ms, err); };
    for (const bool blind : {false, true}) {
        pl::Row     r;
        std::string err;
        if (blind) b.dirty = [](std::string*) { return true; };
        check(play_line(p, "same").verdict == pl::Verdict::kEqual, "a good step before");
        const bool played = pl::play_one(b, variant("same"), p.bench->base(), pl::Ask{2u, 0.0}, r, &err);
        check(played && r.verdict == (blind ? pl::Verdict::kEqual : pl::Verdict::kDiffers), blind ? "without other tokens an idle form passes" : "an idle form is called");
    }
}

void step_after_play(Player& p) {
    std::string err;
    pl::Row     r;
    check(play_line(p, "order plain").verdict == pl::Verdict::kIllegal, "today's order is no variant");
    p.trial->fail_next = true;
    check(!pl::play_one(p.bench->bench(), variant("same"), p.bench->base(), pl::Ask{2u, 0.0}, r, &err) && err.find("refused") != std::string::npos,
          "a failed run ends the play: " + err);
}

// The player over the made up card, with a second build of one kernel on it.
std::unique_ptr<Player> ready_player() {
    Shape m;
    m.theta = {500000.0, 0.0, 500000.0};
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
    auto p = std::make_unique<Player>(m);
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    std::string        err;
    ge::TpcKernelImage twin;
    twin.name = "twin", twin.raw_size = 256u;
    twin.text_bytes.assign(256u, 0x11u);
    check(p->bench->place_kernel("rms_norm_bf16", "twin", twin, &err), "another build: " + err);
    check(!p->bench->place_kernel("no_such_kernel", "twin", twin, &err), "a build of a kernel the rank has not");
    p->ranks.rigs[0]->port.name_kernel(p->bench->kernel_va("rms_norm_bf16", "twin"), "rms_norm_bf16");
    return p;
}

void take_piece(Player& p) {
    std::string               err;
    const auto                piece = rows_of(p.text, 24u, 56u, 3);
    std::vector<dec::StepRow> rows{piece.back()};
    rows.insert(rows.end(), piece.begin(), piece.end() - 1);
    check(p.bench->take(rows, 1u, &err), "a prompt piece: " + err);
}

pl::CardMemory memory_of(Rig& rig) {
    const auto at = [&rig](uint64_t va, uint64_t n) {
        const uint64_t chip = va - ge::kSyntheticCpuSramBaseAddr;
        return va < ge::kSyntheticCpuSramBaseAddr || chip + n > rig.sram.size() ? const_cast<uint8_t*>(rig.hbm.at(va, n)) : rig.sram.data() + chip;
    };
    pl::CardMemory m;
    m.read  = [at](uint64_t va, uint8_t* dst, uint64_t n, std::string*) { return at(va, n) != nullptr && (std::memcpy(dst, at(va, n), n), true); };
    m.write = [at](uint64_t va, const uint8_t* src, uint64_t n, std::string*) { return at(va, n) != nullptr && (std::memcpy(at(va, n), src, n), true); };
    return m;
}

// A chain alone, as another engine would hand it over: the step's own launches, held by the port and played without the rank.
void chains_alone(Player& p) {
    const auto& all = p.holding->chains();
    check(!all.empty(), "the step's chains are held");
    if (all.empty()) return;
    pl::LargestBoxes largest;
    pl::ChainBench   b(*p.runner, memory_of(*p.ranks.rigs[0]), p.bench->kernels(), p.bench->written());
    std::string      err;
    const pl::HeldChain& chain = *all.back();
    check(b.take(chain, largest, &err), "a chain of " + std::to_string(chain.ops.size()) + " launches is taken: " + err);
    size_t called = 0u, lost = 0u, equal = 0u;
    for (const pl::Variant& v : pl::automatic_list(b.facts())) {
        pl::Row r;
        check(pl::play_one(b.bench(), v, b.base(), pl::Ask{2u, 0.0}, r, &err), "chain, " + v.text + ": " + err);
        if (v.kind != pl::Kind::kDrop) check(r.verdict != pl::Verdict::kDiffers, "chain, " + v.text + ": " + r.why);
        equal += r.verdict == pl::Verdict::kEqual ? 1u : 0u;
    }
    std::set<std::string> kernels;
    for (const auto& x : b.facts().boxes) kernels.insert(x.kernel);
    for (const std::string& k : kernels) {
        pl::Row r;
        check(pl::play_one(b.bench(), variant("drop " + k), b.base(), pl::Ask{2u, 0.0}, r, &err), "chain, drop " + k + ": " + err);
        ++lost, called += r.verdict == pl::Verdict::kDiffers ? 1u : 0u;
        if (r.verdict != pl::Verdict::kDiffers) std::printf("[INFO] a lost %s is not seen in the chain alone\n", k.c_str());
    }
    std::printf("[INFO] chain alone: %zu variants equal, %zu of %zu losses called\n", equal, called, lost);
    check(equal >= 5u && lost > 0u && called == lost, "every lost launch of the chain is called");
    pl::Row r;
    check(pl::play_one(b.bench(), variant("move q"), b.base(), pl::Ask{2u, 0.0}, r, &err) && r.verdict == pl::Verdict::kIllegal, "no move on a finished chain");
    for (const char* rule : {"room 2", "order tight", "waits memory", "kernel rms_norm_bf16 twin + room 2"}) {
        check(pl::play_one(b.bench(), variant(rule), b.base(), pl::Ask{2u, 0.0}, r, &err) && r.verdict == pl::Verdict::kIllegal, std::string("not on a finished chain: ") + rule);
    }
}

// ---------------------------------------------------------------------------------------- launch lists by hand

// A chain without a card, by the engine's own compiler.
struct IdlePortChain {
    dec::ChainLink   link;
    pl::IdlePort     port;
    dec::StepChains  chains;
    IdlePortChain() {
        link.mode               = sc::StepListMode::kBarrier;
        link.backend.compile_fn = [](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o, ge::CompiledChainImages& out, std::string* e) {
            return ge::compile_chain_images(ops, pl::IdlePort::sync(), o, out, e);
        };
        link.backend.launch_async_fn = [](const ge::PreparedChain&, std::string*) { return true; };
        link.backend.wait_chain_fn   = [](double, std::string*) { return true; };
        link.arena.init_cpu(1u << 20u);
    }
    bool builds(const pl::Skeleton& list, std::string* err) {
        dec::StepRecorder rec(port);
        rec.keep_groups(list.groups);
        return chains.build(rec, link, 1u, 1u, err) && chains.chains() > 0u && chains.run(link, err);
    }
};

const char* const kSkeleton = R"(# two layers' worth of made up work
skeleton 1
buffer x 26214400 card
buffer w 26214400 card
buffer y 26214400 card
buffer t 4194304 chip
repeat 3
  matrix 256x4096x512 bf16 bf16 x w y          # waits for all before it
  + kernel rms_norm_bf16 grid 64,256 box 4,1 x=x:bf16:8192x256 gamma=w:bf16:8192 norm_out=t:bf16:8192x256 epsilon=1e-5 weight_offset=0
  kernel rms_norm_bf16 grid 64,256 box 4,1 x=t:bf16:8192x256 gamma=w+4096:bf16:8192 norm_out=y:bf16:8192x256 epsilon=1e-5 weight_offset=0
end
)";

struct MadeUpPlace {
    uint64_t         card = 1ull << 36u, chip = kChip;
    pl::SkeletonHost host() {
        pl::SkeletonHost h;
        h.place  = [this](bool on_chip, uint64_t bytes, uint64_t& va, std::string*) { return va = on_chip ? chip : card, (on_chip ? chip : card) += (bytes + 4095u) / 4096u * 4096u, true; };
        h.kernel = [](const std::string& name, pl::KernelAt& at) { return at = {1ull << 34u, 7u, false}, name == "rms_norm_bf16"; };
        return h;
    }
};

void skeleton_reads() {
    MadeUpPlace  at;
    pl::Skeleton list;
    std::string  err;
    check(pl::read_skeleton(kSkeleton, at.host(), list, &err), "a skeleton is read: " + err);
    check(list.launches == 9u && list.groups.size() == 6u && list.templates.size() == 1u, "three times two groups, one product shape");
    if (list.groups.size() != 6u) return;
    const ge::ChainOpSpec& norm = list.groups[0][1];
    check(list.groups[0].size() == 2u && list.groups[1].size() == 1u, "the line with + joins the group before");
    check(norm.tpc.tensors.size() == 3u && norm.tpc.srfs.size() == 2u && norm.tpc.srfs[0] == std::bit_cast<uint32_t>(1e-5f), "the arguments in the kernel's own order");
    check(norm.tpc.grid_size[1] == 256u && norm.tpc.box_size[0] == 4u && norm.tpc.grid_size[2] == 1u, "grid and box");
    IdlePortChain chain;
    check(chain.builds(list, &err), "the list becomes a chain: " + err);
}

void skeleton_refuses() {
    const std::string head = "skeleton 1\nbuffer x 1048576 card\nbuffer t 1048576 chip\n", norm = "kernel rms_norm_bf16 grid 4,4 box 4,1 ";
    const std::pair<std::string, std::string> bad[] = {
        {"buffer x 4096 card\n", "line 1"}, {head, "no launch"}, {head + "sleep 3\n", "line 4"}, {head + "buffer x 1 card\n", "second buffer"},
        {head + "matrix 256x4096x512 bf16 bf16 x x x\n", "past its buffers"}, {head + "matrix 8x8x8 bf16 bf16 x q x\n", "no buffer q"},
        {head + "repeat 2\nmatrix 8x128x128 bf16 bf16 x x x\n", "without its 'end'"}, {head + "end\n", "without 'repeat'"},
        {head + "kernel nothing grid 1 box 1 a=x:bf16:4\n", "no kernel nothing"}, {head + norm + "x=x:bf16:4 norm_out=x:bf16:4 epsilon=1 weight_offset=0\n", "wants gamma before norm_out"},
        {head + norm + "x=x:bf16:4x4 gamma=x:bf16:4 norm_out=x:bf16:4x4 epsilon=1\n", "wants weight_offset"},
        {head + norm + "x=x:bf16:4096x4096 gamma=x:bf16:4 norm_out=x:bf16:4x4 epsilon=1 weight_offset=0\n", "past its buffer"},
        {head + norm + "x=t:i32:4x4 gamma=x:bf16:4 norm_out=x:bf16:4x4 epsilon=1 weight_offset=0\n", "indices"},
        {head + norm + "x=x:bf16:4x4 gamma=x:bf16:4 norm_out=x:bf16:4x4 epsilon=1 weight_offset=0 more=1\n", "no argument more"},
        {head + "kernel rms_norm_bf16 grid 4 box 8 x=x:bf16:4 gamma=x:bf16:4 norm_out=x:bf16:4 epsilon=1 weight_offset=0\n", "larger than its grid"}};
    for (const auto& [text, says] : bad) {
        MadeUpPlace  at;
        pl::Skeleton list;
        std::string  err;
        const bool   read = pl::read_skeleton(text, at.host(), list, &err);
        check(!read && err.find(says) != std::string::npos, "refused with '" + says + "': " + err);
    }
}

// ---------------------------------------------------------------------------------------- stacks of rules (step_rules.hpp)

// The made up card's kernels do whole launches; a part of a grid may change its own bytes alone, so everything else is put back. The
// whole is worked out again from what lies there now: a part that reads what another part has changed gives other values.
void only_its_part(Player& p) {
    auto kernels = p.bench->kernels();
    auto memory  = memory_of(*p.ranks.rigs[0]);
    p.ranks.rigs[0]->port.around = [kernels, memory](const ge::TpcLaunchParams& launch, const std::function<void()>& whole) {
        pl::Job j;
        j.op.engine_group = ge::kScalGroupTpc, j.op.tpc = launch;
        pl::find_areas(j, kernels);
        const pl::KernelSpans* spans = pl::kernel_spans(kernels.names.at(launch.kernel_text_hbm_va), launch.srfs);
        struct Kept { uint64_t lo; std::vector<uint8_t> was; pl::Area own; };
        std::vector<Kept> kept;
        for (size_t i = 0u, w = 0u; j.known && i < launch.tensors.size(); ++i) {
            uint64_t lo = 0u, hi = 0u;
            if ((spans->writes >> i & 1u) == 0u) continue;
            const pl::Area own = j.writes[w++];
            if (!ge::chain_record::tpc_tensor_span(launch.tensors[i], lo, hi) || (own.lo == lo && own.hi == hi && own.pitch == 0u)) continue;
            kept.push_back({lo, std::vector<uint8_t>(hi - lo), own});
            memory.read(lo, kept.back().was.data(), hi - lo, nullptr);
        }
        whole();
        for (Kept& k : kept) {
            std::vector<uint8_t> now(k.was.size());
            memory.read(k.lo, now.data(), now.size(), nullptr);
            for (uint64_t at = k.own.lo; at < k.own.hi; ++at) if (k.own.pitch == 0u || (at - k.own.lo) % k.own.pitch < k.own.row) k.was[at - k.lo] = now[at - k.lo];
            memory.write(k.lo, k.was.data(), k.was.size(), nullptr);
        }
    };
}

std::vector<std::string> stacks_of(const pl::Facts& facts) {
    std::vector<std::string> all{"order tight", "room 2", "room 2 + order tight", "room 2 + waits memory", "room 3 + order path + waits memory", "waits short",
                                 "room 2 + order tight + waits memory + stream b2b + submit 200", "room 2 + order path + move q", "kernel rms_norm_bf16 twin + room 2 + order tight"};
    std::string every = "room 2 + order path + waits memory";
    for (const auto& w : facts.works) {
        if (w.parts) all.push_back("split " + w.kind + " 2"), every += " + split " + w.kind + " 2";
        all.push_back("room 2 + waits memory + late " + w.kind);
    }
    all.push_back(every);
    return all;
}

// The best list as a file, played by a bench that has never seen the form: the same launches, groups and waits, equal bytes.
void file_plays(Player& p, const std::string& at, const std::string& line) {
    std::string text, err;
    pl::Row     r;
    check(play_line(p, line).verdict == pl::Verdict::kEqual && p.bench->file_text(text, &err), at + "a file of " + line + ": " + err);
    const auto was = p.bench->built();
    check(text.find("0x") == std::string::npos && text.find("group") != std::string::npos, at + "no address in it");
    const std::string path = "/tmp/forge_" + std::to_string(std::hash<std::string>{}(at + line)) + ".txt";
    std::ofstream(path) << text;
    r = play_line(p, "file " + path);
    check(r.verdict == pl::Verdict::kEqual, at + "the file plays: " + r.why);
    check(p.bench->built().groups == was.groups && p.bench->built().waits == was.waits && p.bench->built().launches == was.launches, at + "the same form");
    std::string shown, once_more;
    check(p.bench->show(shown, &err) && play_line(p, "stream b2b").why.empty() && p.bench->show(once_more, &err) && shown == once_more, at + "today's list reads the same after another form: " + err);
    for (size_t i = shown.find("| matrix "); i != std::string::npos; i = shown.find("| matrix ", i + 1u)) check(std::strtoul(shown.c_str() + i + 9u, nullptr, 10) <= 4096u, at + "a matrix job of the step: " + shown.substr(i, 60u));
    const size_t cut = text.rfind("\njob ");
    std::ofstream(path) << text.substr(0u, cut) + text.substr(text.find('\n', cut + 1u));
    r = play_line(p, "file " + path);
    check(r.verdict == pl::Verdict::kIllegal, at + "a file that lost a launch is refused: " + r.why);
    std::remove(path.c_str());
}

void every_stack(Player& p, const std::string& at, uint32_t share, uint32_t of) {
    const std::vector<std::string> all = stacks_of(p.bench->facts());
    only_its_part(p);
    size_t                         equal = 0u, tried = 0u;
    for (size_t i = 0u; i < all.size(); ++i) {
        if (i % of != share) continue;
        ++tried;
        const pl::Row r = play_line(p, all[i]);
        check(r.verdict != pl::Verdict::kDiffers, at + all[i] + ": " + r.why);
        equal += r.verdict == pl::Verdict::kEqual ? 1u : 0u;
        std::printf("[INFO] %s%s: %s, %u groups %u waits%s%s\n", at.c_str(), all[i].c_str(), pl::verdict_name(r.verdict), p.bench->built().groups, p.bench->built().waits,
                    r.why.empty() ? "" : ", ", r.why.c_str());
    }
    check(equal * 3u >= tried * 2u, at + "most stacks run: " + std::to_string(equal) + " of " + std::to_string(tried));
    const std::string ruled = " + room 2 + order tight + waits memory";
    check(play_line(p, "drop " + p.bench->facts().first_kernel + ruled).verdict == pl::Verdict::kDiffers, at + "a launch lost in a ruled stack is called");
}

// The parts share nothing: a CTest each, side by side.
void bench_part(const std::string& part) {
    const auto  p = ready_player();
    std::string err;
    if (part == "forge3") return take_piece(*p), every_stack(*p, "32 rows: ", 2u, 16u), file_plays(*p, "32 rows: ", "room 2 + order path + waits memory");
    if (part.rfind("piece", 0u) == 0u) return take_piece(*p), every_variant(*p, "32 rows: ", static_cast<uint32_t>(std::stoul(part.substr(5u))));
    check(p->bench->take(p->decode(), 4u, &err), "a step of four chats: " + err);
    if (part == "decode") return every_variant(*p, "4 rows: ");
    if (part == "chain") return chains_alone(*p);
    if (part == "forge1") return every_stack(*p, "4 rows: ", 0u, 2u), file_plays(*p, "4 rows: ", "room 2 + order tight + waits memory");
    if (part == "forge2") return every_stack(*p, "4 rows: ", 1u, 2u);
    every_loss(*p, "4 rows: ");
    idle_form_is_called(*p);
    step_after_play(*p);
}

}  // namespace

#ifndef BANZ_STEP_PLAYER_MAIN  // a test that builds on this one names it first
#define BANZ_STEP_PLAYER_MAIN main
#endif
int BANZ_STEP_PLAYER_MAIN(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "rules";
    if (part != "rules") return bench_part(part), report();
    list_text();
    room_on_chip();
    clock_and_table();
    skeleton_reads();
    skeleton_refuses();
    return report();
}
