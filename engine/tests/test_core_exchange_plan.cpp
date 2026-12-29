// CTest test_core_exchange_plan: the core exchange plan for the six layouts of CORE_RULES.md rule 7, run on the host
// as the cards would run it. Each card runs its own steps alone and goes on past a wait only when its own signal has
// reached the target (then resets it, as the SOB reset does). A reduce runs on its own engine for a random time and
// reads its slots when it ends; only a kFence holds the card for it. Writes are in flight until a random moment
// lands each stripe and raises the receiver's signal named in the plan. Three exchanges run back to back. The sum
// order is taken from the reduce op that emit_exchange_chain writes (BF16), not from the test. Every card must end
// with the bytes of a rank order sum in every random schedule, and the test must catch four planted faults on 2, 4
// and 8 cards: a card that goes on without waiting, a card that goes on while its reduce runs (no fence), one signal
// for both phases, and one bank for back-to-back one hop exchanges. No card.
#include "banz/core/exchange_chain.hpp"
#include "banz/core/exchange_plan.hpp"
#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
using core::CardLayout;
using core::ExchangeAlgo;
using core::ExchangeGroup;
using core::ExchangePlan;
using core::ExchangeRequest;
using core::ExchangeStep;
using core::ExchangeStepKind;
using core::ExchangeStripe;
using core::LayoutKey;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using Bytes = std::vector<uint8_t>;

constexpr uint32_t kExchanges  = 5u;  // back to back, over a chain boundary
constexpr uint32_t kChainBreak = 3u;  // exchanges 0 to 2 in one chain, 3 and 4 in the next

struct Fault {
    bool skip_wait_card0 = false;  // card 0 goes on without waiting
    bool one_signal      = false;  // phase 1 counts on phase 0's signal
    bool one_bank        = false;  // every exchange uses bank 0
    bool no_fence_card0  = false;  // card 0 goes on while its reduce still runs
    bool bank_per_chain  = false;  // the bank sequence starts again at each chain
};

// One case: the group's request and the layout it comes from.
struct Case {
    LayoutKey       key{};
    uint32_t        base = 0u;  // world rank of group rank 0
    ExchangeRequest req{};
    std::string     tag;
};

// ---- values ----------------------------------------------------------------------------------------------------

float load(const Bytes& b, uint64_t i, uint32_t eb) {
    if (eb == 4u) {
        float f = 0.0f;
        std::memcpy(&f, &b[i * 4u], 4u);
        return f;
    }
    uint16_t h = 0u;
    std::memcpy(&h, &b[i * 2u], 2u);
    return banz::patch::bf16_to_f32(h);
}

void store(Bytes& b, uint64_t i, uint32_t eb, float v) {
    if (eb == 4u) {
        std::memcpy(&b[i * 4u], &v, 4u);
        return;
    }
    const uint16_t h = banz::patch::f32_to_bf16_rtne(v);
    std::memcpy(&b[i * 2u], &h, 2u);
}

// Finite values with a spread of exponents, so another sum order rounds differently.
Bytes random_part(uint64_t numel, uint32_t eb, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    Bytes b(numel * eb);
    for (uint64_t i = 0u; i < numel; ++i) store(b, i, eb, dist(rng) * ((i % 7u) == 0u ? 1024.0f : 1.0f));
    return b;
}

// Independent reference: BF16 sums in FP32 in rank order and rounds once (the reduce kernel's contract,
// direct_roce_nic.hpp:1037-1041); FP32 adds in rank order.
Bytes reference_sum(const std::vector<Bytes>& parts, uint64_t numel, uint32_t eb) {
    Bytes out(numel * eb);
    for (uint64_t i = 0u; i < numel; ++i) {
        float acc = load(parts[0], i, eb);
        for (size_t r = 1u; r < parts.size(); ++r) acc += load(parts[r], i, eb);
        store(out, i, eb, acc);
    }
    return out;
}

// ---- the sum order from the emitted reduce op ---------------------------------------------------------------------

constexpr uint64_t kVa = 0x1001000000000000ull;
uint64_t va_input(uint32_t e) { return kVa + (1ull << 40) + (uint64_t(e) << 32); }
uint64_t va_output(uint32_t e) { return kVa + (2ull << 40) + (uint64_t(e) << 32); }
uint64_t va_slot(uint32_t bank, uint32_t r) { return kVa + (3ull << 40) + (uint64_t(bank) << 32) + (uint64_t(r) << 28); }

// What a card's reduce reads, in order: group rank of each source (own rank = own input).
struct Recipe {
    std::vector<uint32_t> src;
    uint64_t              elem_offset = 0u;
    uint64_t              numel       = 0u;
};

core::ExchangeChainBinding binding_for(const ExchangePlan& p, uint32_t e) {
    core::ExchangeChainBinding b{};
    for (uint32_t s = 0u; s < core::kExchangeBanks * core::kExchangePhases; ++s) b.rx_sob_by_signal.push_back(2097u + s);
    for (uint32_t link = 0u; link < p.links; ++link) {
        for (uint32_t peer = 0u; peer < p.ways; ++peer) {
            const uint32_t idx = static_cast<uint32_t>(b.endpoints.size());
            if (peer != p.group_rank) b.endpoints.push_back({peer, link, 0x1000007FFD400000ull + idx * 0x1000u, 1u + idx});
        }
    }
    b.reduce.text_va = kVa;
    b.input_va       = va_input(e);
    b.output_va      = va_output(e);
    for (uint32_t r = 0u; r < p.ways; ++r) b.slot_va.push_back(va_slot(p.bank, r));
    b.prev = core::ExchangePrev::kNone;  // read for the sum order only
    return b;
}

uint64_t tensor_va(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }

// Decodes the emitted reduce op: tensors 0 .. ways - 1 are the sources in sum order, tensor 8 the output.
bool recipe_from_emitter(const ExchangePlan& p, uint32_t e, Recipe& out, std::string& why) {
    core::ExchangeChain chain;
    std::string         err;
    if (!core::emit_exchange_chain(p, 2u, binding_for(p, e), chain, &err) || chain.ops.size() < 2u) {
        why = "emit: " + err;
        return false;
    }
    const auto& t   = chain.ops[1].tpc.tensors;
    out.elem_offset = (tensor_va(t[8]) - va_output(e)) / 2u;
    out.numel       = t[8].dim_0_size;
    for (uint32_t i = 0u; i < p.ways; ++i) {
        const uint64_t va = tensor_va(t[i]);
        out.src.push_back(va == va_input(e) + out.elem_offset * 2u ? p.group_rank
                                                                  : static_cast<uint32_t>((va - va_slot(p.bank, 0u)) >> 28));
    }
    return true;
}

// FP32 has no core reduce kernel to emit: the plan's own rank order stands in.
Recipe recipe_from_plan(const ExchangePlan& p) {
    Recipe r{};
    for (const ExchangeStep& s : p.steps) {
        if (s.kind == ExchangeStepKind::kReduce) r = {{}, s.elem_offset, s.numel};
    }
    for (uint32_t i = 0u; i < p.ways; ++i) r.src.push_back(i);
    return r;
}

// ---- cards and the wire --------------------------------------------------------------------------------------------

struct Card {
    std::vector<ExchangePlan>       plans;   // one an exchange
    std::vector<Recipe>             recipes; // one an exchange
    uint32_t                        ex = 0u; // current exchange
    size_t                          pc = 0u; // step inside it
    std::vector<uint32_t>           signals;
    std::vector<Bytes>              input, output;  // one an exchange
    std::vector<std::vector<Bytes>> slots;          // [bank][sender]
    int64_t                         reducing    = -1;  // exchange whose reduce runs on its own engine, or -1
    uint32_t                        reduce_left = 0u;  // moves until that reduce may finish
};

struct Write {
    uint32_t from = 0u, to = 0u, ex = 0u, phase = 0u, signal = 0u, bank = 0u;
    uint64_t dst  = 0u;
    Bytes    data;
};

struct World {
    std::vector<Card>  cards;
    std::vector<Write> wire;
    uint32_t           eb = 2u;
};

bool card_done(const Card& c) { return c.ex >= c.plans.size(); }
const ExchangeStep& step_of(const Card& c) { return c.plans[c.ex].steps[c.pc]; }

void advance(Card& c) {
    if (++c.pc < c.plans[c.ex].steps.size()) return;
    c.pc = 0u;
    ++c.ex;
    while (c.ex < c.plans.size() && c.plans[c.ex].steps.empty()) ++c.ex;
}

void post_send(World& w, uint32_t from, const ExchangeStep& s) {
    const Card&  c   = w.cards[from];
    const Bytes& src = s.phase == 0u ? c.input[c.ex] : c.output[c.ex];
    for (const ExchangeStripe& st : s.stripes) {
        Write wr{from, s.peer, c.ex, s.phase, s.signal, c.plans[c.ex].bank, s.dst_offset + st.offset, {}};
        wr.data.assign(src.begin() + s.src_offset + st.offset, src.begin() + s.src_offset + st.offset + st.bytes);
        w.wire.push_back(std::move(wr));
    }
}

// The reduce reads its slots when it finishes: half the time at once, else 1 to kReduceMoves moves after its launch.
constexpr uint32_t kReduceMoves = 400u;
void finish_reduce(World& w, uint32_t self) {
    Card&          c    = w.cards[self];
    const uint32_t e    = static_cast<uint32_t>(c.reducing);
    const Recipe&  r    = c.recipes[e];
    const uint32_t bank = c.plans[e].bank;
    for (uint64_t j = 0u; j < r.numel; ++j) {
        float acc = 0.0f;
        for (size_t k = 0u; k < r.src.size(); ++k) {
            const uint32_t s = r.src[k];
            const float    v = s == self ? load(c.input[e], r.elem_offset + j, w.eb) : load(c.slots[bank][s], j, w.eb);
            acc = k == 0u ? v : acc + v;
        }
        store(c.output[e], r.elem_offset + j, w.eb, acc);
    }
    c.reducing = -1;
}

bool can_step(const Card& c) {
    if (card_done(c)) return false;
    const ExchangeStep& s = step_of(c);
    if (s.kind == ExchangeStepKind::kWait) return c.signals[s.signal] >= s.target;
    if (s.kind == ExchangeStepKind::kFence || s.kind == ExchangeStepKind::kReduce) return c.reducing < 0;
    return true;
}

// Runs card `i`'s next step; the caller checked can_step. A reduce only starts here; finish_reduce ends it.
void run_step(World& w, uint32_t i, std::mt19937& rng) {
    Card&               c = w.cards[i];
    const ExchangeStep& s = step_of(c);
    if (s.kind == ExchangeStepKind::kWait) c.signals[s.signal] = 0u;
    if (s.kind == ExchangeStepKind::kSend) post_send(w, i, s);
    if (s.kind == ExchangeStepKind::kReduce) {
        c.reducing    = c.ex;
        const bool slow = std::bernoulli_distribution(0.5)(rng);
        c.reduce_left   = slow ? std::uniform_int_distribution<uint32_t>(1u, kReduceMoves)(rng) : 0u;
    }
    advance(c);
}

void land(World& w, size_t k) {
    Write& wr  = w.wire[k];
    Card&  dst = w.cards[wr.to];
    Bytes& buf = wr.phase == 0u ? dst.slots[wr.bank][wr.from] : dst.output[wr.ex];
    std::copy(wr.data.begin(), wr.data.end(), buf.begin() + wr.dst);
    ++dst.signals[wr.signal];
    w.wire.erase(w.wire.begin() + k);
}

// One random schedule to the end: each move runs one card's step, finishes one running reduce or lands one stripe.
// False with `why` on a hang (no move left while a card still has steps).
// One move of time for every running reduce; with `idle` (no other move) time jumps to the next reduce due.
void tick(World& w, bool idle) {
    uint32_t step = 1u;
    if (idle) {
        step = kReduceMoves;
        for (const Card& c : w.cards) step = c.reducing >= 0 ? std::min(step, c.reduce_left) : step;
    }
    for (Card& c : w.cards) {
        if (c.reducing >= 0) c.reduce_left -= std::min(step, c.reduce_left);
    }
}

bool any_reduce_running(const World& w) {
    return std::any_of(w.cards.begin(), w.cards.end(), [](const Card& c) { return c.reducing >= 0; });
}

bool run_schedule(World& w, std::mt19937& rng, std::string& why) {
    for (;;) {
        std::vector<uint32_t> steppers, reducers;
        for (uint32_t i = 0u; i < w.cards.size(); ++i) {
            if (can_step(w.cards[i])) steppers.push_back(i);
            if (w.cards[i].reducing >= 0 && w.cards[i].reduce_left == 0u) reducers.push_back(i);
        }
        const size_t moves = steppers.size() + reducers.size() + w.wire.size();
        if (moves == 0u && any_reduce_running(w)) {
            tick(w, true);
            continue;
        }
        if (moves == 0u) {
            const bool done = std::all_of(w.cards.begin(), w.cards.end(), card_done);
            if (!done) why = "hang: every card waits and nothing is in flight";
            return done;
        }
        tick(w, false);
        size_t pick = std::uniform_int_distribution<size_t>(0u, moves - 1u)(rng);
        if (pick < steppers.size()) {
            run_step(w, steppers[pick], rng);
        } else if ((pick -= steppers.size()) < reducers.size()) {
            finish_reduce(w, reducers[pick]);
        } else {
            land(w, pick - reducers.size());
        }
    }
}

// ---- building a world ----------------------------------------------------------------------------------------------

// Each card's banks come from its own ExchangeSequence, kept across the chain boundary (or rebuilt there: fault).
bool make_plans(const Case& cs, const Fault& f, std::vector<Card>& cards, std::string& why) {
    std::vector<core::ExchangeSequence> seq(cards.size());
    for (uint32_t e = 0u; e < kExchanges; ++e) {
        if (f.bank_per_chain && e == kChainBreak) seq.assign(cards.size(), core::ExchangeSequence{});
        for (uint32_t g = 0u; g < cards.size(); ++g) {
            CardLayout      l{};
            ExchangeRequest req = cs.req;
            const uint32_t  b   = seq[g].next_bank();
            req.bank            = f.one_bank ? 0u : b;
            ExchangePlan p{};
            std::string  err;
            if (!core::make_layout(cs.key, cs.base + g, l, &err) || !core::make_exchange_plan(l, req, p, &err)) {
                why = "plan: " + err;
                return false;
            }
            cards[g].plans.push_back(std::move(p));
        }
    }
    return true;
}

void plant(const Fault& f, std::vector<Card>& cards) {
    for (Card& c : cards) {
        for (ExchangePlan& p : c.plans) {
            for (ExchangeStep& s : p.steps) s.signal = f.one_signal ? core::exchange_signal(p.bank, 0u) : s.signal;
        }
    }
    for (ExchangePlan& p : cards[0].plans) {
        std::erase_if(p.steps, [&f](const ExchangeStep& s) {
            return (f.skip_wait_card0 && s.kind == ExchangeStepKind::kWait) ||
                   (f.no_fence_card0 && s.kind == ExchangeStepKind::kFence);
        });
    }
}

bool make_recipes(const Case& cs, std::vector<Card>& cards, std::string& why) {
    for (Card& c : cards) {
        for (uint32_t e = 0u; e < c.plans.size(); ++e) {
            Recipe r{};
            if (c.plans[e].algo == ExchangeAlgo::kNone) r = Recipe{};
            else if (cs.req.elem_bytes == 4u) r = recipe_from_plan(c.plans[e]);
            else if (!recipe_from_emitter(c.plans[e], e, r, why)) return false;
            c.recipes.push_back(std::move(r));
        }
    }
    return true;
}

void fill_memory(World& w, uint64_t numel, std::mt19937& rng) {
    const size_t bytes = numel * w.eb;
    for (Card& c : w.cards) {
        c.signals.assign(core::kExchangeBanks * core::kExchangePhases, 0u);
        c.slots.assign(core::kExchangeBanks, std::vector<Bytes>(w.cards.size(), Bytes(bytes, 0x5Au)));
        for (uint32_t e = 0u; e < kExchanges; ++e) {
            c.input.push_back(random_part(numel, w.eb, rng));
            c.output.push_back(c.plans[e].algo == ExchangeAlgo::kNone ? c.input.back() : Bytes(bytes, 0xA5u));
        }
        while (c.ex < c.plans.size() && c.plans[c.ex].steps.empty()) ++c.ex;  // one card: nothing to run
    }
}

// Every card's output of every exchange equals the rank order sum of that exchange's inputs.
bool outputs_right(const World& w, uint64_t numel, std::string& why) {
    for (uint32_t e = 0u; e < kExchanges; ++e) {
        std::vector<Bytes> parts;
        for (const Card& c : w.cards) parts.push_back(c.input[e]);
        const Bytes want = parts.size() == 1u ? parts[0] : reference_sum(parts, numel, w.eb);
        for (uint32_t i = 0u; i < w.cards.size(); ++i) {
            if (w.cards[i].output[e] != want) {
                why = "card " + std::to_string(i) + " exchange " + std::to_string(e) + " differs from the rank order sum";
                return false;
            }
        }
    }
    return true;
}

// Runs `schedules` random schedules of `cs` with fault `f`; returns how many ended wrong (or hung), first reason in
// `why`.
uint32_t count_failures(const Case& cs, uint32_t ways, const Fault& f, uint32_t schedules, std::string& why) {
    uint32_t bad = 0u;
    for (uint32_t s = 0u; s < schedules; ++s) {
        World w{};
        w.eb = cs.req.elem_bytes;
        w.cards.resize(ways);
        std::string  reason;
        std::mt19937 rng(97u * s + ways);
        bool         ok = make_plans(cs, f, w.cards, reason) && make_recipes(cs, w.cards, reason);
        if (ok) {
            plant(f, w.cards);  // after the recipes: the emitter sees the honest plan, the cards run the faulty one
            fill_memory(w, cs.req.numel, rng);
            ok = run_schedule(w, rng, reason) && outputs_right(w, cs.req.numel, reason);
        }
        if (!ok && bad++ == 0u) why = reason;
    }
    return bad;
}

// ---- cases ---------------------------------------------------------------------------------------------------------

uint32_t ways_of(LayoutKey key, ExchangeGroup g) {
    CardLayout l{};
    core::make_layout(key, 0u, l, nullptr);
    return g == ExchangeGroup::kTensor ? l.tensor_ways : l.expert_ways;
}

Case make_case(LayoutKey key, ExchangeGroup g, uint64_t numel, uint32_t eb, uint64_t sg_min) {
    Case cs{};
    cs.key                          = key;
    cs.req.numel                    = numel;
    cs.req.elem_bytes               = eb;
    cs.req.group                    = g;
    cs.req.wire.links_per_peer      = core::chain_links_per_peer(key.world);
    cs.req.wire.scatter_gather_min_bytes = sg_min;
    cs.tag = core::layout_name(key) + (g == ExchangeGroup::kTensor ? " tensor " : " expert ") + std::to_string(numel) +
             "x" + std::to_string(eb) + " sg>=" + std::to_string(sg_min);
    return cs;
}

void check_correct(const Case& cs, uint32_t ways, uint32_t schedules) {
    std::string why;
    check(count_failures(cs, ways, Fault{}, schedules, why) == 0u, cs.tag + ": every schedule right (" + why + ")");
}

// A planted fault must be caught in some schedule.
void check_caught(const Case& cs, uint32_t ways, const Fault& f, const std::string& name) {
    std::string    why;
    const uint32_t bad = count_failures(cs, ways, f, 300u, why);
    std::printf("planted %-22s %-40s caught in %u of 300 schedules (%s)\n", name.c_str(), cs.tag.c_str(), bad, why.c_str());
    check(bad > 0u, cs.tag + ": planted fault " + name + " is caught");
}

void check_flag() {
    unsetenv("BANZ_CORE_EXCHANGE");
    check(!core::core_exchange_on(), "flag off when unset");
    setenv("BANZ_CORE_EXCHANGE", "0", 1);
    check(!core::core_exchange_on(), "flag off at 0");
    setenv("BANZ_CORE_EXCHANGE", "1", 1);
    check(core::core_exchange_on(), "flag on at 1");
    unsetenv("BANZ_CORE_EXCHANGE");
}

void check_stripes() {
    std::vector<ExchangeStripe> s;
    check(core::split_stripes(122880u, 2u, 3u, s) && s.size() == 3u && s[0].bytes == 40960u && s[2].offset == 81920u,
          "122880 B over 3 links: 3 x 40960");
    check(core::split_stripes(1000u, 2u, 3u, s) && s[0].bytes == 256u && s[2].offset == 512u && s[2].bytes == 488u,
          "1000 B over 3 links: 256, 256, 488");
    check(!core::split_stripes(0u, 2u, 3u, s) && !core::split_stripes(1001u, 2u, 3u, s) &&
              !core::split_stripes(4096u, 2u, 4u, s),
          "0 B, odd bytes and 4 links refused");
}

void check_signals_and_refusals() {
    CardLayout      l{};
    ExchangePlan    p{};
    ExchangeRequest req{};
    std::string     err;
    core::make_layout({core::LayoutKind::kTensor, 4u}, 1u, l, nullptr);
    req.numel                         = 30720u;
    req.bank                          = 1u;
    req.wire.scatter_gather_min_bytes = 16384u;
    check(core::make_exchange_plan(l, req, p, &err) && p.bank == 1u, "bank kept");
    for (const ExchangeStep& s : p.steps) {
        const bool signalled = s.kind == ExchangeStepKind::kSend || s.kind == ExchangeStepKind::kWait;
        if (signalled) check(s.signal == core::exchange_signal(1u, s.phase), "signal of bank 1");
    }
    req.bank = core::kExchangeBanks;
    check(!core::make_exchange_plan(l, req, p, &err), "bank out of range refused");
    req.bank       = 0u;
    req.elem_bytes = 3u;
    check(!core::make_exchange_plan(l, req, p, &err), "element size 3 refused");
    req.elem_bytes = 2u;
    l.tensor_ways  = 3u;
    check(!core::make_exchange_plan(l, req, p, &err), "group that does not divide the world refused");
}

void check_layouts() {
    const uint64_t sizes[] = {2048u, 30720u, 245760u + 391u};
    for (const LayoutKey key : core::required_layouts()) {
        for (const ExchangeGroup g : {ExchangeGroup::kTensor, ExchangeGroup::kExpert}) {
            const uint32_t ways = ways_of(key, g);
            for (const uint64_t n : sizes) check_correct(make_case(key, g, n, 2u, 262144u), ways, 8u);
            check_correct(make_case(key, g, 30720u, 2u, 16384u), ways, 16u);  // scatter-gather at a small size
        }
        check_correct(make_case(key, ExchangeGroup::kTensor, 8192u + 128u, 4u, 16384u), ways_of(key, ExchangeGroup::kTensor), 8u);
    }
}

// Faults every algorithm can have: no wait, no fence behind the reduce (it then runs late), one bank (one hop).
void check_planted_one_hop(LayoutKey key) {
    const Case one = make_case(key, ExchangeGroup::kTensor, 2048u, 2u, 262144u);
    check_caught(one, key.world, Fault{true, false, false, false}, "no wait on card 0");
    check_caught(one, key.world, Fault{false, false, false, true}, "no fence on card 0");
    check_caught(one, key.world, Fault{false, false, true, false}, "one bank");
    check_caught(one, key.world, Fault{false, false, false, false, true}, "bank sequence per chain");
}

void check_planted() {
    check_planted_one_hop({core::LayoutKind::kTensor, 2u});  // two cards run one hop only
    const LayoutKey tp4{core::LayoutKind::kTensor, 4u};
    const LayoutKey tp8{core::LayoutKind::kTensor, 8u};
    for (const LayoutKey key : {tp4, tp8}) {
        check_planted_one_hop(key);
        const Case sg = make_case(key, ExchangeGroup::kTensor, 30720u, 2u, 16384u);
        check_caught(sg, key.world, Fault{true, false, false, false}, "no wait on card 0");
        check_caught(sg, key.world, Fault{false, false, false, true}, "no fence on card 0");
        check_caught(sg, key.world, Fault{false, true, false, false}, "one signal");
        // Scatter-gather needs no second bank: a peer's next phase 0 write follows its receipt of this card's phase 1,
        // which this card sends only after its reduce has read the slots. The test must show that, not assume it.
        std::string why;
        check(count_failures(sg, key.world, Fault{false, false, true, false}, 300u, why) == 0u,
              sg.tag + ": one bank is safe for scatter-gather (" + why + ")");
    }
}

}  // namespace

int main() {
    check_flag();
    check_stripes();
    check_signals_and_refusals();
    check_layouts();
    check_planted();
    std::printf("test_core_exchange_plan: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
