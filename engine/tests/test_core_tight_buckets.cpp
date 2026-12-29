// SPDX-License-Identifier: Apache-2.0
// CTest core_tight_buckets: BANZ_CORE_TIGHT_STEP_BUCKETS (core/tight_step_buckets.hpp). The rules alone: every size of
// today stays, no row count pads more, the padding of the row counts of real runs falls; a session's ladder has a cap
// and a guard; prompt rows beside writers fill a size. Then what uses them, each once with and once without the switch:
// the batched step of the session toy, and the row decoder on simulated memory, whose kept step sizes have a cap.
#include "banz/core/tight_step_buckets.hpp"

#include <span>
#include <vector>

// The session toy's finer list, declared before the session's templates look for it.
namespace steptoy {
struct Rank;
const std::vector<uint32_t>& tight_rows(const Rank&);
}  // namespace steptoy
#define main test_core_session_steps_main
#include "test_core_session_steps.cpp"
#undef main
const std::vector<uint32_t>& steptoy::tight_rows(const Rank& r) {
    static std::vector<uint32_t> v;
    return v = banz::core::tight::ladder(cs::row_buckets(r.named), 4u);
}

// The decoder's rig counts its own checks under the same name; its headers come before the other name does.
#include "banz/core/decoder/card_room.hpp"
#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/decoder/decoder_routes.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/rank_reduce.hpp"
#include "functional_port.hpp"
#define check decoder_check
#include "decoder_serve_rig.hpp"
#undef check

#include "again.hpp"

#include <future>
#include <iterator>
#include <sstream>

namespace {

namespace tight = banz::core::tight;
using Rows      = std::vector<uint32_t>;

const Rows kChats = {1u, 6u, 11u, 14u, 18u, 20u, 28u, 35u, 40u, 42u, 48u};  // decode steps of a real run
const Rows kDecoder = {17u, 33u, 65u, 129u, 257u};                          // one more than a prompt piece

// Rows run for `rows`, and those that are copies.
template <class Size>
std::pair<uint32_t, uint32_t> run_and_copies(const Rows& rows, const Size& size) {
    uint32_t run = 0u, real = 0u;
    for (const uint32_t n : rows) run += size(n), real += n;
    return {run, run - real};
}

void rules() {
    for (const uint32_t b : banz::kPaddedRowBuckets) toy::check(tight::padded_rows(b) == b, "today's " + std::to_string(b) + " stays");
    bool never_more = true, holds = true, rising = true;
    for (uint32_t n = 0u, last = 0u; n <= 5000u; ++n) {
        const uint32_t t = tight::padded_rows(n);
        never_more = never_more && t <= banz::padded_row_bucket(n);
        holds = holds && t >= n && tight::padded_rows(t) == t;
        rising = rising && t >= last;
        last = t;
    }
    toy::check(never_more && holds && rising, "every row count fits its size and none pads more than today");
    toy::check(tight::padded_rows(35u) == 36u && tight::padded_rows(28u) == 28u && tight::padded_rows(11u) == 12u &&
                   tight::padded_rows(18u) == 20u, "35, 28, 11 and 18 rows");
    for (const auto& [what, rows, most] : {std::tuple{"chats", &kChats, 4u}, {"decoder", &kDecoder, 10u}}) {
        const auto [was, waste]     = run_and_copies(*rows, banz::padded_row_bucket);
        const auto [now, left]      = run_and_copies(*rows, tight::padded_rows);
        std::printf("[INFO] %s: %u rows are copies of %u run today (%.1f%%), %u of %u with the switch (%.1f%%)\n", what, waste,
                    was, 100.0 * waste / was, left, now, 100.0 * left / now);
        toy::check(left * most <= waste * 2u && left < waste, std::string(what) + ": fewer copies");
    }
}

void ladders() {
    const Rows base = {1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 2048u};
    const Rows l    = tight::ladder(base);
    toy::check(l.size() == base.size() + tight::kMostExtra && std::is_sorted(l.begin(), l.end()) &&
                   std::includes(l.begin(), l.end(), base.begin(), base.end()), "today's list and at most eight more");
    toy::check(std::adjacent_find(l.begin(), l.end()) == l.end(), "each size once");
    const auto in = [](const Rows& v, uint32_t n) { return std::binary_search(v.begin(), v.end(), n); };
    toy::check(in(l, 12u) && in(l, 20u) && in(l, 28u) && in(l, 36u) && in(l, 40u) && in(l, 44u), "the decode sizes come first");
    const Rows guarded = tight::ladder(base, 8u, [](uint32_t today, uint32_t) { return today != 16u && today != 48u; });
    toy::check(!in(guarded, 12u) && !in(guarded, 36u) && !in(guarded, 44u) && in(guarded, 20u) && guarded.size() == base.size() + 8u,
               "a kept size gives up no rows, and takes none of the others' room");
    toy::check(tight::ladder(Rows{1u, 8u}).size() == 2u && tight::ladder({}).empty() && tight::ladder(base, 0u) == base, "nothing to add");
}

// A long prompt beside writers: the step fills a size, the prompt moves by at least half its budget, every writer is in.
void beside() {
    const Rows sizes = tight::ladder(Rows{1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u, 256u, 512u});
    bool       bounded = true;
    uint64_t   copies = 0u, before = 0u;
    for (uint32_t writers = 1u; writers <= 64u; ++writers) {
        for (const uint32_t budget : {1u, 16u, 32u, 64u, 128u, 256u, 400u}) {
            const uint32_t n = tight::beside_rows(writers, budget, sizes);
            bounded = bounded && n <= budget && n >= budget - budget / 2u && n > 0u;
            copies += cs::bucket_for(sizes, writers + n, 0u, 512u) - writers - n;
            before += cs::bucket_for(banz::kPaddedRowBuckets, writers + budget, 0u, 512u) - writers - budget;
        }
    }
    toy::check(bounded, "at most the budget, at least half of it");
    toy::check(copies * 4u < before, "copies beside writers: " + std::to_string(copies) + " of " + std::to_string(before));
    toy::check(tight::beside_rows(0u, 512u, sizes) == 512u && tight::beside_rows(5u, 0u, sizes) == 0u && tight::beside_rows(5u, 40u, {}) == 40u,
               "no writers, no budget, no sizes: as it was");

    namespace sc = banz::core::serve::sched;
    const auto prompt_steps = [&](bool on) {  // three chats write, a prompt of 1,000 rows arrives
        sc::SchedConfig cfg;
        cfg.max_slots = 4u, cfg.max_positions = 8192u, cfg.concurrent_prefill_budget = 64u;
        if (on) cfg.beside_sizes = sizes;
        sc::BatchScheduler s(cfg);
        for (uint64_t id = 1u; id <= 3u; ++id) (void)s.admit(id, 1u, 5000u), s.commit_prefill(uint32_t(id) - 1u, 1u);
        (void)s.admit(9u, 1000u, 10u);
        uint32_t steps = 0u;
        bool     all = true;
        while (s.slot(3u).state == sc::SlotState::kPrefill && steps < 100u) {
            const sc::StepPlan p = s.plan_step();
            all = all && p.decodes.size() == 3u && p.scheduled_prefill_tokens > 0u && p.scheduled_prefill_tokens <= 64u;
            if (on && p.scheduled_prefill_tokens + s.slot(3u).prefilled < 1000u) {
                all = all && std::binary_search(sizes.begin(), sizes.end(), 3u + p.scheduled_prefill_tokens);
            }
            s.commit_prefill(3u, p.scheduled_prefill_tokens), ++steps;
        }
        toy::check(all, on ? "each step holds every writer and fills a size" : "each step holds every writer");
        return steps;
    };
    toy::check(prompt_steps(false) == 16u && prompt_steps(true) <= 18u, "the prompt goes on");
}

void last_use() {
    tight::LastUse<int> u;
    for (const int k : {1, 2, 3, 1}) u.used(k);
    const auto none = [](int) { return false; };
    toy::check(u.size() == 3u && *u.oldest(none) == 2 && *u.oldest([](int k) { return k == 2; }) == 3, "the one used longest ago");
    toy::check(u.oldest([](int) { return true; }) == nullptr, "none when all are held");
    u.gone(2);
    toy::check(u.size() == 2u && *u.oldest(none) == 3, "gone");
}

// ---- parts run in a process of their own, their stdout the result ----

// The session toy: launch sizes of steps with a row a chat, of a prompt with chats, and the plans made at boot.
int session_part() {
    steptoy::Config cfg;
    cfg.max_slots = 3u;
    steptoy::Rank r;
    std::string   err;
    r.named = {8u, 16u, 24u, 32u};
    toy::check(steptoy::open(r, cfg, err) && cs::plan_buckets(r, 3u, err), "plans: " + err);
    std::printf("plans");
    for (const uint32_t n : steptoy::g_planned) std::printf(" %u", n);
    const size_t made = steptoy::g_planned.size();
    std::printf("\nlaunches");
    for (const uint32_t n : {5u, 11u, 16u}) {
        const auto   rows = steptoy::piece(0u, 0, n);
        steptoy::Out o;
        toy::check(o.run(r, rows, 24u), "a piece: " + o.err);  // 24: the scheduler's own padding
        for (const auto& ran : r.ran) std::printf(" %zu:%u", ran.rows, ran.bucket);
    }
    steptoy::Out o;
    const auto   rows = steptoy::mixed();
    toy::check(o.run(r, rows), "a prompt and two chats: " + o.err);
    steptoy::answers(rows, o, "mixed");
    for (const auto& ran : r.ran) std::printf(" %zu:%u", ran.rows, ran.bucket);
    std::printf("\n");
    toy::check(steptoy::g_planned.size() == made, "no step compiles a size");
    return toy::g_fails;
}

dec::RankOptions decoder_options(uint32_t rows, uint32_t slots) {
    dec::RankOptions o;
    o.context = 256u, o.slots = slots, o.max_rows = rows, o.row_buckets = true;
    return o;
}

Shape two_layers() {
    Shape m;
    m.theta = {500000.0, 0.0};
    return m;
}

int sizes_part() {
    Rig         rig;
    std::string err;
    const Shape m = two_layers();
    toy::check(rig.start(spec_text(m), MemorySource(m), decoder_options(512u, 1u), err), "start: " + err);
    for (const Rows* rows : {&kChats, &kDecoder}) for (const uint32_t n : *rows) std::printf("%u ", rig.rank.run_rows(n));
    std::printf("\n");
    return toy::g_fails;
}

// BANZ_CORE_TIGHT_STEP_BUCKETS_CAP: the default, a number, one clamped either way, and text that is no number.
void caps() {
    toy::check(dec::shape_cap_from(nullptr) == dec::kShapeCapDefault && dec::shape_cap_from("") == dec::kShapeCapDefault &&
                   dec::kShapeCapDefault == 256u, "unset or empty: 256 sizes");
    toy::check(dec::shape_cap_from("96") == 96u && dec::shape_cap_from("1024") == 1024u, "a number in range");
    toy::check(dec::shape_cap_from("8") == dec::kShapeCapLeast && dec::shape_cap_from("5000") == dec::kShapeCapMost, "clamped to 16 and 1024");
    toy::check(dec::shape_cap_from("96x") == dec::kShapeCapDefault && dec::shape_cap_from("-4") == dec::kShapeCapDefault,
               "not a number: the default");
}

// The bounded part runs with this cap, below the default, so it meets more sizes than it keeps.
constexpr size_t kBoundedCap = 96u;

// More step sizes than a rank keeps: the card memory stops growing, and a size that was let go comes back with the same
// logits.
int bounded_part() {
    toy::check(dec::shape_cap() == kBoundedCap, "the bounded part's cap: " + std::to_string(dec::shape_cap()));
    Rig         rig;
    std::string err;
    const Shape m = two_layers();
    std::map<uint64_t, uint64_t> held;
    uint64_t    bytes = 0u, most_early = 0u, most_late = 0u;
    const auto  watch = [&](banz::weights::DmaOps& ops) {
        ops.alloc = [&, alloc = ops.alloc](uint64_t n, uint64_t& va, std::string* e) {
            if (!alloc(n, va, e)) return false;
            return bytes += n, held[va] = n, true;
        };
        ops.release = [&, release = ops.release](uint64_t va) { bytes -= held.count(va) ? held[va] : 0u, held.erase(va), release(va); };
    };
    toy::check(rig.start(spec_text(m), MemorySource(m), decoder_options(48u, 1u), err, watch), "start: " + err);
    const auto text = text_of(48u, 3u, m.vocab);
    const auto run  = [&](uint32_t rows, uint32_t logits) {
        std::vector<float> out;
        const bool ok = rig.rank.step(rows_of(text, 0u, rows, 0), logits, rig.port, {}, {}, &err) && rig.rank.logits(0u, out, &err);
        toy::check(ok, std::to_string(rows) + " rows, " + std::to_string(logits) + " with logits: " + err);
        return out;
    };
    const std::vector<float> first = run(5u, 1u);
    size_t                   sizes = 1u, let_go = 0u, regions = held.size();
    const size_t             at_start = regions;
    for (uint32_t rows = 4u; rows <= 48u; ++rows) {
        if (tight::padded_rows(rows) != rows) continue;
        for (uint32_t logits = 1u; logits <= rows; ++logits) {
            if (tight::padded_rows(logits) != logits || (rows == 5u && logits == 1u)) continue;
            (void)run(rows, logits), ++sizes;
            let_go += held.size() <= regions ? 1u : 0u;
            regions = held.size();
            uint64_t& most = sizes <= kBoundedCap ? most_early : most_late;
            most           = std::max(most, bytes);
        }
    }
    toy::check(sizes > kBoundedCap + 5u, std::to_string(sizes) + " sizes met");
    toy::check(let_go == sizes - kBoundedCap, std::to_string(let_go) + " let go");
    toy::check(held.size() < at_start + 2u * kBoundedCap, "the regions of the kept sizes only");
    toy::check(most_late < most_early + most_early / 2u, "memory " + std::to_string(most_early) + " then " + std::to_string(most_late));
    toy::check(run(5u, 1u) == first, "a size planned again gives the same logits");
    std::printf("bounded\n");
    return toy::g_fails;
}

// Chats on the serve loop: their texts, the rows run are the switch's business.
int texts_part() {
    const Shape m = two_layers();
    Engine      e(m, 1u);
    Session     s(e, {});
    for (uint32_t c = 0u; c < 11u; ++c) {
        s.ask(c + 1u, prompt_of(c, m.vocab));
        if (c % 3u == 2u) toy::check(s.tick(), "a step");
    }
    toy::check(s.finish(), "the chats end");
    for (const auto& [id, r] : s.replies) {
        std::printf("%llu %s", static_cast<unsigned long long>(id), r.end.c_str());
        for (const int32_t t : r.tokens) std::printf(" %d", t);
        std::printf("\n");
    }
    return toy::g_fails + g_failures;
}

// Every part with one value of the switch, all at once; the lines the engine itself prints are left out. A `cap` that is
// not empty is the part's BANZ_CORE_TIGHT_STEP_BUCKETS_CAP.
std::future<std::string> start(const std::string& part, const std::string& value, const std::string& cap = "") {
    return std::async(std::launch::async, [=] {
        const again::Out r = cap.empty() ? again::run(part, {{tight::kSwitch, value}})
                                         : again::run(part, {{tight::kSwitch, value}, {dec::kShapeCapEnv, cap}});
        std::string      out;
        for (std::istringstream in(r.text); std::getline(in, out, '\n');) {
            if (out.rfind("[INFO]", 0u) == 0u) continue;
            return std::string(r.code == 0 ? "" : "code " + std::to_string(r.code) + ": ") + out + "\n" + std::string(std::istreambuf_iterator<char>(in), {});
        }
        return "code " + std::to_string(r.code) + "\n";
    });
}

void used() {
    auto session_off = start("session", "0"), session_on = start("session", "1"), sizes_off = start("sizes", "0"),
         sizes_on = start("sizes", "1"), sizes_yes = start("sizes", "yes"), bounded = start("bounded", "1", std::to_string(kBoundedCap)),
         texts_off = start("texts", "0"), texts_on = start("texts", "1");
    const auto is = [](std::future<std::string>& got, const std::string& want, const std::string& what) {
        const std::string text = got.get();
        toy::check(text == want, what + ": " + text);
    };
    is(session_off, "plans 32 24 16 8\nlaunches 5:24 11:24 16:24 18:24 16:16 8:8\n", "off: the session's launches of today");
    is(session_on, "plans 32 28 24 20 16 12 8\nlaunches 5:8 11:12 16:16 18:20 16:16 8:8\n", "on: the session's launches");
    const std::string today = "1 6 16 16 24 24 32 48 48 48 48 24 48 72 256 512 \n";
    is(sizes_off, today, "off: the decoder's sizes of today");
    is(sizes_yes, today, "only 1 turns it on");
    is(sizes_on, "1 6 12 16 20 20 28 36 40 44 48 20 36 72 144 288 \n", "on: the decoder's sizes");
    is(bounded, "bounded\n", "the kept sizes have a cap");
    const std::string off = texts_off.get(), on = texts_on.get();
    toy::check(off.size() > 200u && off.rfind("code", 0u) != 0u && off == on, "the same texts with and without the switch: " + off + on);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    if (part == "session") return session_part();
    if (part == "sizes") return sizes_part();
    if (part == "bounded") return bounded_part();
    if (part == "texts") return texts_part();
    rules();
    ladders();
    beside();
    last_use();
    caps();
    used();
    return toy::done("core tight buckets");
}
