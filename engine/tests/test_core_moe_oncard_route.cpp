// SPDX-License-Identifier: Apache-2.0
// The expert loop's tables made on the card (BANZ_CORE_MOE_ONCARD_ROUTE, core/experts/oncard_route.hpp) against a card
// made of host memory that runs the kernel's contract as host code: off and without the file nothing is sent or changed,
// the tables equal the host's, empty experts are skipped, a wrong answer sends the rows back to the host, and the hot
// set keeps what the steps reuse. Argument: whether the switch is on.
#include "banz_dsv41_experts.hpp"
#include "moe_route_bucket_reference.hpp"

#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

namespace ex = banz::core::experts;
namespace ch = banz::core::chain;

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails, std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr uint64_t kBase = 0x1000000ULL, kScratch = 0x90000000ULL;
constexpr size_t   kWords = 1u << 20u;

struct FakeCard {
    std::vector<uint32_t>      mem = std::vector<uint32_t>(kWords, 0xDEADBEEFu), host = std::vector<uint32_t>(1u << 17u);
    std::function<void()>      after;  // spoils the kernel's answer
    uint64_t                   next = kBase + (kWords / 2u) * 4u;
    int                        launches = 0, reads = 0, writes = 0, frees = 0;
    bool                       copies = true, memory = true;
    uint32_t*                  at(uint64_t va) { return mem.data() + (va - kBase) / 4u; }

    bool is_open() const { return true; }
    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string* err) {
        ::ge::HbmAlloc a{};
        if (!memory) return *err = "no memory", a;
        a.dev_va = next, a.bytes = bytes, a.handle = 1u, next += bytes;
        return a;
    }
    void     free_hbm(::ge::HbmAlloc& a) { ++frees, a = {}; }
    void*    scratch_host_ptr() { return host.data(); }
    uint64_t scratch_dev_va() const { return kScratch; }
    uint64_t scratch_bytes() const { return host.size() * 4u; }
    bool submit_pdma_async(::ge::SchedPdmaDir dir, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t*, std::string* err) {
        if (!copies) return err != nullptr ? (*err = "copy", false) : false;
        const bool up = dir == ::ge::kPdmaHost2Dev;
        ++(up ? writes : reads);
        check((up ? src : dst) == kScratch, "copies go through the scratch");
        std::memcpy(up ? at(dst) : host.data(), up ? host.data() : at(src), bytes);
        return true;
    }
    bool wait_pdma_cg(::ge::SchedPdmaDir, uint64_t, double, std::string*) { return true; }
    bool launch_temp_chain_async(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions&, std::string*, double) {
        ++launches;
        check(ops.size() == 1u && ops[0].engine_group == ::ge::kScalGroupTpc && ops[0].tpc.kernel_text_hbm_va == 0x77u &&
                  ops[0].tpc.tensors.size() == 8u && ops[0].tpc.srfs.size() == 8u, "one launch of eight tensors and eight values");
        route_bucket_reference::run(ops[0].tpc, [this](uint64_t va) { return at(va); });
        if (after) after();
        return true;
    }
};

using Route = ex::OncardRoute<FakeCard>;
using Take  = Route::Take;

void load(Route& r, FakeCard& c) {
    r.ensure(c, [](ch::RouteBucketCode& code, std::string&) { return code = {0x77u, 1u, false}, true; });
}

struct Step {
    ch::RouteBucketAsk a;
    std::vector<uint32_t> counts;
    ex::TightMPackPlan    plan;
    Step(uint32_t bucket_rows, uint32_t rows, uint32_t top_k, uint32_t n_local, uint32_t rank, uint32_t world, uint32_t heights,
         uint32_t cap) {
        a.bucket_rows = bucket_rows, a.rows = rows, a.top_k = top_k, a.n_local = n_local, a.rank = rank, a.world = world;
        a.heights = heights, a.cap = cap;
        uint64_t va = kBase;
        for (uint64_t* t : {&a.ids_va, &a.w_va, &a.row_va}) *t = va, va += uint64_t(bucket_rows) * top_k * 4u;
        for (uint64_t* t : {&a.tok_va, &a.rw_va, &a.exp_va}) *t = va, va += uint64_t(cap) * 4u;
        check(va <= kBase + kWords * 2u, "the made up card holds the step");
        counts.assign(n_local, 0u);
    }
    // Distinct experts a row, `hot` of the draws from the first few; some picks empty.
    void fill(FakeCard& c, std::mt19937& rng, double hot) {
        const uint32_t all = a.n_local * a.world;
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (uint32_t r = 0u; r < a.bucket_rows; ++r) {
            std::vector<uint32_t> seen;
            for (uint32_t k = 0u; k < a.top_k; ++k) {
                uint32_t e = 0u;
                do e = u(rng) < hot ? rng() % std::min(all, 24u) : rng() % all; while (std::find(seen.begin(), seen.end(), e) != seen.end());
                seen.push_back(e);
                const float w                                  = u(rng);
                *c.at(a.ids_va + (r * a.top_k + k) * 4u) = u(rng) < 0.02f ? 0xFFFFFFFFu : e;
                std::memcpy(c.at(a.w_va + (r * a.top_k + k) * 4u), &w, 4u);
            }
        }
    }
    Take go(Route& r, FakeCard& c, int32_t lid = 3, std::string* err = nullptr) {
        if (!r.launch(c, lid, a, {})) return Take::kHost;
        check(r.pending(lid) && !r.pending(lid + 1), "the launched layer is the one waited for");
        return r.take(c, lid, counts.data(), plan, err);
    }
};

const uint32_t* plan_line(FakeCard& c, uint32_t n_local, uint32_t line) {
    return c.at(kBase + (kWords / 2u) * 4u) + size_t(line) * ch::route_bucket_line(n_local);
}

// What the launches rely on, read off the card's own tables.
void check_tables(FakeCard& c, const Step& s, const std::string& at) {
    const uint32_t n = s.a.n_local;
    const auto*    cnt = plan_line(c, n, ch::kRouteCounts), *off = plan_line(c, n, ch::kRouteRowOff), *skip = plan_line(c, n, ch::kRouteSkip);
    const auto     tok = [&](uint32_t r) { return static_cast<int32_t>(*c.at(s.a.tok_va + r * 4u)); };
    const auto     exp = [&](uint32_t r) { return static_cast<int32_t>(*c.at(s.a.exp_va + r * 4u)); };
    bool     empty = true, runs = true, picks = true;
    uint32_t placed = 0u, next = 0u;
    for (uint32_t e = 0u; e < n; ++e) empty = empty && (cnt[e] == 0u) == (skip[e] == 1u) && (cnt[e] == 0u) == (off[e] == 0xFFFFFFFFu) && cnt[e] == s.counts[e];
    for (const auto& g : s.plan.groups) {
        runs = runs && g.row_off == next && off[g.local_e] == next && skip[g.local_e] == 0u && g.total_rows >= cnt[g.local_e];
        for (uint32_t r = 0u; r < g.total_rows; ++r) {
            const bool real = r < cnt[g.local_e];
            runs = runs && exp(next + r) == (real ? int32_t(g.local_e) : -1) && (tok(next + r) >= 0) == real &&
                   (r == 0u || !real || tok(next + r) > tok(next + r - 1u));
        }
        next += g.total_rows;
    }
    for (uint32_t i = 0u; i < s.a.bucket_rows * s.a.top_k; ++i) {
        const int32_t row = static_cast<int32_t>(*c.at(s.a.row_va + i * 4u)), e = static_cast<int32_t>(*c.at(s.a.ids_va + i * 4u));
        const bool    mine = i < s.a.rows * s.a.top_k && e >= 0 && uint32_t(e) % s.a.world == s.a.rank && uint32_t(e) / s.a.world < n;
        picks = picks && (row >= 0) == mine && (!mine || (tok(uint32_t(row)) == int32_t(i / s.a.top_k) && exp(uint32_t(row)) == int32_t(uint32_t(e) / s.a.world) &&
                                                          *c.at(s.a.rw_va + uint32_t(row) * 4u) == *c.at(s.a.w_va + i * 4u)));
        placed += mine ? 1u : 0u;
    }
    check(empty, at + "an expert without rows is skipped, and only those");
    check(runs && next == s.plan.total_packed_rows && next <= s.a.cap, at + "runs back to back, rows in token order, then pads");
    check(picks && std::accumulate(s.counts.begin(), s.counts.end(), 0u) == placed, at + "every pick of this card has its row, no other pick has one");
}

void test_layout() {
    std::mt19937 rng(18u);
    const struct { uint32_t n_local, world, top_k; } cards[] = {{96u, 4u, 6u}, {384u, 1u, 6u}, {32u, 4u, 6u}, {48u, 8u, 8u}, {21u, 3u, 4u}};
    const uint32_t masks[] = {ex::kTightMAllMask, ex::kTightMNoM4Mask, 0x06u, 0x02u, 0x15u};
    for (const auto& k : cards) {
        FakeCard c;
        Route    r;
        load(r, c);
        uint32_t taken = 0u, split = 0u;
        for (uint32_t rows : {6u, 8u, 24u, 48u, 96u, 128u, 256u}) {
            for (uint32_t mask : masks) {
                const uint32_t in_use = rows - rng() % 3u;
                Step           s(rows, in_use, k.top_k, k.n_local, rng() % k.world, k.world, mask, 8192u);
                s.fill(c, rng, 0.5);
                const int  before = c.writes;
                const bool ok     = s.go(r, c) == Take::kCard;
                check(ok && c.writes == before, "rows " + std::to_string(rows) + ": the card's tables stand and nothing is written to the card");
                if (!ok) continue;
                ++taken;
                for (const auto& g : s.plan.groups) split += g.chunk_end - g.chunk_beg > 1u ? 1u : 0u;
                check_tables(c, s, "rows " + std::to_string(rows) + " heights " + std::to_string(mask) + ": ");
            }
        }
        check(taken == 35u && r.checked() == taken && split > 0u, "every shape compared with the host's own tables, split experts among them");
        r.clear(c);
        check(c.frees == 1 && !r.ready(), "its memory goes back");
    }
}

void test_edges() {
    std::mt19937 rng(7u);
    FakeCard     c;
    Route        r;
    load(r, c);
    Step none(24u, 24u, 6u, 96u, 1u, 4u, ex::kTightMAllMask, 768u);
    for (uint32_t i = 0u; i < 144u; ++i) *c.at(none.a.ids_va + i * 4u) = i * 4u, *c.at(none.a.w_va + i * 4u) = 0u;
    check(none.go(r, c) == Take::kCard && none.plan.total_packed_rows == 0u && r.head().active == 0u && r.head().skipped == 96u, "no pick for this card: every expert skipped");
    check_tables(c, none, "no pick: ");

    Step full(24u, 24u, 6u, 96u, 0u, 4u, ex::kTightMAllMask, 8u);
    full.fill(c, rng, 0.0);
    check(full.go(r, c) == Take::kHost && r.head().status == ch::kRouteOverCap && r.ready(), "more rows than the tables hold: the host places the layer, the card stays asked");

    Step bad(24u, 20u, 6u, 96u, 0u, 4u, ex::kTightMAllMask, 768u);
    bad.fill(c, rng, 0.5);
    std::vector<float> w(144u);
    std::memcpy(w.data(), c.at(bad.a.w_va), 576u);
    w[9u * 6u + 2u] = std::numeric_limits<float>::quiet_NaN(), w[15u * 6u] = -std::numeric_limits<float>::infinity(), w[22u * 6u] = std::numeric_limits<float>::infinity();
    std::memcpy(c.at(bad.a.w_va), w.data(), 576u);
    check(bad.go(r, c) == Take::kCard, "weights that are not finite are carried as they are");
    banz::core::finite::StepLatch host, card;
    check(host.note(3, w.data(), 20u, 6u) && card.note_found(3, r.head().first_bad_row, r.head().bad_rows, 20u) && host.message(0u, "w") == card.message(0u, "w"), "the finite guard says the same from the card's words");
    check(!card.note_found(4, 1, 1u, 20u) && !banz::core::finite::StepLatch{}.note_found(3, -1, 0u, 20u), "the first bad layer stays, a good one does not trip it");

    // The step before: kept experts, per layer.
    Step two(48u, 48u, 6u, 96u, 2u, 4u, ex::kTightMAllMask, 768u);
    two.fill(c, rng, 0.7);
    check(two.go(r, c, 9) == Take::kCard && r.head().kept == 0u, "a layer's first step keeps nothing");
    const auto was = two.counts;
    two.fill(c, rng, 0.7);
    check(two.go(r, c, 9) == Take::kCard, "its second step");
    uint32_t    kept = 0u;
    bool        same = true;
    const auto* keep = plan_line(c, 96u, ch::kRouteKeep);
    for (uint32_t e = 0u; e < 96u; ++e) {
        const uint32_t want = two.counts[e] == 0u ? 0u : was[e] == 0u ? 1u : 3u;
        same = same && keep[e] == want, kept += want == 3u ? 1u : 0u;
    }
    check(same && kept > 0u && r.head().kept == kept, "the experts of both steps are marked to keep");
}

void test_wrong_answers() {
    const auto spoiled = [](const char* what, const std::function<void(FakeCard&, Step&)>& spoil) {
        std::mt19937 rng(3u);
        FakeCard     c;
        Route        r;
        load(r, c);
        Step s(48u, 48u, 6u, 96u, 1u, 4u, ex::kTightMAllMask, 768u);
        s.fill(c, rng, 0.5);
        c.after = [&] { spoil(c, s); };
        check(s.go(r, c) == Take::kHost && !r.ready(), std::string("sent back to the host: ") + what);
        const int sent = c.launches;
        check(s.go(r, c) == Take::kHost && c.launches == sent, std::string("not asked again: ") + what);
    };
    const auto head = [](FakeCard& c, uint32_t w) { return c.at(kBase + (kWords / 2u) * 4u) + w; };
    spoiled("another contract", [&](FakeCard& c, Step&) { ++*head(c, 0u); });
    spoiled("refused values", [&](FakeCard& c, Step&) { *head(c, 1u) = ch::kRouteBadArgs; });
    spoiled("an old table", [&](FakeCard& c, Step&) { --*head(c, 2u); });
    spoiled("another layout", [&](FakeCard& c, Step&) { ++*head(c, 10u); });
    spoiled("a count moved between experts", [&](FakeCard& c, Step&) { auto* n = head(c, 128u); for (uint32_t e = 0u; e < 96u; ++e) if (n[e] > 1u) { --n[e], ++n[(e + 1u) % 96u]; break; } });
    spoiled("a wrong token", [&](FakeCard& c, Step& s) { *c.at(s.a.tok_va) ^= 1u; });
    spoiled("a wrong weight bit", [&](FakeCard& c, Step& s) { *c.at(s.a.rw_va) ^= 1u; });
    spoiled("a wrong expert", [&](FakeCard& c, Step& s) { *c.at(s.a.exp_va) ^= 1u; });
    spoiled("a wrong row of a pick", [&](FakeCard& c, Step& s) { *c.at(s.a.row_va + 47u * 24u) ^= 1u; });

    FakeCard    c;
    Route       r;
    std::string err;
    load(r, c);
    Step s(8u, 8u, 6u, 96u, 0u, 4u, ex::kTightMAllMask, 768u);
    std::mt19937 rng(1u);
    s.fill(c, rng, 0.5);
    c.after = [&] { c.copies = false; };
    check(s.go(r, c, 3, &err) == Take::kFailed && err == "copy", "a card that fails its copy fails the step");
}

void test_refusals() {
    const Step good(48u, 48u, 6u, 96u, 1u, 4u, ex::kTightMAllMask, 768u);
    ch::RouteBucketAsk full = good.a;
    full.plan_va = kBase + kWords * 2u, full.last_va = full.plan_va + 4096u;
    check(ch::route_bucket_refusal(full) == nullptr, "a whole ask is taken");
    const auto no = [&](const char* what, const std::function<void(ch::RouteBucketAsk&)>& f) {
        auto a = full;
        f(a);
        check(ch::route_bucket_refusal(a) != nullptr, std::string("refused: ") + what);
    };
    no("no rows", [](auto& a) { a.rows = 0u; });
    no("rows past the bucket", [](auto& a) { a.rows = 49u; });
    no("a prompt bucket", [](auto& a) { a.bucket_rows = 2048u; });
    no("too many experts", [](auto& a) { a.n_local = 385u; });
    no("a rank past the cards", [](auto& a) { a.rank = 4u; });
    no("no height", [](auto& a) { a.heights = 0u; });
    no("no address", [](auto& a) { a.exp_va = 0u; });
    no("a table over the picks", [](auto& a) { a.tok_va = a.ids_va + 16u; });

    const auto step = [](auto f) { ex::OncardRouteStep s{true, true, false, false, false, 48u}; f(s); return ex::oncard_route_blocker(s) == nullptr; };
    check(step([](auto&) {}), "a tight step of 48 rows goes to the card");
    check(!step([](auto& s) { s.tight = false; }) && !step([](auto& s) { s.async_chain = false; }) && !step([](auto& s) { s.second_copies = true; }) &&
              !step([](auto& s) { s.stage1_images = true; }) && !step([](auto& s) { s.observed = true; }) && !step([](auto& s) { s.bucket_rows = 512u; }),
          "every other step stays with the host");
}

// Text the call wrote to stderr.
std::string said(const std::function<void()>& call) {
    std::fflush(stderr);
    std::FILE* f    = std::tmpfile();
    const int  keep = dup(2);
    dup2(fileno(f), 2);
    call();
    std::fflush(stderr);
    dup2(keep, 2), close(keep);
    std::rewind(f);
    std::string text(4096u, '\0');
    text.resize(std::fread(text.data(), 1u, text.size(), f));
    std::fclose(f);
    return text;
}

// The loop's own object with the switch as the run has it and no kernel file: nothing is launched, no step changes.
void test_loop_without_kernel(bool on) {
    check(ex::moe_oncard_route_on() == on, "the switch is on at \"1\" alone");
    ::ge::DirectScalCard     dev;
    ex::CompactMoeCache      a, b;
    ex::CompactMoePlanIndex  pi;
    const std::string        text = said([&] { a.ensure_oncard_route(dev, "/nowhere"), a.ensure_oncard_route(dev, "/nowhere"), b.ensure_oncard_route(dev, "/nowhere"); });
    const auto first = text.find("[WARN]");
    check(on ? first != std::string::npos && text.find("[WARN]", first + 1u) == std::string::npos && text.find(ch::kRouteBucketFile) != std::string::npos
             : text.empty(), on ? "one warning naming the file: " + text : "off: not a word: " + text);
    pi.tight_m_ready = true, pi.rows = 48u;
    check(!a.oncard_route.ready() && !a.oncard_route_takes(dev, pi) && !a.oncard_route.pending(0), "no step goes to the card");
    check(!a.hot_fp8_cache.retention() && a.hot_fp8_cache.decode_interval() == ex::cm_hot_decode_interval(), "the hot set scores as before");
    check(said([&] { a.oncard_route.print_step(48u); }).empty(), "no profile line");

    FakeCard c;
    c.memory = false;
    Route r;
    (void)said([&] { load(r, c); });
    check(!r.ready() && c.launches == 0 && c.writes == 0, "a kernel without memory for its tables is not used");
}

void test_retention() {
    const uint32_t interval = ex::cm_hot_decode_interval();
    check(ex::hot_retain_interval(nullptr, 0u, true) == ex::kHotRetainSteps && ex::hot_retain_interval("0", 0u, true) == 0u &&
              ex::hot_retain_interval("64", 64u, true) == 64u && ex::hot_retain_interval(nullptr, 0u, false) == 0u, "a setting wins, unset takes the retention interval");
    ex::HotExpertFp8Cache cache;
    check(!cache.retention() && cache.decode_interval() == interval, "off until the kernel is loaded");
    cache.set_retention(true);
    check(cache.retention() && cache.decode_interval() == (ex::cm_hot_decode_text() == nullptr ? ex::kHotRetainSteps : interval), "on with it");
    cache.set_retention(false);
    check(cache.decode_interval() == interval, "and back");

    // Expert 1 runs steps 0 to 3, expert 2 every other step of 0 to 6: four steps each, one row each; expert 5 one step of 40 rows.
    std::vector<uint64_t> kept(8u, 0u), plain(8u, 0u), rows(8u, 0u);
    std::vector<uint8_t>  last(8u, 0u);
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t n[8] = {0u, s < 4u ? 1u : 0u, s % 2u == 0u ? 1u : 0u, 0u, 0u, s == 0u ? 40u : 0u, 0u, 0u};
        ex::add_hot_retained(kept.data(), last.data(), n, 8u);
        ex::add_hot_presence(plain.data(), n, 8u);
        for (uint32_t e = 0u; e < 8u; ++e) rows[e] += n[e];
    }
    check(plain[1] == plain[2] && kept[1] == plain[1] + 3u * ex::kHotRetainUnit && kept[2] == plain[2], "steps in a row score half a unit more each");
    const auto slot_after = [](const std::vector<uint64_t>& score, int32_t held) {
        std::vector<ex::HotFp8ExpertSlot>          slots(1u);
        std::vector<std::pair<uint32_t, uint32_t>> up;
        slots[0].local_e = held;
        ex::select_hot_fp8_replacements(8u, 1u, score.data(), slots, false, up);
        return up.empty() ? held : static_cast<int32_t>(up[0].second);
    };
    check(slot_after(rows, -1) == 5 && slot_after(kept, -1) == 1, "one long step wins by rows, the reused expert by retention");
    check(slot_after(plain, 2) == 2 && slot_after(kept, 2) == 1 && slot_after(kept, 1) == 1, "the reused expert is let in past the margin and stays");
}

}  // namespace

int main(int argc, char** argv) {
    const bool on = argc > 1 && argv[1][0] == '1';
    test_loop_without_kernel(on);
    test_layout();
    test_edges();
    test_wrong_answers();
    test_refusals();
    test_retention();
    std::printf("test_core_moe_oncard_route: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
