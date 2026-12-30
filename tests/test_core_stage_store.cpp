// SPDX-License-Identifier: Apache-2.0
// CPU unit test: prepared images kept in card visible memory (banz/core/chain/stage_store.hpp) on stage 1 of the many
// row expert loop.
//
//   1. an image patched in place is, byte for byte, what the compiler gives for that list;
//   2. THE REUSE RULE: an image is not written while its last launch is not proven done, however it is asked for (the
//      same shape again, a new image for its memory, a launch whose target was never told);
//   3. a planted early rewrite (a done() that says yes too soon) changes the bytes a running chain reads, and check 2
//      sees it: the check is not blind;
//   4. the least recently used idle image makes room at the cap and when the memory is full; its memory is used again;
//   5. a refused list is not built twice, and forget() serves nothing old.
// With BANZ_STAGE1_PICKS=<real_picks.bin> check 1 runs on recorded router picks, every layer step and all 4 cards at 16
// to 96 rows, with launches that finish two takes later, and the host times of both ways are printed ([info] lines).

#include "banz/core/chain/stage_store.hpp"
#include "stage1_ops.hpp"
#include "stage1_picks.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

using namespace stage1_ops;
using namespace stage1_picks;
using Clock = std::chrono::steady_clock;

// The card's completion counter: launch() gives the next target, now is what has been reached.
struct FakeCard {
    uint64_t next = 0u, now = 0u;
    uint64_t launch() { return ++next; }
    auto     done() const {
        return [this](uint64_t t) { return t <= now; };
    }
};
const auto yes = [](uint64_t) { return true; };

ge::PreparedChain owner() {
    ge::PreparedChain p{};
    p.owner_instance_id = 7u;
    p.kernel_epoch      = 3u;
    return p;
}

// A store on CPU memory with room for `images` more images of `bytes` each (0: plenty). `mem` finds what a chain reads.
struct Bed {
    cc::StageStore            store;
    banz::core::HostEcbSlice  mem;
    explicit Bed(size_t cap, size_t images = 0u, size_t bytes = 0u) : store(cap) {
        constexpr size_t kSlab = 4u << 20u;
        check(store.arena().init_cpu(kSlab, 0x0000100080000000ULL, 0x50000000u, images == 0u ? 64u << 20u : kSlab), "arena");
        mem = store.arena().alloc(images == 0u ? 256u : kSlab - images * ((bytes + 8191u) & ~size_t(8191u)));
    }
    size_t               used_mib() { return store.arena().used_bytes() >> 20u; }
    std::vector<uint8_t> tpc(const ge::PreparedChain& p) const {
        const uint8_t* at = mem.host_ptr + (p.tpc_exec_dev_va - mem.dev_va);
        return {at, at + p.tpc_image_bytes};
    }
    std::vector<uint8_t> mme(const ge::PreparedChain& p) const {
        const uint8_t* at = mem.host_ptr + (p.mme_exec_dev_va - mem.dev_va);
        return {at, at + p.mme_image_bytes};
    }
    template <class Done>
    bool add(uint64_t key, const Ops& ops, Done&& done) {
        store.want(key, ops);
        return store.prepare(owner(), compile, done);
    }
};

Images fresh_of(const Ops& ops) {
    Images      i;
    std::string err;
    check(compile(ops, i, &err), "compile " + err);
    return i;
}

void check_chain(const Bed& bed, const ge::PreparedChain& p, const Ops& ops, const char* what) {
    const Images f = fresh_of(ops);
    check(bed.tpc(p) == f.tpc_img && bed.mme(p) == f.mme_img, std::string(what) + ": bytes");
    check(p.op_count == f.op_count && p.tpc_op_count == f.tpc_op_count && p.mme_op_count == f.mme_op_count &&
              p.barrier_count == f.barrier_count && p.used_sobs == f.used_sobs && p.in_chain_sob_reset &&
              p.tpc_stat_chunks == f.tpc_stat_chunks && p.tpc_eng_off_chunks == f.tpc_eng_off_chunks &&
              p.tpc_single_static == f.tpc_single_static && p.mme_stat_chunks == f.mme_stat_chunks &&
              p.mme_eng_off_chunks == f.mme_eng_off_chunks && p.mme_single_static == f.mme_single_static,
          std::string(what) + ": counts");
    check(p.tpc_exec_dev_va % 256u == 0u && p.mme_exec_dev_va % 256u == 0u && p.owner_instance_id == 7u &&
              p.kernel_epoch == 3u,
          std::string(what) + ": placed and owned");
}

void test_in_place_is_compiled() {
    const Ops a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    Bed       bed(4u);
    FakeCard  card;
    check(bed.store.take(1u, a, card.done()) == nullptr && bed.add(1u, a, card.done()), "a miss, then built");
    for (const Ops* o : {&b, &a}) {
        const auto* p = bed.store.take(1u, *o, card.done());
        check(p != nullptr, "a hit");
        if (p == nullptr) return;
        check_chain(bed, *p, *o, "in place");
        check(bed.store.taken_equals(fresh_of(*o)) && !bed.store.taken_equals(fresh_of(o == &a ? b : a)),
              "taken_equals tells right from wrong");
        bed.store.launched(card.launch());
        card.now = card.next;
    }
    check(bed.store.stats().hits == 2u && bed.store.stats().misses == 1u && bed.store.stats().busy == 0u, "counts");
}

// Takes key 1 for a, launches it, asks for it again for b while the card runs a. True: a's bytes are untouched.
template <class Done>
bool running_chain_untouched(Done&& done_at_second_take) {
    const Ops a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    Bed       bed(4u);
    FakeCard  card;
    bed.add(1u, a, card.done());
    const auto* p = bed.store.take(1u, a, card.done());
    if (p == nullptr) return false;
    bed.store.launched(card.launch());
    bed.store.take(1u, b, done_at_second_take(card));
    return bed.tpc(*p) == fresh_of(a).tpc_img;
}

void test_reuse_rule() {
    check(running_chain_untouched([](const FakeCard& c) { return c.done(); }), "a running chain's image is not written");
    check(!running_chain_untouched([](const FakeCard&) { return yes; }), "a planted early rewrite is seen");

    const Ops a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    Bed       bed(4u);
    FakeCard  card;
    bed.add(1u, a, card.done());
    check(bed.store.take(1u, a, card.done()) != nullptr, "first launch");
    check(bed.store.take(1u, b, yes) == nullptr && bed.store.stats().busy == 1u, "a target never told is never done");
    bed.store.launched(card.launch());
    check(bed.store.take(1u, b, card.done()) == nullptr && bed.store.stats().busy == 2u, "busy while it runs");
    check(!bed.add(1u, b, card.done()), "nor built anew in its place");
    card.now = card.next;
    const auto* p = bed.store.take(1u, b, card.done());
    check(p != nullptr, "written again once done");
    if (p != nullptr) check_chain(bed, *p, b, "after the wait");
    bed.store.not_launched();
    check(bed.store.take(1u, a, card.done()) != nullptr, "a launch that failed leaves the image idle");
}

void launch(Bed& bed, FakeCard& card, uint64_t key, const Ops& ops) {
    check(bed.store.take(key, ops, card.done()) != nullptr, "launch " + std::to_string(key));
    bed.store.launched(card.launch());
}

void test_cap() {
    const Ops a = list_at(3u, 0u, 1u);
    Bed       bed(2u);
    FakeCard  card;
    check(bed.add(1u, a, card.done()) && bed.add(2u, a, card.done()), "two images");
    launch(bed, card, 1u, a);
    launch(bed, card, 2u, a);
    check(!bed.add(3u, a, card.done()) && bed.store.size() == 2u, "both run: no third");
    card.now = 1u;
    check(bed.add(3u, a, card.done()) && bed.store.size() == 2u, "the idle one gives way");
    check(bed.store.take(1u, a, card.done()) == nullptr, "1 is gone");
    launch(bed, card, 3u, a);
    card.now = card.next;
    launch(bed, card, 2u, a);
}

void test_memory_full() {
    const Ops    a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    const Images f = fresh_of(a);
    Bed          bed(64u, 2u, ((f.tpc_img.size() + 255u) & ~size_t(255u)) + f.mme_img.size());
    FakeCard     card;
    check(bed.add(1u, a, card.done()) && bed.add(2u, a, card.done()), "two fit");
    launch(bed, card, 1u, a);
    launch(bed, card, 2u, a);
    check(!bed.add(3u, b, card.done()) && bed.store.stats().no_room == 1u, "no room while both run");
    check(bed.store.take(3u, b, card.done()) == nullptr, "an image without memory serves nobody");
    card.now = card.next;
    check(bed.add(3u, b, card.done()), "the memory of an idle image is used again");
    const auto* p = bed.store.take(3u, b, card.done());
    check(p != nullptr && bed.store.take(1u, a, card.done()) == nullptr, "in place of the least recently used one");
    if (p != nullptr) check_chain(bed, *p, b, "in used memory");
}

void test_refused_and_forget() {
    const Ops a   = list_at(3u, 0u, 1u);
    Ops       bad = a;
    bad[2].kind   = ge::ChainOpKind::kWaveMmeOp9;
    Bed      bed(4u);
    FakeCard card;
    check(!bed.add(5u, bad, card.done()) && bed.store.stats().refused == 1u, "refused");
    check(!bed.store.last_refusal().empty() && bed.store.take(5u, bad, card.done()) == nullptr, "served by nobody");
    bed.store.want(5u, bad);
    check(!bed.store.pending(), "and not built twice");
    bed.store.want(1u, a);
    bed.store.want(2u, a);
    check(bed.store.pending() && bed.store.prepare(owner(), compile, card.done()) && !bed.store.pending(), "one kept");
    launch(bed, card, 1u, a);
    bed.store.forget();
    check(bed.store.take(1u, a, yes) == nullptr, "forget: nothing old is served");
    check(!bed.add(1u, a, card.done()), "its memory still runs");
    card.now = card.next;
    check(bed.add(1u, a, card.done()), "built anew once it is done");
    launch(bed, card, 1u, a);
}

// ---- recorded picks: every layer step, all 4 cards ----

struct Times {
    std::vector<double> build, fresh, hit, prepare;
    uint64_t            steps = 0u, hits = 0u, wrong = 0u, joint = 0u, layers = 0u;
};

double med(std::vector<double> v, double q = 0.5) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * double(v.size() - 1u))];
}

double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

// A fresh compile's way to the card: streamed into a ring of the live size.
void to_ring(const Images& i) {
    static uint8_t* const ring = static_cast<uint8_t*>(std::aligned_alloc(4096u, 64u << 20u));
    static size_t         at   = 0u;
    if (at + i.tpc_img.size() + i.mme_img.size() + 8192u > (64u << 20u)) at = 0u;
    for (const auto* v : {&i.tpc_img, &i.mme_img}) {
        for (size_t o = 0u; o + 64u <= v->size(); o += 64u) {
#if defined(__AVX512F__)
            _mm512_stream_si512(reinterpret_cast<__m512i*>(ring + at + o), _mm512_loadu_si512(v->data() + o));
#else
            std::memcpy(ring + at + o, v->data() + o, 64u);
#endif
        }
        at += (v->size() + 255u) & ~size_t(255u);
    }
#if defined(__SSE2__)
    _mm_sfence();
#endif
}

// One card of the replay: a chain is done one launch after it, as the route wait of the next layer proves in live.
struct Rank {
    Bed      bed{1024u};
    FakeCard card;
};

bool card_step(const std::vector<uint32_t>& counts, const std::vector<uint8_t>& res, uint32_t layer, uint32_t rows,
               Rank& rk, Times& t) {
    static ex::SlotPlanScratch sc;
    static Ops                 ops;
    static Images              fresh;
    ex::SlotPlan               p    = plan_of(counts);
    const uint32_t             head = live_head(p.active_experts);
    if (head == 0u) return true;
    ex::order_resident_last(p, res.data(), static_cast<uint32_t>(res.size()), 0u, sc);
    const uint32_t gather = ex::stage1_gather_class(p.total_packed_rows, 64u);
    const uint64_t key = ex::stage1_shape_key({&p, head, res.data(), uint32_t(res.size()), gather, 1u, p.groups.size() >= head + 2u});
    std::string err;
    rk.card.now   = rk.card.next;
    const auto t0 = Clock::now();
    build_stage1(ops, p, head, layer, rows, gather);
    const auto  t1  = Clock::now();
    const auto* got = rk.bed.store.take(key, ops, rk.card.done());
    const auto  t2  = Clock::now();
    const bool  ok  = compile(ops, fresh, &err);
    to_ring(fresh);
    const auto t3 = Clock::now();
    ++t.steps;
    t.build.push_back(us(t0, t1));
    t.fresh.push_back(us(t2, t3));
    if (got == nullptr) {
        const auto p0 = Clock::now();
        rk.bed.add(key, ops, rk.card.done());
        t.prepare.push_back(us(p0, Clock::now()));
        return false;
    }
    t.hit.push_back(us(t1, t2));
    ++t.hits;
    t.wrong += (ok && rk.bed.store.taken_equals(fresh)) ? 0u : 1u;
    rk.bed.store.launched(rk.card.launch());
    return true;
}

void replay(const Picks& p, uint32_t rows, const std::vector<int>& longs) {
    const uint32_t                   n_local = p.experts / kWorld;
    std::vector<Rank>                ranks(kWorld);
    std::vector<std::vector<LivePair>> pairs(p.dump_rows.size(), std::vector<LivePair>(kWorld));
    std::mt19937 rng(rows * 977u);
    Times        t;
    for (uint32_t l = 0u; l < 6000u; ++l) {
        if (l == 3000u) { const uint64_t w = t.wrong; t = Times{}; t.wrong = w; }
        const int                  d   = longs[rng() % longs.size()];
        const std::vector<int32_t> ids = step_ids(p, Sampler::kLayers, d, rows, rng);
        bool                       hit = true;
        for (uint32_t r = 0u; r < kWorld; ++r) {
            const std::vector<uint32_t> counts = card_counts(ids, r, n_local);
            LivePair&                   lp     = pairs[size_t(d)][r];
            lp.note(counts);
            hit = card_step(counts, lp.res, l % kLayers, rows, ranks[r], t) && hit;
        }
        ++t.layers;
        t.joint += hit ? 1u : 0u;
    }
    cc::StageStoreStats all{};
    size_t              mib = 0u;
    for (Rank& r : ranks) {
        all.refused += r.bed.store.stats().refused;
        all.busy += r.bed.store.stats().busy;
        all.no_room += r.bed.store.stats().no_room;
        mib = std::max(mib, r.bed.used_mib());
    }
    check(t.hits > 0u && t.wrong == 0u && all.refused == 0u && all.busy == 0u && all.no_room == 0u,
          "recorded picks, rows " + std::to_string(rows) + ": every image in place is the compiled one, wrong " +
              std::to_string(t.wrong) + ", refused " + std::to_string(all.refused));
    std::printf("[info] rows=%u: hits %llu of %llu card steps, all 4 cards %.1f%%, wrong %llu, %zu MiB | us median "
                "(p90): list %.1f (%.1f), compile+stream %.1f (%.1f), hit in place %.1f (%.1f), saved %.1f, prepare %.1f\n",
                rows, (unsigned long long)t.hits, (unsigned long long)t.steps, 100.0 * double(t.joint) / double(t.layers),
                (unsigned long long)t.wrong, mib, med(t.build), med(t.build, 0.9), med(t.fresh), med(t.fresh, 0.9),
                med(t.hit), med(t.hit, 0.9), med(t.fresh) - med(t.hit), med(t.prepare));
}

void test_recorded_picks() {
    const char* path = std::getenv("BANZ_STAGE1_PICKS");
    if (path == nullptr || path[0] == '\0') return;
    Picks p;
    if (!read_picks(path, p)) return check(false, std::string("BANZ_STAGE1_PICKS unreadable: ") + path);
    std::vector<int> longs;
    for (size_t d = 0u; d < p.dump_rows.size(); ++d) {
        if (p.dump_rows[d] >= kLongDump) longs.push_back(static_cast<int>(d));
    }
    const char* only = std::getenv("BANZ_STAGE1_ROWS");  // one row count, so that several can run side by side
    for (uint32_t rows : {16u, 24u, 48u, 72u, 96u}) {
        if (only == nullptr || static_cast<uint32_t>(std::atoi(only)) == rows) replay(p, rows, longs);
    }
}

}  // namespace

int main() {
    test_in_place_is_compiled();
    test_reuse_rule();
    test_cap();
    test_memory_full();
    test_refused_and_forget();
    test_recorded_picks();
    std::printf("test_core_stage_store: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
