// SPDX-License-Identifier: Apache-2.0
// The two kernel expert router of 24 engines (kernels/tpc/core_moe_route_24tpc_part1.c and _part2.c) and the direct decode
// step under few doorbells (tools/banz_dsv41_multistep.hpp LiveLane), with no card. First argument:
//   router              both kernels as host code behind the live classes (OncardRoute on Route24Card): every table word
//                       for word against the host's router and against the contract's reference, races and bounds watched
//   elfs <dir>          the compiled kernels pass the engine's loader, each under the 64 KB a TPC launch may have
//   sim <lib> <dir> <shard> <of>   the compiled kernels in the vendor's TPC simulator, the same comparison
//   flat | failures | switch   the real step engine on a made up compute queue and NIC: the lane's step against the plain
//                       one, what a failure leaves, and what the switch as set does
#include "banz/core/direct/step_hooks.hpp"
#include "banz/core/exchange_ksob.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"
#include "banz_dsv41_experts.hpp"
#include "banz_dsv41_multistep.hpp"
#include "moe_route_bucket_reference.hpp"
#include "tpcsim.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

namespace {

namespace dd = banz::dsv41;
namespace fl = banz::dsv41::multistep;
namespace ex = banz::core::experts;
namespace ch = banz::core::chain;

int g_checks = 0, g_fails = 0;
bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return ok;
}

// ---- Both kernels as host code: 64 lanes in arrays, every word watched ----

constexpr uint64_t kBase = 0x1000000ULL, kScratch = 0x90000000ULL;
constexpr size_t   kWords = 1u << 20u, kTables = 3u * (kWords / 4u);

namespace kern {

struct Words {
    std::vector<uint32_t> w = std::vector<uint32_t>(kWords, 0xDABACAFEu), wrote = std::vector<uint32_t>(kWords, 0u),
                          read = std::vector<uint32_t>(kWords, 0u);
    uint32_t    stage = 0u;
    int         member = 0;
    std::string fault;  // the first word read or written against the rules of a stage
};
Words* g_words = nullptr;

using int5 = std::array<int, 5>;
struct int64 {
    int a[64];
    int64(int n = 0) { std::fill_n(a, 64, n); }
};
template <class F>
int64 lanes(F&& f) {
    int64 z;
    for (int i = 0; i < 64; ++i) z.a[i] = f(i);
    return z;
}
inline int   wrap(uint32_t v) { return static_cast<int>(v); }
inline int64 operator+(const int64& a, const int64& b) { return lanes([&](int i) { return wrap(uint32_t(a.a[i]) + uint32_t(b.a[i])); }); }
inline int64 operator-(const int64& a, const int64& b) { return lanes([&](int i) { return wrap(uint32_t(a.a[i]) - uint32_t(b.a[i])); }); }
inline int64 operator&(const int64& a, const int64& b) { return lanes([&](int i) { return a.a[i] & b.a[i]; }); }
inline int64 operator|(const int64& a, const int64& b) { return lanes([&](int i) { return a.a[i] | b.a[i]; }); }
inline int64 shifted_up(const int64& a, int n) { return lanes([&](int i) { return wrap(uint32_t(a.a[i]) << n); }); }
inline int64 shifted_down(const int64& a, int n) { return lanes([&](int i) { return a.a[i] >> n; }); }
inline int64 pick_equal(const int64& a, const int64& b, const int64& c, const int64& d) { return lanes([&](int i) { return a.a[i] == b.a[i] ? c.a[i] : d.a[i]; }); }
inline int64 pick_above(const int64& a, const int64& b, const int64& c, const int64& d) { return lanes([&](int i) { return a.a[i] > b.a[i] ? c.a[i] : d.a[i]; }); }
inline int64 permute(const int64& x, int bit) { return lanes([&](int i) { return x.a[i ^ bit]; }); }

// One tensor of the launch: a word outside it, one written twice in a stage or read behind a write is a fault.
struct Tensor {
    size_t first = 0u;
    int    width = 0, height = 0;

    size_t at(int x, int y) const {
        if (x >= 0 && y >= 0 && x < width && y < height) return first + size_t(y) * size_t(width) + size_t(x);
        if (g_words->fault.empty()) g_words->fault = "a word outside its tensor";
        return kWords - 1u;
    }
    uint32_t mine() const { return g_words->stage * 32u + uint32_t(g_words->member); }
    static void note(const char* what) { if (g_words->fault.empty()) g_words->fault = what; }
    int load(int x, int y) const {
        const size_t i = at(x, y);
        if (g_words->wrote[i] / 32u == g_words->stage) note("a word read in the stage that wrote it");
        uint32_t& r = g_words->read[i];
        r           = r / 32u == g_words->stage && r != mine() ? g_words->stage * 32u + 31u : mine();
        return wrap(g_words->w[i]);
    }
    void store(int x, int y, int v) const {
        const size_t i = at(x, y);
        if (g_words->wrote[i] / 32u == g_words->stage) note("a word written twice in a stage");
        if (g_words->read[i] / 32u == g_words->stage && g_words->read[i] != mine()) note("a word written while another member reads it");
        g_words->wrote[i] = mine();
        g_words->w[i]     = uint32_t(v);
    }
    int64 load_lanes(int x, int y) const { return lanes([&](int i) { return x + i < width || width >= 64 ? load(x + i, y) : 0; }); }
    void  store_lanes(int x, int y, const int64& v, int n) const { for (int i = 0; i < n; ++i) store(x + i, y, v.a[i]); }
};
using tensor = const Tensor*;
const int64  kLane = lanes([](int i) { return i; });
unsigned int get_dim_size(tensor t, int d) { return static_cast<unsigned int>(d == 0 ? t->width : t->height); }
int5         get_index_space_offset() { return {g_words->member, 0, 0, 0, 0}; }
int5         get_index_space_size() { return {1, 1, 1, 1, 1}; }
void         cache_flush(int) {}

}  // namespace kern

#define BANZ_ROUTE24_HOST_SIM
#define LOOP
#define UNROLL_PICKS
#define LOCAL
#define LD(t, x, y) (t)->load((x), (y))
#define ST(t, x, y, v) (t)->store((x), (y), (v))
#define VLD(t, x, y) (t)->load_lanes((x), (y))
#define VST(t, x, y, v) (t)->store_lanes((x), (y), (v), 64)
#define PUT_N(t, x, y, n, v) (t)->store_lanes((x), (y), (v), (n))
#define LANES kLane
#define EQ(a, b, c, d) pick_equal((a), (b), (c), (d))
#define GT(a, b, c, d) pick_above((a), (b), (c), (d))
#define MINV(a, b) pick_above((a), (b), (b), (a))
#define SHL(a, n) shifted_up((a), (n))
#define SHR(a, n) shifted_down((a), (n))
#define ADD_MOD(a, b) ((a) + (b))
#define ROUTE24_ENTRY entry
namespace part1 {
using namespace kern;
#include "../../kernels/tpc/core_moe_route_24tpc_part1.c"
void spoil() { std::fill_n(count_v, 6, int64(777)), std::fill_n(before_v, 6, int64(888)); }
}  // namespace part1
#undef BANZ_CORE_MOE_ROUTE_24TPC_H
namespace part2 {
using namespace kern;
#include "../../kernels/tpc/core_moe_route_24tpc_part2.c"
void spoil() { std::fill_n(cursor, 384, 123456), std::fill_n(seen, 12, ~0u); }
}  // namespace part2
#undef LOOP
#undef LD
#undef ST
#undef EQ
#undef GT
#undef LOCAL
#undef LANES

constexpr uint64_t kPart1 = 0x71000u, kPart2 = 0x72000u;

uint64_t va_of(const ::ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

// One stage as host code: its 24 members in any order, their local memory left over from other work.
void run_as_host_code(kern::Words& words, const ::ge::TpcLaunchParams& p, std::mt19937& rng) {
    std::array<kern::Tensor, 9> t;
    for (size_t i = 0u; i < 9u; ++i) t[i] = {size_t((va_of(p.tensors[i]) - kBase) / 4u), int(p.tensors[i].dim_0_size), int(p.tensors[i].dim_1_size)};
    std::array<int, 9> s{};
    for (size_t i = 0u; i < 9u; ++i) s[i] = static_cast<int>(p.srfs[i]);
    std::array<int, 24> order{};
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    kern::g_words = &words;
    ++words.stage;
    const bool first = p.kernel_text_hbm_va == kPart1;
    for (const int member : order) {
        words.member = member;
        first ? part1::spoil() : part2::spoil();
        (first ? part1::entry : part2::entry)(&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7], &t[8], s[0], s[1], s[2], s[3], s[4],
                                              s[5], s[6], s[7], s[8]);
    }
}

// The compiled kernels in the vendor's simulator, over the same memory.
struct TpcSimulator {
    tsim::Api            api;
    std::vector<uint8_t> text1, text2;
    TpcSimulator(const char* lib, const std::string& dir) {
        api.load(lib);
        text1 = tsim::elf_text(dir + "/" + ex::kRoute24CountFile), text2 = tsim::elf_text(dir + "/" + ex::kRoute24PackFile);
    }
    void run(kern::Words& words, const ::ge::TpcLaunchParams& p) const {
        tsim::Memory mem;
        mem.next_va = kBase;
        mem.add(kWords * 4u, true, 0u);
        std::memcpy(mem.regions[0].data(), words.w.data(), kWords * 4u);
        tsim::Launch l;
        for (const auto& t : p.tensors) {
            tsim::Tensor s{};
            s.region = 0, s.dt = tsim::Dt::I32, s.rank = 2u, s.size = {t.dim_0_size, t.dim_1_size, 1u, 1u, 1u}, s.offset = va_of(t) - kBase;
            check((t.tensor_config & 15u) == uint32_t(tsim::Dt::I32), "every table goes in as i32");
            l.tensors.push_back(s);
        }
        l.srfs = p.srfs, l.grid = {24u, 1u, 1u, 1u, 1u};
        tsim::run_grid(api, mem, p.kernel_text_hbm_va == kPart1 ? text1 : text2, l, 24u);
        if (!mem.violations.empty() && words.fault.empty()) words.fault = mem.violations.front();
        if (!mem.regions[0].guards_ok() && words.fault.empty()) words.fault = "a write past the memory";
        std::memcpy(words.w.data(), mem.regions[0].data(), kWords * 4u);
    }
};

// ---- A card of host memory that runs the chain of the pair ----

struct RouteCard {
    kern::Words           words;
    std::vector<uint32_t> host = std::vector<uint32_t>(1u << 17u);
    std::mt19937          rng{310024u};
    const TpcSimulator*   simulator = nullptr;
    uint64_t              next = kBase + kTables * 4u, words_compared = 0u, plan_va = 0u;
    int                   launches = 0, allocs_left = 100, live = 0;
    uint64_t              reference_diffs = 0u;

    uint32_t* at(uint64_t va) { return words.w.data() + (va - kBase) / 4u; }
    bool      is_open() const { return true; }
    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string* err) {
        ::ge::HbmAlloc a{};
        if (allocs_left-- <= 0) return *err = "no memory", a;
        next     = (next + 255u) & ~uint64_t(255u);
        a.dev_va = next, a.bytes = bytes, a.handle = 1u, next += bytes, ++live;
        check(next <= kBase + kWords * 4u, "the made up card holds the tables");
        return a;
    }
    void     free_hbm(::ge::HbmAlloc& a) { --live, a = {}; }
    void*    scratch_host_ptr() { return host.data(); }
    uint64_t scratch_dev_va() const { return kScratch; }
    uint64_t scratch_bytes() const { return host.size() * 4u; }
    bool submit_pdma_async(::ge::SchedPdmaDir dir, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t*, std::string*) {
        const bool up = dir == ::ge::kPdmaHost2Dev;
        std::memcpy(up ? at(dst) : host.data(), up ? host.data() : at(src), bytes);
        return true;
    }
    bool wait_pdma_cg(::ge::SchedPdmaDir, uint64_t, double, std::string*) { return true; }

    static bool chain_ok(const std::vector<::ge::ChainOpSpec>& ops) {
        const uint32_t        bucket = ops.empty() ? 0u : ops[0].tpc.tensors[0].dim_1_size;
        std::vector<uint32_t> want   = {ex::kRoute24Hist, ex::kRoute24Prefix, ex::kRoute24Pack};
        if (bucket < ex::kRoute24SplitRows) want = {ex::kRoute24Fused, ex::kRoute24Pack};
        bool ok = ops.size() == want.size();
        for (size_t i = 0u; ok && i < ops.size(); ++i) {
            const auto& p = ops[i].tpc;
            ok = ops[i].engine_group == ::ge::kScalGroupTpc && p.tensors.size() == 9u && p.srfs.size() == 9u && p.srfs[8] == want[i] &&
                 p.kernel_text_hbm_va == (want[i] == ex::kRoute24Pack ? kPart2 : kPart1) && p.grid_size[0] == 24u && p.box_size[0] == 1u &&
                 ops[i].wait_before == (i == 0u ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc) &&
                 (va_of(p.tensors[8]) & 255u) == 0u;
        }
        return ok;
    }
    bool launch_temp_chain_async(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions&, std::string*, double) {
        ++launches;
        if (!check(chain_ok(ops), "count, add up, pack, each behind the one before")) return false;
        std::vector<uint32_t> want = words.w;
        ::ge::TpcLaunchParams one  = ops[0].tpc;
        one.tensors.resize(8u), one.srfs.resize(8u);
        route_bucket_reference::run(one, [&](uint64_t va) { return want.data() + (va - kBase) / 4u; });
        for (const auto& op : ops) simulator != nullptr ? simulator->run(words, op.tpc) : run_as_host_code(words, op.tpc, rng);
        plan_va           = va_of(ops[0].tpc.tensors[3]);
        const size_t work = (va_of(ops[0].tpc.tensors[8]) - kBase) / 4u;
        std::copy_n(words.w.begin() + ptrdiff_t(work), ex::kRoute24WorkBytes / 4u, want.begin() + ptrdiff_t(work));
        for (size_t i = 0u; i < kWords; ++i) reference_diffs += want[i] != words.w[i] ? 1u : 0u;
        words_compared += kWords;
        return true;
    }
};

using PairCard = ex::Route24Card<RouteCard>;
using Route    = ex::OncardRoute<PairCard>;
using Take     = Route::Take;

struct Router {
    RouteCard card;
    PairCard  pair;
    Route     route;
    std::string why;
    bool open(uint64_t part1 = kPart1, uint64_t part2 = kPart2) {
        route.ensure(pair.on(card), [&](ch::RouteBucketCode& code, std::string& err) {
            code = {part1, 1u, false};
            return pair.open(code, {part2, 2u, false}, err) || (why = err, false);
        });
        return route.ready();
    }
};

// ---- One layer's picks, and what the host's router makes of them ----

enum class Kind : uint32_t { balanced, ties, all_empty, hot, any, one_expert, one_expert_deep, bad_ids, weight_bits, kinds };
const char* name_of(Kind k) {
    static const char* const names[] = {"balanced", "ties", "all empty", "hot", "any", "one expert", "one expert deep", "bad ids", "weight bits"};
    return names[size_t(k)];
}

struct Layer {
    ch::RouteBucketAsk    a;
    std::vector<int32_t>  ids;
    std::vector<uint32_t> weights;

    Layer(uint32_t bucket, uint32_t rows, uint32_t rank, uint32_t world, uint32_t heights, Kind kind, std::mt19937& rng) {
        a.bucket_rows = bucket, a.rows = rows, a.top_k = 6u, a.n_local = 384u / world, a.rank = rank, a.world = world, a.heights = heights;
        static constexpr uint32_t special[] = {0x7FC12345u, 0xFF800000u, 0x7F800000u, 0x80000000u, 0u, 1u, 0xFFAABBCCu};
        for (uint32_t i = 0u; i < bucket * 6u; ++i) {
            uint32_t id = (i * 137u + 7u) % 384u, w = rng() & 0x3FFFFFFFu;
            switch (kind) {
                case Kind::balanced: w = 0x3E000000u; break;
                case Kind::ties: id = i % 6u, w = 0x3F800000u; break;
                case Kind::all_empty: id = (i & 1u) != 0u ? 0xFFFFFFFFu : world == 1u ? 384u : rank ^ 1u; break;
                case Kind::hot: id = rng() % 10u != 0u ? rank : rng() % 384u; break;
                case Kind::any: id = rng() % 384u, w = i % 13u < 7u ? special[i % 13u] : w; break;
                case Kind::one_expert: id = rank; break;
                case Kind::one_expert_deep: id = rank + world * (i % 7u == 0u ? 5u : 2u), w = 0x80000000u; break;
                case Kind::bad_ids: id = i % 7u == 0u ? 0x80000000u : i % 5u == 0u ? 384u + rng() % 26u : rng() % 384u; break;
                default: id = rng() % 4u != 0u ? rng() % 384u : rank, w = rng() & 0x807FFFFFu; break;
            }
            ids.push_back(static_cast<int32_t>(id)), weights.push_back(w);
        }
    }
    void place(uint32_t cap) {
        a.cap       = cap;
        uint64_t va = kBase;
        for (uint64_t* t : {&a.ids_va, &a.w_va, &a.row_va}) *t = va, va += uint64_t(a.bucket_rows) * 24u;
        for (uint64_t* t : {&a.tok_va, &a.rw_va, &a.exp_va}) *t = va, va += uint64_t(cap) * 4u;
        check(va <= kBase + kTables * 4u, "the made up card holds the layer");
    }
    void write(RouteCard& c) const {
        std::memcpy(c.at(a.ids_va), ids.data(), ids.size() * 4u);
        std::memcpy(c.at(a.w_va), weights.data(), weights.size() * 4u);
    }
};

// The live host path: collect, plan, scatter (core/experts/tight_m_plan.hpp).
struct HostTables {
    ex::TightMPackPlan    plan;
    std::vector<uint32_t> counts, rw;
    std::vector<int32_t>  offsets, tok, exp, slot;

    HostTables(const Layer& l, uint32_t cap) : counts(l.a.n_local, 0u), offsets(l.a.n_local, -1), slot(l.ids.size(), -1) {
        std::vector<ex::TightMRoutedItem> items(size_t(l.a.rows) * 6u);
        std::vector<float>                w(l.weights.size());
        std::memcpy(w.data(), l.weights.data(), w.size() * 4u);
        const uint32_t n = ex::collect_tight_m_routed_into(l.ids.data(), w.data(), l.a.rows, 6u, l.a.rank, l.a.world, l.a.n_local,
                                                           counts.data(), items.data());
        check(ex::build_tight_m_plan(l.a.n_local, cap, uint8_t(l.a.heights), counts.data(), plan, l.a.n_local), "the host plans the layer");
        for (const auto& g : plan.groups) offsets[g.local_e] = static_cast<int32_t>(g.row_off);
        std::vector<uint32_t> cursor;
        std::vector<float>    packed(plan.total_packed_rows);
        tok.resize(packed.size()), exp.resize(packed.size()), rw.resize(packed.size());
        ex::scatter_tight_m_tokens_span(plan, l.a.n_local, items.data(), n, cursor, tok.data(), packed.data(), slot.data(), slot.size(),
                                        /*clear_slot_row=*/true, exp.data(), l.a.n_local);
        if (!packed.empty()) std::memcpy(rw.data(), packed.data(), packed.size() * 4u);
    }
};

struct Diffs {
    std::map<std::string, uint64_t> of;
    template <class T>
    void add(const char* table, const uint32_t* card, const std::vector<T>& host) {
        uint64_t& n = of[table];
        for (size_t i = 0u; i < host.size(); ++i) n += card[i] != static_cast<uint32_t>(host[i]) ? 1u : 0u;
    }
    uint64_t total() const {
        return std::accumulate(of.begin(), of.end(), uint64_t(0u), [](uint64_t n, const auto& kv) { return n + kv.second; });
    }
};

struct RouterTally {
    Diffs    diffs;
    uint64_t cases = 0u, over_cap = 0u, words = 0u, reference_diffs = 0u;
};

// One layer through the live classes with tables that hold exactly its rows, then with one row less.
void route_layer(Router& r, const Layer& picks, bool also_over, RouterTally& tally) {
    const auto&       a = picks.a;
    const std::string at = "rows " + std::to_string(a.rows) + "/" + std::to_string(a.bucket_rows) + " world " + std::to_string(a.world) +
                           " rank " + std::to_string(a.rank) + " heights " + std::to_string(a.heights) + ": ";
    const HostTables   host(picks, 1u << 18u);
    const uint32_t     total = host.plan.total_packed_rows;
    const auto         go = [&](uint32_t cap, std::vector<uint32_t>& counts, ex::TightMPackPlan& plan) {
        Layer l = picks;
        l.place(cap);
        l.write(r.card);
        r.card.words.fault.clear();
        std::string err;
        const bool sent = r.route.launch(r.pair.on(r.card), 3, l.a, {});
        const Take got  = sent ? r.route.take(r.pair.on(r.card), 3, counts.data(), plan, &err) : Take::kFailed;
        check(r.card.words.fault.empty(), at + r.card.words.fault);
        check(sent && err.empty(), at + "the pair took the launch " + err);
        return std::make_pair(got, l.a);
    };
    std::vector<uint32_t> counts(a.n_local, 0u);
    ex::TightMPackPlan    plan;
    const auto [got, placed] = go(std::max(total, 1u), counts, plan);
    if (!check(got == Take::kCard, at + "the card's tables stand")) return;
    RouteCard&      c    = r.card;
    const uint32_t  line = ch::route_bucket_line(a.n_local);
    const uint32_t* offs = c.at(c.plan_va) + size_t(ch::kRouteRowOff) * line;
    Diffs& d = tally.diffs;
    d.add("ids", c.at(placed.ids_va), picks.ids), d.add("weights", c.at(placed.w_va), picks.weights);
    d.add("counts", counts.data(), host.counts), d.add("offsets", offs, host.offsets), d.add("slot_row", c.at(placed.row_va), host.slot);
    d.add("bkt_tok", c.at(placed.tok_va), host.tok), d.add("bkt_exp", c.at(placed.exp_va), host.exp), d.add("bkt_w", c.at(placed.rw_va), host.rw);
    check(plan.total_packed_rows == total, at + "the plan the host goes on with");
    ++tally.cases;
    if (!also_over || total < 2u) return;
    check(go(total - 1u, counts, plan).first == Take::kHost && r.route.head().status == ch::kRouteOverCap && r.route.ready(),
          at + "one row too many: the host places the layer, the pair stays in use");
    ++tally.over_cap;
}

constexpr uint32_t kBuckets[] = {12u, 16u, 24u, 32u, 48u, 64u, 96u};

void say(const RouterTally& t, const char* how) {
    std::printf("router %s: cases=%llu over_cap=%llu reference_words=%llu reference_diffs=%llu host_diffs=%llu (", how,
                static_cast<unsigned long long>(t.cases), static_cast<unsigned long long>(t.over_cap),
                static_cast<unsigned long long>(t.words), static_cast<unsigned long long>(t.reference_diffs),
                static_cast<unsigned long long>(t.diffs.total()));
    for (const auto& [table, n] : t.diffs.of) std::printf(" %s=%llu", table.c_str(), static_cast<unsigned long long>(n));
    std::printf(" )\n");
    check(t.diffs.total() == 0u && t.reference_diffs == 0u && t.diffs.of.size() == 8u, "no table differs in any bit");
}

void test_router() {
    static constexpr uint32_t heights[] = {ex::kTightMAllMask, ex::kTightMNoM4Mask, 0x01u, 0x15u, 0x40u, 0x2Au, 0x06u};
    RouterTally  tally;
    std::mt19937 rng(14u);
    uint32_t     turn = 0u;
    for (const uint32_t bucket : kBuckets) {
        for (uint32_t card = 0u; card < 5u; ++card) {  // the four cards of an expert split, then one card with every expert
            const uint32_t world = card < 4u ? 4u : 1u, rank = card < 4u ? card : 0u;
            Router         r;
            if (!check(r.open(), "the pair opens")) return;
            for (uint32_t kind = 0u; kind < uint32_t(Kind::kinds); ++kind) {
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t rows = k == 0u ? bucket : bucket - 1u - rng() % 3u;
                    const int      had  = g_fails;
                    route_layer(r, Layer(bucket, rows, rank, world, heights[turn++ % 7u], Kind(kind), rng), true, tally);
                    if (g_fails != had) std::fprintf(stderr, "  in the layer above: %s\n", name_of(Kind(kind)));
                }
            }
            tally.words += r.card.words_compared, tally.reference_diffs += r.card.reference_diffs;
            r.route.clear(r.pair.on(r.card)), r.pair.close();
            check(r.card.live == 0, "all its memory goes back");
        }
    }
    say(tally, "host code");
}

void test_router_refusals() {
    std::mt19937 rng(5u);
    const auto   refused = [&](const char* what, Layer l) {
        Router r;
        check(r.open(), "the pair opens");
        l.place(4096u), l.write(r.card);
        check(!r.route.launch(r.pair.on(r.card), 0, l.a, {}) && r.card.launches == 0 && !r.route.pending(0),
              std::string("the host places the layer: ") + what);
    };
    Layer good(24u, 24u, 1u, 4u, ex::kTightMAllMask, Kind::any, rng), other = good;
    other.a.top_k = 5u, refused("five picks a row", other);
    other = good, other.a.n_local = 48u, other.a.world = 8u, refused("eight cards", other);
    other = good, other.a.rows = 25u, refused("more rows than the bucket", other);

    const auto closed = [](const char* what, int allocs, uint64_t part1, uint64_t part2) {
        Router r;
        r.card.allocs_left = allocs;
        check(!r.open(part1, part2) && r.card.launches == 0, std::string("not opened: ") + what);
        r.route.clear(r.pair.on(r.card)), r.pair.close();
        check(r.card.live == 0, std::string("nothing kept: ") + what);
    };
    closed("no memory between the kernels", 0, kPart1, kPart2);
    closed("no memory for the tables", 1, kPart1, kPart2);
    closed("no first kernel", 9, 0u, kPart2);
    closed("no second kernel", 9, kPart1, 0u);
}

void test_elfs(const std::string& dir) {
    for (const char* file : {ex::kRoute24CountFile, ex::kRoute24PackFile}) {
        const auto image = ::ge::load_tpc_elf_text(dir + "/" + file, file, /*reject_rodata=*/true);
        if (!check(image.has_value(), std::string(file) + " passes the engine's loader")) continue;
        std::printf("elf %s: text=%u B of %u\n", file, image->raw_size, ::ge::kTpcMaxTextBytes);
        check(image->raw_size < ::ge::kTpcMaxTextBytes && image->raw_size <= 56u * 1024u, std::string(file) + " is small enough");
        check(image->rodata_size == 0u && !image->small_vlm, std::string(file) + " has no tables of its own");
    }
}

void test_simulator(const char* lib, const std::string& dir, uint32_t shard, uint32_t of) {
    const TpcSimulator sim(lib, dir);
    RouterTally        tally;
    uint32_t           turn = 0u;
    for (const uint32_t bucket : kBuckets) {
        for (const uint32_t world : {4u, 1u}) {
            for (const Kind kind : {Kind::any, Kind::one_expert_deep, Kind::ties, Kind::all_empty}) {
                if (turn++ % of != shard) continue;
                std::mt19937 rng(turn);
                Router       r;
                r.card.simulator = &sim;
                if (!check(r.open(), "the pair opens")) return;
                route_layer(r, Layer(bucket, bucket - turn % 3u, world == 4u ? turn % 4u : 0u, world, ex::kTightMAllMask, kind, rng),
                            kind == Kind::any, tally);
                tally.words += r.card.words_compared, tally.reference_diffs += r.card.reference_diffs;
            }
        }
    }
    say(tally, "compiled kernels");
}

// ---- A made up compute queue and NIC under the real step engine ----

constexpr uint64_t kSram = 0x1000FFFFFD000000ULL, kHbm = 0x1001600140000000ULL;
constexpr uint32_t kRows = 6u, kCredits = 61u;
constexpr uint64_t kSumTag = 0x5000ULL, kHookTag = 0x7000ULL;

uint64_t digest(uint64_t h, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (; n >= 8u; n -= 8u, b += 8u) {
        uint64_t v;
        std::memcpy(&v, b, 8u);
        h = (h ^ v) * 1099511628211ULL;
        h ^= h >> 29u;
    }
    for (; n > 0u; --n, ++b) h = (h ^ *b) * 1099511628211ULL;
    return h;
}

// Chains run in the order they were rung, each with the image it has at that moment, and only a wait (the host's, or the
// NIC's for room) lets them run. Has the calls of DirectScalCard the lane makes.
struct Queue {
    std::function<uint64_t(const ge::PreparedChain&)> image_of;
    uint64_t                 target = 1000u, done = 1000u;
    std::vector<uint64_t>    ran;     // what the card saw: images, hook marks, the sums launched on their own
    std::vector<uint64_t>    bells;   // chains behind each doorbell
    int                      fail_batch = -1, batches = 0, waits = 0;
    bool                     fail_wait = false, async = true;
    uint64_t                 epoch = 1u;  // moves with every kernel loaded; a hook chain made before is refused

    void bell(uint64_t chains) { target += chains, bells.push_back(chains); }
    bool refused(const ge::PreparedChain& c, std::string* err) const {
        return c.kernel_epoch != 0u && c.kernel_epoch != epoch && (*err = "a chain of an older kernel epoch", true);
    }
    bool launch_chain_async(const ge::PreparedChain& c, std::string* err) {
        return !refused(c, err) && (ran.push_back(image_of(c)), bell(1u), true);
    }
    bool launch_chains_batch_async(const ge::PreparedChain* const* c, size_t n, std::string* err) {
        if (batches++ == fail_batch) return *err = "submit refused", false;
        for (size_t i = 0u; i < n; ++i) if (refused(*c[i], err)) return false;
        for (size_t i = 0u; i < n; ++i) ran.push_back(image_of(*c[i]));
        return bell(n), true;
    }
    uint64_t compute_cg_target() const { return target; }
    uint64_t last_async_chain_target() const { return target; }
    bool     has_async_chain() const { return async; }
    bool     wait_chain(std::string* err, double) {
        ++waits;
        if (fail_wait) return (err != nullptr ? void(*err = "the card did not answer") : void()), false;
        return done = target, true;
    }
};

// The exchange: 128 receive banks, and a doorbell FIFO that takes kCredits sends and gives one back once its chain ran.
struct Nic {
    using Small                   = banz::dsv41::Dsv41KsobAllReduce;
    using KsobInChainHardwareSpec = Small::KsobInChainHardwareSpec;
    using KsobInChainArSlotPatch  = Small::KsobInChainArSlotPatch;

    Queue*                   queue = nullptr;
    KsobInChainHardwareSpec  spec{};
    std::vector<uint64_t>    held;      // the target of every send in the FIFO; 0: its chain is not launched yet
    std::vector<uint64_t>    targets;   // every commit, from the queue's start
    std::vector<std::string> aborts;
    uint32_t                 calls = 0u, most = 0u;
    std::array<uint32_t, 3>  producer{};
    bool                     stuck = false;

    void start(Queue& q) {
        queue = &q;
        dd::ksob_detail::KsobSmallRingSobLayout sobs{};
        check(dd::ksob_detail::validate_and_plan_small_ring128_sobs(1u, 2048u, 512u, sobs) && sobs.valid, "the ring's sync objects");
        spec.rank = 0u, spec.world_size = 4u, spec.sm_dcore = 1u, spec.provisioned_links = 1u, spec.single_link_bytes = 65536u;
        spec.small_ring128_ready = spec.tx_sync_cfg = spec.has_rwq = true;
        spec.num_endpoints = 3u, spec.min_fifo_usable_credits = kCredits, spec.small_rx_peer_stride_bytes = 65536u;
        for (uint32_t b = 0u; b < 128u; ++b) spec.small_sob_id[b] = sobs.sob_id[b], spec.small_sob_lbw64[b] = sobs.sob_lbw64[b];
        for (uint32_t i = 0u; i < 3u; ++i) {
            const auto links = banz::hls2_scaleup_links(0u, i + 1u);
            uint32_t   low = 0u;
            uint8_t    module = 0xFFu;
            check(links[0].valid() && banz::inchain_roce::derive_and_validate_db_fifo_lbw(0u, links[0].local_nic, 1u, 0u,
                      banz::inchain_roce::kNodeBModuleMask, true, 0ULL, spec.ep_db_fifo_lbw64[i], low, module), "the NIC's doorbells");
            spec.ep_db_dw1[i] = (uint32_t(links[0].local_nic) << 24u) | (1000u + i);
        }
        spec.bf16_reduce_kernel.text_alloc.dev_va = kHbm + 0x00990000ULL, spec.bf16_reduce_kernel.text_alloc.bytes = 4096u;
        spec.bf16_reduce_kernel.raw_size = 4096u, spec.bf16_reduce_kernel.code_hash = 0xBEEFCAFE12345678ULL;
    }
    void take_back() { std::erase_if(held, [&](uint64_t t) { return t != 0u && t <= queue->done; }); }

    bool export_inchain_hw_spec(KsobInChainHardwareSpec& out) const { return out = spec, true; }
    bool prepare_inchain_ar_batch(const uint64_t* src, const uint64_t*, uint32_t n, size_t, bool, std::vector<KsobInChainArSlotPatch>& out,
                                  std::string* err) {
        if (held.size() + n > kCredits) queue->done = queue->target, take_back();  // the host waits until what was rung ran
        if (held.size() + n > kCredits) return stuck = true, *err = "the NIC never gives its room back", false;
        out.assign(n, {});
        for (uint32_t k = 0u; k < n; ++k) {
            auto&          p    = out[k];
            const uint32_t bank = calls++ & 127u;
            p.bank = bank, p.rx_sob_id = spec.small_sob_id[bank], p.rx_sob_lbw64 = spec.small_sob_lbw64[bank];
            p.num_doorbells = 3u, p.wait_target = 6u;
            for (uint32_t i = 0u; i < 3u; ++i) p.dw0[i] = producer[i] = (producer[i] + 1u) & 1023u;
            for (uint32_t r = 0u; r < 4u; ++r) p.rank_rx_va[r] = r == 0u ? src[k] : kHbm + 0x05000000ULL + (uint64_t(bank) * 3u + r - 1u) * 65536u;
            held.push_back(0u);
        }
        most = std::max(most, uint32_t(held.size()));
        return true;
    }
    void record_inchain_ar_batch_target(const std::vector<KsobInChainArSlotPatch>& p, uint64_t target) {
        targets.push_back(target);
        size_t left = p.size();
        for (auto& t : held) if (t == 0u && left > 0u) t = target, --left;
        check(left == 0u, "a commit names sends that were staged");
    }
    void signal_external_abort(const std::string& why) { aborts.push_back(why); }
    // A sum the exchange launches itself, past whoever holds chains back.
    bool allreduce_bf16(uint64_t, uint64_t, size_t values, double, std::string*) { return queue->ran.push_back(kSumTag + values), queue->bell(1u), true; }
    bool precompile_entry(bool, uint64_t, uint64_t, size_t, std::string*) { return true; }
    bool ready() const { return true; }
    bool bf16_wire_ready() const { return true; }
    bool small_ring128_active() const { return true; }
    bool supports_payload(size_t) const { return true; }
    int  ring_telemetry() const { return 0; }
};

// The rank's fields by their names in tools/banz_dsv41_session.hpp, as far as the lane's view carries them.
struct Rank {
    static constexpr int kFeed = 0;
    struct CardSide {
        struct PutSlice {};
        Queue* q = nullptr;
        Queue& dev() const { return *q; }
    };
    struct Feed { std::array<std::function<bool()>, 2> hook; };
    CardSide card;
    Feed     feed;
    Nic      roce_ksob;
    fl::LiveLane<Queue, Nic> flat;
    dd::DirectDecodeEngine   direct_decode;
    int cfg = 0, rank = 0, reduce = 0, roce = 0, direct_decode_live = 0, short_mla = 0, dense_fp8 = 0, active_idx = 0, steer_card = 0, tap_sink = 0,
        behind_sink = 0, tap_wb = 0, step_in_dev_va = 0, guests = 0;
};

// ---- The engine's parts: sizes and sync objects of the live shape, made up addresses ----

ge::MmeDescriptorTemplate matrix(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType in, ge::MmeDType out, uint8_t tb = 1u, uint32_t batch = 1u) {
    ge::MmeShapeKey key{};
    key.m = m, key.k = k, key.n = n, key.batch = batch, key.dtype = in, key.out_dtype = out, key.trans_b = tb;
    ge::NativeMmeOptions opts{};
    if (in == ge::MmeDType::FP8_143) opts.fp8_bias_a = opts.fp8_bias_b = 7u;
    auto made = ge::compile_gaudi2_mme_descriptor(key, opts);
    check(made.ok, "a matrix template compiles");
    return std::move(made.tmpl);
}

dd::DirectDecodeMmeBank matrices() {
    constexpr auto F8 = ge::MmeDType::FP8_143, B = ge::MmeDType::BF16, F = ge::MmeDType::FP32;
    constexpr uint32_t R = kRows;
    dd::DirectDecodeMmeBank b{};
    b.qkv_a = matrix(R, 5120u, 1792u, F8, B), b.q_b = matrix(R, 1280u, 8192u, F8, B), b.o_a = matrix(R, 4096u, 1024u, F8, B, 1u, 2u);
    b.o_b = matrix(R, 2048u, 5120u, F8, B), b.shared_up = matrix(R, 5120u, 4608u, F8, B), b.shared_down = matrix(R, 2304u, 5120u, F8, B);
    b.router_bf16 = matrix(R, 5120u, 384u, B, F), b.hc_proj_bf16 = matrix(24u, 20480u, R, B, F);
    b.mla_qk_w256_bf16 = matrix(16u, 512u, 256u, B, B, 1u, R), b.mla_pv_w256_bf16 = matrix(16u, 256u, 512u, B, F, 0u, R);
    b.mla_qk_w512_bf16 = matrix(16u, 512u, 512u, B, B, 1u, R), b.mla_pv_w512_bf16 = matrix(16u, 512u, 512u, B, F, 0u, R);
    b.moe_w13_cap8 = matrix(8u, 5120u, 4608u, F8, B), b.moe_w2_cap8 = matrix(8u, 2304u, 5120u, F8, B);
    return b;
}

struct Addresses {
    uint64_t at;
    void     put(std::initializer_list<uint64_t*> vas, uint64_t step) { for (uint64_t* v : vas) *v = at, at += step; }
    void     kernels(std::initializer_list<dd::DirectDecodeKernelEntry*> ks) {
        for (auto* k : ks) k->hbm_va = k->code_hash = at, k->small_vlm = true, at += 0x10000ULL;
    }
};

dd::DirectDecodeLayerWeights weights_of(uint32_t li) {
    dd::DirectDecodeLayerWeights w{};
    Addresses                    a{kHbm + 0x10000000ULL + uint64_t(li) * 0x00400000ULL};
    a.put({&w.attn_norm_va, &w.q_norm_va, &w.kv_norm_va, &w.attn_sink_va, &w.qkv_a_w_va, &w.qkv_a_s_va, &w.q_b_w_va, &w.q_b_s_va, &w.o_a_w_va,
           &w.o_a_s_va, &w.o_b_w_va, &w.o_b_s_va, &w.ffn_norm_va, &w.gate_weight_va, &w.gate_bias_va, &w.shared_up_w_va, &w.shared_up_s_va,
           &w.shared_down_w_va, &w.shared_down_s_va, &w.hc_attn_fn_va, &w.hc_attn_scale_va, &w.hc_attn_base_va, &w.hc_ffn_fn_va,
           &w.hc_ffn_scale_va, &w.hc_ffn_base_va, &w.fp4_cc13_va, &w.fp4_cs13_va, &w.fp4_cc2_va, &w.fp4_cs2_va, &w.win_kv_base_va,
           &w.comp_kv_base_va}, 0x10000ULL);
    w.local_n_experts = dd::kEp4PingPongLocalExperts, w.fp4_contiguous_w13 = true;
    w.fp4_pk13_va = kHbm + 0x40000000ULL + uint64_t(li) * 0x01000000ULL, w.fp4_st13_va = kHbm + 0x90000000ULL + uint64_t(li) * 0x00100000ULL;
    w.fp4_pk2_va = kHbm + 0xA0000000ULL + uint64_t(li) * 0x01000000ULL, w.fp4_st2_va = kHbm + 0xF0000000ULL + uint64_t(li) * 0x00100000ULL;
    return w;
}

dd::DirectDecodeWorkspaceVas workspace() {
    dd::DirectDecodeWorkspaceVas w{};
    Addresses                    a{kHbm + 0x02000000ULL};
    a.put({&w.x_res_va, &w.hc_raw_mixes_va, &w.hc_ms_va, &w.pre_mix_va, &w.attn_hc_pre_va, &w.attn_hc_post_va, &w.attn_hc_comb_va,
           &w.ffn_hc_post_va, &w.ffn_hc_comb_va, &w.rope_pos_va, &w.row_slots_va, &w.is_image_va, &w.rope_base_tab_va, &w.win_mask_va,
           &w.comp_mask_r1_va, &w.comp_mask_r2_va, &w.ffn_x_fp8_va, &w.ffn_x_scale_va, &w.se_out_hbm_va, &w.se_hs_hbm_va, &w.topk_idx_va,
           &w.topk_w_va, &w.rmw_meta_cap8_va, &w.rmw_w_cap8_va, &w.dev_route_meta_va, &w.comm_acc_f32_va, &w.comm_tx_hbm_va,
           &w.comm_rx_hbm_va, &w.zero_post_va}, 0x100000ULL);
    w.kv_pos_va = w.rope_pos_va, w.rope_yarn_tab_va = w.rope_base_tab_va;
    return w;
}

// SM1's compute sync objects as the live start gives them.
ge::ChainSyncConfig sync_objects() {
    ge::ChainSyncConfig c{};
    c.num_tpc = 24u, c.num_mme = 2u, c.sm_index = 1u;
    c.sm_base_addr = banz::inchain_roce::kG2Dcore0SmObjsBase + banz::inchain_roce::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) c.tpc_sobs[k] = uint16_t(k < 4u ? 2554u + k : 2538u + k);
    for (uint32_t k = 0u; k < 8u; ++k) c.mme_sobs[k] = uint16_t(k < 2u ? 2558u + k : 2534u + k);
    for (uint32_t i = 0u; i < 24u; ++i) c.mon_tpc[i] = uint16_t(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) c.mon_mme[j] = uint16_t(408u + j);
    return c;
}

struct Shape {
    bool taps     = true;   // rank 0 of a run with a drafter: three tapped layers
    bool searched = false;  // the key index is searched: scores, their sum and the pick at every index layer
    bool chained  = true;   // the sums run inside the chains
};

struct Rig {
    Queue       queue;
    Rank        r;
    Shape       shape;
    std::string err;
    std::function<bool(uint32_t, std::string*)>     fault;  // put into the step at each index layer
    std::unordered_map<uint64_t, ge::PreparedChain> hook_chains;
    uint64_t                                        loads_at = 0u;  // the hook whose first build loads a kernel
    uint32_t                                        steps = 0u;

    bool start(const Shape& s, bool lane) {
        shape        = s;
        r.card.q     = &queue;
        queue.image_of = [this](const ge::PreparedChain& c) { return image(c); };
        r.roce_ksob.start(queue);

        dd::DirectDecodeConfig cfg{};
        cfg.enabled = cfg.ep4_pingpong = cfg.async_ordered_hooks = true;
        cfg.max_rows = kRows, cfg.single_chain_ar = s.chained, cfg.single_chain_max_layers = 40u, cfg.drain_before_roce_ar = false;
        dd::DirectDecodeDims dims{};
        dims.moe_tp_sharded = false;
        const auto                                parts = matrices();
        std::vector<dd::DirectDecodeLayerWeights> weights;
        for (uint32_t li = 0u; li < dims.num_layers; ++li) weights.push_back(weights_of(li));
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(kRows, parts);
        const dd::DirectDecodeRoceArFn sum = [this](uint64_t, uint64_t, size_t n, std::string*) { return queue.ran.push_back(kSumTag + n), queue.bell(1u), true; };
        if (!r.direct_decode.init_multi_bucket(cfg, dims, backend(), kernels(), banks, weights, workspace(), sum, {kRows}, 0u, &err)) return false;
        r.flat.wanted = lane;
        r.flat.bind_live(queue, r.roce_ksob, r.direct_decode);
        return check(r.flat.live() == lane, "the lane is bound when asked for") &&
               r.direct_decode.attach_paged_bucket(kRows, attention(dims.num_layers), &err) && attach_experts(parts) && attach_sums();
    }

    bool step(std::string& why) {
        ++steps;
        if (!r.flat.takes(kRows)) return run(r, why);
        return r.flat.step(r, kRows, why, [&](auto& rank) { return run(rank, why); });
    }

private:
    dd::DirectDecodeBackend backend() {
        auto b = dd::DirectDecodeBackend::make_cpu_mock([this](const ge::PreparedChain& c, std::string* e) { return queue.launch_chain_async(c, e); },
                                                        [this](double ms, std::string* e) { return queue.wait_chain(e, ms); });
        b.sram_base = kSram, b.sram_bytes = dd::kDirectDecodeG2TotalSramBytes, b.collective_orders_after_chains = true;
        b.live_kernel_epoch_fn = [this] { return queue.epoch; };
        b.compile_fn = [sync = sync_objects()](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts, ge::CompiledChainImages& out,
                                               std::string* e) { return ge::compile_chain_images(ops, sync, opts, out, e); };
        return b;
    }
    static dd::DirectDecodeKernelBank kernels() {
        dd::DirectDecodeKernelBank k{};
        Addresses                  a{kHbm + 0x00100000ULL};
        a.kernels({&k.hc_fused_fp8, &k.attn_glue_bf16, &k.dq_pcie_send_bf16, &k.mla_pv_oq_bf16, &k.route_rmw_i32, &k.rmw_2op_f8, &k.bf16_to_f8_row,
                   &k.hc_sinkhorn_f32, &k.shared_mid_f8, &k.router_f32, &k.hc_norm_q32, &k.kv_prep_fused_bf16});
        return k;
    }
    static std::vector<dd::DirectDecodePagedAttnLayer> attention(uint32_t layers) {
        std::vector<dd::DirectDecodePagedAttnLayer> all(layers);
        for (uint32_t li = 0u; li < layers; ++li) {
            auto& p = all[li];
            p.split_for_idx = dd::DirectDecodeTopology::is_index_source(li), p.attn_in_va = kHbm + 0x06000000ULL + uint64_t(li) * 0x10000ULL;
            auto& k = p.mla_attn;
            k.kernel_text_hbm_va = kHbm + 0x00700000ULL, k.code_hash = 0x11223344ULL, k.small_vlm = true, k.grid_size[0] = 24u, k.box_size[0] = 1u;
            for (uint32_t t = 0u; t < 11u; ++t) k.tensors.push_back(ge::make_tpc_tensor_2d(kHbm + 0x06600000ULL + uint64_t(t) * 0x10000ULL, ge::kTpcDtBf16, 512u, 96u));
            k.srfs = {kRows, 16u, 128u, 512u, 0u};
        }
        return all;
    }
    bool attach_experts(const dd::DirectDecodeMmeBank& parts) {
        dd::DirectDecodeEp4PingPongBinding b{};
        Addresses                          a{kHbm + 0x00800000ULL};
        a.kernels({&b.kernels.pack_qman, &b.kernels.deq_batched_f8, &b.kernels.sram_swiglu_f8, &b.kernels.mme_reduce_f8});
        const uint32_t slots = dd::kEp4PingPongDefaultKSram;
        b.ws = dd::Ep4PingPongWorkspaceLayout::compute(slots).bind(kHbm + 0x08000000ULL, /*with_tok_active=*/true, kHbm + 0x01000000ULL);
        return dd::Ep4PingPongSramLayout::build(kSram, dd::kDirectDecodeG2TotalSramBytes, r.direct_decode.bucket_state(kRows)->attn_sram, b.sram) &&
               dd::Ep4PingPongQmanPlan::build(parts.moe_w13_cap8, parts.moe_w2_cap8, b.ws, b.sram, 0u, b.plan, &err, false, slots) &&
               r.direct_decode.attach_ep4_pingpong(b, &err);
    }
    // As the session's ensure_direct_decode_paged_bucket: through the lane when it is live.
    bool attach_sums() {
        dd::DirectDecodeSingleChainArBinding b{};
        b.has_engram = b.has_kv_sources = b.has_index_sources = true, b.has_target_taps = shape.taps;
        const auto attach = [&](auto& rank) {
            banz::core::direct::hooks::attach_whole_chain(r.direct_decode, rank.roce_ksob, rank.card.dev(), kRows, b, true);
        };
        if (r.flat.live()) {
            auto held = r.flat.view(r);
            attach(held);
        } else {
            attach(r);
        }
        return r.direct_decode.single_chain_ar_active(kRows) == shape.chained;
    }

    uint64_t image(const ge::PreparedChain& c) {
        for (const auto& [tag, hook] : hook_chains) if (&hook == &c) return kHookTag + tag;
        uint64_t   found = 0u;
        const auto look  = [&](const auto& chain) {
            if (&chain.prepared != &c) return;
            const uint8_t* tpc = chain.tpc_host_ptr != nullptr ? chain.tpc_host_ptr : chain.tpc_cpu_copy.data();
            const uint8_t* mme = chain.mme_host_ptr != nullptr ? chain.mme_host_ptr : chain.mme_cpu_copy.data();
            found = digest(1469598103934665603ULL, tpc, c.tpc_image_bytes);
            if (mme != nullptr) found = digest(found, mme, c.mme_image_bytes);
        };
        auto* const bucket = const_cast<std::remove_cvref_t<decltype(*r.direct_decode.bucket_state(kRows))>*>(r.direct_decode.bucket_state(kRows));
        bucket->each_sum_chain(look), bucket->each_chain(look);
        check(found != 0u, "the card runs chains of the step alone");
        return found;
    }
    template <class R>
    bool hook(R& rank, uint64_t tag, std::string* e) {
        ge::PreparedChain& c = hook_chains[tag];
        make(c, tag);
        return rank.card.dev().launch_chain_async(c, e);
    }
    void make(ge::PreparedChain& c, uint64_t tag) {
        if (tag == std::exchange(loads_at, tag == loads_at ? 0u : loads_at)) ++queue.epoch;
        c.op_count = c.tpc_op_count = 1u, c.tpc_exec_dev_va = kHbm, c.tpc_image_bytes = 256u, c.kernel_epoch = queue.epoch;
    }
    // An index hook as the session's dd_run_hook runs it: the kept chain, else one it builds, which may load a kernel.
    bool index_hook(uint64_t tag, std::string* e) {
        const auto build = [&](int&, uint8_t&, std::string*) { return make(hook_chains[tag], tag), true; };
        const auto on    = [&](auto& dev, auto&& builds) {
            int     ops  = 0;
            uint8_t last = 0u;
            if (hook_chains[tag].kernel_epoch != queue.epoch && !builds(ops, last, e)) return false;
            return dev.launch_chain_async(hook_chains[tag], e);
        };
        return r.flat.holding() ? on(r.flat.card(), r.flat.card().ahead_of(build)) : on(queue, build);
    }

    // One step with the hook chains of a live one: the embedding, two table layers, the key sources, the taps, the head.
    template <class R>
    bool run(R& rank, std::string& why) {
        const auto                  kinds = r.direct_decode.dims().layers;
        dd::DirectDecodeStepRequest q{};
        q.bucket_rows = q.active_rows = kRows, q.world_size = 4u, q.require_full_step_hooks = true;
        q.has_engram = q.has_kv_sources = q.has_index_sources = true, q.has_target_taps = shape.taps, q.hooks.async_ordered_hooks = true;
        q.hooks.before_layers_fn   = [&](std::string* e) { return check(r.flat.holding() == r.flat.live(), "the hooks see the held step") && hook(rank, 1u, e); };
        q.hooks.engram_layer_fn    = [&](uint32_t li, std::string* e) { return hook(rank, 100u + li, e); };
        q.hooks.kv_source_layer_fn = [&, kinds](uint32_t li, std::string* e) {
            if (fault && !fault(li, e)) return false;
            if (!shape.searched) return !kinds.is_kv_source(li) || index_hook(200u + li, e);
            return index_hook(200u + li, e) && rank.roce_ksob.allreduce_bf16(0u, 0u, li, 1000.0, e) && index_hook(300u + li, e);
        };
        if (shape.taps) q.hooks.target_tap_fn = [&](uint32_t li, std::string* e) { return hook(rank, 400u + li, e); };
        q.hooks.after_layers_fn = [&](std::string* e) { return hook(rank, 2u, e); };
        dd::DirectDecodeStepStats stats{};
        r.direct_decode.sync_kernel_epoch(queue.epoch);
        const bool ok = r.direct_decode.try_step(q, &stats, &why);
        if (ok) check(stats.single_chain_inchain_ars == (shape.chained ? 80u : 0u), "the sums run where they should");
        return ok;
    }
};

constexpr uint32_t kSteps = 5u;

bool starts_with(const std::vector<uint64_t>& all, const std::vector<uint64_t>& first) {
    return first.size() <= all.size() && std::equal(first.begin(), first.end(), all.begin());
}
size_t sum_of(const std::vector<uint64_t>& v) { return size_t(std::accumulate(v.begin(), v.end(), uint64_t(0u))); }

// The lane's step against the plain one: what the card ran, in what order, with which bytes, and the doorbells for it.
void test_same_step(const char* name, const Shape& shape, size_t bells_plain, size_t bells_lane) {
    Rig plain, lane;
    if (!check(plain.start(shape, false), "the plain engine starts: " + plain.err) || !check(lane.start(shape, true), "the lane's engine starts: " + lane.err)) return;
    size_t              most_behind_one = 0u, had_plain = 0u, had_lane = 0u;
    std::vector<size_t> bells;  // the lane's, step by step
    // Held chains or not, a hook of layer 14 loads its kernel at its first use: that step and the next, which makes the hook
    // chains from before the load again, ring more often. A plain step without sums inside its chains stops at such a load.
    if (shape.chained) lane.loads_at = plain.loads_at = 214u;
    for (uint32_t s = 0u; s < kSteps; ++s) {
        std::string why;
        check(plain.step(why) && why.empty(), std::string(name) + ": the plain step runs " + why);
        check(lane.step(why) && why.empty(), std::string(name) + ": the lane's step runs " + why);
        check(std::exchange(had_plain, plain.queue.bells.size()) + bells_plain == plain.queue.bells.size(), std::string(name) + ": the plain step's doorbells");
        bells.push_back(lane.queue.bells.size() - std::exchange(had_lane, lane.queue.bells.size()));
    }
    check(lane.queue.epoch == plain.queue.epoch && plain.queue.epoch == (shape.chained ? 2u : 1u), std::string(name) + ": the kernel loaded inside the first step");
    for (const uint64_t n : lane.queue.bells) most_behind_one = std::max(most_behind_one, size_t(n));
    size_t differ = plain.queue.ran.size() == lane.queue.ran.size() ? 0u : 1u;
    for (size_t i = 0u; i < std::min(plain.queue.ran.size(), lane.queue.ran.size()); ++i) differ += plain.queue.ran[i] != lane.queue.ran[i] ? 1u : 0u;
    std::printf("flat %s: chains=%zu order_or_image_diffs=%zu doorbells_a_step plain=%zu lane=%zu (first steps %zu, %zu) most_chains_behind_one=%zu nic_sends_most=%u of %u\n", name,
                lane.queue.ran.size() / kSteps, differ, bells_plain, bells.back(), bells[0], bells[1], most_behind_one,
                lane.r.roce_ksob.most, kCredits);
    check(differ == 0u && !plain.queue.ran.empty(), std::string(name) + ": the same chains, bytes and order");
    check(plain.r.roce_ksob.targets == lane.r.roce_ksob.targets && plain.queue.target == lane.queue.target, std::string(name) + ": every sum ends on the same target");
    check(sum_of(lane.queue.bells) == lane.queue.ran.size() && lane.queue.done == lane.queue.target && lane.r.roce_ksob.aborts.empty() && !lane.r.roce_ksob.stuck,
          std::string(name) + ": every chain ran, and the NIC always had room");
    check(std::all_of(bells.begin() + 2, bells.end(), [&](size_t n) { return n == bells_lane; }) && *std::max_element(bells.begin(), bells.end()) <= bells_plain,
          std::string(name) + ": the doorbells of the lane's step, never more than the plain one's");
    check(lane.r.flat.card().counts().steps == kSteps && !lane.r.flat.holding(), std::string(name) + ": the lane is closed behind each step");
}

// What a failure leaves: an error, no chain after it, the peers told, and the lane off for good.
void test_failures() {
    const Shape shape{};
    Rig         plain;
    std::string why;
    if (!check(plain.start(shape, false) && plain.step(why) && plain.step(why), "two plain steps " + why)) return;
    const auto fails = [&](const char* what, const char* text, bool tells_peers, const std::function<void(Rig&)>& spoil) {
        Rig rig;
        if (!check(rig.start(shape, true), "the lane's engine starts " + rig.err)) return;
        spoil(rig);
        std::string said;
        check(!rig.step(said) && said.find(text) != std::string::npos, std::string(what) + ": the step stops and says why: " + said);
        std::erase(rig.queue.ran, kHookTag + 999u);
        check(starts_with(plain.queue.ran, rig.queue.ran), std::string(what) + ": what ran is the start of the plain steps");
        check(rig.r.roce_ksob.aborts.empty() != tells_peers, std::string(what) + ": the peers hear of it");
        check(!rig.r.flat.takes(kRows) && !rig.r.flat.holding(), std::string(what) + ": the lane stays off");
        const size_t bells = rig.queue.bells.size();
        check(rig.r.flat.card().ring(nullptr) && rig.queue.bells.size() == bells, std::string(what) + ": nothing is left to ring");
    };
    fails("the first submit refused", "submit refused", true, [](Rig& r) { r.queue.fail_batch = 0; });
    fails("a later submit refused", "submit refused", true, [](Rig& r) { r.queue.fail_batch = 1; });
    fails("a step's last submit refused", "submit refused", true, [](Rig& r) {  // no engine call follows: the lane tells the peers
        std::string first;
        check(r.step(first), "the first step " + first);
        r.queue.fail_batch = r.queue.batches + 1;
    });
    fails("a hook refuses", "no lists", true, [](Rig& r) { r.fault = [](uint32_t li, std::string* e) { return li != 20u || (*e = "no lists", false); }; });
    fails("a launch past the lane", "went past the chains held back", true, [](Rig& r) {
        r.fault = [&r](uint32_t li, std::string* e) {
            if (li != 20u) return true;
            ge::PreparedChain& c = r.hook_chains[999u];
            return r.queue.launch_chain_async(c, e);
        };
    });
    fails("the card does not answer", "did not answer", false, [](Rig& r) { r.queue.fail_wait = true; });
    fails("every sum behind one doorbell", "never gives its room back", true, [](Rig& r) {
        std::string first;  // a step that builds its hook chains rings for them
        check(r.step(first), "the first step " + first);
        r.r.flat.card().sum_credits(1000u);
    });

    Rig rig;
    if (!check(rig.start(shape, true), "the lane's engine starts " + rig.err)) return;
    std::string said;
    check(!rig.r.flat.step(rig.r, kRows, said, [](auto&) { return false; }) && said.empty() && rig.queue.bells.empty() && rig.r.flat.takes(kRows),
          "a step the engine declines goes to the ordinary path, with nothing sent and the lane still on");
    check(rig.step(said) && said.empty(), "and the next one runs " + said);
}

// "1" alone turns the lane on, and only for the direct decode buckets.
void test_switch() {
    const char* const value = std::getenv("BANZ_CORE_MULTISTEP_CHAIN");
    const bool        on    = value != nullptr && std::string(value) == "1";
    check(fl::LiveLane<Queue, Nic>{}.wanted == on, "the switch");
    Rig rig;
    if (!check(rig.start({}, on), "the engine starts " + rig.err)) return;
    std::string why;
    check(rig.r.flat.takes(kRows) == on, "six rows");
    for (const uint32_t rows : {12u, 16u, 24u, 32u, 48u}) check(!rig.r.flat.takes(rows), "a launch whose expert chains are built from counts keeps its doorbells");
    check(rig.step(why) && why.empty() && (rig.queue.bells.size() == 25u) == !on, "one step, submitted as the switch says " + why);
    std::printf("flat switch=%s: on=%d doorbells=%zu chains=%zu\n", value == nullptr ? "unset" : value, on ? 1 : 0, rig.queue.bells.size(), rig.queue.ran.size());
}

void test_flat() {
    // Live (PROF_DD, single_chain_ar): 11 hook chains and 14 segments on rank 0, 8 and 11 on the others. The lane: the
    // embedding, the first segment, the chains the NIC has room for, the rest.
    test_same_step("rank 0, six rows", {true, false, true}, 25u, 4u);
    test_same_step("other ranks, six rows", {false, false, true}, 19u, 4u);
    // The embedding, the first segment, the chains ahead of each of the eight sums and that sum, the rest.
    test_same_step("rank 0, key index searched", {true, true, true}, 45u, 1u + 1u + 8u * 2u + 1u);
    test_same_step("layer by layer", {true, false, false}, 179u, 179u);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "router") test_router(), test_router_refusals();
    else if (what == "elfs" && argc == 3) test_elfs(argv[2]);
    else if (what == "sim" && argc == 6) test_simulator(argv[2], argv[3], uint32_t(std::atoi(argv[4])), uint32_t(std::atoi(argv[5])));
    else if (what == "flat") test_flat();
    else if (what == "failures") test_failures();
    else if (what == "switch") test_switch();
    else return std::fprintf(stderr, "usage: %s router | elfs <dir> | sim <lib> <dir> <shard> <of> | flat | failures | switch\n", argv[0]), 2;
    std::printf("test_dsv41_router2k_flat %s: %d checks, %d failures\n", what.c_str(), g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
