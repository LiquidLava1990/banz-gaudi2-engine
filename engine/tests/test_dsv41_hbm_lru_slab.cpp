// SPDX-License-Identifier: Apache-2.0
// CTest dsv41_hbm_lru_slab: the chain slab by launch size (hbm_slab in banz/core/session/bucket_plans.hpp).
//   the rules    on the slab allocator alone: the decode buckets fit, who lets go for whom, in which order, only after
//                the card finished, refusals, and books that return to where they started
//   the session  the finer buckets a start plans beside its slab, and that its rank type can let go of a bucket
//   the card     ge::DirectScalCard on the recording card with hbm_shared and host_shared of their real sizes, where
//                every buffer is known until it is freed: a trace of 4K, 14K and 40K prompts beside writing chats, the
//                chains of 40 layers a bucket made on first use and launched, with the switch and without it
// No card: the driver library is this program (recording_card.hpp). Image sizes are the estimate the session plans with
// (16 MiB a bucket) and a careful 20 MiB, not measured ones.
#include "again.hpp"
#include "banz_dsv41_session.hpp"
#include "recording_card.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace hs = banz::core::hbm_slab;
namespace ss = banz::dsv41::session;
using ge::ChainSlabAllocator;

constexpr uint64_t                 kMiB       = 1ULL << 20u;
constexpr uint64_t                 kSlab      = 200u * kMiB;
constexpr uint64_t                 kHbmShared = 224u * kMiB;  // what the ARC window leaves
constexpr uint64_t                 kHostShared = 1024u * kMiB;
constexpr std::array<uint32_t, 8>  kHot{6u, 12u, 18u, 24u, 30u, 36u, 42u, 48u};
constexpr std::array<uint32_t, 6>  kCold{64u, 96u, 128u, 256u, 512u, 2048u};
constexpr uint32_t                 kLayers = 40u;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}

double mib(uint64_t bytes) { return double(bytes) / double(kMiB); }

// ---- the pools of the fake library: fixed sizes, first fit, every buffer known until it is freed ----

class Pools {
public:
    static Pools& get() {
        static Pools p;
        return p;
    }
    int allocate(recording_card::Pool* pool, uint64_t bytes, void** out) {
        if (pool->host) pool->device = ge::kG2HostVaSpaceStart;  // as the real driver maps host memory
        auto&          live = live_[pool->name];
        const uint64_t need = (bytes + 127u) & ~uint64_t(127u);
        uint64_t       at   = 0u;
        for (const auto& [offset, size] : live) {
            if (offset - at >= need) break;
            at = offset + size;
        }
        if (at + need > capacity(pool->name)) return 1;
        live[at] = need;
        auto* b  = new recording_card::Buffer{pool, at, bytes};
        known_.insert(b);
        *out = b;
        return 0;
    }
    int release(void* buffer) {
        auto* const b = static_cast<recording_card::Buffer*>(buffer);
        if (known_.erase(b) == 0u) return ++bad_frees, 1;
        live_[b->pool->name].erase(b->offset);
        delete b;
        return 0;
    }
    static uint64_t capacity(const std::string& name) {
        return name == "hbm_shared" ? kHbmShared : name == "host_shared" ? kHostShared : 1ULL << 36u;
    }
    uint64_t used(const std::string& name) const {
        uint64_t   n  = 0u;
        const auto it = live_.find(name);
        if (it != live_.end())
            for (const auto& [offset, size] : it->second) n += size;
        return n;
    }
    uint32_t bad_frees = 0u;

private:
    std::map<std::string, std::map<uint64_t, uint64_t>> live_;
    std::set<recording_card::Buffer*>                   known_;
};

// Launches given to the card, and how many of them a wait has seen finished.
uint64_t g_submitted = 0u, g_seen = 0u;

int pool_allocate(void* pool, uint64_t bytes, void** out) {
    return Pools::get().allocate(static_cast<recording_card::Pool*>(pool), bytes, out);
}
int pool_free(void* buffer) { return Pools::get().release(buffer); }
int pool_info(void* pool, recording_card::PoolInfo* i) {
    const auto& name = static_cast<recording_card::Pool*>(pool)->name;
    *i               = {};
    i->total         = Pools::capacity(name);
    i->free          = i->total - Pools::get().used(name);
    return 0;
}
int stream_submit(void* stream, unsigned pi, unsigned flags) {
    if (static_cast<recording_card::Named*>(stream)->name == "compute0") ++g_submitted;
    return ::scal_stream_submit(stream, pi, flags);
}
// The library's struct up to the last field set here. Compute0 completes in order, as chains that run behind each other ask.
struct OrderedGroupInfo {
    recording_card::GroupInfo head;
    uint64_t                  tdr_value;
    bool                      tdr;
    unsigned                  tdr_sos;
    uint64_t                  timeout_us;
    bool                      no_timeout, force_order;
    unsigned                  force_order_step;
};
static_assert(sizeof(recording_card::GroupInfo) == 64u && sizeof(OrderedGroupInfo) == 96u);
int group_info(void* group, OrderedGroupInfo* i) {
    const int rc = ::scal_completion_group_get_infoV3(group, &i->head);
    if (static_cast<recording_card::Named*>(group)->name == "compute_completion_queue0") {
        g_seen              = g_submitted;
        i->force_order      = true;
        i->force_order_step = 1u;
    }
    recording_card::Card::get().events().clear();
    return rc;
}

// The engines of a cluster and the monitor pool, which chains ask for by name (hw_direct_scal.cpp, ensure_chain_sync_ready).
struct CoreInfo {
    void*       scal;
    const char* name;
    unsigned    index;
    uint64_t    queue;
    unsigned    dcore;
};
int cluster_info(void* cluster, recording_card::ClusterInfo* i) {
    static std::array<std::string, 24> tpcs;
    static std::array<std::string, 2>  mmes{"DCORE0_MME_0", "DCORE2_MME_0"};
    const int   rc   = ::scal_cluster_get_info(cluster, i);
    const auto& name = static_cast<recording_card::Named*>(cluster)->name;
    for (size_t e = 0u; e < tpcs.size(); ++e) tpcs[e] = "DCORE" + std::to_string(e / 6u) + "_TPC_" + std::to_string(e % 6u);
    if (name == "compute_tpc")
        for (size_t e = 0u; e < tpcs.size(); ++e) i->engines[e] = &tpcs[e];
    if (name == "mme")
        for (size_t e = 0u; e < mmes.size(); ++e) i->engines[e] = &mmes[e];
    return rc;
}
int core_info(void* core, CoreInfo* i) {
    if (core == nullptr) return 1;
    *i = {nullptr, static_cast<std::string*>(core)->c_str(), 0u, 0u, 0u};
    return 0;
}
int monitor_info(void* pool, recording_card::SoPoolInfo* i) { return ::scal_so_pool_get_info(pool, i); }

using DlsymFn = void* (*)(void*, const char*);
DlsymFn real_dlsym() {
    void* found = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (found == nullptr) found = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    return reinterpret_cast<DlsymFn>(found);
}

}  // namespace

// The library asks for its entry points by name: the ones above in place of the recording card's.
extern "C" void* dlsym(void* handle, const char* name) noexcept {
    static const auto next = real_dlsym();
    const std::string n    = name;
    if (n == "scal_allocate_buffer") return reinterpret_cast<void*>(&pool_allocate);
    if (n == "scal_free_buffer") return reinterpret_cast<void*>(&pool_free);
    if (n == "scal_pool_get_info") return reinterpret_cast<void*>(&pool_info);
    if (n == "scal_stream_submit") return reinterpret_cast<void*>(&stream_submit);
    if (n == "scal_completion_group_get_infoV3") return reinterpret_cast<void*>(&group_info);
    if (n == "scal_cluster_get_info") return reinterpret_cast<void*>(&cluster_info);
    if (n == "scal_control_core_get_infoV2") return reinterpret_cast<void*>(&core_info);
    if (n == "scal_monitor_pool_get_info") return reinterpret_cast<void*>(&monitor_info);
    return next(handle, name);
}

namespace {

// ---- the rules, on the allocator alone ----

// What one bucket's images take: each is rounded up to the slab's alignment.
uint64_t rounded(uint64_t bytes, uint32_t layers = kLayers) { return ChainSlabAllocator::round_up(bytes / layers) * layers; }

struct SlabRoom {
    int                buf = 0;
    ChainSlabAllocator slab;
    hs::Book           book;
    SlabRoom() { check(slab.add_slab({&buf, 0x1001000040000000ULL, 0x80000000u, kSlab}), "a 200 MiB slab"); }
    hs::Stats stats() const { return book.stats(slab.stats()); }
};

// Buckets that keep blocks, as a rank's executors keep chains.
struct Buckets {
    explicit Buckets(SlabRoom& at) : room(at) {}
    SlabRoom&                                               room;
    std::unordered_map<uint32_t, std::vector<hs::Block>>    kept;
    std::vector<uint32_t>                                   asked;
    uint32_t                                                running = 0u;  // refuses, as an executor on the card does
    uint32_t                                                waits   = 0u;
    bool                                                    card_ok = true;

    static bool let_go(void* self, uint32_t rows) {
        auto& b = *static_cast<Buckets*>(self);
        b.asked.push_back(rows);
        check(b.waits > 0u, "the card finished its launches before a bucket let go");
        if (rows == b.running) return false;
        for (const hs::Block& at : b.kept[rows]) hs::give_back(b.room.book, b.room.slab, at);
        b.kept[rows].clear();
        return true;
    }
    void enter(uint32_t rows) { room.book.enter(this, &let_go, rows); }
    bool put(uint32_t rows, uint64_t bytes, bool card_only = false, bool pinning = true) {
        const hs::Block at = hs::place(room.book, room.slab, {bytes, card_only}, pinning, [&] { return ++waits, card_ok; });
        if (at.valid()) kept[rows].push_back(at);
        return at.valid();
    }
    // A bucket's images: `layers` equal ones of `bytes` together; how many found room.
    uint32_t fill(uint32_t rows, uint64_t bytes, uint32_t layers = kLayers) {
        enter(rows);
        uint32_t n = 0u;
        for (uint32_t l = 0u; l < layers; ++l) n += put(rows, bytes / layers) ? 1u : 0u;
        return n;
    }
};

void decode_buckets_fit() {
    for (const uint64_t each : {ss::kTightBucketEstChainBytes, uint64_t(20u * kMiB)}) {
        SlabRoom r;
        Buckets  b(r);
        uint32_t placed = 0u;
        for (const uint32_t rows : kHot) placed += b.fill(rows, each);
        const hs::Stats s = r.stats();
        check(placed == kHot.size() * kLayers, "every image of the 8 decode buckets is on the card");
        check(s.pinned_bytes == kHot.size() * rounded(each) && s.cold_bytes == 0u, "pinned: " + hs::stats_line(s));
        check(s.pinned_bytes <= 160u * kMiB && s.free_bytes >= 40u * kMiB, "at most 160 MiB, 40 MiB free: " + hs::stats_line(s));
        check(s.evictions == 0u, "nothing let go");
        std::printf("FIT each=%.0f pinned=%.1f free=%.1f\n", mib(each), mib(s.pinned_bytes), mib(s.free_bytes));
    }
}

void cold_gives_room_oldest_first() {
    SlabRoom r;
    Buckets  b(r);
    for (const uint32_t rows : kCold) b.fill(rows, 30u * kMiB);  // more than the 160 MiB cold images may fill
    check(r.stats().cold_bytes <= 160u * kMiB && r.stats().cold_bytes > 150u * kMiB, "cold images leave a fifth free");
    check(r.stats().evictions == 0u, "a cold launch's image takes free room only");
    b.enter(64u);  // used again: 96 is now the oldest
    for (const uint32_t rows : kHot) check(b.fill(rows, 16u * kMiB) == kLayers, "a hot bucket gets all its room");
    const uint64_t pinned = kHot.size() * rounded(16u * kMiB);
    check(!b.asked.empty() && b.asked.front() == 96u, "the bucket used longest ago goes first");
    check(std::find(b.asked.begin(), b.asked.end(), 64u) == b.asked.end() || b.asked.back() == 64u, "the last used one last");
    for (const uint32_t rows : b.asked) check(!hs::is_hot(rows), "no hot bucket is asked");
    check(r.stats().pinned_bytes == pinned && r.stats().peak_bytes <= 180u * kMiB, hs::stats_line(r.stats()));
    const uint64_t before = r.stats().evictions;
    for (int burst = 0; burst < 50; ++burst)
        for (const uint32_t rows : kCold) b.fill(rows, 30u * kMiB, 4u);
    check(r.stats().pinned_bytes == pinned && r.stats().evictions == before, "prompt bursts let nobody go");
}

void card_only_images() {
    SlabRoom r;
    Buckets  b(r);
    b.fill(2048u, 150u * kMiB, 10u);
    b.enter(512u);
    check(b.put(512u, 60u * kMiB, true), "fits after the cold bucket let go");
    check(r.stats().rescued == 1u && r.stats().evictions == 1u && b.asked == std::vector<uint32_t>{2048u}, "one rescue");
    for (const uint32_t rows : kHot) b.fill(rows, 15u * kMiB);
    b.enter(512u);
    const hs::Stats s = r.stats();
    check(s.pinned_bytes == 120u * kMiB, "the hot buckets beside it: " + hs::stats_line(s));
    check(b.put(512u, 20u * kMiB, true) && r.stats().peak_bytes == kSlab, "with nobody left the last tenth is its own");
    check(!b.put(512u, 1u * kMiB, true), "a full slab of hot and running images refuses");
    check(r.stats().pinned_bytes == 120u * kMiB, "and no hot bucket let go for it");
}

void who_may_not_let_go() {
    SlabRoom r;
    Buckets  b(r);
    b.fill(2048u, 100u * kMiB, 10u);
    b.fill(1024u, 60u * kMiB, 10u);
    b.running = 2048u;
    b.enter(6u);
    check(b.put(6u, 40u * kMiB) && b.asked == std::vector<uint32_t>({2048u, 1024u}), "a running bucket refuses, the next is asked");
    check(r.stats().evictions == 1u, "a refusal is no eviction");
    SlabRoom sick;
    Buckets  f(sick);
    f.fill(2048u, 150u * kMiB, 10u);
    f.card_ok = false;
    f.enter(6u);
    check(!f.put(6u, 60u * kMiB) && !f.put(6u, 60u * kMiB, true) && f.asked.empty(), "a card that failed its wait lets nobody go");
    SlabRoom off;
    Buckets  o(off);
    o.enter(2048u);
    for (int i = 0; i < 20; ++i) check(o.put(2048u, 10u * kMiB, false, false), "without the switch the whole slab is free");
    o.enter(6u);
    check(!o.put(6u, 1u * kMiB, false, false) && o.asked.empty(), "and nobody lets go for an image that may leave");
    check(o.put(6u, 1u * kMiB, true, false) && o.asked.size() == 1u, "but always for one that may not");
}

// Random use of the rules, then everything back: no byte lost, no block twice, the books as at the start.
void books_return() {
    SlabRoom     r;
    Buckets      b(r);
    std::mt19937 rng(20u);
    for (int i = 0; i < 20000; ++i) {
        const bool     hot  = rng() % 2u == 0u;
        const uint32_t rows = hot ? kHot[rng() % kHot.size()] : kCold[rng() % kCold.size()];
        b.enter(rows);
        if (rng() % 3u != 0u) {
            (void)b.put(rows, 1u + rng() % (2u * kMiB), rng() % 8u == 0u);
        } else if (auto& mine = b.kept[rows]; !mine.empty()) {
            hs::give_back(r.book, r.slab, mine.back());
            mine.pop_back();
        }
        uint64_t held = 0u;
        for (const auto& [of, blocks] : b.kept)
            for (const hs::Block& at : blocks) held += at.bytes;
        const hs::Stats s = r.stats();
        if (held != r.slab.stats().used_bytes || s.pinned_bytes + s.cold_bytes != held || s.free_bytes != kSlab - held) {
            return check(false, "step " + std::to_string(i) + ": the books and the slab differ: " + hs::stats_line(s));
        }
    }
    check(r.stats().evictions > 0u, "the run let buckets go");
    for (auto& [rows, blocks] : b.kept)
        for (const hs::Block& at : blocks) hs::give_back(r.book, r.slab, at);
    const auto end = r.slab.stats();
    check(end.used_bytes == 0u && end.blocks == 0u && end.largest_free == kSlab, "the slab is one free range again");
    check(r.stats().pinned_bytes == 0u && r.stats().cold_bytes == 0u && r.stats().free_bytes == kSlab, "the books are empty");
}

// ---- the session: what it plans, and that its rank can let go ----

static_assert(hs::LetsGo<ss::Rank>, "a bucket of the batched session can let go of its chains");

void planned_sizes() {
    const auto cap = [](std::vector<uint32_t> base, uint64_t slab_mib) { return ss::tight_extra_cap(base, slab_mib * kMiB); };
    const std::vector<uint32_t> live{1u, 5u, 6u, 8u, 24u, 32u, 48u, 64u, 96u, 128u, 256u, 512u, 2048u};
    check(cap(live, 0u) == banz::core::tight::kMostExtra, "no slab: as before");
    check(cap(live, 200u) == 1u, "7 decode buckets in 200 MiB: one more");
    check(cap({6u, 24u, 48u, 64u, 2048u}, 200u) == 5u, "3 decode buckets: five more");
    check(cap({1u, 4u, 5u, 6u, 8u, 16u, 24u, 32u, 48u}, 200u) == 0u, "9 decode buckets: none");
    check(cap({}, 64u) == 0u, "a slab of the headroom alone: none");
    for (uint32_t hot = 0u; hot <= 8u; ++hot) {
        const std::vector<uint32_t> base(hot, 6u);
        check((hot + cap(base, 200u)) * ss::kTightBucketEstChainBytes <= 160u * kMiB, "never more than 160 MiB planned hot");
    }
}

int sizes() {
    for (const uint32_t b : ss::row_buckets()) std::printf("%u ", b);
    return 0;
}
std::string planned(const char* slab, const char* over) {
    return again::run("sizes", {{"BANZ_CORE_TIGHT_STEP_BUCKETS", "1"},
                                {"BANZ_DSV41_BUCKETS", "1,5,6,8,24,32,48,64,96,128,256,512,2048"},
                                {"BANZ_DSV41_DIRECT_DECODE", "0"},
                                {"BANZ_DSV41_CHAIN_SLAB_MIB", slab},
                                {"BANZ_CHAIN_SLAB_MIB", over}}).text;
}
void planned_under_the_switch() {
    check(planned("200", "") == "1 5 6 8 12 24 32 48 64 96 128 256 512 2048 ", "200 MiB: 12 alone: " + planned("200", ""));
    const std::string all = planned("", "");
    check(all.find("8 12 16 20 24 28 32 36 40 44 48 ") != std::string::npos, "no slab: the whole ladder: " + all);
    check(planned("200", "100") == "1 5 6 8 24 32 48 64 96 128 256 512 2048 ", "the engine's own switch goes over it");
    check(planned("", "200") == all, "which sets no slab aside by itself");
}

// ---- the card: chains of whole buckets made, kept, launched and let go ----

// The chains and one launch a bucket keeps, with the calls the policy makes of the step executor.
class Executor {
public:
    struct Layer {
        ge::PreparedChain leaves;  // may go to host memory
        ge::PreparedChain stays;   // its queue is written by the card: card memory only
    };
    explicit Executor(ge::DirectScalCard& home) : home_(home) {}
    ge::DirectScalCard* card() const { return card_; }
    void                set_card(ge::DirectScalCard* c) { card_ = c; }
    size_t              prepared_cache_size() const { return launch.valid() ? 1u : 0u; }
    void                clear_prepared_cache() {
        check(g_seen == g_submitted, "no launch is still running when chains are let go");
        check(!launch.valid() || card_ != nullptr, "a prepared launch goes back through the card");
        if (launch.valid() && card_ != nullptr) card_->free_prepared_launch(launch);
        for (auto& [at, l] : layers) home_.free_prepared_chain(l.leaves), home_.free_prepared_chain(l.stays);
        layers.clear();
        ++cleared;
    }
    std::map<uint32_t, Layer> layers;
    ge::PreparedLaunch        launch;
    uint32_t                  cleared = 0u;

private:
    ge::DirectScalCard& home_;
    ge::DirectScalCard* card_ = nullptr;
};
struct Driver {
    Executor  ex;
    Executor& executor() { return ex; }
};
struct Plan {
    Driver driver;
};
struct CardHolder {
    ge::DirectScalCard d;
    ge::DirectScalCard& dev() { return d; }
};
struct Rank {
    CardHolder                                          card;
    std::unordered_map<uint32_t, std::unique_ptr<Plan>> buckets;
};
static_assert(hs::LetsGo<Rank>);

ge::TpcLaunchParams launch_params() {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x1001000020000000ULL;
    p.small_vlm          = true;
    p.code_hash          = 7u;
    for (int d = 0; d < 5; ++d) p.grid_size[d] = p.box_size[d] = 1u;
    p.grid_size[0] = 24u;
    p.tensors      = {ge::make_tpc_tensor_2d(0x1001010000000000ULL, ge::kTpcDtBf16, 128u, 24u, false)};
    return p;
}

struct Trace {
    uint32_t steps = 0u, decode_steps = 0u, prompt_steps = 0u, prompts[3] = {0u, 0u, 0u};
    uint32_t hot_in_host = 0u, cold_in_host = 0u, stays_outside = 0u, failed = 0u, builds = 0u;
};

// One rank with its card, a queue buffer the card only images point at, and images of the wanted sizes.
class Bench {
public:
    explicit Bench(uint64_t bucket_bytes) {
        std::string err;
        recording_card::open(rank.card.d);
        host_at_open = Pools::get().used("host_shared");
        hbm_at_open  = Pools::get().used("hbm_shared");
        const bool slab = dev().init_chain_sync(&err) && dev().reserve_chain_slabs(kSlab, 1ULL << 28u, &err);
        check(slab, "chain slab: " + err);
        check(dev().chain_slab_stats().slab_bytes == kSlab, "200 MiB in hbm_shared");
        uint32_t core = 0u;
        const bool queue = dev().alloc_hbm_shared_qman(64u << 10u, queue_buf, queue_block, queue_va, core, &err);
        check(queue, "queue: " + err);
        stays_.assign(48u << 10u, 0u);
        ge::ChainOpSpec op{};
        op.tpc = launch_params();
        const uint64_t one = image_bytes(std::vector<ge::ChainOpSpec>(8u, op));
        const uint64_t two = image_bytes(std::vector<ge::ChainOpSpec>(16u, op));
        const uint64_t want = bucket_bytes / kLayers - stays_.size() - 256u;
        check(two > one && want > one, "images of " + std::to_string(one) + " and " + std::to_string(two) + " bytes");
        if (two <= one || want <= one) return;
        ops_.assign(8u + size_t((want - one) * 8u / (two - one)), op);
        while ((leaves_bytes = image_bytes(ops_)) > want && ops_.size() > 1u) ops_.pop_back();
        check(leaves_bytes <= want && leaves_bytes > want * 95u / 100u, "an image of " + std::to_string(leaves_bytes) + " bytes");
    }
    ~Bench() {
        let_all_go();
        const hs::Stats s = stats();
        check(s.pinned_bytes == 0u && s.cold_bytes == 0u && s.free_bytes == kSlab, "all given back: " + hs::stats_line(s));
        check(dev().chain_slab_stats().blocks == 0u, "no block left in the slab");
        dev().free_hbm_shared_qman(queue_buf, queue_block);
        (void)dev().trim_launch_buffers();
        check(Pools::get().used("hbm_shared") == hbm_at_open + kSlab, "hbm_shared holds the slab and what open took");
        check(Pools::get().used("host_shared") == host_at_open, "host_shared holds what open took");
        dev().close();
        check(Pools::get().used("hbm_shared") == 0u && Pools::get().used("host_shared") == 0u, "a closed card holds nothing");
        check(Pools::get().bad_frees == 0u, "no buffer freed twice");
    }
    ge::DirectScalCard& dev() { return rank.card.d; }
    hs::Stats           stats() { return hs::book_of(&dev())->stats(dev().chain_slab_stats()); }
    void                let_all_go() {
        std::string err;
        const bool  idle = dev().wait_compute_cg(dev().compute_cg_target(), 1000.0, &err);
        check(idle, "the card is idle: " + err);
        for (auto& [rows, plan] : rank.buckets) {
            plan->driver.ex.set_card(&dev());
            plan->driver.ex.clear_prepared_cache();
            plan->driver.ex.set_card(nullptr);
        }
    }
    Executor& executor(uint32_t rows) {
        auto& plan = rank.buckets[rows];
        if (plan == nullptr) plan.reset(new Plan{Driver{Executor(dev())}});
        return plan->driver.ex;
    }

    // A step of `rows` rows: what its bucket lacks is made, then its first chain and its launch run, not waited for.
    bool step(uint32_t rows, Trace& t, std::string& err) {
        Executor& ex = executor(rows);
        hs::enter(rank, rows);
        ex.set_card(&dev());
        bool ok = true;
        for (uint32_t l = 0u; l < kLayers && ok; ++l) {
            if (ex.layers.count(l) == 0u) ok = make(rows, ex.layers[l], t, err);
        }
        if (ok && !ex.launch.valid()) ok = dev().prepare_tpc_launch(launch_params(), ex.launch, &err);
        ok = ok && dev().launch_prepared_async(ex.launch, &err) && dev().launch_chain_async(ex.layers[0u].leaves, &err);
        ex.set_card(nullptr);
        ++t.steps;
        return ok;
    }

    Rank                      rank;
    void*                     queue_buf = nullptr;
    ChainSlabAllocator::Block queue_block{};
    uint64_t                  queue_va = 0u, host_at_open = 0u, hbm_at_open = 0u, leaves_bytes = 0u;

private:
    uint64_t image_bytes(const std::vector<ge::ChainOpSpec>& ops) {
        std::string           err;
        ge::PreparedChain     ch;
        ge::ChainBuildOptions opts{};
        const bool made = dev().prepare_chain(ops, ch, opts, &err);
        check(made, "a chain of " + std::to_string(ops.size()) + " ops: " + err);
        const uint64_t bytes = ch.tpc_image_bytes;
        dev().free_prepared_chain(ch);
        return bytes;
    }
    bool make(uint32_t rows, Executor::Layer& l, Trace& t, std::string& err) {
        ++t.builds;
        if (!dev().prepare_chain(ops_, l.leaves, ge::ChainBuildOptions{}, &err)) return false;
        if (!l.leaves.tpc_slab_block.valid()) ++(hs::is_hot(rows) ? t.hot_in_host : t.cold_in_host);
        l.stays.dyn_hbm_qman_count = 1u;
        l.stays.mme_rw_qman_hbm_va = queue_va;
        if (!dev().stage_hbm_mme_chain_image(stays_, l.stays, &err)) return false;
        const uint64_t va = l.stays.mme_exec_dev_va, pool = 0x1001000040000000ULL;
        if (va < pool || va + stays_.size() > pool + kHbmShared || va % 256u != 0u) ++t.stays_outside;
        return true;
    }

    std::vector<ge::ChainOpSpec> ops_;
    std::vector<uint8_t>         stays_;
};

// Prompts of 4K, 14K and 40K tokens arrive while 1 to 48 chats write: each turn runs one piece of the oldest prompt (2048
// rows, its rest in the smallest bucket that holds it) and one decode step of the writers' bucket.
void run_trace(Bench& b, Trace& t, uint32_t turns, bool decode_first) {
    static constexpr uint32_t kTokens[3] = {4096u, 14336u, 40960u};
    std::mt19937              rng(41u);
    std::string               err;
    std::vector<uint32_t>     pieces;  // the next one last
    const auto step = [&](uint32_t rows) {
        if (b.step(rows, t, err)) return;
        if (++t.failed <= 3u) std::printf("FAIL step %u of %u rows: %s\n", t.steps, rows, err.c_str());
    };
    if (decode_first)
        for (const uint32_t rows : kHot) step(rows), ++t.decode_steps;
    int writers = 6;
    for (uint32_t turn = 0u; turn < turns; ++turn) {
        if (pieces.empty() && (turn == 0u || rng() % 3u == 0u)) {
            const uint32_t kind = turn == 0u ? 2u : rng() % 3u;
            ++t.prompts[kind];
            const uint32_t tail = 1u + rng() % 512u;
            pieces.push_back(*std::lower_bound(kCold.begin(), kCold.end(), tail));
            pieces.insert(pieces.end(), kTokens[kind] / 2048u, 2048u);
        }
        if (!pieces.empty()) step(pieces.back()), ++t.prompt_steps, pieces.pop_back();
        if (turn < 60u && !decode_first) continue;  // the first prompts come before any chat writes
        writers = std::clamp(writers + int(rng() % 9u) - 4, 1, 48);
        step(*std::lower_bound(kHot.begin(), kHot.end(), uint32_t(writers))), ++t.decode_steps;
    }
}

// Every hot bucket once more: under the switch it was never let go and builds nothing.
uint32_t hot_builds_again(Bench& b, Trace& t) {
    std::string    err;
    const uint32_t before = t.builds;
    for (const uint32_t rows : kHot) {
        const bool ran = b.step(rows, t, err);
        check(ran, "a hot step after the trace: " + err);
    }
    return t.builds - before;
}

int trace(bool on) {
    for (const uint64_t each : {16u * kMiB, 20u * kMiB}) {
        for (const bool decode_first : {false, true}) {
            Bench b(each);
            Trace t;
            run_trace(b, t, 1200u, decode_first);
            const hs::Stats s    = b.stats();
            const std::string at = std::to_string(each / kMiB) + " MiB, " + (decode_first ? "decode" : "prompts") + " first: ";
            for (const uint32_t rows : kHot) (void)b.executor(rows);
            uint32_t hot_cleared = 0u;
            for (const uint32_t rows : kHot) hot_cleared += b.executor(rows).cleared;
            check(t.steps >= 1000u && t.failed == 0u, at + std::to_string(t.steps) + " steps, " + std::to_string(t.failed) + " failed");
            check(t.stays_outside == 0u && s.forbidden_host_spill_attempts == 0u, at + "card only images stay on the card");
            check(hot_cleared == 0u, at + "no hot bucket let go");
            check(s.host_spills == uint64_t(t.hot_in_host) + t.cold_in_host, at + "every image in host memory is counted");
            if (on) {
                check(t.hot_in_host == 0u, at + "no decode image in host memory: " + std::to_string(t.hot_in_host));
                check(s.peak_bytes <= 180u * kMiB, at + "peak " + std::to_string(mib(s.peak_bytes)));
                check(hot_builds_again(b, t) == 0u, at + "the hot buckets kept every chain");
                check(decode_first ? s.evictions == 0u : s.evictions > 0u, at + "evictions " + std::to_string(s.evictions));
            }
            std::printf("TRACE switch=%d bucket_mib=%llu decode_first=%d steps=%u decode=%u prompt=%u p4k=%u p14k=%u p40k=%u "
                        "builds=%u hot_in_host=%u cold_in_host=%u hot_let_go=%u %s\n",
                        on ? 1 : 0, static_cast<unsigned long long>(each / kMiB), decode_first ? 1 : 0, t.steps,
                        t.decode_steps, t.prompt_steps, t.prompts[0], t.prompts[1], t.prompts[2], t.builds, t.hot_in_host,
                        t.cold_in_host, hot_cleared, hs::stats_line(s).c_str());
        }
    }
    std::printf("CHECKS %d %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

// A bucket in the middle of its step keeps its chains, and so does one that was never planned; an idle one lets go.
void who_lets_go_on_the_card(Bench& b) {
    Trace       t;
    std::string err;
    const bool  ran = b.step(512u, t, err);
    check(ran, "a step of 512 rows: " + err);
    Executor&      ex   = b.executor(512u);
    const uint64_t cold = b.stats().cold_bytes;
    ex.set_card(&b.dev());
    check(!hs::let_go<Rank>(&b.rank, 512u) && ex.layers.size() == kLayers && b.stats().cold_bytes == cold, "mid step: kept");
    ex.set_card(nullptr);
    check(!hs::let_go<Rank>(&b.rank, 1024u), "no plan, nothing to let go");
    const bool idle = b.dev().wait_compute_cg(b.dev().compute_cg_target(), 1000.0, &err);
    check(idle && hs::let_go<Rank>(&b.rank, 512u) && b.stats().cold_bytes == 0u && cold > 0u, "idle: all given back " + err);
}

// A slab with no cold bucket left and hbm_shared full: refused with the text the step executor makes room for.
int refusal() {
    Bench b(16u * kMiB);
    who_lets_go_on_the_card(b);
    std::string               err;
    std::vector<uint8_t>      img(30u * kMiB, 0u);
    std::vector<ge::PreparedChain> held(8u);
    hs::enter(b.rank, 6u);
    uint32_t placed = 0u;
    while (placed < held.size() && b.dev().stage_hbm_mme_chain_image(img, held[placed], &err)) ++placed;
    check(placed == 6u, "six images of 30 MiB in a 200 MiB slab: " + std::to_string(placed));
    check(banz::chain_out_of_room(err) && err.find("host spill forbidden") != std::string::npos, "the refusal: " + err);
    check(b.stats().forbidden_host_spill_attempts == 1u && b.stats().host_spills == 0u, "counted, and nothing in host memory");
    check(b.dev().command_pool_watch().refused("chain image") == 1u, "and named in the pool's counters");
    b.dev().free_prepared_chain(held[0]);
    const bool again = b.dev().stage_hbm_mme_chain_image(img, held[placed], &err);
    check(again, "one chain given back makes room for it: " + err);
    for (ge::PreparedChain& ch : held) b.dev().free_prepared_chain(ch);
    std::printf("CHECKS %d %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

void on_the_card(const std::string& part, const char* tight) {
    const again::Out out = again::run(part, {{"BANZ_CORE_TIGHT_STEP_BUCKETS", tight}});
    std::printf("%s", out.text.c_str());
    int n = 0, bad = 0;
    const size_t at = out.text.rfind("CHECKS ");
    if (at != std::string::npos && std::sscanf(out.text.c_str() + at, "CHECKS %d %d", &n, &bad) == 2) g_checks += n;
    check(out.code == 0 && n > 0, part + " with the switch at " + tight + ": exit " + std::to_string(out.code));
}

int part_of(const std::string& part) {
    const bool on = banz::core::tight::on();
    return part == "sizes" ? sizes() : part == "trace" ? trace(on) : part == "refusal" ? refusal() : 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) return part_of(argv[1]);
    decode_buckets_fit();
    cold_gives_room_oldest_first();
    card_only_images();
    who_may_not_let_go();
    books_return();
    planned_sizes();
    planned_under_the_switch();
    on_the_card("refusal", "1");
    on_the_card("trace", "1");
    on_the_card("trace", "0");
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
