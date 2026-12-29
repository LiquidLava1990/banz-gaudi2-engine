// CPU tests of the threaded drafter top-k read (banz/core/sampling/topk_team.hpp, BANZ_DSV41_DRAFT_TOPK_THREADS) through
// the live read (fast_read_mtp_topk_rows), with a stand-in card that copies late and can fail.
//   no argument: the switch, the row feed, errors, and the default path.   "on": the same reads with the switch at 4.
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/sampling/fast_logits.hpp"
#include "banz/core/sampling/topk_team.hpp"
#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace tt = banz::core::topk_team;
using Pool   = banz::core::attention::MmeAttnCache::BuildThreadPool;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::printf("FAIL %s\n", what.c_str());
}

struct Cand {
    float   val = 0.0f;
    int32_t id  = -1;
    bool    operator==(const Cand& o) const { return id == o.id && std::memcmp(&val, &o.val, sizeof(val)) == 0; }
};
struct TopK {
    uint32_t          shard_elems = 0u, k = 0u, num_rows = 0u;
    std::vector<Cand> rows;
};

// Device addresses are host addresses. A copy happens only in the wait, so a row read before it landed is wrong.
struct FakeDev {
    struct Copy {
        uint64_t dst = 0u, src = 0u, bytes = 0u;
    };
    std::vector<Copy> sent;
    std::vector<bool> done;
    int               fail_submit = -1, fail_wait = -1;
    size_t            most_open = 0u;
    std::thread::id   owner     = std::this_thread::get_id();  // the card takes calls only from its opening thread
    bool              off_owner = false;

    bool submit_pdma_async(::ge::SchedPdmaDir, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t* target,
                           std::string* err) {
        off_owner = off_owner || std::this_thread::get_id() != owner;
        if (int(sent.size()) == fail_submit) return (*err = "submit refused", false);
        *target = sent.size();
        sent.push_back({dst, src, bytes});
        done.push_back(false);
        most_open = std::max(most_open, open());
        return true;
    }
    bool wait_pdma_cg(::ge::SchedPdmaDir, uint64_t target, double, std::string* err) {
        off_owner     = off_owner || std::this_thread::get_id() != owner;
        const Copy& c = sent.at(target);
        done[target]  = true;
        if (int(target) == fail_wait) return (*err = "wait failed", false);
        std::memcpy(reinterpret_cast<void*>(c.dst), reinterpret_cast<const void*>(c.src), c.bytes);
        return true;
    }
    bool memcpy_d2h(uint64_t dst, uint64_t src, uint64_t bytes, void*, std::string*) {
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes);
        return true;
    }
    size_t   open() const { return size_t(std::count(done.begin(), done.end(), false)); }
    void*    scratch_host_ptr() { return nullptr; }
    uint64_t scratch_dev_va() { return 0ULL; }
    uint64_t scratch_bytes() { return 0ULL; }
};
struct FakeCard {
    FakeDev  d;
    FakeDev& dev() { return d; }
    bool     get(uint64_t, void*, uint64_t, std::string&) { return false; }
};
struct FakeTap {
    std::vector<uint8_t> mem;
    void*                host   = nullptr;
    uint64_t             dev_va = 0ULL;
    size_t               bytes  = 0u;
    explicit FakeTap(size_t n) : mem(n), host(mem.data()), dev_va(reinterpret_cast<uint64_t>(mem.data())), bytes(n) {}
    bool ensure(FakeDev&) { return true; }
};
struct FakeRank {
    FakeCard card;
    FakeTap  tap_wb{8u << 20u};
    struct {
        std::unique_ptr<Pool> build_pool;
    } mme_attn;
};

constexpr size_t   kElems = 32320u;
constexpr uint32_t kTop   = 64u;

// Logits rounded to quarters, so that nearly every row has ties at its 64th place; some rows hold inf and nan.
std::vector<float> logits(uint32_t rows) {
    std::mt19937                    rng(rows);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::vector<float>              v(size_t(rows) * kElems);
    for (float& x : v) x = std::round(normal(rng) * 4.0f) / 4.0f;
    for (uint32_t r = 3u; r < rows; r += 7u) {
        v[r * kElems + 11u] = INFINITY;
        v[r * kElems + 12u] = NAN;
    }
    return v;
}

TopK expected(const std::vector<float>& v, uint32_t rows, const std::vector<uint8_t>& mask) {
    TopK want;
    banz::core::fast_logits::extract_rank_mtp_topk_rows_fast(v.data(), rows, kElems, kTop, want, mask.data());
    return want;
}

bool read(FakeRank& r, const std::vector<float>& v, uint32_t rows, const std::vector<uint8_t>& mask, TopK& out,
          std::string& err) {
    return banz::core::fast_logits::fast_read_mtp_topk_rows(r, reinterpret_cast<uint64_t>(v.data()), rows, kElems,
                                                             kTop, out, mask.data(), err);
}

void test_reads_equal_today() {
    for (const uint32_t rows : {1u, 5u, 15u, 20u, 25u, 40u, 41u}) {
        const std::vector<float> v = logits(rows);
        std::vector<uint8_t>     mask(rows, 1u);
        for (const bool holes : {false, true}) {
            for (uint32_t m = 2u; holes && m < rows; m += 5u) mask[m] = 0u;
            FakeRank r;
            r.mme_attn.build_pool = std::make_unique<Pool>(15u);
            for (int turn = 0; turn < 5; ++turn) {
                TopK        got;
                std::string err;
                const bool  ok = read(r, v, rows, mask, got, err);
                check(ok && got.rows == expected(v, rows, mask).rows,
                      "rows " + std::to_string(rows) + " holes " + std::to_string(holes) + " " + err);
            }
            check(r.card.d.open() == 0u, "no copy left open");
        }
    }
}

// How many times the pool was woken tells the path: never below kMinRows, once a read from there on when switched on.
void test_path(bool on) {
    for (const uint32_t rows : {5u, 15u, 20u, 40u}) {
        const std::vector<float>   v = logits(rows);
        const std::vector<uint8_t> mask(rows, 1u);
        FakeRank                   r;
        r.mme_attn.build_pool = std::make_unique<Pool>(15u);
        TopK        got;
        std::string err;
        check(read(r, v, rows, mask, got, err), "read " + err);
        const uint64_t want = (on && rows >= tt::kMinRows) ? 1u : 0u;
        check(r.mme_attn.build_pool->gen == want, "pool runs at " + std::to_string(rows) + " rows");
    }
    FakeRank                   bare;
    const std::vector<float>   v = logits(40u);
    const std::vector<uint8_t> mask(40u, 1u);
    TopK                       got;
    std::string                err;
    check(read(bare, v, 40u, mask, got, err) && got.rows == expected(v, 40u, mask).rows, "no pool: today's path");
}

void test_switch() {
    struct Case {
        const char* text;
        uint32_t    want;
    };
    const Case cases[] = {{nullptr, 1u}, {"", 1u},  {"0", 1u}, {"1", 1u},  {"2", 2u},  {"4", 4u},
                          {"8", 8u},     {"9", 1u}, {"x", 1u}, {"4x", 1u}, {"-4", 1u}, {"4096", 1u}};
    for (const Case& c : cases) check(tt::parse_threads(c.text) == c.want, std::string("switch ") + (c.text ? c.text : "unset"));
}

void test_errors() {
    const std::vector<float> v = logits(40u);
    std::vector<float>       host(v.size());
    Pool                     pool(3u);
    for (int bad = 0; bad < 10; ++bad) {
        FakeDev dev;
        (bad < 5 ? dev.fail_submit : dev.fail_wait) = bad % 5;
        const tt::RowStream s{reinterpret_cast<uint64_t>(host.data()), reinterpret_cast<uint64_t>(v.data()), kElems * 4u, 40u};
        std::atomic<uint32_t> scanned{0u};
        std::string           err;
        const bool            ok = tt::scan_rows(pool, 4u, dev, s, [&](uint32_t) { scanned.fetch_add(1u); }, err);
        const std::string     want = bad < 5 ? "submit refused" : "wait failed";
        check(!ok && err == want, "error " + std::to_string(bad) + ": " + err);
        check(dev.open() == 0u && dev.most_open <= 2u, "error " + std::to_string(bad) + " leaves nothing open");
        check(scanned.load() <= uint32_t(bad % 5) * s.chunk_rows(), "only landed rows are scanned");
    }
}

void test_every_row_once() {
    std::vector<float> v(40u * kElems), host(v.size());
    Pool               pool(7u);
    for (int turn = 0; turn < 200; ++turn) {
        FakeDev                            dev;
        std::array<std::atomic<int>, 40u>  seen{};
        const tt::RowStream s{reinterpret_cast<uint64_t>(host.data()), reinterpret_cast<uint64_t>(v.data()), kElems * 4u, 40u};
        std::string err;
        const bool  ok = tt::scan_rows(pool, 2u + uint32_t(turn % 7), dev, s, [&](uint32_t row) { seen[row].fetch_add(1); }, err);
        check(ok && std::all_of(seen.begin(), seen.end(), [](const auto& n) { return n.load() == 1; }), "each row once");
    }
}

// A pool like the core WorkerPool (BANZ_CORE_WORKER_POOL=1): any share, share 0 too, may run on another thread.
struct AnyThreadPool {
    bool share0_on_caller() const noexcept { return false; }

    template <typename Fn>
    void run(uint32_t threads, uint32_t nqc, Fn&& task) {
        std::vector<std::thread> shares;
        for (uint32_t s = 0u; s < threads; ++s) {
            shares.emplace_back([&task, s, threads, nqc] { task(s, nqc * s / threads, nqc * (s + 1u) / threads); });
        }
        for (std::thread& t : shares) t.join();
    }
};

// The build pool says where share 0 runs: its own threads give it to the caller, the core WorkerPool does not.
void test_pool_share0() {
    ::unsetenv("BANZ_CORE_WORKER_POOL");
    check(Pool(3u).share0_on_caller(), "own threads: share 0 on the caller");
    ::setenv("BANZ_CORE_WORKER_POOL", "1", 1);
    check(!Pool(3u).share0_on_caller(), "core WorkerPool: share 0 anywhere");
    ::unsetenv("BANZ_CORE_WORKER_POOL");
}

// The card is read only on the thread that called scan_rows, whatever thread the pool runs share 0 on.
void test_card_on_caller() {
    std::vector<float> v(40u * kElems), host(v.size());
    AnyThreadPool      pool;
    for (int turn = 0; turn < 20; ++turn) {
        FakeDev                           dev;
        std::array<std::atomic<int>, 40u> seen{};
        const tt::RowStream s{reinterpret_cast<uint64_t>(host.data()), reinterpret_cast<uint64_t>(v.data()), kElems * 4u, 40u};
        std::string err;
        const bool  ok = tt::scan_rows(pool, 4u, dev, s, [&](uint32_t row) { seen[row].fetch_add(1); }, err);
        check(ok && !dev.off_owner, "the card is read on the calling thread only, turn " + std::to_string(turn));
        check(std::all_of(seen.begin(), seen.end(), [](const auto& n) { return n.load() == 1; }), "each row once");
        check(dev.open() == 0u, "no copy left open");
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool on = argc > 1 && std::strcmp(argv[1], "on") == 0;
    if (on) ::setenv("BANZ_DSV41_DRAFT_TOPK_THREADS", "4", 1);
    else ::unsetenv("BANZ_DSV41_DRAFT_TOPK_THREADS");
    test_reads_equal_today();
    test_path(on);
    test_switch();
    test_errors();
    test_every_row_once();
    test_card_on_caller();
    test_pool_share0();
    std::printf("test_dsv41_topk_team%s: %d checks passed, %d failed\n", on ? " on" : "", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
