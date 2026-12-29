// DeepSeek direct decode's Host-ECB arena (banz/core/chain/host_ecb_arena.hpp) under the core chain pool
// budget (BANZ_CHAIN_POOL_BUDGET=1): its host_shared slabs count in the same byte bound as the chain images.
// Host only: a CPU arena whose slabs come out of a fake pool, beside a cache of chain images in the same pool.
//   grows:   with the pool held by idle chains of an earlier step, the arena's new slabs free those chains first and
//            every image is staged; the pool never goes past its size.
//   full:    with every chain in use this step and the pool full, a new slab is refused: the image is not staged, the
//            arena says why (the budget, the slab and arena sizes), nothing crashes, the budget counts a full pool.
//   off:     with no budget the arena is as before (the pool's own refusal, named as a failed slab allocation).
#include "banz_dsv41_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using banz::core::ChainPoolBudget;
using banz::core::IdleChain;
using banz::core::HostEcbArena;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}

constexpr uint64_t kMiB = 1024u * 1024u;

// The card's host_shared: a size and what is taken.
class FakePool final : public banz::core::PoolGauge, public banz::core::DeviceClock {
public:
    explicit FakePool(uint64_t total) : total_(total) {}
    bool read(uint64_t& t, uint64_t& f) const noexcept override {
        t = total_;
        f = total_ - used;
        return true;
    }
    uint64_t submitted() const noexcept override { return 0u; }
    bool     wait_done(uint64_t) noexcept override { return true; }
    bool     take(uint64_t bytes) {
        if (used + bytes > total_) return false;
        used += bytes;
        peak = std::max(peak, used);
        return true;
    }
    uint64_t used = 0u;
    uint64_t peak = 0u;

private:
    uint64_t total_;
};

// Chain images of 4 MiB in the same pool, each last used in a given budget step.
class ImageCache final : public banz::core::ChainHolder {
public:
    ImageCache(FakePool& pool, ChainPoolBudget& budget) : pool_(pool), budget_(budget) { budget.add_holder(this); }
    ~ImageCache() { budget_.remove_holder(this); }
    bool add(uint64_t key) {
        if (!budget_.place(kImage, [&] { return pool_.take(kImage); })) return false;
        held_[key] = budget_.step();
        return true;
    }
    void list_idle(const ChainPoolBudget&, uint64_t before, std::vector<IdleChain>& out) override {
        for (const auto& [k, st] : held_) {
            if (st < before) out.push_back(IdleChain{st, k, nullptr, this});
        }
    }
    bool drop(const IdleChain& c) noexcept override {
        if (held_.erase(c.key) == 0u) return false;
        pool_.used -= kImage;
        ++dropped;
        return true;
    }
    size_t   held() const { return held_.size(); }
    uint64_t dropped = 0u;

    static constexpr uint64_t kImage = 4u * kMiB;

private:
    FakePool&                    pool_;
    ChainPoolBudget&             budget_;
    std::map<uint64_t, uint64_t> held_;
};

struct World {
    explicit World(uint64_t pool_bytes)
        : pool(pool_bytes), budget(std::make_shared<ChainPoolBudget>(&pool, &pool, banz::core::ChainPoolLimits{},
                                                                     "fake card 0 host_shared")),
          cache(pool, *budget) {}
    FakePool                         pool;
    std::shared_ptr<ChainPoolBudget> budget;
    ImageCache                       cache;
};

// An arena of 8 MiB slabs drawn from `w`'s pool, under its budget when `with_budget`.
bool start_arena(HostEcbArena& arena, World& w, bool with_budget) {
    arena.set_budget(with_budget ? w.budget.get() : nullptr);
    arena.set_cpu_room([&w](size_t bytes) { return w.pool.take(bytes); });
    return arena.init_cpu(8u * kMiB, 0x0000100080000000ULL, 0x50000000u, 512u * kMiB);
}

void check_grows() {
    World w(128u * kMiB);
    {
        banz::core::StepScope s(w.budget.get());
        for (uint64_t k = 0u; k < 26u; ++k) (void)w.cache.add(k);  // 104 MiB of chains, idle from the next step
    }
    banz::core::StepScope s(w.budget.get());
    HostEcbArena          arena;
    const bool            init = start_arena(arena, w, true);
    size_t                staged = 0u;
    for (int i = 0; i < 24; ++i) staged += arena.alloc(2u * kMiB).valid() ? 1u : 0u;  // 48 MiB: 6 slabs
    check(init && staged == 24u && arena.slab_count() == 6u && w.cache.dropped > 0u && w.pool.peak <= 128u * kMiB,
          "grows: the arena takes " + std::to_string(arena.slab_count()) + " slabs of 8 MiB, " +
              std::to_string(w.cache.dropped) + " idle chain images freed first, pool peak " +
              std::to_string(w.pool.peak / kMiB) + " of 128 MiB, " + std::to_string(staged) + " of 24 images staged");
}

void check_full() {
    World                 w(64u * kMiB);
    banz::core::StepScope s(w.budget.get());
    HostEcbArena          arena;
    const bool            init = start_arena(arena, w, true);
    for (uint64_t k = 0u; k < 14u; ++k) (void)w.cache.add(k);  // in use this step: nothing to free
    size_t staged = 0u;
    for (int i = 0; i < 8; ++i) staged += arena.alloc(2u * kMiB).valid() ? 1u : 0u;
    const std::string& why = arena.last_refusal();
    check(init && staged == 4u && w.budget->stats().exhausted > 0u && w.cache.dropped == 0u &&
              why.find("host_shared full under the chain pool budget (fake card 0 host_shared)") != std::string::npos &&
              why.find("a slab of 8 MiB refused") != std::string::npos,
          "full: with every chain in use the slab is refused, " + std::to_string(staged) +
              " of 8 images staged, no crash: " + why);
}

void check_off() {
    World        w(16u * kMiB);
    HostEcbArena arena;
    const bool   init   = start_arena(arena, w, false);
    size_t       staged = 0u;
    for (int i = 0; i < 12; ++i) staged += arena.alloc(2u * kMiB).valid() ? 1u : 0u;
    check(init && staged == 8u && w.budget->stats().placed == 0u &&
              arena.last_refusal().find("host_shared slab allocation failed") != std::string::npos,
          "off: no budget, the pool's own refusal after " + std::to_string(staged) + " images: " +
              arena.last_refusal());
}

}  // namespace

int main() {
    check_grows();
    check_full();
    check_off();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
