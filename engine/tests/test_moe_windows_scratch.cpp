// CTest moe_windows_scratch: BANZ_MOE_WINDOWS and BANZ_PROMPT_SCRATCH together. The runner's own grouped MoE call runs
// here on a card that is not open, so every launch of a window chain refuses in the middle of the piece. Routes come
// from the test, the region from a planted port; what the call asks of the region and writes to it is checked.
#include "banz_qwen4_p3_helpers.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using banz::core::ScratchRegion;
using banz_moe_mme::BlockScaleMode;
using banz_qwen4_p3::GroupedMoeContext;

constexpr uint32_t kH = 2048u, kI = 512u, kE = 256u, kK = 8u, kRows = 4096u;
constexpr uint64_t kRegion = 0x1001000400000000ULL, kDummy = 0x1001000010000000ULL, kText = 0x1001000020000000ULL,
                   kX = 0x1001010000000000ULL, kIds = 0x1001011000000000ULL, kW = 0x1001012000000000ULL,
                   kWeights = 0x1001013000000000ULL, kOut = 0x1001014000000000ULL, kChip = 0x1000300000010000ULL;
constexpr uint64_t kChipBytes = (48ULL << 20) - 65536ULL;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

uint64_t address(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }

// One grouped MoE call and what it did.
struct Session {
    ScratchRegion                    region{"test scratch", quiet()};
    GroupedMoeContext                ctx;
    ge::DirectScalCard               card;
    ge::MmeDescriptorCache           cache;
    std::vector<int32_t>             routes;
    std::vector<ge::TpcLaunchParams> launches; // of the card memory path

    static std::FILE* quiet() { return std::fopen("/dev/null", "w"); }
    explicit Session(uint64_t bytes) : routes(GroupedMoeContext::typical_routes_(kRows, kK, kE)) {
        ScratchRegion::Port port;
        port.alloc = [](uint64_t n, ScratchRegion::Block& out, std::string*) { out = {kRegion, n}; return true; };
        port.free  = [](const ScratchRegion::Block&) {};
        std::string err;
        check(region.reserve(port, bytes, &err), "the region is reserved");
        for (uint32_t m = 16u; m <= 256u; m += 16u) { // the matrix job shapes, as the runner's cache file has them
            for (const auto& [k_dim, n_dim] : {std::pair{kH, 2u * kI}, std::pair{kI, kH}}) {
                const ge::MmeShapeKey key{m, k_dim, n_dim, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
                ctx.bank.by_key.emplace(key, *cache.lookup_or_synthesize(key));
            }
        }
        const auto no_buffer = +[](void*, uint64_t, void**) { return 1; }; // where the card memory path ends here
        ctx.pool.api.scal_allocate_buffer = reinterpret_cast<decltype(ctx.pool.api.scal_allocate_buffer)>(no_buffer);
        ctx.pool_ready = true;
        ctx.region     = &region;
    }
    bool run(const char* windows, uint64_t chip_bytes, uint32_t rows = kRows) {
        banz_qwen4_p3::GroupedMoeRunOpts o;
        o.scale_mode = BlockScaleMode::kSramBf16Dequant;
        check(banz::core::parse_window_switch(windows, o.windows).empty(), std::string("switch ") + windows);
        o.window_region = {kChip, chip_bytes};
        const auto d2h  = [&](void* dst, uint64_t src, size_t n) {
            const bool ids = src >= kIds && src < kW;
            if (ids) std::memcpy(dst, reinterpret_cast<const char*>(routes.data()) + (src - kIds), n);
            else std::fill_n(static_cast<float*>(dst), n / 4u, 1.0f / float(kK));
            return true;
        };
        return ctx.try_run_layer(
            card, cache, kText, 1u, kText, 1u, kDummy, rows, kH, kI, kE, kK, kX, kIds, kW, kWeights, kWeights,
            kWeights, kWeights, kOut, o, [](const void*, uint64_t, size_t) { return true; }, d2h,
            [&](const ge::TpcLaunchParams& t, const char*) { launches.push_back(t); return true; },
            [](const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&) { return false; },
            [](uint64_t, ge::PreparedLaunch&) { return false; });
    }
    // The card memory path started (gather, then the expansion) and every address it takes in scratch is in the region.
    bool inside() const {
        for (const auto& t : launches) {
            for (const auto& x : t.tensors) {
                const uint64_t va = address(x);
                if (va >= kRegion && va < kX && va >= kRegion + region.bytes()) return false;
            }
        }
        return launches.size() == 2u;
    }
};

uint64_t typical(uint32_t rows) {
    return GroupedMoeContext::typical_scratch_bytes(rows, kK, kE, kH, kI, {BlockScaleMode::kSramBf16Dequant});
}

// The bytes the call takes for the test's own routes: read from the call itself in a region that is too small to run.
uint64_t need(bool windows, uint32_t rows) {
    Session s(4096u);
    (void)s.run(windows ? "3x6x3" : "off", kChipBytes, rows);
    return s.region.largest_need();
}

void check_both_on(uint64_t full, uint64_t lean) {
    Session s(typical(kRows));
    check(lean < full && full <= s.region.bytes(), "the piece needs " + std::to_string(lean >> 20) + " MiB with windows, " +
                                                       std::to_string(full >> 20) + " without; the region holds both");
    (void)s.run("3x6x3", kChipBytes);
    check(s.region.leases() == 2u && s.region.splits() == 0u && s.region.overlaps() == 0u,
          "windows refuse in the middle of the piece: the card memory path takes the region again, no split");
    check(s.region.largest_need() == full, "with its own full size");
    check(s.inside(), "and it launches inside the region");
    check(s.ctx.windows_refusal.find("not open") != std::string::npos, "the windows' reason is kept: " + s.ctx.windows_refusal);
}

void check_refused_at_plan(uint64_t full) {
    Session s(typical(kRows));
    (void)s.run("3x6x3", 1ULL << 20);
    check(s.region.leases() == 1u && s.region.largest_need() == full && s.region.splits() == 0u,
          "an on-chip region that is too small: one lease with the full size");
    check(s.ctx.windows_refusal.find("do not fit") != std::string::npos, "and its reason: " + s.ctx.windows_refusal);
    check(s.ctx.last_refusal != nullptr, "the call's own end has a reason too");
}

void check_off(uint64_t full) {
    Session s(typical(kRows));
    (void)s.run("off", kChipBytes);
    check(s.region.leases() == 1u && s.region.largest_need() == full && s.ctx.windows_refusal.empty(),
          "windows off: one lease with the full size, nothing refused");
}

// A region sized for 1,024 rows: the piece fits with windows, the path without them does not and splits.
void check_piece_over_the_region(uint64_t full, uint64_t lean) {
    Session s(typical(1024u));
    check(lean < s.region.bytes() && full > s.region.bytes(), "a region of " + std::to_string(s.region.bytes() >> 20) +
                                                                  " MiB holds the piece only with windows");
    (void)s.run("3x6x3", kChipBytes);
    check(s.region.leases() == 2u && s.region.splits() >= 1u && s.region.largest_need() == full,
          "windows run whole; refused in the middle, the path without them splits: " + std::to_string(s.region.splits()) + " splits");
    check(s.inside(), "and launches inside the region");
    Session off(typical(1024u));
    (void)off.run("off", kChipBytes);
    check(off.region.splits() == s.region.splits() && off.launches.size() == s.launches.size(),
          "split as it does with windows off");
}

// A region sized for windows would leave a refused piece no matrix path at all.
void check_region_does_not_shrink(uint64_t full, uint64_t lean) {
    const uint64_t before = typical(kRows);
    setenv("BANZ_MOE_WINDOWS", "3x6x3", 1);
    check(typical(kRows) == before, "BANZ_MOE_WINDOWS does not change the region's size");
    unsetenv("BANZ_MOE_WINDOWS");
    const uint32_t least = banz_qwen4_p3::kQwen4SramBf16CrossoverT;
    const uint64_t small = need(false, least);
    check(small > lean, "a region of " + std::to_string(lean >> 20) + " MiB would not hold a refused piece of " +
                            std::to_string(least) + " rows, the smallest: " + std::to_string(small >> 20) + " MiB");
    std::printf("SAVING region %.2f MiB, piece without windows %.2f MiB, with %.2f MiB\n", double(before) / 1048576.0,
                double(full) / 1048576.0, double(lean) / 1048576.0);
}

}  // namespace

int main() {
    for (const char* name : {"BANZ_MOE_DEDUP_DEQ", "BANZ_MOE_DUAL_PIPE", "BANZ_MOE_ECB_WORKER", "BANZ_MOE_ECB_SORT", "BANZ_MOE_FASTPIPE_SLIM"})
        setenv(name, "1", 1);
    setenv("BANZ_MOE_MAX_BUCKET_M", "256", 1);
    const uint64_t full = need(false, kRows), lean = need(true, kRows);
    check_both_on(full, lean);
    check_refused_at_plan(full);
    check_off(full);
    check_piece_over_the_region(full, lean);
    check_region_does_not_shrink(full, lean);
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
