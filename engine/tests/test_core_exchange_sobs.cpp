// CTest test_core_exchange_sobs: the core ring SOB slice plan (exchange_sobs.hpp) against the four card kSob planner
// from before the move (validate_and_plan_small_ring128_sobs at d119389, copied below as the oracle with its guards and
// bank counts as parameters), over SM 0 to 4, pool bases across the 2048 SOB groups and the 8191 limit, and pool sizes
// around the minimum, for rings of 128, 64 and 16 banks. The slice does not depend on the card count (one receive SOB
// a bank); it is run for TP1, TP2, TP4 and TP8 so that no TP is assumed. No card.
#include "banz/core/exchange_sobs.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace {

namespace core = banz::core;
namespace ir   = banz::inchain_roce;

int                     g_checks   = 0;
int                     g_failures = 0;
std::map<uint32_t, int> g_checks_per_tp;
uint32_t                g_tp = 0u;

void check(bool ok, const std::string& what) {
    ++g_checks;
    ++g_checks_per_tp[g_tp];
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL TP%u: %s\n", g_tp, what.c_str());
    }
}

// ---- oracle: kSob's planner, word for word but for the constants as parameters ----
template <uint32_t NB>
struct OldLayout {
    bool                      valid = false;
    uint32_t                  first = 0u, last = 0u, pre = 0u;
    std::array<uint16_t, NB>  sob_id{};
    std::array<uint64_t, NB>  sob_lbw64{};
    std::array<uint32_t, NB>  sob_lbw27{};
    std::array<uint32_t, NB>  sob_lbu32{};
    uint16_t                  pre_sob_id    = 0u;
    uint64_t                  pre_sob_lbw64 = 0u;
    uint32_t                  pre_sob_lbw27 = 0u;
    uint32_t                  pre_sob_lbu32 = 0u;
};

template <uint32_t NB>
bool old_plan(uint32_t sm_dcore, uint32_t pool_base_idx, uint32_t pool_size, const core::ExchangeSobPool& p,
              OldLayout<NB>& out) {
    out                      = OldLayout<NB>{};
    const uint32_t min_sobs  = p.low_guard + p.top_guard + p.first_ring_banks + 1u + p.first_ring_banks + NB + 1u;
    if (sm_dcore > ir::kG2MaxDcoreIndex) return false;
    if (pool_size < min_sobs) return false;
    if (pool_base_idx > ir::kG2MaxSobId) return false;
    const uint32_t large_sob_first = pool_base_idx + p.low_guard;
    const uint32_t small_sob_first = large_sob_first + (2u * p.first_ring_banks) + 1u;
    const uint32_t small_sob_last  = small_sob_first + (NB - 1u);
    const uint32_t small_pre_sob   = small_sob_last + 1u;
    const uint32_t top_guard_start = pool_base_idx + (pool_size - p.top_guard);
    if (small_pre_sob >= top_guard_start) return false;
    if (small_pre_sob > ir::kG2MaxSobId) return false;
    if ((large_sob_first >> ir::kG2SobBankGroupShift) != (small_pre_sob >> ir::kG2SobBankGroupShift)) return false;
    for (uint32_t b = 0u; b < NB; ++b) {
        const uint16_t sid = static_cast<uint16_t>(small_sob_first + b);
        out.sob_id[b]      = sid;
        if (!ir::compute_sm_sob_addrs(sm_dcore, sid, out.sob_lbw64[b], out.sob_lbw27[b], out.sob_lbu32[b]) ||
            !ir::validate_remote_sob_lbw27(out.sob_lbw27[b]) || out.sob_lbu32[b] == p.forbidden_lbu32) {
            out = OldLayout<NB>{};
            return false;
        }
    }
    out.pre_sob_id = static_cast<uint16_t>(small_pre_sob);
    if (!ir::compute_sm_sob_addrs(sm_dcore, out.pre_sob_id, out.pre_sob_lbw64, out.pre_sob_lbw27, out.pre_sob_lbu32) ||
        !ir::validate_remote_sob_lbw27(out.pre_sob_lbw27) || out.pre_sob_lbu32 == p.forbidden_lbu32) {
        out = OldLayout<NB>{};
        return false;
    }
    out.first = small_sob_first;
    out.last  = small_sob_last;
    out.pre   = small_pre_sob;
    out.valid = true;
    return true;
}

template <uint32_t NB>
bool same(const core::ExchangeRingSobs<NB>& g, const OldLayout<NB>& w) {
    return g.valid == w.valid && g.ring_sob_first == w.first && g.ring_sob_last == w.last && g.ring_pre_sob == w.pre &&
           g.sob_id == w.sob_id && g.sob_lbw64 == w.sob_lbw64 && g.sob_lbw27 == w.sob_lbw27 &&
           g.sob_lbu32 == w.sob_lbu32 && g.pre_sob_id == w.pre_sob_id && g.pre_sob_lbw64 == w.pre_sob_lbw64 &&
           g.pre_sob_lbw27 == w.pre_sob_lbw27 && g.pre_sob_lbu32 == w.pre_sob_lbu32;
}

template <uint32_t NB>
void check_ring(const core::ExchangeSobPool& p) {
    const uint32_t min_p = core::exchange_sob_pool_min(p, NB);
    for (uint32_t dcore = 0u; dcore <= 4u; ++dcore) {
        for (const uint32_t base : {0u, 1024u, 2048u - min_p, 2048u - min_p + 1u, 4096u, 8191u - min_p, 8007u, 8008u,
                                    8191u, 8192u}) {
            for (const uint32_t size : {min_p - 1u, min_p, min_p + 1u, 256u, 512u}) {
                core::ExchangeRingSobs<NB> got{};
                OldLayout<NB>              want{};
                const bool g = core::plan_exchange_ring_sobs<NB>(dcore, base, size, p, got);
                const bool w = old_plan<NB>(dcore, base, size, p, want);
                const std::string tag = std::to_string(NB) + " banks sm " + std::to_string(dcore) + " base " +
                                        std::to_string(base) + " size " + std::to_string(size);
                check(g == w && same(got, want), tag + ": slice equals the old planner");
                check(got.min_pool_sobs == min_p, tag + ": minimum pool reported");
                check(g == (got.reject_reason == nullptr), tag + ": a refusal names its reason");
            }
        }
    }
}

}  // namespace

int main() {
    const core::ExchangeSobPool four_card{16u, 16u, 24u, 0xFC107FE0u};  // kSob's pool (kSob's 202 SOB minimum)
    static_assert(core::exchange_sob_pool_min(core::ExchangeSobPool{16u, 16u, 24u, 0u}, 128u) == 202u,
                  "the four card pool needs 202 SOBs");
    for (const uint32_t ways : {1u, 2u, 4u, 8u}) {
        g_tp = ways;
        check_ring<128u>(four_card);
        check_ring<64u>(four_card);
        check_ring<16u>(core::ExchangeSobPool{8u, 8u, 8u, 0xFC107FE0u});
    }
    for (const auto& [tp, n] : g_checks_per_tp) std::printf("test_core_exchange_sobs: TP%u %d checks\n", tp, n);
    std::printf("test_core_exchange_sobs: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
