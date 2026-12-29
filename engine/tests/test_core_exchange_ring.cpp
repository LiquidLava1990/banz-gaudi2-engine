// CTest test_core_exchange_ring: the core transport choices of one all-reduce call (exchange_ring.hpp) on TP1, TP2,
// TP4 and TP8, against the four card kSob rules from before the move (copied below as the oracle, the card count as
// a parameter): the HBM budget of a ring, the small ring choice and the TX stage choice. The two choices do not depend
// on the card count; they are still run on every TP so that no TP is assumed. No card.
#include "banz/core/exchange_ring.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace {

namespace core = banz::core;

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

// ---- oracle: kSob's rules at d119389 (compute_small_ring128_hbm_budget, select_ksob_small_ring128, the TX stage
// condition of precompile and the call path), word for word ----
struct OldBudget {
    uint64_t rx_bytes = 0u, tx_bytes = 0u, total_bytes = 0u;
};
OldBudget old_budget(uint32_t world_size, uint32_t num_banks, uint64_t slot_bytes) {
    const uint64_t peer_slots = (world_size > 1u) ? static_cast<uint64_t>(world_size - 1u) : 0ULL;
    const uint64_t rx         = static_cast<uint64_t>(num_banks) * peer_slots * slot_bytes;
    const uint64_t tx         = static_cast<uint64_t>(num_banks) * slot_bytes;
    return OldBudget{rx, tx, rx + tx};
}
bool old_small(uint64_t total_wire_bytes, bool is_rs_ag, bool small_ring128_active, uint64_t small_max) {
    return small_ring128_active && !is_rs_ag && total_wire_bytes > 0ULL && total_wire_bytes <= small_max;
}
bool old_tx_stage(bool bf16, bool defer, bool rs_ag, bool tx_sync, bool on, bool ready, uint64_t slot, uint64_t wire) {
    return !bf16 && !defer && !rs_ag && tx_sync && on && ready && slot > 0u && wire <= slot;
}

void check_budget(uint32_t ways) {
    for (const uint32_t banks : {1u, 16u, 128u}) {
        for (const uint64_t slot : {uint64_t{65536u}, uint64_t{3u} << 20}) {
            const core::ExchangeRingBudget got  = core::exchange_ring_budget(ways, banks, slot);
            const OldBudget                want = old_budget(ways, banks, slot);
            check(got.rx_bytes == want.rx_bytes && got.tx_bytes == want.tx_bytes && got.total_bytes == want.total_bytes,
                  "budget banks " + std::to_string(banks) + " slot " + std::to_string(slot));
        }
    }
    const core::ExchangeRingBudget small = core::exchange_ring_budget(ways, 128u, 65536u);
    check(small.rx_bytes == uint64_t(ways - 1u) * 8u * 1024u * 1024u, "small ring: 8 MiB of receive slots a peer");
    check(small.tx_bytes == 8u * 1024u * 1024u, "small ring: 8 MiB of send slots");
}

void check_choices() {
    const uint64_t kMax = 65536u;
    for (const uint64_t wire : {uint64_t{0u}, uint64_t{2u}, uint64_t{4096u}, uint64_t{61440u}, kMax, kMax + 2u,
                                uint64_t{81920u}, uint64_t{3u} << 20}) {
        for (int bits = 0; bits < 64; ++bits) {
            const bool b0 = bits & 1, b1 = bits & 2, b2 = bits & 4, b3 = bits & 8, b4 = bits & 16, b5 = bits & 32;
            const std::string tag = "wire " + std::to_string(wire) + " bits " + std::to_string(bits);
            check(core::exchange_small_ring(wire, b0, b1, kMax) == old_small(wire, b0, b1, kMax), tag + ": small ring");
            for (const uint64_t slot : {uint64_t{0u}, uint64_t{65536u}, uint64_t{524288u}}) {
                const core::ExchangeTxFacts f{b0, b1, b2, b3, b4, b5, slot, wire};
                // Empty chunks are rejected before dispatch, even with a nonempty slot.
                check(core::exchange_tx_stage(f) == (wire != 0u && old_tx_stage(b0, b1, b2, b3, b4, b5, slot, wire)),
                      tag + " slot " + std::to_string(slot) + ": TX stage");
            }
        }
    }
}

void check_tp4_stage() {
    constexpr uint64_t mib = 1u << 20;
    check(core::exchange_ring_budget(4, 16, 5 * mib).rx_bytes == 240 * mib, "5 MiB peer slots");
    check(core::exchange_ring_budget(4, 16, 524288).tx_bytes == 8 * mib, "separate 512 KiB TX slots");
    core::ExchangeTxFacts f{false, false, false, true, true, true, 65536, 65536, 524288};
    check(core::exchange_small_ring(f.wire_bytes, false, true, 65536) && core::exchange_tx_stage(f),
          "64 KiB fits the small ring even at the three-link threshold");
    f.stage_max_bytes = 4096;
    check(!core::exchange_tx_stage(f), "small ring cannot override a 4 KiB stage limit");
    f.tx_slot_bytes = 524288;
    f.wire_bytes = 524288;
    f.stage_max_bytes = 524287;
    check(!core::exchange_tx_stage(f), "256-byte alignment cannot round the policy limit up");
    f.stage_max_bytes = 524288;
    check(core::exchange_tx_stage(f), "one hop at the limit if scatter-gather is unavailable");
    f.wire_bytes += 2;
    check(!core::exchange_tx_stage(f), "one element past the TX slot");
    f.wire_bytes = 262144;
    f.scatter_gather = true;
    check(!core::exchange_tx_stage(f), "RS+AG at 256 KiB bypasses EDMA");
    f.scatter_gather = false;
    f.wire_bytes = 24 * 5120 * 2;
    check(core::exchange_tx_stage(f), "native BF16 one-hop payload with TX sync");
    f.bf16_wire = true;
    check(!core::exchange_tx_stage(f), "FP32 cast to BF16 already owns its send slot");
    f.bf16_wire = false;
    f.defer_reduce = true;
    check(!core::exchange_tx_stage(f), "Direct-RX fused reduction skips EDMA");
    f.defer_reduce = false;
    f.stage_max_bytes = 0;
    check(!core::exchange_tx_stage(f), "zero policy limit disables staging");
}

}  // namespace

int main() {
    static_assert(core::exchange_ring_budget(4u, 128u, 65536u).total_bytes == 32ull * 1024u * 1024u,
                  "four cards: the small ring is 24 MiB receive plus 8 MiB send");
    static_assert(core::exchange_ring_budget(1u, 128u, 65536u).rx_bytes == 0u, "one card: no receive slot");
    for (const uint32_t ways : {1u, 2u, 4u, 8u}) {
        g_tp = ways;
        check_budget(ways);
        check_choices();
        if (ways == 4u) check_tp4_stage();
    }
    for (const auto& [tp, n] : g_checks_per_tp) std::printf("test_core_exchange_ring: TP%u %d checks\n", tp, n);
    std::printf("test_core_exchange_ring: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
