// CTest core_sum_chain_card: the sum chain card binding filled from a card exchange that exports an in chain
// hardware spec (endpoints, doorbells, ring SOBs, reduce kernel) and stages in chain sum batches. Every field comes
// over; prepare, commit and abort go to the exchange (commit with the card's last chain target); an exchange without
// a spec is refused with the reason. A fake exchange stands in for the card one. Model free.
#include "banz/core/chain/sum_chain_card.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sc = banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct FakeKernel {
    uint64_t va        = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    bool     valid() const noexcept { return va != 0ULL; }
    uint64_t dev_va() const noexcept { return va; }
};

struct FakeExchange {
    struct KsobInChainHardwareSpec {
        uint32_t rank = 0u, world_size = 0u, sm_dcore = 1u, provisioned_links = 0u, single_link_bytes = 0u;
        bool     small_ring128_ready = false, tx_sync_cfg = true, has_rwq = false;
        uint32_t num_endpoints = 0u, min_fifo_usable_credits = 0u;
        std::array<uint64_t, 12> ep_db_fifo_lbw64{};
        std::array<uint32_t, 12> ep_db_dw1{};
        std::array<uint16_t, 128> small_sob_id{};
        std::array<uint64_t, 128> small_sob_lbw64{};
        uint64_t   small_rx_peer_stride_bytes = 65536ULL;
        FakeKernel bf16_reduce_kernel{};
    };
    struct KsobInChainArSlotPatch {
        uint32_t bank = 0u;
        uint16_t rx_sob_id = 0u, wait_target = 0u;
        uint64_t rx_sob_lbw64 = 0ULL;
        uint32_t num_doorbells = 0u;
        std::array<uint32_t, 12> dw0{};
        std::array<uint64_t, 4>  rank_rx_va{};
        uint64_t peers_base_va = 0ULL;
    };

    bool        has_spec = true;
    uint32_t    prepared = 0u;
    uint64_t    target   = 0ULL;
    std::string aborted;

    bool export_inchain_hw_spec(KsobInChainHardwareSpec& o) const noexcept {
        if (!has_spec) return false;
        o            = KsobInChainHardwareSpec{};
        o.rank       = 2u;
        o.world_size = 4u;
        o.sm_dcore   = 1u;
        o.provisioned_links       = 3u;
        o.single_link_bytes       = 16384u;
        o.small_ring128_ready     = true;
        o.has_rwq                 = true;
        o.num_endpoints           = 9u;
        o.min_fifo_usable_credits = 61u;
        for (uint32_t i = 0u; i < 9u; ++i) {
            o.ep_db_fifo_lbw64[i] = 0x9000000000ull + i * 0x1000u;
            o.ep_db_dw1[i]        = 0x01000000u | i;
        }
        for (uint32_t b = 0u; b < 128u; ++b) {
            o.small_sob_id[b]    = static_cast<uint16_t>(2100u + b);
            o.small_sob_lbw64[b] = 0x7000000000ull + b * 4u;
        }
        o.bf16_reduce_kernel = FakeKernel{0x1001000100000000ull, 0xC0DEu, true};
        return true;
    }
    bool prepare_inchain_ar_batch(const uint64_t*, const uint64_t*, uint32_t n, size_t, bool,
                                  std::vector<KsobInChainArSlotPatch>& out, std::string*) {
        out.assign(n, KsobInChainArSlotPatch{});
        for (uint32_t k = 0u; k < n; ++k) {
            out[k].bank          = prepared + k;
            out[k].rx_sob_id     = static_cast<uint16_t>(2100u + k);
            out[k].wait_target   = 18u;
            out[k].rx_sob_lbw64  = 0x7000000000ull + k * 4u;
            out[k].num_doorbells = 9u;
            out[k].dw0[8]        = 0xAB08u;
            out[k].rank_rx_va[3] = 0x5555000ull + k;
            out[k].peers_base_va = 0x6666000ull;
        }
        prepared += n;
        return true;
    }
    void record_inchain_ar_batch_target(const std::vector<KsobInChainArSlotPatch>& p, uint64_t t) {
        target = t + p.size();
    }
    void signal_external_abort(const std::string& why) noexcept { aborted = why; }
};

void check_bind() {
    FakeExchange             ex;
    sc::SumChainCard         card{};
    sc::SumChainReduceKernel red{};
    std::string              err;
    const bool ok = sc::bind_sum_chain_card(ex, [] { return uint64_t{100u}; }, card, red, &err);
    check(ok, "binds (" + err + ")");
    check(card.rank == 2u && card.world_size == 4u && card.provisioned_links == 3u && card.single_link_bytes == 16384u &&
              card.small_ring128_ready && card.has_rwq && card.num_endpoints == 9u &&
              card.min_fifo_usable_credits == 61u && card.small_rx_peer_stride_bytes == 65536ull,
          "card facts come over");
    check(card.ep_db_fifo_lbw64[8] == 0x9000008000ull && card.ep_db_dw1[8] == 0x01000008u &&
              card.small_sob_id[127] == 2227u && card.small_sob_lbw64[127] == 0x7000000000ull + 508u,
          "doorbells and ring SOBs come over");
    check(red.hbm_va == 0x1001000100000000ull && red.code_hash == 0xC0DEu && red.small_vlm, "reduce kernel comes over");
    check(card.valid(&err), "bound card is valid (" + err + ")");
    std::vector<sc::SumChainSlotPatch> patches;
    const uint64_t src[2] = {1u, 2u};
    check(card.prepare_batch_fn(src, src, 2u, 2048u, patches, &err) && patches.size() == 2u &&
              patches[1].bank == 1u && patches[1].wait_target == 18u && patches[1].num_doorbells == 9u &&
              patches[1].dw0[8] == 0xAB08u && patches[1].rank_rx_va[3] == 0x5555001ull &&
              patches[1].rx_sob_lbw64 == 0x7000000004ull,
          "prepare goes to the exchange and every patch field comes back");
    card.commit_target_fn(patches);
    check(ex.target == 102u, "commit records the card's last chain target");
    card.abort_collective_fn("why");
    check(ex.aborted == "why", "abort goes to the exchange");
    ex.has_spec = false;
    sc::SumChainCard none{};
    check(!sc::bind_sum_chain_card(ex, [] { return uint64_t{0u}; }, none, red, &err) &&
              err.find("in chain") != std::string::npos,
          "an exchange without a spec is refused with the reason");
}

}  // namespace

int main() {
    check_bind();
    std::printf("core_sum_chain_card: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
