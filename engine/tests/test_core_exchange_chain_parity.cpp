// CTest test_core_exchange_chain_parity: on four cards the core emitter's chain compiles to the same TPC image bytes
// as the single chain sum's in-chain all-reduce of 1 to 6 rows (append_chain_sum), for every rank, slot and TX sync
// choice. So with the core path on, those launches stay byte equal; with it off nothing changes at all.
#include "banz/core/exchange_chain.hpp"

#include "banz_dsv41_direct_decode.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sc  = banz::core::chain;
namespace icr = banz::inchain_roce;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kHbm    = 0x1001000100000000ull;
constexpr uint32_t kWorld  = 4u;
constexpr uint32_t kNumTpc = 24u;
constexpr uint32_t kRows    = 6u;
// The SOB plan of the 1 to 6 row single chain: reduce wait, done, producer.
constexpr int32_t kArWait = 13;
constexpr int32_t kDone   = 14;
constexpr int32_t kProd   = 15;

ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = kNumTpc;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

// Endpoints as the card lists them: link by link, peer by peer.
std::vector<banz::core::ExchangeEndpoint> endpoints(uint32_t rank) {
    std::vector<banz::core::ExchangeEndpoint> eps;
    uint32_t                                  idx = 0u;
    for (uint32_t link = 0u; link < banz::kG2LinksPerPeer; ++link) {
        for (uint32_t peer = 0u; peer < kWorld; ++peer) {
            if (peer == rank) continue;
            eps.push_back({peer, link, icr::kG2Nic0Umr0Doorbell0Base + idx * icr::kG2NicUmrPageStride,
                           (idx << 24u) | (2000u + idx)});
            ++idx;
        }
    }
    return eps;
}

sc::SumChainCard old_binding(uint32_t rank, bool tx_sync) {
    sc::SumChainCard b{};
    b.rank                = rank;
    b.world_size          = kWorld;
    b.provisioned_links   = banz::kG2LinksPerPeer;
    b.small_ring128_ready = true;
    b.tx_sync_cfg         = tx_sync;
    b.has_rwq             = true;
    const auto eps        = endpoints(rank);
    b.num_endpoints       = static_cast<uint32_t>(eps.size());
    for (size_t i = 0u; i < eps.size(); ++i) {
        b.ep_db_fifo_lbw64[i] = eps[i].db_fifo_lbw64;
        b.ep_db_dw1[i]        = eps[i].dw1;
    }
    for (uint32_t k = 0u; k < sc::kSumChainRingBanks; ++k) b.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    return b;
}

sc::SumChainPlan old_plan(uint32_t elems) {
    sc::SumChainPlan p{};
    p.world_size       = kWorld;
    p.sums_per_step    = 80u;
    p.max_rows         = kRows;
    p.ring_banks       = sc::kSumChainRingBanks;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = elems;
    p.num_tpc          = kNumTpc;
    p.sobs             = sc::SumChainSobs{kArWait, kDone, kProd};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

banz::core::ExchangeChainBinding new_binding(const sc::SumChainCard& o, const sc::SumChainPlan& p, uint32_t slot,
                                             uint64_t src, uint64_t dst, bool eff_tx_sync) {
    banz::core::ExchangeChainBinding b{};
    b.rx_sob_by_signal   = {o.small_sob_id[slot % p.ring_banks]};
    b.tx_sync            = eff_tx_sync;
    b.endpoints          = endpoints(o.rank);
    b.reduce.text_va     = p.reduce.hbm_va;
    b.reduce.code_hash   = p.reduce.code_hash;
    b.reduce.num_tpc     = kNumTpc;
    b.input_va           = src;
    b.output_va          = dst;
    for (uint32_t r = 0u; r < kWorld; ++r) b.slot_va.push_back(sc::make_sum_reduce_sentinel(slot, r, kWorld));
    b.producer_wait_mask = 1u << kProd;
    b.prev               = banz::core::ExchangePrev::kSameChain;  // prev_chain set by the caller
    b.ar_sob_slot        = static_cast<uint8_t>(kArWait);
    b.done_sob_slot      = static_cast<uint8_t>(kDone);
    b.ar_index           = slot;
    return b;
}

bool compile(const std::vector<ge::ChainOpSpec>& ops, ge::CompiledChainImages& img, std::string* err) {
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    return ge::compile_chain_images(ops, sm1_sync(), opts, img, err);
}

void check_case(uint32_t rank, uint32_t rows, uint32_t slot, bool tx_sync) {
    const std::string tag = "r" + std::to_string(rank) + " rows " + std::to_string(rows) + " slot " +
                            std::to_string(slot) + (tx_sync ? " tx" : " rx");
    const uint32_t    elems = rows * 5120u;
    const uint64_t    src   = kHbm + 0x01000000ull;
    const uint64_t    dst   = kHbm + 0x02000000ull;
    const auto        ob    = old_binding(rank, tx_sync);
    const auto        op    = old_plan(elems);
    std::vector<ge::ChainOpSpec>         old_ops;
    std::vector<ge::RoceInChainArOpSpec> old_specs;
    old_specs.reserve(2u);
    std::string err;
    // Two exchanges back to back in one chain. Today's second op gets the same wait the core adds: the producer and
    // the previous exchange's done slot (signalled by the first exchange's reduce, so the wait is compiled in).
    const uint32_t prod = 1u << kProd;
    const uint32_t hold = prod | (1u << kDone);
    check(sc::append_chain_sum(old_ops, old_specs, ob, op, slot, src, dst, prod, &err) &&
              sc::append_chain_sum(old_ops, old_specs, ob, op, slot, src, dst, hold, &err),
          tag + ": old ops (" + err + ")");
    bool eff = false;
    icr::resolve_ksob_effective_tx_sync(tx_sync, true, src, dst, uint64_t(elems) * 2u, eff, nullptr);
    banz::core::CardLayout layout{};
    banz::core::make_layout({banz::core::LayoutKind::kTensor, kWorld}, rank, layout, nullptr);
    banz::core::ExchangeRequest req{};
    req.numel = elems;
    banz::core::ExchangePlan  plan{};
    banz::core::ExchangeChain prev;
    banz::core::ExchangeChain chain;
    banz::core::ExchangeChainBinding first = new_binding(ob, op, slot, src, dst, eff);
    first.prev                             = banz::core::ExchangePrev::kNone;
    banz::core::ExchangeChainBinding next  = new_binding(ob, op, slot, src, dst, eff);
    next.prev_chain                        = &prev;
    check(banz::core::make_exchange_plan(layout, req, plan, &err) &&
              banz::core::emit_exchange_chain(plan, 2u, first, prev, &err) &&
              banz::core::emit_exchange_chain(plan, 2u, next, chain, &err),
          tag + ": new ops (" + err + ")");
    ge::CompiledChainImages a{};
    ge::CompiledChainImages b{};
    std::vector<ge::ChainOpSpec> new_ops = prev.ops;
    new_ops.insert(new_ops.end(), chain.ops.begin(), chain.ops.end());
    check(compile(old_ops, a, &err) && compile(new_ops, b, &err), tag + ": both compile (" + err + ")");
    check(!a.tpc_img.empty() && a.tpc_img == b.tpc_img, tag + ": TPC image bytes equal");
    check(a.mme_img == b.mme_img && a.used_sobs == b.used_sobs, tag + ": MME image and SOBs equal");
}

}  // namespace

int main() {
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        for (uint32_t rows = 1u; rows <= kRows; ++rows) {
            for (const uint32_t slot : {0u, 7u, 79u}) {
                check_case(rank, rows, slot, false);
                check_case(rank, rows, slot, true);
            }
        }
    }
    std::printf("test_core_exchange_chain_parity: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
