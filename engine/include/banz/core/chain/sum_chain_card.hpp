// Core step chain: the sum chain card binding from a card exchange. An exchange that exports an in chain hardware
// spec (export_inchain_hw_spec: endpoints, doorbells, receive SOB ring, reduce kernel) and stages in chain sum batches
// (prepare_inchain_ar_batch, record_inchain_ar_batch_target, signal_external_abort) fills a SumChainCard and the
// reduce kernel of a SumChainPlan. Any model's chain binds the same way. Header only, no switch.
#pragma once

#include "banz/core/chain/dual_microbatch.hpp"
#include "banz/core/chain/sum_chain.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// Bind before engine init. Exchange and encoder outlive the backend. agree() votes
// even on a local decline. begin() zeroes the four SOBs behind a prior-step drain.
template<class Backend, class Exchange, class Encoder>
void bind_dual_microbatch_card(Backend& backend, Exchange& exchange, Encoder& encoder) {
    backend.dual_microbatch_fn = [&exchange, &encoder](const auto& req, uint32_t layers, uint32_t hidden,
                                                      auto& stats, std::string* err, bool eligible) {
        return dual_mb::execute(exchange, encoder, req, layers, hidden, stats, err, eligible);
    };
}

namespace detail_sum_chain_card {

template <typename Spec>
void copy_facts(const Spec& hw, SumChainCard& out) {
    out.rank                       = hw.rank;
    out.world_size                 = hw.world_size;
    out.sm_dcore                   = hw.sm_dcore;
    out.provisioned_links          = hw.provisioned_links;
    out.single_link_bytes          = hw.single_link_bytes;
    out.small_ring128_ready        = hw.small_ring128_ready;
    out.tx_sync_cfg                = hw.tx_sync_cfg;
    out.has_rwq                    = hw.has_rwq;
    out.num_endpoints              = hw.num_endpoints;
    out.min_fifo_usable_credits    = hw.min_fifo_usable_credits;
    out.small_rx_peer_stride_bytes = hw.small_rx_peer_stride_bytes;
    const size_t eps = std::min<size_t>({hw.num_endpoints, hw.ep_db_fifo_lbw64.size(), kSumChainMaxDoorbells});
    for (size_t i = 0u; i < eps; ++i) {
        out.ep_db_fifo_lbw64[i] = hw.ep_db_fifo_lbw64[i];
        out.ep_db_dw1[i]        = hw.ep_db_dw1[i];
    }
    const size_t banks = std::min<size_t>(hw.small_sob_id.size(), kSumChainRingBanks);
    for (size_t b = 0u; b < banks; ++b) {
        out.small_sob_id[b]    = hw.small_sob_id[b];
        out.small_sob_lbw64[b] = hw.small_sob_lbw64[b];
    }
}

template <typename Raw>
void copy_patch(const Raw& raw, SumChainSlotPatch& p) {
    p.bank          = raw.bank;
    p.rx_sob_id     = raw.rx_sob_id;
    p.wait_target   = raw.wait_target;
    p.rx_sob_lbw64  = raw.rx_sob_lbw64;
    p.num_doorbells = raw.num_doorbells;
    const size_t dbs = std::min<size_t>({raw.num_doorbells, raw.dw0.size(), kSumChainMaxDoorbells});
    for (size_t d = 0u; d < dbs; ++d) p.dw0[d] = raw.dw0[d];
    const size_t ranks = std::min<size_t>(raw.rank_rx_va.size(), kSumChainMaxCards);
    for (size_t r = 0u; r < ranks; ++r) p.rank_rx_va[r] = raw.rank_rx_va[r];
}

}  // namespace detail_sum_chain_card

// Fills `out` and `reduce` from `exchange`; `last_target()` gives the card's last launched chain target for the commit.
// The exchange must outlive the card binding.
template <typename Exchange, typename LastTarget>
bool bind_sum_chain_card(Exchange& exchange, LastTarget last_target, SumChainCard& out, SumChainReduceKernel& reduce,
                         std::string* err = nullptr) {
    using Spec  = typename Exchange::KsobInChainHardwareSpec;
    using Patch = typename Exchange::KsobInChainArSlotPatch;
    Spec hw{};
    if (!exchange.export_inchain_hw_spec(hw)) {
        if (err != nullptr) *err = "sum chain card: the exchange exports no in chain spec (small ring off or card count)";
        return false;
    }
    out = SumChainCard{};
    detail_sum_chain_card::copy_facts(hw, out);
    reduce = SumChainReduceKernel{};
    if (hw.bf16_reduce_kernel.valid()) {
        reduce = SumChainReduceKernel{hw.bf16_reduce_kernel.dev_va(), hw.bf16_reduce_kernel.code_hash,
                                      hw.bf16_reduce_kernel.small_vlm};
    }
    Exchange* ex         = &exchange;
    out.prepare_batch_fn = [ex](const uint64_t* src, const uint64_t* dst, uint32_t n, size_t elems,
                                std::vector<SumChainSlotPatch>& patches, std::string* e) -> bool {
        std::vector<Patch> raw;
        if (!ex->prepare_inchain_ar_batch(src, dst, n, elems, /*direct_rx_mode=*/false, raw, e)) return false;
        patches.assign(raw.size(), SumChainSlotPatch{});
        for (size_t k = 0u; k < raw.size(); ++k) detail_sum_chain_card::copy_patch(raw[k], patches[k]);
        return true;
    };
    out.commit_target_fn = [ex, last_target](const std::vector<SumChainSlotPatch>& patches) {
        std::vector<Patch> raw(patches.size());
        for (size_t k = 0u; k < patches.size(); ++k) raw[k].bank = patches[k].bank;
        ex->record_inchain_ar_batch_target(raw, last_target());
    };
    out.abort_collective_fn = [ex](const std::string& why) { ex->signal_external_abort(why); };
    return true;
}

}  // namespace banz::core::chain
