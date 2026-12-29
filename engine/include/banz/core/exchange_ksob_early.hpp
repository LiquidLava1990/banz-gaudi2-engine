// Second hop of the MoE all-reduce sent inside the shared expert (BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_EARLY, default 0).
//
// The split MoE all-reduce (BANZ_DSV41_ROCE_KSOB_SPLIT_FFN) sends its first hop after moe_combine and does all the
// rest (sum of this card's quarter, second hop, cast to FP32) after the shared expert, so the second hop's flight shows.
// With the switch on, the sum and the second hop's doorbells go right after the shared expert's up matrix. The wait for
// the second hop and the cast stay after its down matrix. Same launches on the same bytes, only their place moves.
// The two command buffers and the place come from the core (banz/core/exchange_early.hpp); this file keeps the switch,
// the op names and the guards.
//
// What could go wrong, and the guard:
//   - The network reads this card's quarter before the sum wrote it: the doorbells keep their pre_sig fence, a TPC
//     signal queued behind the sum.
//   - A peer's quarter lands in a buffer still in use: a peer sends hop 2 only after its sum, which needs hop 1 of this
//     card, which this card sends after its previous all-reduce ended (compute0 runs in order). Same chain as before.
//   - The cast reads quarters that have not landed: its own fence on the bank's second-hop counter, as before.
//   - The shared expert's data: the sum reads the receive bank and writes the all-reduce's own HBM buffer. It touches
//     neither SRAM nor the shared expert's tensors, and compute0 keeps up -> sum -> mid -> down in order.
//   - Only the two-hop BF16 form is moved. Every other form keeps its single finish.
#pragma once

#include "banz/core/exchange_early.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace banz::dsv41::ksob_early {

inline constexpr std::string_view kSendAfterOp = "dsv4_shared_up";
inline constexpr std::string_view kReduceOp    = "ffn_allreduce";
inline constexpr uint32_t         kNoSend      = ::banz::core::kExchangeNoSend;

inline bool parse_switch(const char* text) noexcept {
    return text != nullptr && text[0] == '1' && text[1] == '\0';
}

inline bool switch_on() noexcept {
    static const bool on = parse_switch(std::getenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_EARLY"));
    return on;
}

using SecondHop = ::banz::core::ExchangeSecondHop;

inline bool build_second_hop(const inchain_roce::KsobCcbBuildSpec& hop, const inchain_roce::KsobReduceEcbSpec& cast,
                             SecondHop& out, std::string* err) {
    return ::banz::core::build_exchange_second_hop(hop, cast, out, err);
}

// Dispatch index of the last shared up launch between `kick_op` and the all-reduce of `layer`, else kNoSend.
inline uint32_t send_after(const std::vector<OpDispatchRecord>& ops, int32_t layer, std::string_view kick_op) {
    return ::banz::core::exchange_send_after(ops, layer, kick_op, kSendAfterOp, kReduceOp);
}

} // namespace banz::dsv41::ksob_early
