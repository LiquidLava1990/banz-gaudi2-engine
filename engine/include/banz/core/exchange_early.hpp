#pragma once
// Core exchange between cards: the early send of a two hop sum's second hop, for any card count. The second hop of a
// split sum (first hop, then a sum of this card's share, then the second hop, then a cast) is built as two command
// buffers instead of one: a send (the doorbells, fenced behind the sum's signal) placed right after an op the model
// names, and a finish (the wait for every peer's share, the counter reset, the cast) left where the one piece form
// stood. Same launches on the same bytes; only the send moves. The guards (why moving the send is safe) stay with the
// model that names the ops, which knows what runs between them.
// Room left for the plan-hold rule: the send returns before its doorbells' writes have landed; when the rule "a buffer
// that is still being sent is never reused" moves here, that fact belongs to ExchangeSecondHop's send.

#include "banz/roce_inchain_doorbell.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kExchangeNoSend = 0xFFFFFFFFu;

// The second hop as two command buffers.
struct ExchangeSecondHop {
    inchain_roce::KsobCcbBuildResult send{};    // fence behind the sum, then the doorbells
    inchain_roce::KsobCcbBuildResult finish{};  // wait for the peers' shares, counter reset, cast
};

// `hop` is the spec of the one piece second hop, `cast` the launch of the cast that follows it. Refused when the
// doorbells have no fence behind the sum, or when there are no doorbells (one card has no second hop).
inline bool build_exchange_second_hop(const inchain_roce::KsobCcbBuildSpec& hop,
                                      const inchain_roce::KsobReduceEcbSpec& cast, ExchangeSecondHop& out,
                                      std::string* err) {
    if (hop.doorbells == nullptr || hop.num_doorbells == 0u) {
        if (err != nullptr) *err = "early second hop: no doorbells (one card has no second hop)";
        return false;
    }
    if (!hop.pre_sig.enabled) {
        if (err != nullptr) *err = "early second hop: the doorbells need the pre_sig fence behind the sum";
        return false;
    }
    inchain_roce::KsobCcbBuildSpec finish = hop;
    finish.doorbells     = nullptr;
    finish.num_doorbells = 0u;
    finish.pre_sig       = {};
    finish.reduce        = cast;
    return inchain_roce::build_ksob_split_kick_ccb(hop, out.send, err) &&
           inchain_roce::build_ksob_split_finish_ccb(finish, out.finish, err);
}

// The dispatch index of the last `send_after_op` launch of `layer` between `kick_op` and `reduce_op`, else
// kExchangeNoSend (no kick, no reduce, or no such launch between them).
inline uint32_t exchange_send_after(const std::vector<OpDispatchRecord>& ops, int32_t layer, std::string_view kick_op,
                                    std::string_view send_after_op, std::string_view reduce_op) {
    uint32_t at     = kExchangeNoSend;
    bool     kicked = false;
    for (const OpDispatchRecord& op : ops) {
        if (op.layer_idx != layer) continue;
        if (op.op_name == kick_op) kicked = true;
        else if (kicked && op.op_name == send_after_op) at = op.dispatch_idx;
        else if (kicked && op.op_name == reduce_op) return at;
    }
    return kExchangeNoSend;
}

}  // namespace banz::core
