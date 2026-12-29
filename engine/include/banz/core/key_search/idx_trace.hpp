#pragma once
// Trace builds only (BANZ_DEVICE_TIMELINE): the active indexer ops (idx_score_bf16, idx_select_bf16,
// idx_emit_i32, dsa_kpool_topk and the candidate pair) normally run as single prepared TPC launches, which the
// device timeline never stamps. With BANZ_DSV41_IDX_TRACE_CHAIN=1 each such launch goes out as a one-op temp chain
// instead, so a capture window stamps its start and end. Device work is the same op with the same params; only
// host submit cost changes, so read device durations, not host times. Release builds compile none of this.
#ifdef BANZ_DEVICE_TIMELINE

#include "banz/core/switch_text.hpp"
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::key_search::idx_trace {

inline bool on() noexcept {
    static const bool v = [] {
        return ::banz::core::sw::is_one("BANZ_DSV41_IDX_TRACE_CHAIN");
    }();
    return v;
}

// One TPC op as a temp chain, ordered behind earlier submissions like the prepared launch it replaces.
inline bool launch(::ge::DirectScalCard& dev, const ::ge::TpcLaunchParams& p, bool async_launch, std::string* err) {
    std::vector<::ge::ChainOpSpec> ops(1);
    ops[0].engine_group = ::ge::kScalGroupTpc;
    ops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
    ops[0].signal_after = true;
    ops[0].tpc          = p;
    const ::ge::ChainBuildOptions opts = ::banz::core::chain::step_chain_opts();
    return async_launch ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                        : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
}

} // namespace banz::core::key_search::idx_trace

#endif
