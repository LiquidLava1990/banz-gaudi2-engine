// SPDX-License-Identifier: Apache-2.0
#pragma once
// The step behind the expert pick in the front of an expert layer, done on the card: core_moe_route_bucket_oncard reads
// the router's picks and writes the tables the expert launches read (row tokens, weights and experts, the row of every
// pick) into card memory, with a plan table beside them. MOE_ONCARD_ROUTE_ABI.md is the kernel's contract; the numbers
// here are its host side. No switch.
#include "banz/hw_direct_scal.hpp"

#include <cstdint>

namespace banz::core::chain {

inline constexpr const char* kRouteBucketKernel = "core_moe_route_bucket_oncard";
inline constexpr const char* kRouteBucketFile   = "core_moe_route_bucket_oncard.o";

inline constexpr uint32_t kRouteBucketMagic     = 0x4D524231u;  // "MRB1": the contract's version is its last letter
inline constexpr uint32_t kRouteBucketMaxExpert = 384u;
inline constexpr uint32_t kRouteBucketMaxRows   = 256u;
inline constexpr uint32_t kRouteBucketMaxTopK   = 16u;

// Lines of the plan table, each `route_bucket_line(n_local)` words.
enum RouteBucketLine : uint32_t {
    kRouteHead = 0u,  // RouteBucketHead, zeros behind it
    kRouteCounts,     // routed rows of the expert
    kRouteRowOff,     // its first row, -1 without rows
    kRouteSkip,       // 1: no rows, nothing to launch
    kRouteKeep,       // bit 0: rows now, bit 1: rows the last time as well (worth keeping resident)
    kRouteLines
};

enum RouteBucketStatus : int32_t { kRouteOk = 0, kRouteOverCap = 1, kRouteBadArgs = 2 };

struct RouteBucketHead {
    uint32_t magic         = 0u;
    int32_t  status        = kRouteBadArgs;
    uint32_t seq           = 0u;  // the launch's own number, so an older table is never taken for this one
    uint32_t routed        = 0u;  // picks of this card's experts
    uint32_t total_rows    = 0u;  // rows with their pads
    uint32_t active        = 0u;
    uint32_t skipped       = 0u;
    int32_t  first_bad_row = -1;  // the first row with a weight that is not finite
    uint32_t bad_rows      = 0u;
    uint32_t kept          = 0u;  // experts whose keep word is 3
    uint32_t layout_sum    = 0u;  // route_bucket_layout_term over the active experts
};
static_assert(sizeof(RouteBucketHead) == 44u);

inline constexpr uint32_t route_bucket_line(uint32_t n_local) noexcept { return (n_local + 63u) & ~63u; }
inline constexpr uint32_t route_bucket_layout_term(uint32_t e, uint32_t row_off) noexcept {
    return (e + 1u) * (row_off + 1u);
}

struct RouteBucketAsk {
    // In
    uint64_t ids_va  = 0u;  // I32 [top_k, bucket_rows]
    uint64_t w_va    = 0u;  // F32 [top_k, bucket_rows]
    // In and out
    uint64_t last_va = 0u;  // I32 [line]: nonzero where the expert had rows the last time
    // Out
    uint64_t plan_va = 0u;  // I32 [line, kRouteLines]
    uint64_t tok_va  = 0u;  // I32 [cap]
    uint64_t rw_va   = 0u;  // F32 [cap]
    uint64_t exp_va  = 0u;  // I32 [cap]
    uint64_t row_va  = 0u;  // I32 [top_k, bucket_rows]
    uint32_t bucket_rows = 0u;
    uint32_t rows        = 0u;  // of them in use
    uint32_t top_k       = 0u;
    uint32_t n_local     = 0u;
    uint32_t rank        = 0u;
    uint32_t world       = 1u;
    uint32_t cap         = 0u;
    uint32_t heights     = 0u;  // bit b: a run may be 4 << b rows high
    uint32_t seq         = 0u;
};

struct RouteBucketCode {
    uint64_t va        = 0u;
    uint64_t hash      = 0u;
    bool     small_vlm = false;
};

// Why the kernel cannot take the ask (its sizes, a missing address, a table laid over the picks); nullptr: it can.
const char* route_bucket_refusal(const RouteBucketAsk& a) noexcept;

// The launch: tensors and values in the contract's order, one member on one engine.
::ge::TpcLaunchParams route_bucket_launch(const RouteBucketCode& code, const RouteBucketAsk& a);

}  // namespace banz::core::chain
