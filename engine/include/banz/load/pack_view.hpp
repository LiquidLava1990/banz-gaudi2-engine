// Pack view: a pack written for P cards read by a card of a C card layout, C = k x P (k >= 2), with no new files.
// Card rank r reads:
//   - "rep" tensors whole from file r / k;
//   - "shard" tensors (split along shard_axis over P) as part r % k of file r / k's slice: C card slice r is the
//     k-th part of P card slice r / k. Axis 0 parts are one byte range, any other axis is read row by row (strided);
//   - "ep" tensors (whole experts, expert e on P card rank e % P) whole from file r % P, only experts e % C == r.
// Whole tensors keep their TOC CRC32 check; parts have none (the TOC CRC covers the P card slice).
// Switch: BANZ_CORE_PACK_VIEW=1. Off (default), or when the pack's world equals the card's, nothing here is called.
#pragma once

#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::weights {

// The rows a span is read from: `rows` reads of `row_bytes` bytes, the first at file_offset, each next one
// `row_stride` bytes further. A contiguous span is one row.
struct ViewRead {
    std::string file;
    uint64_t    file_offset = 0u;
    uint64_t    row_bytes   = 0u;
    uint64_t    row_stride  = 0u;
    uint64_t    rows        = 1u;
};

// A placement plan (one span a tensor) and the reads of each span, in span order.
struct ViewPlan {
    PlacementPlan         plan;
    std::vector<ViewRead> reads;
};

// BANZ_CORE_PACK_VIEW=1 in the environment.
bool pack_view_on();

// True when the switch is on and `card_world` is a multiple of the pack's world, at least twice it.
bool pack_view_applies(const PackManifest& man, uint32_t card_world);

// The plan of `req` (a pack folder; sharding.world_size is the card world, sharding.rank the card's rank) read
// through the view. Refuses, naming the tensor, a shard axis whose size k does not divide, an unknown shard_mode, a
// sidecar folder, and a pack the view does not apply to.
bool plan_view_upload(const PlanRequest& req, ViewPlan& out, std::string* err);

// The same plan without its log line: names, shapes and places only, for checks before any card opens (the
// drafter's tensor check). The log line marks an upload.
bool view_tensors(const PlanRequest& req, ViewPlan& out, std::string* err);

// The SpanFill that reads each span of `view` from its rows; upload_rank(view.plan, ..., view_fill(view)).
SpanFill view_fill(const ViewPlan& view);

// Plans and uploads one request: through the view when the switch is on and it applies to the pack, else as stored.
bool upload_pack(const PlanRequest& req, const DmaOps& ops, UploadReport& rep, std::string* err);

}  // namespace banz::weights
