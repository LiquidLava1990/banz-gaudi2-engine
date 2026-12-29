// Core exchange plan: see banz/core/exchange_plan.hpp. Shards and the link rule are the engine's own
// (compute_deterministic_ar_shards, select_adaptive_links_per_peer), so at four cards the plan makes the same choices
// as today's kSob path.
#include "banz/core/exchange_plan.hpp"

#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace banz::core {
namespace {

constexpr uint64_t kMaxPartBytes = std::numeric_limits<uint32_t>::max();

bool refuse(std::string* err, const char* why) {
    if (err != nullptr) *err = why;
    return false;
}

bool resolve_group(const CardLayout& l, ExchangeGroup g, ExchangePlan& p, std::string* err) {
    if (l.world == 0u || l.rank >= l.world) return refuse(err, "exchange plan: rank must be below world");
    const uint32_t ways = g == ExchangeGroup::kTensor ? l.tensor_ways : l.expert_ways;
    if (ways == 0u || ways > ::ge::kMaxWorldSize || (l.world % ways) != 0u) {
        return refuse(err, "exchange plan: the group must divide the world and hold at most kMaxWorldSize cards");
    }
    p.ways       = ways;
    p.group_rank = l.rank % ways;
    p.group_base = l.rank - p.group_rank;
    return true;
}

bool uses_scatter_gather(uint32_t ways, const ExchangeRequest& req) {
    const uint64_t wire = req.numel * req.elem_bytes;
    return ways >= 3u && wire >= req.wire.scatter_gather_min_bytes &&
           req.numel >= static_cast<uint64_t>(ways) * banz::kG2DetShardAlignElems;
}

uint32_t links_for(uint64_t part_bytes, const ExchangeWire& w) {
    return banz::inchain_roce::select_adaptive_links_per_peer(static_cast<uint32_t>(part_bytes), w.links_per_peer,
                                                              w.single_link_below_bytes);
}

bool add_send(ExchangePlan& p, uint32_t phase, uint32_t peer, uint64_t src, uint64_t dst, uint64_t bytes,
              uint32_t elem_bytes) {
    ExchangeStep s{};
    s.kind       = ExchangeStepKind::kSend;
    s.phase      = phase;
    s.signal     = exchange_signal(p.bank, phase);
    s.peer       = peer;
    s.src_offset = src;
    s.dst_offset = dst;
    s.bytes      = bytes;
    if (!split_stripes(static_cast<uint32_t>(bytes), elem_bytes, p.links, s.stripes)) return false;
    p.steps.push_back(std::move(s));
    return true;
}

void add_wait(ExchangePlan& p, uint32_t phase) {
    ExchangeStep s{};
    s.kind   = ExchangeStepKind::kWait;
    s.phase  = phase;
    s.signal = exchange_signal(p.bank, phase);
    s.target = (p.ways - 1u) * p.links;
    p.steps.push_back(std::move(s));
}

// The reduce, then a fence: nothing after it in the plan runs before the reduce has finished.
void add_reduce(ExchangePlan& p, uint32_t phase, uint64_t elem_offset, uint64_t numel) {
    ExchangeStep s{};
    s.kind        = ExchangeStepKind::kReduce;
    s.phase       = phase;
    s.elem_offset = elem_offset;
    s.numel       = numel;
    p.steps.push_back(std::move(s));
    ExchangeStep fence{};
    fence.kind  = ExchangeStepKind::kFence;
    fence.phase = phase;
    p.steps.push_back(std::move(fence));
}

// Peers in the order rank + 1, rank + 2, ... (wrapping), so no peer is every card's first write.
uint32_t nth_peer(const ExchangePlan& p, uint32_t k) { return (p.group_rank + k) % p.ways; }

bool plan_one_hop(ExchangePlan& p, const ExchangeRequest& req, std::string* err) {
    const uint64_t bytes = req.numel * req.elem_bytes;
    p.algo  = ExchangeAlgo::kOneHop;
    p.links = links_for(bytes, req.wire);
    for (uint32_t k = 1u; k < p.ways; ++k) {
        if (!add_send(p, 0u, nth_peer(p, k), 0u, 0u, bytes, req.elem_bytes)) {
            return refuse(err, "exchange plan: part does not split over the links");
        }
    }
    add_wait(p, 0u);
    add_reduce(p, 0u, 0u, req.numel);
    return true;
}

// Links to each peer from the smallest of the first `ways` shards, so every card picks the same count.
uint32_t shard_links(const std::array<DeterministicArShard, ::ge::kMaxWorldSize>& shards, uint32_t ways,
                     uint32_t elem_bytes, const ExchangeWire& w) {
    uint64_t min_bytes = kMaxPartBytes;
    for (uint32_t r = 0u; r < ways; ++r) min_bytes = std::min<uint64_t>(min_bytes, shards[r].byte_count(elem_bytes));
    return links_for(min_bytes, w);
}

bool plan_scatter_gather(ExchangePlan& p, const ExchangeRequest& req, std::string* err) {
    std::array<DeterministicArShard, ::ge::kMaxWorldSize> shards{};
    banz::compute_deterministic_ar_shards(p.ways, req.numel, shards, banz::kG2DetShardAlignElems);
    p.algo = ExchangeAlgo::kScatterGather;
    p.shards.assign(shards.begin(), shards.begin() + p.ways);
    p.links = shard_links(shards, p.ways, req.elem_bytes, req.wire);
    const DeterministicArShard& own = p.shards[p.group_rank];
    bool ok = true;
    for (uint32_t k = 1u; k < p.ways; ++k) {
        const DeterministicArShard& s = p.shards[nth_peer(p, k)];
        ok = ok && add_send(p, 0u, nth_peer(p, k), s.byte_offset(req.elem_bytes), 0u, s.byte_count(req.elem_bytes),
                            req.elem_bytes);
    }
    add_wait(p, 0u);
    add_reduce(p, 0u, own.elem_offset, own.elem_count);
    for (uint32_t k = 1u; k < p.ways; ++k) {
        ok = ok && add_send(p, 1u, nth_peer(p, k), own.byte_offset(req.elem_bytes), own.byte_offset(req.elem_bytes),
                            own.byte_count(req.elem_bytes), req.elem_bytes);
    }
    add_wait(p, 1u);
    return ok || refuse(err, "exchange plan: shard does not split over the links");
}

constexpr uint64_t kAlign = banz::kG2DetShardAlignElems;

// Under scatter-gather a chunk holds (slot values rounded down to 128) x ways; else one hop fills `one_hop_slot`.
ExchangeChunking chunking_of(bool whole_sg, uint32_t ways, const ExchangeRequest& req, uint64_t one_hop_slot) {
    if (req.wire.slot_bytes == 0u || req.elem_bytes == 0u) return {whole_sg, req.numel};
    const uint64_t base = req.wire.slot_bytes / req.elem_bytes;
    if (whole_sg && base >= kAlign) return {true, (base / kAlign) * kAlign * ways};
    return {false, one_hop_slot / req.elem_bytes};
}

enum class Pick : uint8_t { kRule, kOneHop, kScatterGather };

bool plan_with(const CardLayout& layout, const ExchangeRequest& req, Pick pick, ExchangePlan& out, std::string* err) {
    out = ExchangePlan{};
    if (!resolve_group(layout, req.group, out, err)) return false;
    out.bank = req.bank;
    if (out.ways == 1u) return true;
    const bool sg = pick == Pick::kRule ? uses_scatter_gather(out.ways, req) : pick == Pick::kScatterGather;
    return sg ? plan_scatter_gather(out, req, err) : plan_one_hop(out, req, err);
}

}  // namespace

bool core_exchange_on() noexcept {
    const char* v = std::getenv("BANZ_CORE_EXCHANGE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool split_stripes(uint32_t bytes, uint32_t elem_bytes, uint32_t links, std::vector<ExchangeStripe>& out) {
    out.clear();
    if (bytes == 0u || elem_bytes == 0u || (bytes % elem_bytes) != 0u || links == 0u || links > banz::kG2LinksPerPeer) {
        return false;
    }
    uint32_t base = (bytes / links) & ~(banz::kG2RdmaStripeAlignBytes - 1u);
    if (base == 0u) base = (bytes / links) & ~(elem_bytes - 1u);
    if (links == 1u) base = bytes;
    if (base == 0u) return false;
    for (uint32_t li = 0u; li < links; ++li) {
        const uint32_t off = li * base;
        const uint32_t len = (li + 1u == links) ? bytes - off : base;
        if (len == 0u || (len % elem_bytes) != 0u) return false;
        out.push_back({off, len});
    }
    return true;
}

bool make_exchange_plan(const CardLayout& layout, const ExchangeRequest& req, ExchangePlan& out, std::string* err) {
    out = ExchangePlan{};
    if (req.elem_bytes != 2u && req.elem_bytes != 4u) return refuse(err, "exchange plan: element size must be 2 or 4");
    if (req.numel == 0u) return refuse(err, "exchange plan: no values");
    if (req.bank >= kExchangeBanks) return refuse(err, "exchange plan: bank must be below kExchangeBanks");
    if (req.numel * req.elem_bytes > kMaxPartBytes) return refuse(err, "exchange plan: over 4 GiB, chunk first");
    return plan_with(layout, req, Pick::kRule, out, err);
}

ExchangeChunking exchange_chunking(const ExchangePlan& whole, const ExchangeRequest& req) {
    return chunking_of(whole.algo == ExchangeAlgo::kScatterGather, whole.ways, req, req.wire.slot_bytes);
}

bool exchange_call_chunking(uint32_t ways, const ExchangeRequest& req, uint64_t one_hop_slot_bytes,
                            ExchangeChunking& out) noexcept {
    out = ExchangeChunking{};
    const bool bad_size = req.elem_bytes != 2u && req.elem_bytes != 4u;
    if (ways == 0u || ways > ::ge::kMaxWorldSize || req.numel == 0u || bad_size) return false;
    out = chunking_of(uses_scatter_gather(ways, req), ways, req, one_hop_slot_bytes);
    return out.chunk_elems > 0u;
}

bool exchange_shard_links(uint32_t ways, uint64_t chunk_numel, uint32_t elem_bytes, const ExchangeWire& wire,
                          std::array<DeterministicArShard, ::ge::kMaxWorldSize>& shards, uint32_t& links) noexcept {
    shards = {};
    links  = 0u;
    if (ways == 0u || ways > ::ge::kMaxWorldSize || chunk_numel < static_cast<uint64_t>(ways) * kAlign) return false;
    const uint64_t slot = wire.slot_bytes != 0u ? std::min(wire.slot_bytes, kMaxPartBytes) : kMaxPartBytes;
    banz::compute_deterministic_ar_shards(ways, static_cast<size_t>(chunk_numel), shards, kAlign);
    for (uint32_t r = 0u; r < ways; ++r) {
        const uint64_t sb = shards[r].byte_count(elem_bytes);
        if (sb == 0u || sb > slot) return false;
    }
    links = shard_links(shards, ways, elem_bytes, wire);
    return links >= 1u && links <= wire.links_per_peer;
}

bool make_exchange_chunks(const CardLayout& layout, const ExchangeRequest& req, std::vector<ExchangeChunk>& out,
                          std::string* err) {
    out.clear();
    ExchangePlan whole{};
    if (!make_exchange_plan(layout, req, whole, err)) return false;
    const ExchangeChunking how  = exchange_chunking(whole, req);
    const uint64_t         step = how.chunk_elems;
    if (req.wire.slot_bytes == 0u || whole.algo == ExchangeAlgo::kNone || step >= req.numel) {
        out.push_back({0u, req.numel, std::move(whole)});
        return true;
    }
    if (step == 0u) return refuse(err, "exchange plan: slot smaller than one value");
    for (uint64_t off = 0u, i = 0u; off < req.numel; off += step, ++i) {
        ExchangeRequest part = req;
        part.numel           = std::min(step, req.numel - off);
        part.bank            = static_cast<uint32_t>((req.bank + i) % kExchangeBanks);
        const bool sg        = how.scatter_gather && part.numel >= whole.ways * kAlign;
        ExchangeChunk chunk{off, part.numel, {}};
        if (!plan_with(layout, part, sg ? Pick::kScatterGather : Pick::kOneHop, chunk.plan, err)) return false;
        out.push_back(std::move(chunk));
    }
    return true;
}

}  // namespace banz::core
