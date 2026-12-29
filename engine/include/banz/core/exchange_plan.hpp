// Core exchange between cards: the all-reduce plan of one rank as data, for any card layout (CORE_RULES.md rule 2).
// The layout (CardLayout from parts_registry.hpp) says which cards share a sum; the plan lists, in a fixed order, the
// writes this card sends, the counts it waits for and the sums it runs. Sums always add rank 0, 1, ... ways - 1 in
// that order, so the result never depends on which write lands first. A group of one card gives an empty plan.
// Every phase waits on its own signal (exchange_signal), and back-to-back exchanges take turns over kExchangeBanks
// banks of receive slots and signals: a card can be at most one exchange ahead of any peer it receives from (to send
// exchange e + 1 it needs every peer's writes of e, which the peers send only after finishing e - 1), so two banks
// keep a fast card's next writes off a slot or signal a slow card still uses. Scatter-gather alone would be safe on one
// bank (its phase 1 is a barrier); one hop is not.
// The plan is what the card's own chain runs (doorbells from the scheduler, fence on a SOB count, reduce kernel), so
// no host step sits inside an exchange. Off by default: BANZ_CORE_EXCHANGE=1 lets a caller pick this path.
#pragma once

#include "banz/core/parts_registry.hpp"
#include "banz/direct_roce_nic.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace banz::core {

// Which split the sum runs over: the cards that split attention and dense layers, or the cards that hold experts.
enum class ExchangeGroup : uint8_t { kTensor = 0u, kExpert = 1u };

// kNone: one card, nothing to do. kOneHop: every card writes its whole part to every peer, then sums all parts.
// kScatterGather: every card writes peer p's shard to p, sums its own shard, then writes the summed shard to all.
enum class ExchangeAlgo : uint8_t { kNone = 0u, kOneHop = 1u, kScatterGather = 2u };

enum class ExchangeStepKind : uint8_t { kSend = 0u, kWait = 1u, kReduce = 2u, kFence = 3u };

// The wire facts the plan needs; defaults are today's TP4 kSob values (engine/include/banz/core/exchange_ksob.hpp:76,78).
struct ExchangeWire {
    uint32_t links_per_peer           = banz::kG2LinksPerPeer;  // provisioned links to each peer
    uint32_t single_link_below_bytes  = 65536u;                 // a part below this goes on one link
    uint64_t scatter_gather_min_bytes = 262144u;                // wire bytes from which kScatterGather is used
    uint64_t slot_bytes               = 0u;                     // receive slot a peer; 0 = any part fits
};

// Banks of receive slots and signals that back-to-back exchanges take in turn (the minimum that is safe, see above).
inline constexpr uint32_t kExchangePhases = 2u;
inline constexpr uint32_t kExchangeBanks  = 2u;

// The signal (receive SOB) a phase of a bank counts on: one per phase per bank, never shared.
constexpr uint32_t exchange_signal(uint32_t bank, uint32_t phase) noexcept { return bank * kExchangePhases + phase; }

// The bank of each exchange of one card and group, for the life of the stream. One object per card and group; never
// reset or rebuilt at a chain boundary, because peers do not cross chain boundaries together.
class ExchangeSequence {
public:
    uint32_t next_bank() noexcept { return static_cast<uint32_t>(count_++ % kExchangeBanks); }
    uint64_t count() const noexcept { return count_; }

private:
    uint64_t count_ = 0u;
};

struct ExchangeRequest {
    uint64_t      numel      = 0u;                     // values in the tensor
    uint32_t      elem_bytes = sizeof(uint16_t);       // 2 (BF16) or 4 (FP32) on the wire
    ExchangeGroup group      = ExchangeGroup::kTensor;
    ExchangeWire  wire{};
    uint32_t      bank       = 0u;                     // exchange sequence number % kExchangeBanks
};

// One link's piece of a write: byte offset inside the part and its length.
struct ExchangeStripe {
    uint32_t offset = 0u;
    uint32_t bytes  = 0u;
};

// kSend phase 0: write `bytes` from `src_offset` of this card's input to `dst_offset` of `peer`'s receive slot (of
// the plan's bank) for this card; phase 1: from this card's output to the same offset of `peer`'s output. Split over
// `stripes`, one a link; each landed stripe raises `signal` on the receiver. kWait: fence until `signal` reaches
// `target`, then reset it to 0. kReduce: values [elem_offset, elem_offset + numel) of the output = sum over group
// ranks 0, 1, ... of (own input at the same index, or a peer's receive slot from its start), in that order.
// The reduce runs on its own engine and may finish late; kFence holds the card until its reduce has finished. Every
// plan fences before anything that reads the sum or lets a peer reuse the slots: before phase 1, and at the end.
struct ExchangeStep {
    ExchangeStepKind            kind        = ExchangeStepKind::kSend;
    uint32_t                    phase       = 0u;
    uint32_t                    signal      = 0u;  // kSend, kWait: exchange_signal(bank, phase)
    uint32_t                    peer        = 0u;  // group rank of the receiver (kSend)
    uint64_t                    src_offset  = 0u;  // bytes
    uint64_t                    dst_offset  = 0u;  // bytes
    uint64_t                    bytes       = 0u;
    std::vector<ExchangeStripe> stripes;
    uint32_t                    target      = 0u;  // kWait
    uint64_t                    elem_offset = 0u;  // kReduce
    uint64_t                    numel       = 0u;  // kReduce
};

struct ExchangePlan {
    ExchangeAlgo                      algo       = ExchangeAlgo::kNone;
    uint32_t                          ways       = 1u;  // cards in the sum
    uint32_t                          group_rank = 0u;  // this card inside the group
    uint32_t                          group_base = 0u;  // world rank of group rank 0
    uint32_t                          links      = 0u;  // links used to each peer
    uint32_t                          bank       = 0u;  // receive slots and signals of this exchange
    std::vector<DeterministicArShard> shards;           // one a group rank (kScatterGather), else empty
    std::vector<ExchangeStep>         steps;            // in the order the chain runs them
};

// True only when BANZ_CORE_EXCHANGE is exactly "1".
bool core_exchange_on() noexcept;

// Parses a strict positive base-10 byte count; returns 0 for null, empty, signed, whitespace,
// non-numeric, zero, or overflowing inputs.
inline uint64_t parse_exchange_sg_min_bytes(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0u;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' || val == 0ull) return 0u;
    return static_cast<uint64_t>(val);
}

// Off-by-default env override helper for ExchangeWire::scatter_gather_min_bytes.
// Reads BANZ_CORE_EXCHANGE_SG_MIN_BYTES and returns 0 when unset or invalid so defaults stay unchanged.
inline uint64_t exchange_sg_min_bytes_from_env() noexcept {
    return parse_exchange_sg_min_bytes(std::getenv("BANZ_CORE_EXCHANGE_SG_MIN_BYTES"));
}

// Parses a strict non-negative base-10 uint32 byte threshold; returns std::nullopt for null,
// empty, signed, whitespace, non-numeric, trailing garbage, or overflowing (> UINT32_MAX) inputs.
// Zero is valid and means always use all provisioned links.
inline std::optional<uint32_t> parse_exchange_3link_min_bytes(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return std::nullopt;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return std::nullopt;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' ||
        val > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(val);
}

// Off-by-default env override helper for ExchangeWire::single_link_below_bytes.
// Reads BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES; returns std::nullopt when unset or invalid so defaults stay unchanged.
inline std::optional<uint32_t> env_exchange_3link_min_bytes() noexcept {
    return parse_exchange_3link_min_bytes(std::getenv("BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES"));
}

// Applies any valid core exchange env overrides onto `wire`, leaving unset/invalid fields untouched.
inline void apply_env_exchange_wire_overrides(ExchangeWire& wire) noexcept {
    if (const uint64_t sg = exchange_sg_min_bytes_from_env(); sg > 0u) {
        wire.scatter_gather_min_bytes = sg;
    }
    if (const std::optional<uint32_t> min3 = env_exchange_3link_min_bytes(); min3.has_value()) {
        wire.single_link_below_bytes = *min3;
    }
}

// Calibrated TP4 scatter-gather crossover (1 MiB) from Modules 4, 5, 6, 7 silicon measurements
// (card4_fine_crossover.txt). With single_link_below_bytes = 256 KiB per shard, TP4 scatter-gather
// hits a -26.3 us cliff at 1 MiB total (960 KiB: 240 KiB shard on 1 link = 96.3 us vs 1-hop 74.2 us;
// 1 MiB: 256 KiB shard on 3 links = 70.0 us vs 1-hop 77.0 us). Lowering single_link_below_bytes for
// scatter-gather is an immediate Wave 6 candidate. Default ExchangeWire remains 262144u.
constexpr uint64_t calibrated_tp4_sg_min_bytes() noexcept { return 1048576u; }

// Splits `bytes` over `links` the way today's kSob does: equal pieces aligned to 128 B, the last takes the rest.
bool split_stripes(uint32_t bytes, uint32_t elem_bytes, uint32_t links, std::vector<ExchangeStripe>& out);

// The plan of `layout.rank`. False with `err` for a bad layout, a group that does not divide the world, an element
// size other than 2 or 4, a bank of kExchangeBanks or more, or a part too large for one write.
bool make_exchange_plan(const CardLayout& layout, const ExchangeRequest& req, ExchangePlan& out, std::string* err);

// How a request splits when wire.slot_bytes is set: the algorithm of all chunks and the values a chunk holds (under
// scatter-gather (slot values rounded down to 128) x ways, else one slot; scatter-gather falls back to one hop when the
// slot holds fewer than 128 values). `whole` is the make_exchange_plan plan of the whole request.
struct ExchangeChunking {
    bool     scatter_gather = false;
    uint64_t chunk_elems    = 0u;
};
ExchangeChunking exchange_chunking(const ExchangePlan& whole, const ExchangeRequest& req);

// The same choice for a caller that plans every call and builds no plan (no heap): the make_exchange_plan rule over
// `ways` cards for the whole request, then exchange_chunking, except that one-hop chunks fill `one_hop_slot_bytes`
// (wire.slot_bytes, or a smaller send slot that only one hop uses). One or two cards always go one hop. False when
// `ways` is 0 or above kMaxWorldSize, the request is empty, the element size is not 2 or 4, or a chunk would hold no
// value.
bool exchange_call_chunking(uint32_t ways, const ExchangeRequest& req, uint64_t one_hop_slot_bytes,
                            ExchangeChunking& out) noexcept;

// The shards of one scatter-gather chunk over `ways` cards and the links to each peer, taken from the smallest shard
// so every card agrees on the stripes and the wait targets. False when the chunk holds fewer than ways x 128 values
// (shards empty, links 0), a shard is empty, larger than wire.slot_bytes (when set) or over 4 GiB (links 0), or the
// links fall outside 1 to wire.links_per_peer; a caller must not use the outputs of a false call.
// A zero receive slot: here and in exchange_call_chunking, wire.slot_bytes == 0 means any part fits (one chunk,
// no shard size check), as everywhere in this header. A caller whose zero slot means "not set up, refuse" must
// refuse before calling; the four card kSob path (its resolve_plan_for_payload and
// compute_rs_ag_shards_and_links) does so with its own zero slot guards, and keeps them.
bool exchange_shard_links(uint32_t ways, uint64_t chunk_numel, uint32_t elem_bytes, const ExchangeWire& wire,
                          std::array<DeterministicArShard, ::ge::kMaxWorldSize>& shards, uint32_t& links) noexcept;

// One exchange of a request that is larger than a receive slot: values [elem_offset, elem_offset + numel).
struct ExchangeChunk {
    uint64_t     elem_offset = 0u;
    uint64_t     numel       = 0u;
    ExchangePlan plan;  // offsets inside the chunk
};

// The exchanges of `req` in order, each on the next bank. The algorithm is chosen once for the whole request; under
// scatter-gather a chunk holds (slot values rounded down to 128) x ways and a chunk too small to shard goes one hop;
// under one hop a chunk holds one slot. With wire.slot_bytes == 0 there is one chunk, the make_exchange_plan plan.
bool make_exchange_chunks(const CardLayout& layout, const ExchangeRequest& req, std::vector<ExchangeChunk>& out,
                          std::string* err);

}  // namespace banz::core
