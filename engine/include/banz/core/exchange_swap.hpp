// Core swap set: gathers, seams, broadcasts and sums of a group of 2, 4 or 8 cards posted at once on every peer and
// every link, with one completion wait for the whole set: every link in flight, no wait per part, one completion a
// set, on the engine's own collective (RoceOrShmCollective). post() returns once the doorbells are rung, so work
// launched before wait() overlaps the wire; the wait sits right before the consumer. A gate before every post is the
// ready word: every rank has finished the previous set, so no write lands in a buffer still being read and no
// completion of one set is counted in another. Model free: a set is byte counts per pair, for any row split or tensor
// split of any model. Off by default: BANZ_CORE_SWAP=1 (core_swap_on()).
#pragma once

#include "banz/direct_roce_nic.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kSwapMaxWorld       = 8u;
inline constexpr uint32_t kSwapMaxLinks       = 3u;
inline constexpr uint32_t kSwapPieceBytes     = 2u * 1024u * 1024u;  // one WQE at most
inline constexpr uint32_t kSwapOneLinkBytes   = 32u * 1024u;         // a pair part this small rides one link
inline constexpr uint32_t kSwapMaxCqesPerLink = 128u;                // sends + landings a set on one link (CQ 256)
inline constexpr uint8_t  kSwapPhaseByte      = 0x60u;               // CQE tag phase, apart from kG2DetPhase*

// BANZ_CORE_SWAP=1: a caller that has both forms takes the swap set. Read on every call, exactly "1".
bool core_swap_on();

enum class SwapForm : uint8_t { kGather = 0u, kSeam = 1u, kBcast = 2u, kSum = 3u };

// One transfer of a set; `bytes` is what one rank sends one peer, blocks sit `stride` apart (0: bytes).
//   gather: rank r's src lands at dst(p) + r * stride on every other rank p (the own block is the caller's).
//   seam:   rank r's src lands at dst(r + k) + (k - 1) * stride for k = 1 .. reach (the causal halo).
//   bcast:  rank root's src lands at dst(p) on every other rank p.
//   sum:    rank r sends src(r) + p * stride to dst(p) + r * stride; p then sums the blocks in rank order (its own
//           block read from src(p) + p * stride) into out(p).
struct SwapItem {
    SwapForm form   = SwapForm::kGather;
    uint32_t bytes  = 0u;
    uint32_t stride = 0u;
    uint32_t reach  = 1u;
    uint32_t root   = 0u;
};

// How a pair part is cut: 128 B aligned stripes over the links (one link, turning with the item, at one_link_bytes
// or less), each stripe in pieces of at most max_piece, one WQE each.
struct SwapCut {
    uint32_t max_piece      = kSwapPieceBytes;
    uint32_t one_link_bytes = kSwapOneLinkBytes;
};
// The phased exchange's cut (rdma_write_striped): one WQE a stripe, every size striped over all links.
inline constexpr SwapCut kSwapPhasedCut{0x80000000u, 0u};

struct SwapPiece {
    uint8_t  item = 0u, src = 0u, dst = 0u, link = 0u;
    uint16_t round   = 0u;  // place in its (src, dst, link) queue: one doorbell burst a round
    uint32_t bytes   = 0u;
    uint64_t src_off = 0u;  // from the item's src base on rank src
    uint64_t dst_off = 0u;  // from the item's dst base on rank dst
};

using SwapCounts = std::array<std::array<std::array<uint16_t, kSwapMaxLinks>, kSwapMaxWorld>, kSwapMaxWorld>;

struct SwapPlan {
    uint32_t                            world = 0u, links = 0u;
    std::vector<SwapItem>               items;
    std::vector<SwapPiece>              pieces;  // by round, then in posting order
    SwapCounts                          count{};  // pieces a (src, dst, link)
    std::array<uint64_t, kSwapMaxWorld> bytes_out{};
};

uint64_t swap_pair_bit(uint32_t src, uint32_t dst);
uint64_t swap_all_pairs(uint32_t world);
// The phased order: for d = 1 .. world - 1, every i -> i ^ d with i < i ^ d, then the reverse; each rank sends to at
// most one and receives from at most one peer a phase (at 4 cards the six phases of today's row split exchange).
std::vector<uint64_t> swap_phases(uint32_t world);

// Plans `items` over the directed pairs in `pairs`. Refuses, naming the cause: a world other than 2, 4 or 8; links
// outside 1..3; no item or more than 64; a size of 0; a sum of an odd size; a stride below the size; a seam reach
// outside 1..world-1; a root outside the group; a link with more than kSwapMaxCqesPerLink completions (raise the
// piece size or split the set).
bool plan_swap(const std::vector<SwapItem>& items, uint32_t world, uint32_t links, const SwapCut& cut,
               uint64_t pairs, SwapPlan& out, std::string* err);

// Bytes a rank holds for one item: src, dst and (sums) out.
struct SwapItemBytes {
    uint64_t src = 0u, dst = 0u, out = 0u;
};
SwapItemBytes swap_item_bytes(const SwapItem& item, uint32_t world);

// Item bases a rank: src[item][rank], dst[item][rank], out[item][rank] (card addresses; host pointers on the mesh).
struct SwapAddrs {
    std::vector<std::array<uint64_t, kSwapMaxWorld>> src, dst, out;
};

// The plan's pieces as host copies: the model every form is held to.
void apply_swap_on_host(const SwapPlan& plan, const SwapAddrs& at);

// Rank order sum of sum item `item` on `rank`: slot s = dst + s * stride, the own block from src, into out.
DeterministicReduceDesc swap_sum_desc(const SwapPlan& plan, uint32_t item, const SwapAddrs& at, uint32_t rank);

// All ranks pass together; after a time limit or abort() every pass fails.
class SwapGate {
public:
    explicit SwapGate(uint32_t ways) : ways_(ways) {}
    bool pass(double timeout_ms);
    void abort();

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    uint32_t                ways_ = 0u, arrived_ = 0u;
    uint64_t                gen_     = 0u;
    bool                    aborted_ = false;
};

// Posts and waits sets on the engine's collective. Rank r calls post and wait on its own thread only.
class SwapRunner {
public:
    // Finds the QP of every (src, dst, link) on the src card; false naming a missing one.
    bool bind(RoceOrShmCollective& coll, std::string* err);
    // Posts every piece `rank` sends (all peers, all links), one doorbell burst a round; returns at once.
    bool post(uint32_t rank, const SwapPlan& plan, const SwapAddrs& at, uint8_t seq, std::string* err);
    // One wait for the set on `rank`: its sends acknowledged, every piece it receives landed, CQE tags checked.
    bool wait(uint32_t rank, const SwapPlan& plan, uint8_t seq, double timeout_ms, std::string* err);

private:
    bool bind_sender(RoceOrShmCollective& coll, uint32_t src, std::string* err);
    bool fits(uint32_t rank, const SwapPlan& plan, const SwapAddrs* at, std::string* err) const;

    RoceOrShmCollective* coll_  = nullptr;
    uint32_t             world_ = 0u, links_ = 0u;
    int                  qp_[kSwapMaxWorld][kSwapMaxWorld][kSwapMaxLinks]{};
};

// Rank order sum of one sum item on the rank's own card (or host), synchronous.
using SwapReduceFn = std::function<bool(const DeterministicReduceDesc& d, std::string* err)>;

// One set in the swap form on `rank`: gate, post, `between` (work that overlaps the wire, may be empty), wait, then
// the rank order sum of every sum item. A failure aborts the gate so every rank stops; posted work is always waited.
bool run_swap_set(SwapRunner& runner, SwapGate& gate, uint32_t rank, const SwapPlan& plan, const SwapAddrs& at,
                  uint8_t seq, double timeout_ms, const SwapReduceFn& reduce,
                  const std::function<bool(std::string*)>& between, std::string* err);

// Parses sets for `rows` rows a card: sets split by ';', items by ','; an item is FORM[N]:SIZE with FORM gather,
// seam (N = reach), bcast (N = root) or sum, SIZE a byte count or rM (M bytes a row): "seam:180224;sum:r10240".
bool parse_swap_sets(const std::string& text, uint32_t rows, std::vector<std::vector<SwapItem>>& out,
                     std::string* err);

}  // namespace banz::core
