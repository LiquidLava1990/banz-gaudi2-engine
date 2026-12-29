// Core exchange mesh, part 1: the targets inside the chain for any group of 2 to 8 cards. Before any exchange every
// group rank publishes, on one board shared by the group: where each sender's part lands on it (a receive slot per
// bank and sender) and the receive SOB of each phase of each bank (its LBW27 address, which a peer's write raises).
// bind_exchange_targets gives one card the targets of each peer: the slot it writes into and the SOBs its writes
// raise. At four cards with 16 banks this is today's kSob binding (KsobMesh, bind_peer_targets_from_mesh).
#pragma once

#include "banz/core/exchange_plan.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kMeshMaxBanks = 16u;

struct ExchangeMeshBoard {
    uint32_t ways   = 0u;  // cards in the group, 2 to 8
    uint32_t banks  = 0u;  // 1 to kMeshMaxBanks
    uint32_t phases = 1u;  // 1 (one hop) or 2 (scatter-gather has its own phase 1 SOB)
    uint64_t rx_slot_va[::ge::kMaxWorldSize][kMeshMaxBanks][::ge::kMaxWorldSize]{};  // [receiver][bank][sender]
    uint32_t sob_lbw27[::ge::kMaxWorldSize][kMeshMaxBanks][kExchangePhases]{};      // [receiver][bank][phase]
};

// What one card writes to one peer.
struct ExchangePeerTargets {
    uint32_t peer = 0u;
    uint64_t rx_va[kMeshMaxBanks]{};                     // the peer's slot for this card, per bank
    uint32_t sob_lbw27[kMeshMaxBanks][kExchangePhases]{};  // the peer's receive SOB, per bank and phase
};

// Targets of every peer of `self`, in peer order. False with an error naming the group size and the peer for: a bad
// board shape, a missing slot, an invalid SOB address, or two banks or phases of a peer sharing a slot or a SOB.
bool bind_exchange_targets(const ExchangeMeshBoard& board, uint32_t self, std::vector<ExchangePeerTargets>& out,
                           std::string* err);

}  // namespace banz::core
