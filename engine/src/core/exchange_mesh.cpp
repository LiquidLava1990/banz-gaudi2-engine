// Core exchange mesh: see banz/core/exchange_mesh.hpp.
#include "banz/core/exchange_mesh.hpp"

#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>

namespace banz::core {

namespace {

bool refuse_mesh(const ExchangeMeshBoard& b, const std::string& why, std::string* err) {
    if (err != nullptr) *err = "exchange mesh of " + std::to_string(b.ways) + " cards: " + why;
    return false;
}

bool board_shape_ok(const ExchangeMeshBoard& b, uint32_t self, std::string* err) {
    if (b.ways < 2u || b.ways > ::ge::kMaxWorldSize) return refuse_mesh(b, "a group holds 2 to 8 cards", err);
    if (b.banks == 0u || b.banks > kMeshMaxBanks) return refuse_mesh(b, "banks must be 1 to 16", err);
    if (b.phases == 0u || b.phases > kExchangePhases) return refuse_mesh(b, "phases must be 1 or 2", err);
    if (self >= b.ways) return refuse_mesh(b, "rank " + std::to_string(self) + " is outside the group", err);
    return true;
}

// Every slot is set and every SOB valid; no two (bank, phase) of the peer share a slot or a SOB.
bool peer_ok(const ExchangeMeshBoard& b, const ExchangePeerTargets& t, std::string* err) {
    const std::string who = "peer " + std::to_string(t.peer) + ": ";
    for (uint32_t k = 0u; k < b.banks; ++k) {
        if (t.rx_va[k] == 0u) return refuse_mesh(b, who + "no slot in bank " + std::to_string(k), err);
        for (uint32_t ph = 0u; ph < b.phases; ++ph) {
            if (!banz::inchain_roce::validate_remote_sob_lbw27(t.sob_lbw27[k][ph])) {
                return refuse_mesh(b, who + "invalid SOB in bank " + std::to_string(k), err);
            }
        }
    }
    std::vector<uint32_t> sobs;
    std::vector<uint64_t> slots;
    for (uint32_t k = 0u; k < b.banks; ++k) {
        slots.push_back(t.rx_va[k]);
        for (uint32_t ph = 0u; ph < b.phases; ++ph) sobs.push_back(t.sob_lbw27[k][ph]);
    }
    std::sort(sobs.begin(), sobs.end());
    std::sort(slots.begin(), slots.end());
    const bool shared = std::adjacent_find(sobs.begin(), sobs.end()) != sobs.end() ||
                        std::adjacent_find(slots.begin(), slots.end()) != slots.end();
    return !shared || refuse_mesh(b, who + "two banks or phases share a slot or a SOB", err);
}

}  // namespace

bool bind_exchange_targets(const ExchangeMeshBoard& board, uint32_t self, std::vector<ExchangePeerTargets>& out,
                           std::string* err) {
    out.clear();
    if (!board_shape_ok(board, self, err)) return false;
    std::vector<ExchangePeerTargets> t;
    for (uint32_t p = 0u; p < board.ways; ++p) {
        if (p == self) continue;
        ExchangePeerTargets pt{};
        pt.peer = p;
        for (uint32_t k = 0u; k < board.banks; ++k) {
            pt.rx_va[k] = board.rx_slot_va[p][k][self];
            for (uint32_t ph = 0u; ph < board.phases; ++ph) pt.sob_lbw27[k][ph] = board.sob_lbw27[p][k][ph];
        }
        if (!peer_ok(board, pt, err)) return false;
        t.push_back(pt);
    }
    out = std::move(t);
    return true;
}

}  // namespace banz::core
