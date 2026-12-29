// CTest test_core_exchange_mesh: the targets inside the chain for groups of 2 to 8 cards. Every card binds, for
// every peer, exactly the slot that peer published for it and that peer's receive SOBs, per bank and phase; bad
// boards are refused with the group size and the peer named. kSob equality at four cards is in
// test_core_exchange_ksob_parity. No card.
#include "banz/core/exchange_mesh.hpp"
#include "banz/roce_inchain_doorbell.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
namespace icr  = banz::inchain_roce;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

uint32_t sob27(uint32_t id) {
    return static_cast<uint32_t>((icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride) & icr::kG2Sob27Mask) + 4u * id;
}

core::ExchangeMeshBoard make_board(uint32_t ways, uint32_t banks, uint32_t phases) {
    core::ExchangeMeshBoard b{};
    b.ways   = ways;
    b.banks  = banks;
    b.phases = phases;
    for (uint32_t r = 0u; r < ways; ++r) {
        for (uint32_t k = 0u; k < banks; ++k) {
            for (uint32_t s = 0u; s < ways; ++s) {
                b.rx_slot_va[r][k][s] = 0x1001000000000000ull + (uint64_t(r) << 32) + (uint64_t(k) << 24) + (uint64_t(s) << 16);
            }
            for (uint32_t ph = 0u; ph < phases; ++ph) b.sob_lbw27[r][k][ph] = sob27(100u + r * 64u + k * 2u + ph);
        }
    }
    return b;
}

bool targets_match(const core::ExchangeMeshBoard& b, uint32_t self, const std::vector<core::ExchangePeerTargets>& t) {
    if (t.size() != b.ways - 1u) return false;
    for (const core::ExchangePeerTargets& p : t) {
        if (p.peer == self || p.peer >= b.ways) return false;
        for (uint32_t k = 0u; k < b.banks; ++k) {
            if (p.rx_va[k] != b.rx_slot_va[p.peer][k][self]) return false;
            for (uint32_t ph = 0u; ph < b.phases; ++ph) {
                if (p.sob_lbw27[k][ph] != b.sob_lbw27[p.peer][k][ph]) return false;
            }
        }
    }
    return true;
}

void check_groups() {
    for (uint32_t ways = 2u; ways <= 8u; ++ways) {
        for (const uint32_t phases : {1u, 2u}) {
            const core::ExchangeMeshBoard b = make_board(ways, core::kExchangeBanks, phases);
            for (uint32_t self = 0u; self < ways; ++self) {
                std::vector<core::ExchangePeerTargets> t;
                std::string                            err;
                const bool ok = core::bind_exchange_targets(b, self, t, &err);
                check(ok && targets_match(b, self, t),
                      std::to_string(ways) + " cards, rank " + std::to_string(self) + ": targets (" + err + ")");
            }
        }
    }
}

// A bad board must be refused, with the group size and (for a peer's entry) the peer named.
void check_refused(const core::ExchangeMeshBoard& b, const std::string& want, const std::string& what) {
    std::vector<core::ExchangePeerTargets> t;
    std::string                            err;
    const bool refused = !core::bind_exchange_targets(b, 0u, t, &err);
    check(refused && err.find(want) != std::string::npos && t.empty(), what + " refused (" + err + ")");
}

void check_refusals() {
    core::ExchangeMeshBoard b = make_board(4u, 2u, 2u);
    b.ways = 1u;
    check_refused(b, "1 cards", "a group of one");
    b      = make_board(4u, 2u, 2u);
    b.ways = 9u;
    check_refused(b, "9 cards", "a group of nine");
    b       = make_board(4u, 2u, 2u);
    b.banks = 0u;
    check_refused(b, "4 cards", "no banks");
    b                      = make_board(4u, 2u, 2u);
    b.rx_slot_va[2][1][0]  = 0u;
    check_refused(b, "peer 2", "a missing slot");
    b                      = make_board(4u, 2u, 2u);
    b.sob_lbw27[3][0][1]   = 0x123u;
    check_refused(b, "peer 3", "an invalid SOB");
    b                      = make_board(4u, 2u, 2u);
    b.sob_lbw27[1][1][0]   = b.sob_lbw27[1][0][1];
    check_refused(b, "peer 1", "two phases or banks sharing a SOB");
    b                      = make_board(4u, 2u, 2u);
    b.rx_slot_va[2][1][0]  = b.rx_slot_va[2][0][0];
    check_refused(b, "peer 2", "two banks sharing a slot");
    std::vector<core::ExchangePeerTargets> t;
    check(!core::bind_exchange_targets(make_board(4u, 2u, 2u), 4u, t, nullptr), "a rank outside the group refused");
}

}  // namespace

int main() {
    check_groups();
    check_refusals();
    std::printf("test_core_exchange_mesh: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
