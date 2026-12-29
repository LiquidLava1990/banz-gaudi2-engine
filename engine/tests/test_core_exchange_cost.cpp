// CTest test_core_exchange_cost: the exchange cost in us by bytes and cards for the shape planner. One card costs
// nothing, cost never falls as bytes grow, the in-chain form is never dearer than today's, and today's form meets the
// measured TP4 point (about 40 us at 480 KiB, 7.3 us of it wire). Prints the table the report quotes. No card.
#include "banz/core/exchange_cost.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

using banz::core::ExchangeAlgo;
using banz::core::ExchangeCost;
using banz::core::ExchangeForm;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kKiB = 1024u;
constexpr uint32_t kWays[] = {2u, 4u, 8u};
constexpr ExchangeForm kForms[] = {ExchangeForm::kHostChains, ExchangeForm::kInChain};

void check_one_card() {
    for (const uint64_t b : {0ull, 4096ull, 491520ull, 64ull << 20}) {
        for (const ExchangeForm f : kForms) {
            check(banz::core::exchange_cost_us(b, 1u, f) == 0.0, "one card costs 0 at " + std::to_string(b));
        }
    }
    check(banz::core::exchange_cost_us(0u, 4u) == 0.0, "0 bytes cost 0");
}

// With the algorithm and the link count held (always one link, or always all three) cost never falls as bytes grow.
// Across today's 64 KiB link switch or the 256 KiB algorithm switch it may fall: such a drop is a lever (a switch
// point to move), not a fault of the formula.
void check_monotone_one(const banz::core::ExchangeWire& wire, uint32_t w, ExchangeForm f, ExchangeAlgo a) {
    double last = 0.0;
    for (uint64_t b = 2u * kKiB; b <= 8u * 1024u * kKiB; b += 2u * kKiB) {
        const double c = banz::core::exchange_cost(b, w, f, a, wire).total_us();
        check(c + 1e-9 >= last, "cost does not fall with bytes, ways " + std::to_string(w) + " at " + std::to_string(b));
        last = c;
    }
}

void check_monotone() {
    banz::core::ExchangeWire one_link{};
    one_link.single_link_below_bytes = 0xFFFFFFFFu;
    banz::core::ExchangeWire all_links{};
    all_links.single_link_below_bytes = 0u;
    for (const banz::core::ExchangeWire& wire : {one_link, all_links}) {
        for (const uint32_t w : kWays) {
            for (const ExchangeForm f : kForms) {
                check_monotone_one(wire, w, f, ExchangeAlgo::kOneHop);
                check_monotone_one(wire, w, f, ExchangeAlgo::kScatterGather);
            }
        }
    }
}

void check_forms_and_choice() {
    for (const uint32_t w : kWays) {
        for (uint64_t b = 4u * kKiB; b <= 4u * 1024u * kKiB; b *= 2u) {
            const double host = banz::core::exchange_cost_us(b, w, ExchangeForm::kHostChains);
            const double chip = banz::core::exchange_cost_us(b, w, ExchangeForm::kInChain);
            check(chip < host, "in chain cheaper, ways " + std::to_string(w) + " at " + std::to_string(b));
            const ExchangeAlgo want = (w >= 3u && b >= 262144u) ? ExchangeAlgo::kScatterGather : ExchangeAlgo::kOneHop;
            const ExchangeCost ran  = banz::core::exchange_cost(b, w, ExchangeForm::kHostChains, want);
            check(std::fabs(host - ran.total_us()) < 1e-9, "auto costs the algorithm the plan runs");
        }
    }
    const ExchangeCost two = banz::core::exchange_cost(1024u * kKiB, 2u, ExchangeForm::kHostChains, ExchangeAlgo::kNone);
    check(two.algo == ExchangeAlgo::kOneHop, "two cards: one hop (same wire bytes, one hop fewer)");
}

void check_anchor() {
    const ExchangeCost c = banz::core::exchange_cost(480u * kKiB, 4u, ExchangeForm::kHostChains,
                                                     ExchangeAlgo::kScatterGather);
    check(std::fabs(c.wire_us - 7.33) < 0.2, "TP4 480 KiB wire 7.3 us, got " + std::to_string(c.wire_us));
    check(c.total_us() > 36.0 && c.total_us() < 46.0, "TP4 480 KiB today about 40 us, got " +
                                                          std::to_string(c.total_us()));
    check(c.links == 3u, "TP4 480 KiB on 3 links");
}

void print_table() {
    const uint64_t sizes[] = {4u * kKiB, 32u * kKiB, 64u * kKiB, 60u * kKiB, 480u * kKiB, 960u * kKiB, 1920u * kKiB};
    std::printf("bytes ways form algo links wire door chains flight reduce wake total\n");
    for (const uint64_t b : sizes) {
        for (const uint32_t w : kWays) {
            for (const ExchangeForm f : kForms) {
                const ExchangeCost c = banz::core::exchange_cost(b, w, f, ExchangeAlgo::kNone);
                std::printf("%llu %u %s %s %u %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n",
                            static_cast<unsigned long long>(b), w, f == ExchangeForm::kInChain ? "chain" : "today",
                            c.algo == ExchangeAlgo::kScatterGather ? "sg" : "one", c.links, c.wire_us, c.doorbells_us,
                            c.chains_us, c.flight_us, c.reduce_us, c.wake_us, c.total_us());
            }
        }
    }
}

}  // namespace

int main() {
    check_one_card();
    check_monotone();
    check_forms_and_choice();
    check_anchor();
    print_table();
    std::printf("test_core_exchange_cost: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
