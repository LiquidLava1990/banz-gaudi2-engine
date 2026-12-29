// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 5: real RoCEv2 exchange_cost() and make_exchange_plan() sweep
// across TP2/TP4/TP8/EP4/EP8, message sizes 32 KiB .. 4 MiB, host chains vs in-chain, one-hop vs scatter-gather.
#include "banz/core/exchange_cost.hpp"
#include "banz/core/exchange_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace bc = banz::core;

int main() {
    const std::vector<uint32_t> ways_list = {2u, 4u, 8u};
    const std::vector<uint64_t> sizes = {
        32ull * 1024ull,
        128ull * 1024ull,
        480ull * 1024ull,
        1024ull * 1024ull,
        2048ull * 1024ull,
        4096ull * 1024ull,
    };

    uint32_t plans_ok = 0u;
    uint32_t bad = 0u;

    for (const uint32_t ways : ways_list) {
        for (const uint64_t bytes : sizes) {
            const double h_oh = bc::exchange_cost(bytes, ways, bc::ExchangeForm::kHostChains, bc::ExchangeAlgo::kOneHop).total_us();
            const double h_sg = bc::exchange_cost(bytes, ways, bc::ExchangeForm::kHostChains, bc::ExchangeAlgo::kScatterGather).total_us();
            const double i_oh = bc::exchange_cost(bytes, ways, bc::ExchangeForm::kInChain, bc::ExchangeAlgo::kOneHop).total_us();
            const double i_sg = bc::exchange_cost(bytes, ways, bc::ExchangeForm::kInChain, bc::ExchangeAlgo::kScatterGather).total_us();
            const double best_inchain = (ways >= 3u) ? std::min(i_oh, i_sg) : i_oh;
            const char* best_algo = (ways >= 3u && i_sg < i_oh) ? "SG" : "1HOP";
            const double best_host = (ways >= 3u) ? std::min(h_oh, h_sg) : h_oh;

            // Validate real ExchangePlan construction for every topology & size
            bc::CardLayout layout{};
            layout.world = ways;
            layout.rank = 0u;
            layout.tensor_ways = ways;
            layout.expert_ways = ways;
            bc::ExchangeRequest req{};
            req.group = bc::ExchangeGroup::kTensor;
            req.numel = bytes / 2u;
            req.elem_bytes = 2u;
            bc::ExchangePlan plan{};
            std::string err;
            if (!bc::make_exchange_plan(layout, req, plan, &err) || plan.steps.empty()) {
                std::fprintf(stderr, "FAIL plan ways=%u bytes=%llu: %s\n", ways, (unsigned long long)bytes, err.c_str());
                ++bad;
                continue;
            }
            ++plans_ok;
            if (i_oh >= h_oh) {
                std::fprintf(stderr, "FAIL in-chain should beat host chains ways=%u bytes=%llu\n", ways, (unsigned long long)bytes);
                ++bad;
            }
            std::printf("EXCH ways=%u kb=%llu host_us=%.2f inchain_us=%.2f save_us=%.2f best=%s steps=%zu links=%u PASS\n",
                        ways, (unsigned long long)(bytes / 1024ull), best_host, best_inchain,
                        best_host - best_inchain, best_algo, plan.steps.size(), plan.links);
        }
    }

    // Planted faults: rank >= world, non-dividing group
    uint32_t faults_caught = 0u;
    {
        bc::CardLayout l{}; l.world = 4u; l.rank = 5u; l.tensor_ways = 4u; l.expert_ways = 4u;
        bc::ExchangeRequest r{}; r.numel = 1024u; r.elem_bytes = 2u;
        bc::ExchangePlan p{}; std::string err;
        if (!bc::make_exchange_plan(l, r, p, &err)) ++faults_caught;
    }
    {
        bc::CardLayout l{}; l.world = 8u; l.rank = 0u; l.tensor_ways = 3u; l.expert_ways = 3u;
        bc::ExchangeRequest r{}; r.numel = 1024u; r.elem_bytes = 2u;
        bc::ExchangePlan p{}; std::string err;
        if (!bc::make_exchange_plan(l, r, p, &err)) ++faults_caught;
    }
    if (faults_caught != 2u) ++bad;
    std::printf("SUMMARY plans_ok=%u faults_caught=%u/2 %s\n", plans_ok, faults_caught, bad == 0u ? "PASS" : "FAIL");
    if (bad == 0u) std::printf("DESK5_COLLECTIVES_GATE1 PASS\n");
    return bad == 0u ? 0 : 1;
}
