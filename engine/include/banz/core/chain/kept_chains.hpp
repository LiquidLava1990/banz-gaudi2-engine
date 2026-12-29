// SPDX-License-Identifier: Apache-2.0
#pragma once
// Prepared chains a step part keeps under keys of its own for one state of the card's kernels, tied to the card's chain
// pool budget (BANZ_CHAIN_POOL_BUDGET=1), which frees the chains no step uses.
#include "banz/core/chain_pool_budget.hpp"
#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::chain {

struct KeptChains {
    struct Entry {
        ::ge::PreparedChain ch{};
        uint64_t            use_step = 0ULL;  // the card's chain pool budget step of the last use
    };
    uint64_t                            kernel_epoch = 0ULL;
    std::unordered_map<uint64_t, Entry> chains;
    ChainHolderLink                     pool_link;

    template <class Dev>
    void clear(Dev& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : chains) dev.free_prepared_chain(kv.second.ch);
        }
        chains.clear();
        kernel_epoch = 0ULL;
    }
    // Chains built before the card loaded its newest kernels go.
    template <class Dev>
    void follow_kernels(Dev& dev) {
        const uint64_t now = dev.kernel_epoch();
        if (kernel_epoch == now) return;
        clear(dev);
        kernel_epoch = now;
    }
    // Launches a kept chain (async), stamped with the budget's step.
    template <class Dev>
    bool launch_kept(Dev& dev, Entry& ent, std::string* e) {
        ent.use_step = pool_link.step();
        return dev.launch_chain_async(ent.ch, e);
    }
    // Prepares `ops` as the chain under `key` and launches it. When the card's chain pool budget found no room (it
    // logged why), the ops run once with no kept image instead, so the step goes on.
    template <class Dev>
    bool prepare_and_launch(Dev& dev, uint64_t key, const std::vector<::ge::ChainOpSpec>& ops,
                            const ::ge::ChainBuildOptions& opts, std::string* e) {
        const ChainPoolBudget* budget = dev.chain_pool_budget();
        if (budget != nullptr && !pool_link.attached_to(budget)) {
            tie_chain_map(pool_link, dev.chain_pool_budget_shared(), chains,
                          [&dev](::ge::PreparedChain& ch) { dev.free_prepared_chain(ch); });
        }
        ::ge::PreparedChain ch{};
        bool                ran_temp = false;
        if (!dev.prepare_chain_or_temp(ops, ch, opts, true, ran_temp, e)) return false;
        if (ran_temp) return true;
        auto it = chains.emplace(key, Entry{std::move(ch), 0ULL}).first;
        return launch_kept(dev, it->second, e);
    }
};

}  // namespace banz::core::chain
