#pragma once
// Prepared chains a step keeps by key: one op (or a short run of ops) outside the step's own chain, built once per
// kernel epoch. `Map` is any map from the caller's key to ::ge::PreparedChain.
#include "banz/hw_direct_scal.hpp"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// How such a chain is built; `mme_b2b` follows BANZ_CHAIN_MME_B2B=1 (matrix ops of the chain without a barrier).
inline ::ge::ChainBuildOptions op_chain_options(bool mme_b2b) noexcept {
    ::ge::ChainBuildOptions o{};
    o.in_chain_sob_reset           = true;
    o.enable_qman_delta_compaction = false;
    o.enable_qman_compaction       = true;
    if (const char* v = mme_b2b ? std::getenv("BANZ_CHAIN_MME_B2B") : nullptr; v != nullptr && v[0] == '1') {
        o.enable_mme_b2b_no_eb = true;
    }
    return o;
}

// The kept chain of `key`; null when there is none, or it was built for kernels loaded before (that one is freed).
template <class Map, class Card>
const ::ge::PreparedChain* kept_chain(Map& chains, const typename Map::key_type& key, Card& dev) {
    const auto it = chains.find(key);
    if (it == chains.end()) return nullptr;
    if (it->second.valid() && it->second.kernel_epoch == dev.kernel_epoch()) return &it->second;
    if (it->second.valid() && dev.is_open()) dev.free_prepared_chain(it->second);
    chains.erase(it);
    return nullptr;
}

// Builds and keeps the chain of `key`. Null on a refusal, or with `ran_temp` when there was no room to keep it and
// the ops ran once as they are.
template <class Map, class Card>
const ::ge::PreparedChain* keep_chain(Map& chains, const typename Map::key_type& key, Card& dev,
                                      const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts,
                                      bool async_launch, bool& ran_temp, std::string* err) {
    ::ge::PreparedChain ch{};
    if (!dev.prepare_chain_or_temp(ops, ch, opts, async_launch, ran_temp, err) || ran_temp) return nullptr;
    return &chains.emplace(key, std::move(ch)).first->second;
}

template <class Map, class Card>
void free_chains(Map& chains, Card& dev) noexcept {
    if (dev.is_open()) {
        for (auto& kv : chains) {
            if (kv.second.valid()) dev.free_prepared_chain(kv.second);
        }
    }
    chains.clear();
}

}  // namespace banz::core::chain
