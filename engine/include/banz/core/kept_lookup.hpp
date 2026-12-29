// Core lookup of a kept chain for use: a hit makes the entry the youngest of its cache.
//
// The fault it closes: a cache that evicts its oldest entry and whose hits do not count as use throws out the chains
// every step runs, because those were built first. The next step then builds them all again (Qwen4's gated mean
// chains, 80 a prompt piece, about 10 ms in some pieces).
//
// Every lookup that launches the entry goes through find_used; a plain find() is for insert and eviction only.
#pragma once

namespace banz::core {

// `kept` maps a key to its entry; `order` lists the keys by use and offers touch(key).
template <class Map, class Order>
typename Map::iterator find_used(Map& kept, Order& order, const typename Map::key_type& key) {
    const auto it = kept.find(key);
    if (it != kept.end()) order.touch(key);
    return it;
}

}  // namespace banz::core
