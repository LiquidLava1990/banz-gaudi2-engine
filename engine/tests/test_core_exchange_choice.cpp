// CTest test_core_exchange_choice: the per-call exchange choice of the core (exchange_call_chunking,
// exchange_shard_links) on TP1, TP2, TP4 and TP8, checked against the rule the four card path ran before the move
// (exchange_choice_oracle.hpp, the card count as a parameter): scatter-gather or one hop, the values a chunk holds,
// and the shards and links of every scatter-gather chunk. One or two cards always go one hop (the make_exchange_plan
// rule), so there the answer must equal the old rule with scatter-gather off. Sizes: every all-reduce of a 5,120 wide
// step at 1 to 6, 24 and 48 rows and a 2,048 row prompt piece, plus odd counts and the switch points; BF16 and FP32
// calls, FP32 with and without a BF16 wire, scatter-gather on and off, four slot sizes and 1 to 3 links. No card.
#include "banz/core/exchange_plan.hpp"
#include "exchange_choice_oracle.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
using Shards   = std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize>;

int                     g_checks   = 0;
int                     g_failures = 0;
std::map<uint32_t, int> g_checks_per_tp;
uint32_t                g_tp = 0u;

void check(bool ok, const std::string& what) {
    ++g_checks;
    ++g_checks_per_tp[g_tp];
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL TP%u: %s\n", g_tp, what.c_str());
    }
}

struct Config {
    size_t   slot      = 3u << 20;
    uint32_t links     = 3u;
    bool     rs_ag_on  = true;
    uint64_t rs_ag_min = 262144u;
    size_t   bf16_tx   = 0u;  // BF16 wire TX slot of an FP32 call on a BF16 wire
};

core::ExchangeWire wire_of(const Config& c) {
    core::ExchangeWire w{};
    w.links_per_peer           = c.links;
    w.single_link_below_bytes  = 65536u;
    w.scatter_gather_min_bytes = c.rs_ag_on ? c.rs_ag_min : std::numeric_limits<uint64_t>::max();
    w.slot_bytes               = c.slot;
    return w;
}

exchange_oracle::Facts facts_of(const Config& c, uint32_t world) {
    exchange_oracle::Facts f{};
    f.world              = world;
    f.rx_slot_bytes      = c.slot;
    f.bf16_tx_slot_bytes = c.bf16_tx;
    f.provisioned_links  = c.links;
    f.single_link_bytes  = 65536u;
    f.rs_ag_min_bytes    = c.rs_ag_min;
    f.rs_ag_on           = c.rs_ag_on;
    return f;
}

bool same_shards(const Shards& a, const Shards& b, uint32_t ways) {
    for (uint32_t r = 0u; r < ways; ++r) {
        const bool same = a[r].owner_rank == b[r].owner_rank && a[r].elem_offset == b[r].elem_offset &&
                          a[r].elem_count == b[r].elem_count;
        if (!same) return false;
    }
    return true;
}

void check_shards(const Config& c, uint32_t ways, size_t chunk, uint32_t eb, const std::string& tag) {
    Shards   want{};
    Shards   got{};
    uint32_t want_links = 0u;
    uint32_t got_links  = 0u;
    const bool want_ok  = exchange_oracle::shards_and_links(facts_of(c, ways), chunk, eb, want, want_links);
    const bool got_ok   = core::exchange_shard_links(ways, chunk, eb, wire_of(c), got, got_links);
    const std::string t = tag + " chunk " + std::to_string(chunk) + " eb " + std::to_string(eb);
    check(got_ok == want_ok, t + ": shard answer equals the old rule");
    if (got_ok && want_ok) {
        check(got_links == want_links, t + ": links equal the old rule");
        check(same_shards(got, want, ways), t + ": shards equal the old rule");
    }
}

void check_call(const Config& c, uint32_t ways, bool fp32, bool bf16_wire, size_t numel) {
    const std::string tag = std::to_string(numel) + (fp32 ? (bf16_wire ? " fp32/bf16wire" : " fp32") : " bf16") +
                            " slot " + std::to_string(c.slot) + " links " + std::to_string(c.links) +
                            (c.rs_ag_on ? " rsag" : " onehop") + " tx " + std::to_string(c.bf16_tx);
    exchange_oracle::Facts f = facts_of(c, ways);
    if (ways < 3u) f.rs_ag_on = false;  // one or two cards: one hop
    bool       want_sg    = false;
    size_t     want_chunk = 0u;
    const bool want_ok    = exchange_oracle::resolve(f, fp32, bf16_wire, numel, want_sg, want_chunk);
    const uint32_t eb     = (fp32 && !bf16_wire) ? 4u : 2u;
    core::ExchangeRequest req{};
    req.numel             = numel;
    req.elem_bytes        = eb;
    req.wire              = wire_of(c);
    const uint64_t one_hop = bf16_wire ? std::min<uint64_t>(c.slot, c.bf16_tx) : c.slot;
    core::ExchangeChunking how{};
    const bool got_ok = core::exchange_call_chunking(ways, req, one_hop, how);
    check(got_ok == want_ok, tag + ": answer equals the old rule");
    if (!got_ok || !want_ok) return;
    check(how.scatter_gather == want_sg, tag + ": scatter-gather equals the old rule");
    check(how.chunk_elems == want_chunk, tag + ": chunk equals the old rule (" + std::to_string(how.chunk_elems) +
                                             " vs " + std::to_string(want_chunk) + ")");
    if (!want_sg) return;
    check_shards(c, ways, std::min(want_chunk, numel), eb, tag);
    if (numel > want_chunk && numel % want_chunk != 0u) check_shards(c, ways, numel % want_chunk, eb, tag + " tail");
}

std::vector<Config> configs() {
    std::vector<Config> out;
    for (const size_t slot : {size_t{3u} << 20, size_t{1u} << 20, size_t{65536u}, size_t{192u}}) {
        for (const uint32_t links : {3u, 2u, 1u}) {
            for (const bool rs : {true, false}) {
                for (const size_t tx : {size_t{0u}, slot, slot / 2u}) out.push_back({slot, links, rs, 262144u, tx});
            }
        }
    }
    out.push_back({size_t{3u} << 20, 3u, true, 131072u, 0u});
    out.push_back({size_t{3u} << 20, 3u, true, 0u, 0u});
    return out;
}

std::vector<size_t> sizes() {
    std::vector<size_t> out;
    for (const size_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 24u, 48u, 2048u}) out.push_back(rows * 5120u);
    for (const size_t n : {1u, 127u, 255u, 32767u, 32768u, 131071u, 131072u, 131073u, 245760u + 391u, 1573249u}) {
        out.push_back(n);
    }
    return out;
}

void check_world(uint32_t ways) {
    g_tp = ways;
    for (const Config& c : configs()) {
        for (const size_t n : sizes()) {
            check_call(c, ways, false, false, n);
            check_call(c, ways, true, false, n);
            check_call(c, ways, true, true, n);
            check_shards(c, ways, n, 2u, "direct");
            check_shards(c, ways, n, 4u, "direct");
        }
    }
    core::ExchangeRequest req{};
    req.numel      = 5120u;
    req.wire       = wire_of(Config{});
    core::ExchangeChunking how{};
    req.elem_bytes = 3u;
    check(!core::exchange_call_chunking(ways, req, req.wire.slot_bytes, how), "element size 3 refused");
    req.elem_bytes = 2u;
    req.numel      = 0u;
    check(!core::exchange_call_chunking(ways, req, req.wire.slot_bytes, how), "no values refused");
    Shards   shards{};
    uint32_t links = 0u;
    check(!core::exchange_shard_links(ways, ways * 128u - 1u, 2u, req.wire, shards, links) && links == 0u,
          "a chunk below ways x 128 values refused");
}

}  // namespace

int main() {
    for (const uint32_t ways : {1u, 2u, 4u, 8u}) check_world(ways);
    g_tp = 0u;
    core::ExchangeRequest req{};
    req.numel = 5120u;
    core::ExchangeChunking how{};
    Shards   shards{};
    uint32_t links = 0u;
    check(!core::exchange_call_chunking(0u, req, 0u, how), "0 cards refused");
    check(!core::exchange_call_chunking(::ge::kMaxWorldSize + 1u, req, 0u, how), "above kMaxWorldSize refused");
    check(!core::exchange_shard_links(0u, 5120u, 2u, req.wire, shards, links), "shards over 0 cards refused");
    for (const auto& [tp, n] : g_checks_per_tp) {
        if (tp != 0u) std::printf("test_core_exchange_choice: TP%u %d checks\n", tp, n);
    }
    std::printf("test_core_exchange_choice: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
