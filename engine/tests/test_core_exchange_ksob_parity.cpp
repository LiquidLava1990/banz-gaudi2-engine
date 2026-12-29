// CTest test_core_exchange_ksob_parity: kSob, which now takes its plan choice from the core exchange choice, still
// makes the choices of its own rule from before the move (exchange_choice_oracle.hpp at four cards), seen through its
// private resolve_plan_for_payload and compute_rs_ag_shards_and_links (opened to this test only, so its size guards
// and BF16 wire pick count too): RS+AG or one hop, the chunks, the shards and links of each chunk; and the core plan
// stripes every write the way kSob does and binds the mesh the way kSob does. Covers every all-reduce size of a
// DeepSeek step at 1 to 6, 24 and 48 rows and a 2,048 row prompt piece, BF16 and FP32 calls (FP32 with and without the
// BF16 wire), RS+AG on and off, three slot sizes and 2 or 3 links, plus no receive slot (0) and a 2 byte slot, and
// compute_rs_ag_shards_and_links called on its own for every size. Opened from the core since kSob moved there (12-24,
// from tools/banz_dsv41_roce_ksob.hpp).
#include "exchange_choice_oracle.hpp"
#include "banz/core/exchange_mesh.hpp"
#include "banz/core/exchange_plan.hpp"
#include "banz/core/nic_watch.hpp"

// Everything kSob includes, first, so that only kSob's own class body is opened below.
#include "banz/core/exchange_ksob_early.hpp"
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz/edma_sram_prefetch.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#define private public
#include "banz/core/exchange_ksob.hpp"
#undef private

namespace {

namespace ks = banz::dsv41;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Config {
    size_t   slot_bytes = ks::kKsobDefaultSlotBytes;
    uint32_t links      = 3u;
    bool     rs_ag_on   = true;
    uint64_t rs_ag_min  = ks::kKsobDefaultRsAgMinBytes;
    bool     bf16_wire  = false;  // FP32 calls may go on a BF16 wire
};

// A kSob object with only the planning members set, as init would set them.
void setup(ks::Dsv41KsobAllReduce& k, const Config& c, uint32_t rank) {
    k.rank_              = rank;
    k.world_size_        = ks::kKsobWorldSize;
    k.rx_slot_bytes_     = c.slot_bytes;
    k.max_bytes_         = 0xFFFFFFFFu;
    k.provisioned_links_ = c.links;
    k.single_link_bytes_ = ks::kKsobDefaultSingleLinkBytes;
    k.rs_ag_ready_       = true;
    k.rs_ag_enabled_     = c.rs_ag_on;
    k.rs_ag_min_bytes_   = c.rs_ag_min;
    k.bf16_wire_enabled_ = c.bf16_wire;
    k.bf16_wire_ready_   = c.bf16_wire;
    k.bf16_tx_slot_bytes_ = c.bf16_wire ? c.slot_bytes : 0u;
    k.bf16_rs_src_va_    = c.bf16_wire ? 0x1000u : 0u;
    k.bf16_rs_ag_va_     = c.bf16_wire ? 0x2000u : 0u;
    k.peer_bf16_ag_va_[rank] = c.bf16_wire ? 0x3000u : 0u;
}

using Shards = std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize>;

struct Chunk {
    size_t   elem_offset  = 0u;
    size_t   numel        = 0u;
    bool     rs_ag        = false;
    uint32_t active_links = 0u;
    Shards   shards{};
};

struct Choice {
    bool               use_rs_ag = false;
    std::vector<Chunk> chunks;
};

// The chunks of one call that chose `out.use_rs_ag` and `chunk`: shards and links per chunk from `shards_of`, the
// one hop link rule otherwise.
template <typename ShardsOf>
void split_call(const Config& c, size_t numel, uint32_t eb, size_t chunk, ShardsOf shards_of, Choice& out) {
    for (size_t off = 0u; off < numel; off += chunk) {
        Chunk ch{};
        ch.elem_offset = off;
        ch.numel       = std::min(chunk, numel - off);
        ch.rs_ag       = out.use_rs_ag && shards_of(ch.numel, eb, ch.shards, ch.active_links);
        if (!ch.rs_ag) {
            ch.shards       = {};
            ch.active_links = banz::inchain_roce::select_adaptive_links_per_peer(
                static_cast<uint32_t>(ch.numel * eb), c.links, ks::kKsobDefaultSingleLinkBytes);
        }
        out.chunks.push_back(ch);
    }
}

// kSob's choices for one call, from its own functions (now on the core exchange choice).
bool ksob_choice(const ks::Dsv41KsobAllReduce& k, const Config& c, bool fp32, size_t numel, Choice& out, bool& bf16) {
    out          = Choice{};
    size_t chunk = 0u;
    if (!k.resolve_plan_for_payload(fp32, numel, out.use_rs_ag, chunk, &bf16)) return false;
    const auto shards_of = [&k](size_t n, uint32_t eb, Shards& s, uint32_t& links) {
        return k.compute_rs_ag_shards_and_links(n, eb, s, links);
    };
    split_call(c, numel, (fp32 && !bf16) ? 4u : 2u, chunk, shards_of, out);
    return true;
}

// The choices of kSob's rule from before the move, at four cards, for the same call and BF16 wire pick.
bool oracle_choice(const Config& c, bool fp32, bool bf16, size_t numel, Choice& out) {
    out = Choice{};
    exchange_oracle::Facts f{};
    f.world              = ks::kKsobWorldSize;
    f.rx_slot_bytes      = c.slot_bytes;
    f.bf16_tx_slot_bytes = c.bf16_wire ? c.slot_bytes : 0u;
    f.provisioned_links  = c.links;
    f.single_link_bytes  = ks::kKsobDefaultSingleLinkBytes;
    f.rs_ag_min_bytes    = c.rs_ag_min;
    f.rs_ag_on           = c.rs_ag_on;
    size_t chunk         = 0u;
    if (!exchange_oracle::resolve(f, fp32, bf16, numel, out.use_rs_ag, chunk)) return false;
    const auto shards_of = [&f](size_t n, uint32_t eb, Shards& s, uint32_t& links) {
        return exchange_oracle::shards_and_links(f, n, eb, s, links);
    };
    split_call(c, numel, (fp32 && !bf16) ? 4u : 2u, chunk, shards_of, out);
    return true;
}

bool same_chunk(const Chunk& a, const Chunk& b) {
    if (a.elem_offset != b.elem_offset || a.numel != b.numel || a.rs_ag != b.rs_ag) return false;
    if (a.active_links != b.active_links) return false;
    for (uint32_t r = 0u; r < ks::kKsobWorldSize; ++r) {
        if (a.shards[r].elem_offset != b.shards[r].elem_offset || a.shards[r].elem_count != b.shards[r].elem_count) {
            return false;
        }
    }
    return true;
}

// Every write of the core plan of each chunk is striped the way kSob stripes it.
bool same_stripes(const banz::core::ExchangePlan& p, uint32_t eb) {
    for (const banz::core::ExchangeStep& s : p.steps) {
        if (s.kind != banz::core::ExchangeStepKind::kSend) continue;
        std::array<uint32_t, banz::kG2LinksPerPeer> off{};
        std::array<uint32_t, banz::kG2LinksPerPeer> len{};
        if (!ks::ksob_detail::compute_stripes(static_cast<uint32_t>(s.bytes), eb, p.links, off, len)) return false;
        for (uint32_t i = 0u; i < p.links; ++i) {
            if (s.stripes[i].offset != off[i] || s.stripes[i].bytes != len[i]) return false;
        }
    }
    return true;
}

void check_stripes(const Config& c, uint32_t rank, size_t numel, uint32_t eb, const std::string& tag) {
    banz::core::CardLayout layout{};
    banz::core::make_layout({banz::core::LayoutKind::kTensor, ks::kKsobWorldSize}, rank, layout, nullptr);
    banz::core::ExchangeRequest req{};
    req.numel                         = numel;
    req.elem_bytes                    = eb;
    req.wire.links_per_peer           = c.links;
    req.wire.single_link_below_bytes  = ks::kKsobDefaultSingleLinkBytes;
    req.wire.scatter_gather_min_bytes = c.rs_ag_on ? c.rs_ag_min : std::numeric_limits<uint64_t>::max();
    req.wire.slot_bytes               = c.slot_bytes;
    std::vector<banz::core::ExchangeChunk> chunks;
    banz::core::make_exchange_chunks(layout, req, chunks, nullptr);
    bool ok = !chunks.empty();
    for (const banz::core::ExchangeChunk& ch : chunks) ok = ok && same_stripes(ch.plan, eb);
    check(ok, tag + ": stripes equal kSob");
}

void check_call(const Config& c, uint32_t rank, bool fp32, size_t numel) {
    ks::Dsv41KsobAllReduce k;
    setup(k, c, rank);
    const std::string tag = std::to_string(numel) + (fp32 ? " fp32" : " bf16") + " r" + std::to_string(rank) +
                            " slot " + std::to_string(c.slot_bytes) + " links " + std::to_string(c.links) +
                            (c.rs_ag_on ? " rsag" : " onehop") + (c.bf16_wire ? " bf16wire" : "");
    Choice     got{};
    bool       bf16    = false;
    const bool got_ok  = ksob_choice(k, c, fp32, numel, got, bf16);
    Choice     want{};
    const bool want_ok = oracle_choice(c, fp32, bf16, numel, want);
    check(got_ok == want_ok, tag + ": kSob answers as its old rule");
    if (!got_ok || !want_ok) return;
    check(got.use_rs_ag == want.use_rs_ag, tag + ": RS+AG equals the old rule");
    check(got.chunks.size() == want.chunks.size(), tag + ": chunk count equals the old rule (" +
                                                       std::to_string(got.chunks.size()) + " vs " +
                                                       std::to_string(want.chunks.size()) + ")");
    for (size_t i = 0u; i < std::min(got.chunks.size(), want.chunks.size()); ++i) {
        check(same_chunk(got.chunks[i], want.chunks[i]), tag + ": chunk " + std::to_string(i) + " equals the old rule");
    }
    check_stripes(c, rank, numel, (fp32 && !bf16) ? 4u : 2u, tag);
}

// compute_rs_ag_shards_and_links called on its own (as kSob's CCB compile does with a whole payload), against the
// old rule, for both wire element sizes.
void check_shards_direct(const Config& c, uint32_t rank, size_t numel) {
    ks::Dsv41KsobAllReduce k;
    setup(k, c, rank);
    exchange_oracle::Facts f{};
    f.world             = ks::kKsobWorldSize;
    f.rx_slot_bytes     = c.slot_bytes;
    f.provisioned_links = c.links;
    f.single_link_bytes = ks::kKsobDefaultSingleLinkBytes;
    for (const uint32_t eb : {2u, 4u}) {
        Shards     got{};
        Shards     want{};
        uint32_t   got_links  = 0u;
        uint32_t   want_links = 0u;
        const bool got_ok     = k.compute_rs_ag_shards_and_links(numel, eb, got, got_links);
        const bool want_ok    = exchange_oracle::shards_and_links(f, numel, eb, want, want_links);
        const std::string tag = std::to_string(numel) + " eb " + std::to_string(eb) + " slot " +
                                std::to_string(c.slot_bytes) + " links " + std::to_string(c.links);
        check(got_ok == want_ok, tag + ": shards answer as the old rule");
        if (!got_ok || !want_ok) continue;
        check(got_links == want_links, tag + ": links equal the old rule");
        Chunk a{};
        Chunk b{};
        a.shards = got;
        b.shards = want;
        check(same_chunk(a, b), tag + ": shards equal the old rule");
    }
}


// kSob's binding at four cards: the published mesh of ranks 0 to 3 (16 banks, RS SOB and AG SOB) gives each rank's
// endpoints the same slot and SOB targets as the core board with 2 phases.
uint32_t sob27(uint32_t id) {
    return static_cast<uint32_t>((banz::inchain_roce::kG2Dcore0SmObjsBase + banz::inchain_roce::kG2DcoreStride) &
                                 banz::inchain_roce::kG2Sob27Mask) + 4u * id;
}

void fill_mesh(ks::ksob_detail::KsobMesh& m, banz::core::ExchangeMeshBoard& b) {
    b.ways   = 4u;
    b.banks  = ks::kKsobNumBanks;
    b.phases = 2u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t k = 0u; k < ks::kKsobNumBanks; ++k) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                m.rx_bank_va[r][k][s] = 0x1001000000000000ull + (uint64_t(r) << 32) + (uint64_t(k) << 24) + (uint64_t(s) << 16);
                b.rx_slot_va[r][k][s] = m.rx_bank_va[r][k][s];
            }
            m.sob_lbw27[r][k]    = sob27(200u + r * 64u + k);
            m.sob_ag_lbw27[r][k] = sob27(200u + r * 64u + 32u + k);
            b.sob_lbw27[r][k][0] = m.sob_lbw27[r][k];
            b.sob_lbw27[r][k][1] = m.sob_ag_lbw27[r][k];
        }
    }
}

bool same_targets(const ks::ksob_detail::KsobEndpoint& ep, const banz::core::ExchangePeerTargets& t) {
    if (ep.peer_rank != t.peer) return false;
    for (uint32_t k = 0u; k < ks::kKsobNumBanks; ++k) {
        const bool ok = ep.peer_rx_va[k] == t.rx_va[k] && ep.peer_sob_lbw27[k] == t.sob_lbw27[k][0] &&
                        ep.peer_sob_ag_lbw27[k] == t.sob_lbw27[k][1];
        if (!ok) return false;
    }
    return true;
}

void check_mesh_targets() {
    auto                          mesh  = std::make_unique<ks::ksob_detail::KsobMesh>();
    banz::core::ExchangeMeshBoard board{};
    fill_mesh(*mesh, board);
    for (uint32_t self = 0u; self < 4u; ++self) {
        ks::Dsv41KsobAllReduce k;
        k.rs_ag_ready_ = true;
        for (uint32_t p = 0u; p < 4u; ++p) {
            if (p == self) continue;
            k.endpoints_.emplace_back();
            k.endpoints_.back().peer_rank = p;
        }
        std::string                                  err;
        std::vector<banz::core::ExchangePeerTargets> t;
        const bool ok = k.bind_peer_targets_from_mesh(*mesh, self, err) &&
                        banz::core::bind_exchange_targets(board, self, t, &err) && t.size() == k.endpoints_.size();
        bool same = ok;
        for (size_t i = 0u; same && i < t.size(); ++i) same = same_targets(k.endpoints_[i], t[i]);
        check(same, "rank " + std::to_string(self) + ": core targets equal kSob's binding (" + err + ")");
    }
}

// Hook point of the core network watch (core/nic_watch.hpp, lane hangnic): once a card's endpoint table is built kSob
// hands every endpoint over (its port, peer, link, FIFO size, the producer index in the port state and the hardware
// consumer mirror, both read live at a timeout), and clear() takes them back.
void check_nic_watch_hook() {
    namespace nw = banz::core::nic_watch;
    nw::reset_for_test();
    banz::DirectRocePortState port{};
    port.fifo_pi      = 40u;
    uint32_t mirror   = 30u;
    ks::Dsv41KsobAllReduce k;
    ks::ksob_detail::KsobEndpoint ep{};
    ep.peer_rank        = 1u;
    ep.link_idx         = 2u;
    ep.hw_nic           = 7u;
    ep.fifo_max_entries = 64u;
    ep.port_state       = &port;
    ep.fifo_ci_ptr      = &mirror;
    k.endpoints_.push_back(ep);
    k.publish_nic_watch(5u);
    const std::string behind = nw::text(5u);
    check(behind.find("mod5 port7 peer1 link2 pi=40 ci=30 behind=10") != std::string::npos, "kSob endpoint handed over: " + behind);
    mirror = 40u;  // the NIC caught up: the watch reads the live mirror, not a copy
    const std::string even = nw::text(5u);
    check(even.find("mod5 even") != std::string::npos, "the mirror is read live: " + even);
    k.clear();
    const std::string gone = nw::text(5u);
    check(gone.find("no network endpoint watched on this card") != std::string::npos, "clear() takes the endpoints back: " + gone);
    ep.port_state = nullptr;  // an endpoint with no port state has no producer index: unread, not a crash
    k.endpoints_.push_back(ep);
    k.publish_nic_watch(5u);
    check(nw::text(5u).find("port7 peer1 link2 unread") != std::string::npos, "no port state reads as unread");
}

std::vector<Config> configs() {
    std::vector<Config> out;
    for (const size_t slot : {ks::kKsobDefaultSlotBytes, size_t{1u} << 20, size_t{65536u}}) {
        for (const uint32_t links : {3u, 2u}) {
            for (const bool rs : {true, false}) {
                for (const bool bf16 : {false, true}) out.push_back({slot, links, rs, ks::kKsobDefaultRsAgMinBytes, bf16});
            }
        }
    }
    out.push_back({ks::kKsobDefaultSlotBytes, 3u, true, 131072u, false});
    // No receive slot (kSob's teardown sets 0; the core reads a 0 slot as "any part fits") and a slot smaller than
    // one value (2 bytes against an FP32 value, FP32 wire only: a 2 byte wire would make one-value chunks): kSob must
    // refuse both as its old rule did.
    for (const bool rs : {true, false}) {
        for (const bool bf16 : {false, true}) out.push_back({0u, 3u, rs, ks::kKsobDefaultRsAgMinBytes, bf16});
        out.push_back({2u, 3u, rs, ks::kKsobDefaultRsAgMinBytes, false});
    }
    return out;
}

// Two cards: every BF16 sum goes one hop in pieces of at most a slot, covering all of it; FP32 has no kernel there and is
// refused; the in chain facts are good at two and four cards and at no other count.
void check_two_cards() {
    for (const size_t numel : {size_t{6656u}, size_t{16u * 6656u}, size_t{272u * 6656u}, size_t{2048u * 6656u}}) {
        const Config           c{};
        ks::Dsv41KsobAllReduce k;
        setup(k, c, 1u);
        k.world_size_     = 2u;
        bool   rs_ag      = true;
        size_t chunk      = 0u;
        const std::string tag = "two cards, " + std::to_string(numel) + " values";
        const bool        ok  = k.resolve_plan_for_payload(false, numel, rs_ag, chunk);
        check(ok && !rs_ag, tag + ": one hop");
        check(chunk > 0u && chunk * 2u <= c.slot_bytes, tag + ": a piece fits its slot");
        check(!k.resolve_plan_for_payload(true, numel, rs_ag, chunk), tag + ": FP32 is refused");
    }
    for (uint32_t world = 1u; world <= 8u; ++world) {
        ks::Dsv41KsobAllReduce::KsobInChainHardwareSpec hw{};
        hw.small_ring128_ready = true;
        hw.world_size          = world;
        hw.rank                = world - 1u;
        hw.provisioned_links   = 3u;
        hw.num_endpoints       = (world - 1u) * 3u;
        check(hw.valid() == (world == 2u || world == 4u), "in chain facts at " + std::to_string(world) + " cards");
    }
}

}  // namespace

int main() {
    check_two_cards();
    check(ks::kKsobWorldSize == 4u, "kSob takes at most four cards");
    check_mesh_targets();
    check_nic_watch_hook();
    // DeepSeek rows are 5120 values; odd counts and the kSob switch points too.
    std::vector<size_t> sizes;
    for (const size_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 24u, 48u, 2048u}) sizes.push_back(rows * 5120u);
    for (const size_t n : {32767u, 32768u, 131071u, 131072u, 131073u, 245760u + 391u, 1573249u}) sizes.push_back(n);
    for (const Config& c : configs()) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (const size_t n : sizes) {
                if (c.slot_bytes != 2u) check_call(c, r, false, n);  // the 2 byte slot is an FP32 case
                check_call(c, r, true, n);
                check_shards_direct(c, r, n);
            }
        }
    }
    std::printf("test_core_exchange_ksob_parity: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
