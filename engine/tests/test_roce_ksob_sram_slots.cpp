// CTest test_roce_ksob_sram_slots: kSob's SRAM receive slots (BANZ_DSV41_ROCE_KSOB_SRAM). No card.
//   1. The switch and the planner: off unless "1", the ring beside the real attention and expert layouts, and every
//      refusal (size, alignment, window, overlap, tail in use, not four cards).
//   2. Four cards' real execute_allreduce on a recording card: the work requests they wrote are run on made up card
//      memory. Each write lands in its sender's slot, no two writes meet, the command order holds and all cards hold the
//      canonical sum, in SRAM for 6 to 64 rows and in HBM for everything else.
//   3. The reuse of the two banks with four asynchronous cards: no slot is written before it was read, with a control
//      that shows the check does find a missing wait.
//   4. The modelled time a decode step saves (printed as METRIC lines).
#include "../../addons/dsv41/runner/banz_dsv41_direct_decode.hpp"

#include "banz/abort_coordinator.hpp"
#include "banz/chain_slab_allocator.hpp"
#include "banz/contracts.hpp"
#include "banz/core/exchange_cost.hpp"
#include "banz/core/exchange_host_sum.hpp"
#include "banz/core/exchange_mesh.hpp"
#include "banz/core/exchange_plan.hpp"
#include "banz/core/nic_watch.hpp"
#include "banz/edma_sram_prefetch.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_loader.hpp"
#include "recording_card.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

// Everything kSob includes stands above, so only its own classes are opened here.
#define private public
#include "banz/core/exchange_ksob.hpp"
#undef private

namespace {

namespace dd = banz::dsv41;
namespace ir = banz::inchain_roce;
namespace ks = banz::dsv41;
using ks::KsobSramConfig;
using ks::KsobSramPlan;
using ks::KsobSramRange;
using ks::KsobSramRefusal;
using ks::KsobSramUsers;
using Ksob = ks::Dsv41KsobAllReduce;
using ks::ksob_detail::KsobSramBanks;
using ks::ksob_detail::KsobSramRelease;

constexpr uint32_t kCards  = ks::kKsobWorldSize;
constexpr uint32_t kHidden = 5120u;
constexpr uint64_t kKiB    = 1024ULL;
constexpr uint64_t kMiB    = 1024ULL * kKiB;
constexpr std::array<uint32_t, 6> kSramRows{6u, 12u, 24u, 36u, 48u, 64u};

constexpr KsobSramRange kWindow{ge::kGaudi2SramBaseAddr, ge::kSramTotalBytes};

static_assert(ks::kKsobSramRawBytes == ge::kGaudi2SramRawBytes);
static_assert(ks::kKsobSramBottomGuard == dd::kDirectDecodeSramReservedBottom);
static_assert(ks::kKsobSramPlannerMax == dd::kDirectDecodeMaxSramBytes);

int g_checks     = 0;
int g_failures   = 0;
int g_fallbacks  = 0;  // refused cases that went to the HBM ring as they must
int g_collisions = 0;  // writes that met another write, an SRAM user or an unread slot

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void fallback(bool in_hbm, const std::string& what) {
    check(in_hbm, what);
    if (in_hbm) ++g_fallbacks;
}

constexpr uint64_t wire_bytes_of(uint32_t rows) { return uint64_t(rows) * kHidden * 2ULL; }

KsobSramConfig switched_on() {
    KsobSramConfig cfg{};
    cfg.on = true;
    return cfg;
}

// ---- 1. switch and planner ----

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

void test_switch() {
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "true", "01", "1 ", "2"}) {
        set_env(ks::kKsobSramEnv, v);
        fallback(!ks::ksob_sram_config_from_env().on, std::string("off for ") + (v != nullptr ? v : "unset"));
    }
    set_env(ks::kKsobSramEnv, "1");
    KsobSramConfig cfg = ks::ksob_sram_config_from_env();
    check(cfg.on && !cfg.malformed && !cfg.tail_taken && !cfg.has_offset && cfg.bytes == 0ULL, "on with defaults");

    set_env(ks::kKsobSramOffsetEnv, "49545216");
    set_env(ks::kKsobSramBytesEnv, "768000");
    cfg = ks::ksob_sram_config_from_env();
    check(cfg.has_offset && cfg.offset == 49545216ULL && cfg.bytes == 768000ULL && !cfg.malformed, "offset and size");

    for (const char* bad : {"-1", "0x100", "12k", " 4096", "99999999999999999999999"}) {
        set_env(ks::kKsobSramOffsetEnv, bad);
        check(ks::ksob_sram_config_from_env().malformed, std::string("malformed offset ") + bad);
    }
    set_env(ks::kKsobSramOffsetEnv, nullptr);
    set_env(ks::kKsobSramBytesEnv, "0");
    cfg = ks::ksob_sram_config_from_env();
    fallback(ks::plan_ksob_sram_ring(cfg, kCards, kWindow, ks::ksob_sram_planner_users(kWindow)).why ==
                 KsobSramRefusal::kBadConfig, "a size of 0 is refused");
    set_env(ks::kKsobSramBytesEnv, nullptr);

    for (const char* other : {"BANZ_CORE_DUAL_MICROBATCH", "BANZ_CORE_ROCE_INCHAIN_SRAM", "BANZ_DSV41_COMPACT_MOE_RMW3OP"}) {
        set_env(other, "1");
        cfg = ks::ksob_sram_config_from_env();
        fallback(ks::plan_ksob_sram_ring(cfg, kCards, kWindow, ks::ksob_sram_planner_users(kWindow)).why ==
                     KsobSramRefusal::kTailTaken, std::string(other) + " uses the top of SRAM");
        set_env(other, nullptr);
    }
    set_env(ks::kKsobSramEnv, nullptr);
}

// The most SRAM the attention of `rows` rows fills, its matrix tiles for every key bucket included.
KsobSramRange attention_users(const dd::DirectDecodeDims& dims, uint32_t rows, const KsobSramRange& window) {
    dd::DirectDecodeAttnSramLayout attn{};
    std::string                    err;
    const bool built = dd::DirectDecodeAttnSramLayout::build(window.base, window.bytes, rows, dims, attn, &err, true);
    check(built, "attention layout: " + err);
    KsobSramRange out{attn.base, attn.total_bytes};
    for (const uint32_t keys : dd::kDdMmeAttnKeyBuckets) {
        dd::DdMmeAttnShape      shape{};
        dd::DdMmeAttnSramLayout tiles{};
        if (!dd::DdMmeAttnShape::plan(dims.mme_attn, rows, keys, dd::DdMmeAttnSramLayout::free_after(attn), shape, &err) ||
            !dd::DdMmeAttnSramLayout::build_after(attn, shape, tiles, &err)) {
            continue;
        }
        out.bytes = std::max(out.bytes, tiles.combined_bytes());
    }
    return out;
}

KsobSramRange rmw_users(const dd::DirectDecodeDims& dims, uint32_t cap, const KsobSramRange& window) {
    dd::DirectDecodeRmwSramLayout rmw{};
    std::string                   err;
    const bool built = dd::DirectDecodeRmwSramLayout::build(window.base, window.bytes, cap, dims, rmw, &err);
    check(built, "expert layout: " + err);
    return {rmw.base, rmw.total_bytes};
}

void check_apart(const KsobSramPlan& p, const KsobSramRange& window, const KsobSramUsers& users, const std::string& tag) {
    check(p.ready(), tag + ": planned, " + ks::ksob_sram_why(p.why));
    if (!p.ready()) return;
    const bool apart = ks::ksob_sram_apart(p.ring, users.rmw) && ks::ksob_sram_apart(p.ring, users.attention);
    if (!apart) ++g_collisions;
    check(apart, tag + ": apart from experts and attention");
    check(window.holds(p.ring) && p.ring.bytes <= ks::kKsobSramCapBytes, tag + ": in the window and under 1.5 MiB");
    check(p.slot_bytes % 256ULL == 0ULL && p.ring.base % 256ULL == 0ULL, tag + ": 256 byte aligned");
    std::vector<KsobSramRange> slots;
    for (uint32_t b = 0u; b < ks::kKsobSramBanks; ++b) {
        for (uint32_t peer = 0u; peer < ks::kKsobSramPeers; ++peer) slots.push_back({p.slot_va(b, peer), p.slot_bytes});
    }
    for (size_t i = 0u; i < slots.size(); ++i) {
        check(p.ring.holds(slots[i]), tag + ": slot in the ring");
        for (size_t j = i + 1u; j < slots.size(); ++j) check(ks::ksob_sram_apart(slots[i], slots[j]), tag + ": slots apart");
    }
    check(p.slot_va(2u, 0u) == 0ULL && p.slot_va(0u, 3u) == 0ULL, tag + ": no slot past the ring");
}

void test_planner() {
    const KsobSramUsers most = ks::ksob_sram_planner_users(kWindow);
    KsobSramPlan        p    = ks::plan_ksob_sram_ring(switched_on(), kCards, kWindow, most);
    check_apart(p, kWindow, most, "planner limit");
    check(p.slot_bytes == 130560ULL && p.ring.bytes == 783360ULL, "planner limit: 783,360 bytes above it");

    dd::DirectDecodeDims whole{}, sharded{};
    sharded.moe_tp_sharded = true;
    for (const bool shard : {false, true}) {
        for (const uint32_t cap : {8u, 32u}) {
            const dd::DirectDecodeDims& dims = shard ? sharded : whole;
            for (const uint32_t rows : {6u, 8u, 16u, 32u, 48u, 64u}) {
                const KsobSramUsers users{rmw_users(dims, cap, kWindow), attention_users(dims, rows, kWindow)};
                const std::string   tag = std::string(shard ? "sharded" : "whole") + " experts, cap " + std::to_string(cap) +
                                        ", rows " + std::to_string(rows);
                p = ks::plan_ksob_sram_ring(switched_on(), kCards, kWindow, users);
                check_apart(p, kWindow, users, tag);
                if (rows == 64u) {
                    std::printf("LAYOUT %s: experts end %.2f MiB, attention end %.2f MiB, slot %llu bytes\n", tag.c_str(),
                                double(users.rmw.end() - kWindow.base) / double(kMiB),
                                double(users.attention.end() - kWindow.base) / double(kMiB),
                                static_cast<unsigned long long>(p.slot_bytes));
                }
            }
        }
    }
}

void refuses(const KsobSramConfig& cfg, uint32_t world, const KsobSramRange& window, const KsobSramUsers& users,
             KsobSramRefusal why, const std::string& what) {
    const KsobSramPlan p = ks::plan_ksob_sram_ring(cfg, world, window, users);
    fallback(p.why == why && !p.ready() && p.slot_va(0u, 0u) == 0ULL && !p.takes(2u, wire_bytes_of(6u), wire_bytes_of(6u)),
             what + ": " + ks::ksob_sram_why(p.why));
}

void test_refusals() {
    const KsobSramUsers  most = ks::ksob_sram_planner_users(kWindow);
    const KsobSramRange  low{kWindow.base + 256ULL * kKiB, 12ULL * kMiB};
    const KsobSramUsers  small{low, low};
    KsobSramConfig       cfg{};
    refuses(cfg, kCards, kWindow, most, KsobSramRefusal::kOff, "switch unset");
    cfg = switched_on();
    for (const uint32_t world : {1u, 2u, 3u, 8u}) refuses(cfg, world, kWindow, small, KsobSramRefusal::kWorld, "not four cards");
    refuses(cfg, kCards, {}, small, KsobSramRefusal::kNoWindow, "no window");
    refuses(cfg, kCards, {kWindow.base, 49ULL * kMiB}, small, KsobSramRefusal::kNoWindow, "window larger than the SRAM");
    refuses(cfg, kCards, {UINT64_MAX - 4096ULL, 1ULL * kMiB}, small, KsobSramRefusal::kNoWindow, "window that wraps");
    refuses(cfg, kCards, kWindow, KsobSramUsers{{}, low}, KsobSramRefusal::kBadUsers, "experts unknown");
    refuses(cfg, kCards, kWindow, KsobSramUsers{low, {}}, KsobSramRefusal::kBadUsers, "attention unknown");
    refuses(cfg, kCards, kWindow, KsobSramUsers{low, {0x1000ULL, 64ULL}}, KsobSramRefusal::kBadUsers, "attention elsewhere");
    refuses(cfg, kCards, kWindow, KsobSramUsers{kWindow, low}, KsobSramRefusal::kBadSize, "experts fill the SRAM");

    const auto at = [](uint64_t offset, uint64_t bytes) {
        KsobSramConfig c = switched_on();
        c.has_offset     = true;
        c.offset         = offset;
        c.bytes          = bytes;
        return c;
    };
    const uint64_t cap = ks::kKsobSramCapBytes, clear = 20ULL * kMiB;
    check(ks::plan_ksob_sram_ring(at(clear, cap), kCards, kWindow, small).ready(), "a full ring at 20 MiB");
    refuses(at(clear, cap + ks::kKsobSramStride), kCards, kWindow, small, KsobSramRefusal::kBadSize, "over 1.5 MiB");
    refuses(at(clear, 2ULL * kMiB), kCards, kWindow, small, KsobSramRefusal::kBadSize, "2 MiB");
    refuses(at(clear, cap - 256ULL), kCards, kWindow, small, KsobSramRefusal::kBadSize, "slots not whole");
    refuses(at(clear, 1536ULL), kCards, kWindow, small, KsobSramRefusal::kBadSize, "slots under 4 KiB");
    for (const uint64_t off : {1ULL, 64ULL, 128ULL, 255ULL}) {
        refuses(at(clear + off, cap), kCards, kWindow, small, KsobSramRefusal::kUnaligned, "base off by " + std::to_string(off));
    }
    refuses(at(0ULL, cap), kCards, kWindow, small, KsobSramRefusal::kOutsideWindow, "in the bottom guard");
    refuses(at(kWindow.bytes, cap), kCards, kWindow, small, KsobSramRefusal::kOutsideWindow, "at the window's end");
    refuses(at(47ULL * kMiB, cap), kCards, kWindow, small, KsobSramRefusal::kOutsideWindow, "past the window's end");
    refuses(at(UINT64_MAX - 255ULL, cap), kCards, kWindow, small, KsobSramRefusal::kOutsideWindow, "offset that wraps");

    const KsobSramRange high{kWindow.base + 30ULL * kMiB, 4ULL * kMiB};
    for (const uint64_t off : {30ULL * kMiB, 34ULL * kMiB - 256ULL, 30ULL * kMiB - cap + 256ULL, 31ULL * kMiB}) {
        refuses(at(off, cap), kCards, kWindow, {high, low}, KsobSramRefusal::kOverlapsRmw, "over the experts");
        refuses(at(off, cap), kCards, kWindow, {low, high}, KsobSramRefusal::kOverlapsAttention, "over the attention");
    }
    check(ks::plan_ksob_sram_ring(at(30ULL * kMiB - cap, cap), kCards, kWindow, {high, low}).ready(), "ends where they begin");
    check(ks::plan_ksob_sram_ring(at(34ULL * kMiB, cap), kCards, kWindow, {high, low}).ready(), "begins where they end");
}

// ---- 2. four cards on a recording card ----

// HBM of the made up cards: the same addresses on each.
constexpr uint64_t kHbmBytes   = 512ULL * kMiB;
constexpr uint64_t kHbm        = 0x1001000200000000ULL;
constexpr uint64_t kRxLarge    = kHbm;
constexpr uint64_t kRxSmall    = kHbm + 224ULL * kMiB;
constexpr uint64_t kTxLarge    = kHbm + 256ULL * kMiB;
constexpr uint64_t kTxSmall    = kHbm + 312ULL * kMiB;
constexpr uint64_t kRsSrc      = kHbm + 328ULL * kMiB;
constexpr uint64_t kRsAg       = kHbm + 352ULL * kMiB;
constexpr uint64_t kSrc        = kHbm + 384ULL * kMiB;
constexpr uint64_t kDst        = kHbm + 448ULL * kMiB;
constexpr uint32_t kLinks      = 3u;
constexpr uint32_t kQueue      = 256u;
constexpr uint32_t kDoorbellIo = 0xF0100000u;
// Sync objects as the network cards address them: large ring, second hop, small ring.
constexpr uint32_t sob27(uint32_t id) { return 0x04100000u + id * 4u; }
constexpr uint32_t kSobLarge = 1100u, kSobSecond = 1200u, kSobSmall = 1300u;

// compute0 runs in order, as on Gaudi 2; the recording card does not say so. Naming a private member is allowed in an
// explicit instantiation.
void order_compute(ge::DirectScalCard& card);
template <auto Stream>
struct ComputeOrder {
    friend void order_compute(ge::DirectScalCard& card) {
        (card.*Stream).force_order = true;
        (card.*Stream).fo_inc      = 1u;
    }
};
template struct ComputeOrder<&ge::DirectScalCard::compute_>;

class Memory {
public:
    explicit Memory(uint64_t sram_base) : sram_base_(sram_base), hbm_(map(kHbmBytes)), sram_(map(ks::kKsobSramRawBytes)) {}
    ~Memory() {
        munmap(hbm_, kHbmBytes);
        munmap(sram_, ks::kKsobSramRawBytes);
    }
    Memory(const Memory&)            = delete;
    Memory& operator=(const Memory&) = delete;

    template <typename T>
    T* at(uint64_t va, uint64_t bytes) const {
        if (va >= kHbm && va - kHbm <= kHbmBytes && bytes <= kHbmBytes - (va - kHbm)) return reinterpret_cast<T*>(hbm_ + (va - kHbm));
        if (va >= sram_base_ && va - sram_base_ <= ks::kKsobSramRawBytes && bytes <= ks::kKsobSramRawBytes - (va - sram_base_)) {
            return reinterpret_cast<T*>(sram_ + (va - sram_base_));
        }
        throw std::runtime_error("address outside the card");
    }

private:
    static uint8_t* map(uint64_t bytes) {
        void* const p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("no memory for a made up card");
        return static_cast<uint8_t*>(p);
    }
    uint64_t sram_base_;
    uint8_t* hbm_;
    uint8_t* sram_;
};

struct Write {
    uint32_t from = 0u, to = 0u;
    uint64_t src  = 0ULL, dst = 0ULL;
    uint32_t bytes      = 0u;
    bool     second_hop = false;
};

// One card: a real kSob object whose rings, queues and sync objects are host memory.
struct Seat {
    Seat(ge::DirectScalCard& card, const std::shared_ptr<ks::ksob_detail::KsobMesh>& mesh, uint32_t rank,
         const KsobSramConfig& cfg, const KsobSramUsers* users, const uint64_t* counter)
        : mem(card.sram_base_addr()), me(rank) {
        k.card_                = &card;
        k.roce_                = reinterpret_cast<banz::RoceOrShmCollective*>(&anchor);  // only tested for null
        k.mesh_                = mesh;
        k.rank_                = rank;
        k.world_size_          = kCards;
        k.provisioned_links_   = kLinks;
        k.rx_slot_bytes_       = ks::kKsobDefaultSlotBytes;
        k.tx_slot_bytes_       = ks::kKsobDefaultSlotBytes;
        k.bf16_tx_slot_bytes_  = ks::kKsobDefaultSlotBytes;
        k.max_bytes_           = 0xFFFFFFFFu;
        k.has_rwq_             = true;
        k.async_submit_        = true;
        k.rs_ag_ready_         = true;
        k.bf16_wire_ready_     = true;
        k.small_ring128_active_ = true;
        k.bf16_rs_src_va_      = kRsSrc;
        k.bf16_rs_ag_va_       = kRsAg;
        k.bf16_kernel_.text_alloc.dev_va = kHbm + 500ULL * kMiB;
        k.bf16_kernel_.text_alloc.bytes  = 4096ULL;
        k.bf16_kernel_.code_hash         = 0x1234ULL;
        k.cached_epoch_        = card.kernel_epoch();
        set_rings();
        set_sync(counter);
        set_queues();
        k.set_sram_config(cfg);
        if (users != nullptr) k.set_sram_users(*users);
        k.plan_sram_slots({card.sram_base_addr(), card.sram_size_bytes()});
        publish(*mesh);
    }
    ~Seat() {
        k.bf16_kernel_ = {};  // no card memory behind it
        k.clear();
    }

    void join(const ks::ksob_detail::KsobMesh& mesh) {
        std::string err;
        k.sram_active_ = mesh.ref_sram_ready;
        const bool bound = k.bind_peer_targets_from_mesh(mesh, me, err);
        check(bound, "binds its peers: " + err);
        k.ready_ = true;
    }

    // The writes the queues got since the last call.
    std::vector<Write> take_writes() {
        std::vector<Write> out;
        for (size_t e = 0u; e < k.endpoints_.size(); ++e) {
            const auto& ep = k.endpoints_[e];
            for (; seen[e] != ep.wqe_pi; seen[e] = (seen[e] + 1u) % kQueue) {
                const banz::G2NicSqWqe& w = sq[e][seen[e]];
                Write                   one{me, ep.peer_rank, 0ULL, 0ULL, static_cast<uint32_t>(w.size), false};
                one.src        = (uint64_t(w.local_address_hi) << 32u) | w.local_address_lo;
                one.dst        = (uint64_t(w.remote_address_hi) << 32u) | w.remote_address_lo;
                one.second_hop = w.remote_sync_object >= sob27(kSobSecond) && w.remote_sync_object < sob27(kSobSmall);
                out.push_back(one);
            }
        }
        return out;
    }

    Memory                                            mem;
    uint32_t                                          me;
    int                                               anchor = 0;
    std::array<std::vector<banz::G2NicSqWqe>, 9>      sq;
    std::array<std::vector<banz::G2NicRqWqe>, 9>      rq;
    std::array<banz::DirectRocePortState, 9>          port{};
    std::array<uint32_t, 9>                           seen{};
    Ksob                                              k;

private:
    void set_rings() {
        for (uint32_t b = 0u; b < ks::kKsobNumBanks; ++b) {
            k.local_tx_va_[b] = k.local_bf16_tx_va_[b] = kTxLarge + b * ks::kKsobDefaultSlotBytes;
            for (uint32_t r = 0u; r < kCards; ++r) {
                k.local_rx_va_[b][r] = r == me ? 0ULL : kRxLarge + (b * kCards + r) * ks::kKsobDefaultSlotBytes;
            }
        }
        for (uint32_t b = 0u; b < ks::kKsobSmallNumBanks; ++b) {
            k.local_small_tx_va_[b] = kTxSmall + b * ks::kKsobSmallSlotBytes;
            for (uint32_t r = 0u, peer = 0u; r < kCards; ++r) {
                k.local_small_rx_va_[b][r] = r == me ? 0ULL : kRxSmall + (b * 3ULL + peer++) * ks::kKsobSmallSlotBytes;
            }
        }
    }

    void set_sync(const uint64_t* counter) {
        auto& s = k.sync_hw_;
        s.ready = s.sob_ag_ready = s.small_ring_ready = s.small_pre_sig_ready = s.pre_sig_ready = true;
        for (uint32_t b = 0u; b < ks::kKsobNumBanks; ++b) {
            s.sob_id[b]       = static_cast<uint16_t>(kSobLarge + b);
            s.sob_lbw27[b]    = sob27(kSobLarge + b);
            s.sob_lbu32[b]    = 0xFC001000u + b * 4u;
            s.sob_ag_id[b]    = static_cast<uint16_t>(kSobSecond + b);
            s.sob_ag_lbw27[b] = sob27(kSobSecond + b);
            s.sob_ag_lbu32[b] = 0xFC002000u + b * 4u;
        }
        for (uint32_t b = 0u; b < ks::kKsobSmallNumBanks; ++b) {
            s.small_sob_id[b]    = static_cast<uint16_t>(kSobSmall + b);
            s.small_sob_lbw27[b] = sob27(kSobSmall + b);
            s.small_sob_lbu32[b] = 0xFC003000u + b * 4u;
        }
        s.pre_sob_id = 1500u;
        s.small_pre_sob_id = 1501u;
        s.pre_sob_lbu32 = 0xFC004000u;
        s.small_pre_sob_lbu32 = 0xFC004004u;
        s.pre_sig_exec_dev_va = s.small_pre_sig_exec_dev_va = 0x1001000040100000ULL;
        s.pre_sig_dyn_core_addr = s.small_pre_sig_dyn_core_addr = 0x10000100u;
        s.mon_arm_lbu32     = 0xFC005000u;
        s.cg_host_fence_ctr = counter;
    }

    void set_queues() {
        for (uint32_t r = 0u, e = 0u; r < kCards; ++r) {
            if (r == me) continue;
            for (uint32_t link = 0u; link < kLinks; ++link, ++e) {
                sq[e].resize(kQueue);
                rq[e].resize(kQueue);
                port[e].ready = true;
                ks::ksob_detail::KsobEndpoint ep{};
                ep.peer_rank        = r;
                ep.link_idx         = link;
                ep.hw_nic           = e < 8u ? e : e + 1u;  // port 8 leaves the box
                ep.qp_num           = 100u + e;
                ep.wq_depth         = kQueue;
                ep.wq_mask          = kQueue - 1u;
                ep.fifo_max_entries = 256u;
                ep.db_fifo_lbu_addr = kDoorbellIo + e * 0x1000u;
                ep.db_fifo_lbw_addr = 0x1000007FF0100000ULL + e * 0x1000ULL;
                ep.swq_ring         = sq[e].data();
                ep.rwq_ring         = rq[e].data();
                ep.port_state       = &port[e];
                k.endpoints_.push_back(ep);
            }
        }
    }

    // What init publishes in its first phase.
    void publish(ks::ksob_detail::KsobMesh& mesh) {
        mesh.vote_sram_locked(me, me == 0u, k.sram_plan_, k.local_sram_rx_va_);
        mesh.bf16_ag_va[me] = kRsAg;
        for (uint32_t b = 0u; b < ks::kKsobNumBanks; ++b) {
            mesh.sob_lbw27[me][b]    = k.sync_hw_.sob_lbw27[b];
            mesh.sob_ag_lbw27[me][b] = k.sync_hw_.sob_ag_lbw27[b];
            for (uint32_t r = 0u; r < kCards; ++r) mesh.rx_bank_va[me][b][r] = k.local_rx_va_[b][r];
        }
        for (uint32_t b = 0u; b < ks::kKsobSmallNumBanks; ++b) {
            mesh.small_sob_lbw27[me][b] = k.sync_hw_.small_sob_lbw27[b];
            for (uint32_t r = 0u; r < kCards; ++r) mesh.small_rx_bank_va[me][b][r] = k.local_small_rx_va_[b][r];
        }
        mesh.attach_hw_cg_ctr(me, k.sync_hw_.cg_host_fence_ctr);
    }
};

// The commands of one command buffer as letters, a run of one letter once: A alloc barrier, E engine work, M monitor arm,
// F fence, Z counter reset, D doorbell, B dispatch barrier.
std::string orders_of(const std::vector<uint8_t>& bytes, uint32_t mon_arm) {
    std::string out;
    const auto  add = [&out](char c) {
        if (out.empty() || out.back() != c) out.push_back(c);
    };
    for (size_t pos = 0u; pos + 4u <= bytes.size();) {
        uint32_t w = 0u;
        std::memcpy(&w, bytes.data() + pos, sizeof(w));
        const uint32_t op = w & 0x1Fu;
        if (op == ge::kOpNop) {
            ge::SchedCmdNop c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            pos += static_cast<size_t>(c.padding_count + 1u) * 4u;
        } else if (op == ge::kOpAllocBarrierV2) {
            add('A');
            pos += sizeof(ge::SchedCmdAllocBarrierV2);
        } else if (op == ge::kOpDispatchBarrier) {
            add('B');
            pos += sizeof(ge::SchedCmdDispatchBarrier);
        } else if (op == ge::kOpUpdateRecipeBaseV2) {
            ge::SchedCmdUpdateRecipeBaseV2Hdr c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            pos += sizeof(c) + static_cast<size_t>(c.num_recipe_addrs) * sizeof(uint64_t);
        } else if (op == ge::kOpDispatchComputeEcbListV3) {
            add('E');
            pos += sizeof(ge::SchedCmdDispatchComputeEcbV3);
        } else if (op == ge::kOpFenceWait) {
            add('F');
            pos += sizeof(ge::SchedCmdFenceWait);
        } else if (op == ge::kOpLbwWrite) {
            ge::SchedCmdLbwWrite c{};
            std::memcpy(&c, bytes.data() + pos, sizeof(c));
            const bool bell = c.dst_addr >= kDoorbellIo && c.dst_addr < kDoorbellIo + 0x10000u;
            add(bell ? 'D' : c.dst_addr == mon_arm ? 'M' : 'Z');
            pos += sizeof(c);
        } else {
            return out + "?";
        }
    }
    return out;
}

const ks::ksob_detail::KsobCachedCcb* last_entry(const Ksob& k) {
    const auto newest = [&k](const auto& cache) -> const ks::ksob_detail::KsobCachedCcb* {
        for (const auto& [key, entry] : cache) {
            if (entry.last_use == k.cache_tick_) return &entry;
        }
        return nullptr;
    };
    const auto* large = newest(k.ccb_cache_);
    return large != nullptr ? large : newest(k.small_ccb_cache_);
}

// The address of tensor `i` in a launch, from its image. The launches lie in host memory (the card's pool is filled).
uint64_t tensor_va(const ge::PreparedLaunch& launch, uint32_t i) {
    auto& card = recording_card::Card::get();
    void* pool = nullptr;
    if (!launch.in_host_pool || launch.patch_offsets.size() < 2u * i + 2u || card.pool("host_shared", &pool) != 0) {
        throw std::runtime_error("launch image not readable");
    }
    auto* const          home  = static_cast<recording_card::Pool*>(pool);
    const uint8_t* const image = card.host({home, launch.exec_dev_va - home->device, launch.image_bytes});
    uint32_t             word[2]{};
    for (uint32_t w = 0u; w < 2u; ++w) std::memcpy(&word[w], image + launch.patch_offsets[2u * i + w], sizeof(uint32_t));
    return (uint64_t(word[1]) << 32u) | word[0];
}

class Mesh4 {
public:
    Mesh4(ge::DirectScalCard& card, const KsobSramConfig& cfg, const KsobSramUsers* users)
        : window_{card.sram_base_addr(), card.sram_size_bytes()},
          users_(users != nullptr ? *users : ks::ksob_sram_planner_users(window_)),
          mesh_(std::make_shared<ks::ksob_detail::KsobMesh>()) {
        for (uint32_t r = 0u; r < kCards; ++r) seats_.push_back(std::make_unique<Seat>(card, mesh_, r, cfg, users, &done_));
        for (auto& s : seats_) s->join(*mesh_);
    }

    Ksob& of(uint32_t r) { return seats_[r]->k; }
    ks::ksob_detail::KsobMesh& mesh() { return *mesh_; }

    // Runs one sum of `rows` rows on all cards and says whether it was received in SRAM (nullopt: the cards differ).
    // `split`: as a kick and a finish.
    std::optional<bool> sum(uint32_t rows, bool fp32, const std::string& tag, bool split = false) {
        const size_t numel = size_t(rows) * kHidden;
        fill_sources(numel, fp32);
        std::array<uint64_t, kCards> before{};
        for (uint32_t r = 0u; r < kCards; ++r) {
            Ksob&       k = seats_[r]->k;
            std::string err;
            // The peers' destinations of a two hop BF16 sum, known from an earlier step.
            k.rs_ag_dst_cache_.emplace(ks::ksob_detail::RsAgDstKey{kDst, numel, 2u, k.cached_epoch_},
                                       std::array<uint64_t, kCards>{kDst, kDst, kDst, kDst});
            before[r]     = k.ring_telemetry_.sram_calls;
            const bool ok = split ? kick_and_finish(k, numel, fp32, err)
                            : fp32 ? k.allreduce_fp32(kSrc, kDst, numel, 2000.0, &err)
                                   : k.allreduce_bf16(kSrc, kDst, numel, 2000.0, &err);
            check(ok, tag + ": card " + std::to_string(r) + " submits: " + err);
            if (!ok) return std::nullopt;
        }
        const bool in_sram = seats_[0]->k.ring_telemetry_.sram_calls != before[0];
        for (uint32_t r = 1u; r < kCards; ++r) {
            if ((seats_[r]->k.ring_telemetry_.sram_calls != before[r]) != in_sram) return std::nullopt;
        }
        run(numel, fp32, in_sram, tag);
        check_orders(split, tag);
        check_result(numel, fp32, tag);
        return in_sram;
    }

private:
    static bool kick_and_finish(Ksob& k, size_t numel, bool fp32, std::string& err) {
        ks::KsobInflightToken tok{};
        return k.kick_allreduce_async(kSrc, kDst, numel * (fp32 ? 4u : 2u), fp32, tok, &err, 2000.0) &&
               tok.rx_sram == k.sram_active_ && k.finish_allreduce_async(tok, &err, 2000.0);
    }

    void fill_sources(size_t numel, bool fp32) {
        parts_.assign(kCards, std::vector<uint16_t>(numel));
        for (uint32_t r = 0u; r < kCards; ++r) {
            std::uniform_real_distribution<float> value(-8.0f, 8.0f);
            float* const                          wide = seats_[r]->mem.at<float>(kSrc, numel * 4ULL);
            uint16_t* const                       half = seats_[r]->mem.at<uint16_t>(kSrc, numel * 2ULL);
            for (size_t i = 0u; i < numel; ++i) {
                const float v = value(rng_);
                parts_[r][i]  = banz::core::host_sum_detail::round_bf16(v);
                if (fp32) {
                    wide[i] = v;
                } else {
                    half[i] = parts_[r][i];
                }
            }
            std::memset(seats_[r]->mem.at<uint8_t>(kDst, numel * 4ULL), 0xEE, numel * 4ULL);
        }
    }

    // The cards' work in command order: cast, first hop, reduce, second hop, cast.
    void run(size_t numel, bool fp32, bool in_sram, const std::string& tag) {
        std::vector<Write> hop[2];
        for (auto& s : seats_) {
            for (const Write& w : s->take_writes()) hop[w.second_hop ? 1 : 0].push_back(w);
        }
        const bool     two  = !hop[1].empty();
        const Ksob&    k0   = seats_[0]->k;
        const bool     small = !two && numel * 2ULL <= ks::kKsobSmallMaxBytes;
        const uint32_t bank = static_cast<uint32_t>((small ? k0.small_ring_.ring_call_seq + 127ULL : k0.large_ring_.ring_call_seq + 15ULL) %
                                                    (small ? 128ULL : 16ULL));
        const uint64_t wire = !fp32 ? kSrc : two ? kRsSrc : small ? k0.local_small_tx_va_[bank] : k0.local_bf16_tx_va_[bank];
        if (fp32) {
            for (uint32_t r = 0u; r < kCards; ++r) {
                std::memcpy(seats_[r]->mem.at<uint8_t>(wire, numel * 2ULL), parts_[r].data(), numel * 2ULL);
            }
        }
        check_landing(hop[0], numel * 2ULL, two, small, in_sram, bank, tag);
        for (const Write& w : hop[0]) copy(w);
        for (uint32_t r = 0u; r < kCards; ++r) reduce(r, numel, two, in_sram, fp32, tag);
        for (const Write& w : hop[1]) copy(w);
        if (two && fp32) {
            for (auto& s : seats_) {
                const uint16_t* const from = s->mem.at<uint16_t>(kRsAg, numel * 2ULL);
                float* const          to   = s->mem.at<float>(kDst, numel * 4ULL);
                for (size_t i = 0u; i < numel; ++i) to[i] = banz::core::host_sum_detail::widen_bf16(from[i]);
            }
        }
    }

    void copy(const Write& w) {
        std::memcpy(seats_[w.to]->mem.at<uint8_t>(w.dst, w.bytes), seats_[w.from]->mem.at<uint8_t>(w.src, w.bytes), w.bytes);
    }

    // Every write lies in its sender's slot on the receiver, apart from every other write there and from the SRAM users.
    void check_landing(const std::vector<Write>& writes, uint64_t wire_bytes, bool two, bool small, bool in_sram,
                       uint32_t bank, const std::string& tag) {
        std::array<std::vector<KsobSramRange>, kCards> landed;
        std::array<uint64_t, kCards>                   bytes{};
        for (const Write& w : writes) {
            const Ksob&         k    = seats_[w.to]->k;
            const uint64_t      slot = in_sram ? k.sram_plan_.slot_bytes : small ? ks::kKsobSmallSlotBytes : k.rx_slot_bytes_;
            const KsobSramRange home{k.rx_va(in_sram, small, bank, w.from), slot};
            const KsobSramRange here{w.dst, w.bytes};
            check(home.holds(here), tag + ": write in its sender's slot");
            check(window_.holds(here) == in_sram, tag + ": in SRAM only when it should be");
            if (in_sram) {
                check(k.sram_plan_.ring.holds(here), tag + ": write in the SRAM ring");
                check(home.base % 256ULL == 0ULL, tag + ": slot aligned");
                hit(!ks::ksob_sram_apart(here, users_.rmw) || !ks::ksob_sram_apart(here, users_.attention), tag + ": an SRAM user");
            }
            for (const KsobSramRange& other : landed[w.to]) hit(!ks::ksob_sram_apart(here, other), tag + ": another write");
            landed[w.to].push_back(here);
            bytes[w.to] += w.bytes;
        }
        for (uint32_t r = 0u; r < kCards; ++r) {
            const uint64_t want = two ? 3ULL * shard(wire_bytes / 2ULL, r).second * 2ULL : 3ULL * wire_bytes;
            check(bytes[r] == want, tag + ": card " + std::to_string(r) + " gets every byte once");
        }
    }

    void hit(bool collides, const std::string& what) {
        if (collides) ++g_collisions;
        check(!collides, what + " is hit");
    }

    // First value and count of card `r`'s share of a two hop sum.
    std::pair<size_t, size_t> shard(size_t numel, uint32_t r) {
        std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize> shards{};
        uint32_t links = 0u;
        check(seats_[0]->k.compute_rs_ag_shards_and_links(numel, 2u, shards, links), "shards");
        return {static_cast<size_t>(shards[r].byte_offset(2u) / 2ULL), static_cast<size_t>(shards[r].elem_count)};
    }

    // Card `r`'s reduce, with every address read from the launch it compiled.
    void reduce(uint32_t r, size_t numel, bool two, bool in_sram, bool fp32, const std::string& tag) {
        const auto* entry = last_entry(seats_[r]->k);
        check(entry != nullptr && entry->pl_reduce.valid(), tag + ": has its reduce");
        if (entry == nullptr || !entry->pl_reduce.valid()) return;
        const size_t                        count = two ? shard(numel, r).second : numel;
        const Memory&                       mem   = seats_[r]->mem;
        std::array<const uint16_t*, kCards> from{};
        for (uint32_t s = 0u; s < kCards; ++s) {
            const uint64_t va = tensor_va(entry->pl_reduce, s);
            check(window_.holds({va, count * 2ULL}) == (in_sram && s != r), tag + ": the reduce reads the slot it should");
            from[s] = mem.at<uint16_t>(va, count * 2ULL);
        }
        std::vector<uint16_t> sum(count);
        banz::core::host_sum_detail::sum_bf16_scalar(from.data(), kCards, 0u, count, sum.data());
        const uint64_t to = tensor_va(entry->pl_reduce, 8u);
        if (fp32 && !two) {
            float* const out = mem.at<float>(to, count * 4ULL);
            for (size_t i = 0u; i < count; ++i) out[i] = banz::core::host_sum_detail::widen_bf16(sum[i]);
        } else {
            std::memcpy(mem.at<uint16_t>(to, count * 2ULL), sum.data(), count * 2ULL);
        }
    }

    void check_orders(bool split, const std::string& tag) {
        for (auto& s : seats_) {
            const auto* e = last_entry(s->k);
            check(e != nullptr, tag + ": has its command buffer");
            if (e == nullptr) return;
            const auto orders = [&s](const std::vector<uint8_t>& ccb) { return orders_of(ccb, s->k.sync_hw_.mon_arm_lbu32); };
            // Producer fence, doorbells, receive fence, counter reset, reduce, barrier.
            if (split) {
                check(orders(e->ccb_bytes) == "AEMFZDB", tag + ": kick order " + orders(e->ccb_bytes));
                check(orders(e->finish_ccb_bytes) == "AMFZEB", tag + ": finish order " + orders(e->finish_ccb_bytes));
            } else {
                check(orders(e->ccb_bytes) == "AEMFZDMFZEB", tag + ": order " + orders(e->ccb_bytes));
            }
            check(!e->is_bf16_wire || orders(e->cast_in_ccb_bytes) == "AEB", tag + ": cast before the sum");
            check(!e->is_rs_ag || orders(e->ag_ccb_bytes) == "AEMFZDMFZB", tag + ": second hop order");
        }
    }

    void check_result(size_t numel, bool fp32, const std::string& tag) {
        std::array<const uint16_t*, kCards> from{};
        for (uint32_t r = 0u; r < kCards; ++r) from[r] = parts_[r].data();
        std::vector<uint16_t> want(numel);
        banz::core::host_sum_detail::sum_bf16_scalar(from.data(), kCards, 0u, numel, want.data());
        for (uint32_t r = 0u; r < kCards; ++r) {
            size_t bad = 0u;
            if (fp32) {
                const float* const got = seats_[r]->mem.at<float>(kDst, numel * 4ULL);
                for (size_t i = 0u; i < numel; ++i) bad += got[i] != banz::core::host_sum_detail::widen_bf16(want[i]);
            } else {
                bad = std::memcmp(seats_[r]->mem.at<uint16_t>(kDst, numel * 2ULL), want.data(), numel * 2ULL) != 0 ? 1u : 0u;
            }
            check(bad == 0u, tag + ": card " + std::to_string(r) + " holds the canonical sum");
        }
    }

    KsobSramRange                                window_;
    KsobSramUsers                                users_;
    std::shared_ptr<ks::ksob_detail::KsobMesh>   mesh_;
    uint64_t                                     done_ = 1ULL << 40;  // the recording card finishes everything at once
    std::vector<std::unique_ptr<Seat>>           seats_;
    std::vector<std::vector<uint16_t>>           parts_;
    std::mt19937                                 rng_{7u};
};

std::string sum_tag(const char* ring, uint32_t rows, bool fp32) {
    return std::string(ring) + " ring, " + std::to_string(rows) + " rows " + (fp32 ? "ffn" : "attention");
}

void test_sums_on_cards(ge::DirectScalCard& card) {
    const KsobSramRange        window{card.sram_base_addr(), card.sram_size_bytes()};
    const dd::DirectDecodeDims dims{};
    const KsobSramUsers        cap8{rmw_users(dims, 8u, window), attention_users(dims, 64u, window)};
    {
        Mesh4 cards(card, switched_on(), &cap8);
        check(cards.of(0u).sram_rx_active() && cards.of(0u).sram_plan().slot_bytes == 256ULL * kKiB, "full ring: 256 KiB slots");
        for (int turn = 0; turn < 3; ++turn) {  // both banks, and each again
            for (const uint32_t rows : kSramRows) {
                for (const bool fp32 : {false, true}) {
                    const std::string tag = sum_tag("full", rows, fp32);
                    check(cards.sum(rows, fp32, tag) == std::optional<bool>(true), tag + ": received in SRAM on every card");
                }
            }
        }
        for (const uint32_t rows : {96u, 128u, 256u}) {
            for (const bool fp32 : {false, true}) {
                const std::string tag = sum_tag("full", rows, fp32);
                fallback(cards.sum(rows, fp32, tag) == std::optional<bool>(false), tag + ": received in HBM");
            }
        }
        check(cards.sum(6u, false, "6 rows after HBM sums") == std::optional<bool>(true), "back to SRAM");
        for (const uint32_t rows : kSramRows) {
            for (const bool fp32 : {false, true}) {
                const std::string tag = sum_tag("split, full", rows, fp32);
                check(cards.sum(rows, fp32, tag, true) == std::optional<bool>(true), tag + ": received in SRAM");
            }
        }
    }
    {
        Mesh4 cards(card, switched_on(), nullptr);
        for (const uint32_t rows : kSramRows) {
            const bool        fits = rows != 24u && rows != 64u;  // 240 KiB in one hop, 160 KiB shards
            const std::string tag  = sum_tag("tail", rows, true);
            const auto        got  = cards.sum(rows, true, tag);
            if (fits) {
                check(got == std::optional<bool>(true), tag + ": received in SRAM");
            } else {
                fallback(got == std::optional<bool>(false), tag + ": too large for the tail's slots, HBM");
            }
        }
    }
    {
        Mesh4 cards(card, KsobSramConfig{}, &cap8);
        check(!cards.of(0u).sram_rx_active(), "switch off: no SRAM slots");
        for (const uint32_t rows : kSramRows) {
            const std::string tag = sum_tag("HBM", rows, false);
            fallback(cards.sum(rows, false, tag) == std::optional<bool>(false), tag + ": switch off");
        }
    }
}

// Two sums in a row on one SRAM bank, one from each ring: the second waits on the host for the first.
void test_wait_on_card(ge::DirectScalCard& card) {
    const KsobSramRange        window{card.sram_base_addr(), card.sram_size_bytes()};
    const dd::DirectDecodeDims dims{};
    const KsobSramUsers        cap8{rmw_users(dims, 8u, window), attention_users(dims, 64u, window)};
    Mesh4                      cards(card, switched_on(), &cap8);
    for (uint32_t r = 0u; r < kCards; ++r) cards.of(r).sync_hw_.cg_host_fence_ctr = nullptr;  // nothing retires unseen
    check(cards.sum(6u, true, "first on the bank") == std::optional<bool>(true), "small ring bank 0");
    check(cards.of(0u).ring_telemetry_.sram_bank_waits == 0ULL, "no wait on a new bank");
    check(cards.sum(12u, true, "second on the bank") == std::optional<bool>(true), "large ring bank 0");
    check(cards.sum(12u, true, "other bank") == std::optional<bool>(true), "large ring bank 1");
    check(cards.sum(12u, true, "bank again") == std::optional<bool>(true), "large ring bank 2");
    for (uint32_t r = 0u; r < kCards; ++r) check(cards.of(r).ring_telemetry_.sram_bank_waits == 1ULL, "one wait, for the first pair");
}

// Sums the class itself keeps in HBM, by size alone.
void test_sizes(ge::DirectScalCard& card) {
    const KsobSramRange        window{card.sram_base_addr(), card.sram_size_bytes()};
    const dd::DirectDecodeDims dims{};
    const KsobSramUsers        cap8{rmw_users(dims, 8u, window), attention_users(dims, 64u, window)};
    Mesh4                      cards(card, switched_on(), &cap8);
    const Ksob&                k = cards.of(0u);
    for (const uint32_t rows : {96u, 128u, 256u, 2048u}) {
        const size_t numel = size_t(rows) * kHidden;
        bool         two = false, bf16 = false;
        size_t       chunk = 0u;
        check(k.resolve_plan_for_payload(true, numel, two, chunk, &bf16), "plan");
        for (size_t off = 0u; off < numel; off += chunk) {
            fallback(!k.receives_in_sram(two, 2u, numel * 2ULL, std::min(chunk, numel - off)),
                     std::to_string(rows) + " rows, piece at " + std::to_string(off));
        }
    }
    fallback(!k.receives_in_sram(false, 4u, wire_bytes_of(6u) * 2ULL, 6u * kHidden), "FP32 on the wire");
    fallback(!k.receives_in_sram(false, 2u, wire_bytes_of(48u), 48u * kHidden), "one hop part over the slot");
    fallback(!k.receives_in_sram(false, 2u, 0ULL, 0u), "empty sum");

    // The last piece of a long sum stays in HBM while a sum of its own with the same buffers and length does not, so the
    // two may never share a command buffer.
    const auto first_target = [&cards](bool rx_sram) {
        const auto* e = cards.of(0u).get_or_compile_ccb(false, false, false, rx_sram, 0u, kLinks, true, true, false, false, false,
                                                        false, false, kSrc, kDst, 12u * kHidden, nullptr);
        return e != nullptr ? e->ep_peer_rx_va[0] : 0ULL;
    };
    const uint64_t in_hbm = first_target(false), in_sram = first_target(true);
    check(in_hbm != 0ULL && !window.holds({in_hbm, 1ULL}) && window.holds({in_sram, 1ULL}), "one command buffer per memory");
    check(first_target(false) == in_hbm && first_target(true) == in_sram, "and the same ones again");

    // The deferred reduce reads the same slots.
    ks::DeferredReduceInfo info{};
    std::string            err;
    const bool deferred = cards.of(1u).allreduce_bf16_maybe_defer(kSrc, kDst, 6u * kHidden, 2000.0, &info, &err);
    check(deferred, "deferred: " + err);
    check(info.active && window.holds({info.peer_va[0], wire_bytes_of(6u)}) && info.rank_va[1] == kSrc, "the reader gets SRAM slots");
    check(info.rank_va[0] == cards.of(1u).local_sram_rx_va_[info.bank % 2u][0], "the slot of the ring bank's SRAM bank");
}

// One card that refuses, or has other slots, keeps all four in HBM.
void test_vote() {
    const KsobSramUsers most = ks::ksob_sram_planner_users(kWindow);
    const KsobSramPlan  good = ks::plan_ksob_sram_ring(switched_on(), kCards, kWindow, most);
    KsobSramConfig      less = switched_on();
    less.bytes               = 768000ULL;
    const KsobSramPlan other = ks::plan_ksob_sram_ring(less, kCards, kWindow, most);
    check(good.ready() && other.ready() && good.slot_bytes != other.slot_bytes, "two rings of other sizes");
    const std::array<std::array<uint64_t, kCards>, ks::kKsobSramBanks> vas{};
    for (uint32_t odd = 0u; odd <= kCards; ++odd) {
        for (const KsobSramPlan& p : {KsobSramPlan{}, other}) {
            ks::ksob_detail::KsobMesh mesh;
            for (uint32_t r = 0u; r < kCards; ++r) mesh.vote_sram_locked(r, r == 0u, r == odd ? p : good, vas);
            if (odd == kCards) {
                check(mesh.ref_sram_ready, "four equal votes: SRAM");
            } else {
                fallback(!mesh.ref_sram_ready, "card " + std::to_string(odd) + " differs: HBM on all");
            }
        }
    }
}

void test_bad_peer_slots() {
    ks::ksob_detail::KsobMesh     mesh;
    ks::ksob_detail::KsobEndpoint ep{};
    ep.peer_rank = 1u;
    Ksob        k;
    std::string err;
    const auto  binds = [&](uint64_t a, uint64_t b) {
        mesh.sram_rx_va[1][0][0] = a;
        mesh.sram_rx_va[1][1][0] = b;
        return k.bind_sram_targets(mesh, 0u, ep, err);
    };
    const uint64_t va = kWindow.base + 47ULL * kMiB;
    check(binds(va, va + 4096ULL) && ep.peer_sram_rx_va[1] == va + 4096ULL, "good peer slots");
    check(!binds(0ULL, va), "no slot");
    check(!binds(va, va + 64ULL), "unaligned slot");
    check(!binds(va, va), "one slot for both banks");
}

// ---- 3. reuse of the banks ----

void test_release_rule() {
    KsobSramBanks b;
    check(b.release(0u, false) == KsobSramRelease::kFree, "a new bank is free");
    b.take(ks::KsobRingClass::kSmall128, 4u, 10ULL);
    b.note_fenced(10ULL);
    check(b.release(6u, true) == KsobSramRelease::kBarrier, "straight after its own sum: wait");
    check(b.release(5u, true) == KsobSramRelease::kFree, "the other bank is free");
    b.note_fenced(11ULL);
    check(b.release(6u, true) == KsobSramRelease::kFenced, "a fenced sum between: released on the cards");
    check(b.release(6u, false) == KsobSramRelease::kBarrier, "a sum without its own fence waits");
    check(b.last(6u).bank == 4u && b.last(6u).ring == ks::KsobRingClass::kSmall128, "the bank to wait for");
    b.reset();
    check(b.release(0u, false) == KsobSramRelease::kFree, "reset");
}

// An in-chain batch moves a ring bank on after a wait for this card only, so the SRAM bank under it must still wait for
// the peers.
void test_release_after_batch() {
    for (const bool peers_done : {false, true}) {
        const auto mesh = std::make_shared<ks::ksob_detail::KsobMesh>();
        Ksob       k;
        k.world_size_ = kCards;
        k.mesh_       = mesh;
        k.sram_banks_.take(ks::KsobRingClass::kSmall128, 4u, 0ULL);
        k.small_ring_.bank_cycle[4] = 2ULL;  // the sum, then the batch
        for (uint32_t r = 1u; r < kCards && peers_done; ++r) mesh->mark_bank_done(r, 4u, 2ULL, ks::KsobRingClass::kSmall128);
        std::string err;
        check(k.wait_sram_bank_free(4u, true, 20.0, &err) == peers_done, "after a batch the peers are waited for");
        k.poisoned_ = false;
    }
}

struct AsyncOp {
    bool small = false, in_sram = false, fenced = false, split = false;
};

// Four cards whose host, scheduler and reduce run on their own. A host may queue far ahead; the scheduler rings, waits
// for three writes and hands the reduce on; the reduce reads its slots slowly. A value that is not of its sum was
// written too early. The host's decisions are the class's own.
class AsyncCards {
public:
    static constexpr uint32_t kWords  = 32u;
    static constexpr uint32_t kNoHold = UINT32_MAX;

    // `hold`: at this sum card 3's reduce waits until the next sum on the same bank has landed (or 40 ms).
    AsyncCards(std::vector<AsyncOp> ops, uint32_t hold, bool skip_wait)
        : ops_(std::move(ops)), hold_(hold), skip_wait_(skip_wait), mesh_(std::make_shared<ks::ksob_detail::KsobMesh>()) {
        for (uint32_t r = 0u; r < kCards; ++r) {
            got_[r]              = std::vector<std::atomic<uint32_t>>(ops_.size() + 2u);
            k_[r].rank_          = r;
            k_[r].world_size_    = kCards;
            k_[r].mesh_          = mesh_;
            k_[r].small_ring128_active_ = true;
            mesh_->attach_hw_cg_ctr(r, reinterpret_cast<const volatile uint64_t*>(&done_[r]));
        }
    }
    ~AsyncCards() {
        for (uint32_t r = 0u; r < kCards; ++r) mesh_->detach_hw_cg_ctr(r);
    }

    void run() {
        std::vector<std::thread> t;
        for (uint32_t r = 0u; r < kCards; ++r) {
            t.emplace_back([this, r] { host(r); });
            t.emplace_back([this, r] { scheduler(r); });
            t.emplace_back([this, r] { reduces(r); });
        }
        for (auto& one : t) one.join();
    }

    uint32_t overwritten() const { return overwritten_.load(); }
    bool     failed() const { return failed_.load(); }
    uint32_t waits() const { return waits_.load(); }

private:
    struct Queued {
        uint32_t sram_bank = 0u;
    };

    static uint32_t stamp(uint32_t seq, uint32_t from) { return (seq + 1u) * 16u + from; }

    template <typename Until>
    void until(Until ready) {
        while (!ready() && !failed_.load(std::memory_order_relaxed)) std::this_thread::yield();
    }

    void jitter(std::mt19937& rng, uint32_t most_us) {
        const uint32_t us = rng() % (most_us + 1u);
        if (us > most_us / 2u) std::this_thread::sleep_for(std::chrono::microseconds(us));
    }

    template <typename Ring>
    void wait_local(Ksob& k, uint32_t r, const Ring& ring, uint32_t bank) {
        const uint64_t target = ring.inflight_target[bank];
        if (target == 0ULL) return;
        until([&] { return done_[r].load(std::memory_order_acquire) >= target; });
        k.retire_inflight_up_to(target);
    }

    template <typename Ring>
    void submit(Ksob& k, uint32_t r, uint32_t seq, Ring& ring, ks::KsobRingClass rc) {
        const AsyncOp& op   = ops_[seq];
        const uint32_t bank = ring.next_bank();
        std::string    err;
        if (ring.bank_cycle[bank] != 0ULL) {  // the ring's own reuse rule
            wait_local(k, r, ring, bank);
            if (!mesh_->wait_bank_generation_barrier(r, bank, ring.bank_cycle[bank], kCards, 5000.0, &err, rc)) failed_ = true;
        }
        if (op.in_sram && !skip_wait_) {
            if (k.sram_banks_.release(bank, op.fenced) == KsobSramRelease::kBarrier) {
                const auto& use = k.sram_banks_.last(bank);  // what wait_compute_cg does on a card
                if (use.ring == ks::KsobRingClass::kSmall128) {
                    wait_local(k, r, k.small_ring_, use.bank);
                } else {
                    wait_local(k, r, k.large_ring_, use.bank);
                }
                ++waits_;
            }
            if (!k.wait_sram_bank_free(bank, op.fenced, 5000.0, &err)) failed_ = true;
        }
        ++ring.bank_cycle[bank];
        ++ring.ring_call_seq;
        ring.inflight_target[bank] = seq + 1ULL;
        if (op.in_sram) k.sram_banks_.take(rc, bank, seq);
        if (op.fenced && !op.split) k.sram_banks_.note_fenced(seq);
        mesh_->publish_bank_inflight(r, bank, ring.bank_cycle[bank], seq + 1ULL, rc);
        push(to_scheduler_[r], Queued{KsobSramBanks::of(bank)});
    }

    void host(uint32_t r) {
        std::mt19937 rng(100u + r);
        for (uint32_t seq = 0u; seq < ops_.size() && !failed_; ++seq) {
            jitter(rng, 20u);
            if (ops_[seq].small) {
                submit(k_[r], r, seq, k_[r].small_ring_, ks::KsobRingClass::kSmall128);
            } else {
                submit(k_[r], r, seq, k_[r].large_ring_, ks::KsobRingClass::kLarge16);
            }
        }
    }

    void scheduler(uint32_t r) {
        std::mt19937 rng(200u + r);
        for (uint32_t seq = 0u; seq < ops_.size(); ++seq) {
            Queued q{};
            if (!pop(to_scheduler_[r], q)) return;
            if (ops_[seq].fenced) until([&] { return done_[r].load(std::memory_order_acquire) >= seq; });
            jitter(rng, 30u);
            for (uint32_t p = 0u; p < kCards; ++p) {
                if (p == r) continue;
                if (ops_[seq].in_sram) {
                    for (auto& word : slots_[p][q.sram_bank][r]) word.store(stamp(seq, r), std::memory_order_relaxed);
                }
                got_[p][seq].fetch_add(1u, std::memory_order_release);
            }
            until([&] { return got_[r][seq].load(std::memory_order_acquire) == kCards - 1u; });
            push(to_reduce_[r], q);
        }
    }

    void reduces(uint32_t r) {
        std::mt19937 rng(300u + r);
        for (uint32_t seq = 0u; seq < ops_.size(); ++seq) {
            Queued q{};
            if (!pop(to_reduce_[r], q)) return;
            if (seq == hold_ && r == kCards - 1u) {
                const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(40);
                until([&] { return got_[r][seq + 2u].load(std::memory_order_acquire) == kCards - 1u || std::chrono::steady_clock::now() > end; });
            }
            jitter(rng, 60u);
            for (uint32_t from = 0u; from < kCards && ops_[seq].in_sram; ++from) {
                if (from == r) continue;
                for (auto& word : slots_[r][q.sram_bank][from]) {
                    if (word.load(std::memory_order_relaxed) != stamp(seq, from)) ++overwritten_;
                }
            }
            done_[r].store(seq + 1ULL, std::memory_order_release);
        }
    }

    struct Line {
        std::mutex         mu;
        std::deque<Queued> items;
    };
    void push(Line& line, const Queued& q) {
        const std::lock_guard<std::mutex> lock(line.mu);
        line.items.push_back(q);
    }
    bool pop(Line& line, Queued& q) {
        bool have = false;
        until([&] {
            const std::lock_guard<std::mutex> lock(line.mu);
            if (line.items.empty()) return false;
            q = line.items.front();
            line.items.pop_front();
            return have = true;
        });
        return have;
    }

    std::vector<AsyncOp>                                       ops_;
    uint32_t                                                   hold_;
    bool                                                       skip_wait_;
    std::shared_ptr<ks::ksob_detail::KsobMesh>                 mesh_;
    std::array<Ksob, kCards>                                   k_;
    std::array<std::atomic<uint64_t>, kCards>                  done_{};
    std::array<std::vector<std::atomic<uint32_t>>, kCards>     got_;
    std::array<Line, kCards>                                   to_scheduler_, to_reduce_;
    std::array<std::array<std::array<std::array<std::atomic<uint32_t>, kWords>, kCards>, 2>, kCards> slots_{};
    std::atomic<uint32_t>                                      overwritten_{0u}, waits_{0u};
    std::atomic<bool>                                          failed_{false};
};

void test_reuse() {
    const AsyncOp fenced{true, true, true, false}, loose{true, true, false, false};
    const auto    clean = [](std::vector<AsyncOp> ops, uint32_t hold, const std::string& what) {
        AsyncCards cards(std::move(ops), hold, false);
        cards.run();
        g_collisions += static_cast<int>(cards.overwritten());
        check(!cards.failed() && cards.overwritten() == 0u, what + ": every slot read before it is written again");
        return cards.waits();
    };
    check(clean(std::vector<AsyncOp>(400u, fenced), AsyncCards::kNoHold, "fenced sums") == 0u, "fenced sums need no host wait");
    check(clean(std::vector<AsyncOp>(24u, fenced), 5u, "fenced sums, a slow reduce") == 0u, "nor behind a slow reduce");
    check(clean(std::vector<AsyncOp>(200u, loose), AsyncCards::kNoHold, "sums without a fence") > 0u, "they wait on the host");
    clean(std::vector<AsyncOp>(24u, loose), 5u, "sums without a fence, a slow reduce");

    std::mt19937 rng(11u);
    for (int turn = 0; turn < 4; ++turn) {
        std::vector<AsyncOp> mixed(400u);
        for (AsyncOp& op : mixed) op = {rng() % 2u == 0u, rng() % 4u != 0u, rng() % 5u != 0u, rng() % 6u == 0u};
        clean(std::move(mixed), AsyncCards::kNoHold, "both rings, SRAM and HBM, some split");
    }

    AsyncCards control(std::vector<AsyncOp>(24u, loose), 5u, true);
    control.run();
    check(control.overwritten() > 0u, "control: without the wait the simulation finds the overwritten slot");
    std::printf("CONTROL overwritten words without the wait: %u\n", control.overwritten());
}

// ---- 4. modelled time ----

// A receive slot is written once by the NIC and read once by the reduce. The write runs at the wire's pace in either
// memory, so it hides under the wire; what is left is the reduce's read of three parts.
struct SavingModel {
    double hbm_tb_per_s  = 2.45;
    double sram_tb_per_s = 6.4;
    static constexpr double kSums = 80.0;  // 40 layers, attention and FFN

    static double us(uint64_t bytes, double tb_per_s) { return double(bytes) / (tb_per_s * 1.0e6); }
    double        step_ms(uint64_t part) const {
        return kSums * (us(3ULL * part, hbm_tb_per_s) - us(3ULL * part, sram_tb_per_s)) / 1000.0;
    }
    // Write and read both waited for in full, SRAM free: no real step can save more on the receive side.
    double most_ms(uint64_t part) const { return kSums * 2.0 * us(3ULL * part, hbm_tb_per_s) / 1000.0; }
};

uint64_t part_of(const Ksob& k, uint32_t rows) {
    const size_t numel = size_t(rows) * kHidden;
    bool         two   = false;
    size_t       chunk = 0u;
    if (!k.resolve_plan_for_payload(false, numel, two, chunk)) return 0ULL;
    if (!two) return numel * 2ULL;
    std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize> shards{};
    uint32_t links = 0u;
    if (!k.compute_rs_ag_shards_and_links(numel, 2u, shards, links)) return 0ULL;
    uint64_t most = 0ULL;
    for (uint32_t r = 0u; r < kCards; ++r) most = std::max<uint64_t>(most, shards[r].byte_count(2u));
    return most;
}

void test_model(ge::DirectScalCard& card) {
    const KsobSramRange        window{card.sram_base_addr(), card.sram_size_bytes()};
    const dd::DirectDecodeDims dims{};
    const KsobSramUsers        cap8{rmw_users(dims, 8u, window), attention_users(dims, 64u, window)};
    Mesh4                      full(card, switched_on(), &cap8), tail(card, switched_on(), nullptr);
    const SavingModel          model{};
    const auto line = [&](const std::string& name, uint32_t rows) {
        const uint64_t wire = wire_bytes_of(rows), part = part_of(full.of(0u), rows);
        const bool     two  = part != wire;
        const size_t   n    = size_t(rows) * kHidden;
        const bool     in_full = full.of(0u).receives_in_sram(two, 2u, wire, n), in_tail = tail.of(0u).receives_in_sram(two, 2u, wire, n);
        const double   saved = in_full ? model.step_ms(part) : 0.0;
        const double   step  = SavingModel::kSums * banz::core::exchange_cost_us(wire, kCards, banz::core::ExchangeForm::kInChain) / 1000.0;
        // The slot's fill is slower than either memory, or the write would not hide under the wire.
        const double fill_tb_per_s = 9.0 * banz::core::ExchangeCostTable{}.link_gb_per_s / 1000.0;
        check(fill_tb_per_s < model.hbm_tb_per_s, "the wire is slower than HBM");
        check(in_full == (rows <= 64u) && saved >= 0.0 && saved < model.most_ms(part) && saved < step, name + ": sane saving");
        std::printf("METRIC %s rows=%u wire_kib=%llu part_kib=%.1f saved_ms=%.6f most_ms=%.6f step_sums_ms=%.4f tail_active=%d\n",
                    name.c_str(), rows, static_cast<unsigned long long>(wire / kKiB), double(part) / double(kKiB), saved,
                    in_full ? model.most_ms(part) : 0.0, step, in_tail ? 1 : 0);
    };
    for (const uint32_t rows : kSramRows) line("b" + std::to_string(rows), rows);
    for (const uint32_t chats : {1u, 4u, 8u, 12u, 16u}) line(std::to_string(chats) + "c", chats * 6u);
}

}  // namespace

int main() {
    for (const char* name : {ks::kKsobSramEnv, ks::kKsobSramOffsetEnv, ks::kKsobSramBytesEnv, "BANZ_CORE_DUAL_MICROBATCH",
                             "BANZ_CORE_ROCE_INCHAIN_SRAM", "BANZ_DSV41_COMPACT_MOE_RMW3OP"}) {
        unsetenv(name);
    }
    test_switch();
    test_planner();
    test_refusals();
    test_vote();
    test_bad_peer_slots();
    test_release_rule();
    test_release_after_batch();
    {
        ge::DirectScalCard card;
        recording_card::open(card);
        order_compute(card);
        recording_card::Card::get().fill("hbm_shared");  // launches go to host memory, where they can be read
        test_sums_on_cards(card);
        test_wait_on_card(card);
        test_sizes(card);
        test_model(card);
    }
    test_reuse();
    check(g_collisions == 0, "no collision at all");
    std::printf("test_roce_ksob_sram_slots: %d checks, %d failures, %d fallback cases, %d collisions\n", g_checks, g_failures,
                g_fallbacks, g_collisions);
    return g_failures == 0 ? 0 : 1;
}
