// CPU unit test: one command stream for all cores (banz/core/chain/shared_stream.hpp) in the temp chain compiler. With
// ChainBuildOptions::shared_core_stream = 1 an op that runs one box on every core, all cores in the same state, is encoded
// once and each core's few own words are written while the image is put out. The image has to be the one of today:
//   1. random lists (full, short, many box and offset grids, waits, explicit slots, matrix jobs between) in memory and
//      through the streaming path into a ring, byte for byte, with every count;
//   2. lists of full ops only really take the shared stream, and with it off no op does.
#include "banz/core/ab_switch.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using Ops    = std::vector<ge::ChainOpSpec>;
using Images = ge::CompiledChainImages;
int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
}

ge::ChainSyncConfig sync_cfg() {
    ge::ChainSyncConfig c{};
    c.num_tpc = 24u, c.num_mme = 2u, c.sm_index = 1u, c.sm_base_addr = 0x1000007FFC200000ULL;
    for (uint32_t k = 0u; k < 16u; ++k) c.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) c.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) c.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) c.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return c;
}

ge::ChainBuildOptions options(int shared, bool compact) {
    ge::ChainBuildOptions o{};
    o.initial_cold_icache = false;
    o.enable_tpc_shadow_preload_fix = o.enable_mme_hw_autosignal = true;
    o.enable_qman_compaction = o.enable_mme_b2b_no_eb = compact;
    o.shared_core_stream     = static_cast<int8_t>(shared);
    return o;
}

const ge::MmeDescriptorTemplate& matrix_job() {
    static const ge::MmeDescriptorTemplate t = [] {
        ge::MmeDescriptorTemplate m{};
        for (size_t i = 0u; i < m.dwords.size(); ++i) m.dwords[i] = static_cast<uint32_t>(0x10000u + i);
        return m;
    }();
    return t;
}

void random_grid(ge::TpcLaunchParams& t, std::mt19937& rng, uint32_t full_percent) {
    const auto pick = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
    if (pick(100u) < full_percent) {
        const uint32_t split[4][2] = {{24u, 1u}, {1u, 24u}, {6u, 4u}, {2u, 12u}};
        const auto&    s = split[pick(4u)];
        t.box_size[0] = 1u + pick(3u), t.box_size[1] = 1u + pick(3u);
        t.grid_size[0] = s[0] * t.box_size[0] - (t.box_size[0] > 1u ? pick(2u) : 0u), t.grid_size[1] = s[1] * t.box_size[1];
    } else {
        t.grid_size[0] = 1u + pick(30u), t.grid_size[1] = 1u + pick(4u);
    }
    if (pick(3u) == 0u) t.base_cord[0] = pick(9u), t.base_cord[1] = pick(9u), t.base_cord[4] = pick(3u);
}

void random_ranges(ge::ChainOpSpec& op, std::mt19937& rng) {
    op.mme_b2b_footprint_valid = rng() % 20u != 0u, op.mme_b2b_read_count = 2u, op.mme_b2b_write_count = 1u;
    for (auto* rows : {&op.mme_b2b_reads, &op.mme_b2b_writes}) {
        for (auto& r : *rows) r.lo = 0x1001000000000000ULL + rng() % 4000u, r.hi = r.lo + 1u + rng() % 60u;
    }
}

Ops random_list(std::mt19937& rng, uint32_t n, uint32_t full_percent) {
    const auto pick = [&](uint32_t m) { return static_cast<uint32_t>(rng() % m); };
    Ops        ops(n);
    const bool explicit_slots = pick(2u) == 0u;
    for (auto& op : ops) {
        const bool mme   = pick(3u) == 0u;
        op.engine_group  = mme ? ge::kScalGroupMme : ge::kScalGroupTpc;
        op.signal_after  = pick(5u) != 0u;
        op.wait_before   = static_cast<ge::ChainBarrierMode>(pick(4u));
        if (explicit_slots) {
            op.flags           = ge::kChainOpExplicitSobSlots;
            op.wait_before     = ge::ChainBarrierMode::kNone;
            op.signal_sob_slot = static_cast<uint8_t>(pick(5u));
            op.wait_sob_mask   = static_cast<uint32_t>(rng()) & 0x1F001Fu;
        } else if (pick(4u) == 0u) {
            op.flags = ge::kChainOpSameGroupAsPrev;
        }
        if (pick(4u) == 0u) op.flags = static_cast<uint8_t>(op.flags | ge::kChainOpSkipDcacheInv);
        if (mme) {
            op.mme_tmpl   = &matrix_job();
            op.mme_addr_a = 0x1001000000000ULL + pick(64u) * 4096u, op.mme_addr_b = 0x1002000000000ULL, op.mme_addr_c = 0x1003000000000ULL;
            random_ranges(op, rng);
            continue;
        }
        op.tpc.kernel_text_hbm_va = 0x1001000000ULL + pick(3u) * 0x10000ULL;
        for (uint32_t t = 0u, m = 1u + pick(8u); t < m; ++t)
            op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(0x1002000000ULL + rng() % 4096u * 128u, ge::kTpcDtFp32, 64u, 24u));
        for (uint32_t s = 0u, m = pick(9u); s < m; ++s) op.tpc.srfs.push_back(static_cast<uint32_t>(rng()));
        random_grid(op.tpc, rng, full_percent);
    }
    return ops;
}

struct RingOut {
    std::vector<uint8_t> bytes;
    ge::TempChainSizes   sizes{};
};

bool to_ring(const Ops& ops, const ge::ChainBuildOptions& o, RingOut& out, std::string* err) {
    constexpr size_t kRing = 1u << 20u;
    struct Free { void operator()(uint8_t* p) const { std::free(p); } };
    static std::unique_ptr<uint8_t, Free> ring(static_cast<uint8_t*>(std::aligned_alloc(4096u, kRing)));
    std::memset(ring.get(), 0xA5, kRing);
    if (!ge::compile_temp_chain_to(ops, sync_cfg(), o, ring.get(), kRing, out.sizes, err)) return false;
    out.bytes.assign(ring.get(), ring.get() + kRing);
    return true;
}

bool same(const Images& a, const Images& b) {
    return a.tpc_img == b.tpc_img && a.mme_img == b.mme_img && a.barrier_count == b.barrier_count &&
           a.used_sobs == b.used_sobs && a.tpc_stat_chunks == b.tpc_stat_chunks &&
           a.tpc_eng_off_chunks == b.tpc_eng_off_chunks && a.tpc_single_static == b.tpc_single_static &&
           a.mme_eb_emitted == b.mme_eb_emitted && a.mme_eb_elided == b.mme_eb_elided && a.tpc_op_count == b.tpc_op_count &&
           a.tpc_sob_rollovers == b.tpc_sob_rollovers;
}

void test_random_lists() {
    std::mt19937 rng(11u);
    uint64_t     shared = 0u, compiled = 0u;
    for (uint32_t k = 0u; k < 1500u; ++k) {
        const uint32_t full = (k % 4u) * 33u + (k % 4u == 3u ? 1u : 0u);  // 0, 33, 66, 100 percent of the ops
        const Ops      ops  = random_list(rng, 1u + rng() % 60u, full);
        Images         a, b;
        std::string    ea, eb;
        const bool     compact = (k & 8u) == 0u;
        const bool     oa = ge::compile_temp_chain_images(ops, sync_cfg(), options(0, compact), a, &ea);
        const bool     ob = ge::compile_temp_chain_images(ops, sync_cfg(), options(1, compact), b, &eb);
        check(oa == ob && ea == eb, "list " + std::to_string(k) + " both ways taken or refused: " + ea + " / " + eb);
        if (!oa || !ob) continue;
        ++compiled;
        check(same(a, b), "list " + std::to_string(k) + " equal bytes and counts");
        RingOut ra, rb;
        check(to_ring(ops, options(0, compact), ra, &ea) && to_ring(ops, options(1, compact), rb, &eb) && ra.bytes == rb.bytes,
              "list " + std::to_string(k) + " equal bytes in the ring, nothing outside");
        check(ra.sizes.shared_ops == 0u && std::equal(a.tpc_img.begin(), a.tpc_img.end(), rb.bytes.begin()),
              "list " + std::to_string(k) + " ring and memory hold the same, off takes no shared op");
        shared += rb.sizes.shared_ops;
        if (k % 4u == 3u) check(rb.sizes.shared_ops == b.tpc_op_count, "all ops full: all of them shared");
    }
    std::printf("[info] %llu lists, %llu ops took the shared stream\n", static_cast<unsigned long long>(compiled),
                static_cast<unsigned long long>(shared));
    check(compiled > 1000u && shared > 5000u, "the comparison saw enough lists and shared ops");
}

// Unset: off. Named in BANZ_CORE_AB: the two forms take turns inside one start.
void test_turns() {
    std::mt19937 rng(5u);
    const Ops    ops = random_list(rng, 40u, 100u);
    const auto   shared_ops = [&] {
        RingOut     r;
        std::string e;
        check(to_ring(ops, options(-1, true), r, &e), "a list of the turns compiles " + e);
        return r.sizes.shared_ops;
    };
    check(shared_ops() == 0u, "unset: off");
    auto* entry = banz::core::ab::find("BANZ_CORE_SHARED_STREAM");
    check(entry != nullptr, "the switch can take turns");
    if (entry == nullptr) return;
    std::string why;
    check(!entry->open("0", "2", why) && entry->open("0", "1", why), "takes 0 and 1 only");
    for (uint32_t side : {0u, 1u, 0u, 1u}) {
        entry->turn(side);
        check((shared_ops() != 0u) == (side == 1u), "the side decides");
    }
    entry->close();
    check(shared_ops() == 0u, "closed: off again");
}

}  // namespace

int main() {
    test_random_lists();
    test_turns();
    std::printf("core_shared_stream: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
