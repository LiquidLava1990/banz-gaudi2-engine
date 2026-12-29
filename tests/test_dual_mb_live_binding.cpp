// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_DUAL_MICROBATCH=1 live segment binding (dsv41_driver.hpp: make_dual_slice_binding, bind_dual_slice,
// plan_dual_segments, dual_slice_ccb_params, RankDriver::encode_dual_slice).
//   1. Switch off: no binding is made, has_dual_slice_binding() stays false and encode_dual_slice emits no byte.
//   2. The SCAL long-monitor WA SOB (8184, LBU 0xFC107FE0), SOBs past 8191 and every chain map collision are refused.
//   3. rows=32 (16+16, 160 KiB halves) and rows=48 (24+24, 240 KiB halves) bind, and every wait, work and CG advance
//      of both queues encodes. With BANZ_DUAL_MB_TEST_SPEC=<model spec> the RankDriver path runs on compiled 16/32 and
//      24/48 row drivers too; without it that part says [SKIP].
// Host only: no card is opened, the launch images are stand ins with valid() shape.
#include "banz/core/chain/dual_microbatch_live.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace {

namespace dw  = ::banz::dsv41;
namespace dmb = ::banz::core::chain::dual_mb;

int g_checks = 0, g_fail = 0, g_skip = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                             \
    } while (0)

constexpr uint32_t    kSm        = 1u;     // the chain map's SM as well, so every collision rule is live
constexpr uint32_t    kFirstSob  = 4000u;  // one 2048 SOB bank group, clear of the chain's 2536..2559
constexpr uint32_t    kLayers    = 3u;
constexpr uint64_t    kRowBytes  = 10240u;  // one BF16 row at hidden 5120
constexpr uint64_t    kSramBase  = 0x1000FFFFFD000000ULL;
constexpr const char* kGoodSync  = "400:5:0xFC00F000:0xFC00F004";

void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Stand in launch images: the shape PreparedLaunch::valid() checks, at distinct card addresses.
struct Images {
    std::deque<ge::PreparedLaunch> held;

    const ge::PreparedLaunch* add(uint8_t group, bool valid = true) {
        ge::PreparedLaunch pl{};
        const uint64_t     n = held.size() + 1u;
        pl.exec_dev_va       = valid ? ge::kG2HbmVaSpaceStart + n * 0x100000ULL : 0ULL;
        pl.dyn_core_addr     = 0x40000000u + static_cast<uint32_t>(n) * 0x1000u;
        pl.static_chunks     = 1u;
        pl.image_bytes       = valid ? 512u : 0u;
        pl.engine_group      = group;
        pl.kernel_epoch      = 1u;
        held.push_back(pl);
        return &held.back();
    }
};

// Each layer: compute0 holds an unpack TPC and its MME, compute1 the TPC tail.
dw::DualSliceSegments segments(Images& img, uint32_t layers = kLayers) {
    dw::DualSliceSegments s;
    for (uint32_t l = 0u; l < layers; ++l) {
        s.mme.push_back({img.add(ge::kScalGroupTpc), img.add(ge::kScalGroupMme)});
        s.roce_tpc.push_back({img.add(ge::kScalGroupTpc)});
    }
    return s;
}

dw::DualSliceInputs inputs(const ge::ChainSyncConfig& chain, const dw::DualSliceSegments& segs,
                           uint32_t sm = kSm, uint32_t first = kFirstSob, const char* sync = kGoodSync) {
    dw::DualSliceInputs in{};
    in.sobs     = dmb::Fences{first, first + 1u, first + 2u, first + 3u};
    in.sm_dcore = sm;
    std::string why;
    CHECK(dw::parse_dual_slice_sync(sync, in.sync, why));
    in.chain    = &chain;
    in.queues   = dw::DualSliceQueues{3u, 7u, 30u, 30u, 256u};
    in.segments = segs;
    return in;
}

bool binds(const dw::DualSliceInputs& in) {
    dw::RankDriver::DualSliceBinding b;
    std::string                      why;
    const bool                       ok = dw::make_dual_slice_binding(in, b, &why);
    CHECK(ok == b.configured);
    CHECK(ok || !why.empty());  // every refusal says why
    return ok;
}

dmb::QueueCommand command(dmb::Op op, dmb::Stream stream, dmb::Batch batch, uint32_t layer, uint32_t half,
                          uint32_t sob) {
    dmb::QueueCommand c{};
    c.op         = op;
    c.stream     = stream;
    c.batch      = batch;
    c.layer      = static_cast<decltype(c.layer)>(layer);
    c.rows       = static_cast<decltype(c.rows)>(half);
    c.row_offset = static_cast<decltype(c.row_offset)>(batch == dmb::Batch::A ? 0u : half);
    c.sob_id     = static_cast<decltype(c.sob_id)>(sob);
    c.target     = static_cast<decltype(c.target)>(1u);
    c.sm_dcore   = static_cast<decltype(c.sm_dcore)>(kSm);
    c.slot_bytes = static_cast<decltype(c.slot_bytes)>(uint64_t{half} * kRowBytes);
    c.slot_va    = static_cast<decltype(c.slot_va)>(kSramBase + (batch == dmb::Batch::A ? 0u : c.slot_bytes));
    return c;
}

// Every queue command one layer of a split takes, on both queues and both slices.
std::vector<dmb::QueueCommand> layer_commands(uint32_t layer, uint32_t half) {
    std::vector<dmb::QueueCommand> out;
    for (const dmb::Batch b : {dmb::Batch::A, dmb::Batch::B}) {
        const uint32_t mme_sob  = b == dmb::Batch::A ? kFirstSob : kFirstSob + 2u;
        const uint32_t roce_sob = mme_sob + 1u;
        out.push_back(command(dmb::Op::wait, dmb::Stream::mme_unpack, b, layer, half, roce_sob));
        out.push_back(command(dmb::Op::work, dmb::Stream::mme_unpack, b, layer, half, mme_sob));
        out.push_back(command(dmb::Op::wait, dmb::Stream::roce_tpc, b, layer, half, mme_sob));
        out.push_back(command(dmb::Op::work, dmb::Stream::roce_tpc, b, layer, half, roce_sob));
    }
    out.push_back(command(dmb::Op::advance_cg, dmb::Stream::mme_unpack, dmb::Batch::A, layer, half, kFirstSob));
    out.push_back(command(dmb::Op::advance_cg, dmb::Stream::roce_tpc, dmb::Batch::A, layer, half, kFirstSob));
    return out;
}

// ---- 1. switch off ----

void test_off_path() {
    unset_env("BANZ_CORE_DUAL_MICROBATCH");
    CHECK(!dmb::enabled());
    const ge::ChainSyncConfig chain{};
    Images                    img;
    const dw::DualSliceInputs in = inputs(chain, segments(img));
    dw::RankDriver            d;
    std::string               why;
    CHECK(!d.has_dual_slice_binding());
    CHECK(dw::bind_dual_slice(d, in, dmb::enabled(), &why));
    CHECK(!d.has_dual_slice_binding());
    CHECK(why.empty());
    // An unbound driver refuses every command and leaves the builder empty (byte for byte the off path).
    ge::CommandStreamBuilder cb;
    cb.set_command_alignment(256u);
    uint32_t                bars = 0u;
    const dmb::QueueCommand c = command(dmb::Op::work, dmb::Stream::mme_unpack, dmb::Batch::A, 0u, d.rows(), kFirstSob);
    CHECK(!d.encode_dual_slice(c, kSramBase, d, kSramBase, 0, cb, bars, &why));
    CHECK(cb.size() == 0u && bars == 0u);
    dw::DualSliceSync sync;
    CHECK(dw::parse_dual_slice_sync(nullptr, sync, why) && !sync.set);
    CHECK(dw::parse_dual_slice_sync("", sync, why) && !sync.set);
}

// ---- 2. refusals ----

void test_forbidden_and_out_of_range_sobs() {
    const ge::ChainSyncConfig chain{};
    Images                    img;
    const dw::DualSliceSegments segs = segments(img);
    for (uint32_t sm = 0u; sm <= 3u; ++sm) {
        CHECK(!binds(inputs(chain, segs, sm, 8181u)));  // 8181..8184 holds the WA SOB
        CHECK(!binds(inputs(chain, segs, sm, 8184u)));  // 8184..8187
        CHECK(!binds(inputs(chain, segs, sm, 8189u)));  // 8189..8192: past SOB 8191
        CHECK(!binds(inputs(chain, segs, sm, 8190u)));
    }
    CHECK(!binds(inputs(chain, segs, 4u, kFirstSob)));  // no dcore 4
    CHECK(!binds(inputs(chain, segs, kSm, 2554u)));     // the chain's TPC SOBs 2554..2557
    CHECK(!binds(inputs(chain, segs, kSm, 2534u)));     // 2536 and 2537 are chain MME SOBs
    CHECK(binds(inputs(chain, segs, kSm, kFirstSob)));
}

void test_monitor_and_fence_collisions() {
    const ge::ChainSyncConfig   chain{};
    Images                      img;
    const dw::DualSliceSegments segs = segments(img);
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "358:5:0xFC00F000:0xFC00F004")));  // chain TPC monitor
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "357:5:0xFC00F000:0xFC00F004")));  // roce monitor 358
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "383:5:0xFC00F000:0xFC00F004")));  // chain MME monitor
    CHECK(binds(inputs(chain, segs, 2u, kFirstSob, "358:5:0xFC00F000:0xFC00F004")));    // other SM: free
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "400:5:0xFC107FE0:0xFC00F004")));  // the WA SOB
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "400:5:0xFC00F000:0xFC00F000")));  // one counter twice
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, "400:5:0xFC00F000:0xFC107FC0")));  // the chain's TPC sink
    uint64_t lbw64 = 0u;
    uint32_t lbw27 = 0u, lbu = 0u;
    CHECK(banz::inchain_roce::compute_sm_sob_addrs(kSm, static_cast<uint16_t>(kFirstSob + 1u), lbw64, lbw27, lbu));
    const std::string on_quartet = "400:5:0xFC00F000:" + std::to_string(lbu);
    CHECK(!binds(inputs(chain, segs, kSm, kFirstSob, on_quartet.c_str())));  // a quartet SOB as a fence

    dw::DualSliceSync s;
    std::string       why;
    for (const char* bad : {"400:5:0xFC00F000", "400:5:0xFC00F000:0xFC00F004:1", "-1:5:0xFC00F000:0xFC00F004",
                            "2047:5:0xFC00F000:0xFC00F004", "400:63:0xFC00F000:0xFC00F004", "400:5:0:0xFC00F004",
                            "400:5:0xFC00F002:0xFC00F004", "400:5:0x4000F000:0xFC00F004", "400:5:0x1FFFFFFFF:0xFC00F004", "400::0xFC00F000:0xFC00F004",
                            "4 0:5:0xFC00F000:0xFC00F004"}) {
        why.clear();
        CHECK(!dw::parse_dual_slice_sync(bad, s, why) && !s.set && !why.empty());
    }
    CHECK(dw::parse_dual_slice_sync("2046:62:4227919872:0XFC00F004", s, why) && s.set && s.first_mon == 2046u &&
          s.fence_id == 62u && s.mme_fence_lbu == 0xFC00F000u && s.roce_fence_lbu == 0xFC00F004u);
}

void test_queue_segment_and_unset_refusals() {
    const ge::ChainSyncConfig   chain{};
    Images                      img;
    const dw::DualSliceSegments segs = segments(img);
    dw::DualSliceInputs         in   = inputs(chain, segs);
    in.sync.set                      = false;
    CHECK(!binds(in));  // BANZ_CORE_DUAL_MICROBATCH_MONS unset
    in       = inputs(chain, segs);
    in.chain = nullptr;
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.queues.roce_barrier_target = 0u;  // compute1 not open
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.queues.mme_cg_index = 256u;
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.queues.cmd_align = 300u;
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.segments.roce_tpc[1].clear();  // a layer with no compute1 segment
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.segments.mme[2].push_back(nullptr);
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.segments.mme[0].push_back(img.add(ge::kScalGroupMme, /*valid=*/false));
    CHECK(!binds(in));
    in = inputs(chain, segs);
    in.segments.roce_tpc.pop_back();  // the queues cover different layers
    CHECK(!binds(in));
    in = inputs(chain, dw::DualSliceSegments{});
    CHECK(!binds(in));
    // A refused binding on the switch leaves the driver unbound, also after a good one.
    dw::RankDriver d;
    std::string    why;
    CHECK(dw::bind_dual_slice(d, inputs(chain, segs), true, &why) && d.has_dual_slice_binding());
    in = inputs(chain, segs, kSm, 8184u);
    CHECK(!dw::bind_dual_slice(d, in, true, &why) && !d.has_dual_slice_binding() && !why.empty());
}

// ---- segment planning ----

void test_plan_segments() {
    using K = dw::DualSegKind;
    const std::vector<int32_t>    ids = {0, 1};
    const std::vector<dw::DualSegOp> ops = {
        {-1, K::Tpc},                                                  // embedding: joins layer 0
        {0, K::Tpc}, {0, K::Mme}, {0, K::Tpc}, {0, K::Mme}, {0, K::Tpc},  // the TPC after the last MME: compute1
        {1, K::Tpc}, {1, K::Mme}, {1, K::Tpc},
        {-1, K::Mme}, {-1, K::Tpc},                                    // head: joins layer 1
    };
    std::vector<dw::DualSegPick> picks;
    std::string                  why;
    CHECK(dw::plan_dual_segments(ops, ids, picks, &why));
    CHECK(picks.size() == ops.size());
    const std::vector<uint32_t> slot  = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    const std::vector<bool>     queue = {true, true, true, true, true, false, true, true, true, true, false};
    for (size_t i = 0u; i < picks.size() && i < slot.size(); ++i) {
        CHECK(picks[i].slot == slot[i] && picks[i].mme_queue == queue[i]);
    }
    const auto refused = [&ids, &picks, &why](std::vector<dw::DualSegOp> bad) {
        why.clear();
        return !dw::plan_dual_segments(bad, ids, picks, &why) && picks.empty() && !why.empty();
    };
    CHECK(refused({{0, K::Mme}, {0, K::Other}, {0, K::Tpc}, {1, K::Mme}, {1, K::Tpc}}));  // a host collective
    CHECK(refused({{0, K::Mme}, {0, K::Tpc}, {1, K::Mme}, {1, K::Tpc}, {0, K::Tpc}}));    // back to layer 0
    CHECK(refused({{0, K::Mme}, {0, K::Tpc}, {7, K::Mme}, {7, K::Tpc}}));                 // layer 7 is not run
    CHECK(refused({{0, K::Mme}, {0, K::Tpc}, {1, K::Tpc}, {1, K::Mme}}));                 // layer 1: no compute1 part
    CHECK(refused({{0, K::Tpc}, {1, K::Mme}, {1, K::Tpc}}));                              // layer 0: no MME
    CHECK(refused({{0, K::Mme}, {0, K::Tpc}}));                                           // layer 1: no op
    CHECK(!dw::plan_dual_segments(ops, {}, picks, &why));
}

// ---- 3. live binding, rows 32 and 48 ----

void encode_all(const dw::RankDriver::DualSliceBinding& b, uint32_t half) {
    for (uint32_t layer = 0u; layer < kLayers; ++layer) {
        for (const dmb::QueueCommand& c : layer_commands(layer, half)) {
            ge::DualSliceCcbParams p{};
            std::string            why;
            CHECK(dw::dual_slice_ccb_params(b, c, p, &why));
            const bool mme = c.stream == dmb::Stream::mme_unpack;
            if (c.op == dmb::Op::wait) {
                CHECK(p.mon_id == (mme ? 400u : 401u) && p.fence_id == 5u);
                CHECK(p.fence_lbu32 == (mme ? 0xFC00F000u : 0xFC00F004u));
            }
            if (c.op == dmb::Op::work) {
                const auto& seg = mme ? b.layer_mme_ops[layer] : b.layer_roce_tpc_ops[layer];
                CHECK(p.ops == seg.data() && p.num_ops == seg.size());
            }
            CHECK(p.cg_index == (mme ? 3u : 7u) && p.slot_bytes == uint64_t{half} * kRowBytes);
            ge::CommandStreamBuilder cb;
            cb.set_command_alignment(256u);
            uint32_t bars = 0u;
            const bool ok = ge::encode_dual_slice_ccb(p, cb, bars, &why);
            CHECK(ok && cb.size() > 0u);
            if (!ok) std::fprintf(stderr, "  rows %u layer %u op %d: %s\n", 2u * half, layer, int(c.op), why.c_str());
        }
    }
    dmb::QueueCommand      other_sm = command(dmb::Op::wait, dmb::Stream::mme_unpack, dmb::Batch::A, 0u, half, kFirstSob);
    ge::DualSliceCcbParams p{};
    other_sm.sm_dcore = static_cast<decltype(other_sm.sm_dcore)>(kSm + 1u);
    CHECK(!dw::dual_slice_ccb_params(b, other_sm, p, nullptr));  // monitors live on the binding's SM only
    dmb::QueueCommand past = command(dmb::Op::work, dmb::Stream::roce_tpc, dmb::Batch::B, kLayers, half, kFirstSob);
    CHECK(!dw::dual_slice_ccb_params(b, past, p, nullptr));
}

void test_valid_binding(uint32_t half) {
    const ge::ChainSyncConfig chain{};
    Images                    img;
    dw::RankDriver            d;
    std::string               why;
    CHECK(dw::bind_dual_slice(d, inputs(chain, segments(img)), true, &why));
    CHECK(d.has_dual_slice_binding());
    dw::RankDriver::DualSliceBinding b;
    CHECK(dw::make_dual_slice_binding(inputs(chain, segments(img)), b, &why));
    CHECK(b.configured && b.sm_dcore == kSm && b.mme_mon_id == 400u && b.roce_mon_id == 401u);
    CHECK(b.layer_mme_ops.size() == kLayers && b.layer_roce_tpc_ops.size() == kLayers);
    CHECK(uint64_t{half} * kRowBytes < dmb::kRsAgMinBytes);  // 160 KiB and 240 KiB halves stay one hop
    encode_all(b, half);
}

// The RankDriver path on compiled half and full drivers (needs a model spec on this machine).
void test_driver_encode(uint32_t half) {
    const char* spec = std::getenv("BANZ_DUAL_MB_TEST_SPEC");
    if (spec == nullptr || spec[0] == '\0') {
        ++g_skip;
        std::printf("[SKIP] rows=%u RankDriver::encode_dual_slice: set BANZ_DUAL_MB_TEST_SPEC=<model spec>\n", 2u * half);
        return;
    }
    dw::DriverOptions o;
    o.spec_path = spec;
    o.world     = 1u;
    o.rank      = 0u;
    dw::RankDriver h, f;
    std::string    why;
    o.rows = half;
    const bool half_ok = h.compile(o, &why);
    o.rows = 2u * half;
    const bool full_ok = half_ok && f.compile(o, &why);
    CHECK(half_ok && full_ok);
    if (!full_ok) return (void)std::fprintf(stderr, "  compile: %s\n", why.c_str());
    const ge::ChainSyncConfig chain{};
    Images                    img;
    CHECK(dw::bind_dual_slice(h, inputs(chain, segments(img)), true, &why) && h.has_dual_slice_binding());
    for (uint32_t layer = 0u; layer < kLayers; ++layer) {
        for (const dmb::QueueCommand& c : layer_commands(layer, half)) {
            if (c.op == dmb::Op::signal) continue;
            ge::CommandStreamBuilder cb;
            cb.set_command_alignment(256u);
            uint32_t  bars = 0u;
            const int sob  = c.op == dmb::Op::wait ? int(c.sob_id - kFirstSob) : 0;
            const bool ok  = h.encode_dual_slice(c, kSramBase, f, kSramBase + 0x100000u, sob, cb, bars, &why);
            CHECK(ok && cb.size() > 0u);
            if (!ok) std::fprintf(stderr, "  rows %u: %s\n", 2u * half, why.c_str());
        }
    }
}

}  // namespace

int main() {
    test_off_path();
    test_forbidden_and_out_of_range_sobs();
    test_monitor_and_fence_collisions();
    test_queue_segment_and_unset_refusals();
    test_plan_segments();
    for (const uint32_t half : {16u, 24u}) {
        test_valid_binding(half);
        test_driver_encode(half);
    }
    std::printf("[%s] test_dual_mb_live_binding: %d checks, %d failed, %d skipped\n", g_fail == 0 ? "PASS" : "FAIL",
                g_checks, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
