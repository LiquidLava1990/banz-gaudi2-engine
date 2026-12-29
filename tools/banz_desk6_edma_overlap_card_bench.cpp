// SPDX-License-Identifier: Apache-2.0
// Single-owner compute0 benchmark. Each timed sample retires one complete CCB.
#include "banz/native_mme_desc.hpp"
#include "banz/chained_step_ecb.hpp"
#include "banz/edma_sram_prefetch.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"

#include <dlfcn.h>
#if __has_include(<scal.h>)
#include <scal.h>
#else
#include <scal/scal.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ed = banz::sram_prefetch;
using Card = ge::DirectScalCard;
using Builder = ge::CommandStreamBuilder;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kCard = 4, kM = 256, kK = 4096, kN = 4096;
constexpr size_t kWindow = 16u * 1024 * 1024, kA = kM * kK, kC = kM * kN * 2u;
constexpr size_t kWarm = 10, kTimed = 40, kPhases = 4;
static_assert(kK * kN == kWindow && kTimed % kPhases == 0 && kPhases == 4);
constexpr uint8_t kGroups[] = {ge::kScalGroupMme, ge::kScalGroupTpc,
                               ge::kScalGroupEdma, ge::kScalGroupRtr};
constexpr uint8_t kFence = 60; // compute0 pre-signal fence in the kSob implementation
static_assert(kFence < 64 && kFence != ge::kChainFenceId);

void check(bool ok, const char* what, const std::string& why = {}) {
    if (!ok) throw std::runtime_error(why.empty() ? what : std::string(what) + ": " + why);
}

// Reuse the driver's SCAL loader and the installed SCAL header's exact types.
// Only the lookup calls need the extra library reference.
struct Scal {
    ge::ScalApiTable api{};
    Scal() {
        std::string err;
        check(ge::load_scal_api(api, &err), "load SCAL", err);
    }
    ~Scal() { ge::unload_scal_api(api); }
    Scal(const Scal&) = delete;
    Scal& operator=(const Scal&) = delete;

    template<class Fn>
    Fn symbol(const char* name) const {
        auto fn = reinterpret_cast<Fn>(::dlsym(api.handle, name));
        check(fn != nullptr, "missing SCAL symbol", name);
        return fn;
    }
};

struct Monitor {
    uint16_t sob;
    uint64_t wr_comp_sob_addr;
    uint32_t pay_lo, pay_hi, data, config, arm;
    uint64_t mq;

    uint32_t reset_addr() const { return static_cast<uint32_t>(wr_comp_sob_addr); }
    void wait(Builder& ccb, uint16_t slices) const {
        ccb.emit_lbw_write(arm, ge::make_g2_mon_arm(sob, slices, false), false, 0u, 0u);
        ccb.emit_fence_wait(kFence, 1u);
        ccb.emit_lbw_write(reset_addr(), 0u, false, 0u, 0u);
    }
};

Monitor find_monitor(Card& card) {
    std::string err;
    ge::ChainSyncConfig chain{};
    check(card.get_chain_sync_config(chain, &err), "chain sync config", err);
    const Scal lib;
    auto scal = static_cast<scal_handle_t>(card.scal_handle());
    auto stream_by_name = lib.symbol<decltype(&scal_get_stream_handle_by_name)>("scal_get_stream_handle_by_name");
    auto stream_info = lib.symbol<decltype(&scal_stream_get_info)>("scal_stream_get_info");
    auto core_info = lib.symbol<decltype(&scal_control_core_get_infoV2)>("scal_control_core_get_infoV2");
    auto so_by_name = lib.symbol<decltype(&scal_get_so_pool_handle_by_name)>("scal_get_so_pool_handle_by_name");
    auto mon_by_name = lib.symbol<decltype(&scal_get_so_monitor_handle_by_name)>("scal_get_so_monitor_handle_by_name");
    auto so_info = lib.symbol<decltype(&scal_so_pool_get_info)>("scal_so_pool_get_info");
    auto mon_info = lib.symbol<decltype(&scal_monitor_pool_get_info)>("scal_monitor_pool_get_info");
    scal_stream_handle_t stream{};
    scal_stream_info_t si{};
    scal_control_core_infoV2_t core{};
    check(stream_by_name(scal, "compute0", &stream) == 0 && stream &&
          stream_info(stream, &si) == 0 && si.scheduler_handle &&
          core_info(si.scheduler_handle, &core) == 0 && core.dccm_message_queue_address &&
          (core.dccm_message_queue_address & 3u) == 0, "compute0 scheduler message queue");

    scal_so_pool_handle_t sp{};
    scal_monitor_pool_handle_t mp{};
    scal_so_pool_info so{};
    scal_monitor_pool_info mon{};
    check(so_by_name(scal, "network_gp_sos_2", &sp) == 0 && sp && so_info(sp, &so) == 0 &&
          mon_by_name(scal, "network_gp_monitors_2", &mp) == 0 && mp && mon_info(mp, &mon) == 0,
          "SCAL sync pools");
    check(so.smIndex == 1 && mon.smIndex == so.smIndex && chain.sm_index == so.smIndex &&
          uint64_t(so.baseIdx) + so.size <= ed::kMaxHardwareSobId &&
          uint64_t(mon.baseIdx) + mon.size <= 2048, "invalid SM1 pool bounds");
    const uint64_t sm = ed::kG2Dcore0SmObjsBase + so.smIndex * ed::kG2DcoreStride;
    check(sm == chain.sm_base_addr && (!so.smBaseAddr || so.smBaseAddr == sm) &&
          (!mon.smBaseAddr || mon.smBaseAddr == sm), "SCAL SM base mismatch");

    // The staged chain owns 24 top SOBs, more than the EDMA helper's legacy default.
    ed::EdmaSobPoolHeadroom h{};
    h.pchain_reserved_sobs = ge::ChainSyncConfig::kTotalSobs;
    h.pool_sob_base = so.baseIdx;
    h.pool_sobs_total = so.size;
    h.pool_mon_base = mon.baseIdx;
    h.pool_mons_total = mon.size;
    h.sm_index_sob = so.smIndex;
    h.sm_index_mon = mon.smIndex;
    ed::SobBankPoolConfig ids{};
    std::array<uint16_t, ed::kMaxEdmaEngines> dma_mon{};
    std::array<uint16_t, 2> mme_mon{};
    check(ed::check_edma_sob_pool_headroom(h, ids, dma_mon, mme_mon, &err), "EDMA pool", err);
    // Exactly one EDMA dispatch is outstanding. Reuse the first low pair after retirement.
    const uint16_t sob = ids.edma_done_sob_bank_a;
    const auto owns = [](const auto& slots, uint16_t id) {
        return std::find(std::begin(slots), std::end(slots), id) != std::end(slots);
    };
    check(!owns(chain.tpc_sobs, sob) && !owns(chain.mme_sobs, sob) &&
          !owns(chain.mon_tpc, dma_mon[0]) && !owns(chain.mon_mme, dma_mon[0]),
          "EDMA allocation overlaps live chain sync resources");
    const uint64_t wr = sm + 4ULL * sob;
    check(static_cast<uint32_t>(wr) != card.tpc_sink_sob_lbw(), "EDMA SOB aliases sink");
    const auto reg = [&](uint64_t offset) {
        // In the G2 SM aperture, the LBU address is the low word of the LBW VA.
        return static_cast<uint32_t>(sm + offset + 4ULL * dma_mon[0]);
    };
    return {sob, wr, reg(ed::kG2SmMonPayAddrLOff), reg(ed::kG2SmMonPayAddrHOff),
            reg(ed::kG2SmMonPayDataOff), reg(ed::kG2SmMonConfigOff), reg(ed::kG2SmMonArmOff),
            core.dccm_message_queue_address};
}

template<class Emit>
Bytes build_ccb(Card& card, Emit emit) {
    Builder ccb;
    // Each cached CCB must include its own recipe updates regardless of build order.
    card.reset_recipe_base_trackers();
    ccb.set_command_alignment(card.compute_cmd_align());
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                              card.compute_barrier_target_all(), kGroups, 4u, true, true, 1u);
    emit(ccb);
    ccb.emit_dispatch_barrier(kGroups, 4u);
    ccb.pad_to_256();
    card.reset_recipe_base_trackers();
    check(!ccb.has_error() && !ccb.bytes().empty() && ccb.bytes().size() % 256 == 0 &&
          ccb.bytes().size() % card.compute_sub_align() == 0, "invalid compute CCB");
    return ccb.bytes();
}

void run(Card& card, const Bytes& ccb) {
    const uint64_t previous = card.compute_cg_target();
    uint64_t target = 0;
    std::string err;
    check(card.submit_compute_ccb(ccb, &target, nullptr, &err), "compute submit", err);
    check(target > previous, "compute target did not advance");
    check(card.wait_compute_cg(target, 5000.0, &err), "compute completion", err);
}

void configure_monitor(Card& card, const Monitor& m) {
    auto payload = [&](Builder& ccb, uint64_t dest, uint32_t value) {
        ccb.emit_lbw_write(m.pay_lo, static_cast<uint32_t>(dest));
        ccb.emit_lbw_write(m.pay_hi, static_cast<uint32_t>(dest >> 32));
        ccb.emit_lbw_write(m.data, value);
        ccb.emit_lbw_write(m.config, ge::make_g2_mon_config(m.sob, 0u, false, false, false));
    };
    // First drain any stale arm with an immediate, harmless atomic add of zero.
    run(card, build_ccb(card, [&](Builder& ccb) {
        ccb.emit_lbw_write(m.reset_addr(), 0u);
        payload(ccb, m.wr_comp_sob_addr, ed::kEdmaSobAtomicNoop);
        ccb.emit_lbw_write(m.arm, ge::make_g2_mon_arm(m.sob, 0u, false));
    }));
    ge::SchedMonExpFenceUpdate update{};
    update.opcode = 0u; // MON_EXP_FENCE_UPDATE
    update.fence_id = kFence;
    uint32_t word{};
    static_assert(sizeof(update) == sizeof(word));
    std::memcpy(&word, &update, sizeof(word));
    run(card, build_ccb(card, [&](Builder& ccb) {
        payload(ccb, m.mq, word);
        ccb.emit_lbw_write(m.reset_addr(), 0u);
    }));
}

struct Copy {
    ge::PreparedLaunch image{};
    uint16_t chunks{}, stride{}, slices{};
    bool single{};

    void dispatch(Builder& ccb) const {
        constexpr uint8_t group[] = {ge::kScalGroupEdma};
        ccb.emit_update_recipe_base0(image.exec_dev_va, group, 1u);
        ccb.emit_dispatch_ecb_v3(group[0], image.dyn_core_addr, chunks, single, true, stride);
    }
};

void prepare_copy(Card& card, const Monitor& m, const ed::SramRingLayout& layout,
                  uint64_t src, uint8_t bank, uint32_t engines, Copy& copy) {
    ed::PrefetchPayloadItem item{};
    item.hbm_src_va = src;
    item.sram_va = layout.bank_addr(bank);
    item.bytes = kWindow;
    ed::EdmaStaticEcbResult ecb{};
    std::string err;
    check(ed::build_static_qman_5edma_ecb_image(
              {item}, engines, card.edma_completions(), m.wr_comp_sob_addr,
              ed::EdmaQmanSyncMode::MonotonicSobMon, nullptr, ecb, &err), "EDMA build", err);
    const auto audit = ed::verify_static_qman_5edma_ecb_image(ecb, &layout, bank);
    check(audit.ok, "EDMA packet verification", audit.error);
    check(ecb.total_slices == engines && engines > 0 && engines <= ed::kMaxEdmaEngines &&
          ecb.total_bytes == kWindow && audit.total_bytes == kWindow &&
          audit.transfers.size() == engines && ecb.dyn_off == 0 && ecb.static_chunks != 0,
          "EDMA stripe count, size or ECB offset");
    uint64_t offset = 0;
    for (size_t i = 0; i < engines; ++i) {
        const auto& t = audit.transfers[i];
        check(t.engine_id == i && t.src_va == src + offset && t.dst_va == item.sram_va + offset &&
              t.wr_comp_addr == m.wr_comp_sob_addr && t.wr_comp_wdata == ed::kDefaultSobIncOne,
              "EDMA stripe address or completion mismatch");
        offset += t.bytes;
    }
    check(card.prepare_card_image("desk6 EDMA", ecb.image, ge::kScalGroupEdma,
                                  copy.image, &err, banz::core::ProgramHome::kCardOnly),
          "stage EDMA", err);
    check(copy.image.hbm_scal_buf && !copy.image.in_host_pool && copy.image.exec_dev_va &&
          copy.image.exec_dev_va % ed::kEdmaQmanAlignBytes == 0 &&
          copy.image.dyn_core_addr % ge::kEcbChunkBytes == 0, "invalid staged EDMA image");
    copy.chunks = ecb.static_chunks;
    copy.stride = ecb.eng_offset_chunks;
    copy.single = ecb.single_static;
    copy.slices = static_cast<uint16_t>(ecb.total_slices);
}

// Serial and concurrent samples use identical outer barriers and one host wait.
// Moving only the MME dispatch across the EDMA wait changes the dependency.
enum class Mode { CopyOnly, MmeOnly, Serial, Overlap };

Bytes step(Card& card, const Monitor& m, const Copy& copy,
           const ge::PreparedChain& chain, Mode mode) {
    return build_ccb(card, [&](Builder& ccb) {
        if (mode != Mode::MmeOnly) copy.dispatch(ccb);
        if (mode == Mode::Serial) m.wait(ccb, copy.slices);
        if (mode != Mode::CopyOnly) {
            std::string err;
            check(card.enqueue_chain(ccb, chain, &err), "enqueue MME", err);
        }
        if (mode == Mode::Overlap || mode == Mode::CopyOnly) m.wait(ccb, copy.slices);
    });
}

void upload(Card& card, uint64_t va, const Bytes& data) {
    std::string err;
    for (size_t off = 0; off < data.size();) {
        const size_t n = std::min<size_t>(card.scratch_bytes(), data.size() - off);
        std::memcpy(card.scratch_host_ptr(), data.data() + off, n);
        check(card.memcpy_h2d(va + off, card.scratch_dev_va(), n, nullptr, &err), "PDMA upload", err);
        off += n;
    }
}

Bytes download(Card& card, uint64_t va, size_t bytes) {
    Bytes data(bytes);
    std::string err;
    for (size_t off = 0; off < bytes;) {
        const size_t n = std::min<size_t>(card.scratch_bytes(), bytes - off);
        check(card.memcpy_d2h(card.scratch_dev_va(), va + off, n, nullptr, &err), "PDMA readback", err);
        std::memcpy(data.data() + off, card.scratch_host_ptr(), n);
        off += n;
    }
    return data;
}

void compare(const Bytes& actual, const Bytes& expected, const char* label) {
    check(actual.size() == expected.size(), "readback length mismatch");
    const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    if (mismatch.first != actual.end()) {
        std::fprintf(stderr, "%s exact=0 offset=%zu expected=%02x got=%02x\n", label,
                     size_t(mismatch.first - actual.begin()), unsigned(*mismatch.second),
                     unsigned(*mismatch.first));
        throw std::runtime_error("byte verification failed");
    }
}

// Nonzero xorshift data for the sweep. For GEMM each phase occupies a different
// positive, finite FP8 exponent range so stale bank contents change the result.
Bytes pattern(size_t n, uint32_t seed, uint8_t fp8_base = 0) {
    Bytes data(n);
    for (auto& b : data) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        b = static_cast<uint8_t>(fp8_base ? fp8_base + (seed & 7u) : 1u + seed % 255u);
    }
    return data;
}

struct Timing { double p50, minimum; };

template<class Packet, class Before>
Timing measure(Card& card, Packet packet, Before before_timed) {
    for (size_t i = 0; i < kWarm; ++i) run(card, packet(i));
    before_timed();
    std::array<double, kTimed> us{};
    for (size_t i = 0; i < kTimed; ++i) {
        const auto& bytes = packet(i + kWarm);
        const auto start = Clock::now();
        run(card, bytes);
        us[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(us.begin(), us.end());
    return {(us[kTimed / 2 - 1] + us[kTimed / 2]) / 2.0, us.front()};
}

struct Resources {
    Card& card;
    ge::HbmAlloc hbm{};
    std::array<Copy, kPhases> copies{};
    std::array<ge::PreparedChain, kTimed> chains{};
    explicit Resources(Card& c) : card(c) {}
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    ~Resources() {
        for (auto& chain : chains) card.free_prepared_chain(chain);
        for (auto& copy : copies) card.free_prepared_launch(copy.image);
        if (hbm.valid()) card.free_hbm(hbm);
    }
};

void scaling(Resources& res, const Monitor& m, const ed::SramRingLayout& layout) {
    auto& card = res.card;
    const auto src = pattern(kWindow, 0xa5c35a3cu);
    const Bytes zeros(kWindow, 0);
    upload(card, res.hbm.dev_va, src);
    auto& copy = res.copies[0];
    for (uint32_t engines : {1u, 2u, 4u, 5u}) {
        prepare_copy(card, m, layout, res.hbm.dev_va, 0, engines, copy);
        const auto ccb = step(card, m, copy, res.chains[0], Mode::CopyOnly);
        upload(card, layout.bank_a_addr, zeros);
        run(card, ccb);
        compare(download(card, layout.bank_a_addr, kWindow), src, "EDMA sweep");
        const auto t = measure(card, [&](size_t) -> const Bytes& { return ccb; },
                               [&] { upload(card, layout.bank_a_addr, zeros); });
        if (t.p50 < 1.0) {
            std::fprintf(stderr, "engines=%u p50_us=%.6f below 1 us\n", engines, t.p50);
            throw std::runtime_error("implausible EDMA time");
        }
        compare(download(card, layout.bank_a_addr, kWindow), src, "EDMA timed");
        std::printf("engines=%u bytes=%zu p50_us=%.3f min_us=%.3f gbps=%.3f exact=1\n",
                    engines, kWindow, t.p50, t.minimum, kWindow / (1000.0 * t.p50));
        card.free_prepared_launch(copy.image);
    }
}

void prepare_mme(Resources& res, const ed::SramRingLayout& layout, uint64_t a, uint64_t c) {
    ge::MmeShapeKey key{};
    key.m = kM;
    key.k = kK;
    key.n = kN;
    key.dtype = ge::MmeDType::FP8_143;
    key.out_dtype = ge::MmeDType::BF16;
    key.trans_a = 0u;
    key.trans_b = 1u;
    key.batch = 1u;
    ge::NativeMmeOptions opts{};
    opts.geometry = ge::MmeGeometry::Auto;
    opts.mem_a = ge::MmeMemorySpace::HBM;
    opts.mem_b = ge::MmeMemorySpace::SRAM;
    opts.mem_c = ge::MmeMemorySpace::HBM;
    opts.enable_sb_reuse = true;
    const auto result = ge::compile_gaudi2_mme_descriptor(key, opts);
    check(result.ok, "compile MME", result.error);
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before = ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.mme_tmpl = &result.tmpl;
    op.mme_addr_a = a;
    // One output per timed step allows full readback without PDMA in the timed loop.
    for (size_t i = 0; i < kTimed; ++i) {
        op.mme_addr_b = layout.bank_addr(i % 2);
        op.mme_addr_c = c + i * kC;
        std::string err;
        check(res.card.prepare_chain({op}, res.chains[i], {}, &err), "prepare MME chain", err);
        check(res.chains[i].has_mme() && !res.chains[i].has_tpc() &&
              res.chains[i].in_chain_sob_reset, "unexpected MME chain");
    }
}

void verify_reference(const Bytes& data) {
    // All inputs are strictly positive and small. Reject untouched, zero, negative
    // and nonfinite BF16 elements, even if a second launch would reproduce them.
    for (size_t i = 0; i < data.size(); i += 2) {
        const unsigned bits = data[i] | (unsigned(data[i + 1]) << 8);
        check(bits > 0 && bits < 0x7f80u, "invalid serial BF16 output");
    }
    for (size_t i = 1; i < kTimed; ++i) {
        const auto* out = data.data() + i * kC;
        if (i < kPhases) {
            for (size_t j = 0; j < i; ++j)
                check(std::memcmp(out, data.data() + j * kC, kC) != 0, "indistinguishable weight phases");
        } else {
            check(std::memcmp(out, data.data() + (i % kPhases) * kC, kC) == 0,
                  "inconsistent repeated serial GEMM");
        }
    }
}

void overlap(Resources& res, const Monitor& m, const ed::SramRingLayout& layout) {
    auto& card = res.card;
    const uint64_t a = res.hbm.dev_va + kPhases * kWindow;
    const uint64_t c = a + kA;
    upload(card, a, pattern(kA, 0x195ae731u, 0x28));
    std::array<Bytes, kPhases> weights;
    std::array<Bytes, kPhases> copy_ccb;
    for (size_t p = 0; p < kPhases; ++p) {
        const uint64_t src = res.hbm.dev_va + p * kWindow;
        weights[p] = pattern(kWindow, 0x72ba43d1u + p, 0x20u + 8u * p);
        upload(card, src, weights[p]);
        prepare_copy(card, m, layout, src, p % 2, 5u, res.copies[p]);
        copy_ccb[p] = step(card, m, res.copies[p], res.chains[0], Mode::CopyOnly);
    }
    prepare_mme(res, layout, a, c);
    const Bytes clear_bank(kWindow, 0);
    auto clear_banks = [&] {
        upload(card, layout.bank_a_addr, clear_bank);
        upload(card, layout.bank_b_addr, clear_bank);
    };
    auto verify_banks = [&](size_t last) {
        for (const size_t p : {last % kPhases, (last - 1) % kPhases})
            compare(download(card, layout.bank_addr(p % 2), kWindow), weights[p],
                    p % 2 ? "bank_b" : "bank_a");
    };

    // Each call starts from known banks. No PDMA or CCB construction is timed.
    auto time_mode = [&](Mode mode) {
        clear_banks();
        if (mode == Mode::Overlap || mode == Mode::MmeOnly) run(card, copy_ccb[0]);
        if (mode == Mode::MmeOnly) run(card, copy_ccb[1]);
        std::array<Bytes, kTimed> commands;
        for (size_t i = 0; i < kTimed; ++i) {
            // Serial fills the bank it will consume. Overlap reads that bank
            // while filling its peer. The preceding CG wait retired both users.
            const size_t phase = (i + (mode == Mode::Overlap ? 1 : 0)) % kPhases;
            commands[i] = step(card, m, res.copies[phase], res.chains[i], mode);
        }
        const auto t = measure(card, [&](size_t i) -> const Bytes& { return commands[i % kTimed]; },
                               [&] {
            if (mode != Mode::CopyOnly) upload(card, c, Bytes(kTimed * kC, 0xff));
        });
        if (t.p50 < 1.0) {
            const char* name = mode == Mode::MmeOnly ? "mme_only" : mode == Mode::CopyOnly ?
                               "edma_only" : mode == Mode::Serial ? "serial" : "overlap";
            std::fprintf(stderr, "%s p50_us=%.6f below 1 us\n", name, t.p50);
            throw std::runtime_error("implausible median");
        }
        if (mode != Mode::MmeOnly)
            verify_banks(kWarm + kTimed - 1 + (mode == Mode::Overlap ? 1 : 0));
        return t.p50;
    };

    const double mme = time_mode(Mode::MmeOnly);
    const double dma = time_mode(Mode::CopyOnly);
    const double serial = time_mode(Mode::Serial);
    const auto reference = download(card, c, kTimed * kC);
    verify_reference(reference);
    const double concurrent = time_mode(Mode::Overlap);
    compare(download(card, c, kTimed * kC), reference, "overlap MME");
    const double gain = 100.0 * (serial - concurrent) / serial;
    std::printf("OVERLAP mme_only_us=%.3f edma_only_us=%.3f serial_us=%.3f overlap_us=%.3f "
                "gain_pct=%.3f edma_exact=1 mme_exact=1\n", mme, dma, serial, concurrent, gain);
    std::printf("FP8 256x4096x4096 to BF16, 16 MiB prefetch: overlap %s serial "
                "(median host submit through completion).\n",
                concurrent < serial ? "beat" : "did not beat");
}

void benchmark() {
    Card card;
    std::string err;
    check(card.open(kCard, &err), "open module 4", err);
    check(card.module_id() == kCard, "unexpected module");
    std::printf("ROT_SCAL_QUEUE=UNEXPOSED rot_completions=%u "
                "DirectScalCard exposes a completion count and barrier group, no ROT launch queue.\n",
                card.rot_completions());
    check(card.init_chain_sync(&err), "init chain sync", err);
    check(card.scratch_host_ptr() && card.scratch_dev_va() && card.scratch_bytes(), "no PDMA scratch");
    const auto align = card.compute_cmd_align();
    const uint64_t target = uint64_t(card.mme_completions()) + card.tpc_completions() +
                            card.edma_completions() + card.rot_completions() +
                            (card.compute_force_order() ? card.compute_force_order_inc() : 0u);
    check(card.edma_completions() >= 5 && card.edma_completions() <= 8 && card.mme_completions() &&
          card.compute_cg_index() <= 0xf && target <= 0x3fff && target == card.compute_barrier_target_all() &&
          align >= 4 && !(align & (align - 1)) && card.compute_sub_align(), "invalid compute topology");
    ed::SramRingLayout layout{};
    check(ed::build_sram_ring_layout(layout, card.sram_base_addr(), card.sram_size_bytes(),
                                     kWindow, ed::kSramGuardBottomBytes, &err), "SRAM layout", err);
    check(ed::verify_zero_sram_aliasing(layout, {}, &err), "SRAM range", err);
    const auto monitor = find_monitor(card);
    configure_monitor(card, monitor);
    Resources res(card);
    constexpr size_t bytes = kPhases * kWindow + kA + kTimed * kC;
    res.hbm = card.alloc_hbm(bytes, &err);
    check(res.hbm.valid() && res.hbm.bytes >= bytes && res.hbm.dev_va % 4096 == 0 &&
          res.hbm.dev_va <= UINT64_MAX - bytes, "HBM allocation or alignment", err);
    scaling(res, monitor, layout);
    overlap(res, monitor, layout);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && !(argc == 3 && std::strcmp(argv[1], "--card") == 0 &&
                       std::strcmp(argv[2], "4") == 0)) {
        std::fprintf(stderr, "Usage: %s [--card 4]\n", argv[0]);
        return 2;
    }
    try {
        benchmark();
        std::puts("DESK6_EDMA_OVERLAP_CARD_GATE2 PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DESK6_EDMA_OVERLAP_CARD_GATE2 FAIL: %s\n", e.what());
        return 1;
    }
}

