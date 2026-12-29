// SPDX-License-Identifier: Apache-2.0
// Exclusive compute0 owner. Each observation covers exactly one submit and CG wait.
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
#include <cstdlib>
#include <deque>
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

constexpr uint32_t kM = 256, kK = 4096, kN = 4096;
constexpr size_t kWindow = 16u * 1024 * 1024, kA = kM * kK, kC = kM * kN * 2u;
constexpr size_t kWarm = 10, kTimed = 40, kLayers = 16, kSlots = 4;
static_assert(kK * kN == kWindow && kLayers % kSlots == 0 && kTimed % 2 == 0);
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

// Two EDMA ready counters and one chain-owned release counter. Only one
// monitor is armed at a time, so all three may credit the same compute0 fence.
using Sync = std::array<Monitor, 3>;
Sync find_monitors(Card& card) {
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
    Sync sync{};
    const uint16_t sobs[] = {ids.edma_done_sob_bank_a, ids.edma_done_sob_bank_b, chain.mme_sobs[0]};
    const auto owns = [](const auto& slots, uint16_t id) {
        return std::find(std::begin(slots), std::end(slots), id) != std::end(slots);
    };
    for (size_t i = 0; i < sync.size(); ++i) {
        const auto sob = sobs[i];
        check(!owns(chain.tpc_sobs, sob) && (i == 2 || !owns(chain.mme_sobs, sob)) &&
              !owns(chain.mon_tpc, dma_mon[i]) && !owns(chain.mon_mme, dma_mon[i]) &&
              sob >= so.baseIdx && sob < uint64_t(so.baseIdx) + so.size, "sync resource conflict");
        const uint64_t wr = sm + 4ULL * sob;
        check(static_cast<uint32_t>(wr) != card.tpc_sink_sob_lbw(), "SOB aliases sink");
        const auto reg = [&](uint64_t off) { return static_cast<uint32_t>(sm + off + 4ULL * dma_mon[i]); };
        sync[i] = {sob, wr, reg(ed::kG2SmMonPayAddrLOff), reg(ed::kG2SmMonPayAddrHOff),
                   reg(ed::kG2SmMonPayDataOff), reg(ed::kG2SmMonConfigOff), reg(ed::kG2SmMonArmOff),
                   core.dccm_message_queue_address};
    }
    return sync;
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
    check(!ccb.has_error() && !ccb.bytes().empty() && ccb.bytes().size() < 65536u && ccb.bytes().size() % 256 == 0 &&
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

template<class Reset>
Timing measure(Card& card, const Bytes& ccb, Reset reset) {
    for (size_t i = 0; i < kWarm; ++i) run(card, ccb);
    reset();
    std::array<double, kTimed> us{};
    for (auto& t : us) {
        const auto start = Clock::now();
        run(card, ccb);
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        check(t > 0, "invalid timing");
    }
    std::sort(us.begin(), us.end());
    return {(us[kTimed / 2 - 1] + us[kTimed / 2]) / 2.0, us.front()};
}

using Layout = ed::SramRingLayout;
constexpr size_t kTraffic = kLayers * kWindow;
constexpr size_t kArena = kTraffic + kA + kLayers * kC;

struct Memory {
    Card& card;
    ge::HbmAlloc alloc{};
    uint64_t base{};
    explicit Memory(Card& c) : card(c) {}
    ~Memory() { if (alloc.valid()) card.free_hbm(alloc); }
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    void init() {
        std::string err;
        alloc = card.alloc_hbm(kArena + kWindow, &err);
        check(alloc.valid() && alloc.dev_va && alloc.bytes >= kArena + kWindow &&
              alloc.dev_va <= UINT64_MAX - (kArena + kWindow), "HBM arena", err);
        base = ed::align_up_u64(alloc.dev_va, kWindow);
    }
};

struct Program {
    ge::PreparedLaunch image{};
    ge::PreparedChain chain{};
    uint16_t offset{}, stride{};
    bool single{};
    uint8_t group{};
    void dispatch(Builder& ccb) const {
        if (group == ge::kScalGroupMme) {
            ccb.emit_update_recipe_base_pair(chain.mme_exec_dev_va, chain.mme_exec_dev_va, &group, 1u);
            ccb.emit_dispatch_ecb_v3(group, chain.mme_dyn_core_addr, offset, single, true, stride);
            return;
        }
        ccb.emit_update_recipe_base0(image.exec_dev_va, &group, 1u);
        ccb.emit_dispatch_ecb_v3(group, image.dyn_core_addr, offset, single, true, stride);
    }
};

// No program is recycled until all commands referring to it have retired.
struct Programs {
    Card& card;
    std::deque<Program> list;
    explicit Programs(Card& c) : card(c) {}
    Programs(const Programs&) = delete;
    Programs& operator=(const Programs&) = delete;
    ~Programs() {
        for (auto& p : list) {
            if (p.group == ge::kScalGroupMme) card.free_prepared_chain(p.chain);
            else card.free_prepared_launch(p.image);
        }
    }
    const Program& stage(const Bytes& bytes, uint8_t group, uint16_t offset, uint16_t stride, bool single) {
        auto& p = list.emplace_back();
        std::string err;
        p.group = group;
        check(offset != 0, "missing static ECB offset");
        if (group == ge::kScalGroupMme) {
            check(card.stage_hbm_mme_chain_image(bytes, p.chain, &err) && p.chain.has_mme() &&
                  p.chain.mme_dyn_core_addr % ge::kEcbChunkBytes == 0, "stage MME ECB", err);
        } else {
            check(card.prepare_card_image("desk6 ceiling", bytes, group, p.image, &err,
                                                banz::core::ProgramHome::kCardOnly), "stage ECB", err);
            check(p.image.hbm_scal_buf && !p.image.in_host_pool && p.image.exec_dev_va &&
                  p.image.exec_dev_va % ed::kEdmaQmanAlignBytes == 0 &&
                  p.image.dyn_core_addr % ge::kEcbChunkBytes == 0, "ECB placement");
        }
        p.offset = offset;
        p.stride = stride;
        p.single = single;
        return p;
    }
};

using Slices = std::vector<ed::EdmaEngineSlice>;
Slices split(uint64_t src, uint64_t dst, uint32_t engines) {
    ed::EdmaTransferSlices plan{};
    std::string err;
    check(ed::partition_5edma_linear_transfer_256(src, dst, kWindow, engines, plan, &err) &&
          plan.active_engines == engines, "linear split", err);
    return {plan.slices.begin(), plan.slices.begin() + engines};
}

// The normal helper re-splits each item across all engines. For explicit lane
// placement use its single-slice emitter, then the same ECB list and verifier.
// Only 8-byte WREG32s and the final 8-byte NOP are present in these streams.
ed::EdmaStaticEcbResult explicit_image(const Slices& plan, uint32_t total, uint64_t sink) {
    std::vector<Bytes> streams(total);
    std::vector<uint32_t> words;
    for (const auto& s : plan) {
        words.clear();
        check(s.engine_id < 5 && ed::emit_edma_linear_qman_words(s, sink, ed::kEdmaSobAtomicNoop, words),
              "linear descriptor");
        auto& stream = streams[s.engine_id];
        const auto* p = reinterpret_cast<const uint8_t*>(words.data());
        stream.insert(stream.end(), p, p + words.size() * sizeof(uint32_t));
    }
    for (auto& stream : streams) ge::append_qman_nop(stream, !stream.empty(), true, true);
    ge::EngineEcbBuilder dyn;
    dyn.begin(true);
    dyn.emit_nop(true, false);
    dyn.finish_256();
    check(!dyn.has_error() && dyn.size() == ge::kEcbChunkBytes, "dynamic ECB");
    ed::EdmaStaticEcbResult out{};
    out.image = dyn.bytes();
    out.stat_off = ge::kEcbChunkBytes;
    auto make_static = [&](bool write) {
        ge::EngineEcbBuilder stat;
        stat.begin(true);
        for (uint32_t e = 0; e < total; ++e) {
            const auto& s = streams[e];
            for (size_t pos = 0; pos < s.size();) {
                const size_t len = std::min<size_t>(ed::kMaxStaticEdmaChunkBytes, s.size() - pos);
                check(len % 8 == 0 && out.image.size() <= UINT32_MAX - len, "ECB chunk");
                stat.emit_static_desc(e, 1u, static_cast<uint32_t>(out.image.size()), len, false);
                if (write) {
                    out.image.insert(out.image.end(), s.data() + pos, s.data() + pos + len);
                    out.image.resize(ed::align_up_u64(out.image.size(), 64));
                }
                pos += len;
            }
        }
        stat.finish_256();
        check(!stat.has_error(), "static ECB too large");
        return stat;
    };
    const auto probe = make_static(false);
    out.image.resize(out.stat_off + probe.size());
    const auto stat = make_static(true);
    check(stat.size() == probe.size(), "ECB layout changed");
    std::memcpy(out.image.data() + out.stat_off, stat.bytes().data(), stat.size());
    out.image.resize(ed::align_up_u64(out.image.size(), ed::kEdmaQmanAlignBytes));
    out.static_chunks = 1;
    out.single_static = stat.chunk_count() == 1;
    out.total_engines = total;
    out.active_engines = 5;
    out.total_slices = static_cast<uint32_t>(plan.size());
    out.total_bytes = kWindow;
    return out;
}

const Program& dma(Programs& pool, const Monitor& m, const Slices& plan, bool signal, bool custom = false) {
    check(!plan.empty(), "empty DMA plan");
    const auto total = pool.card.edma_completions();
    ed::EdmaStaticEcbResult image{};
    if (custom) {
        check(!signal, "large stripe lists require no-increment completion");
        image = explicit_image(plan, total, m.wr_comp_sob_addr);
    } else {
        ed::PrefetchPayloadItem item{};
        item.hbm_src_va = plan.front().hbm_src_va;
        item.sram_va = plan.front().sram_dst_va;
        item.bytes = kWindow;
        std::string err;
        const auto mode = signal ? ed::EdmaQmanSyncMode::MonotonicSobMon : ed::EdmaQmanSyncMode::OuterBarrierSink;
        check(ed::build_static_qman_5edma_ecb_image({item}, plan.size(), total, m.wr_comp_sob_addr,
                                                   mode, nullptr, image, &err), "EDMA build", err);
    }
    const auto audit = ed::verify_static_qman_5edma_ecb_image(image);
    check(audit.ok && audit.total_bytes == kWindow && audit.transfers.size() == plan.size() &&
          image.dyn_off == 0 && image.total_slices == plan.size(), "EDMA packet audit", audit.error);
    size_t offset = 0;
    for (const auto& s : plan) {
        check(s.byte_offset == offset && s.bytes && s.bytes <= kWindow - offset &&
              s.hbm_src_va % 256 == 0 && s.sram_dst_va % 256 == 0, "logical coverage");
        offset += s.bytes;
    }
    size_t j = 0;
    for (uint32_t e = 0; e < total; ++e) {
        for (const auto& s : plan) {
            if (s.engine_id != e) continue;
            const auto& t = audit.transfers.at(j++);
            check(t.engine_id == e && t.src_va == s.hbm_src_va && t.dst_va == s.sram_dst_va &&
                  t.bytes == s.bytes && t.wr_comp_addr == m.wr_comp_sob_addr &&
                  t.wr_comp_wdata == (signal ? ed::kDefaultSobIncOne : ed::kEdmaSobAtomicNoop),
                  "EDMA wire plan mismatch");
        }
    }
    check(j == plan.size() && offset == kWindow, "missing stripe");
    return pool.stage(image.image, ge::kScalGroupEdma, image.static_chunks,
                      image.eng_offset_chunks, image.single_static);
}

void stats(const char* sweep, const char* mode, uint32_t engines, size_t n, Timing t) {
    std::printf("SWEEP=%s mode=%s engines=%u bursts=%zu bytes=%zu p50_us=%.3f min_us=%.3f "
                "us_per_burst=%.3f gbps=%.3f edma_exact=1", sweep, mode, engines,
                n, n * kWindow, t.p50, t.minimum, t.p50 / n, n * kWindow / (1000.0 * t.p50));
}

enum class Policy { Tail, Each, Two };
using Batch = std::array<const Program*, kLayers>;
Bytes schedule(Card& card, const Sync& sync, const Batch& batch, size_t n, Policy policy) {
    return build_ccb(card, [&](Builder& ccb) {
        for (size_t i = 0; i < n; ++i) {
            if (policy == Policy::Two && i >= 2) sync[i % 2].wait(ccb, 5);
            batch.at(i)->dispatch(ccb);
            if (policy == Policy::Each) sync[i % 2].wait(ccb, 5);
        }
        if (policy == Policy::Two) {
            check(n >= 2, "two-slot drain");
            sync[(n - 2) % 2].wait(ccb, 5);
            sync[(n - 1) % 2].wait(ccb, 5);
        }
    });
}

struct Bench {
    Card& card;
    const Layout& layout;
    const Sync& sync;
    uint64_t base;
    const Bytes zeros = Bytes(kWindow, 0);
    uint64_t bank(size_t i) const { return layout.bank_addr(i % 2); }
    uint64_t hbm(size_t i) const { return base + i * kWindow; }
    void clear() const { for (size_t i : {0u, 1u}) upload(card, bank(i), zeros); }
};

Bytes data_for(size_t i) { return pattern(kWindow, 0x734d9531u + 173u * i); }

void read_sweeps(const Bench& b) {
    for (size_t i = 0; i < kLayers; ++i) upload(b.card, b.hbm(i), data_for(i));
    auto test = [&](uint32_t engines, Policy policy) {
        Programs pool(b.card);
        Batch batch{};
        for (size_t i = 0; i < kLayers; ++i) {
            batch[i] = &dma(pool, b.sync[i % 2], split(b.hbm(i), b.bank(i), engines), policy != Policy::Tail);
        }
        // Retire each image separately once, before any later burst can mask a missed transfer.
        b.clear();
        for (size_t i = 0; i < kLayers; ++i) {
            run(b.card, build_ccb(b.card, [&](Builder& ccb) {
                batch[i]->dispatch(ccb);
                if (policy != Policy::Tail) b.sync[i % 2].wait(ccb, 5);
            }));
            compare(download(b.card, b.bank(i), kWindow), data_for(i), "prefetch replay");
        }
        const auto time = [&](size_t n) {
            const auto ccb = schedule(b.card, b.sync, batch, n, policy);
            const auto t = measure(b.card, ccb, [&] { b.clear(); });
            for (size_t i = n > 1 ? n - 2 : 0; i < n; ++i)
                compare(download(b.card, b.bank(i), kWindow), data_for(i), "timed read");
            return t;
        };
        Timing one{};
        if (policy == Policy::Tail) {
            one = time(1);
            stats("A", "tail", engines, 1, one);
            std::puts("");
        }
        const auto many = time(kLayers);
        if (policy == Policy::Tail) {
            const double slope = (many.p50 - one.p50) / (kLayers - 1);
            stats("A", "tail", engines, kLayers, many);
            std::printf(" fixed_host_us=%.3f slope_us=%.3f\n", one.p50 - slope, slope);
            if (engines != 5) return;
            stats("C", "hbm_to_sram", engines, kLayers, many);
            std::puts(" sample=A5");
        }
        stats("D", policy == Policy::Each ? "per_burst" : policy == Policy::Two ? "two_slot" : "tail",
              engines, kLayers, many);
        std::puts(policy == Policy::Tail ? " sample=A5" : "");
    };
    for (uint32_t n : {1u, 2u, 4u, 5u}) test(n, Policy::Tail);
    test(5, Policy::Each);
    test(5, Policy::Two);
}

// Keep engine address ranges disjoint even when the requested color exceeds
// the stripe width. The compact control has no extra lane pitch at all.
void coloring(const Bench& b) {
    constexpr size_t source_bytes = 9 * kWindow; // 4 * (16 + 16) + 16 MiB per bank
    static_assert(2 * source_bytes <= kArena);
    const auto source = pattern(2 * source_bytes, 0x53a211b7u);
    upload(b.card, b.base, source);
    for (size_t width : {0u, 256u, 1024u, 4096u, 65536u, 262144u, 1048576u}) {
        constexpr size_t pitches[] = {0, kWindow, kWindow + 256, kWindow + 4096,
                                      kWindow + 65536, kWindow + 1048576, 2 * kWindow};
        for (size_t pitch : pitches) {
            Programs pool(b.card);
            Batch batch{};
            std::array<Bytes, 2> expected{Bytes(kWindow), Bytes(kWindow)};
            size_t descriptors = 0;
            for (size_t slot = 0; slot < 2; ++slot) {
                auto plan = split(b.base, b.bank(slot), 5);
                if (width) {
                    plan.clear();
                    for (size_t off = 0; off < kWindow; off += width) {
                        const auto e = static_cast<uint8_t>((off / width) % 5);
                        plan.push_back({e, b.base + off, b.bank(slot) + off, off, width});
                    }
                }
                for (auto& s : plan) {
                    s.hbm_src_va += slot * source_bytes + pitch * s.engine_id;
                    const size_t off = s.hbm_src_va - b.base;
                    check(off <= (slot + 1) * source_bytes - s.bytes, "lane pitch beyond HBM");
                    std::memcpy(expected[slot].data() + s.byte_offset, source.data() + off, s.bytes);
                }
                descriptors = plan.size();
                batch[slot] = &dma(pool, b.sync[slot], plan, false, true);
            }
            for (size_t i = 2; i < kLayers; ++i) batch[i] = batch[i % 2];
            const auto ccb = schedule(b.card, b.sync, batch, kLayers, Policy::Tail);
            const auto t = measure(b.card, ccb, [&] { b.clear(); });
            for (size_t i : {0u, 1u}) compare(download(b.card, b.bank(i), kWindow), expected[i], "stripe");
            stats("B", width ? "striped" : "contiguous", 5, kLayers, t);
            std::printf(" chunk_bytes=%zu placement=%s color_stride=%zu lane_pitch=%zu descriptors=%zu\n",
                        width, pitch ? "pitched" : "compact", pitch ? pitch - kWindow : 0, pitch, descriptors);
        }
    }
}

void writes(const Bench& b, bool mixed) {
    Programs pool(b.card);
    Batch batch{};
    const Bytes a = data_for(31), z = data_for(32);
    upload(b.card, b.bank(0), a);
    upload(b.card, b.bank(1), z);
    // Mixed uses three inbound lanes and two outbound lanes. No cross-engine
    // data dependency: bank A is written only, bank B is read only.
    size_t inbound = 0;
    for (size_t i = 0; i < kLayers; ++i) {
        auto plan = split(b.bank(mixed ? 1 : i), b.hbm(i), 5);
        if (mixed) {
            inbound = plan[3].byte_offset;
            for (size_t e = 0; e < 3; ++e) {
                plan[e].hbm_src_va = b.hbm(i) + plan[e].byte_offset;
                plan[e].sram_dst_va = b.bank(0) + plan[e].byte_offset;
            }
        }
        batch[i] = &dma(pool, b.sync[i % 2], plan, false, mixed);
    }
    const auto reset = [&] {
        if (mixed) upload(b.card, b.bank(0), b.zeros);
        for (size_t i = 0; i < kLayers; ++i) {
            if (!mixed) upload(b.card, b.hbm(i), b.zeros);
            else {
                auto input = data_for(i);
                std::fill(input.begin() + inbound, input.end(), 0);
                upload(b.card, b.hbm(i), input);
            }
        }
    };
    reset();
    const auto ccb = schedule(b.card, b.sync, batch, kLayers, Policy::Tail);
    const auto t = measure(b.card, ccb, reset);
    for (size_t i = 0; i < kLayers; ++i) {
        auto expected = (mixed || i % 2) ? z : a;
        if (mixed) std::copy_n(data_for(i).begin(), inbound, expected.begin());
        compare(download(b.card, b.hbm(i), kWindow), expected, "outbound HBM");
    }
    auto last = mixed ? data_for(kLayers - 1) : a;
    if (mixed) std::fill(last.begin() + inbound, last.end(), 0);
    compare(download(b.card, b.bank(0), kWindow), last, "bank A");
    compare(download(b.card, b.bank(1), kWindow), z, "bank B");
    stats("C", mixed ? "bidirectional" : "sram_to_hbm", 5, kLayers, t);
    std::printf(" read_bytes=%zu write_bytes=%zu\n", inbound * kLayers, (kWindow - inbound) * kLayers);
}

Bytes weights(size_t i) {
    return pattern(kWindow, 0x72ba43d1u + 137u * i, static_cast<uint8_t>(0x18u + 4u * i));
}

ge::MmeDescriptorTemplate compile_mme(bool dual) {
    ge::MmeShapeKey key{};
    key.m = kM;
    key.k = kK;
    key.n = kN;
    key.dtype = ge::MmeDType::FP8_143;
    key.out_dtype = ge::MmeDType::BF16;
    key.trans_a = 0;
    key.trans_b = 1;
    key.batch = 1;
    ge::NativeMmeOptions opts{};
    opts.geometry = ge::MmeGeometry::Auto;
    opts.mem_a = ge::MmeMemorySpace::HBM;
    opts.mem_b = ge::MmeMemorySpace::SRAM;
    opts.mem_c = dual ? ge::MmeMemorySpace::SRAM : ge::MmeMemorySpace::HBM;
    opts.enable_sb_reuse = true;
    const auto r = ge::compile_gaudi2_mme_descriptor(key, opts);
    check(r.ok, "native MME", r.error);
    return r.tmpl;
}

void dual_stores(ge::MmeDescriptorTemplate& t, uint64_t sram, uint64_t hbm) {
    auto enable = [&](auto& d) {
        uint32_t cmd = ge::kMmeCommitAllMask;
        check(banz::enable_mme_dual_output(d.dwords, cmd, sram, hbm, false, true) &&
              cmd == ge::kMmeCommitAllMask && banz::is_mme_dual_output_valid(d.dwords, cmd, false),
              "dual output descriptor");
        d.delta_cout1 = d.delta_c;
    };
    t.cout1_addr_lo_idx = 0;
    enable(t);
    for (auto& d : t.descs) enable(d);
}

ge::ChainOpSpec mme_op(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t bank,
                       uint64_t output, uint64_t second = 0) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before = ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.mme_tmpl = &t;
    op.mme_addr_a = a;
    op.mme_addr_b = bank;
    op.mme_addr_c = output;
    op.mme_addr_cout1 = second;
    return op;
}

// Independent reference: PDMA loads each complete B, then one normal
// self-resetting PreparedChain executes without any concurrent EDMA.
Bytes reference(const Bench& b, uint64_t a, uint64_t c) {
    const auto t = compile_mme(false);
    upload(b.card, c, Bytes(kLayers * kC, 0xff));
    for (size_t i = 0; i < kLayers; ++i) {
        const auto w = weights(i);
        upload(b.card, b.hbm(i), w);
        upload(b.card, b.bank(i), w);
        struct Owner {
            Card& card;
            ge::PreparedChain chain{};
            ~Owner() { card.free_prepared_chain(chain); }
        } owner{b.card};
        std::string err;
        const auto op = mme_op(t, a, b.bank(i), c + i * kC);
        check(b.card.prepare_chain({op}, owner.chain, {}, &err) && owner.chain.has_mme() &&
              !owner.chain.has_tpc() && owner.chain.in_chain_sob_reset, "reference chain", err);
        run(b.card, build_ccb(b.card, [&](Builder& ccb) {
            check(b.card.enqueue_chain(ccb, owner.chain, &err), "reference enqueue", err);
        }));
    }
    auto ref = download(b.card, c, kLayers * kC);
    for (size_t i = 0; i < ref.size(); i += 2) {
        const unsigned bits = ref[i] | (unsigned(ref[i + 1]) << 8);
        check(bits > 0 && bits < 0x7f80u, "invalid reference BF16");
    }
    for (size_t i = 0; i < kLayers; ++i)
        for (size_t j = 0; j < i; ++j)
            check(std::memcmp(ref.data() + i * kC, ref.data() + j * kC, kC) != 0, "duplicate reference");
    return ref;
}

// Compile the same native op, but retain its release signal until compute0
// consumes it. A self-resetting chain could erase that signal before MON_ARM.
// No host-side reset or nested ALLOC_BARRIER is emitted between layers.
const Program& mme_program(Programs& pool, const Monitor& release, ge::ChainOpSpec op) {
    std::array<bool, 2> active{};
    for (const auto& d : op.mme_tmpl->descs) {
        check(d.engine_id < active.size(), "unexpected MME engine");
        active[d.engine_id] = true;
    }
    check(active[0] && active[1] && pool.card.chain_num_mme() == 2, "need two MME QMANs");
    op.flags = ge::kChainOpExplicitSobSlots;
    op.signal_sob_slot = 0;
    op.wait_sob_mask = 0;
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = false;
    opts.enable_mme_hw_autosignal = false; // EB + MSG_LONG, one per active QMAN
    ge::CompiledChainImages out{};
    std::string err;
    check(pool.card.compile_chain_images({op}, opts, out, &err), "compile release chain", err);
    check(out.mme_op_count == 1 && !out.in_chain_sob_reset && out.tpc_img.empty() &&
          out.used_sobs.size() == 1 && out.used_sobs[0] == release.sob && !out.mme_img.empty() &&
          out.mme_rw_qman_hbm_va == 0, "unexpected MME release binding");
    return pool.stage(out.mme_img, ge::kScalGroupMme, out.mme_stat_chunks,
                      out.mme_eng_off_chunks, out.mme_single_static);
}

void layers(const Bench& b, const Bytes& ref, uint64_t a, uint64_t c, bool dual) {
    Programs pool(b.card);
    const auto t = compile_mme(dual);
    Batch copy{}, mme{};
    const auto scratch = [&](size_t i) { return b.layout.hot_scratch_addr + (i % kSlots) * kC; };
    for (size_t i = 0; i < kLayers; ++i) {
        copy[i] = &dma(pool, b.sync[i % 2], split(b.hbm(i), b.bank(i), 5), true);
        auto tmpl = t;
        const auto out = c + i * kC;
        if (dual) dual_stores(tmpl, scratch(i), out);
        mme[i] = &mme_program(pool, b.sync[2], mme_op(tmpl, a, b.bank(i),
                                                     dual ? scratch(i) : out, dual ? out : 0));
    }
    const auto issue = [&](Builder& ccb, size_t i, bool concurrent) {
        const size_t next = (i + 1) % kLayers;
        copy[next]->dispatch(ccb);
        if (!concurrent) b.sync[next % 2].wait(ccb, 5);
        mme[i]->dispatch(ccb);
        if (concurrent) b.sync[next % 2].wait(ccb, 5);
        b.sync[2].wait(ccb, 2); // L is finished reading before L+2 can overwrite
    };
    const auto reset = [&] {
        b.clear();
        upload(b.card, b.bank(0), weights(0));
        upload(b.card, c, Bytes(kLayers * kC, 0xff));
        if (dual) upload(b.card, scratch(0), Bytes(kSlots * kC, 0xff));
    };
    const auto verify_slot = [&](size_t i) {
        compare(download(b.card, scratch(i), kC),
                Bytes(ref.begin() + i * kC, ref.begin() + (i + 1) * kC), "dual SRAM Cout0");
    };
    // Observe every ephemeral output before it is overwritten. The timed
    // cyclic CCB below has no intermediate host waits or verification copies.
    reset();
    for (size_t i = 0; i < kLayers; ++i) {
        run(b.card, build_ccb(b.card, [&](Builder& ccb) { issue(ccb, i, true); }));
        if (dual) verify_slot(i);
        const auto next = (i + 1) % kLayers;
        compare(download(b.card, b.bank(next), kWindow), weights(next), "layer replay");
    }
    compare(download(b.card, c, ref.size()), ref, "replay HBM output");
    auto test = [&](bool concurrent) {
        const auto ccb = build_ccb(b.card, [&](Builder& builder) {
            for (size_t i = 0; i < kLayers; ++i) issue(builder, i, concurrent);
        });
        reset();
        const auto result = measure(b.card, ccb, reset);
        compare(download(b.card, c, ref.size()), ref, "16-layer HBM output");
        if (dual) for (size_t i = kLayers - kSlots; i < kLayers; ++i) verify_slot(i);
        compare(download(b.card, b.bank(0), kWindow), weights(0), "cyclic layer zero");
        compare(download(b.card, b.bank(1), kWindow), weights(kLayers - 1), "last layer");
        return result;
    };
    const auto serial = test(false);
    const auto concurrent = test(true);
    stats("C", dual ? "dual" : "single", 5, kLayers, concurrent);
    std::printf(" layers=%zu serial_us=%.3f overlap_us=%.3f gain_pct=%.3f mme_exact=1 "
                "cout0=%s cout1=%s\n", kLayers, serial.p50, concurrent.p50,
                100.0 * (serial.p50 - concurrent.p50) / serial.p50, dual ? "SRAM" : "HBM",
                dual ? "HBM" : "off");
}

void benchmark(uint32_t module) {
    Card card;
    std::string err;
    check(card.open(module, &err), "open module", err);
    check(card.module_id() == module, "unexpected module");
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
    check(layout.hot_scratch_bytes >= kSlots * kC && layout.bank_a_addr % 256 == 0 &&
          layout.bank_b_addr % 256 == 0, "SRAM scratch capacity/alignment");
    const auto sync = find_monitors(card);
    for (const auto& m : sync) configure_monitor(card, m);
    Memory mem(card);
    mem.init();
    const Bench b{card, layout, sync, mem.base};
    std::printf("module=%u warm=%zu samples=%zu window_bytes=%zu layers=%zu\n", module, kWarm, kTimed,
                kWindow, kLayers);
    read_sweeps(b);
    coloring(b);
    writes(b, false);
    writes(b, true);
    const uint64_t a = b.base + kTraffic;
    const uint64_t c = a + kA;
    upload(card, a, pattern(kA, 0x195ae731u, 0x28));
    const auto ref = reference(b, a, c);
    layers(b, ref, a, c, false);
    layers(b, ref, a, c, true);
}
} // namespace

int main(int argc, char** argv) {
    try {
        uint32_t module = 4;
        if (argc != 1) {
            check(argc == 3 && std::strcmp(argv[1], "--module") == 0 &&
                  std::strlen(argv[2]) == 1 && argv[2][0] >= '4' && argv[2][0] <= '7',
                  "usage: desk6_ceiling [--module 4|5|6|7]");
            module = static_cast<uint32_t>(argv[2][0] - '0');
        }
        if (module == 6) {
            const char* release = std::getenv("BANZ_OWNER_RELEASE_CARD6");
            check(release && std::strcmp(release, "1") == 0, "module 6 needs BANZ_OWNER_RELEASE_CARD6=1");
        }
        benchmark(module);
        std::puts("DESK6_EDMA_CEILING_CARD_GATE2 PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "desk6_ceiling: %s\n", e.what());
        std::puts("DESK6_EDMA_CEILING_CARD_GATE2 FAIL");
        return 1;
    }
}
