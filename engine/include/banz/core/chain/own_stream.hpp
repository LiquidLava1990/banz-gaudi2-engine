// A compute stream of the runner's own beside the engine's: one ring of commands on "compute1", every step packed into
// one submission, the host waiting once at its end on the stream's completion group. Holds two host staging buffers
// too. Knows engine groups, prepared launches and barriers, nothing of a model.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "banz/core/scal_abi.hpp"
#include "banz/core/scalar.hpp"
#include "banz/decode_trace.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_queue.hpp"

namespace banz::core::chain {

namespace own_stream_detail {

// The counter record as this stream has always read it (shorter than ScalHostFenceCounterInfoAbi): with library 1.24.2
// the guard or the value check fails and the group probe below finds the counter instead.
struct ShortFenceCounterInfo {
    uint64_t* ctr;
    uint32_t  sm;
    uint32_t  so_index;
    uint64_t  abi_tail_guard[8];
};
using FnShortFenceCounterInfo = int (*)(void*, ShortFenceCounterInfo*);

}  // namespace own_stream_detail

class OwnComputeStream {
public:
    ge::ScalApiTable     api{};
    void*                scal             = nullptr;
    void*                host_pool        = nullptr;
    void*                hbm_shared_pool  = nullptr;
    void*                stream           = nullptr;
    void*                scheduler_handle = nullptr;
    void*                cg               = nullptr;
    void*                ccb_buf          = nullptr;
    uint8_t*             ccb_host         = nullptr;
    uint32_t             ccb_size         = 1024u * 1024u;  // a whole step of commands
    uint32_t             ccb_pi           = 0u;
    uint32_t             sub_align        = 256u;
    uint32_t             cmd_align        = 256u;
    uint32_t             cg_index         = 0u;
    uint64_t             cg_target        = 0u;
    uint64_t             completed_cg_val = 0u;  // the last value seen done
    ge::NativeCompletion compute_completion{};
    uint32_t             sos_num    = 0u;
    uint16_t             all_target = 0u;  // completions a barrier waits for: all engines, matrix and core engines, each
    uint16_t             two_target = 0u;
    uint16_t             tpc_target = 0u;
    uint16_t             mme_target = 0u;
    uint8_t              stream_idx = 0u;
    bool                 ready      = false;
    bool                 poisoned   = false;  // a wait failed: nothing more is submitted
    bool                 quiet      = false;  // no lines about a start that failed, pools or a command build error

    // What the runner's own barrier checks found, for the runner to read.
    bool two_grp_ok     = false;
    bool smart_grp_ok   = false;
    bool no_soset_ok    = false;
    bool b2b_nofence_ok = false;
    bool edma_ready     = false;

    enum class BarrierMode : uint8_t { All4 = 0, TwoGrp = 1, SmartGrp = 2 };
    struct PendingBarrier {
        std::vector<const ge::PreparedLaunch*> ops;
        uint8_t                                eng_mask          = 0u;  // bit 0 matrix, bit 1 core, bit 2 copy engine
        bool                                   allow_b2b_nofence = false;
    };
    std::vector<PendingBarrier> staged_barriers;
    BarrierMode                 barrier_mode       = BarrierMode::All4;
    bool                        always_warm_icache = false;
    bool                        no_soset_churn     = false;
    bool                        b2b_no_fence       = false;
    bool                        raw_fence_spin     = false;
    uint32_t                    cur_priority       = 1u;

    void*    stage_buf[2]  = {nullptr, nullptr};
    uint8_t* stage_host[2] = {nullptr, nullptr};
    uint64_t stage_va[2]   = {0ULL, 0ULL};
    uint64_t stage_bytes   = 4ULL * 1024ULL * 1024ULL;

    ge::CommandStreamBuilder ccb;
    uint64_t                 last_base_tpc     = 0ULL;
    uint64_t                 last_base_mme     = 0ULL;
    uint64_t                 last_base_edma    = 0ULL;
    uint64_t                 last_tpc_isa      = 0ULL;
    uint32_t                 barriers_in_batch = 0u;
    uint32_t                 ops_in_batch      = 0u;

    OwnComputeStream()                                   = default;
    OwnComputeStream(const OwnComputeStream&)            = delete;
    OwnComputeStream& operator=(const OwnComputeStream&) = delete;
    ~OwnComputeStream() { close(); }

    void set_high_priority(bool high) noexcept {
        if (!ready || !api.scal_stream_set_priority || !stream) return;
        const uint32_t want = high ? 1u : 2u;
        if (want == cur_priority) return;
        auto fn_prio = reinterpret_cast<scal_abi::FnScalSetPrio>(api.scal_stream_set_priority);
        if (fn_prio(stream, want) == 0) cur_priority = want;
    }

    void close() noexcept {
        if (api.scal_free_buffer) {
            auto fn_free = reinterpret_cast<scal_abi::FnScalFreeBuf>(api.scal_free_buffer);
            for (void*& buf : stage_buf) {
                if (buf) fn_free(buf);
                buf = nullptr;
            }
            if (ccb_buf) fn_free(ccb_buf);
            ccb_buf = nullptr;
        }
        if (api.handle) ge::unload_scal_api(api);
        ready = false;
    }

    bool open(ge::DirectScalCard& card, std::string* err = nullptr) {
        if (!card.is_open() || card.scal_handle() == nullptr) {
            if (err != nullptr) *err = "compute1: primary card is not open";
            return false;
        }
        if (ready && !poisoned) return true;
        if (ready) close();
        scal_abi::ScalStrmInfoAbi si{};
        scal_abi::ScalCgInfoV3Abi ci{};
        if (!attach(card, si, ci)) {
            if (err != nullptr && err->empty()) *err = "compute1: failed to attach compute1 stream";
            close();
            return false;
        }
        bind_host_counter(ci);
        std::printf(
            "[SCAL] AsyncComputeStream compute1 ready: idx=%u ccb=%u KiB cg_idx=%u sos_num=%u fo=%d(+%u) tgt(all=%u "
            "two=%u tpc=%u mme=%u) direct_fence=%d\n",
            si.index, ccb_size / 1024u, cg_index, sos_num, int(ci.force_order), ci.force_order_inc_value, all_target,
            two_target, tpc_target, mme_target, int(compute_completion.counter != nullptr));
        return true;
    }

    bool init(ge::DirectScalCard& card) {
        scal_abi::ScalStrmInfoAbi si{};
        scal_abi::ScalCgInfoV3Abi ci{};
        if (!attach(card, si, ci)) return false;
        bind_host_counter(ci);
        std::printf(
            "[SCAL] AsyncComputeStream compute1 ready: idx=%u ccb=%u KiB cg_idx=%u sos_num=%u fo=%d(+%u) tgt(all=%u "
            "two=%u tpc=%u mme=%u) direct_fence=%d\n",
            si.index, ccb_size / 1024u, cg_index, sos_num, int(ci.force_order), ci.force_order_inc_value, all_target,
            two_target, tpc_target, mme_target, int(compute_completion.counter != nullptr));
        return true;
    }

    // Size, free bytes and controller core base of the card's shared pool (all 0 when it is not open).
    struct PoolSnapshot {
        uint64_t total      = 0ULL;
        uint64_t free_bytes = 0ULL;
        uint64_t core_base  = 0ULL;
    };

    PoolSnapshot hbm_shared_snapshot() const noexcept {
        scal_abi::ScalMemPoolInfoAbi pi{};
        if (!pool_info(hbm_shared_pool, pi)) return {};
        return {uint64_t(pi.totalSize), uint64_t(pi.freeSize), uint64_t(pi.core_base_address)};
    }

    void begin_batch() {
        staged_barriers.clear();
        staged_barriers.reserve(1400u);
        restart_ccb();
    }

    // Adds one launch to the commands, with a base address record when its engine's base moved.
    bool enqueue_op_raw(const ge::PreparedLaunch& pl, bool force_cold_icache = false) {
        uint16_t chunks = pl.static_chunks;
        if (pl.engine_group == ge::kScalGroupTpc) {
            const bool cold = force_cold_icache || (!always_warm_icache && (pl.tpc_kernel_va == 0ULL ||
                                                                            last_tpc_isa != pl.tpc_kernel_va));
            if (!cold && pl.warm_static_chunks != 0u) chunks = pl.warm_static_chunks;
            if (pl.tpc_kernel_va != 0ULL) last_tpc_isa = pl.tpc_kernel_va;
        }
        uint64_t& base = pl.engine_group == ge::kScalGroupTpc    ? last_base_tpc
                         : pl.engine_group == ge::kScalGroupEdma ? last_base_edma
                                                                 : last_base_mme;
        if (base != pl.exec_dev_va) {
            ccb.emit_update_recipe_base0(pl.exec_dev_va, &pl.engine_group, 1u);
            base = pl.exec_dev_va;
        }
        ccb.emit_dispatch_ecb_v3(pl.engine_group, pl.dyn_core_addr, chunks, pl.single_static, pl.single_dynamic,
                                 pl.eng_offset_chunks);
        ++ops_in_batch;
        return !ccb.has_error();
    }

    // One barrier with these launches behind it; missing ones are left out.
    bool enqueue_barrier_ops(const ge::PreparedLaunch* const* ops, size_t n) {
        PendingBarrier pb{};
        pb.ops.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!ops[i]) continue;
            pb.ops.push_back(ops[i]);
            pb.eng_mask |= (ops[i]->engine_group == ge::kScalGroupMme)    ? 1u
                           : (ops[i]->engine_group == ge::kScalGroupEdma) ? 4u
                                                                          : 2u;
        }
        if (!pb.ops.empty()) staged_barriers.push_back(std::move(pb));
        return true;
    }

    bool enqueue_barrier_group(const ge::PreparedLaunch* op0, const ge::PreparedLaunch* op1 = nullptr,
                               double /*timeout_ms*/ = 5000.0) {
        const ge::PreparedLaunch* arr[2] = {op0, op1};
        return enqueue_barrier_ops(arr, 2u);
    }

    // Packs the staged barriers. `safe_handoff`: the last barrier also waits for all engines, for a stream that follows.
    bool compile_staged_ccb(std::vector<uint8_t>& out_pkt, uint32_t& out_barriers, bool safe_handoff = false) {
        restart_ccb();
        const size_t nb         = staged_barriers.size();
        const bool   alloc_rel  = !(no_soset_churn && no_soset_ok);
        bool         first_core = true;  // the first core launch of a packet starts with a cold instruction cache
        for (size_t i = 0; i < nb; ++i) {
            const BarrierGate gate = gate_of(i, nb, safe_handoff);
            // Barriers are always fenced: back to back without a fence raced on the card (measured), so b2b_no_fence
            // is read and not used.
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index), gate.target, gate.groups, gate.count,
                                      /*alloc=*/alloc_rel, /*rel=*/alloc_rel, /*wd=*/1u, /*b2b_no_fence=*/false);
            for (const auto* op : staged_barriers[i].ops) {
                const bool cold_now = first_core && (op->engine_group == ge::kScalGroupTpc);
                if (!enqueue_op_raw(*op, cold_now)) return false;
                if (cold_now) first_core = false;
            }
            ccb.emit_dispatch_barrier(gate.groups, gate.count);
            ++barriers_in_batch;
        }
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (!quiet) std::fprintf(stderr, "[ERROR] AsyncComputeStream CCB build error\n");
            return false;
        }
        out_pkt      = ccb.bytes();
        out_barriers = barriers_in_batch;
        staged_barriers.clear();
        barriers_in_batch = 0u;
        ops_in_batch      = 0u;
        return out_pkt.size() <= (ccb_size - sub_align);
    }

    // Submits without waiting; `out_cg_target` is the value to wait for. Without `allow_inflight` everything before it
    // must be done.
    bool submit_prebuilt_async(const std::vector<uint8_t>& pkt, uint32_t n_barriers, uint64_t* out_cg_target = nullptr,
                               bool allow_inflight = false) {
        BANZ_TRACE_SPAN("submit", pkt.size(), n_barriers);
        if (poisoned) {
            std::fprintf(stderr, "[ERROR] compute1 stream is poisoned after CG timeout (restart runner)\n");
            return false;
        }
        if (n_barriers == 0u || pkt.empty()) {
            if (out_cg_target) *out_cg_target = cg_target;
            return true;
        }
        if (pkt.size() > ccb_size - sub_align) {
            std::fprintf(stderr, "[ERROR] CCB packet %zu exceeds ring %u\n", pkt.size(), ccb_size);
            return false;
        }
        if (!allow_inflight && completed_cg_val < cg_target && !all_before_done(pkt.size(), n_barriers)) return false;
        const int rc = ge::submit_native_ring(ccb_host, ccb_size, sub_align, ccb_pi, pkt.data(),
                                              static_cast<uint32_t>(pkt.size()), [&](uint32_t next) {
                                                  return reinterpret_cast<scal_abi::FnScalSubmit>(
                                                      api.scal_stream_submit)(stream, next, sub_align);
                                              });
        if (rc != 0) {
            poisoned = true;
            std::fprintf(stderr, "[ERROR] compute1 scal_stream_submit rc=%d\n", rc);
            return false;
        }
        cg_target += n_barriers;
        if (out_cg_target) *out_cg_target = cg_target;
        return true;
    }

    bool wait_cg(uint64_t target, double timeout_ms = 5000.0) {
        BANZ_TRACE_SPAN("wait", target);
        if (poisoned) return false;
        if (target == 0ULL) return true;
        if (compute_completion.counter) {
            const ge::WaitResult status = wait_on_counter(target, timeout_ms);
            if (status == ge::WaitResult::Complete) return true;
            if (status == ge::WaitResult::Failed) {
                poisoned = true;
                std::fprintf(stderr, "[ERROR] compute1 wait failed target=%llu submitted=%llu\n",
                             (unsigned long long)target, (unsigned long long)cg_target);
                return false;
            }
        }
        return raw_fence_spin && api.scal_completion_group_wait ? wait_in_library(target, timeout_ms)
                                                                : wait_by_asking(target, timeout_ms);
    }

    bool submit_prebuilt_and_wait(const std::vector<uint8_t>& pkt, uint32_t n_barriers, double timeout_ms = 5000.0) {
        uint64_t tgt = 0ULL;
        if (!submit_prebuilt_async(pkt, n_barriers, &tgt, /*allow_inflight=*/false)) return false;
        if (n_barriers == 0u || pkt.empty()) return true;
        return wait_cg(tgt, timeout_ms);
    }

    bool flush_and_wait(double timeout_ms = 5000.0, uint32_t* out_bytes = nullptr, uint32_t* out_barriers = nullptr) {
        if (staged_barriers.empty()) return true;
        std::vector<uint8_t> pkt;
        uint32_t             nb = 0u;
        if (!compile_staged_ccb(pkt, nb, /*safe_handoff=*/true)) return false;
        if (out_bytes) *out_bytes = static_cast<uint32_t>(pkt.size());
        if (out_barriers) *out_barriers = nb;
        return submit_prebuilt_and_wait(pkt, nb, timeout_ms);
    }

protected:
    // Everything of a start but the counter: pools, staging buffers, ring, completion group, barrier targets.
    bool attach(ge::DirectScalCard& card, scal_abi::ScalStrmInfoAbi& si, scal_abi::ScalCgInfoV3Abi& ci) {
        std::string err;
        if (!ge::load_scal_api(api, &err)) return start_failed("load_scal_api: " + err);
        scal        = card.scal_handle();
        auto fn_get = reinterpret_cast<scal_abi::FnScalGetByName>(api.scal_get_pool_handle_by_name);
        if (fn_get(scal, "host_shared", &host_pool) != 0 || !host_pool) return false;
        (void)fn_get(scal, "hbm_shared", &hbm_shared_pool);
        if (!quiet) print_pools();
        open_stages();
        if (!open_ring(si)) return false;
        auto fn_cinfo = reinterpret_cast<scal_abi::FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
        if (fn_cinfo(cg, &ci) != 0) return false;
        cg_index           = ci.index_in_scheduler;
        cg_target          = ci.current_value;
        completed_cg_val   = ci.current_value;
        compute_completion = {};
        sos_num            = ci.sos_num;
        const uint32_t fo  = ci.force_order ? ci.force_order_inc_value : 0u;
        const uint32_t mme = card.mme_completions(), tpc = card.tpc_completions();
        all_target = static_cast<uint16_t>(mme + tpc + card.edma_completions() + card.rot_completions() + fo);
        two_target = static_cast<uint16_t>(mme + tpc + fo);
        tpc_target = static_cast<uint16_t>(tpc + fo);
        mme_target = static_cast<uint16_t>(mme + fo);
        ready      = true;
        return true;
    }

private:
    struct BarrierGate {
        const uint8_t* groups;
        uint8_t        count;
        uint16_t       target;
    };

    bool start_failed(const std::string& why) const {
        if (!quiet) std::fprintf(stderr, "[WARN] %s\n", ("AsyncComputeStream " + why).c_str());
        return false;
    }

    bool pool_info(void* pool, scal_abi::ScalMemPoolInfoAbi& pi) const noexcept {
        auto fn = reinterpret_cast<scal_abi::FnScalPoolInfo>(api.scal_pool_get_info);
        return fn && pool && fn(pool, &pi) == 0;
    }

    void print_pools() const {
        scal_abi::ScalMemPoolInfoAbi pi{};
        if (pool_info(host_pool, pi)) {
            std::printf("[SCAL] pool host_shared: total=%.1f MiB free=%.1f MiB\n", pi.totalSize / (1024.0 * 1024.0),
                        pi.freeSize / (1024.0 * 1024.0));
        }
        pi = {};
        if (pool_info(hbm_shared_pool, pi)) {
            std::printf("[SCAL] pool hbm_shared:  total=%.1f MiB free=%.1f MiB core=0x%08x dev=0x%llx\n",
                        pi.totalSize / (1024.0 * 1024.0), pi.freeSize / (1024.0 * 1024.0), pi.core_base_address,
                        (unsigned long long)pi.device_base_address);
        }
    }

    void open_stages() {
        auto fn_alloc = reinterpret_cast<scal_abi::FnScalAllocBuf>(api.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<scal_abi::FnScalBufInfo>(api.scal_buffer_get_info);
        for (int i = 0; i < 2; ++i) {
            scal_abi::ScalBufInfoAbi bi{};
            if (fn_alloc(host_pool, stage_bytes, &stage_buf[i]) != 0 || !stage_buf[i]) continue;
            if (fn_binfo(stage_buf[i], &bi) != 0 || !bi.host_address || !bi.device_address) continue;
            stage_host[i] = static_cast<uint8_t*>(bi.host_address);
            stage_va[i]   = bi.device_address;
        }
    }

    bool open_ring(scal_abi::ScalStrmInfoAbi& si) {
        auto fn_strm  = reinterpret_cast<scal_abi::FnScalGetByName>(api.scal_get_stream_handle_by_name);
        auto fn_cg    = reinterpret_cast<scal_abi::FnScalGetByName>(api.scal_get_completion_group_handle_by_name);
        auto fn_alloc = reinterpret_cast<scal_abi::FnScalAllocBuf>(api.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<scal_abi::FnScalBufInfo>(api.scal_buffer_get_info);
        auto fn_sccb  = reinterpret_cast<scal_abi::FnScalSetCcb>(api.scal_stream_set_commands_buffer);
        auto fn_sinfo = reinterpret_cast<scal_abi::FnScalStrmInfo>(api.scal_stream_get_info);
        if (fn_strm(scal, "compute1", &stream) != 0 || !stream) {
            return ring_failed("compute1 stream not found; async CCB disabled");
        }
        if (fn_cg(scal, "compute_completion_queue1", &cg) != 0 || !cg) {
            return ring_failed("compute_completion_queue1 not found; async CCB disabled");
        }
        if (fn_alloc(host_pool, ccb_size, &ccb_buf) != 0 || !ccb_buf) {
            return ring_failed("alloc 512 KiB CCB for compute1 failed");
        }
        scal_abi::ScalBufInfoAbi bi{};
        if (fn_binfo(ccb_buf, &bi) != 0 || !bi.host_address) return false;
        ccb_host = static_cast<uint8_t*>(bi.host_address);
        std::memset(ccb_host, 0, ccb_size);
        if (fn_sccb(stream, ccb_buf) != 0) return false;
        if (api.scal_stream_set_priority) {
            auto fn_prio = reinterpret_cast<scal_abi::FnScalSetPrio>(api.scal_stream_set_priority);
            if (fn_prio(stream, 1u) != 0) (void)fn_prio(stream, 2u);
        }
        if (fn_sinfo(stream, &si) != 0) return false;
        scheduler_handle = si.scheduler_handle;
        sub_align        = si.submission_alignment ? si.submission_alignment : 256u;
        cmd_align        = si.command_alignment ? si.command_alignment : 256u;
        ccb_pi           = si.current_pi;
        stream_idx       = static_cast<uint8_t>(si.index & 3u);
        return true;
    }

    bool ring_failed(const char* why) const {
        if (!quiet) std::fprintf(stderr, "[WARN] %s\n", why);
        return false;
    }

    // Finds the group's counter in host memory, so a wait reads one word instead of calling the library
    // (BANZ_DIRECT_CG_POLL=0 leaves it out).
    void bind_host_counter(const scal_abi::ScalCgInfoV3Abi& ci) {
        const char* on = std::getenv("BANZ_DIRECT_CG_POLL");
        if (on && std::strcmp(on, "0") == 0) return;
        auto fn_by_name = reinterpret_cast<scal_abi::FnScalGetByName>(api.scal_get_host_fence_counter_handle_by_name);
        auto fn_info    = reinterpret_cast<own_stream_detail::FnShortFenceCounterInfo>(api.scal_host_fence_counter_get_info);
        void* handle    = nullptr;
        if (fn_by_name && fn_info && fn_by_name(scal, "compute_completion_queue1", &handle) == 0 && handle != nullptr) {
            own_stream_detail::ShortFenceCounterInfo hfc{};
            constexpr uint64_t                       kCanary = 0x5A5A5A5AA5A5A5A5ULL;
            for (uint64_t& g : hfc.abi_tail_guard) g = kCanary;
            uint64_t seen = 0ULL;
            if (fn_info(handle, &hfc) == 0 && hfc.abi_tail_guard[0] == kCanary && hfc.abi_tail_guard[7] == kCanary &&
                ge::poll_host_fence_counter_acquire(hfc.ctr, seen) && seen == ci.current_value) {
                compute_completion.counter = hfc.ctr;
            }
        }
        if (!compute_completion.counter) compute_completion.counter = scal_abi::probe_scal_cg_counter_ptr(cg, ci);
    }

    void restart_ccb() {
        ccb.clear();
        ccb.set_command_alignment(cmd_align);
        last_base_tpc     = 0ULL;
        last_base_mme     = 0ULL;
        last_base_edma    = 0ULL;
        last_tpc_isa      = 0ULL;
        barriers_in_batch = 0u;
        ops_in_batch      = 0u;
    }

    // Which engines barrier `i` waits for and releases: all of them for the first, for the last before a handoff and
    // for copies; else the matrix and core engines, or (SmartGrp) only those of this barrier and the next.
    BarrierGate gate_of(size_t i, size_t nb, bool safe_handoff) const noexcept {
        static constexpr uint8_t kAll[4] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma,
                                            ge::kScalGroupRtr};
        static constexpr uint8_t kTwo[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
        const BarrierGate        all{kAll, 4u, all_target}, two{kTwo, 2u, two_target};
        const uint8_t            mask = staged_barriers[i].eng_mask;
        if (i == 0u || (safe_handoff && i + 1u == nb) || (mask & 4u) != 0u) return all;
        if (safe_handoff || barrier_mode == BarrierMode::TwoGrp) return two;
        if (barrier_mode != BarrierMode::SmartGrp) return all;
        const uint8_t next = (i + 1u < nb) ? staged_barriers[i + 1u].eng_mask : 3u;
        if ((next & 4u) != 0u) return all;
        const uint8_t both = (mask | next) & 3u;
        if (both == 1u) return {kTwo, 1u, mme_target};
        if (both == 2u) return {kTwo + 1, 1u, tpc_target};
        return two;
    }

    bool group_info(scal_abi::ScalCgInfoV3Abi& ci) const {
        auto fn = reinterpret_cast<scal_abi::FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
        return fn && fn(cg, &ci) == 0;
    }

    // Before a submission: everything submitted so far is done, by the counter or else by asking the library.
    bool all_before_done(size_t bytes, uint32_t n_barriers) {
        uint64_t cur = 0ULL;
        if (compute_completion.checks >= 2 && ge::poll_host_fence_counter_acquire(compute_completion.counter, cur) &&
            cur == cg_target) {
            completed_cg_val = cur;
            return true;
        }
        scal_abi::ScalCgInfoV3Abi ci{};
        if (!group_info(ci) || ci.current_value != cg_target) {
            poisoned = true;
            std::fprintf(stderr,
                         "[ERROR] compute1 pre-submit CG desync: cur=%llu target=%llu (n_bar=%u pkt=%zu ccb_pi=%u)\n",
                         (unsigned long long)ci.current_value, (unsigned long long)cg_target, n_barriers, bytes, ccb_pi);
            return false;
        }
        completed_cg_val = ci.current_value;
        return true;
    }

    static std::chrono::steady_clock::time_point deadline_in(double timeout_ms) {
        return std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
    }

    ge::WaitResult wait_on_counter(uint64_t target, double timeout_ms) {
        return ge::wait_native_compute(
            compute_completion, target, cg_target, completed_cg_val, deadline_in(timeout_ms),
            [&](uint64_t& value) {
                scal_abi::ScalCgInfoV3Abi ci{};
                if (!group_info(ci)) return false;
                value = ci.current_value;
                return true;
            },
            [] { scalar::cpu_relax(); });
    }

    bool wait_in_library(uint64_t target, double timeout_ms) {
        auto           fn_wait = reinterpret_cast<scal_abi::FnScalCgWait>(api.scal_completion_group_wait);
        const uint64_t t_us    = static_cast<uint64_t>(std::max(1000.0, timeout_ms * 1000.0));
        const int      rc      = fn_wait(cg, target, t_us);
        if (rc != 0) {
            poisoned = true;
            std::fprintf(stderr, "[ERROR] compute1 scal_completion_group_wait rc=%d target=%llu\n", rc,
                         (unsigned long long)target);
            return false;
        }
        completed_cg_val = std::max(completed_cg_val, target);
        return true;
    }

    bool wait_by_asking(uint64_t target, double timeout_ms) {
        const auto                deadline = deadline_in(timeout_ms);
        scal_abi::ScalCgInfoV3Abi ci{};
        uint64_t                  spins = 0;
        for (;;) {
            if (!group_info(ci) || ci.current_value > cg_target) {
                poisoned = true;
                return false;
            }
            if (ci.current_value >= target) {
                completed_cg_val = std::max(completed_cg_val, ci.current_value);
                return true;
            }
            scalar::cpu_relax();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                poisoned = true;
                std::fprintf(stderr, "[ERROR] compute1 CG timeout: cur=%llu target=%llu (ccb_pi=%u)\n",
                             (unsigned long long)ci.current_value, (unsigned long long)target, ccb_pi);
                return false;
            }
        }
    }
};

}  // namespace banz::core::chain
