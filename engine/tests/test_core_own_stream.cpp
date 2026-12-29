// The runner's own compute stream (core/chain/own_stream.hpp) against the two classes it replaces, taken from ed2572d
// without their start and stop: the command bytes of random steps, and submit and wait against a fake card library.
#include "banz/core/chain/own_stream.hpp"

#include <cstdio>
#include <random>

namespace old_one {
using namespace ::banz::core::scal_abi;
void cpu_relax_spin() {}
class AsyncComputeStream {
public:
    ge::ScalApiTable api{};
    void* scal = nullptr;
    void* host_pool = nullptr;
    void* hbm_shared_pool = nullptr;
    void* stream = nullptr;
    void* scheduler_handle = nullptr; // [Wave 17 Embedded Path A / audit P1-2] Exact compute1 scheduler identity
    void* cg = nullptr;
    void* ccb_buf = nullptr;
    uint8_t* ccb_host = nullptr;
    uint32_t ccb_size = 1024u * 1024u; // holds full 40L B=1..8 + DFlash2 steps!
    uint32_t ccb_pi = 0u;
    uint32_t sub_align = 256u;
    uint32_t cmd_align = 256u;
    uint32_t cg_index = 0u;
    uint64_t cg_target = 0u;
    uint64_t completed_cg_val = 0u; // [Wave 24 R4-08] Last confirmed CG value (skips redundant pre-submit fn_cinfo_pre!)
    ge::NativeCompletion compute_completion{};
    uint32_t sos_num = 0u;
    uint16_t all_target = 0u;
    uint16_t two_target = 0u;  // {MME, TPC} + fo
    uint16_t tpc_target = 0u;  // {TPC} + fo
    uint16_t mme_target = 0u;  // {MME} + fo
    uint8_t  stream_idx = 0u;
    bool     ready = false;
    bool     poisoned = false;
    bool     two_grp_ok = false;
    bool     smart_grp_ok = false;
    bool     no_soset_ok = false;
    bool     b2b_nofence_ok = false;
    bool     edma_ready = false;

    enum class BarrierMode : uint8_t { All4 = 0, TwoGrp = 1, SmartGrp = 2 };
    struct PendingBarrier {
        std::vector<const ge::PreparedLaunch*> ops;
        uint8_t eng_mask = 0u; // bit 0 = MME, bit 1 = TPC, bit 2 = EDMA
        bool    allow_b2b_nofence = false;
    };
    std::vector<PendingBarrier> staged_barriers;
    BarrierMode barrier_mode = BarrierMode::All4;
    bool always_warm_icache = false;
    bool no_soset_churn = false;
    bool b2b_no_fence = false;
    bool raw_fence_spin = false;
    uint32_t cur_priority = 1u;

    // Double-buffered 4 MiB host_shared staging buffers for high-speed weight upload
    void*    stage_buf[2]  = {nullptr, nullptr};
    uint8_t* stage_host[2] = {nullptr, nullptr};
    uint64_t stage_va[2]   = {0ULL, 0ULL};
    uint64_t stage_bytes   = 4ULL * 1024ULL * 1024ULL;

    // Dedicated host-shared PDMA TX batch stream info for fast multi-transfer H2D patching
    void*    pdma_tx_stream = nullptr;
    void*    pdma_tx_cg     = nullptr;

    // Active batch CCB builder
    ge::CommandStreamBuilder ccb;
    uint64_t last_base_tpc  = 0ULL;
    uint64_t last_base_mme  = 0ULL;
    uint64_t last_base_edma = 0ULL;
    uint64_t last_tpc_isa   = 0ULL;
    uint32_t barriers_in_batch = 0u;
    uint32_t ops_in_batch = 0u;


    void begin_batch() {
        ccb.clear();
        ccb.set_command_alignment(cmd_align);
        staged_barriers.clear();
        staged_barriers.reserve(1400u);
        last_base_tpc = 0ULL;
        last_base_mme = 0ULL;
        last_tpc_isa  = 0ULL;
        barriers_in_batch = 0u;
        ops_in_batch = 0u;
    }

    bool enqueue_op_raw(const ge::PreparedLaunch& pl, bool force_cold_icache = false) {
        uint16_t sc = pl.static_chunks;
        if (pl.engine_group == ge::kScalGroupTpc) {
            // [P6-33] Always invalidate TPC I-cache on first op of a compiled CCB after compute0 work!
            const bool cold = force_cold_icache ||
                              (!always_warm_icache &&
                               (pl.tpc_kernel_va == 0ULL || last_tpc_isa != pl.tpc_kernel_va));
            if (!cold && pl.warm_static_chunks != 0u) sc = pl.warm_static_chunks;
            if (last_base_tpc != pl.exec_dev_va) {
                ccb.emit_update_recipe_base0(pl.exec_dev_va, &pl.engine_group, 1u);
                last_base_tpc = pl.exec_dev_va;
            }
            if (pl.tpc_kernel_va != 0ULL) last_tpc_isa = pl.tpc_kernel_va;
        } else if (pl.engine_group == ge::kScalGroupEdma) {
            if (last_base_edma != pl.exec_dev_va) {
                ccb.emit_update_recipe_base0(pl.exec_dev_va, &pl.engine_group, 1u);
                last_base_edma = pl.exec_dev_va;
            }
        } else {
            if (last_base_mme != pl.exec_dev_va) {
                ccb.emit_update_recipe_base0(pl.exec_dev_va, &pl.engine_group, 1u);
                last_base_mme = pl.exec_dev_va;
            }
        }
        ccb.emit_dispatch_ecb_v3(pl.engine_group, pl.dyn_core_addr, sc,
                                 pl.single_static, pl.single_dynamic, pl.eng_offset_chunks);
        ++ops_in_batch;
        return !ccb.has_error();
    }

    bool enqueue_barrier_ops(const ge::PreparedLaunch* const* ops, size_t n) {
        PendingBarrier pb{};
        pb.ops.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!ops[i]) continue;
            pb.ops.push_back(ops[i]);
            pb.eng_mask |= (ops[i]->engine_group == ge::kScalGroupMme)  ? 1u :
                           (ops[i]->engine_group == ge::kScalGroupEdma) ? 4u : 2u;
        }
        if (pb.ops.empty()) return true;
        staged_barriers.push_back(std::move(pb));
        return true;
    }

    bool enqueue_barrier_group(const ge::PreparedLaunch* op0,
                               const ge::PreparedLaunch* op1 = nullptr,
                               double /*timeout_ms*/ = 5000.0) {
        const ge::PreparedLaunch* arr[2] = {op0, op1};
        return enqueue_barrier_ops(arr, 2u);
    }

    bool compile_staged_ccb(std::vector<uint8_t>& out_pkt, uint32_t& out_barriers,
                            bool safe_handoff = false) {
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        static constexpr uint8_t kTwoGrps[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
        static constexpr uint8_t kMmeGrp[1]  = {ge::kScalGroupMme};
        static constexpr uint8_t kTpcGrp[1]  = {ge::kScalGroupTpc};

        ccb.clear();
        ccb.set_command_alignment(cmd_align);
        last_base_tpc = 0ULL;
        last_base_mme = 0ULL;
        last_base_edma = 0ULL;
        last_tpc_isa  = 0ULL;
        barriers_in_batch = 0u;
        ops_in_batch = 0u;

        const size_t nb = staged_barriers.size();
        const bool alloc_rel = !(no_soset_churn && no_soset_ok);
        // [W17-TRIAGE-GIBBERISH P0] Unfenced ALLOC_BARRIER_V2(b2b_exec_with_no_fence=1) proved
        // RACE 3072/3072 & RACE 128/128 on Gaudi 2 silicon (SILICON_BARRIER_AND_ECB_RECEIPT.md:125).
        // Unconditionally force fenced compute barriers!
        (void)b2b_no_fence;
        (void)b2b_nofence_ok;
        constexpr bool use_b2b = false;
        bool first_tpc_op    = true;
        for (size_t i = 0; i < nb; ++i) {
            const auto& pb = staged_barriers[i];
            const uint8_t* grps = kAllGrps;
            uint8_t ngrps = 4u;
            uint16_t tgt = all_target;
            // [P6-33 / P7 P0-3] Force kAllGrps on barrier 0 and (on safe cross-stream handoff) trailing barrier!
            if (i == 0u || (safe_handoff && (i + 1u == nb)) || (pb.eng_mask & 4u) != 0u) {
                grps = kAllGrps; ngrps = 4u; tgt = all_target;
            } else if (safe_handoff || barrier_mode == BarrierMode::TwoGrp) {
                grps = kTwoGrps; ngrps = 2u; tgt = two_target;
            } else if (barrier_mode == BarrierMode::SmartGrp) {
                // Exact hardware handoff: gate union of engines in barrier i AND barrier i+1!
                const uint8_t next_m = (i + 1u < nb) ? staged_barriers[i + 1u].eng_mask : 3u;
                const uint8_t u = (pb.eng_mask | next_m) & 3u;
                if ((next_m & 4u) != 0u) { grps = kAllGrps; ngrps = 4u; tgt = all_target; }
                else if (u == 1u) { grps = kMmeGrp; ngrps = 1u; tgt = mme_target; }
                else if (u == 2u) { grps = kTpcGrp; ngrps = 1u; tgt = tpc_target; }
                else              { grps = kTwoGrps; ngrps = 2u; tgt = two_target; }
            }
            const bool b2b = use_b2b && (i > 0u) && (i + 1u < nb);
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index), tgt,
                                      grps, ngrps, /*alloc=*/alloc_rel, /*rel=*/alloc_rel,
                                      /*wd=*/1u, /*b2b_no_fence=*/b2b);
            for (const auto* op : pb.ops) {
                const bool cold_now = first_tpc_op && (op->engine_group == ge::kScalGroupTpc);
                if (!enqueue_op_raw(*op, cold_now)) return false;
                if (cold_now) first_tpc_op = false;
            }
            ccb.emit_dispatch_barrier(grps, ngrps);
            ++barriers_in_batch;
        }
        ccb.pad_to_256();
        if (ccb.has_error()) {
            std::fprintf(stderr, "[ERROR] AsyncComputeStream CCB build error\n");
            return false;
        }
        out_pkt = ccb.bytes();
        out_barriers = barriers_in_batch;
        staged_barriers.clear();
        barriers_in_batch = 0u;
        ops_in_batch = 0u;
        return out_pkt.size() <= (ccb_size - sub_align);
    }

    // [Wave 23 Stage 3B] Non-blocking submit + separate CG wait for depth-2 host-device overlap (`async_step_ring_v2`).
    bool submit_prebuilt_async(const std::vector<uint8_t>& pkt, uint32_t n_barriers,
                               uint64_t* out_cg_target = nullptr,
                               bool allow_inflight = false) {
        BANZ_TRACE_SPAN("submit",pkt.size(),n_barriers);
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
        if (!allow_inflight && completed_cg_val < cg_target) {
            // [Wave 24 R4-08] Fast-path 5 ns host_fence_counter check before falling back to SCAL get_infoV3!
            uint64_t cur_pre = 0ULL;
            if (compute_completion.checks >= 2 && ge::poll_host_fence_counter_acquire(compute_completion.counter, cur_pre) &&
                cur_pre == cg_target) {
                completed_cg_val = cur_pre;
            } else {
                auto fn_cinfo_pre = reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
                ScalCgInfoV3Abi pre_ci{};
                if (!fn_cinfo_pre || fn_cinfo_pre(cg, &pre_ci) != 0 || pre_ci.current_value != cg_target) {
                    poisoned = true;
                    std::fprintf(stderr,
                                 "[ERROR] compute1 pre-submit CG desync: cur=%llu target=%llu (n_bar=%u pkt=%zu ccb_pi=%u)\n",
                                 (unsigned long long)pre_ci.current_value, (unsigned long long)cg_target,
                                 n_barriers, pkt.size(), ccb_pi);
                    return false;
                }
                completed_cg_val = pre_ci.current_value;
            }
        }
        if (pkt.size() > ccb_size) return false;
        const int rc = ge::submit_native_ring(ccb_host, ccb_size, sub_align, ccb_pi,
            pkt.data(), static_cast<uint32_t>(pkt.size()), [&](uint32_t next) {
                return reinterpret_cast<FnScalSubmit>(api.scal_stream_submit)(stream, next, sub_align);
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
        BANZ_TRACE_SPAN("wait",target);
        if (poisoned) return false;
        if (target == 0ULL) return true;
        if (compute_completion.counter) {
            auto fn_cinfo = reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
            const auto deadline = std::chrono::steady_clock::now() +
                std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
            ScalCgInfoV3Abi ci{};
            auto status = ge::wait_native_compute(compute_completion, target, cg_target,
                completed_cg_val, deadline, [&](uint64_t& value) {
                    if (!fn_cinfo || fn_cinfo(cg, &ci) != 0) return false;
                    value = ci.current_value;
                    return true;
                }, [] { cpu_relax_spin(); });
            if (status == ge::WaitResult::Complete) return true;
            if (status == ge::WaitResult::Failed) {
                poisoned = true;
                std::fprintf(stderr, "[ERROR] compute1 wait failed target=%llu submitted=%llu\n",
                             (unsigned long long)target, (unsigned long long)cg_target);
                return false;
            }
        }
        auto fn_cinfo = reinterpret_cast<FnScalCgInfoV3>(api.scal_completion_group_get_infoV3);
        if (raw_fence_spin && api.scal_completion_group_wait) {
            auto fn_wait = reinterpret_cast<FnScalCgWait>(api.scal_completion_group_wait);
            const uint64_t t_us = static_cast<uint64_t>(std::max(1000.0, timeout_ms * 1000.0));
            const int wrc = fn_wait(cg, target, t_us);
            if (wrc != 0) {
                poisoned = true;
                std::fprintf(stderr, "[ERROR] compute1 scal_completion_group_wait rc=%d target=%llu\n",
                             wrc, (unsigned long long)target);
                return false;
            }
            completed_cg_val = std::max(completed_cg_val, target);
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(timeout_ms * 1000.0));
        ScalCgInfoV3Abi ci{};
        uint64_t spins = 0;
        for (;;) {
            if (!fn_cinfo || fn_cinfo(cg, &ci) != 0 || ci.current_value > cg_target) {
                poisoned = true;
                return false;
            }
            if (ci.current_value >= target) {
                completed_cg_val = std::max(completed_cg_val, ci.current_value);
                return true;
            }
            cpu_relax_spin();
            if ((++spins & 0xFFFu) == 0u && std::chrono::steady_clock::now() >= deadline) {
                poisoned = true;
                std::fprintf(stderr, "[ERROR] compute1 CG timeout: cur=%llu target=%llu (ccb_pi=%u)\n",
                             (unsigned long long)ci.current_value, (unsigned long long)target, ccb_pi);
                return false;
            }
        }
    }

    bool submit_prebuilt_and_wait(const std::vector<uint8_t>& pkt, uint32_t n_barriers,
                                  double timeout_ms = 5000.0) {
        uint64_t tgt = 0ULL;
        if (!submit_prebuilt_async(pkt, n_barriers, &tgt, /*allow_inflight=*/false)) return false;
        if (n_barriers == 0u || pkt.empty()) return true;
        return wait_cg(tgt, timeout_ms);
    }

    bool flush_and_wait(double timeout_ms = 5000.0, uint32_t* out_bytes = nullptr,
                        uint32_t* out_barriers = nullptr) {
        if (staged_barriers.empty()) return true;
        std::vector<uint8_t> pkt;
        uint32_t nb = 0u;
        if (!compile_staged_ccb(pkt, nb, /*safe_handoff=*/true)) return false;
        if (out_bytes) *out_bytes = static_cast<uint32_t>(pkt.size());
        if (out_barriers) *out_barriers = nb;
        return submit_prebuilt_and_wait(pkt, nb, timeout_ms);
    }
};
}  // namespace old_one
namespace old_tp {
using namespace ::banz::core::scal_abi;
class AsyncComputeStream {
public:
    ge::ScalApiTable api{};
    FnScalSubmit   fn_submit = nullptr;
    FnScalCgInfoV3 fn_cinfo  = nullptr;
    void* scal = nullptr;
    void* host_pool = nullptr;
    void* hbm_shared_pool = nullptr;
    void* stream = nullptr;
    void* cg = nullptr;
    void* ccb_buf = nullptr;
    uint8_t* ccb_host = nullptr;
    uint32_t ccb_size = 1024u * 1024u;
    uint32_t ccb_pi = 0u;
    uint32_t sub_align = 256u;
    uint32_t cmd_align = 256u;
    uint32_t cg_index = 0u;
    uint64_t cg_target = 0u;
    uint16_t all_target = 0u;
    uint16_t two_target = 0u;
    bool     ready = false;
    bool     poisoned = false;
    bool     two_grp_ok = false;
    bool     always_warm_icache = true;
    uint32_t cur_priority = 1u;

    void*    stage_buf[2]  = {nullptr, nullptr};
    uint8_t* stage_host[2] = {nullptr, nullptr};
    uint64_t stage_va[2]   = {0ULL, 0ULL};
    uint64_t stage_bytes   = 4ULL * 1024ULL * 1024ULL;

    struct PendingBarrier {
        std::vector<const ge::PreparedLaunch*> ops;
        uint8_t eng_mask = 0u;
    };
    std::vector<PendingBarrier> staged_barriers;
    ge::CommandStreamBuilder ccb;
    uint64_t last_base_tpc = 0ULL;
    uint64_t last_base_mme = 0ULL;
    uint64_t last_tpc_isa  = 0ULL;
    uint32_t barriers_in_batch = 0u;
    uint32_t ops_in_batch = 0u;


    void begin_batch() {
        staged_barriers.clear();
        barriers_in_batch = 0u;
        ops_in_batch = 0u;
    }

    bool enqueue_barrier_ops(const ge::PreparedLaunch* const* ops, size_t n) {
        PendingBarrier pb{};
        pb.ops.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!ops[i]) continue;
            pb.ops.push_back(ops[i]);
            pb.eng_mask |= (ops[i]->engine_group == ge::kScalGroupMme) ? 1u : 2u;
        }
        if (pb.ops.empty()) return true;
        staged_barriers.push_back(std::move(pb));
        return true;
    }

    bool enqueue_barrier_group(const ge::PreparedLaunch* op0, const ge::PreparedLaunch* op1 = nullptr) {
        const ge::PreparedLaunch* arr[2] = {op0, op1};
        return enqueue_barrier_ops(arr, 2u);
    }

    bool compile_staged_ccb(std::vector<uint8_t>& out_pkt, uint32_t& out_barriers) {
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        static constexpr uint8_t kTwoGrps[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
        ccb.clear();
        ccb.set_command_alignment(cmd_align);
        last_base_tpc = 0ULL;
        last_base_mme = 0ULL;
        last_tpc_isa  = 0ULL;
        barriers_in_batch = 0u;
        ops_in_batch = 0u;

        const uint8_t* grps = two_grp_ok ? kTwoGrps : kAllGrps;
        const uint8_t ngrps = two_grp_ok ? 2u : 4u;
        const uint16_t tgt  = two_grp_ok ? two_target : all_target;
        bool first_tpc_op = true; // [P6-33] Force cold TPC icache on first TPC op of each compiled segment!
        for (const auto& pb : staged_barriers) {
            const bool first_bar = (barriers_in_batch == 0u);
            const uint8_t* b_grps = first_bar ? kAllGrps : grps;
            const uint8_t  b_ngrps = first_bar ? 4u : ngrps;
            const uint16_t b_tgt = first_bar ? all_target : tgt;
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(cg_index), b_tgt,
                                      b_grps, b_ngrps, true, true, 1u, false);
            for (const auto* pl : pb.ops) {
                uint16_t sc = pl->static_chunks;
                if (pl->engine_group == ge::kScalGroupTpc) {
                    const bool cold = first_tpc_op || (!always_warm_icache &&
                                      (pl->tpc_kernel_va == 0ULL || last_tpc_isa != pl->tpc_kernel_va));
                    first_tpc_op = false;
                    if (!cold && pl->warm_static_chunks != 0u) sc = pl->warm_static_chunks;
                    if (last_base_tpc != pl->exec_dev_va) {
                        ccb.emit_update_recipe_base0(pl->exec_dev_va, &pl->engine_group, 1u);
                        last_base_tpc = pl->exec_dev_va;
                    }
                    if (pl->tpc_kernel_va != 0ULL) last_tpc_isa = pl->tpc_kernel_va;
                } else {
                    if (last_base_mme != pl->exec_dev_va) {
                        ccb.emit_update_recipe_base0(pl->exec_dev_va, &pl->engine_group, 1u);
                        last_base_mme = pl->exec_dev_va;
                    }
                }
                ccb.emit_dispatch_ecb_v3(pl->engine_group, pl->dyn_core_addr, sc,
                                         pl->single_static, pl->single_dynamic, pl->eng_offset_chunks);
                ++ops_in_batch;
            }
            ccb.emit_dispatch_barrier(b_grps, b_ngrps);
            ++barriers_in_batch;
        }
        ccb.pad_to_256();
        if (ccb.has_error()) return false;
        out_pkt = ccb.bytes();
        out_barriers = barriers_in_batch;
        staged_barriers.clear();
        return out_pkt.size() <= (ccb_size - sub_align);
    }

};
}  // namespace old_tp

namespace {

using New = banz::core::chain::OwnComputeStream;
int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_failures < 20) std::fprintf(stderr, "[FAIL] %s\n", what);
}

std::vector<ge::PreparedLaunch> make_launches(std::mt19937& r, bool copies) {
    std::vector<ge::PreparedLaunch> v(12u);
    for (auto& p : v) {
        const uint32_t k     = r() % (copies ? 7u : 6u);
        p.engine_group       = k == 6u ? ge::kScalGroupEdma : k < 3u ? ge::kScalGroupMme : ge::kScalGroupTpc;
        p.exec_dev_va        = 0x100000ULL * (1u + r() % 3u);
        p.tpc_kernel_va      = p.engine_group == ge::kScalGroupTpc ? 0x5000ULL * (r() % 3u) : 0ULL;
        p.dyn_core_addr      = 0x1000u * (1u + r() % 9u);
        p.static_chunks      = static_cast<uint16_t>(4u + r() % 4u);
        p.warm_static_chunks = static_cast<uint16_t>(r() % 3u);
        p.single_static      = (r() & 1u) != 0u;
        p.single_dynamic     = (r() & 1u) != 0u;
    }
    return v;
}

template <class Stream>
void settle(Stream& s) {
    s.cg_index   = 5u;
    s.cmd_align  = 256u;
    s.all_target = 40u;
    s.two_target = 26u;
}

// Stages the same random barriers in both.
template <class Old, class Now>
void stage(std::mt19937& r, const std::vector<ge::PreparedLaunch>& ops, Old& was, Now& is) {
    was.begin_batch();
    is.begin_batch();
    for (uint32_t i = 0u, n = r() % 9u; i < n; ++i) {
        const ge::PreparedLaunch* a = &ops[r() % ops.size()];
        const ge::PreparedLaunch* b = r() % 3u == 0u ? nullptr : &ops[r() % ops.size()];
        was.enqueue_barrier_group(a, b);
        is.enqueue_barrier_group(a, b);
        const ge::PreparedLaunch* none[1] = {nullptr};
        check(was.enqueue_barrier_ops(none, 1u) == is.enqueue_barrier_ops(none, 1u), "an empty barrier");
    }
}

void test_bytes_one(std::mt19937& r) {
    old_one::AsyncComputeStream was;
    New                         is;
    settle(was);
    settle(is);
    was.tpc_target = is.tpc_target = 24u;
    was.mme_target = is.mme_target = 2u;
    for (int round = 0; round < 3000; ++round) {
        const auto     ops  = make_launches(r, round % 2 == 0);
        const uint32_t bits = r(), mode = r() % 3u;
        was.barrier_mode       = static_cast<old_one::AsyncComputeStream::BarrierMode>(mode);
        is.barrier_mode        = static_cast<New::BarrierMode>(mode);
        was.always_warm_icache = is.always_warm_icache = (bits & 1u) != 0u;
        was.no_soset_churn = is.no_soset_churn = (bits & 2u) != 0u;
        was.no_soset_ok = is.no_soset_ok = (bits & 4u) != 0u;
        was.b2b_no_fence = is.b2b_no_fence = (bits & 8u) != 0u;
        stage(r, ops, was, is);
        std::vector<uint8_t> a, b;
        uint32_t             na = 0u, nb = 0u;
        const bool           safe = (bits & 16u) != 0u;
        const bool           x = was.compile_staged_ccb(a, na, safe), y = is.compile_staged_ccb(b, nb, safe);
        check(x && y && a == b && na == nb, "command bytes, one card class");
        check(is.staged_barriers.empty() && is.barriers_in_batch == 0u && is.ops_in_batch == 0u, "left empty");
    }
}

void test_bytes_tp(std::mt19937& r) {
    old_tp::AsyncComputeStream was;
    New                        is;
    settle(was);
    settle(is);
    for (int round = 0; round < 3000; ++round) {
        const auto ops         = make_launches(r, false);
        was.two_grp_ok         = (r() & 1u) != 0u;
        is.barrier_mode        = was.two_grp_ok ? New::BarrierMode::TwoGrp : New::BarrierMode::All4;
        was.always_warm_icache = is.always_warm_icache = (r() & 1u) != 0u;
        stage(r, ops, was, is);
        std::vector<uint8_t> a, b;
        uint32_t             na = 0u, nb = 0u;
        check(was.compile_staged_ccb(a, na) && is.compile_staged_ccb(b, nb) && a == b && na == nb,
              "command bytes, card group class");
    }
}

// A card library whose completion value moves on by itself, or stands still.
struct FakeCard {
    uint64_t value = 0u;
    uint64_t step  = 1u;
    int      info_rc = 0, submit_rc = 0, wait_rc = 0;
    uint32_t next = 0u;
};
FakeCard g_card;
int      fake_info(void*, banz::core::scal_abi::ScalCgInfoV3Abi* ci) {
    ci->current_value = g_card.value;
    g_card.value += g_card.step;
    return g_card.info_rc;
}
int fake_submit(void*, unsigned next, unsigned) {
    g_card.next = next;
    return g_card.submit_rc;
}
int fake_wait(const void*, uint64_t, uint64_t) { return g_card.wait_rc; }

struct RunCase {
    uint64_t start, target, step;
    int      info_rc, submit_rc, wait_rc;
    bool     spin, inflight, counter;
    uint32_t barriers, bytes;
};

template <class Stream>
std::string run(const RunCase& c) {
    std::vector<uint8_t> ring(4096u, 0u);
    uint64_t             word = c.start;
    Stream               s;
    s.api.scal_completion_group_get_infoV3 = reinterpret_cast<decltype(s.api.scal_completion_group_get_infoV3)>(&fake_info);
    s.api.scal_stream_submit               = reinterpret_cast<decltype(s.api.scal_stream_submit)>(&fake_submit);
    s.api.scal_completion_group_wait       = reinterpret_cast<decltype(s.api.scal_completion_group_wait)>(&fake_wait);
    s.ccb_host         = ring.data();
    s.ccb_size         = 4096u;
    s.ccb_pi           = 3840u;
    s.cg_target        = c.target;
    s.completed_cg_val = c.start;
    s.raw_fence_spin   = c.spin;
    if (c.counter) s.compute_completion.counter = &word;
    g_card = FakeCard{c.start, c.step, c.info_rc, c.submit_rc, c.wait_rc, 0u};
    std::string t;
    uint64_t    want = 0u;
    for (int round = 0; round < 2; ++round) {
        const std::vector<uint8_t> pkt(c.bytes, static_cast<uint8_t>(round + 1));
        t += s.submit_prebuilt_async(pkt, c.barriers, &want, c.inflight) ? "s" : "-";
        word = want;
        t += s.wait_cg(want, 1.0) ? "w" : "-";
    }
    for (const uint64_t v : {want, s.cg_target, s.completed_cg_val, uint64_t(s.ccb_pi), uint64_t(s.poisoned),
                             uint64_t(g_card.next), g_card.value}) {
        t += "," + std::to_string(v);
    }
    return t + "," + std::string(ring.begin(), ring.end());
}

void test_submit_and_wait() {
    const RunCase base{10u, 10u, 1u, 0, 0, 0, false, false, false, 2u, 512u};
    std::vector<RunCase> cases(14u, base);
    cases[1].target    = 12u;  // work before it is not done yet
    cases[2].info_rc   = 1;
    cases[3].submit_rc = 7;
    cases[4].spin      = true;
    cases[5].spin      = true;
    cases[5].wait_rc   = 1;
    cases[6].step      = 0u;  // never done: the wait times out
    cases[7].inflight  = true;
    cases[8].counter   = true;
    cases[9].barriers  = 0u;
    cases[10].bytes    = 4096u;  // more than the ring holds
    cases[11].step     = 50u;    // past what was submitted
    cases[12].counter  = true;
    cases[12].info_rc  = 1;
    cases[13].bytes    = 0u;
    for (const RunCase& c : cases) check(run<old_one::AsyncComputeStream>(c) == run<New>(c), "submit and wait");
}

}  // namespace

int main() {
    std::mt19937 r(5u);
    test_bytes_one(r);
    test_bytes_tp(r);
    test_submit_and_wait();
    std::printf("core_own_stream: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
