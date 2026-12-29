// SPDX-License-Identifier: Apache-2.0
#pragma once

// One rank's DeepSeek V4.1 1214 step on the general executor.
// Thin model binding over banz/core/direct/model_driver.hpp.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/dual_microbatch_encoder.hpp"
#include "banz/core/direct/model_driver.hpp"
#include "banz/core/plan_facts.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/dsv41_tile_records.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/load/dsv41_upload.hpp"
#include "banz/mme_cache.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/sram_arena.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ge {
class CommandStreamBuilder;
class DirectScalCard;
struct ChainSyncConfig;
struct DualSliceCcbParams;
struct HbmAlloc;
struct PreparedLaunch;
} // namespace ge

namespace banz::act {
const RouteTable& dsv41_mtp_commit_routes();
} // namespace banz::act

namespace banz::dsv41 {

inline constexpr const char* kInt4KvRecords = "/banz_int4_kv_";
inline constexpr const char* kRouterOp      = "moe_route";

using HostCopy     = core::direct::HostCopy;
using FastPath     = core::direct::FastPath;
using TraceRows    = core::direct::TraceRows;
using RowDiff      = core::direct::RowDiff;
using SkipEntry    = core::direct::SkipEntry;
using SkipPlan     = core::direct::SkipPlan;
using CollectiveCb = core::direct::CollectiveCb;

inline constexpr uint32_t kPrefillDenseRows = core::direct::kDefaultPrefillDenseRows;

FastPath fast_path_from_env(HostCopy copy);
bool     prefill_dense(const FastPath& fp, uint32_t rows, bool compact) noexcept;

RowDiff     row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype);
std::string batch_diff_report();

ExpertMask  owned_experts(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local);
std::string dense_tail_blocker(const ge::LayerGraph& graph);
SkipPlan    skip_plan(const StepExecTrace& trace, const MoeTileIndex& index);
bool        tile_buffer_bytes(uint64_t sram_bytes, uint64_t& out, std::string* err);

enum class KernelMode : uint8_t { Env, UnpackSram, Rgemv };
enum class GraphKind : uint8_t { Backbone, MtpCommit, MtpDraft };

struct DriverOptions {
    std::string              spec_path;
    ge::TurboMode            mode        = ge::TurboMode::Tier1Synthetic2Layer;
    std::vector<uint32_t>    layers;
    uint32_t                 world         = 4u;
    uint32_t                 rank          = 0u;
    uint32_t                 rows          = 1u;
    uint32_t                 context_len   = 4096u;
    uint64_t                 kv_card_bytes = 0u;
    uint64_t                 sram_base     = 0u;
    uint64_t                 sram_bytes    = 0u;
    TileBudget               budget{8ull << 20u, 32u};
    int8_t                   tile_overlap = -1;
    StepExecutor::RecordPass window;
    std::vector<std::string> step_inputs;
    bool                     prepared_launches = false;
    bool                     indexer_on_card   = false;
    KernelMode               kernel_mode       = KernelMode::Env;
    std::vector<uint32_t>    hidden_tap;
    GraphKind                graph = GraphKind::Backbone;
    act::ReturnsBeforeSent   returns_before_sent;
    bool                     tp_sharded_moe = false;
};

using core::direct::hidden_tap_buffers;
using core::direct::pin_buffers;

bool validate_mtp_weights(const ge::BnzwWeightMap& map, uint32_t world, uint32_t rank, std::string* err);
bool validate_mtp_pack(const std::string& pack, uint32_t world, size_t& matched, std::string* err);

using core::direct::top_candidates;
using MarkovTables = core::direct::PairHeadTables;

std::string mtp_tensor_name(const std::string& name, uint32_t backbone_layers);
uint32_t    mtp_backbone_layers(const ge::LayerGraph& graph) noexcept;
std::vector<WeightSlot> mtp_weight_slots(const ge::LayerGraph& graph);
bool mtp_kv_layout(const ge::LayerGraph& draft, uint32_t ring, std::vector<DenseKvVa>& layers, KvPoolLayout& pool,
                   std::string* err);

class MtpRing {
public:
    explicit MtpRing(uint32_t ring = mtp::kDefaultMtpRingSize, uint32_t window = mtp::kDefaultMtpSlidingWindow)
        : core_(ring, window) {}

    void     reset() { core_.reset(); }
    void     truncate_from(int32_t pos) { core_.truncate_from(pos); }
    void     committed(int32_t first, uint32_t n) { core_.committed(first, n); }
    void     drafted(int32_t first, uint32_t n) { core_.drafted(first, n); }
    void     taken_back(const mtp::KvRollbackPlan& plan);
    mtp::KvRollbackPlan cut_after(uint32_t p, uint32_t kept, uint32_t drafted) const {
        return mtp::compute_kv_rollback_plan(p, kept, drafted, core_.window(), core_.ring());
    }
    bool     holds(int32_t p) const noexcept { return core_.holds(p); }
    uint32_t ring() const noexcept { return core_.ring(); }
    uint32_t window() const noexcept { return core_.window(); }
    bool     draft_lists(int32_t p, uint32_t block, uint32_t width, std::vector<int32_t>& meta,
                         std::vector<int32_t>& list, std::string* err) const;

    const core::direct::StageRing& stage_ring() const noexcept { return core_; }

private:
    core::direct::StageRing core_;
};

inline constexpr std::array<uint32_t, 3> kMtpTapLayers = {37u, 38u, 39u};

class MtpTapLog {
public:
    explicit MtpTapLog(uint32_t width = mtp::kDefaultMtpConcatHidden, uint32_t ring = mtp::kDefaultMtpRingSize)
        : core_(width, ring) {}

    void            reset() { core_.reset(); }
    void            truncate_from(int32_t pos) { core_.truncate_from(pos); }
    void            put(int32_t p, std::span<const uint16_t> row) { core_.put(p, row); }
    const uint16_t* row(int32_t p) const noexcept { return core_.row(p); }
    uint32_t        width() const noexcept { return core_.width(); }
    bool            gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const {
        return core_.gather(first, n, out);
    }

    const core::direct::TapLog& tap_log() const noexcept { return core_; }

private:
    core::direct::TapLog core_;
};

std::vector<std::pair<int32_t, uint32_t>> mtp_commit_runs(const MtpRing& ring, const MtpTapLog& log, int32_t end,
                                                          uint32_t max_rows);

bool load_markov_tables(const std::string& rank_file, MarkovTables& out, std::string* err);
bool compile_graph(const DriverOptions& opts, ge::LayerGraph& out, std::string* err);

using BatchDiffTrace = core::direct::BatchDiffTrace;

class RankDriver {
public:
    RankDriver()                             = default;
    RankDriver(const RankDriver&)            = delete;
    RankDriver& operator=(const RankDriver&) = delete;

    bool compile(const DriverOptions& opts, std::string* err);
    bool share_kernels(const RankDriver& from, std::string* err);
    bool plan(const WeightAddrs& addrs, binders::TensorProvider external, std::string* err);
    bool cache_mme(std::string* err);
    bool enable_fast_path(FastPath fp, std::string* err);
    LiveStepBuffers  buffers(uint64_t arena_va) const;
    LiveStepBuffers& step_buffers(uint64_t arena_va);
    StepRequest      request() const;
    uint32_t         local_experts() const noexcept;
    uint32_t         rows() const noexcept { return opts_.rows; }
    GraphKind        kind() const noexcept { return opts_.graph; }
    bool             traces_batch_diff() const noexcept { return batch_diff_ != nullptr; }
    void             set_trace_rows(const TraceRows& rows) noexcept { trace_rows_ = rows; }
    void             set_step_op_range_end(size_t end) noexcept { step_op_range_end_ = end; }
    size_t           step_op_range_end() const noexcept { return step_op_range_end_; }
    void             set_step_leg(size_t begin, bool goes_on) noexcept {
        step_op_range_begin_ = begin;
        step_goes_on_        = goes_on;
    }
    size_t                          step_op_range_begin() const noexcept { return step_op_range_begin_; }
    bool                            step_goes_on() const noexcept { return step_goes_on_; }
    const ge::LayerGraph&           graph() const noexcept { return graph_; }
    const std::vector<TiledGemm>&   gemms() const noexcept { return gemms_; }
    const act::ActivationPlan&      activation_plan() const noexcept { return plan_; }
    const StepExecTrace&            trace() const noexcept { return trace_; }
    const core::PlanFacts&          plan_facts() const noexcept { return facts_; }
    uint64_t                        plan_gen() const noexcept { return plan_gen_; }
    const std::array<uint64_t, 2>&  slots() const noexcept { return slots_; }
    const TileBudget&               budget() const noexcept { return opts_.budget; }
    bool                            tile_overlap() const noexcept { return opts_.tile_overlap == 1; }
    const SkipPlan*                 skips() const noexcept { return skips_.get(); }
    const std::vector<std::string>& tap_buffers() const noexcept { return tap_; }
    // Optional per-stream hardware and half-bucket segment binding for BANZ_CORE_DUAL_MICROBATCH.
    // While unset, encode_dual_slice fails closed without emitting commands.
    struct DualSliceBinding {
        bool                                                configured          = false;
        uint32_t                                            sm_dcore            = 0u;
        uint16_t                                            mme_mon_id          = 0xFFFFu;
        uint16_t                                            roce_mon_id         = 0xFFFFu;
        uint8_t                                             fence_id            = 63u;
        uint32_t                                            mme_fence_lbu       = 0u;
        uint32_t                                            roce_fence_lbu      = 0u;
        uint8_t                                             mme_cg_index        = 0u;
        uint8_t                                             roce_cg_index       = 0u;
        uint16_t                                            mme_barrier_target  = 0u;
        uint16_t                                            roce_barrier_target = 0u;
        uint32_t                                            cmd_align           = 256u;
        std::vector<std::vector<const ge::PreparedLaunch*>> layer_mme_ops;
        std::vector<std::vector<const ge::PreparedLaunch*>> layer_roce_tpc_ops;
    };
    void set_dual_slice_binding(DualSliceBinding binding);
    void clear_dual_slice_binding() noexcept { dual_slice_binding_.reset(); }
    bool has_dual_slice_binding() const noexcept;
    // One MME op of this plan as a persistent launch image on `card`: its template from this plan's MME cache, A and C
    // from `b`'s plan addresses, B from `b`'s weight VAs (the dual-microbatch half-bucket segments).
    bool prepare_mme_launch(ge::DirectScalCard& card, const LiveStepBuffers& b, const OpDispatchRecord& op,
                            ge::PreparedLaunch& out, std::string* err);
    bool encode_dual_slice(const core::chain::dual_mb::QueueCommand& c,
                           uint64_t half_arena,
                           const RankDriver& full,
                           uint64_t full_arena,
                           int sob_index,
                           ge::CommandStreamBuilder& cb,
                           uint32_t& bars,
                           std::string* err) const;

    ge::TpcKernelRegistry&          registry() noexcept { return reg_; }
    const ge::TpcKernelRegistry&    registry() const noexcept { return reg_; }
    StepExecutor&                   executor() noexcept { return *exec_; }

private:
    bool                    compile_graph(std::string* err);
    bool                    mtp_gemms(std::string* err);
    bool                    resolve_tiles(std::string* err);
    bool                    make_executor(std::string* err);
    bool                    pin_tap(std::string* err);
    LiveStepBuffers         base_buffers(uint64_t arena_va) const;
    void                    add_hooks(LiveStepBuffers& b, uint64_t arena_va) const;
    binders::TensorProvider binder_views() const;

    DriverOptions                        opts_;
    ge::LayerGraph                       graph_;
    std::vector<TiledGemm>               gemms_;
    ge::MmeDescriptorCache               mme_;
    ge::TpcKernelRegistry                reg_;
    std::unique_ptr<ge::SramArena>       sram_;
    std::unique_ptr<StepExecutor>        exec_;
    std::array<uint64_t, 2>              slots_{0u, 0u};
    WeightAddrs                          addrs_;
    binders::TensorProvider              external_;
    act::RouteTable                      routes_;
    act::ActivationPlan                  plan_;
    StepExecTrace                        trace_;
    uint32_t                             active_rows_ = 1u;
    bool                                 fast_on_     = false;
    bool                                 compact_     = false;
    FastPath                             fast_;
    std::shared_ptr<const MoeTileIndex>  moe_index_;
    std::shared_ptr<const SkipPlan>      skips_;
    uint64_t                             plan_gen_ = 0u;
    core::PlanFacts                      facts_;
    std::unique_ptr<LiveStepBuffers>     kept_;
    uint64_t                             kept_arena_ = 0u;
    uint64_t                             kept_gen_   = 0u;
    std::shared_ptr<BatchDiffTrace>      batch_diff_;
    TraceRows                            trace_rows_;
    size_t                               step_op_range_end_   = 0u;
    size_t                               step_op_range_begin_ = 0u;
    bool                                 step_goes_on_        = false;
    std::shared_ptr<DualSliceBinding>    dual_slice_binding_;
    std::vector<std::string>             tap_;
};

// ---- BANZ_CORE_DUAL_MICROBATCH=1: the live segment binding of a half-bucket plan (RankDriver::DualSliceBinding) ----

// BANZ_CORE_DUAL_MICROBATCH_MONS="<first_mon>:<fence_id>:<compute0_fence_lbu>:<compute1_fence_lbu>": the two Sync
// Manager monitors (first_mon for compute0's MME queue, first_mon + 1 for compute1's RoCE+TPC queue) on the dcore of
// BANZ_CORE_DUAL_MICROBATCH_SOBS, the scheduler fence both queue waits use, and each queue's fence counter LBU address
// (decimal or 0x hex). The operator reserves them as the SOB quartet is reserved; unset: every rank votes single.
inline constexpr const char* kDualSyncEnv  = "BANZ_CORE_DUAL_MICROBATCH_MONS";
inline constexpr uint32_t    kSmMonitors   = 2048u;  // monitors on one Gaudi 2 Sync Manager
inline constexpr uint8_t     kUnboundFence = 63u;    // DualSliceBinding's unbound fence sentinel

struct DualSliceSync {
    uint16_t first_mon      = 0u;
    uint8_t  fence_id       = kUnboundFence;
    uint32_t mme_fence_lbu  = 0u;  // compute0's fence counter
    uint32_t roce_fence_lbu = 0u;  // compute1's fence counter
    bool     set            = false;
};

// Unset or empty: true with set=false. A malformed value, a monitor pair past the Sync Manager, fence 63 or above, or a
// zero or unaligned fence address: false with the reason.
bool parse_dual_slice_sync(const char* raw, DualSliceSync& out, std::string& why);

// The two queues' completion groups and barrier targets: compute0 (DirectScalCard) and compute1 (OwnComputeStream).
struct DualSliceQueues {
    uint32_t mme_cg_index        = 0u;
    uint32_t roce_cg_index       = 0u;
    uint16_t mme_barrier_target  = 0u;
    uint16_t roce_barrier_target = 0u;
    uint32_t cmd_align           = 256u;
};

// A half plan's ops split per executed layer: the layer's ops through its last MME go on compute0 (MME+unpack queue),
// the TPC ops after it on compute1 (RoCE+TPC queue). Trace order is kept: the queues hand a layer over by SOB.
enum class DualSegKind : uint8_t { Mme, Tpc, Other };
struct DualSegOp {
    int32_t     layer = -1;  // the graph layer, below 0 for an op outside every layer
    DualSegKind kind  = DualSegKind::Other;
};
struct DualSegPick {
    uint32_t slot      = 0u;    // index into the executed layer ids
    bool     mme_queue = true;  // compute0; false: compute1
};
// One pick per op. False with the reason for an op no queue segment can hold (a host collective or copy), an op of a
// layer outside `layer_ids`, ops that step back to an earlier layer, or a layer without both a compute0 and a compute1
// part. Ops before the first layer join layer 0, ops after the last layer join the last.
bool plan_dual_segments(std::span<const DualSegOp> ops, std::span<const int32_t> layer_ids,
                        std::vector<DualSegPick>& out, std::string* err);

using DualSegmentLayers = std::vector<std::vector<const ge::PreparedLaunch*>>;
struct DualSliceSegments {
    DualSegmentLayers mme;       // compute0, one entry per executed layer
    DualSegmentLayers roce_tpc;  // compute1, one entry per executed layer
};

// Everything one half plan's binding takes. `chain` is the card's PreparedChain Sync Manager map; the quartet, the
// monitors and the fence addresses must stay clear of it.
struct DualSliceInputs {
    core::chain::dual_mb::Fences sobs{};
    uint32_t                     sm_dcore = 0u;
    DualSliceSync                sync{};
    const ge::ChainSyncConfig*   chain = nullptr;
    DualSliceQueues              queues{};
    DualSliceSegments            segments{};
};

// The validated binding of `in`: false with the reason for a quartet holding the SCAL long-monitor WA SOB
// (LBU 0xFC107FE0) or past SOB 8191, a quartet, monitor or fence address that collides with the card's chain map or
// another dual resource, a bad completion group or barrier target, or a missing or invalid layer segment.
bool make_dual_slice_binding(const DualSliceInputs& in, RankDriver::DualSliceBinding& out, std::string* err);

// `switch_on` false (BANZ_CORE_DUAL_MICROBATCH unset or 0): true and `half` is not touched. On: `half` holds the
// binding of `in`, or false with the reason and `half` holds none (encode_dual_slice then refuses, the rank votes single).
bool bind_dual_slice(RankDriver& half, const DualSliceInputs& in, bool switch_on, std::string* err);

// The CCB parameters of queue command `c` under binding `b` (RankDriver::encode_dual_slice); `p.ops` points into `b`.
bool dual_slice_ccb_params(const RankDriver::DualSliceBinding& b, const core::chain::dual_mb::QueueCommand& c,
                           ge::DualSliceCcbParams& p, std::string* err);

bool upload_card_weights(ge::DirectScalCard& card, const CardUpload& up, const ge::LayerGraph& graph,
                         WeightAddrs& out, std::vector<ge::HbmAlloc>& held, std::string* err,
                         const ge::LayerGraph* compact = nullptr, const std::vector<WeightSlot>* extra = nullptr);

bool add_compact_experts(const ge::LayerGraph& graph, weights::DmaOps& ops, const ge::BnzwWeightMap& map,
                         WeightAddrs& out, uint64_t& owner_va, std::string* err);

bool load_card_kernels(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                       ge::HbmAlloc& arena, std::string* err, bool fp4_kv = false);

using core::direct::collective_x;
using core::direct::rank_order_collective;

} // namespace banz::dsv41
