// SPDX-License-Identifier: Apache-2.0
// Model-agnostic direct execution driver mechanics: SRAM tile budgets, sparse expert skip plans,
// batch-diff tracing, kernel-mode scoped graph compilation, step executor wiring, step buffer
// caching with lean-switch hooks, hidden-state tap pinning, stage rings/tap logs/commit runs,
// top-k candidate selection, pair-head table loading, card weight/kernel uploads, and
// rank-order collective callbacks.
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/core/drafts/spec_verify.hpp"
#include "banz/core/plan_facts.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"
#include "banz/mme_cache.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/sram_arena.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ge {
class DirectScalCard;
struct HbmAlloc;
}  // namespace ge

namespace banz::core::direct {

using HostCopy     = std::function<bool(uint64_t va, void* host, uint64_t bytes, bool to_device, std::string* err)>;
using CollectiveCb = std::function<bool(const OpDispatchRecord&, uint64_t, std::string*)>;

struct FastPath {
    bool     sparse_moe             = true;
    bool     prepared               = true;
    HostCopy copy;
    bool     chained                = true;
    bool     trace_batch_diff       = false;
    bool     prefill_dense_moe      = false;
    uint32_t prefill_dense_min_rows = 16u;
};

struct FastPathEnvNames {
    const char* dense_moe_env          = nullptr;
    const char* prepared_env           = nullptr;
    const char* chain_env              = nullptr;
    const char* trace_batch_diff_env   = nullptr;
    const char* prefill_dense_env      = nullptr;
    const char* prefill_dense_min_env  = nullptr;
    const char* kernel_mode_env        = nullptr;
    const char* compact_moe_env        = nullptr;
    const char* compact_moe_warning    = nullptr;
};

inline constexpr uint32_t kDefaultPrefillDenseRows = 16u;

FastPath fast_path_from_env(const FastPathEnvNames& env, HostCopy copy, uint32_t default_min_rows = kDefaultPrefillDenseRows);
bool     prefill_dense(const FastPath& fp, uint32_t rows, bool compact, uint32_t default_min_rows) noexcept;

struct TraceRows {
    bool     valid    = false;
    uint32_t lo       = 0u;
    uint32_t hi       = 0u;
    int32_t  token    = 0;
    int32_t  position = 0;
};

struct RowDiff {
    size_t values  = 0u;
    size_t differ  = 0u;
    size_t first   = 0u;
    double max_abs = 0.0;
};

RowDiff     row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype);
std::string batch_diff_report();

struct BatchDiffTrace {
    uint32_t    rows       = 0u;
    std::string last_equal = "the step's start";
    uint64_t    compared   = 0u;
};

struct BatchDiffStep {
    std::shared_ptr<BatchDiffTrace> trace;
    const act::ActivationPlan*      plan     = nullptr;
    uint64_t                        arena_va = 0u;
    HostCopy                        copy;
    TraceRows                       pair;
    size_t                          records  = 0u;
};

std::shared_ptr<BatchDiffTrace> arm_batch_diff(uint32_t rank, uint32_t rows, bool overlap, const HostCopy& copy);
void add_trace_hooks(StepOpHooks& h, std::shared_ptr<BatchDiffStep> s);
bool batch_diff_done_relaxed() noexcept;

struct SkipEntry {
    int32_t  layer = -1;
    uint32_t first = 0u;
    uint32_t last  = 0u;
    uint32_t rest  = 0u;
    size_t   name  = 0u;
};

struct SkipPlan {
    std::vector<SkipEntry> at;
    uint32_t               layers = 0u;
    uint32_t               blocks = 0u;
};

using SkipLookupFn = std::function<bool(const OpDispatchRecord& op, uint32_t& first, uint32_t& last)>;
SkipPlan build_skip_plan(const StepExecTrace& trace, const SkipLookupFn& lookup);

using ActiveMaskFn = std::function<bool(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local,
                                        uint32_t first, uint32_t last)>;

struct SparseStepConfig {
    std::shared_ptr<const SkipPlan> skips;
    const act::ActivationPlan*      plan     = nullptr;
    uint64_t                        arena_va = 0u;
    HostCopy                        copy;
    uint32_t                        world       = 1u;
    uint32_t                        rank        = 0u;
    uint32_t                        n_local     = 0u;
    const char*                     router_op   = nullptr;
    std::function<bool(const std::vector<int32_t>& ids, uint32_t world, uint32_t rank, uint32_t n_local, size_t layer,
                       uint32_t first, uint32_t last)>
        set_and_covers;
    std::function<bool(size_t layer, uint32_t first, uint32_t last)> covers;
};

// Generic sparse-op hook factory.
StepOpHooks make_sparse_op_hooks(const std::shared_ptr<const SkipPlan>& skips, const act::ActivationPlan* plan,
                                 uint64_t arena_va, const HostCopy& copy, const char* router_op,
                                 std::function<void(size_t layer, const std::vector<int32_t>& ids)> on_picks,
                                 std::function<bool(size_t layer, uint32_t first, uint32_t last)>   covers);

bool tile_buffer_bytes(uint64_t sram_bytes, const char* env_var, const char* label, uint64_t& out, std::string* err);
bool env_is(const char* name, const char* value);
std::string record_key(const OpDispatchRecord& op);
std::string first_errors(const std::vector<std::string>& errors);
binders::TensorProvider or_none(binders::TensorProvider p);
std::pair<uint64_t, uint64_t> sram_window(uint64_t sram_base, uint64_t sram_bytes);
uint64_t hash_bind_key(uint64_t instance_addr, uint64_t plan_gen, uint64_t arena_va, uint64_t switch_key) noexcept;

enum class KernelModeKind : uint8_t { Env, UnpackSram, Rgemv };

bool compile_model_graph(const std::string& spec_path, const char* kernel_mode_env, KernelModeKind kernel_mode,
                         const char* label, uint32_t world, uint32_t rank,
                         const std::function<void(ge::ModelGraphSpec&)>&     customize_spec,
                         const std::function<void(ge::CompileOptions&)>&     customize_opts,
                         ge::LayerGraph& out, std::string* err);

struct TileConfig {
    uint64_t buffer_bytes = 0u;
    int8_t   tile_overlap = -1;
};

bool resolve_tile_config(uint64_t sram_base, uint64_t sram_bytes, const char* tile_env, const char* label,
                         TileConfig& cfg, std::string* err);

bool init_step_executor(const ge::LayerGraph& graph, ge::MmeDescriptorCache& mme, ge::TpcKernelRegistry& reg,
                        uint64_t sram_base, uint64_t sram_bytes, uint64_t buffer_bytes, uint32_t world, uint32_t rank,
                        bool prepared_launches, const char* label, const char* tile_env,
                        std::unique_ptr<ge::SramArena>& sram_out, std::array<uint64_t, 2>& slots_out,
                        std::unique_ptr<StepExecutor>& exec_out, std::string* err);

bool hidden_tap_buffers(const std::vector<uint32_t>& executed, const std::vector<uint32_t>& targets,
                        std::vector<std::string>& out, std::string* err);
bool pin_buffers(act::ActivationPlan& plan, const std::vector<std::string>& names, std::string* err);

std::string stage_tensor_name(const std::string& name, uint32_t backbone_layers);
uint32_t    stage_backbone_layers(const ge::LayerGraph& graph, uint32_t default_stages) noexcept;

class StageRing {
public:
    explicit StageRing(uint32_t ring = 1u, uint32_t window = 0u);

    void     reset();
    void     truncate_from(int32_t pos);
    void     committed(int32_t first, uint32_t n);
    void     drafted(int32_t first, uint32_t n);
    void     invalidate_rows(const std::vector<uint32_t>& rows);
    bool     holds(int32_t p) const noexcept;
    uint32_t ring() const noexcept { return ring_; }
    uint32_t window() const noexcept { return window_; }

    bool format_draft_lists(int32_t p, uint32_t block, uint32_t width, const std::vector<uint32_t>& active_ring_rows,
                            uint32_t window_len, std::vector<int32_t>& meta, std::vector<int32_t>& list,
                            std::string* err) const;

private:
    uint32_t             ring_   = 0u;
    uint32_t             window_ = 0u;
    std::vector<int32_t> pos_;
};

class TapLog {
public:
    explicit TapLog(uint32_t width = 1u, uint32_t ring = 1u);

    void            reset();
    void            truncate_from(int32_t pos);
    void            put(int32_t p, std::span<const uint16_t> row);
    const uint16_t* row(int32_t p) const noexcept;
    uint32_t        width() const noexcept { return width_; }
    bool            gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const;

private:
    uint32_t              width_ = 0u;
    uint32_t              ring_  = 0u;
    std::vector<int32_t>  pos_;
    std::vector<uint16_t> rows_;
};

std::vector<std::pair<int32_t, uint32_t>> stage_commit_runs(const StageRing& ring, const TapLog& log, int32_t end,
                                                            uint32_t max_rows);

void top_candidates(std::span<const float> row, uint32_t k, std::vector<int32_t>& ids, std::vector<float>& vals);

struct PairHeadTables {
    std::vector<float> embed;
    std::vector<float> head;
    uint32_t           rank  = 0u;
    uint32_t           vocab = 0u;

    spec::PairTables pairs() const noexcept { return spec::PairTables{embed.data(), head.data(), rank, vocab}; }
};

bool load_pair_head_tables(const std::string& rank_file, uint32_t stages, uint32_t vocab, uint32_t rank,
                           const char* label, PairHeadTables& out, std::string* err);

bool upload_i32_buffer(weights::DmaOps& ops, const std::vector<int32_t>& values, uint64_t& va, std::string* err);

bool load_tpc_build(const std::string& elf_dir, const char* build, const char* name, const char* label,
                    ge::TpcKernelRegistry& reg, std::string* err);

bool load_card_kernels_generic(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                               ge::HbmAlloc& arena, bool fp4_kv, const char* full_sink_kernel,
                               const char* bf16_stage_sink_kernel,
                               const std::array<std::pair<const char*, const char*>, 3>& fp4_builds,
                               const std::function<bool(const std::string&, ge::TpcKernelRegistry&, bool, std::string*)>&
                                   load_lean_cb,
                               const char* label, std::string* err);

const act::PlannedBuffer* collective_x(const act::ActivationPlan& plan, const OpDispatchRecord& rec);
CollectiveCb rank_order_collective(const act::ActivationPlan& plan, uint64_t arena_va, uint32_t rank,
                                   RankOrderReduce& reduce, HostCopy copy);

}  // namespace banz::core::direct
