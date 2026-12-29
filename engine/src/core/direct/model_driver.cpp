// SPDX-License-Identifier: Apache-2.0
// Model-agnostic direct execution driver mechanics (banz/core/direct/model_driver.hpp).
#include "banz/core/direct/model_driver.hpp"

#include "banz/core/chain/collective_buffer.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/direct_scal.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/load/pack_table.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace banz::core::direct {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

constexpr uint64_t kMiB               = 1ull << 20u;
constexpr uint64_t kTileFloor         = 8u * kMiB;
constexpr uint64_t kTileCeiling       = 22u * kMiB;
constexpr uint64_t kTileHeadroom      = 2u * kMiB;
constexpr uint64_t kSmallSram         = 20u * kMiB;
constexpr uint64_t kTileMaxMiB        = 64u;
constexpr uint64_t kLargeSram         = ge::kSramTotalBytes;
constexpr uint64_t kLargeTileCeiling  = 23u * kMiB;
constexpr uint64_t kLargeTileHeadroom = 1u * kMiB;
constexpr uint64_t kPinAlign          = 256u;

uint64_t pin_align(uint64_t v) noexcept {
    return (v + kPinAlign - 1u) / kPinAlign * kPinAlign;
}

bool env_tile_bytes(const char* env_var, const char* label, uint64_t& out, std::string* err) {
    out             = 0u;
    const char* raw = env_var != nullptr ? std::getenv(env_var) : nullptr;
    if (raw == nullptr) return true;
    const bool               digits = raw[0] != '\0' && std::strspn(raw, "0123456789") == std::strlen(raw);
    const unsigned long long mib    = digits ? std::strtoull(raw, nullptr, 10) : 0u;
    if (mib == 0u || mib > kTileMaxMiB) {
        return fail(err, std::string(label ? label : "driver") + ": " + (env_var ? env_var : "TILE_MIB") + "=" + raw +
                             " is not a whole MiB count from 1 to " + std::to_string(kTileMaxMiB) +
                             " (unset it for the auto tile buffer)");
    }
    out = mib * kMiB;
    return true;
}

uint64_t auto_tile_bytes(uint64_t sram_bytes) noexcept {
    if (sram_bytes < kSmallSram) return kTileFloor;
    const bool     large    = sram_bytes >= kLargeSram;
    const uint64_t headroom = large ? kLargeTileHeadroom : kTileHeadroom;
    const uint64_t ceiling  = large ? kLargeTileCeiling : kTileCeiling;
    const uint64_t usable   = sram_bytes - ge::kSramReservedBottom;
    const uint64_t half     = usable > headroom ? (usable - headroom) / 2u : 0u;
    return std::max(kTileFloor, std::min(ceiling, half / kMiB * kMiB));
}

bool same_span(const SkipEntry& a, const SkipEntry& b) noexcept {
    return a.layer >= 0 && a.layer == b.layer && a.first == b.first && a.last == b.last;
}

std::mutex& kernel_mode_lock() {
    static std::mutex mu;
    return mu;
}

class KernelModeEnv {
public:
    KernelModeEnv(const char* env_var, KernelModeKind mode) : env_var_(env_var), mode_(mode) {
        if (mode_ == KernelModeKind::Env || env_var_ == nullptr) return;
        const char* was = std::getenv(env_var_);
        had_            = was != nullptr;
        saved_          = had_ ? was : "";
        ::setenv(env_var_, mode_ == KernelModeKind::Rgemv ? "rgemv" : "unpack_sram", 1);
    }
    ~KernelModeEnv() {
        if (mode_ == KernelModeKind::Env || env_var_ == nullptr) return;
        if (had_) {
            ::setenv(env_var_, saved_.c_str(), 1);
        } else {
            ::unsetenv(env_var_);
        }
    }
    KernelModeEnv(const KernelModeEnv&)            = delete;
    KernelModeEnv& operator=(const KernelModeEnv&) = delete;

private:
    const char*    env_var_ = nullptr;
    KernelModeKind mode_    = KernelModeKind::Env;
    bool           had_     = false;
    std::string    saved_;
};

size_t value_bytes(ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
    case ge::kTpcDtInt8:
    case ge::kTpcDtUint8: return 1u;
    case ge::kTpcDtInt16:
    case ge::kTpcDtUint16:
    case ge::kTpcDtBf16:
    case ge::kTpcDtFp16: return 2u;
    case ge::kTpcDtInt32:
    case ge::kTpcDtUint32:
    case ge::kTpcDtFp32: return 4u;
    default: return 0u;
    }
}

const char* dtype_name(ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
    case ge::kTpcDtBf16: return "bf16";
    case ge::kTpcDtFp32: return "f32";
    case ge::kTpcDtInt32: return "i32";
    case ge::kTpcDtFp16: return "f16 bits";
    default: return "int";
    }
}

template <typename T>
T load_unaligned(const uint8_t* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

double value_at(const uint8_t* p, ge::TpcTensorDataType dt) noexcept {
    switch (dt) {
    case ge::kTpcDtBf16: return static_cast<double>(std::bit_cast<float>(uint32_t(load_unaligned<uint16_t>(p)) << 16u));
    case ge::kTpcDtFp32: return static_cast<double>(load_unaligned<float>(p));
    case ge::kTpcDtInt8: return static_cast<double>(load_unaligned<int8_t>(p));
    case ge::kTpcDtInt16: return static_cast<double>(load_unaligned<int16_t>(p));
    case ge::kTpcDtInt32: return static_cast<double>(load_unaligned<int32_t>(p));
    case ge::kTpcDtUint8: return static_cast<double>(p[0]);
    case ge::kTpcDtUint32: return static_cast<double>(load_unaligned<uint32_t>(p));
    default: return static_cast<double>(load_unaligned<uint16_t>(p));
    }
}

double abs_diff(double a, double b) noexcept {
    if (std::isnan(a) != std::isnan(b)) return std::numeric_limits<double>::infinity();
    return std::isnan(a) ? 0.0 : std::fabs(a - b);
}

std::atomic<bool>& batch_diff_done() noexcept {
    static std::atomic<bool> done{false};
    return done;
}

std::mutex& batch_diff_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

std::string& batch_diff_line() {
    static std::string line;
    return line;
}

bool traced(const BatchDiffStep& s, const OpDispatchRecord& op) noexcept {
    if (batch_diff_done().load(std::memory_order_relaxed)) return false;
    return op.op_name.find('/') == std::string::npos || op.dispatch_idx + 1u == s.records;
}

void report_diff(BatchDiffStep& s, const OpDispatchRecord& op, const act::PlannedBuffer& b, const RowDiff& d) {
    const std::string kernel = op.tpc_kernel_name.empty() ? step_op_kind_name(op.op_kind) : op.tpc_kernel_name;
    char              tail[256];
    std::snprintf(tail, sizeof(tail), "%zu of %zu values differ, max_abs_diff %.9g at value %zu", d.differ, d.values,
                  d.max_abs, d.first);
    const std::string line = "[TRACE_BATCH_DIFF] rank 0, " + std::to_string(s.trace->rows) + " launch rows: rows " +
                             std::to_string(s.pair.lo) + " and " + std::to_string(s.pair.hi) + " (token " +
                             std::to_string(s.pair.token) + ", position " + std::to_string(s.pair.position) +
                             ") first differ after record " + std::to_string(op.dispatch_idx) + " " + record_key(op) +
                             " (layer " + std::to_string(op.layer_idx) + ", " + kernel + "), buffer " + b.name + " (" +
                             dtype_name(b.dtype) + ", " + std::to_string(b.row_elems) + " values a row): " + tail +
                             "; last equal check after " + s.trace->last_equal + "; " +
                             std::to_string(s.trace->compared) + " row pairs compared";
    const std::lock_guard<std::mutex> lock(batch_diff_mutex());
    if (batch_diff_done().exchange(true)) return;
    batch_diff_line() = line;
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

void give_up(const std::string& why) {
    if (batch_diff_done().exchange(true)) return;
    std::fprintf(stderr, "[TRACE_BATCH_DIFF] stopped: %s\n", why.c_str());
}

bool compare_buffer(BatchDiffStep& s, const OpDispatchRecord& op, const act::PlannedBuffer& b) {
    const uint64_t rows = s.trace->rows;
    const uint64_t row  = uint64_t(b.row_elems) * value_bytes(b.dtype);
    if (row == 0u || b.row_elems == rows || row * rows != b.bytes) return true;
    std::vector<uint8_t> lo(row), hi(row);
    std::string          why;
    const uint64_t       at = s.arena_va + b.offset;
    if (!s.copy(at + s.pair.lo * row, lo.data(), row, false, &why) ||
        !s.copy(at + s.pair.hi * row, hi.data(), row, false, &why)) {
        give_up("reading " + b.name + " after " + record_key(op) + ": " + why);
        return false;
    }
    s.trace->compared += 1u;
    const RowDiff d = row_diff(lo.data(), hi.data(), row, b.dtype);
    if (d.differ == 0u) return true;
    report_diff(s, op, b, d);
    return false;
}

void check_after(BatchDiffStep& s, const OpDispatchRecord& op) {
    if (op.dispatch_idx >= s.plan->records.size()) return;
    for (const act::ParamBinding& p : s.plan->records[op.dispatch_idx].params) {
        const bool writes = p.role == act::Role::Out || p.role == act::Role::InOut;
        if (writes && p.buffer < s.plan->buffers.size() && !compare_buffer(s, op, s.plan->buffers[p.buffer])) return;
    }
    const act::PlannedBuffer* logits = op.dispatch_idx + 1u == s.records ? s.plan->find("step.logits") : nullptr;
    if (logits != nullptr && !compare_buffer(s, op, *logits)) return;
    s.trace->last_equal = "record " + std::to_string(op.dispatch_idx) + " " + record_key(op);
}

struct SparseStepState {
    std::shared_ptr<const SkipPlan>                                    skips;
    const act::ActivationPlan*                                         plan     = nullptr;
    uint64_t                                                           arena_va = 0u;
    HostCopy                                                           copy;
    std::vector<uint8_t>                                               read;
    std::function<void(size_t layer, const std::vector<int32_t>& ids)> on_picks;
    std::function<bool(size_t layer, uint32_t first, uint32_t last)>   covers;
};

const SkipEntry* skip_entry(const SparseStepState& s, const OpDispatchRecord& op) noexcept {
    if (op.dispatch_idx >= s.skips->at.size()) return nullptr;
    const SkipEntry& e = s.skips->at[op.dispatch_idx];
    if (e.layer < 0 || e.layer != op.layer_idx) return nullptr;
    return &e;
}

bool read_picks(SparseStepState& s, const OpDispatchRecord& op, std::string* err) {
    const std::string         name = "L" + std::to_string(op.layer_idx) + ".topk_ids";
    const act::PlannedBuffer* b    = s.plan->find(name);
    if (b == nullptr || b->dtype != ge::kTpcDtInt32 || b->bytes == 0u || b->bytes % sizeof(int32_t) != 0u) {
        return fail(err, "sparse routed experts: the plan has no I32 buffer " + name);
    }
    std::vector<int32_t> ids(b->bytes / sizeof(int32_t));
    if (!s.copy(s.arena_va + b->offset, ids.data(), b->bytes, false, err)) return false;
    const auto layer = static_cast<size_t>(op.layer_idx);
    if (layer >= s.read.size()) return true;
    s.on_picks(layer, ids);
    s.read[layer] = 1u;
    return true;
}

bool skips_op(const SparseStepState& s, const OpDispatchRecord& op) {
    const SkipEntry* e = skip_entry(s, op);
    if (e == nullptr || s.read[static_cast<size_t>(e->layer)] == 0u) return false;
    return !s.covers(static_cast<size_t>(e->layer), e->first, e->last);
}

bool read_pair_tensor(const ge::BnzwLoader& table, const std::string& name, uint32_t vocab, uint32_t rank,
                      const char* label, std::vector<float>& out, std::string* err) {
    std::string why;
    return load::read_bf16(table, name, {int64_t(vocab), int64_t(rank)}, out, &why) ||
           fail(err, std::string(label ? label : "pair head") + ": " + why);
}

}  // namespace

bool env_is(const char* name, const char* value) {
    if (name == nullptr || value == nullptr) return false;
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, value) == 0;
}

std::string record_key(const OpDispatchRecord& op) {
    return op.layer_idx >= 0 ? "L" + std::to_string(op.layer_idx) + "." + op.op_name : op.op_name;
}

std::string first_errors(const std::vector<std::string>& errors) {
    std::string out;
    for (size_t i = 0; i < errors.size() && i < 3u; ++i) out += (i > 0u ? "; " : "") + errors[i];
    return errors.size() > 3u ? out + " (+" + std::to_string(errors.size() - 3u) + " more)" : out;
}

binders::TensorProvider or_none(binders::TensorProvider p) {
    if (p) return p;
    return [](const OpDispatchRecord&, const ge::LayerOpNode&, binders::OpBindInput&, binders::TensorTable&,
              std::string*) { return true; };
}

std::pair<uint64_t, uint64_t> sram_window(uint64_t sram_base, uint64_t sram_bytes) {
    if (sram_base != 0u) return {sram_base, sram_bytes};
    return {ge::kSyntheticCpuSramBaseAddr, ge::kSramTotalBytes};
}

uint64_t hash_bind_key(uint64_t instance_addr, uint64_t plan_gen, uint64_t arena_va, uint64_t switch_key) noexcept {
    uint64_t key = 14695981039346656037ULL;
    for (const uint64_t v : {instance_addr, plan_gen, arena_va, switch_key}) {
        key = (key ^ v) * 1099511628211ULL;
    }
    return key | 1u;
}

FastPath fast_path_from_env(const FastPathEnvNames& env, HostCopy copy, uint32_t default_min_rows) {
    FastPath fp;
    fp.sparse_moe             = !env_is(env.dense_moe_env, "1");
    fp.prepared               = !env_is(env.prepared_env, "0");
    fp.chained                = !env_is(env.chain_env, "0");
    fp.copy                   = std::move(copy);
    fp.trace_batch_diff       = env_is(env.trace_batch_diff_env, "1");
    fp.prefill_dense_moe      = env_is(env.prefill_dense_env, "1");
    fp.prefill_dense_min_rows = default_min_rows;
    if (env.prefill_dense_min_env != nullptr) {
        if (const char* mr = std::getenv(env.prefill_dense_min_env)) {
            char*               end = nullptr;
            const unsigned long v   = std::strtoul(mr, &end, 10);
            if (end != mr && *end == '\0' && v >= 1ul && v <= 4096ul) {
                fp.prefill_dense_min_rows = static_cast<uint32_t>(v);
            }
        }
    }
    const bool compact_mode = env_is(env.kernel_mode_env, "rgemv") || env_is(env.kernel_mode_env, "hybrid");
    if (env_is(env.compact_moe_env, "1") && !compact_mode && env.compact_moe_warning != nullptr) {
        note_fallback("k3_moe", env.compact_moe_warning);
    }
    return fp;
}

bool prefill_dense(const FastPath& fp, uint32_t rows, bool compact, uint32_t default_min_rows) noexcept {
    const uint32_t min_rows = fp.prefill_dense_min_rows > 0u ? fp.prefill_dense_min_rows : default_min_rows;
    return fp.prefill_dense_moe && !compact && rows >= min_rows;
}

bool batch_diff_done_relaxed() noexcept {
    return batch_diff_done().load(std::memory_order_relaxed);
}

std::shared_ptr<BatchDiffTrace> arm_batch_diff(uint32_t rank, uint32_t rows, bool overlap, const HostCopy& copy) {
    if (rank != 0u || rows < 4u) return nullptr;
    const std::string plan = "rank 0, " + std::to_string(rows) + " row plan";
    if (overlap || !copy) {
        std::fprintf(stderr, "[TRACE_BATCH_DIFF] %s: not armed (%s)\n", plan.c_str(),
                     overlap ? "BANZ_TILE_OVERLAP=1 pipelines the tiles; set it to 0" : "no host copy");
        return nullptr;
    }
    std::fprintf(stderr, "[TRACE_BATCH_DIFF] armed: %s, two like rows compared after every record but tile records\n",
                 plan.c_str());
    auto t  = std::make_shared<BatchDiffTrace>();
    t->rows = rows;
    return t;
}

void add_trace_hooks(StepOpHooks& h, std::shared_ptr<BatchDiffStep> s) {
    auto inner_sync  = h.sync_after;
    auto inner_after = h.after;
    h.sync_after     = [inner_sync, s](const OpDispatchRecord& op) {
        return (inner_sync && inner_sync(op)) || traced(*s, op);
    };
    h.after = [inner_sync, inner_after, s](const OpDispatchRecord& op, std::string* err) {
        if (inner_sync && inner_sync(op) && inner_after && !inner_after(op, err)) return false;
        if (traced(*s, op)) check_after(*s, op);
        return true;
    };
}

RowDiff row_diff(const uint8_t* a, const uint8_t* b, size_t bytes, ge::TpcTensorDataType dtype) {
    RowDiff      d;
    const size_t vb = value_bytes(dtype);
    if (vb == 0u || a == nullptr || b == nullptr) return d;
    d.values = bytes / vb;
    for (size_t i = 0; i < d.values; ++i) {
        if (std::memcmp(a + i * vb, b + i * vb, vb) == 0) continue;
        d.first   = d.differ == 0u ? i : d.first;
        d.differ += 1u;
        d.max_abs = std::max(d.max_abs, abs_diff(value_at(a + i * vb, dtype), value_at(b + i * vb, dtype)));
    }
    return d;
}

std::string batch_diff_report() {
    const std::lock_guard<std::mutex> lock(batch_diff_mutex());
    return batch_diff_line();
}

SkipPlan build_skip_plan(const StepExecTrace& trace, const SkipLookupFn& lookup) {
    SkipPlan p;
    p.at.reserve(trace.ops.size());
    for (const OpDispatchRecord& op : trace.ops) {
        uint32_t  first = 0u, last = 0u;
        SkipEntry e{};
        if (lookup && lookup(op, first, last)) {
            e = SkipEntry{op.layer_idx, first, last, 1u, std::hash<std::string>{}(op.op_name)};
        }
        p.at.push_back(e);
        if (p.at.back().layer >= 0) p.layers = std::max(p.layers, static_cast<uint32_t>(p.at.back().layer) + 1u);
    }
    for (size_t i = p.at.size(); i-- > 0u;) {
        if (p.at[i].layer < 0) continue;
        const bool joined = i + 1u < p.at.size() && same_span(p.at[i], p.at[i + 1u]);
        p.at[i].rest      = joined ? p.at[i + 1u].rest + 1u : 1u;
        p.blocks += joined ? 0u : 1u;
    }
    return p;
}

StepOpHooks make_sparse_op_hooks(const std::shared_ptr<const SkipPlan>& skips, const act::ActivationPlan* plan,
                                 uint64_t arena_va, const HostCopy& copy, const char* router_op,
                                 std::function<void(size_t layer, const std::vector<int32_t>& ids)> on_picks,
                                 std::function<bool(size_t layer, uint32_t first, uint32_t last)>   covers) {
    auto s = std::make_shared<SparseStepState>();
    s->skips    = skips;
    s->plan     = plan;
    s->arena_va = arena_va;
    s->copy     = copy;
    s->read.assign(skips->layers, 0u);
    s->on_picks = std::move(on_picks);
    s->covers   = std::move(covers);
    const std::string rop(router_op ? router_op : "moe_route");
    StepOpHooks       h;
    h.sync_after = [rop](const OpDispatchRecord& op) { return op.layer_idx >= 0 && op.op_name == rop; };
    h.after      = [s](const OpDispatchRecord& op, std::string* err) { return read_picks(*s, op, err); };
    h.skip       = [s](const OpDispatchRecord& op) { return skips_op(*s, op); };
    h.block      = [s](const OpDispatchRecord& op) {
        const SkipEntry* e = skip_entry(*s, op);
        return e != nullptr ? e->rest : 0u;
    };
    return h;
}

bool tile_buffer_bytes(uint64_t sram_bytes, const char* env_var, const char* label, uint64_t& out, std::string* err) {
    if (!env_tile_bytes(env_var, label, out, err)) return false;
    if (out == 0u) out = auto_tile_bytes(sram_bytes);
    return true;
}

bool compile_model_graph(const std::string& spec_path, const char* kernel_mode_env, KernelModeKind kernel_mode,
                         const char* label, uint32_t world, uint32_t rank,
                         const std::function<void(ge::ModelGraphSpec&)>& customize_spec,
                         const std::function<void(ge::CompileOptions&)>& customize_opts, ge::LayerGraph& out,
                         std::string* err) {
    const std::string tag = label ? std::string(label) : std::string("driver");
    ge::ModelGraphSpec spec{};
    std::string        why;
    if (!ge::ModelGraphSpec::load_file(spec_path, spec, &why)) {
        return fail(err, tag + ": spec " + spec_path + " does not load: " + why);
    }
    if (customize_spec) customize_spec(spec);
    ge::CompileOptions copts{};
    if (customize_opts) customize_opts(copts);
    ge::CompileVerificationReport rep{};
    bool                          ok = false;
    {
        const std::lock_guard<std::mutex> lock(kernel_mode_lock());
        const KernelModeEnv               mode(kernel_mode_env, kernel_mode);
        ok = ge::LayerGraph::compile(spec, copts, out, &rep) && rep.ok;
    }
    if (!ok) {
        return fail(err, tag + ": graph does not compile at TP" + std::to_string(world) + " rank " +
                             std::to_string(rank) + " (" + std::to_string(rep.missing_kernels.size()) +
                             " missing kernels): " + first_errors(rep.errors));
    }
    return true;
}

bool resolve_tile_config(uint64_t sram_base, uint64_t sram_bytes, const char* tile_env, const char* label,
                         TileConfig& cfg, std::string* err) {
    const auto [base, bytes] = sram_window(sram_base, sram_bytes);
    (void)base;
    if (cfg.buffer_bytes == 0u && !tile_buffer_bytes(bytes, tile_env, label, cfg.buffer_bytes, err)) return false;
    if (cfg.tile_overlap < 0) cfg.tile_overlap = env_is("BANZ_TILE_OVERLAP", "1") ? 1 : 0;
    return true;
}

bool init_step_executor(const ge::LayerGraph& graph, ge::MmeDescriptorCache& mme, ge::TpcKernelRegistry& reg,
                        uint64_t sram_base, uint64_t sram_bytes, uint64_t buffer_bytes, uint32_t world, uint32_t rank,
                        bool prepared_launches, const char* label, const char* tile_env,
                        std::unique_ptr<ge::SramArena>& sram_out, std::array<uint64_t, 2>& slots_out,
                        std::unique_ptr<StepExecutor>& exec_out, std::string* err) {
    const std::string tag    = label ? std::string(label) : std::string("driver");
    const auto [base, bytes] = sram_window(sram_base, sram_bytes);
    sram_out                 = std::make_unique<ge::SramArena>(base, bytes);
    for (uint64_t& slot : slots_out) {
        const std::optional<uint64_t> va = sram_out->alloc(buffer_bytes);
        if (!va.has_value()) {
            return fail(err, tag + ": the SRAM window of " + std::to_string(bytes) +
                                 " B has no room for two tile buffers of " + std::to_string(buffer_bytes) +
                                 " B (lower " + (tile_env ? tile_env : "tile budget") + ")");
        }
        slot = *va;
    }
    StepExecConfig cfg{};
    if (cfg.enable_sram_ping_pong) {
        return fail(err, tag + ": the executor's SRAM ping-pong banks would overlap the tile buffers; "
                               "run with enable_sram_ping_pong off");
    }
    cfg.world_size              = world;
    cfg.rank                    = rank;
    cfg.enable_mme_rmw_residual = false;
    cfg.enable_split_k_mme      = false;
    cfg.enable_dual_step_ab     = false;
    cfg.enable_mme_fp8_out      = false;
    cfg.use_prepared_launches   = prepared_launches;
    exec_out                    = std::make_unique<StepExecutor>(graph, mme, reg, *sram_out, cfg);
    return true;
}

bool hidden_tap_buffers(const std::vector<uint32_t>& executed, const std::vector<uint32_t>& targets,
                        std::vector<std::string>& out, std::string* err) {
    out.clear();
    for (const uint32_t layer : targets) {
        const auto it = std::find(executed.begin(), executed.end(), layer);
        if (it == executed.end()) return fail(err, "target layer " + std::to_string(layer) + " is not compiled");
        if (it == executed.begin()) {
            return fail(err, "target layer " + std::to_string(layer) +
                                 " is the first compiled layer (its streams are the embedding's, no layer output holds them)");
        }
        out.push_back("L" + std::to_string(*(it - 1)) + ".hc");
    }
    return true;
}

bool pin_buffers(act::ActivationPlan& plan, const std::vector<std::string>& names, std::string* err) {
    std::vector<act::PlannedBuffer*> picked;
    for (const std::string& name : names) {
        auto it = std::find_if(plan.buffers.begin(), plan.buffers.end(),
                               [&name](const act::PlannedBuffer& b) { return b.name == name; });
        if (it == plan.buffers.end()) return fail(err, "no planned buffer " + name);
        if (it->kind != act::Role::Out) return fail(err, name + " is not written in the step");
        if (std::find(picked.begin(), picked.end(), &*it) == picked.end()) picked.push_back(&*it);
    }
    uint64_t end = pin_align(plan.arena_bytes);
    for (act::PlannedBuffer* b : picked) {
        b->offset = end;
        end       = pin_align(end + b->bytes);
    }
    plan.arena_bytes = picked.empty() ? plan.arena_bytes : end;
    return true;
}

std::string stage_tensor_name(const std::string& name, uint32_t backbone_layers) {
    static const std::string kLayers    = "layers.";
    constexpr size_t         kMaxDigits = 9u;
    if (name.rfind(kLayers, 0) != 0u) return name;
    const size_t dot = name.find('.', kLayers.size());
    const size_t len = dot == std::string::npos ? 0u : dot - kLayers.size();
    if (len == 0u || len > kMaxDigits) return name;
    const std::string digits = name.substr(kLayers.size(), len);
    if (!std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return name;
    const unsigned long layer = std::stoul(digits);
    if (layer < backbone_layers) return name;
    return "mtp." + std::to_string(layer - backbone_layers) + name.substr(dot);
}

uint32_t stage_backbone_layers(const ge::LayerGraph& graph, uint32_t default_stages) noexcept {
    const uint32_t layers = graph.spec().num_hidden_layers;
    if (graph.options().dspark_graph == ge::DsparkGraph::Backbone) return layers;
    return layers >= default_stages ? layers - default_stages : 0u;
}

StageRing::StageRing(uint32_t ring, uint32_t window)
    : ring_(std::max(1u, ring)), window_(window), pos_(ring_, -1) {}

void StageRing::reset() {
    std::fill(pos_.begin(), pos_.end(), -1);
}

void StageRing::truncate_from(int32_t pos) {
    for (int32_t& slot_p : pos_) {
        if (slot_p >= pos) slot_p = -1;
    }
}

void StageRing::committed(int32_t first, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const int64_t p = int64_t(first) + i;
        if (p >= 0 && p <= std::numeric_limits<int32_t>::max()) pos_[size_t(p % ring_)] = static_cast<int32_t>(p);
    }
}

void StageRing::drafted(int32_t first, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const int64_t p = int64_t(first) + i;
        if (p >= 0) pos_[size_t(p % ring_)] = -1;
    }
}

void StageRing::invalidate_rows(const std::vector<uint32_t>& rows) {
    for (const uint32_t r : rows) {
        if (r < ring_) pos_[r] = -1;
    }
}

bool StageRing::holds(int32_t p) const noexcept {
    return p >= 0 && pos_[size_t(p) % ring_] == p;
}

bool StageRing::format_draft_lists(int32_t p, uint32_t block, uint32_t width,
                                   const std::vector<uint32_t>& active_ring_rows, uint32_t window_len,
                                   std::vector<int32_t>& meta, std::vector<int32_t>& list, std::string* err) const {
    std::vector<int32_t> row;
    for (size_t i = 0; i < active_ring_rows.size(); ++i) {
        const uint32_t r     = active_ring_rows[i];
        const bool     draft = i >= window_len;
        if (draft || pos_[r] == p - int32_t(window_len) + int32_t(i)) row.push_back(int32_t(r));
    }
    if (row.size() > width) {
        return fail(err, "stage draft lists: " + std::to_string(row.size()) + " entries past the list width " +
                             std::to_string(width));
    }
    const int32_t entries = int32_t(row.size());
    row.resize(width, -1);
    meta.clear();
    list.clear();
    for (uint32_t j = 0; j < block; ++j) {
        meta.insert(meta.end(), {int32_t(ring_), p + int32_t(j), 0, entries});
        list.insert(list.end(), row.begin(), row.end());
    }
    return true;
}

TapLog::TapLog(uint32_t width, uint32_t ring)
    : width_(width), ring_(std::max(1u, ring)), pos_(ring_, -1), rows_(size_t(ring_) * width, 0u) {}

void TapLog::reset() {
    std::fill(pos_.begin(), pos_.end(), -1);
}

void TapLog::truncate_from(int32_t pos) {
    for (int32_t& slot_p : pos_) {
        if (slot_p >= pos) slot_p = -1;
    }
}

void TapLog::put(int32_t p, std::span<const uint16_t> row) {
    if (p < 0 || row.size() != width_) return;
    const size_t at = size_t(p) % ring_;
    pos_[at]        = p;
    std::copy(row.begin(), row.end(), rows_.begin() + std::ptrdiff_t(at * width_));
}

const uint16_t* TapLog::row(int32_t p) const noexcept {
    if (p < 0 || pos_[size_t(p) % ring_] != p) return nullptr;
    return rows_.data() + (size_t(p) % ring_) * width_;
}

bool TapLog::gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const {
    out.clear();
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t* r = row(first + int32_t(i));
        if (r == nullptr) {
            out.clear();
            return false;
        }
        out.insert(out.end(), r, r + width_);
    }
    return true;
}

std::vector<std::pair<int32_t, uint32_t>> stage_commit_runs(const StageRing& ring, const TapLog& log, int32_t end,
                                                            uint32_t max_rows) {
    std::vector<std::pair<int32_t, uint32_t>> runs;
    const uint32_t                            cap = std::max(1u, max_rows);
    for (int32_t q = std::max(0, end - int32_t(ring.window())); q < end; ++q) {
        if (ring.holds(q) || log.row(q) == nullptr) continue;
        const bool joins = !runs.empty() && runs.back().first + int32_t(runs.back().second) == q &&
                           runs.back().second < cap;
        if (joins) {
            ++runs.back().second;
        } else {
            runs.emplace_back(q, 1u);
        }
    }
    return runs;
}

void top_candidates(std::span<const float> row, uint32_t k, std::vector<int32_t>& ids, std::vector<float>& vals) {
    ids.clear();
    vals.clear();
    if (k == 0u || row.empty()) return;
    struct Cand {
        float   val;
        int32_t id;
    };
    const auto worse = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    const auto better = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<Cand> heap;
    heap.reserve(std::min<size_t>(k, row.size()));
    const size_t nrows = row.size();
    for (size_t i = 0u; i < nrows; ++i) {
        const float x = row[i];
        if (!std::isfinite(x)) continue;
        const int32_t id = static_cast<int32_t>(i);
        if (heap.size() < k) {
            heap.push_back(Cand{x, id});
            if (heap.size() == k) std::make_heap(heap.begin(), heap.end(), worse);
        } else {
            const Cand& worst = heap.front();
            if (x > worst.val || (x == worst.val && id < worst.id)) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = Cand{x, id};
                std::push_heap(heap.begin(), heap.end(), worse);
            }
        }
    }
    std::sort(heap.begin(), heap.end(), better);
    ids.resize(heap.size());
    vals.resize(heap.size());
    for (size_t i = 0u; i < heap.size(); ++i) {
        ids[i]  = heap[i].id;
        vals[i] = heap[i].val;
    }
}

bool load_pair_head_tables(const std::string& rank_file, uint32_t stages, uint32_t vocab, uint32_t rank,
                           const char* label, PairHeadTables& out, std::string* err) {
    out = PairHeadTables{};
    std::string           why;
    const std::string     head  = "mtp." + std::to_string(stages - 1u) + ".markov_head.";
    const load::PackTable table = load::pack_table(rank_file, &why);
    const std::string     tag   = label ? std::string(label) : std::string("pair head");
    if (table == nullptr) return fail(err, tag + ": " + rank_file + ": " + why);
    if (!read_pair_tensor(*table, head + "embed.weight", vocab, rank, label, out.embed, err) ||
        !read_pair_tensor(*table, head + "head.weight", vocab, rank, label, out.head, err)) {
        out = PairHeadTables{};
        return false;
    }
    out.rank  = rank;
    out.vocab = vocab;
    return true;
}

bool upload_i32_buffer(weights::DmaOps& ops, const std::vector<int32_t>& values, uint64_t& va, std::string* err) {
    const uint64_t bytes  = values.size() * sizeof(int32_t);
    uint64_t       ticket = 0u;
    if (bytes == 0u || bytes > ops.chunk_bytes) return fail(err, "the owner table does not fit a staging chunk");
    if (!ops.alloc(bytes, va, err)) return false;
    std::memcpy(ops.staging(0u), values.data(), bytes);
    return ops.submit_h2d(0u, va, bytes, ticket, err) && ops.wait(ticket, err);
}

bool load_tpc_build(const std::string& elf_dir, const char* build, const char* name, const char* label,
                    ge::TpcKernelRegistry& reg, std::string* err) {
    const std::string path = elf_dir + "/" + build + ".o";
    const auto        img  = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
    if (!img.has_value()) return fail(err, std::string(label ? label : "kernels") + ": " + path + " is missing or holds .rodata");
    return reg.register_image(*img, 0x1000ull, err, nullptr);
}

bool load_card_kernels_generic(ge::DirectScalCard& card, const std::string& elf_dir, ge::TpcKernelRegistry& reg,
                               ge::HbmAlloc& arena, bool fp4_kv, const char* full_sink_kernel,
                               const char* bf16_stage_sink_kernel,
                               const std::array<std::pair<const char*, const char*>, 3>& fp4_builds,
                               const std::function<bool(const std::string&, ge::TpcKernelRegistry&, bool, std::string*)>&
                                   load_lean_cb,
                               const char* label, std::string* err) {
    const std::string tag    = label ? std::string(label) : std::string("kernels");
    size_t            loaded = 0u;
    std::string       why;
    if (!reg.reload_from_dir(elf_dir, {}, 0x1000ull, &loaded, &why, nullptr)) {
        return fail(err, tag + ": " + elf_dir + ": " + why);
    }
    if (fp4_kv) {
        if (const ge::TpcKernelSlot* bf16 = reg.find(full_sink_kernel);
            bf16 != nullptr && bf16->loaded && !bf16->image.text_bytes.empty()) {
            ge::TpcKernelImage stage_img = bf16->image;
            stage_img.name               = bf16_stage_sink_kernel;
            if (!reg.register_image(stage_img, 0x1000ull, err, nullptr)) return false;
        }
        for (const auto& [name, build] : fp4_builds) {
            if (!load_tpc_build(elf_dir, build, name, label, reg, err)) return false;
        }
    }
    if (load_lean_cb && !load_lean_cb(elf_dir, reg, fp4_kv, err)) return false;
    if (key_search::list_squeeze_needed() &&
        !load_tpc_build(elf_dir, ge::kKeyListSqueezeKernel, ge::kKeyListSqueezeKernel, label, reg, err)) {
        return false;
    }
    if (!ge::upload_tpc_registry_to_hbm(card, reg, arena, &why)) return fail(err, tag + ": upload: " + why);
    return true;
}

const act::PlannedBuffer* collective_x(const act::ActivationPlan& plan, const OpDispatchRecord& rec) {
    return chain::collective_buffer(plan, rec);
}

CollectiveCb rank_order_collective(const act::ActivationPlan& plan, uint64_t arena_va, uint32_t rank,
                                   RankOrderReduce& reduce, HostCopy copy) {
    const act::ActivationPlan* p = &plan;
    return [p, arena_va, rank, &reduce, copy = std::move(copy), host = std::vector<uint8_t>()](
               const OpDispatchRecord& rec, uint64_t, std::string* err) mutable {
        const act::PlannedBuffer* x  = collective_x(*p, rec);
        const bool                ok = x != nullptr && (x->dtype == ge::kTpcDtBf16 || x->dtype == ge::kTpcDtFp32);
        if (!ok) {
            reduce.abort();
            return fail(err, "collective " + rec.op_name + ": no planned BF16 or FP32 X buffer");
        }
        host.resize(x->bytes);
        const uint64_t    va = arena_va + x->offset;
        const ReduceDtype dt = x->dtype == ge::kTpcDtBf16 ? ReduceDtype::Bf16 : ReduceDtype::Fp32;
        if (!copy(va, host.data(), host.size(), false, err)) {
            reduce.abort();
            return false;
        }
        if (!reduce.all_reduce(rank, host.data(), host.size(), dt, err)) return false;
        return copy(va, host.data(), host.size(), true, err);
    };
}

}  // namespace banz::core::direct
