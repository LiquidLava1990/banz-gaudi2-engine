// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/direct_scal.hpp"

#include "decoder_shape.hpp"

#include "banz/core/decoder/decoder_routes.hpp"
#include "banz/core/decoder/step_forms.hpp"
#include "banz/core/step_fusions.hpp"
#include "banz/rope_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <string_view>

namespace banz::core::decoder {
namespace {

constexpr char kPieceWeighLive[] = "core_piece_weigh_live_bf16";

constexpr char kPieceWeighFp8[] = "core_piece_weigh_live_f8";
constexpr char kGatherVFp8[] = "core_kv_gather_v_fp8";

std::string_view weigh_f8_mode() {
    const char* value = std::getenv("BANZ_CORE_DECODER_WEIGH_F8");
    return value ? value : "";
}

bool weigh_f8_asked(bool packed_only = false) {
    const auto mode = weigh_f8_mode();
    return mode == "fp8" || mode == "fp8_all" || (!packed_only && mode == "1");
}

// Addresses for a plan without a card (plan_only): far apart, never launched.
constexpr uint64_t kPlanArena = 0x0000004000000000ull, kPlanSide = 0x0000007000000000ull,
                   kPlanKv = 0x0000008000000000ull, kPlanRope = 0x0000007800000000ull;

constexpr uint32_t kUsualKeys    = 2048u;  // of a full layer, where layouts are weighed (plan_checks)
constexpr uint32_t kWaveRowsMost = 24u;  // up to here a step may take a row count of full attention waves

// The headers of the kernels' arguments and lists name them on their own; the registry takes a name of its list only.
static_assert(std::string_view(ge::kFusedGateQuantKernel) == binders::kFusedSigmoidMulRowQuantKernel);
static_assert(std::string_view(ge::kFusedNormQuantKernel) == binders::kFusedScaleNormRowQuantKernel);
static_assert(std::string_view(ge::kArgmaxPartKernel) == oncard::kArgmaxPartKernel);
static_assert(std::string_view(ge::kArgmaxFinishKernel) == oncard::kArgmaxFinishKernel);

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "decoder: " + why;
    return false;
}

std::string first_errors(const std::vector<std::string>& errors) {
    std::string out;
    for (size_t i = 0u; i < errors.size() && i < 4u; ++i) out += (i > 0u ? "; " : "") + errors[i];
    return out;
}

ge::CompileOptions compile_options(const RankOptions& o) {
    ge::CompileOptions c;
    c.world_size          = o.world;
    c.rank                = o.rank;
    c.batch_rows          = o.max_rows;
    c.context_len         = o.context;
    c.max_concurrent_seqs = o.slots;
    c.max_draft_k         = 0u;
    c.sram_base_addr      = o.sram_base;
    c.sram_size_bytes     = o.sram_bytes;
    c.strict_spec         = o.strict_spec;
    c.layer_ids           = o.layers;
    return c;
}

// GEMMs in node order, nothing fused or split: what the route table describes.
StepExecConfig executor_config(const RankOptions& o) {
    StepExecConfig cfg{};
    cfg.world_size              = o.world;
    cfg.rank                    = o.rank;
    cfg.enable_mme_rmw_residual = false;
    cfg.enable_split_k_mme      = false;
    cfg.enable_dual_step_ab     = false;
    cfg.enable_mme_fp8_out      = false;
    cfg.enable_sram_ping_pong   = false;
    // Kept off because try_chains() records via StepRecorder (decoder_chain.hpp:78-96), which returns false on
    // prepare_* and launch_prepared_sync. Live steps run as prepared StepChains when BANZ_CORE_TP_STEP_CHAIN is on,
    // so the one-time staged_launches warning (step_executor.cpp:3255) fires during chain recording.
    cfg.use_prepared_launches   = false;
    cfg.enable_layer_timing     = o.time_launches;
    return cfg;
}

}  // namespace

namespace {
bool load_named_kernels(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::span<const char* const> names,
                        std::string* err) {
    for (const char* name : names) {
        const std::string path = elf_dir + "/" + name + ".o";
        const auto        img  = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        if (!img.has_value()) return fail(err, path + " is missing, too large or holds .rodata");
        if ((std::string_view(name) == kGatherVFp8 || std::string_view(name) == kPieceWeighFp8) &&
            (!img->has_metadata || img->special_function_used)) return fail(err, path + " needs SFU-free metadata");
        if (!reg.register_image(*img, 0x1000ull, err)) return false;
    }
    return true;
}

// Kernels a switch can do without: one that does not load is named in the log, and the steps stay as without the switch.
void load_if_there(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::initializer_list<const char*> names) {
    for (const char* const& name : names) {
        std::string why;
        if (load_named_kernels(reg, elf_dir, {&name, 1u}, &why)) continue;
        std::fprintf(stderr, "[WARN] %s; the steps run without %s\n", why.c_str(), name);
    }
}
}  // namespace

bool load_decoder_kernels(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::string* err) {
    std::vector<const char*> names(ge::kRowDecoderTpcKernels.begin(), ge::kRowDecoderTpcKernels.end());
    StepFusions              fuse;
    if (!step_fusions_from("", fuse, err)) return false;
    if (fuse.norms) names.push_back(ge::kNormAddNormKernel);
    if (fuse.quant) names.push_back(ge::kRowQuantCutKernel);
    if (fuse.act) names.push_back(ge::kScaledRowQuantKernel);
    if (fuse.plain) names.push_back(ge::kRowQuantPlainKernel);
    if (matrix_attention_asked()) names.insert(names.end(), {matrix_tile_kernel(merge_lines_asked()), kMatrixSoftmaxKernel});
    if (matrix_attention_asked() && piece_attention_asked()) names.insert(names.end(), {ge::kPiecePairsKernel, ge::kPieceAttnKernel});
    if (!load_named_kernels(reg, elf_dir, names, err)) return false;
    if (weigh_f8_asked() && matrix_attention_asked() && piece_attention_asked()) {
        load_if_there(reg, elf_dir, {kPieceWeighLive});
        if (weigh_f8_asked(true)) load_if_there(reg, elf_dir, {kPieceWeighFp8, kGatherVFp8});
    }
    if (oncard::oncard_sample_from_env()) load_if_there(reg, elf_dir, {oncard::kArgmaxPartKernel, oncard::kArgmaxFinishKernel});
    if (fused_qkv_from_env()) load_if_there(reg, elf_dir, {qkv::name});
    if (binders::fused_row_quant_f8_from_env()) {
        load_if_there(reg, elf_dir, {binders::kFusedSigmoidMulRowQuantKernel, binders::kFusedScaleNormRowQuantKernel,
                                      fused_quant_kernel(FusedQuantKind::PostNorm)});
    }
    return true;
}

bool load_block_drafter_kernels(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::string* err) {
    if (!load_named_kernels(reg, elf_dir, ge::kBlockDrafterTpcKernels, err)) return false;
    if (spec_tree::spec_tree_oncard_from_env()) load_if_there(reg, elf_dir, {kSpecTreeVerifyKernel});  // missing: the host verifies
    return true;
}

std::vector<std::string> decoder_kernel_names() {
    std::vector<std::string> names(ge::kCanonicalTpcKernels.begin(), ge::kCanonicalTpcKernels.end());
    names.insert(names.end(), ge::kRowDecoderTpcKernels.begin(), ge::kRowDecoderTpcKernels.end());
    names.push_back(ge::kNormAddNormKernel);
    names.push_back(ge::kRowQuantCutKernel);
    names.insert(names.end(), {kMatrixTileKernel, kMatrixSoftmaxKernel});
    names.insert(names.end(), ge::kBlockDrafterTpcKernels.begin(), ge::kBlockDrafterTpcKernels.end());
    names.insert(names.end(), {ge::kScaledRowQuantKernel, ge::kRowQuantPlainKernel, kMatrixLinesKernel, ge::kPiecePairsKernel, ge::kPieceAttnKernel});
    names.insert(names.end(), {oncard::kArgmaxPartKernel, oncard::kArgmaxFinishKernel});
    names.insert(names.end(), {binders::kFusedSigmoidMulRowQuantKernel, binders::kFusedScaleNormRowQuantKernel,
                               fused_quant_kernel(FusedQuantKind::PostNorm)});
    if (weigh_f8_asked() && matrix_attention_asked() && piece_attention_asked()) {
        names.push_back(kPieceWeighLive);
        if (weigh_f8_asked(true)) names.insert(names.end(), {kPieceWeighFp8, kGatherVFp8});
    }
    return names;
}

bool placeholder_kernels(ge::TpcKernelRegistry& reg, uint64_t va, std::string* err) {
    for (const std::string& name : decoder_kernel_names()) {
        ge::TpcKernelImage img;
        img.name     = name;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        if (!reg.register_image(img, va, err)) return false;
        va += 512u;
    }
    return true;
}

namespace {
uint64_t next_window_epoch() noexcept {
    static std::atomic<uint64_t> epoch{0};
    return epoch.fetch_add(1, std::memory_order_relaxed) + 1;
}
}  // namespace

DecoderRank::DecoderRank() : window_(next_window_epoch()) {}
DecoderRank::~DecoderRank() = default;

bool DecoderRank::compile(const ge::ModelGraphSpec& spec, const RankOptions& opts, std::string* err) {
    if (sram_ != nullptr) return fail(err, "compile runs once");
    if (!spec.row_decoder()) return fail(err, "the spec's architecture.step_lowering is not row_decoder");
    if (opts.max_rows == 0u || opts.slots == 0u || opts.context == 0u) return fail(err, "0 rows, slots or context");
    ge::CompileVerificationReport rep{};
    if (!ge::LayerGraph::compile(spec, compile_options(opts), graph_, &rep) || !rep.ok) {
        return fail(err, "the graph does not compile: " + first_errors(rep.errors));
    }
    opts_        = opts;
    routes_      = decoder_routes(spec);
    matrix_attn_ = matrix_attention_asked();
    attn_pick_   = attention_pick_asked();
    merge_lines_ = merge_lines_asked();
    key_quarters_ = key_quarters_asked();
    piece_attn_  = matrix_attn_ && piece_attention_asked();
    weigh_f8_    = piece_attn_ && weigh_f8_asked();
    whole_steps_ = whole_steps_asked();
    StepFusions fuse;
    const char* cut = std::getenv("BANZ_CORE_DECODER_MATRIX_CUT");
    if (!step_fusions_from("", fuse, err) || !matrix_cut_from(cut != nullptr ? cut : "", matrix_cut_, err)) return false;
    join_quants_ = fuse.act;
    oncard_sample_ = oncard::oncard_sample_from_env();
    qkv_live_      = fused_qkv_from_env();
    step_levels_ = step_levels_asked();
    // Room for the copies that fill groups of rows: a group and the chats' rows more. The tables above are per step size.
    if (matrix_attn_ && opts.row_buckets) opts_.max_rows += kSharedRows + opts.slots;
    kv_          = make_kv_plan(graph_, opts.context, opts.slots, opts_.max_rows, opts.keep_rows);
    sram_   = std::make_unique<ge::SramArena>(opts.sram_base, opts.sram_bytes);
    draft_matrix_ = drafter_matrix_asked();
    seat_sizes_   = opts.block_drafts && drafter_seat_sizes_asked();
    if (draft_matrix_ && !matrix_attn_) return fail(err, "BANZ_CORE_DRAFTER_MATRIX_ATTN needs BANZ_CORE_DECODER_MATRIX_ATTN");
    if (shared_checks_asked() && !attn_pick_) return fail(err, "BANZ_CORE_DECODER_SHARED_CHECKS needs BANZ_CORE_DECODER_MATRIX_ATTN=pick");
    if (whole_waves_asked() && !shared_checks_asked()) return fail(err, "BANZ_CORE_DECODER_WHOLE_WAVES needs BANZ_CORE_DECODER_SHARED_CHECKS");
    if (shared_checks_asked() && opts.row_buckets) plan_checks();
    if (seat_sizes_) std::fprintf(stderr, "[INFO] draft sizes: rank %u, calls for %u, %u and %u blocks too\n", opts.rank, run_seats(3u), run_seats(5u), run_seats(9u));
    return !opts.block_drafts || drafter_fits(err);
}

// What the layouts of checking steps are weighed by: the attention of the window layers and of the full ones.
void DecoderRank::plan_checks() {
    SharedChecks::Facts f;
    for (const bool window : {true, false}) {
        SharedChecks::Kind k;
        for (const ge::LayerPlan& lp : graph_.layers()) {
            for (const ge::LayerOpNode& op : lp.ops) {
                const auto*    a     = std::get_if<ge::OpAttentionPayload>(&op.payload);
                const KvLayer* layer = kv_.find(static_cast<int32_t>(lp.logical_layer_id));
                if (a == nullptr || a->merge || layer == nullptr || layer->window != window) continue;
                ++k.layers;
                k.step.heads = a->num_q_heads_local, k.step.kv_heads = a->num_kv_heads_local, k.step.head_dim = a->head_dim;
                if (window) k.step.ring = {a->sliding_window, kv_.ring_rows(true)};
            }
        }
        if (k.layers == 0u) continue;
        k.keys              = window ? k.step.ring.window : std::min(kUsualKeys, kv_.full_rows);
        k.step.sram_bytes   = opts_.sram_bytes;
        k.step.window_tile  = attn_pick_;
        k.step.merge_spread = merge_spread_asked();
        k.step.merge_lines  = merge_lines_;
        f.kinds.push_back(std::move(k));
    }
    f.rates       = attention::kGroupedRatesPages;
    f.most        = opts_.max_rows;
    const bool waves = whole_waves_asked();
    f.singles_run    = [this, waves](uint32_t rows) {
        return waves ? std::max(run_rows(rows), std::min(attention::grouped_wave_rows(rows, kv_.heads), opts_.slots)) : run_rows(rows);
    };
    if (waves) std::fprintf(stderr, "[INFO] decoder whole waves: rank %u, 1 row alone beside groups runs as %u\n", opts_.rank, f.singles_run(1u));
    checks_       = std::make_unique<SharedChecks>(std::move(f));
}

// A block drafter reads whole streams after its layers and borrows the head, so: one card, FP8 matrices, and a layer after
// the last one it reads (the last layer's stream holds only the rows with logits).
bool DecoderRank::drafter_fits(std::string* err) const {
    const ge::BlockDrafterSpec& d = graph_.spec().decode_loop.speculation.block_drafter;
    if (!d.enabled()) return fail(err, "drafts are asked for, the spec has no block_drafter");
    if (opts_.world != 1u) return fail(err, "a block drafter runs on one card, not on " + std::to_string(opts_.world));
    if (ge::select_mme_dtype(graph_.spec().hf_quantization) != ge::MmeDType::FP8_143) {
        return fail(err, "a block drafter borrows an FP8 head, the spec's matrices are BF16");
    }
    uint32_t last = 0u;
    size_t   seen = 0u;
    for (const ge::LayerPlan& lp : graph_.layers()) {
        last = std::max(last, lp.logical_layer_id);
        seen += std::count(d.target_layer_ids.begin(), d.target_layer_ids.end(), lp.logical_layer_id);
    }
    return (seen == d.target_layer_ids.size() && d.target_layer_ids.back() < last) ||
           fail(err, "the block drafter reads a layer that does not run, or the last one");
}

// The words of the head GEMM this rank computes, blocks past the vocabulary's end included.
uint32_t DecoderRank::head_words() const noexcept {
    for (const ge::LayerOpNode& op : graph_.epilogue_ops()) {
        if (const auto* mp = std::get_if<ge::OpMmeGemmPayload>(&op.payload)) return mp->shape.n;
    }
    return 0u;
}

uint32_t DecoderRank::logits_per_row() const noexcept {
    const uint32_t words = head_words(), begin = opts_.rank * words, vocab = graph_.spec().vocab_size;
    return begin < vocab ? std::min(words, vocab - begin) : 0u;
}

// ------------------------------------------------------------------------------------------------ memory

bool DecoderRank::put(uint64_t va, const void* data, uint64_t bytes, std::string* err) {
    const auto* from = static_cast<const uint8_t*>(data);
    for (uint64_t off = 0u; off < bytes; off += ops_.chunk_bytes) {
        const uint64_t n      = std::min(ops_.chunk_bytes, bytes - off);
        uint64_t       ticket = 0u;
        std::memcpy(ops_.staging(0u), from + off, n);
        if (!ops_.submit_h2d(0u, va + off, n, ticket, err) || !ops_.wait(ticket, err)) return false;
    }
    return true;
}

// One run of pieces that meet end to end: laid side by side in the staging buffer when they fit one chunk, else joined
// on the host and sent as one put. The card gets the same bytes at the same addresses as piece by piece.
bool DecoderRank::put_run(std::span<const HostPiece> run, std::string* err) {
    if (run.size() == 1u) return put(run.front().va, run.front().data, run.front().bytes, err);
    const uint64_t first = run.front().va, bytes = run.back().va + run.back().bytes - first;
    if (bytes > ops_.chunk_bytes) {
        std::vector<uint8_t> joined(bytes);
        for (const HostPiece& p : run) std::memcpy(joined.data() + (p.va - first), p.data, p.bytes);
        return put(first, joined.data(), bytes, err);
    }
    auto* staged = static_cast<uint8_t*>(ops_.staging(0u));
    for (const HostPiece& p : run) std::memcpy(staged + (p.va - first), p.data, p.bytes);
    uint64_t ticket = 0u;
    return ops_.submit_h2d(0u, first, bytes, ticket, err) && ops_.wait(ticket, err);
}

// Pieces of different card memory, in address order; any two that overlap go up one by one in the given order, as before.
bool DecoderRank::put_pieces(std::vector<HostPiece> pieces, std::string* err) {
    std::erase_if(pieces, [](const HostPiece& p) { return p.bytes == 0u; });
    std::vector<HostPiece> sorted = pieces;
    std::sort(sorted.begin(), sorted.end(), [](const HostPiece& a, const HostPiece& b) { return a.va < b.va; });
    const auto overlap = [](const HostPiece& a, const HostPiece& b) { return b.va < a.va + a.bytes; };
    if (std::adjacent_find(sorted.begin(), sorted.end(), overlap) != sorted.end()) {
        for (const HostPiece& p : pieces) {
            if (!put(p.va, p.data, p.bytes, err)) return false;
        }
        return true;
    }
    for (size_t i = 0u; i < sorted.size();) {
        size_t j = i + 1u;
        while (j < sorted.size() && sorted[j].va == sorted[j - 1u].va + sorted[j - 1u].bytes) ++j;
        if (!put_run(std::span<const HostPiece>(sorted).subspan(i, j - i), err)) return false;
        i = j;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ host trace

namespace {
constexpr uint64_t kHostTraceSteps = 256u;  // a line a rank every so many steps

// Adds the microseconds since the last mark to a part of the trace; off, it reads no clock.
class HostLaps {
public:
    HostLaps(bool on, StepHostTrace& trace) : trace_(on ? &trace : nullptr) {
        if (trace_ != nullptr) mark_ = std::chrono::steady_clock::now();
    }
    void add(StepHostTrace::Part part) {
        if (trace_ == nullptr) return;
        const auto now = std::chrono::steady_clock::now();
        const auto us  = std::chrono::duration_cast<std::chrono::microseconds>(now - mark_).count();
        trace_->us[part].fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
        mark_ = now;
    }
    void skip() {  // a part nobody counts, a chain build
        if (trace_ != nullptr) mark_ = std::chrono::steady_clock::now();
    }

private:
    StepHostTrace*                        trace_ = nullptr;
    std::chrono::steady_clock::time_point mark_{};
};

double per(uint64_t us, uint64_t n) noexcept { return n == 0u ? 0.0 : double(us) / double(n); }

using HostCounts = std::array<uint64_t, StepHostTrace::kParts + 2u>;

HostCounts host_counts(const StepHostTrace& t) noexcept {
    HostCounts c{};
    for (size_t p = 0u; p < StepHostTrace::kParts; ++p) c[p] = t.us[p].load(std::memory_order_relaxed);
    c[StepHostTrace::kParts]      = t.steps.load(std::memory_order_relaxed);
    c[StepHostTrace::kParts + 1u] = t.drafts.load(std::memory_order_relaxed);
    return c;
}

// `now` less `since`: "[STEP_HOST_BREAKDOWN] rank R, <what>: ..." with means a step and a draft call.
std::string host_line(uint32_t rank, const char* what, const HostCounts& now, const HostCounts& since) {
    HostCounts d{};
    for (size_t i = 0u; i < d.size(); ++i) d[i] = now[i] - since[i];
    const uint64_t steps = d[StepHostTrace::kParts], drafts = d[StepHostTrace::kParts + 1u];
    char line[400];
    std::snprintf(line, sizeof line,
                  "[STEP_HOST_BREAKDOWN] rank %u, %s %llu steps: fill %.1f us, submit_wait %.1f us, readback %.1f us a step;"
                  " %llu drafts: draft_put %.1f us, draft_run %.1f us, draft_read %.1f us a call\n",
                  rank, what, (unsigned long long)steps, per(d[StepHostTrace::kFill], steps), per(d[StepHostTrace::kSubmitWait], steps),
                  per(d[StepHostTrace::kReadback], steps), (unsigned long long)drafts, per(d[StepHostTrace::kDraftPut], drafts),
                  per(d[StepHostTrace::kDraftRun], drafts), per(d[StepHostTrace::kDraftRead], drafts));
    return line;
}
}  // namespace

bool step_host_trace_asked() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("BANZ_CORE_STEP_HOST_TRACE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

StepHostTrace& step_host_trace(uint32_t rank) noexcept {
    static std::array<StepHostTrace, kTracedRanks> traces{};
    return traces[rank % kTracedRanks];
}

std::string step_host_lines() {
    std::string out;
    if (!step_host_trace_asked()) return out;
    for (uint32_t rank = 0u; rank < kTracedRanks; ++rank) {
        const HostCounts now = host_counts(step_host_trace(rank));
        if (now[StepHostTrace::kParts] + now[StepHostTrace::kParts + 1u] == 0u) continue;
        out += host_line(rank, "all", now, HostCounts{});
    }
    return out;
}

void DecoderRank::note_host_step() {
    StepHostTrace& t     = step_host_trace(opts_.rank);
    const uint64_t steps = t.steps.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (steps % kHostTraceSteps != 0u) return;
    const HostCounts now = host_counts(t);
    pipe::log_line("%s", host_line(opts_.rank, "last", now, host_mark_));
    host_mark_ = now;
}

bool DecoderRank::upload_rope(std::string* err) {
    for (const ge::LayerPlan& lp : graph_.layers()) {
        for (const ge::LayerOpNode& op : lp.ops) {
            const auto* rp = std::get_if<ge::OpRopePayload>(&op.payload);
            if (rp == nullptr || rope_.count(rp->table.theta) != 0u) continue;
            rope::Table table;
            uint64_t    va = 0u;
            if (!rope::build_table(rp->table, kv_.full_rows, table, err)) return false;
            const uint64_t bytes = table.values.size() * sizeof(float);
            if (!ops_.alloc(bytes, va, err) || !put(va, table.values.data(), bytes, err)) return false;
            rope_[rp->table.theta] = va;
        }
    }
    return true;
}

bool DecoderRank::load(const TensorSource& source, weights::DmaOps ops, uint32_t threads, std::string* err) {
    if (sram_ == nullptr) return fail(err, "load before compile");
    if (kv_va_ != 0u) return fail(err, "load runs once");
    ops_ = std::move(ops);
    std::string              prefix;
    std::vector<BuiltWeight> list;
    return find_prefix(source, prefix, err) && decoder_weights(graph_, opts_.rank, prefix, list, err) &&
           upload_weights(list, source, ops_, threads, weights_, err) && upload_rope(err) &&
           ops_.alloc(kv_.bytes, kv_va_, err);
}

DrafterHost DecoderRank::drafter_host() {
    DrafterHost host;
    host.spec       = &graph_.spec();
    host.kernels    = &kernels_;
    host.mme        = &mme_;
    host.head_words = head_words();
    host.context    = opts_.context;
    host.slots      = opts_.slots;
    host.max_rows   = opts_.max_rows;
    host.keep_rows  = opts_.keep_rows;
    return host;
}

bool DecoderRank::plan_drafter(uint32_t rows, uint32_t seats, uint32_t depth, const TensorSource& source,
                               const weights::DmaOps& ops, LaunchPort& port, std::string* err) {
    if (!opts_.block_drafts || sram_ == nullptr) return fail(err, "a drafter is planned after compile, with block_drafts");
    constexpr uint64_t kElsewhere = 1ull << 40u;  // stands for the decoder's own buffers, which are not placed
    BlockDrafterRank   d;
    DrafterHost        host = drafter_host();
    host.embed_va = host.head_va = host.head_scales_va = kElsewhere;
    if (!d.compile(host, err) || !d.load(source, ops, 1u, err)) return false;
    for (uint32_t layer = 0u; layer < graph_.spec().num_hidden_layers; ++layer) {
        const auto l = static_cast<int32_t>(layer);
        if (d.reads(l) && !d.tap(l, kElsewhere, rows, port, err)) return false;
    }
    return d.follow(rows, port, err) && d.launch(seats, depth, port, err);
}

bool DecoderRank::load_drafter(const TensorSource& source, uint32_t threads, std::string* err) {
    if (!opts_.block_drafts || kv_va_ == 0u || drafter_ != nullptr) {
        return fail(err, "a drafter is loaded once, after the model, with block_drafts");
    }
    DrafterHost host    = drafter_host();
    host.embed_va       = weights_.vas.at("embedding_lookup|emb_table");
    host.head_va        = weights_.vas.at("lm_head");
    host.head_scales_va = weights_.vas.at("lm_head_scale|weight_scales");
    auto made           = std::make_unique<BlockDrafterRank>();
    if (!made->compile(host, err) || !made->load(source, ops_, threads, err)) return false;
    drafter_ = std::move(made);
    return true;
}

// ------------------------------------------------------------------------------------------------ plans

namespace {
uint64_t lined(uint64_t bytes) noexcept { return (bytes + 255u) / 256u * 256u; }
}  // namespace

// The tables of a step of `rows` rows, one after another in whole lines.
DecoderRank::Side DecoderRank::side_at(uint64_t va, uint32_t rows) const noexcept {
    const uint64_t blocks = lined(uint64_t(kv_.table_entries()) * rows * 4u), pages = lined(uint64_t(kv_.heads) * rows * 8u);
    Side           s;
    s.window_tables = va;
    s.full_tables   = s.window_tables + blocks;
    s.meta          = s.full_tables + blocks;
    s.window_pages  = s.meta + lined(uint64_t(rows) * 16u);
    s.full_pages    = s.window_pages + pages;
    s.end           = s.full_pages + pages;
    return s;
}
uint64_t DecoderRank::side_bytes(uint32_t rows) const noexcept { return side_at(0u, rows).end; }

void DecoderRank::attention_views(const Side& side, bool window, const ge::OpAttentionPayload& ap, uint32_t rows,
                                  binders::TensorTable& t) const {
    t.view("table", binders::tensor_2d(window ? side.window_tables : side.full_tables, ge::kTpcDtInt32,
                                       kv_.table_entries(), rows));
    t.va("meta", side.meta);
    t.i32("ring", window ? static_cast<int32_t>(kv_.ring_rows(true) / kKvBlockRows) : 0);
    t.i32("splits", static_cast<int32_t>(ring_splits(kv_, window, ap.num_q_heads_local, rows)));
}

// The views only this module knows: the rope table of a layer's theta, the pages of a layer and the tables that lead
// to them.
bool DecoderRank::external(const Side& side, const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                           binders::OpBindInput& in, binders::TensorTable& t, std::string* err) const {
    if (const auto* rp = std::get_if<ge::OpRopePayload>(&node.payload)) {
        const auto     it    = rope_.find(rp->table.theta);
        const uint32_t width = (rp->rope_dim + 127u) / 128u * 128u;
        t.view("table", binders::tensor_2d(it == rope_.end() ? kPlanRope : it->second, ge::kTpcDtFp32, width,
                                           kv_.full_rows));
        return true;
    }
    const bool write = rec.tpc_kernel_name == ge::kRingWriteKernel, read = rec.tpc_kernel_name == ge::kRingAttnKernel;
    if (!write && !read) return true;
    const KvLayer* layer = kv_.find(rec.layer_idx);
    if (layer == nullptr) return fail(err, "layer " + std::to_string(rec.layer_idx) + " has no ring");
    const uint64_t base = kv_va_ != 0u ? kv_va_ : kPlanKv, k = base + layer->k_offset, v = base + layer->v_offset;
    const uint32_t rows = std::max(1u, rec.rows);
    if (write) {
        in.rows = rows * kv_.heads;  // a head's 128 values are a row of the write
        t.va("at", layer->window ? side.window_pages : side.full_pages);
        t.view("dst", page_view(kv_, layer->window, rec.op_name == "attn_k_write" ? k : v));
        return true;
    }
    t.view("k", page_view(kv_, layer->window, k));
    t.view("v", page_view(kv_, layer->window, v));
    attention_views(side, layer->window, std::get<ge::OpAttentionPayload>(node.payload), rows, t);
    return true;
}

bool DecoderRank::build_shape(Shape& s, std::string* err) {
    if (s.rows == 0u || s.rows > opts_.max_rows || s.logit_rows == 0u || s.logit_rows > s.rows) {
        return fail(err, "a step of " + std::to_string(s.rows) + " rows with " + std::to_string(s.logit_rows) +
                             " logit rows; compiled for up to " + std::to_string(opts_.max_rows));
    }
    s.exec = std::make_unique<StepExecutor>(graph_, mme_, kernels_, *sram_, executor_config(opts_));
    s.request.decode_rows          = s.logit_rows;
    s.request.prefill_chunk_tokens = s.rows - s.logit_rows;
    s.request.active_context_len   = opts_.context;
    s.request.max_concurrent_seqs  = opts_.slots;
    s.request.enable_mtp_verify    = false;
    s.request.allow_dual_step_ab   = false;
    s.trace                        = s.exec->compile_step_plan(s.request);
    if (!s.trace.ok) return fail(err, "step plan: " + first_errors(s.trace.errors));
    act::PlanInput in;
    in.graph    = &graph_;
    in.trace    = &s.trace;
    in.routes   = &routes_;
    in.external = [this, side = s.side](const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                        binders::OpBindInput& bind, binders::TensorTable& t, std::string* e) {
        return external(side, rec, node, bind, t, e);
    };
    in.seqs             = s.rows;
    in.hidden           = graph_.spec().hidden_size;
    in.require_complete = true;
    const bool joins = join_quants_ && s.rows >= kJoinRows;
    if (joins) s.joins = scaled_quants(s.trace);
    for (const ScaledQuant& q : s.joins) in.holds.emplace_back(q.scale, q.codes);
    const FusedQuantSlots slots{kernels_.find(fused_quant_kernel(FusedQuantKind::Gate)),
                                kernels_.find(fused_quant_kernel(FusedQuantKind::Norm)),
                                kernels_.find(fused_quant_kernel(FusedQuantKind::PostNorm))};
    s.fused = fused_quants(s.trace);
    std::erase_if(s.fused, [&](const FusedQuant& q) {  // without its kernel a pair leaves no trace in the plan
        const ge::TpcKernelSlot* slot = slots.get(q.kind);
        return slot == nullptr || !slot->loaded || slot->hbm_va == 0u;
    });
    for (const FusedQuant& q : s.fused) in.holds.emplace_back(q.lead, q.quant);
    if (s.rows == s.logit_rows && !hold_qkv(in, s.rows, err)) return false;
    if (!act::build_activation_plan(in, s.plan, err)) return false;
    s.joins = joinable(s.joins, s.plan);
    s.fused = joinable(s.fused, s.plan, slots);
    if (joins) std::fprintf(stderr, "[INFO] decoder joins: rank %u, %u rows: %zu launches in place of %zu\n", opts_.rank, s.rows, s.joins.size(), 3u * s.joins.size());
    for (const OpDispatchRecord& op : s.trace.ops) {
        if (op.op_kind != StepOpKind::MME || mme_.lookup_or_synthesize(op.mme_shape, true).has_value()) continue;
        return fail(err, "no MME descriptor for " + op.op_name + " " + op.mme_shape_name);
    }
    return true;
}

bool DecoderRank::plan_only(uint32_t rows, uint32_t logit_rows, act::ActivationPlan& out, std::string* err) {
    if (sram_ == nullptr) return fail(err, "plan before compile");
    Shape s;
    s.rows       = rows;
    s.logit_rows = logit_rows;
    s.side       = side_at(kPlanSide, rows);
    if (!build_shape(s, err)) return false;
    // Every launch once more through the provider a live step uses.
    const auto bind = binders::make_tpc_params_cb(
        graph_, act::make_plan_provider(s.plan, kPlanArena, [](const OpDispatchRecord&, const std::string&) {
            return kPlanArena; }, [this, &s](const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                             binders::OpBindInput& in, binders::TensorTable& t, std::string* e) {
            return external(s.side, rec, node, in, t, e); }));
    for (const OpDispatchRecord& op : s.trace.ops) {
        if (op.op_kind != StepOpKind::TPC) continue;
        const ge::TpcKernelSlot* slot = kernels_.find(op.tpc_kernel_name);
        if (slot == nullptr || !slot->loaded) return fail(err, op.op_name + ": no built kernel " + op.tpc_kernel_name);
        ge::TpcLaunchParams params{};
        params.kernel_text_hbm_va = slot->hbm_va;
        params.code_hash          = slot->code_hash;
        if (!bind(op, params, err)) return false;
    }
    out = std::move(s.plan);
    return true;
}

// The arena and the tables of a step size, allocated before its plan is built (the plan's views name the tables).
bool DecoderRank::place_shape(Shape& s, std::string* err) {
    uint64_t va = 0u;
    if (!ops_.alloc(side_bytes(s.rows), va, err)) return false;
    s.side = side_at(va, s.rows);
    if (!build_shape(s, err) || !ops_.alloc(s.plan.arena_bytes, s.arena_va, err) || !place_fused(s, err)) return false;
    if (s.rows == s.logit_rows) place_qkv(s);
    if (oncard_sample_) note_oncard_sample(s, place_oncard_sample(s));
    return s.greedy.tokens_va != 0u || !card_pick_asked() || place_peaks(s, err);
}

// The launches of the pairs a step size runs as one (BANZ_CORE_FUSED_ROW_QUANT_F8), bound once: every step of the size
// sends the same ones. A pair whose bound launches do not fit keeps its two.
bool DecoderRank::place_fused(Shape& s, std::string* err) {
    if (!binders::fused_row_quant_f8_from_env()) return true;
    const auto is_norm = [](const FusedQuant& q) { return q.kind == FusedQuantKind::Norm; };
    if (ones_va_ == 0u && std::any_of(s.fused.begin(), s.fused.end(), is_norm)) {
        const std::vector<float> ones(opts_.max_rows, 1.0f);
        const uint64_t           bytes = ones.size() * sizeof(float);
        if (!ops_.alloc(bytes, ones_va_, err) || !put(ones_va_, ones.data(), bytes, err)) return false;
    }
    const LiveStepBuffers   with = buffers(s, {}, {});
    std::vector<FusedQuant> kept;
    std::string             refused;
    for (const FusedQuant& q : s.fused) {
        const ge::TpcKernelSlot* slot = kernels_.find(fused_quant_kernel(q.kind));
        ge::TpcLaunchParams      lead{}, quant{}, one{};
        std::string              why;
        lead.kernel_text_hbm_va = quant.kernel_text_hbm_va = slot->hbm_va;  // the binder wants a placed kernel
        if (!with.tpc_params_cb(s.trace.ops[q.lead], lead, err) || !with.tpc_params_cb(s.trace.ops[q.quant], quant, err)) return false;
        const bool joined = q.kind == FusedQuantKind::PostNorm ? join_post_norm_quant(lead, quant, slot, one, &why)
                            : is_norm(q) ? join_norm_quant(lead, quant, ones_va_, slot, one, &why)
                                         : join_gate_quant(lead, quant, slot, one, &why);
        if (joined) {
            kept.push_back(q), s.fused_launches.push_back(std::move(one));
        } else if (refused.empty()) {
            refused = "; " + why;
        }
    }
    s.fused = std::move(kept);
    size_t taken = 0u;  // count all post norm pairs, then subtract the ones actually placed
    for (size_t i = 1u; i < s.trace.ops.size(); ++i) {
        const std::string& k = s.trace.ops[i].tpc_kernel_name;
        taken += s.trace.ops[i - 1u].tpc_kernel_name == ge::kNormAddNormKernel && (k == ge::kRowQuantKernel || k == ge::kRowQuantPlainKernel);
    }
    const auto posts = static_cast<size_t>(std::count_if(s.fused.begin(), s.fused.end(), [](const FusedQuant& q) {
        return q.kind == FusedQuantKind::PostNorm;
    }));
    taken -= posts;
    const auto norms = posts + static_cast<size_t>(std::count_if(s.fused.begin(), s.fused.end(), is_norm));
    std::fprintf(stderr, "[INFO] decoder fused quants: rank %u, %u rows: %zu launches in place of %zu (%zu gates, %zu norms), %zu quants stay behind norms already fused%s\n",
                 opts_.rank, s.rows, s.fused.size(), 2u * s.fused.size(), s.fused.size() - norms, norms, taken, refused.c_str());
    return true;
}

// ---- BANZ_CORE_FUSED_QKV_ROPE_KV_WRITE (decoder_joins.hpp)

// The fused QKV kernel with the switch on and its image placed; null: every step keeps its records.
const ge::TpcKernelSlot* DecoderRank::qkv_slot() const {
    const ge::TpcKernelSlot* slot = qkv_live_ ? kernels_.find(qkv::name) : nullptr;
    return slot != nullptr && slot->loaded && slot->hbm_va != 0u ? slot : nullptr;
}

QkvStep DecoderRank::qkv_step(const act::ActivationPlan& plan, uint32_t rows) const {
    const act::PlannedBuffer* at = plan.find(kPositions);
    return {rows, static_cast<uint32_t>(kv_.heads),
            at == nullptr ? plan.buffers.size() : static_cast<size_t>(at - plan.buffers.data()), true};
}

// What a group reads stays where it is until the fused launch at its last record: the plan is made once without, to find
// the groups, then with those holds. A step above kQkvJoinMostRows rows, or without the kernel, plans as before.
bool DecoderRank::hold_qkv(act::PlanInput& in, uint32_t rows, std::string* err) const {
    if (!qkv_join_takes(rows) || qkv_slot() == nullptr) return true;
    act::ActivationPlan probe;
    if (!act::build_activation_plan(in, probe, err)) return false;
    for (const QkvGroup& g : qkv_groups(*in.trace, probe, qkv_step(probe, rows))) {
        std::set<uint32_t> readers{g.q_norm, g.k_norm, g.q_rope, g.k_rope, g.v_write};
        readers.erase(g.last());
        for (const uint32_t r : readers) in.holds.emplace_back(r, g.last());
    }
    return true;
}

// The fused launch of every group of a step size, bound once at its arena: every step of the size sends the same ones. A
// group whose launch does not bind keeps its records; the log says how many joined and the first reason one did not.
void DecoderRank::place_qkv(const Shape& s) {
    const ge::TpcKernelSlot* slot = qkv_slot();
    if (slot == nullptr || !qkv_join_takes(s.rows)) return;
    const std::vector<QkvGroup> found = qkv_groups(s.trace, s.plan, qkv_step(s.plan, s.rows));
    const LiveStepBuffers       with  = buffers(s, {}, {});
    QkvPlaced                   placed{s.arena_va, s.plan.arena_bytes, {}, {}};
    std::string                 refused;
    for (const QkvGroup& g : found) {
        ge::TpcLaunchParams one{};
        std::string         why;
        if (qkv_launch(s, g, with, *slot, one, why)) {
            placed.groups.push_back(g), placed.launches.push_back(std::move(one));
        } else if (refused.empty()) {
            refused = "; " + why;
        }
    }
    std::fprintf(stderr, "[INFO] decoder fused qkv: rank %u, %u rows: %zu of %zu layer groups as one launch each%s\n",
                 opts_.rank, s.rows, placed.groups.size(), found.size(), refused.c_str());
    qkv_[&s] = std::move(placed);
}

// One group's launch at the step size's addresses; qkv::bind checks every span and overlap. False: why it stays.
bool DecoderRank::qkv_launch(const Shape& s, const QkvGroup& g, const LiveStepBuffers& /*with*/, const ge::TpcKernelSlot& slot,
                             ge::TpcLaunchParams& out, std::string& why) const {
    const int32_t             at        = s.trace.ops[g.k_write].layer_idx;
    const KvLayer*            layer     = kv_.find(at);
    const ge::OpRopePayload*  rope      = layer_rope(at);
    const auto                table     = rope == nullptr ? rope_.end() : rope_.find(rope->table.theta);
    const act::PlannedBuffer* positions = s.plan.find(kPositions);
    float                     epsilon   = 0.0f;
    if (layer == nullptr || table == rope_.end() || positions == nullptr) {
        return why = "layer " + std::to_string(at) + " has no ring, no single rope of 128 values or no positions", false;
    }
    if (!qkv_norm_eps(at, epsilon, why)) return false;
    const auto     planned = [&](size_t b) { return qkv::Buffer{s.arena_va + s.plan.buffers[b].offset, s.plan.buffers[b].bytes}; };
    const auto     pages   = static_cast<uint32_t>(kv_.pages(layer->window));
    const uint64_t ring    = uint64_t(pages) * kKvPageBytes, rows = s.rows, heads = kv_.heads;
    const qkv::Buffers b{{planned(g.q), planned(g.k), planned(g.v), {s.arena_va + positions->offset, positions->bytes},
                          {table->second, uint64_t(kv_.full_rows) * 128u * sizeof(float)},
                          {layer->window ? s.side.window_pages : s.side.full_pages, lined(heads * rows * 8u)},
                          planned(g.q_out), {kv_va_ + layer->k_offset, ring}, {kv_va_ + layer->v_offset, ring}}};
    const qkv::Shape shape{g.q_heads, static_cast<uint32_t>(heads), s.rows,
                           static_cast<uint32_t>(kv_.full_rows), pages, epsilon, g.q == g.q_out};
    return join_qkv_rope_kvwrite(true, shape, b, &slot, out, &why);
}

// Unweighted Q/K RMSNorm epsilon for `layer` (verified assumption A3: qkv_epsilon).
bool DecoderRank::qkv_norm_eps(int32_t layer, float& out, std::string& why) const {
    const ge::OpNormPayload* q_norm = nullptr;
    const ge::OpNormPayload* k_norm = nullptr;
    for (const ge::LayerPlan& lp : graph_.layers()) {
        if (static_cast<int32_t>(lp.logical_layer_id) != layer) continue;
        for (const ge::LayerOpNode& op : lp.ops) {
            const auto* np = std::get_if<ge::OpNormPayload>(&op.payload);
            if (np == nullptr) continue;
            if (op.name == "attn_q_norm") q_norm = np;
            else if (op.name == "attn_k_norm") k_norm = np;
        }
    }
    return qkv_epsilon(q_norm, k_norm, out, &why);
}

// The one rope table of a layer, over whole heads of 128 values; null for none, another width or two tables.
const ge::OpRopePayload* DecoderRank::layer_rope(int32_t layer) const {
    const ge::OpRopePayload* found = nullptr;
    for (const ge::LayerPlan& lp : graph_.layers()) {
        if (static_cast<int32_t>(lp.logical_layer_id) != layer) continue;
        for (const ge::LayerOpNode& op : lp.ops) {
            const auto* rp = std::get_if<ge::OpRopePayload>(&op.payload);
            if (rp == nullptr) continue;
            if (rp->inverse || rp->rope_dim != 128u || rp->head_dim != 128u ||
                (found != nullptr && found->table.theta != rp->table.theta)) return nullptr;
            found = rp;
        }
    }
    return found;
}

// BANZ_CORE_ONCARD_SAMPLE: the two launches behind the head that leave every logits row's greedy token on the card, and
// room for their lists. Null: they are placed; else why the host looks through the logits (peaks()), with nothing placed.
const char* DecoderRank::place_oncard_sample(Shape& s) {
    const auto at = [&](const char* kernel) {
        const ge::TpcKernelSlot* slot = kernels_.find(kernel);
        return slot != nullptr && slot->loaded ? core::oncard::KernelAt{slot->hbm_va, slot->code_hash, slot->image.small_vlm} : core::oncard::KernelAt{};
    };
    const act::PlannedBuffer*         logits = s.plan.find(kLogits);
    const std::vector<oncard::RowAsk> greedy(s.logit_rows);  // every row: a step's rows say nothing of their temperature
    const uint32_t                    vocab = graph_.spec().vocab_size;
    core::oncard::ExecAsk             ask;
    ask.shape  = {s.logit_rows, vocab, std::min(head_words(), vocab), opts_.rank, opts_.world};  // the head is padded
    ask.rows   = greedy;
    ask.pitch  = head_words();
    ask.argmax = at(oncard::kArgmaxPartKernel), ask.finish = at(oncard::kArgmaxFinishKernel);
    const oncard::StepPlan p = oncard::plan_step(ask.shape, {ask.argmax.loaded(), false}, !(graph_.spec().logit_multiplier > 0.0), true);
    if (p.pick != oncard::Pick::kArgmax) return p.why;
    if (!ask.finish.loaded()) return "no merge kernel is loaded";
    if (opts_.world > 1u) return "the ranks do not exchange their lists";
    if (logits->dtype != ge::kTpcDtFp32 || logits->row_elems != ask.pitch) return "logits of another form than the kernel reads";
    ask.logits_va = s.arena_va + logits->offset, ask.logits_bytes = logits->bytes, ask.lists_bytes = p.lists.bytes;
    if (!ops_.alloc(ask.lists_bytes, ask.lists_va, nullptr)) return "no room for the lists";
    s.greedy_va = ask.lists_va;
    const char* why = nullptr;
    core::oncard::build_oncard_argmax_ops(ask, s.greedy, why);
    return why;
}

// A line of the log, once a step size.
void DecoderRank::note_oncard_sample(const Shape& s, const char* why) const {
    const uint32_t vocab = graph_.spec().vocab_size;
    const auto     bytes = [&](oncard::Pick pick) { return std::to_string(oncard::row_bytes(pick, vocab, opts_.world, 4u)); };
    const std::string what = why != nullptr ? std::string("the host picks: ") + why
                                            : "greedy rows are picked on the card, " + std::to_string(s.greedy.lists.parts) + " blocks a row, " +
                                                  bytes(oncard::Pick::kArgmax) + " B in place of " + bytes(oncard::Pick::kHost) + " B a row";
    std::fprintf(stderr, "[INFO] decoder on-card sample: rank %u, %u rows, %u with logits: %s\n", opts_.rank, s.rows, s.logit_rows, what.c_str());
}

// The launch that finds each logits row's largest value, and room for what it finds.
bool DecoderRank::place_peaks(Shape& s, std::string* err) {
    const ge::TpcKernelSlot* slot = kernels_.find(ge::kRowPeakKernel);
    if (slot == nullptr || !slot->loaded) return fail(err, std::string("no built kernel ") + ge::kRowPeakKernel);
    if (!(graph_.spec().logit_multiplier > 0.0)) return fail(err, "BANZ_CORE_DECODER_CARD_PICK needs a logits' scale above 0");
    PeakAsk ask;
    ask.logits_va = s.arena_va + s.plan.find(kLogits)->offset;
    ask.rows      = s.logit_rows;
    ask.words     = logits_per_row();
    ask.pitch     = head_words();
    ask.first_id  = opts_.rank * head_words();
    if (!ops_.alloc(peak_bytes(s.logit_rows), ask.lists_va, err)) return false;
    s.peaks_va = ask.lists_va;
    std::fprintf(stderr, "[INFO] decoder card pick: rank %u, %u rows, %u with logits\n", opts_.rank, s.rows, s.logit_rows);
    return peak_launch(ask, {slot->hbm_va, slot->code_hash, slot->image.small_vlm}, s.peaks, err);
}

bool DecoderRank::piece_kernels(MatrixAttention::Card& card, std::string* err) const {
    const ge::TpcKernelSlot *pairs = kernels_.find(ge::kPiecePairsKernel), *piece = kernels_.find(ge::kPieceAttnKernel);
    if (pairs == nullptr || !pairs->loaded || piece == nullptr || !piece->loaded) {
        return fail(err, std::string("prompt pieces on the matrix engine need ") + ge::kPiecePairsKernel + " and " + ge::kPieceAttnKernel);
    }
    card.pairs = {pairs->hbm_va, pairs->code_hash};
    if (weigh_f8_) {
        const auto* live = kernels_.find(kPieceWeighLive);
        if (live != nullptr && live->loaded) piece = live;
        const auto* packed = kernels_.find(kPieceWeighFp8);
        const auto* gather = kernels_.find(kGatherVFp8);
        if (weigh_f8_asked(true) && packed && packed->loaded && gather && gather->loaded) {
            // Verify the table convention against the writer, including wrap and slot stride.
            const auto compatible = [&](bool window) {
                const uint32_t ring = window ? kv_.ring_rows(true) / kKvBlockRows : 0u;
                if ((window && !ring) || !kv_.heads || kKvBlockRows != 128u) return false;
                StepRow row{};
                for (uint32_t slot : {0u, uint32_t(opts_.slots - 1u)}) {
                    row.slot = slot;
                    for (uint32_t pos : {0u, 128u, ring * 128u, uint32_t(opts_.context - 1u)}) {
                        if (pos >= opts_.context) continue;
                        row.position = static_cast<int32_t>(pos);
                        const std::span<const StepRow> one(&row, 1u);
                        const auto table = block_tables(kv_, window, one), at = page_rows(kv_, window, one);
                        const uint32_t block = pos / kKvBlockRows, col = ring ? block % ring : block;
                        if (col >= table.size() || table[col] < 0 || at.size() < 2u * kv_.heads) return false;
                        for (uint32_t h = 0; h < kv_.heads; ++h) {
                            if (at[2u * h] != int32_t(pos % kKvBlockRows) ||
                                at[2u * h + 1u] != int64_t(table[col]) * kv_.heads + h) return false;
                        }
                    }
                }
                return true;
            };
            card.full_fp8 = compatible(false);
            card.window_fp8 = compatible(true);
            card.fp8_all = weigh_f8_mode() == "fp8_all";
            card.gather_fp8 = {gather->hbm_va, gather->code_hash};
            card.piece_fp8 = {packed->hbm_va, packed->code_hash};
        }
    }
    card.piece = {piece->hbm_va, piece->code_hash};
    return true;
}

// The matrix form for a step size, over the scratch the card's SRAM window gives: nothing else of a step lies there.
// A missing kernel is an error: a step never falls back to the vector form in silence.
std::unique_ptr<MatrixAttention> DecoderRank::matrix_attention(const AttentionRows& reads, std::string* err, std::vector<uint64_t>* tables) {
    const ge::TpcKernelSlot *tile = kernels_.find(matrix_tile_kernel(merge_lines_)), *soft = kernels_.find(kMatrixSoftmaxKernel);
    if (tile == nullptr || !tile->loaded || soft == nullptr || !soft->loaded) {
        fail(err, std::string("matrix attention needs ") + matrix_tile_kernel(merge_lines_) + " and " + kMatrixSoftmaxKernel);
        return nullptr;
    }
    MatrixAttention::Card card;
    card.sram_va    = opts_.sram_base;
    card.sram_bytes = opts_.sram_bytes;
    card.tile       = {tile->hbm_va, tile->code_hash};
    card.softmax    = {soft->hbm_va, soft->code_hash};
    if (piece_attn_ && !piece_kernels(card, err)) return nullptr;
    card.pick       = attn_pick_;
    card.merge_spread = merge_spread_asked();
    card.merge_lines  = merge_lines_;
    if (attn_pick_) card.rates = attention::kGroupedRatesPages;
    card.upload     = [this, tables](const std::vector<int32_t>& table, uint64_t& va, std::string* e) {
        if (!ops_.alloc(table.size() * 4u, va, e)) return false;
        if (tables != nullptr) tables->push_back(va);
        return put(va, table.data(), table.size() * 4u, e);
    };
    return std::make_unique<MatrixAttention>(reads, std::move(card));
}

DecoderRank::Shape* DecoderRank::shape(uint32_t rows, uint32_t logit_rows, const AttentionRows& reads, std::string* err) {
    std::unique_ptr<Shape>& kept = shapes_[{rows, logit_rows, reads}];
    if (kept != nullptr) return keep_shapes(kept.get()), kept.get();
    auto made        = std::make_unique<Shape>();
    made->rows       = rows;
    made->logit_rows = logit_rows;
    made->reads      = reads;
    if (reads.keys > 0u && (made->attention = matrix_attention(reads, err, &made->tables)) == nullptr) return nullptr;
    if (!place_shape(*made, err)) return nullptr;
    kept = std::move(made);
    Shape* const out = kept.get();
    return keep_shapes(out), out;
}

size_t shape_cap_from(const char* text) noexcept {
    if (text == nullptr || *text == '\0') return kShapeCapDefault;
    const std::string_view v(text);
    size_t                 cap = 0u;
    const auto [end, ec]       = std::from_chars(v.data(), v.data() + v.size(), cap);
    if (ec != std::errc{} || end != v.data() + v.size()) return kShapeCapDefault;
    return std::clamp(cap, kShapeCapLeast, kShapeCapMost);
}

size_t shape_cap() noexcept { return shape_cap_from(std::getenv(kShapeCapEnv)); }

size_t DecoderRank::most_shapes() const noexcept { return std::max(shape_cap_, warmed_.size() + kShapeCapWarmRoom); }

// With the finer row counts a long run meets more step sizes: the one used longest ago goes past most_shapes(), its chains,
// buffers and tables given back. Every rank runs the same steps, so all let go of the same one at the same step, and what
// they agree on at a size's first chains stays agreed. The last step's size stays (its logits are still read), as do a
// file's form and a size warmed before serving.
void DecoderRank::keep_shapes(const Shape* used) {
    if (!tight::on()) return;
    shape_use_.used(used);
    const auto held = [&](const Shape* s) { return s == used || s == last_ || s->formed || warmed_.count(s) > 0u; };
    while (shape_use_.size() > most_shapes()) {
        const Shape* const* oldest = shape_use_.oldest(held);
        if (oldest == nullptr) return;
        const Shape* gone = *oldest;
        shape_use_.gone(gone);
        for (auto it = shapes_.begin(); it != shapes_.end(); ++it) {
            if (it->second.get() != gone) continue;
            let_go(*it->second);
            shapes_.erase(it);
            break;
        }
    }
}

// No launch of the size is on the card: a step waits for its chains.
void DecoderRank::let_go(Shape& s) {
    if (link_ != nullptr) s.chains.drop(*link_);
    std::vector<uint64_t> held = s.tables;
    held.insert(held.end(), {s.side.window_tables, s.arena_va, s.peaks_va, s.greedy_va});
    for (const uint64_t va : held) {
        if (va != 0u && ops_.release) ops_.release(va);
    }
    qkv_.erase(&s);
    if (opts_.rank == 0u) std::fprintf(stderr, "[INFO] decoder sizes: %u rows, %u with logits let go, %zu kept\n", s.rows, s.logit_rows, shape_use_.size());
}

// ------------------------------------------------------------------------------------------------ a step

uint32_t DecoderRank::run_rows(uint32_t rows) const noexcept {
    if (!opts_.row_buckets || rows == 0u) return rows;
    uint32_t bucket = tight::on() ? tight::padded_rows(rows) : padded_row_bucket(rows);
    // Few rows only: every size keeps its own plan and chains.
    if (attn_pick_ && rows <= kWaveRowsMost) bucket = std::min(bucket, attention::grouped_wave_rows(rows, kv_.heads));
    return std::max(rows, std::min(bucket, opts_.max_rows));
}

uint32_t DecoderRank::laid_rows(std::span<const uint32_t> rows) {
    uint32_t all = 0u;
    for (const uint32_t n : rows) all += n;
    const CheckLayout l = checks_ != nullptr ? checks_->layout(rows) : CheckLayout{};
    return l.share > 0u ? l.rows() : run_rows(all);
}

uint32_t DecoderRank::run_seats(uint32_t seats) const noexcept {
    if (!opts_.row_buckets) return seats;
    return std::min(seat_sizes_ ? group_bucket(seats) : std::bit_ceil(seats), std::max(seats, opts_.slots));
}

// `rows` filled up to their bucket with copies of the last row, which write the same bytes to the same ring row and
// whose own logits nobody reads. The rows that get logits are padded alike: `logit_rows` moves up to its bucket. `alone`:
// the first rows that read their keys by themselves, those with logits or none (leads_piece).
std::vector<StepRow> DecoderRank::padded(std::span<const StepRow> rows, uint32_t& logit_rows, uint32_t& alone) const {
    std::vector<StepRow> out(rows.begin(), rows.end());
    alone = whole_steps_ && leads_piece(rows, logit_rows) ? 0u : logit_rows;
    if (!opts_.row_buckets || rows.empty()) return out;
    if (matrix_attn_ && rows.size() > alone) {
        const uint32_t       want = run_rows(alone);
        std::vector<StepRow> groups = grouped_rows(rows, alone, want, opts_.max_rows, whole_steps_);
        if (!groups.empty()) return logit_rows = std::max(want, 1u), alone = want, groups;
    }
    out.resize(run_rows(static_cast<uint32_t>(rows.size())), rows.back());
    if (logit_rows > 0u && logit_rows <= rows.size()) logit_rows = run_rows(logit_rows);
    alone = logit_rows;
    return out;
}

// The token and position columns and the tables of the step (side_tables) in as few copies as their addresses allow: the
// tables are one image, and a column that meets another or the tables goes up with it. It was a copy and a wait each, seven.
bool DecoderRank::fill_inputs(const Shape& s, std::span<const StepRow> rows, std::string* err) {
    std::vector<int32_t> tokens, positions;
    tokens.reserve(rows.size()), positions.reserve(rows.size());
    for (const StepRow& r : rows) tokens.push_back(r.token), positions.push_back(r.position);
    std::vector<HostPiece> pieces;
    const act::PlannedBuffer* tb = s.plan.find(kTokenIds);
    if (tb == nullptr) return fail(err, std::string("no buffer ") + kTokenIds);
    pieces.push_back({s.arena_va + tb->offset, tokens.data(), tokens.size() * 4u});
    if (const act::PlannedBuffer* pb = s.plan.find(kPositions); pb != nullptr) {
        pieces.push_back({s.arena_va + pb->offset, positions.data(), positions.size() * 4u});
    }
    std::vector<uint8_t>               here;
    std::array<std::vector<int32_t>, 5> tables;
    if (pipe::on() || rows.size() == s.rows) {
        const std::vector<uint8_t>& image = side_tables(rows, here);
        pieces.push_back({s.side.window_tables, image.data(), image.size()});
    } else {
        side_pieces(s.side, rows, tables, pieces);
    }
    return put_pieces(std::move(pieces), err);
}

// The tables one by one at the places of the step size, as uploads were made before: for rows fewer than the size.
void DecoderRank::side_pieces(const Side& side, std::span<const StepRow> rows, std::array<std::vector<int32_t>, 5>& tables,
                              std::vector<HostPiece>& pieces) const {
    tables = {seq_meta(rows), block_tables(kv_, true, rows), page_rows(kv_, true, rows), block_tables(kv_, false, rows),
              page_rows(kv_, false, rows)};
    const std::array<uint64_t, 5> at{side.meta, side.window_tables, side.window_pages, side.full_tables, side.full_pages};
    for (size_t i = 0u; i < tables.size(); ++i) pieces.push_back({at[i], tables[i].data(), tables[i].size() * 4u});
}

void DecoderRank::side_image(const RowPlaces& at, std::vector<uint8_t>& out) const {
    std::vector<StepRow> rows;
    for (const auto& [slot, position] : at) rows.push_back({0, position, slot});
    const Side s = side_at(0u, static_cast<uint32_t>(rows.size()));
    out.assign(s.end, 0u);
    const auto lay = [&out](uint64_t to, const std::vector<int32_t>& v) { std::memcpy(out.data() + to, v.data(), v.size() * 4u); };
    lay(s.meta, seq_meta(rows));
    lay(s.window_tables, block_tables(kv_, true, rows)), lay(s.full_tables, block_tables(kv_, false, rows));
    lay(s.window_pages, page_rows(kv_, true, rows)), lay(s.full_pages, page_rows(kv_, false, rows));
}

// The tables of the step as one image (side_at: window tables first, lined): with BANZ_CORE_ASYNC_HOST_PIPE those prepared
// while the step before ran, when it is the step they were made for; else made here in `here`. The bytes between the
// tables are the side's own line padding, zero.
const std::vector<uint8_t>& DecoderRank::side_tables(std::span<const StepRow> rows, std::vector<uint8_t>& here) {
    RowPlaces at;
    at.reserve(rows.size());
    for (const StepRow& r : rows) at.emplace_back(r.slot, r.position);
    const std::vector<uint8_t>* image = pipe::on() && next_side_ != nullptr ? next_side_->take(at) : nullptr;
    if (image != nullptr) return *image;
    side_image(at, here);
    return here;
}

// Right before the card runs a step in which every chat brings one row and reads it: most likely each goes on by one row,
// the copies that fill the step up too. Any other step after it makes its own tables.
void DecoderRank::prepare_side(std::span<const StepRow> asked, uint32_t logit_rows, std::span<const StepRow> run) {
    if (!pipe::on() || logit_rows != asked.size()) return;
    std::vector<int32_t> slots;
    for (const StepRow& r : asked) slots.push_back(r.slot);
    std::sort(slots.begin(), slots.end());
    if (std::adjacent_find(slots.begin(), slots.end()) != slots.end()) return;
    RowPlaces next;
    for (const StepRow& r : run) next.emplace_back(r.slot, r.position + 1);
    if (next_side_ == nullptr) next_side_ = std::make_unique<pipe::NextPrep<RowPlaces, std::vector<uint8_t>>>();
    next_side_->start(std::move(next), [this](const RowPlaces& at, std::vector<uint8_t>& out) { return side_image(at, out), true; });
}

LiveStepBuffers DecoderRank::buffers(const Shape& s, const SumOverRanks& sum, const StepWatch& watch, std::span<const StepRow> laid_rows) const {
    LiveStepBuffers b{};
    b.op_weight_vas = weights_.vas;
    b.act_in_va     = s.arena_va;  // A and C come from mme_addrs_cb; the readiness check wants both set
    b.act_out_va    = s.arena_va;
    b.tpc_params_cb = binders::make_tpc_params_cb(
        graph_, act::make_plan_provider(s.plan, s.arena_va, weight_param_va(weights_),
                                        [this, side = s.side](const OpDispatchRecord& rec, const ge::LayerOpNode& node,
                                                              binders::OpBindInput& in, binders::TensorTable& t,
                                                              std::string* e) {
                                            return external(side, rec, node, in, t, e);
                                        }));
    b.tpc_params_exact_grid = true;
    b.mme_addrs_cb = [&s](const OpDispatchRecord& rec, uint64_t& a, uint64_t& c, std::string* e) {
        act::MmeAddrs m{};
        if (!act::plan_mme_addrs(s.plan, s.arena_va, rec, m, e)) return false;
        a = m.a;
        c = m.c;
        return true;
    };
    if (sum) {
        b.collective_cb = [&s, &sum](const OpDispatchRecord& rec, uint64_t, std::string* e) {
            const act::RecordBinding& at = s.plan.records[rec.dispatch_idx];
            if (at.params.size() != 1u) return fail(e, rec.op_name + ": a sum of one buffer is planned");
            const act::PlannedBuffer& x = s.plan.buffers[at.params.front().buffer];
            return sum(s.arena_va + x.offset, uint64_t(rec.rows) * x.row_elems, e);
        };
    }
    if (watch.stream || watch.stream_rows) {
        const uint64_t va     = s.arena_va + s.plan.find(kStream)->offset;
        const uint64_t bytes  = uint64_t(s.rows) * graph_.spec().hidden_size * 2u;
        const auto     before = layer_ends(s);
        std::optional<uint32_t> embed_done_idx;
        if (watch.stream_rows && !s.trace.executed_layer_ids.empty()) {
            const int32_t first_layer = static_cast<int32_t>(s.trace.executed_layer_ids.front());
            for (size_t k = 0u; k < s.trace.ops.size(); ++k) {
                const auto& op = s.trace.ops[k];
                if (op.op_name == "pre_mixer_norm" && op.layer_idx == first_layer) {
                    if (k > 0u && s.trace.ops[k - 1u].layer_idx < 0) {
                        embed_done_idx = s.trace.ops[k - 1u].dispatch_idx;
                    }
                    break;
                }
            }
        }
        const bool has_plain = static_cast<bool>(watch.stream);
        const bool has_rows  = static_cast<bool>(watch.stream_rows);
        const bool split_emb = has_rows && embed_done_idx.has_value();
        b.op_hooks.sync_after = [before, embed_done_idx, has_plain, has_rows, split_emb](const OpDispatchRecord& rec) {
            if (split_emb && rec.dispatch_idx == *embed_done_idx) return true;
            int32_t l = 0;
            if (!before(rec, l)) return false;
            return has_plain || (has_rows && (!split_emb || l >= 0));
        };
        b.op_hooks.after = [before, embed_done_idx, has_plain, has_rows, split_emb, va, bytes, laid_rows, &watch](
                               const OpDispatchRecord& rec, std::string* e) {
            if (split_emb && rec.dispatch_idx == *embed_done_idx) {
                return watch.stream_rows(-1, va, bytes, laid_rows, e);
            }
            int32_t layer = 0;
            if (!before(rec, layer)) return true;
            if (has_plain && !watch.stream(layer, va, bytes, e)) return false;
            if (has_rows && (!split_emb || layer >= 0) && !watch.stream_rows(layer, va, bytes, laid_rows, e)) return false;
            return true;
        };
    }
    return b;
}

// Tells the record after which the stream holds a layer's sum, and which layer: the norm before the next one.
std::function<bool(const OpDispatchRecord&, int32_t&)> DecoderRank::layer_ends(const Shape& s) const {
    return [&s](const OpDispatchRecord& rec, int32_t& layer) {
        const std::vector<uint32_t>& ids = s.trace.executed_layer_ids;
        if (rec.op_name == "final_norm") return layer = static_cast<int32_t>(ids.back()), true;
        if (rec.op_name != "pre_mixer_norm") return false;
        const auto it = std::find(ids.begin(), ids.end(), static_cast<uint32_t>(rec.layer_idx));
        return layer = it == ids.begin() ? -1 : static_cast<int32_t>(*(it - 1)), true;
    };
}

// The block drafter's launches in a step: it takes the stream after each layer it reads.
void DecoderRank::add_taps(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const {
    const uint64_t va     = s.arena_va + s.plan.find(kStream)->offset;
    const auto     before    = layer_ends(s);
    const auto     prev_sync = b.op_hooks.sync_after;
    const auto     watch     = b.op_hooks.after;
    b.op_hooks.sync_after = [prev_sync, before](const OpDispatchRecord& rec) {
        int32_t l = 0;
        return (prev_sync && prev_sync(rec)) || before(rec, l);
    };
    b.op_hooks.after = [this, before, watch, va, rows = s.rows, &port](const OpDispatchRecord& rec, std::string* e) {
        int32_t layer = 0;
        if (before(rec, layer) && drafter_->reads(layer) && !drafter_->tap(layer, va, rows, port, e)) return false;
        return !watch || watch(rec, e);
    };
}

// The matrix form's launches in place of the vector attention's, each step size with the tiles of its own rows.
void DecoderRank::add_matrix_attention(LiveStepBuffers& b, Shape& s, LaunchPort& port, StepRecorder* rec) const {
    b.op_hooks.replace_pred = [](const OpDispatchRecord& r) { return r.tpc_kernel_name == ge::kRingAttnKernel; };
    b.op_hooks.replace_fn   = [&s, &port, rec, bind = b.tpc_params_cb, slot = kernels_.find(ge::kRingAttnKernel)](
                                const OpDispatchRecord& r, std::string* e) {
        ge::TpcLaunchParams vector{};
        LaunchGroups        groups;
        if (slot != nullptr) vector.kernel_text_hbm_va = slot->hbm_va, vector.code_hash = slot->code_hash;
        if (!bind(r, vector, e) || !s.attention->launches(vector, groups, e)) return false;
        return launch_groups(groups, port, rec, e);
    };
}

// Groups of launches into the record `rec`, or without one on `port`, one launch after the other.
bool DecoderRank::launch_groups(LaunchGroups& groups, LaunchPort& port, StepRecorder* rec, std::string* err) {
    if (rec != nullptr) return rec->keep_groups(groups), true;
    for (const auto& group : groups) {
        for (const ge::ChainOpSpec& op : group) {
            const bool ok = op.engine_group == ge::kScalGroupTpc
                                ? port.launch_tpc_sync(op.tpc, nullptr, err)
                                : port.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr, err);
            if (!ok) return false;
        }
    }
    return true;
}

// One launch in place of a joined quant's three, at the place of its last one.
void DecoderRank::add_joins(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const {
    enum Part : uint8_t { kNone, kSilent, kLast };
    auto parts = std::make_shared<std::vector<std::pair<Part, uint32_t>>>(s.trace.ops.size(), std::pair{kNone, 0u});
    for (const ScaledQuant& q : s.joins) {
        (*parts)[q.scale] = (*parts)[q.peaks] = {kSilent, q.scale};
        (*parts)[q.codes] = {kLast, q.scale};
    }
    const auto part = [parts](const OpDispatchRecord& r) {
        return r.dispatch_idx < parts->size() ? (*parts)[r.dispatch_idx] : std::pair{kNone, 0u};
    };
    b.op_hooks.replace_pred = [part, other = b.op_hooks.replace_pred](const OpDispatchRecord& r) {
        return part(r).first != kNone || (other && other(r));
    };
    b.op_hooks.replace_fn = [this, part, &s, &port, bind = b.tpc_params_cb, other = b.op_hooks.replace_fn](
                                const OpDispatchRecord& r, std::string* e) {
        const auto [what, scale] = part(r);
        if (what == kNone) return other(r, e);
        if (what == kSilent) return true;
        const ge::TpcKernelSlot* slot = kernels_.find(ge::kScaledRowQuantKernel);
        if (slot == nullptr || !slot->loaded) return fail(e, std::string("no built kernel ") + ge::kScaledRowQuantKernel);
        ge::TpcLaunchParams from{}, codes{};
        from.kernel_text_hbm_va = codes.kernel_text_hbm_va = slot->hbm_va;  // the binder wants a placed kernel
        return bind(s.trace.ops[scale], from, e) && bind(r, codes, e) &&
               port.launch_tpc_sync(join_scaled_quant(from, codes, *slot), nullptr, e);
    };
}

namespace {
using LaunchesAt = std::map<uint32_t, const ge::TpcLaunchParams*>;  // by record; null: one another launch stands for

// `at`'s launch in place of each record it names, nothing for a null one, the hooks of before for the rest. The executor
// runs no `after` hook behind a replaced record, so a launch runs it itself: without it a drafter would miss the layers it
// reads.
void replace_at(LiveStepBuffers& b, std::shared_ptr<const LaunchesAt> at, LaunchPort& port) {
    b.op_hooks.replace_pred = [at, other = b.op_hooks.replace_pred](const OpDispatchRecord& r) {
        return at->count(r.dispatch_idx) != 0u || (other && other(r));
    };
    b.op_hooks.replace_fn = [at, &port, other = b.op_hooks.replace_fn, reads = b.op_hooks.sync_after, after = b.op_hooks.after](
                                const OpDispatchRecord& r, std::string* e) {
        const auto one = at->find(r.dispatch_idx);
        if (one == at->end()) return other(r, e);
        if (one->second == nullptr) return true;
        return port.launch_tpc_sync(*one->second, nullptr, e) && (!after || !reads || !reads(r) || after(r, e));
    };
}
}  // namespace

// The fused launch at the place of a pair's first record, nothing at the quant's: what the first one leaves beside the
// quant's rows, the stream a hook reads right after it, is there as before.
void DecoderRank::add_fused(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const {
    auto at = std::make_shared<LaunchesAt>();
    for (size_t i = 0u; i < s.fused.size(); ++i) (*at)[s.fused[i].lead] = &s.fused_launches[i], (*at)[s.fused[i].quant] = nullptr;
    replace_at(b, std::move(at), port);
}

// The fused QKV launch at the place of a group's last record, nothing at the others'. A size planned again since its
// launches were bound (another arena) runs its records as they are.
void DecoderRank::add_qkv(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const {
    const auto placed = qkv_.find(&s);
    if (placed == qkv_.end() || placed->second.groups.empty()) return;
    const QkvPlaced& p = placed->second;
    if (p.arena_va != s.arena_va || p.arena_bytes != s.plan.arena_bytes) return;
    auto at = std::make_shared<LaunchesAt>();
    for (size_t i = 0u; i < p.groups.size(); ++i) {
        const QkvGroup& g = p.groups[i];
        (*at)[g.q_norm] = (*at)[g.k_norm] = nullptr;
        (*at)[g.q_rope] = (*at)[g.k_rope] = (*at)[g.k_write] = (*at)[g.v_write] = nullptr;
        (*at)[g.last()] = &p.launches[i];
    }
    replace_at(b, std::move(at), port);
}

// Only the vector attention path leaves the arena unused. Reject every
// competing SRAM record, including those between two eligible projections.
bool DecoderRank::bind_edma(Shape& s, LaunchPort& port, LiveStepBuffers& b,
                            std::span<const StepRow> rows,
                            std::shared_ptr<ge::edma_sram::LiveRun>& run, std::string* err) {
    namespace ed = ge::edma_sram;
    if (!ed::edma_async_sram_from_env() || opts_.world != 1 || s.rows != 256 ||
        rows.size() != s.rows || s.logit_rows != 1 || s.attention || drafter_ ||
        opts_.time_launches || b.op_hooks.replace_pred || b.op_hooks.expand_pred ||
        sram_->used_bytes()) return true;
    for (const auto& row : rows)
        if (row.slot != rows.front().slot) return true;
#if defined(__cpp_rtti)
    auto* hw = dynamic_cast<DirectScalLaunchPort*>(&port);
#else
    DirectScalLaunchPort* hw = nullptr;
    (void)port;
#endif
    auto* card = hw ? hw->card() : nullptr;
    if (!card || opts_.sram_base != card->sram_base_addr() ||
        opts_.sram_bytes != card->sram_size_bytes()) return true;

    std::vector<ed::DenseOp> ops;
    for (const auto& op : s.trace.ops) {
        // With legacy ping-pong disabled the trace may name usable_base()
        // as its default even for HBM-only ops. No tile or prefetch is allowed.
        if ((op.sram_va && op.sram_va != sram_->usable_base()) || op.async_prefetch ||
            op.tile_bank || op.tile_pipe != TilePipe::kOff ||
            (op.op_kind != StepOpKind::TPC && op.op_kind != StepOpKind::MME)) return true;
        if (op.op_kind != StepOpKind::MME || op.layer_idx < 0 ||
            op.rmw_fused || op.split_k != 1 || op.mme_fp8_out || op.rows != s.rows) continue;
        const auto& k = op.mme_shape;
        if (!ed::live_shape(k.m, k.k, k.n, s.request.prefill_chunk_tokens) ||
            k.dtype != ge::MmeDType::FP8_143 || k.out_dtype != ge::MmeDType::BF16) continue;
        const auto weight = b.op_weight_vas.find("L" + std::to_string(op.layer_idx) + "." + op.op_name);
        if (weight == b.op_weight_vas.end() || !weight->second) continue;
        const auto desc = mme_.lookup(k);
        if (!desc) return true;
        ed::DenseOp bound{op.dispatch_idx, *desc};
        bound.b = weight->second;
        if (!b.mme_addrs_cb(op, bound.a, bound.c, nullptr)) return true;
        ops.push_back(std::move(bound));
    }
    if (ops.size() < 2) return true;
    const auto bytes = 2 * ed::kLiveWeightBytes;
    // Protect the low scratch prefix even if a record names usable_base().
    const uint64_t start = ed::kSramBudgetBytes - ed::kLiveTopGuard - bytes;
    const uint64_t bottom = ge::kSramReservedBottom;
    if (opts_.sram_bytes != ed::kSramBudgetBytes || bottom >= start ||
        sram_->usable_base() != opts_.sram_base + bottom ||
        !sram_->alloc(start - bottom, 256)) return true;
    const auto lease = sram_->alloc(bytes, 256);
    if (!lease || *lease != opts_.sram_base + start) return true;
    const auto slots = ed::live_windows(opts_.sram_base, opts_.sram_bytes,
                                        ge::kSramReservedBottom, *lease, bytes);
    if (!slots) return true;
    std::string why;
    run = ed::prepare_live_run(*card, *slots, std::move(ops), s.request.prefill_chunk_tokens, &why);
    if (!run) {
        if (card->poisoned()) return fail(err, "EDMA preparation failed: " + why);
        return true;
    }
    b.op_hooks.replace_pred = [run](const OpDispatchRecord& op) {
        const auto it = std::lower_bound(run->ops.begin(), run->ops.end(), op.dispatch_idx,
            [](const ed::DenseOp& x, uint32_t i) { return x.dispatch < i; });
        return it != run->ops.end() && it->dispatch == op.dispatch_idx;
    };
    b.op_hooks.replace_fn = [card, run](const OpDispatchRecord& op, std::string* e) {
        const size_t i = run->next;
        if (i >= run->ops.size() || run->ops[i].dispatch != op.dispatch_idx ||
            op.op_kind != StepOpKind::MME || !(run->ops[i].desc.key == op.mme_shape))
            return fail(e, "unexpected EDMA consumer order");
        return ed::issue_live_pair(*card, *run, i, e);
    };
    return true;
}

// Each fused write must own its (slot, ring_row) destination in full and window rings.
// Bucket padding fails rows.size() != count; distinct positions in one chat slot are safe.
static bool distinct_decode_writes(std::span<const StepRow> rows, uint32_t count, const KvPlan& kv) noexcept {
    return ::banz::core::decoder::distinct_decode_writes(rows, count, kv.full_rows, kv.window_rows);
}

bool DecoderRank::launch_all(Shape& s, LaunchPort& port, const SumOverRanks& sum, const StepWatch& watch,
                             std::string* err, StepRecorder* rec, std::span<const StepRow> rows,
                             std::span<const StepRow> laid_rows) {
    s.exec->set_launch_port(&port);
    LiveStepBuffers with = buffers(s, sum, watch, laid_rows);
    if (drafter_ != nullptr) add_taps(with, s, port);
    if (s.attention != nullptr) add_matrix_attention(with, s, port, rec);
    if (!s.joins.empty()) add_joins(with, s, port);
    if (!s.fused.empty()) add_fused(with, s, port);
    if (qkv_live_ && qkv_join_takes(s.rows) && (rec || distinct_decode_writes(rows, s.rows, kv_))) add_qkv(with, s, port);
    std::shared_ptr<ge::edma_sram::LiveRun> run;
    const bool attempt = !rec && !watch.any() && !rows.empty() &&
                         ge::edma_sram::edma_async_sram_from_env();
    const auto mark = attempt ? sram_->checkpoint() : 0;
    if (attempt && !bind_edma(s, port, with, rows, run, err)) {
        sram_->rewind(mark);
        s.exec->set_launch_port(nullptr);
        return false;
    }
    if (attempt && !run) sram_->rewind(mark);
    const StepExecTrace done = s.exec->execute_live_step(s.request, with);
    if (run) sram_->rewind(mark);
    s.exec->set_launch_port(nullptr);
    if (done.ok && run && run->next != run->ops.size()) return fail(err, "incomplete EDMA run");
    if (done.ok && run && !run->reported) {
        std::fprintf(stderr, "[INFO] EDMA dense prefill: %zu MME, %zu five-engine copies, "
                             "first SRAM VA=0x%llx, all compute joins complete\n",
                     run->next, run->next - 1, static_cast<unsigned long long>(run->first));
        run->reported = true;
    }
    if (done.ok && watch.trace) watch.trace(done);
    if (!done.ok) return fail(err, "step: " + first_errors(done.errors));
    if (s.peaks_va != 0u && !port.launch_tpc_sync(s.peaks, nullptr, err)) return false;
    if (s.greedy.tokens_va != 0u && (!port.launch_tpc_sync(s.greedy.argmax, nullptr, err) || !port.launch_tpc_sync(s.greedy.finish, nullptr, err))) return false;
    return drafter_ == nullptr || drafter_->follow(s.rows, port, err);
}

// The written tensors of every kernel the routes name: those a route writes and the pages of a KV write ("dst"). The list
// ends before the first tensor the route does not name (an optional one): a launch with more tensors stays unknown.
KernelWrites DecoderRank::kernel_writes() const {
    KernelWrites out;
    for (const act::OpRoute& route : routes_.ops) {
        const ge::TpcKernelSlot*         slot   = route.kernel.empty() ? nullptr : kernels_.find(route.kernel);
        const binders::KernelArgLayout*  layout = route.kernel.empty() ? nullptr : binders::LayoutRegistry::builtin().find(route.kernel);
        if (slot == nullptr || !slot->loaded || layout == nullptr) continue;
        std::vector<bool> writes;
        for (const binders::KernelArg& arg : layout->args) {
            if (arg.type != binders::ArgType::Tensor) continue;
            const auto p = std::find_if(route.params.begin(), route.params.end(), [&](const act::ParamRoute& r) { return r.param == arg.name; });
            if (p == route.params.end()) break;
            writes.push_back(p->role == act::Role::Out || p->role == act::Role::InOut || (p->role == act::Role::External && p->param == "dst"));
        }
        std::vector<bool>& kept = out[slot->hbm_va];
        kept.resize(std::max(kept.size(), writes.size()), false);
        for (size_t i = 0u; i < writes.size(); ++i) kept[i] = kept[i] || writes[i];
    }
    const ge::TpcKernelSlot* peaks = card_pick_asked() ? kernels_.find(ge::kRowPeakKernel) : nullptr;
    if (peaks != nullptr) out[peaks->hbm_va] = {false, true, true, true};
    const auto add = [&](const char* kernel, std::vector<bool> writes) {
        const ge::TpcKernelSlot* slot = kernels_.find(kernel);
        if (slot != nullptr && slot->loaded) out[slot->hbm_va] = std::move(writes);
    };
    if (oncard_sample_) add(oncard::kArgmaxPartKernel, {false, true, true, true}), add(oncard::kArgmaxFinishKernel, {false, false, false, true});
    if (qkv_live_) add(qkv::name, {false, false, false, false, false, false, true, true, true});  // q_out, k_pages, v_pages
    if (binders::fused_row_quant_f8_from_env()) {
        add(binders::kFusedSigmoidMulRowQuantKernel, {false, false, true, true});
        add(binders::kFusedScaleNormRowQuantKernel, {false, false, false, false, true, true, true});
        add(fused_quant_kernel(FusedQuantKind::PostNorm), {false, false, false, false, true, true, true});
    }
    return out;
}

// Records the step of a size and stages its chains; s.chained says whether every rank has them. False: the step itself
// cannot be recorded.
bool DecoderRank::try_chains(Shape& s, const LaunchPort& port, std::string& why, std::string* err) {
    why.clear();
    StepRecorder       rec(port, {matrix_cut_, step_levels_, step_levels_ ? kernel_writes() : KernelWrites{}});
    const SumOverRanks keep = [&rec](uint64_t va, uint64_t n, std::string* e) { return rec.sum(va, n, e); };
    if (!launch_all(s, rec, opts_.world > 1u ? keep : SumOverRanks{}, {}, err, &rec)) return false;
    const uint32_t before = rec.groups();
    const bool     mine   = s.chains.build(rec, *link_, opts_.world, s.rows, &why);
    s.asked         = true;
    if (s.attention != nullptr) {
        std::fprintf(stderr, "[INFO] decoder matrix attention: rank %u, %u rows: %s\n", opts_.rank, s.rows,
                     s.attention->shape().c_str());
    }
    if (step_levels_) std::fprintf(stderr, "[INFO] decoder step levels: rank %u, %u rows: %u groups in place of %u\n", opts_.rank, s.rows, s.chains.groups(), before);
    if (rec.pieces() > 0u) std::fprintf(stderr, "[INFO] decoder matrix cut: rank %u, %u rows: %u pieces\n", opts_.rank, s.rows, rec.pieces());
    s.chained       = link_->all_agree ? link_->all_agree(mine) : mine;
    if (mine && !s.chained) why = "another rank has no chains";
    return true;
}

// Forgets the chains of every step size and every draft size and gives their images back: they lie in one arena. A size
// that had chains is asked again at its next launch. No image is in use: a step waits for its chains. True when a size had
// chains.
bool DecoderRank::drop_chains() {
    bool       had    = false;
    const auto forget = [&](auto& kept) {
        had = had || kept.chained;
        if (kept.chained) kept.asked = false;
        kept.chained = false;
        kept.chains.drop(*link_);
    };
    for (auto& [size, s] : shapes_) forget(*s);
    for (auto& [size, d] : draft_chains_) forget(d);
    link_->arena.give_back();
    chained_ = false;
    return had;
}

// The chains of a step size at its first step. When a rank finds no room beside the sizes staged so far, all ranks drop
// those and try once more: the ranks run the same steps, so they drop at the same one. Every rank must have the chains,
// or all launch one by one.
bool DecoderRank::make_chains(Shape& s, const LaunchPort& port, std::string* err) {
    if (opts_.world == 1u && link_ != nullptr && link_->arena.max_bytes() > 0u) {
        const size_t soft_cap = (link_->arena.max_bytes() * 78u) / 100u;
        const auto   held     = [&](const Shape* cand) {
            return cand == &s || cand == last_ || cand->formed || warmed_.count(cand) > 0u || !cand->chained;
        };
        while (link_->arena.used_bytes() > soft_cap) {
            const Shape* const* oldest = shape_use_.oldest(held);
            if (oldest == nullptr) {
                size_t dropped_drafts = 0u;
                for (auto& [dsize, d] : draft_chains_) {
                    if (!d.chained) continue;
                    d.chains.drop(*link_);
                    d.chained = false;
                    d.asked   = false;
                    ++dropped_drafts;
                }
                if (dropped_drafts > 0u) {
                    std::fprintf(stderr, "[INFO] decoder chain: rank %u, trimmed %zu draft chains for headroom\n",
                                 opts_.rank, dropped_drafts);
                }
                break;
            }
            const Shape* gone = *oldest;
            shape_use_.gone(gone);
            for (auto it = shapes_.begin(); it != shapes_.end(); ++it) {
                if (it->second.get() != gone) continue;
                let_go(*it->second);
                shapes_.erase(it);
                break;
            }
        }
    }
    std::string why;
    if (!try_chains(s, port, why, err)) return false;
    const auto is_arena_full = [](const std::string& msg) {
        return msg.find("HostEcbArena") != std::string::npos || msg.find("exhaust") != std::string::npos ||
               msg.find("no room") != std::string::npos || msg.find("out of room") != std::string::npos;
    };
    const auto any_rank = [&](bool mine) {
        return link_->all_agree ? !link_->all_agree(!mine) : mine;
    };
    bool arena_full = !s.chained && any_rank(is_arena_full(why));
    if (arena_full) {
        // First evict oldest non-warmed, non-formed shapes in batches of 4 in rank lockstep.
        size_t evicted_total = 0u;
        const auto held = [&](const Shape* cand) {
            return cand == &s || cand == last_ || cand->formed || warmed_.count(cand) > 0u || !cand->chained;
        };
        while (!s.chained && arena_full && evicted_total < 32u) {
            size_t evicted_batch = 0u;
            while (evicted_batch < 4u && evicted_total < 32u) {
                const Shape* const* oldest = shape_use_.oldest(held);
                if (oldest == nullptr) break;
                const Shape* gone = *oldest;
                shape_use_.gone(gone);
                for (auto it = shapes_.begin(); it != shapes_.end(); ++it) {
                    if (it->second.get() != gone) continue;
                    let_go(*it->second);
                    shapes_.erase(it);
                    break;
                }
                ++evicted_batch;
                ++evicted_total;
            }
            if (evicted_batch == 0u) {
                // Also reclaim cached draft chains when no evictable decoder shapes remain.
                size_t dropped_drafts = 0u;
                for (auto& [dsize, d] : draft_chains_) {
                    if (!d.chained) continue;
                    d.chains.drop(*link_);
                    d.chained = false;
                    d.asked   = false;
                    ++dropped_drafts;
                }
                const bool any_dropped = any_rank(dropped_drafts > 0u);
                if (!any_dropped) break;
                std::fprintf(stderr, "[INFO] decoder chain: rank %u, reclaimed %zu draft chains for room\n",
                             opts_.rank, dropped_drafts);
                if (!try_chains(s, port, why, err)) return false;
                arena_full = !s.chained && any_rank(is_arena_full(why));
                break;
            }
            std::fprintf(stderr, "[INFO] decoder chain: rank %u, evicted %zu LRU shapes for room (%zu total): %s\n",
                         opts_.rank, evicted_batch, evicted_total, why.c_str());
            if (!try_chains(s, port, why, err)) return false;
            arena_full = !s.chained && any_rank(is_arena_full(why));
        }
        // Only fall back to full drop if LRU eviction and draft reclamation could not satisfy an arena-full refusal.
        if (!s.chained && arena_full && evicted_total == 0u) {
            const bool dropped = drop_chains();
            if (any_rank(dropped)) {
                std::fprintf(stderr, "[INFO] decoder chain: rank %u, the images of the other step sizes are dropped: %s\n",
                             opts_.rank, why.c_str());
                if (!try_chains(s, port, why, err)) return false;
            }
        }
    }
    if (s.chained) {
        std::fprintf(stderr, "[INFO] decoder chain: rank %u, %u rows, %u with logits: %u launches and %u sums in %u chains\n",
                     opts_.rank, s.rows, s.logit_rows, s.chains.launches(), s.chains.sums(), s.chains.chains());
    } else {
        std::fprintf(stderr, "[WARN] decoder chain: rank %u, %u rows, %u with logits run launch by launch: %s\n",
                     opts_.rank, s.rows, s.logit_rows, why.c_str());
    }
    return true;
}

bool DecoderRank::use_forms(const std::string& folder, const LaunchPort& port, std::string& why) {
    if (kv_va_ == 0u || link_ == nullptr || link_->mode == chain::StepListMode::kOff) return why = "steps do not run as chains", false;
    forms_ = StepForms::open(*this, port, folder, why);
    return forms_ != nullptr;
}

const StepChains* DecoderRank::last_chains() const noexcept {
    return chained_ && last_ != nullptr ? &last_->chains : nullptr;
}

chain::multistep::Setting DecoderRank::multistep_chain_setting() const noexcept {
    return chain::multistep::from_env();
}

chain::multistep::Plan DecoderRank::plan_multistep_chain(const chain::multistep::Request& req) const noexcept {
    return chain::multistep::plan(multistep_chain_setting(), req);
}

// Chats that check drafts beside prompt pieces: their rows laid out as in a step of checks alone, then the pieces. False: no
// chat brings more than a row, or it does not fit; the rows with logits then read alone.
bool DecoderRank::lay_beside(std::span<const StepRow> rows, uint32_t logit_rows, RunRows& run, AttentionRows& reads) {
    if (checks_ == nullptr || !piece_attn_ || logit_rows == 0u || logit_rows >= rows.size()) return false;
    const CheckLayout checks = checks_->layout(check_runs(rows.first(logit_rows)));
    if (checks.share == 0u) return false;
    CheckRows laid = lay_checks(rows.first(logit_rows), checks);
    laid.rows.insert(laid.rows.end(), rows.begin() + logit_rows, rows.end());
    std::vector<StepRow> all = grouped_rows(laid.rows, checks.rows(), checks.rows(), opts_.max_rows, whole_steps_);
    if (all.empty()) return false;
    reads = attention_rows(all, checks.rows(), kv_.full_rows, key_quarters_);
    if (reads.singles == all.size()) return false;
    cut_pieces(all, kv_.full_rows, key_quarters_, reads);
    reads.singles = checks.singles, reads.checked = checks.rows() - checks.singles, reads.share = checks.share;
    run           = {std::move(all), std::move(laid.at)};
    return true;
}

// The step size `rows` run at, and the rows with their padding.
DecoderRank::Shape* DecoderRank::shape_of(std::span<const StepRow> rows, uint32_t logit_rows, RunRows& run, std::string* err) {
    const std::string why = kv_va_ == 0u ? "a step before load" : row_refusal(kv_, rows);
    if (!why.empty()) return fail(err, why), nullptr;
    const CheckLayout checks = checks_ != nullptr && logit_rows == rows.size() ? checks_->layout(check_runs(rows)) : CheckLayout{};
    if (checks.share > 0u) {
        CheckRows laid = lay_checks(rows, checks);
        run            = {std::move(laid.rows), std::move(laid.at)};
        AttentionRows reads = attention_rows(run.rows, checks.rows(), kv_.full_rows, key_quarters_);
        reads.singles = checks.singles, reads.share = checks.share;
        return shape(checks.rows(), checks.rows(), reads, err);
    }
    if (AttentionRows beside; lay_beside(rows, logit_rows, run, beside)) {
        return shape(static_cast<uint32_t>(run.rows.size()), beside.singles + beside.checked, beside, err);
    }
    uint32_t alone = logit_rows;
    run = {padded(rows, logit_rows, alone), {}};
    AttentionRows reads = matrix_attn_ ? attention_rows(run.rows, alone, kv_.full_rows, key_quarters_) : AttentionRows{};
    if (piece_attn_ && reads.singles < run.rows.size()) cut_pieces(run.rows, kv_.full_rows, key_quarters_, reads);
    return shape(static_cast<uint32_t>(run.rows.size()), logit_rows, reads, err);
}

bool DecoderRank::prepare(std::span<const StepRow> rows, uint32_t logit_rows, const LaunchPort& port, bool& fits, std::string* err) {
    fits = link_ != nullptr && link_->mode != chain::StepListMode::kOff;
    if (!fits) return true;
    RunRows run;
    Shape*  s = shape_of(rows, logit_rows, run, err);
    if (s == nullptr) return false;
    if (s->asked) return true;
    if (forms_ != nullptr) {
        const bool mine   = forms_->build(*s, *link_, run.rows);
        const bool agreed = (opts_.world > 1u && link_->all_agree) ? link_->all_agree(mine) : mine;
        if (agreed) return s->formed = s->asked = s->chained = true;
        if (mine) s->chains.drop(*link_);
    }
    std::string why;
    if (!try_chains(*s, port, why, err)) return false;
    fits = s->chained;
    if (fits) return warmed_.insert(s), true;
    std::fprintf(stderr, "[INFO] decoder warm: rank %u stops at %u rows, %u with logits: %s\n", opts_.rank, s->rows, s->logit_rows, why.c_str());
    s->asked = false;  // its own first step asks again, and may then drop others
    s->chains.drop(*link_);
    return true;
}

bool DecoderRank::step_window(std::span<const StepRow> rows, uint32_t logit_rows, LaunchPort& port,
                              const SumOverRanks& sum, const StepWatch& watch, chain::multistep::Request request,
                              WindowResult& out, std::string* err, std::span<const uint32_t> reference) {
    namespace ms = chain::multistep;
    out = {};
    if (!window_.single_allowed()) return fail(err, "unfinished or failed decode window");
    const auto single = [&] {
        if (!step(rows, logit_rows, port, sum, watch, err)) return false;
        out.route = ms::Route::single;
        return true;
    };
    if (rows.size() != 1u || logit_rows != 1u || opts_.world != 1u || opts_.rank != 0u) return single();

    const auto setting = multistep_chain_setting();
    request.limit = std::min(request.limit, opts_.context);
    request.eligible = request.eligible && !watch.any() && !opts_.time_launches && !drafter_ &&
                       oncard_sample_ && ops_.read_back && link_ && link_->mode != chain::StepListMode::kOff;
    const auto plan = ms::plan(setting, request);
    if (plan.route == ms::Route::done) {
        out.route = ms::Route::done;
        out.commit.next_position = request.position;
        return true;
    }
    if (plan.route == ms::Route::invalid) return fail(err, "invalid decode window bounds or stop IDs");
    if (plan.route == ms::Route::single) return single();

    StepRow row = rows.front();
    if (row.position < 0 || static_cast<uint32_t>(row.position) != request.position ||
        row.token < 0 || static_cast<uint32_t>(row.token) >= request.vocab ||
        request.vocab != graph_.spec().vocab_size || row.slot < 0 || static_cast<uint32_t>(row.slot) >= opts_.slots)
        return fail(err, "decode window does not match the input row or vocabulary");

    // Use only an already recorded, unpadded vector step. A cold start goes
    // through step(), which can build the chains for the next call.
    RunRows run;
    Shape* s = shape_of(rows, logit_rows, run, err);
    if (!s) return false;
    if (!s->chained || s->formed || s->attention || s->rows != 1u || s->logit_rows != 1u ||
        !s->greedy.tokens_va || !run.at.empty() || run.rows.size() != 1u) return single();
    const auto ticket = window_.begin(setting, request);
    if (!ticket) return single();
    if (!window_.start_serial(*ticket)) {
        if (!window_.cancel(*ticket)) return fail(err, "cannot cancel decode window");
        return single();
    }

    // From here an error can leave KV writes behind. Never retry as a single
    // or publish stale logits. Recreate the rank after a fault.
    last_ = nullptr;
    chained_ = false;
    last_at_.clear();
    WindowResult pending;
    const auto tokens_va = s->greedy.tokens_va;
    for (unsigned i = 0; i < plan.count; ++i) {
        const std::span<const StepRow> input(&row, 1);
        int32_t token = -1;
        if (!fill_inputs(*s, input, err)) {
            (void)window_.abort(*ticket);
            return false;
        }
        if (i + 1u < plan.count) prepare_side(input, 1u, input);
        if (!s->chains.run(*link_, err) ||
            !ops_.read_back(tokens_va, reinterpret_cast<uint8_t*>(&token), sizeof(token), err)) {
            (void)window_.abort(*ticket);
            return false;
        }
        const auto id = static_cast<uint32_t>(token);
        const bool parity = token >= 0 && row.slot == rows.front().slot && s->greedy.tokens_va == tokens_va &&
                            (reference.empty() || (i < reference.size() && id == reference[i]));
        if (!window_.accept_serial(*ticket, static_cast<uint32_t>(row.position), id, parity))
            return fail(err, "decode window token, position or parity mismatch");
        pending.tokens[i] = id;
        if (window_.phase() == ms::Phase::ready) break;
        row.token = token;
        ++row.position;
    }
    const auto commit = window_.commit(*ticket);
    if (!commit) {
        (void)window_.abort(*ticket);
        return fail(err, "incomplete decode window");
    }
    last_ = s;
    chained_ = true;
    pending.route = ms::Route::chain;
    pending.commit = *commit;
    out = pending;
    return true;
}

bool DecoderRank::step(std::span<const StepRow> rows, uint32_t logit_rows, LaunchPort& port, const SumOverRanks& sum,
                       const StepWatch& watch, std::string* err) {
    if (!window_.single_allowed()) return fail(err, "unfinished or failed decode window");
    if (opts_.world > 1u && !sum) return fail(err, "a split model needs a sum over its ranks");
    const bool traced = step_host_trace_asked();
    HostLaps   laps(traced, step_host_trace(opts_.rank));
    RunRows run;
    Shape*  s = shape_of(rows, logit_rows, run, err);
    if (s == nullptr || !fill_inputs(*s, run.rows, err)) return false;
    if (drafter_ != nullptr && !drafter_->follow_inputs(run.rows, err)) return false;
    laps.add(StepHostTrace::kFill);
    const bool repeated = qkv_live_ && s->rows == s->logit_rows && qkv_join_takes(s->rows) &&
                          !distinct_decode_writes(rows, s->rows, kv_);
    const bool may_chain = link_ != nullptr && link_->mode != chain::StepListMode::kOff && !watch.any() && !repeated;
    if (may_chain && !s->asked && forms_ != nullptr) forms_->too_late(*s);
    if (may_chain && !s->asked && !make_chains(*s, port, err)) return false;
    const bool chained = may_chain && s->chained;
    prepare_side(rows, logit_rows, run.rows);  // before the wait: its tables are made while the card runs this step
    laps.skip();
    if (!(chained ? s->chains.run(*link_, err) : launch_all(*s, port, sum, watch, err, nullptr, rows, run.rows))) return false;
    laps.add(StepHostTrace::kSubmitWait);
    chained_ = chained;
    last_    = s;
    last_at_ = std::move(run.at);
    if (traced) note_host_step();
    return true;
}

// The chains of a draft size at its first draft; without room it takes that of the other sizes, as a step does (one card:
// no other rank to agree with).
bool DecoderRank::make_draft_chains(DraftChains& c, const DraftSize& size, const LaunchPort& port, std::string* err) {
    const auto [seats, depth, keys] = size;
    std::string why;
    const auto  is_arena_full = [](const std::string& msg) {
        return msg.find("HostEcbArena") != std::string::npos || msg.find("exhaust") != std::string::npos ||
               msg.find("no room") != std::string::npos || msg.find("out of room") != std::string::npos;
    };
    const auto record = [&] {
        why.clear();
        StepRecorder rec(port);
        if (!draft_launches(c, size, rec, &rec, err)) return false;
        c.chained = c.chains.build(rec, *link_, opts_.world, seats * drafter_->block(), &why);
        c.asked   = true;
        return true;
    };
    if (opts_.world == 1u && link_ != nullptr && link_->arena.max_bytes() > 0u) {
        const size_t soft_cap = (link_->arena.max_bytes() * 78u) / 100u;
        const auto   held     = [&](const Shape* cand) {
            return cand == last_ || cand->formed || warmed_.count(cand) > 0u || !cand->chained;
        };
        while (link_->arena.used_bytes() > soft_cap) {
            const Shape* const* oldest = shape_use_.oldest(held);
            if (oldest == nullptr) {
                size_t dropped_drafts = 0u;
                for (auto& [dsize, d] : draft_chains_) {
                    if (&d == &c || !d.chained) continue;
                    d.chains.drop(*link_);
                    d.chained = false;
                    d.asked   = false;
                    ++dropped_drafts;
                }
                if (dropped_drafts > 0u) {
                    std::fprintf(stderr, "[INFO] draft chain: rank %u, trimmed %zu draft chains for headroom\n",
                                 opts_.rank, dropped_drafts);
                }
                break;
            }
            const Shape* gone = *oldest;
            shape_use_.gone(gone);
            for (auto it = shapes_.begin(); it != shapes_.end(); ++it) {
                if (it->second.get() != gone) continue;
                let_go(*it->second);
                shapes_.erase(it);
                break;
            }
        }
    }
    if (!record()) return false;
    if (!c.chained && is_arena_full(why)) {
        size_t dropped_drafts = 0u;
        for (auto& [dsize, d] : draft_chains_) {
            if (&d == &c || !d.chained) continue;
            d.chains.drop(*link_);
            d.chained = false;
            d.asked   = false;
            ++dropped_drafts;
        }
        if (dropped_drafts > 0u) {
            if (!record()) return false;
        }
        size_t evicted = 0u;
        const auto held = [&](const Shape* cand) {
            return cand == last_ || cand->formed || warmed_.count(cand) > 0u || !cand->chained;
        };
        while (!c.chained && is_arena_full(why) && evicted < 16u) {
            size_t batch = 0u;
            while (batch < 4u && evicted < 16u) {
                const Shape* const* oldest = shape_use_.oldest(held);
                if (oldest == nullptr) break;
                const Shape* gone = *oldest;
                shape_use_.gone(gone);
                for (auto it = shapes_.begin(); it != shapes_.end(); ++it) {
                    if (it->second.get() != gone) continue;
                    let_go(*it->second);
                    shapes_.erase(it);
                    break;
                }
                ++batch;
                ++evicted;
            }
            if (batch == 0u) break;
            if (!record()) return false;
        }
    }
    std::fprintf(stderr, "[%s] draft chain: %u chats, %u drafts each%s%s\n", c.chained ? "INFO" : "WARN", seats, depth,
                 c.chained ? "" : ", launch by launch: ", c.chained ? "" : why.c_str());
    if (c.attention != nullptr) std::fprintf(stderr, "[INFO] draft matrix attention: %u keys: %s\n", keys, c.attention->shape().c_str());
    return true;
}

// The drafter's launches of a size, its attention in the matrix form where the size names a key bucket.
bool DecoderRank::draft_launches(DraftChains& c, const DraftSize& size, LaunchPort& port, StepRecorder* rec, std::string* err) {
    const auto [seats, depth, keys] = size;
    if (keys == 0u) return drafter_->launch(seats, depth, port, err);
    if (c.attention == nullptr && (c.attention = matrix_attention({0u, keys, drafter_->block()}, err)) == nullptr) return false;
    const ge::TpcKernelSlot* vector = kernels_.find(ge::kRingAttnKernel);
    const auto replace = [&](const ge::TpcLaunchParams& launch, bool& done, std::string* e) {
        if (vector == nullptr || launch.kernel_text_hbm_va != vector->hbm_va) return true;
        LaunchGroups groups;
        done = true;
        return c.attention->launches(launch, groups, e) && launch_groups(groups, port, rec, e);
    };
    return drafter_->launch(seats, depth, port, err, replace);
}

bool DecoderRank::launch_draft(const DraftSize& size, LaunchPort& port, std::string* err) {
    DraftChains& c = draft_chains_[size];
    if (link_ == nullptr || link_->mode == chain::StepListMode::kOff) return draft_launches(c, size, port, nullptr, err);
    if (!c.asked && !make_draft_chains(c, size, port, err)) return false;
    return c.chained ? c.chains.run(*link_, err) : draft_launches(c, size, port, nullptr, err);
}

bool DecoderRank::draft(std::span<const DraftSeat> seats, uint32_t depth, LaunchPort& port,
                        std::vector<std::vector<int32_t>>& out, std::string* err) {
    if (drafter_ == nullptr) return fail(err, "a draft without a loaded drafter");
    if (seats.empty()) return fail(err, "a draft for no chat");
    std::vector<DraftSeat> run(seats.begin(), seats.end());
    std::sort(run.begin(), run.end(), [](const DraftSeat& a, const DraftSeat& b) { return a.slot < b.slot; });
    if (std::adjacent_find(run.begin(), run.end(), [](const DraftSeat& a, const DraftSeat& b) { return a.slot == b.slot; }) != run.end()) {
        return fail(err, "two blocks for one chat");
    }
    // Copies of the last seat fill up to a size draft calls run at: they write the same bytes to the same ring rows.
    run.assign(seats.begin(), seats.end());
    run.resize(run_seats(static_cast<uint32_t>(run.size())), seats.back());
    const auto n = static_cast<uint32_t>(run.size());
    int32_t    last = 0;
    for (const DraftSeat& s : run) last = std::max(last, s.position + static_cast<int32_t>(drafter_->block()) - 1);
    // Whole powers of two also with key_quarters_: a drafter has window layers only, finer buckets would save no wave.
    const uint32_t keys = draft_matrix_ ? key_bucket(last, drafter_->kv().full_rows) : 0u;
    const bool     traced = step_host_trace_asked();
    HostLaps       laps(traced, step_host_trace(opts_.rank));
    if (!drafter_->put_seats(run, depth, err)) return false;
    laps.add(StepHostTrace::kDraftPut);
    if (!launch_draft({n, depth, keys}, port, err)) return false;
    laps.add(StepHostTrace::kDraftRun);
    if (!drafter_->read_drafts(n, depth, out, err)) return false;
    laps.add(StepHostTrace::kDraftRead);
    if (traced) step_host_trace(opts_.rank).drafts.fetch_add(1u, std::memory_order_relaxed);
    out.resize(seats.size());
    return true;
}

bool DecoderRank::verify_trees_card(std::span<const spec_tree::wire::Packet> packets, LaunchPort& port,
                                    std::vector<spec_tree::wire::Result>& out, std::string* err) {
    if (drafter_ == nullptr) return fail(err, "a tree verify without a loaded drafter");
    return drafter_->verify_trees_card(packets, port, out, err);
}

// Where the caller's row ran in the last step.
bool DecoderRank::logits_place(uint32_t row, uint32_t& at, std::string* err) const {
    if (last_ == nullptr || row >= (last_at_.empty() ? last_->logit_rows : last_at_.size())) {
        return fail(err, "no logits of row " + std::to_string(row));
    }
    at = last_at_.empty() ? row : last_at_[row];
    return true;
}

bool DecoderRank::peaks(uint32_t rows, std::vector<RowPeak>& out, std::string* err) {
    HostLaps   laps(step_host_trace_asked(), step_host_trace(opts_.rank));
    const bool ok = read_peaks(rows, out, err);
    laps.add(StepHostTrace::kReadback);
    return ok;
}

bool DecoderRank::read_peaks(uint32_t rows, std::vector<RowPeak>& out, std::string* err) {
    out.assign(rows, {});
    uint32_t at = 0u;
    if (rows == 0u) return true;
    if (!logits_place(rows - 1u, at, err)) return false;
    if (last_->greedy.tokens_va != 0u) return card_tokens(out, err);
    if (last_->peaks_va == 0u && oncard_sample_) return host_peaks(out, err);
    if (last_->peaks_va == 0u) return fail(err, "greedy tokens of a step that did not look for them");
    std::vector<uint8_t> lists(peak_bytes(last_->logit_rows));
    if (!ops_.read_back(last_->peaks_va, lists.data(), lists.size(), err)) return false;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (!logits_place(r, at, err)) return false;
        out[r] = peak_of(lists, last_->logit_rows, at);
    }
    return true;
}

// The tokens the card named, 4 bytes a row. It names them on one rank only, so there is no other value to hold against.
bool DecoderRank::card_tokens(std::vector<RowPeak>& out, std::string* err) {
    std::vector<int32_t> tokens(last_->logit_rows);
    if (!ops_.read_back(last_->greedy.tokens_va, reinterpret_cast<uint8_t*>(tokens.data()), tokens.size() * sizeof(int32_t), err)) return false;
    for (uint32_t r = 0u; r < out.size(); ++r) {
        uint32_t at = 0u;
        if (!logits_place(r, at, err)) return false;
        out[r].id = tokens[at];
        if (out[r].id < 0 || static_cast<uint32_t>(out[r].id) >= graph_.spec().vocab_size) {
            return fail(err, "the card named token " + std::to_string(out[r].id) + " for row " + std::to_string(r));
        }
    }
    return true;
}

// The same from the whole logits, where BANZ_CORE_ONCARD_SAMPLE could not place its launches: what peak_of() finds.
bool DecoderRank::host_peaks(std::vector<RowPeak>& out, std::string* err) {
    const auto         first = static_cast<int32_t>(opts_.rank * head_words());
    std::vector<float> row;
    for (uint32_t r = 0u; r < out.size(); ++r) {
        if (!read_logits(r, row, err)) return false;
        RowPeak& best = out[r];
        best          = {-std::numeric_limits<float>::infinity(), first, first == 0 && !row.empty() && std::isnan(row.front())};
        for (size_t i = 0u; i < row.size(); ++i) {
            if (row[i] > best.value) best.value = row[i], best.id = first + static_cast<int32_t>(i);
        }
    }
    return true;
}

bool DecoderRank::logits(uint32_t row, std::vector<float>& out, std::string* err) {
    HostLaps   laps(step_host_trace_asked(), step_host_trace(opts_.rank));
    const bool ok = read_logits(row, out, err);
    laps.add(StepHostTrace::kReadback);
    return ok;
}

bool DecoderRank::read_logits(uint32_t row, std::vector<float>& out, std::string* err) {
    if (!logits_place(row, row, err)) return false;
    const act::PlannedBuffer* b = last_->plan.find(kLogits);
    if (b == nullptr) return fail(err, std::string("no buffer ") + kLogits);
    const uint64_t step = uint64_t(head_words()) * sizeof(float);
    out.resize(logits_per_row());
    if (!ops_.read_back(last_->arena_va + b->offset + row * step, reinterpret_cast<uint8_t*>(out.data()),
                        out.size() * sizeof(float), err)) {
        return false;
    }
    // x * 1.0f is x for every finite value and infinity: a multiplier of 1 skips a pass over the row (808 KB at most).
    const auto scale = static_cast<float>(graph_.spec().logit_multiplier);
    if (scale != 1.0f) {
        for (float& v : out) v *= scale;
    }
    return true;
}

}  // namespace banz::core::decoder
