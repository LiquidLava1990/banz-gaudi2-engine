// SPDX-License-Identifier: Apache-2.0
// One rank of a row decoder (ModelGraphSpec::step_lowering "row_decoder") from its spec to its logits: the compiled
// graph, the weights, the chats' rings, and one planned step a row count. It reaches the card only through DmaOps
// (memory) and a LaunchPort (launches), so a host test runs the same code over simulated memory. Model free.
//
// A step is a list of rows (token, position, chat slot): a prompt piece, one decode row a chat, or both. The first
// `logit_rows` of them get logits, so a caller puts the rows it needs an answer for first.
//
// Weights lie on the card as they are stored (decoder_weights.hpp), keys and values in 4 bits (decoder_kv.hpp); there is
// no other form of either, so the 4 bit KV ceiling (speed_levers.hpp enforce_4bit_kv_policy) stays on.
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/decoder/block_drafter_rank.hpp"
#include "banz/core/decoder/card_pick.hpp"
#include "banz/core/chain/multistep_chain_core.hpp"
#include "banz/core/decoder/decoder_chain.hpp"
#include "banz/core/decoder/decoder_joins.hpp"
#include "banz/core/decoder/decoder_kv.hpp"
#include "banz/core/decoder/shared_checks.hpp"
#include "banz/core/decoder/decoder_weights.hpp"
#include "banz/core/tight_step_buckets.hpp"
#include "banz/launch_port.hpp"
#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"
#include "banz/mme_cache.hpp"
#include "banz/sram_arena.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ge::edma_sram { struct LiveRun; }

namespace banz::core::decoder {

struct RankOptions {
    uint32_t              world       = 1u;
    uint32_t              rank        = 0u;
    uint32_t              context     = 4096u;  // tokens a chat may hold
    uint32_t              slots       = 1u;     // chats
    uint32_t              max_rows    = 1u;     // rows of the largest step: sizes the window rings
    uint32_t              keep_rows   = 0u;     // rows an ended chat may go back for its next turn: sizes them too
    uint64_t              sram_base   = 0u;
    uint64_t              sram_bytes  = 0u;
    bool                  strict_spec = true;
    std::vector<uint32_t> layers{};             // the layers to run; empty: all
    // Steps run at padded row counts (padded_row_bucket), so a serving rank plans and allocates a bounded set of them.
    bool                  row_buckets = false;
    bool                  time_launches = false;  // StepWatch::trace gets the time of each launch
    // The spec's block drafter runs beside the steps (load_drafter, draft); one card. Off: nothing of a step changes.
    bool                  block_drafts = false;
};

// Sums `values` BF16 values at `va` over the ranks, in place.
using SumOverRanks = std::function<bool(uint64_t va, uint64_t values, std::string* err)>;
struct StepWatch {
    // The stream after `layer` (the embedding for -1), {rows, hidden} BF16 on the card at `va`. The last layer's holds
    // only the rows with logits, the first of the step: nothing reads the others, so their last sum is not made.
    std::function<bool(int32_t layer, uint64_t va, uint64_t bytes, std::string* err)> stream;
    // Like `stream`, but receives the actual laid-out/padded row slice run on the card.
    std::function<bool(int32_t layer, uint64_t va, uint64_t bytes, std::span<const StepRow> laid_rows, std::string* err)> stream_rows;
    // The step's records, timed with RankOptions::time_launches. A step watched in either way runs launch by launch.
    std::function<void(const StepExecTrace& done)> trace;
    bool any() const noexcept { return stream != nullptr || stream_rows != nullptr || trace != nullptr; }
};

// The kernels a row decoder needs beside the canonical ones, from their files in `elf_dir`, by image (`reg` places them
// when it is uploaded).
bool load_decoder_kernels(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::string* err);
// The kernels of a block drafter, asked for only by a rank that runs one.
bool load_block_drafter_kernels(ge::TpcKernelRegistry& reg, const std::string& elf_dir, std::string* err);

// The names placeholder_kernels registers, in their order.
std::vector<std::string> decoder_kernel_names();

// Registers an image without code for every kernel the engine names, each at its own address from `va` in steps of 512
// bytes: what a plan or a host test binds in place of the built kernels.
bool placeholder_kernels(ge::TpcKernelRegistry& reg, uint64_t va, std::string* err);

class StepForms;  // step_forms.hpp

// The step sizes a rank keeps planned at most with BANZ_CORE_TIGHT_STEP_BUCKETS=1; without it every size it met. The cap
// is BANZ_CORE_TIGHT_STEP_BUCKETS_CAP: kShapeCapDefault when unset, empty or not a number, else clamped to
// [kShapeCapLeast, kShapeCapMost]. The sizes warmed before serving (prepare) are never let go, and always have
// kShapeCapWarmRoom more beside them: a live run of 1025 rows warms 130 sizes, and a cap below that rebuilt them live.
inline constexpr const char* kShapeCapEnv      = "BANZ_CORE_TIGHT_STEP_BUCKETS_CAP";
inline constexpr size_t      kShapeCapDefault  = 256u;
inline constexpr size_t      kShapeCapLeast    = 16u;
inline constexpr size_t      kShapeCapMost     = 1024u;
inline constexpr size_t      kShapeCapWarmRoom = 64u;
// The cap `text` names (nullptr: unset); never fails.
size_t shape_cap_from(const char* text) noexcept;
// The cap of this process's BANZ_CORE_TIGHT_STEP_BUCKETS_CAP.
size_t shape_cap() noexcept;

// BANZ_CORE_STEP_HOST_TRACE=1 (off unless exactly 1): the host microseconds of each part of a step and of a draft call,
// summed a rank in atomics, so any thread may read them. Off, no clock is read.
bool step_host_trace_asked() noexcept;
struct StepHostTrace {
    enum Part : size_t { kFill, kSubmitWait, kReadback, kDraftPut, kDraftRun, kDraftRead, kParts };
    std::array<std::atomic<uint64_t>, kParts> us{};
    std::atomic<uint64_t>                     steps{0u}, drafts{0u};
};
inline constexpr uint32_t kTracedRanks = 8u;
StepHostTrace& step_host_trace(uint32_t rank) noexcept;
// One "[STEP_HOST_BREAKDOWN]" line a rank that stepped, means since its start; empty when off or nothing stepped.
std::string step_host_lines();

class DecoderRank {
public:
    DecoderRank();
    ~DecoderRank();
    DecoderRank(const DecoderRank&)            = delete;
    DecoderRank& operator=(const DecoderRank&) = delete;

    // Compiles the graph of the spec and plans the rings. Touches no memory of a card.
    bool compile(const ge::ModelGraphSpec& spec, const RankOptions& opts, std::string* err);
    // Uploads the weights and allocates the rings and rope tables. The regions belong to the DmaOps backend.
    bool load(const TensorSource& source, weights::DmaOps ops, uint32_t threads, std::string* err);
    // The block drafter's own weights and rings, after load, with RankOptions::block_drafts.
    bool load_drafter(const TensorSource& source, uint32_t threads, std::string* err);
    // Plans a step of `rows` rows without a card, with some image registered for every kernel: every record routed, every launch bound at placeholder addresses.
    bool plan_only(uint32_t rows, uint32_t logit_rows, act::ActivationPlan& out, std::string* err);

    // The same for the block drafter: its launches after a step of `rows` rows and those of a draft for `seats` chats, into
    // `port`, with nothing on a card. `ops` only hands out addresses. After compile with block_drafts.
    bool plan_drafter(uint32_t rows, uint32_t seats, uint32_t depth, const TensorSource& source, const weights::DmaOps& ops,
                      LaunchPort& port, std::string* err);

    // From here on steps run as chains with the sums inside (decoder_chain.hpp). A step size some rank cannot chain,
    // and a watched step, run launch by launch as before.
    void set_chain(std::unique_ptr<ChainLink> link) noexcept { link_ = std::move(link); }
    // From here on the chains prepare() builds take the forms of the files in `folder` (step_forms.hpp). After load, with a chain.
    // False: nothing there can be used, and every step size stays as it is.
    bool use_forms(const std::string& folder, const LaunchPort& port, std::string& why);
    // The chains of the last step; nullptr when it ran launch by launch.
    const StepChains* last_chains() const noexcept;
    // The steps whose tables were ready before they began (BANZ_CORE_ASYNC_HOST_PIPE).
    uint64_t prepared_steps() const noexcept { return next_side_ != nullptr ? next_side_->hits() : 0u; }
    // Native multi-step chaining setting and read-only guard planner (BANZ_CORE_MULTISTEP_CHAIN, default off).
    chain::multistep::Setting multistep_chain_setting() const noexcept;
    chain::multistep::Plan    plan_multistep_chain(const chain::multistep::Request& req) const noexcept;

    // Builds the chains of the step size `rows` would run at, without a launch; every rank calls it with the same rows.
    // `fits` false: no chains, or no room beside those built so far (nothing is dropped for it).
    bool prepare(std::span<const StepRow> rows, uint32_t logit_rows, const LaunchPort& port, bool& fits, std::string* err);
    // Runs one step on `port`. `sum` is needed at world > 1.
    bool step(std::span<const StepRow> rows, uint32_t logit_rows, LaunchPort& port, const SumOverRanks& sum,
              const StepWatch& watch, std::string* err);
    struct WindowResult {
        chain::multistep::Route route = chain::multistep::Route::invalid;
        chain::multistep::Commit commit{};
        std::array<uint32_t, chain::multistep::max_steps> tokens{};
    };
    // Hold the stream lock and the slot reservation throughout. Set eligible
    // only for plain greedy decode. A single result already ran step(): sample
    // it normally. A chain result owns commit.count tokens including EOS/stop.
    // Optional reference IDs check every emitted token against a baseline.
    bool step_window(std::span<const StepRow> rows, uint32_t logit_rows, LaunchPort& port,
                     const SumOverRanks& sum, const StepWatch& watch, chain::multistep::Request request,
                     WindowResult& out, std::string* err, std::span<const uint32_t> reference = {});
    // The FP32 logits of the last step's logit row `row`: this rank's part of the vocabulary, the model's multiplier
    // applied; the final softcap is the sampler's (core/sampling/logit_softcap.hpp).
    bool logits(uint32_t row, std::vector<float>& out, std::string* err);
    // The largest value of each of the last step's first `rows` rows in this rank's part of the vocabulary (card_pick.hpp).
    // With BANZ_CORE_ONCARD_SAMPLE the token the card named, 4 bytes a row and no value, or where its launches could not
    // be placed (a missing kernel, more ranks: the log says which) the same found in the whole logits on the host.
    bool peaks(uint32_t rows, std::vector<RowPeak>& out, std::string* err);

    // The `depth` tokens the block drafter puts after each seat's last real token.
    bool draft(std::span<const DraftSeat> seats, uint32_t depth, LaunchPort& port, std::vector<std::vector<int32_t>>& out,
               std::string* err);
    const BlockDrafterRank* drafter() const noexcept { return drafter_.get(); }
    // BANZ_CORE_SPEC_TREE_ONCARD: the drafter's verify of packed trees on the card (BlockDrafterRank::verify_trees_card),
    // what a DecoderStepper::verify_on_card callback runs. False without a drafter or a placed kernel.
    bool verify_trees_card(std::span<const spec_tree::wire::Packet> packets, LaunchPort& port,
                           std::vector<spec_tree::wire::Result>& out, std::string* err);

    const ge::LayerGraph&  graph() const noexcept { return graph_; }
    ge::TpcKernelRegistry& kernels() noexcept { return kernels_; }
    const KvPlan&          kv() const noexcept { return kv_; }
    const PlacedWeights&   weights() const noexcept { return weights_; }
    uint64_t               held_bytes() const noexcept { return weights_.bytes + kv_.bytes; }  // on this rank's card
    uint32_t               logits_per_row() const noexcept;
    // The size a step runs at whose `rows` rows all get logits, and a draft for `seats` chats: both are filled with copies.
    uint32_t run_rows(uint32_t rows) const noexcept;
    uint32_t run_seats(uint32_t seats) const noexcept;
    // The size a step runs at in which every chat checks `rows` rows of its own (shared_checks.hpp; else run_rows).
    uint32_t laid_rows(std::span<const uint32_t> rows);

private:
    friend class StepFormer;  // step_former.hpp: a planned step size in another form
    friend class StepBench;   // step_bench.hpp: one recorded step in many forms
    friend class StepForms;   // step_forms.hpp: the forms files name
    uint32_t head_words() const noexcept;
    struct Shape;  // one planned step size
    struct Side {  // the tables of a step size outside its arena
        uint64_t window_tables = 0u, full_tables = 0u, meta = 0u;          // read by the attention
        uint64_t window_pages = 0u, full_pages = 0u;                       // and by the KV write
        uint64_t end = 0u;
    };
    Side           side_at(uint64_t va, uint32_t rows) const noexcept;
    uint64_t       side_bytes(uint32_t rows) const noexcept;
    // Where a step's rows read and write, {slot, position} each: all that the tables of a step size say.
    using RowPlaces = std::vector<std::pair<int32_t, int32_t>>;
    void   side_image(const RowPlaces& at, std::vector<uint8_t>& out) const;  // those tables as they lie on the card
    const std::vector<uint8_t>& side_tables(std::span<const StepRow> rows, std::vector<uint8_t>& here);
    struct HostPiece {  // `bytes` host bytes for the card at `va`
        uint64_t    va    = 0u;
        const void* data  = nullptr;
        uint64_t    bytes = 0u;
    };
    void   side_pieces(const Side& side, std::span<const StepRow> rows, std::array<std::vector<int32_t>, 5>& tables,
                       std::vector<HostPiece>& pieces) const;
    void   prepare_side(std::span<const StepRow> asked, uint32_t logit_rows, std::span<const StepRow> run);

    std::vector<StepRow> padded(std::span<const StepRow> rows, uint32_t& logit_rows, uint32_t& alone) const;
    struct RunRows {
        std::vector<StepRow>  rows;
        std::vector<uint32_t> at;  // where the caller's rows with logits run; empty: where they stand
    };
    Shape* shape_of(std::span<const StepRow> rows, uint32_t logit_rows, RunRows& run, std::string* err);
    bool   lay_beside(std::span<const StepRow> rows, uint32_t logit_rows, RunRows& run, AttentionRows& reads);
    void   plan_checks();
    Shape* shape(uint32_t rows, uint32_t logit_rows, const AttentionRows& reads, std::string* err);
    void   keep_shapes(const Shape* used);  // BANZ_CORE_TIGHT_STEP_BUCKETS: at most most_shapes() of them
    size_t most_shapes() const noexcept;
    void   let_go(Shape& s);
    bool   build_shape(Shape& s, std::string* err);
    bool   place_peaks(Shape& s, std::string* err);
    const char* place_oncard_sample(Shape& s);
    void   note_oncard_sample(const Shape& s, const char* why) const;
    bool   read_peaks(uint32_t rows, std::vector<RowPeak>& out, std::string* err);  // peaks() without the host trace
    bool   read_logits(uint32_t row, std::vector<float>& out, std::string* err);   // logits() without it
    bool   card_tokens(std::vector<RowPeak>& out, std::string* err);
    bool   host_peaks(std::vector<RowPeak>& out, std::string* err);
    bool   place_fused(Shape& s, std::string* err);
    bool   logits_place(uint32_t row, uint32_t& at, std::string* err) const;
    bool   place_shape(Shape& s, std::string* err);
    void   add_joins(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const;
    void   add_fused(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const;
    const ge::TpcKernelSlot* qkv_slot() const;
    QkvStep qkv_step(const act::ActivationPlan& plan, uint32_t rows) const;
    bool   hold_qkv(act::PlanInput& in, uint32_t rows, std::string* err) const;
    void   place_qkv(const Shape& s);
    bool   qkv_launch(const Shape& s, const QkvGroup& g, const LiveStepBuffers& with, const ge::TpcKernelSlot& slot,
                      ge::TpcLaunchParams& out, std::string& why) const;
    bool   qkv_norm_eps(int32_t layer, float& out, std::string& why) const;
    const ge::OpRopePayload* layer_rope(int32_t layer) const;
    void   add_qkv(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const;
    KernelWrites kernel_writes() const;
    bool   fill_inputs(const Shape& s, std::span<const StepRow> rows, std::string* err);
    bool   put(uint64_t va, const void* data, uint64_t bytes, std::string* err);
    // Pieces whose card ranges meet end to end go up as one staged copy: one submit and one wait in place of one each.
    bool   put_pieces(std::vector<HostPiece> pieces, std::string* err);
    bool   put_run(std::span<const HostPiece> run, std::string* err);
    void   note_host_step();  // BANZ_CORE_STEP_HOST_TRACE: a line every kHostTraceSteps steps
    bool   upload_rope(std::string* err);
    void   attention_views(const Side& side, bool window, const ge::OpAttentionPayload& ap, uint32_t rows,
                           binders::TensorTable& t) const;
    bool   external(const Side& side, const OpDispatchRecord& rec, const ge::LayerOpNode& node, binders::OpBindInput& in,
                    binders::TensorTable& t, std::string* err) const;
    LiveStepBuffers buffers(const Shape& s, const SumOverRanks& sum, const StepWatch& watch, std::span<const StepRow> laid_rows = {}) const;
    bool   bind_edma(Shape& s, LaunchPort& port, LiveStepBuffers& b, std::span<const StepRow> rows,
                     std::shared_ptr<ge::edma_sram::LiveRun>& run, std::string* err);
    // Launches a step on `port`, or records it when `rec` is that port.
    bool   launch_all(Shape& s, LaunchPort& port, const SumOverRanks& sum, const StepWatch& watch, std::string* err,
                      StepRecorder* rec = nullptr, std::span<const StepRow> rows = {},
                      std::span<const StepRow> laid_rows = {});
    // `tables`, when given, gets the address of every table the form uploads, and must outlive it.
    std::unique_ptr<MatrixAttention> matrix_attention(const AttentionRows& reads, std::string* err, std::vector<uint64_t>* tables = nullptr);
    bool   piece_kernels(MatrixAttention::Card& card, std::string* err) const;
    void   add_matrix_attention(LiveStepBuffers& b, Shape& s, LaunchPort& port, StepRecorder* rec) const;
    static bool launch_groups(LaunchGroups& groups, LaunchPort& port, StepRecorder* rec, std::string* err);
    bool   make_chains(Shape& s, const LaunchPort& port, std::string* err);
    bool   drafter_fits(std::string* err) const;
    DrafterHost drafter_host();
    void   add_taps(LiveStepBuffers& b, const Shape& s, LaunchPort& port) const;
    struct DraftChains {
        StepChains                       chains;
        bool                             asked = false, chained = false;
        std::unique_ptr<MatrixAttention> attention;  // null: the vector form
    };
    using DraftSize = std::tuple<uint32_t, uint32_t, uint32_t>;  // seats, depth, the key bucket (0: the vector form)
    bool   make_draft_chains(DraftChains& c, const DraftSize& size, const LaunchPort& port, std::string* err);
    bool   launch_draft(const DraftSize& size, LaunchPort& port, std::string* err);
    bool   draft_launches(DraftChains& c, const DraftSize& size, LaunchPort& port, StepRecorder* rec, std::string* err);
    std::function<bool(const OpDispatchRecord&, int32_t&)> layer_ends(const Shape& s) const;
    bool   try_chains(Shape& s, const LaunchPort& port, std::string& why, std::string* err);
    bool   drop_chains();

    RankOptions                     opts_;
    ge::LayerGraph                  graph_;
    act::RouteTable                 routes_;
    ge::MmeDescriptorCache          mme_;
    ge::TpcKernelRegistry           kernels_;
    std::unique_ptr<ge::SramArena>  sram_;
    KvPlan                          kv_;
    PlacedWeights                   weights_;
    weights::DmaOps                 ops_;
    uint64_t                        kv_va_ = 0u;
    std::map<double, uint64_t>      rope_;  // theta to its table
    std::map<std::tuple<uint32_t, uint32_t, AttentionRows>, std::unique_ptr<Shape>> shapes_;  // by rows, logit rows, reads
    bool                            matrix_attn_ = false;  // decoder_matrix_attn.hpp
    bool                            attn_pick_   = false;  // the same, by measured prices
    bool                            merge_lines_ = false;  // its merges 16 heads a vector
    bool                            key_quarters_ = false;  // its finer buckets of keys
    std::unique_ptr<SharedChecks>   checks_;  // null: the rows with logits read alone
    std::vector<uint32_t>           last_at_;  // RunRows::at of the last step
    bool                            draft_matrix_ = false;  // the drafter's attention on the matrix engine too
    bool                            seat_sizes_ = false;  // draft calls at three quarters of a power of two too
    bool                            piece_attn_  = false;  // its prompt rows as whole pieces
    bool                            weigh_f8_    = false;  // v5 scheduling with BF16 PV
    bool                            whole_steps_ = false;  // and prompt steps nobody reads without a row alone
    bool                            join_quants_ = false;  // decoder_joins.hpp
    MatrixCut                       matrix_cut_{};         // the same
    uint64_t                        ones_va_ = 0u;  // FP32 1.0 a row, what a fused norm and quant scales by; 0: none asked for yet
    bool                            qkv_live_ = false;  // decoder_joins.hpp: BANZ_CORE_FUSED_QKV_ROPE_KV_WRITE
    struct QkvPlaced {  // the fused QKV launches of a step size, bound at the arena they name
        uint64_t                         arena_va = 0u, arena_bytes = 0u;
        std::vector<QkvGroup>            groups;
        std::vector<ge::TpcLaunchParams> launches;
    };
    std::map<const Shape*, QkvPlaced> qkv_;  // a size of at most kQkvJoinMostRows rows with the kernel placed
    bool                            oncard_sample_ = false;  // oncard_sample.hpp
    bool                            step_levels_ = false;  // decoder_chain.hpp
    const Shape*                    last_ = nullptr;
    std::unique_ptr<ChainLink>      link_;  // null: launch by launch
    bool                            chained_ = false;  // the last step ran as chains
    chain::multistep::Replay         window_;
    std::unique_ptr<BlockDrafterRank>                 drafter_;       // null: no drafts
    std::map<DraftSize, DraftChains> draft_chains_;
    std::unique_ptr<StepForms>       forms_;  // null: every step size in today's form
    tight::LastUse<const Shape*>     shape_use_;  // BANZ_CORE_TIGHT_STEP_BUCKETS only
    size_t                           shape_cap_ = shape_cap();  // read once a rank, so a run keeps one cap
    std::set<const Shape*>           warmed_;     // chained by prepare before serving: never let go
    std::array<uint64_t, StepHostTrace::kParts + 2u> host_mark_{};  // the trace at the last line: parts, steps, drafts
    // BANZ_CORE_ASYNC_HOST_PIPE: the tables of the step that most likely follows, made while the card runs this one. Last:
    // its thread reads the KV plan above.
    std::unique_ptr<pipe::NextPrep<RowPlaces, std::vector<uint8_t>>> next_side_;
};

}  // namespace banz::core::decoder
