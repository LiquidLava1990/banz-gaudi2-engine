// SPDX-License-Identifier: Apache-2.0
// A row decoder's attention on the matrix engine (core/attention/grouped_mme_attn.hpp) in place of its vector launches,
// over the same pages, tables and buffers: each bound launch over the keys becomes the matrix form's launch list, the
// launch that joins its splits goes away. The first rows of a step (those with logits) read alone; behind them come
// groups of kSharedRows rows of one chat, the pieces of prompts, which read one copy of their keys. The tiles are laid
// out for a bucket of keys, so a step size keeps its launches while its chats grow inside the bucket.
// Switch: BANZ_CORE_DECODER_MATRIX_ATTN=1, off by default. Results differ from the vector form in rounding only.
// BANZ_CORE_DECODER_MATRIX_ATTN=pick: the same with the measured prices (kGroupedRatesPages): a launch whose rows all read
// alone keeps the vector form where that is cheaper, a whole window fits in one tile, and a step's rows are padded to full
// waves (grouped_wave_rows) where that is less than their bucket.
#pragma once

#include "banz/core/attention/piece_mme_attn.hpp"
#include "banz/core/decoder/decoder_kv.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::decoder {

using ge::kMatrixTileKernel;
using ge::kMatrixLinesKernel;
using ge::kMatrixSoftmaxKernel;
inline constexpr uint32_t    kSharedRows          = 16u;  // a group's scores fit the scratch with tiles of 512 keys

bool matrix_attention_asked() noexcept;  // 1 or pick
bool attention_pick_asked() noexcept;    // pick
// BANZ_CORE_DECODER_MERGE_SPREAD=1: the merge of a wave in boxes that put its heads on all cores (GroupedMmeStep
// merge_spread), off by default. The launches and their results stay the same.
bool merge_spread_asked() noexcept;
// BANZ_CORE_DECODER_MERGE_LINES=1: the merge of a wave takes 16 heads a vector and only the readers with keys in it
// (GroupedMmeStep merge_lines), from its own kernel build (matrix_tile_kernel), off by default. Sums may round otherwise.
bool merge_lines_asked() noexcept;
const char* matrix_tile_kernel(bool lines) noexcept;

// BANZ_CORE_DRAFTER_MATRIX_ATTN=1: a block drafter's attention in this form as well, the rows of a block as one group; off by
// default, with BANZ_CORE_DECODER_MATRIX_ATTN only. Its drafts differ in rounding, the checked texts do not.
bool drafter_matrix_asked() noexcept;
// BANZ_CORE_DRAFTER_SEAT_SIZES=1: a draft call for 3, 5 to 6 or 9 to 12 chats runs at 3, 6 or 12 blocks, not at the next power of two
// (group_bucket of shared_checks.hpp). The drafts of a chat stay the same. Off by default.
bool drafter_seat_sizes_asked() noexcept;

// BANZ_CORE_DECODER_PIECE_ATTN=1 (with BANZ_CORE_DECODER_MATRIX_ATTN): the prompt rows of a chat read one copy of their keys, up
// to 256 rows a tile, in place of a copy for every kSharedRows (piece_mme_attn.hpp). Off by default; rounding differs.
bool piece_attention_asked() noexcept;

// BANZ_CORE_DECODER_WHOLE_STEPS=1 (with BANZ_CORE_DECODER_PIECE_ATTN): a step of prompt rows alone, none of them read, is whole
// pieces: its first row reads with its piece, not all its keys once more by itself, and what a last piece lacks to a power of
// two are copies of its last row, not of its last group. Such steps take whole pieces of rows (solo_prompt_rows): the
// matrix engine goes over the weights once for up to 256 rows and twice for 257. Off by default; rounding differs.
bool whole_steps_asked() noexcept;
// The prompt rows of a step while nobody writes, of `max_rows` a step may have.
uint32_t solo_prompt_rows(uint32_t max_rows) noexcept;
// Whether the first of `rows` is a prompt's row that goes on in the next one, so that nobody reads it: a row that is read is
// the last of its chat.
bool leads_piece(std::span<const StepRow> rows, uint32_t logit_rows) noexcept;

// How the rows of a step read their keys. Part of a step size's key: the launches depend on it.
struct AttentionRows {
    uint32_t singles = 0u;  // the first rows, each its own reader; every row behind them is in a group
    uint32_t keys    = 0u;  // the bucket of the longest chat; 0: the vector form
    uint32_t share   = kSharedRows;  // rows of a group
    std::vector<uint32_t> pieces{};  // the rows behind the single ones as whole pieces of a chat; empty: groups of kSharedRows
    uint32_t single_keys = 0u;  // beside pieces: the bucket of the single rows' own chats where it is smaller; 0: `keys`
    uint32_t checked     = 0u;  // beside pieces: rows of chats that check drafts, in groups of `share` between the single rows and the pieces
    auto     operator<=>(const AttentionRows&) const = default;
};

// BANZ_CORE_DECODER_KEY_QUARTERS=1: chats past 4,096 keys take buckets a quarter of a power of two apart (5, 6, 7, 8 times
// 1,024, then of 2,048 and so on), so a full layer scores at most a quarter more keys than there are, not twice as many;
// a long prompt meets four step sizes where it met one. Off by default.
bool key_quarters_asked() noexcept;
// The key bucket of a step whose last position is `last`, at most `context`.
uint32_t key_bucket(int32_t last, uint32_t context, bool quarters = false) noexcept;

// The layout of `rows`: groups behind the first `logit_rows` when they fill whole groups of one chat with rising
// positions, else every row alone. `context` caps the bucket.
AttentionRows attention_rows(std::span<const StepRow> rows, uint32_t logit_rows, uint32_t context, bool quarters = false);

// The rows behind the first `singles`, which fill groups, as pieces: each chat's run in powers of two of at most
// attention::kPieceRows, the largest first.
std::vector<uint32_t> piece_rows(std::span<const StepRow> rows, uint32_t singles);
// Lays the rows behind the single ones of `a` out as pieces. The single rows then read the keys of their own chats only: a
// chat that writes does not pay for the depth of a prompt read beside it.
void cut_pieces(std::span<const StepRow> rows, uint32_t context, bool quarters, AttentionRows& a);

// `rows` with copies so that the rows behind the first `logit_rows` fill groups: each chat's run up to whole groups,
// their count up to a power of two, the first rows up to `logit_rows_up`. Empty when that passes `most` rows. `whole`: the
// last run goes on to that power of two, one piece where groups repeat their last; no row has to stand before the groups.
std::vector<StepRow> grouped_rows(std::span<const StepRow> rows, uint32_t logit_rows, uint32_t logit_rows_up, uint32_t most, bool whole = false);

struct KernelCode {
    uint64_t va = 0u, hash = 0u;
};

// Launches to run one group after the other; those of a group may run side by side.
using LaunchGroups = std::vector<std::vector<ge::ChainOpSpec>>;

// Joins ops with their own waits (grouped_mme_ops) into groups that each wait for all before them.
LaunchGroups barrier_groups(std::vector<ge::ChainOpSpec> ops);

class MatrixAttention {
public:
    // Puts a table on the card for as long as the step size lives.
    using Upload = std::function<bool(const std::vector<int32_t>& table, uint64_t& va, std::string* err)>;
    struct Card {
        uint64_t   sram_va = 0u, sram_bytes = 0u;
        KernelCode tile{}, softmax{};
        KernelCode pairs{}, piece{};  // of whole pieces; none: groups of kSharedRows
        Upload     upload;
        bool       pick = false, merge_spread = false, merge_lines = false;
        attention::GroupedAttnRates rates{};
        KernelCode gather_fp8{}, piece_fp8{};
        bool full_fp8 = false, window_fp8 = false;
        bool fp8_all = false;  // BANZ_CORE_DECODER_WEIGH_F8=fp8_all also benchmarks 1280..2048
    };

    MatrixAttention(AttentionRows rows, Card card) : rows_(rows), card_(std::move(card)) {}

    // What runs in place of `vector`, a bound launch of ge::kRingAttnKernel: nothing for the pass that joins splits,
    // the launch itself where the vector form is the cheaper one.
    // The groups point into this object.
    bool launches(const ge::TpcLaunchParams& vector, LaunchGroups& out, std::string* err);
    // The waves of the layers seen so far, for a log line.
    std::string shape() const;

private:
    struct Part {  // rows of one reading, of the window layers or of the full ones
        uint32_t                       window = 0u, first = 0u;
        attention::GroupedMmeStep      step{};
        attention::GroupedMmePlan      plan{};
        attention::PieceMmePlan        piece{};  // valid: a whole piece, `plan` is unused
        attention::GroupedMmeTemplates jobs{};
        uint64_t                       items = 0u, units = 0u;
        bool                           vector = false;  // keeps the vector launches it was bound with
    };
    bool make_part(const ge::TpcLaunchParams& vector, uint32_t first, uint32_t count, uint32_t share, std::string* err);
    bool plan_piece(Part& p, std::string* err);
    void add_groups(LaunchGroups groups, LaunchGroups& out) const;
    bool parts_for(const ge::TpcLaunchParams& vector, std::string* err);
    void add(const Part& p, const ge::TpcLaunchParams& vector, LaunchGroups& out) const;

    AttentionRows    rows_;
    Card             card_;
    std::deque<Part> parts_;  // the ops point into it
};

}  // namespace banz::core::decoder
