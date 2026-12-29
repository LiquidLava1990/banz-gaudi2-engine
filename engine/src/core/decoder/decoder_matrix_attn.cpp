// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_matrix_attn.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace banz::core::decoder {
namespace {

namespace at = attention;

constexpr uint32_t kLeastKeys = 512u;  // the smallest bucket: one tile
constexpr uint32_t kWholeBuckets = 4096u;  // up to here powers of two: a finer one saves less than a wave or two a layer

// The places of the vector form's arguments (kernel_arg_layouts.inc, banz_ring_attn_fp4_bf16).
enum Tensor : size_t { kQ = 0u, kK = 1u, kV = 3u, kTable = 5u, kMeta = 6u, kOut = 9u, kTensors = 10u };
enum Scalar : size_t { kScale = 0u, kMode = 1u, kWindow = 2u, kRing = 3u, kKvHeads = 4u, kSplits = 5u, kScalars = 6u };

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "matrix attention: " + why;
    return false;
}

uint64_t va_of(const ge::BlockTpcTensor& t) noexcept {
    return static_cast<uint64_t>(t.base_addr_high) << 32u | t.base_addr_low;
}

bool one_group(std::span<const StepRow> g) {
    return std::adjacent_find(g.begin(), g.end(), [](const StepRow& a, const StepRow& b) {
               return a.slot != b.slot || a.position > b.position;
           }) == g.end();
}

}  // namespace

bool matrix_attention_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    return v != nullptr && (std::strcmp(v, "1") == 0 || attention_pick_asked());
}

bool attention_pick_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    return v != nullptr && std::strcmp(v, "pick") == 0;
}

bool merge_spread_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_MERGE_SPREAD");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool merge_lines_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_MERGE_LINES");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

const char* matrix_tile_kernel(bool lines) noexcept { return lines ? kMatrixLinesKernel : kMatrixTileKernel; }

bool key_quarters_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_KEY_QUARTERS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool drafter_matrix_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DRAFTER_MATRIX_ATTN");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool drafter_seat_sizes_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DRAFTER_SEAT_SIZES");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint32_t key_bucket(int32_t last, uint32_t context, bool quarters) noexcept {
    const uint32_t keys = static_cast<uint32_t>(last) + 1u, most = std::max(context, 1u);
    const uint32_t up   = std::max(kLeastKeys, std::bit_ceil(keys));
    if (!quarters || up <= kWholeBuckets) return std::min(up, most);
    const uint32_t step = up / 8u;  // a quarter of the power below
    return std::min((keys + step - 1u) / step * step, most);
}

bool piece_attention_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_PIECE_ATTN");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool whole_steps_asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_DECODER_WHOLE_STEPS");
    return v != nullptr && std::strcmp(v, "1") == 0 && matrix_attention_asked() && piece_attention_asked();
}

uint32_t solo_prompt_rows(uint32_t max_rows) noexcept {
    return whole_steps_asked() && max_rows >= at::kPieceRows ? max_rows / at::kPieceRows * at::kPieceRows : max_rows;
}

bool leads_piece(std::span<const StepRow> rows, uint32_t logit_rows) noexcept {
    return logit_rows == 1u && rows.size() > 1u && rows[0].slot == rows[1].slot && rows[0].position < rows[1].position;
}

// The key bucket of the deepest of `rows`.
static uint32_t bucket_of(std::span<const StepRow> rows, uint32_t context, bool quarters) noexcept {
    int32_t last = 0;
    for (const StepRow& r : rows) last = std::max(last, r.position);
    return key_bucket(last, context, quarters);
}

std::vector<uint32_t> piece_rows(std::span<const StepRow> rows, uint32_t singles) {
    std::vector<uint32_t> pieces;
    for (size_t at = singles; at < rows.size();) {
        size_t end = at + 1u;
        while (end < rows.size() && one_group(rows.subspan(end - 1u, 2u))) ++end;
        for (; at < end; at += pieces.back()) pieces.push_back(std::min(at::kPieceRows, std::bit_floor(static_cast<uint32_t>(end - at))));
    }
    return pieces;
}

void cut_pieces(std::span<const StepRow> rows, uint32_t context, bool quarters, AttentionRows& a) {
    a.pieces = piece_rows(rows, a.singles);
    const uint32_t own = bucket_of(rows.first(a.singles), context, quarters);
    a.single_keys      = a.singles > 0u && own < a.keys ? own : 0u;
}

AttentionRows attention_rows(std::span<const StepRow> rows, uint32_t logit_rows, uint32_t context, bool quarters) {
    AttentionRows a;
    a.keys    = bucket_of(rows, context, quarters);
    a.singles = static_cast<uint32_t>(rows.size());
    if (logit_rows > rows.size() || (rows.size() - logit_rows) % kSharedRows != 0u) return a;
    for (size_t g = logit_rows; g < rows.size(); g += kSharedRows) {
        if (!one_group(rows.subspan(g, kSharedRows))) return a;
    }
    a.singles = logit_rows;
    return a;
}

std::vector<StepRow> grouped_rows(std::span<const StepRow> rows, uint32_t logit_rows, uint32_t logit_rows_up, uint32_t most, bool whole) {
    if ((logit_rows == 0u && !whole) || logit_rows > rows.size()) return {};
    std::vector<StepRow> out(rows.begin(), rows.begin() + logit_rows);
    if (logit_rows > 0u) out.resize(std::max(logit_rows, logit_rows_up), rows[logit_rows - 1u]);
    const size_t singles = out.size();
    for (size_t i = logit_rows; i < rows.size(); ++i) {
        out.push_back(rows[i]);
        const bool run_ends = i + 1u == rows.size() || !one_group(rows.subspan(i, 2u));
        while (run_ends && (out.size() - singles) % kSharedRows != 0u) out.push_back(rows[i]);
    }
    const size_t groups = (out.size() - singles) / kSharedRows, up = std::bit_ceil(groups);
    if (groups > 0u && singles + up * kSharedRows <= most) {
        const std::vector<StepRow> last = whole ? std::vector<StepRow>(kSharedRows, out.back()) : std::vector<StepRow>(out.end() - kSharedRows, out.end());
        for (size_t g = groups; g < up; ++g) out.insert(out.end(), last.begin(), last.end());
    }
    return out.size() <= most ? out : std::vector<StepRow>{};
}

LaunchGroups barrier_groups(std::vector<ge::ChainOpSpec> ops) {
    LaunchGroups out;
    bool         has_vector = false, has_matrix = false;
    for (ge::ChainOpSpec& op : ops) {
        const auto wait = op.wait_before;
        const bool parts = out.empty() || wait == ge::ChainBarrierMode::kWaitAll ||
                           (wait == ge::ChainBarrierMode::kWaitTpc && has_vector) ||
                           (wait == ge::ChainBarrierMode::kWaitMme && has_matrix);
        if (parts) {
            out.emplace_back();
            has_vector = has_matrix = false;
        }
        (op.engine_group == ge::kScalGroupMme ? has_matrix : has_vector) = true;
        out.back().push_back(std::move(op));
    }
    return out;
}

bool MatrixAttention::make_part(const ge::TpcLaunchParams& vector, uint32_t first, uint32_t count, uint32_t share,
                                std::string* err) {
    Part p;
    p.window          = vector.srfs[kWindow];
    p.first           = first;
    p.step.heads      = vector.tensors[kQ].dim_1_size;
    p.step.kv_heads   = vector.srfs[kKvHeads];
    p.step.head_dim   = vector.tensors[kQ].dim_0_size;
    const uint32_t own  = rows_.singles + rows_.checked;  // the rows of chats that write
    const uint32_t keys = first < own && rows_.single_keys > 0u ? rows_.single_keys : rows_.keys;
    p.step.row_keys.assign(count, p.window > 0u ? std::min(p.window, keys) : keys);
    p.step.ring       = {p.window, vector.srfs[kRing] * at::kRingAttnBlock};
    p.step.scale      = std::bit_cast<float>(vector.srfs[kScale]);
    p.step.sram_bytes = card_.sram_bytes;
    p.step.share      = share;
    p.step.window_tile = card_.pick;
    p.step.merge_spread = card_.merge_spread;
    p.step.merge_lines  = card_.merge_lines;
    p.step.splits      = vector.srfs[kSplits];
    if (!rows_.pieces.empty() && first >= own) return plan_piece(p, err) && (parts_.push_back(std::move(p)), true);
    if (card_.pick && share == 1u && count == vector.tensors[kQ].dim_2_size) {
        at::GroupedAttnChoice c = at::grouped_attn_choice(p.step, card_.rates);
        p.vector = c.form == at::GroupedForm::kVector;
        p.plan   = std::move(c.plan);
        if (p.vector) return parts_.push_back(std::move(p)), true;
    } else {
        p.plan = at::grouped_mme_plan(p.step, card_.rates);
    }
    std::string why;
    if (!p.plan.valid()) return fail(err, "no tiles for " + std::to_string(count) + " rows of " + std::to_string(keys) + " keys");
    if (!at::grouped_mme_templates(p.plan, p.jobs, why)) return fail(err, why);
    if (!card_.upload(p.plan.item_rows, p.items, err) || !card_.upload(p.plan.unit_rows, p.units, err)) return false;
    parts_.push_back(std::move(p));
    return true;
}

bool MatrixAttention::plan_piece(Part& p, std::string* err) {
    if (card_.gather_fp8.va && card_.piece_fp8.va && (p.window ? card_.window_fp8 : card_.full_fp8)) {
        auto trial = at::piece_mme_plan(p.step, true, card_.fp8_all);
        if (at::try_piece_fp8(trial, p.jobs, card_.fp8_all)) {
            p.piece = std::move(trial);
            return card_.upload(p.piece.item_rows, p.items, err);
        }
    }
    // Replan from scratch: a BF16 cut may need different banks, tiles and gather items.
    p.piece = at::piece_mme_plan(p.step, false);
    std::string why;
    if (!p.piece.valid()) return fail(err, "no tiles for a piece of " + std::to_string(p.step.share) + " rows of " + std::to_string(rows_.keys) + " keys");
    if (!at::piece_mme_templates(p.piece, p.jobs, why)) return fail(err, why);
    return card_.upload(p.piece.item_rows, p.items, err);
}

// Plans the readings of the first launch of a window or full layer; the later layers of its kind take the same.
bool MatrixAttention::parts_for(const ge::TpcLaunchParams& vector, std::string* err) {
    const uint32_t window = vector.srfs[kWindow], rows = vector.tensors[kQ].dim_2_size;
    if (std::any_of(parts_.begin(), parts_.end(), [&](const Part& p) { return p.window == window; })) return true;
    if (rows_.singles > rows) return fail(err, "a launch of fewer rows than its step");
    if (rows_.singles > 0u && !make_part(vector, 0u, rows_.singles, 1u, err)) return false;
    if (rows_.singles == rows) return true;
    if (rows_.pieces.empty()) return make_part(vector, rows_.singles, rows - rows_.singles, rows_.share, err);
    if (rows_.checked > 0u && !make_part(vector, rows_.singles, rows_.checked, rows_.share, err)) return false;
    uint32_t first = rows_.singles + rows_.checked;
    for (const uint32_t n : rows_.pieces) {
        if (!make_part(vector, first, n, n, err)) return false;
        first += n;
    }
    return first == rows || fail(err, "pieces that miss rows of their step");
}

// Groups of launches that need no waits of their own, with the hashes of their kernels.
void MatrixAttention::add_groups(LaunchGroups groups, LaunchGroups& out) const {
    for (auto& group : groups) {
        for (ge::ChainOpSpec& op : group) {
            op.wait_before = ge::ChainBarrierMode::kNone;
            if (op.engine_group != ge::kScalGroupTpc) continue;
            for (const KernelCode& c : {card_.tile, card_.softmax, card_.pairs, card_.piece, card_.gather_fp8, card_.piece_fp8}) {
                if (c.va && op.tpc.kernel_text_hbm_va == c.va) op.tpc.code_hash = c.hash;
            }
        }
        out.push_back(std::move(group));
    }
}

void MatrixAttention::add(const Part& p, const ge::TpcLaunchParams& vector, LaunchGroups& out) const {
    const auto&           t = vector.tensors;
    const uint64_t        q_row = uint64_t(p.step.heads) * at::kRingAttnHead * 2u;
    at::GroupedMmeBuffers b;
    b.q      = va_of(t[kQ]) + p.first * q_row;
    b.out    = va_of(t[kOut]) + p.first * q_row;
    b.k      = va_of(t[kK]);
    b.v      = va_of(t[kV]);
    b.cols   = t[kTable].dim_0_size;
    b.table  = va_of(t[kTable]) + uint64_t(p.first) * b.cols * 4u;
    b.meta   = va_of(t[kMeta]) + uint64_t(p.first) * 16u;
    b.items  = p.items;
    b.units  = p.units;
    b.blocks = t[kK].dim_3_size / p.step.kv_heads;
    b.pages  = true;
    b.sram   = card_.sram_va;
    b.code   = card_.tile.va;
    b.softmax_code = card_.softmax.va;
    if (p.piece.valid()) {
        if (p.piece.packed_pv) b.code = card_.gather_fp8.va;
        const auto& piece = p.piece.packed_pv ? card_.piece_fp8 : card_.piece;
        return add_groups(at::piece_mme_ops(p.piece, p.step, b, p.jobs, {card_.pairs.va, piece.va}), out);
    }
    for (std::vector<ge::ChainOpSpec>& chain : at::grouped_mme_ops(p.plan, p.step, b, p.jobs)) add_groups(barrier_groups(std::move(chain)), out);
}

bool MatrixAttention::launches(const ge::TpcLaunchParams& vector, LaunchGroups& out, std::string* err) {
    out.clear();
    if (vector.tensors.size() < kTensors || vector.srfs.size() < kScalars) return fail(err, "not a ring attention launch");
    const bool joins = vector.srfs[kMode] != 0u;  // the pass that joins splits
    if (!joins && !parts_for(vector, err)) return false;
    const auto own = std::find_if(parts_.begin(), parts_.end(), [&](const Part& p) { return p.window == vector.srfs[kWindow]; });
    if (own != parts_.end() && own->vector) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.tpc          = vector;
        out.push_back({std::move(op)});
        return true;
    }
    if (joins) return true;
    for (const Part& p : parts_) {
        if (p.window == vector.srfs[kWindow]) add(p, vector, out);
    }
    return true;
}

std::string MatrixAttention::shape() const {
    std::string s;
    for (const Part& p : parts_) {
        if (p.vector) {
            s += (s.empty() ? "" : ", ") + std::to_string(p.step.row_keys.size()) + " rows over " +
                 std::to_string(p.step.row_keys.front()) + " keys on the vector engine";
            continue;
        }
        if (p.piece.valid()) {
            s += (s.empty() ? "" : ", ") + std::string("a piece of ") + std::to_string(p.step.share) + " rows over " +
                 std::to_string(p.step.row_keys.front()) + " keys in " + std::to_string(p.piece.tiles) + " tiles of " +
                 std::to_string(p.piece.tile_keys) + " x " + std::to_string(p.piece.blocks) + " blocks of rows" + (p.piece.packed_pv ? ", FP8 PV" : ", BF16 PV");
            continue;
        }
        s += (s.empty() ? "" : ", ") + std::to_string(p.step.row_keys.size()) + " rows (" + std::to_string(p.step.share) +
             " a reader) over " + std::to_string(p.step.row_keys.front()) + " keys in " + std::to_string(p.plan.waves) +
             " waves of tiles of " + std::to_string(p.plan.tile_keys) + (p.plan.lines ? ", merges by lines" : p.step.merge_spread ? ", merges spread" : "");
    }
    return s;
}

}  // namespace banz::core::decoder
