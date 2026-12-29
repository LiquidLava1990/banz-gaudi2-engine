// SPDX-License-Identifier: Apache-2.0
#pragma once
// One expert job program for every model: the slot plan of a layer (slot_plan.hpp) plus a table of numbers gives the
// ordered expert jobs of the layer: unpack (only where the weights are packed and not resident), up, down. Every
// address is a pure function of the table, the buffers and a chunk's row offset, so a card side writer of the chunk
// list gets the same jobs the host path builds. The callers keep their kernel parameter fills; only numbers differ
// between them (parts of the up job, element bytes, part place, weight pick, residency, pipe).
//
// BANZ_CORE_EXPERT_JOBS (off by default): a caller whose own job loop is still the live one moves onto the program.

#include "banz/core/experts/slot_plan.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kExpertJobsEnv = "BANZ_CORE_EXPERT_JOBS";

// "1": the switch is on; unset, empty or anything else: off. Read once.
inline bool expert_jobs_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv(kExpertJobsEnv);
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The proof that a caller runs on the program (BANZ_CORE_EXPERT_JOBS=1): one stderr line a process and caller,
// "[core] expert jobs on: <who>". noted is the caller's own flag.
inline void note_expert_jobs(const char* who, std::atomic<bool>& noted) noexcept {
    if (!noted.exchange(true, std::memory_order_relaxed)) std::fprintf(stderr, "[core] expert jobs on: %s\n", who);
}

enum class WeightForm : uint8_t { kResident, kPacked };   // kPacked: an unpack job fills the weight place first
enum class PartPlace : uint8_t { kColumn, kBuffer };      // up part 1: column offset in the same row, or own buffer
enum class JobOrder : uint8_t { kPhase, kPerExpert };     // all up jobs then all down jobs / per expert tiles
enum class WeightPick : uint8_t { kStride, kBankFixed, kBankAlternate, kSource };

// The table of numbers of one layer's expert part.
struct ExpertSpec {
    uint32_t   experts             = 0u;
    uint32_t   local_experts       = 0u;
    uint32_t   top_k               = 0u;
    uint32_t   hidden              = 0u;
    uint32_t   inter               = 0u;
    uint32_t   up_parts            = 1u;  // 1: gate and up in one job of width 2 * inter; 2: two jobs of width inter
    uint32_t   a_bytes             = 2u;  // matrix input element bytes (1 FP8, 2 BF16)
    uint32_t   c_bytes             = 2u;  // matrix output element bytes
    uint8_t    trans_b             = 0u;
    WeightForm form                = WeightForm::kResident;
    PartPlace  part_place          = PartPlace::kColumn;
    JobOrder   order               = JobOrder::kPhase;
    uint32_t   scale_grain         = 1u;  // output channels one weight scale covers
    float      clamp               = 0.0f;  // activation clamp, 0 none
    bool       route_weight_in_act = false;  // route weight inside the activation, else in the epilogue
    uint32_t   cards               = 1u;
    uint32_t   slot_cap            = 0u;  // padded rows a layer may take

    constexpr uint32_t gu_width() const noexcept { return up_parts == 1u ? 2u * inter : inter; }
};

struct JobBuffers {
    uint64_t x        = 0u;  // gathered rows, matrix A of the up job
    uint64_t gu       = 0u;  // up output (both parts for PartPlace::kColumn)
    uint64_t gu_part1 = 0u;  // up part 1 output for PartPlace::kBuffer
    uint64_t act      = 0u;  // activation output, matrix A of the down job
    uint64_t rout     = 0u;  // down output
};

// Where a matrix job reads its weights (one rule a phase).
struct WeightRule {
    WeightPick pick    = WeightPick::kSource;
    uint64_t   base[2] = {0u, 0u};  // kStride: base of part 0 and 1
    uint64_t   stride  = 0u;        // kStride: bytes from one slot to the next
    uint64_t   bank[2] = {0u, 0u};  // kBankFixed: bank of part 0 and 1; kBankAlternate: tile 0, 2, ... and 1, 3, ...
};

// A row of a buffer: base + row * elems * bytes.
constexpr uint64_t row_va(uint64_t base, uint32_t row, uint64_t elems, uint32_t bytes) noexcept {
    return base + uint64_t(row) * elems * bytes;
}
constexpr uint64_t up_a_va(const ExpertSpec& s, const JobBuffers& b, uint32_t row_off) noexcept {
    return row_va(b.x, row_off, s.hidden, s.a_bytes);
}
constexpr uint64_t up_c_va(const ExpertSpec& s, const JobBuffers& b, uint32_t row_off, uint32_t part) noexcept {
    const uint64_t w = s.gu_width();
    if (s.part_place == PartPlace::kBuffer) return row_va(part != 0u ? b.gu_part1 : b.gu, row_off, w, s.c_bytes);
    return row_va(b.gu, row_off, uint64_t(s.up_parts) * w, s.c_bytes) + uint64_t(part) * w * s.c_bytes;
}
constexpr uint64_t down_a_va(const ExpertSpec& s, const JobBuffers& b, uint32_t row_off) noexcept {
    return row_va(b.act, row_off, s.inter, s.a_bytes);
}
constexpr uint64_t down_c_va(const ExpertSpec& s, const JobBuffers& b, uint32_t row_off) noexcept {
    return row_va(b.rout, row_off, s.hidden, s.c_bytes);
}

// The weight place a matrix job reads: src is the expert part's own place, tile counts the tiles of the phase so far.
constexpr uint64_t pick_weight(const WeightRule& r, uint32_t part, uint32_t slot, uint64_t src, size_t tile) noexcept {
    switch (r.pick) {
    case WeightPick::kStride:        return r.base[part & 1u] + uint64_t(slot) * r.stride;
    case WeightPick::kBankFixed:     return r.bank[part & 1u];
    case WeightPick::kBankAlternate: return src != 0u ? r.bank[tile & 1u] : src;
    default:                         return src;
    }
}

enum class JobKind : uint8_t { kUnpack, kUp, kDown };

struct MatrixJob {
    JobKind  kind    = JobKind::kUp;
    uint8_t  part    = 0u;
    uint32_t expert  = 0u;
    uint32_t slot    = 0u;  // weight slot (expert, or a dense index of the active experts)
    uint32_t chunk   = 0u;
    uint32_t m_rows  = 0u;
    uint32_t row_off = 0u;
    uint64_t a = 0u, b = 0u, c = 0u;
};

struct JobChunk {
    uint32_t expert  = 0u;
    uint32_t slot    = 0u;
    uint32_t row_off = 0u;
    uint32_t m_rows  = 0u;
};

inline MatrixJob up_job(const ExpertSpec& s, const JobBuffers& b, const WeightRule& r, const JobChunk& ch,
                        uint32_t chunk, uint32_t part) noexcept {
    return MatrixJob{JobKind::kUp, static_cast<uint8_t>(part), ch.expert, ch.slot, chunk, ch.m_rows, ch.row_off,
                     up_a_va(s, b, ch.row_off), pick_weight(r, part, ch.slot, 0u, chunk),
                     up_c_va(s, b, ch.row_off, part)};
}
inline MatrixJob down_job(const ExpertSpec& s, const JobBuffers& b, const WeightRule& r, const JobChunk& ch,
                          uint32_t chunk) noexcept {
    return MatrixJob{JobKind::kDown, 0u, ch.expert, ch.slot, chunk, ch.m_rows, ch.row_off,
                     down_a_va(s, b, ch.row_off), pick_weight(r, 0u, ch.slot, 0u, chunk),
                     down_c_va(s, b, ch.row_off)};
}

// Phase order: the up jobs of chunks [0, n) in chunk order, each chunk's parts together. at(i) gives a JobChunk.
template <class At, class Sink>
inline void for_each_up_job(const ExpertSpec& s, const JobBuffers& b, const WeightRule& r, uint32_t n, At&& at,
                            Sink&& sink) {
    for (uint32_t i = 0u; i < n; ++i) {
        const JobChunk ch = at(i);
        for (uint32_t p = 0u; p < s.up_parts; ++p) sink(up_job(s, b, r, ch, i, p));
    }
}
template <class At, class Sink>
inline void for_each_down_job(const ExpertSpec& s, const JobBuffers& b, const WeightRule& r, uint32_t n, At&& at,
                              Sink&& sink) {
    for (uint32_t i = 0u; i < n; ++i) sink(down_job(s, b, r, at(i), i));
}

// Phase order into an array (card side writers, tests): up jobs, then down jobs. Returns the jobs written, 0 when cap
// is short. slot_of_chunk: weight slot of each chunk (nullptr: the chunk's expert).
inline size_t emit_jobs(const ExpertSpec& s, const JobBuffers& b, const WeightRule& up, const WeightRule& down,
                        const SlotChunk* chunks, size_t n_chunks, const uint32_t* slot_of_chunk, MatrixJob* out,
                        size_t cap) noexcept {
    const size_t need = n_chunks * (size_t(s.up_parts) + 1u);
    if (out == nullptr || need > cap || (n_chunks > 0u && chunks == nullptr)) return 0u;
    const auto at = [&](uint32_t i) noexcept {
        const SlotChunk& c = chunks[i];
        return JobChunk{c.local_e, slot_of_chunk != nullptr ? slot_of_chunk[i] : c.local_e, c.row_off, c.m_rows};
    };
    size_t k = 0u;
    const auto put = [&](const MatrixJob& j) noexcept { out[k++] = j; };
    for_each_up_job(s, b, up, static_cast<uint32_t>(n_chunks), at, put);
    for_each_down_job(s, b, down, static_cast<uint32_t>(n_chunks), at, put);
    return k;
}

// Per expert order: one tile is one expert part's weight place and the matrix jobs of its chunks; U is the caller's
// unpack job list (a container with size()); nullptr or empty for resident weights.
template <class U>
struct ExpertTile {
    const U* unpack    = nullptr;
    uint64_t weight_va = 0u;  // where the matrix jobs read B
    uint64_t src_va    = 0u;  // the expert part's own place (where its unpack jobs write before the move to a bank)
    uint32_t chunk_beg = 0u;
    uint32_t chunk_end = 0u;
    uint32_t expert    = 0u;
    uint8_t  part      = 0u;
    bool     is_up     = false;
    bool     resident  = false;

    bool has_unpack() const noexcept { return !resident && unpack != nullptr && !unpack->empty(); }
};

// Tiles of the runs [beg, end) of one phase. resident(e, va) fills va[0 .. parts) and returns true for an expert whose
// weights sit resident; source(e, part, unpack, src) names a packed expert part's unpack list and own place.
template <class U, class Resident, class Source>
inline void build_tiles(uint32_t parts, bool is_up, const SlotRun* runs, uint32_t beg, uint32_t end,
                        const WeightRule& rule, Resident&& resident, Source&& source,
                        std::vector<ExpertTile<U>>& out) {
    out.clear();
    for (uint32_t g = beg; g < end; ++g) {
        const SlotRun& run = runs[g];
        uint64_t va[2] = {0u, 0u};
        const bool res = resident(run.local_e, va);
        for (uint32_t p = 0u; p < parts; ++p) {
            ExpertTile<U> t{nullptr, va[p & 1u], va[p & 1u], run.chunk_beg, run.chunk_end, run.local_e,
                            static_cast<uint8_t>(p), is_up, res};
            if (!res) {
                source(run.local_e, p, t.unpack, t.src_va);
                t.weight_va = pick_weight(rule, p, run.local_e, t.src_va, out.size());
            }
            out.push_back(t);
        }
    }
}

// Step of a job in the overlap of unpack and matrix jobs on two banks (values as the chain's tile pipe).
enum class TileStep : uint8_t { kOff = 0u, kExpandLead, kExpandSibling, kMmeSibling, kMmeLead };

namespace job_program_detail {

template <class U, class Unpack>
inline void unpack_tile(const ExpertTile<U>& t, TileStep lead, uint8_t bank, Unpack& unpack) {
    if (!t.has_unpack()) return;
    for (size_t j = 0u; j < t.unpack->size(); ++j) unpack(t, j, j == 0u ? lead : TileStep::kExpandSibling, bank);
}

template <class U, class Matrix>
inline void matrix_tile(const ExpertTile<U>& t, TileStep lead, uint8_t bank, Matrix& matrix) {
    for (uint32_t c = t.chunk_beg; c < t.chunk_end; ++c) {
        matrix(t, c, c == t.chunk_beg ? lead : TileStep::kMmeSibling, bank);
    }
}

// Tiles from s on that may overlap: packed, banked, each on the other bank than the one before.
template <class U>
inline size_t overlap_end(const ExpertTile<U>* tiles, size_t n, size_t s, bool pipe_on) noexcept {
    const auto banked = [&](size_t i) noexcept { return tiles[i].has_unpack() && tiles[i].weight_va != 0u; };
    size_t e = s + 1u;
    if (!pipe_on || !banked(s)) return e;
    while (e < n && banked(e) && tiles[e].weight_va != tiles[e - 1u].weight_va) ++e;
    return e;
}

}  // namespace job_program_detail

// Walks the tiles in launch order: unpack(tile, j, step, bank) for each unpack job, matrix(tile, chunk, step, bank)
// for each matrix job. With pipe_on, a run of packed tiles on alternating banks unpacks tile i + 2 while the matrix
// jobs of tile i run (banks 1 and 2); every other tile unpacks, then runs, on bank 0.
template <class U, class Unpack, class Matrix>
inline void walk_tiles(const ExpertTile<U>* tiles, size_t n, bool pipe_on, Unpack&& unpack, Matrix&& matrix) {
    using namespace job_program_detail;
    const auto bank_of = [](size_t i) noexcept { return static_cast<uint8_t>((i & 1u) + 1u); };
    for (size_t s = 0u; s < n;) {
        const size_t e = overlap_end(tiles, n, s, pipe_on);
        const size_t k = e - s;
        if (k < 2u) {
            unpack_tile(tiles[s], TileStep::kOff, 0u, unpack);
            matrix_tile(tiles[s], TileStep::kOff, 0u, matrix);
            s = e;
            continue;
        }
        unpack_tile(tiles[s], TileStep::kOff, bank_of(0u), unpack);
        unpack_tile(tiles[s + 1u], TileStep::kExpandLead, bank_of(1u), unpack);
        for (size_t i = 0u; i < k; ++i) {
            matrix_tile(tiles[s + i], i + 1u == k ? TileStep::kMmeLead : TileStep::kMmeSibling, bank_of(i), matrix);
            if (i + 2u < k) unpack_tile(tiles[s + i + 2u], TileStep::kExpandLead, bank_of(i + 2u), unpack);
        }
        s = e;
    }
}

// The tiles' jobs with their addresses: unpack(tile, j, step, bank) for each unpack job, matrix(tile, chunk, step,
// bank, a, c) for each matrix job (B is tile.weight_va).
template <class U, class Unpack, class Matrix>
inline void emit_tile_jobs(const ExpertSpec& s, const JobBuffers& b, const SlotChunk* chunks,
                           const ExpertTile<U>* tiles, size_t n, bool pipe_on, Unpack&& unpack, Matrix&& matrix) {
    walk_tiles(tiles, n, pipe_on, unpack, [&](const ExpertTile<U>& t, uint32_t c, TileStep step, uint8_t bank) {
        const uint32_t row = chunks[c].row_off;
        const uint64_t a   = t.is_up ? up_a_va(s, b, row) : down_a_va(s, b, row);
        const uint64_t out = t.is_up ? up_c_va(s, b, row, t.part) : down_c_va(s, b, row);
        matrix(t, c, step, bank, a, out);
    });
}

}  // namespace banz::core::experts
