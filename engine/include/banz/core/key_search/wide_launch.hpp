// Wide key search, launch building: idx_score's bound launch (tensors and SRFs), the step's rows and the host block
// tables into the executor's IdxMmeLaunch. No card read back: the candidate list of a row whose blocks fit the
// candidate cap is 0, 1, 2, ... (idx_select mode 1 keeps every block above -inf, ascending), so it is built on the
// host; a row past the cap keeps today's TPC score. Also the tile stable records, the prepared chain's key, the
// executor's score inputs and the bound arrays' HBM ring. Pure host code; the session hook supplies the table reader.
#pragma once

#include "banz/core/idx_wide_plan.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::idx_wide {

// idx_score_bf16's bound tensors in order (the kernel's header) and its SRFs.
enum IdxScoreTensor : size_t { kQ = 0u, kW, kPositions, kTables, kKeys, kCand, kScores, kIdxScoreTensors };
enum IdxScoreSrf : size_t { kSrfRatio = 0u, kSrfUseCand, kSrfWScale, kIdxScoreSrfs };

inline constexpr uint32_t kKeyDim  = 128u;
inline constexpr uint32_t kCandGrp = 8u;  // slots a candidate block

// Fills `out` with `width` entries a row for every launch row of the table bound at `va`; false when not known.
using TableReader = std::function<bool(uint64_t va, uint32_t width, std::vector<int32_t>& out)>;

struct LaunchIn {
    const ::ge::TpcLaunchParams*           bound = nullptr;  // idx_score's launch as prepared
    const std::vector<banz::core::IdxWideRow>* rows = nullptr;  // the step's rows (slot, position)
    uint32_t                               slots = 0u;       // S of the scores
    uint32_t                               heads = 0u;       // index heads of the model
    uint32_t                               world = 1u;
    TableReader                            tables;
};

inline uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
    return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low;
}

inline uint32_t tensor_dtype(const ::ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; }

// The reason the bound launch cannot feed the executor, empty when it can.
inline std::string bound_refusal(const LaunchIn& in) {
    const ::ge::TpcLaunchParams* p = in.bound;
    if (p == nullptr || p->tensors.size() < kIdxScoreTensors || p->srfs.size() < kIdxScoreSrfs)
        return "bound launch is not idx_score's";
    const ::ge::BlockTpcTensor& keys = p->tensors[kKeys];
    if (tensor_dtype(keys) != uint32_t(::ge::kTpcDtBf16) || keys.dim_0_size != kKeyDim) return "keys not BF16";
    if (in.rows == nullptr || in.rows->size() != p->tensors[kPositions].dim_0_size ||
        in.rows->size() != p->tensors[kTables].dim_1_size)
        return "step rows do not match the launch";
    if (!in.tables) return "no host block table";
    return {};
}

// Reach in compressed rows of a row: (pos + 1) / ratio, 0 for padding.
inline uint32_t row_compressed(int32_t position, uint32_t ratio) noexcept {
    return (position < 0 || ratio == 0u) ? 0u : uint32_t(position + 1) / ratio;
}

// The identity candidate lists [rows, cand_blocks]; false when a row's blocks pass the cap.
inline bool identity_cands(const std::vector<banz::core::IdxWideRow>& rows, uint32_t ratio, uint32_t cand_blocks,
                           std::vector<int32_t>& cand) {
    cand.assign(rows.size() * size_t(cand_blocks), -1);
    for (size_t r = 0u; r < rows.size(); ++r) {
        const uint32_t nb = (row_compressed(rows[r].position, ratio) + kCandGrp - 1u) / kCandGrp;
        if (nb > cand_blocks) return false;
        for (uint32_t g = 0u; g < nb; ++g) cand[r * cand_blocks + g] = int32_t(g);
    }
    return true;
}

// Builds the executor's launch; returns the refusal reason (today's TPC score stays), empty when `l` is ready.
inline std::string make_launch(const LaunchIn& in, banz::IdxMmeLaunch& l) {
    const std::string why = bound_refusal(in);
    if (!why.empty()) return why;
    const ::ge::TpcLaunchParams& p = *in.bound;
    l             = banz::IdxMmeLaunch{};
    l.world       = in.world;
    l.index_heads = in.heads;
    l.ratio       = p.srfs[kSrfRatio];
    l.use_cand    = p.srfs[kSrfUseCand] != 0u;
    l.block_rows  = p.tensors[kKeys].dim_1_size;
    l.slots       = in.slots;
    l.table_width = p.tensors[kTables].dim_0_size;
    l.positions.reserve(in.rows->size());
    for (const banz::core::IdxWideRow& row : *in.rows) l.positions.push_back(row.position);
    if (!in.tables(tensor_va(p.tensors[kTables]), l.table_width, l.block_tables) ||
        l.block_tables.size() != in.rows->size() * size_t(l.table_width))
        return "no host block table";
    if (!l.use_cand) return {};
    l.cand_blocks = p.tensors[kCand].dim_0_size;
    if (!identity_cands(*in.rows, l.ratio, l.cand_blocks, l.cand)) return "row past the candidate cap";
    return {};
}

// FNV-1a over bytes.
inline uint64_t fnv(uint64_t h, const void* data, size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(data);
    for (size_t i = 0u; i < n; ++i) h = (h ^ b[i]) * 0x100000001B3ULL;
    return h;
}

template <class T>
inline uint64_t fnv_all(uint64_t h, const std::vector<T>& v) noexcept {
    const uint64_t n = v.size();
    h                = fnv(h, &n, sizeof(n));
    return fnv(h, v.data(), v.size() * sizeof(T));
}

// Key of a prepared chain: the layer, the kernel epoch, the bound launch (tensors and SRFs) and the records; the
// bound arrays' content moves every step and lives in HBM, so only their count enters.
inline uint64_t jobs_key(const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound, uint32_t layer,
                         uint64_t epoch) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    h          = fnv(h, &layer, sizeof(layer));
    h          = fnv(h, &epoch, sizeof(epoch));
    h          = fnv_all(h, bound.tensors);
    h          = fnv_all(h, bound.srfs);
    h          = fnv_all(h, j.gathers);
    h          = fnv_all(h, j.mats);
    h          = fnv_all(h, j.reduces);
    h          = fnv_all(h, j.shapes);
    const uint64_t counts[3] = {j.heads, j.rows, j.bounds.size()};
    return fnv(h, counts, sizeof(counts));
}

// The executor's score inputs: idx_score's bound tensors and its w_scale SRF.
inline banz::IdxExecScoreIn score_in(const ::ge::TpcLaunchParams& bound) noexcept {
    banz::IdxExecScoreIn in{};
    in.q_va         = tensor_va(bound.tensors[kQ]);
    in.w            = bound.tensors[kW];
    in.block_tables = bound.tensors[kTables];
    in.keys         = bound.tensors[kKeys];
    in.cand         = bound.tensors[kCand];
    in.scores       = bound.tensors[kScores];
    in.w_scale_bits = bound.srfs[kSrfWScale];
    return in;
}

// HBM room for the records' bound arrays: two halves by step parity (a step's launches may still read the last
// step's arrays while this one's are written), `slots` arrays of up to `slot_bytes` a half. The index layers of a step
// share their arrays, so a step uploads once a distinct content. place() gives the array's VA (0: refused) and whether
// it must be uploaded.
class BoundsRing {
public:
    BoundsRing(uint64_t base, uint64_t slot_bytes, uint32_t slots) noexcept
        : base_(base), slot_bytes_(slot_bytes), slots_(slots), held_(2u * slots) {}

    uint64_t bytes() const noexcept { return 2u * slots_ * slot_bytes_; }

    uint64_t place(uint64_t step, const std::vector<int32_t>& a, bool& upload) {
        upload = false;
        if (a.size() * sizeof(int32_t) > slot_bytes_ || slots_ == 0u) return 0ULL;
        const uint32_t half = static_cast<uint32_t>(step & 1u);
        if (step_[half] != step) {
            step_[half] = step;
            used_[half] = 0u;
        }
        const uint32_t first = half * slots_;
        for (uint32_t s = 0u; s < used_[half]; ++s) {
            if (held_[first + s] == a) return base_ + uint64_t(first + s) * slot_bytes_;
        }
        if (used_[half] == slots_) return 0ULL;
        const uint32_t s = first + used_[half]++;
        held_[s]         = a;
        upload           = true;
        return base_ + uint64_t(s) * slot_bytes_;
    }

private:
    uint64_t                          base_       = 0ULL;
    uint64_t                          slot_bytes_ = 0ULL;
    uint32_t                          slots_      = 0u;
    std::vector<std::vector<int32_t>> held_;
    uint64_t                          step_[2]    = {UINT64_MAX, UINT64_MAX};
    uint32_t                          used_[2]    = {0u, 0u};
};

}  // namespace banz::core::idx_wide
