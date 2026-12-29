// SPDX-License-Identifier: Apache-2.0
// Readback of the check mode of decode scoring on the matrix engine (BANZ_DECODE_IDX_MME_CHECK, card sessions only):
// from the bound idx_score launch (tensors q BF16 [128, H, R], w, positions I32 [R], block tables I32 [MB, R], keys
// BF16 [128, B, 1, N], candidates I32 [MC, R], scores BF16 [S, R]; SRFs ratio, use_cand) it reads q, positions, block
// tables, candidates and every key a scored row reads, and folds them into the launch's spreads
// (banz/core/key_search/idx_score_mme_check.hpp). Reads go through a callback, so the card part (tools/banz_idx_mme_check.hpp) is
// a D2H copy and the host test a buffer. Tensor offsets follow the descriptor strides (elements); a q head or a key
// must be 128 contiguous values (dim 0 stride 1), else the launch is refused with a message.
#pragma once

#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_check.hpp"
#include "banz/scal_packets.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace banz {

// Copies bytes at device address va to dst; false with *err set on failure.
using IdxMmeRead = std::function<bool(uint64_t va, void* dst, uint64_t bytes, std::string* err)>;
using IdxMmeVaOf = uint64_t (*)(const ::ge::BlockTpcTensor&);

inline constexpr uint32_t kIdxScoreTensors = 7u;

inline bool idx_mme_refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "idx_mme_check: " + why;
    return false;
}

// Element offset of index (i0, i1, i2, i3) in a descriptor, strides in elements.
inline uint64_t idx_mme_elem(const ::ge::BlockTpcTensor& t, uint64_t i0, uint64_t i1, uint64_t i2 = 0u,
                             uint64_t i3 = 0u) noexcept {
    return i0 * t.dim_0_stride + i1 * t.dim_1_stride + i2 * t.dim_2_stride + i3 * t.dim_3_stride;
}

// Elements from the base to one past the last element of the tensor's first dims dims (0 when one is empty); the
// dims past them are not read, whatever their sizes.
inline uint64_t idx_mme_span(const ::ge::BlockTpcTensor& t, uint32_t dims) noexcept {
    const uint32_t s[3] = {t.dim_0_size, dims > 1u ? t.dim_1_size : 1u, dims > 2u ? t.dim_2_size : 1u};
    if (s[0] == 0u || s[1] == 0u || s[2] == 0u) return 0u;
    return idx_mme_elem(t, s[0] - 1u, s[1] - 1u, s[2] - 1u) + 1u;
}

// Reads the first dims dims of a tensor (its span) as T.
template <typename T>
bool idx_mme_read_tensor(const ::ge::BlockTpcTensor& t, uint32_t dims, IdxMmeVaOf va_of, const IdxMmeRead& read,
                         std::vector<T>& out, std::string* err) {
    out.assign(static_cast<size_t>(idx_mme_span(t, dims)), T{});
    if (out.empty()) return idx_mme_refuse(err, "a tensor with an empty dim");
    return read(va_of(t), out.data(), out.size() * sizeof(T), err);
}

// The parts of the launch the plan reads, with its I32 tensors copied dense.
struct IdxMmeBound {
    IdxMmeLaunch          l;
    uint32_t              heads = 0u;
    std::vector<uint16_t> q;  // as it lies, index with idx_mme_elem on the q descriptor
};

inline bool idx_mme_shape_ok(const std::vector<::ge::BlockTpcTensor>& t, const std::vector<uint32_t>& srfs,
                             std::string* err) {
    if (t.size() < kIdxScoreTensors || srfs.size() < 2u) return idx_mme_refuse(err, "not an idx_score launch");
    const auto& q = t[0];
    const auto& k = t[4];
    if (q.dim_0_size != kIdxMmeDim || k.dim_0_size != kIdxMmeDim || q.dim_0_stride != 1u || k.dim_0_stride != 1u) {
        return idx_mme_refuse(err, "q or keys are not 128 contiguous values a row");
    }
    if (t[2].dim_0_size != q.dim_2_size || t[3].dim_1_size < q.dim_2_size || k.dim_1_size == 0u) {
        return idx_mme_refuse(err, "positions, block tables and q disagree on the rows");
    }
    return true;
}

// Dense copy of an I32 [cols, rows] tensor.
inline std::vector<int32_t> idx_mme_dense(const std::vector<int32_t>& raw, const ::ge::BlockTpcTensor& t, uint32_t cols,
                                          uint32_t rows) {
    std::vector<int32_t> out(size_t(cols) * rows);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) out[size_t(r) * cols + c] = raw[size_t(idx_mme_elem(t, c, r))];
    }
    return out;
}

inline bool idx_mme_read_bound(const std::vector<::ge::BlockTpcTensor>& t, const std::vector<uint32_t>& srfs,
                               IdxMmeVaOf va_of, const IdxMmeRead& read, IdxMmeBound& b, std::string* err) {
    if (!idx_mme_shape_ok(t, srfs, err)) return false;
    const uint32_t R = t[0].dim_2_size;
    b.heads          = t[0].dim_1_size;
    b.l.ratio        = srfs[0];
    b.l.use_cand     = srfs[1] != 0u;
    b.l.block_rows   = t[4].dim_1_size;
    b.l.slots        = t[6].dim_0_size;
    b.l.table_width  = t[3].dim_0_size;
    b.l.cand_blocks  = b.l.use_cand ? t[5].dim_0_size : 0u;
    std::vector<int32_t> pos, bt, cand;
    if (!idx_mme_read_tensor(t[0], 3u, va_of, read, b.q, err) ||
        !idx_mme_read_tensor(t[2], 1u, va_of, read, pos, err) ||
        !idx_mme_read_tensor(t[3], 2u, va_of, read, bt, err) ||
        (b.l.use_cand && !idx_mme_read_tensor(t[5], 2u, va_of, read, cand, err))) {
        return false;
    }
    b.l.positions    = idx_mme_dense(pos, t[2], R, 1u);
    b.l.block_tables = idx_mme_dense(bt, t[3], b.l.table_width, R);
    b.l.cand         = b.l.use_cand ? idx_mme_dense(cand, t[5], b.l.cand_blocks, R) : std::vector<int32_t>{};
    return true;
}

// Keys of the pool, a block at a time, each block read once a launch.
struct IdxMmeKeyReader {
    const ::ge::BlockTpcTensor&                         keys;
    uint64_t                                            keys_va;
    const IdxMmeRead&                                   read;
    std::unordered_map<int64_t, std::vector<uint16_t>> blocks;

    const uint16_t* key(int64_t pool_row, std::string* err) {
        const int64_t blk = pool_row / keys.dim_1_size;
        if (blk >= int64_t(keys.dim_3_size)) {
            idx_mme_refuse(err, "block table points past the key pool");
            return nullptr;
        }
        auto it = blocks.find(blk);
        if (it == blocks.end()) {
            std::vector<uint16_t> v(size_t(idx_mme_elem(keys, 0u, keys.dim_1_size - 1u)) + kIdxMmeDim);
            const uint64_t        at = keys_va + idx_mme_elem(keys, 0u, 0u, 0u, uint64_t(blk)) * 2u;
            if (!read(at, v.data(), v.size() * 2u, err)) return nullptr;
            it = blocks.emplace(blk, std::move(v)).first;
        }
        return it->second.data() + idx_mme_elem(keys, 0u, uint64_t(pool_row % keys.dim_1_size));
    }
};

// Folds the q heads of every scored row and every key those rows read into s.
inline bool idx_mme_fold(const IdxMmeBound& b, const ::ge::BlockTpcTensor& tq, IdxMmeKeyReader& kr, IdxMmeSpread& s,
                         std::string* err) {
    std::unordered_set<int64_t> seen;
    for (uint32_t r = 0u; r < idx_rows(b.l); ++r) {
        if (!idx_row_scored(b.l, r)) continue;
        for (uint32_t h = 0u; h < b.heads; ++h) idx_mme_spread_add(s, &b.q[size_t(idx_mme_elem(tq, 0u, h, r))], true);
        const uint32_t valid = idx_row_valid(b.l, r);
        for (uint32_t slot = 0u; slot < valid; ++slot) {
            const int64_t pr = idx_slot_pool_row(b.l, r, slot);
            if (pr < 0 || !seen.insert(pr).second) continue;
            const uint16_t* k = kr.key(pr, err);
            if (k == nullptr) return false;
            idx_mme_spread_add(s, k, false);
        }
    }
    return true;
}

// The spreads of one bound idx_score launch, read through read.
inline bool idx_mme_check_spread(const std::vector<::ge::BlockTpcTensor>& t, const std::vector<uint32_t>& srfs,
                                 IdxMmeVaOf va_of, const IdxMmeRead& read, IdxMmeSpread& s, std::string* err) {
    IdxMmeBound b;
    if (!idx_mme_read_bound(t, srfs, va_of, read, b, err)) return false;
    IdxMmeKeyReader kr{t[4], va_of(t[4]), read, {}};
    return idx_mme_fold(b, t[0], kr, s, err);
}

}  // namespace banz
