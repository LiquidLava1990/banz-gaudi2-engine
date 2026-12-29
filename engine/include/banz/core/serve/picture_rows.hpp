// SPDX-License-Identifier: Apache-2.0
// Pictures in the serve loop (BatchLoop, banz/core/serve/batch_loop.hpp): PictureRows, the embedding rows that replace
// the token embedding at every picture span position of a prompt and the mask of the positions that are not text, and
// PictureTower, the runner's tower that makes them from the server's stage file of one request. The loop keeps the rows
// with the chat, hands each row to the step as it feeds that position and compares picture aware ids for prefix reuse;
// the model's tower, its weights and what its layers do with the mask stay with the runner.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::serve {

// The 64 bit finalizer picture keys and digests fold with.
inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 33)) * 0xFF51AFD7ED558CCDULL;
    z = (z ^ (z >> 33)) * 0xC4CEB9FE1A85EC53ULL;
    return z ^ (z >> 33);
}

// [rows][copies][width]: each row of `src` repeated `copies` times, the layout of a first hidden state that starts as
// copies of the embedding, so one copy to the card covers a whole stretch.
inline std::vector<uint16_t> repeated_rows(const uint16_t* src, size_t rows, size_t width, size_t copies) {
    std::vector<uint16_t> out(rows * copies * width);
    for (size_t r = 0u; r < rows; ++r) {
        for (size_t c = 0u; c < copies; ++c) {
            std::memcpy(out.data() + (r * copies + c) * width, src + r * width, width * sizeof(uint16_t));
        }
    }
    return out;
}

// The embedding rows that replace the token embedding at every picture span position, and the positions that are not
// text (the model's layers may route them apart).
struct PictureRows {
    struct Run {  // prompt positions [pos, pos + count) take rows [row, row + count)
        uint32_t pos = 0u, count = 0u, row = 0u;
        uint64_t key = 0u;  // the image's digest folded to 64 bits (differs between runs of the runner)
    };
    uint32_t              n_tokens = 0u, lm_dim = 0u;
    std::vector<uint32_t> positions;   // ascending, one per row
    std::vector<uint16_t> rows;        // BF16 [positions.size(), lm_dim]
    std::vector<uint8_t>  image_mask;  // [n_tokens], 1 on image span positions
    std::vector<Run>      runs;        // one per image, in prompt order
    uint32_t              cache_hits = 0u;  // images of this prompt the digest cache served
    uint32_t              key_tokens = UINT32_MAX;  // the model's prefix store keys the chat by its ids before this one

    size_t          size() const { return positions.size(); }
    const uint16_t* row(size_t i) const { return rows.data() + i * lm_dim; }

    // The row of one prompt position, nullptr on text.
    const uint16_t* find(uint32_t position) const {
        for (const Run& r : runs) {
            if (position >= r.pos && position - r.pos < r.count) return row(size_t(r.row) + (position - r.pos));
        }
        return nullptr;
    }

    // step.is_image for prompt positions [p0, p0 + count): 1 on image positions, 0 on text and past the prompt.
    std::vector<int32_t> is_image(uint32_t p0, uint32_t count) const {
        std::vector<int32_t> flags(count, 0);
        for (uint32_t i = 0u; i < count && uint64_t(p0) + i < image_mask.size(); ++i) flags[i] = image_mask[p0 + i];
        return flags;
    }

    // The prompt ids with every image span position swapped for a negative id made of that image's digest and the
    // place in its span. Two prompts share a prefix of these exactly when they share tokens and images, which the
    // bare ids (one picture token id at every span position) cannot tell: compare these for KV prefix reuse and
    // checkpoints, and keep feeding the model the real ids.
    std::vector<int32_t> match_ids(const std::vector<int32_t>& prompt_ids) const {
        std::vector<int32_t> ids = prompt_ids;
        for (const Run& r : runs) {
            for (uint32_t i = 0u; i < r.count && size_t(r.pos) + i < ids.size(); ++i) {
                ids[r.pos + i] = -1 - int32_t(mix64(r.key + i) & 0x7FFFFFFEu);
            }
        }
        return ids;
    }

    // fn(chunk_row, src, rows) for every stretch of image positions inside [p0, p0 + count): chunk_row counts
    // from p0 and src is BF16 [rows, lm_dim].
    template <class Fn>
    void for_chunk(uint32_t p0, uint32_t count, Fn&& fn) const {
        const uint64_t end = uint64_t(p0) + count;
        for (const Run& r : runs) {
            const uint64_t lo = std::max<uint64_t>(p0, r.pos), hi = std::min<uint64_t>(end, uint64_t(r.pos) + r.count);
            if (lo < hi) fn(uint32_t(lo - p0), row(size_t(r.row) + size_t(lo - r.pos)), uint32_t(hi - lo));
        }
    }
};

// A runner's picture tower: the stage file of one request gives the rows and the mask (rows_out) and the type of every
// position (token_types_out); false with *err set on any failure.
class PictureTower {
public:
    virtual ~PictureTower() = default;
    virtual bool encode_stage_file(const std::string& stage_path, PictureRows* rows_out,
                                   std::vector<int8_t>* token_types_out, std::string* err) = 0;
    // The pictures of one request on its prompt, or false with the error its client gets. Default: the rows of its stage
    // file. A model whose card makes and splices the rows itself (BatchStepper::seat_chat) gives the runs alone, no rows.
    virtual bool place(const std::string& stage, const std::vector<int32_t>& prompt, PictureRows* out, std::string* err) {
        std::vector<int8_t> types;
        std::string         why;
        if (!encode_stage_file(stage, out, &types, &why)) return (*err = "vision encode: " + why, false);
        if (out->n_tokens != prompt.size()) return (*err = "vision stage token count mismatch", false);
        return true;
    }
};

}  // namespace banz::core::serve
