// Makes the card bytes of an image plan's blocks from the pack files, and hashes them (banz/load/image_plan.hpp).
//
// produce_block is the one place an Op becomes bytes: the executor that fills card memory and the proof that hashes the
// planned image both call it, so a block that is proven is the block that is copied.
#pragma once

#include "banz/load/image_plan.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::load {

// Where the block makers read pack bytes: the mapped files, or a window of them read ahead of the copy.
class PackBytes {
public:
    virtual ~PackBytes() = default;
    // The `bytes` at `offset` of file `file`; null when the range is outside the file.
    virtual const uint8_t* at(uint32_t file, uint64_t offset, uint64_t bytes) const noexcept = 0;
};

// The plan's pack files mapped read only.
class PackFiles final : public PackBytes {
public:
    PackFiles() = default;
    ~PackFiles() override;
    PackFiles(const PackFiles&)            = delete;
    PackFiles& operator=(const PackFiles&) = delete;

    // Maps every file of the plan. False, naming the file, when one is shorter than the plan reads (a short or damaged pack).
    bool open(const ImagePlan& plan, std::string* err);

    // False, naming the file, when a mapped file is not the size and time it was mapped at. A pack that shrinks after it is
    // mapped faults the first read past its new end, so the hashing and the copy ask this before they read.
    bool unchanged(std::string* err) const;

    const uint8_t* at(uint32_t file, uint64_t offset, uint64_t bytes) const noexcept override;

private:
    struct Mapping {
        const uint8_t* base = nullptr;
        uint64_t       size = 0u;
        int64_t        mtime_ns = 0;
        std::string    path;
    };
    std::vector<Mapping> maps_;
};

// Writes block.bytes bytes to `out`. False with the cause for a Computed block (nothing to produce from pack bytes) or
// sources whose sizes do not fit the op.
bool produce_block(const PackBytes& files, const Block& b, uint8_t* out, std::string* err);

// Rows [row0, row1) of an Interleave block into `out` (its output rows back to back): the executor makes a large block on
// several threads this way. False with the cause for another op, rows outside the block or sources outside the pack.
bool produce_interleave_rows(const PackBytes& files, const Block& b, uint32_t row0, uint32_t row1, uint8_t* out,
                             std::string* err);

using ToFp8 = uint8_t (*)(float) noexcept; // a runner's own rounding to the card's FP8

inline float widen_bf16(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// The FP8 byte of each BF16 value at `scale`: a table for map16_range.
std::array<uint8_t, 65536> fp8_table(float scale, ToFp8 to_fp8);

// The largest magnitude (sign bit cleared) of the finite 16 bit float values of a block's first source; 0 when it has none.
// `threads` workers. False with the cause when the source lies outside the pack.
bool abs_max16(const PackFiles& files, const Block& b, uint32_t threads, uint16_t& bits, std::string* err);

// Bytes [from, from + bytes) of a block that holds one byte per 16 bit value of its first source: `table` (65,536 entries)
// gives the byte of each value. Any range, any thread.
bool map16_range(const PackBytes& files, const Block& b, const uint8_t* table, uint64_t from, uint64_t bytes, uint8_t* out,
                 std::string* err);

// CRC32 of the block's card bytes; Copy blocks are read in place, the others made in a buffer of block.bytes.
bool block_crc(const PackFiles& files, const Block& b, uint32_t& crc, std::string* err);

struct ImageHashes {
    std::vector<uint32_t> crc;       // one per block, 0 where `known` is false
    std::vector<uint8_t>  known;     // 1 when the block's card bytes could be hashed (not Computed)
    uint64_t              hashed_bytes = 0u;
    uint32_t              toc_mismatches = 0u; // Copy blocks whose bytes disagree with the TOC CRC32
};

// Hashes every block that is not Computed with `threads` workers (blocks dealt out in turn). A Copy block whose bytes
// disagree with its TOC CRC32 counts in toc_mismatches (a damaged pack) and stays hashed with the bytes read.
bool hash_image(const ImagePlan& plan, const PackFiles& files, uint32_t threads, ImageHashes& out, std::string* err);

} // namespace banz::load
