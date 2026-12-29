// Copies a planned card image to card memory (banz/load/image_plan.hpp). Off by default: nothing calls it until a runner
// or session is connected to the loader.
//
// Every region is one upload through weights::upload_rank, the one streaming path of the engine (staging slots, CRC32
// while streaming, read-back, abort and held-region handling):
//   Stored regions    the rank file's own spans, as plan_rank_upload planned them (ImagePlan::placements)
//   Built / Derived   one span over the whole region whose chunks are filled from the plan's blocks (produce_block, the same
//                     function the proof hashes), gaps zero; Computed blocks come from ExecOptions::computed
// A refusal that can be known before the first byte (a Computed block with no producer, a region the card cannot
// allocate) is returned first; a failed region releases the regions already copied, so a failed load holds no card
// memory.
#pragma once

#include "banz/core/staged_copy.hpp"
#include "banz/load/image_blocks.hpp"
#include "banz/load/image_plan.hpp"
#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::load {

// Makes bytes [from, from + bytes) of a Computed block into `out`. A block can be far larger than a staging chunk, so the
// producer works in ranges, as the runners' own quantizers do: one thread at a time, ranges of a block in ascending
// order, so it may keep the table it made for the block until the block is done.
using ComputedFn = std::function<bool(const Block& block, uint64_t from, uint64_t bytes, uint8_t* out, std::string* err)>;

struct ExecOptions {
    weights::DmaOps    dma;                         // CardDma::ops() or SimulatedHbm::ops()
    bool               verify_read_back = false;    // read every span back and compare CRC32
    const ImageHashes* hashes           = nullptr;  // when set, each streamed block is checked against its planned CRC32
    ComputedFn         computed;                    // makes the Computed blocks (quantized pairs, the FP8 head, rope table)
    bool               check_crc = true;            // verify CRC32 while streaming: the TOC's, and the planned ones when `hashes` is set
    uint32_t           threads = 1u;                // threads that make the blocks of a staging chunk (the calling thread counts)
};

struct ExecReport {
    std::vector<uint64_t>              region_va;     // per region, owned by the DmaOps backend; 0 where nothing was copied
    std::vector<weights::UploadReport> uploads;       // per region
    uint64_t                           bytes_copied = 0u;
    uint32_t                           crc_verified = 0u; // blocks whose streamed bytes matched their CRC32
    double                             seconds      = 0.0; // the whole copy
    double                             produce_seconds = 0.0; // of it, spent making the bytes of built regions
};

// Copies every region. False with the cause when it could not; nothing stays allocated then.
bool execute_image(const ImagePlan& plan, const PackFiles& files, const ExecOptions& opt, ExecReport& out, std::string* err);

// The card address of a block of a copied image.
uint64_t block_address(const ExecReport& rep, const Block& b);

// Frees every region of a copied image (the backend's release hook).
void release_image(const weights::DmaOps& dma, ExecReport& rep);

// ---------------------------------------------------------------- one region into the caller's memory
// A runner that keeps its own card allocations and staging rotation copies a planned made region (Built or Derived) into
// one of them: bytes 0 to the end of the region's last block, gaps zero (or left alone, zero_gaps), each staging chunk filled from the blocks the
// way execute_image fills it (produce_block, Computed blocks from `computed`), then sent through the caller's StagedCopy.
struct StreamOptions {
    ComputedFn computed;                  // makes the region's Computed blocks; empty when it has none
    uint32_t   threads     = 1u;          // threads that make the blocks of a chunk (the calling thread counts)
    std::function<void(uint32_t)> worker_start = {}; // runs at the head of worker i, e.g. to give it a core
    uint64_t   chunk_bytes = 4ull << 20;  // bytes per send; at most a staging buffer
    bool       zero_gaps   = true;        // false: only block bytes are written, the gaps between blocks are left alone
    bool       computed_any_order = false; // `computed` keeps no state: ranges of a block come from any thread in any order
};

// Index of the region named `name`; plan.regions.size() when the plan has none.
uint32_t region_index(const ImagePlan& plan, const std::string& name);

// Bytes from the region's start to the end of its last block (0 for a region without blocks).
uint64_t region_end(const ImagePlan& plan, uint32_t region);

// Offset inside `region` of the block named `name`; false when the region holds no such block.
bool block_offset(const ImagePlan& plan, uint32_t region, const std::string& name, uint64_t& offset);

// Streams made region `region` to `dst_va` (the region's byte 0). The caller drains `stage` when it is done with it.
// False with the cause: a stored region, a block that cannot be made, a slot without a buffer, a send that failed.
bool stream_region(const ImagePlan& plan, uint32_t region, const PackFiles& files, const StreamOptions& opt,
                   core::StagedCopy& stage, uint64_t dst_va, std::string* err);

} // namespace banz::load
