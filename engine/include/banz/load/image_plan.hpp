// The card image of one rank, planned before a byte is copied (docs: core/WP_LOADER_RESULT.md).
//
// An ImagePlan lists the regions a rank puts in card memory and, in each region, its blocks: every block has an address
// (region base plus offset), a length, the pack ranges it is made from, the operation that makes it, and the CRC32 of
// its card bytes once known. Planning reads the pack tables (TOC) only, never tensor data, so the size of the image and
// a lack of card or host memory are known, with a clear error, before the first byte moves.
//
// The plan knows no model name. Which blocks exist and how they are made follows from the pack table (shapes, header
// flags, which tensors are present), the model spec (dims, sharding rules, supported layouts) and the layout asked for;
// naming conventions of one pack family arrive as data (banz/load/rules_set.hpp).
#pragma once

#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::load {

inline constexpr uint64_t kBlockAlign  = 256u; // the grid stored tensors, prep slots and mixer tables sit on
inline constexpr uint64_t kMinAlign    = 4u;   // every block starts on a 4 byte (one F32 value) boundary at least
inline constexpr uint64_t kRegionAlign = 4096u;

// How a block's card bytes follow from its pack ranges.
enum class Op : uint8_t {
    Copy,        // the source ranges back to back
    Interleave,  // out row r = row r of source 0 (w0 bytes), then row r of source 1 (w1 bytes); `rows` rows
    Transpose16, // one source of 2 byte elements, [rows, w0] to [w0, rows]
    Widen16,     // one source of BF16 values (w0 of them) widened to F32
    SplitCols,   // one source [rows, w0 bytes] cut into w1 equal column parts, part after part
    Computed,    // made on the host from numbers or by quantizing; sized and placed, never hashed (see `recipe`)
};

struct Source {
    uint32_t file   = 0u; // index into ImagePlan::files
    uint64_t offset = 0u; // byte offset inside that file
    uint64_t bytes  = 0u;
    bool     has_crc = false;
    uint32_t crc     = 0u; // the TOC CRC32 of the tensor this range is
};

struct Block {
    std::string         name;
    uint32_t            region = 0u;
    uint64_t            offset = 0u; // inside the region, kMinAlign aligned
    uint64_t            bytes  = 0u;
    Op                  op     = Op::Copy;
    std::vector<Source> srcs;
    uint32_t            rows = 0u;
    uint32_t            w0   = 0u;
    uint32_t            w1   = 0u;
    std::string         recipe; // Computed blocks: what makes them
    bool                has_crc = false;
    uint32_t            crc     = 0u; // CRC32 of the block's card bytes
};

enum class RegionKind : uint8_t {
    Stored,  // the pack as stored, no transform
    Built,   // moved and rearranged from pack bytes
    Derived, // computed from pack bytes (quantized, tables)
};

struct Region {
    std::string name;
    uint64_t    bytes = 0u; // the allocation: blocks end inside it, rounded to kRegionAlign
    uint64_t    base  = 0u; // offset in the whole image: regions follow each other, kRegionAlign aligned
    RegionKind  kind  = RegionKind::Stored;
};

// A table kept in host RAM (zero card memory); `shared` tables are mapped once for every rank of the host.
struct HostTable {
    std::string name;
    std::string path;
    uint64_t    bytes  = 0u;
    bool        shared = true;
};

// Host memory the load needs on top of the page cache: staging buffers and working tables; the host tables.
struct HostNeed {
    uint64_t staging_bytes = 0u;
    uint64_t working_bytes = 0u;
    uint64_t table_bytes   = 0u; // host tables counted once when shared, once per rank otherwise
};

struct ImagePlan {
    std::string              model_id;
    std::string              layout;
    uint32_t                 rank = 0u;
    std::vector<std::string> files;
    std::vector<Region>      regions;
    std::vector<weights::PlacementPlan> placements; // one per region: how a Stored region is streamed (empty for the others)
    std::vector<Block>       blocks;
    std::vector<HostTable>   host_tables;
    uint64_t                 reserved_bytes = 0u; // card memory the plan's other needs take (KV, activations)
    uint64_t                 capacity_bytes = 0u; // usable card memory
    HostNeed                 host;
};

// Appends a region (base set from the regions before it) and returns its index.
uint32_t add_region(ImagePlan& plan, const std::string& name, uint64_t bytes, RegionKind kind);

// The block's address in the whole image.
uint64_t image_address(const ImagePlan& plan, const Block& b);

// Bytes of all regions: the weights part of card memory.
uint64_t image_bytes(const ImagePlan& plan);

// Blocks end inside their region, start kMinAlign aligned, never overlap, and every region byte count is a page multiple.
bool validate_image(const ImagePlan& plan, std::string* err);

// False with the cause (what is short, by how much) when the image plus the reserved bytes exceed the card.
bool check_card_budget(const ImagePlan& plan, std::string* err);

// False with the cause when the host staging, working and table bytes exceed `host_free_bytes`.
bool check_host_budget(const ImagePlan& plan, uint64_t host_free_bytes, std::string* err);

// One line: "<model> <layout> rank r: N regions, M blocks, X.XX GiB".
std::string summary_line(const ImagePlan& plan);

} // namespace banz::load
