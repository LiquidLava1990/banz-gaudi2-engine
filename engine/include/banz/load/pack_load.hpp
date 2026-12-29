// One card's weight load for a runner that keeps its own allocations: a plan (banz/load/plan_card.hpp), the pack files
// behind it, and its made regions streamed one by one into memory the runner allocates and names. Any model and card
// count: names, layouts and transforms come from the plan input, the card from a LoadPort.
#pragma once

#include "banz/core/staged_copy.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/load/execute_image.hpp"
#include "banz/load/pack_table.hpp"
#include "banz/load/plan_card.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::load {

// The card side of a load: its allocations and the staging slots of a staged copy. A test or a host record stands in here.
struct LoadPort {
    std::function<ge::HbmAlloc(uint64_t bytes, std::string* err)> alloc;
    std::function<void(ge::HbmAlloc&)>                            release;
    core::StagedCopyHooks                                         slots;
};

// Two staging buffers the card can read. Without both, the card's scratch buffer serves and every send is a whole copy.
struct StagePair {
    uint8_t* host[2] = {nullptr, nullptr};
    uint64_t va[2]   = {0u, 0u};
};

// The port of an open card; `stage` and `card` must outlive it.
LoadPort card_port(ge::DirectScalCard& card, const StagePair& stage);

class PackLoad {
public:
    explicit PackLoad(LoadPort port) : port_(std::move(port)), stage_(port_.slots) {}
    PackLoad(const PackLoad&)            = delete;
    PackLoad& operator=(const PackLoad&) = delete;

    // Plans the pack and maps its files. Nothing is copied.
    bool open(const PlanInput& in, std::string* err);

    // The opened plan; a runner may turn blocks into Computed ones before it streams their region.
    ImagePlan&       plan() noexcept { return plan_; }
    const PackFiles& files() const noexcept { return files_; }

    // The bytes of a region's allocation; 0 when it is not planned.
    uint64_t region_bytes(const std::string& region) const;

    // Allocates `region` as `arena`; addresses of its blocks are known from here on. False when it is not planned or the
    // card has no room.
    bool place(const std::string& region, ge::HbmAlloc& arena, std::string* err);

    // Streams a placed region and waits for the last copy. With `check_crc` every whole pack tensor its
    // blocks are made from is checked against its CRC32 first.
    bool fill(const std::string& region, const StreamOptions& opt, std::string* err, bool check_crc = false);

    // As fill, for a region whose blocks hold one byte per 16 bit value of their source: `table` (65,536 entries) gives it.
    bool fill_mapped(const std::string& region, const uint8_t* table, StreamOptions opt, std::string* err);

    // Frees a placed region; its blocks have no address any more.
    void drop(const std::string& region, ge::HbmAlloc& arena);

    // The planned block, null when `region` has none of that name.
    const Block* block(std::string_view region, std::string_view name) const;

    // The card address of a block of a placed region; 0 when there is none.
    uint64_t va(std::string_view region, std::string_view name) const;

private:
    bool check_blocks(uint32_t region, std::string* err) const;

    LoadPort                                port_;
    core::StagedCopy                        stage_;
    ImagePlan                               plan_;
    PackFiles                               files_;
    std::vector<uint64_t>                   base_;  // card address of each region, 0 until it is placed
    std::unordered_map<std::string, size_t> index_; // "<region>/<block>" to its place in plan_.blocks
};

// Addresses of one placed region's blocks by name; the first one that is missing or of another size is kept in why().
class Names {
public:
    Names(const PackLoad& load, std::string region) : load_(load), region_(std::move(region)) {}

    // 0 when the pack holds no such block of `bytes` bytes.
    uint64_t find(const std::string& name, uint64_t bytes) const {
        const Block* b = load_.block(region_, name);
        return b != nullptr && b->bytes == bytes ? load_.va(region_, name) : 0u;
    }
    uint64_t need(const std::string& name, uint64_t bytes) {
        const uint64_t va = find(name, bytes);
        if (va == 0u) note("region " + region_ + " has no " + name + " of " + std::to_string(bytes) + " bytes");
        return va;
    }
    // Two tables one kernel reads as one: the address of the first, the second straight behind it.
    uint64_t need_pair(const std::string& a, uint64_t a_bytes, const std::string& b, uint64_t b_bytes) {
        const uint64_t va = need(a, a_bytes), vb = need(b, b_bytes);
        if (va != 0u && vb != 0u && vb != va + a_bytes) note(b + " does not follow " + a);
        return va;
    }
    const std::string& why() const noexcept { return why_; }
    bool               ok(std::string* err) const {
        if (!why_.empty() && err != nullptr) *err = why_;
        return why_.empty();
    }

private:
    void note(const std::string& what) {
        if (why_.empty()) why_ = what;
    }

    const PackLoad& load_;
    std::string     region_, why_;
};

} // namespace banz::load
