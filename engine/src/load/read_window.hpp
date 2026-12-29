// The pack ranges of the next chunks of a made region, read ahead of the copy (switch BANZ_CORE_UPLOAD_READS; internal to
// the loader). Ranges the page cache holds are left to the mapped file; the others are read on core::FileReads threads
// past the cache into buffers of this window, so several reads are in flight while a chunk is made.
#pragma once

#include "banz/core/file_reads.hpp"
#include "banz/load/image_blocks.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace banz::load {

class ReadWindow final : public PackBytes {
public:
    static constexpr size_t   kChunks  = 6u; // chunks whose ranges are read ahead of the one being made
    static constexpr uint32_t kThreads = 5u;

    ReadWindow(const PackFiles& files, const std::vector<std::string>& paths) : files_(files), paths_(paths), reads_(kThreads) {}

    // Starts the reads of one more chunk's ranges.
    bool post(std::vector<Source> ranges, std::string* err);

    // Waits for the oldest chunk posted and serves its ranges through at() until the next take().
    bool take(std::string* err);

    size_t waiting() const noexcept { return ahead_.size(); }

    // The range from the current chunk's reads, else from the mapped file.
    const uint8_t* at(uint32_t file, uint64_t offset, uint64_t bytes) const noexcept override;

    core::FileReadCounts counts() const { return reads_.counts(); }

private:
    struct Free {
        void operator()(uint8_t* p) const noexcept;
    };
    struct Range {
        uint32_t file   = 0u;
        uint64_t offset = 0u, bytes = 0u; // whole pages of the file (the last page may be cut by its end)
        uint64_t ticket = 0u;
        std::unique_ptr<uint8_t[], Free> data;
    };
    using Chunk = std::vector<Range>;

    bool start(Range& r, std::string* err);

    const PackFiles&                files_;
    const std::vector<std::string>& paths_;
    std::deque<Chunk>               ahead_;
    Chunk                           now_;
    core::FileReads                 reads_; // last: its threads end before the buffers they fill
};

} // namespace banz::load
