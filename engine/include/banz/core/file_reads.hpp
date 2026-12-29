// Core file reads with several in flight (switch BANZ_CORE_UPLOAD_READS, off by default).
//
// Why: a weight upload read its pack one 64 MiB buffered pread at a time, one thread a rank, and CRC'd the chunk
// before the next read began, so the disk saw a single read a file and idled during every CRC (12-25 faststart2:
// the pack disk gives 2.7 to 2.8 GB/s to direct reads at any depth, the upload drew about 1.2 GB/s from it). And
// the buffered reads of the uncached head of each rank file pushed other pages out of the page cache at every start.
//
// FileReads runs reads on its own threads, so a caller keeps several in flight and works on one while the next ones
// land. Each read picks its source by the page cache map (mincore, no I/O): a range at least half resident is read
// buffered (a memory copy); any other range is read with O_DIRECT, which neither fills nor evicts the cache, when
// its file offset and destination are 4 KiB aligned and the destination can take the length rounded up to 4 KiB.
// Every other case, and a file the system refuses O_DIRECT for, reads buffered. The bytes are the same either way.
//
// Model free: files, offsets and buffers only.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace banz::core {

// Exactly "1" in BANZ_CORE_UPLOAD_READS.
bool upload_reads_on();

// The staging slots an upload should map: `base` when the switch is off, else at least kUploadReadSlots (reads in
// flight need slots of their own beside the one being copied).
inline constexpr uint32_t kUploadReadSlots = 6u;
uint32_t upload_read_slots(uint32_t base);

struct FileReadCounts {
    uint64_t direct_bytes = 0u; // read with O_DIRECT, past the page cache
    uint64_t cached_bytes = 0u; // read buffered (resident ranges and every case direct cannot take)
    uint64_t reads        = 0u;
};

class FileReads {
public:
    static constexpr uint64_t kAlign = 4096u;

    explicit FileReads(uint32_t threads);
    ~FileReads(); // waits for every posted read, then stops the threads
    FileReads(const FileReads&)            = delete;
    FileReads& operator=(const FileReads&) = delete;

    // The id of `path` (opened once, later calls return the same id); -1 with err set when it cannot be opened.
    int open(const std::string& path, std::string* err);

    // Work on the landed bytes, run on the read thread before wait() returns (a CRC); false fails the read with the
    // text it wrote.
    using After = std::function<bool(const uint8_t* bytes, uint64_t n, std::string* why)>;

    // Reads n bytes at `off` of file `id` into dst, which holds `cap` bytes (cap >= n), then runs `after` on them when
    // given. Returns a ticket for wait().
    uint64_t post(int id, uint64_t off, uint64_t n, uint8_t* dst, uint64_t cap, After after = {});

    // True once read `ticket` landed whole; false with err naming the file and offset when it failed.
    bool wait(uint64_t ticket, std::string* err);

    // At least half of [off, off + n) of file `id` in the page cache now (mincore, no I/O); true when that cannot be
    // told or the file cannot be read past the cache (its reads go buffered anyway).
    bool mostly_resident(int id, uint64_t off, uint64_t n) const;

    // Blocks until no posted read is still running (their results stay readable by wait()).
    void wait_all();

    FileReadCounts counts() const;

private:
    struct File;
    struct Job {
        uint64_t ticket = 0u;
        int      id     = -1;
        uint64_t off    = 0u;
        uint64_t n      = 0u;
        uint8_t* dst    = nullptr;
        uint64_t cap    = 0u;
        After    after;
    };
    struct Done {
        bool        ok = false;
        std::string why;
    };

    void run_thread();
    Done finish_job(const Job& job);
    Done read_job(const Job& job);
    bool read_direct(const File& f, const Job& job);

    mutable std::mutex                 mu_;
    std::condition_variable            cv_job_;
    std::condition_variable            cv_done_;
    std::deque<Job>                    queue_;
    std::vector<std::unique_ptr<File>> files_;
    std::vector<Done>                  done_;    // by ticket - 1
    std::vector<bool>                  landed_;  // by ticket - 1
    uint64_t                           posted_  = 0u;
    uint64_t                           running_ = 0u;
    bool                               stop_    = false;
    FileReadCounts                     counts_;
    std::vector<std::thread>           threads_;
};

} // namespace banz::core
