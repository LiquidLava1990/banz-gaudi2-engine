// Host bench of the weight upload's read path, no card: reads [OFFSET, OFFSET + GIB) of FILE in CHUNK_MIB chunks and
// CRCs each chunk on this thread as the upload does (crc over the whole chunk, the parallel CRC of the pack loader).
// DEPTH 0 reads like the upload without BANZ_CORE_UPLOAD_READS (one buffered pread, then its CRC, then the next);
// DEPTH n keeps n reads in flight through core FileReads (direct past the page cache for uncached chunks), each chunk
// CRC'd on its read thread and combined here in order, as the upload does with BANZ_CORE_UPLOAD_READS=1.
// A cold range read at DEPTH 0 fills the page cache; at DEPTH n it does not.
// Use: banz_core_read_bench FILE OFFSET_GIB GIB DEPTH [CHUNK_MIB=64]
#include "banz/bnzw_loader.hpp"
#include "banz/core/file_reads.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct Buf {
    explicit Buf(uint64_t n) : p(static_cast<uint8_t*>(std::aligned_alloc(4096u, n))) {}
    ~Buf() { std::free(p); }
    Buf(const Buf&)            = delete;
    Buf& operator=(const Buf&) = delete;
    uint8_t* p;
};

struct Result {
    double   read_s = 0.0, crc_s = 0.0;
    uint32_t crc    = 0u;
    bool     ok     = true;
};

Result serial(const std::string& path, uint64_t off, uint64_t bytes, uint64_t chunk) {
    Result    r;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return Result{0.0, 0.0, 0u, false};
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    Buf b(chunk);
    for (uint64_t done = 0u; r.ok && done < bytes; done += chunk) {
        const uint64_t          n  = std::min(chunk, bytes - done);
        const Clock::time_point t0 = Clock::now();
        r.ok = ::pread(fd, b.p, n, static_cast<off_t>(off + done)) == static_cast<ssize_t>(n);
        const Clock::time_point t1 = Clock::now();
        r.read_s += std::chrono::duration<double>(t1 - t0).count();
        r.crc = ge::bnzw_crc32_parallel(r.crc, b.p, n);
        r.crc_s += since(t1);
    }
    ::close(fd);
    return r;
}

Result ahead(const std::string& path, uint64_t off, uint64_t bytes, uint64_t chunk, uint32_t depth,
             banz::core::FileReadCounts& counts) {
    Result                            r;
    banz::core::FileReads             reads(depth);
    std::string                       err;
    const int                         id = reads.open(path, &err);
    std::vector<std::unique_ptr<Buf>> bufs;
    for (uint32_t i = 0; i <= depth; ++i) bufs.push_back(std::make_unique<Buf>(chunk));
    const uint64_t        pieces = (bytes + chunk - 1u) / chunk;
    std::vector<uint64_t> ticket(pieces, 0u);
    std::vector<uint32_t> piece_crc(pieces, 0u);
    const auto post = [&](uint64_t j) {
        const uint64_t n = std::min(chunk, bytes - j * chunk);
        ticket[j]        = reads.post(id, off + j * chunk, n, bufs[j % (depth + 1u)]->p, chunk,
                                      [&piece_crc, j](const uint8_t* p, uint64_t len, std::string*) {
                                   piece_crc[j] = ge::bnzw_crc32_parallel(0u, p, len);
                                   return true;
                               });
    };
    if (id < 0) return Result{0.0, 0.0, 0u, false};
    uint64_t posted = 0u;
    for (; posted < pieces && posted < depth; ++posted) post(posted);
    for (uint64_t k = 0; r.ok && k < pieces; ++k) {
        const Clock::time_point t0 = Clock::now();
        r.ok = reads.wait(ticket[k], &err);
        const Clock::time_point t1 = Clock::now();
        r.read_s += std::chrono::duration<double>(t1 - t0).count();
        if (posted < pieces) post(posted++);
        r.crc = ge::bnzw_crc32_combine(r.crc, piece_crc[k], std::min(chunk, bytes - k * chunk));
        r.crc_s += since(t1);
    }
    reads.wait_all();
    counts = reads.counts();
    if (!r.ok) std::fprintf(stderr, "read failed: %s\n", err.c_str());
    return r;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "use: banz_core_read_bench FILE OFFSET_GIB GIB DEPTH [CHUNK_MIB=64]\n");
        return 2;
    }
    const std::string path  = argv[1];
    const uint64_t    gib   = 1ull << 30;
    const uint64_t    off   = static_cast<uint64_t>(std::atof(argv[2]) * double(gib)) / 4096u * 4096u;
    const uint64_t    bytes = static_cast<uint64_t>(std::atof(argv[3]) * double(gib));
    const uint32_t    depth = static_cast<uint32_t>(std::atoi(argv[4]));
    const uint64_t    chunk = (argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u) << 20;
    banz::core::FileReadCounts counts;
    const Clock::time_point    t0   = Clock::now();
    const Result               r    = depth == 0u ? serial(path, off, bytes, chunk) : ahead(path, off, bytes, chunk, depth, counts);
    const double               wall = since(t0);
    std::printf("read bench: %.2f GiB at %.2f GiB, depth %u, chunk %llu MiB: %.2f s wall (read wait %.2f s, crc %.2f s), "
                "%.2f GB/s, direct %.2f GiB, buffered %.2f GiB, crc 0x%08x%s\n",
                double(bytes) / double(gib), double(off) / double(gib), depth,
                static_cast<unsigned long long>(chunk >> 20), wall, r.read_s, r.crc_s, double(bytes) / wall / 1e9,
                double(counts.direct_bytes) / double(gib), double(counts.cached_bytes) / double(gib), r.crc,
                r.ok ? "" : " FAILED");
    return r.ok ? 0 : 1;
}
