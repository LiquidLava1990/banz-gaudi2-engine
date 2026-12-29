// Core file reads with several in flight: see banz/core/file_reads.hpp.
#include "banz/core/file_reads.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace banz::core {

bool upload_reads_on() {
    const char* raw = std::getenv("BANZ_CORE_UPLOAD_READS");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

uint32_t upload_read_slots(uint32_t base) { return upload_reads_on() ? std::max(base, kUploadReadSlots) : base; }

namespace {

bool pread_all(int fd, uint8_t* dst, uint64_t n, uint64_t off, uint64_t* got = nullptr) {
    uint64_t done = 0u;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(n - done), static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        done += static_cast<uint64_t>(r);
    }
    if (got != nullptr) *got = done;
    return done == n;
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

} // namespace

// One open file: a buffered descriptor, an O_DIRECT one when the system allows it, and a read only map for mincore.
struct FileReads::File {
    std::string path;
    int         fd     = -1;
    int         direct = -1;
    uint64_t    size   = 0u;
    void*       map    = nullptr;
    int         open_errno = 0;

    explicit File(std::string p) : path(std::move(p)) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            open_errno = errno;
            return;
        }
        struct stat st {};
        if (::fstat(fd, &st) == 0) size = static_cast<uint64_t>(st.st_size);
        direct = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (size > 0u) {
            void* m = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_SHARED, fd, 0);
            map     = m == MAP_FAILED ? nullptr : m;
        }
    }
    ~File() {
        if (map != nullptr) ::munmap(map, static_cast<size_t>(size));
        if (direct >= 0) ::close(direct);
        if (fd >= 0) ::close(fd);
    }
    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    // At least half of the pages of [off, off + n) in the page cache; true when the map is missing (read buffered).
    bool mostly_resident(uint64_t off, uint64_t n) const {
        if (map == nullptr || direct < 0) return true;
        const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
        const uint64_t lo   = off / page * page;
        const uint64_t hi   = std::min(size, off + n);
        if (hi <= lo) return true;
        std::vector<unsigned char> vec(static_cast<size_t>((hi - lo + page - 1u) / page));
        if (::mincore(static_cast<uint8_t*>(map) + lo, static_cast<size_t>(hi - lo), vec.data()) != 0) return true;
        size_t in = 0u;
        for (const unsigned char b : vec) in += (b & 1u);
        return in * 2u >= vec.size();
    }
};

FileReads::FileReads(uint32_t threads) {
    const uint32_t n = std::max<uint32_t>(1u, threads);
    threads_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) threads_.emplace_back([this] { run_thread(); });
}

FileReads::~FileReads() {
    wait_all();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_job_.notify_all();
    for (auto& t : threads_) t.join();
}

int FileReads::open(const std::string& path, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < files_.size(); ++i) {
        if (files_[i]->path == path) return static_cast<int>(i);
    }
    auto f = std::make_unique<File>(path);
    if (f->fd < 0) {
        if (err != nullptr) *err = "cannot open " + path + ": " + std::strerror(f->open_errno);
        return -1;
    }
    files_.push_back(std::move(f));
    return static_cast<int>(files_.size() - 1u);
}

uint64_t FileReads::post(int id, uint64_t off, uint64_t n, uint8_t* dst, uint64_t cap, After after) {
    uint64_t ticket = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ticket = ++posted_;
        done_.emplace_back();
        landed_.push_back(false);
        queue_.push_back(Job{ticket, id, off, n, dst, cap, std::move(after)});
    }
    cv_job_.notify_one();
    return ticket;
}

bool FileReads::wait(uint64_t ticket, std::string* err) {
    std::unique_lock<std::mutex> lk(mu_);
    if (ticket == 0u || ticket > posted_) {
        if (err != nullptr) *err = "file read ticket " + std::to_string(ticket) + " was never posted";
        return false;
    }
    cv_done_.wait(lk, [&] { return landed_[ticket - 1u]; });
    const Done& d = done_[ticket - 1u];
    if (!d.ok && err != nullptr) *err = d.why;
    return d.ok;
}

void FileReads::wait_all() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return queue_.empty() && running_ == 0u; });
}

bool FileReads::mostly_resident(int id, uint64_t off, uint64_t n) const {
    const File* f = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (id >= 0 && static_cast<size_t>(id) < files_.size()) f = files_[static_cast<size_t>(id)].get();
    }
    return f == nullptr || f->mostly_resident(off, n);
}

FileReadCounts FileReads::counts() const {
    std::lock_guard<std::mutex> lk(mu_);
    return counts_;
}

void FileReads::run_thread() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_job_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;
            job = std::move(queue_.front());
            queue_.pop_front();
            ++running_;
        }
        Done d = finish_job(job);
        job.after = nullptr; // what it holds goes before the caller can see the read landed
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_[job.ticket - 1u]   = std::move(d);
            landed_[job.ticket - 1u] = true;
            --running_;
        }
        cv_done_.notify_all();
    }
}

// The read and its after step; a throw from either fails this read (with its text) instead of ending the process.
FileReads::Done FileReads::finish_job(const Job& job) {
    try {
        Done d = read_job(job);
        if (d.ok && job.after && !job.after(job.dst, job.n, &d.why)) d.ok = false;
        return d;
    } catch (const std::exception& e) {
        return Done{false, std::string("file read step threw: ") + e.what()};
    }
}

FileReads::Done FileReads::read_job(const Job& job) {
    const File* f = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (job.id >= 0 && static_cast<size_t>(job.id) < files_.size()) f = files_[static_cast<size_t>(job.id)].get();
    }
    if (f == nullptr) return Done{false, "file read of an unknown file id " + std::to_string(job.id)};
    if (job.n > job.cap) return Done{false, "file read of " + std::to_string(job.n) + " bytes into a buffer of " +
                                                std::to_string(job.cap) + " (" + f->path + ")"};
    const bool aligned = job.off % kAlign == 0u && reinterpret_cast<uintptr_t>(job.dst) % kAlign == 0u &&
                         align_up(job.n, kAlign) <= job.cap;
    if (aligned && !f->mostly_resident(job.off, job.n) && read_direct(*f, job)) {
        std::lock_guard<std::mutex> lk(mu_);
        counts_.direct_bytes += job.n;
        ++counts_.reads;
        return Done{true, {}};
    }
    if (!pread_all(f->fd, job.dst, job.n, job.off)) {
        return Done{false, "short read of " + f->path + " at byte " + std::to_string(job.off) + " (" +
                               std::to_string(job.n) + " bytes asked)"};
    }
    std::lock_guard<std::mutex> lk(mu_);
    counts_.cached_bytes += job.n;
    ++counts_.reads;
    return Done{true, {}};
}

// The whole range by O_DIRECT (length rounded up to 4 KiB; the file's end may cut the last block short). False lets
// the caller read it buffered instead: a refused or short direct read leaves no partial result anyone uses.
bool FileReads::read_direct(const File& f, const Job& job) {
    if (f.direct < 0) return false;
    uint64_t got = 0u;
    (void)pread_all(f.direct, job.dst, align_up(job.n, kAlign), job.off, &got);
    return got >= job.n;
}

} // namespace banz::core
