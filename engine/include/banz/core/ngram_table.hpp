#pragma once
// The n-gram host table, one form for every model that has one: the table file mapped read only and shared, its warm
// into the page cache, the n-gram hash (per n-gram size the XOR of id x multiplier over its ids, floor modulo one
// prime per head plus that head's row offset) and the row walk with prefetch. A model brings only its numbers (ids
// per n-gram, heads, the id that ends a look-back and the id hashed in its place), its row layout and its own row
// decode (number format, row width).
//
// Memory: the map is the page cache's copy, the one host RAM copy; another process that maps or locks the same file
// (a holder) shares those pages. Nothing here copies or writes them, and only HostTableMap::lock locks them.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace banz::core::ngram {

inline constexpr uint32_t kMaxIds        = 8u;            // ids of the longest n-gram, the position's own included
inline constexpr size_t   kPerThread     = 16u;           // positions a walk thread takes at least
inline constexpr size_t   kPrefetchRows  = 24u;           // rows the walk prefetches ahead of the one it decodes
inline constexpr size_t   kWarmSpan      = 1ull << 30u;   // warm hands out 1 GiB spans
inline constexpr uint64_t kLockSpan      = 2ull << 20u;   // lock pins 2 MiB at a time
inline constexpr int      kPopulateRead  = 22;            // MADV_POPULATE_READ (Linux 5.14), absent from older headers

// fn(begin, end) over [0, n) on up to `threads` threads of `per_thread` items at least; fewer than `min_items` items
// run on the calling thread. A thread that cannot start runs its range on the calling thread.
template <typename Fn>
void for_chunks(size_t n, uint32_t threads, Fn fn, size_t min_items, size_t per_thread = kPerThread) {
    const size_t each    = std::max<size_t>(per_thread, 1u);
    const size_t workers = (threads > 1u && n >= min_items) ? std::min<size_t>(threads, (n + each - 1u) / each) : 1u;
    if (workers <= 1u) return fn(size_t(0), n);
    std::vector<std::thread> pool;
    pool.reserve(workers);
    const size_t step = (n + workers - 1u) / workers;
    for (size_t b = 0; b < n; b += step) {
        const size_t e = std::min(n, b + step);
        try {
            pool.emplace_back(fn, b, e);
        } catch (const std::system_error&) {
            fn(b, e);
        }
    }
    for (auto& th : pool) th.join();
}

// The host's free memory with the page cache it can give back (MemAvailable); 0 when it cannot be read.
inline uint64_t free_memory_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string   key, unit;
    uint64_t      kib = 0u;
    while (in >> key >> kib >> unit) {
        if (key == "MemAvailable:") return kib * 1024u;
    }
    return 0u;
}

// A setting's text for how a table stays in host memory: `lock` true for mlock and lock, false for the words that ask
// for the warm alone (none, off, 0, false, prewarm, warm, and keeper or attach: a holder's pages are in the page cache
// already, the warm only maps them). False: another word, `lock` false.
inline bool hold_mode(const char* text, bool& lock) noexcept {
    const std::string_view v = text == nullptr ? "" : text;
    lock                     = v == "mlock" || v == "lock";
    if (lock) return true;
    for (const std::string_view w : {"", "0", "off", "false", "none", "warm", "prewarm", "keeper", "attach"}) {
        if (v == w) return true;
    }
    return false;
}

enum class MapFault : uint8_t { none, already_open, missing, short_file, map_failed };

// A host table file mapped read only and shared. Rows are read in place, never copied whole.
class HostTableMap {
public:
    HostTableMap() = default;
    ~HostTableMap() { close(); }
    HostTableMap(const HostTableMap&)            = delete;
    HostTableMap& operator=(const HostTableMap&) = delete;

    // Maps `path` (PROT_READ, MAP_SHARED; MAP_PRIVATE only where a file system refuses shared maps, still no copy as
    // nothing writes) and marks it MADV_RANDOM (rows are small: no readahead). Refuses a missing file and one shorter
    // than `min_bytes` (at least 1).
    MapFault open(const std::string& path, uint64_t min_bytes) {
        if (base_ != nullptr) return MapFault::already_open;
        const int   fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0) {
            if (fd >= 0) ::close(fd);
            return MapFault::missing;
        }
        if (st.st_size <= 0 || uint64_t(st.st_size) < std::max<uint64_t>(min_bytes, 1u)) {
            ::close(fd);
            return MapFault::short_file;
        }
        void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return MapFault::map_failed;
        madvise(p, size_t(st.st_size), MADV_RANDOM);
        base_ = static_cast<const uint8_t*>(p);
        size_ = uint64_t(st.st_size);
        return MapFault::none;
    }

    // Reads every page into the page cache and this map's page tables over `threads` threads (1 GiB spans,
    // MADV_POPULATE_READ, else one read a page; readahead on during a span, MADV_RANDOM again after). False when not
    // open.
    bool warm(uint32_t threads) const {
        if (base_ == nullptr) return false;
        warm_spans(std::max(1u, threads));
        return true;
    }

    // Locks the map's pages in host memory, 2 MiB at a time while `free_bytes()` less `reserve` holds the next piece and
    // the process may lock it (RLIMIT_MEMLOCK); after a warm it reads nothing. The bytes locked; close lets go of them.
    template <typename FreeBytes>
    uint64_t lock(uint64_t reserve, FreeBytes&& free_bytes) const {
        uint64_t done = 0u;
        while (base_ != nullptr && done < size_) {
            const uint64_t n = std::min(kLockSpan, size_ - done), have = free_bytes();
            if (have < reserve || have - reserve < n || ::mlock(base_ + done, size_t(n)) != 0) break;
            done += n;
        }
        return done;
    }

    // The same warm on a background thread; open returns at once. stop_warm (and close) end it at the next span.
    void start_warm(uint32_t threads) {
        if (base_ == nullptr || warm_thr_.joinable()) return;
        stop_.store(false, std::memory_order_release);
        done_.store(false, std::memory_order_release);
        warm_thr_ = std::thread([this, threads] {
            warm_spans(std::max(1u, threads));
            done_.store(!stop_.load(std::memory_order_acquire), std::memory_order_release);
        });
    }
    void wait_warm() noexcept {
        if (warm_thr_.joinable()) warm_thr_.join();
    }
    bool warm_done() const noexcept { return done_.load(std::memory_order_acquire); }

    // Transparent huge pages for the map where the kernel offers them for file pages.
    void hint_huge() const noexcept {
#if defined(MADV_HUGEPAGE)
        if (base_ != nullptr) madvise(const_cast<uint8_t*>(base_), size_t(size_), MADV_HUGEPAGE);
#endif
    }

    void close() noexcept {
        stop_.store(true, std::memory_order_release);
        wait_warm();
        if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), size_t(size_));
        base_ = nullptr;
        size_ = 0u;
        done_.store(false, std::memory_order_release);
    }

    bool           is_open() const noexcept { return base_ != nullptr; }
    const uint8_t* data() const noexcept { return base_; }
    uint64_t       size() const noexcept { return size_; }
    const uint8_t* slice(uint64_t off, uint64_t len) const noexcept {
        if (base_ == nullptr || off > size_ || len > size_ - off) return nullptr;
        return base_ + off;
    }

private:
    void warm_spans(uint32_t threads) const noexcept {
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        const size_t n    = size_t((size_ + kWarmSpan - 1u) / kWarmSpan);
        for_chunks(n, threads, [&](size_t b, size_t e) {
            for (size_t c = b; c < e && !stop_.load(std::memory_order_acquire); ++c) {
                warm_span(base_ + c * kWarmSpan, std::min<size_t>(kWarmSpan, size_t(size_) - c * kWarmSpan), page);
            }
        }, 1u, 1u);
    }
    static void warm_span(const uint8_t* p, size_t bytes, size_t page) noexcept {
        void* a = const_cast<uint8_t*>(p);
        madvise(a, bytes, MADV_SEQUENTIAL);
        if (madvise(a, bytes, kPopulateRead) != 0) {
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < bytes; off += page) sink = sink + p[off];
        }
        madvise(a, bytes, MADV_RANDOM);
    }

    const uint8_t*    base_ = nullptr;
    uint64_t          size_ = 0u;
    std::thread       warm_thr_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> done_{false};
};

// Where rows sit in the file: row r of a shard of `rows_per_shard` rows (0: one shard) at
// base + (r / rows_per_shard) x shard_stride + (r % rows_per_shard) x row_bytes.
struct RowLayout {
    uint64_t base           = 0u;
    uint64_t row_bytes      = 0u;
    uint64_t rows_per_shard = 0u;
    uint64_t shard_stride   = 0u;
};

// The byte offset just past row `row`; false when it does not fit in 64 bits or the row has no bytes.
inline bool row_end(const RowLayout& l, uint64_t row, uint64_t& end) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (l.row_bytes == 0u) return false;
    const uint64_t shard = l.rows_per_shard == 0u ? 0u : row / l.rows_per_shard;
    const uint64_t in    = l.rows_per_shard == 0u ? row : row % l.rows_per_shard;
    if (shard != 0u && l.shard_stride > (kMax - l.base) / shard) return false;
    const uint64_t start = l.base + shard * l.shard_stride;
    if (in >= (kMax - start) / l.row_bytes) return false;
    end = start + (in + 1u) * l.row_bytes;
    return true;
}

// Row `row` in the map, nullptr when any byte of it lies outside the file (or the map is not open).
inline const uint8_t* row_ptr(const HostTableMap& m, const RowLayout& l, uint64_t row) noexcept {
    uint64_t end = 0u;
    if (!row_end(l, row, end) || end > m.size()) return nullptr;
    return m.data() + (end - l.row_bytes);
}

// The hash's numbers: `ids` of the longest n-gram (2..kMaxIds; n-gram sizes 2..ids), `heads` per size (a position
// has (ids - 1) x heads rows, column size x heads + head), the id that ends a look-back and the id hashed in place of
// a stopped or missing one; `stop_self`: the position's own id can stop (and be replaced) too.
struct NgramRule {
    uint32_t ids       = 0u;
    uint32_t heads     = 0u;
    int64_t  stop      = 0;
    int64_t  fill      = 0;
    bool     stop_self = false;
    constexpr uint32_t cols() const noexcept { return ids > 1u ? (ids - 1u) * heads : 0u; }
};

// One layer's numbers: mult[ids], primes[cols], offsets[cols].
struct NgramLayer {
    const int64_t* mult    = nullptr;
    const int64_t* primes  = nullptr;
    const int64_t* offsets = nullptr;
};

// The ids one position hashes (tok[ids]): window[0] its own id, window[k] the id k positions back, `have` how many
// ids precede it (window[k] for k > have is missing and not read). From the first stop or missing id on, `fill`.
inline void ngram_ids(const NgramRule& r, const int64_t* window, uint64_t have, uint64_t* tok) noexcept {
    bool blocked = false;
    for (uint32_t k = 0; k < r.ids && k < kMaxIds; ++k) {
        if (k > 0u || r.stop_self) blocked = blocked || have < k || window[k] == r.stop;
        tok[k] = static_cast<uint64_t>(blocked ? r.fill : window[k]);
    }
}

// Python style a mod m in [0, m) for m > 0 (0 for m <= 0), with no signed overflow.
inline uint64_t floor_mod(int64_t a, int64_t m) noexcept {
    if (m <= 0) return 0u;
    const uint64_t mu = static_cast<uint64_t>(m);
    if (a >= 0) return static_cast<uint64_t>(a) % mu;
    const uint64_t rem = (0u - static_cast<uint64_t>(a)) % mu;
    return rem == 0u ? 0u : mu - rem;
}

// One position's rows in one layer: out[(k - 1) x heads + h] = floor_mod(mix_k, primes[..]) + offsets[..], mix_k the
// XOR of tok[i] x mult[i] over i <= k (64 bit wrapping products).
inline void ngram_rows(const NgramRule& r, const NgramLayer& l, const uint64_t* tok, int64_t* out) noexcept {
    uint64_t mix = tok[0] * static_cast<uint64_t>(l.mult[0]);
    for (uint32_t i = 1; i < r.ids && i < kMaxIds; ++i) {
        mix ^= tok[i] * static_cast<uint64_t>(l.mult[i]);
        for (uint32_t h = 0; h < r.heads; ++h) {
            const uint32_t j = (i - 1u) * r.heads + h;
            out[j]           = static_cast<int64_t>(floor_mod(static_cast<int64_t>(mix), l.primes[j]) +
                                                    static_cast<uint64_t>(l.offsets[j]));
        }
    }
}

inline void prefetch_row(const uint8_t* p, uint64_t bytes) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (p == nullptr) return;
    for (uint64_t off = 0; off < bytes; off += 64u) __builtin_prefetch(p + off, 0, 0);
#else
    (void)p;
    (void)bytes;
#endif
}

// One thread's walk over `count` positions: rows[pos x stride + col] for col < cols, each handed to
// decode(src, pos, col) with src its bytes in the map (nullptr when the row lies outside the file); the row
// kPrefetchRows ahead is prefetched whole.
template <typename Decode>
void walk_rows(const HostTableMap& m, const RowLayout& l, const int64_t* rows, size_t stride, uint32_t cols,
               size_t count, Decode&& decode) {
    const size_t total = count * size_t(cols);
    auto         at    = [&](size_t idx) {
        return row_ptr(m, l, static_cast<uint64_t>(rows[(idx / cols) * stride + idx % cols]));
    };
    for (size_t idx = 0; idx < total; ++idx) {
        if (idx + kPrefetchRows < total) prefetch_row(at(idx + kPrefetchRows), l.row_bytes);
        decode(at(idx), idx / cols, static_cast<uint32_t>(idx % cols));
    }
}

}  // namespace banz::core::ngram
