// Top-k scan of the drafter's logits on several threads of the rank (switch read_switches.hpp team, default 1 = off).
//
// The drafter's logits come back as one FP32 row of the vocab shard per drafted token and card. One thread scans a
// 129 KB row in about 15 us, so 8 users (40 rows) cost 0.6 ms a turn. With the switch at 2 to 8 the rank thread streams
// the rows from the card and that many threads in all (the rank thread is one of them) scan each row as soon as it has
// landed.
//   - No new threads: the workers are the rank's MME attention build pool, idle between two steps.
//   - One row is scanned by one thread with the function used today, so a row's candidates and ties do not change.
//   - Reads under kMinRows rows (up to 3 users) keep today's path.
#pragma once

#include "banz/core/sampling/read_switches.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace banz::core::topk_team {

inline constexpr uint32_t kMinRows    = 20u;               // fewer rows are not worth a wake-up
inline constexpr uint32_t kMaxThreads = 8u;
inline constexpr uint64_t kChunkBytes = 1024ULL * 1024ULL; // from 1 MiB on the card picks its throughput mode

// The switch: 2 to 8 are threads in all, everything else (unset, text, 0, 1, 9 and up) is 1, today's path.
inline uint32_t parse_threads(const char* text) noexcept {
    if (text == nullptr || text[0] == '\0') return 1u;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || n < 2ul || n > kMaxThreads) return 1u;
    return static_cast<uint32_t>(n);
}

inline uint32_t configured_threads() noexcept {
    static const uint32_t threads = parse_threads(std::getenv(logits_read_switches().team_threads));
    return threads;
}

// The rank's existing worker pool, or nullptr (a rank without MME attention, or before its set-up).
template <typename RankT>
inline auto* pool_of(RankT& r) noexcept {
    return r.mme_attn.build_pool.get();
}

// Rows that land in order and are each handed to one thread.
class RowFeed {
public:
    explicit RowFeed(uint32_t rows) noexcept : rows_(rows) {}

    void land(uint32_t rows) noexcept { landed_.store(rows, std::memory_order_release); }
    void stop() noexcept { stopped_.store(true, std::memory_order_release); }

    // The next row, waiting until it has landed; false when none is left or the read failed.
    bool take(uint32_t& row) noexcept {
        row = next_.fetch_add(1u, std::memory_order_relaxed);
        if (row >= rows_) return false;
        while (landed_.load(std::memory_order_acquire) <= row) {
            if (stopped_.load(std::memory_order_acquire)) return false;
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
        return true;
    }

private:
    const uint32_t        rows_;
    std::atomic<uint32_t> next_{0u};
    std::atomic<uint32_t> landed_{0u};
    std::atomic<bool>     stopped_{false};
};

struct RowStream {
    uint64_t dst_dev_va = 0ULL; // host buffer, as the card sees it
    uint64_t src_va     = 0ULL; // first row on the card
    uint64_t row_bytes  = 0ULL;
    uint32_t rows       = 0u;

    uint32_t chunk_rows() const noexcept {
        return static_cast<uint32_t>(std::max<uint64_t>(1ULL, (kChunkBytes + row_bytes - 1ULL) / row_bytes));
    }
};

// Copies the rows with two transfers in flight and lands them one chunk after the other. Rank thread only. No transfer
// is in flight any more when it returns, also after an error.
template <typename DevT>
inline bool stream_rows(DevT& dev, const RowStream& s, RowFeed& feed, std::string& err) {
    constexpr double        kTimeoutMs = 5000.0;
    const uint32_t          step       = s.chunk_rows();
    const uint32_t          chunks     = (s.rows + step - 1u) / step;
    std::array<uint64_t, 2> target{};
    const auto submit = [&](uint32_t c) {
        const uint64_t off  = uint64_t(c) * step * s.row_bytes;
        const uint32_t rows = std::min(step, s.rows - c * step);
        return dev.submit_pdma_async(::ge::kPdmaDev2Host, s.dst_dev_va + off, s.src_va + off, rows * s.row_bytes,
                                     &target[c % 2u], &err);
    };
    const auto wait = [&](uint32_t c, std::string& e) {
        return dev.wait_pdma_cg(::ge::kPdmaDev2Host, target[c % 2u], kTimeoutMs, &e);
    };
    bool ok = submit(0u);
    for (uint32_t c = 0u; ok && c < chunks; ++c) {
        const bool more      = c + 1u < chunks;
        const bool submitted = !more || submit(c + 1u);
        std::string wait_err;
        const bool landed = wait(c, wait_err);
        if (landed) feed.land(std::min(s.rows, (c + 1u) * step));
        ok = submitted && landed;
        if (ok) continue;
        if (submitted) err = wait_err;
        std::string drain_err;
        if (more && submitted) (void)wait(c + 1u, drain_err);
    }
    if (!ok) feed.stop();
    return ok;
}

// Streams the rows and calls scan(row) once for each, on up to `threads` threads of the rank. The card takes calls only
// from the thread that opened it: where the pool runs share 0 on the calling thread (pool.share0_on_caller()) that share
// streams while the others scan; elsewhere (the core WorkerPool may run any share on a worker) the calling thread
// streams every row first and the shares only scan.
template <typename PoolT, typename DevT, typename ScanFn>
inline bool scan_rows(PoolT& pool, uint32_t threads, DevT& dev, const RowStream& s, const ScanFn& scan,
                      std::string& err) {
    RowFeed    feed(s.rows);
    const bool overlap = pool.share0_on_caller();
    bool       ok      = overlap || stream_rows(dev, s, feed, err);  // a failed stream stops the feed
    pool.run(threads, threads, [&](uint32_t thread, uint32_t, uint32_t) {
        if (overlap && thread == 0u) ok = stream_rows(dev, s, feed, err);
        uint32_t row = 0u;
        while (feed.take(row)) scan(row);
    });
    return ok;
}

} // namespace banz::core::topk_team
