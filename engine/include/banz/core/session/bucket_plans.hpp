// SPDX-License-Identifier: Apache-2.0
// The padded row buckets a rank plans: the launch sizes of the environment, a bucket's plan made on first use or all of
// them at boot, largest first, their tables and kernels warmed. No model: `R` is the caller's rank (chat_memory.hpp),
// its switches are R::kRows, and it says by functions found beside its own type
//   options(r, sram, rows)          its driver's options for a plan of `rows` launch rows
//   serving_path(r)                 the fast path every plan takes
//   shares_arena(r)                 one arena for every bucket
//   bucket_note(r, options)         what the plan's line adds (experts, or nothing)
//   named_rows(r)                   the buckets its list allows, empty: all
//   tight_rows(r)                   optional: the finer list of BANZ_CORE_TIGHT_STEP_BUCKETS=1, every size of named_rows in it
//   warm_rank(r, top)               kernels loaded once before any plan runs
//   warm_bucket(r, rows, driver, arena)  one bucket's templates and plans
//   plans_ok(r, err), buckets_planned(r) its last checks and what follows a finished plan
#pragma once

#include "banz/core/async_host_pipe.hpp"
#include "banz/core/host_pages.hpp"
#include "banz/core/serve/solo_piece.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/row_inputs.hpp"
#include "banz/core/session/step_tables.hpp"
#include "banz/core/tight_step_buckets.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The names of a runner's launch size switches: its largest bucket and its bucket list.
struct RowSwitches {
    const char* top;
    const char* list;
};

// A launch size of the environment: the switch's name, the size when it is not set and what set that size.
struct RowSetting {
    const char* name;
    uint32_t    unset;
    std::string why;
    uint32_t    cap;
};

// A whole row count from 1, capped; false naming the switch for 0 or anything else.
inline bool rows_from_env(const RowSetting& s, uint32_t& out, std::string& err) {
    out             = s.unset;
    const char* raw = std::getenv(s.name);
    if (raw == nullptr) return true;
    const bool               digits = raw[0] != '\0' && std::strspn(raw, "0123456789") == std::strlen(raw);
    const unsigned long long rows   = digits ? std::strtoull(raw, nullptr, 10) : 0u;  // saturates, then caps
    if (rows == 0u) {
        return (err = std::string(s.name) + "=" + raw + " is not a whole row count from 1 (unset it for " +
                      std::to_string(s.unset) + s.why + ")",
                false);
    }
    out = static_cast<uint32_t>(std::min<unsigned long long>(rows, s.cap));
    return true;
}

// The row buckets the runner's list names, else every padded row bucket.
inline std::span<const uint32_t> row_buckets(const std::vector<uint32_t>& named) {
    return named.empty() ? std::span<const uint32_t>(banz::kPaddedRowBuckets) : std::span<const uint32_t>(named);
}

// Whether the rank's launches take the finer sizes: the switch is on and the rank gives a list (tight_rows).
template <class R>
inline bool tight_launches(const R& r) {
    if constexpr (requires { tight_rows(r); }) return tight::on();
    return false;
}

// The sizes a launch of the rank may take, rising: its named buckets, or its finer list.
template <class R>
inline std::span<const uint32_t> launch_sizes(const R& r) {
    if constexpr (requires { tight_rows(r); }) {
        if (tight::on()) return tight_rows(r);
    }
    return row_buckets(named_rows(r));
}

template <class R>
using Bucket = typename decltype(std::declval<R&>().buckets)::mapped_type::element_type;

// A session failure on stderr as an [ERROR] line naming the rank, so a runner that exits on it leaves the reason in
// its log.
template <class R>
inline void log_error(const R& r, const std::string& what, const std::string& err) {
    pipe::drain_log();
    std::fprintf(stderr, "[ERROR] rank %u %s: %s\n", r.rank, what.c_str(), err.c_str());
    std::fflush(stderr);
}

// BANZ_CORE_SOLO_PIECE (banz/core/serve/solo_piece.hpp): a lone reader's pieces of that many rows, so a slot's launch
// holds them (chunk), and its window rings and compressor tails grow with it for every slot; the shared piece (piece)
// stays the prefill chunk. Refused, naming what to set: a bad value, rows that are no row bucket of their own, above
// the largest bucket or outside the runner's bucket list.
template <class R>
inline bool solo_piece_shape(R& r, std::string& err) {
    uint32_t rows = 0u;
    if (!serve::solo_piece::rows_of(std::getenv(serve::solo_piece::kEnvSwitch), rows, err)) {
        return false;
    }
    if (rows <= r.piece) return true;
    const std::string name = std::string(serve::solo_piece::kEnvSwitch) + "=" + std::to_string(rows);
    const auto&       allowed = named_rows(r);
    if (bucket_at_most(rows) != rows) return (err = name + " is no padded row bucket (use 4096)", false);
    if (rows > r.max_bucket) {
        return (err = name + " needs " + R::kRows.top + " of at least " + std::to_string(rows) + " (now " +
                      std::to_string(r.max_bucket) + ")",
                false);
    }
    if (!allowed.empty() && std::find(allowed.begin(), allowed.end(), rows) == allowed.end()) {
        return (err = name + " needs " + std::to_string(rows) + " in " + R::kRows.list, false);
    }
    r.chunk = rows;
    std::printf("[INFO] rank %u solo pieces of %u rows (%u row shared pieces)\n", r.rank, r.chunk, r.piece);
    return true;
}

// A new bucket plan of `rows` launch rows on the rank's card: its driver compiled like the rank's, the rank's kernels,
// its views, the step planned over the rank's weights, MME templates, the serving fast path, then its arena.
template <class R>
inline std::unique_ptr<Bucket<R>> make_bucket(R& r, uint32_t rows, std::string& err) {
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value() || !win->valid()) return (err = "the card reports no SRAM window", nullptr);
    const auto              o    = options(r, *win, rows);
    auto                    b    = std::make_unique<Bucket<R>>();
    const TakeFn take = [&r, &err](uint64_t bytes) { return put_new(r.card, Bytes(size_t(bytes), 0u), err); };
    const bool   ok   = b->driver.compile(o, &err) && b->driver.share_kernels(r.driver, &err) &&
                    bucket_views(r.views, r.list_slice, rows, take, R::kChat.meta_bytes, *b, err) &&
                    b->driver.plan(r.addrs, external_views(b->views), &err) && b->driver.cache_mme(&err) &&
                    b->driver.enable_fast_path(serving_path(r), &err);
    if (!ok) return (err = std::to_string(rows) + " row bucket: " + err, nullptr);
    const uint64_t need_arena = b->driver.activation_plan().arena_bytes;
    const bool     share_arena_on = shares_arena(r);
    if (share_arena_on && r.shared_bucket_arena != 0u && need_arena <= r.shared_bucket_arena_size) {
        b->arena = r.shared_bucket_arena;
    } else {
        b->arena = r.card.alloc(need_arena, err);
        if (b->arena == 0u) return (err = std::to_string(rows) + " row bucket arena: " + err, nullptr);
        if (share_arena_on && need_arena > r.shared_bucket_arena_size) {
            r.shared_bucket_arena      = b->arena;
            r.shared_bucket_arena_size = need_arena;
        }
    }
    if (b->slab != nullptr && b->slab->mapped_size() > 0u) {
        std::string merr;
        b->slab_dev_va = r.card.dev().map_host(b->slab->data(), b->slab->mapped_size(), &merr);
        if (b->spare != nullptr) b->spare_dev_va = r.card.dev().map_host(b->spare->data(), b->spare->mapped_size(), &merr);
    }
    std::printf("[INFO] rank %u planned the %u row bucket: %zu records, arena %llu B%s\n", r.rank, rows,
                b->driver.trace().ops.size(), static_cast<unsigned long long>(b->driver.activation_plan().arena_bytes),
                bucket_note(r, o));
    return b;
}

// The rank's plan of padded row bucket `rows`, made on first use; nullptr with the reason on failure (a bucket past
// the rank's max_bucket is refused, naming the switch).
template <class R>
inline Bucket<R>* bucket_of(R& r, uint32_t rows, std::string& err) {
    const auto it = r.buckets.find(rows);
    if (it != r.buckets.end()) return it->second.get();
    if (rows > r.max_bucket) {
        return (err = "a " + std::to_string(rows) + " row bucket is past " + R::kRows.top + "'s " +
                      std::to_string(r.max_bucket) + " rows",
                nullptr);
    }
    std::unique_ptr<Bucket<R>> b = make_bucket(r, rows, err);
    return b == nullptr ? nullptr : (r.buckets[rows] = std::move(b)).get();
}

// The largest bucket plan_buckets plans for `max_rows` decode rows: the one holding launch_rows_max, at most
// `max_bucket` (more decode rows than it run in several launches).
inline uint32_t top_bucket(std::span<const uint32_t> all, uint32_t max_rows, uint32_t chunk, uint32_t max_bucket) {
    return bucket_for(all, std::min(launch_rows_max(max_rows, chunk), max_bucket), 0u, max_bucket);
}


template <class R>
inline bool warm_bucket_tables(R& r, std::string& err);

// Every padded row bucket above 1 up to top_bucket (decode rows and prefill chunks), planned now: the serving hook
// calls it after setup and before the rank reports its free HBM, so no bucket compiles or takes card memory mid
// request. A failure is logged as an [ERROR] line.
template <class R>
inline bool plan_buckets(R& r, uint32_t max_rows, std::string& err) {
    const auto& allowed = named_rows(r);
    uint32_t top = top_bucket(row_buckets(allowed), max_rows, r.chunk, r.max_bucket);
    if (!allowed.empty()) {
        for (const uint32_t ab : allowed) {
            if (ab <= r.max_bucket && ab > top) top = ab;
        }
    }
    bool ok = top > 0u || (err = std::to_string(max_rows) + " rows fit no padded row bucket", false);
    // Plan largest bucket first so smaller buckets alias its transient activation arena (zero concurrent overlap).
    const std::span<const uint32_t> sizes = launch_sizes(r);
    for (auto rit = sizes.rbegin(); rit != sizes.rend(); ++rit) {
        const uint32_t rows = *rit;
        if (ok && rows > 1u && rows <= top) ok = bucket_of(r, rows, err) != nullptr;
    }
    if (ok) {
        const auto t_pw = std::chrono::steady_clock::now();
        warm_rank(r, top);
        prewarm_feed(r, top);
        size_t warmed_plans = 1u;
        warm_bucket(r, 1u, r.driver, r.arena);
        for (const uint32_t rows : sizes) {
            const auto it = r.buckets.find(rows);
            if (it == r.buckets.end() || it->second == nullptr) continue;
            warm_bucket(r, rows, it->second->driver, it->second->arena);
            ++warmed_plans;
        }
        ok = plans_ok(r, err);
        if (ok && host_tables_warm()) ok = warm_bucket_tables(r, err);
        if (r.rank == 0u) {
            const double pw_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pw).count();
            std::fprintf(stderr,
                         "[INFO] rank 0 prewarm_bucket_plans: %zu buckets (1..%u) templates/plans ready in %.1f ms\n",
                         warmed_plans, top, pw_ms);
        }
    }
    buckets_planned(r);
    if (!ok) log_error(r, "row bucket plans up to " + std::to_string(top) + " rows", err);
    return ok;
}

// BANZ_HOST_TABLES_WARM: every planned bucket's batch tables set up before the server says ready (host pages touched
// and pinned, card tables written with padding rows), so no serving launch sets up table memory for the first time.
template <class R>
inline bool warm_bucket_tables(R& r, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    size_t     n  = 0u;
    for (auto& [rows, b] : r.buckets) {
        if (b == nullptr || rows <= 1u) continue;
        if (!point_batch_tables(r, *b, std::vector<int32_t>(rows, -1), err)) return false;
        ++n;
    }
    if (r.rank == 0u) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[INFO] rank 0 host tables: %zu buckets ready in %.1f ms; %s\n", n, ms,
                     host_pages_line().c_str());
    }
    return true;
}

}  // namespace banz::core::session
