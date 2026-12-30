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
//   check_most_rows(r)              optional: the largest bucket a block drafter's check runs at (hbm_slab), 0: none
//   warm_rank(r, top)               kernels loaded once before any plan runs
//   warm_bucket(r, rows, driver, arena)  one bucket's templates and plans
//   plans_ok(r, err), buckets_planned(r) its last checks and what follows a finished plan
// It also keeps the card's chain slab by launch size (hbm_slab, below): bucket_of says which bucket runs.
#pragma once

#include "banz/chain_slab_allocator.hpp"
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/host_pages.hpp"
#include "banz/core/serve/solo_piece.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/row_inputs.hpp"
#include "banz/core/session/step_tables.hpp"
#include "banz/core/tight_step_buckets.hpp"

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Who holds a card's chain slab (the part of hbm_shared set aside for chain images), by launch size, and who gives room
// back when it is full. A bucket of up to kHotMostRows rows is hot: writing steps run at it, and its images are never
// let go here. A larger one is cold (prompt pieces). An image whose queue the card writes itself is `card_only`: host
// memory is forbidden for it. Every other image may go to host_shared.
//   card_only       always: when it finds no room, cold buckets let go of their chains, the one used longest ago first,
//                   and it is tried again after each; only then is it refused.
//   the other ones  under BANZ_CORE_TIGHT_STEP_BUCKETS=1 (`pinning`): a hot launch's image gets room the same way, a
//                   cold launch's takes free room only. Marks keep the slab from filling up: cold images leave a fifth
//                   of it free and hot ones a tenth, so card_only images fit without letting go of a bucket each time.
// A block drafter's check runs several rows a chat, so with many chats a writing step is larger than kHotMostRows. The
// buckets above it up to the rank's check_most_rows are check buckets: their images get room as hot ones do, but they do
// not all fit beside the hot ones, so after the cold buckets they let go too, the one used longest ago first. For another
// check's image only one that sat out kCheckIdle launches does: two sizes in turns would else make their chains anew
// every step, which costs more than reading them from host memory.
// The books are kept with the switch off too: they are the numbers of the [STATS] hbm_shared line.
namespace banz::core::hbm_slab {

using Slab  = ::ge::ChainSlabAllocator;
using Block = ::ge::ChainSlabAllocator::Block;

inline constexpr uint32_t kHotMostRows = 48u;
inline constexpr uint64_t kColdLeaves  = 5u;   // cold images leave slab / 5 free
inline constexpr uint64_t kHotLeaves   = 10u;  // hot and check ones, and card_only images while a bucket can let go
inline constexpr uint64_t kCheckIdle   = 256u;

inline constexpr bool is_hot(uint32_t rows) noexcept { return rows <= kHotMostRows; }

struct Want {
    uint64_t bytes     = 0u;
    bool     card_only = false;
};

struct Stats {
    uint64_t slab_bytes    = 0u;
    uint64_t pinned_bytes  = 0u;  // images of hot buckets, and of launches that named no bucket
    uint64_t cold_bytes    = 0u;
    uint64_t check_bytes   = 0u;  // images of check buckets
    uint32_t check_most    = 0u;  // the largest check bucket, 0: no block drafter
    uint64_t free_bytes    = 0u;
    uint64_t peak_bytes    = 0u;  // the most ever in use
    uint64_t evictions     = 0u;  // times a cold or check bucket let go of its chains for another image
    uint64_t evicted_bytes = 0u;
    uint64_t rescued       = 0u;  // card_only images that fit only after an eviction
    uint64_t forbidden_host_spill_attempts = 0u;  // card_only images refused: only host memory had room left
    uint64_t host_spills      = 0u;  // other images that went to host_shared
    uint64_t host_spill_bytes = 0u;
};

// One card's books. Images are staged and launches run on the card's own thread; chains may come back from any.
class Book {
public:
    // Lets go of what bucket `rows` of `rank` keeps prepared; false when it may not (its step runs) or has no plan.
    using LetGo = bool (*)(void* rank, uint32_t rows);

    // A launch of `rows` rows of `rank` starts: images staged from now on are that bucket's. `check_most`: the rank's
    // largest check bucket, 0 without a block drafter.
    void enter(void* rank, LetGo let_go, uint32_t rows, uint32_t check_most = 0u) {
        const std::lock_guard<std::mutex> lock(mu_);
        rank_       = rank;
        let_go_     = let_go;
        rows_       = rows;
        check_most_ = check_most;
        use_.used(rows);
        ran_at_[rows] = ++launches_;
    }
    // The launch is over: images staged before the next one (a block drafter's own) are no bucket's and stay as hot ones do.
    void leave() {
        const std::lock_guard<std::mutex> lock(mu_);
        rows_ = 0u;
    }
    // Whether the running launch writes for chats: a hot bucket's, a check's, or none runs.
    bool writing_launch() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return is_hot(rows_) || is_check(rows_);
    }
    void took(const Block& b) {
        const std::lock_guard<std::mutex> lock(mu_);
        held_[key(b)] = Held{rows_, b.bytes};
        by_rows_[rows_] += b.bytes;
        used_ += b.bytes;
        st_.peak_bytes = std::max(st_.peak_bytes, used_);
    }
    void gave(const Block& b) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = held_.find(key(b));
        if (it == held_.end()) return;
        by_rows_[it->second.rows] -= it->second.bytes;
        used_ -= it->second.bytes;
        held_.erase(it);
    }
    // The cold bucket with images in the slab used longest ago, not the running one nor one of `asked`; 0: none.
    uint32_t oldest_cold(std::span<const uint32_t> asked) const {
        return oldest(asked, [this](uint32_t k) { return !is_check(k); });
    }
    // The same of the check buckets. For a check's own image that may leave the card (`card_only` false) only one that
    // sat out kCheckIdle launches.
    uint32_t oldest_check(std::span<const uint32_t> asked, bool card_only) const {
        return oldest(asked, [&](uint32_t k) {
            return is_check(k) && (card_only || !is_check(rows_) || launches_ - ran_at_.at(k) >= kCheckIdle);
        });
    }
    // Asks bucket `rows` to let go; true when the slab got room back.
    bool evict(uint32_t rows) {
        std::unique_lock<std::mutex> lock(mu_);
        const LetGo    let_go = let_go_;
        void* const    rank   = rank_;
        const uint64_t before = bytes_of(rows);
        lock.unlock();  // the chains come back through gave()
        if (let_go == nullptr || !let_go(rank, rows)) return false;
        lock.lock();
        const uint64_t freed = before - std::min(before, bytes_of(rows));
        if (freed == 0u) return false;
        ++st_.evictions;
        st_.evicted_bytes += freed;
        return true;
    }
    void note_rescued() { count(st_.rescued, 1u); }
    void note_forbidden() { count(st_.forbidden_host_spill_attempts, 1u); }
    void note_host_spill(uint64_t bytes) {
        count(st_.host_spills, 1u);
        count(st_.host_spill_bytes, bytes);
    }
    Stats stats(const Slab::Stats& slab) const {
        const std::lock_guard<std::mutex> lock(mu_);
        Stats s      = st_;
        s.slab_bytes = slab.slab_bytes;
        s.free_bytes = slab.slab_bytes - std::min(slab.slab_bytes, slab.used_bytes);
        s.check_most = check_most_;
        for (const auto& [rows, bytes] : by_rows_)
            (is_hot(rows) ? s.pinned_bytes : is_check(rows) ? s.check_bytes : s.cold_bytes) += bytes;
        return s;
    }

private:
    struct Held {
        uint32_t rows  = 0u;
        uint64_t bytes = 0u;
    };
    static uint64_t key(const Block& b) noexcept { return (uint64_t(b.slab) << 40u) | b.offset; }  // a slab is < 4 GiB
    uint64_t        bytes_of(uint32_t rows) const {
        const auto it = by_rows_.find(rows);
        return it == by_rows_.end() ? 0u : it->second;
    }
    bool is_check(uint32_t rows) const noexcept { return !is_hot(rows) && rows <= check_most_; }
    template <class May>
    uint32_t oldest(std::span<const uint32_t> asked, const May& may) const {
        const std::lock_guard<std::mutex> lock(mu_);
        if (let_go_ == nullptr) return 0u;
        const uint32_t* const rows = use_.oldest([&](uint32_t k) {
            return is_hot(k) || k == rows_ || bytes_of(k) == 0u ||
                   std::find(asked.begin(), asked.end(), k) != asked.end() || !may(k);
        });
        return rows == nullptr ? 0u : *rows;
    }
    void count(uint64_t& n, uint64_t by) {
        const std::lock_guard<std::mutex> lock(mu_);
        n += by;
    }

    mutable std::mutex                 mu_;
    void*                              rank_   = nullptr;
    LetGo                              let_go_ = nullptr;
    uint32_t                           rows_   = 0u;  // the running launch's bucket, 0 before the first and between two
    uint32_t                           check_most_ = 0u;
    uint64_t                           launches_   = 0u;
    std::map<uint32_t, uint64_t>       ran_at_;  // each bucket's last launch, counted in launches_
    tight::LastUse<uint32_t>           use_;
    std::unordered_map<uint64_t, Held> held_;
    std::map<uint32_t, uint64_t>       by_rows_;
    uint64_t                           used_ = 0u;
    Stats                              st_{};
};

struct Books {
    std::mutex                                   mu;
    std::map<const void*, std::shared_ptr<Book>> of;
};
inline Books& books() {
    static Books* const b = new Books;  // never destroyed: a card may close after the statics are gone
    return *b;
}
// The books of the card at `card`, new ones at its first use.
inline std::shared_ptr<Book> book_of(const void* card) {
    const std::lock_guard<std::mutex> lock(books().mu);
    std::shared_ptr<Book>&            b = books().of[card];
    if (b == nullptr) b = std::make_shared<Book>();
    return b;
}
// The card closes: its slabs and every image in them are gone.
inline void forget(const void* card) noexcept {
    const std::lock_guard<std::mutex> lock(books().mu);
    books().of.erase(card);
}

// The bytes of a slab of `slab` bytes that `want` of a writing or cold launch may fill, itself included.
inline constexpr uint64_t ceiling(uint64_t slab, const Want& want, bool writing, bool pinning) noexcept {
    if (!pinning) return slab;
    return slab - slab / (writing || want.card_only ? kHotLeaves : kColdLeaves);
}

inline Block take(Book& book, Slab& slab, uint64_t bytes, uint64_t up_to) {
    if (slab.stats().used_bytes + Slab::round_up(bytes) > up_to) return Block{};
    const Block b = slab.allocate(bytes);
    if (b.valid()) book.took(b);
    return b;
}

// Room for `want` in the slab by the rules above; an invalid block: none. `finished()` waits until the card ran every
// launch it was given (false: it failed, and nothing is let go): a chain still running must keep its memory.
template <class Finished>
inline Block place(Book& book, Slab& slab, const Want& want, bool pinning, const Finished& finished) {
    const uint64_t whole   = slab.stats().slab_bytes;
    const bool     writing = book.writing_launch();
    const uint64_t up_to   = ceiling(whole, want, writing, pinning);
    Block          b       = take(book, slab, want.bytes, up_to);
    if (b.valid() || whole == 0u || !(want.card_only || (pinning && writing))) return b;
    std::vector<uint32_t> asked;
    const auto            let_go = [&](const auto& next, uint64_t room) {
        for (uint32_t rows = next(); rows != 0u && !b.valid(); rows = next()) {
            if (!finished()) break;
            asked.push_back(rows);
            if (book.evict(rows)) b = take(book, slab, want.bytes, room);
        }
        if (b.valid() && want.card_only) book.note_rescued();
    };
    let_go([&] { return book.oldest_cold(asked); }, up_to);
    // The last tenth is the card_only images' own: they fill it before a check bucket lets go for them.
    if (!b.valid() && want.card_only) b = take(book, slab, want.bytes, whole);
    if (!b.valid()) let_go([&] { return book.oldest_check(asked, want.card_only); }, want.card_only ? whole : up_to);
    return b;
}

inline void give_back(Book& book, Slab& slab, const Block& b) noexcept {
    book.gave(b);
    (void)slab.release(b);
}

inline std::string stats_line(const Stats& s) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / double(1u << 20u); };
    char       line[400];
    std::snprintf(line, sizeof(line),
                  "slab=%.1f pinned=%.1f cold=%.1f free=%.1f peak=%.1f evicted=%.1f MiB evictions=%llu rescued=%llu "
                  "forbidden_host_spill_attempts=%llu host_spills=%llu (%.1f MiB)",
                  mib(s.slab_bytes), mib(s.pinned_bytes), mib(s.cold_bytes), mib(s.free_bytes), mib(s.peak_bytes),
                  mib(s.evicted_bytes), static_cast<unsigned long long>(s.evictions),
                  static_cast<unsigned long long>(s.rescued),
                  static_cast<unsigned long long>(s.forbidden_host_spill_attempts),
                  static_cast<unsigned long long>(s.host_spills), mib(s.host_spill_bytes));
    if (s.check_most == 0u) return line;
    char checks[64];
    std::snprintf(checks, sizeof(checks), " checks=%.1f (49 to %u rows)", mib(s.check_bytes), s.check_most);
    return std::string(line) + checks;
}

// A rank whose buckets can let go of what their executors prepared.
template <class R>
concept LetsGo = requires(R& r) {
    r.buckets.find(0u)->second->driver.executor().set_card(&r.card.dev());
    r.buckets.find(0u)->second->driver.executor().clear_prepared_cache();
    { r.buckets.find(0u)->second->driver.executor().prepared_cache_size() } -> std::convertible_to<size_t>;
    { r.buckets.find(0u)->second->driver.executor().card() == nullptr } -> std::convertible_to<bool>;
};

// Bucket `rows` of the rank lets go of its chains and prepared launches, made again when it next runs. An executor on
// the card is in the middle of its step: it keeps everything, whatever the books say runs.
template <LetsGo R>
inline bool let_go(void* rank, uint32_t rows) {
    R&         r  = *static_cast<R*>(rank);
    const auto it = r.buckets.find(rows);
    if (it == r.buckets.end() || it->second == nullptr) return false;
    auto& executor = it->second->driver.executor();
    if (executor.card() != nullptr) return false;
    const bool launches = executor.prepared_cache_size() > 0u;  // these go back through the card, chains by themselves
    if (launches) executor.set_card(&r.card.dev());
    executor.clear_prepared_cache();
    if (launches) executor.set_card(nullptr);
    return true;
}

// The rank's launch of `rows` rows starts.
template <class R>
inline void enter(R& r, uint32_t rows) {
    if constexpr (LetsGo<R>) {
        uint32_t check_most = 0u;
        if constexpr (requires { check_most_rows(r); }) check_most = check_most_rows(r);
        book_of(&r.card.dev())->enter(&r, &let_go<R>, rows, check_most);
    }
}

// The rank's launch is over, and chains made before the next one are no bucket's.
template <class R>
inline void leave(R& r) {
    if constexpr (LetsGo<R>) book_of(&r.card.dev())->leave();
}

}  // namespace banz::core::hbm_slab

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

// The rank's plan of padded row bucket `rows`, made on first use and about to run (hbm_slab); nullptr with the reason on
// failure (a bucket past the rank's max_bucket is refused, naming the switch).
template <class R>
inline Bucket<R>* bucket_of(R& r, uint32_t rows, std::string& err) {
    const auto it = r.buckets.find(rows);
    if (it != r.buckets.end()) return hbm_slab::enter(r, rows), it->second.get();
    if (rows > r.max_bucket) {
        return (err = "a " + std::to_string(rows) + " row bucket is past " + R::kRows.top + "'s " +
                      std::to_string(r.max_bucket) + " rows",
                nullptr);
    }
    hbm_slab::enter(r, rows);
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
        hbm_slab::enter(r, 1u);
        warm_bucket(r, 1u, r.driver, r.arena);
        for (const uint32_t rows : sizes) {
            const auto it = r.buckets.find(rows);
            if (it == r.buckets.end() || it->second == nullptr) continue;
            hbm_slab::enter(r, rows);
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
