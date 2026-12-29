// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_TABLE_ROW_FILL (banz/core/session/row_fill.hpp) through the session's own point_batch_tables on made up
// cards: pieces of 2 to 4 chats mixed with writing steps on 4 ranks leave every table word the plain way leaves, also
// when the two forms take turns; a copy reads only rows written before it; no word is written while a launch that reads
// it runs; a copy that fails leaves the bucket to be written whole.
#include "banz/core/session/host_key_lists.hpp"
#include "banz/core/session/step_tables.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace toy {

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL: %s\n", what.c_str());
}

constexpr uint64_t kBase = 0x100000u;

// A card of host memory that knows when each word was written and which words the running launch reads.
struct Dev {
    std::vector<int32_t>  mem;
    std::vector<uint32_t> written;  // the rewrite that wrote the word last
    uint32_t              now = 1u;
    uint64_t              sent = 0u, copied = 0u, overlaps = 0u, unwritten = 0u, copies = 0u, target = 0u;
    uint64_t              busy_lo = 0u, busy_hi = 0u;  // what the running launch reads
    int64_t               fail_at = -1;  // the copy that fails, counted down

    explicit Dev(size_t words) : mem(words, 0x5EED5EED), written(words, 0u) {}
    size_t at(uint64_t va) const { return size_t(va - kBase) / 4u; }
    void   put(uint64_t va, const void* src, uint64_t n) {
        overlaps += va < busy_hi && va + n > busy_lo ? 1u : 0u;
        std::memcpy(&mem.at(at(va)), src, n);
        std::fill_n(written.begin() + std::ptrdiff_t(at(va)), n / 4u, now);
        sent += n;
    }
    bool copy(uint64_t to, uint64_t from, uint64_t n) {
        if (fail_at >= 0 && fail_at-- == 0) return false;
        overlaps += (to < busy_hi && to + n > busy_lo) || (to < from + n && from < to + n) ? 1u : 0u;
        for (uint64_t i = 0u; i < n / 4u; ++i) unwritten += written.at(at(from) + i) != now ? 1u : 0u;
        std::memcpy(&mem.at(at(to)), &mem.at(at(from)), n);
        std::fill_n(written.begin() + std::ptrdiff_t(at(to)), n / 4u, now);
        return (copied += n, ++copies, n % 256u == 0u && to % 256u == 0u && from % 256u == 0u);
    }
    bool     pinned = false;
    bool     is_open() const { return pinned; }
    uint64_t map_host(void* p, uint64_t, std::string*) { return reinterpret_cast<uint64_t>(p); }
    void     unmap_host(uint64_t) {}
    template <class Dir>
    bool submit_pdma_async(Dir, uint64_t dst, uint64_t src, uint64_t n, uint64_t* out, std::string*) {
        return (put(dst, reinterpret_cast<const void*>(src), n), *out = ++target, true);
    }
    template <class Dir>
    bool wait_pdma_cg(Dir, uint64_t, double, std::string*) { return true; }
};
struct Card {
    Dev  d;
    Dev& dev() { return d; }
    template <class Slice>
    bool put_batch(const std::vector<Slice>& slices, std::string&) {
        for (const Slice& s : slices) d.put(s.dst_va, s.src, s.bytes);
        return true;
    }
};
struct Pages {
    std::vector<uint32_t> epochs = std::vector<uint32_t>(6u, 0u);
    uint32_t              epoch(uint32_t s) const { return epochs[s]; }
};
struct Config {
    uint32_t max_slots = 6u;
    Pages*   kv_pages  = nullptr;
};
struct Write {
    uint64_t             va = 0u;
    std::vector<int32_t> values;
};
struct Views {
    std::vector<uint64_t> vas;
    std::vector<size_t>   widths;
};
struct Driver {};
struct Rank {
    static constexpr banz::core::session::ChatSpec kChat{8u, 16u, 3u, 2u, 5u, 16u, "toy"};
    using TableWrite = Write;
    const Config* cfg = nullptr;
    uint32_t      rank = 0u;
    Card          card;
};
using Bucket = banz::core::session::BucketPlan<Views, Driver, Write>;

int32_t word(const Rank& r, uint32_t slot, size_t table, size_t i) {
    const uint32_t e = r.cfg->kv_pages->epoch(slot);
    return i > 40u + slot ? -1 : int32_t(r.rank * 1000003u + slot * 10007u + e * 101u + table * 13u + i);
}
bool chat_tables(const Rank& r, const Views& v, uint32_t slot, std::vector<Write>& out, std::string&) {
    for (size_t t = 0u; t < v.vas.size(); ++t) {
        out.push_back({v.vas[t], std::vector<int32_t>(v.widths[t])});
        for (size_t i = 0u; i < v.widths[t]; ++i) out.back().values[i] = word(r, slot, t, i);
    }
    return true;
}
bool card_copy(Rank& r, Bucket&, uint64_t to, uint64_t from, uint64_t bytes, std::string& err) {
    return r.card.d.copy(to, from, bytes) || (err = "toy copy", false);
}

}  // namespace toy

namespace {

namespace cs = banz::core::session;
using toy::check;

constexpr uint32_t kSizes[] = {8u, 24u, 512u, 2048u}, kLaunches = 80u;

// One rank with a bucket of each size: tables of 256, 3 and 64 entries a row, and one at an address off the vectors.
struct Arm {
    toy::Rank                                 r;
    std::vector<std::unique_ptr<toy::Bucket>> buckets;
    std::vector<std::pair<uint64_t, uint64_t>> span;

    Arm(uint32_t rank, const toy::Config& cfg, bool pinned) : r{&cfg, rank, {toy::Dev(size_t(2592u) * (256u + 3u + 64u + 128u) + 4096u)}} {
        r.card.d.pinned = pinned;
        uint64_t va = toy::kBase;
        for (const uint32_t rows : kSizes) {
            buckets.push_back(std::make_unique<toy::Bucket>());
            const uint64_t lo = va;
            for (const size_t width : {256u, 3u, 64u, 128u}) {
                va = (va + 255u) / 256u * 256u + (width == 128u ? 64u : 0u);
                buckets.back()->views.vas.push_back(va);
                buckets.back()->views.widths.push_back(width);
                va += width * rows * 4u;
            }
            span.emplace_back(lo, va);
        }
    }
    ~Arm() {
        for (auto& b : buckets) b->table_host.unmap(r.card.d);
    }
    bool point(size_t k, const std::vector<int32_t>& slots, std::string& err) {
        ++r.card.d.now;
        return cs::point_batch_tables(r, *buckets[k], slots, err);
    }
    void run(size_t k) { std::tie(r.card.d.busy_lo, r.card.d.busy_hi) = span[k]; }
    void end() { r.card.d.busy_lo = r.card.d.busy_hi = 0u; }
};

struct Play {
    std::mt19937 gen;
    uint32_t     below(uint32_t n) { return uint32_t(gen() % n); }

    // A writing step (6 rows a chat), a piece of 2 to 4 chats, or the piece before with a few rows moved.
    std::vector<int32_t> launch(size_t k, const std::vector<int32_t>& before) {
        const uint32_t       rows = kSizes[k];
        std::vector<int32_t> s(rows, -1);
        if (rows < 256u) {
            for (uint32_t j = 0u, first = below(6u); j < rows - below(3u); ++j) s[j] = int32_t((first + j / 6u) % 6u);
            return s;
        }
        if (!before.empty() && below(3u) == 0u) {
            s = before;
            for (uint32_t i = 0u, at = below(rows - 64u); i < 3u; ++i, at += 2u + below(14u)) s[at] = int32_t(below(6u));
            return s;
        }
        const uint32_t chats = 2u + below(3u), real = rows - (below(2u) == 0u ? below(rows / 3u) : 0u);
        uint32_t       at = 0u;
        for (uint32_t c = 0u, slot = below(6u); c < chats && at < real; ++c, ++slot) {
            const uint32_t end = c + 1u == chats ? real : std::min(real, at + 1u + below(real - at));
            for (; at < end; ++at) s[at] = int32_t(slot % 6u);
        }
        return s;
    }
};

uint64_t rows_wrong(const Arm& a, size_t k, const std::vector<int32_t>& slots) {
    uint64_t           n = 0u;
    const toy::Bucket& b = *a.buckets[k];
    for (size_t t = 0u; t < b.views.vas.size(); ++t) {
        const size_t w = b.views.widths[t], at = a.r.card.d.at(b.views.vas[t]);
        for (size_t j = 0u; j < slots.size(); ++j) {
            for (size_t i = 0u; slots[j] >= 0 && i < w; ++i) {
                n += a.r.card.d.mem[at + j * w + i] != toy::word(a.r, uint32_t(slots[j]), t, i) ? 1u : 0u;
            }
        }
    }
    return n;
}

void turn(uint32_t side) { cs::g_row_fill_turns.turn(side); }

// `mixed`: the two forms take turns on the filled arm, as BANZ_CORE_AB runs them.
void same_words(uint32_t rank, bool pinned, bool mixed) {
    const std::string name = "rank " + std::to_string(rank) + (pinned ? ", mapped" : ", staged") + (mixed ? ", turns: " : ": ");
    toy::Pages        pages;
    toy::Config       cfg;
    cfg.kv_pages = &pages;
    Arm  plain(rank, cfg, pinned), filled(rank, cfg, pinned);
    Play play{std::mt19937(20261226u + rank * 7u + (mixed ? 100u : 0u))};
    std::vector<std::vector<int32_t>> last(std::size(kSizes));
    uint64_t    apart = 0u, wrong = 0u, launches = 0u;
    std::string err;
    bool        ok = true;
    for (uint32_t i = 0u; i < kLaunches && ok; ++i) {
        const size_t k = i % 3u == 0u ? 2u + play.below(2u) : play.below(4u);
        if (play.below(3u) == 0u) ++pages.epochs[play.below(6u)];
        last[k] = play.launch(k, last[k]);
        turn(0u);
        ok = plain.point(k, last[k], err);
        turn(mixed ? play.below(2u) : 1u);
        ok = ok && filled.point(k, last[k], err);
        filled.run(k), filled.end();
        apart += plain.r.card.d.mem != filled.r.card.d.mem ? 1u : 0u;
        wrong += rows_wrong(filled, k, last[k]) + rows_wrong(plain, k, last[k]);
        ++launches;
    }
    const toy::Dev &p = plain.r.card.d, &f = filled.r.card.d;
    check(ok && launches == kLaunches, name + "every launch's tables are written: " + err);
    check(apart == 0u, name + std::to_string(apart) + " launches with other table words than the plain way");
    check(wrong == 0u, name + std::to_string(wrong) + " words of a row are not its chat's");
    check(f.unwritten == 0u && f.overlaps == 0u, name + "a copy reads rows written before it and never its own target");
    check(p.copies == 0u && f.copies > 0u && f.sent < (mixed ? p.sent : p.sent / 3u * 2u), name + "the host sends less (one table of four lies off the vectors)");
    if (rank == 0u) std::printf("%s%llu launches, host bytes %llu plain, %llu filled, %llu copies\n", name.c_str(),
                                (unsigned long long)launches, (unsigned long long)p.sent, (unsigned long long)f.sent, (unsigned long long)f.copies);
}

// The tables of the next piece written while the piece before still runs: the stand-in card counts it. The step's order
// (written, run, ended, written) counts nothing, and a launch of another size may run.
void overlap_is_seen() {
    toy::Pages  pages;
    toy::Config cfg;
    cfg.kv_pages = &pages;
    Arm         a(0u, cfg, true);
    std::string err;
    turn(1u);
    const std::vector<int32_t> one(2048u, 1), two(2048u, 2);
    check(a.point(3u, one, err), "first piece");
    a.run(3u), a.end();
    check(a.point(3u, two, err) && a.r.card.d.overlaps == 0u, "the piece before has ended: no word is written under a reader");
    a.run(2u);
    check(a.point(3u, one, err) && a.r.card.d.overlaps == 0u, "a launch of another size reads other tables");
    a.run(3u);
    check(a.point(3u, two, err) && a.r.card.d.overlaps > 0u, "planted: written under a running piece, the card sees it");
}

void failed_copy() {
    toy::Pages  pages;
    toy::Config cfg;
    cfg.kv_pages = &pages;
    Arm         a(0u, cfg, true);
    std::string err;
    const std::vector<int32_t> one(2048u, 1), two(2048u, 2);
    turn(1u);
    check(a.point(3u, one, err) && !a.buckets[3]->host_stale, "the first write goes over the host link whole");
    a.r.card.d.fail_at = 2;
    check(!a.point(3u, two, err) && err.find("toy copy") != std::string::npos, "a failed copy fails the launch: " + err);
    a.r.card.d.fail_at = -1;
    check(a.point(3u, two, err) && rows_wrong(a, 3u, two) == 0u && !a.buckets[3]->host_stale, "the next launch writes every row");
}

void host_readers() {
    toy::Pages  pages;
    toy::Config cfg;
    cfg.kv_pages = &pages;
    Arm         a(0u, cfg, true);
    std::string err;
    size_t      stride = 0u;
    turn(1u);
    const uint64_t va = a.buckets[3]->views.vas[0];
    check(a.point(3u, std::vector<int32_t>(2048u, 1), err) && cs::host_block_table(*a.buckets[3], va, stride) != nullptr, "whole host copy: read");
    check(a.point(3u, std::vector<int32_t>(2048u, 2), err) && cs::host_block_table(*a.buckets[3], va, stride) == nullptr, "filled rows: no host copy");
    check(a.point(0u, std::vector<int32_t>(8u, 2), err) && a.point(0u, std::vector<int32_t>(8u, 1), err) && !a.buckets[0]->host_stale,
          "a writing step's tables always go over the host link");
}

}  // namespace

int main() {
    std::string why;
    check(!cs::row_fill_on(), "off when not asked for");
    check(cs::g_row_fill_turns.open("0", "1", why), "takes turns: " + why);
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        for (const bool pinned : {false, true}) {
            for (const bool mixed : {false, true}) same_words(rank, pinned, mixed);
        }
    }
    overlap_is_seen();
    failed_copy();
    host_readers();
    std::printf("core row fill: %d checks, %d failed\n", toy::g_checks, toy::g_fails);
    return toy::g_fails == 0 ? 0 : 1;
}
