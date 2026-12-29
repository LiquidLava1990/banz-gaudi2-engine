// Freed KV pages under BANZ_UNIFIED_KV_POOL=1: every page a chat gives back is filled with a marker, and no launch of
// any row bucket may read one or another chat's rows. The page pool, the pool layout with its wide rings, the table
// values and the rule that expires a bucket's written tables are the session's own; the card is a map from pool block
// to the chat that wrote it. Three controls leave one rule out each and must read marked or foreign rows.
#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace ss = banz::dsv41::session;
namespace dw = banz::dsv41;

constexpr uint32_t kPositions = 163840u;
constexpr uint32_t kLivePool  = 8u * kPositions;
constexpr uint32_t kPage      = dw::KvPages::kPageTokens;
constexpr uint32_t kRingRows  = 2176u;
constexpr uint32_t kVerify    = 6u;  // rows a chat feeds in one verify step

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

// A sink layer: a kv source (`ratio` above 0), a reader of `source`, or a window layer (source -1).
struct Layer {
    int32_t  layer;
    int32_t  source;
    uint32_t ratio;
    uint32_t read_ratio;
};
const std::vector<Layer> kLayers = {{0, -1, 0u, 0u}, {2, 2, 2u, 2u},   {3, 2, 0u, 2u},  {8, 8, 2u, 2u},
                                    {14, 14, 2u, 2u}, {15, 14, 0u, 2u}, {20, 20, 1u, 1u}, {39, 20, 0u, 1u}};

dw::StepViews layer_views(uint32_t slots, uint32_t slice, uint32_t width) {
    dw::StepViews v;
    uint64_t      va = 0x1000u;
    for (const Layer& l : kLayers) {
        dw::DenseKvVa kv;
        kv.layer      = l.layer;
        kv.kv_source  = l.source;
        kv.kv_row     = 512u;
        kv.list_width = 640u;
        kv.window = kv.ring = 128u;
        kv.ratio            = l.ratio;
        kv.read_ratio       = l.read_ratio;
        kv.read_split       = true;
        kv.block_va         = va;
        kv.table_va         = l.ratio > 0u ? va + 0x100u : 0u;
        v.kv.push_back(kv);
        if (l.ratio > 0u) {
            dw::IndexerVa x;
            x.layer = x.key_source = l.layer;
            x.head_dim             = 128u;
            x.ratio                = l.ratio;
            x.blocks               = width;
            x.slice_blocks         = slice;
            x.table_va             = va + 0x200u;
            v.indexer.push_back(x);
        }
        va += 0x1000u;
    }
    dw::page_slots(v, slots);
    return v;
}

// Which rule a run leaves out.
enum class Skip { None, Expire, Rewrite, Reach };

struct Bench {
    using Tables = std::vector<dw::TableWrite>;
    static constexpr uint64_t kMarker = ~0ull;

    struct Chat {
        uint64_t id     = 0u;
        uint32_t tokens = 0u;  // rows on the card
        uint32_t room   = 0u;  // rows it holds pages for
        bool     live   = false;
    };
    struct Plan {
        ss::BucketPlan      bucket;
        std::vector<Tables> card_rows;  // the tables each launch row has on the card
    };

    uint32_t                                      slots;
    dw::KvPages                                   pages;
    ss::Config                                    cfg;
    ss::Rank                                      rank;
    std::map<uint32_t, Plan>                      plans;
    std::vector<Chat>                             chats;
    std::map<uint64_t, std::map<int32_t, std::pair<uint64_t, uint32_t>>> memory;  // table address -> block -> chat, page
    std::string                                   err;
    uint64_t marked = 0u, foreign = 0u, reads = 0u, reused = 0u, next = 1u;

    Bench(uint32_t n, uint32_t pool_tokens) : slots(n), chats(n) {
        check(pages.init(slots, kPositions, pool_tokens, &err), "the pool: " + err);
        cfg.max_slots = slots;
        cfg.positions = kPositions;
        cfg.split = cfg.indexer = true;
        cfg.kv_pages            = &pages;
        rank.cfg                = &cfg;
        rank.views              = layer_views(slots, pages.slice_pages(), pages.slot_pages());
        check(dw::kv_pool_layout(rank.views.kv, ss::slice_pages(rank) * kPage, false, rank.pool, &err, dw::KvRoom::Tokens) &&
                  ss::widen_rings(rank.pool, rank.views.kv, kRingRows, err),
              "the layout: " + err);
        for (const uint32_t rows : {8u, 24u, 48u, 96u, 2048u}) {
            Plan& p = plans[rows];
            p.bucket.table_slots.assign(rows, -1);
            p.card_rows.assign(rows, {});
        }
    }

    Tables tables(uint32_t slot) {
        Tables out;
        check(ss::chat_tables(rank, rank.views, slot, out, err), "tables of slot " + std::to_string(slot) + ": " + err);
        return out;
    }

    // Tables that address compressed rows or index keys; a window layer's lists its ring.
    static bool paged(const dw::TableWrite& t) { return t.va >= 0x2000u; }

    // The memory a table points into: a source's rows are read by its readers and written through its own table.
    uint64_t store(uint64_t va) const {
        const Layer& l = kLayers[size_t(va / 0x1000u) - 1u];
        return uint64_t(l.source) * 2u + ((va & 0xF00u) == 0x200u ? 1u : 0u);
    }

    void fill(const std::vector<int32_t>& before, uint32_t slot, const Tables& old) {
        const auto                    now = pages.map(slot);
        const std::set<int32_t>       kept(now.begin(), now.end());
        for (size_t b = 0u; b < before.size(); ++b) {
            if (kept.count(before[b]) > 0u) continue;
            for (const dw::TableWrite& t : old) {
                if (paged(t)) memory[store(t.va)][t.values[b]] = {kMarker, 0u};
            }
        }
    }

    // A change of slot `slot`'s pages; what it gives back is marked before anyone can take it.
    template <class Change>
    bool move(uint32_t slot, Change change) {
        const std::vector<int32_t> before(pages.map(slot).begin(), pages.map(slot).end());
        const Tables               old = tables(slot);
        const bool                 ok  = change();
        fill(before, slot, old);
        return ok;
    }
    void release(uint32_t slot) {
        move(slot, [&] { return pages.release(slot), true; });
        chats[slot] = Chat{};
    }

    void point(Plan& p, const std::vector<int32_t>& row_slots, bool expire) {
        if (expire) ss::expire_moved_slots(rank, p.bucket);
        for (size_t j = 0u; j < row_slots.size(); ++j) {  // point_batch_tables: a padding row keeps what it had
            if (row_slots[j] < 0 || p.bucket.table_slots[j] == row_slots[j]) continue;
            p.card_rows[j]          = tables(uint32_t(row_slots[j]));
            p.bucket.table_slots[j] = row_slots[j];
        }
    }

    void write(const Tables& t, const Chat& c, uint32_t from, uint32_t to) {
        for (const dw::TableWrite& w : t) {
            if (!paged(w)) continue;
            for (uint32_t b = from / kPage; b < dw::KvPages::pages(to); ++b) {
                if (w.values[b] >= 0) memory[store(w.va)][w.values[b]] = {c.id, b};
            }
        }
    }
    void read(const Tables& t, const Chat& c, uint32_t tokens) {
        for (const dw::TableWrite& w : t) {
            if (!paged(w)) continue;
            for (uint32_t b = 0u; b < dw::KvPages::pages(tokens); ++b) {
                ++reads;
                const auto& store_of = memory[store(w.va)];
                const auto  it       = store_of.find(w.values[b]);
                if (it != store_of.end() && it->second.first == kMarker) ++marked;
                else if (it == store_of.end() || it->second != std::make_pair(c.id, b)) ++foreign;
            }
        }
    }

    // One launch of `rows` rows: each chat in `who` feeds `n` rows, then reads all it has.
    void launch(uint32_t rows, const std::vector<uint32_t>& who, uint32_t n, Skip skip) {
        Plan&                p = plans.at(rows);
        std::vector<int32_t> row_slots(rows, -1);
        for (size_t i = 0u; i < who.size() * n; ++i) row_slots[i] = int32_t(who[i / n]);
        point(p, row_slots, skip != Skip::Expire);
        for (size_t i = 0u; i < who.size(); ++i) {
            Chat&         c  = chats[who[i]];
            const Tables& t  = p.card_rows[i * n];
            const auto    to = c.tokens + n;
            check(ss::position_mapped(rank, who[i], int32_t(to - 1u), err), "a fed row has a page");
            if (skip != Skip::Rewrite) write(t, c, c.tokens, to);
            c.tokens = to;
            read(t, c, skip == Skip::Reach && c.room >= to + kPage ? to + kPage : to);
        }
    }

    bool admit(uint32_t slot, uint32_t keep, uint32_t prompt, uint32_t reply, Skip skip) {
        const uint32_t room = std::min(kPositions, prompt + reply + 16u);
        for (uint32_t v = 0u; v < slots && pages.short_of(room) > 0u; ++v) {
            if (v != slot && !chats[v].live && chats[v].tokens > 0u) release(v);
        }
        if (pages.short_of(room) > 0u) return false;  // running chats hold the rest: it waits
        const std::set<int32_t> had(pages.map(slot).begin(), pages.map(slot).end());
        check(move(slot, [&] { return pages.reserve(slot, keep, room, err); }), "room was checked: " + err);
        for (const int32_t p : pages.map(slot)) reused += had.count(p) == 0u && marked_page(slot, p) ? 1u : 0u;
        Chat& c = chats[slot];
        if (keep == 0u) c.id = next++;
        c = Chat{c.id, keep, room, true};
        while (c.tokens < prompt) launch(2048u, {slot}, std::min(2048u, prompt - c.tokens), skip);
        return true;
    }
    bool marked_page(uint32_t slot, int32_t page) {
        const auto   map = pages.map(slot);
        const size_t b   = size_t(std::find(map.begin(), map.end(), page) - map.begin());
        const Tables t   = tables(slot);
        const auto&  m   = memory[store(t.back().va)];
        const auto   it  = m.find(t.back().values[b]);
        return it != m.end() && it->second.first == kMarker;
    }
    void finish(uint32_t slot) {
        Chat& c = chats[slot];
        check(move(slot, [&] { return pages.reserve(slot, c.tokens, c.tokens, err); }), "a trim always fits: " + err);
        c.live = false;
    }
    std::vector<uint32_t> running() const {
        std::vector<uint32_t> out;
        for (uint32_t s = 0u; s < slots; ++s) {
            if (chats[s].live) out.push_back(s);
        }
        return out;
    }
};

void verify_step(Bench& b, Skip skip) {
    std::vector<uint32_t> who = b.running();
    for (const uint32_t s : std::vector<uint32_t>(who)) {
        if (b.chats[s].tokens + kVerify <= b.chats[s].room) continue;
        b.finish(s);
        who.erase(std::find(who.begin(), who.end(), s));
    }
    if (who.empty()) return;
    who.resize(std::min<size_t>(who.size(), 96u / kVerify));
    const uint32_t rows = uint32_t(who.size()) * kVerify;
    b.launch(rows <= 8u ? 8u : rows <= 24u ? 24u : rows <= 48u ? 48u : 96u, who, kVerify, skip);
}

// Random arrivals, next turns on kept pages, ends and steps in every bucket on a pool that is always short.
void soak(Bench& b, uint32_t events, Skip skip) {
    std::mt19937 gen(20261222u);
    const auto   rng = [&gen] { return static_cast<uint32_t>(gen()); };
    uint32_t     waits = 0u, warm = 0u;
    for (uint32_t e = 0u; e < events; ++e) {
        const uint32_t slot = rng() % b.slots;
        Bench::Chat&   c    = b.chats[slot];
        if (c.live) {
            if (rng() % 3u == 0u) b.finish(slot);
        } else {
            const bool     next_turn = c.tokens > 256u && rng() % 2u == 0u;
            const uint32_t keep      = next_turn ? c.tokens - rng() % 200u : 0u;
            const uint32_t prompt    = std::min(kPositions - 5000u, keep + 64u + rng() % 24000u);
            const bool     in        = b.admit(slot, std::min(keep, prompt - 1u), prompt, 200u + rng() % 4000u, skip);
            waits += in ? 0u : 1u;
            warm += in && next_turn ? 1u : 0u;
        }
        for (uint32_t n = rng() % 4u; n > 0u; --n) verify_step(b, skip);
    }
    check(b.pages.audit(&b.err), "the pool's books balance: " + b.err);
    check(waits > 0u && warm > 0u, std::to_string(waits) + " waits for room and " + std::to_string(warm) + " warm turns");
}

void test_nobody_reads_freed_pages(uint32_t slots) {
    Bench b(slots, kPositions);
    soak(b, 400u, Skip::None);
    std::printf("%u slots: %llu block reads, %llu freed pages taken by another chat, %llu marked, %llu foreign\n", slots,
                (unsigned long long)b.reads, (unsigned long long)b.reused, (unsigned long long)b.marked,
                (unsigned long long)b.foreign);
    check(b.reused > 1000u, "freed pages were used again");
    check(b.marked == 0u && b.foreign == 0u, "nobody reads a freed page or another chat's");
}

// The card check's pattern (the sweep's --reuse): 8 chats of 8K tokens end, then new chats of 1K to 8K start one after
// another. On the live pool size the new ones must run on pages the ended ones wrote.
void test_card_check_reuses_pages() {
    Bench    b(8u, kLivePool);
    uint64_t taken = 0u;
    for (uint32_t s = 0u; s < b.slots; ++s) check(b.admit(s, 0u, 8000u, 16u, Skip::None), "the fill fits");
    for (uint32_t s = 0u; s < b.slots; ++s) b.finish(s);
    b.reused = 0u;
    for (uint32_t s = 0u; s < b.slots; ++s) {
        check(b.admit(s, 0u, 1000u * (s + 1u), 200u, Skip::None), "a new chat fits");
        taken += b.pages.map(s).size();
        for (uint32_t n = 0u; n < 30u; ++n) b.launch(8u, {s}, kVerify, Skip::None);
        b.finish(s);
    }
    std::printf("card check pattern: %llu of %llu pages came from a chat of another slot\n", (unsigned long long)b.reused,
                (unsigned long long)taken);
    check(b.reused * 10u >= taken * 9u && b.marked == 0u && b.foreign == 0u, "new chats run on freed pages and read none of them");
}

void test_control(Skip skip, const std::string& what) {
    Bench b(8u, kPositions);
    soak(b, 200u, skip);
    std::printf("control, %s: %llu marked, %llu foreign\n", what.c_str(), (unsigned long long)b.marked,
                (unsigned long long)b.foreign);
    check(b.marked > 0u, "the control is caught: " + what);
}

// Every page has blocks of its own in every pool, inside the pool and off every slot's window rings.
void test_layout(uint32_t slots) {
    Bench                                  b(slots, kLivePool);
    std::map<uint64_t, std::set<int32_t>>  used;
    size_t                                 seen = 0u;
    for (uint32_t s = 0u; s < slots; ++s) {
        const uint32_t take = std::min(kPositions, b.pages.free_pages() * kPage);
        if (take == 0u) break;
        check(b.pages.reserve(s, 0u, take, b.err), "all pages out: " + b.err);
        for (const dw::TableWrite& t : b.tables(s)) {
            if (!Bench::paged(t) || (t.va & 0xF00u) == 0x100u) continue;
            const bool     keys  = (t.va & 0xF00u) == 0x200u;
            const Layer&   l     = kLayers[size_t(t.va / 0x1000u) - 1u];
            if (l.ratio == 0u) continue;
            const uint32_t block = kPage / l.ratio;
            for (const int32_t p : t.values) {
                if (p < 0) continue;
                ++seen;
                check(used[b.store(t.va)].insert(p).second, "one page a block");
                const uint32_t row = uint32_t(p) * block, slice = b.rank.pool.rows;
                if (keys) check(uint32_t(p) < b.pages.slice_pages() * slots, "a key block is inside the pool");
                else check(row + block <= slice * slots, "a block is inside the pool");
                for (const uint32_t ring : b.rank.pool.ring_row) {
                    check(keys || row % slice + block <= ring || row % slice >= ring + kRingRows, "a block is off the rings");
                }
            }
        }
    }
    check(seen == size_t(b.pages.slice_pages()) * slots * 8u, "every page was looked at");
}

}  // namespace

int main() {
    for (const uint32_t slots : {8u, 16u, 24u, 32u}) test_layout(slots);
    for (const uint32_t slots : {8u, 16u, 24u}) test_nobody_reads_freed_pages(slots);
    test_card_check_reuses_pages();
    test_control(Skip::Expire, "tables kept after a page moved");
    test_control(Skip::Rewrite, "a page read before its chat wrote it");
    test_control(Skip::Reach, "a read past the chat's last row");
    std::printf("pool_reuse: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
