// Kept launch cache (engine/include/banz/core/launch_keep.hpp) on the host: 10,000 packed prompt pieces of mixed
// prompt lengths, each followed by decode steps, through today's cache (one pool of 512, a throw out waits for the
// queue) and the kept cache (a range pool apart, throw outs parked and freed when the card is idle). Counts entries,
// throw outs and waits of both; every launch is checked to be the launch of its own key (the same bytes in both
// states), and no launch is freed while a queued launch may still read it. Argument "1": the switch is expected on.
#include "banz/core/launch_keep.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lk = banz::core::launch_keep;

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

struct FakeLaunch {
    uint64_t image = 0u;  // the launch's bytes, a function of its key
    uint64_t id    = 0u;  // this prepared copy
    bool     live  = false;
    bool     valid() const noexcept { return live; }
};

struct Entry {
    FakeLaunch pl{};
    uint64_t   last_use = 0u;
    bool       range    = false;
};
using Map = std::unordered_map<uint64_t, Entry>;

// The card: a queue of launch copies since the last idle point; a free of a queued copy is unsafe.
struct FakeCard {
    std::unordered_set<uint64_t> queue;
    uint64_t                     next_id = 0u, unsafe = 0u, live = 0u, max_live = 0u;
    bool busy() const noexcept { return !queue.empty(); }
    bool wait(std::string*) {
        queue.clear();
        return true;
    }
    void free(FakeLaunch& pl) {
        if (queue.count(pl.id) != 0u) ++unsafe;
        pl.live = false;
        --live;
    }
    FakeLaunch prepare(uint64_t image) {
        if (++live > max_live) max_live = live;
        return FakeLaunch{image, ++next_id, true};
    }
};

uint64_t image_of(uint64_t key) noexcept { return key * 0x9E3779B97F4A7C15ULL ^ 0x5DEECE66DULL; }

struct Key {
    uint64_t key   = 0u;
    bool     range = false;
};

// One cache under test: today's (one pool, a throw out waits for a busy queue once a call) or the kept one.
struct Cache {
    bool                    keep = false;
    Map                     m;
    std::vector<FakeLaunch> parked;
    lk::Counts              c;
    uint64_t                tick = 0u, main_misses = 0u;
    std::vector<uint64_t>   launched;  // images in launch order

    void today_room(FakeCard& card) {
        if (m.size() < lk::kMainCap) return;
        if (card.busy()) {  // session: wait_chain once a call when the queue may run
            card.wait(nullptr);
            ++c.waits;
        }
        auto v = lk::least_used(m, false, true);
        card.free(v->second.pl);
        m.erase(v);
        ++c.throw_outs;
    }

    const FakeLaunch& get(const Key& k, FakeCard& card) {
        auto it = m.find(k.key);
        if (it != m.end()) {
            it->second.last_use = ++tick;
            return it->second.pl;
        }
        ++c.misses;
        if (!k.range) ++main_misses;
        if (keep) {
            check(lk::make_room(m, k.range, parked, card, c, nullptr), "make_room");
        } else {
            today_room(card);
        }
        Entry e{card.prepare(image_of(k.key)), ++tick, keep && k.range};
        return keep ? lk::insert(m, k.key, std::move(e), c)->second.pl : m.insert_or_assign(k.key, e).first->second.pl;
    }

    void run(const Key& k, FakeCard& card) {
        const FakeLaunch& pl = get(k, card);
        check(pl.live && pl.image == image_of(k.key), "a launch is the live launch of its own key");
        card.queue.insert(pl.id);
        launched.push_back(pl.image);
    }
};

// Deterministic workload.
struct Lcg {
    uint64_t s = 0x2545F4914F6CDD1DULL;
    uint32_t next(uint32_t n) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((s >> 33u) % n);
    }
};

constexpr uint32_t kLayers = 20u, kPiece = 2048u, kChats = 16u, kRatio = 4u, kFullSlots = 16384u;

uint32_t s_act_of(uint32_t max_pos) {  // the session's compute_s_act, no candidate cap
    const uint32_t need = (max_pos + 1u) / kRatio;
    uint32_t       sa   = 128u;
    if (need <= 2048u) {
        while (sa < need && sa < kFullSlots) sa <<= 1u;
    } else {
        sa = ((need + 511u) / 512u) * 512u;
    }
    return sa < kFullSlots ? sa : kFullSlots;
}

uint64_t key_of(uint32_t layer, uint32_t kind, uint32_t rows, uint32_t s_act, uint32_t r0, uint32_t rr) {
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t v : {uint64_t{layer}, uint64_t{kind}, uint64_t{rows}, uint64_t{s_act}}) h = (h ^ v) * 1099511628211ULL;
    if (rr != 0u) h = (h ^ (uint64_t{r0} | (uint64_t{rr} << 20u) | (uint64_t{1} << 40u))) * 1099511628211ULL;
    return h;
}

struct Chat {
    uint32_t pos = 0u, left = 0u;
};

uint32_t prompt_len(Lcg& g) {
    const uint32_t pick = g.next(10u);
    if (pick < 3u) return 20u + g.next(236u);      // short
    if (pick < 7u) return 256u + g.next(3745u);    // medium
    return 4000u + g.next(56001u);                 // long
}

// One packed piece: the chats' pending prompt rows in turn; runs under 256 rows are slow ranges.
std::vector<Key> piece_keys(std::vector<Chat>& chats, uint32_t& turn, Lcg& g) {
    std::vector<Key> keys;
    uint32_t         r0 = 0u, max_pos = 0u;
    while (r0 < kPiece) {
        Chat& ch = chats[turn];
        if (ch.left == 0u) {
            if (ch.pos > 60000u) ch.pos = 0u;  // a new chat in the seat
            ch.left = prompt_len(g);
        }
        const uint32_t rows = ch.left < kPiece - r0 ? ch.left : kPiece - r0;
        ch.left -= rows;
        ch.pos += rows;
        if (ch.pos > max_pos) max_pos = ch.pos;
        for (uint32_t l = 0u; l < kLayers && rows < 256u; ++l) keys.push_back({key_of(l, 0u, kPiece, 0u, r0, rows), true});
        r0 += rows;
        if (ch.left == 0u) turn = (turn + 1u) % kChats;
    }
    const uint32_t sa = s_act_of(max_pos);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t kind = 1u; kind <= 2u; ++kind) keys.push_back({key_of(l, kind, kPiece, sa, 0u, 0u), false});
    }
    for (Key& k : keys) {  // a range's s_act: the piece's
        if (k.range) k.key = (k.key ^ sa) * 1099511628211ULL;
    }
    return keys;
}

std::vector<Key> decode_keys(const std::vector<Chat>& chats) {
    uint32_t max_pos = 0u;
    for (const Chat& ch : chats) max_pos = ch.pos > max_pos ? ch.pos : max_pos;
    const uint32_t   sa = s_act_of(max_pos);
    std::vector<Key> keys;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t kind = 0u; kind <= 2u; ++kind) keys.push_back({key_of(l, kind, 64u, sa, 0u, 0u), false});
    }
    return keys;
}

struct Result {
    Cache    cache;
    FakeCard card;
};

// 10,000 pieces, 2 decode steps after each; `idle_every`: the step end drains the queue every n-th step (0 never).
void run_load(Result& res, bool keep, uint32_t idle_every) {
    res.cache.keep = keep;
    Lcg               g;
    std::vector<Chat> chats(kChats);
    uint32_t          turn = 0u, step = 0u;
    auto              end_step = [&]() {
        ++step;
        if (idle_every != 0u && step % idle_every == 0u) res.card.queue.clear();
    };
    for (uint32_t p = 0u; p < 10000u; ++p) {
        for (const Key& k : piece_keys(chats, turn, g)) res.cache.run(k, res.card);
        end_step();
        for (uint32_t s = 0u; s < 2u; ++s) {
            for (Chat& ch : chats) ch.pos += 4u;
            for (const Key& k : decode_keys(chats)) res.cache.run(k, res.card);
            end_step();
        }
    }
}

void print(const char* name, const Result& r) {
    std::printf("%-22s entries %zu (ranges %zu) prepared %llu (main %llu) throw outs %llu waits %llu parked %zu freed "
                "late %llu max live %llu unsafe frees %llu\n",
                name, r.cache.m.size(), r.cache.c.ranges, static_cast<unsigned long long>(r.cache.c.misses),
                static_cast<unsigned long long>(r.cache.main_misses),
                static_cast<unsigned long long>(r.cache.c.throw_outs), static_cast<unsigned long long>(r.cache.c.waits),
                r.cache.parked.size(), static_cast<unsigned long long>(r.cache.c.freed_late),
                static_cast<unsigned long long>(r.card.max_live), static_cast<unsigned long long>(r.card.unsafe));
}

void test_load(uint32_t idle_every, const char* label) {
    Result today, kept;
    run_load(today, false, idle_every);
    run_load(kept, true, idle_every);
    std::printf("-- 10000 pieces, queue idle at %s\n", label);
    print("today", today);
    print("keep", kept);
    const std::string at = std::string(" (idle ") + label + ")";
    check(today.cache.launched == kept.cache.launched, "same launches byte for byte, in the same order" + at);
    check(today.card.unsafe == 0u && kept.card.unsafe == 0u, "no launch freed while the queue may read it" + at);
    check(today.cache.c.throw_outs > 0u, "the load fills today's cache" + at);
    check(kept.cache.c.waits < today.cache.c.waits, "the kept cache waits less" + at);
    check(kept.cache.main_misses <= today.cache.main_misses, "ranges never cost a main launch" + at);
    check(kept.cache.m.size() <= lk::kMainCap + lk::kRangeCap && kept.cache.c.ranges <= lk::kRangeCap, "pool caps" + at);
    check(kept.card.max_live <= lk::kMainCap + lk::kRangeCap + lk::kParkCap, "card copies bounded" + at);
}

void test_free_for_prepare() {
    FakeCard card;
    Cache    c;
    c.keep = true;
    for (uint64_t k = 1u; k <= 3u; ++k) c.run({k, k == 3u}, card);
    std::string err;
    check(lk::free_for_prepare(c.m, c.parked, card, c.c, &err) == 1 && c.m.size() == 2u && c.c.waits == 1u,
          "no room for a prepare: the least used entry goes, after one wait");
    check(card.unsafe == 0u, "and is freed only after the wait");
    c.m.clear();
    c.c.ranges = 0u;
    check(lk::free_for_prepare(c.m, c.parked, card, c.c, &err) == 0, "an empty cache has nothing to free");
}

void test_line() {
    lk::Counts c;
    c.steps      = 3000u;
    c.ranges     = 40u;
    c.misses     = 900u;
    c.throw_outs = 120u;
    c.waits      = 3u;
    c.freed_late = 117u;
    check(lk::line(c, 552u, 0u, true) ==
              "[KEEP] key index launch cache: steps 3000 entries 552 ranges 40 prepared 900 throw outs 120 waits 3 "
              "parked 0 freed late 117 keep on\n",
          "the counter line's text");
    check(!lk::read_on(nullptr) && !lk::read_on("0") && !lk::read_on("10") && lk::read_on("1"), "the switch text");
}

std::string read_file(const std::string& path) {
    std::ifstream     f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

size_t count(const std::string& s, const std::string& what) {
    size_t n = 0u;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1u)) ++n;
    return n;
}

void test_hook() {
    const std::string s = read_file(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/key_search/slot_launch.hpp");
    const std::string h = read_file(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/session/key_index_hooks.hpp");
    check(!s.empty() && !h.empty(), "the launch and hook sources read");
    check(count(s, "launch_keep::on() ? prepare_parking(") == 1u, "one guarded hook in the launch cache");
    check(count(h, "launch_keep::note_step(") == 1u, "one counter line call a step");
    check(s.find("if (c.launches.size() >= launch_keep::kMainCap && !throw_out()) return -1;") != std::string::npos &&
              count(s, "if (!drain()) return") == 2u && banz::core::launch_keep::kMainCap == 512u,
          "switch off: today's cache, its cap and its waits");
    check(s.find("return ActiveIdxCache::mix(key, r.card.dev().kernel_epoch());") !=
              std::string::npos,
          "the launch key is today's in both states");
}

}  // namespace

int main(int argc, char** argv) {
    const bool want_on = argc > 1 && std::string(argv[1]) == "1";
    check(lk::on() == want_on, std::string("the switch reads ") + (want_on ? "on" : "off") + " in this process");
    test_line();
    test_free_for_prepare();
    test_hook();
    test_load(1u, "every step end");
    test_load(4u, "every 4th step end");
    test_load(0u, "no step end");
    std::printf("core_launch_keep: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
