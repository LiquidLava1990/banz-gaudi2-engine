// Core tile plan check (engine/include/banz/core/attention/tile_plan_verify.hpp). With BANZ_TILE_PLAN_VERIFY=1 the
// attention file builds every pooled tile plan again on one thread and compares both in card order, so a card run
// counts the plans whose words differ between many threads and one.
// Checks: card order keeps every word the card reads (fields, key words of filled slots, slot words, mask words) and
// counts an empty slot's key word as zero; tile order and plan length count; a layout that does not fit adds
// nothing; a model build of 3 chunks on 1 and on 3 threads, with stale slab words that differ per thread, is equal
// in card order though the raw tile words differ, and a planted thread dependent word is caught; a stale mask tail
// past a chunk's rows (v1's first words 2563 and 6663) is no card word, a word of the chunk's rows is, and a plan that
// refused a tile never compares same; the tally's report lines; only "1" turns the check on; the attention file calls
// the check once, after the build and before the join, with the card's words of each tile
// (hook point; the file path is the argument).
// Usage: test_core_tile_plan_verify <attention file>
#include "banz/core/attention/tile_plan_verify.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ca = banz::core::attention;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr ca::TileWords kLay{8u, 24u};  // 8 key words, 8 slot words, 8 mask words
constexpr uint32_t kEmpty = 0xFFFFFFFFu;

// A tile with slots 0 to 5 filled (key 100 + s, slot s), 6 and 7 empty with key word `junk`, masks 1 to 8.
std::vector<uint32_t> tile(uint32_t junk) {
    std::vector<uint32_t> t(kLay.words);
    for (uint32_t s = 0u; s < kLay.slots; ++s) {
        t[s] = s < 6u ? 100u + s : junk;
        t[kLay.slots + s] = s < 6u ? s : kEmpty;
        t[2u * kLay.slots + s] = s + 1u;
    }
    return t;
}

ca::PlanCardWords one_tile(const std::vector<uint32_t>& t, uint32_t chunk = 0u, uint32_t kind = 1u) {
    ca::PlanCardWords p;
    check(p.add_tile(chunk, kind, 1024u, t.data(), kLay), "a fitting tile is added");
    return p;
}

void card_words() {
    const std::vector<uint32_t> a = tile(0x11111111u);
    check(ca::plan_first_difference(one_tile(a), one_tile(tile(0x22222222u))) == ca::kPlanSame,
          "an empty slot's key word does not count");
    check(one_tile(a).words().size() == 3u + kLay.words, "3 fields and the tile's words");
    const auto differs_at = [&a](size_t word, size_t want) {
        std::vector<uint32_t> b = a;
        b[word] ^= 1u;
        return ca::plan_first_difference(one_tile(a), one_tile(b)) == want;
    };
    check(differs_at(2u, 3u + 2u), "a filled slot's key word counts");
    check(differs_at(kLay.slots + 7u, 3u + kLay.slots + 7u), "an empty slot word counts");
    check(differs_at(2u * kLay.slots + 4u, 3u + 2u * kLay.slots + 4u), "a mask word counts");
    check(ca::plan_first_difference(one_tile(a, 0u), one_tile(a, 1u)) == 0u, "the chunk counts");
    check(ca::plan_first_difference(one_tile(a, 0u, 1u), one_tile(a, 0u, 2u)) == 1u, "the kind counts");
    ca::PlanCardWords bk = one_tile(a);
    ca::PlanCardWords bk2;
    bk2.add_tile(0u, 1u, 512u, a.data(), kLay);
    check(ca::plan_first_difference(bk, bk2) == 2u, "the key block counts");
}

void order_and_length() {
    const std::vector<uint32_t> a = tile(0u);
    std::vector<uint32_t> b = a;
    b[0] = 7u;
    ca::PlanCardWords ab, ba, a1;
    ab.add_tile(0u, 1u, 1024u, a.data(), kLay);
    ab.add_tile(0u, 2u, 1024u, b.data(), kLay);
    ba.add_tile(0u, 1u, 1024u, b.data(), kLay);
    ba.add_tile(0u, 2u, 1024u, a.data(), kLay);
    a1.add_tile(0u, 1u, 1024u, a.data(), kLay);
    check(ab.tiles() == 2u && ca::plan_first_difference(ab, ba) != ca::kPlanSame, "tile order counts");
    check(ca::plan_first_difference(ab, a1) == a1.words().size(), "a shorter plan differs at its end");
    check(ca::plan_first_difference(ab, ab) == ca::kPlanSame, "a plan equals itself");
    ca::PlanCardWords w1 = a1, w2 = a1;
    w1.add_word(5u);
    w2.add_word(6u);
    check(ca::plan_first_difference(w1, w2) == a1.words().size(), "a plan word counts");
}

void layout_guard() {
    const std::vector<uint32_t> a = tile(0u);
    ca::PlanCardWords p;
    check(!p.add_tile(0u, 0u, 0u, nullptr, kLay), "no tile refused");
    check(!p.add_tile(0u, 0u, 0u, a.data(), ca::TileWords{0u, 24u}), "no slots refused");
    check(!p.add_tile(0u, 0u, 0u, a.data(), ca::TileWords{8u, 15u}), "slot words past the tile refused");
    check(p.tiles() == 0u && p.words().empty(), "a refused tile adds nothing");
    check(p.refused() == 3u, "every refusal counted");
    check(ca::plan_first_difference(p, p) == 0u && ca::plan_first_difference(ca::PlanCardWords{}, p) == 0u,
          "a plan that refused a tile never compares same, not even with itself");
    p.add_tile(0u, 0u, 0u, a.data(), kLay);
    p.clear();
    check(p.tiles() == 0u && p.words().empty() && p.refused() == 0u, "clear empties the plan");
    check(ca::plan_first_difference(p, ca::PlanCardWords{}) == ca::kPlanSame, "two empty plans are the same");
}

// A model build: chunk c has c + 1 tiles, written into its thread's slab, whose new words are stale per thread.
struct Built {
    std::vector<std::vector<uint32_t>> slabs;
    std::vector<std::vector<size_t>> offs;  // per chunk, its tiles' offsets in its thread's slab
    std::vector<uint32_t> tid;              // per chunk, the thread that built it
};

void build_chunk(Built& b, uint32_t c, uint32_t t, bool plant) {
    std::vector<uint32_t>& slab = b.slabs[t];
    for (uint32_t k = 0u; k <= c; ++k) {
        const size_t off = slab.size();
        slab.resize(off + kLay.words, 0xDEAD0000u + t);
        uint32_t* w = slab.data() + off;
        std::fill(w + kLay.slots, w + 2u * kLay.slots, kEmpty);
        std::fill(w + 2u * kLay.slots, w + kLay.words, 0u);
        for (uint32_t s = 0u; s < kLay.slots; ++s) {
            if ((s + c + k) % 3u == 0u) continue;
            w[s] = 100u * c + 10u * k + s;
            w[kLay.slots + s] = s;
        }
        w[2u * kLay.slots] = plant ? t : c;
        b.offs[c].push_back(off);
    }
    b.tid[c] = t;
}

Built build(uint32_t threads, bool plant) {
    Built b{std::vector<std::vector<uint32_t>>(threads), std::vector<std::vector<size_t>>(3u),
            std::vector<uint32_t>(3u, 0u)};
    for (uint32_t c = 0u; c < 3u; ++c) build_chunk(b, c, c % threads, plant);
    return b;
}

ca::PlanCardWords card_order(const Built& b) {
    ca::PlanCardWords p;
    for (uint32_t c = 0u; c < 3u; ++c) {
        for (size_t k = 0u; k < b.offs[c].size(); ++k) {
            p.add_tile(c, static_cast<uint32_t>(k), 1024u, b.slabs[b.tid[c]].data() + b.offs[c][k], kLay);
        }
    }
    return p;
}

void model_build() {
    const Built one = build(1u, false);
    const Built three = build(3u, false);
    check(card_order(one).tiles() == 6u, "3 chunks give 1 + 2 + 3 tiles");
    check(ca::plan_first_difference(card_order(one), card_order(three)) == ca::kPlanSame,
          "1 and 3 threads: the same words in card order");
    const uint32_t* raw1 = one.slabs[0].data() + one.offs[1][0];
    const uint32_t* raw3 = three.slabs[1].data() + three.offs[1][0];
    check(!std::equal(raw1, raw1 + kLay.words, raw3), "the raw tile words differ (stale empty slot keys)");
    check(ca::plan_first_difference(card_order(build(1u, true)), card_order(build(3u, true))) != ca::kPlanSame,
          "a planted thread dependent word is caught");
}

// v1 on four cards (12-23 11:47 PM ET): 2,299 of 6,912 pooled plans differed, first at card word 2563 to 2565 (tile
// 0) or 6663, 6664 (tile 1). A tile of 1,024 slots holds 1,024 key words, 1,024 slot words and 64 mask rows of 32
// words, so card word 2563 is tile 0's mask word 512: row 16, the first row past a chunk of 16 rows; 6663 and 6664 are
// tile 1's row 16. Both builds run the same worker, which clears the chunk's rows only (w_alloc_tile), so rows past
// them keep what each thread's slab held before, and the second build writes into slab 0 alone; the card's mask
// tensors are 32 words by the chunk's rows: the tail is never read and must not count. The whole tile layout the
// attention file passed then, {kMmeAttnBk, tile_words}, gives v1's words exactly; the card's layout, tile_card_words
// with the chunk's rows, does not count the tail.
constexpr uint32_t kSlots = 1024u;
constexpr uint32_t kTileWords = 4096u;
constexpr uint32_t kChunkRows = 16u;
constexpr uint32_t kRowWords = kSlots / 32u;
constexpr uint32_t kMask = 2u * kSlots;

// A chunk tile: every slot filled, the chunk's mask rows set; past them zero, or stale from mask word `stale_from`.
std::vector<uint32_t> chunk_tile(bool stale, uint32_t stale_from) {
    std::vector<uint32_t> t(kTileWords, 0u);
    for (uint32_t s = 0u; s < kSlots; ++s) {
        t[s] = 7u + s;
        t[kSlots + s] = s;
    }
    for (uint32_t w = 0u; w < kChunkRows * kRowWords; ++w) t[kMask + w] = 5u + w;
    for (uint32_t w = stale_from; stale && w < kTileWords - kMask; ++w) t[kMask + w] = 0xDEAD0000u + w;
    return t;
}

constexpr ca::TileWords kWholeTile{kSlots, kTileWords};
constexpr ca::TileWords kCardTile = ca::tile_card_words(kSlots, kChunkRows, kRowWords, kTileWords);

ca::PlanCardWords two_tiles(const std::vector<uint32_t>& t0, const std::vector<uint32_t>& t1, ca::TileWords lay) {
    ca::PlanCardWords p;
    check(p.add_tile(0u, 1u, 0u, t0.data(), lay) && p.add_tile(1u, 1u, 0u, t1.data(), lay), "two chunk tiles fit");
    return p;
}

// First words where a stale tail from mask word `stale_from` of tile 0 and of tile 1 differs from a clean plan.
std::pair<size_t, size_t> tail_differences(ca::TileWords lay, uint32_t stale_from) {
    const std::vector<uint32_t> one = chunk_tile(false, 0u);
    const std::vector<uint32_t> stale = chunk_tile(true, stale_from);
    const ca::PlanCardWords serial = two_tiles(one, one, lay);
    return {ca::plan_first_difference(serial, two_tiles(stale, one, lay)),
            ca::plan_first_difference(serial, two_tiles(one, stale, lay))};
}

void mask_tail_past_rows() {
    const uint32_t tail = kChunkRows * kRowWords;
    check(kCardTile.slots == kSlots && kCardTile.words == 2u * kSlots + tail, "the card reads the chunk's 16 rows");
    const auto whole = tail_differences(kWholeTile, tail);
    check(whole.first == 2563u && tail_differences(kWholeTile, tail + 1u).second == 6663u,
          "the whole tile layout counts the unread tail: v1's first words 2563 and 6663");
    const auto card = tail_differences(kCardTile, tail);
    check(card.first == ca::kPlanSame, "a stale mask tail past the chunk's rows is no card word (tile 0 first differs "
                                       "at " + std::to_string(card.first) + "; v1: 2563)");
    check(card.second == ca::kPlanSame, "a stale mask tail past the chunk's rows is no card word (tile 1 first "
                                        "differs at " + std::to_string(card.second) + "; v1: 6663)");
    const std::vector<uint32_t> one = chunk_tile(false, 0u);
    std::vector<uint32_t> last_row = one;
    last_row[kMask + tail - 1u] ^= 1u;
    check(ca::plan_first_difference(two_tiles(one, one, kCardTile), two_tiles(last_row, one, kCardTile)) ==
              3u + kMask + tail - 1u,
          "a word of the chunk's last mask row is still caught");
    check(ca::tile_card_words(kSlots, 128u, kRowWords, 6144u).words == 6144u, "128 rows fill a 6,144 word tile");
    check(ca::tile_card_words(kSlots, 65u, kRowWords, kTileWords).words == 0u, "rows past the tile's room: words 0");
}

// v1 knew only each plan's first difference. Every word that differs is counted now, so a run shows whether a plan
// differs in one word or many.
void every_difference() {
    const std::vector<uint32_t> a = tile(0x11111111u);
    std::vector<uint32_t> b = a;
    b[2u] ^= 1u;
    b[kLay.slots + 7u] ^= 1u;
    b[2u * kLay.slots + 4u] ^= 1u;
    check(ca::plan_words_differing(one_tile(a), one_tile(a)) == 0u, "a plan differs from itself in 0 words");
    check(ca::plan_words_differing(one_tile(a), one_tile(b)) == 3u, "a key, a slot and a mask word: 3 words differ");
    check(ca::plan_first_difference(one_tile(a), one_tile(b)) == 3u + 2u, "the first of the 3 is still first");
    ca::PlanCardWords two = one_tile(a);
    check(two.add_tile(1u, 1u, 1024u, a.data(), kLay), "a second tile fits");
    check(ca::plan_words_differing(two, one_tile(a)) == 3u + kLay.words, "a shorter plan differs in every word past it");
    ca::PlanCardWords refused;
    check(!refused.add_tile(0u, 0u, 0u, nullptr, kLay), "no tile refused");
    check(ca::plan_words_differing(refused, one_tile(a)) == one_tile(a).words().size(),
          "a plan that refused a tile differs in every word of the longer plan");
    check(ca::plan_words_differing(refused, refused) == 1u, "two refusing plans differ in at least 1 word");
}

// The one thread build runs into slab 0, which already holds the pooled build's words for chunk 0. A card word the
// builder does not write would then show the pooled word again and compare same. Filled with a poison word first, a
// word the builder does not write differs, so the check proves every card word comes from this build alone.
void poison_rebuild() {
    check(ca::plan_poison_word(7u) != ca::plan_poison_word(8u), "two checks in a row poison with other words");
    bool plain = true;
    for (uint64_t n : {0ull, 1ull, 0xFFFFFFull, 0x1000000ull, ~0ull}) {
        const uint32_t w = ca::plan_poison_word(n);
        plain = plain && w != 0u && w != 0xFFFFFFFFu && static_cast<int32_t>(w) > 0;
    }
    check(plain, "a poison word is never 0, never -1 and never an empty slot");
    const std::vector<uint32_t> pooled = tile(0x33333333u);
    const uint32_t skipped = 2u * kLay.slots + 5u;  // a card mask word the faulty builder never writes
    auto rebuild = [&](std::vector<uint32_t> slab) {
        for (uint32_t w = 0u; w < kLay.words; ++w) {
            if (w != skipped) slab[w] = pooled[w];
        }
        return slab;
    };
    check(ca::plan_words_differing(one_tile(pooled), one_tile(rebuild(pooled))) == 0u,
          "without poison a word the builder never writes hides behind the pooled word");
    const std::vector<uint32_t> poisoned(pooled.size(), ca::plan_poison_word(1u));
    check(ca::plan_words_differing(one_tile(pooled), one_tile(rebuild(poisoned))) == 1u,
          "with poison the word the builder never writes differs");
}

void tally() {
    ca::PlanVerifyTally d;
    d.record(false, 10u, 4u);
    d.record(true, 10u, 0u);
    check(d.differing_words() == 4u, "the tally sums the words that differ");
    ca::PlanVerifyTally t;
    check(t.record(true, 10u), "the first comparison reports");
    bool quiet = true;
    for (int i = 2; i < 256; ++i) quiet = quiet && !t.record(true, 10u);
    check(quiet, "comparisons 2 to 255 stay quiet");
    check(t.record(true, 10u), "the 256th reports");
    int lines = 0;
    for (int i = 0; i < 20; ++i) lines += t.record(false, 10u) ? 1 : 0;
    check(lines == 16, "the first 16 that differ report, got " + std::to_string(lines));
    check(t.compared() == 276u && t.differed() == 20u && t.words() == 2760u, "counts of plans, differs, words");
}

void switch_reading() {
    unsetenv("BANZ_TILE_PLAN_VERIFY");
    check(!ca::plan_verify_from_env(), "unset: off");
    for (const char* v : {"0", "", "yes", "true", "11", " 1"}) {
        setenv("BANZ_TILE_PLAN_VERIFY", v, 1);
        check(!ca::plan_verify_from_env(), std::string("'") + v + "': off");
    }
    setenv("BANZ_TILE_PLAN_VERIFY", "1", 1);
    check(ca::plan_verify_from_env(), "'1': on");
    unsetenv("BANZ_TILE_PLAN_VERIFY");
}

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0u;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

void hook_point(const char* path) {
    std::ifstream f(path);
    check(f.good(), std::string("attention file readable: ") + path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    check(count_of(src, "core::attention::plan_verify_on()") == 1u, "the attention file asks the switch once");
    check(count_of(src, "core::attention::plan_first_difference(") == 1u, "the attention file compares once");
    check(count_of(src, "core::attention::plan_words_differing(") == 1u, "the attention file counts every word once");
    const size_t poison = src.find("core::attention::plan_poison_word(");
    const size_t rebuild = src.find("run_worker(0u, 0u, n_qchunks);");
    check(poison != std::string::npos && rebuild != std::string::npos && poison < rebuild,
          "the attention file poisons the rebuild's slab before the one thread build");
    const size_t build = src.find("build_pool->run(n_thr, n_qchunks, run_worker);");
    const size_t call = src.find("core::attention::plan_verify_on()");
    const size_t join = src.find("if (shard_mode && shard_sp) {");
    check(build != std::string::npos && call != std::string::npos && join != std::string::npos,
          "build, check and join found");
    check(build < call && call < join, "the check sits after the build and before the join");
    check(count_of(src, "{kMmeAttnBk, tile_words}") == 0u,
          "the attention file hands the check the words the card reads, not the whole tile with its unread mask rows");
    check(count_of(src, "core::attention::tile_card_words(kMmeAttnBk, bq, kMmeAttnMaskW, tile_words)") == 1u,
          "the attention file names the card's words once: the chunk's bq rows within the tile's room");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_core_tile_plan_verify <attention file>\n");
        return 2;
    }
    card_words();
    order_and_length();
    layout_guard();
    model_build();
    mask_tail_past_rows();
    every_difference();
    poison_rebuild();
    tally();
    switch_reading();
    hook_point(argv[1]);
    std::printf("%s: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
