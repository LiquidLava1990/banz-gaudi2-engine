// A/B of the key list kernels of the decode attention in the vendor TPC simulator: banz_dsv4_dd_kv_keylist (scalar,
// live) against banz_kv_slot_list_i32 (vectors, BANZ_KV_SLOT_LIST_VECTOR) on the same seven tensors and eight scalars.
// Pages [K, R], slots [K, R] and mask words [K / 32, R] must be equal byte for byte, and both must hold what the plain
// C++ form of the contract (slot_list_ref.hpp) gives; every output starts as 0x5A bytes, so a byte one kernel leaves shows too.
// The boxes are the engine's: ceil(R / 24) rows a core. Bundles: the busiest core of each (a simulator count, guidance).
//   test_kv_slot_list                                         prints the case names
//   test_kv_slot_list <sim .so> <live.o> <vector.o> <case> <seed>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"
#include "slot_list_ref.hpp"

namespace {

using Rng = std::mt19937;

struct Case {
    std::string name;
    uint32_t    R = 6u, K = 640u;
    int32_t     mode = 1, window = 128, ring = 128, chats = 24, page_rows = 64, pages = 512;
    uint32_t    blocks = 256u, width = 640u;  // table and list entries of a row
    std::string data = "live";
    uint32_t    spare = 0u;  // entries an output row has past K (mask words: spare / 32)
    uint32_t    seen = 0u;   // rows the list and the table tensors hold less than R
};

int32_t below(Rng& g, int32_t n) { return n <= 0 ? 0 : int32_t(g() % uint32_t(n)); }

Case shape(const char* name, uint32_t R, int32_t ring, int32_t page_rows, const char* data) {
    Case c;
    c.name = name, c.R = R, c.ring = ring, c.page_rows = page_rows, c.data = data;
    return c;
}

// The live shapes: every row count of a step, both rings, both page sizes, every kind of row.
void live_cases(std::vector<Case>& out) {
    for (uint32_t R : {1u, 2u, 6u, 8u, 12u, 24u, 25u, 48u, 72u, 96u}) {
        for (int32_t ring : {128, 136}) {
            for (int32_t page : {64, 128}) {
                for (const char* data : {"live", "holes", "mixed"}) {
                    Case c = shape("", R, ring, page, data);
                    c.name = "r" + std::to_string(R) + "_g" + std::to_string(ring) + "_p" + std::to_string(page) + "_" + data;
                    out.push_back(c);
                }
            }
        }
    }
    // The row counts between them: three to six rows a core, whole boxes and a short last one.
    for (uint32_t R : {54u, 60u, 66u, 78u, 84u, 90u, 144u}) {
        for (const char* data : {"live", "mixed"}) {
            Case c = shape("", R, 128, 64, data);
            c.name = "r" + std::to_string(R) + "_g128_p64_" + data;
            out.push_back(c);
        }
    }
}

template <typename Edit>
void add(std::vector<Case>& out, const char* name, uint32_t R, const char* data, Edit edit) {
    Case c = shape(name, R, 136, 64, data);
    edit(c);
    out.push_back(c);
}

// The edges of the contract; each name says which.
void edge_cases(std::vector<Case>& out) {
    add(out, "cut_list", 6u, "holes", [](Case& c) { c.K = 256u; });
    add(out, "cut_full", 24u, "live", [](Case& c) { c.K = 384u; });
    add(out, "cut_in_window", 6u, "live", [](Case& c) { c.window = 200, c.K = 128u, c.ring = 210; });
    add(out, "cut_dense", 12u, "mixed", [](Case& c) { c.mode = 0, c.K = 256u; });
    add(out, "dense_256", 6u, "short", [](Case& c) { c.mode = 0, c.K = 256u; });
    add(out, "dense_640", 48u, "short", [](Case& c) { c.mode = 0; });
    add(out, "dense_past_table", 6u, "live", [](Case& c) { c.mode = 0, c.blocks = 3u; });
    add(out, "no_window", 8u, "mixed", [](Case& c) { c.window = 0, c.ring = 0, c.chats = 0; });
    add(out, "no_pages", 24u, "mixed", [](Case& c) { c.page_rows = 0; });
    add(out, "no_pool", 6u, "mixed", [](Case& c) { c.pages = 0; });
    add(out, "page_48", 12u, "holes", [](Case& c) { c.page_rows = 48; });
    add(out, "page_7_long", 6u, "long", [](Case& c) { c.page_rows = 7, c.blocks = 4096u; });
    add(out, "page_16", 8u, "mixed", [](Case& c) { c.page_rows = 16, c.blocks = 640u; });
    add(out, "page_1", 6u, "holes", [](Case& c) { c.page_rows = 1, c.blocks = 5000u; });
    add(out, "window_100", 12u, "mixed", [](Case& c) { c.window = 100, c.ring = 117; });
    add(out, "window_64", 6u, "holes", [](Case& c) { c.window = 64, c.ring = 64; });
    add(out, "window_3", 6u, "mixed", [](Case& c) { c.window = 3, c.ring = 5, c.width = 77u; });
    add(out, "ring_2176", 48u, "mixed", [](Case& c) { c.ring = 2176; });
    add(out, "keys_128", 24u, "mixed", [](Case& c) { c.K = 128u, c.width = 128u; });
    add(out, "keys_8192", 2u, "long", [](Case& c) { c.K = 8192u, c.width = 8192u, c.blocks = 2048u; });
    add(out, "list_wider", 6u, "holes", [](Case& c) { c.width = 1000u; });
    add(out, "table_65", 6u, "holes", [](Case& c) { c.blocks = 65u; });
    add(out, "table_1", 6u, "mixed", [](Case& c) { c.blocks = 1u; });
    add(out, "chat_160k", 6u, "long", [](Case& c) { c.blocks = 2560u; });
    add(out, "chat_1m", 2u, "long", [](Case& c) { c.blocks = 16384u; });
    add(out, "far_position", 6u, "far", [](Case&) {});
    add(out, "past_rows", 12u, "past", [](Case&) {});
    add(out, "all_idle", 24u, "idle", [](Case&) {});
    add(out, "unsorted", 12u, "unsorted", [](Case&) {});
    add(out, "spare_columns", 12u, "mixed", [](Case& c) { c.spare = 192u; });
    add(out, "spare_columns_rows", 90u, "mixed", [](Case& c) { c.spare = 192u; });
    add(out, "fewer_rows", 24u, "holes", [](Case& c) { c.seen = 5u; });
    add(out, "keys_200_refused", 6u, "live", [](Case& c) { c.K = 200u; });
    add(out, "mode_2_refused", 6u, "live", [](Case& c) { c.mode = 2; });
}

std::vector<Case> all_cases() {
    std::vector<Case> out;
    live_cases(out);
    edge_cases(out);
    return out;
}

struct Tables {
    std::vector<int32_t> slots, meta, list, table;
};

// Rows of the kinds "mixed" holds: idle rows, chats outside the ring, starts of a prompt, short lists among full ones.
std::string kind_of(const Case& c, Rng& g) {
    if (c.data != "mixed") return c.data;
    static const char* const kinds[] = {"live", "holes", "idle", "bad_slot", "early", "short", "empty", "live"};
    return kinds[g() % 8u];
}

int32_t position_of(const std::string& kind, Rng& g) {
    if (kind == "idle") return -1;
    if (kind == "early") return below(g, 200);
    if (kind == "far") return 0x7FFFFF00 + below(g, 200);
    if (kind == "long") return 1000000 + below(g, 5000);
    return 9000 + below(g, 50000);
}

int32_t stored_rows(const Case& c, const std::string& kind, Rng& g) {
    const int32_t held = int32_t(c.blocks) * std::max(1, c.page_rows);
    if (kind == "early") return below(g, 40);
    if (kind == "short") return below(g, std::max(1, int32_t(c.K) - c.window + 1));
    if (kind == "empty") return 0;
    if (kind == "past") return held / 8 * 3;  // ends inside a vector of 64 pages, which the vector kernel reads whole
    // Mostly inside the table; "holes" rows reach past its end.
    return kind == "holes" ? held + held / 9 : held - below(g, std::max(1, held / 7));
}

// The list of one row from entry `window` on: ascending picks as the index emits them, -1 behind them. "holes" rows list a
// few rows past the kept ones (most of them past the table too), "past" rows many that the table still maps.
void fill_list(const Case& c, const std::string& kind, int32_t rows, int32_t listed, Rng& g, int32_t* list) {
    for (uint32_t i = 0u; i < c.width; ++i) list[i] = below(g, 1 << 20);  // the window's part is never read
    const int32_t        beyond = kind == "holes" ? 9 : kind == "past" ? rows / 4 : 0;
    std::vector<int32_t> picks;
    for (int32_t i = c.window; i < int32_t(c.width); ++i) picks.push_back(c.window + below(g, rows + beyond));
    if (kind != "unsorted") std::sort(picks.begin(), picks.end());
    for (size_t i = 0u; i < picks.size(); ++i) {
        const bool hole = (kind == "holes" && g() % 11u == 0u) || int32_t(i) + c.window >= listed + 2;
        list[size_t(c.window) + i] = hole ? -1 - below(g, 3) : (kind == "holes" && g() % 37u == 0u) ? below(g, c.window) : picks[i];
    }
}

void fill_row(const Case& c, uint32_t r, Rng& g, Tables& t) {
    const std::string kind = kind_of(c, g);
    const int32_t     rows = stored_rows(c, kind, g);
    int32_t*          meta = t.meta.data() + 4u * r;
    meta[0] = c.window + rows;
    meta[1] = position_of(kind, g);
    meta[2] = int32_t(g());  // the tree word: neither kernel reads it
    meta[3] = std::min(int32_t(c.width) + (kind == "holes" ? 40 : 0), c.window + (kind == "short" ? rows / 2 : rows));
    if (kind == "early" && r % 2u == 1u) meta[3] = meta[0] = std::max(1, c.window / 2);
    t.slots[r] = kind == "bad_slot" ? (r % 2u == 0u ? -1 : c.chats) : below(g, c.chats);
    fill_list(c, kind, rows, meta[3], g, t.list.data() + size_t(c.width) * r);
    for (uint32_t b = 0u; b < c.blocks; ++b) {
        const bool bad = kind == "holes" && g() % 9u == 0u;
        t.table[size_t(c.blocks) * r + b] = bad ? (g() % 2u == 0u ? -1 : c.pages + below(g, 3)) : below(g, c.pages);
    }
}

Tables make_tables(const Case& c, uint32_t seed) {
    Rng    g(0x51D0u + 977u * seed + 31u * c.R + c.K + uint32_t(c.page_rows));
    Tables t;
    t.slots.assign(c.R, -1);
    t.meta.assign(size_t(4u) * c.R, 0);
    t.list.assign(size_t(c.width) * c.R, -1);
    t.table.assign(size_t(c.blocks) * c.R, -1);
    for (uint32_t r = 0u; r < c.R; ++r) fill_row(c, r, g, t);
    return t;
}

slot_list::Shape shape_of(const Case& c) {
    return {c.K, c.mode, c.window, c.ring, c.chats, c.page_rows, c.pages};
}

// What row r must hold (slot_list_ref.hpp); the list and the table end `seen` rows early.
slot_list::Row row_of(const Case& c, const Tables& t, uint32_t r) {
    const int32_t* m    = t.meta.data() + 4u * r;
    const bool     held = r < c.R - c.seen;
    return slot_list::row_of(shape_of(c), {m[0], m[1], m[3], t.slots[r], t.list.data() + size_t(c.width) * r, held ? c.width : 0u,
                                           t.table.data() + size_t(c.blocks) * r, held ? c.blocks : 0u});
}

struct Outs {
    int page = -1, slot = -1, mask = -1;
};

simab::Bench make_bench(const Case& c, const Tables& t, Outs& o) {
    using simab::ten;
    simab::Bench   b;
    const uint32_t cols = c.K + c.spare, words = cols / 32u, seen = c.R - c.seen;
    const int slots = simab::add_vec(b, t.slots, false), meta = simab::add_vec(b, t.meta, false);
    const int list = simab::add_vec(b, t.list, false), table = simab::add_vec(b, t.table, false);
    o.page = simab::add_out(b, size_t(cols) * c.R * 4u);
    o.slot = simab::add_out(b, size_t(cols) * c.R * 4u);
    o.mask = simab::add_out(b, size_t(words) * c.R * 4u);
    constexpr tsim::Dt I = tsim::Dt::I32;
    b.launch.tensors = {ten(slots, I, {c.R, 1u}), ten(meta, I, {4u, c.R}), ten(list, I, {c.width, seen}),
                        ten(table, I, {c.blocks, seen}), ten(o.page, I, {cols, c.R}), ten(o.slot, I, {cols, c.R}),
                        ten(o.mask, I, {words, c.R})};
    b.launch.srfs = {c.R, c.K, uint32_t(c.mode), uint32_t(c.window), uint32_t(c.ring), uint32_t(c.chats),
                     uint32_t(c.page_rows), uint32_t(c.pages)};
    b.launch.grid = {c.R, 1u, 1u, 1u, 1u};
    return b;
}

// Every box of the launch; the busiest core's count.
uint64_t run(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, uint32_t rows) {
    const uint32_t box  = (rows + 23u) / 24u;
    uint64_t       most = 0u;
    for (uint32_t r = 0u; r < rows; r += box) most = std::max(most, simab::run_box(api, b, text, r, std::min(box, rows - r)));
    return most;
}

const int32_t* words_of(const simab::Bench& b, int region) {
    return reinterpret_cast<const int32_t*>(b.mem.regions[size_t(region)].data());
}

// Rows of `b` that are not what the contract gives; the kept entries are added to `kept`.
uint32_t wrong_rows(const Case& c, const Tables& t, const simab::Bench& b, const Outs& o, uint64_t& kept) {
    if (!slot_list::shape_ok(shape_of(c))) return 0u;  // refused: the compare against the fill says it
    const size_t cols = c.K + c.spare;
    uint32_t     bad  = 0u;
    for (uint32_t r = 0u; r < c.R; ++r) {
        const auto     want = row_of(c, t, r);
        const size_t   n    = want.page.size();
        const int32_t *page = words_of(b, o.page) + cols * r, *slot = words_of(b, o.slot) + cols * r;
        const int32_t* mask = words_of(b, o.mask) + cols / 32u * r;
        bool           ok   = true;
        for (size_t i = 0u; i < c.K; ++i) {
            ok = ok && page[i] == (i < n ? want.page[i] : 0) && slot[i] == (i < n ? want.slot[i] : -1) &&
                 ((uint32_t(mask[i / 32u]) >> (i % 32u)) & 1u) == (i < n ? 1u : 0u);
        }
        bad += ok ? 0u : 1u;
        kept += n;
    }
    return bad;
}

int compare(const Case& c, const char* const* argv) {
    tsim::Api api;
    api.load(argv[1]);
    const auto   live = tsim::elf_text(argv[2]), vec = tsim::elf_text(argv[3]);
    const Tables t = make_tables(c, uint32_t(std::atoi(argv[5])));
    Outs         o;
    simab::Bench a = make_bench(c, t, o), b = make_bench(c, t, o);
    const uint64_t na = run(api, a, live, c.R), nb = run(api, b, vec, c.R);
    size_t         first = 0u;
    uint64_t       kept = 0u, same = 0u;
    const size_t   diff  = simab::diff_bytes(a, b, &first);
    const uint32_t bad_a = wrong_rows(c, t, a, o, same), bad_b = wrong_rows(c, t, b, o, kept);
    const bool     clean = simab::clean(a) && simab::clean(b);
    const bool     ok    = diff == 0u && bad_a == 0u && bad_b == 0u && clean && vec.size() < 65536u;
    std::printf("case %s seed %s rows %u keys %u kept %llu live %llu vector %llu text %zu diff %zu first %zx wrong rows %u %u %s\n",
                c.name.c_str(), argv[5], c.R, c.K, (unsigned long long)kept, (unsigned long long)na, (unsigned long long)nb,
                vec.size(), diff, first, bad_a, bad_b, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<Case> cases = all_cases();
    if (argc == 1) {
        for (const Case& c : cases) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    const auto it = argc != 6 ? cases.end() : std::find_if(cases.begin(), cases.end(), [&](const Case& c) { return c.name == argv[4]; });
    if (it == cases.end()) {
        std::fprintf(stderr, "usage: test_kv_slot_list <sim> <live.o> <vector.o> <case> <seed>\n");
        return 2;
    }
    return compare(*it, argv);
}
