// Host test of the decode attention's key list: the plain reference the simulator check holds both kernels to
// (kernels/tests/kv_slot_list/slot_list_ref.hpp) against written out rows and, for every position 0 to 4,095 at ring 128, 136
// and 2,176, against model.py's window; negative controls; the switch of the vector kernel
// (banz/core/attention/kv_slot_list.hpp) and the two sides of one chain image (banz/core/chain/image_sides.hpp).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../../kernels/tests/kv_slot_list/slot_list_ref.hpp"
#include "banz/core/attention/kv_slot_list.hpp"
#include "banz/core/attention/kv_slot_list_check.hpp"
#include "banz/core/attention/row_meta.hpp"
#include "banz/core/chain/image_sides.hpp"

namespace {

using banz::core::RowMeta;
using SlotListShape = slot_list::Shape;

constexpr int32_t kDense = 0, kSparse = 1;

// The three outputs of one row.
struct SlotList {
    uint32_t              count = 0u;
    std::vector<int32_t>  page, slot;
    std::vector<uint32_t> mask;
};

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

// The kept entries followed by pad (page 0, slot -1) up to `keys`, with the low `count` mask bits set.
SlotList padded(uint32_t keys, const std::vector<int32_t>& pages, const std::vector<int32_t>& slots) {
    SlotList out;
    out.count = static_cast<uint32_t>(pages.size());
    out.page  = pages;
    out.slot  = slots;
    out.page.resize(keys, 0);
    out.slot.resize(keys, -1);
    out.mask.assign(keys / 32u, 0u);
    for (uint32_t i = 0; i < out.count; ++i) out.mask[i / 32u] |= 1u << (i % 32u);
    return out;
}

bool same(const SlotList& a, const SlotList& b) {
    return a.count == b.count && a.page == b.page && a.slot == b.slot && a.mask == b.mask;
}

SlotList run(const SlotListShape& shape, const RowMeta& meta, int32_t slot, const std::vector<int32_t>& list,
             const std::vector<int32_t>& table) {
    if (!slot_list::shape_ok(shape)) return {};  // the kernels write nothing
    const slot_list::Row row = slot_list::row_of(shape, {meta.keys, meta.q_pos, meta.listed, slot, list.data(), uint32_t(list.size()),
                                                         table.data(), uint32_t(table.size())});
    return padded(shape.keys, row.page, row.slot);
}

struct Case {
    const char*          name;
    SlotListShape        shape;
    RowMeta              meta;   // keys (kv_len), q_pos, tree, listed
    int32_t              slot;
    std::vector<int32_t> list;
    std::vector<int32_t> table;
    std::vector<int32_t> pages;  // the kept entries, in order
    std::vector<int32_t> slots;
};

// K 128, window 4, ring 6 rows of 3 chat slots, pages of 4 rows, 10 pages. Slot 1's ring page word is ~1 = -2.
constexpr SlotListShape kSmall{128u, kSparse, 4, 6, 3, 4, 10};
const std::vector<int32_t> kTable{7, -1, 12, 3, 5};  // block 1 unmapped, block 2 past the 10 pages
// Index 4 on are the picks (entry e is compressed row e - 4): unsorted, past kv_len 24, -1, unmapped, past the pages;
// listed 10 leaves 17 and 2 unread.
const std::vector<int32_t> kPicks{0, 0, 0, 0, 4, 9, 23, 30, -1, 13, 17, 2};

SlotListShape with_mode(SlotListShape s, int32_t mode) {
    s.mode = mode;
    return s;
}

SlotListShape with_pages(SlotListShape s, int32_t page_rows) {
    s.page_rows = page_rows;
    return s;
}

std::vector<Case> window_cases() {
    const std::vector<int32_t> w4(4, 0);
    const SlotListShape dense = with_mode(kSmall, kDense);
    return {
        {"window layer, ring wraps", kSmall, {4, 13, 0u, 4}, 1, w4, kTable, {-2, -2, -2, -2}, {4, 5, 0, 1}},
        {"prompt start", kSmall, {4, 2, 0u, 4}, 1, w4, kTable, {-2, -2, -2}, {0, 1, 2}},
        {"listed under the window: the loop counts ring slots", kSmall, {4, 2, 0u, 3}, 1, w4, kTable, {-2, -2},
         {0, 1}},
        {"dense row shorter than the window", dense, {2, 2, 0u, 0}, 1, {}, kTable, {-2, -2}, {0, 1}},
        {"inactive row", kSmall, {24, -1, 0u, 10}, 1, kPicks, kTable, {}, {}},
        {"slot past the ring's slots", kSmall, {24, 40, 0u, 10}, 3, kPicks, kTable, {7, 5}, {0, 3}},
        {"padding row, slot -1", kSmall, {24, 40, 0u, 10}, -1, kPicks, kTable, {7, 5}, {0, 3}},
    };
}

std::vector<Case> page_cases() {
    const SlotListShape no_window{128u, kSparse, 0, 0, 3, 4, 10};
    const std::vector<int32_t> w4(4, 0);
    return {
        {"picks: unsorted, -1, past kv_len, unmapped, past the pages", kSmall, {24, 40, 0u, 10}, 1, kPicks, kTable,
         {-2, -2, -2, -2, 7, 5}, {1, 2, 3, 4, 0, 3}},
        {"block past the table, -1 at the end", kSmall, {44, 100, 0u, 7}, 1, {0, 0, 0, 0, 28, 19, -1}, kTable,
         {-2, -2, -2, -2, 3}, {1, 2, 3, 4, 3}},
        {"pages of 3 rows", with_pages(kSmall, 3), {24, 40, 0u, 10}, 1, kPicks, kTable, {-2, -2, -2, -2, 7, 3},
         {1, 2, 3, 4, 0, 0}},
        {"no pages (window layer)", with_pages(kSmall, 0), {24, 40, 0u, 10}, 1, kPicks, kTable, {-2, -2, -2, -2},
         {1, 2, 3, 4}},
        {"row past the list's rows", kSmall, {24, 40, 0u, 10}, 1, {}, kTable, {}, {}},
        {"row past the table's rows", kSmall, {24, 40, 0u, 10}, 1, kPicks, {}, {-2, -2, -2, -2}, {1, 2, 3, 4}},
        {"no window (paged pool only)", no_window, {8, 40, 0u, 3}, 1, {5, -1, 2}, {7, 3}, {3, 7}, {1, 2}},
        {"kv_len of the window alone: picks unread", kSmall, {4, 13, 0u, 12}, 1, kPicks, kTable, {-2, -2, -2, -2},
         {4, 5, 0, 1}},
    };
}

void run_written_cases() {
    std::vector<Case> cases = window_cases();
    const std::vector<Case> pages = page_cases();
    cases.insert(cases.end(), pages.begin(), pages.end());
    for (const Case& c : cases) {
        const SlotList got = run(c.shape, c.meta, c.slot, c.list, c.table);
        check(same(got, padded(c.shape.keys, c.pages, c.slots)), std::string("written case: ") + c.name);
    }
}

// Rows longer than K: a dense row of 200 compressed rows and a sparse row listing all 200 keep the window and the
// compressed rows 0 to 123 in order, then stop at K.
void run_long_cases() {
    std::vector<int32_t> table(50), list(204);
    for (int32_t lb = 0; lb < 50; ++lb) table[static_cast<size_t>(lb)] = lb % 10;
    for (int32_t j = 0; j < 204; ++j) list[static_cast<size_t>(j)] = j;
    std::vector<int32_t> pages{-2, -2, -2, -2}, slots{1, 2, 3, 4};
    for (int32_t ci = 0; ci < 124; ++ci) {
        pages.push_back((ci / 4) % 10);
        slots.push_back(ci % 4);
    }
    const SlotList want = padded(128u, pages, slots);
    const SlotList dense = run(with_mode(kSmall, kDense), {204, 1000, 0u, 0}, 1, {}, table);
    const SlotList wide  = run(kSmall, {204, 1000, 0u, 204}, 1, list, table);
    check(same(dense, want), "dense row longer than K stops at K");
    check(same(wide, want), "list wider than K stops at K");
}

// A shape the kernel refuses writes nothing: K not a multiple of 128, under 128, over 8,192, or an unknown mode.
void run_refused_shapes() {
    for (const uint32_t keys : {0u, 64u, 200u, 8320u}) {
        SlotListShape s = kSmall;
        s.keys          = keys;
        const SlotList got = run(s, {24, 40, 0u, 10}, 1, kPicks, kTable);
        check(!slot_list::shape_ok(s) && got.count == 0u && got.page.empty() && got.mask.empty(),
              "refused K " + std::to_string(keys));
    }
    const SlotListShape bad_mode = with_mode(kSmall, 2);
    check(!slot_list::shape_ok(bad_mode) && run(bad_mode, {24, 40, 0u, 10}, 1, kPicks, kTable).page.empty(),
          "refused mode 2");
    SlotListShape most = kSmall;
    most.keys          = 8192u;
    check(slot_list::shape_ok(kSmall) && slot_list::shape_ok(most), "K 128 and 8,192 taken");
}

// model.py get_window_topk_idxs at a decode step (model.py:421-424): the window's ring slots oldest first, -1 for a slot
// past the position.
std::vector<int32_t> model_window(uint32_t window, int32_t position) {
    std::vector<int32_t> list(window, -1);
    const uint32_t oldest = static_cast<uint32_t>(position) % window + 1u;
    for (uint32_t i = 0; i < window; ++i) {
        const auto slot = static_cast<int32_t>((oldest + i) % window);
        list[i]         = slot > position ? -1 : slot;
    }
    return list;
}

// The ring rows the attention reads for model.py's list: slot e of the row at q is the position q - ((q - e) mod
// window), kept at that position's row of the ring (mla_dsa_attn_decode_bf16.c mla_dsv4_ring_key).
std::vector<int32_t> model_ring_rows(uint32_t window, uint32_t ring, int32_t q) {
    std::vector<int32_t> rows;
    for (const int32_t e : model_window(window, q)) {
        if (e < 0) continue;
        const auto back = static_cast<int32_t>(static_cast<uint32_t>(q - e) % window);
        rows.push_back((q - back) % static_cast<int32_t>(ring));
    }
    return rows;
}

// Positions 0 to 4,095 whose window rows differ from model.py's, the model's rows taken at ring `model_ring`.
int window_mismatches(uint32_t ring, uint32_t model_ring) {
    constexpr uint32_t kWindow = 128u;
    const SlotListShape shape{128u, kSparse, int32_t(kWindow), int32_t(ring), 1, 0, 0};
    const std::vector<int32_t> list(kWindow, 0);
    int bad = 0;
    for (int32_t q = 0; q < 4096; ++q) {
        const SlotList got = run(shape, {static_cast<int32_t>(kWindow), q, 0u, static_cast<int32_t>(kWindow)}, 0,
                                 list, {});
        const std::vector<int32_t> want = model_ring_rows(kWindow, model_ring, q);
        if (!same(got, padded(128u, std::vector<int32_t>(want.size(), ~0), want))) ++bad;
    }
    return bad;
}

void run_window_rows() {
    for (const uint32_t ring : {128u, 136u, 2176u}) {
        check(window_mismatches(ring, ring) == 0, "window rows equal model.py at ring " + std::to_string(ring));
    }
}

// The compares bite: one pick dropped, or the model's ring one row off, must show.
void run_negative_controls() {
    std::vector<int32_t> dropped = kPicks;
    dropped[6] = -1;  // the pick 23, kept as page 5 row 3
    const SlotList got = run(kSmall, {24, 40, 0u, 10}, 1, dropped, kTable);
    check(!same(got, padded(128u, {-2, -2, -2, -2, 7, 5}, {1, 2, 3, 4, 0, 3})), "control: a dropped pick shows");
    check(window_mismatches(136u, 137u) > 0, "control: the ring one row off shows");
}

// The kernel a start loads and the one a step runs, by the switch and by turns.
void run_switch() {
    namespace core = banz::core;
    check(std::string(core::kSlotListVectorKernel) == "banz_kv_slot_list_i32", "the vector kernel's name");
    check(!core::slot_list_vector() && core::slot_list_needs(false) && !core::slot_list_needs(true),
          "off by default: only the scalar kernel is loaded and run");
    std::string why;
    check(core::g_slot_list_turns.open("0", "1", why), "takes turns: " + why);
    check(core::slot_list_needs(false) && core::slot_list_needs(true), "by turns both kernels are loaded");
    core::g_slot_list_turns.turn(1u);
    check(core::slot_list_vector(), "side 1 runs the vector kernel");
    core::g_slot_list_turns.turn(0u);
    check(!core::slot_list_vector(), "side 0 runs the scalar kernel");
    core::SlotListProof proof("test");
    for (int i = 0; i < 3; ++i) proof.step(6u, i == 1);
    check(proof.steps(false) == 2u && proof.steps(true) == 1u, "the proof counts each kernel's steps");
    core::g_slot_list_turns.close();
    proof.step(6u, false);
    check(proof.steps(false) == 2u, "no proof line and no count in a start without the vector kernel");
    check(!core::g_slot_list_turns.open("0", "2", why), "a value that is not 0 or 1 is refused");
}

// Two compiled forms of a chain: the words that differ, written side by side into one image.
void run_image_sides() {
    using banz::core::chain::ImageSides;
    std::vector<uint8_t> a(64u, 7u), b = a, img;
    b[8] = 1u, b[41] = 2u;
    img = a;
    ImageSides  s;
    std::string err;
    check(s.empty() && ImageSides::between(a, b, s, err) && s.words() == 2u, "two words differ");
    s.put(img.data(), true);
    check(img == b, "side 1 written");
    img[20] = 9u;  // a word both sides share, patched by the step
    s.put(img.data(), false);
    check(img[8] == a[8] && img[41] == a[41] && img[20] == 9u, "side 0 written, shared words left alone");
    b.resize(68u);
    check(!ImageSides::between(a, b, s, err) && !err.empty(), "images of two sizes are refused");
    check(!ImageSides::between(a, a, s, err), "equal images are refused: the turns would compare one form with itself");
}

// The card check: the switch, where two launches' lists differ, and the line that says it.
void run_card_check() {
    namespace core = banz::core;
    check(core::slot_list_check_steps(nullptr) == 0u && core::slot_list_check_steps("") == 0u && core::slot_list_check_steps("0") == 0u &&
              core::slot_list_check_steps("x") == 0u && core::slot_list_check_steps("-1") == 0u && core::slot_list_check_steps("3") == 3u,
          "the check's switch: a count of steps, all else off");
    core::SlotLists want(7u, 128u);
    for (size_t i = 0u; i < want.page.size(); ++i) want.page[i] = int32_t(i), want.slot[i] = int32_t(i % 64u);
    core::SlotLists got = want;
    core::SlotListTally t;
    t.add(3, core::slot_list_diff(want, got, 7u, 128u, 3u));
    check(t.line("k", 0u, 7u) == "[SLOT_LIST_CHECK] rank=0 rows=7 kernel=k lists=1 wrong=0 EQUAL", "equal lists: " + t.line("k", 0u, 7u));
    got.page[2u * 128u + 5u] = -9, got.slot[5u * 128u] = 77, got.mask[5u * 4u + 1u] = 1u, got.mask[6u * 4u] = 2u;
    const core::SlotListDiff d = core::slot_list_diff(want, got, 7u, 128u, 3u);
    check(d.rows_wrong == 3u && d.entries == 2u && d.mask_words == 2u && d.row == 2u && d.entry == 5u && d.got_page == -9 &&
              d.want_page == 261 && d.wrong_at == std::vector<uint32_t>({1u, 0u, 2u}) && d.rows_at == std::vector<uint32_t>({3u, 2u, 2u}),
          "rows 2, 5 and 6 differ, told by their place in boxes of 3");
    t.add(8, d);
    check(t.lists == 2u && t.lists_wrong == 1u && t.layer == 8 &&
              t.line("k", 1u, 7u).find("wrong=1 DIFFER first: layer 8 row 2 entry 5 page -9 for 261 slot 5 for 5; entries 2 mask words 2; "
                                       "wrong rows by place in the box 1/3 0/2 2/2") != std::string::npos,
          "the line: " + t.line("k", 1u, 7u));
    got = want, got.mask[0] = 4u;
    check(core::slot_list_diff(want, got, 7u, 128u, 3u).entry == 128u, "only the mask differs: entry = keys");
}

}  // namespace

int main() {
    run_written_cases();
    run_long_cases();
    run_refused_shapes();
    run_window_rows();
    run_negative_controls();
    run_switch();
    run_image_sides();
    run_card_check();
    std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
