// SPDX-License-Identifier: Apache-2.0
// The host RAM tier (banz/core/kv_host.hpp) over pages laid out in several paged regions (banz/core/kv_host_regions.hpp),
// the form of full size chat pages: card bytes go out to host frames and come back into other card pages byte for byte,
// copies finish late and read their source only then. Cases: out and back, a cancel in the middle, a chat that returns
// while it still goes out, a full store.
#include "banz/core/kv_host_regions.hpp"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kh = banz::core::kvhost;

constexpr uint32_t kPage = 128u, kSlots = 2u, kSlice = 8u, kRing = 256u, kPagesA = 5u;
constexpr uint64_t kWinVa = 0x3000u, kHostVa = 0x10u, kCardBytes = 0x4000u;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failed;
}

// Three regions as a full size page has them: a kv source behind ring rows (stride past its slice) with its blocks in
// reverse order, an index key pool (identity), and a third with a shuffled table.
std::vector<kh::PagedRegion> regions() {
    return {{0x100u, 96u, kSlice, 10u, {7, 6, 5, 4, 3, 2, 1, 0}},
            {0x1000u, 32u, kSlice, kSlice, {}},
            {0x2000u, 24u, kSlice, 12u, {3, 9, 1, 4, 11, 0, 2, 8}}};
}

// One rank's card and host RAM as bytes; a copy moves its bytes when it completes.
struct FakeCard {
    struct Op {
        kh::Dir   dir;
        kh::Piece piece;
    };
    std::vector<kh::PagedRegion>  regs  = regions();
    uint64_t                      frame = kh::page_bytes(regs);
    std::vector<uint8_t>          card  = std::vector<uint8_t>(kCardBytes);
    std::vector<uint8_t>          host;
    std::array<std::deque<Op>, 2> ops;
    std::array<uint64_t, 2>       issued{}, finished{};

    explicit FakeCard(uint32_t frames) : host(size_t(kHostVa + frames * frame)) {}

    void advance(size_t most) {
        for (const kh::Dir d : {kh::kRestore, kh::kSpill}) {
            for (size_t n = 0u; n < most && !ops[d].empty(); ++n) {
                const kh::Piece p = ops[d].front().piece;
                ops[d].pop_front();
                ++finished[d];
                uint8_t* c = card.data() + p.card_va;
                uint8_t* h = host.data() + p.host_va;
                d == kh::kSpill ? std::copy_n(c, p.bytes, h) : std::copy_n(h, p.bytes, c);
            }
        }
    }
    bool idle() { return true; }
    void pieces(const kh::Job& j, std::vector<kh::Piece>& out) const {
        const uint64_t frame_va = kHostVa + uint64_t(j.frames.front()) * frame;
        if (j.end == 0u) return kh::page_pieces(regs, j.page, frame_va, out);
        out.push_back({kWinVa + j.slot * frame, frame_va, frame});
    }
    bool submit(kh::Dir d, const kh::Piece& p, uint64_t& target, std::string& err) {
        if (p.card_va + p.bytes > card.size() || p.host_va + p.bytes > host.size()) return (err = "piece out of range", false);
        ops[d].push_back({d, p});
        target = ++issued[d];
        return true;
    }
    bool reached(kh::Dir d, uint64_t target) const { return finished[d] >= target; }
    bool wait(kh::Dir d, uint64_t target, std::string&) {
        while (finished[d] < target) advance(1u);
        return true;
    }

    // The bytes of card page `page` region by region, then the slot's window.
    std::vector<uint8_t> page_bytes_of(uint32_t page) const {
        std::vector<uint8_t> out;
        for (const kh::PagedRegion& g : regs) {
            const uint64_t va = kh::block_va(g, page);
            out.insert(out.end(), card.begin() + std::ptrdiff_t(va), card.begin() + std::ptrdiff_t(va + g.block_bytes));
        }
        return out;
    }
    std::vector<uint8_t> window_of(uint32_t slot) const {
        const auto at = card.begin() + std::ptrdiff_t(kWinVa + slot * frame);
        return {at, at + std::ptrdiff_t(frame)};
    }
};

struct Rig {
    kh::Store<kPage> store;
    FakeCard         card;
    kh::Lane         lane;
    std::mt19937     rng{1214u};
    std::string      err;

    explicit Rig(uint32_t frames) : card(frames) {
        store.init(kSlots, frames, 1u, kRing, card.frame);
        for (uint8_t& b : card.card) b = uint8_t(rng());
    }
    static uint32_t page(uint32_t slot, uint32_t p) { return slot * kSlice + p; }

    // One crew order: the lane pumps (alone: waits for what it sent) and the store settles what finished.
    void order(uint64_t cap, bool alone) {
        check(lane.pump(card, store.queues(), cap, alone, err), "a pump: " + err);
        store.retire({lane.done(kh::kSpill), lane.done(kh::kRestore)});
    }
    void drain() {
        for (int i = 0; i < 64 && store.pending(); ++i) order(1u << 20u, true);
        check(!store.pending(), "copies left after the drain");
    }
    void save(uint32_t slot, const std::vector<int32_t>& ids) {
        store.save_pages(slot, ids, [slot](uint32_t p) { return page(slot, p); });
        store.save_window(slot, uint32_t(ids.size()), uint32_t(ids.size()));
    }
    void scramble() {
        for (uint8_t& b : card.card) b = uint8_t(rng());
    }
};

std::vector<int32_t> chat_ids(int32_t seed, uint32_t pages) {
    std::vector<int32_t> ids(size_t(pages) * kPage);
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = seed * 100000 + int32_t(i);
    return ids;
}

// Slot 0's chat goes out, the card bytes change, it comes back into slot 1 byte for byte.
void check_out_back_equal() {
    Rig                       rig(16u);
    const std::vector<int32_t> ids = chat_ids(1, kPagesA);
    check(kh::regions_fault(rig.card.regs).empty(), "regions refused: " + kh::regions_fault(rig.card.regs));
    std::vector<std::vector<uint8_t>> before;
    for (uint32_t p = 0u; p < kPagesA; ++p) before.push_back(rig.card.page_bytes_of(Rig::page(0u, p)));
    const std::vector<uint8_t> window = rig.card.window_of(0u);
    rig.save(0u, ids);
    rig.drain();
    rig.scramble();
    const kh::Store<kPage>::Match m = rig.store.find(ids, uint32_t(ids.size()));
    check(m.tokens == kPagesA * kPage, "out and back: found " + std::to_string(m.tokens) + " tokens");
    rig.store.restore(1u, m, [](uint32_t p) { return Rig::page(1u, p); });
    rig.drain();
    check(rig.store.restored(1u), "out and back: slot 1 not restored");
    for (uint32_t p = 0u; p < kPagesA; ++p) {
        check(rig.card.page_bytes_of(Rig::page(1u, p)) == before[p], "out and back: page " + std::to_string(p) + " differs");
    }
    check(rig.card.window_of(1u) == window, "out and back: window differs");
}

// A chat cut back to nothing while its pages are half sent: nothing of it is found, and every frame comes back.
void check_cancel_mid() {
    constexpr uint32_t kFrames = kPagesA + 1u;
    Rig                rig(kFrames);
    const std::vector<int32_t> ids = chat_ids(2, kPagesA);
    rig.save(0u, ids);
    rig.order(rig.card.frame, false);  // the first page's pieces in flight, the rest queued
    rig.card.advance(1u);
    rig.store.release(0u, 0u);
    rig.drain();
    check(rig.store.find(ids, uint32_t(ids.size())).tokens == 0u, "cancel: a dropped chat is found");
    check(rig.store.stats().dropped_copies > 0u, "cancel: no copy was dropped");
    const std::vector<int32_t> next = chat_ids(3, kPagesA);
    rig.save(1u, next);
    rig.drain();
    check(rig.store.find(next, uint32_t(next.size())).tokens == kPagesA * kPage, "cancel: frames did not come back");
}

// A chat that comes back while its copies are still going out is not found until they finish, then all of it.
void check_return_while_going_out() {
    Rig                        rig(16u);
    const std::vector<int32_t> ids = chat_ids(4, kPagesA);
    rig.save(0u, ids);
    rig.order(1u << 20u, false);  // every piece submitted, none finished
    check(rig.store.find(ids, uint32_t(ids.size())).tokens == 0u, "going out: found before the copies finished");
    check(rig.store.busy(0u), "going out: slot 0 free while copies read it");
    rig.drain();
    check(!rig.store.busy(0u), "going out: slot 0 still busy");
    check(rig.store.find(ids, uint32_t(ids.size())).tokens == kPagesA * kPage, "going out: not found after the copies");
}

// A store with room for one chat: the second chat pushes the first out, which is read again; nothing of the first
// comes back as the second's.
void check_store_full() {
    Rig                        rig(kPagesA + 1u);
    const std::vector<int32_t> a = chat_ids(5, kPagesA), b = chat_ids(6, kPagesA);
    rig.save(0u, a);
    rig.drain();
    std::vector<std::vector<uint8_t>> before;
    for (uint32_t p = 0u; p < kPagesA; ++p) before.push_back(rig.card.page_bytes_of(Rig::page(1u, p)));
    rig.save(1u, b);
    rig.drain();
    check(rig.store.find(a, uint32_t(a.size())).tokens < kPagesA * kPage, "full: the old chat is still whole");
    check(rig.store.stats().evicted_pages > 0u, "full: nothing was evicted");
    const kh::Store<kPage>::Match m = rig.store.find(b, uint32_t(b.size()));
    check(m.tokens == kPagesA * kPage, "full: the new chat is not whole");
    rig.scramble();
    rig.store.restore(0u, m, [](uint32_t p) { return Rig::page(0u, p); });
    rig.drain();
    for (uint32_t p = 0u; p < kPagesA; ++p) {
        check(rig.card.page_bytes_of(Rig::page(0u, p)) == before[p], "full: page " + std::to_string(p) + " differs");
    }
}

// Restores have their own in-flight cap: one order sends a whole returning chat while saves stay at their small cap.
void check_restore_cap() {
    Rig                        rig(16u);
    const std::vector<int32_t> ids = chat_ids(7, kPagesA);
    rig.save(0u, ids);
    rig.drain();
    rig.store.restore(1u, rig.store.find(ids, uint32_t(ids.size())), [](uint32_t p) { return Rig::page(1u, p); });
    rig.store.release(0u, 0u);  // slot 0 takes a new chat
    rig.save(0u, chat_ids(8, kPagesA));
    const uint64_t spills = rig.card.issued[kh::kSpill];
    check(rig.lane.pump(rig.card, rig.store.queues(), {rig.card.frame, 1u << 20u}, false, rig.err), "a pump: " + rig.err);
    check(rig.card.issued[kh::kRestore] == kPagesA * 3u + 1u,
          "restore cap: " + std::to_string(rig.card.issued[kh::kRestore]) + " restore pieces in one order");
    check(rig.card.issued[kh::kSpill] - spills == 3u, "spill cap: " + std::to_string(rig.card.issued[kh::kSpill] - spills));
    rig.drain();
}

void check_regions_fault() {
    std::vector<kh::PagedRegion> bad = regions();
    bad[2].slice_table.pop_back();
    check(!kh::regions_fault(bad).empty(), "a short table is accepted");
    bad = regions();
    bad[0].slice_table[3] = -1;
    check(!kh::regions_fault(bad).empty(), "an unmapped page is accepted");
    check(!kh::regions_fault({}).empty(), "no regions are accepted");
    check(kh::page_bytes(regions()) == 152u, "page bytes");
}

// Addresses by the block table rule worked by hand, and no two pages of any slot share a byte in any region.
void check_addresses() {
    const std::vector<kh::PagedRegion> regs = regions();
    check(kh::block_va(regs[0], 0u) == 0x100u + 7u * 96u, "region 0 page 0");
    check(kh::block_va(regs[0], kSlice) == 0x100u + (7u + 10u) * 96u, "region 0 slot 1 page 0");
    check(kh::block_va(regs[1], kSlice + 3u) == 0x1000u + (3u + kSlice) * 32u, "region 1 slot 1 page 3");
    check(kh::block_va(regs[2], kSlice + 1u) == 0x2000u + (9u + 12u) * 24u, "region 2 slot 1 page 1");
    for (const kh::PagedRegion& g : regs) {
        std::vector<uint8_t> used(kCardBytes, 0u);
        for (uint32_t p = 0u; p < kSlots * kSlice; ++p) {
            const uint64_t va = kh::block_va(g, p);
            for (uint64_t b = va; b < va + g.block_bytes && b < kCardBytes; ++b) ++used[size_t(b)];
            check(va + g.block_bytes <= kWinVa, "a block past its region");
        }
        check(std::all_of(used.begin(), used.end(), [](uint8_t n) { return n <= 1u; }), "two pages share a byte");
    }
    std::vector<kh::Piece> pieces;
    kh::page_pieces(regs, kSlice + 2u, 1000u, pieces);
    check(pieces.size() == 3u && pieces[0].host_va == 1000u && pieces[1].host_va == 1096u && pieces[2].host_va == 1128u,
          "a page's pieces fill its frame back to back");
}

} // namespace

int main() {
    check_regions_fault();
    check_addresses();
    check_out_back_equal();
    check_cancel_mid();
    check_return_while_going_out();
    check_store_full();
    check_restore_cap();
    if (g_failed == 0) std::printf("test_core_kv_host_regions: all checks passed\n");
    return g_failed == 0 ? 0 : 1;
}
