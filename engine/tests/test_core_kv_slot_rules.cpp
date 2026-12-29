// Rules of the core KV slot pool (banz/core/kv_slot_pool.hpp), each case written out: the cut floor and high mark
// (the two cut faults of a cut back chat), rejected draft rows in the high mark, the resumable gate of a window save,
// the restore floor, the drain of a step, the lent read copy, the checkpoint reserve, the owner's floor, admission that
// waits, lending refused, and the card memory of one chat and of 16 and 32 chats on all six layouts (printed).
#include "banz/core/kv_slot_pool.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace banz::core;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

struct PlainCopier final : FrameCopier {
    bool copy(int32_t, int32_t) override { return true; }
};
PlainCopier g_copier;

KvSlotPoolConfig small(KvSlotFault fault = KvSlotFault::kNone) {
    KvSlotPoolConfig c{};
    c.shape.page_tokens  = 16u;
    c.shape.page_bytes   = 4096u;
    c.layout             = {LayoutKind::kTensor, 1u};
    c.slots              = 4u;
    c.max_tokens         = 1024u;
    c.guaranteed_tokens  = 2048u;
    c.ring_room          = 48u;  // ring 64 rows, read 16
    c.read_copies        = 1u;
    c.read_copy_rows     = 512u;
    c.checkpoint_reserve = 2u;
    c.checkpoint_tokens  = 32u;
    c.fault              = fault;
    return c;
}

// One admission attempt; the ticket drops at return, so a request that waits leaves the line again.
FeedResult admit_once(KvSlotPool& p, uint32_t slot, uint32_t tokens, FrameCopier& copier) {
    AdmitTicket t = p.ticket(slot);
    return p.admit(t, tokens, copier);
}

// Admits the slot for `rows` more and feeds them, rows past `kept` rejected as drafts.
bool feed(KvSlotPool& p, uint32_t slot, uint32_t rows, uint32_t rejected = 0u) {
    const uint32_t from = p.extent(slot).device_len;
    if (p.extent(slot).reserved < from + rows && !admit_once(p, slot, from + rows + 16u, g_copier).ok()) return false;
    return p.prepare_feed(slot, rows).ok() && p.note_fed(slot, from + rows - rejected, from + rows);
}

void test_cut_keeps_high_mark() {
    for (const bool planted : {false, true}) {
        KvSlotPool  p;
        std::string err;
        check(p.init(small(planted ? KvSlotFault::kDropHighMarkOnCut : KvSlotFault::kNone), &err), "init " + err);
        check(feed(p, 0u, 300u), "feed 300");
        check(p.cut(0u, 280u).ok, "cut to 280 inside the room");
        check(feed(p, 0u, 10u), "short reply to 290");
        const CutResult deep = p.cut(0u, 245u);  // needs 252 (300 - 48); with the mark dropped 242
        check(deep.ok == planted, planted ? "planted: deeper cut let through" : "deeper cut refused: " + deep.reason);
        check(planted || (p.extent(0u).high_mark == 300u && p.extent(0u).cut_floor == 252u), "high mark 300, floor 252");
    }
}

void test_draft_rows_and_resumable() {
    for (const bool planted : {false, true}) {
        KvSlotPool  p;
        std::string err;
        check(p.init(small(planted ? KvSlotFault::kDraftRowsNoHighMark : KvSlotFault::kNone), &err), "init " + err);
        check(feed(p, 0u, 200u, 16u), "200 rows fed, 16 rejected");
        check(p.extent(0u).device_len == 184u && p.extent(0u).high_mark == (planted ? 184u : 200u), "rejected rows count");
        check(p.resumable(0u, 140u) == planted, "window at 140 no longer in the rings (needs 152)");
        check(p.resumable(0u, 184u), "window at the end is");
    }
}

void test_restore_floor() {
    for (const bool planted : {false, true}) {
        KvSlotPool  p;
        std::string err;
        check(p.init(small(planted ? KvSlotFault::kNoFloorOnRestore : KvSlotFault::kNone), &err), "init " + err);
        check(admit_once(p, 1u, 300u, g_copier).ok() && p.note_restored(1u, 200u), "restore 200 tokens");
        check(p.extent(1u).cut_floor == (planted ? 0u : 200u), "restore sets the floor");
        check(p.cut(1u, 190u).ok == planted, "cut below the restored end refused");
    }
}

// A ladder prompt (core prompt_pass) skips the upper layers before its end, so their window rows below the ladder's
// resume floor are never written: no cut or resume point below it, from admission on, before any row is fed. Once
// the rings took rows past it, it is an ordinary cut floor; a new chat starts with none.
void test_ladder_floor() {
    KvSlotPool  p;
    std::string err;
    check(p.init(small(), &err), "init " + err);
    check(admit_once(p, 0u, 400u, g_copier).ok(), "admit 400");
    check(p.note_ladder(0u, 200u), "ladder floor 200 on a fresh chat");
    check(p.extent(0u).floor() == 200u && p.extent(0u).cut_floor == 0u, "floor 200 before any row, cut floor 0");
    check(!p.note_ladder(1u, 200u), "no ladder floor on a slot with no admitted chat");
    check(p.audit(&err), "audit with a floor above the high mark: " + err);
    check(p.prepare_feed(0u, 150u).ok() && p.note_fed(0u, 150u, 150u), "feed 150");
    check(!p.resumable(0u, 150u), "not resumable below the ladder floor");
    check(!p.cut(0u, 120u).ok, "cut to 120 below the ladder floor refused");
    check(p.prepare_feed(0u, 100u).ok() && p.note_fed(0u, 250u, 250u), "feed to 250");
    check(p.extent(0u).cut_floor == 200u && p.extent(0u).ladder_floor == 0u, "fed past it: cut floor 200");
    check(!p.cut(0u, 199u).ok, "cut to 199 refused");
    check(p.cut(0u, 230u).ok, "cut to 230 allowed");
    check(p.audit(&err), "audit " + err);
    check(!p.note_ladder(0u, 300u), "no ladder floor once rows are fed");
    p.clear(0u);
    check(p.extent(0u).floor() == 0u, "a cleared slot has no floor");
}

void test_drain() {
    KvSlotPool  p;
    std::string err;
    check(p.init(small(), &err), "init " + err);
    check(feed(p, 0u, 160u), "feed 160");
    const uint32_t members[] = {0u};
    const StepId   step      = p.begin_step(members);
    check(!p.cut(0u, 150u).ok, "no cut of a slot in an open step");
    const uint32_t free_before = p.free_pages();
    p.clear(0u);
    check(p.free_pages() == free_before && p.slot_draining(0u), "pages held while the step runs");
    check(admit_once(p, 0u, 64u, g_copier).status == FeedStatus::kRefused, "draining slot takes no chat");
    p.end_step(step);
    check(p.free_pages() == free_before + 11u && !p.slot_draining(0u), "pages back after the drain");
    check(p.audit(&err), "audit " + err);
}

void test_read_copy() {
    KvSlotPool  p;
    std::string err;
    check(p.init(small(), &err), "init " + err);
    check(admit_once(p, 0u, 256u, g_copier).ok(), "admitted");
    const ReadCopyGrant g0 = p.lend_read_copy(0u, 0u, 64u);
    check(g0.use && g0.valid_before == 0u && p.note_fed(0u, 64u, 64u), "copy lent from 0");
    const ReadCopyGrant g1 = p.lend_read_copy(0u, 64u, 64u);
    check(g1.use && g1.valid_before == 64u && p.note_fed(0u, 128u, 128u), "copy goes on at 64");
    p.clear(0u);
    check(admit_once(p, 0u, 256u, g_copier).ok() && p.note_fed(0u, 128u, 128u), "new chat on the slot");
    check(!p.lend_read_copy(0u, 128u, 16u).use, "old copy not lent to the new chat");
    check(!p.lend_read_copy(1u, 0u, 16u).use, "slot without an admitted request gets none");
    check(admit_once(p, 2u, 64u, g_copier).ok() && admit_once(p, 3u, 64u, g_copier).ok(), "two fresh chats");
    check(p.lend_read_copy(2u, 0u, 16u).use && !p.lend_read_copy(3u, 0u, 16u).use, "the one copy is granted once");
    const uint32_t other[] = {1u};
    p.end_step(p.begin_step(other));
    check(p.lend_read_copy(3u, 0u, 16u).use, "a grant whose slot was not in the next step lapses");
}

void test_checkpoint_reserve() {
    KvSlotPool  p;
    std::string err;
    check(p.init(small(), &err), "init " + err);
    check(p.free_pages() == 128u, "reserve frames are not chat pages");
    check(feed(p, 0u, 100u), "feed 100");
    const uint64_t id = p.save_checkpoint(0u, 100u);
    check(id != 0u && p.checkpoint_frame(id, 0u) >= 0, "checkpoint saved into reserved frames");
    check(!p.restore_checkpoint(id, 1u), "checkpoint goes back only into its chat");
    check(feed(p, 0u, 20u) && p.restore_checkpoint(id, 0u), "back to the checkpoint after a reply");
    check(p.extent(0u).device_len == 100u && p.extent(0u).cut_floor == 100u, "slot at the checkpoint's end");
    check(feed(p, 2u, 100u), "another chat, 100");
    const uint64_t id2 = p.save_checkpoint(2u, 100u);
    check(id2 != 0u && feed(p, 2u, 20u) && p.cut(2u, 90u).ok, "cut below its checkpoint's end");
    check(!p.restore_checkpoint(id2, 2u), "checkpoint dropped by the cut");
    check(p.save_checkpoint(2u, 90u) != 0u && p.save_checkpoint(0u, 100u) == 0u, "reserve of 2 is full");
}

// Owner 12-23 2:4x: at least 1,638,400 tokens on four cards; one chat may reach 262,144, eight at once get 204,800.
void test_owner_floor_and_lending() {
    KvSlotPoolConfig c  = small();
    c.layout            = {LayoutKind::kTensor, 4u};
    c.shape.page_tokens = 128u;
    c.slots             = 9u;
    c.guaranteed_tokens = 1638399u;
    c.max_tokens        = 262144u;
    KvSlotPool  p;
    std::string err;
    check(!p.init(c, &err) && err.find("1638400") != std::string::npos, "TP4 below 1,638,400 tokens refused: " + err);
    c.guaranteed_tokens = 1638400u;
    check(p.init(c, &err), "TP4 at 1,638,400 accepted " + err);
    check(admit_once(p, 0u, 262144u, g_copier).ok(), "one chat reaches 262,144");
    p.clear(0u);
    for (uint32_t s = 0u; s < 8u; ++s) check(admit_once(p, s, 204800u, g_copier).ok(), "eight chats of 204,800 at once");
    check(admit_once(p, 8u, 128u, g_copier).status == FeedStatus::kWait, "a ninth waits");
    c.guaranteed_tokens = 2097152u;
    check(p.init(c, &err), "a larger pool of 2,097,152 accepted " + err);
    check(p.lend_idle(16u, nullptr).id == 0u, "lending refused, not built");
}

// One latent KV head copied on every card, 3,200 B a token, 128 token pages, 85 MiB of window rings a slot that do
// not grow with the context (found by the card memory seat; matches the live 585 MiB a slot at 163,840).
KvShape latent_shape() {
    KvShape s{};
    s.page_tokens      = 128u;
    s.page_bytes       = 128u * 3200u;
    s.kv_heads         = 1u;
    s.slot_fixed_bytes = 85u * 1024u * 1024u;
    return s;
}

KvShape gqa_int4_shape() {  // 2 KV heads, 10 attention layers, K and V INT4 in groups of 32 with BF16 scales
    KvShape s{};
    s.page_tokens = 128u;
    s.page_bytes  = 128u * 10u * 2u * (2u * 256u / 2u + 2u * 256u / 32u * 2u);
    s.kv_heads    = 2u;
    return s;
}

void print_memory(const char* name, const KvShape& shape) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    for (const LayoutKey key : required_layouts()) {
        CardLayout l{};
        make_layout(key, 0u, l, nullptr);
        const ChatCardBytes one = chat_card_bytes(shape, l, 163840u);
        std::printf("memory %s %s: one chat %.3f GiB, 16 chats %.2f GiB, 32 chats %.2f GiB, pool 2,097,152 + 16 slots %.2f GiB\n",
                    name, layout_name(key).c_str(), one.total / kGiB, 16.0 * one.total / kGiB, 32.0 * one.total / kGiB,
                    pool_card_bytes(shape, l, 2097152u, 16u) / kGiB);
    }
}

void test_card_bytes() {
    CardLayout tp1{}, tp2{}, ep8{};
    make_layout({LayoutKind::kTensor, 1u}, 0u, tp1, nullptr);
    make_layout({LayoutKind::kTensor, 2u}, 0u, tp2, nullptr);
    make_layout({LayoutKind::kExpert, 8u}, 0u, ep8, nullptr);
    check(chat_card_bytes(latent_shape(), tp1, 163840u).total == chat_card_bytes(latent_shape(), ep8, 163840u).total,
          "latent KV is the same on every card");
    check(chat_card_bytes(latent_shape(), tp1, 163840u).pages == 1280ull * 409600ull, "1,280 pages of 400 KiB");
    check(card_page_bytes(gqa_int4_shape(), tp2) * 2u == card_page_bytes(gqa_int4_shape(), tp1), "two heads split on TP2");
    check(card_page_bytes(gqa_int4_shape(), ep8) == card_page_bytes(gqa_int4_shape(), tp2), "one head a card at most");
    print_memory("latent-1head", latent_shape());
    print_memory("gqa2-int4", gqa_int4_shape());
}

// A made up model: 4 KV heads split over the cards, 1,000 B a token, no fixed rows.
KvShape made_up_shape() {
    KvShape s{};
    s.page_tokens = 128u;
    s.page_bytes  = 128u * 1000u;
    s.kv_heads    = 4u;
    return s;
}

// Review of a1866dd: the owner's floor is tokens, one row a layout (TP4 and EP4, four cards), none elsewhere; its card
// bytes come from each model's spec, never from one model's bytes a token.
void test_owner_floor_bytes_from_spec() {
    for (const LayoutKey key : required_layouts()) {
        const bool four = key.world == 4u;
        check(owner_guaranteed_floor(key) == (four ? 1638400u : 0u), layout_name(key) + ": the owner's floor");
        check(four || owner_floor_card_bytes(made_up_shape(), key) == 0u, layout_name(key) + ": no floor, no bytes");
    }
    const LayoutKey tp4{LayoutKind::kTensor, 4u};
    CardLayout      l4{};
    make_layout(tp4, 0u, l4, nullptr);
    check(owner_floor_card_bytes(latent_shape(), tp4) == 12800ull * 409600ull, "latent model: 12,800 pages of 400 KiB");
    check(owner_floor_card_bytes(made_up_shape(), tp4) == 12800ull * card_page_bytes(made_up_shape(), l4) &&
              card_page_bytes(made_up_shape(), l4) == 32768u,
          "made up model: 12,800 pages of its own 32 KiB card page");
}

}  // namespace

int main() {
    test_cut_keeps_high_mark();
    test_draft_rows_and_resumable();
    test_restore_floor();
    test_ladder_floor();
    test_drain();
    test_read_copy();
    test_checkpoint_reserve();
    test_owner_floor_and_lending();
    test_card_bytes();
    test_owner_floor_bytes_from_spec();
    std::printf("test_core_kv_slot_rules: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
