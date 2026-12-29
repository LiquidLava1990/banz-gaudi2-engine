// The three BLOCKERs of the 12-23 review (and items of the second review) of the core KV slot pool (speed4-core/review-slots/repro.cpp), on the API
// that fixes them: (1) a shared page reaches a fresh frame only through a copy of its rows, (2) a slot released while
// two steps run keeps its pages until the step holding it ended, (3) 16 chats of 262,144 tokens on the TP4 owner pool
// are reserved whole at admission in arrival order: none waits once running, all finish, a small late request does
// not pass a big early one.
#include "banz/core/kv_slot_pool.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace banz::core;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

struct RecordingCopier final : FrameCopier {
    std::vector<std::pair<int32_t, int32_t>> copies;
    bool copy(int32_t src, int32_t dst) override {
        copies.emplace_back(src, dst);
        return true;
    }
};

KvSlotPoolConfig cfg(LayoutKey key, uint32_t slots, uint32_t max_tokens, uint64_t pool, uint32_t page_tokens) {
    KvSlotPoolConfig c{};
    c.shape.page_tokens = page_tokens;
    c.shape.page_bytes  = 65536u;
    c.layout            = key;
    c.slots             = slots;
    c.max_tokens        = max_tokens;
    c.guaranteed_tokens = pool;
    c.ring_room         = 48u;
    return c;
}

// One admission attempt; the ticket drops at return, so a request that waits leaves the line again.
FeedResult admit_once(KvSlotPool& p, uint32_t slot, uint32_t tokens, FrameCopier& copier) {
    AdmitTicket t = p.ticket(slot);
    return p.admit(t, tokens, copier);
}

bool admit_and_feed(KvSlotPool& p, uint32_t slot, uint32_t tokens, FrameCopier& copier) {
    return admit_once(p, slot, tokens, copier).ok() && p.prepare_feed(slot, tokens).ok() && p.note_fed(slot, tokens, tokens);
}

void test_shared_tail_copied() {
    KvSlotPool      p;
    RecordingCopier copier;
    std::string     err;
    check(p.init(cfg({LayoutKind::kTensor, 1u}, 4u, 256u, 512u, 16u), &err), "init " + err);
    check(admit_and_feed(p, 0u, 40u, copier), "chat of 40");
    check(p.share_prefix(0u, 1u, 40u, copier).ok, "shared prefix of 40");
    check(copier.copies.size() == 1u && copier.copies[0].first == p.page_frame(0u, 2u) &&
              copier.copies[0].second == p.page_frame(1u, 2u) && p.page_frame(0u, 2u) != p.page_frame(1u, 2u),
          "partial tail page copied to the new chat's own frame");
    check(p.page_frame(0u, 1u) == p.page_frame(1u, 1u), "whole pages shared");
    check(admit_once(p, 1u, 44u, copier).ok() && p.prepare_feed(1u, 4u).ok() && copier.copies.size() == 1u,
          "new chat writes its own tail with no further move");
    check(p.audit(&err), "audit " + err);
}

void test_two_open_steps() {
    KvSlotPool      p;
    RecordingCopier copier;
    std::string     err;
    check(p.init(cfg({LayoutKind::kTensor, 1u}, 4u, 256u, 512u, 16u), &err), "init " + err);
    check(admit_and_feed(p, 0u, 64u, copier) && admit_and_feed(p, 1u, 64u, copier), "two chats");
    const uint32_t a[1] = {0u}, b[1] = {1u};
    const StepId   sa = p.begin_step(a);
    const StepId   sb = p.begin_step(b);
    check(sa != 0u && sb != 0u && sa != sb, "two steps in flight");
    p.end_step(sa);
    const uint32_t free_before = p.free_pages();
    p.clear(1u);
    check(p.free_pages() == free_before && p.slot_draining(1u), "pages held while the step of the slot runs");
    p.end_step(sb);
    check(p.free_pages() == free_before + 4u && !p.slot_draining(1u), "and back once it ended");
    check(p.audit(&err), "audit " + err);
}

// One round of the 16 chat run: admit in arrival order, feed every running chat 2,048 rows, release finished ones.
void chat_round(KvSlotPool& p, FrameCopier& copier, std::vector<AdmitTicket>& tickets, std::vector<int>& state,
                uint32_t& finished, uint32_t& stalls) {
    for (uint32_t s = 0u; s < state.size(); ++s) {
        if (state[s] == 0 && p.admit(tickets[s], 262144u, copier).ok()) state[s] = 1;
    }
    for (uint32_t s = 0u; s < state.size(); ++s) {
        if (state[s] != 1) continue;
        const uint32_t len = p.extent(s).device_len;
        if (!p.prepare_feed(s, 2048u).ok() || !p.note_fed(s, len + 2048u, len + 2048u)) ++stalls;
        if (len + 2048u < 262144u) continue;
        p.clear(s);
        state[s] = 2;
        ++finished;
    }
}

void test_sixteen_long_chats() {
    KvSlotPoolConfig c = cfg({LayoutKind::kTensor, 4u}, 16u, 262144u, 2097152u, 128u);
    KvSlotPool       p;
    RecordingCopier  copier;
    std::string      err;
    check(p.init(c, &err), "init at the owner floor " + err);
    std::vector<int>         state(16u, 0);
    std::vector<AdmitTicket> tickets;
    for (uint32_t s = 0u; s < 16u; ++s) tickets.push_back(p.ticket(s));
    uint32_t finished = 0u, stalls = 0u;
    for (int round = 0; round < 400 && finished < 16u; ++round) chat_round(p, copier, tickets, state, finished, stalls);
    check(finished == 16u, "all 16 chats of 262,144 tokens finish, " + std::to_string(finished));
    check(stalls == 0u, "no running chat waits for a page");
    check(admit_once(p, 0u, 262145u, copier).status == FeedStatus::kRefused, "past the context limit refused");
}

// Second review, REQUIRED 1: a request that fits passes a waiting big one, but at most 8 times (the default); then the
// pages that come free are held for the big one.
void test_bounded_passing() {
    KvSlotPool      p;
    RecordingCopier copier;
    std::string     err;
    check(p.init(cfg({LayoutKind::kTensor, 1u}, 12u, 512u, 512u, 16u), &err), "init " + err);
    check(admit_once(p, 0u, 256u, copier).ok(), "first chat takes 16 of 32 pages");
    AdmitTicket      big_t = p.ticket(1u), ninth_t = p.ticket(10u);
    const FeedResult big   = p.admit(big_t, 384u, copier);
    check(big.status == FeedStatus::kWait && big.queue_pos == 0u, "big request (24 pages) waits first in line");
    for (uint32_t s = 2u; s < 10u; ++s) check(admit_once(p, s, 16u, copier).ok(), "small request " + std::to_string(s) + " passes");
    const FeedResult ninth = p.admit(ninth_t, 16u, copier);
    check(ninth.status == FeedStatus::kWait && ninth.queue_pos == 1u, "the ninth waits behind the big one though it fits");
    p.clear(0u);
    check(p.admit(ninth_t, 16u, copier).status == FeedStatus::kWait, "freed pages are held for the big one");
    check(p.admit(big_t, 384u, copier).ok(), "big one admitted");
    p.clear(2u);
    check(p.admit(ninth_t, 16u, copier).ok(), "then the ninth");
    check(admit_once(p, 11u, 1024u, copier).status == FeedStatus::kRefused, "a request that can never fit is refused");
}

// Second review, REQUIRED 2: a waiting request whose client went away cannot block the others: its ticket leaves the
// line when dropped (strict order here, so anything left in line would block).
void test_dropped_ticket_leaves_line() {
    KvSlotPoolConfig c = cfg({LayoutKind::kTensor, 1u}, 4u, 512u, 512u, 16u);
    c.max_passes       = 0u;
    KvSlotPool      p;
    RecordingCopier copier;
    std::string     err;
    check(p.init(c, &err), "init " + err);
    check(admit_once(p, 0u, 384u, copier).ok(), "first chat takes 24 of 32 pages");
    AdmitTicket small_t = p.ticket(2u);
    {
        AdmitTicket gone = p.ticket(1u);
        check(p.admit(gone, 256u, copier).status == FeedStatus::kWait, "big request waits");
        check(p.admit(small_t, 32u, copier).status == FeedStatus::kWait, "strict order: small waits behind it");
        AdmitTicket moved = std::move(gone);
    }
    check(p.admit(small_t, 32u, copier).ok(), "client of the big request gone: the small one is admitted");
}

// Second review, NIT: the page pool itself refuses to move a shared page when no copy function is given.
void test_page_pool_needs_copy() {
    banz::kvpool::UnifiedKvPagePool   pool;
    banz::kvpool::UnifiedKvPoolConfig c{};
    c.total_frames       = 16u;
    c.page_tokens        = 16u;
    c.page_bytes         = 4096u;
    c.max_slots          = 2u;
    c.max_pages_per_slot = 8u;
    std::string err;
    check(pool.init(c, &err), "page pool init " + err);
    check(pool.ensure_slot_tokens(0u, 40u).ok && pool.share_prefix_cow(0u, 1u, 40u).ok, "prefix of 40 shared");
    check(!pool.materialize_cow_page(1u, 2u).ok, "shared page not moved without a copy function");
    check(!pool.ensure_slot_tokens(1u, 44u).ok, "nor by an append into it");
    check(pool.frame_refcount(pool.slot_page_frame(1u, 2u)) == 2u, "page still shared");
}

}  // namespace

int main() {
    test_shared_tail_copied();
    test_two_open_steps();
    test_sixteen_long_chats();
    test_bounded_passing();
    test_dropped_ticket_leaves_line();
    test_page_pool_needs_copy();
    std::printf("test_core_kv_slot_review: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
