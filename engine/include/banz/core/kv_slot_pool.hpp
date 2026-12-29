#pragma once
// Core chat slots over the shared KV page pool, for every model and card layout.
//
// A slot's KV lives in two places: rows in pool pages (read through the page table) and the slot's own window rings
// (the last ring rows of each windowed layer kind, read back from the end). KvSlotPool keeps, per slot, how far the
// device fed (device_len), the furthest row the rings ever took since the slot last started a chat (high_mark,
// rejected draft rows included), and the lowest point a cut may go back to (cut_floor). Invariant I3: a step reads only
// rows the chat owning the slot wrote. So:
//   - the high mark survives cuts; a cut or a resumable point L needs L >= cut_floor and L >= high_mark - ring_room,
//     ring_room = ring rows minus read rows, smallest over the layer kinds (graph data, in the config);
//   - a restore from host RAM, a shared prefix and a checkpoint bring back only the ring rows before their end, so they
//     set cut_floor = high_mark = device_len;
//   - a ladder prompt (core prompt_pass) leaves the upper layers' window rows unwritten below its resume floor: from
//     admission on, before any row is fed, no cut or resume point lies below ladder_floor; once the high mark reaches
//     it, it becomes the cut floor (so cut_floor <= high_mark always holds);
//   - a chat's pages are reserved whole at admission (prompt, reply and verify room), in arrival order with at most
//     max_passes later requests passing the first waiting one; a
//     running chat never waits for a page, and a request that can never fit is refused;
//   - every page at or after a chat's device_len is private; a page is made private only through a FrameCopier;
//   - pages a running step may still touch go back to the pool only after every open step holding that slot ended;
//   - a lent read copy (a second form of the rows, lent to the slot reading a prompt) mirrors one slot's rows from 0
//     and follows every cut and clear of that slot;
//   - checkpoint frames are taken from the pool at init (the reserve), never mapped by a chat, and a checkpoint goes
//     back only into the chat that saved it, before any cut below its end.
//
// One loop thread drives a KvSlotPool. Sizes come from the spec (KvShape) and the card layout (LayoutKey); the
// guaranteed pool size is a setting that may not go below the owner's floor of its layout.
#include "banz/core/kv_card_bytes.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace banz::core {

#if defined(BANZ_KV_POOL_TEST_FAULTS)
// Faults planted on purpose by the fuzz test's controls; compiled in only for the tests (BANZ_KV_POOL_TEST_FAULTS).
enum class KvSlotFault : uint8_t {
    kNone                  = 0,
    kDropHighMarkOnCut     = 1,   // (a) a cut sets the high mark to the cut point and raises no floor
    kNoFloorOnRestore      = 2,   // (b) a restore or shared prefix leaves the cut floor at 0
    kShareWithoutRefcount  = 3,   // (c) a shared prefix maps frames without counting the new owner
    kFreeBeforeDrain       = 4,   // (d) pages go back to the pool while the step that uses them still runs
    kReadCopyUnchecked     = 5,   // (e) a read copy is lent on by slot alone, not trimmed or dropped with the chat
    kCheckpointKeptPastCut = 6,   // (f) a cut below a checkpoint's end leaves the checkpoint live
    kPrivateWithoutCopy    = 7,   // (1) a page made private on a fresh frame without its rows
    kOneStepFence          = 8,   // (2) the end of any step releases the pages held for every open step
    kGrowWithoutReserve    = 9,   // (3) admission reserves nothing; feeds take pages as they come
    kDraftRowsNoHighMark   = 10,  // rejected draft rows do not raise the high mark
    kResumableUngated      = 11,  // every point counts as resumable for a window save
};
#endif

struct KvSlotPoolConfig {
    KvShape   shape{};
    LayoutKey layout{};
    uint32_t  slots              = 0u;
    uint32_t  max_tokens         = 0u;  // context limit of one chat
    uint64_t  guaranteed_tokens  = 0u;  // pool pages shared by all chats; at least owner_guaranteed_floor(layout)
    uint32_t  ring_room          = 0u;  // rows a chat may go back: ring rows minus read rows, smallest over the kinds
    uint32_t  read_copies        = 0u;  // lent read copies; 0 = none
    uint32_t  read_copy_rows     = 0u;  // rows one copy holds
    uint32_t  checkpoint_reserve = 0u;  // checkpoints held in frames taken at init
    uint32_t  checkpoint_tokens  = 0u;  // rows one checkpoint holds
    uint32_t  max_passes         = 8u;  // times later requests that fit may pass the first waiting one; 0 = strict order
#if defined(BANZ_KV_POOL_TEST_FAULTS)
    KvSlotFault fault           = KvSlotFault::kNone;
    bool        test_lift_floor = false;  // small pools for the fuzz on four card layouts
#endif
};

struct SlotExtent {
    uint32_t device_len = 0u;
    uint32_t high_mark  = 0u;
    uint32_t cut_floor  = 0u;
    uint32_t reserved   = 0u;  // tokens the slot's admitted request may reach
    uint64_t epoch      = 0u;  // moves whenever the slot starts a new chat (clear, restore, shared prefix)
    uint32_t ladder_floor = 0u;  // a ladder prompt's resume floor not yet reached by the high mark (0: none)

    // The lowest point a cut or a resume may go back to.
    uint32_t floor() const noexcept { return cut_floor > ladder_floor ? cut_floor : ladder_floor; }
};

// Copies one page frame on the card (all pools, all heads of this card). A page moves to a fresh frame only through it.
class FrameCopier {
public:
    virtual ~FrameCopier() = default;
    virtual bool copy(int32_t src_frame, int32_t dst_frame) = 0;
};

enum class FeedStatus : uint8_t { kOk = 0, kWait = 1, kRefused = 2 };

struct FeedResult {
    FeedStatus  status      = FeedStatus::kRefused;
    uint32_t    pages_short = 0u;  // kWait: pages other chats must give back first
    uint32_t    queue_pos   = 0u;  // kWait: requests ahead in arrival order
    std::string reason;
    bool        ok() const noexcept { return status == FeedStatus::kOk; }
};

struct CutResult {
    bool        ok = false;
    std::string reason;
};

struct ReadCopyGrant {
    bool     use          = false;
    uint32_t copy         = 0u;
    uint32_t valid_before = 0u;  // copy rows [0, valid_before) already mirror this slot
};

using StepId = uint64_t;  // 0 = no step

struct KvSlotStats {
    uint64_t admitted           = 0u;
    uint64_t waits              = 0u;
    uint64_t refusals           = 0u;
    uint64_t deferred_trims     = 0u;
    uint64_t checkpoints_saved  = 0u;
    uint64_t checkpoint_refused = 0u;
    uint64_t read_copy_grants   = 0u;
};

// Lending idle pages to another user of card memory (planned; interface only). The pool lends frames no chat holds or
// has reserved; when an admission is short, it calls loans back. The borrower stops reading recalled frames before
// its next step; the frames are free again at the pool's next end_step, so a request waits at most one step and never
// sees the borrower's bytes (a chat reads only rows it wrote).
class PageBorrower {
public:
    virtual ~PageBorrower() = default;
    virtual void recall(uint64_t loan_id, std::span<const int32_t> frames) = 0;
};

struct PageLoan {
    uint64_t             id = 0u;  // 0 = refused
    std::vector<int32_t> frames;
    std::string          reason;
};

class KvSlotPool;

// A request's place in the admission line. Dropping the ticket leaves the line, so a request whose client went away
// never blocks the others. Move only. It holds a weak mark of its pool, so a ticket dropped after the pool touches
// nothing.
class AdmitTicket {
public:
    AdmitTicket() = default;
    AdmitTicket(AdmitTicket&& other) noexcept;
    AdmitTicket& operator=(AdmitTicket&& other) noexcept;
    AdmitTicket(const AdmitTicket&)            = delete;
    AdmitTicket& operator=(const AdmitTicket&) = delete;
    ~AdmitTicket();

    uint64_t id() const noexcept { return id_; }
    uint32_t slot() const noexcept { return slot_; }

private:
    friend class KvSlotPool;
    AdmitTicket(std::weak_ptr<KvSlotPool* const> pool, uint64_t id, uint32_t slot) noexcept
        : pool_(std::move(pool)), id_(id), slot_(slot) {}
    void leave() noexcept;

    std::weak_ptr<KvSlotPool* const> pool_;
    uint64_t                         id_   = 0u;
    uint32_t                         slot_ = 0u;
};

class KvSlotPool {
public:
    bool init(const KvSlotPoolConfig& cfg, std::string* err);

    uint32_t   slots() const noexcept { return cfg_.slots; }
    SlotExtent extent(uint32_t slot) const noexcept;
    int32_t    page_frame(uint32_t slot, uint32_t page) const noexcept;
    uint32_t   free_pages() const;
    uint32_t   total_frames() const noexcept { return pool_.config().total_frames; }
    bool       resumable(uint32_t slot, uint32_t at) const noexcept;  // ring rows before `at` are still this chat's

    // A request for `slot` may reach `tokens`: its pages are reserved now, or it waits (kWait), or it can never fit
    // (kRefused). Requests wait in arrival order; one that fits may pass the first waiting request, at most max_passes
    // times, then free pages are held for that one. A waiting request asks again with the same ticket.
    AdmitTicket ticket(uint32_t slot) { return AdmitTicket(self_, next_req_++, slot); }
    FeedResult  admit(AdmitTicket& ticket, uint32_t tokens, FrameCopier& copier);

    FeedResult prepare_feed(uint32_t slot, uint32_t rows);  // inside the reservation; never takes a page
    // After a step: rows up to `kept_len` stay, rows up to `fed_end` went into the rings (rejected drafts included).
    bool       note_fed(uint32_t slot, uint32_t kept_len, uint32_t fed_end) noexcept;
    CutResult  cut(uint32_t slot, uint32_t to_len);
    bool       note_restored(uint32_t slot, uint32_t tokens) noexcept;  // an empty slot admitted for >= tokens
    bool       note_ladder(uint32_t slot, uint32_t floor) noexcept;  // a fresh admitted chat reads a ladder prompt
    CutResult  share_prefix(uint32_t src, uint32_t dst, uint32_t tokens, FrameCopier& copier);
    void       clear(uint32_t slot);

    StepId begin_step(std::span<const uint32_t> members);
    void   end_step(StepId step);
    bool   slot_in_step(uint32_t slot) const noexcept;
    bool   slot_draining(uint32_t slot) const noexcept;

    ReadCopyGrant lend_read_copy(uint32_t slot, uint32_t pos0, uint32_t rows);

    uint64_t save_checkpoint(uint32_t slot, uint32_t tokens);  // 0 = refused
    bool     restore_checkpoint(uint64_t id, uint32_t slot);
    void     drop_checkpoint(uint64_t id) noexcept;
    int32_t  checkpoint_frame(uint64_t id, uint32_t page) const noexcept;
    uint32_t checkpoint_end(uint64_t id) const noexcept;

    PageLoan lend_idle(uint32_t frames, PageBorrower* borrower);  // planned; refuses

    bool        audit(std::string* err) const;
    KvSlotStats stats() const noexcept { return stats_; }

private:
    struct Trim {
        uint32_t slot = 0u;
        uint32_t keep = 0u;
    };
    struct OpenStep {
        StepId                id = 0u;
        std::vector<uint32_t> members;
    };
    struct Waiting {
        uint64_t req    = 0u;
        uint32_t slot   = 0u;
        uint32_t tokens = 0u;
        uint32_t passes = 0u;  // requests admitted ahead of it while it was first in line
    };
    friend class AdmitTicket;
    struct ReadCopy {
        uint32_t owner     = kNoOwner;
        uint64_t epoch     = 0u;
        uint32_t valid     = 0u;
        uint32_t grant_end = 0u;      // end of the piece granted and not yet fed; 0 = none
        StepId   grant_step = 0u;     // the step that took the grant; 0 = not begun yet
        uint64_t last_used = 0u;
    };
    struct Checkpoint {
        uint64_t id    = 0u;  // 0 = entry free
        uint32_t slot  = 0u;
        uint64_t epoch = 0u;
        uint32_t end   = 0u;
    };
    static constexpr uint32_t kNoOwner = 0xFFFFFFFFu;

    bool       validate(const KvSlotPoolConfig& cfg, std::string* err) const;
    bool       take_checkpoint_reserve(std::string* err);
    bool       usable(uint32_t slot) const noexcept;
    bool       idle(uint32_t slot) const noexcept;  // usable, in no open step, not draining
    FeedResult refuse(const char* why);
    FeedResult wait(uint64_t req, uint32_t slot, uint32_t tokens, uint32_t short_pages);
    FeedResult try_admit(uint64_t req, uint32_t slot, uint32_t tokens, FrameCopier& copier);
    bool       may_pass(uint64_t req) const noexcept;
    void       leave_line(uint64_t req, bool admitted) noexcept;
    uint32_t   pages_needed(uint32_t slot, uint32_t tokens) const;
    bool       reserve(uint32_t slot, uint32_t tokens, FrameCopier& copier);
    bool       make_private(uint32_t slot, uint32_t page, FrameCopier& copier);
    bool       ring_holds(const SlotExtent& e, uint32_t at, std::string* why) const;
    void       start_chat(uint32_t slot, uint32_t tokens) noexcept;
    void       trim_pages(uint32_t slot, uint32_t keep);
    void       apply_trim(const Trim& t);
    void       stamp_grants(std::span<const uint32_t> members) noexcept;
    void       trim_copies(uint32_t slot, uint32_t keep) noexcept;
    void       drop_copies(uint32_t slot) noexcept;
    void       drop_checkpoints(uint32_t slot, uint32_t above) noexcept;
    int32_t    pick_copy(uint32_t slot) const noexcept;
    const Checkpoint* find_checkpoint(uint64_t id) const noexcept;

    KvSlotPoolConfig          cfg_{};
    kvpool::UnifiedKvPagePool pool_;
    std::vector<SlotExtent>   extents_;
    std::vector<uint32_t>     in_steps_;   // open steps holding each slot
    std::vector<uint8_t>      draining_;
    std::vector<Trim>         pending_;
    std::vector<OpenStep>     open_;
    std::deque<Waiting>       line_;       // requests waiting for pages, in arrival order
    std::vector<ReadCopy>     copies_;
    std::vector<Checkpoint>   checkpoints_;
    KvSlotStats               stats_{};
    StepId                    next_step_       = 1u;
    uint64_t                  next_req_        = 1u;
    std::shared_ptr<KvSlotPool* const> self_ = std::make_shared<KvSlotPool* const>(this);  // tickets' mark; dies with the pool
    uint64_t                  next_checkpoint_ = 1u;
    uint64_t                  copy_clock_      = 0u;
    bool                      ready_           = false;
};

}  // namespace banz::core
