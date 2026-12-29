// Core KV slot pool (banz/core/kv_slot_pool.hpp): per slot extents with the cut floor, whole reservations at admission
// in arrival order, private write pages, a drain per step, lent read copies and the checkpoint reserve over the shared
// page pool (banz/core/kv_page_pool.hpp), sized from the spec shape and the card layout.
#include "banz/core/kv_slot_pool.hpp"

#include <algorithm>
#include <limits>

// A planted fault of the fuzz test's controls; always false in a product build (no BANZ_KV_POOL_TEST_FAULTS).
#if defined(BANZ_KV_POOL_TEST_FAULTS)
#define KV_PLANTED(name) (cfg_.fault == KvSlotFault::name)
#else
#define KV_PLANTED(name) false
#endif

namespace banz::core {

namespace {

using kv_bytes_detail::ceil_div;
using kv_bytes_detail::pages_of;

// The page pool's copy hook over a FrameCopier; `planted` claims the copy without making it (test control (1) only).
kvpool::CopyFrameFn frame_fn(FrameCopier& copier, bool planted) {
    if (planted) return [](int32_t, int32_t, uint64_t, uint64_t, uint64_t) { return true; };
    return [&copier](int32_t src, int32_t dst, uint64_t, uint64_t, uint64_t) { return copier.copy(src, dst); };
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Setup.

bool KvSlotPool::validate(const KvSlotPoolConfig& cfg, std::string* err) const {
    CardLayout layout{};
    if (!make_layout(cfg.layout, 0u, layout, err)) return false;
    if (cfg.slots == 0u || cfg.max_tokens == 0u) return kvpool::fail(err, "KV slots: slots and max_tokens must be > 0");
    if (cfg.shape.page_tokens == 0u || cfg.shape.page_bytes == 0u || cfg.shape.kv_heads == 0u) {
        return kvpool::fail(err, "KV slots: the shape needs page_tokens, page_bytes and kv_heads");
    }
    if (cfg.guaranteed_tokens < cfg.max_tokens) {
        return kvpool::fail(err, "KV slots: the guaranteed pool must hold one chat at its context limit");
    }
    uint64_t floor = owner_guaranteed_floor(cfg.layout);
#if defined(BANZ_KV_POOL_TEST_FAULTS)
    floor = cfg.test_lift_floor ? 0u : floor;
#endif
    if (cfg.guaranteed_tokens < floor) {
        const std::string why = "KV slots: a pool of " + std::to_string(cfg.guaranteed_tokens) + " tokens is below the " +
                                std::to_string(floor) + " token floor of " + layout_name(cfg.layout);
        return kvpool::fail(err, why.c_str());
    }
    if ((cfg.read_copies > 0u && cfg.read_copy_rows == 0u) || (cfg.checkpoint_reserve > 0u && cfg.checkpoint_tokens == 0u)) {
        return kvpool::fail(err, "KV slots: read copies need rows and checkpoints need tokens");
    }
    const uint64_t frames = ceil_div(cfg.guaranteed_tokens, cfg.shape.page_tokens) +
                            uint64_t(cfg.checkpoint_reserve) * pages_of(cfg.checkpoint_tokens, cfg.shape.page_tokens);
    return frames <= kvpool::kMaxSupportedFrames || kvpool::fail(err, "KV slots: more frames than the pool supports");
}

bool KvSlotPool::init(const KvSlotPoolConfig& cfg, std::string* err) {
    ready_ = false;
    if (!validate(cfg, err)) return false;
    CardLayout layout{};
    make_layout(cfg.layout, 0u, layout, nullptr);
    const uint32_t ckpt_pages = pages_of(cfg.checkpoint_tokens, cfg.shape.page_tokens);
    kvpool::UnifiedKvPoolConfig c{};
    c.total_frames       = pages_of(cfg.guaranteed_tokens, cfg.shape.page_tokens) + cfg.checkpoint_reserve * ckpt_pages;
    c.page_tokens        = cfg.shape.page_tokens;
    c.page_bytes         = card_page_bytes(cfg.shape, layout);
    c.max_slots          = cfg.slots + cfg.checkpoint_reserve;
    c.max_pages_per_slot = std::max(pages_of(cfg.max_tokens, cfg.shape.page_tokens), ckpt_pages);
#if defined(BANZ_KV_POOL_TEST_FAULTS)
    c.planted_fault = cfg.fault == KvSlotFault::kShareWithoutRefcount ? kvpool::PoolFault::kShareWithoutRefcount
                                                                       : kvpool::PoolFault::kNone;
#endif
    if (!pool_.init(c, err)) return false;
    cfg_ = cfg;
    extents_.assign(cfg.slots, SlotExtent{});
    in_steps_.assign(cfg.slots, 0u);
    draining_.assign(cfg.slots, 0u);
    pending_.clear();
    open_.clear();
    line_.clear();
    copies_.assign(cfg.read_copies, ReadCopy{});
    checkpoints_.assign(cfg.checkpoint_reserve, Checkpoint{});
    stats_           = KvSlotStats{};
    next_step_       = 1u;
    next_checkpoint_ = 1u;
    copy_clock_      = 0u;
    ready_           = take_checkpoint_reserve(err);
    return ready_;
}

// The checkpoint frames are taken now, so a save never waits for pages and never takes them from a running chat.
bool KvSlotPool::take_checkpoint_reserve(std::string* err) {
    for (uint32_t i = 0u; i < cfg_.checkpoint_reserve; ++i) {
        const kvpool::AllocateResult got = pool_.ensure_slot_tokens(cfg_.slots + i, cfg_.checkpoint_tokens);
        if (!got.ok) return kvpool::fail(err, ("KV slots: checkpoint reserve: " + got.error).c_str());
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Queries.

bool KvSlotPool::usable(uint32_t slot) const noexcept { return ready_ && slot < cfg_.slots; }

bool KvSlotPool::idle(uint32_t slot) const noexcept {
    return usable(slot) && in_steps_[slot] == 0u && draining_[slot] == 0u;
}

SlotExtent KvSlotPool::extent(uint32_t slot) const noexcept { return usable(slot) ? extents_[slot] : SlotExtent{}; }

uint32_t KvSlotPool::free_pages() const { return ready_ ? pool_.stats().free_frames : 0u; }

int32_t KvSlotPool::page_frame(uint32_t slot, uint32_t page) const noexcept {
    return usable(slot) ? pool_.slot_page_frame(slot, page) : kvpool::kInvalidFrame;
}

bool KvSlotPool::slot_in_step(uint32_t slot) const noexcept { return usable(slot) && in_steps_[slot] > 0u; }

bool KvSlotPool::slot_draining(uint32_t slot) const noexcept { return usable(slot) && draining_[slot] != 0u; }

// The rows before `at` that a read at `at` takes from the window rings must still be in them.
bool KvSlotPool::ring_holds(const SlotExtent& e, uint32_t at, std::string* why) const {
    if (at < e.floor()) return kvpool::fail(why, "below the cut floor");
    if (uint64_t(at) + cfg_.ring_room < e.high_mark) {
        return kvpool::fail(why, "the window rings no longer hold the rows before it");
    }
    return true;
}

bool KvSlotPool::resumable(uint32_t slot, uint32_t at) const noexcept {
    if (!usable(slot) || at == 0u || at > extents_[slot].device_len) return false;
    return KV_PLANTED(kResumableUngated) || ring_holds(extents_[slot], at, nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
// Admission: whole reservations in arrival order, with a bounded number of passes of the first waiting request.

FeedResult KvSlotPool::refuse(const char* why) {
    ++stats_.refusals;
    return {FeedStatus::kRefused, 0u, 0u, why};
}

FeedResult KvSlotPool::wait(uint64_t req, uint32_t slot, uint32_t tokens, uint32_t short_pages) {
    auto it = std::find_if(line_.begin(), line_.end(), [req](const Waiting& w) { return w.req == req; });
    if (it == line_.end()) it = line_.insert(line_.end(), Waiting{req, slot, tokens});
    ++stats_.waits;
    return {FeedStatus::kWait, short_pages, static_cast<uint32_t>(it - line_.begin()), "waiting for pages"};
}

// Frames an admission to `tokens` takes: the pages past those held, and a copy of a shared page the chat writes next.
uint32_t KvSlotPool::pages_needed(uint32_t slot, uint32_t tokens) const {
    const uint32_t pt   = cfg_.shape.page_tokens;
    const uint32_t want = pages_of(tokens, pt);
    const uint32_t held = pool_.slot_pages(slot);
    const uint32_t page = extents_[slot].device_len / pt;
    const bool shared   = page < std::min(held, want) && pool_.frame_refcount(pool_.slot_page_frame(slot, page)) > 1u;
    return (want > held ? want - held : 0u) + (shared ? 1u : 0u);
}

bool KvSlotPool::make_private(uint32_t slot, uint32_t page, FrameCopier& copier) {
    return page >= pool_.slot_pages(slot) ||
           pool_.materialize_cow_page(slot, page, frame_fn(copier, KV_PLANTED(kPrivateWithoutCopy))).ok;
}

// Pages for rows up to `tokens`, the page written next made private; pages past `tokens` go back.
bool KvSlotPool::reserve(uint32_t slot, uint32_t tokens, FrameCopier& copier) {
    if (pool_.slot_tokens(slot) > tokens && !pool_.rollback_slot(slot, tokens).ok) return false;
    if (!pool_.ensure_slot_tokens(slot, tokens, frame_fn(copier, KV_PLANTED(kPrivateWithoutCopy))).ok) return false;
    return make_private(slot, extents_[slot].device_len / cfg_.shape.page_tokens, copier);
}

FeedResult KvSlotPool::try_admit(uint64_t req, uint32_t slot, uint32_t tokens, FrameCopier& copier) {
    if (!usable(slot)) return refuse("slot out of range");
    if (!idle(slot)) return refuse("slot runs or drains a step");
    const SlotExtent& e = extents_[slot];
    if (tokens < e.device_len || tokens > cfg_.max_tokens) return refuse("request outside the slot's rows or context");
    const uint32_t ckpt_frames = cfg_.checkpoint_reserve * pages_of(cfg_.checkpoint_tokens, cfg_.shape.page_tokens);
    if (pages_of(tokens, cfg_.shape.page_tokens) > total_frames() - ckpt_frames) {
        return refuse("request can never fit in the pool");
    }
    const uint32_t need = KV_PLANTED(kGrowWithoutReserve) ? 0u : pages_needed(slot, tokens);
    const uint32_t free = free_pages();
    if (need > free || !may_pass(req)) return wait(req, slot, tokens, need > free ? need - free : 0u);
    if (!KV_PLANTED(kGrowWithoutReserve) && !reserve(slot, tokens, copier)) return refuse("page reservation failed");
    extents_[slot].reserved = tokens;
    ++stats_.admitted;
    return {FeedStatus::kOk, 0u, 0u, {}};
}

// A request admitted or refused leaves the line; only a waiting one keeps its place.
FeedResult KvSlotPool::admit(AdmitTicket& ticket, uint32_t tokens, FrameCopier& copier) {
    const auto owner = ticket.pool_.lock();
    if (owner == nullptr || *owner != this) return refuse("ticket of another pool");
    FeedResult got = try_admit(ticket.id_, ticket.slot_, tokens, copier);
    if (got.status != FeedStatus::kWait) leave_line(ticket.id_, got.ok());
    return got;
}

// Admitted now if no request waits before it, or while the first waiting request may still be passed.
bool KvSlotPool::may_pass(uint64_t req) const noexcept {
    return line_.empty() || line_.front().req == req || line_.front().passes < cfg_.max_passes;
}

// Admitted ahead of the first waiting request, a request counts as one pass of that request.
void KvSlotPool::leave_line(uint64_t req, bool admitted) noexcept {
    if (admitted && !line_.empty() && line_.front().req != req) ++line_.front().passes;
    line_.erase(std::remove_if(line_.begin(), line_.end(), [req](const Waiting& w) { return w.req == req; }), line_.end());
}

AdmitTicket::AdmitTicket(AdmitTicket&& other) noexcept
    : pool_(std::move(other.pool_)), id_(other.id_), slot_(other.slot_) {
    other.pool_.reset();
}

AdmitTicket& AdmitTicket::operator=(AdmitTicket&& other) noexcept {
    if (this == &other) return *this;
    leave();
    pool_ = std::move(other.pool_);
    id_   = other.id_;
    slot_ = other.slot_;
    other.pool_.reset();
    return *this;
}

AdmitTicket::~AdmitTicket() { leave(); }

void AdmitTicket::leave() noexcept {
    if (const auto pool = pool_.lock()) (*pool)->leave_line(id_, false);
    pool_.reset();
}

// ---------------------------------------------------------------------------------------------------------------
// Feeding, cutting, restoring.

FeedResult KvSlotPool::prepare_feed(uint32_t slot, uint32_t rows) {
    if (!usable(slot)) return refuse("slot out of range");
    if (draining_[slot] != 0u) return refuse("slot drains its last step");
    const SlotExtent& e = extents_[slot];
    if (rows == 0u || uint64_t(e.device_len) + rows > e.reserved) return refuse("feed past the admitted request");
    if (KV_PLANTED(kGrowWithoutReserve) && !pool_.ensure_slot_tokens(slot, e.device_len + rows).ok) {
        ++stats_.waits;
        return {FeedStatus::kWait, 1u, 0u, "pages short"};
    }
    return {FeedStatus::kOk, 0u, 0u, {}};
}

bool KvSlotPool::note_fed(uint32_t slot, uint32_t kept_len, uint32_t fed_end) noexcept {
    if (!usable(slot) || draining_[slot] != 0u) return false;
    SlotExtent& e = extents_[slot];
    if (kept_len < e.device_len || fed_end < kept_len || fed_end > e.reserved) return false;
    e.device_len = kept_len;
    e.high_mark  = std::max(e.high_mark, KV_PLANTED(kDraftRowsNoHighMark) ? kept_len : fed_end);
    if (e.ladder_floor != 0u && e.high_mark >= e.ladder_floor) {
        e.cut_floor    = std::max(e.cut_floor, e.ladder_floor);
        e.ladder_floor = 0u;
    }
    for (ReadCopy& c : copies_) {
        if (c.owner != slot || c.grant_end == 0u) continue;
        if (c.grant_end == fed_end) c.valid = kept_len;
        c.grant_end  = 0u;
        c.grant_step = 0u;
    }
    return true;
}

CutResult KvSlotPool::cut(uint32_t slot, uint32_t to_len) {
    if (!usable(slot)) return {false, "slot out of range"};
    if (!idle(slot)) return {false, "slot runs or drains a step"};
    SlotExtent& e = extents_[slot];
    if (to_len > e.device_len) return {false, "cut past the fed rows"};
    std::string why;
    if (!ring_holds(e, to_len, &why)) return {false, why};
    if (KV_PLANTED(kDropHighMarkOnCut)) {
        e.high_mark = to_len;
    } else {
        e.cut_floor = std::max(e.cut_floor, e.high_mark > cfg_.ring_room ? e.high_mark - cfg_.ring_room : 0u);
    }
    e.device_len = e.reserved = to_len;
    trim_pages(slot, to_len);
    trim_copies(slot, to_len);
    if (!KV_PLANTED(kCheckpointKeptPastCut)) drop_checkpoints(slot, to_len);
    return {true, {}};
}

// A slot that begins a chat from rows brought in whole: only the ring rows before its end are there.
void KvSlotPool::start_chat(uint32_t slot, uint32_t tokens) noexcept {
    SlotExtent& e = extents_[slot];
    ++e.epoch;
    e.device_len = tokens;
    e.high_mark  = tokens;
    e.cut_floor  = KV_PLANTED(kNoFloorOnRestore) ? 0u : tokens;
    e.ladder_floor = 0u;
    drop_copies(slot);
    drop_checkpoints(slot, 0u);
}

bool KvSlotPool::note_restored(uint32_t slot, uint32_t tokens) noexcept {
    if (!idle(slot) || extents_[slot].device_len != 0u || tokens == 0u || tokens > extents_[slot].reserved) return false;
    if (pool_.slot_tokens(slot) < tokens && !KV_PLANTED(kGrowWithoutReserve)) return false;
    start_chat(slot, tokens);
    return true;
}

// The rows before `floor` will lack the upper layers' window rows: only a fresh admitted chat, before its first row.
bool KvSlotPool::note_ladder(uint32_t slot, uint32_t floor) noexcept {
    if (!idle(slot) || extents_[slot].device_len != 0u || extents_[slot].high_mark != 0u || extents_[slot].reserved == 0u) {
        return false;
    }
    extents_[slot].ladder_floor = std::max(extents_[slot].ladder_floor, floor);
    return true;
}

// The new chat maps the whole pages of the prefix and gets its own copy of a partial last page, so every page either
// chat writes next is private.
CutResult KvSlotPool::share_prefix(uint32_t src, uint32_t dst, uint32_t tokens, FrameCopier& copier) {
    if (!usable(src) || !usable(dst) || src == dst) return {false, "slots out of range or equal"};
    if (!idle(dst) || draining_[src] != 0u) return {false, "slot runs or drains a step"};
    if (extents_[dst].device_len != 0u || pool_.slot_tokens(dst) != 0u) return {false, "shared prefix needs an empty slot"};
    const SlotExtent& e = extents_[src];
    if (tokens == 0u || tokens > e.device_len) return {false, "prefix past the fed rows"};
    std::string why;
    if (!ring_holds(e, tokens, &why)) return {false, why};
    const kvpool::ShareCowResult got = pool_.share_prefix_cow(src, dst, tokens);
    if (!got.ok) return {false, got.error};
    if (tokens % cfg_.shape.page_tokens != 0u && !make_private(dst, tokens / cfg_.shape.page_tokens, copier)) {
        (void)pool_.free_slot(dst);
        return {false, "no frame for the copy of the shared tail page"};
    }
    extents_[dst].reserved = tokens;
    start_chat(dst, tokens);
    return {true, {}};
}

void KvSlotPool::clear(uint32_t slot) {
    if (!usable(slot)) return;
    SlotExtent& e = extents_[slot];
    ++e.epoch;
    e.device_len = e.high_mark = e.cut_floor = e.reserved = e.ladder_floor = 0u;
    drop_copies(slot);
    drop_checkpoints(slot, 0u);
    trim_pages(slot, 0u);
}

// ---------------------------------------------------------------------------------------------------------------
// Steps and their drain.

// Pages past `keep` go back to the pool, once no open step holds the slot.
void KvSlotPool::trim_pages(uint32_t slot, uint32_t keep) {
    const Trim t{slot, keep};
    if (in_steps_[slot] > 0u && !KV_PLANTED(kFreeBeforeDrain)) {
        pending_.push_back(t);
        draining_[slot] = 1u;
        ++stats_.deferred_trims;
        return;
    }
    apply_trim(t);
}

void KvSlotPool::apply_trim(const Trim& t) {
    if (t.keep == 0u) {
        (void)pool_.free_slot(t.slot);
        return;
    }
    (void)pool_.rollback_slot(t.slot, std::min(t.keep, pool_.slot_tokens(t.slot)));
}

StepId KvSlotPool::begin_step(std::span<const uint32_t> members) {
    if (!ready_) return 0u;
    OpenStep step{next_step_++, {}};
    for (const uint32_t s : members) {
        if (s >= cfg_.slots) continue;
        ++in_steps_[s];
        step.members.push_back(s);
    }
    stamp_grants(step.members);
    for (ReadCopy& c : copies_) {
        if (c.grant_end != 0u && c.grant_step == 0u) c.grant_step = step.id;
    }
    open_.push_back(std::move(step));
    return open_.back().id;
}

void KvSlotPool::end_step(StepId step) {
    const auto it = std::find_if(open_.begin(), open_.end(), [step](const OpenStep& s) { return s.id == step; });
    if (it == open_.end()) return;
    for (const uint32_t s : it->members) --in_steps_[s];
    open_.erase(it);
    std::vector<Trim> still;
    for (const Trim& t : pending_) {
        if (in_steps_[t.slot] == 0u || KV_PLANTED(kOneStepFence)) apply_trim(t);
        else still.push_back(t);
    }
    pending_.swap(still);
    std::fill(draining_.begin(), draining_.end(), uint8_t{0u});
    for (const Trim& t : pending_) draining_[t.slot] = 1u;
}

// ---------------------------------------------------------------------------------------------------------------
// Lent read copies.

// Before a step begins: grants of slots not in it, and grants whose step ended without a feed, lapse.
void KvSlotPool::stamp_grants(std::span<const uint32_t> members) noexcept {
    for (ReadCopy& c : copies_) {
        if (c.grant_end == 0u) continue;
        const bool begun_and_open = c.grant_step != 0u && std::any_of(open_.begin(), open_.end(), [&c](const OpenStep& s) {
            return s.id == c.grant_step;
        });
        const bool member = std::find(members.begin(), members.end(), c.owner) != members.end();
        if (begun_and_open || (c.grant_step == 0u && member)) continue;
        c.grant_end  = 0u;
        c.grant_step = 0u;
    }
}

void KvSlotPool::trim_copies(uint32_t slot, uint32_t keep) noexcept {
    if (KV_PLANTED(kReadCopyUnchecked)) return;
    for (ReadCopy& c : copies_) {
        if (c.owner != slot) continue;
        c.valid     = std::min(c.valid, keep);
        c.grant_end = 0u;
    }
}

void KvSlotPool::drop_copies(uint32_t slot) noexcept {
    if (KV_PLANTED(kReadCopyUnchecked)) return;
    for (ReadCopy& c : copies_) {
        if (c.owner != slot) continue;
        ReadCopy left{};  // a grant still in a step keeps the copy from being lent until that step's writes landed
        left.grant_end  = c.grant_end;
        left.grant_step = c.grant_step;
        c               = left;
    }
}

// The slot's own copy, else a free one, else the one lent longest ago; never a copy with an open grant or one whose
// owner has a step in flight. -1 when none may be taken.
int32_t KvSlotPool::pick_copy(uint32_t slot) const noexcept {
    int32_t free_one = -1;
    int32_t oldest   = -1;
    for (size_t i = 0u; i < copies_.size(); ++i) {
        const ReadCopy& c = copies_[i];
        if (c.owner == slot) return c.grant_end == 0u ? static_cast<int32_t>(i) : -1;
        if (c.grant_end != 0u || (c.owner != kNoOwner && in_steps_[c.owner] > 0u)) continue;
        if (c.owner == kNoOwner && free_one < 0) free_one = static_cast<int32_t>(i);
        if (oldest < 0 || c.last_used < copies_[size_t(oldest)].last_used) oldest = static_cast<int32_t>(i);
    }
    return free_one >= 0 ? free_one : oldest;
}

// A piece at the slot's end reads the copy: from 0 a copy is taken over; further on only the copy that mirrors this
// chat's rows up to the piece's start.
ReadCopyGrant KvSlotPool::lend_read_copy(uint32_t slot, uint32_t pos0, uint32_t rows) {
    if (!idle(slot) || copies_.empty() || rows == 0u) return {};
    const SlotExtent& e = extents_[slot];
    if (uint64_t(pos0) + rows > std::min(cfg_.read_copy_rows, e.reserved) || pos0 != e.device_len) return {};
    ++copy_clock_;
    const bool unchecked = KV_PLANTED(kReadCopyUnchecked);
    for (size_t i = 0u; i < copies_.size() && pos0 > 0u; ++i) {
        ReadCopy& c = copies_[i];
        if (c.owner != slot || c.grant_end != 0u || (!unchecked && (c.epoch != e.epoch || c.valid != pos0))) continue;
        c.grant_end = pos0 + rows;
        c.last_used = copy_clock_;
        ++stats_.read_copy_grants;
        return {true, static_cast<uint32_t>(i), c.valid};
    }
    const int32_t pick = pos0 == 0u ? pick_copy(slot) : -1;
    if (pick < 0) return {};
    copies_[size_t(pick)] = ReadCopy{slot, e.epoch, 0u, rows, 0u, copy_clock_};
    ++stats_.read_copy_grants;
    return {true, static_cast<uint32_t>(pick), 0u};
}

// ---------------------------------------------------------------------------------------------------------------
// Checkpoint reserve.

void KvSlotPool::drop_checkpoints(uint32_t slot, uint32_t above) noexcept {
    for (Checkpoint& c : checkpoints_) {
        if (c.id != 0u && c.slot == slot && c.end > above) c = Checkpoint{};
    }
}

const KvSlotPool::Checkpoint* KvSlotPool::find_checkpoint(uint64_t id) const noexcept {
    for (const Checkpoint& c : checkpoints_) {
        if (id != 0u && c.id == id) return &c;
    }
    return nullptr;
}

uint64_t KvSlotPool::save_checkpoint(uint32_t slot, uint32_t tokens) {
    const auto free_entry = std::find_if(checkpoints_.begin(), checkpoints_.end(), [](const Checkpoint& c) {
        return c.id == 0u;
    });
    if (!idle(slot) || !resumable(slot, tokens) || free_entry == checkpoints_.end()) {
        ++stats_.checkpoint_refused;
        return 0u;
    }
    *free_entry = Checkpoint{next_checkpoint_++, slot, extents_[slot].epoch, tokens};
    ++stats_.checkpoints_saved;
    return free_entry->id;
}

// The slot goes back to the checkpoint's end; its rows before it are the ones the checkpoint was saved from (any cut
// below that end dropped the checkpoint), and the checkpoint brings back the ring rows before it.
bool KvSlotPool::restore_checkpoint(uint64_t id, uint32_t slot) {
    const Checkpoint* ck = find_checkpoint(id);
    if (ck == nullptr || !idle(slot)) return false;
    SlotExtent& e = extents_[slot];
    if (ck->slot != slot || ck->epoch != e.epoch || ck->end > e.device_len) return false;
    const uint32_t end = ck->end;
    e.device_len = e.high_mark = e.cut_floor = e.reserved = end;
    e.ladder_floor = 0u;
    trim_pages(slot, end);
    trim_copies(slot, end);
    if (!KV_PLANTED(kCheckpointKeptPastCut)) drop_checkpoints(slot, end);
    return true;
}

void KvSlotPool::drop_checkpoint(uint64_t id) noexcept {
    for (Checkpoint& c : checkpoints_) {
        if (id != 0u && c.id == id) c = Checkpoint{};
    }
}

int32_t KvSlotPool::checkpoint_frame(uint64_t id, uint32_t page) const noexcept {
    const Checkpoint* ck = find_checkpoint(id);
    if (ck == nullptr || page >= pages_of(cfg_.checkpoint_tokens, cfg_.shape.page_tokens)) return kvpool::kInvalidFrame;
    const uint32_t entry = static_cast<uint32_t>(ck - checkpoints_.data());
    return pool_.slot_page_frame(cfg_.slots + entry, page);
}

uint32_t KvSlotPool::checkpoint_end(uint64_t id) const noexcept {
    const Checkpoint* ck = find_checkpoint(id);
    return ck == nullptr ? 0u : ck->end;
}

// ---------------------------------------------------------------------------------------------------------------
// Lending (planned) and audit.

PageLoan KvSlotPool::lend_idle(uint32_t frames, PageBorrower* borrower) {
    (void)frames;
    (void)borrower;
    return {0u, {}, "KV slots: page lending is not built (the hot set gains little, 12-23)"};
}

bool KvSlotPool::audit(std::string* err) const {
    if (!ready_) return kvpool::fail(err, "KV slots: not initialized");
    if (!pool_.audit_invariants_full(err)) return false;
    const uint32_t pt = cfg_.shape.page_tokens;
    for (uint32_t s = 0u; s < cfg_.slots; ++s) {
        const SlotExtent& e = extents_[s];
        if (e.device_len > e.high_mark || e.cut_floor > e.high_mark || e.device_len > e.reserved) {
            return kvpool::fail(err, "KV slots: extent out of order");
        }
        if (draining_[s] != 0u) continue;
        if (pool_.slot_tokens(s) < e.reserved) return kvpool::fail(err, "KV slots: a slot holds less than its reservation");
        const uint32_t page = e.device_len / pt;
        if (e.reserved > e.device_len && pool_.frame_refcount(pool_.slot_page_frame(s, page)) != 1u) {
            return kvpool::fail(err, "KV slots: the page a chat writes next is shared");
        }
    }
    for (uint32_t i = 0u; i < cfg_.checkpoint_reserve; ++i) {
        if (pool_.slot_tokens(cfg_.slots + i) != cfg_.checkpoint_tokens) {
            return kvpool::fail(err, "KV slots: checkpoint reserve lost its frames");
        }
    }
    return true;
}

}  // namespace banz::core
