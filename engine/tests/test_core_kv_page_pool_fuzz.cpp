// Fuzz test of the core KV slot pool (banz/core/kv_slot_pool.hpp), invariant I3: a step reads only rows written by the
// chat that owns the slot, and a running chat never waits for a page.
//
// The model of the card is independent of the pool's rules: every write puts a tag into the row it lands on (page
// frame, window ring, read copy, checkpoint frame, host copy), and every read compares the tag it finds with the tag the
// chat needs there. A tag is the hash of the chat's tokens up to that position, so rows of a chat that shares the start
// are right, rejected draft rows and rows of any other chat are not. The model never makes up a row: a host restore
// brings back the rows the host copied off the card, a shared prefix the ring rows as they stood, a checkpoint the rows
// it saved. Steps are asynchronous and up to two run at once: a step's writes land and its reads happen at its end,
// against what the step was owed when it was planned, whatever happened to the slot meanwhile; requests are admitted,
// cut back, cleared, restored and shared while steps run. Window kinds and the truncate room differ from run to run.
// Runs: 8, 16 and 32 slots on all six card layouts, seeds 0 to 3, at least 10 million row reads each. Planted faults,
// each compiled in only for the tests, must be caught on every layout and seed.
// Usage: test_core_kv_page_pool_fuzz [reads_per_run [step_cap]]
#include "banz/core/kv_slot_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace banz::core;

int      g_checks   = 0;
int      g_fails    = 0;
uint64_t g_step_cap = 2000000u;  // iterations a run may take at most (argv 2)

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z          = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z          = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    uint32_t below(uint32_t n) noexcept { return n == 0u ? 0u : static_cast<uint32_t>(next() % n); }
    bool     chance(uint32_t pct) noexcept { return below(100u) < pct; }
};

// ---------------------------------------------------------------------------------------------------------------
// Test shape: data only, as a spec and a graph would give it; the window kinds differ from run to run.

constexpr uint32_t kPageTokens  = 16u;
constexpr uint32_t kMaxTokens   = 1024u;
constexpr uint32_t kCopyRows    = 512u;
constexpr uint32_t kCopies      = 2u;
constexpr uint32_t kCkptReserve = 4u;
constexpr uint32_t kHostChats   = 64u;

struct WindowKind {
    uint32_t ring_rows = 0u;
    uint32_t read_rows = 0u;
};

struct Windows {
    std::vector<WindowKind> kinds;
    uint32_t                room = kMaxTokens, max_read = 0u, ckpt_rows = 0u, max_passes = 0u;
};

Windows make_windows(uint64_t seed) {
    Rng     rng{seed * 104729u + 7u};
    Windows w{};
    const uint32_t reads[] = {8u, 16u, 32u};
    const uint32_t passes[] = {0u, 2u, 8u};
    w.max_passes = passes[rng.below(3u)];
    for (uint32_t k = 1u + rng.below(3u); k > 0u; --k) {
        const uint32_t read = reads[rng.below(3u)];
        w.kinds.push_back({read + 16u * (1u + rng.below(6u)), read});
        w.room = std::min(w.room, w.kinds.back().ring_rows - read);
        w.max_read = std::max(w.max_read, read);
        w.ckpt_rows += read;
    }
    return w;
}

KvShape fuzz_shape() {
    KvShape s{};
    s.page_tokens = kPageTokens;
    s.page_bytes  = 16u * 4096u;
    s.kv_heads    = 4u;
    return s;
}

// The same pool tokens on every layout (40 percent of every slot full), so admission waits on all six; the layout sets
// the page bytes a card holds.
uint64_t pool_tokens_for(uint32_t slots) { return uint64_t(slots) * kMaxTokens * 2u / 5u; }

KvSlotPoolConfig fuzz_config(LayoutKey key, uint32_t slots, const Windows& w, KvSlotFault fault) {
    KvSlotPoolConfig c{};
    c.shape              = fuzz_shape();
    c.layout             = key;
    c.slots              = slots;
    c.max_tokens         = kMaxTokens;
    c.guaranteed_tokens  = pool_tokens_for(slots);
    c.ring_room          = w.room;
    c.read_copies        = kCopies;
    c.read_copy_rows     = kCopyRows;
    c.checkpoint_reserve = kCkptReserve;
    c.checkpoint_tokens  = w.ckpt_rows;
    c.max_passes         = w.max_passes;
    c.fault              = fault;
    c.test_lift_floor    = true;
    return c;
}

// ---------------------------------------------------------------------------------------------------------------
// Model of the card.

struct SlotModel {
    std::vector<uint64_t>              hist;  // tag of each position of the slot's current chat
    std::vector<std::vector<uint64_t>> ring;  // per layer kind, ring_rows rows of the slot's own space
    bool                               running = false;
};

struct HostChat {
    std::vector<uint64_t>              truth;  // the chat's tags up to the saved end
    std::vector<uint64_t>              pages;  // page rows as copied off the card
    std::vector<std::vector<uint64_t>> rings;  // per kind, the read rows before the end as copied off the card
};

struct CkptModel {
    uint64_t              id   = 0u;
    uint32_t              slot = 0u;
    std::vector<uint64_t> truth;
};

struct Feed {
    uint32_t              slot = 0u, from = 0u, n = 0u, kept = 0u;
    uint64_t              epoch = 0u;
    ReadCopyGrant         grant{};
    std::vector<int32_t>  frames;  // the page table the step launched with
    std::vector<uint64_t> owed;    // tags the step must read at [0, from + n)
};

struct Step {
    StepId            id = 0u;
    std::vector<Feed> feeds;
};

struct Request {
    AdmitTicket ticket;
    uint32_t    slot = 0u, tokens = 0u;
};

struct Counts {
    uint64_t reads = 0u, foreign = 0u, stalls = 0u, steps = 0u, cuts_ok = 0u, cuts_refused = 0u, restores = 0u;
    uint64_t shares = 0u, copy_reads = 0u, ckpt_restores = 0u, mid_step_events = 0u, overlapping = 0u, drafts = 0u;
    uint64_t admitted = 0u, waits = 0u, pool_errors = 0u, gone = 0u, passed = 0u;
};

class CardModel;

struct ModelCopier final : FrameCopier {
    CardModel* model = nullptr;
    bool       copy(int32_t src, int32_t dst) override;
};

class CardModel {
public:
    CardModel(KvSlotPool& pool, uint32_t slots, const Windows& w, uint64_t seed);
    void   iterate();
    Counts counts() const noexcept { return c_; }
    bool   copy_frame(int32_t src, int32_t dst) noexcept;

private:
    uint64_t row(int32_t frame, uint32_t pos) const noexcept;
    void     put(int32_t frame, uint32_t pos, uint64_t tag) noexcept;
    void     read(uint64_t actual, uint64_t expected) noexcept;
    uint64_t ring_row(uint32_t slot, size_t k, uint32_t p) const noexcept;
    void     put_ring(uint32_t slot, size_t k, uint32_t p, uint64_t tag) noexcept;
    bool     in_open_step(uint32_t slot) const noexcept;
    bool     free_to_use(uint32_t slot) const noexcept;
    uint32_t pick_slot(bool want_rows) noexcept;
    uint32_t reply_room(uint32_t from) noexcept;

    void begin_step();
    bool plan_feed(uint32_t slot, Feed& f);
    void end_step(size_t which);
    void land(const Feed& f);
    void check_reads(const Feed& f);
    void event();
    void request(uint32_t slot, uint32_t tokens);
    void retry_line();
    void next_turn();
    void clear(uint32_t slot);
    void host_save(uint32_t slot);
    void restore();
    void share();
    void save_ckpt();
    void restore_ckpt();

    KvSlotPool&                        pool_;
    Windows                            w_;
    Rng                                rng_;
    ModelCopier                        copier_;
    std::vector<uint64_t>              rows_;
    std::vector<SlotModel>             slots_;
    std::vector<std::vector<uint64_t>> copies_;
    std::vector<HostChat>              host_;
    std::vector<CkptModel>             ckpts_;
    std::vector<Step>                  open_;
    std::vector<Request>               line_;
    Counts                             c_{};
};

bool ModelCopier::copy(int32_t src, int32_t dst) { return model->copy_frame(src, dst); }

CardModel::CardModel(KvSlotPool& pool, uint32_t slots, const Windows& w, uint64_t seed)
    : pool_(pool), w_(w), rng_{seed * 7919u + 1u} {
    copier_.model = this;
    rows_.assign(size_t(pool.total_frames()) * kPageTokens, 0u);
    slots_.resize(slots);
    for (SlotModel& s : slots_) {
        for (const WindowKind& k : w_.kinds) s.ring.emplace_back(k.ring_rows, 0u);
    }
    copies_.assign(kCopies, std::vector<uint64_t>(kCopyRows, 0u));
}

uint64_t CardModel::row(int32_t frame, uint32_t pos) const noexcept {
    if (frame < 0 || uint32_t(frame) >= pool_.total_frames()) return ~0ULL;
    return rows_[size_t(frame) * kPageTokens + pos % kPageTokens];
}

void CardModel::put(int32_t frame, uint32_t pos, uint64_t tag) noexcept {
    if (frame >= 0 && uint32_t(frame) < pool_.total_frames()) rows_[size_t(frame) * kPageTokens + pos % kPageTokens] = tag;
}

void CardModel::read(uint64_t actual, uint64_t expected) noexcept {
    ++c_.reads;
    c_.foreign += actual != expected ? 1u : 0u;
}

uint64_t CardModel::ring_row(uint32_t slot, size_t k, uint32_t p) const noexcept {
    return slots_[slot].ring[k][p % w_.kinds[k].ring_rows];
}

void CardModel::put_ring(uint32_t slot, size_t k, uint32_t p, uint64_t tag) noexcept {
    slots_[slot].ring[k][p % w_.kinds[k].ring_rows] = tag;
}

bool CardModel::copy_frame(int32_t src, int32_t dst) noexcept {
    std::copy_n(rows_.begin() + std::ptrdiff_t(src) * kPageTokens, kPageTokens,
                rows_.begin() + std::ptrdiff_t(dst) * kPageTokens);
    return true;
}

bool CardModel::in_open_step(uint32_t slot) const noexcept {
    for (const Step& s : open_) {
        for (const Feed& f : s.feeds) {
            if (f.slot == slot) return true;
        }
    }
    return false;
}

// Not running, not in a step, not draining, no request waiting for it.
bool CardModel::free_to_use(uint32_t slot) const noexcept {
    const bool waiting = std::any_of(line_.begin(), line_.end(), [slot](const Request& r) { return r.slot == slot; });
    return !slots_[slot].running && !waiting && !in_open_step(slot) && !pool_.slot_draining(slot);
}

// A free slot, holding rows or empty as asked; the slot count when none.
uint32_t CardModel::pick_slot(bool want_rows) noexcept {
    const uint32_t n = static_cast<uint32_t>(slots_.size()), start = rng_.below(n);
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t s = (start + i) % n;
        if (free_to_use(s) && (pool_.extent(s).device_len > 0u) == want_rows) return s;
    }
    return n;
}

uint32_t CardModel::reply_room(uint32_t from) noexcept { return std::min(kMaxTokens, from + 16u + rng_.below(400u)); }

// ---------------------------------------------------------------------------------------------------------------
// Steps.

void CardModel::begin_step() {
    Step step{};
    for (uint32_t s = 0u; s < slots_.size(); ++s) {
        Feed f{};
        if (!slots_[s].running || in_open_step(s) || !rng_.chance(60u) || !plan_feed(s, f)) continue;
        step.feeds.push_back(std::move(f));
    }
    std::vector<uint32_t> members;
    for (const Feed& f : step.feeds) members.push_back(f.slot);
    step.id = pool_.begin_step(members);
    c_.overlapping += open_.empty() ? 0u : 1u;
    open_.push_back(std::move(step));
}

// The rows of one running chat in the next step, drafts included; the chat finishes at its reservation's end.
bool CardModel::plan_feed(uint32_t slot, Feed& f) {
    const SlotExtent e = pool_.extent(slot);
    if (e.reserved <= e.device_len) {
        slots_[slot].running = false;
        return false;
    }
    const bool piece = e.device_len == 0u || rng_.chance(25u);
    f       = Feed{};
    f.slot  = slot;
    f.from  = e.device_len;
    f.n     = std::min(piece ? 8u + rng_.below(57u) : 1u + rng_.below(17u), e.reserved - e.device_len);
    f.kept = piece || !rng_.chance(50u) ? f.n : 1u + rng_.below(f.n);  // a verify step keeps 1 to n rows
    f.epoch = e.epoch;
    if (!pool_.prepare_feed(slot, f.n).ok()) {
        ++c_.stalls;  // a running chat must never wait for a page
        return false;
    }
    if (piece && rng_.chance(60u)) f.grant = pool_.lend_read_copy(slot, f.from, f.n);
    for (uint32_t p = 0u; p < (f.from + f.n + kPageTokens - 1u) / kPageTokens; ++p) f.frames.push_back(pool_.page_frame(slot, p));
    f.owed.assign(slots_[slot].hist.begin(), slots_[slot].hist.begin() + f.from);
    for (uint32_t i = 0u; i < f.n; ++i) f.owed.push_back(Rng{(f.owed.empty() ? 0x5eedu : f.owed.back()) ^ (rng_.next() | 1u)}.next());
    c_.drafts += f.n - f.kept;
    return true;
}

// The step's writes land where its launch table pointed, whatever happened to the slot since.
void CardModel::land(const Feed& f) {
    for (uint32_t p = f.from; p < f.from + f.n; ++p) {
        put(f.frames[p / kPageTokens], p, f.owed[p]);
        for (size_t k = 0u; k < w_.kinds.size(); ++k) put_ring(f.slot, k, p, f.owed[p]);
        if (f.grant.use && p < kCopyRows) copies_[f.grant.copy][p] = f.owed[p];
    }
}

// Every row the step read: the history through the copy or the page table, and the read window of each ring.
void CardModel::check_reads(const Feed& f) {
    const uint32_t end = f.from + f.n;
    for (uint32_t p = 0u; p < end; ++p) {
        read(f.grant.use ? copies_[f.grant.copy][p] : row(f.frames[p / kPageTokens], p), f.owed[p]);
    }
    c_.copy_reads += f.grant.use ? end : 0u;
    for (size_t k = 0u; k < w_.kinds.size(); ++k) {
        for (uint32_t p = end - std::min(w_.kinds[k].read_rows, end); p < end; ++p) read(ring_row(f.slot, k, p), f.owed[p]);
    }
}

void CardModel::end_step(size_t which) {
    const Step step = open_[which];
    open_.erase(open_.begin() + std::ptrdiff_t(which));
    for (const Feed& f : step.feeds) land(f);
    for (const Feed& f : step.feeds) check_reads(f);
    pool_.end_step(step.id);
    for (const Feed& f : step.feeds) {
        if (pool_.extent(f.slot).epoch != f.epoch || !slots_[f.slot].running) continue;  // released meanwhile
        if (!pool_.note_fed(f.slot, f.from + f.kept, f.from + f.n)) ++c_.pool_errors;
        slots_[f.slot].hist.assign(f.owed.begin(), f.owed.begin() + f.from + f.kept);
        if (f.kept < f.n && rng_.chance(30u)) slots_[f.slot].running = false;  // end of text, drafts left in the rings
    }
    ++c_.steps;
}

// ---------------------------------------------------------------------------------------------------------------
// Requests and slot events.

void CardModel::request(uint32_t slot, uint32_t tokens) {
    Request          r{pool_.ticket(slot), slot, tokens};
    const FeedResult got = pool_.admit(r.ticket, tokens, copier_);
    c_.waits += got.status == FeedStatus::kWait ? 1u : 0u;
    c_.passed += got.ok() && !line_.empty() ? 1u : 0u;
    if (got.ok()) {
        slots_[slot].running = true;
        ++c_.admitted;
    } else if (got.status == FeedStatus::kWait) {
        line_.push_back(std::move(r));
    }
}

// Waiting requests ask again in arrival order; a client that went away, or whose slot moved on, drops its ticket.
void CardModel::retry_line() {
    if (!line_.empty() && rng_.chance(3u)) {
        line_.erase(line_.begin() + rng_.below(static_cast<uint32_t>(line_.size())));
        ++c_.gone;
    }
    for (size_t i = 0u; i < line_.size();) {
        Request&   r     = line_[i];
        const bool moved = in_open_step(r.slot) || pool_.slot_draining(r.slot) || pool_.extent(r.slot).device_len > r.tokens;
        if (!moved && !pool_.admit(r.ticket, r.tokens, copier_).ok()) {
            ++i;
            continue;
        }
        c_.passed += !moved && i > 0u ? 1u : 0u;
        slots_[r.slot].running = !moved;
        c_.admitted += moved ? 0u : 1u;
        line_.erase(line_.begin() + std::ptrdiff_t(i));
    }
}

// The next turn of an idle chat: cut back near its end or deep, then a new request from there.
void CardModel::next_turn() {
    const uint32_t s = pick_slot(true);
    if (s >= slots_.size()) return;
    const uint32_t len = pool_.extent(s).device_len;
    const uint32_t to  = rng_.chance(50u) ? len - std::min(len, rng_.below(w_.room + 8u)) : rng_.below(len + 1u);
    if (!pool_.cut(s, to).ok) {
        ++c_.cuts_refused;
        return;
    }
    ++c_.cuts_ok;
    slots_[s].hist.resize(to);
    request(s, reply_room(to));
}

// The host copies off the card the pages and, where the pool says the rings still hold them, the window rows.
void CardModel::host_save(uint32_t slot) {
    const uint32_t len = pool_.extent(slot).device_len;
    for (const uint32_t end : {len, len - std::min(len, rng_.below(w_.room + 8u))}) {
        if (end < w_.max_read || !pool_.resumable(slot, end)) continue;
        HostChat h{std::vector<uint64_t>(slots_[slot].hist.begin(), slots_[slot].hist.begin() + end), {}, {}};
        for (uint32_t p = 0u; p < end; ++p) h.pages.push_back(row(pool_.page_frame(slot, p / kPageTokens), p));
        for (size_t k = 0u; k < w_.kinds.size(); ++k) {
            h.rings.emplace_back();
            for (uint32_t p = end - w_.kinds[k].read_rows; p < end; ++p) h.rings.back().push_back(ring_row(slot, k, p));
        }
        if (host_.size() < kHostChats) host_.push_back(std::move(h));
        else host_[rng_.below(kHostChats)] = std::move(h);
    }
}

void CardModel::clear(uint32_t slot) {
    if (free_to_use(slot) && pool_.extent(slot).device_len > 0u) host_save(slot);
    pool_.clear(slot);
    slots_[slot].hist.clear();
    slots_[slot].running = false;
}

// Host RAM brings back what it copied: the pages and the window rows before the saved end.
void CardModel::restore() {
    const uint32_t s = pick_slot(false);
    if (s >= slots_.size() || host_.empty()) return;
    const HostChat& h = host_[rng_.below(static_cast<uint32_t>(host_.size()))];
    const uint32_t  t = static_cast<uint32_t>(h.truth.size());
    AdmitTicket ticket = pool_.ticket(s);
    if (!pool_.admit(ticket, reply_room(t), copier_).ok()) return;
    for (uint32_t p = 0u; p < t; ++p) put(pool_.page_frame(s, p / kPageTokens), p, h.pages[p]);
    for (size_t k = 0u; k < w_.kinds.size(); ++k) {
        for (uint32_t i = 0u; i < w_.kinds[k].read_rows; ++i) put_ring(s, k, t - w_.kinds[k].read_rows + i, h.rings[k][i]);
    }
    if (!pool_.note_restored(s, t)) ++c_.pool_errors;
    slots_[s].hist    = h.truth;
    slots_[s].running = true;
    ++c_.restores;
}

// A new chat starts with an idle chat's prefix: pages shared, ring rows before its end copied as they stand.
void CardModel::share() {
    const uint32_t src = pick_slot(true), dst = pick_slot(false);
    if (src >= slots_.size() || dst >= slots_.size()) return;
    const uint32_t len = pool_.extent(src).device_len;
    const uint32_t t   = len - std::min(len, rng_.below(w_.room + 16u));
    if (t < w_.max_read || !pool_.share_prefix(src, dst, t, copier_).ok) return;
    slots_[dst].hist.assign(slots_[src].hist.begin(), slots_[src].hist.begin() + t);
    for (size_t k = 0u; k < w_.kinds.size(); ++k) {
        for (uint32_t p = t - w_.kinds[k].read_rows; p < t; ++p) put_ring(dst, k, p, ring_row(src, k, p));
    }
    ++c_.shares;
    request(dst, reply_room(t));
}

// A checkpoint keeps the ring rows before its end in its reserved frames, as they stand on the card.
void CardModel::save_ckpt() {
    const uint32_t s = pick_slot(true);
    if (s >= slots_.size()) return;
    const uint32_t len = pool_.extent(s).device_len;
    const uint32_t t   = len - std::min(len, rng_.below(8u));
    const uint64_t id  = t < w_.max_read ? 0u : pool_.save_checkpoint(s, t);
    if (id == 0u) return;
    uint32_t r = 0u;
    for (size_t k = 0u; k < w_.kinds.size(); ++k) {
        for (uint32_t p = t - w_.kinds[k].read_rows; p < t; ++p, ++r) put(pool_.checkpoint_frame(id, r / kPageTokens), r, ring_row(s, k, p));
    }
    ckpts_.push_back({id, s, std::vector<uint64_t>(slots_[s].hist.begin(), slots_[s].hist.begin() + t)});
    if (ckpts_.size() > 4u * kCkptReserve) ckpts_.erase(ckpts_.begin());
}

void CardModel::restore_ckpt() {
    if (ckpts_.empty()) return;
    const size_t    i  = rng_.below(static_cast<uint32_t>(ckpts_.size()));
    const CkptModel ck = ckpts_[i];
    if (!free_to_use(ck.slot) || !pool_.restore_checkpoint(ck.id, ck.slot)) {
        if (free_to_use(ck.slot)) ckpts_.erase(ckpts_.begin() + std::ptrdiff_t(i));
        return;
    }
    const uint32_t t = static_cast<uint32_t>(ck.truth.size());
    uint32_t       r = 0u;
    for (size_t k = 0u; k < w_.kinds.size(); ++k) {
        for (uint32_t p = t - w_.kinds[k].read_rows; p < t; ++p, ++r) put_ring(ck.slot, k, p, row(pool_.checkpoint_frame(ck.id, r / kPageTokens), r));
    }
    slots_[ck.slot].hist = ck.truth;
    ++c_.ckpt_restores;
    request(ck.slot, reply_room(t));
}

void CardModel::event() {
    c_.mid_step_events += open_.empty() ? 0u : 1u;
    const uint32_t roll = rng_.below(100u);
    const uint32_t n    = static_cast<uint32_t>(slots_.size());
    if (roll < 22u) next_turn();
    else if (roll < 34u) clear(rng_.below(n));
    else if (roll < 44u) {
        const uint32_t s = pick_slot(false);
        if (s < n) request(s, reply_room(0u));
    } else if (roll < 56u) restore();
    else if (roll < 68u) share();
    else if (roll < 80u) save_ckpt();
    else if (roll < 94u) restore_ckpt();
    else if (!ckpts_.empty()) pool_.drop_checkpoint(ckpts_[rng_.below(static_cast<uint32_t>(ckpts_.size()))].id);
}

void CardModel::iterate() {
    if (open_.size() < 2u && rng_.chance(70u)) begin_step();
    for (uint32_t i = rng_.below(3u); i > 0u; --i) event();
    if (!open_.empty() && (open_.size() == 2u || rng_.chance(60u))) end_step(rng_.below(static_cast<uint32_t>(open_.size())));
    retry_line();
}

// ---------------------------------------------------------------------------------------------------------------
// Runs.

struct RunSpec {
    LayoutKey   layout{};
    uint32_t    slots = 8u;
    uint64_t    seed  = 0u;
    KvSlotFault fault = KvSlotFault::kNone;
    uint64_t    min_reads = 0u, max_steps = 0u;
};

std::string run_name(const RunSpec& r) {
    return layout_name(r.layout) + " slots " + std::to_string(r.slots) + " seed " + std::to_string(r.seed);
}

Counts run(const RunSpec& r, std::string* audit_err) {
    const Windows w = make_windows(r.seed * 131u + r.slots + r.layout.world * 7u + uint32_t(r.layout.kind));
    KvSlotPool    pool;
    std::string   err;
    if (!pool.init(fuzz_config(r.layout, r.slots, w, r.fault), &err)) {
        check(false, "init " + run_name(r) + ": " + err);
        return {};
    }
    CardModel model(pool, r.slots, w, r.seed);
    for (uint64_t i = 0u; i < r.max_steps; ++i) {
        model.iterate();
        const Counts c = model.counts();
        if (r.fault != KvSlotFault::kNone && (c.foreign > 0u || c.stalls > 0u)) break;
        if (r.fault == KvSlotFault::kNone && c.reads >= r.min_reads && c.steps >= 3000u) break;
    }
    if (audit_err != nullptr && !pool.audit(audit_err) && audit_err->empty()) *audit_err = "audit failed";
    return model.counts();
}

void check_clean(const RunSpec& r, const Counts& c, const std::string& audit) {
    const std::string n = run_name(r);
    check(c.foreign == 0u, n + ": foreign reads " + std::to_string(c.foreign));
    check(c.stalls == 0u, n + ": running chats that waited " + std::to_string(c.stalls));
    check(c.reads >= r.min_reads, n + ": reads " + std::to_string(c.reads));
    check(audit.empty(), n + ": audit " + audit);
    check(c.pool_errors == 0u, n + ": pool errors " + std::to_string(c.pool_errors));
    check(c.cuts_ok > 0u && c.cuts_refused > 0u && c.restores > 0u && c.shares > 0u, n + ": cut, restore, share ran");
    check(c.copy_reads > 0u && c.ckpt_restores > 0u && c.drafts > 0u, n + ": copy, checkpoint, drafts ran");
    check(c.mid_step_events > 0u && c.overlapping > 0u && c.waits > 0u, n + ": events in steps, two steps, waits ran");
    check(c.gone > 0u, n + ": clients gone while waiting");
}

void clean_runs(uint64_t min_reads) {
    for (const LayoutKey key : required_layouts()) {
        uint64_t reads = 0u, foreign = 0u, stalls = 0u, passed = 0u, gone = 0u;
        for (const uint32_t slots : {8u, 16u, 32u}) {
            for (uint64_t seed = 0u; seed < 4u; ++seed) {
                const RunSpec r{key, slots, seed, KvSlotFault::kNone, min_reads, g_step_cap};
                std::string   audit;
                const Counts  c = run(r, &audit);
                check_clean(r, c, audit);
                reads += c.reads;
                foreign += c.foreign;
                stalls += c.stalls;
                passed += c.passed;
                gone += c.gone;
            }
        }
        std::printf("clean %s: %llu reads, %llu foreign, %llu waits of running chats, %llu passes, %llu clients gone\n",
                    layout_name(key).c_str(),
                    (unsigned long long)reads, (unsigned long long)foreign, (unsigned long long)stalls,
                    (unsigned long long)passed, (unsigned long long)gone);
    }
}

void controls() {
    const struct {
        KvSlotFault fault;
        const char* name;
    } faults[] = {{KvSlotFault::kDropHighMarkOnCut, "(a) high mark dropped on cut"},
                  {KvSlotFault::kNoFloorOnRestore, "(b) cut allowed below the restored floor"},
                  {KvSlotFault::kShareWithoutRefcount, "(c) shared prefix without refcount"},
                  {KvSlotFault::kFreeBeforeDrain, "(d) page reused before the step drained"},
                  {KvSlotFault::kReadCopyUnchecked, "(e) read copy lent on unchecked"},
                  {KvSlotFault::kCheckpointKeptPastCut, "(f) checkpoint kept past a cut"},
                  {KvSlotFault::kPrivateWithoutCopy, "(1) page made private without its rows"},
                  {KvSlotFault::kOneStepFence, "(2) one step's end frees pages of another open step"},
                  {KvSlotFault::kGrowWithoutReserve, "(3) no reservation at admission"},
                  {KvSlotFault::kDraftRowsNoHighMark, "(g) rejected draft rows not in the high mark"},
                  {KvSlotFault::kResumableUngated, "(h) window saved where the rings lost it"}};
    for (const auto& f : faults) {
        uint64_t worst = 0u;
        uint32_t caught = 0u;
        for (const LayoutKey key : required_layouts()) {
            for (uint64_t seed = 0u; seed < 4u; ++seed) {
                const RunSpec r{key, 16u, seed, f.fault, 0u, std::min<uint64_t>(g_step_cap, 400000u)};
                const Counts  c = run(r, nullptr);
                const bool    hit = c.foreign > 0u || c.stalls > 0u;
                check(hit, std::string("control ") + f.name + " caught on " + run_name(r));
                caught += hit ? 1u : 0u;
                worst = std::max(worst, c.steps);
            }
        }
        std::printf("control %s: caught on %u of 24 runs (6 layouts x 4 seeds), at most %llu steps\n", f.name, caught,
                    (unsigned long long)worst);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const uint64_t min_reads = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 10000000ULL;
    if (argc > 2) g_step_cap = std::strtoull(argv[2], nullptr, 10);
    clean_runs(min_reads);
    controls();
    std::printf("test_core_kv_page_pool_fuzz: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
