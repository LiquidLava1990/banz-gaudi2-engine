// SPDX-License-Identifier: Apache-2.0
// A chat model's cards behind the serve loop: every order of the loop (steps, resets, rollbacks, drafter commits and
// drafts, prefix stops, the host tier's copies) given to all ranks and their parts put together again. No model: what a
// rank opens and runs of its own comes in as `M` (see ChatCrew).
#pragma once

#include "banz/core/ab_turns.hpp"
#include "banz/core/cards_first.hpp"
#include "banz/core/chain/chain_record.hpp"
#include "banz/core/crew/rank_crew.hpp"
#include "banz/core/drafts/early_commit.hpp"
#include "banz/core/kv_host.hpp"
#include "banz/core/pick_rule.hpp"
#include "banz/core/serve/row_stepper.hpp"
#include "banz/core/session/behind_books.hpp"
#include "banz/core/session/block_draft.hpp"
#include "banz/core/session/card_walk.hpp"
#include "banz/core/session/chat_copies.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/launch_steps.hpp"
#include "banz/core/session/logits_rows.hpp"
#include "banz/decode_trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::session {

namespace sv = ::banz::core::serve;
namespace ps = ::banz::core::serve::prefix_stops;
namespace db = ::banz::core::session::behind;
namespace ab = ::banz::core::ab;
namespace cw = ::banz::core::crew;
namespace rr = ::banz::core::rerun;

// Names one loaded registry kernel for the timeline readers and the chain recorder's checker (TPC_<text address> -> kernel
// name), once per address.
template <class R>
void print_device_symbol(R& r, const ge::TpcKernelSlot* slot, std::unordered_set<uint64_t>& seen) {
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ull || !seen.insert(slot->hbm_va).second) return;
    std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", r.card.dev().module_id(),
                 static_cast<unsigned long long>(slot->hbm_va), slot->name.c_str());
}

// Every kernel either registry holds, not only the ones the step graph names: the direct decode, CompactMoE and
// hook chains launch registry kernels the graph never lists.
template <class R>
void dump_device_symbols(R& r, bool probe) {
    if (!probe && !ge::chain_record::on()) return;
    std::unordered_set<uint64_t> seen;
    for (const char* name : ge::kCanonicalTpcKernels) {
        print_device_symbol(r, r.driver.registry().find(name), seen);
        print_device_symbol(r, r.driver.executor().tpc_registry().find(name), seen);
    }
    for (const banz::OpDispatchRecord& op : r.driver.trace().ops) {
        if (op.op_kind != banz::StepOpKind::TPC || op.tpc_kernel_name.empty()) continue;
        print_device_symbol(r, r.driver.registry().find(op.tpc_kernel_name), seen);
    }
}

struct Work {
    enum class Order : uint8_t {
        Step, StepBatch, Reset, Rollback, RollbackBatch, CompactTreeKv, MtpCommit, MtpCommitBatch,
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        DSpine2Cards,
#endif
        MtpDraftTopK, MtpDraftBatchTopK, HostIo, PrefixStop, Quit
    };

    Order                            order              = Order::Step;
    uint32_t                         slot               = 0u;
    int32_t                          position           = 0;
    int32_t                          token              = 0;
    bool                             logits             = false;
    bool                             greedy_only        = false;
    bool                             topk_only          = false;
    const std::vector<sv::BatchRow>* rows               = nullptr;
    uint32_t                         padded_bucket      = 0u;
    bool                             zero_overhead_sync = false;
    std::span<const int32_t>         tail{};         // Rollback: the slot's last kept tokens
    uint64_t                         committed = 0u; // Rollback: the slot's kept positions
    std::span<const sv::RollbackReq> rollback_reqs{}; // RollbackBatch: multi-slot rollbacks in 1 barrier
    std::span<const drafts::KvCompactMove> compact_moves{}; // CompactTreeKv: Branch-B KV row compaction moves
    uint32_t                         count     = 0u;       // MtpCommit: tap rows; MtpDraftTopK: k
    const uint16_t*                  tap       = nullptr;  // MtpCommit: {count, taps x hidden} BF16
    const std::vector<int32_t>*      meta      = nullptr;  // MtpDraft: every draft row's seq_meta
    const std::vector<int32_t>*      list      = nullptr;  // MtpDraft: every draft row's list
    const std::vector<CommitRow>* commit_rows = nullptr; // MtpCommitBatch: mixed-slot commit rows
    const std::vector<DraftItem>* draft_items = nullptr; // MtpDraftBatchTopK: mixed-slot draft items
    const std::vector<sv::BatchRow>*     next_pf_rows = nullptr; // StepBatch: optional cross-tick prefill hint
    ps::Order*                           stop         = nullptr; // PrefixStop: the order, one window a rank
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    using CardJob = std::function<bool(unsigned,std::string&)>;
    const CardJob* dspine2_job = nullptr;
#endif
    bool                                 rerun        = false;   // Step, StepBatch: the rerun of a refused step
};

inline bool is_step_order(const Work& w) noexcept {
    return w.order == Work::Order::Step || w.order == Work::Order::StepBatch;
}

// A chat slot's drafter state on the host: the hidden tap rows its steps fed (rank 0 logs them) and its rings' committed
// rows.
template <class Taps, class Ring>
struct DraftChat {
    Taps taps;
    Ring ring;

    void reset() {
        taps.reset();
        ring.reset();
    }

    void truncate_from(int32_t pos) {
        taps.truncate_from(pos);
        ring.truncate_from(pos);
    }

    // The runs of tap rows up to `end` the rings do not hold yet, each one launch of at most `most` rows.
    std::vector<std::pair<int32_t, uint32_t>> owed(int32_t end, uint32_t most) const {
        return mtp_commit_runs(ring, taps, end, most);
    }

    // Takes the refused ones of `drafted` draft rows from position `p` out of the ring's books.
    bool take_back(uint32_t p, uint32_t kept, uint32_t drafted, std::string& why) {
        const auto cut = ring.cut_after(p, kept, drafted);
        if (!cut.valid) return (why = cut.error, false);
        ring.taken_back(cut);
        return true;
    }
};

// The loop's rows as the ranks' step takes them.
inline std::vector<BatchRow> rank_rows(const std::vector<sv::BatchRow>& rows) {
    std::vector<BatchRow> out;
    out.reserve(rows.size());
    for (const sv::BatchRow& row : rows) {
        BatchRow r{row.slot_id, row.position, row.token, row.want_logits, row.want_greedy, row.want_topk, row.want_tap};
        r.embed         = row.embed;
        r.ladder_end    = row.ladder_end;
        r.ladder_from   = row.ladder_from;
        r.rope_position = row.rope_position;
        r.tree_meta     = row.tree_meta;
        out.push_back(r);
    }
    return out;
}

// The serve loop's cards over the ranks' threads (core/crew/rank_crew.hpp): what a rank opens, what each order does on it,
// and the request loop's steps over the ranks' parts. A failed crew refuses every later order; the runner then exits and
// the server restarts it. `M` is the model: its Rank and Config, a chat's drafter books (Taps, Ring) and the calls a rank
// makes of its own.
template <class M>
class ChatCrew final : public sv::Stepper, public sv::BatchStepper {
public:
    using Rank    = typename M::Rank;
    using Config  = typename M::Config;
    using Driver  = typename M::Driver;
    using TapSink = std::function<bool(const Driver&, uint64_t arena, const std::vector<TapRow>&, std::string&)>;
    using ChatBooks = DraftChat<typename M::Taps, typename M::Ring>;

    ChatCrew(const Config& cfg, size_t vocab, bool batch_step = false)
        : cfg_(cfg), vocab_(vocab), batch_step_(batch_step), reduce_(cfg.world), shards_(cfg.world),
          batch_shards_(cfg.world), argmax_1_(cfg.world), batch_argmax_(cfg.world), topk_1_(cfg.world),
          batch_topk_(cfg.world), 
          mtp_topk_(cfg.world),
          chats_(cfg.mtp ? std::max(1u, cfg.max_slots) : 0u),
          team_(cw::CrewForm{cfg.world, M::spin_us(), /*stay=*/false, /*place=*/true}, [this] { reduce_.abort(); }) {}
    ~ChatCrew() override {
        stop();
    }
    ChatCrew(const ChatCrew&)            = delete;
    ChatCrew& operator=(const ChatCrew&) = delete;

    bool start(std::string& err) {
        if (!turns_open(err)) return false;
        if (!behind_start_ok(err)) return false;
        if (!ge::open_rank_cards_first(cfg_.world, err)) return false;
        for (uint32_t i = 0; i < cfg_.world; ++i) {
            ranks_.push_back(std::make_unique<Rank>());
            ranks_.back()->cfg    = &cfg_;
            ranks_.back()->rank   = i;
            ranks_.back()->reduce = &reduce_;
        }
        team_.on_back([this] { retire_host_jobs(); });
        if (!team_.start([this](uint32_t i) { rank_loop(i); }, &err)) return false;
        start_host_tier();
        return true;
    }

    // The host RAM tier over the frames every rank holds (the ranks agree on page, rings and share; the fewest frames
    // count). A rank without host memory turns it off everywhere, its memory given back, and the serve runs as without.
    void start_host_tier() {
        if (cfg_.host_kv_bytes == 0u) return;
        uint32_t frames = ~0u;
        for (const auto& r : ranks_) frames = std::min(frames, r->host_frames.count());
        const Rank& r = *ranks_.front();
        if (frames == 0u) {
            for (const auto& each : ranks_) session::drop_host_frames(*each);
            std::fprintf(stderr, "[KV_HOST] off: a rank has no host frames; chats past the card pool are read again\n");
            return;
        }
        host_.init(cfg_.max_slots, frames, session::window_frames(r), r.views.kv.front().ring,
                   uint64_t(r.host_frames.frame) * cfg_.world);
        std::fprintf(stderr, "[KV_HOST] on: %u pages of %u B a rank, page form %s, %zu blocks a page, restores %llu MiB "
                             "in flight\n", frames, r.host_frames.frame, r.host_frames.regions.empty() ? "fp4" : "full",
                     std::max<size_t>(1u, r.host_frames.regions.size()),
                     static_cast<unsigned long long>(cfg_.host_kv_restore_bytes >> 20u));
    }

    bool reset(std::string& err) override { return reset_slot(0u, err); }

    // A new sequence on the slot; under a drafter its tap rows and rings start empty too (the card rings need no write:
    // no list reads a row the host ring does not hold).
    bool reset_slot(uint32_t slot_id, std::string& err) override {
        if (!run(Work{Work::Order::Reset, slot_id, 0, 0, false}, err)) return false;
        if (slot_id < chats_.size()) chats_[slot_id].reset();
        behind_.drop(slot_id);
        return true;
    }

    // Prefix stops: one stop order on all ranks in step, each with its own window; a rank that fails it
    // fails the crew as any order does, so the loop ends before the half copied slot is stepped.
    bool prefix_stop(ps::Order& order, std::string& err) override {
        if (order.window == nullptr) return (err = "prefix stop order without its window", false);
        if (order.kind == ps::Order::Kind::Save) order.window->ranks.assign(cfg_.world, {});
        if (order.window->ranks.size() != cfg_.world) {
            return (err = "the stop's window holds " + std::to_string(order.window->ranks.size()) + " ranks, not " +
                          std::to_string(cfg_.world), false);
        }
        Work w{Work::Order::PrefixStop, order.target, 0, 0, false};
        w.stop = &order;
        return run(w, err);
    }

    // What the prefix stops ask of the ranks; rank 0 speaks for all (every rank compiled the same).
    ps::Setup prefix_stop_setup(const sv::sched::SchedConfig& scfg) const {
        const Rank& r = *ranks_.front();
        ps::Setup       s;
        s.ratios       = session::stop_ratios(r);
        s.ring         = r.views.kv.empty() ? 0u : r.views.kv.front().ring;
        s.window       = M::kWindow;
        s.rows_per_ms  = M::kReadRowsPerMs;
        s.shortest_first = scfg.shortest_remaining_prefill_first;
        s.line_piece     = scfg.max_slot_prefill_chunk > 0u ? scfg.max_slot_prefill_chunk : scfg.solo_prefill_budget;
        return s;
    }

    // ---- Commit behind the check (BANZ_CORE_DRAFT_BEHIND=1): the check's plan, the books, the counters.

    // A wrong switch text, or the switch beside the early commit (it commits the same rows from the tap log), stops
    // the start with the reason.
    bool behind_start_ok(std::string& err) const {
        const db::Level& l = db::level();
        if (!l.refusal.empty()) return (err = l.refusal, false);
        if (db::any_on() && cfg_.mtp && M::early_commit()) {
            return (err = std::string(::banz::core::drafts::behind::kLever) +
                          "=1 and " + M::kEarlyCommitName + " (early commit) both commit the check's rows: set one",
                    false);
        }
        return true;
    }

    // Every rank's committer: the planned rows of a launch, collapsed and committed on the card in the check's order.
    TapSink behind_committer(Rank& r) {
        return [this, &r](const Driver& d, uint64_t arena, const std::vector<TapRow>& fed,
                          std::string& err) {
            return behind::commit_behind_launch(r, d, arena, fed, behind_.step(), r.rank == 0u ? &behind_.counters() : nullptr, err);
        };
    }

    // The accept of a planned check, and a chat whose check nobody accepts.
    void settled(uint32_t slot, int32_t p, uint32_t kept) { behind_.accept(slot, p, kept); }
    void dropped(uint32_t slot) { behind_.drop(slot); }

    // Drafts: chat slot `slot`'s host state; nullptr without a drafter or past the slots.
    ChatBooks* chat(uint32_t slot) noexcept { return slot < chats_.size() ? &chats_[slot] : nullptr; }

    // Drafts: `n` tap rows of slot `slot` from position `first` committed into every rank's rings.
    bool commit_chat(uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap, std::string& err) {
        return run(commit_work(slot, first, n, tap), err);
    }

    // The same commit posted without a wait (DRAFT_CHAIN early commit); `tap` outlives the order.
    bool post_commit(uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap, std::string& err) {
        return post(commit_work(slot, first, n, tap), err);
    }

    static Work commit_work(uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap) noexcept {
        Work w{Work::Order::MtpCommit, slot, first, 0, false};
        w.count = n;
        w.tap   = tap;
        return w;
    }

    // Drafts: batched multi-slot commit (up to 64 mixed-slot tap rows in one launch).
    bool commit_chats(const std::vector<CommitRow>& rows, std::string& err) {
        if (rows.empty()) return true;
        Work w{Work::Order::MtpCommitBatch, 0u, 0, 0, false};
        w.commit_rows = &rows;
        return run(w, err);
    }

    // Drafts: parallel top-k draft: each rank extracts its local top-k per draft row directly from its pinned
    // scratch_host_ptr() D2H buffer in parallel, leaving only `5 * k` pairs per rank in `mtp_topk_`.
    bool draft_chat(uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                    const std::vector<int32_t>& list, uint32_t k, std::string& err) {
        Work w{Work::Order::MtpDraftTopK, slot, p, anchor, true};
        w.count = k;
        w.meta  = &meta;
        w.list  = &list;
        return run(w, err);
    }

    // Drafts: batched multi-slot parallel top-k draft (up to 8 slots / 40 rows in one launch).
    bool draft_chats(const std::vector<DraftItem>& items, const std::vector<int32_t>& meta,
                     const std::vector<int32_t>& list, uint32_t k, std::string& err) {
        Work w{Work::Order::MtpDraftBatchTopK, 0u, 0, 0, true};
        w.count       = k;
        w.meta        = &meta;
        w.list        = &list;
        w.draft_items = &items;
        return run(w, err);
    }

    const std::vector<RankDraftTop>& tops() const noexcept { return mtp_topk_; }

    void walk_tables(std::shared_ptr<const drafts::Fp8Pairs> t) { card_walk::tables_slot() = std::move(t); }

    // BANZ_DRAFT_FULL_WALK: asks (or not) for the card walk of `steps` positions on the next draft launch of every rank.
    void ask_walk(bool on, uint32_t steps) noexcept {
        for (RankDraftTop& t : mtp_topk_) t.walk_ask = on, t.walk_steps = steps;
    }

    size_t vocab() const noexcept { return vocab_; }

    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        return step_slot(0u, p, token, want, logits, err);
    }

    bool step_slot(uint32_t slot_id, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                   std::string& err) override {
        const TurnScope turn(*this, {sv::BatchRow{slot_id, p, token, want}});
        if (!run(Work{Work::Order::Step, slot_id, p, token, want}, err)) return false;
        if (!want) return true;
        logits.clear();
        for (const std::vector<float>& s : shards_) logits.insert(logits.end(), s.begin(), s.end());
        if (logits.size() != vocab_) {
            err = "gathered " + std::to_string(logits.size()) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out, std::string& err) override {
        const TurnScope turn(*this, rows);
        if (!batch_step_ || rows.size() <= 1u) {
            sv::SerialBatchStepper serial(*this);
            return serial.step_batch(rows, padded_bucket, zero_overhead_sync, logits_out, err);
        }
        Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
        const bool ok = run(w, err);
        next_pf_hint_rows_.clear();
        if (!ok) return false;
        return gather_batch_logits(rows, logits_out, err);
    }

    bool       last_step_refused() const override { return team_.refused(); }
    rr::Counts step_rerun_counts() const override { return team_.reruns(); }

    void set_next_prefill_hint(std::span<const sv::BatchRow> next_rows, uint32_t next_bucket) override {
        (void)next_bucket;
        next_pf_hint_rows_.assign(next_rows.begin(), next_rows.end());
    }

    bool step_batch_greedy(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                           std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                           std::string& err) override {
        const TurnScope turn(*this, rows);
        if (rows.size() == 1u && rows[0].want_greedy && !rows[0].want_logits && !rows[0].want_topk) {
            Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, false, true, false};
            if (!run(w, err)) return false;
            logits_out.assign(1u, {});
            greedy_out.assign(1u, -1);
            return reduce_row_argmax(argmax_1_, greedy_out[0], err);
        }
        if (!batch_step_ || rows.size() <= 1u) {
            return sv::BatchStepper::step_batch_greedy(rows, padded_bucket, zero_overhead_sync,
                                                       logits_out, greedy_out, err);
        }
        if (!run_batch(rows, padded_bucket, zero_overhead_sync, logits_out, err)) return false;
        return reduce_batch_argmax(rows, greedy_out, err);
    }

    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                            std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                            std::vector<sv::TopkRow>& topk_out, std::string& err) override {
        const TurnScope turn(*this, rows);
        if (rows.size() == 1u && !rows[0].want_logits && (rows[0].want_greedy || rows[0].want_topk)) {
            next_pf_hint_rows_.clear();
            Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, false,
                   rows[0].want_greedy, rows[0].want_topk};
            if (!run(w, err)) return false;
            logits_out.assign(1u, {});
            greedy_out.assign(1u, -1);
            topk_out.assign(1u, sv::TopkRow{});
            if (rows[0].want_greedy && !reduce_row_argmax(argmax_1_, greedy_out[0], err)) return false;
            if (rows[0].want_topk && !reduce_row_topk(topk_1_, topk_out[0], err)) return false;
            return true;
        }
        if (!batch_step_ || rows.size() <= 1u) {
            next_pf_hint_rows_.clear();
            return sv::BatchStepper::step_batch_reduced(rows, padded_bucket, zero_overhead_sync,
                                                        logits_out, greedy_out, topk_out, err);
        }
        if (!run_batch(rows, padded_bucket, zero_overhead_sync, logits_out, err)) return false;
        if (!reduce_batch_argmax(rows, greedy_out, err)) return false;
        return reduce_batch_topk(rows, topk_out, err);
    }

    bool batch_step_enabled() const noexcept { return batch_step_; }
    // Between two orders: the ranks as they stand, for a start's last checks.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // Synchronous crew barrier: the job and its borrowed arguments remain
    // alive until all four card owners have returned, including on failure.
    bool dspine2_cards(const Work::CardJob& job, std::string& err) {
        if (!job || ranks_.size() != 4) return (err = "invalid DSpine2 card order", false);
        Work w{Work::Order::DSpine2Cards};
        w.dspine2_job = &job;
        return run(w,err);
    }
#endif
    const std::vector<std::unique_ptr<Rank>>& ranks() const noexcept { return ranks_; }
    void mark_warm() noexcept { warm_.store(true, std::memory_order_relaxed); }

    uint64_t free_hbm_bytes() const override { return free_hbm_; }
    ::banz::core::steer::Chats* steering() override { return cfg_.steer_chats.get(); }

    // Config::mtp only: the tightest rank's max_verify_depth (set before start returns), else 0.
    uint32_t max_verify_depth() const override {
        return verify_depth_ == std::numeric_limits<uint32_t>::max() ? 0u : verify_depth_;
    }

    bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                       std::string& err) override {
        Work w{Work::Order::Rollback, slot_id, 0, 0, false};
        w.tail      = tail;
        w.committed = committed;
        return run(w, err);
    }

    bool rollback_slots_batch(std::span<const sv::RollbackReq> reqs, std::string& err) override {
        if (reqs.empty()) return true;
        if (reqs.size() == 1u) return rollback_slot(reqs[0].slot_id, reqs[0].tail, reqs[0].committed, err);
        Work w{Work::Order::RollbackBatch, 0u, 0, 0, false};
        w.rollback_reqs = reqs;
        return run(w, err);
    }

    bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                         std::span<const drafts::KvCompactMove> moves, std::string& err) override {
        if (moves.empty()) return true;
        Work w{Work::Order::CompactTreeKv, slot_id, root_pos, 0, false};
        w.compact_moves = moves;
        return run(w, err);
    }

    uint32_t kv_pages_short(uint32_t tokens) const override {
        return cfg_.kv_pages != nullptr ? cfg_.kv_pages->short_of(tokens) : 0u;
    }
    bool kv_reserve(uint32_t slot_id, uint32_t keep, uint32_t tokens, std::string& err) override {
        return cfg_.kv_pages == nullptr || cfg_.kv_pages->reserve(slot_id, keep, tokens, err);
    }
    void kv_release(uint32_t slot_id) override {
        if (cfg_.kv_pages != nullptr) cfg_.kv_pages->release(slot_id);
    }
    sv::KvHostStore* kv_host() override { return host_.on() ? &host_ : nullptr; }
    bool kv_host_pump(std::string& err) override { return run(Work{Work::Order::HostIo, 0u, 0, 0, false}, err); }
    uint32_t kv_page(uint32_t slot_id, uint32_t p) const override {
        return static_cast<uint32_t>(cfg_.kv_pages->map(slot_id)[p]);
    }

    // Every slot on its slice's share of the shared pages (`on`) for the warm-up steps, which feed rows no request
    // reserved, or on none again.
    bool warm_kv_pages(bool on, std::string& err) {
        if (cfg_.kv_pages == nullptr) return true;
        const uint32_t share = std::min(cfg_.positions, cfg_.kv_pages->slice_pages() * cfg_.kv_pages->kPageTokens);
        for (uint32_t slot = 0u; slot < cfg_.max_slots; ++slot) {
            if (!kv_reserve(slot, 0u, on ? share : 0u, err)) return false;
        }
        return true;
    }

    uint32_t max_prefix_truncate_room() const override {
        return prefix_truncate_room_ == std::numeric_limits<uint32_t>::max() ? 0u : prefix_truncate_room_;
    }

    // Set at boot (note_verify_depth) before the loop serves, as the truncation room.
    ::banz::core::PromptLadder prompt_ladder() const override { return ladder_; }
    uint32_t                 prompt_piece_rows() const override { return piece_rows_; }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                     bool clear_mtp, std::string& err) override {
        // clear_mtp (the serve's "this resume cut an old answer") needs no action of its own: truncate_from(cut) below
        // drops exactly the old answer's drafter rows (taps and ring positions >= cut) and keeps the prefix's, which
        // hold the same tokens; clearing all would only throw away valid prefix state. fd1 (TP8_RESULT): acceptance
        // after a 447 token cut equals that after a 7 token cut (32.5 to 37.3 against 32.8 to 35.9 percent a pass).
        (void)clear_mtp;
        if (!rollback_slot(slot_id, tail, committed, err)) return false;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        // A resumed prefix is a new request, even for an exact-length hit.
        if constexpr (requires (Rank& r) { r.dspine2_reuse(slot_id); })
            for (auto& r : ranks_) r->dspine2_reuse(slot_id);
#endif
        if (slot_id < chats_.size()) {
            const int32_t cut = committed > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                    ? std::numeric_limits<int32_t>::max()
                                    : static_cast<int32_t>(committed);
            chats_[slot_id].truncate_from(cut);
        }
        behind_.drop(slot_id);
        return true;
    }

    void stop() { team_.stop(); }

    // DRAFT_CHAIN early commit: `w` goes to the ranks without a wait. With the host KV tier on the order waits as run()
    // does: the tier's copies ride on every order and the server turn feeds the tier.
    bool post(const Work& w, std::string& err) { return host_.on() ? run(w, err) : team_.post(w, &err); }
    bool finish_posted(std::string& err) { return team_.finish(&err); }

    // The words the chats kept of the step just run (BANZ_CORE_AB judges a drafter's switch by them).
    void kept(const std::vector<sv::CommitReq>& reqs) {
        if (!turns_.on()) return;
        uint32_t words = 0u;
        for (const sv::CommitReq& r : reqs) words += r.kept;
        turns_.kept(static_cast<uint32_t>(reqs.size()), words);
    }

private:
    // ---- BANZ_CORE_AB (core/ab_turns.hpp): two values of a switch take turns inside this start. The sides move in
    // begin(), on the loop thread, when every order is back, so all ranks run a step in one form.

    bool turns_open(std::string& err) { return turns_.open(ab::text_from_env(), err); }

    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static bool asks(const sv::BatchRow& w) { return ::banz::core::answer_row(w.want_logits, w.want_greedy, w.want_topk); }

    // One step order of the loop from its door to its answers; a door that calls another door counts once. No row
    // without an answer: a decode step; else a prompt piece, told apart by its place in the prompt (1,024 positions a
    // place, odd: a prompt ends in it), which sets its layers and so its time.
    class TurnScope {
    public:
        TurnScope(ChatCrew& crew, const std::vector<sv::BatchRow>& rows)
            : crew_(crew), top_(crew.turns_.on() && crew.warm_.load(std::memory_order_relaxed) && !crew.in_turn_) {
            if (!top_) return;
            crew_.in_turn_ = true;
            const auto     idle = crew_.team_.idle();
            const uint32_t n    = static_cast<uint32_t>(rows.size());
            const bool     step = std::all_of(rows.begin(), rows.end(), asks);
            const uint32_t end  = std::any_of(rows.begin(), rows.end(), asks) ? 1u : 0u;
            const uint32_t tag  = step ? 0u : 2u * (static_cast<uint32_t>(std::max(rows[0].position, 0)) / 1024u + 1u) + end;
            if (crew_.turns_.begin(step ? ab::Kind::kStep : ab::Kind::kPiece, n, now_ms(), tag)) ++crew_.turn_no_;
        }
        ~TurnScope() {
            if (!top_) return;
            crew_.in_turn_ = false;
            const auto held = crew_.team_.lock();
            crew_.turns_.end(!crew_.team_.step_bad(), now_ms());
        }
        TurnScope(const TurnScope&)            = delete;
        TurnScope& operator=(const TurnScope&) = delete;

    private:
        ChatCrew&  crew_;
        const bool top_;
    };

    // The first order after a side moved waits until its card finished every launch of the form before.
    bool settle_turn(Rank& r, uint64_t& seen, std::string& err) {
        if (seen == turn_no_) return true;
        seen = turn_no_;
        return r.card.dev().wait_chain(&err, 5000.0);
    }

    static void log_rank0_sram(Rank& r) {
        const std::optional<ge::SramWindow> win        = r.card.dev().query_sram_window();
        const uint64_t                      sram_bytes = (win.has_value() && win->valid()) ? win->bytes : 0u;
        const char*                         tile_env   = std::getenv(M::kTileEnv);
        const char*                         tile_val   = (tile_env != nullptr && tile_env[0] != '\0') ? tile_env : "auto";
        std::fprintf(stderr, "[INFO] sram: %llu MiB, tile_mib=%s\n",
                     static_cast<unsigned long long>(sram_bytes / (1024ull * 1024ull)), tile_val);
    }

    // Rank `i`'s card opened, loaded and ready for orders; no rank uploads weights before every card is open.
    bool open_rank(uint32_t i, Rank& r, std::string& err) {
        bool ok = cw::open_with_retry(i, [&r](std::string& e) { return M::open_card(r, e); }, [&r] { r.card.shut(); }, err);
        ok      = team_.all_open(i, ok, err);
        if (ok && i == 0u) log_rank0_sram(r);
        ok = ok && M::setup(r, err) &&
             (!batch_step_ || cfg_.max_slots <= 1u || session::plan_buckets(r, cfg_.max_slots, err)) &&
             M::check_pages(r, err) && session::map_host_frames(r, cfg_.host_kv_bytes / cfg_.world, err);
        if (ok && i == 0u && cfg_.mtp) r.tap_sink = tap_logger(r);
        if (ok && cfg_.mtp && db::any_on()) r.behind_sink = behind_committer(r);
        if (ok) dump_device_symbols(r, M::probe_on());  // the timeline probe or the chain recorder (BANZ_CHAIN_RECORD_DIR)
        note_free(r);
        if (ok) note_verify_depth(r);
        return ok;
    }

    void rank_loop(uint32_t i) {
        Rank&   r = *ranks_[i];
        const ge::TpcCodeOwnerScope code_owner(&r.card.dev());  // chains of this thread are for this card
        std::string err;
        const bool  ok        = open_rank(i, r, err);
        uint64_t    seen_turn = 0u;
        team_.serve(i, ok, err, [&](const Work& w, std::string& why) { return work(i, r, w, seen_turn, why); });
        r.card.shut();
    }

    // One order on rank `i`.
    bool work(uint32_t i, Rank& r, const Work& w, uint64_t& seen_turn, std::string& err) {
#if defined(BANZ_DECODE_TRACE)
        const bool     probe_on    = is_step_order(w) && M::probe_on();
        const uint32_t trace_batch = (w.order == Work::Order::StepBatch && w.rows != nullptr)
                                           ? static_cast<uint32_t>(std::min<size_t>(w.rows->size(), 64u))
                                           : 1u;
        BANZ_TRACE_STEP(1u, trace_batch, r.rank, probe_on && warm_.load(std::memory_order_relaxed));
#if defined(BANZ_DEVICE_TIMELINE)
        trace_step.begin_device(r.card.dev().module_id());
        banz_trace::ProbeScope device_probe_scope(probe_on);
#endif
        BANZ_TRACE_SPAN(w.order == Work::Order::StepBatch ? M::kBatchSpan : M::kStepSpan,
                        trace_batch, w.padded_bucket);
#endif
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (w.order == Work::Order::DSpine2Cards) {
            if (!w.dspine2_job || !settle_turn(r,seen_turn,err)) return false;
            try { return (*w.dspine2_job)(i,err); }
            catch (const std::exception& e) { err = e.what(); return false; }
        }
#endif
        const bool step_order = is_step_order(w);
        if (step_order) session::step_watch_begin(r, w.rerun);
        const bool ok = settle_turn(r, seen_turn, err) && (w.rerun || host_io(r, w, lanes_[i], err)) &&
             apply(r, w, shards_[i], batch_shards_[i], argmax_1_[i], batch_argmax_[i], topk_1_[i], batch_topk_[i],
                   mtp_topk_[i], err);
        if (step_order) session::step_watch_end(r);
        return ok;
    }

    // The host tier's copies ride on every order: finished ones are counted and more submitted with no wait, saves at
    // most 2 MiB in flight, restores Config::host_kv_restore_bytes (a returning chat waits for them). An order of their
    // own moves 16 MiB of saves (or the restore cap, if larger) and waits for it.
    bool host_io(Rank& r, const Work& w, kvhost::Lane& lane, std::string& err) {
        if (!host_.on()) return true;
        const bool     alone   = w.order == Work::Order::HostIo;
        const uint64_t spill   = alone ? 16ull << 20u : 2ull << 20u;
        const uint64_t restore = std::max(spill, cfg_.host_kv_restore_bytes);
        HostIo     io{r};
        return lane.pump(io, host_.queues(), std::array<uint64_t, 2>{spill, restore}, alone, err);
    }

    // Rank 0's drafter tap sink: the collapsed hidden tap of the launch rows `fed` names (ascending; grouped into
    // contiguous row runs so mixed decode+prefill launches do not D2H unused middle prefill rows).
    TapSink tap_logger(Rank& r) {
        auto rows_buf = std::make_shared<std::vector<uint16_t>>();
        return [this, &r, rows_buf](const Driver& d, uint64_t arena, const std::vector<TapRow>& fed, std::string& err) {
            const std::vector<TapRow>& use = behind_.unplanned(fed);
            if (use.empty()) return true;
            std::vector<uint16_t>& rows = *rows_buf;
            for (size_t i = 0u; i < use.size();) {
                size_t j = i + 1u;
                while (j < use.size() && use[j].row <= use[j - 1u].row + 1u) ++j;
                const uint32_t        first = use[i].row;
                const uint32_t        last  = use[j - 1u].row;
                if (last < first) return false;
                const uint32_t        n = last + 1u - first;
                if (!M::read_taps(r, d, arena, first, n, rows, err)) return false;
                const size_t width = rows.size() / n;
                for (size_t k = i; k < j; ++k) {
                    const TapRow& t = use[k];
                    ChatBooks* s = chat(t.slot);
                    if (s == nullptr || t.row < first || t.row - first >= n) continue;
                    s->taps.put(t.position, std::span<const uint16_t>(rows.data() + (t.row - first) * width, width));
                }
                i = j;
            }
            return true;
        };
    }

    static bool apply_one(Rank& r, uint32_t slot, int32_t pos, int32_t token, bool want, bool want_greedy,
                          bool want_topk, std::vector<float>& shard, RankArgmax* argmax_out,
                          RankTopkRow* topk_out, std::string& err) {
        return session::step_row(r, BatchRow{slot, pos, token, want, want_greedy, want_topk}, shard, err, argmax_out,
                            topk_out);
    }

    static bool apply_mtp(Rank& r, const Work& w, RankDraftTop& topk_out, std::string& err) {
        if (w.order == Work::Order::MtpCommit) return session::commit_chat(r, w.slot, w.position, w.count, w.tap, err);
        if (w.order == Work::Order::MtpCommitBatch) {
            if (w.commit_rows == nullptr) return (err = "drafter batch commit missing rows", false);
            return session::commit_chats(r, *w.commit_rows, err);
        }
        if (w.meta == nullptr || w.list == nullptr) return (err = "drafter draft work missing its lists", false);
        if (w.order == Work::Order::MtpDraftBatchTopK) {
            if (w.draft_items == nullptr) return (err = "drafter batch draft missing items", false);
            return session::draft_chats(r, *w.draft_items, *w.meta, *w.list, w.count, topk_out, err);
        }
        return session::draft_chat(r, w.slot, w.position, w.token, *w.meta, *w.list, w.count, topk_out, err);
    }

    static bool apply(Rank& r, const Work& w, std::vector<float>& shard,
                      std::vector<std::vector<float>>& batch_shards, RankArgmax& argmax_1,
                      std::vector<RankArgmax>& batch_argmax, RankTopkRow& topk_1,
                      std::vector<RankTopkRow>& batch_topk, RankDraftTop& mtp_topk, std::string& err) {
        if (w.order == Work::Order::HostIo) return true;  // host_io did it
        if (w.order == Work::Order::Reset) return M::reset_slot(r, w.slot, err);
        if (w.order == Work::Order::PrefixStop) return session::prefix_stop(r, *w.stop, err);
        if (w.order == Work::Order::Rollback) return M::rollback_slot(r, w.slot, w.tail, w.committed, err);
        if (w.order == Work::Order::RollbackBatch) {
            for (const sv::RollbackReq& req : w.rollback_reqs) {
                if (!M::rollback_slot(r, req.slot_id, req.tail, req.committed, err)) return false;
            }
            return true;
        }
        if (w.order == Work::Order::CompactTreeKv) {
            return session::compact_tree_rows(r, w.slot, w.position, w.compact_moves, err);
        }
        if (w.order == Work::Order::MtpCommit || w.order == Work::Order::MtpCommitBatch ||
            w.order == Work::Order::MtpDraftTopK ||
            w.order == Work::Order::MtpDraftBatchTopK) {
            return apply_mtp(r, w, mtp_topk, err);
        }
        if (w.order == Work::Order::StepBatch) {
            if (w.rows == nullptr) return (err = "step_batch work missing rows", false);
            const std::vector<BatchRow> rows = rank_rows(*w.rows);
            const std::vector<BatchRow> next = w.next_pf_rows != nullptr ? rank_rows(*w.next_pf_rows) : std::vector<BatchRow>{};
            batch_shards.resize(rows.size());
            return session::step_batch(r, rows.data(), rows.size(), w.padded_bucket, w.zero_overhead_sync, batch_shards, err,
                                 &batch_argmax, &batch_topk, next.empty() ? nullptr : next.data(), next.size());
        }
        return apply_one(r, w.slot, w.position, w.token, w.logits, w.greedy_only, w.topk_only, shard,
                         w.greedy_only ? &argmax_1 : nullptr, w.topk_only ? &topk_1 : nullptr, err);
    }

    // The ranks' picks merged by the common core's rule (banz/core/pick_rule.hpp).
    bool reduce_row_argmax(const std::vector<RankArgmax>& parts, int32_t& tok_out, std::string& err) const {
        size_t        vocab_off = 0u;
        const int32_t picked    = ::banz::core::pick::merge_in_rank_order(parts.data(), cfg_.world, vocab_off);
        if (vocab_off != vocab_) {
            err = "argmax reduced " + std::to_string(vocab_off) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        tok_out = picked;
        return true;
    }

    bool reduce_row_topk(const std::vector<RankTopkRow>& parts, sv::TopkRow& out, std::string& err) const {
        out = sv::TopkRow{};
        size_t vocab_off = 0u;
        std::vector<RankTopkCand> merged;
        merged.reserve(size_t(cfg_.world) * sv::kSampleTopK);
        const bool first_nan = (cfg_.world > 0u && parts[0].first_is_nan);
        for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
            const RankTopkRow& p = parts[rank];
            for (uint32_t j = 0u; j < p.count; ++j) {
                merged.push_back(RankTopkCand{p.cands[j].val, static_cast<int32_t>(vocab_off) + p.cands[j].id});
            }
            vocab_off += p.shard_elems;
        }
        if (vocab_off != vocab_) {
            err = "topk reduced " + std::to_string(vocab_off) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        if (first_nan || merged.empty()) return true;
        const size_t keep = std::min<size_t>(merged.size(), sv::kSampleTopK);
        std::partial_sort(merged.begin(), merged.begin() + std::ptrdiff_t(keep), merged.end(),
                          [](const RankTopkCand& a, const RankTopkCand& b) noexcept {
                              return a.val > b.val || (a.val == b.val && a.id < b.id);
                          });
        if (!std::isfinite(merged[0].val)) return true;
        out.count = static_cast<uint32_t>(keep);
        for (size_t j = 0u; j < keep; ++j) {
            out.cands[j] = {banz_topk::f32_to_bf16_rne(merged[j].val), merged[j].id};
        }
        out.valid = true;
        return true;
    }

    // One batch step and its rows' logits.
    bool run_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                   std::vector<std::vector<float>>& logits_out, std::string& err) {
        Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
        behind_.plan(rows, cfg_.mtp);
        const bool ok = run(w, err);
        behind_.after(ok);
        next_pf_hint_rows_.clear();
        return ok && gather_batch_logits(rows, logits_out, err);
    }

    static bool rank_has_row(size_t have, uint32_t rank, size_t row, size_t rows, const char* what, std::string& err) {
        if (row < have) return true;
        err = "rank " + std::to_string(rank) + " returned " + std::to_string(have) + " " + what +
              " rows, expected " + std::to_string(rows);
        return false;
    }

    bool gather_batch_logits(const std::vector<sv::BatchRow>& rows, std::vector<std::vector<float>>& logits_out,
                             std::string& err) const {
        logits_out.resize(rows.size());
        for (size_t row = 0u; row < rows.size(); ++row) {
            std::vector<float>& dst = logits_out[row];
            dst.clear();
            if (!rows[row].want_logits) continue;
            if (dst.capacity() < vocab_) dst.reserve(vocab_);
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (!rank_has_row(batch_shards_[rank].size(), rank, row, rows.size(), "batch logit", err)) return false;
                const std::vector<float>& s = batch_shards_[rank][row];
                dst.insert(dst.end(), s.begin(), s.end());
            }
            if (dst.size() != vocab_) {
                err = "batch row " + std::to_string(row) + " gathered " + std::to_string(dst.size()) +
                      " logits, not the vocab " + std::to_string(vocab_);
                return false;
            }
        }
        return true;
    }

    bool reduce_batch_argmax(const std::vector<sv::BatchRow>& rows, std::vector<int32_t>& greedy_out,
                             std::string& err) const {
        greedy_out.assign(rows.size(), -1);
        std::vector<RankArgmax> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_greedy) continue;
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (!rank_has_row(batch_argmax_[rank].size(), rank, row, rows.size(), "batch argmax", err)) return false;
                parts[rank] = batch_argmax_[rank][row];
            }
            if (!reduce_row_argmax(parts, greedy_out[row], err)) return false;
        }
        return true;
    }

    bool reduce_batch_topk(const std::vector<sv::BatchRow>& rows, std::vector<sv::TopkRow>& topk_out,
                           std::string& err) const {
        topk_out.assign(rows.size(), sv::TopkRow{});
        std::vector<RankTopkRow> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_topk) continue;
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (!rank_has_row(batch_topk_[rank].size(), rank, row, rows.size(), "batch topk", err)) return false;
                parts[rank] = batch_topk_[rank][row];
            }
            if (!reduce_row_topk(parts, topk_out[row], err)) return false;
        }
        return true;
    }

    void note_verify_depth(const Rank& r) {
        const uint32_t depth = cfg_.mtp ? session::max_verify_depth(r) : 0u;
        // The shared piece (r.piece): solo pieces widen the rings, not how far a reuse reaches back or the ladder.
        const ChunkLimits lim = M::chunk_limits(r);
        const uint32_t min_room   = std::min(lim.ring_room, lim.tail_room);
        const uint32_t raw_room   = min_room > 0u ? (min_room - 1u) : 0u;
        const uint32_t troom      = raw_room > 16u ? (raw_room - 16u) : 0u;
        const auto     held       = team_.lock();
        verify_depth_         = std::min(verify_depth_, depth);
        prefix_truncate_room_ = std::min(prefix_truncate_room_, troom);
        ladder_               = session::rank_ladder(r);
        piece_rows_           = r.piece;
    }

    void note_free(Rank& r) {
        uint64_t held = 0u;
        for (const ge::HbmAlloc& a : r.card.held()) held += a.bytes;
        const uint64_t free = held < ge::kGaudi2UsableHbmBytes ? ge::kGaudi2UsableHbmBytes - held : 0u;
        const auto     lock = team_.lock();
        free_hbm_ = std::min(free_hbm_, free);
    }

    // A step order some rank refused runs once more, the host state it moved put back on every rank before.
    bool run(const Work& w, std::string& err) {
        if (!is_step_order(w)) return team_.run(w, &err);
        Work again           = w;
        again.rerun          = true;
        const uint32_t rows  = w.order == Work::Order::StepBatch && w.rows != nullptr ? static_cast<uint32_t>(w.rows->size()) : 1u;
        const auto refusal   = [this](uint32_t i) -> const rr::StepRefusal& { return ranks_[i]->step_refusal; };
        const auto put_back  = [this] { for (const auto& r : ranks_) session::step_put_back(*r); };
        return team_.run_step(w, again, rows, refusal, put_back, &err);
    }

    void retire_host_jobs() {
        if (host_.on()) host_.retire({ranks_done(kvhost::kSpill), ranks_done(kvhost::kRestore)});
    }

    // Host tier jobs of `d` every rank has finished.
    uint64_t ranks_done(kvhost::Dir d) const {
        uint64_t done = std::numeric_limits<uint64_t>::max();
        for (const kvhost::Lane& lane : lanes_) done = std::min(done, lane.done(d));
        return done;
    }

    ab::Turns turns_{[](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); }};  // BANZ_CORE_AB
    uint64_t  turn_no_ = 0u;     // moved sides so far; written while every rank is idle
    bool      in_turn_ = false;  // the loop thread is inside a step order
    const Config&                                   cfg_;
    size_t                                              vocab_;
    bool                                                batch_step_ = false;
    banz::RankOrderReduce                               reduce_;
    std::vector<std::vector<float>>                     shards_;
    std::vector<std::vector<std::vector<float>>>        batch_shards_;
    std::vector<RankArgmax>                         argmax_1_;
    std::vector<std::vector<RankArgmax>>            batch_argmax_;
    std::vector<RankTopkRow>                        topk_1_;
    std::vector<std::vector<RankTopkRow>>           batch_topk_;
    std::vector<RankDraftTop>                        mtp_topk_;    // Drafts: each rank's parallel top-k draft cands
    std::vector<ChatBooks>                                chats_;   // Drafts: a chat slot's tap rows and rings
    db::Books<TapRow, typename M::Ring>                 behind_{M::kBehind, [this](uint32_t slot) {  // commit behind the check
        ChatBooks* s = chat(slot);
        return s != nullptr ? &s->ring : nullptr;
    }};
    sv::KvHostStore                                   host_;   // the loop thread's
    std::vector<kvhost::Lane> lanes_ = std::vector<kvhost::Lane>(cfg_.world);  // each its rank thread's
    std::vector<std::unique_ptr<Rank>> ranks_;
    cw::RankCrew<Work>                     team_;  // the ranks' threads, orders out, reports back; stopped first
    std::atomic<bool>                      warm_{false};
    uint64_t                               free_hbm_ = ge::kGaudi2UsableHbmBytes;
    uint32_t                               verify_depth_         = std::numeric_limits<uint32_t>::max();
    uint32_t                               prefix_truncate_room_ = std::numeric_limits<uint32_t>::max();
    ::banz::core::PromptLadder               ladder_{};        // BANZ_PROMPT_LADDER: the ranks' prompt ladder
    uint32_t                               piece_rows_ = 0u;  // a slot's shared piece rows (Rank::piece)
    std::vector<sv::BatchRow>              next_pf_hint_rows_;
};

}  // namespace banz::core::session
