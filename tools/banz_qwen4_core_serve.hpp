// SPDX-License-Identifier: Apache-2.0
// Qwen4 on the core serve loop, its one card runner (banz_qwen4_core_engine.hpp) and its TP runner
// (banz_qwen4_tp_core_card.hpp). The core loop (engine/include/banz/core/serve/batch_loop.hpp) plans,
// admits, cancels and ends the chats and writes the frames; Qwen4 gives its card calls (a prompt piece of one seat,
// one write row for each of several seats) through banz/core/serve/piece_card.hpp and its token facts (end tokens,
// thinking rule). Greedy on the card; a row a chat's settings draw is the card's draw when it makes one
// (model_facts.hpp RowAsk), else its logits go through the full row host sampler. DFlash2 drafts go through
// the core's SpecDecoder with Qwen4's drafter and depth rule (banz_qwen4_core_drafts.hpp) when the runner gives
// them. The runner's prefix checkpoints (card and host memory, the system prompt marks)
// go through the core's prefix store (banz/core/serve/prefix_store.hpp) when the runner gives it; get_levers and
// pictures through the core Inbox (LoopExtras). Prompt pieces beside writers follow the core's read and
// write rule (BANZ_CORE_RW_ORDER mixed, the default: one card call when the card's fit takes the step, else the pieces
// first and the writers next step; a card without the mixed call runs both in one step; apart, k: the core order).
// A lone writer takes the card's joined cycle when the card offers it (banz/core/serve/joined_cycle.hpp).
// Not here: a request's own levers (refused, every chat runs with the levers of the start).
// The core loop still sits behind the DeepSeek serve header's prelude (its constants and namespaces, CORE_DEBT);
// this header includes it whole until that prelude moves into the core.
#pragma once

#include "banz/core/state/checkpoint_store.hpp"
#include "banz/core/guided/guide.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/piece_card.hpp"
#include "banz/core/serve/prefix_store.hpp"
#include "banz/core/serve/row_draw.hpp"
#include "banz_dsv41_serve.hpp"
#include "banz_qwen4_core_drafts.hpp"
#include "banz_qwen4_core_pictures.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>

namespace banz_qwen4_core_serve {

namespace sv = banz::dsv41::serve;
namespace cs = banz::core::serve;
namespace q3 = banz_qwen4_p3;
namespace sc = banz::core::serve::sched;

// BANZ_CORE_SERVE_LOOP: this is the only loop, so unset, empty or "1"; "" when `v` is taken, else why the start stops.
inline std::string loop_refused(const char* v) {
    if (v == nullptr || *v == '\0' || std::string_view(v) == "1") return "";
    return "BANZ_CORE_SERVE_LOOP=" + std::string(v) + ": this runner has only the core loop (1 or unset)";
}

// The core serve loop's switches as a card start reads them, in its order (the loop switch, BANZ_CORE_DRAFT_ROWS,
// then BANZ_CORE_RW_ORDER and _K), for a dry start: "" when the start takes them, else the
// reason the card start would print after "[CORE_SERVE_LOOP] refused: ".
inline std::string switch_refusal() {
    std::string err = loop_refused(std::getenv("BANZ_CORE_SERVE_LOOP"));
    if (err.empty()) (void)banz::core::serve::draft_rows::from_env(err);
    if (err.empty()) (void)banz::core::serve::rw_hook::make_hook(false, err);
    return err;
}

// Qwen4's tokens: two end tokens; a chat's last token (the end token too) goes as a token frame before the done
// frame, as the runner's own loop sends it; thinking follows every opening and closing token of the prompt, and the
// delimiters and end tokens are never thinking themselves.
inline cs::ModelFacts facts() {
    cs::ModelFacts f;
    f.end_tokens              = {q3::kQwen4ImEndTokId, q3::kQwen4PleEosTokId};
    f.token_frame_before_done = true;
    f.think_close             = q3::kQwen4ThinkCloseTokId;
    f.think_marks             = {{q3::kQwen4ThinkOpenTokId}, {q3::kQwen4ThinkCloseTokId}};
    f.thinking_at_start       = [](const std::vector<int32_t>& prompt) {
        q3::ThinkStateTracker t;
        t.seed_from_prompt(prompt);
        return t.in_think;
    };
    f.think_step = [](int32_t tok, bool& state) {
        q3::ThinkStateTracker t;
        t.in_think     = state;
        const bool was = t.step(tok);
        state          = t.in_think;
        return was;
    };
    f.draw = cs::row_draw;
    return f;
}

// The core loop's stepper over Qwen4's card calls. A failed call is a refused step (only its chats end) while
// `healthy` says so; else every chat ends.
class CardStepper final : public sv::BatchStepper {
public:
    CardStepper(cs::PieceCardOps ops, uint32_t seats, std::function<uint64_t()> free_hbm, std::function<bool()> healthy)
        : card_(std::move(ops), seats), free_hbm_(std::move(free_hbm)), healthy_(std::move(healthy)) {}

    bool reset_slot(uint32_t slot_id, std::string& err) override { return card_.reset(slot_id, err); }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string& err) override {
        std::vector<int32_t> greedy;
        return run(rows, logits_out, greedy, err);
    }
    bool step_batch_greedy(const std::vector<sv::BatchRow>& rows, uint32_t, bool,
                           std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                           std::string& err) override {
        return run(rows, logits_out, greedy_out, err);
    }
    uint64_t free_hbm_bytes() const override { return free_hbm_ ? free_hbm_() : 0ULL; }
    // The card's joined cycle (its fused lone cycle); a failed one is refused like a failed step.
    bool offers_joined() const override { return card_.joins(); }
    bool joined_cycle(const cs::JoinedAsk& ask, cs::JoinedOut& out, std::string& err) override {
        refused_      = false;
        const bool ok = card_.joined(ask, out, err);
        if (!ok) refused_ = healthy_ ? healthy_() : false;
        return ok;
    }
    bool     last_step_refused() const override { return refused_; }
    float    logit_scale(size_t row) const override { return card_.scale(row); }
    // Drafts on: the deepest verify (rows past the anchor) the card takes.
    void     set_max_verify_depth(uint32_t depth) noexcept { max_verify_ = depth; }
    uint32_t max_verify_depth() const override { return max_verify_; }
    // With drafts the drafter's settle takes a verify's rejected rows back (Df2Ops::settle, one call a step for every
    // lane with the kept counts of the core's accept), so the loop's rollback order has nothing left to do.
    bool rollback_slots_batch(std::span<const sv::RollbackReq> reqs, std::string& err) override {
        return max_verify_ > 0u ? true : sv::BatchStepper::rollback_slots_batch(reqs, err);
    }
    // The runner's prefix checkpoints as the core's prefix store (empty ops: none, as before).
    void set_prefix_store(cs::PrefixStoreOps ops) {
        store_    = std::move(ops);
        store_on_ = static_cast<bool>(store_.restore) || static_cast<bool>(store_.save);
    }
    cs::PrefixStoreOps* prefix_store() override { return store_on_ ? &store_ : nullptr; }
    // What the model does when a chat takes a seat and leaves it (BatchStepper::seat_chat, seat_left).
    using TakeSeat = std::function<bool(uint32_t seat, const cs::Request& req, const std::string& pictures, std::string& err)>;
    void set_seats(TakeSeat take, std::function<void(uint32_t)> left) {
        take_seat_ = std::move(take);
        left_seat_ = std::move(left);
    }
    bool seat_chat(uint32_t slot_id, const cs::Request& req, const std::string& pictures, std::string& err) override {
        return !take_seat_ || take_seat_(slot_id, req, pictures, err);
    }
    void seat_left(uint32_t slot_id) override {
        if (left_seat_) left_seat_(slot_id);
    }
    // Runs once the last seated chat left (BatchStepper::all_free).
    void set_all_free(std::function<void()> fn) { all_free_ = std::move(fn); }
    void all_free() override {
        if (all_free_) all_free_();
    }
    void                        set_steering(banz::core::steer::Chats* chats) noexcept { steering_ = chats; }
    banz::core::steer::Chats*   steering() override { return steering_; }
    // A seat the store restored reads on from the saved prefix (its state is already there).
    bool resume_slot(uint32_t slot_id, std::span<const int32_t>, uint64_t, bool, std::string& err) override {
        if (!store_on_) return (err = "this stepper resumes only prefixes its store restored", false);
        return card_.resume(slot_id, err);
    }
    // The mixed setting: a step of pieces and writers is one card call when the card's fit takes it, with the pieces
    // it keeps, cut as it says; when the fit refuses the loop splits it. A card without the mixed call (the TP
    // runner) runs the step whole as its separate calls, as before the setting: it never loses a writing step.
    bool fit_mixed(sc::StepPlan& plan) override {
        if (!card_.mixes()) return true;
        cs::MixedStep m;
        for (const sc::ScheduledDecode& d : plan.decodes) {
            m.seats.push_back(d.slot_id);
            m.pos.push_back(uint32_t(d.position));
        }
        for (const sc::ScheduledPrefill& p : plan.prefills) {
            m.pieces.push_back({p.slot_id, p.start_offset, p.chunk_len, p.is_final_chunk});
        }
        if (!card_.fit(m)) return false;
        std::vector<sc::ScheduledPrefill> kept;
        uint32_t                          tokens = 0u;
        for (size_t i = 0u; i < m.pieces.size(); ++i) {
            if (m.pieces[i].rows == 0u) continue;
            sc::ScheduledPrefill p = plan.prefills[i];
            p.is_final_chunk       = p.is_final_chunk && m.pieces[i].rows >= p.chunk_len;
            p.chunk_len            = std::min(p.chunk_len, m.pieces[i].rows);
            tokens += p.chunk_len;
            kept.push_back(p);
        }
        if (kept.empty()) return false;
        plan.prefills                 = std::move(kept);
        plan.scheduled_prefill_tokens = tokens;
        return true;
    }

private:
    bool run(const std::vector<sv::BatchRow>& rows, std::vector<std::vector<float>>& logits,
             std::vector<int32_t>& greedy, std::string& err) {
        refused_      = false;
        const bool ok = card_.step(rows, logits, greedy, err);
        if (!ok) refused_ = healthy_ ? healthy_() : false;
        return ok;
    }

    cs::PieceCard               card_;
    std::function<uint64_t()>   free_hbm_;
    std::function<bool()>       healthy_;
    std::function<void()>       all_free_{};
    TakeSeat                    take_seat_{};
    std::function<void(uint32_t)> left_seat_{};
    bool                        refused_    = false;
    uint32_t                    max_verify_ = 0u;
    cs::PrefixStoreOps          store_{};
    bool                        store_on_   = false;
    banz::core::steer::Chats*   steering_   = nullptr;  // BANZ_CORE_STEER
};

// What a runner answers beside the chats: get_levers (empty: "unsupported command") and pictures (off: the field is
// ignored, as without BANZ_VISION=1).
struct LoopExtras {
    std::function<std::string()> levers;
    bool                         pictures      = false;
    bool                         refuse_levers   = false;  // a request's own levers get an error frame
    bool                         tokens_behind   = false;  // token lines go out on a thread of their own
    std::function<uint32_t(size_t)> piece_rows{};          // ModelFacts::piece_rows
    std::shared_ptr<banz::core::guided::Guide> guide{};  // BANZ_CORE_GUIDED=1: chats with an answer format
};

// The guide of BANZ_CORE_GUIDED into `extras`; false: the start is refused (the line says why).
inline bool make_guide(size_t vocab, LoopExtras& extras) {
    std::string err;
    extras.guide = banz::core::guided::from_env(vocab, facts().end_tokens, err);
    if (!err.empty()) std::fprintf(stderr, "[CORE_SERVE_LOOP] refused: %s\n", err.c_str());
    return err.empty();
}
inline std::string_view ready_fields(const LoopExtras& extras) {
    return extras.guide != nullptr ? banz::core::guided::kReadyField : "";
}

inline constexpr const char* kLeversRefused =
    "a request changes no levers here: every chat runs with the levers of the start (get_levers)";

// The core Inbox for the runner: its token bound, prefix checkpoint commands when its store is on, the extras.
inline void setup_inbox(sv::Inbox& inbox, size_t vocab, const LoopExtras& extras) {
    inbox.set_token_bound(uint32_t(vocab));
    if (extras.levers) inbox.set_levers(extras.levers);
    if (extras.pictures) inbox.set_stage_reader(picture_stage);
    if (extras.refuse_levers) inbox.refuse_field("levers", kLeversRefused);
}

// The core's draft settings for Qwen4's drafter: a fixed depth up to the lone block; the core's own suffix drafts,
// trees, confidence gate and goodput plan stay off (the drafter plans its depths, DraftSource::plan_depths).
inline sv::mtp::MtpConfig spec_config(const Df2Rule& rule) {
    sv::mtp::MtpConfig cfg{};
    cfg.mode        = sv::mtp::MtpMode::Fixed;
    const uint32_t top = df2_top_rows(rule);  // off: the lone block
    cfg.fixed_nextn    = top > 1u ? top - 1u : 0u;
    cfg.block_size  = cfg.fixed_nextn;
    return cfg;
}

inline void use_drafts(CardStepper& stepper, sv::SpecDecoder& spec, const Df2Rule& rule) {
    stepper.set_max_verify_depth(df2_top_rows(rule) - 1u);
    spec.set_suffix_enabled(rule.suffix);
    spec.set_tree_enabled(false);
    spec.set_conf_gate_enabled(false);
    spec.set_goodput_enabled(false);
}

// The core loop's settings for Qwen4: `seats` places, positions up to `max_positions`, pieces of at most
// `max_piece` rows (the card's own cap still cuts them).
inline sc::SchedConfig sched_config(uint32_t seats, uint32_t max_positions, uint32_t max_piece) {
    sc::SchedConfig cfg{};
    cfg.max_slots              = seats;
    cfg.max_positions          = max_positions;
    cfg.max_slot_prefill_chunk = max_piece;
    return cfg;
}

// Serves stdin on the core loop until the client closes it (the runner sent its ready frame already); the frames
// go through `ch`; `drafts` (null: none) drafts on the card's verify call. Returns the process exit code (1: the loop
// ended on a failed card; the caller exits at once when the card is poisoned).
template <class StepperT>  // CardStepper, or the core's stand-in of a card (no drafts)
int run(StepperT& stepper, q3::StdioJsonlChannel& ch, const sc::SchedConfig& cfg, size_t vocab,
               Df2Drafts* drafts = nullptr, const LoopExtras& extras = {}) {
    std::string oerr;
    const auto  order = banz::core::serve::rw_hook::make_hook(false, oerr);
    if (!oerr.empty()) {
        std::fprintf(stderr, "[CORE_SERVE_LOOP] refused: %s\n", oerr.c_str());
        return 2;
    }
    sv::Wire  wire([&ch](const std::string& line) { ch.send_line(line); });
    if (extras.tokens_behind) wire.tokens_behind();
    sv::Inbox inbox(wire, true, stepper.prefix_store() != nullptr);
    setup_inbox(inbox, vocab, extras);
    const auto    reader = sv::read_stdin(inbox);
    sv::BatchLoop loop(stepper, wire, inbox, vocab, cfg);
    loop.set_radix_checkpoints(false);  // the store answers the checkpoint commands; the loop's own reuse stays off
    cs::ModelFacts model = facts();
    model.piece_rows     = extras.piece_rows;
    loop.set_model_facts(std::move(model));
    if (extras.guide != nullptr) loop.set_guide(extras.guide);
    PictureRuns pictures;
    if (extras.pictures) loop.set_vision(&pictures);
    if (order) {
        loop.set_rw_order(order.get());
        std::fprintf(stderr, "%s\n", banz::core::rw::start_line(order->order().rule()).c_str());
    }
    std::optional<sv::SpecDecoder> spec;
    if constexpr (std::is_same_v<StepperT, CardStepper>) {
        if (drafts != nullptr) {
            spec.emplace(stepper, *drafts, spec_config(drafts->rule()), sv::spec_switches());
            use_drafts(stepper, *spec, drafts->rule());
            loop.set_speculation(&*spec);
        }
    }
    std::fprintf(stderr, "[CORE_SERVE_LOOP] on: seats %u, positions %u, piece %u\n", cfg.max_slots,
                 cfg.max_positions, cfg.max_slot_prefill_chunk);
    const bool ok = loop.run();
    if (spec && drafts != nullptr) {
        std::fprintf(stderr, "%s drafter_lost=%llu\n", sv::format_mtp_stats(spec->stats()).c_str(),
                     (unsigned long long)drafts->lost());
    }
    return ok ? 0 : 1;
}

// A dry start (--dry-run: no card): the core loop on a made up reply (a thinking span, one token, the end), with saved
// prefixes by their ids, so a client can try the frames, cancel, checkpoints and get_levers. Returns the exit code.
struct DryCard {
    static constexpr int32_t kReply[] = {q3::kQwen4ThinkOpenTokId, 760, q3::kQwen4ThinkCloseTokId, 11751, q3::kQwen4ImEndTokId};
    size_t                                   vocab;
    std::vector<size_t>                      said;  // tokens of the reply each seat has
    std::map<uint64_t, std::vector<int32_t>> saved{};
    uint64_t                                 next_id = banz::core::state::kRunnerCheckpointIdTag;

    int32_t say(uint32_t seat) { return kReply[std::min(said[seat]++, std::size(kReply) - 1u)]; }
    void    row(int32_t tok, std::vector<float>& logits) const {
        logits.assign(vocab, 0.0f);
        logits[size_t(tok)] = 20.0f;
    }
    cs::PieceCardOps ops() {
        cs::PieceCardOps o;
        o.read = [this](uint32_t seat, uint32_t, std::span<const int32_t>, bool last, int32_t& next, std::vector<float>* lg,
                        std::string&) {
            said[seat] = 0u;
            if (last) next = say(seat);
            if (last && lg != nullptr) row(next, *lg);
            return true;
        };
        o.write = [this](std::span<const int32_t>, std::span<const uint32_t>, std::span<const uint32_t> seats,
                         std::vector<int32_t>& next, std::string&) {
            next.clear();
            for (const uint32_t s : seats) next.push_back(say(s));
            return true;
        };
        o.write_logits = [this](int32_t, uint32_t, uint32_t seat, std::vector<float>& lg, float&, std::string&) {
            return (row(say(seat), lg), true);
        };
        return o;
    }
    cs::PrefixStoreOps store() {
        cs::PrefixStoreOps o;
        o.restore = [this](uint32_t, const cs::Request& r, std::span<const int32_t> ids, uint32_t limit) {
            const auto hit = r.has_checkpoint_id ? saved.find(r.checkpoint_id) : saved.end();
            const bool fits = hit != saved.end() && hit->second.size() <= limit &&
                              std::equal(hit->second.begin(), hit->second.end(), ids.begin());
            return fits ? uint32_t(hit->second.size()) : 0u;
        };
        o.save = [this](uint32_t, const cs::Request&, std::span<const int32_t> ids, uint32_t n, cs::PrefixSaved& out) {
            out        = cs::PrefixSaved{++next_id, std::max<uint64_t>(4096u, uint64_t(n) * 1024u), false};
            saved[out.checkpoint_id].assign(ids.begin(), ids.begin() + std::ptrdiff_t(n));
            return true;
        };
        o.evict = [this](uint64_t id) { return saved.erase(id); };
        return o;
    }
};

inline int serve_dry(q3::StdioJsonlChannel& ch, const char* model, uint32_t tp, const std::string& effort,
                     std::string levers, uint32_t seats, size_t vocab) {
    DryCard     card{vocab, std::vector<size_t>(seats, 0u)};
    CardStepper stepper(card.ops(), seats, [] { return uint64_t(1) << 30u; }, [] { return true; });
    stepper.set_prefix_store(card.store());
    LoopExtras extras;
    extras.levers        = [levers = std::move(levers)] { return levers; };
    extras.refuse_levers = true;
    ch.send_ready(model, tp, true, effort, seats, true, true, true, true);
    return run(stepper, ch, sched_config(seats, 1u << 20u, 2048u), vocab, nullptr, extras);
}

}  // namespace banz_qwen4_core_serve
