// SPDX-License-Identifier: Apache-2.0
// CTest dsv41_mtp16_async_pipe: deploy/dsv41/ds52_tp4.env as a whole, no card. BANZ_DSV41_MTP_MAX_SLOTS=16,
// BANZ_CORE_ASYNC_HOST_PIPE=1 and BANZ_CORE_TIGHT_STEP_BUCKETS=1 together on 24 chat slots:
//   the file       what a shell holds after best_config.env and ds52_tp4.env, held against ds51_tp4.env;
//   KV_QUANT       which starts beside the 4 bit KV pages are refused, as a rule and as the switches are read;
//   the sizes      launch sizes, draft fill sizes and boot warm list of the file;
//   the serve loop 1 to 24 chats on a card of host memory with the real launch rules, window rings and tail rings: every
//                  row is checked against the ring rows it reads, every chat against the text the made up model says;
//   the tables     the small tables of launches of 1 to 96 rows over 24 slots, with and without the async prep.
// A switch is read once a process, so each case is this program started again with its own switches.
//   test_dsv41_mtp16_async_pipe <source dir>          all but the grid
//   test_dsv41_mtp16_async_pipe <source dir> --grid   prompts of 4K, 14K and 40K tokens by 1, 4, 8, 12 and 16 chats
#include "../../tools/banz_dsv41_session.hpp"
#include "../../tools/banz_dsv41_serve.hpp"
#include "core_session_toy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>

extern "C" char** environ;

namespace {

namespace dw = banz::dsv41;
namespace sv = banz::dsv41::serve;
namespace ss = banz::dsv41::session;
namespace cs = banz::core::session;
namespace pw = banz::core::prewarm;
using toy::check;

using Env = std::map<std::string, std::string>;

constexpr uint32_t kSlots  = 24u;
constexpr uint32_t kChunk  = 2048u;  // prompt rows a launch
constexpr uint32_t kRoom   = 65536u;
constexpr size_t   kCancelStep = 6u;  // the prompts of 24 chats of 300 tokens are read, the shortest chat still writes

// ---- the made up model: the next token is a function of every token before it, so one wrong KV row changes the text ----

constexpr int32_t kFirstToken = 16;
constexpr size_t  kVocab      = 512u;

uint64_t mix(uint64_t h, int32_t token) {
    h = (h ^ uint64_t(uint32_t(token))) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29u);
}
int32_t says(uint64_t h) { return kFirstToken + int32_t((h >> 17u) % (kVocab - size_t(kFirstToken))); }

std::vector<int32_t> prompt_of(uint32_t chat, uint32_t tokens) {
    std::mt19937         rng(chat + 1u);
    std::vector<int32_t> p(tokens);
    for (int32_t& t : p) t = kFirstToken + int32_t(rng() % (kVocab - size_t(kFirstToken)));
    return p;
}

std::vector<int32_t> text_after(const std::vector<int32_t>& prompt, size_t tokens) {
    uint64_t h = 0u;
    for (const int32_t t : prompt) h = mix(h, t);
    std::vector<int32_t> out;
    while (out.size() < tokens) out.push_back(says(h)), h = mix(h, out.back());
    return out;
}

// ---- a card of host memory: the session's launch rules over rings that forget what was overwritten ----

struct RingRow {
    int32_t position = -1, token = -1;
};

struct Seat {
    std::vector<int32_t>  fed;     // tokens by position, rejected drafts cut
    std::vector<uint64_t> state;   // of the made up model after each
    std::vector<RingRow>  window;  // row p mod ring
    std::vector<RingRow>  tail;    // row p mod tail rows
};

// What one step held, for the rules on who drafts and how full launches are.
struct StepSeen {
    uint32_t writers = 0u, drafting = 0u, rows = 0u, launched = 0u, prompt_rows = 0u;
};

class RingCard final : public sv::BatchStepper {
public:
    explicit RingCard(uint32_t prompt) : prompt_(prompt), seats_(kSlots) {
        dw::StepViews v;
        v.kv.emplace_back();
        v.kv.back().window = ss::kWindow;
        v.kv.back().ring   = ss::kWindow + kChunk;
        v.tails.emplace_back();
        v.tails.back().ratio = ss::kTailAlign;
        v.tails.back().ring  = ss::tail_rows(kChunk);
        limits_              = ss::chunk_limits(v, kChunk, kChunk);
        ring_rows_           = v.kv.back().ring;
        tail_rows_           = v.tails.back().ring;
        for (Seat& s : seats_) clear(s);
    }

    const std::vector<StepSeen>& steps() const { return steps_; }
    size_t   rollbacks() const { return rollbacks_; }
    size_t   most_back() const { return most_back_; }
    size_t   length(uint32_t slot) const { return seats_[slot].fed.size(); }
    uint64_t state_of(uint32_t slot) const { return seats_[slot].state.empty() ? 0u : seats_[slot].state.back(); }

    uint32_t room() const { return std::min(limits_.ring_room, limits_.tail_room); }
    uint32_t max_verify_depth() const override { return room(); }
    uint32_t max_prefix_truncate_room() const override { return room() - 1u - 16u; }  // as ChatCrew::note_verify_depth
    uint64_t free_hbm_bytes() const override { return 4ull << 30u; }

    bool reset_slot(uint32_t slot, std::string& err) override {
        if (slot >= seats_.size()) return (err = "reset of slot " + std::to_string(slot), false);
        return clear(seats_[slot]), true;
    }

    bool rollback_slot(uint32_t slot, std::span<const int32_t> tail, uint64_t committed, std::string& err) override {
        if (slot >= seats_.size()) return (err = "rollback of slot " + std::to_string(slot), false);
        Seat& s = seats_[slot];
        if (committed > s.fed.size() || s.fed.size() - committed > room() || tail.size() > committed) {
            return (err = "slot " + std::to_string(slot) + " back from " + std::to_string(s.fed.size()) + " to " +
                          std::to_string(committed), false);
        }
        if (!std::equal(tail.begin(), tail.end(), s.fed.begin() + std::ptrdiff_t(committed - tail.size()))) {
            return (err = "slot " + std::to_string(slot) + ": the kept tail is not what was fed", false);
        }
        ++rollbacks_;
        most_back_ = std::max(most_back_, s.fed.size() - size_t(committed));
        s.fed.resize(committed), s.state.resize(committed);
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded, bool sync,
                    std::vector<std::vector<float>>& logits, std::string& err) override {
        std::vector<int32_t>     greedy;
        std::vector<sv::TopkRow> topk;
        return step_batch_reduced(rows, padded, sync, logits, greedy, topk, err);
    }

    // As cs::step_batched_rows cuts a step: each slot's rows together, in launches at the session's sizes.
    bool step_batch_reduced(const std::vector<sv::BatchRow>& asked_rows, uint32_t padded, bool,
                            std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy,
                            std::vector<sv::TopkRow>& topk, std::string& err) override {
        std::vector<cs::BatchRow> rows(asked_rows.size());
        for (size_t i = 0u; i < rows.size(); ++i) {
            rows[i].slot_id = asked_rows[i].slot_id, rows[i].position = asked_rows[i].position;
            rows[i].token = asked_rows[i].token, rows[i].want_logits = asked_rows[i].want_logits;
        }
        logits.assign(rows.size(), {}), greedy.assign(rows.size(), -1), topk.assign(rows.size(), {});
        if (!cs::check_rows(rows.data(), rows.size(), kSlots, kRoom, err)) return false;
        const cs::BatchSplit split = cs::split_rows(rows.data(), rows.size(), kSlots);
        if (!split.serial.empty()) return (err = "a slot's rows are not consecutive: " + split.why, false);
        StepSeen seen = writers_of(rows);
        for (const cs::Launch& l : ss::launches(rows.data(), split.batched, banz::core::tight::on() ? 0u : padded, limits_)) {
            const auto sizes = ss::row_buckets();
            if (l.bucket < l.at.size() || std::find(sizes.begin(), sizes.end(), l.bucket) == sizes.end()) {
                return (err = std::to_string(l.at.size()) + " rows in no launch size", false);
            }
            seen.launched += l.bucket;
            if (!launch(rows, l, err)) return false;
            for (const size_t i : l.at) greedy[i] = says(seats_[rows[i].slot_id].state[size_t(rows[i].position)]);
        }
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits[i].assign(kVocab, -5.0f);
            logits[i][size_t(greedy[i])] = 10.0f;
        }
        steps_.push_back(seen);
        return true;
    }

private:
    void clear(Seat& s) const {
        s.fed.clear(), s.state.clear();
        s.window.assign(ring_rows_, {}), s.tail.assign(tail_rows_, {});
    }

    StepSeen writers_of(const std::vector<cs::BatchRow>& rows) const {
        std::vector<uint32_t> written(kSlots, 0u);
        StepSeen              seen;
        seen.rows = uint32_t(rows.size());
        for (const cs::BatchRow& r : rows) {
            if (uint32_t(r.position) < prompt_) ++seen.prompt_rows;
            else ++written[r.slot_id];
        }
        for (const uint32_t n : written) seen.writers += n > 0u ? 1u : 0u, seen.drafting += n > 1u ? 1u : 0u;
        return seen;
    }

    static bool holds(const std::vector<RingRow>& ring, const Seat& s, int32_t p) {
        const RingRow& row = ring[size_t(p) % ring.size()];
        return row.position == p && row.token == s.fed[size_t(p)];
    }

    // The members of the row's pooling group that ran in earlier launches: read from the tail ring, not from the launch.
    static bool group_held(const Seat& s, int32_t first) {
        for (int32_t m = first / int32_t(ss::kTailAlign) * int32_t(ss::kTailAlign); m < first; ++m) {
            if (!holds(s.tail, s, m)) return false;
        }
        return true;
    }

    // One launch: all its rows written, then each row's window read back.
    bool launch(const std::vector<cs::BatchRow>& rows, const cs::Launch& l, std::string& err) {
        std::map<uint32_t, int32_t> first;
        for (const size_t i : l.at) {
            const cs::BatchRow& r = rows[i];
            Seat&               s = seats_[r.slot_id];
            if (size_t(r.position) != s.fed.size()) {
                return (err = "slot " + std::to_string(r.slot_id) + " holds " + std::to_string(s.fed.size()) +
                              " rows and is fed position " + std::to_string(r.position), false);
            }
            first.emplace(r.slot_id, r.position);
            s.state.push_back(mix(s.state.empty() ? 0u : s.state.back(), r.token));
            s.fed.push_back(r.token);
            s.window[size_t(r.position) % s.window.size()] = {r.position, r.token};
            s.tail[size_t(r.position) % s.tail.size()]     = {r.position, r.token};
        }
        for (const auto& [slot, p] : first) {
            if (!group_held(seats_[slot], p)) return (err = "a tail row was overwritten, slot " + std::to_string(slot), false);
        }
        for (const size_t i : l.at) {
            const Seat&   s    = seats_[rows[i].slot_id];
            const int32_t p    = rows[i].position;
            bool          same = true;
            for (int32_t q = std::max(0, p - int32_t(ss::kWindow) + 1); q <= p; ++q) same = same && holds(s.window, s, q);
            if (!same) return (err = "position " + std::to_string(p) + " reads a window row that is gone", false);
        }
        return true;
    }

    uint32_t              prompt_ = 0u, ring_rows_ = 0u, tail_rows_ = 0u;
    ss::ChunkLimits       limits_{};
    std::vector<Seat>     seats_;
    std::vector<StepSeen> steps_;
    size_t                rollbacks_ = 0u, most_back_ = 0u;
};

// Drafts the card's own next tokens, about one in five wrong, and checks the books at every commit.
class CardDrafts final : public sv::DraftSource {
public:
    explicit CardDrafts(const RingCard& card) : card_(card) {}

    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string& err) override {
        if (card_.length(slot) != size_t(p)) return (err = "a draft at a position the slot does not stand at", false);
        out.clear();
        uint64_t h = mix(card_.state_of(slot), anchor);
        while (out.size() < depth) {
            const bool wrong = (h >> 40u) % 5u == 0u;
            out.push_back(wrong ? kFirstToken + (says(h) - kFirstToken + 1) % int32_t(kVocab - size_t(kFirstToken)) : says(h));
            h = mix(h, out.back());
        }
        return true;
    }
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
        if (kept > 0u && card_.length(slot) == size_t(p) + kept) return true;
        return (err = "slot " + std::to_string(slot) + " commits " + std::to_string(kept) + " rows from " +
                      std::to_string(p) + " and holds " + std::to_string(card_.length(slot)), false);
    }

private:
    const RingCard& card_;
};

// ---- parts run in a process of their own, their asks in L03_ variables ----

uint32_t asked(const char* name, uint32_t otherwise = 0u) {
    const char* v = std::getenv(name);
    return v == nullptr ? otherwise : uint32_t(std::strtoul(v, nullptr, 10));
}

std::string field(const std::string& line, const std::string& key) {
    const size_t at = line.find("\"" + key + "\":");
    if (at == std::string::npos) return "";
    const size_t from = at + key.size() + 3u;
    if (line[from] == '"') return line.substr(from + 1u, line.find('"', from + 1u) - from - 1u);
    return line.substr(from, line.find_first_of(",}", from) - from);
}

struct Reply {
    std::vector<int32_t> tokens;
    std::string          end;
};

void read_frame(const std::string& line, std::map<uint64_t, Reply>& replies) {
    std::string id = field(line, "id");
    if (id.empty()) id = field(line, "req_id");
    if (id.empty()) return;
    Reply& r = replies[std::stoull(id)];
    if (const std::string tok = field(line, "tok"); !tok.empty()) r.tokens.push_back(std::stoi(tok));
    const std::string event = field(line, "event");
    if (event == "done") r.end = field(line, "finish_reason");
    if (event == "cancelled") r.end = event;
    if (event == "error") r.end = "error: " + field(line, "error");
}

// With the async pipe one call of the sink brings several token lines (serve::Wire::tokens_behind).
void read_frames(const std::string& lines, std::map<uint64_t, Reply>& replies) {
    std::istringstream in(lines);
    for (std::string line; std::getline(in, line);) read_frame(line, replies);
}

std::string enqueue(uint64_t id, const std::vector<int32_t>& prompt, uint32_t tokens) {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids + "],\"max_tokens\":" +
           std::to_string(tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]" +
           ",\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

// The runner's scheduler settings under best_config.env (sched_config in tools/banz_dsv41_runner.cpp).
dw::sched::SchedConfig sched_config() {
    dw::sched::SchedConfig c{};
    c.max_slots                 = kSlots;
    c.max_positions             = kRoom;
    c.solo_prefill_budget       = kChunk;
    c.concurrent_prefill_budget = kChunk;
    if (banz::core::tight::on()) c.beside_sizes.assign(ss::row_buckets().begin(), ss::row_buckets().end());
    return c;
}

// Chat c asks for more tokens than chat c - 1, by more than the steps their prompts are read apart: they leave one after
// another, and when the 17th is gone the other 16 still have words to draft.
uint32_t tokens_of(uint32_t chat, uint32_t base) { return base + 8u * chat; }

void check_replies(std::map<uint64_t, Reply>& replies, uint32_t chats, uint32_t prompt, uint32_t base, uint32_t cancelled) {
    for (uint32_t c = 0u; c < chats; ++c) {
        const Reply&               r    = replies[c + 1u];
        const std::vector<int32_t> want = text_after(prompt_of(c, prompt), tokens_of(c, base));
        const std::string          who  = "chat " + std::to_string(c + 1u) + " of " + std::to_string(chats);
        if (c + 1u == cancelled) {
            check(r.end == "cancelled" && r.tokens.size() < want.size() &&
                      std::equal(r.tokens.begin(), r.tokens.end(), want.begin()), who + " cancelled: " + r.end);
            continue;
        }
        check(r.end == "length" && r.tokens == want, who + ": " + std::to_string(r.tokens.size()) + " of " +
                                                         std::to_string(want.size()) + " tokens, end '" + r.end + "'");
    }
}

void check_who_drafts(const std::vector<StepSeen>& steps, uint32_t chats, uint32_t cap) {
    uint32_t most = 0u, drafting = 0u, crowded = 0u, crowded_drafts = 0u, idle = 0u;
    for (const StepSeen& s : steps) {
        most     = std::max(most, s.writers);
        drafting = std::max(drafting, s.drafting);
        if (s.writers > cap) ++crowded, crowded_drafts += s.drafting;
        else if (s.prompt_rows == 0u) idle += s.writers - s.drafting;
    }
    check(most == chats, "every chat writes at once: " + std::to_string(most) + " of " + std::to_string(chats));
    check(drafting == std::min(chats, cap), "chats that draft in one step: " + std::to_string(drafting));
    check((crowded > 0u) == (chats > cap) && crowded_drafts == 0u,
          std::to_string(crowded) + " steps over the cap, drafts in them: " + std::to_string(crowded_drafts));
    // At the cap or under it a chat goes without drafts only for its last token, once.
    check(idle <= chats, std::to_string(idle) + " writers without drafts in steps at or under the cap");
}

// Chats on the serve loop as the runner sets it up. Prints the write steps' counts for the parent.
int serve_part() {
    const uint32_t chats = asked("L03_CHATS", 1u), prompt = asked("L03_PROMPT", 300u), base = asked("L03_TOKENS", 40u);
    const uint32_t cancelled = asked("L03_CANCEL");
    std::map<uint64_t, Reply> replies;
    RingCard                  card(prompt);
    CardDrafts                drafts(card);
    size_t                    ticks = 0u;
    {
        sv::Wire wire([&](const std::string& l) { read_frames(l, replies); });
        if (banz::core::pipe::on()) wire.tokens_behind();
        sv::Inbox        inbox(wire, true, false);
        sv::BatchLoop    loop(card, wire, inbox, kVocab, sched_config());
        bool             ok    = true;
        const auto       rule  = sv::mtp::parse_mtp_config_from_env(&ok);
        const bool       plain = asked("L03_LIST_FILL") == 1u;
        sv::SpecDecoder  spec(card, drafts, rule, plain ? sv::spec_switches() : sv::spec_switches(ss::row_buckets()));
        loop.set_max_batch_rows(kChunk);
        loop.set_speculation(&spec);
        check(ok && spec.on(), "BANZ_DSV41_NEXTN turns the drafts on");
        for (uint32_t c = 0u; c < chats; ++c) inbox.line(enqueue(c + 1u, prompt_of(c, prompt), tokens_of(c, base)));
        const size_t most = 1000u + size_t(chats) * (prompt / 64u + tokens_of(chats, base));  // a loop that hangs ends here
        do {
            check(loop.tick(), "a step");
            if (++ticks == kCancelStep && cancelled > 0u) {
                inbox.line("{\"cmd\":\"cancel\",\"id\":" + std::to_string(cancelled) + "}");
            }
        } while (ticks < most && toy::g_fails == 0 && !(loop.scheduler().empty() && loop.pending_count() == 0u));
        check(ticks < most, "the loop comes to an end");
        wire.settle();
        std::printf("drafted %llu accepted %llu\n", static_cast<unsigned long long>(spec.stats().drafted),
                    static_cast<unsigned long long>(spec.stats().accepted));
    }
    check_replies(replies, chats, prompt, base, cancelled);
    if (cancelled == 0u) check_who_drafts(card.steps(), chats, sv::spec_switches().max_slots);
    check(card.rollbacks() > 0u && card.most_back() <= 5u, "rejected drafts are taken back, at most a block");
    uint64_t writes = 0u, rows = 0u, launched = 0u;
    for (const StepSeen& s : card.steps()) {
        if (s.prompt_rows > 0u || s.writers < chats) continue;  // all chats writing, no prompt beside them
        ++writes, rows += s.rows, launched += s.launched;
    }
    std::printf("writes %llu rows %llu launched %llu steps %zu\n", static_cast<unsigned long long>(writes),
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(launched), card.steps().size());
    return toy::g_fails == 0 ? 0 : 1;
}

int quant_part() {
    std::printf("%s", sv::kv_quant_refusal({dw::kv_quant_on(), true, true, dw::mme_idx_on(), dw::mme_attn_fp8_on(),
                                            dw::cascade_prefix_attn_on()}).c_str());
    return 0;
}

// The FP8 attention chain the switches pick.
int fp8_part() {
    namespace at = banz::core::attention;
    std::printf("fp8 %d column scales %d", at::mme_attn_fp8_on() ? 1 : 0, at::mme_attn_fp8_pv_colscale_on() ? 1 : 0);
    return 0;
}

template <class List>
void say(const char* name, const List& list) {
    std::printf("%s", name);
    for (const uint32_t b : list) std::printf(" %u", b);
    std::printf("\n");
}

// The launch sizes, what drafts fill up to, the same from the bucket list alone, and the boot warm list.
int sizes_part() {
    const uint32_t   most = asked("BANZ_DSV41_MAX_BATCH_BUCKET", 2048u);
    const pw::Parsed list = pw::parse_buckets(std::getenv("BANZ_DSV41_PREWARM_BUCKETS"), most, "");
    const auto       today = cs::row_buckets(ss::allowed_buckets());
    say("launch", ss::row_buckets());
    say("fill", sv::spec_switches(ss::row_buckets()).decode_buckets);
    say("list", sv::spec_switches().decode_buckets);
    say("warm", sv::with_finer_sizes(list, today, ss::row_buckets(), most).buckets);
    return 0;
}

// ---- the tables of 24 slots on the toy card ----

struct NoRows {  // the whole slab asks no row
    bool row(const toy::Kv&, int32_t, bool, std::vector<int32_t>&, std::vector<int32_t>&, std::string& err) const {
        return (err = "not asked", false);
    }
};

using Bucket = cs::BucketPlan<toy::Views, toy::Driver, toy::Write>;

struct PrepRank : toy::Rank {
    std::unique_ptr<cs::MetaPrep> meta_prep;
};

// A rank of 24 slots with a bucket plan for each launch size a write step takes.
template <class R>
struct TableSide {
    toy::Config                cfg;
    R                          r;
    std::map<uint32_t, Bucket> buckets;
    std::string                err;

    TableSide() {
        cfg.max_slots = kSlots, cfg.positions = 4096u;
        r.card.d.mem.assign(64u << 20u, 0xEEu);
        check(toy::open(r, cfg, err), "toy memory: " + err);
        const cs::TakeFn take = [&](uint64_t n) { return r.card.alloc(n, err); };
        for (const uint32_t b : ss::row_buckets()) {
            if (b < 2u || b > cs::kPrepMostRows) continue;
            check(cs::bucket_views(r.views, r.list_slice, b, take, 16u, buckets[b], err), "bucket views: " + err);
        }
    }
    ~TableSide() {
        if constexpr (requires { r.meta_prep; }) {
            if (r.meta_prep != nullptr) r.meta_prep->cancel();
        }
    }

    // One launch's tables as the card holds them: counts and lists, then the block tables' rows of its real rows.
    std::vector<int32_t> step(const cs::Launch& l, const std::vector<cs::BatchRow>& rows) {
        Bucket&                    b     = buckets.at(l.bucket);
        const std::vector<int32_t> slots = cs::launch_slots(rows.data(), l);
        check(cs::point_batch_tables(r, b, slots, err), "block tables: " + err);
        check(cs::write_batch_meta(r, b, cs::launch_positions(rows.data(), l), true, NoRows{}, err), "tables: " + err);
        std::vector<int32_t> v(b.slab->size() / 4u);
        std::memcpy(v.data(), r.card.d.at(b.meta_va), v.size() * 4u);
        for (size_t t = 0u; t < b.table_vas.size(); ++t) check_table(b, t, slots);
        return v;
    }

    void check_table(const Bucket& b, size_t t, const std::vector<int32_t>& slots) {
        for (size_t j = 0u; j < slots.size(); ++j) {
            if (slots[j] < 0) continue;
            std::vector<toy::Write> own;
            check(toy::chat_tables(r, b.views, uint32_t(slots[j]), own, err), "a slot's tables");
            const size_t bytes = b.table_per_row[t] * 4u;
            check(std::memcmp(r.card.d.at(b.table_vas[t] + j * bytes), own[t].values.data(), bytes) == 0,
                  "launch row " + std::to_string(j) + " points at slot " + std::to_string(slots[j]));
        }
    }
};

// The rows of `n` chats, `each` of them a chat (an anchor and its drafts), slots from `from` on.
std::vector<cs::BatchRow> chat_rows(const std::vector<int32_t>& at, uint32_t from, uint32_t n, uint32_t each) {
    std::vector<cs::BatchRow> rows;
    for (uint32_t c = 0u; c < n; ++c) {
        const uint32_t slot = (from + c) % kSlots;
        for (uint32_t k = 0u; k < each; ++k) {
            cs::BatchRow w;
            w.slot_id = slot, w.position = at[slot] + int32_t(k), w.want_greedy = true;
            rows.push_back(w);
        }
    }
    return rows;
}

// Steps of 1 to 24 chats, plain and with drafts in any order: the prep guesses each next step and is often wrong.
int tables_part() {
    TableSide<PrepRank>       ahead;
    TableSide<toy::Rank>      plain;
    std::mt19937              rng(9u);
    std::vector<int32_t>      at(kSlots);
    std::map<uint32_t, int>   ran;
    bool                      same = true;
    for (uint32_t s = 0u; s < kSlots; ++s) at[s] = int32_t(rng() % 3000u);
    uint32_t n = kSlots, from = 0u;
    for (int step = 0; step < 1500; ++step) {
        if (rng() % 12u == 0u) n = 1u + uint32_t(rng() % kSlots), from = uint32_t(rng() % kSlots);  // chats come and go
        const uint32_t each = rng() % 3u == 0u ? std::min(1u + uint32_t(rng() % 5u), 96u / n) : 1u;
        const auto     rows = chat_rows(at, from, n, each);
        std::vector<size_t> all(rows.size());
        for (size_t i = 0u; i < all.size(); ++i) all[i] = i;
        const cs::Launch l{all, cs::bucket_for(ss::row_buckets(), rows.size(), 0u, 96u), 0u};
        if (l.bucket < 2u) continue;
        ++ran[l.bucket];
        same = same && ahead.step(l, rows) == plain.step(l, rows);
        if (each == 1u) cs::prepare_next_meta(ahead.r, ahead.buckets.at(l.bucket), cs::launch_positions(rows.data(), l));
        for (uint32_t c = 0u; c < n; ++c) at[(from + c) % kSlots] += int32_t(1u + rng() % each);  // some drafts refused
        if (rng() % 64u == 0u) at[rng() % kSlots] = int32_t(rng() % 2000u);  // a new chat on the slot
    }
    check(same, "the card holds the same tables with and without the prep");
    for (const auto& [b, plan] : ahead.buckets) check(ran[b] > 0 && plan.spare != nullptr, std::to_string(b) + " rows: ran, two slabs");
    const uint64_t hits = ahead.r.meta_prep == nullptr ? 0u : ahead.r.meta_prep->hits();
    check(hits > 300u, std::to_string(hits) + " steps had their tables ready");
    std::printf("launch sizes %zu, of 1500 steps %llu had their tables ready\n", ran.size(), static_cast<unsigned long long>(hits));
    return toy::done("tables");
}

// ---- the file ----

std::string shell_word(const std::string& s) {
    std::string out = "'";
    for (const char c : s) out += c == '\'' ? std::string("'\\''") : std::string(1u, c);
    return out + "'";
}

struct Out {
    int         code = -1;
    std::string text;  // stdout
};

// Runs `cmd` in a shell. popen spawns the shell without running code of this process in the child, so the cases may be
// started from several threads at once (a fork that allocates before its exec can wait for another thread's lock).
Out run_shell(const std::string& cmd) {
    Out   out;
    FILE* p = ::popen(cmd.c_str(), "r");
    if (p == nullptr) return out;
    char buf[4096];
    for (size_t n = 0u; (n = std::fread(buf, 1u, sizeof(buf), p)) > 0u;) out.text.append(buf, n);
    const int status = ::pclose(p);
    if (WIFEXITED(status)) out.code = WEXITSTATUS(status);
    return out;
}

// This program again as the part `part`, with the switches `env`.
Out run_part(const std::string& part, const Env& env) {
    static const std::string self = std::filesystem::read_symlink("/proc/self/exe").string();
    std::string              cmd  = "exec env";
    for (const auto& [name, value] : env) cmd += " " + shell_word(name + "=" + value);
    return run_shell(cmd + " " + shell_word(self) + " " + part);
}

std::string g_root = ".";

// What a clean shell holds after `before` and then the deploy files `files`, in that order.
Env sourced(const std::vector<std::string>& files, const std::string& before = "") {
    std::string cmd = "env -i PATH=/usr/bin:/bin REPO=" + shell_word(g_root) + " " + before +
                      " bash -c 'set -eu; for f in \"$@\"; do . \"$f\"; done; env' _";
    for (const std::string& f : files) cmd += " " + shell_word(g_root + "/deploy/dsv41/" + f);
    Env       out;
    const Out shell = run_shell(cmd);
    check(shell.code == 0, "the files source without an error");
    std::istringstream in(shell.text);
    for (std::string line; std::getline(in, line);) {
        const size_t eq = line.find('=');
        if (eq != std::string::npos && line.rfind("BANZ_", 0u) == 0u) out[line.substr(0u, eq)] = line.substr(eq + 1u);
    }
    return out;
}

const Env kPhase1 = {{"BANZ_DSV41_KV_QUANT", "0"},
                     {"BANZ_DSV41_MME_ATTN_FP8", "0"},
                     {"BANZ_DSV41_MME_ATTN_FP8_PV_COLSCALE", "0"},
                     {"BANZ_DSV41_MME_IDX", "1"},
                     {"BANZ_CORE_TIGHT_STEP_BUCKETS", "1"},
                     {"BANZ_CORE_ASYNC_HOST_PIPE", "1"},
                     {"BANZ_CORE_CM_ECB_PATCH", "1"},
                     {"BANZ_CORE_MULTISTEP_CHAIN", "1"},
                     {"BANZ_DSV41_MOE_MIN_TOPK", "4"},
                     {"BANZ_DSV41_DSA_TOPK", "512"},
                     {"BANZ_DSV41_MTP_MAX_SLOTS", "24"}};
const std::vector<std::string> kLater = {"BANZ_DSV41_ROCE_KSOB_SRAM", "BANZ_CORE_DIRECT_CHAIN_TREE",
                                         "BANZ_CORE_DSPINE2", "BANZ_CORE_DSPINE2_MME",
                                         "BANZ_CORE_MOE_ONCARD_ROUTE", "BANZ_CORE_HOT_SKEW_ALLOC",
                                         "BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB"};

void the_file() {
    const std::vector<std::vector<std::string>> orders = {
        {"ds52_tp4.env"}, {"best_config.env", "ds52_tp4.env"}, {"best_config.env", "ds51_tp4.env", "ds52_tp4.env"}};
    for (const auto& files : orders) {
        Env env = sourced(files);
        for (const auto& [name, value] : kPhase1) {
            check(env[name] == value, name + " is " + value + " after " + std::to_string(files.size()) + " files, not " + env[name]);
        }
        for (const std::string& name : kLater) check(env[name] == "0", name + " stays off");
    }
    // Nothing of ds51 is lost or changed but the switches Phase 1 turns on.
    Env       after51 = sourced({"best_config.env", "ds51_tp4.env"}), after52 = sourced({"best_config.env", "ds52_tp4.env"});
    const Env only51  = sourced({"ds51_tp4.env"});
    for (const auto& [name, value] : only51) {
        if (kPhase1.count(name) == 0u) check(after52[name] == value, name + " as in ds51: " + after52[name]);
    }
    for (const auto& [name, value] : after51) {
        check(after52.count(name) == 1u && (after52[name] == value || kPhase1.count(name) == 1u), name + " moved");
    }
    for (const std::string& name : kLater) {
        check(sourced({"best_config.env", "ds52_tp4.env"}, name + "=1")[name] == "1", name + " can be turned on from outside");
    }
}

Env with(Env env, const Env& more) {
    for (const auto& [name, value] : more) env[name] = value;
    return env;
}

// ---- BANZ_DSV41_KV_QUANT ----

void quant_rule() {
    uint32_t runs = 0u, refused = 0u;
    for (uint32_t bits = 0u; bits < 64u; ++bits) {
        const auto             on = [bits](uint32_t i) { return ((bits >> i) & 1u) != 0u; };
        const sv::KvQuantSetup s{on(0u), on(1u), on(2u), on(3u), on(4u), on(5u)};
        const std::string      why = sv::kv_quant_refusal(s);
        // 4 bit pages run with the read split and the card indexer on and both BF16 readers off, the matrix key index
        // (bit 3) on or off.
        const bool may = (bits & 1u) == 0u || (bits & 0b110111u) == 0b000111u;
        check(why.empty() == may, "setup " + std::to_string(bits) + ": " + why);
        check(may || why.find("BANZ_DSV41_KV_QUANT=1 needs") == 0u, "the refusal names the switch");
        ++(why.empty() ? runs : refused);
    }
    check(runs == 34u && refused == 30u, std::to_string(runs) + " of 64 setups start");
}

void quant_switches(const Env& ds52) {
    const auto why = [&](const Env& more) { return run_part("quant", with(ds52, more)).text; };
    check(why({}).empty(), "ds52 starts: " + why({}));
    const Env quant = {{"BANZ_DSV41_KV_QUANT", "1"}};
    check(why(quant).empty(), "ds52 with 4 bit pages starts: " + why(quant));
    for (const char* index : {"0", "1"}) {
        check(why(with(quant, {{"BANZ_DSV41_MME_IDX", index}})).empty(), std::string("4 bit pages start, MME_IDX=") + index);
    }
    for (const char* reader : {"BANZ_DSV41_MME_ATTN_FP8", "BANZ_DSV41_CASCADE_PREFIX_ATTN"}) {
        check(!why(with(quant, {{reader, "1"}})).empty(), std::string(reader) + " beside 4 bit pages is refused");
    }
}

// The column scales have no kernel, so ds52 must never pick them, whatever an unset switch means in this build.
void fp8_scales(const Env& ds52) {
    const std::string picked = run_part("fp8", ds52).text;
    check(picked == "fp8 0 column scales 0", "FP8 attention off, with column scales off: " + picked);
}

// ---- the sizes ----

Env sizes_of(const Env& env) {
    Env                out;
    std::istringstream in(run_part("sizes", env).text);
    for (std::string line; std::getline(in, line);) {
        const size_t at = line.find(' ');
        if (at != std::string::npos) out[line.substr(0u, at)] = line.substr(at + 1u);
    }
    return out;
}

std::set<uint32_t> numbers(const std::string& text) {
    std::istringstream in(text);
    return {std::istream_iterator<uint32_t>(in), std::istream_iterator<uint32_t>()};
}

void the_sizes(const Env& ds52) {
    Env on = sizes_of(ds52), off = sizes_of(with(ds52, {{"BANZ_CORE_TIGHT_STEP_BUCKETS", "0"}}));
    check(off["launch"] == "1 5 6 8 24 32 48 64 96 128 256 512 2048", "launch sizes, switch off: " + off["launch"]);
    check(off["fill"] == off["list"], "drafts fill as before, switch off: " + off["fill"]);
    // How many finer sizes there are is the session's to say (the chain slab may cap them), so here only the rules.
    const std::set<uint32_t> launch = numbers(on["launch"]), today = numbers(off["launch"]);
    std::set<uint32_t>       finer, warm = numbers(off["warm"]);
    std::set_difference(launch.begin(), launch.end(), today.begin(), today.end(), std::inserter(finer, finer.end()));
    check(std::includes(launch.begin(), launch.end(), today.begin(), today.end()), "every size of today stays: " + on["launch"]);
    check(!finer.empty() && finer.size() <= 8u, std::to_string(finer.size()) + " finer sizes: " + on["launch"]);
    warm.insert(finer.begin(), finer.end());
    check(numbers(on["warm"]) == warm, "the finer sizes are warmed at boot too: " + on["warm"]);
    check(on["fill"] == on["launch"], "drafts fill the sizes steps launch at: " + on["fill"]);
    // What the runner filled to before: 36, 40 and 44 are no launch sizes here (a 48 row switch lies above them).
    check(on["list"].find(" 36 40 44 ") != std::string::npos && launch.count(36u) + launch.count(40u) + launch.count(44u) == 0u,
          "the list alone holds sizes no step launches at: " + on["list"]);
    // Without a chain slab nothing caps the finer sizes, so the lists are known.
    Env all = sizes_of(with(ds52, {{"BANZ_DSV41_CHAIN_SLAB_MIB", "0"}}));
    check(all["launch"] == "1 5 6 8 16 20 24 28 32 48 56 64 72 80 88 96 112 128 256 512 2048", "launch sizes: " + all["launch"]);
    check(all["warm"] == "6 8 16 20 24 28 48 56 64 72 80 88 96 112 2048", "warmed at boot: " + all["warm"]);
    Env none = sizes_of(with(ds52, {{"BANZ_DSV41_PREWARM_BUCKETS", "0"}}));
    check(none["warm"].empty(), "warming turned off stays off: " + none["warm"]);
    std::printf("[INFO] sizes: launch %s; warm %s\n", on["launch"].c_str(), on["warm"].c_str());
}

// ---- the serve loop ----

struct Ask {
    uint32_t chats = 1u, prompt = 300u, tokens = 40u;
    Env      more{};
};

std::future<Out> serve(const Env& env, const Ask& a) {
    Env e = with(env, {{"L03_CHATS", std::to_string(a.chats)}, {"L03_PROMPT", std::to_string(a.prompt)},
                       {"L03_TOKENS", std::to_string(a.tokens)}});
    return std::async(std::launch::async, [e = with(e, a.more)] { return run_part("serve", e); });
}

// The line of a part's text that starts with `name`, its end included.
std::string line_of(const std::string& text, const std::string& name) {
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (line.rfind(name, 0u) == 0u) return line + "\n";
    }
    return "no " + name + " line\n";
}

uint64_t count_of(const std::string& text, const std::string& name) {
    const size_t at = text.find(name + " ");
    return at == std::string::npos ? 0u : std::strtoull(text.c_str() + at + name.size() + 1u, nullptr, 10);
}

void admission(const Env& ds52) {
    for (const uint32_t chats : {1u, 4u, 8u, 12u, 16u, 17u, 24u}) {
        auto on  = serve(ds52, {chats});
        auto off = serve(ds52, {chats, 300u, 40u, {{"BANZ_CORE_ASYNC_HOST_PIPE", "0"}}});
        auto bye = serve(ds52, {chats, 300u, 40u, {{"L03_CANCEL", "1"}}});
        const Out a = on.get(), b = off.get(), c = bye.get();
        const std::string who = std::to_string(chats) + " chats";
        check(a.code == 0, who + ": " + a.text);
        check(b.code == 0 && a.text == b.text, who + ": the same steps without the async pipe: " + b.text);
        check(c.code == 0, who + ", one cancelled: " + c.text);
        std::printf("[INFO] %s: %s", who.c_str(), line_of(a.text, "writes").c_str());
    }
}

// The steps drafts take while every chat writes, filled to the launch sizes and as before to the list's own ladder.
void fill(const Env& ds52) {
    uint64_t before = 0u, after = 0u;
    for (const uint32_t chats : {9u, 10u, 11u, 12u, 13u, 14u, 16u}) {
        auto now = serve(ds52, {chats, 300u, 200u}), old = serve(ds52, {chats, 300u, 200u, {{"L03_LIST_FILL", "1"}}});
        const Out a = now.get(), b = old.get();
        check(a.code == 0 && b.code == 0, "fill at " + std::to_string(chats) + " chats: " + a.text + b.text);
        const uint64_t na = count_of(a.text, "writes"), nb = count_of(b.text, "writes");
        std::printf("[INFO] fill %2u chats: before %llu steps, %llu of %llu launched rows used; now %llu steps, %llu of %llu\n",
                    chats, static_cast<unsigned long long>(nb), static_cast<unsigned long long>(count_of(b.text, "rows")),
                    static_cast<unsigned long long>(count_of(b.text, "launched")), static_cast<unsigned long long>(na),
                    static_cast<unsigned long long>(count_of(a.text, "rows")),
                    static_cast<unsigned long long>(count_of(a.text, "launched")));
        before += nb, after += na;
    }
    check(after < before, "fewer steps for the same text: " + std::to_string(after) + " of " + std::to_string(before));
}

void grid(const Env& ds52) {
    std::vector<std::pair<std::string, std::future<Out>>> runs;
    for (const uint32_t prompt : {4096u, 14336u, 40960u}) {
        for (const uint32_t chats : {1u, 4u, 8u, 12u, 16u}) {
            // The first chat still writes, up to 6 tokens a step, when the last prompt is read.
            const uint32_t tokens = 64u + 6u * chats * (prompt / kChunk);
            runs.emplace_back(std::to_string(prompt) + " tokens x " + std::to_string(chats), serve(ds52, {chats, prompt, tokens}));
        }
    }
    for (auto& [name, run] : runs) {
        const Out o = run.get();
        check(o.code == 0, name + ": " + o.text);
        std::printf("[INFO] grid %s: %s", name.c_str(), line_of(o.text, "writes").c_str());
    }
}

void forget_switches() {  // what this shell exports must not reach the cases
    std::vector<std::string> names;
    for (char** e = environ; *e != nullptr; ++e) {
        const std::string line = *e;
        if (line.rfind("BANZ_", 0u) == 0u || line.rfind("L03_", 0u) == 0u) names.push_back(line.substr(0u, line.find('=')));
    }
    for (const std::string& n : names) ::unsetenv(n.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : ".";
    if (part == "serve") return serve_part();
    if (part == "quant") return quant_part();
    if (part == "fp8") return fp8_part();
    if (part == "sizes") return sizes_part();
    if (part == "tables") return tables_part();
    g_root = part;
    forget_switches();
    const Env ds52 = sourced({"best_config.env", "ds52_tp4.env"});
    if (argc > 2 && std::string(argv[2]) == "--grid") return grid(ds52), toy::done("ds52 grid");
    the_file();
    quant_rule();
    quant_switches(ds52);
    fp8_scales(ds52);
    the_sizes(ds52);
    const Out tables = run_part("tables", ds52);
    check(tables.code == 0, "tables: " + tables.text);
    std::printf("[INFO] tables: %s", line_of(tables.text, "launch sizes").c_str());
    admission(ds52);
    fill(ds52);
    return toy::done("ds52 mtp16 async pipe");
}
