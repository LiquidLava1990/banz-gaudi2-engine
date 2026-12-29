// test_qwen4_core_serve_loop: Qwen4 on the core serve loop, on a fake card, no card. The fake card's greedy token is a
// function of the seat's whole history (prompt and sent tokens), so a chat's tokens are fixed by its prompt alone and
// every run that feeds the rows right sends the same tokens; a row at a wrong position is refused on the spot. The
// loop runs over the TP runner's stepper (tools/banz_qwen4_core_serve.hpp), the one card runner's engine adapter and the
// TP drafts card. Its own loops are gone; their recorded calls are test_qwen4_core_card's and test_qwen4_tp_core_card's.
// Scripts: 1, 2, 4, 8, 12, 16 and 24 chats on 16 seats that come and go (later chats arrive while others write,
// 24 queue for seats), prompts of 1 to 3,000 tokens, chats that end on an end token and chats that run to
// max_tokens; a cancelled chat; a refused step; a chat at full length (prompt plus reply fill the positions) and one
// past it. Checked against the fake's own reply for every chat: same tokens, same end; and the frames
// the client sees (token frames with prob and thinking flag, then a done frame) the same on every card.
// Drafts: every script again on the core loop with Qwen4's DFlash2 drafts (tools/banz_qwen4_core_drafts.hpp) on one
// copy's 8 seats (16 and 24 chats wait for seats): the same tokens, ends and client frames as without drafts, the
// loop's accept counts equal the card's count of right drafts, every settle keeps the accepted rows; a second turn
// (the first chat's prompt and reply as the next prompt); the depth rule on its own.
// Slice 2 (coreserve5): chats that sample, with penalties, top k and top p: the core loop draws with the runner's own
// rule (the full row host sampler, step = tokens sent) and sends the tokens its own loop sends; a prefix store on the
// fake card (saved states by prefix): second turns start from the first turn's saved prompt, pieces stop at the
// system prompt marks and every save sees a whole state, the done frame carries the checkpoint, an eviction drops
// it; get_levers, the refusal of pictures, and a card that fails for good (every chat ends, the loop stops).
// Coreserve6: a row with no finite value (a greedy pick, a draw or a verify row) ends only its chat, with an error.
// Slice 3: every script again through the main runner's engine adapter (tools/banz_qwen4_core_engine.hpp, the
// runner's own card calls) over FakeEngine (the engine's names and arguments, its drafter ring rules), plain and with
// drafts, and the store turns with its prefix checkpoints: the same tokens, ends and client frames as the own loop.
// Coreserve7 slice 1: the core's one read and write rule, setting "mixed" (the default) or "apart, k". Mixed: a step
// with prompt pieces and writers runs as ONE card call when the card takes it (the engine: the own loop's fused step
// planner, forward_prefill_batch, the writers' drafter taps kept), else the pieces read alone and the writers write
// the next step, as the own loop's read pass and decode pass; no step runs pieces and writers as separate calls. The
// writers keep their drafter through such steps: "2 long" drafts as with the fake card's own drafter, not 1 verify.
// Coreserve7, release 7 review: a one row write with an FP8 head's logit scale is drawn from the raw BF16 row with
// the scale (one rounding), bit for bit as the own loop; the drawn chats again with that scale, equal to the own loop.
// Coreserve7 slice 2: with sampled verify on (live spec_sampled_verify) a chat that draws on the host drafts too (a
// vocabulary mask stops it); its verify rows come as full rows with their scales and the core draws each row as the
// own loop's sampled verify (row i: the chat's tokens, its anchor and the drafts kept before row i, step = tokens
// sent + i), keeping drafts while the draw equals them: tokens and frames equal to the own loop without drafts, the
// drawn chats verify drafts on one copy, a non-finite row inside a verify ends only its chat after the kept tokens.
// Coreserve8 slice 0 (release 7 review): a fused step with fewer logit rows than wanted fails with both counts; a
// drawn writer in a fused step with the FP8 head's scale gets the engine's scaled row and scale 1; a card without the
// mixed call never reads pieces alone while a chat waits to write; a second scheduler is asked once a step.
// Coreserve8 slice 3a: every script again with the card's joined cycle for a lone greedy writer (draft, verify and
// accept on the card in one call), on the fake drafter and through the engine's fused lone cycle (every third one
// declined: the two call form verifies the block it kept): the same tokens, ends and frames; the loop's counts equal
// the card's; the "joined" script puts an end token (both of the model's) and the token limit inside kept runs, a
// cancel inside a run and a second chat arriving in a lone writer's middle. One in five chats ends on <eos>.
// Q4drafts: every script again with the TP runner's drafts card (tools/banz_qwen4_tp_core_drafts.hpp) over a fake
// cluster of 1, 2, 4 and 8 ranks (seat b is batch row b, each rank keeps the drafter rings) and the core's rows by chat
// count (BANZ_CORE_DRAFT_ROWS): the same tokens, ends and frames as without drafts, loop counts equal the card's, rings
// in step and equal on every rank; a block failing on one rank, a check failing on a card that is gone; the rule table.
#include "banz_qwen4_core_engine.hpp"
#include "banz_qwen4_tp_core_drafts.hpp"
#include "test_qwen4_fake_engine.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <streambuf>
#include <string>
#include <vector>

namespace {

namespace cq = banz_qwen4_core_serve;
namespace q3 = banz_qwen4_p3;
namespace sv = banz::dsv41::serve;
namespace cs = banz::core::serve;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kSeats        = 16u;
constexpr uint32_t kCopySeats    = 8u;  // one live copy's seats (max_batch 8)
constexpr uint32_t kMaxPositions = 4096u;
constexpr uint32_t kMaxPiece     = 512u;
constexpr int32_t  kEnd          = q3::kQwen4ImEndTokId;
constexpr size_t   kVocab        = 248320u;

struct ChatSpec {
    uint64_t id         = 0u;
    uint32_t prompt     = 0u;
    uint32_t max_tokens = 0u;
    bool     ends       = false;  // the fake sends the end token after end_after tokens
    uint32_t arrive     = 0u;     // given once the card has run this many write calls
    std::vector<int32_t> given{};  // the prompt when set (a second turn), else made from the id
    float    temperature = 0.0f;  // > 0: the chat samples (seeded)
    int32_t  top_k       = 0;
    float    top_p       = 1.0f;
    float    repetition  = 1.0f;  // != 1: penalties (a greedy chat with them draws on the host too)
    std::vector<uint32_t> marks{};  // sys_ckpt_ends sent with the chat
    bool     sure        = false;  // the fake drafter's drafts are all right (whole blocks kept)
};

struct Script {
    std::string           name;
    std::vector<ChatSpec> chats;
    uint64_t              cancel_id    = 0u;  // cancelled once it sent cancel_after tokens
    uint32_t              cancel_after = 0u;
    uint64_t              refuse_id    = 0u;  // the write call of its refuse_at-th token is refused once
    uint32_t              refuse_at    = 0u;
    std::vector<uint64_t> nan_ids{};          // these chats' rows have no finite value from their nan_at-th token on
    uint32_t              nan_at       = 0u;
    // The FP8 head's logit scale of a one row write: the own loop draws the raw BF16 row with it, the engine arms
    // run with the FP8 head on (1: no FP8 head).
    float                 logit_scale  = 1.0f;
    // The TP card checks drafts here: its greedy chats stay on seats 0..B-1 long enough (no chat below them ends while
    // they write; a plain write past a hole takes their drafter, banz_qwen4_tp_core_drafts.hpp).
    bool                  tp_checks    = false;
};

int32_t key_of(uint64_t id) { return int32_t(1000u + id); }
uint32_t end_after(int32_t key) { return uint32_t(key % 7) + 3u; }

std::vector<int32_t> prompt_of(const ChatSpec& c) {
    if (!c.given.empty()) return c.given;
    std::vector<int32_t> p(c.prompt);
    for (uint32_t i = 0u; i < c.prompt; ++i) p[i] = i == 0u ? key_of(c.id) : int32_t((i * 7u + c.id * 13u) % 200u + 10u);
    if (c.prompt > 2u && c.id % 2u == 1u) p[1] = q3::kQwen4ThinkOpenTokId;  // an id past the smaller vocabularies
    return p;
}

// The fake's next token after `hist` (a prompt of `plen` tokens and the tokens sent since).
// A chat's end token: one in five ends on the model's second end token (<eos>), the rest on <|im_end|>.
int32_t end_of(int32_t key) { return key % 5 == 4 ? q3::kQwen4PleEosTokId : kEnd; }

int32_t next_token(const std::vector<int32_t>& hist, size_t plen, bool ends) {
    const int32_t key = hist[0];
    if (ends && hist.size() - plen >= end_after(key)) return end_of(key);
    return int32_t(10u + (uint32_t(key) * 131u + uint32_t(hist.size()) * 17u + uint32_t(hist.back()) * 3u) % 190u);
}

// The fake's row for a chat that draws on the host: eight peaks (BF16 exact), the first at the greedy token.
std::vector<float> row_logits(const std::vector<int32_t>& hist) {
    std::vector<float> lg(kVocab, -8.0f);
    const uint32_t     h = uint32_t(hist[0]) * 131u + uint32_t(hist.size()) * 17u + uint32_t(hist.back()) * 3u;
    for (uint32_t j = 0u; j < 8u; ++j) lg[10u + (h + j * 23u) % 190u] = 2.0f - 0.25f * float(j);
    return lg;
}

// The chat draws on the host (samples or has penalties): its tokens come from the draws, not the greedy reply.
bool draws(const ChatSpec& c) { return c.temperature > 0.0f || c.repetition != 1.0f; }

struct Outcome {
    std::vector<int32_t>     toks;
    std::string              end;
    std::vector<std::string> shape;  // each frame the client sees: "t<tok>" (with "p" when it has a prob), "d<why>"
    int64_t                  draft_k  = -1;    // the done frame's stats (-1: no done frame with them)
    double                   accepted = -1.0;  // its accepted_drafts: rows a verify kept on average, the anchor too
};
using Outcomes = std::map<uint64_t, Outcome>;

// The reply the fake gives a chat when nothing stops it early.
Outcome expected(const ChatSpec& c) {
    Outcome o;
    if (c.prompt + c.max_tokens > kMaxPositions || c.prompt >= kMaxPositions) return {{}, "error", {}};
    std::vector<int32_t> hist = prompt_of(c);
    const size_t         plen = hist.size();
    while (o.toks.size() < c.max_tokens) {
        const int32_t t = next_token(hist, plen, c.ends);
        o.toks.push_back(t);
        hist.push_back(t);
        if (t == end_of(hist[0])) return (o.end = "stop", o);
    }
    o.end = "length";
    return o;
}

// The card both loops run on: two calls, every row checked against the seat's history.
class FakeCard {
public:
    FakeCard(const Script& s) : hist_(kSeats), plen_(kSeats, 0u), reading_(kSeats, true) {
        for (const ChatSpec& c : s.chats) {
            ends_[key_of(c.id)] = c.ends;
            if (c.temperature > 0.0f || c.repetition != 1.0f) drawn_keys_.insert(key_of(c.id));
            if (c.sure) sure_keys_.insert(key_of(c.id));
        }
        refuse_key_ = s.refuse_id ? key_of(s.refuse_id) : -1;
        refuse_at_  = s.refuse_at;
        for (uint64_t id : s.nan_ids) nan_keys_.insert(key_of(id));
        logit_scale = s.logit_scale;
        nan_at_ = s.nan_at;
    }

    std::function<void()> after_write;  // the client side's turn (arrivals, the cancel)

    bool reset(uint32_t seat) {
        hist_[seat].clear();
        plen_[seat]      = 0u;
        reading_[seat]   = true;
        lane_rows_[seat] = 0u;  // a verify its chat ended inside (no settle) dies with the seat
        return true;
    }
    bool read(uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next, std::string& err,
              std::vector<float>* logits = nullptr) {
        if (!reading_[seat] || pos != hist_[seat].size()) return (err = "fake: read at a wrong position", false);
        hist_[seat].insert(hist_[seat].end(), toks.begin(), toks.end());
        rows_read_ += toks.size();
        ++read_calls_;
        if (!last) return true;
        plen_[seat]    = hist_[seat].size();
        reading_[seat] = false;
        next           = next_of(seat);
        if (logits != nullptr) *logits = logits_of(seat);
        return true;
    }
    // One row alone with its full logits (a chat that draws on the host).
    bool write_logits(int32_t tok, uint32_t pos, uint32_t seat, std::vector<float>& logits, std::string& err) {
        ++writes_;
        if (reading_[seat] || pos != hist_[seat].size()) return (err = "fake: logits row at a wrong position", false);
        hist_[seat].push_back(tok);
        logits = logits_of(seat);
        if (after_write) after_write();
        return true;
    }
    // The prefix store: saved states by their tokens. A restore puts the longest saved prefix of `ids` (at most
    // `limit`) on the seat; a save needs the seat to hold exactly the first `n` tokens of `ids` (a whole state).
    uint32_t restore(uint32_t seat, std::span<const int32_t> ids, uint32_t limit) {
        size_t best = 0u;
        for (const auto& [key, ck] : saved_) {
            if (key.size() > best && key.size() <= limit && std::equal(key.begin(), key.end(), ids.begin())) {
                best = key.size();
            }
        }
        if (best == 0u) return 0u;
        hist_[seat].assign(ids.begin(), ids.begin() + std::ptrdiff_t(best));
        plen_[seat]    = 0u;
        reading_[seat] = true;
        ++restores_;
        restored_ += best;
        return uint32_t(best);
    }
    bool save(uint32_t seat, std::span<const int32_t> ids, uint32_t n, cs::PrefixSaved& out) {
        const std::vector<int32_t>& h = hist_[seat];
        if (h.size() != n || !std::equal(h.begin(), h.end(), ids.begin())) {
            ++bad_saves_;
            return false;
        }
        out.checkpoint_id = ++next_ck_;
        out.bytes         = uint64_t(n) * 4u;
        saved_[std::vector<int32_t>(ids.begin(), ids.begin() + n)] = out.checkpoint_id;
        saved_at_.insert(n);
        return true;
    }
    size_t evict(uint64_t id) {
        size_t n = 0u;
        for (auto it = saved_.begin(); it != saved_.end();) {
            it = it->second == id ? (++n, saved_.erase(it)) : std::next(it);
        }
        return n;
    }
    cs::PrefixStoreOps store_ops() {
        cs::PrefixStoreOps o;
        o.restore = [this](uint32_t seat, const cs::Request&, std::span<const int32_t> ids, uint32_t limit) {
            return restore(seat, ids, limit);
        };
        o.marks = [](const cs::Request& r, std::span<const int32_t>, uint32_t) {
            return std::vector<uint32_t>(r.sys_ckpt_ends.begin(), r.sys_ckpt_ends.end());
        };
        o.save = [this](uint32_t seat, const cs::Request&, std::span<const int32_t> ids, uint32_t n, cs::PrefixSaved& out) {
            return save(seat, ids, n, out);
        };
        o.evict = [this](uint64_t id) { return evict(id); };
        return o;
    }
    struct StoreCounts {
        uint64_t rows_read = 0u, restores = 0u, restored = 0u, bad_saves = 0u;
        std::set<uint32_t> saved_at;
    };
    StoreCounts store_counts() const { return {rows_read_, restores_, restored_, bad_saves_, saved_at_}; }
    bool write(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               std::vector<int32_t>& next, std::string& err) {
        ++writes_;
        for (size_t i = 0u; i < seats.size(); ++i) {
            const uint32_t s = seats[i];
            if (reading_[s] || pos[i] != hist_[s].size()) return (err = "fake: write at a wrong position", false);
            if (refuse_key_ >= 0 && hist_[s][0] == refuse_key_ && hist_[s].size() - plen_[s] + 1u == refuse_at_) {
                refuse_key_ = -1;
                return (err = "fake: step refused", false);
            }
        }
        next.assign(seats.size(), -1);
        for (size_t i = 0u; i < seats.size(); ++i) {
            hist_[seats[i]].push_back(toks[i]);
            next[i] = next_of(seats[i]);
        }
        if (after_write) after_write();
        return true;
    }
    // A verify: `rows` rows a seat (its anchor, then its drafts) for each of several seats; `next` gets every row's
    // greedy token, `lg` (when given) every row's logits. The rows stay in the seat's history until settle() keeps
    // the accepted ones. A chat that draws on the host keeps what the loop's draws accept (counted at the settle).
    bool verify(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                uint32_t rows, std::vector<int32_t>& next, std::string& err,
                std::vector<std::vector<float>>* lg = nullptr) {
        ++writes_;
        ++verify_calls_;
        if (!refuse_verify(seats, pos, err)) return false;
        next.assign(toks.size(), -1);
        if (lg != nullptr) lg->assign(toks.size(), {});
        for (size_t b = 0u; b < seats.size(); ++b) {
            const uint32_t s = seats[b];
            uint32_t       truth = 0u;
            for (uint32_t j = 0u; j < rows; ++j) {
                hist_[s].push_back(toks[b * rows + j]);
                next[b * rows + j] = next_of(s);
                if (lg != nullptr) (*lg)[b * rows + j] = logits_of(s);
                if (j + 1u < rows && truth == j && toks[b * rows + j + 1u] == next[b * rows + j]) ++truth;
            }
            lane_rows_[s]  = rows;
            lane_truth_[s] = truth;
            if (!drawn(s)) accepted_ += truth;
            drafted_ += rows - 1u;
            ++lanes_;
            (seats.size() == 1u ? lone_rows_ : batch_rows_).insert(rows);
        }
        if (after_write) after_write();
        return true;
    }
    // The drafter: `rows - 1` drafts after each anchor, the first (key + pos) % rows of them right, the rest wrong.
    bool draft(std::span<const int32_t> anchors, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               uint32_t rows, std::vector<int32_t>& drafts, std::string& err) {
        drafts.assign(seats.size() * (rows - 1u), 0);
        for (size_t b = 0u; b < seats.size(); ++b) {
            const uint32_t s = seats[b];
            if (reading_[s] || pos[b] != hist_[s].size()) return (err = "fake: draft at a wrong position", false);
            std::vector<int32_t> h = hist_[s];
            h.push_back(anchors[b]);
            const uint32_t right =
                sure_keys_.count(hist_[s][0]) != 0u ? rows : uint32_t(hist_[s][0] + int32_t(pos[b])) % rows;
            for (uint32_t j = 0u; j + 1u < rows; ++j) {
                const int32_t t = next_token(h, plen_[s], ends(s));
                drafts[b * (rows - 1u) + j] = j < right ? t : (t == 199 ? 10 : t + 1);
                h.push_back(drafts[b * (rows - 1u) + j]);
            }
        }
        return true;
    }
    // After the loop's accept: each seat keeps `kept` rows of its verify (the anchor and the accepted drafts).
    bool settle(std::span<const uint32_t> seats, std::span<const uint32_t> pos, std::span<const uint32_t> kept,
                uint32_t rows, std::string& err) {
        for (size_t b = 0u; b < seats.size(); ++b) {
            const uint32_t s = seats[b];
            if (lane_rows_[s] != rows || hist_[s].size() != pos[b] + rows) return (err = "fake: settle of no verify", false);
            if (drawn(s)) {
                ++drawn_lanes_;
                accepted_ += kept[b] - 1u;
            } else if (kept[b] != lane_truth_[s] + 1u) {
                ++wrong_kept_;
            }
            hist_[s].resize(pos[b] + kept[b]);
            lane_rows_[s] = 0u;
        }
        return true;
    }
    // The joined cycle (the engine's fused lone cycle): the verify of `ids` (the anchor, then its drafts) at `pos`, the
    // card's accept (a draft kept while it equals the greedy token of the row before, none past an end token, at most
    // `budget` tokens sent) and the settle, in one call. `acc`: rows kept (the anchor and the accepted drafts);
    // `bonus`: the greedy token after them.
    bool joined(uint32_t seat, uint32_t pos, std::span<const int32_t> ids, uint32_t budget, uint32_t& acc,
                int32_t& bonus, std::string& err) {
        const uint32_t       rows = uint32_t(ids.size());
        std::vector<int32_t> next;
        if (!verify(ids, {&pos, 1u}, {&seat, 1u}, rows, next, err)) return false;
        acc = 1u;
        while (acc < rows && acc < budget && ids[acc] == next[acc - 1u] && (acc == 1u || !is_end(ids[acc - 1u]))) {
            ++acc;
        }
        bonus = next[acc - 1u];
        for (uint32_t r = 1u; r < acc; ++r) joined_end_inside_ += is_end(ids[r]) ? 1u : 0u;
        joined_at_limit_ += acc == budget ? 1u : 0u;
        ++joined_calls_;
        accepted_ += acc - 1u;
        accepted_ -= lane_truth_[seat];  // the card's accept, not the verify's count of right drafts
        lane_truth_[seat] = acc - 1u;
        return settle({&seat, 1u}, {&pos, 1u}, std::vector<uint32_t>{acc}, rows, err);
    }
    // The card with its verify and joined calls (the fake drafter's block, then the joined cycle); it declines a
    // chat with less budget than a block, as the engine's fused cycle.
    cs::PieceCardOps joined_ops() {
        cs::PieceCardOps o = verify_ops();
        o.joined = [this](const cs::JoinedAsk& a, cs::JoinedOut& out, std::string& err) {
            out = cs::JoinedOut{};
            if (a.budget < a.rows) return true;
            std::vector<int32_t> d;
            if (!draft({&a.anchor, 1u}, {&a.pos, 1u}, {&a.seat, 1u}, a.rows, d, err)) return false;
            std::vector<int32_t> ids{a.anchor};
            ids.insert(ids.end(), d.begin(), d.end());
            uint32_t acc   = 0u;
            int32_t  bonus = -1;
            if (!joined(a.seat, a.pos, ids, a.budget, acc, bonus, err)) return false;
            out.declined = false;
            out.drafts   = std::move(d);
            out.accepted = acc - 1u;
            out.next     = bonus;
            return true;
        };
        return o;
    }
    struct DraftCounts {
        uint64_t lanes = 0u, drafted = 0u, accepted = 0u, wrong_kept = 0u, calls = 0u;
        std::set<uint32_t> lone_rows, batch_rows;
        uint64_t drawn_lanes = 0u;  // settled verifies of chats that draw on the host
        uint64_t joined = 0u, joined_end_inside = 0u, joined_at_limit = 0u;  // joined cycles, an end token or the
                                                                             // budget's last token inside the kept run
    };
    DraftCounts draft_counts() const {
        return {lanes_,       drafted_,     accepted_,     wrong_kept_,       verify_calls_,   lone_rows_,
                batch_rows_,  drawn_lanes_, joined_calls_, joined_end_inside_, joined_at_limit_};
    }
    // The right drafts of the seat's open verify (0: none open).
    uint32_t lane_truth(uint32_t seat) const {
        const auto rows = lane_rows_.find(seat);
        const auto it   = lane_truth_.find(seat);
        return rows == lane_rows_.end() || rows->second == 0u || it == lane_truth_.end() ? 0u : it->second;
    }
    // The open verify of a seat whose chat ended inside it: its anchor row stays, the seat is reset before it reads.
    void drop(uint32_t seat, uint32_t pos) {
        if (hist_[seat].size() > pos + 1u) hist_[seat].resize(pos + 1u);
        lane_rows_[seat] = 0u;
    }
    // The seat's chat draws on the host (it samples or has penalties).
    bool drawn(uint32_t seat) const { return !hist_[seat].empty() && drawn_keys_.count(hist_[seat][0]) != 0u; }
    uint32_t writes() const noexcept { return writes_; }
    uint64_t read_calls() const noexcept { return read_calls_; }
    bool     reading(uint32_t seat) const { return reading_[seat]; }
    float    logit_scale = 1.0f;  // the script's FP8 head scale of a one row write
    // The card's greedy token of the seat's next row (the device argmax a fused call returns beside its rows).
    int32_t  greedy_of(uint32_t seat) const { return next_of(seat); }
    std::vector<float> row_of(uint32_t seat) const { return logits_of(seat); }  // the seat's next row
    // Tokens a chat has had written past its prompt (by its key), for the cancel's timing; a verify's rows count once
    // they are settled.
    uint32_t sent_of(int32_t key) const {
        for (uint32_t s = 0u; s < kSeats; ++s) {
            if (hist_[s].empty() || hist_[s][0] != key || reading_[s]) continue;
            const auto     lane    = lane_rows_.find(s);
            const uint32_t pending = lane == lane_rows_.end() ? 0u : lane->second;
            return uint32_t(hist_[s].size() - plen_[s]) - pending;
        }
        return 0u;
    }
    cs::PieceCardOps ops() {
        cs::PieceCardOps o;
        o.read = [this](uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                        std::vector<float>* lg, std::string& err) { return read(seat, pos, toks, last, next, err, lg); };
        o.write = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                         std::vector<int32_t>& n, std::string& err) { return write(t, p, s, n, err); };
        o.write_logits = [this](int32_t tok, uint32_t pos, uint32_t seat, std::vector<float>& lg, float& scale,
                                std::string& err) {
            scale = logit_scale;
            return write_logits(tok, pos, seat, lg, err);
        };
        o.reset         = [this](uint32_t seat, std::string&) { return reset(seat); };
        o.max_read_rows = 384u;
        return o;
    }
    // The card with its verify call (the core loop's drafts).
    cs::PieceCardOps verify_ops() {
        cs::PieceCardOps o = ops();
        o.verify = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                          uint32_t rows, std::vector<int32_t>& n, cs::VerifyLogits* lg, std::string& err) {
            if (lg == nullptr) return verify(t, p, s, rows, n, err);
            lg->scales.assign(t.size(), logit_scale);
            return verify(t, p, s, rows, n, err, &lg->rows);
        };
        return o;
    }
    cq::Df2Ops df2_ops() {
        cq::Df2Ops o;
        o.draft = [this](std::span<const int32_t> a, std::span<const uint32_t> p, std::span<const uint32_t> s,
                         uint32_t rows, std::vector<int32_t>& d, std::string& err) { return draft(a, p, s, rows, d, err); };
        o.settle = [this](std::span<const uint32_t> s, std::span<const uint32_t> p, std::span<const uint32_t> k,
                          uint32_t rows, std::string& err) { return settle(s, p, k, rows, err); };
        return o;
    }

private:
    bool ends(uint32_t seat) const { return ends_.at(hist_[seat][0]); }
    // The seat's next row has no finite value: a chat of nan_ids at its nan_at-th token or later.
    bool nan_now(uint32_t seat) const {
        return nan_keys_.count(hist_[seat][0]) == 1u && hist_[seat].size() - plen_[seat] + 1u >= nan_at_;
    }
    // The card's greedy pick of the seat's next row (-1: no finite value) and the row itself.
    int32_t next_of(uint32_t seat) const { return nan_now(seat) ? -1 : next_token(hist_[seat], plen_[seat], ends(seat)); }
    std::vector<float> logits_of(uint32_t seat) const {
        if (!nan_now(seat)) return row_logits(hist_[seat]);
        return std::vector<float>(kVocab, std::numeric_limits<float>::quiet_NaN());
    }
    // The refused chat's verify is refused once when the token it should refuse falls inside the verify's rows.
    bool refuse_verify(std::span<const uint32_t> seats, std::span<const uint32_t> pos, std::string& err) {
        for (size_t b = 0u; b < seats.size(); ++b) {
            const uint32_t s = seats[b];
            if (reading_[s] || pos[b] != hist_[s].size()) return (err = "fake: verify at a wrong position", false);
            const size_t sent = hist_[s].size() - plen_[s];
            if (refuse_key_ >= 0 && hist_[s][0] == refuse_key_ && sent + 1u <= refuse_at_ && refuse_at_ < sent + 9u) {
                refuse_key_ = -1;
                return (err = "fake: step refused", false);
            }
        }
        return true;
    }

    std::vector<std::vector<int32_t>> hist_;
    std::vector<size_t>               plen_;
    std::vector<bool>                 reading_;
    std::map<int32_t, bool>           ends_;
    int32_t                           refuse_key_ = -1;
    uint32_t                          refuse_at_  = 0u;
    std::set<int32_t>                 nan_keys_;
    std::set<int32_t>                 drawn_keys_;  // chats that draw on the host
    std::set<int32_t>                 sure_keys_;   // chats whose drafts are all right
    uint64_t                          joined_calls_ = 0u, joined_end_inside_ = 0u, joined_at_limit_ = 0u;
    static bool is_end(int32_t t) { return t == kEnd || t == q3::kQwen4PleEosTokId; }
    uint64_t                          drawn_lanes_ = 0u;
    uint32_t                          nan_at_     = 0u;
    uint32_t                          writes_     = 0u;
    std::map<uint32_t, uint32_t>      lane_rows_, lane_truth_;
    uint64_t                          lanes_ = 0u, drafted_ = 0u, accepted_ = 0u, wrong_kept_ = 0u, verify_calls_ = 0u;
    std::set<uint32_t>                lone_rows_, batch_rows_;
    std::map<std::vector<int32_t>, uint64_t> saved_;
    std::set<uint32_t>                saved_at_;
    uint64_t                          next_ck_ = 0u, rows_read_ = 0u, restores_ = 0u, restored_ = 0u, bad_saves_ = 0u;
    uint64_t                          read_calls_ = 0u;
};

// The TP runner's cluster as banz_qwen4_tp_core_drafts.hpp calls it (tp_df2_calls in banz_qwen4_tp_core_card.hpp),
// over the fake card, on `ranks` ranks: each call runs on every rank and fails when any rank fails (run_all); rank 0's
// answers come from the fake card. Seat b is batch row b: a call is for seats 0..B-1. Every rank keeps each seat's
// drafter ring as the cluster does: it reads only rows whose taps the last call captured and only from at or before
// the rows it holds; a block needs the ring to hold exactly the rows before its anchor; a settle cuts it back to the
// kept rows. A seat the loop did not settle (its chat ended inside the check) comes with one kept row: dropped.
class FakeTp {
public:
    FakeTp(FakeCard& card, uint32_t ranks, uint32_t seats)
        : card_(card), held_(std::max(1u, ranks), std::vector<uint32_t>(seats, 0u)) {}
    uint64_t bad = 0u, batches = 0u, one_row = 0u, filled = 0u, ingested = 0u, blocks = 0u, pieces = 0u;
    uint32_t fail_draft_at = 0u;  // the n-th block fails on the last rank (0: none)

    void reset(uint32_t seat) {
        for (auto& h : held_) {
            if (seat < h.size()) h[seat] = 0u;
        }
    }
    void captured(uint32_t seat, uint32_t pos, uint32_t n) {
        taps_.clear();
        for (uint32_t i = 0u; i < n; ++i) taps_.insert({seat, pos + i});
    }
    // Every rank's rings hold the same rows.
    bool agree() const {
        return std::all_of(held_.begin(), held_.end(), [this](const auto& h) { return h == held_[0]; });
    }
    cq::TpCalls calls(uint32_t seats, uint32_t max_rows) {
        cq::TpCalls c;
        c.draft = [this](std::span<const int32_t> a, std::span<const int32_t> p, std::vector<int32_t>& blk) {
            return draft(a, p, blk);
        };
        c.verify = [this](std::span<const int32_t> t, std::span<const uint32_t> p, uint32_t rows,
                          std::vector<int32_t>& next) { return verify(t, p, rows, next); };
        c.ingest = [this](std::span<const int32_t> p, std::span<const int32_t> q, bool one) { return ingest(p, q, one); };
        c.commit = [this](std::span<const uint32_t> p, std::span<const uint32_t> k, std::span<const int32_t> t,
                          uint32_t rows) { return commit(p, k, t, rows); };
        c.seats    = seats;
        c.block    = 8u;
        c.max_rows = max_rows;
        return c;
    }

private:
    static std::vector<uint32_t> first(size_t n) {
        std::vector<uint32_t> s(n);
        for (size_t b = 0u; b < n; ++b) s[b] = uint32_t(b);
        return s;
    }
    bool draft(std::span<const int32_t> a, std::span<const int32_t> p, std::vector<int32_t>& blk) {
        ++blocks;
        for (const auto& h : held_) {
            for (size_t b = 0u; b < p.size(); ++b) bad += h[b] != uint32_t(p[b]) ? 1u : 0u;
        }
        if (fail_draft_at != 0u && blocks == fail_draft_at) return false;  // the last rank's block failed
        const std::vector<uint32_t> seats = first(p.size()), pos(p.begin(), p.end());
        std::vector<int32_t>        d;
        std::string                 err;
        if (!card_.draft(a, pos, seats, 8u, d, err)) return false;
        blk.clear();
        for (size_t b = 0u; b < p.size(); ++b) {
            blk.push_back(a[b]);
            blk.insert(blk.end(), d.begin() + std::ptrdiff_t(b * 7u), d.begin() + std::ptrdiff_t((b + 1u) * 7u));
        }
        return true;
    }
    bool verify(std::span<const int32_t> t, std::span<const uint32_t> p, uint32_t rows, std::vector<int32_t>& next) {
        const std::vector<uint32_t> seats = first(p.size());
        std::string                 err;
        taps_.clear();
        if (!card_.verify(t, p, seats, rows, next, err)) return false;
        for (size_t b = 0u; b < p.size(); ++b) {
            for (uint32_t r = 0u; r < rows; ++r) taps_.insert({uint32_t(b), p[b] + r});
        }
        batches += p.size() > 1u ? 1u : 0u;
        one_row += rows == 1u ? p.size() : 0u;
        return true;
    }
    bool ingest(std::span<const int32_t> p, std::span<const int32_t> q, bool one) {
        for (auto& h : held_) {
            for (size_t i = 0u; i < p.size(); ++i) {
                const uint32_t s = one ? 0u : uint32_t(q[i]);
                if (s >= h.size() || taps_.count({s, uint32_t(p[i])}) == 0u || uint32_t(p[i]) > h[s]) {
                    ++bad;
                    continue;
                }
                h[s] = uint32_t(p[i]) + 1u;
            }
        }
        ingested += p.size();
        return true;
    }
    bool commit(std::span<const uint32_t> p, std::span<const uint32_t> k, std::span<const int32_t>, uint32_t rows) {
        for (auto& h : held_) {
            for (size_t b = 0u; b < p.size(); ++b) h[b] = std::min(h[b], p[b] + k[b]);
        }
        std::vector<uint32_t> seats, pos, kept;
        for (size_t b = 0u; b < p.size(); ++b) {
            if (rows > 1u && k[b] == 1u && card_.lane_truth(uint32_t(b)) != 0u) {
                card_.drop(uint32_t(b), p[b]);
                ++filled;
                continue;
            }
            seats.push_back(uint32_t(b));
            pos.push_back(p[b]);
            kept.push_back(k[b]);
        }
        std::string err;
        return seats.empty() || card_.settle(seats, pos, kept, rows, err);
    }

    FakeCard&                             card_;
    std::vector<std::vector<uint32_t>>    held_;  // per rank: rows each seat's ring holds
    std::set<std::pair<uint32_t, uint32_t>> taps_;  // (seat, position) the last call captured
};

// A TP run: ranks, drafter seats (max_spec_batch), the rows by chat count, the most rows a check takes; counts out.
struct TpRun {
    uint32_t    ranks    = 4u;
    uint32_t    seats    = kSeats;
    std::string rows     = "1:7,2:3,4:4,8:3,12:3,16:1";
    uint32_t    max_rows = 128u;
    uint32_t    fail_draft_at = 0u;
    uint64_t    bad = 0u, batches = 0u, one_row = 0u, filled = 0u, ingested = 0u, blocks = 0u, lost = 0u, pieces = 0u;
    bool        agree = true;
};

uint16_t to_bf16(float f) { return banz_penalty::f32_to_bf16_rne(f); }

// The main runner's engine as the adapter (tools/banz_qwen4_core_engine.hpp) calls it, over the fake card: the same
// member names and argument lists as Qwen4FastEngine. It also keeps the drafter ring as the engine does: a piece or a
// verify captures taps only when asked, the drafter reads rows only right after the ones it holds and only where taps
// were captured, a block is drafted only from a ring that holds every row before its anchor, a settle cuts the ring
// back to the kept rows; seat 0 reads from the engine's own position (cur_seq_pos) as the engine does.
class FakeEngine : public fake_q4::Parts {
public:
    struct Levers {
        bool     spec_sampled_verify = true, fused_spec_sampled = false, df2_yield_to_prefix = false, kv_quant_idx = false;
        bool     fair_mixed_steps = false, device_topk_sample = false, lm_head_fp8 = false, prefill_shortest_first = false;
        uint32_t mtp_draft_k = 2u;
        float    mtp_conf_threshold = 0.5f;
        bool     effective_compact_slot_decode() const { return true; }
        bool     batched_dflash2_serve     = true;
        uint32_t batched_dflash2_max_b     = kCopySeats;
        bool     dflash2_early_tap_overlap = false;
        bool     prefix_prefill_skip       = false;
        bool     system_prefix_checkpoint  = true;
        bool     preserve_thinking         = true;
        bool     mixed_prefill_decode      = true;   // live: on, with the live budget and the drafter kept
        bool     mixed_keep_df2            = true;
        uint32_t mixed_piggyback_tokens    = 4096u;
        bool     perslot_spec_ctrl         = false;
        bool     batch_prefill_serve       = true;   // live default (BANZ_BATCH_PREFILL_SERVE)
        uint32_t prefill_interleave_slice  = 256u;   // the runner's default
        std::string reasoning_effort       = "high";
        bool     effective_batch_prefill_allow_sys_ckpt() const { return true; }  // live b16_wall_opt=on
        uint32_t effective_prefix_ckpt_min_tokens() const { return 1u; }
        std::string effective_drafter_mode() const { return "dflash2"; }
        std::string to_json() const { return "{\"core\":true}"; }
    };
    struct Stream { bool poisoned = false; bool ready = true; };
    struct Card { bool gone = false; bool poisoned() const { return gone; } };
    struct Arena { void invalidate_slot(uint32_t) {} };
    struct Cache {
        FakeCard* card = nullptr;
        uint64_t  next = 0u;
        std::map<uint64_t, uint64_t> ids;  // the engine's checkpoint id to the fake card's
        uint64_t  alloc_checkpoint_id(uint64_t) { return ++next; }
        size_t    evict_by_id(const std::string& id) {
            const auto it = ids.find(std::stoull(id));
            return it == ids.end() ? 0u : card->evict(it->second);
        }
    };

    FakeEngine(FakeCard& c, uint32_t seats) : max_batch(seats), card_(c) { prefix_cache.card = &c; }

    uint32_t max_batch, max_seq = kMaxPositions, df2_max_pos = kMaxPositions, max_m = 512u;
    bool     df2_ready = true, capture_prefill_taps = false, prefix_shadow_pending = false;
    uint32_t df2_ring_pos_slot[kSeats]{};
    uint32_t df2_ring_pos_seq0 = 0u, cur_seq_pos = 0u;
    uint32_t last_decode_lm_scales_B = 0u;
    float    last_decode_lm_scales[kSeats]{};
    uint64_t s_mixed_f8_sc = 0u;
    float    lm_head_w_f8_scale = 1.0f;
    Levers   levers;
    Stream   async_stream;
    Card     card;
    Arena    idx_arena;
    Cache    prefix_cache;
    uint64_t bad_ingests = 0u, bad_drafts = 0u, ingested = 0u;
    uint8_t  slot_gdn_is_tile4[kSeats]{};
    uint64_t fused = 0u, fused_taps = 0u, fuse_plans = 0u, fuse_rejects = 0u;
    // Where a seat's prompt ends (the loop's scheduler knows): a fused call's piece that ends there is the prompt's last.
    std::function<bool(uint32_t seat, uint32_t end)> prompt_end;
    void note_mixed_plan(bool fused_plan, const char*) { ++(fused_plan ? fuse_plans : fuse_rejects); }

    uint32_t effective_prefill_chunk_for(const Levers&, uint32_t) const { return kMaxPiece; }
    uint64_t estimate_free_hbm_bytes() const { return uint64_t(1) << 30; }
    bool     fp8_head = false;  // the FP8 head: a one row step's logits come with last_decode_lm_scales
    bool     use_lm_head_fp8_for(uint32_t, uint32_t) const { return fp8_head; }
    uint32_t effective_m_bucket(uint32_t m) const { return m; }
    // The verify's FP8 row scales (the own loop reads them from s_mixed_f8_sc, or the direct path's scratch).
    float    f8_row_scale       = 1.0f;
    bool     last_verify_direct = false;
    struct {
        bool fused_spec = false;  // BANZ_QWEN4_DD_FUSED_SPEC
        bool uses_lm_head_fp8(uint32_t) const { return false; }
        bool fused_spec_enabled() const { return fused_spec; }
    } direct_decode_;
    // The fused lone cycle as the engine runs it (run_direct_fused_spec_cycle, greedy): a block of 8 rows only, a
    // chat with less budget than a block declined, every `decline_every`-th cycle declined (0: none) before anything
    // moves; then the card's verify, accept and commit (FakeCard::joined), the ring and taps at the new position and
    // the next block drafted after the bonus token.
    uint32_t decline_every = 0u;
    uint64_t fused_cycles = 0u, fused_declines = 0u, fused_asks = 0u;
    // Faults: the fail_cycle_at-th started fused cycle fails after it started (not declined), the fail_draft_at-th
    // drafter call fails (0: never).
    uint32_t fail_cycle_at = 0u, fail_draft_at = 0u, cycles_started = 0u, draft_calls = 0u;
    bool run_direct_fused_spec_cycle(uint32_t slot, uint32_t& pos, const int32_t* ids, uint32_t rem, bool eos,
                                     bool budget, DirectFusedSpecResult& res, int32_t* next_blk, bool& declined,
                                     uint32_t blk, const DirectFusedSpecSampleOpts* sampled) {
        declined = true;
        const bool decline = (sampled != nullptr && sampled->enabled) || !eos || !budget || blk != 8u || rem < blk ||
                             (decline_every != 0u && ++fused_asks % decline_every == 0u);
        if (decline) return (++fused_declines, false);
        if (ring_[slot] != pos || df2_ring_pos_slot[slot] != pos) return (++bad_drafts, false);
        declined = false;
        if (++cycles_started == fail_cycle_at) return false;
        uint32_t    acc   = 0u;
        int32_t     bonus = -1;
        std::string err;
        if (!card_.joined(slot, pos, {ids, blk}, rem, acc, bonus, err)) return false;
        pos += acc;
        ring_[slot] = taps_[slot] = df2_ring_pos_slot[slot] = pos;
        if (slot == 0u) df2_ring_pos_seq0 = pos;
        res         = DirectFusedSpecResult{};
        res.acc     = res.raw_acc = acc;
        res.bonus   = bonus;
        res.new_pos = pos;
        res.probs.fill(1.0);
        const std::vector<uint32_t> p{pos}, s{slot};
        std::vector<int32_t>        d;
        res.next_valid = bonus >= 0 && card_.draft({&bonus, 1u}, p, s, blk, d, err);
        if (res.next_valid) {
            next_blk[0] = bonus;
            std::copy(d.begin(), d.end(), next_blk + 1);
        }
        ++fused_cycles;
        return true;
    }
    struct {
        uint64_t s_mixed_f8_sc = 0u;
    } hbm_scratch_vas;
    bool d2h(void* dst, uint64_t va, uint64_t bytes) {
        if (va == 0u || va != s_mixed_f8_sc) return false;
        std::vector<float> sc(bytes / sizeof(float), f8_row_scale);
        std::memcpy(dst, sc.data(), sc.size() * sizeof(float));
        return true;
    }
    bool     reset_mtp_slot_kv(uint32_t) { return true; }
    // Parts of the engine these scripts leave off (test_qwen4_core_card runs them): pictures, steering, native MTP, the
    // card's own draws, a chosen seat, warm chains.
    bool     has_topk64 = false, has_kv_quant_idx = false;
    bool     vis_admit(uint32_t, size_t, const std::vector<banz::qvis::Image>&, std::string&) { return true; }
    bool     steers() const { return false; }
    void     steer_seat(uint32_t, bool, bool) {}
    void     idle_trim() {}
    bool     serves_mtp() const { return false; }
    bool     native_mtp_propose(uint32_t, uint32_t, const int32_t*, const uint32_t*, float, q3::RaggedVerifyBatch&) { return false; }
    bool     start_cold_df2_ring(uint32_t, uint32_t) { return false; }
    bool     df2_ring_costs_prefix(const std::vector<int32_t>&, std::string_view, uint32_t) const { return false; }
    int32_t  pick_prefix_seat(std::span<const int32_t>, uint64_t, bool, const std::string&) { return -1; }
    bool     holds_prefix(uint32_t, std::span<const int32_t>, bool) const { return false; }
    bool     row_sampler_ready() const { return false; }
    q3::HostSampleResult draw_top64_row(uint64_t, uint32_t, const uint16_t*, const int32_t*, const q3::SamplingParams&, uint64_t) { return {}; }
    bool     has_cached_decode_pchain_bucket(uint32_t, uint32_t, uint32_t) const { return false; }
    uint64_t cached_decode_bucket_mask(uint32_t) const { return 0u; }

    bool reset_single_slot(uint32_t slot) {
        taps_[slot] = ring_[slot] = 0u;
        if (slot == 0u) cur_seq_pos = 0u;
        return card_.reset(slot);
    }
    bool forward_prefill(const std::vector<int32_t>& toks, int32_t& next, std::vector<uint16_t>* logits,
                         bool compute_logits, uint32_t slot, int32_t pos0, std::vector<uint16_t>*, std::vector<int32_t>*,
                         const void*) {
        const uint32_t     pos = pos0 < 0 ? (slot == 0u ? cur_seq_pos : ~0u) : uint32_t(pos0);
        std::vector<float> lg;
        std::string        err;
        if (!card_.read(slot, pos, toks, compute_logits, next, err, logits ? &lg : nullptr)) return false;
        if (logits) bf16_of(lg, *logits);
        if (capture_prefill_taps) taps_[slot] = pos + uint32_t(toks.size());
        if (slot == 0u) cur_seq_pos = pos + uint32_t(toks.size());
        ++prefills;
        return true;
    }
    bool forward_decode_batch(const int32_t* in, uint32_t B, int32_t* out, const uint32_t* pos, const uint32_t* slots,
                              std::vector<uint16_t>* logits, bool, uint64_t, bool, std::vector<uint16_t>*,
                              std::vector<int32_t>*, const void*, banz::rows::RowJob*) {
        std::string err;
        for (uint32_t b = 0u; b < B; ++b) {
            if (slots[b] == 0u) cur_seq_pos = pos[b] + 1u;
        }
        std::vector<int32_t> next;
        if (!card_.write({in, B}, {pos, B}, {slots, B}, next, err)) return false;
        std::copy(next.begin(), next.end(), out);
        if (logits == nullptr) return true;
        logits->clear();
        last_decode_lm_scales_B = B;
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint16_t> row;
            bf16_of(card_.row_of(slots[b]), row);
            logits->insert(logits->end(), row.begin(), row.end());
            last_decode_lm_scales[b] = last_decode_lm_scales[0];
        }
        return true;
    }
    bool forward_verify_block(const int32_t* ids, uint32_t B, const uint32_t* pos, int32_t* out, bool tap, bool early,
                              double* = nullptr, uint32_t blk = 8u, std::vector<uint16_t>* logits = nullptr,
                              uint32_t slot0 = 0u, bool = false, bool = false, banz::rows::RowJob* = nullptr,
                              const uint32_t* slot_ids = nullptr) {
        const std::vector<uint32_t>     s = seats_of(B, slot_ids, slot0);
        std::vector<int32_t>            next;
        std::vector<std::vector<float>> lg;
        std::string                     err;
        if (!card_.verify({ids, size_t(B) * blk}, {pos, B}, s, blk, next, err, logits != nullptr ? &lg : nullptr)) {
            return false;
        }
        std::copy(next.begin(), next.end(), out);
        if (logits != nullptr) {
            logits->assign(lg.size() * kVocab, 0u);
            for (size_t r = 0u; r < lg.size(); ++r) {
                for (size_t k = 0u; k < lg[r].size(); ++k) (*logits)[r * kVocab + k] = to_bf16(lg[r][k]);
            }
        }
        for (uint32_t b = 0u; b < B && tap; ++b) taps_[s[b]] = pos[b] + blk;
        for (uint32_t b = 0u; b < B && early; ++b) read_ring(s[b], pos[b], blk);
        return true;
    }
    // The fused step: every sequence's rows in one call (a writer's one row, a reader's piece); the first `tap_rows`
    // sequences keep their drafter taps; seat 0's position follows, as the engine's forward_prefill_batch does.
    bool forward_prefill_batch(const std::vector<int32_t>& flat, const std::vector<uint32_t>& slots,
                               const std::vector<uint32_t>& lens, const std::vector<uint32_t>& pos0,
                               std::vector<int32_t>& next, std::vector<uint16_t>* logits, bool, std::vector<uint16_t>*,
                               std::vector<int32_t>*, const void*, uint32_t tap_rows) {
        if (slots.size() < 2u || slots.size() > max_batch) return false;
        next.assign(slots.size(), -1);
        if (logits != nullptr) logits->assign(slots.size() * kVocab, 0u);
        const float sc = fp8_head ? f8_row_scale : 1.0f;  // the engine scales a fused step's rows (Q4 22440-22447)
        size_t      at = 0u;
        for (size_t b = 0u; b < slots.size(); ++b) {
            std::vector<float> lg;
            if (!fused_run(slots[b], pos0[b], {flat.data() + at, lens[b]}, logits != nullptr, next[b], lg)) return false;
            for (size_t k = 0u; k < lg.size(); ++k) (*logits)[b * kVocab + k] = to_bf16(lg[k] * sc);
            if (at + lens[b] <= tap_rows) taps_[slots[b]] = pos0[b] + lens[b];  // the first tap_rows rows keep taps
            at += lens[b];
            if (slots[b] == 0u) cur_seq_pos = pos0[b] + lens[b];
        }
        if (logits != nullptr && logit_rows_back < slots.size()) logits->resize(size_t(logit_rows_back) * kVocab);
        fused_logits += logits != nullptr ? 1u : 0u;
        ++fused;
        fused_taps += tap_rows;
        return true;
    }
    uint64_t prefills        = 0u;   // lone piece calls (forward_prefill)
    uint32_t logit_rows_back = ~0u;  // a fused call hands at most this many logit rows (a short card)
    uint64_t fused_logits    = 0u;   // fused calls that handed logit rows
    bool df2_ingest_ctx(uint32_t n, const int32_t* pos, const int32_t* seq, bool, bool, uint32_t = 0u) {
        for (uint32_t i = 0u; i < n; ++i) {
            if (!read_ring(seq ? uint32_t(seq[i]) : 0u, uint32_t(pos[i]), 1u)) return false;
        }
        return true;
    }
    bool df2_draft_block(uint32_t B, const int32_t* anchors, const int32_t* cur, int32_t* out, bool,
                         uint32_t blk, const uint32_t* slot_ids) {
        if (++draft_calls == fail_draft_at) return false;
        const std::vector<uint32_t> s = B == 1u ? std::vector<uint32_t>{slot_ids ? *slot_ids : 0u} : seats_of(B, slot_ids, 0u);
        std::vector<uint32_t>       p(B);
        for (uint32_t b = 0u; b < B; ++b) {
            p[b] = uint32_t(cur[b]);
            if (ring_[s[b]] != p[b] || df2_ring_pos_slot[s[b]] != p[b]) return (++bad_drafts, false);
        }
        std::vector<int32_t> d;
        std::string          err;
        if (!card_.draft({anchors, B}, p, s, blk, d, err)) return false;
        for (uint32_t b = 0u; b < B; ++b) {
            out[b * blk] = anchors[b];
            std::copy(d.begin() + std::ptrdiff_t(b * (blk - 1u)), d.begin() + std::ptrdiff_t((b + 1u) * (blk - 1u)),
                      out + b * blk + 1u);
        }
        return true;
    }
    bool commit_verify_rollback(uint32_t B, uint32_t* pos, const uint32_t* acc, const int32_t*, uint32_t blk,
                                uint32_t slot0 = 0u, const uint32_t* slot_ids = nullptr) {
        const std::vector<uint32_t> s = seats_of(B, slot_ids, slot0);
        std::string                 err;
        if (!card_.settle(s, {pos, B}, {acc, B}, blk, err)) return false;
        for (uint32_t b = 0u; b < B; ++b) {
            pos[b] += acc[b];
            ring_[s[b]] = std::min(ring_[s[b]], pos[b]);
            taps_[s[b]] = std::min(taps_[s[b]], pos[b]);
        }
        return true;
    }
    bool restore_prefix_checkpoint(const std::vector<int32_t>& prompt, uint32_t& got, bool ring, std::string_view,
                                   uint32_t slot) {
        got = card_.restore(slot, prompt, uint32_t(prompt.size()));
        taps_[slot] = ring_[slot] = ring ? got : 0u;
        if (slot == 0u) cur_seq_pos = got;
        return got > 0u;
    }
    bool save_prefix_checkpoint(const std::vector<int32_t>& toks, const std::string& id, bool, uint64_t* bytes, bool* spec,
                                bool, uint32_t slot, uint32_t) {
        cs::PrefixSaved out;
        if (!card_.save(slot, toks, uint32_t(toks.size()), out)) return false;
        prefix_cache.ids[std::stoull(id)] = out.checkpoint_id;
        *bytes = out.bytes;
        *spec  = true;
        return true;
    }

private:
    // One sequence of a fused call on the fake card: a seat still reading reads its piece (the prompt's last when the
    // loop's scheduler says it ends there), any other seat writes its one row (with its full row when asked).
    bool fused_run(uint32_t slot, uint32_t pos, std::span<const int32_t> t, bool want, int32_t& next,
                   std::vector<float>& lg) {
        std::string err;
        if (card_.reading(slot)) {
            return card_.read(slot, pos, t, prompt_end(slot, pos + uint32_t(t.size())), next, err, want ? &lg : nullptr);
        }
        if (want) {
            if (!card_.write_logits(t[0], pos, slot, lg, err)) return false;
            next = card_.greedy_of(slot);
            return true;
        }
        std::vector<int32_t> nx;
        if (!card_.write(t, {&pos, 1u}, {&slot, 1u}, nx, err)) return false;
        next = nx[0];
        return true;
    }
    static void bf16_of(const std::vector<float>& lg, std::vector<uint16_t>& out) {
        out.resize(lg.size());
        for (size_t i = 0u; i < lg.size(); ++i) out[i] = to_bf16(lg[i]);
    }
    static std::vector<uint32_t> seats_of(uint32_t B, const uint32_t* ids, uint32_t slot0) {
        std::vector<uint32_t> s(B);
        for (uint32_t b = 0u; b < B; ++b) s[b] = B == 1u ? slot0 : (ids ? ids[b] : b);
        return s;
    }
    // The drafter reads `n` rows of `slot` from `pos`: right after the rows it holds, where taps were captured.
    bool read_ring(uint32_t slot, uint32_t pos, uint32_t n) {
        if (pos != ring_[slot] || pos + n > taps_[slot]) return (++bad_ingests, false);
        ring_[slot] += n;
        ingested += n;
        return true;
    }

public:
    // The own loop's rearm (BANZ_QWEN4_DF2_REARM): the ring last read the row before `lost`; the rows from there to
    // `now` are cleared and the ring follows to `now`. A `lost` the fake's ring does not hold is out of step.
    uint64_t rearms = 0u, bad_rearms = 0u;
    bool rearm_df2_ring(uint32_t slot, uint32_t lost, uint32_t now) {
        if (!df2_ready || slot >= max_batch || now < lost) return false;
        bad_rearms += lost != ring_[slot] ? 1u : 0u;
        ring_[slot] = taps_[slot] = df2_ring_pos_slot[slot] = now;
        if (slot == 0u) df2_ring_pos_seq0 = now;
        ++rearms;
        return true;
    }

private:
    FakeCard&             card_;
    uint32_t              taps_[kSeats]{};
    uint32_t              ring_[kSeats]{};
};

std::string enqueue_line(const ChatSpec& c) {
    std::string ids;
    for (int32_t t : prompt_of(c)) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    std::string extra;
    if (c.temperature > 0.0f) {
        extra += ",\"temperature\":" + std::to_string(c.temperature) + ",\"seed\":" + std::to_string(7u + c.id);
    }
    if (c.top_k > 0) extra += ",\"top_k\":" + std::to_string(c.top_k);
    if (c.top_p != 1.0f) extra += ",\"top_p\":" + std::to_string(c.top_p);
    if (c.repetition != 1.0f) extra += ",\"repetition_penalty\":" + std::to_string(c.repetition);
    if (!c.marks.empty()) {
        std::string m;
        for (uint32_t v : c.marks) m += (m.empty() ? "" : ",") + std::to_string(v);
        extra += ",\"sys_ckpt_ends\":[" + m + "]";
    }
    return "{\"cmd\":\"enqueue\",\"id\":" + std::to_string(c.id) + ",\"req_id\":" + std::to_string(c.id) +
           ",\"prompt_ids\":[" + ids + "],\"max_tokens\":" + std::to_string(c.max_tokens) + extra + "}";
}
std::string cancel_line(uint64_t id) { return "{\"cmd\":\"cancel\",\"req_id\":" + std::to_string(id) + "}"; }

// The client: hands out each line when its turn comes (arrival by write calls, the cancel by sent tokens).
class Client {
public:
    Client(const Script& s, const FakeCard& card, std::function<void(const std::string&)> give)
        : s_(s), card_(card), give_(std::move(give)) {}
    void turn() {
        for (const ChatSpec& c : s_.chats) {
            if (!given_[c.id] && c.arrive <= card_.writes()) {
                given_[c.id] = true;
                give_(enqueue_line(c));
            }
        }
        if (s_.cancel_id && !cancelled_ && card_.sent_of(key_of(s_.cancel_id)) >= s_.cancel_after) {
            cancelled_ = true;
            give_(cancel_line(s_.cancel_id));
        }
    }
    bool all_given() const {
        for (const ChatSpec& c : s_.chats) {
            const auto it = given_.find(c.id);
            if (it == given_.end() || !it->second) return false;
        }
        return !s_.cancel_id || cancelled_;
    }
    // The loop went idle before a chat's arrival: the next one comes now (no write call would ever bring it).
    void idle() {
        for (const ChatSpec& c : s_.chats) {
            if (given_[c.id]) continue;
            given_[c.id] = true;
            give_(enqueue_line(c));
            return;
        }
    }
    size_t chats_given() const {
        size_t n = 0u;
        for (const auto& [id, given] : given_) n += given ? 1u : 0u;
        return n;
    }

private:
    const Script&                           s_;
    const FakeCard&                         card_;
    std::function<void(const std::string&)> give_;
    std::map<uint64_t, bool>                given_;
    bool                                    cancelled_ = false;
};

// Frames of either loop into each chat's tokens, end and frame shape (a token on the done frame counts as sent).
Outcomes outcomes(const std::vector<std::string>& frames) {
    static const std::regex kId("\"id\":([0-9]+)");
    static const std::regex kTok("\"tok\":(-?[0-9]+)");
    static const std::regex kWhy("\"finish_reason\":\"([a-z_]+)\"");
    static const std::regex kDraftK("\"draft_k\":([0-9]+)");
    static const std::regex kAccepted("\"accepted_drafts\":([0-9.eE+-]+)");
    Outcomes out;
    for (const std::string& f : frames) {
        std::smatch m;
        if (!std::regex_search(f, m, kId)) continue;
        Outcome& o = out[std::stoull(m[1])];
        if (f.find("\"error\"") != std::string::npos) {
            o.end = "error";
            continue;
        }
        if (f.find("\"event\":\"cancelled\"") != std::string::npos) {
            o.end = "cancelled";
            continue;
        }
        if (f.find("\"event\":\"progress\"") != std::string::npos || f.find("\"queued\"") != std::string::npos) continue;
        const std::string think = f.find("\"is_thinking\":true") != std::string::npos ? "h" : "";
        std::string       tok;
        if (std::regex_search(f, m, kTok)) {
            o.toks.push_back(std::stoi(m[1]));
            tok = "t" + m[1].str() + (f.find("\"prob\":") != std::string::npos ? "p" : "") + think;
        }
        if (std::regex_search(f, m, kDraftK)) o.draft_k = std::stoll(m[1]);
        if (std::regex_search(f, m, kAccepted)) o.accepted = std::stod(m[1]);
        if (std::regex_search(f, m, kWhy) && o.end != "cancelled") {
            o.end = m[1];
            o.shape.push_back("d" + o.end + think + (tok.empty() ? "" : "+" + tok));
        } else if (!tok.empty()) {
            o.shape.push_back(tok);
        }
    }
    return out;
}

// The client's view of a chat that ran to its end in both loops: the same frames in the same order (a token frame
// for every token, the end token and the last token at max tokens among them, then a done frame with no token).
void same_stream(const Script& s, const Outcomes& first, const Outcomes& core) {
    for (const ChatSpec& c : s.chats) {
        if (c.id == s.cancel_id || c.id == s.refuse_id) continue;
        const auto t = first.find(c.id);
        const auto k = core.find(c.id);
        // A chat that shared a refused step ends "error" in that loop (which chats share it is the loop's plan).
        if (t == first.end() || k == core.end() || t->second.end == "error" || k->second.end == "error") continue;
        const std::vector<std::string>& a = t->second.shape;
        const std::vector<std::string>& b = k->second.shape;
        size_t                          i = 0u;
        while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
        check(a == b, s.name + " chat " + std::to_string(c.id) + ": client frames differ at " + std::to_string(i) +
                          " (first " + (i < a.size() ? a[i] : "none") + ", core " + (i < b.size() ? b[i] : "none") +
                          ")");
    }
}

// A core loop run with drafts: the card's own count of the verifies and the loop's draft stats.
struct DraftRun {
    FakeCard::DraftCounts card;
    sv::SpecStats         loop;
};

// How a core loop run is set up and what it hands back besides the outcomes.
struct CoreRun {
    uint32_t                  seats   = kSeats;
    DraftRun*                 drafts  = nullptr;  // drafts on, their counts out
    FakeCard::StoreCounts*    store   = nullptr;  // the prefix store on (the runner's setup), its counts out
    bool                      healthy = true;     // false: a failed step is the card's end, not a refused step
    bool                      failed  = false;    // out: the loop stopped on a failed card
    bool                      engine  = false;    // the main runner's engine adapter (EngineCard over FakeEngine)
    bool                      apart   = false;    // the read and write rule's setting "apart, 1" (default "mixed")
    bool                      read_batch = false;  // engine: BANZ_CORE_READ_BATCH=1 (the batched read)
    bool                      rearm      = false;  // engine: BANZ_QWEN4_DF2_REARM=1 (a lost drafter comes back)
    uint64_t                  rearms = 0u, bad_rearms = 0u;  // out (engine runs): drafters given back, out of step
    uint64_t                  rb_calls = 0u, rb_pieces = 0u, rb_rows = 0u;  // out (engine runs): the batched read counter
    uint64_t                  reads      = 0u;     // out (engine runs): lone piece calls
    uint64_t                  bad_ingests = 0u, bad_drafts = 0u, ingested = 0u;  // out (engine runs)
    uint64_t                  fused = 0u, fused_taps = 0u;  // out: fused calls, writer rows that kept their taps
    uint64_t                  split_calls = 0u;  // out: steps whose pieces and writers ran as separate card calls
    bool                      mixed_scaled = false;  // the fused step on with the FP8 head's scale (rows come scaled)
    bool                      joined       = false;  // the card's joined cycle (engine: the fused lone cycle) on
    uint64_t                  fused_cycles = 0u, fused_declines = 0u;  // out (engine runs)
    uint32_t                  fail_cycle_at = 0u, fail_draft_at = 0u;  // faults of the engine (FakeEngine)
    bool                      split_all  = false;  // the fake card has a mixed call whose fit takes no step
    bool                      no_hooks   = false;  // no second scheduler
    bool                      short_tail = false;  // short prompt ends packed (BANZ_SHORT_TAIL_BATCH_PREFILL)
    bool                      ride       = false;  // the second scheduler hands back mixed steps (CountHooks::ride)
    uint64_t                  rode       = 0u;     // out: mixed steps it handed back
    uint64_t                  lost = 0u, joined_lost = 0u;  // out: chats that lost their drafter (all, in a joined cycle)
    uint64_t                  tail_steps = 0u, tail_bad = 0u;  // out: packed steps; ticks counted twice or not packed
    uint64_t                  fused_logits = 0u;     // out: fused calls that handed logit rows
    uint64_t                  read_alone   = 0u;     // out: steps that read pieces alone while a chat waited to write
    uint64_t                  ticks = 0u, hook_plans = 0u;  // out: ticks, and the second scheduler's asks
    std::vector<std::string>* frames  = nullptr;  // out: every frame
    TpRun*                    tp      = nullptr;  // the TP runner's drafts card (TpDraftCard over FakeTp), with drafts
    // After the chats: more input lines and one more tick (the frames they gave are in `frames`).
    std::function<void(sv::Inbox&, sv::BatchLoop&)> after;
};

namespace sd = banz::core::serve::sched;

// A second scheduler that only counts its asks (release 7 review: it must see each step once).
class CountHooks final : public sv::SchedHooks {
public:
    uint64_t plans = 0u;
    void     on_admit(const sv::AdmitCall&) override {}
    void     on_cancel(uint64_t, bool) override {}
    void     on_release(uint32_t) override {}
    void     on_decode(uint32_t) override {}
    void     on_piece(uint32_t, uint32_t) override {}
    void     on_token(uint32_t, bool, sd::FinishKind) override {}
    // `ride`: handed a read step while chats wait to write, the hook hands back the mixed step instead (writers ride);
    // `want` is then the read step's tokens over that mixed step's pieces, what the step must read when the card
    // refuses the mixed step whole (`asked` until the loop checks it).
    bool     ride = false, asked = false;
    uint64_t rode = 0u;
    uint32_t want = 0u;
    sd::StepPlan on_plan(sd::StepPlan plan, const std::vector<sv::WriterRows>& writers,
                         const sd::BatchScheduler& table) override {
        ++plans;
        if (!ride || !plan.decodes.empty() || plan.prefills.empty() || writers.empty()) return plan;
        sd::BatchScheduler mixed_t = table, read_t = table;
        sd::StepPlan       mixed   = mixed_t.plan_step(0u, 0u, banz::core::rw::StepKind::kMixed);
        const sd::StepPlan read    = read_t.plan_step(0u, 0u, banz::core::rw::StepKind::kRead);
        if (mixed.decodes.empty() || mixed.prefills.empty()) return plan;
        want = 0u;
        for (const sd::ScheduledPrefill& p : read.prefills) {
            const auto same = [&p](const sd::ScheduledPrefill& m) { return m.slot_id == p.slot_id; };
            if (std::any_of(mixed.prefills.begin(), mixed.prefills.end(), same)) want += p.chunk_len;
        }
        asked = true;
        ++rode;
        return mixed;
    }
};

// The step just run read prompt pieces and wrote nothing while a chat waited to write (not one whose prompt ended in
// this step).
bool read_alone(const sv::BatchLoop& loop, bool read, bool wrote) {
    if (!read || wrote) return false;
    const sd::StepPlan& plan = loop.last_plan();
    for (uint32_t s = 0u; s < loop.scheduler().max_slots(); ++s) {
        if (loop.scheduler().slot(s).state != sd::SlotState::kDecode) continue;
        const auto ended = [s](const sd::ScheduledPrefill& p) { return p.slot_id == s && p.is_final_chunk; };
        if (std::none_of(plan.prefills.begin(), plan.prefills.end(), ended)) return true;
    }
    return false;
}

// A card with a mixed call whose fit takes no step: every step of pieces and writers splits (pieces now, writers next).
void split_every_mixed_step(cs::PieceCardOps& ops) {
    ops.mixed = [](std::span<const cs::MixedRun>, std::vector<int32_t>&, std::vector<std::vector<float>>&,
                   std::string& err) { return (err = "fake: a mixed step its fit refused ran", false); };
    ops.fit   = [](cs::MixedStep&) { return false; };
}

// The TP runner's ops with its drafts card: the cluster's read captures taps when the card asks (as tp_card_ops),
// its reset clears the seat's rings on every rank; the drafts card wraps them (TpDraftCard::add_to). A one row read
// on a seat that writes is the cluster's forward_prefill of that row: a write of one row (the fake card's write).
cs::PieceCardOps tp_ops(FakeCard& card, FakeTp& ftp, cq::TpDraftCard& tdc) {
    cs::PieceCardOps o = card.ops();
    o.read = [&card, &ftp, &tdc](uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                                 std::vector<float>* lg, std::string& err) {
        const bool taps = tdc.taps();
        if (card.reading(seat)) {
            if (!card.read(seat, pos, toks, last, next, err, lg)) return false;
        } else {
            std::vector<int32_t>  got;
            const uint32_t        s[1] = {seat}, p[1] = {pos};
            if (toks.size() != 1u || !last || lg != nullptr) return (err = "fake tp: a writer's piece is one row", false);
            if (!card.write(toks, p, s, got, err) || got.size() != 1u) return false;
            next = got[0];
            ++ftp.pieces;
        }
        if (taps) ftp.captured(seat, pos, uint32_t(toks.size()));
        return true;
    };
    o.reset = [&card, &ftp](uint32_t seat, std::string&) {
        ftp.reset(seat);
        return card.reset(seat);
    };
    tdc.add_to(o);
    return o;
}

Outcomes run_core(const Script& s, CoreRun& run) {
    FakeCard                  card(s);
    FakeTp                    ftp(card, run.tp ? run.tp->ranks : 1u, run.tp ? run.tp->seats : 1u);
    ftp.fail_draft_at = run.tp ? run.tp->fail_draft_at : 0u;
    cq::TpCalls               tpc = ftp.calls(run.tp ? run.tp->seats : 1u, run.tp ? run.tp->max_rows : 8u);
    if (run.tp) tpc.keep_rings_at = cq::keep_rings_by(*cs::draft_rows::parse(run.tp->rows));  // as serve_tp
    cq::TpDraftCard           tdc(std::move(tpc));
    std::vector<std::string>  own;
    std::vector<std::string>& frames = run.frames ? *run.frames : own;
    sv::Wire                  wire([&frames](const std::string& l) { frames.push_back(l); });
    const bool                healthy = run.healthy;
    FakeEngine                eng(card, run.seats);
    eng.levers.prefix_prefill_skip = run.store != nullptr;
    eng.fp8_head                   = s.logit_scale != 1.0f;
    eng.last_decode_lm_scales_B    = 1u;
    eng.last_decode_lm_scales[0]   = s.logit_scale;
    // The own loop's fused step draws rows the engine already scaled and rounded (forward_prefill_batch), with
    // scale 1, as the core's mixed op; today's callbacks have no fused step, so a scaled script runs without it.
    eng.levers.mixed_prefill_decode = s.logit_scale == 1.0f || run.mixed_scaled;
    eng.s_mixed_f8_sc              = 0x5000u;  // the verify rows' scales (lm_head_w_f8_scale 1)
    eng.f8_row_scale               = s.logit_scale;
    eng.direct_decode_.fused_spec  = run.joined;
    eng.decline_every              = run.joined ? 3u : 0u;  // every third fused cycle declines: the two call form
    eng.fail_cycle_at              = run.fail_cycle_at;
    eng.fail_draft_at              = run.fail_draft_at;
    cq::EngineCard<FakeEngine> ec(eng, kVocab, run.drafts != nullptr ? cq::Drafter::kDf2 : cq::Drafter::kNone);
    ec.set_read_batch(run.read_batch);
    ec.set_rearm(run.rearm);
    cs::PieceCardOps           ops = run.tp      ? tp_ops(card, ftp, tdc)
                                     : run.engine ? ec.card_ops(384u)
                                                  : (run.joined ? card.joined_ops()
                                                                : (run.drafts ? card.verify_ops() : card.ops()));
    if (run.split_all) split_every_mixed_step(ops);
    cq::CardStepper stepper(std::move(ops), run.seats, [] { return uint64_t(1) << 30; }, [healthy] { return healthy; });
    if (run.store) stepper.set_prefix_store(run.engine ? ec.store_ops() : card.store_ops());
    if (run.engine) {  // as serve_engine
        stepper.set_seats([&ec](uint32_t b, const cs::Request& r, const std::string& pics, std::string& why) { return ec.seat_chat(b, r, pics, why); },
                          [&ec](uint32_t b) { ec.seat_left(b); });
    }
    sv::Inbox inbox(wire, true, stepper.prefix_store() != nullptr);
    cq::setup_inbox(inbox, kVocab, {});
    Client client(s, card, [&inbox](const std::string& l) { inbox.line(l); });
    card.after_write = [&client] { client.turn(); };
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cq::sched_config(run.seats, kMaxPositions, kMaxPiece));
    loop.set_radix_checkpoints(false);
    loop.set_model_facts(cq::facts());
    eng.prompt_end = [&loop](uint32_t seat, uint32_t end) { return loop.scheduler().slot(seat).prompt_len == end; };
    banz::core::rw::Rule apart{};
    apart.on      = true;
    apart.k_fixed = 1u;
    banz::core::serve::rw_hook::Hook order(apart);
    if (run.apart) loop.set_rw_order(&order);
    CountHooks hooks;
    hooks.ride = run.ride;
    if (!run.no_hooks) loop.set_sched_hooks(&hooks);
    if (run.short_tail) loop.set_short_tail_batch_config(sv::ShortTailBatchConfig{true, 256u, 0u});
    cq::Df2Rule rule{8u, 4u, 8u, 4096u, kMaxPositions, true};  // spec_sampled_verify on, as live
    if (run.tp) {  // as serve_tp: the table per count, drafter seats, no long rule, greedy only
        rule.max_batch = run.tp->seats;
        rule.max_kv    = UINT32_MAX;
        rule.sampled   = false;
        rule.by_count  = cs::draft_rows::parse(run.tp->rows);
        check(rule.by_count.has_value(), s.name + ": the TP run's rows by chat count do not parse");
    }
    cq::Df2Drafts drafter(run.tp ? tdc.df2_ops() : (run.engine ? ec.df2_ops() : card.df2_ops()), rule);
    sv::SpecDecoder   spec(stepper, drafter, cq::spec_config(rule), sv::spec_switches());
    if (run.drafts) {
        cq::use_drafts(stepper, spec, rule);
        loop.set_speculation(&spec);
    }
    client.turn();
    for (int tick = 0; tick < 200000; ++tick) {
        const uint64_t reads = card.read_calls(), writes = card.writes(), fused = eng.fused;
        const uint64_t packed = loop.short_tail_coalesced_steps();
        ++run.ticks;
        if (!loop.tick()) {
            run.failed = true;
            check(!healthy, s.name + ": core loop tick failed");
            break;
        }
        if (hooks.asked) {  // a mixed step the hook handed back and the card refused reads as a read step does
            check(loop.last_plan().decodes.empty() && loop.last_plan().scheduled_prefill_tokens == hooks.want,
                  s.name + ": the split read step read " + std::to_string(loop.last_plan().scheduled_prefill_tokens) +
                      " tokens, a read step " + std::to_string(hooks.want));
            hooks.asked = false;
        }
        const uint64_t step_packed = loop.short_tail_coalesced_steps() - packed;
        run.tail_steps += step_packed;
        run.tail_bad += step_packed > 1u || (step_packed == 1u && loop.last_plan().prefills.size() < 2u) ? 1u : 0u;
        const bool both = card.read_calls() != reads && card.writes() != writes;
        run.split_calls += both && eng.fused == fused ? 1u : 0u;
        run.read_alone += read_alone(loop, card.read_calls() != reads, card.writes() != writes) ? 1u : 0u;
        client.turn();
        if (!loop.scheduler().empty() || loop.pending_count() != 0u) continue;
        if (client.all_given()) break;
        client.idle();
    }
    run.hook_plans = hooks.plans;  // the loop's ticks above; run.after may tick once more
    run.rode       = hooks.rode;
    if (run.after) run.after(inbox, loop);
    if (run.drafts) *run.drafts = {card.draft_counts(), spec.stats()};
    if (run.store) *run.store = card.store_counts();
    run.bad_ingests = eng.bad_ingests;
    run.bad_drafts  = eng.bad_drafts;
    run.ingested    = eng.ingested;
    run.fused       = eng.fused;
    run.reads       = eng.prefills;
    run.fused_taps  = eng.fused_taps;
    run.fused_logits = eng.fused_logits;
    run.fused_cycles   = eng.fused_cycles;
    run.fused_declines = eng.fused_declines;
    run.lost           = drafter.lost();
    run.joined_lost    = ec.joined_lost();
    run.rearms         = eng.rearms;
    run.bad_rearms     = eng.bad_rearms;
    run.rb_calls       = ec.read_batch_counts().calls;
    run.rb_pieces      = ec.read_batch_counts().pieces;
    run.rb_rows        = ec.read_batch_counts().rows;
    check(eng.rearms == ec.rearm().back(), s.name + ": the engine gave back " + std::to_string(eng.rearms) +
                                               " drafters, the card counts " + std::to_string(ec.rearm().back()));
    if (run.tp) {
        run.tp->bad      = ftp.bad;
        run.tp->batches  = ftp.batches;
        run.tp->one_row  = ftp.one_row;
        run.tp->filled   = ftp.filled;
        run.tp->ingested = ftp.ingested;
        run.tp->blocks   = ftp.blocks;
        run.tp->lost     = tdc.lost();
        run.tp->pieces   = ftp.pieces;
        check(ftp.pieces == tdc.pieces(), "tp: the card counts other writer pieces than the cluster");
        run.tp->agree    = ftp.agree();
    }
    // A joined step feeds the drafter's step times as a two call verify step does (at least one per joined cycle).
    const uint64_t joined_steps = run.drafts && run.joined ? run.drafts->card.joined : 0u;
    check(spec.goodput().observed() >= joined_steps, s.name + ": " + std::to_string(spec.goodput().observed()) +
                                                         " step times for " + std::to_string(joined_steps) +
                                                         " joined steps");
    check(run.tail_bad == 0u, s.name + ": " + std::to_string(run.tail_bad) + " steps counted a short tail pack twice or "
                                                                             "without one");
    // A card with the mixed call runs pieces and writers as one call or splits them over two steps; one without it
    // runs both in one step as separate calls, as before the mixed setting (no writer waits on a read alone).
    const bool mixes = (run.engine && eng.levers.mixed_prefill_decode) || run.split_all;
    check(!mixes || run.split_calls == 0u, s.name + ": " + std::to_string(run.split_calls) +
                                               " steps ran prompt pieces and writers as separate card calls");
    check(mixes || run.apart || run.read_alone == 0u, s.name + ": a card without the mixed call read pieces alone in " +
                                             std::to_string(run.read_alone) + " steps while chats waited to write");
    check(run.no_hooks || run.hook_plans == run.ticks, s.name + ": the second scheduler was asked " + std::to_string(run.hook_plans) +
                                           " times in " + std::to_string(run.ticks) + " steps");
    return outcomes(frames);
}

Outcomes run_core(const Script& s) {
    CoreRun run;
    return run_core(s, run);
}

// One loop's outcomes against the fake's replies. The cancelled chat: a prefix of its reply, ended "cancelled".
// A refused step ends its chats with "error" and a prefix of their replies (which chats share it is the loop's
// plan); the refused chat must be among them.
void judge(const Script& s, const Outcomes& got, const std::string& loop) {
    for (const ChatSpec& c : s.chats) {
        const std::string what = s.name + " " + loop + " chat " + std::to_string(c.id);
        const auto        it   = got.find(c.id);
        if (it == got.end()) {
            check(false, what + ": no frames");
            continue;
        }
        const Outcome& o    = it->second;
        const Outcome  want = expected(c);
        const bool     prefix =
            o.toks.size() <= want.toks.size() && std::equal(o.toks.begin(), o.toks.end(), want.toks.begin());
        const bool nan_chat = std::find(s.nan_ids.begin(), s.nan_ids.end(), c.id) != s.nan_ids.end();
        if (nan_chat) {
            // Its own loop sends the broken pick as a token frame (-1) before the done frame; the core an error frame.
            std::vector<int32_t> sent = o.toks;
            if (!sent.empty() && sent.back() < 0) sent.pop_back();
            const bool fits = draws(c) ? sent.size() + 1u == s.nan_at
                                       : sent.size() < s.nan_at &&
                                             std::equal(sent.begin(), sent.end(), want.toks.begin());
            check(o.end == "error" && fits, what + ": a row with no finite value ends it with error (" + o.end +
                                                " after " + std::to_string(sent.size()) + " tokens)");
        } else if (c.id == s.cancel_id) {
            check(o.end == "cancelled" && prefix && o.toks.size() >= s.cancel_after,
                  what + ": cancel (" + o.end + " after " + std::to_string(o.toks.size()) + " tokens, prefix " +
                      std::to_string(int(prefix)) + ")");
        } else if (c.id == s.refuse_id) {
            check(o.end == "error" && prefix, what + ": refused step ends it with error");
        } else if (s.refuse_id && o.end == "error") {
            check(prefix && !want.toks.empty(), what + ": shared the refused step");
        } else if (draws(c)) {
            check(o.end == "length" && o.toks.size() == c.max_tokens, what + ": drawn chat ends " + o.end + " after " +
                                                                          std::to_string(o.toks.size()) + " tokens");
        } else {
            check(o.end == want.end, what + ": end " + o.end + " want " + want.end);
            check(o.toks == want.toks, what + ": tokens differ (" + std::to_string(o.toks.size()) + " vs " +
                                           std::to_string(want.toks.size()) + ")");
        }
    }
}

Script come_and_go(uint32_t n) {
    Script s;
    s.name = std::to_string(n) + " chats";
    for (uint32_t i = 0u; i < n; ++i) {
        ChatSpec c;
        c.id         = 10u + i;
        c.prompt     = 1u + (i * 977u) % 3000u;
        c.max_tokens = 4u + (i * 5u) % 37u;
        c.ends       = i % 3u != 0u;
        c.arrive     = i < (n + 1u) / 2u ? 0u : 3u * (i - (n + 1u) / 2u) + 1u;
        s.chats.push_back(c);
    }
    return s;
}

// A work_v1 cell's shape: `n` greedy chats sent at once, prompts of different lengths, long answers that run to the
// limit (the TP card checks them together once every prompt is read).
Script together(uint32_t n) {
    Script s;
    s.name = std::to_string(n) + " together";
    for (uint32_t i = 0u; i < n; ++i) {
        ChatSpec c;
        c.id         = 200u + i;
        c.prompt     = 40u + (i * 131u) % 900u;
        c.max_tokens = 60u;
        c.ends       = false;
        s.chats.push_back(c);
    }
    s.tp_checks = true;
    return s;
}

size_t tokens_of(const Outcomes& o) {
    size_t n = 0u;
    for (const auto& [id, out] : o) n += out.toks.size();
    return n;
}

// The core loop with Qwen4's DFlash2 drafts on one copy's 8 seats: every chat's tokens, end and client frames as
// without drafts; the loop's accept count (core SpecDecoder) equals the card's own count of right drafts in every
// verify, every settle keeps exactly the accepted rows, a lone writer verifies 8 rows and a batch 4 rows a seat.
// A chat that draws on the host (samples or has penalties) with room for a lone block past its plain steps: with
// sampled verify on (live) it drafts as the own loop does; not one that a row without a finite value ends in its
// first 16 tokens (a card without the mixed call writes beside the other chats' pieces: no drafts until they are read).
bool drawn_room(const Script& s) {
    for (const ChatSpec& c : s.chats) {
        const bool cut = s.nan_at <= 16u && std::count(s.nan_ids.begin(), s.nan_ids.end(), c.id) != 0;
        if ((c.temperature > 0.0f || c.repetition != 1.0f) && c.max_tokens > 16u && !cut) return true;
    }
    return false;
}

// Coreserve8 slice 3a, over every joined run: cycles, an end token inside a kept run, the budget's last token as the
// cycle's last, fused cycles the engine declined (the two call form verified the block it kept).
uint64_t g_joined = 0u, g_joined_end_inside = 0u, g_joined_at_limit = 0u, g_joined_declines = 0u;

// A run with the joined cycle (one lone greedy writer's draft, verify and accept in one card call): the loop's counts
// equal the card's, every settle kept the accepted rows, lone blocks of 8; a script with a lone writer of room past
// its first blocks ("long", "joined") ran cycles.
void check_joined(const Script& s, const DraftRun& d, const std::string& name) {
    const std::string what = s.name + " " + name + ": ";
    check(d.loop.verifies == d.card.lanes && d.loop.drafted == d.card.drafted && d.loop.accepted == d.card.accepted,
          what + "loop counts " + std::to_string(d.loop.accepted) + "/" + std::to_string(d.loop.drafted) + " card " +
              std::to_string(d.card.accepted) + "/" + std::to_string(d.card.drafted));
    check(d.card.wrong_kept == 0u, what + std::to_string(d.card.wrong_kept) + " settles kept other rows");
    check(d.card.lone_rows.empty() || d.card.lone_rows == std::set<uint32_t>{8u}, what + "lone verify not 8 rows");
    const bool lone = s.name.find("long") != std::string::npos || s.name.find("joined") != std::string::npos;
    check(!lone || d.card.joined > 0u, what + "no joined cycle ran");
    g_joined += d.card.joined;
    g_joined_end_inside += d.card.joined_end_inside;
    g_joined_at_limit += d.card.joined_at_limit;
    std::printf("%s %s: %llu joined cycles of %llu verifies, accepted %llu of %llu, end inside %llu, at limit %llu\n",
                s.name.c_str(), name.c_str(), (unsigned long long)d.card.joined, (unsigned long long)d.card.lanes,
                (unsigned long long)d.card.accepted, (unsigned long long)d.card.drafted,
                (unsigned long long)d.card.joined_end_inside, (unsigned long long)d.card.joined_at_limit);
}

// The done frames carry each chat's draft counts as the own loop gives them: draft_k the drafts of its last verify,
// accepted_drafts the rows a verify kept on average (its anchor and the accepted drafts). In a run with verifies some
// chat reports drafts when every chat ended with its done frame (an error frame carries no stats), in a run without
// none does; a lone chat's numbers follow from the loop's own counts.
void check_draft_stats(const Script& s, const Outcomes& got, const sv::SpecStats& loop, const std::string& name) {
    const std::string what  = s.name + " " + name + ": ";
    uint64_t          with  = 0u;
    bool              clean = true;
    for (const auto& [id, o] : got) {
        with += o.draft_k > 0 ? 1u : 0u;
        clean = clean && (o.end == "stop" || o.end == "length");
    }
    check(loop.verifies == 0u ? with == 0u : (with > 0u || !clean),
          what + std::to_string(with) + " done frames report drafts after " + std::to_string(loop.verifies) + " verifies");
    if (s.chats.size() != 1u || loop.verifies == 0u || got.size() != 1u) return;
    const Outcome& o    = got.begin()->second;
    const double   want = double(loop.accepted + loop.verifies) / double(loop.verifies);
    const double   diff = o.accepted > want ? o.accepted - want : want - o.accepted;
    check(o.draft_k == 7 && diff <= 1e-4 * want, what + "done frame draft_k " + std::to_string(o.draft_k) +
                                                     " accepted_drafts " + std::to_string(o.accepted) + ", want 7 and " +
                                                     std::to_string(want));
}

DraftRun run_drafts(const Script& s, const Outcomes& plain) {
    DraftRun d;
    CoreRun  run;
    run.seats          = kCopySeats;
    run.drafts         = &d;
    const Outcomes got = run_core(s, run);
    judge(s, got, "core drafts");
    same_stream(s, plain, got);
    check_draft_stats(s, got, d.loop, "core drafts");
    const std::string what = s.name + " drafts: ";
    // A chat with room for a lone block after the plain steps it may write beside a reading chat (the read and write
    // rule splits such steps; a chat of 9 to 16 tokens can be past its room once it writes alone).
    bool              room = false;
    for (const ChatSpec& c : s.chats) room = room || c.max_tokens > 16u;
    check(d.card.lanes > 0u || !room, what + "no verify ran");
    check(d.card.drawn_lanes > 0u || !drawn_room(s), what + "no chat that draws verified a draft");
    check(d.loop.verifies == d.card.lanes && d.loop.drafted == d.card.drafted && d.loop.accepted == d.card.accepted,
          what + "loop counts " + std::to_string(d.loop.accepted) + "/" + std::to_string(d.loop.drafted) + " card " +
              std::to_string(d.card.accepted) + "/" + std::to_string(d.card.drafted));
    check(d.card.wrong_kept == 0u, what + std::to_string(d.card.wrong_kept) + " settles kept other rows");
    check(d.card.lone_rows.empty() || d.card.lone_rows == std::set<uint32_t>{8u}, what + "lone verify not 8 rows");
    check(d.card.batch_rows.empty() || d.card.batch_rows == std::set<uint32_t>{4u}, what + "batch verify not 4 rows");
    std::printf("%s drafts: %llu verifies (%llu card calls), accepted %llu of %llu, tokens %zu\n", s.name.c_str(),
                (unsigned long long)d.card.lanes, (unsigned long long)d.card.calls,
                (unsigned long long)d.card.accepted, (unsigned long long)d.card.drafted, tokens_of(got));
    DraftRun j;
    CoreRun  jrun;
    jrun.seats  = kCopySeats;
    jrun.drafts = &j;
    jrun.joined = true;
    const Outcomes joined = run_core(s, jrun);
    judge(s, joined, "core joined");
    same_stream(s, plain, joined);
    check_joined(s, j, "core joined");
    check_draft_stats(s, joined, j.loop, "core joined");
    return d;
}

uint64_t g_fused = 0u, g_fused_taps = 0u;  // over every engine run: fused steps, writer rows that kept their taps
// Over every script, the plain engine arm against the same arm with the batched read: batched calls, lone pieces.
uint64_t g_plain_fused = 0u, g_rb_fused = 0u, g_plain_reads = 0u, g_rb_reads = 0u;
uint64_t g_engine_drawn = 0u;              // over every engine run: settled verifies of chats that draw on the host
// Over every script: drafters the rearm arm gave back, its verifies and those of the drafts arm without it.
uint64_t g_rearms = 0u, g_rearm_lanes = 0u, g_norearm_lanes = 0u;
uint64_t g_rb_calls = 0u;  // over every engine run: batched reads the card's counter saw

// Slice 3: the main runner's engine through the adapter (cq::EngineCard, the runner's own card calls) on the core
// loop against the runner's own loop: plain on 16 seats, and with DFlash2 drafts on one copy's 8 seats (the drafter
// ring kept in step: every read right after the rows the ring holds, every block from a ring that holds all rows
// before its anchor). Slice 1: also with drafts on 16 seats (the readers past the drafter's 8 seats fuse with
// writers that keep their taps) and plain under the setting "apart, 1". With drafts on one copy, the long chats keep
// their drafter through every step with a prompt piece: as many verifies as with the fake card's own drafter, which
// never loses it, but for the last few blocks (a plain step near a chat's end takes the drafter, as on the own loop).
void run_engine(const Script& s, const Outcomes& core, const DraftRun& own) {
    struct Arm { const char* name; uint32_t seats; bool drafts; bool apart; bool joined; bool batched = false; bool rearm = false; };
    uint64_t drafts_lanes = 0u;  // the "engine drafts" arm's verifies (the rearm arm verifies at least as many)
    for (const Arm& a : {Arm{"engine", kSeats, false, false, false},
                         Arm{"engine drafts", kCopySeats, true, false, false},
                         Arm{"engine drafts 16", kSeats, true, false, false},
                         Arm{"engine apart", kSeats, false, true, false},
                         Arm{"engine joined", kCopySeats, true, false, true},
                         Arm{"engine read batch", kSeats, false, false, false, true},
                         Arm{"engine drafts read batch", kCopySeats, true, false, false, true},
                         Arm{"engine drafts rearm", kCopySeats, true, false, false, false, true}}) {
        DraftRun          d;
        CoreRun           run;
        run.engine         = true;
        run.seats          = a.seats;
        run.drafts         = a.drafts ? &d : nullptr;
        run.apart          = a.apart;
        run.joined         = a.joined;
        run.read_batch     = a.batched;
        run.rearm          = a.rearm;
        const Outcomes    got  = run_core(s, run);
        const std::string name = a.name;
        judge(s, got, name);
        same_stream(s, core, got);
        check(run.bad_ingests == 0u && run.bad_drafts == 0u && run.bad_rearms == 0u,
              s.name + " " + name + ": " + std::to_string(run.bad_ingests) + " ring reads, " +
                  std::to_string(run.bad_drafts) + " blocks and " + std::to_string(run.bad_rearms) +
                  " rearms out of step");
        check(a.rearm || run.rearms == 0u, s.name + " " + name + ": a drafter came back with the switch off");
        g_rearms += run.rearms;
        // The batched read counter: only with the switch, two or more pieces a call, every call a fused card call.
        check(a.batched ? (run.rb_pieces >= 2u * run.rb_calls && run.rb_rows >= run.rb_pieces &&
                           run.rb_calls <= run.fused)
                        : run.rb_calls == 0u,
              s.name + " " + name + ": batched read counter calls " + std::to_string(run.rb_calls) + ", pieces " +
                  std::to_string(run.rb_pieces) + ", rows " + std::to_string(run.rb_rows) + ", fused calls " +
                  std::to_string(run.fused));
        g_rb_calls += run.rb_calls;
        check(!a.apart || run.fused == 0u, s.name + " " + name + ": a fused step under apart");
        if (!a.drafts && !a.apart && !a.joined) {  // over every script: the batched read adds batched calls
            (a.batched ? g_rb_fused : g_plain_fused) += run.fused;
            g_rb_reads += a.batched ? run.reads : 0u;
            g_plain_reads += a.batched ? 0u : run.reads;
        }
        g_fused += run.fused;
        g_fused_taps += run.fused_taps;
        if (!a.drafts) continue;
        if (a.joined) {  // the fused lone cycle: every third one declined, the two call form verified its block
            check_joined(s, d, name);
            g_joined_declines += run.fused_declines;
        }
        check(d.loop.verifies == d.card.lanes && d.loop.accepted == d.card.accepted && d.card.wrong_kept == 0u,
              s.name + " " + name + ": loop counts " + std::to_string(d.loop.accepted) + " card " +
                  std::to_string(d.card.accepted) + ", wrong settles " + std::to_string(d.card.wrong_kept));
        // A drawn chat's plain step with logits leaves its drafter ring behind (as the own loop), so the engine's
        // drawn verifies are counted over every run, not a script.
        g_engine_drawn += d.card.drawn_lanes;
        if (name == "engine drafts") {
            drafts_lanes = d.card.lanes;
            g_norearm_lanes += d.card.lanes;
        }
        check(!a.rearm || d.card.lanes >= drafts_lanes, s.name + " " + name + ": " + std::to_string(d.card.lanes) +
                                                            " verifies, without the rearm " +
                                                            std::to_string(drafts_lanes));
        g_rearm_lanes += a.rearm ? d.card.lanes : 0u;
        const bool longer = s.name.find("long") != std::string::npos && a.seats == kCopySeats;
        check(!longer || d.card.lanes + 4u >= own.card.lanes, s.name + " " + name + ": " +
                  std::to_string(d.card.lanes) + " verifies, the fake card's own drafter " +
                  std::to_string(own.card.lanes));
        std::printf("%s %s: tokens %zu, drafts %llu verifies (own drafter %llu), accepted %llu of %llu, ring rows "
                    "read %llu, fused %llu (taps kept %llu)\n",
                    s.name.c_str(), a.name, tokens_of(got), (unsigned long long)d.card.lanes,
                    (unsigned long long)own.card.lanes, (unsigned long long)d.card.accepted,
                    (unsigned long long)d.card.drafted, (unsigned long long)run.ingested,
                    (unsigned long long)run.fused, (unsigned long long)run.fused_taps);
    }
}

uint64_t g_tp_batches = 0u, g_tp_one_row = 0u, g_tp_filled = 0u, g_tp_pieces = 0u;  // over every TP run

// The TP runner's drafts on the core loop (TpDraftCard over FakeTp, banz_qwen4_tp_core_drafts.hpp) on 16 seats with
// the first card run's rows by chat count, at 1, 2, 4 and 8 ranks, and with 4 drafter seats on 4 ranks: every chat's
// tokens, end and client frames as without drafts; the loop's counts equal the card's (the one row checks of writers
// beside a prompt piece are the card's own, not the loop's); every settle keeps the accepted rows; every ring read and
// block is in step on every rank and the ranks' rings agree; a script with room drafts.
void run_tp(const Script& s, const Outcomes& plain) {
    struct Arm { uint32_t ranks, seats; };
    for (const Arm a : {Arm{1u, kSeats}, Arm{2u, kSeats}, Arm{4u, kSeats}, Arm{8u, kSeats}, Arm{4u, 4u}}) {
        DraftRun d;
        TpRun    tp;
        CoreRun  run;
        tp.ranks           = a.ranks;
        tp.seats           = a.seats;
        run.drafts         = &d;
        run.tp             = &tp;
        const Outcomes got = run_core(s, run);
        const std::string name = "tp drafts r" + std::to_string(a.ranks) + " seats " + std::to_string(a.seats);
        judge(s, got, name);
        same_stream(s, plain, got);
        const std::string what = s.name + " " + name + ": ";
        check(tp.bad == 0u, what + std::to_string(tp.bad) + " ring reads or blocks out of step");
        check(tp.agree, what + "the ranks' rings differ");
        check(d.card.wrong_kept == 0u, what + std::to_string(d.card.wrong_kept) + " settles kept other rows");
        check(d.loop.verifies + tp.one_row == d.card.lanes && d.loop.drafted == d.card.drafted &&
                  d.loop.accepted == d.card.accepted,
              what + "loop counts " + std::to_string(d.loop.verifies) + " verifies " + std::to_string(d.loop.accepted) +
                  "/" + std::to_string(d.loop.drafted) + " card " + std::to_string(d.card.lanes) + " lanes (" +
                  std::to_string(tp.one_row) + " one row) " + std::to_string(d.card.accepted) + "/" +
                  std::to_string(d.card.drafted));
        const uint32_t rows = cs::draft_rows::parse(tp.rows)->rows(uint32_t(s.chats.size()));
        const bool     room = s.tp_checks && (s.chats.size() == 1u || (s.chats.size() <= a.seats && rows > 1u));
        check(d.loop.verifies > 0u || !room, what + "no check ran");
        // At a count the table keeps plain, writers stop paying for rings (a ring read and a settle every step).
        check(!s.tp_checks || rows > 1u || s.chats.size() == 1u || 2u * (tp.one_row + tp.pieces) < tokens_of(got),
              what + std::to_string(tp.one_row + tp.pieces) + " ring keeping writes at a plain count");
        g_tp_batches += tp.batches;
        g_tp_one_row += tp.one_row;
        g_tp_filled += tp.filled;
        g_tp_pieces += tp.pieces;
        std::printf("%s %s: tokens %zu, checks %llu (batched calls %llu, one row writes %llu, unsettled %llu), "
                    "accepted %llu of %llu, blocks %llu, ring rows %llu, rings lost %llu, writer pieces %llu\n",
                    s.name.c_str(), name.c_str(), tokens_of(got), (unsigned long long)d.loop.verifies,
                    (unsigned long long)tp.batches, (unsigned long long)tp.one_row, (unsigned long long)tp.filled,
                    (unsigned long long)d.card.accepted, (unsigned long long)d.card.drafted,
                    (unsigned long long)tp.blocks, (unsigned long long)tp.ingested, (unsigned long long)tp.lost,
                    (unsigned long long)tp.pieces);
    }
}

// The TP card's faults: a block that fails on one rank takes the drafter from those chats (logged, counted), their
// tokens stay the same; a check that fails on a card that is gone ends every chat and stops the loop.
void tp_faults() {
    Script s = come_and_go(4u);
    s.name   = "tp faults";
    for (ChatSpec& c : s.chats) {
        c.max_tokens = 120u;
        c.ends       = false;
    }
    const Outcomes plain = run_core(s);
    DraftRun       d;
    TpRun          tp;
    CoreRun        run;
    tp.fail_draft_at   = 3u;
    run.drafts         = &d;
    run.tp             = &tp;
    const Outcomes got = run_core(s, run);
    judge(s, got, "tp failed block");
    same_stream(s, plain, got);
    check(run.lost > 0u && tp.lost > 0u, "tp faults: a failed block took no drafter (" + std::to_string(run.lost) + ")");
    Script refuse    = come_and_go(4u);
    refuse.name      = "tp lost card";
    refuse.refuse_id = refuse.chats[1].id;
    refuse.refuse_at = 12u;
    refuse.chats[1].ends       = false;
    refuse.chats[1].max_tokens = 60u;
    DraftRun dl;
    TpRun    tpl;
    CoreRun  lost;
    lost.drafts  = &dl;
    lost.tp      = &tpl;
    lost.healthy = false;
    (void)run_core(refuse, lost);
    check(lost.failed, "tp lost card: the loop did not stop on a failed check of a card that is gone");
}

void run_script(const Script& s) {
    const Outcomes core = run_core(s);
    judge(s, core, "core");
    check_draft_stats(s, core, sv::SpecStats{}, "core");
    std::printf("%s: %zu chats, %zu tokens\n", s.name.c_str(), s.chats.size(), tokens_of(core));
    const DraftRun own = run_drafts(s, core);
    run_engine(s, core, own);
    run_tp(s, core);
}

// The DFlash2 depth rule of the main runner's own loop: a lone writer drafts a block of 8 (7 drafts), 2 to 8
// writers a block of 4 each or none, none in a step with prompt pieces, for a sampled chat, a seat that lost its
// drafter, a block past the room, or a batch past the long rule without the card's word.
void rule_cases() {
    const cq::Df2Rule rule{8u, 4u, 8u, 4096u, kMaxPositions};
    auto ask = [](uint32_t n, int32_t pos, uint32_t room) {
        sv::DepthAsk a;
        for (uint32_t i = 0u; i < n; ++i) {
            a.slots.push_back(i);
            a.chats.push_back(100u + i);
            a.positions.push_back(pos);
            a.rooms.push_back(room);
            a.greedy.push_back(1u);
        }
        return a;
    };
    const auto all = [](uint32_t) { return true; };
    using V        = std::vector<uint32_t>;
    check(cq::df2_depths(rule, ask(1u, 50, 100u), all, false) == V{7u}, "rule: lone block of 8");
    check(cq::df2_depths(rule, ask(1u, 50, 6u), all, false) == V{0u}, "rule: lone block past the room");
    check(cq::df2_depths(rule, ask(1u, 5000, 100u), all, false) == V{7u}, "rule: lone past the long rule drafts");
    check(cq::df2_depths(rule, ask(2u, 50, 100u), all, false) == V(2u, 3u), "rule: 2 writers block of 4");
    check(cq::df2_depths(rule, ask(8u, 50, 100u), all, false) == V(8u, 3u), "rule: 8 writers block of 4");
    check(cq::df2_depths(rule, ask(9u, 50, 100u), all, false) == V(9u, 0u), "rule: 9 writers none");
    sv::DepthAsk mixed = ask(2u, 50, 100u);
    mixed.mixed        = true;
    check(cq::df2_depths(rule, mixed, all, false) == V(2u, 0u), "rule: prompt pieces in the step");
    sv::DepthAsk sampled = ask(3u, 50, 100u);
    sampled.greedy[1]    = 0u;
    check(cq::df2_depths(rule, sampled, all, false) == V(3u, 0u), "rule: a sampled chat stops the batch");
    cq::Df2Rule srule = rule;
    srule.sampled     = true;
    check(cq::df2_depths(srule, sampled, all, false) == V(3u, 3u), "rule: sampled verify on, a sampled chat drafts");
    sv::DepthAsk masked = sampled;
    masked.masked.assign(3u, 0u);
    masked.masked[1] = 1u;
    check(cq::df2_depths(srule, masked, all, false) == V(3u, 0u), "rule: a chat with a vocabulary mask stops the batch");
    check(cq::df2_depths(rule, ask(3u, 50, 100u), [](uint32_t s) { return s != 2u; }, false) == V(3u, 0u),
          "rule: a seat without its drafter stops the batch");
    check(cq::df2_depths(rule, ask(4u, 50, 2u), all, false) == V(4u, 0u), "rule: a batch block past the room");
    check(cq::df2_depths(rule, ask(2u, 4092, 100u), all, false) == V(2u, 0u), "rule: long batch, card closed");
    check(cq::df2_depths(rule, ask(2u, 4092, 100u), all, true) == V(2u, 3u), "rule: long batch, card open");
    // The core's rows by chat count (BANZ_CORE_DRAFT_ROWS) instead of the lone and batch blocks; the TP card's rule.
    cq::Df2Rule table = rule;
    table.max_batch   = 16u;
    table.max_kv      = UINT32_MAX;
    table.by_count    = cs::draft_rows::parse("1:7,2:3,4:4,8:3,12:3,16:1");
    check(cq::df2_depths(table, ask(1u, 50, 100u), all, false) == V{6u}, "table: 1 chat checks 7 rows");
    check(cq::df2_depths(table, ask(3u, 50, 100u), all, false) == V(3u, 2u), "table: 3 chats 3 rows (the 2 entry)");
    check(cq::df2_depths(table, ask(4u, 50, 100u), all, false) == V(4u, 3u), "table: 4 chats 4 rows");
    check(cq::df2_depths(table, ask(12u, 50, 100u), all, false) == V(12u, 2u), "table: 12 chats 3 rows");
    check(cq::df2_depths(table, ask(16u, 50, 100u), all, false) == V(16u, 0u), "table: 16 chats plain");
    check(cq::df2_depths(table, ask(2u, 50, 1u), all, false) == V(2u, 0u), "table: a block past the room");
    check(cq::df2_depths(table, ask(2u, 5000, 100u), all, false) == V(2u, 2u), "table: no long rule on the TP card");
    check(cq::df2_depths(table, ask(2u, 50, 100u), all, false, false) == V(2u, 0u), "table: seats the card refuses");
    check(cq::spec_config(table).fixed_nextn == 6u && cq::df2_top_rows(table) == 7u, "table: deepest block 7 rows");
    check(cq::spec_config(rule).fixed_nextn == 7u && cq::df2_top_rows(rule) == 8u, "no table: the lone block as before");
    cq::TpCalls tc;
    tc.seats = 4u;
    const cq::TpDraftCard tdc(tc);
    using S = std::vector<uint32_t>;
    check(tdc.takes(S{0u}) && tdc.takes(S{1u, 0u, 2u}) && tdc.takes(S{0u, 1u, 2u, 3u}),
          "tp card: seats 0..B-1 in any order");
    check(!tdc.takes(S{1u}) && !tdc.takes(S{0u, 2u}) && !tdc.takes(S{0u, 0u}) && !tdc.takes(S{0u, 1u, 2u, 3u, 4u}) &&
              !tdc.takes(S{}),
          "tp card: a gap, a repeat, more than its drafter seats or none: no");
}

// A second turn: the first chat's prompt and reply, then a new user line, as the next chat's prompt.
Script second_turns() {
    Script s = come_and_go(4u);
    s.name   = "second turns";
    for (uint32_t i = 0u; i < 2u; ++i) {
        ChatSpec next = s.chats[i];
        next.id       = 90u + i;
        next.arrive   = 6u + 4u * i;
        next.given    = prompt_of(s.chats[i]);
        for (int32_t t : expected(s.chats[i]).toks) next.given.push_back(t);
        for (int32_t t : {21, 22, 23}) next.given.push_back(t);
        next.prompt = uint32_t(next.given.size());
        s.chats.push_back(next);
    }
    return s;
}

// Coreserve8 slice 3a: lone greedy writers one after the other on the joined cycle, with all drafts right where the
// case needs whole blocks: one reaches its token limit as the last token of a cycle (25 tokens: the prompt end's, then
// blocks of 8), one ends on <|im_end|> and one on <eos> inside a kept run, one is cancelled inside a run, and a long
// chat with the fake drafter's mixed blocks gets a second chat arriving in its middle.
Script joined_chats() {
    Script s;
    s.name = "joined";
    const auto add = [&s](uint64_t id, uint32_t max_tokens, bool ends, bool sure, uint32_t arrive) {
        ChatSpec c;
        c.id         = id;
        c.prompt     = 5u + uint32_t(id % 7u);
        c.max_tokens = max_tokens;
        c.ends       = ends;
        c.sure       = sure;
        c.arrive     = arrive;
        s.chats.push_back(c);
    };
    add(30u, 25u, false, true, 0u);   // the limit as a cycle's last token
    add(31u, 40u, true, true, 20u);   // key 1031: <|im_end|> after 5 tokens, inside the first block
    add(29u, 40u, true, true, 40u);   // key 1029: <eos> after 3 tokens, inside the first block
    add(32u, 200u, false, true, 60u);  // cancelled inside a run
    add(33u, 120u, false, false, 100u);
    add(35u, 30u, false, false, 115u);  // arrives in chat 33's middle
    s.cancel_id    = 32u;
    s.cancel_after = 12u;
    s.tp_checks    = true;
    return s;
}

// Release 8 review: faults inside the engine's joined cycle on the "joined" script. A fused cycle that fails after it
// started on a healthy card ends only its chat with an error (fail_step), the others go on as without the fault; on a
// card that is not healthy it fails the loop (fail_all). A drafter that fails inside the joined cycle takes the
// drafter from that chat, logged and counted in the drafter's lost count; every chat's tokens stay the same.
void joined_faults() {
    const Script s = joined_chats();
    for (const bool healthy : {true, false}) {
        CoreRun run;
        DraftRun d;
        run.engine = run.joined = true;
        run.seats         = kCopySeats;
        run.drafts        = &d;
        run.healthy       = healthy;
        run.fail_cycle_at = 2u;  // chat 30's second cycle (its first was whole)
        const Outcomes got  = run_core(s, run);
        const std::string what = std::string("joined fault, cycle fails, card ") + (healthy ? "healthy" : "not healthy");
        check(run.failed != healthy, what + ": the loop " + (run.failed ? "failed" : "went on"));
        uint32_t errors = 0u;
        for (const ChatSpec& c : s.chats) {
            const auto it = got.find(c.id);
            if (it == got.end() || it->second.end != "error") continue;
            const Outcome want = expected(c);
            ++errors;
            check(it->second.toks.size() <= want.toks.size() &&
                      std::equal(it->second.toks.begin(), it->second.toks.end(), want.toks.begin()),
                  what + ": chat " + std::to_string(c.id) + " sent a token it should not have");
        }
        check(!healthy || errors == 1u, what + ": " + std::to_string(errors) + " chats ended with an error, want 1");
    }
    CoreRun run;
    DraftRun d;
    run.engine = run.joined = true;
    run.seats         = kCopySeats;
    run.drafts        = &d;
    run.fail_draft_at = 1u;  // chat 30's first block, drafted inside its first joined cycle
    judge(s, run_core(s, run), "engine joined, drafter fails");
    check(run.joined_lost == 1u && run.lost >= 1u, "joined fault, drafter fails: lost " + std::to_string(run.lost) +
                                                       ", in a joined cycle " + std::to_string(run.joined_lost));
}

// Release 8 review: short prompt ends packed (short tail on) while every mixed step splits, with and without a second
// scheduler: each step counts its pack once, only a step that read the packed pieces.
void split_tail_cases() {
    Script s = come_and_go(8u);
    s.name   = "split short tails";
    for (size_t i = 0u; i < s.chats.size(); ++i) {  // short prompts, the second four arriving together beside writers
        s.chats[i].prompt = 20u + uint32_t(i) * 7u;
        s.chats[i].arrive = i < 4u ? 0u : 1u;
    }
    for (const bool hooks : {false, true}) {
        CoreRun run;
        run.split_all  = true;
        run.short_tail = true;
        run.no_hooks   = !hooks;
        judge(s, run_core(s, run), hooks ? "split tails, hooks" : "split tails");
        check(run.tail_steps > 0u, s.name + ": no step packed short tails");
    }
    // A second scheduler that hands back the mixed step the card refuses whole: the step reads the pieces as a read
    // step does (the read budget), checked in run_core each time.
    Script long_s = come_and_go(8u);
    long_s.name   = "hook rides";
    CoreRun run;
    run.split_all = true;
    run.ride      = true;
    judge(long_s, run_core(long_s, run), "hook rides");
    check(run.rode > 0u, "hook rides: the hook handed back no mixed step");
}

// Chats that draw on the host beside greedy ones: seeded samples (one with top k and top p), a greedy chat with a
// repetition penalty and a sampled one with it. Both loops draw with the runner's own rule.
Script drawn_chats() {
    Script s = come_and_go(8u);
    s.name   = "drawn chats";
    for (size_t i = 0u; i < s.chats.size(); ++i) {
        ChatSpec& c = s.chats[i];
        c.max_tokens = 12u + uint32_t(i) * 3u;
        if (i % 4u == 1u) {
            c.ends        = false;
            c.temperature = 0.8f;
        }
        if (i == 2u) {
            c.ends = false;
            c.repetition = 1.3f;
        }
        if (i == 3u) {
            c.ends        = false;
            c.temperature = 1.0f;
            c.top_k       = 5;
            c.top_p       = 0.9f;
            c.repetition  = 1.2f;
        }
    }
    // A step with a chat that draws drafts none (the runner's rule); the last greedy chat writes on alone and drafts.
    s.chats.back().ends       = false;
    s.chats.back().max_tokens = 80u;
    return s;
}

// The core loop with the runner's prefix store against the plain core loop: the same tokens, ends and frames; the
// second turns start from the first turns' saved prompts (fewer rows read), pieces stop at the marks and every save
// sees a whole state; a finished chat's done frame carries its checkpoint and evicting it drops one state.
void run_store(const Script& s, bool engine = false) {
    const Outcomes           plain = run_core(s);
    FakeCard::StoreCounts    counts;
    std::vector<std::string> frames;
    CoreRun                  run;
    run.store  = &counts;
    run.engine = engine;
    run.frames = &frames;
    uint64_t first_ck = 0u;
    run.after  = [&](sv::Inbox& inbox, sv::BatchLoop& loop) {
        static const std::regex kCk("\"checkpoint_id\":([0-9]+)");
        for (const std::string& f : frames) {
            std::smatch m;
            if (f.find("\"finish_reason\"") != std::string::npos && std::regex_search(f, m, kCk)) {
                first_ck = std::stoull(m[1]);
                break;
            }
        }
        inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":" + std::to_string(first_ck) + ",\"cmd_seq\":5}");
        (void)loop.tick();
    };
    const Outcomes got = run_core(s, run);
    judge(s, got, engine ? "engine store" : "core store");
    same_stream(s, plain, got);
    const std::string what = s.name + " store: ";
    check(counts.bad_saves == 0u, what + std::to_string(counts.bad_saves) + " saves of a state that was not whole");
    check(counts.restores >= 2u, what + "second turns restored " + std::to_string(counts.restores) + " times");
    for (const ChatSpec& c : s.chats) {
        for (uint32_t m : c.marks) check(counts.saved_at.count(m) == 1u, what + "no save at mark " + std::to_string(m));
    }
    check(first_ck != 0u, what + "no done frame carries a checkpoint");
    const std::string evicted = "{\"event\":\"slot_evicted\",\"checkpoint_id\":" + std::to_string(first_ck) +
                                ",\"evicted\":1,\"cmd_seq\":5}";
    check(std::find(frames.begin(), frames.end(), evicted) != frames.end(), what + "eviction frame missing");
    std::printf("%s store: %llu restores (%llu tokens), %zu save points, rows read %llu\n", s.name.c_str(),
                (unsigned long long)counts.restores, (unsigned long long)counts.restored, counts.saved_at.size(),
                (unsigned long long)counts.rows_read);
}

Script store_turns() {
    Script s = second_turns();
    s.name   = "store turns";
    for (ChatSpec& c : s.chats) {  // marks on the first turns (a second turn starts past them)
        if (c.given.empty() && c.prompt > 700u) c.marks = {256u, c.prompt - 100u};
    }
    return s;
}

// A failed step on a card that is gone (healthy false): every chat in the step and the rest end, the loop stops (the
// runner then exits on a poisoned card).
void lost_card() {
    Script s    = come_and_go(8u);
    s.name      = "lost card";
    s.refuse_id = s.chats[1].id;
    s.refuse_at = 3u;
    s.chats[1].ends       = false;
    s.chats[1].max_tokens = 30u;
    CoreRun run;
    run.healthy       = false;
    const Outcomes got = run_core(s, run);
    check(run.failed, "lost card: the loop went on");
    for (const auto& [id, o] : got) {
        check(!o.end.empty(), "lost card: chat " + std::to_string(id) + " has no end");
    }
    check(got.count(s.refuse_id) == 1u && got.at(s.refuse_id).end == "error", "lost card: the failed chat");
}

// get_levers and pictures through the core Inbox, as the runner's own loop answers them.
void inbox_cases() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
    sv::Inbox                plain(wire, true, false);
    cq::setup_inbox(plain, kVocab, {});
    plain.line("{\"cmd\":\"get_levers\"}");
    check(frames.size() == 1u && frames[0].find("\"levers\"") == std::string::npos, "levers: none without the hook");
    sv::Inbox inbox(wire, true, false);
    cq::setup_inbox(inbox, kVocab, {[] { return std::string("{\"row_sampler\":true}"); }, true});
    inbox.line("{\"cmd\":\"get_levers\"}");
    check(frames.back() == "{\"event\":\"levers\",\"levers\":{\"row_sampler\":true}}", "levers: frame " + frames.back());
    const size_t before = frames.size();
    const std::string pictured = "{\"cmd\":\"enqueue\",\"req_id\":3,\"prompt_ids\":[5,6,7],\"max_tokens\":4,\"images\":[{\"at\":1}]}";
    cs::Request       r3;
    std::string       stage;
    inbox.line(pictured);
    check(frames.size() == before && inbox.try_next(r3, nullptr, nullptr, &stage) && r3.id == 3u && stage == pictured,
          "pictures: the line is the chat's picture stage");
    inbox.line("{\"cmd\":\"enqueue\",\"req_id\":4,\"prompt_ids\":[5,6,7],\"max_tokens\":4,\"images\":[]}");
    inbox.line("{\"cmd\":\"enqueue\",\"req_id\":5,\"prompt_ids\":[5,6,7],\"max_tokens\":4,\"meta\":{\"images\":[1]}}");
    cs::Request r4, r5;
    check(frames.size() == before && inbox.try_next(r4) && r4.id == 4u && inbox.try_next(r5) && r5.id == 5u,
          "pictures: no images or nested ones pass");
}

// The card's mixed call: two writers and a piece that ends its prompt in ONE call, writers first, the outputs where
// the rows want them; a card without the call has no fused step (its stepper runs such a step as separate calls in
// one step, run_core counts it), one with the call and no fit takes every one.
void mixed_cases() {
    struct Row {
        uint32_t slot_id;
        int32_t  position;
        int32_t  token;
        bool     want_logits, want_greedy;
    };
    Script           none;
    FakeCard         card(none);
    cs::PieceCardOps ops   = card.ops();
    size_t           calls = 0u;
    std::string      shape;
    ops.read = [](uint32_t, uint32_t, std::span<const int32_t>, bool, int32_t& next, std::vector<float>*, std::string&) {
        next = 1;
        return true;
    };
    ops.mixed = [&](std::span<const cs::MixedRun> runs, std::vector<int32_t>& next, std::vector<std::vector<float>>& lg,
                    std::string&) {
        ++calls;
        for (const cs::MixedRun& r : runs) shape += (r.write ? "w" : r.last ? "R" : "r") + std::to_string(r.seat);
        next.assign(runs.size(), 77);
        lg.assign(runs.size(), {});
        lg[1] = {1.0f, 2.0f};
        return true;
    };
    cs::PieceCard                   plain(card.ops(), kSeats), mix(ops, kSeats);
    std::vector<std::vector<float>> lg;
    std::vector<int32_t>            gr;
    std::string                     err;
    for (uint32_t seat : {0u, 1u}) (void)mix.step(std::vector<Row>{{seat, 0, 5, false, true}}, lg, gr, err);
    const bool ok = mix.step(std::vector<Row>{{0, 1, 9, false, true}, {1, 1, 9, true, false}, {2, 0, 4, false, false},
                                              {2, 1, 4, false, true}},
                             lg, gr, err);
    check(ok && calls == 1u && shape == "w0w1R2", "mixed: one call, writers first (" + shape + ") " + err);
    check(gr == std::vector<int32_t>{77, -1, -1, 77} && lg[1] == std::vector<float>{1.0f, 2.0f},
          "mixed: outputs where the rows want them");
    check(!mix.reading(2u), "mixed: the piece that ends its prompt ends the read");
    cs::MixedStep m;
    m.seats  = {0u};
    m.pos    = {2u};
    m.pieces = {{3u, 0u, 64u, true}};
    check(!plain.fit(m) && mix.fit(m), "mixed: only a card with the call takes a mixed step whole");
}

// The batched read on the card alone: three seats read whole pieces in one step; the card's fit leaves one out (it
// reads alone), the two kept go in ONE call in step order with their outputs where the rows want them; a piece over
// the read cap, the seat cap, a card without the call or a fit that refuses: seat by seat. The switch's values.
void read_batch_cases() {
    struct Row {
        uint32_t slot_id;
        int32_t  position;
        int32_t  token;
        bool     want_logits, want_greedy;
    };
    Script           none;
    FakeCard         card(none);
    cs::PieceCardOps ops = card.ops();
    size_t           alone = 0u, batches = 0u;
    std::string      shape;
    ops.read = [&](uint32_t seat, uint32_t, std::span<const int32_t>, bool, int32_t& next, std::vector<float>*,
                   std::string&) {
        ++alone;
        shape += "a" + std::to_string(seat);
        next = 3;
        return true;
    };
    ops.read_batch = [&](std::span<const cs::MixedRun> runs, std::vector<int32_t>& next,
                         std::vector<std::vector<float>>& lg, std::string&) {
        ++batches;
        for (const cs::MixedRun& r : runs) shape += (r.last ? "B" : "b") + std::to_string(r.seat);
        next.assign(runs.size(), 55);
        lg.assign(runs.size(), {});
        lg[0] = {4.0f};
        return true;
    };
    ops.read_fit = [](cs::MixedStep& m) {
        for (cs::MixedStep::Piece& p : m.pieces) p.rows = p.seat == 1u ? 0u : p.rows;
        return true;
    };
    ops.max_read_seats = 8u;
    const std::vector<Row> step{{0, 0, 5, true, true}, {1, 0, 6, false, true}, {2, 0, 7, false, false},
                                {2, 1, 7, false, true}};
    std::vector<std::vector<float>> lg;
    std::vector<int32_t>            gr;
    std::string                     err;
    cs::PieceCard                   bat(ops, kSeats);
    check(bat.batches_reads() && bat.step(step, lg, gr, err) && batches == 1u && alone == 1u && shape == "B0B2a1",
          "read batch: the fit's two pieces in one call, the third alone (" + shape + ") " + err);
    check(gr == std::vector<int32_t>{55, 3, -1, 55} && lg[0] == std::vector<float>{4.0f} && !bat.reading(0u) &&
              !bat.reading(2u) && !bat.reading(1u),
          "read batch: outputs where the rows want them, every read ended");
    const auto seat_by_seat = [&](cs::PieceCardOps o, const std::string& what) {
        alone = batches = 0u;
        shape.clear();
        cs::PieceCard c(std::move(o), kSeats);
        check(c.step(step, lg, gr, err) && batches == 0u && alone == 3u, "read batch: " + what + " reads seat by seat (" +
                                                                              shape + ") " + err);
    };
    cs::PieceCardOps off = ops;
    off.read_batch       = nullptr;
    seat_by_seat(off, "a card without the call");
    cs::PieceCardOps one = ops;
    one.max_read_seats   = 1u;
    seat_by_seat(one, "a seat cap of 1");
    cs::PieceCardOps no = ops;
    no.read_fit         = [](cs::MixedStep&) { return false; };
    seat_by_seat(no, "a fit that refuses");
    cs::PieceCardOps cap = ops;
    cap.max_batch_rows   = 2u;  // seat 0 (1 row) fits, seat 2 (2 rows) not: one piece left, no batch
    seat_by_seat(cap, "a row cap for one piece");
    check(cq::read_batch_switch(nullptr) == 1 && cq::read_batch_switch("") == 1 && cq::read_batch_switch("0") == 0 &&
              cq::read_batch_switch("1") == 1 && cq::read_batch_switch("on") == -1,
          "read batch: switch unset, empty, 1 on, 0 off, anything else refused");
}

// The read and write rule's setting for Qwen4 (BANZ_CORE_RW_ORDER): mixed (unset, off) gives no order, apart (on)
// the core order with its k, a misspelt value a reason.
// coreserve11: two chats read their prompts on the engine card, then one plain step of both takes their drafters (no
// taps). With BANZ_QWEN4_DF2_REARM=1 a chat that writes alone gets its drafter back (the own loop's rearm before a lone
// cycle, banz_qwen4_runner.cpp on_decode_batch) and drafts in step; never with the switch off, never in a step of two
// writers; a failed draft call takes the drafter for good (own loop: draft_failed); a seat reset drops a pending loss.
void rearm_engine(bool on) {
    const Script   s = come_and_go(2u);
    FakeCard       card(s);
    FakeEngine     eng(card, kCopySeats);
    eng.levers.mixed_prefill_decode = false;
    cq::EngineCard<FakeEngine> ec(eng, kVocab, cq::Drafter::kDf2);
    ec.set_rearm(on);
    cs::PieceCardOps            ops = ec.card_ops(0u);
    const std::string           tag = on ? "rearm on: " : "rearm off: ";
    const std::vector<uint32_t> both{0u, 1u};
    std::vector<uint32_t>       at(2u);
    std::vector<int32_t>        tok(2u), next;
    std::string                 err;
    for (uint32_t seat : both) {
        const std::vector<int32_t> p = prompt_of(s.chats[seat]);
        cs::Request                r;
        r.id         = s.chats[seat].id;
        r.prompt_ids = p;
        check(ec.seat_chat(seat, r, "", err) && ops.reset(seat, err) && ops.read(seat, 0u, p, true, tok[seat], nullptr, err), tag + "read: " + err);
        at[seat] = uint32_t(p.size());
    }
    check(ops.write(tok, at, both, next, err), tag + "plain step: " + err);
    cq::Df2Drafts drafter(ec.df2_ops(), cq::Df2Rule{8u, 4u, 8u, 4096u, kMaxPositions, true});
    const auto    ask = [&](const std::vector<uint32_t>& seats) {
        sv::DepthAsk a;
        for (uint32_t seat : seats) {
            a.slots.push_back(seat);
            a.chats.push_back(s.chats[seat].id);
            a.positions.push_back(int32_t(at[seat] + 1u));
            a.rooms.push_back(100u);
            a.greedy.push_back(1u);
        }
        return a;
    };
    std::vector<uint32_t> d;
    drafter.plan_depths(ask(both), d);
    check(d == std::vector<uint32_t>(2u, 0u) && eng.rearms == 0u, tag + "two writers after a plain step drafted");
    drafter.plan_depths(ask({0u}), d);
    check(d == std::vector<uint32_t>{on ? 7u : 0u} && eng.rearms == (on ? 1u : 0u) && eng.bad_rearms == 0u,
          tag + "a lone writer after a plain step: depth " + std::to_string(d.empty() ? 0u : d[0]) + ", rearms " +
              std::to_string(eng.rearms));
    check(ec.rearm().back() == eng.rearms && ec.rearm().due(1u, 1u) == on, tag + "seat 1's loss");
    if (on) {
        std::vector<int32_t> out;
        check(drafter.draft(0u, int32_t(at[0] + 1u), next[0], 7u, out, err) && out.size() == 7u && eng.bad_drafts == 0u,
              tag + "the given back drafter drafts in step: " + err);
        eng.fail_draft_at = eng.draft_calls + 1u;
        check(!drafter.draft(0u, int32_t(at[0] + 1u), next[0], 7u, out, err) || out.empty(), tag + "failed draft");
        check(!ec.rearm().due(0u, 1u), tag + "a failed draft call armed a rearm");
    }
    check(ops.reset(1u, err) && !ec.rearm().due(1u, 1u), tag + "a reset seat keeps its old loss");
}

void rearm_cases() {
    cs::DraftRearm rule(true);
    check(!rule.due(0u, 1u), "rearm: nothing lost, nothing due");
    rule.lost(0u, 40u);
    rule.lost(0u, 48u);
    check(rule.due(0u, 1u) && !rule.due(0u, 2u), "rearm: a lost seat is due when it writes alone only");
    check(rule.take(0u) == std::optional<uint32_t>(40u) && !rule.due(0u, 1u), "rearm: the first lost row, taken once");
    rule.lost(3u, 7u);
    rule.forget(3u);
    check(!rule.due(3u, 1u) && !rule.take(3u), "rearm: a reset seat forgets its loss");
    cs::DraftRearm off(false);
    off.lost(0u, 5u);
    check(!off.due(0u, 1u), "rearm: off, never due");
    rule.note(true);
    rule.note(false);
    check(rule.back() == 1u && rule.failed() == 1u, "rearm: counts");
    for (const bool on : {false, true}) rearm_engine(on);
}

void order_cases() {
    const auto with = [](const char* v, const char* k, std::string& err) {
        v ? setenv("BANZ_CORE_RW_ORDER", v, 1) : unsetenv("BANZ_CORE_RW_ORDER");
        k ? setenv("BANZ_CORE_RW_ORDER_K", k, 1) : unsetenv("BANZ_CORE_RW_ORDER_K");
        err.clear();
        return banz::core::serve::rw_hook::make_hook(false, err);
    };
    std::string err;
    check(with(nullptr, nullptr, err) == nullptr && err.empty(), "order: unset is mixed");
    check(with("mixed", nullptr, err) == nullptr && err.empty(), "order: mixed");
    const auto apart = with("apart", "1", err);
    check(apart != nullptr && err.empty() && apart->order().rule().k_fixed == 1u, "order: apart, 1");
    check(with("sideways", nullptr, err) == nullptr && !err.empty(), "order: a misspelt setting refused");
    (void)with(nullptr, nullptr, err);
}

// The parts on their own: the switch's values, the facts against the tracker, the card's row rules.
void unit_cases() {
    check(cq::loop_refused(nullptr).empty() && cq::loop_refused("").empty() && cq::loop_refused("1").empty(), "the core loop taken");
    check(!cq::loop_refused("0").empty() && !cq::loop_refused("on").empty(), "any other loop refused");
    const cs::ModelFacts f = cq::facts();
    check(f.is_end(q3::kQwen4ImEndTokId) && f.is_end(q3::kQwen4PleEosTokId) && !f.is_end(1) &&
              f.token_frame_before_done,
          "facts: end tokens");
    q3::ThinkStateTracker t;
    bool                  st = f.thinking_after({5, q3::kQwen4ThinkOpenTokId, 7});
    t.seed_from_prompt({5, q3::kQwen4ThinkOpenTokId, 7});
    check(st == t.in_think && st, "facts: thinking from the prompt");
    for (int32_t tok : {11, q3::kQwen4ThinkCloseTokId, 12, q3::kQwen4ThinkOpenTokId, 13, kEnd}) {
        check(f.step_thinking(tok, st) == t.step(tok) && st == t.in_think, "facts: thinking rule");
    }
    struct Row {
        uint32_t slot_id;
        int32_t  position;
        int32_t  token;
        bool     want_logits, want_greedy;
    };
    Script   none;
    FakeCard card(none);
    cs::PieceCard pc(card.ops(), kSeats);
    std::vector<std::vector<float>> lg;
    std::vector<int32_t>            gr;
    std::string                     err;
    check(!pc.step(std::vector<Row>{{0, 0, 1, false, false}, {1, 0, 2, false, false}, {0, 1, 3, false, false}}, lg, gr,
                   err),
          "card: rows of a seat apart refused");
    check(!pc.step(std::vector<Row>{{2, 0, 1, false, false}, {2, 2, 3, false, false}}, lg, gr, err),
          "card: rows out of order refused");
    mixed_cases();
    order_cases();
}

// The release 7 review: a row the card hands with an FP8 head's logit scale (not 1) is drawn as the own loop draws
// it, the raw BF16 row and the scale to the host sampler, one rounding. Through the engine adapter and the stepper on
// FakeEngine with the FP8 head: the row is the raw BF16 row, the stepper names its scale, and the core draw equals
// host_sample_bf16_logits(raw row, ..., scale) bit for bit (token, probability, log probability) over 64 steps of a
// seeded chat with top p and a repetition penalty; the row times the scale drawn with scale 1 differs (the double
// round the test must see).
void scale_cases() {
    Script s;
    s.name = "scale";
    s.chats.push_back(ChatSpec{10u, 3u, 8u, false, 0u});
    FakeCard   card(s);
    FakeEngine eng(card, kSeats);
    eng.fp8_head                 = true;
    eng.last_decode_lm_scales_B  = 1u;
    eng.last_decode_lm_scales[0] = 0.37f;
    cq::EngineCard<FakeEngine> ec(eng, kVocab, cq::Drafter::kNone);
    cq::CardStepper st(ec.card_ops(384u), kSeats, [] { return uint64_t(1) << 30; }, [] { return true; });
    const std::vector<int32_t> prompt = prompt_of(s.chats[0]);
    std::vector<sv::BatchRow>  rows;
    for (uint32_t i = 0u; i < 3u; ++i) rows.push_back(sv::BatchRow{0u, int32_t(i), prompt[i], false, i == 2u});
    std::vector<std::vector<float>> lg;
    std::vector<int32_t>            gr;
    std::string                     err;
    const bool read = st.reset_slot(0u, err) && st.step_batch_greedy(rows, 0u, false, lg, gr, err);
    check(read && st.logit_scale(2u) == 1.0f, "scale: a prompt end row has scale 1 " + err);
    if (!read) return;
    const int32_t tok   = gr[2];
    const bool    wrote = st.step_batch_greedy({sv::BatchRow{0u, 3, tok, true, false}}, 0u, false, lg, gr, err);
    const float   sc    = st.logit_scale(0u);
    check(wrote && sc == 0.37f && !lg.empty(), "scale: the stepper names the row's scale " + err);
    if (!wrote || lg.empty()) return;
    std::vector<uint16_t> raw(lg[0].size());
    std::vector<float>    back(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) {
        raw[i]              = to_bf16(lg[0][i]);
        const uint32_t bits = uint32_t(raw[i]) << 16u;
        std::memcpy(&back[i], &bits, sizeof(float));
    }
    check(back == lg[0], "scale: the card's row is the raw BF16 row");
    cs::Request req;
    req.sampling.temperature        = 0.9f;
    req.sampling.top_p              = 0.85f;
    req.sampling.repetition_penalty = 1.1f;
    req.sampling.seed               = 7u;
    req.sampling.has_seed           = true;
    req.sampling.seed_explicit      = true;
    std::vector<int32_t> held = prompt;
    held.push_back(tok);
    std::vector<int32_t> counts(raw.size(), 0);
    for (const int32_t t : held) {
        if (t >= 0 && size_t(t) < counts.size()) ++counts[size_t(t)];
    }
    std::vector<float> scaled(lg[0]);
    for (float& v : scaled) v *= sc;
    bool same = true, old_differs = false;
    for (uint64_t step = 0u; step < 64u; ++step) {
        const auto own = banz::rows::host_sample_bf16_logits(raw.data(), uint32_t(raw.size()),
                                                             cs::row_settings(req.sampling), &counts, nullptr, step, sc);
        const cs::Drawn core = cq::facts().draw(req, lg[0], held, step, sc);
        const cs::Drawn old  = cq::facts().draw(req, scaled, held, step, 1.0f);
        same        = same && core.token == own.tok && core.prob == own.prob && core.logprob == own.logprob;
        old_differs = old_differs || old.prob != own.prob || old.token != own.tok;
    }
    check(same, "scale: the core draw equals the own loop's draw bit for bit");
    check(old_differs, "scale: the row times the scale drawn with scale 1 differs (the test sees the double round)");
}

// One fused step through the engine adapter and the stepper: chat 10 (a 1 token prompt) writes its first row with
// its logits beside chat 11's first piece of 8 rows. `hist`: chat 10's tokens before the row's output.
bool fused_writer_step(FakeEngine& eng, std::vector<std::vector<float>>& lg, float& scale, std::vector<int32_t>& hist,
                       std::string& err) {
    const Script s = come_and_go(2u);
    eng.prompt_end = [](uint32_t, uint32_t) { return false; };
    cq::EngineCard<FakeEngine> ec(eng, kVocab, cq::Drafter::kNone);
    cq::CardStepper st(ec.card_ops(384u), kSeats, [] { return uint64_t(1) << 30; }, [] { return true; });
    const std::vector<int32_t> p0 = prompt_of(s.chats[0]), p1 = prompt_of(s.chats[1]);
    std::vector<int32_t>       gr;
    if (!st.reset_slot(0u, err) || !st.reset_slot(1u, err) ||
        !st.step_batch_greedy({sv::BatchRow{0u, 0, p0[0], false, true}}, 0u, false, lg, gr, err)) {
        return false;
    }
    hist = p0;
    hist.push_back(gr[0]);
    std::vector<sv::BatchRow> rows{sv::BatchRow{0u, int32_t(p0.size()), gr[0], true, false}};
    for (int32_t i = 0; i < 8; ++i) rows.push_back(sv::BatchRow{1u, i, p1[size_t(i)], false, false});
    const bool ok = st.step_batch_greedy(rows, 0u, false, lg, gr, err);
    scale         = st.logit_scale(0u);
    return ok;
}

// Release 7 review: (1) a fused step whose card hands fewer logit rows than its runs want fails with the step and
// both counts named (no empty row drawn as if it had no finite value); (2) a writer drawn in a fused step with the
// FP8 head's scale gets the row the engine already scaled, rounded once to BF16, and scale 1 (the own fused step).
void fused_row_cases() {
    const Script                    s = come_and_go(2u);
    std::vector<std::vector<float>> lg;
    std::vector<int32_t>            hist;
    std::string                     err;
    float                           scale = 0.0f;
    FakeCard   short_card(s);
    FakeEngine short_eng(short_card, kSeats);
    short_eng.logit_rows_back = 0u;
    const bool ran = fused_writer_step(short_eng, lg, scale, hist, err);
    const bool named = err.find("mixed step of 2 runs) returned 0 of 2 logit rows") != std::string::npos;
    check(!ran && short_eng.fused == 1u && named, "fused: a short logit answer fails the step with both counts (" + err +
                                                      ")");
    FakeCard   card(s);
    FakeEngine eng(card, kSeats);
    eng.fp8_head     = true;
    eng.f8_row_scale = 0.37f;
    err.clear();
    const bool ok = fused_writer_step(eng, lg, scale, hist, err);
    check(ok && eng.fused == 1u && scale == 1.0f && lg.size() == 9u && lg[0].size() == kVocab,
          "fused: a scaled fused row comes with scale 1 " + err);
    if (!ok || lg.empty() || lg[0].size() != kVocab) return;
    const std::vector<float> raw = row_logits(hist);
    bool                     same = true;
    for (size_t k = 0u; k < kVocab && same; ++k) {
        const uint32_t bits = uint32_t(to_bf16(raw[k] * 0.37f)) << 16u;
        float          v    = 0.0f;
        std::memcpy(&v, &bits, sizeof(float));
        same = lg[0][k] == v;
    }
    check(same, "fused: the row is the engine's scaled row, rounded once to BF16");
}

// The drawn chats with the FP8 head's scale on every one row write: tokens and frames equal to the own loop's.
Script scaled_chats() {
    Script s      = drawn_chats();
    s.name        = "scaled drawn chats";
    s.logit_scale = 0.37f;
    return s;
}

// The think guard on the model's own facts: a lone greedy chat whose prompt opens its thinking, and one that comes in its
// middle and does not think. With the cap, the first says 40 tokens, the closing token, then what the fake says after
// them; plain, with drafts, on the joined cycle and through the engine's own. The second's reply does not move.
void think_cases() {
    Script   s;
    ChatSpec thinks, other;
    s.name            = "think guard";
    thinks.id         = 70u;
    thinks.given      = {key_of(70u), 12, 13, q3::kQwen4ThinkOpenTokId};
    thinks.prompt     = 4u;
    thinks.max_tokens = 150u;
    thinks.sure       = true;
    other.id          = 72u;
    other.prompt      = 9u;
    other.max_tokens  = 30u;
    other.arrive      = 14u;
    s.chats           = {thinks, other};
    std::vector<int32_t> hist = thinks.given, want;
    while (want.size() < thinks.max_tokens) {
        want.push_back(want.size() == 40u ? q3::kQwen4ThinkCloseTokId : next_token(hist, 4u, false));
        hist.push_back(want.back());
    }
    setenv("BANZ_CORE_THINK_CAP", "40", 1);
    setenv("BANZ_CORE_THINK_LOOP", "6:16", 1);
    struct Arm { const char* name; bool drafts, joined, engine; };
    for (const Arm& a : {Arm{"plain", false, false, false}, Arm{"drafts", true, false, false}, Arm{"joined", true, true, false},
                         Arm{"engine drafts", true, false, true}, Arm{"engine joined", true, true, true}}) {
        DraftRun d;
        CoreRun  run;
        run.seats          = kCopySeats;
        run.drafts         = a.drafts ? &d : nullptr;
        run.joined         = a.joined;
        run.engine         = a.engine;
        const Outcomes got = run_core(s, run);
        const std::string what = s.name + " " + a.name + ": ";
        check(got.at(70u).toks == want && got.at(70u).end == "length", what + "40 thinking tokens, the close, the model's answer to both");
        check(got.at(72u).toks == expected(other).toks, what + "the other chat's reply moved");
        check(!a.drafts || (d.loop.accepted > 0u && d.card.wrong_kept == 0u), what + "no drafts kept, or a kept row is wrong");
        check(!a.joined || (a.engine ? run.fused_cycles : d.card.joined) > 0u, what + "no joined cycle ran");
    }
    unsetenv("BANZ_CORE_THINK_CAP");
    unsetenv("BANZ_CORE_THINK_LOOP");
}

}  // namespace

int main() {
    setenv("BANZ_MIXED_KEEP_DF2", "1", 1);  // live (qwen4_nodea_runner_wrap.sh)
    think_cases();
    unit_cases();
    read_batch_cases();
    rearm_cases();
    rule_cases();
    inbox_cases();
    run_script(drawn_chats());
    scale_cases();
    fused_row_cases();
    run_script(scaled_chats());
    {  // Release 7 review: the scaled drawn chats with the fused step on, through the engine (rows scaled there)
        const Script scaled = scaled_chats();
        CoreRun      run;
        run.engine       = true;
        run.mixed_scaled = true;
        judge(scaled, run_core(scaled, run), "engine fused scaled");
        check(run.fused_logits > 0u, "fused scaled: no fused step handed a drawn writer's row");
    }
    run_store(store_turns());
    run_store(store_turns(), true);
    lost_card();
    run_script(second_turns());
    for (uint32_t n : {1u, 2u}) {
        Script longer = come_and_go(n);
        longer.name   = std::to_string(n) + " long";
        for (ChatSpec& c : longer.chats) {
            c.max_tokens = 300u;
            c.ends       = false;
        }
        longer.tp_checks = true;
        run_script(longer);
    }
    for (uint32_t n : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) run_script(come_and_go(n));
    for (uint32_t n : {2u, 4u, 8u, 12u, 16u, 24u}) run_script(together(n));
    Script cancel = come_and_go(8u);
    cancel.name   = "cancel";
    cancel.chats[2].ends       = false;
    cancel.chats[2].max_tokens = 400u;
    cancel.cancel_id           = cancel.chats[2].id;
    cancel.cancel_after        = 10u;
    run_script(cancel);
    Script refuse    = come_and_go(8u);
    refuse.name      = "refused step";
    refuse.refuse_id = refuse.chats[1].id;
    refuse.refuse_at = 3u;
    refuse.chats[1].ends       = false;
    refuse.chats[1].max_tokens = 30u;
    run_script(refuse);
    // A greedy chat and a drawn chat whose rows have no finite value from their 4th token: only they end (error),
    // every other chat runs to its end and the loop goes on, in both loops and with drafts.
    Script broken = come_and_go(8u);
    broken.name   = "non-finite";
    for (size_t i : {1u, 2u}) {
        broken.chats[i].ends       = false;
        broken.chats[i].max_tokens = 30u;
        broken.nan_ids.push_back(broken.chats[i].id);
    }
    broken.chats[2].temperature = 0.8f;
    broken.nan_at               = 4u;
    run_script(broken);
    // Slice 2: a drawn chat that drafts meets a row with no finite value inside a verify (its 24th token): the tokens
    // its draws kept before that row go out, then only it ends with an error, as on the own loop.
    Script broken_drawn = come_and_go(2u);
    broken_drawn.name   = "non-finite drawn verify";
    broken_drawn.chats[1].ends        = false;
    broken_drawn.chats[1].max_tokens  = 60u;
    broken_drawn.chats[1].temperature = 0.9f;
    broken_drawn.nan_ids.push_back(broken_drawn.chats[1].id);
    broken_drawn.nan_at = 24u;
    run_script(broken_drawn);
    Script full = come_and_go(4u);
    full.name   = "full length";
    full.chats[0].prompt     = kMaxPositions - 96u;
    full.chats[0].max_tokens = 96u;
    full.chats[0].ends       = false;
    full.chats[1].prompt     = kMaxPositions;
    full.chats[1].max_tokens = 8u;
    full.tp_checks           = true;
    run_script(full);
    run_script(joined_chats());
    joined_faults();
    tp_faults();
    check(g_tp_batches > 0u && g_tp_one_row > 0u && g_tp_pieces > 0u, "tp: " + std::to_string(g_tp_batches) + " batched checks, " +
                                                      std::to_string(g_tp_one_row) + " one row writes that kept rings");
    std::printf("tp: batched checks %llu, one row writes %llu, checks of chats that ended inside %llu\n",
                (unsigned long long)g_tp_batches, (unsigned long long)g_tp_one_row, (unsigned long long)g_tp_filled);
    split_tail_cases();
    check(g_joined > 0u && g_joined_end_inside > 0u && g_joined_at_limit > 0u && g_joined_declines > 0u,
          "joined: " + std::to_string(g_joined) + " cycles, end token inside a run " +
              std::to_string(g_joined_end_inside) + ", limit as a cycle's last token " +
              std::to_string(g_joined_at_limit) + ", declined fused cycles " + std::to_string(g_joined_declines));
    check(g_engine_drawn > 0u, "drawn: no chat that draws verified a draft through the engine adapter");
    check(g_fused > 0u && g_fused_taps > 0u, "mixed: " + std::to_string(g_fused) + " fused steps, " +
                                                 std::to_string(g_fused_taps) + " writer rows kept their taps");
    std::printf("fused steps %llu, writer rows that kept their taps %llu\n", (unsigned long long)g_fused,
                (unsigned long long)g_fused_taps);
    check(g_rb_fused > g_plain_fused && g_rb_reads < g_plain_reads,
          "read batch: over every script " + std::to_string(g_rb_fused) + " batched calls and " +
              std::to_string(g_rb_reads) + " lone pieces, plain " + std::to_string(g_plain_fused) + " and " +
              std::to_string(g_plain_reads));
    std::printf("read batch: batched calls %llu (plain %llu), lone pieces %llu (plain %llu)\n",
                (unsigned long long)g_rb_fused, (unsigned long long)g_plain_fused, (unsigned long long)g_rb_reads,
                (unsigned long long)g_plain_reads);
    check(g_rb_calls > 0u, "read batch: the card's counter saw no batched read");
    check(g_rearms > 0u && g_rearm_lanes > g_norearm_lanes,
          "rearm: over every script " + std::to_string(g_rearms) + " drafters back, verifies " +
              std::to_string(g_rearm_lanes) + " against " + std::to_string(g_norearm_lanes) + " without");
    std::printf("rearm: drafters back %llu, verifies %llu (without the rearm %llu)\n", (unsigned long long)g_rearms,
                (unsigned long long)g_rearm_lanes, (unsigned long long)g_norearm_lanes);
    std::printf("%s test_qwen4_core_serve_loop: %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
