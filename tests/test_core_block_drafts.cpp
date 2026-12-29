// SPDX-License-Identifier: Apache-2.0
// The host's side of a block drafter (banz/core/session/block_drafts.hpp) on a made up model: a block of 3 rows, tap
// rows of 4 values, 24 words on 2 ranks, commit launches of 4 rows, draft launches of 6. Its books are plain maps, its
// cards write down every launch; what the drafter sends and picks is held against a plain reckoning.
#include "banz/core/session/block_drafts.hpp"

#include <cmath>
#include <cstdlib>
#include <map>
#include <set>

namespace banz::core {
inline const LogitsReadSwitches& logits_read_switches() noexcept {
    static const LogitsReadSwitches names{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return names;
}
}  // namespace banz::core

namespace cs = banz::core::session;
namespace cd = banz::core::drafts;
namespace sv = banz::core::serve;

namespace {

int g_checks = 0, g_failed = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_failed, std::printf("FAIL %s\n", what);
}

constexpr uint32_t kVocab = 24u, kRanks = 2u, kTap = 4u, kWindow = 5u, kRank = 2u;

struct Taps {
    std::map<int32_t, std::vector<uint16_t>> at;
    uint32_t        width() const noexcept { return kTap; }
    const uint16_t* row(int32_t p) const { const auto i = at.find(p); return i == at.end() ? nullptr : i->second.data(); }
    void            put(int32_t p, std::span<const uint16_t> v) { at[p].assign(v.begin(), v.end()); }
    void            truncate_from(int32_t p) { at.erase(at.lower_bound(p), at.end()); }
    bool            gather(int32_t first, uint32_t n, std::vector<uint16_t>& out) const {
        out.clear();
        for (int32_t p = first; p < first + int32_t(n); ++p) {
            if (row(p) == nullptr) return (out.clear(), false);
            out.insert(out.end(), row(p), row(p) + kTap);
        }
        return true;
    }
};

struct Ring {
    std::set<int32_t> held;
    bool              refuse = false;
    void committed(int32_t p, uint32_t n) { while (n-- > 0u) held.insert(p++); }
    void drafted(int32_t p, uint32_t n) { while (n-- > 0u) held.erase(p++); }
    bool draft_lists(int32_t p, uint32_t rows, uint32_t width, std::vector<int32_t>& meta, std::vector<int32_t>& list, std::string* why) const {
        if (refuse) return (*why = "toy list", false);
        meta.assign(rows, p);
        list.assign(size_t(rows) * width, -1);
        return true;
    }
};

struct Chat {
    Taps                  taps;
    Ring                  ring;
    std::vector<uint32_t> cut;  // kept, drafted of every take back
    std::vector<std::pair<int32_t, uint32_t>> owed(int32_t end, uint32_t most) const {
        std::vector<std::pair<int32_t, uint32_t>> runs;
        for (int32_t p = std::max(0, end - int32_t(kWindow)); p < end; ++p) {
            if (ring.held.count(p) != 0u || taps.row(p) == nullptr) continue;
            if (!runs.empty() && runs.back().first + int32_t(runs.back().second) == p && runs.back().second < most) ++runs.back().second;
            else runs.emplace_back(p, 1u);
        }
        return runs;
    }
    bool take_back(uint32_t p, uint32_t kept, uint32_t drafted, std::string& why) {
        if (p == 77u) return (why = "toy cut", false);
        cut.insert(cut.end(), {kept, drafted});
        for (uint32_t j = kept; j < drafted; ++j) ring.held.erase(int32_t(p + j));
        return true;
    }
};

float logit(uint32_t slot, int32_t pos, uint32_t word) { return std::sin(float(slot * 31u + uint32_t(pos) * 7u + word * 13u + 1u)) * 4.0f; }

struct Cards {
    std::vector<Chat>             chats = std::vector<Chat>(5u);
    std::vector<std::string>      sent;  // every launch as text
    std::vector<uint32_t>         gone;
    cs::DraftParts                top = cs::DraftParts(kRanks);
    std::string                   fail;  // the launch that fails
    bool                          posted = false;

    Chat* chat(uint32_t s) { return s < chats.size() ? &chats[s] : nullptr; }
    bool  send(const std::string& name, const std::string& what, std::string& err) {
        sent.push_back(name + what);
        return name != fail || (err = "toy card", false);
    }
    static std::string rows(uint32_t s, int32_t p, uint32_t n) { return " " + std::to_string(s) + ":" + std::to_string(p) + "+" + std::to_string(n); }
    bool commit_chat(uint32_t s, int32_t p, uint32_t n, const uint16_t*, std::string& err) { return send("commit", rows(s, p, n), err); }
    bool post_commit(uint32_t s, int32_t p, uint32_t n, const uint16_t*, std::string& err) { return posted = true, send("post", rows(s, p, n), err); }
    bool finish_posted(std::string& err) { return posted = false, send("finish", "", err); }
    bool commit_chats(const std::vector<cs::CommitRow>& r, std::string& err) {
        std::string t;
        for (const cs::CommitRow& c : r) t += rows(c.slot, c.position, 1u);
        return send("commits", t, err);
    }
    bool draft_chat(uint32_t s, int32_t p, int32_t a, const std::vector<int32_t>& meta, const std::vector<int32_t>&, uint32_t k, std::string& err) {
        fill({{s, p, a, uint32_t(meta.size())}}, k);
        return send("draft", rows(s, p, uint32_t(meta.size())), err);
    }
    bool draft_chats(const std::vector<cs::DraftItem>& items, const std::vector<int32_t>& meta, const std::vector<int32_t>&, uint32_t k, std::string& err) {
        std::string t;
        size_t      n = 0u;
        for (const cs::DraftItem& i : items) t += rows(i.slot, i.position, i.depth), n += i.depth;
        check(meta.size() == n, "a launch's meta has a row for every draft row");
        fill(items, k);
        return send("drafts", t, err);
    }
    // Every rank's best k words of each row, its own ids.
    void fill(const std::vector<cs::DraftItem>& items, uint32_t k) {
        for (uint32_t r = 0u; r < kRanks; ++r) {
            const uint32_t n = kVocab / kRanks;
            top[r] = {}, top[r].shard_elems = n, top[r].k = k;
            for (const cs::DraftItem& i : items) for (uint32_t j = 0u; j < i.depth; ++j) {
                std::vector<cs::DraftCand> c(n);
                for (uint32_t w = 0u; w < n; ++w) c[w] = {logit(i.slot, i.position + int32_t(j), r * n + w), int32_t(w)};
                std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.val > b.val; });
                c.resize(k, {0.0f, -1});
                top[r].rows.insert(top[r].rows.end(), c.begin(), c.end());
                ++top[r].num_rows;
            }
        }
    }
    const cs::DraftParts& tops() const { return top; }
    void     ask_walk(bool, uint32_t) {}
    void     walk_tables(std::shared_ptr<const cd::Fp8Pairs>) {}
    void     kept(const std::vector<sv::CommitReq>&) {}
    void     settled(uint32_t, int32_t, uint32_t) {}
    void     dropped(uint32_t s) { gone.push_back(s); }
    uint32_t vocab() const { return kVocab; }
};

struct Tables {
    std::vector<float>     embed = std::vector<float>(kVocab * kRank), head = std::vector<float>(kVocab * kRank);
    banz::spec::PairTables pairs() const noexcept { return {embed.data(), head.data(), kRank, kVocab}; }
};
Tables made() {
    Tables t;
    for (size_t i = 0u; i < t.embed.size(); ++i) t.embed[i] = std::cos(float(i * 5u)), t.head[i] = std::sin(float(i * 3u + 2u));
    return t;
}

struct Bench {
    Cards                                cards;
    cd::PairMaxEarly                     early;
    std::unique_ptr<cs::BlockDrafts<Cards, Tables>> d;
    std::string                          err;
    explicit Bench(bool early_commit = false, int32_t end_token = -1) {
        cs::BlockDraftFacts f{{"toy drafter", 3u, 9, kTap, kWindow, 16u, 8u}};
        f.commit_rows = 4u, f.draft_rows = 6u, f.chats = 3u, f.positions = 100u, f.end_token = end_token, f.early_commit = early_commit;
        d = std::make_unique<cs::BlockDrafts<Cards, Tables>>(cards, f, cd::WalkPolicy{}, made(), early);
    }
    void log(uint32_t s, int32_t from, int32_t to) {
        for (int32_t p = from; p < to; ++p) cards.chats[s].taps.put(p, std::vector<uint16_t>(kTap, uint16_t(p + 1)));
    }
    std::vector<std::string> take() { return std::exchange(cards.sent, {}); }
};

// The greedy chain by hand: every step the word with the largest logit plus pair term.
std::vector<int32_t> plain(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth) {
    const Tables         t = made();
    std::vector<int32_t> out;
    for (uint32_t j = 0u; j < depth; ++j) {
        int32_t best = -1;
        float   top  = 0.0f;
        for (uint32_t w = 0u; w < kVocab; ++w) {
            float v = logit(slot, p + int32_t(j), w);
            for (uint32_t i = 0u; i < kRank; ++i) v += t.embed[uint32_t(anchor) * kRank + i] * t.head[w * kRank + i];
            if (best < 0 || v > top) best = int32_t(w), top = v;
        }
        out.push_back(anchor = best);
    }
    return out;
}

sv::DraftReq ask(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth) {
    sv::DraftReq r;
    r.slot = slot, r.p = p, r.anchor = anchor, r.depth = depth;
    return r;
}
sv::CommitReq keep(uint32_t slot, int32_t p, uint32_t kept) {
    sv::CommitReq r;
    r.slot = slot, r.p = p, r.kept = kept;
    return r;
}
using Lines = std::vector<std::string>;

void one_chat() {
    Bench                b;
    std::vector<int32_t> out;
    b.log(1u, 0, 7);
    check(b.d->draft(1u, 7, 5, 3u, out, b.err), "a draft runs");
    check(b.take() == Lines{"commit 1:2+4", "commit 1:6+1", "draft 1:7+3"}, "the window's owed rows go first, a launch 4 rows at most");
    check(out == plain(1u, 7, 5, 3u), "the drafts are the plain walk's");
    b.log(1u, 7, 10);
    check(b.d->commit(1u, 7, 2u, b.err) && b.take().empty(), "a commit sends nothing");
    check(b.cards.chats[1].cut == std::vector<uint32_t>{2u, 3u} && b.cards.chats[1].taps.row(9) == nullptr, "the refused rows leave the books");
    check(b.d->draft(1u, 9, 4, 2u, out, b.err) && out == plain(1u, 9, 4, 2u), "a shallower draft");
    check(b.take() == Lines{"commit 1:7+2", "draft 1:9+3"}, "only the kept rows are owed");
}

void refusals() {
    Bench                b;
    std::vector<int32_t> out{1};
    check(b.d->draft(9u, 1, 1, 3u, out, b.err) && out.empty() && b.take().empty(), "a chat without books drafts nothing");
    check(b.d->draft(0u, 98, 1, 3u, out, b.err) && b.take().empty(), "no block past the room");
    check(b.d->draft(0u, 97, 1, 3u, out, b.err) && b.take().size() == 1u, "a block that just fits runs");
    b.cards.chats[0].ring.refuse = true;
    check(b.d->draft(0u, 1, 1, 3u, out, b.err) && out.empty() && b.take().empty(), "a bad list drafts nothing");
    check(b.d->commit_batch({keep(0u, 77, 1u), keep(9u, 1, 1u), keep(1u, 1, 0u)}, b.err), "refused commits are no failure");
    check(b.cards.gone == std::vector<uint32_t>{0u, 9u, 1u}, "every refused commit is dropped by the cards");
    b.cards.fail = "draft";
    check(!b.d->draft(1u, 1, 1, 3u, out, b.err) && b.err == "toy card", "a failed draft launch is told");
    b.log(1u, 0, 2);
    b.cards.fail = "commit";
    check(!b.d->draft(1u, 2, 1, 3u, out, b.err) && b.err == "toy drafter commit of slot 1 at 0: toy card", "a failed commit names its chat");
}

void many_chats() {
    Bench                     b;
    std::vector<sv::DraftOut> outs;
    for (uint32_t s = 0u; s < 5u; ++s) b.log(s, 0, 3);
    std::vector<sv::DraftReq> q{ask(0u, 3, 1, 3u), ask(1u, 3, 2, 2u), ask(2u, 3, 3, 2u), ask(3u, 3, 4, 0u), ask(4u, 3, 5, 1u)};
    check(b.d->draft_batch(q, outs, b.err), "a batch runs");
    const Lines got = b.take();
    check(got == Lines{"commits 0:0+1 0:1+1 0:2+1 1:0+1", "commits 1:1+1 1:2+1 2:0+1 2:1+1", "commits 2:2+1 4:0+1 4:1+1 4:2+1",
                       "drafts 0:3+3 1:3+2", "drafts 2:3+2 4:3+1"}, "owed rows of all chats packed, 6 draft rows a launch");
    for (size_t i = 0u; i < q.size(); ++i) check(outs[i].tokens == plain(q[i].slot, 3, q[i].anchor, q[i].depth), "each chat its own walk");
    check(b.d->commit_batch({keep(1u, 3, 1u)}, b.err) && b.cards.chats[1].cut == std::vector<uint32_t>{1u, 2u}, "a cut knows the rows drafted");
    q = {ask(0u, 3, 1, 1u), ask(1u, 4, 2, 1u), ask(2u, 3, 3, 1u), ask(4u, 3, 5, 1u)};
    check(b.d->draft_batch(q, outs, b.err) && b.take() == Lines{"drafts 0:3+1 1:4+1 2:3+1", "drafts 4:3+1"}, "3 chats a launch at most");
    b.cards.chats[0].ring.held.erase(1);
    b.cards.fail = "commits";
    check(!b.d->draft_batch(q, outs, b.err) && b.err == "toy card", "a failed commit batch is told");
}

void end_token() {
    const std::vector<int32_t> all = plain(2u, 3, 6, 3u);
    Bench                      b(false, all[1]);
    std::vector<int32_t>       out;
    check(b.d->draft(2u, 3, 6, 3u, out, b.err) && out == std::vector<int32_t>(all.begin(), all.begin() + (all[0] == all[1] ? 1 : 2)), "nothing after the end token");
}

void early_commits() {
    Bench                b(true);
    std::vector<int32_t> out;
    b.log(0u, 0, 3);
    check(b.d->commit_batch({keep(0u, 0, 3u)}, b.err) && b.take() == Lines{"post 0:0+3"}, "one chat's rows go at once");
    check(b.d->draft(0u, 3, 1, 3u, out, b.err) && b.take() == Lines{"finish", "draft 0:3+3"}, "the flush does not send them again");
    b.log(0u, 3, 5);
    check(b.d->commit(0u, 3, 2u, b.err) && b.take() == Lines{"post 0:3+2"}, "the single commit too");
    b.log(0u, 4, 5), b.cards.chats[0].taps.put(4, std::vector<uint16_t>(kTap, 99u));
    check(b.d->draft(0u, 5, 1, 3u, out, b.err) && b.take() == Lines{"finish", "commit 0:3+2", "draft 0:5+3"}, "changed taps are sent again");
    b.log(0u, 5, 6), b.log(1u, 0, 1);
    check(b.d->commit_batch({keep(0u, 5, 1u), keep(1u, 0, 1u)}, b.err) && b.take().empty(), "two chats wait for the flush");
    b.cards.fail = "post";
    check(!b.d->commit_batch({keep(1u, 0, 1u)}, b.err) && b.err == "toy card", "a failed early launch is told");
    b.cards.fail.clear();
    check(b.d->commit_batch({keep(1u, 0, 1u)}, b.err) && b.cards.posted, "one more goes out");
    b.d.reset();
    check(!b.cards.posted, "the end waits for it");
}

// A batch flush commits the early launch's rows again: the launch is forgotten, a later flush that owes them sends them.
void early_then_batch() {
    Bench                     b(true);
    std::vector<sv::DraftOut> outs;
    std::vector<int32_t>      out;
    b.log(0u, 0, 2), b.log(1u, 0, 1);
    check(b.d->commit_batch({keep(0u, 0, 2u)}, b.err) && b.take() == Lines{"post 0:0+2"}, "one chat's rows go at once");
    check(b.d->draft_batch({ask(0u, 2, 1, 1u), ask(1u, 1, 1, 1u)}, outs, b.err) &&
              b.take() == Lines{"finish", "commits 0:0+1 0:1+1 1:0+1", "drafts 0:2+1 1:1+1"}, "the batch flush sends them again");
    b.cards.chats[0].ring.held.clear();
    check(b.d->draft(0u, 2, 1, 3u, out, b.err) && b.take() == Lines{"commit 0:0+2", "draft 0:2+3"}, "rows owed anew are sent anew");
}

}  // namespace

int main() {
    one_chat();
    refusals();
    many_chats();
    end_token();
    early_commits();
    early_then_batch();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
