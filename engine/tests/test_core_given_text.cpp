// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_GIVEN_TEXT (banz/core/serve/given_text.hpp): a chat writes a text from a file, and its drafts are checked
// against that text, so two engines' drafters can be counted on the same words. Here: the file's reader; a chat writes
// its text word by word whatever the target says; the checks and kept drafts are those of a plain replay of the text; a
// text without an end word goes on with the target's own; other chats, and every chat without the switch, are served row
// for row and frame for frame as before. 1, 2 and 16 chats, prefix reuse on and off. No card, no model.
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/given_text.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;
namespace cd = banz::core::drafts;

constexpr size_t   kVocab = 256u;
constexpr uint32_t kSlots = 16u, kPiece = 2048u, kDepth = 5u;
constexpr int32_t  kOwn = 99;  // the only word the target ever says

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

int32_t word_at(uint32_t prompt, uint32_t i) { return 10 + int32_t((i * 7u + prompt) % 50u); }

std::vector<int32_t> text_of(uint32_t prompt, uint32_t words) {
    std::vector<int32_t> t(words);
    for (uint32_t i = 0u; i < words; ++i) t[i] = word_at(prompt, i);
    return t;
}

class Target final : public cs::BatchStepper {
public:
    std::vector<int64_t> rows;  // every row given: slot, position, token
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     resume_slot(uint32_t, std::span<const int32_t>, uint64_t, bool, std::string&) override { return true; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
    uint32_t max_verify_depth() const override { return 7u; }
    uint32_t max_prefix_truncate_room() const override { return 2031u; }
    uint64_t free_hbm_bytes() const override { return 1ull << 30; }
    bool step_batch(const std::vector<cs::BatchRow>& in, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(in.size(), {});
        for (size_t i = 0u; i < in.size(); ++i) {
            rows.push_back((int64_t(in[i].slot_id) << 52) | (int64_t(in[i].position) << 20) | int64_t(in[i].token));
            if (!in[i].want_logits) continue;
            out[i].assign(kVocab, 0.0f);
            out[i][size_t(kOwn)] = 1.0f;
        }
        return true;
    }
};

// Right about the text of its slot's prompt but at every word whose place divides by 7.
class NearDrafts final : public cs::DraftSource {
public:
    std::vector<uint32_t> prompt = std::vector<uint32_t>(kSlots, 0u);  // prompt length a slot
    static int32_t guess(uint32_t prompt_len, uint32_t i) { return i % 7u == 0u ? 200 : word_at(prompt_len, i); }
    bool draft(uint32_t slot, int32_t pos, int32_t, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        const uint32_t next = uint32_t(pos) - prompt[slot] + 1u;  // place in the answer of the first draft
        for (uint32_t d = 0u; d < depth; ++d) out.push_back(guess(prompt[slot], next + d));
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
};

std::string enqueue(uint64_t id, uint32_t prompt, uint32_t tokens) {
    std::string s;
    for (uint32_t i = 0u; i < prompt; ++i) s += (i == 0u ? "" : ",") + std::to_string(60 + int32_t((i * 11u + id) % 30u));
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + s + "],\"max_tokens\":" +
           std::to_string(tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]," +
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

// The number behind `key` in a frame, or -1.
int64_t number(const std::string& l, const std::string& key) {
    const size_t at = l.find("\"" + key + "\":");
    return at == std::string::npos ? -1 : std::strtoll(l.c_str() + at + key.size() + 3u, nullptr, 10);
}

struct Rig {
    Target                           step;
    NearDrafts                       drafts;
    std::vector<std::vector<int32_t>> said = std::vector<std::vector<int32_t>>(kSlots + 1u);  // words by request
    cs::Wire                         wire{[this](const std::string& l) {
        const int64_t id = number(l, "id"), tok = number(l, "tok");
        if (id > 0 && tok >= 0) said[size_t(id)].push_back(int32_t(tok));
    }};
    cs::Inbox                        inbox{wire, true, false};
    std::unique_ptr<cs::SpecDecoder> spec;
    std::unique_ptr<cs::BatchLoop>   loop;

    explicit Rig(bool reuse) {
        cs::SpecSwitches sw;
        sw.suffix = false;
        cd::DraftPolicy p;
        p.mode        = cd::DraftMode::Fixed;
        p.fixed_nextn = kDepth;
        spec          = std::make_unique<cs::SpecDecoder>(step, drafts, p, sw);
        cs::sched::SchedConfig cfg{};
        cfg.max_slots                 = kSlots;
        cfg.max_positions             = 65536u;
        cfg.solo_prefill_budget       = kPiece;
        cfg.concurrent_prefill_budget = kPiece;
        loop = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        loop->set_prefix_reuse(reuse);
        loop->set_max_batch_rows(kPiece);
        loop->set_speculation(spec.get());
    }
    // `chats` chats, chat c with a prompt of 100 + c words in slot c.
    void drive(uint32_t chats, uint32_t tokens) {
        for (uint32_t c = 0u; c < chats; ++c) {
            drafts.prompt[c] = 100u + c;
            inbox.line(enqueue(c + 1u, 100u + c, tokens));
        }
        for (int i = 0; i < 20000; ++i) {
            if (!loop->tick()) return check(false, "tick ok");
            if (loop->scheduler().empty() && loop->pending_count() == 0u) return;
        }
        check(false, "the loop drains");
    }
};

std::string write_file(const std::string& body) {
    const std::string path = "given_text_test.txt";
    std::ofstream(path) << body;
    return path;
}

std::string line_of(uint32_t prompt, uint32_t most, const std::vector<int32_t>& ids) {
    std::string s = std::to_string(prompt) + " " + std::to_string(most);
    for (const int32_t t : ids) s += " " + std::to_string(t);
    return s + "\n";
}

std::shared_ptr<const cs::GivenTexts> given(const std::string& body, std::string& err) {
    setenv("BANZ_CORE_GIVEN_TEXT", write_file(body).c_str(), 1);
    auto g = cs::GivenTexts::from_env(err);
    unsetenv("BANZ_CORE_GIVEN_TEXT");
    return g;
}

void test_file() {
    std::string err;
    check(cs::GivenTexts::from_env(err) == nullptr && err.empty(), "unset: off, no reason");
    const auto g = given("100 40 1 2 3\n\n101 40 4 5\n", err);
    check(g != nullptr && err.empty() && g->size() == 2u, "two texts");
    check(g != nullptr && g->find(100u, 40u) != nullptr && *g->find(100u, 40u) == std::vector<int32_t>{1, 2, 3}, "found");
    check(g != nullptr && g->find(100u, 41u) == nullptr && g->find(99u, 40u) == nullptr, "another request: none");
    for (const char* bad : {"100 40 1\n100 40 2\n", "100 40\n", "100 x 1\n", "100 40 1 -2\n", "\n", "100 2 1 2 3\n"}) {
        check(given(bad, err) == nullptr && !err.empty(), std::string("refused: ") + bad);
    }
    setenv("BANZ_CORE_GIVEN_TEXT", "/nonexistent/given.txt", 1);
    check(cs::GivenTexts::from_env(err) == nullptr && !err.empty(), "a file that is not there: refused");
    unsetenv("BANZ_CORE_GIVEN_TEXT");
}

// Checks and kept drafts of a plain replay of `words` words: the first comes from the prompt.
std::pair<uint64_t, uint64_t> replay(uint32_t prompt, uint32_t words) {
    uint64_t checks = 0u, kept = 0u;
    for (uint32_t at = 1u; at < words;) {
        const uint32_t depth = std::min(kDepth, words - at - 1u);
        uint32_t       k     = 0u;
        while (k < depth && NearDrafts::guess(prompt, at + k) == word_at(prompt, at + k)) ++k;
        checks += depth > 0u ? 1u : 0u;
        kept += k;
        at += k + 1u;
    }
    return {checks, kept};
}

void test_same_text() {
    for (const bool reuse : {false, true}) {
        for (const uint32_t chats : {1u, 2u, 16u}) {
            const std::string at = std::to_string(chats) + " chats" + (reuse ? ", reuse" : "");
            std::string       body, err;
            for (uint32_t c = 0u; c < chats; ++c) body += line_of(100u + c, 120u, text_of(100u + c, 120u));
            Rig r(reuse);
            r.loop->set_given_texts(given(body, err));
            r.drive(chats, 120u);
            uint64_t checks = 0u, kept = 0u;
            for (uint32_t c = 0u; c < chats; ++c) {
                check(r.said[c + 1u] == text_of(100u + c, 120u), at + ": chat " + std::to_string(c) + " writes its text");
                const auto want = replay(100u + c, 120u);
                checks += want.first;
                kept += want.second;
            }
            const cs::SpecStats& s = r.spec->stats();
            check(kept > 0u && s.accepted == kept, at + ": kept " + std::to_string(s.accepted) + ", the replay " + std::to_string(kept));
            check(s.verifies == checks, at + ": checks " + std::to_string(s.verifies) + ", the replay " + std::to_string(checks));
        }
    }
}

void test_other_chats_and_short_text() {
    std::string err;
    Rig         r(false), plain(false);
    r.loop->set_given_texts(given(line_of(100u, 60u, text_of(100u, 20u)), err));
    r.drive(2u, 60u);
    plain.drive(2u, 60u);
    std::vector<int32_t> want = text_of(100u, 20u);
    want.resize(60u, kOwn);
    check(r.said[1] == want, "a text without an end word: the target's own words after it");
    check(r.said[2] == plain.said[2] && r.said[2] == std::vector<int32_t>(60u, kOwn), "a chat without a text: its own words");
    Rig none(false);
    none.loop->set_given_texts(nullptr);
    none.drive(2u, 60u);
    check(none.step.rows == plain.step.rows && none.said == plain.said, "switch off: the same rows and words");
}

}  // namespace

int main() {
    test_file();
    test_same_text();
    test_other_chats_and_short_text();
    std::printf("given text: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
