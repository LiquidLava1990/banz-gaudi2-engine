// SPDX-License-Identifier: Apache-2.0
// CTest core_think_guard: the two ways out of endless thinking (core/serve/think_guard.hpp), first the rules alone, then
// chats on the core serve loop over a made up model, and once over simulated card memory, without and with drafts, alone and beside others: the text up
// to the exit is the model's own, then stands the model's close of thinking, then what the model says to this whole text
// as a prompt (so the rows the chat keeps are right). The other chats' texts do not move. Off: every text as before.
#include "decoder_serve_rig.hpp"

#define main test_core_decoder_drafts_main
#include "test_core_decoder_drafts.cpp"
#undef main

#include "banz/core/serve/think_guard.hpp"

namespace {

namespace tg = banz::core::serve::think_guard;
using Ids    = std::vector<int32_t>;

constexpr uint32_t kThinkReply = 150u;  // tokens of a reply here: two looks for a loop and an answer

Ids joined(Ids a, const Ids& b) { return a.insert(a.end(), b.begin(), b.end()), a; }
Ids first_of(const Ids& a, size_t n) { return {a.begin(), a.begin() + std::ptrdiff_t(std::min(n, a.size()))}; }

void switch_values() {
    std::string err;
    check(!tg::parse("", "", err)->on() && !tg::parse("0", "0", err)->on() && err.empty(), "unset, empty and 0 are off");
    const auto r = tg::parse("900", "6:16", err);
    check(r && r->cap == 900u && r->times == 6u && r->least == 16u, "both rules read");
    for (const char* bad : {"6", "2:16", "65:16", "6:0", "6:513", "6:x", ":", "6:16:1"}) {
        err.clear();
        check(!tg::parse("", bad, err) && !err.empty(), std::string("a loop rule of ") + bad + " is refused");
    }
    check(!tg::parse("12k", "", err), "a cap that is no number is refused");
}

void passages() {
    Ids said{9, 8, 7};
    for (uint32_t i = 0u; i < 4u; ++i) said = joined(said, {1, 2, 3, 4, 5});
    check(tg::passage_at_end(said, 4u, 5u) == 5u, "four times five tokens");
    check(tg::passage_at_end(said, 5u, 5u) == 0u, "not five times");
    check(tg::passage_at_end(said, 2u, 6u) == 10u, "two times ten when six is the least");
    said.push_back(6);
    check(tg::passage_at_end(said, 3u, 1u) == 0u, "a passage that went on to something else is no loop");
    check(tg::passage_at_end({}, 3u, 1u) == 0u && tg::passage_at_end(Ids(9, 4), 3u, 3u) == 3u, "nothing; one token again and again");
}

// The tokens a guard sends for a model that says 1, 2, 3, ... whatever it is told.
Ids sent_by(tg::Chat chat, uint32_t n) {
    Ids out;
    for (uint32_t i = 1u; i <= n; ++i) out.push_back(chat.pick(int32_t(i), false, 1u));
    return out;
}

void one_chat() {
    const tg::Marks marks{{70, 71}, {80, 81, 82}};
    const Ids       inside{5, 70, 71}, outside{70, 71, 5, 80};
    check(sent_by({{4u, 0u, 0u}, 0u, marks, inside}, 9u) == Ids{1, 2, 3, 4, 80, 81, 82, 8, 9}, "four thinking tokens, the close, the model again");
    check(sent_by({{4u, 0u, 0u}, 2u, marks, inside}, 6u) == Ids{1, 2, 80, 81, 82, 6}, "the request's cap wins");
    check(sent_by({{4u, 0u, 0u}, 0u, marks, outside}, 9u) == Ids{1, 2, 3, 4, 5, 6, 7, 8, 9}, "an answer has no cap");
    check(!tg::Chat({}, 0u, marks, inside).on() && !tg::Chat({4u, 0u, 0u}, 0u, {}, inside).on(), "no rule or no marks: off");
    tg::Chat own({2u, 0u, 0u}, 0u, marks, inside);
    const Ids  picks{own.pick(1, false, 1u), own.pick(2, false, 1u), own.pick(80, false, 1u), own.pick(3, false, 1u)};
    check(picks == Ids{1, 2, 80, 3} && own.room() > 1000u, "a model that closes by itself at the cap is left alone");
    tg::Chat kept({2u, 0u, 0u}, 0u, marks, inside);
    check(kept.room() == 1u, "a check ends at the cap");
    kept.follows(1u);
    const Ids late{kept.pick(1, false, 1u), kept.pick(2, false, 1u), kept.pick(3, false, 1u)};
    kept.follows(0u);
    check(late == Ids{1, 2, 3} && kept.room() == 0u && kept.pick(4, false, 1u) == 80, "a kept row's token stands, the pick after it is written");
}

// A model made up of its own history: the next token is a hash of every token the chat has fed, so one wrong kept row
// changes all that follows. The first chat is led to say `loop` again and again (empty: it speaks like the others).
struct MadeUp {
    static constexpr int32_t kFirst = 100;  // chat c's prompt begins with kFirst + c
    Shape                    m      = banz::testing::drafted_target();
    ge::ModelGraphSpec       spec;
    Ids                      loop;
    std::vector<Ids>         fed = std::vector<Ids>(kSlots, Ids(kContext, 0));
    dec::DecoderStepper      stepper{{kSlots, kContext, kStepRows, m.vocab, table().most() - 1u},
                                [this](auto rows, uint32_t want, auto& logits, std::string*) { return step(rows, want, logits); },
                                [] { return uint64_t(1) << 30u; }};

    MadeUp() {
        std::string err;
        check(ge::ModelGraphSpec::parse_json(spec_text(m), spec, &err), "spec: " + err);
        spec.think_open_ids  = {5, 6};
        spec.think_close_ids = {3, 5, 4};
    }
    int32_t next(std::span<const int32_t> said) const {
        if (!loop.empty() && said.front() == kFirst) return loop[said.size() % loop.size()];
        uint64_t h = 1469598103934665603ull;
        for (const int32_t tok : said) h = (h ^ uint64_t(tok)) * 1099511628211ull;
        return int32_t(20u + (h >> 20u) % (m.vocab - 20u));
    }
    bool step(std::span<const dec::StepRow> rows, uint32_t want, std::vector<std::vector<float>>& logits) {
        for (const auto& r : rows) fed[size_t(r.slot)][size_t(r.position)] = r.token;
        logits.assign(want, std::vector<float>(m.vocab, 0.0f));
        for (uint32_t i = 0u; i < want; ++i) {
            logits[i][size_t(next({fed[size_t(rows[i].slot)].data(), size_t(rows[i].position) + 1u}))] = 6.0f;
        }
        return true;
    }
    // The model's own next tokens, wrong at every seventh place.
    bool draft(std::span<const dec::DraftSeat> seats, uint32_t depth, Texts& out) const {
        out.clear();
        for (const auto& s : seats) {
            Ids said(fed[size_t(s.slot)].begin(), fed[size_t(s.slot)].begin() + s.position);
            said.push_back(s.token);
            out.emplace_back();
            for (uint32_t i = 0u; i < depth; ++i) {
                said.push_back(next(said));
                out.back().push_back(said.size() % 7u == 0u ? 19 : said.back());
            }
        }
        return true;
    }
};

struct ThinkSession : Session {
    dec::DecoderDrafts drafts;
    serve::SpecDecoder spec;

    ThinkSession(MadeUp& m, bool drafted)
        : Session(m.spec, m.stepper, {}),
          drafts(table(), kStepRows, [&m](auto seats, uint32_t depth, Texts& out, std::string*) { return m.draft(seats, depth, out); }),
          spec(m.stepper, drafts, drafts.policy(), dec::DecoderDrafts::switches()) {
        if (drafted) loop->set_speculation(&spec);
    }
};

void set_rules(const std::string& cap, const std::string& loop) {
    setenv("BANZ_CORE_THINK_CAP", cap.c_str(), 1);
    setenv("BANZ_CORE_THINK_LOOP", loop.c_str(), 1);
}

// Only the first chat's prompt ends in the tokens that open the thinking.
Ids asks(uint32_t chat) { return {MadeUp::kFirst + int32_t(chat), 41, 42, 43, 5, chat == 0u ? 6 : 7}; }

// The texts of `chats` chats; `extra`: fields of the first chat's request; `more`: what its prompt holds past its usual one.
Texts texts(MadeUp& m, uint32_t chats, bool drafted, const std::string& extra = "", const Ids& more = {}) {
    ThinkSession s(m, drafted);
    for (uint32_t c = 0u; c < chats; ++c) {
        s.ask(c + 1u, c == 0u ? joined(asks(c), more) : asks(c), c == 0u ? extra : "", kThinkReply - (c == 0u ? uint32_t(more.size()) : 0u));
    }
    check(s.finish(), "the chats end");
    Texts out;
    for (uint32_t c = 0u; c < chats; ++c) out.push_back(s.replies[c + 1u].tokens);
    if (drafted) check(s.spec.stats().accepted > 0u, "drafts were kept");
    return out;
}

struct Exit {
    std::string what, cap, loop;
    uint32_t    at;     // thinking tokens before the close
    std::string extra;  // of the request
};

// The first chat's thinking is closed after `x.at` tokens, alone and beside others, without and with drafts.
void closed_at(MadeUp& m, const Texts& plain, const Exit& x) {
    const Ids head = joined(first_of(plain[0], x.at), m.spec.think_close_ids);
    set_rules("", "");
    const Ids want = joined(head, texts(m, 1u, false, "", head)[0]);
    set_rules(x.cap, x.loop);
    for (const uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u}) {
        for (const bool drafted : {false, true}) {
            const Texts       got = texts(m, chats, drafted, x.extra);
            const std::string tag = x.what + ", " + std::to_string(chats) + " chats" + (drafted ? " with drafts" : "");
            check(got[0] == want, tag + ": the model's text, its close, its answer to both");
            for (uint32_t c = 1u; c < chats; ++c) check(got[c] == plain[c], tag + ": chat " + std::to_string(c + 1u) + " does not move");
        }
    }
}

void drawn_chat(MadeUp& m) {
    const std::string draws = ",\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64,\"seed\":7";
    set_rules("", "");
    const Ids free = texts(m, 2u, false, draws)[0];
    set_rules("40", "");
    const Ids got  = texts(m, 2u, false, draws)[0], head = joined(first_of(free, 40u), m.spec.think_close_ids);
    check(got.size() == kThinkReply && first_of(got, head.size()) == head, "a chat that draws: its own draws up to the cap, then the close");
}

void on_the_loop() {
    MadeUp m;
    set_rules("", "");
    const Texts plain = texts(m, kSlots, false);
    check(plain[0].size() == kThinkReply && texts(m, kSlots, true) == plain, "off: drafts change nothing");
    closed_at(m, plain, {"the request's cap", "", "", 21u, ",\"max_thinking_tokens\":21"});
    closed_at(m, plain, {"the start's cap", "37", "", 37u, ""});
    closed_at(m, plain, {"a cap of one", "1", "", 1u, ""});
    closed_at(m, plain, {"the cap before a loop", "70", "6:7", 70u, ""});
    drawn_chat(m);
    m.loop = {11, 12, 13, 14, 15, 16, 17};
    set_rules("", "");
    const Texts looped = texts(m, kSlots, false);
    check(tg::passage_at_end(looped[0], 6u, 7u) == 7u, "the led chat goes round");
    closed_at(m, looped, {"the loop exit", "", "6:7", 64u, ""});
    closed_at(m, looped, {"the loop exit at the second look", "", "10:7", 128u, ""});
    set_rules("", "30:7");
    check(texts(m, kSlots, false) == looped, "a passage that does not stand often enough changes nothing");
}

// The same once over simulated card memory: the rings hold what the chat says after its closed thinking.
void on_simulated_cards() {
    Drafted   d;
    const Ids prompt = prompt_of(0u, d.m.vocab), close{3, 5, 4};
    const auto said  = [&](const Ids& ids, uint32_t reply, bool drafted) {
        DraftSession s(d);
        if (!drafted) s.loop->set_speculation(nullptr);
        s.ask(1u, ids, "", reply);
        check(s.finish(), "the chat ends");
        return s.replies[1].tokens;
    };
    set_rules("", "");
    const Ids head = joined(first_of(said(prompt, 9u, false), 9u), close), want = joined(head, said(joined(prompt, head), 8u, false));
    d.engine.spec.think_open_ids = {prompt.end() - 2, prompt.end()}, d.engine.spec.think_close_ids = close;
    d.right = {{0, joined(prompt, want)}};
    set_rules("9", "");
    check(said(prompt, 20u, false) == want, "simulated cards: nine thinking tokens, the close, the answer");
    check(said(prompt, 20u, true) == want, "simulated cards, with drafts: the same");
}

}  // namespace

// "rules": the rules and the loop on a made up model; "cards": once over simulated card memory.
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "cards") {
        on_simulated_cards();
    } else {
        switch_values();
        passages();
        one_chat();
        on_the_loop();
    }
    std::printf("%s core_think_guard: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
