// SPDX-License-Identifier: Apache-2.0
// CTest test_core_decoder_serve: chats on the core serve loop over the row decoder, request lines in and frames out, on
// simulated card memory (every launch computed from its descriptors). A chat's text is the same alone and beside 1, 3,
// 7, 11 and 15 others that arrive while it writes, on one card and on four; end tokens, a cancel, waiting for a free
// ring, the refusals; the sampled draw against the softcap rule written out here.
#include "decoder_serve_rig.hpp"

namespace {

Shape small_model() {
    Shape m;
    m.theta = {500000.0, 0.0, 500000.0};
    return m;
}

std::vector<Reply> each_alone(Engine& e, uint32_t vocab, uint32_t chats) {
    std::vector<Reply> out;
    for (uint32_t c = 0u; c < chats; ++c) {
        Session s(e, {});
        s.ask(c + 1u, prompt_of(c, vocab));
        check(s.finish() && s.replies[c + 1u].tokens.size() == kReply && s.replies[c + 1u].end == "length",
              "chat " + std::to_string(c) + " alone writes its reply: " + s.replies[c + 1u].end);
        out.push_back(s.replies[c + 1u]);
    }
    return out;
}

// `chats` chats, every third tick another two arrive, held against each chat alone.
void side_by_side(Engine& e, uint32_t vocab, const std::vector<Reply>& alone, uint32_t chats) {
    const std::string tag = std::to_string(chats) + " chats on " + std::to_string(e.rigs.size()) + " cards";
    Session           s(e, {});
    bool              ok = true;
    e.mixed              = 0u;
    for (uint32_t c = 0u; c < chats; ++c) {
        s.ask(c + 1u, prompt_of(c, vocab));
        if (c % 2u == 1u) for (int i = 0; i < 3; ++i) ok = ok && s.tick();
    }
    ok = s.finish() && ok;
    uint32_t same = 0u;
    for (uint32_t c = 0u; c < chats; ++c) same += s.replies[c + 1u].tokens == alone[c].tokens ? 1u : 0u;
    check(ok && same == chats, tag + ": " + std::to_string(same) + " texts equal the chat alone");
    check(chats < 4u || e.mixed > 0u, tag + ": no prompt piece ran beside writing chats");
    std::printf("[INFO] %s: %u of %u texts equal, %u mixed steps, widest step %u rows\n", tag.c_str(), same, chats,
                e.mixed, e.widest);
}

void ends_and_cancel(Engine& e, uint32_t vocab, const std::vector<Reply>& alone) {
    const std::vector<int32_t>& text = alone[2].tokens;
    size_t                      at   = 4u;  // a token of the reply that is new there ends it there
    while (std::find(text.begin(), text.begin() + std::ptrdiff_t(at), text[at]) != text.begin() + std::ptrdiff_t(at)) ++at;
    Session s(e, {vocab > 1u ? static_cast<int32_t>(vocab - 1u) : 0, text[at]});
    s.ask(3u, prompt_of(2u, vocab));
    check(s.finish() && s.replies[3].end == "stop" &&
              s.replies[3].tokens == std::vector<int32_t>(text.begin(), text.begin() + std::ptrdiff_t(at)),
          "an end token stops the reply before it: " + s.replies[3].end);
    Session c(e, {});
    for (uint32_t i = 0u; i < 3u; ++i) c.ask(i + 1u, prompt_of(i, vocab), "", i == 1u ? 100u : kReply);
    while (c.replies[2].tokens.size() < 3u && c.tick()) {}
    c.inbox.line("{\"cmd\":\"cancel\",\"id\":2}");
    c.ask(4u, prompt_of(3u, vocab));  // takes the freed ring
    check(c.finish() && c.replies[2].end == "cancelled" && c.replies[2].tokens.size() < 20u, "a cancel ends its chat");
    check(c.replies[1].tokens == alone[0].tokens && c.replies[3].tokens == alone[2].tokens &&
              c.replies[4].tokens == alone[3].tokens,
          "the others and the chat on the freed ring keep their texts");
}

void admission(Engine& e, uint32_t vocab, const std::vector<Reply>& alone) {
    Session s(e, {});
    for (uint32_t c = 0u; c < kSlots + 3u; ++c) s.ask(c + 1u, prompt_of(c % kSlots, vocab));
    check(s.tick() && s.loop->pending_count() == 3u, "three chats wait for a free ring");
    bool ok = s.finish();
    for (uint32_t c = 0u; c < kSlots + 3u; ++c) ok = ok && s.replies[c + 1u].tokens == alone[c % kSlots].tokens;
    check(ok, "the waiting chats get their texts on used rings");
    Session r(e, {});
    r.ask(1u, text_of(kContext, 5u, vocab));
    r.ask(2u, {1, static_cast<int32_t>(vocab)});
    r.ask(3u, text_of(kContext - 6u, 6u, vocab), "", 50u);
    ok = r.finish();
    check(ok && r.replies[1].tokens.empty() && !r.replies[1].end.empty(), "a prompt of the whole context is refused");
    check(r.replies[2].tokens.empty(), "a token past the vocabulary is refused");
    check(r.replies[3].end == "length" && r.replies[3].tokens.size() <= 7u && !r.replies[3].tokens.empty(),
          "a reply ends where its ring is full: " + std::to_string(r.replies[3].tokens.size()));
}

// The spec's vocabulary is the parser's bound: a larger one than the protocol's default passes its last token.
void token_bound() {
    ge::ModelGraphSpec spec;
    spec.vocab_size = 202048u;
    std::vector<std::string> lines;
    serve::Wire              wire([&](const std::string& l) { lines.push_back(l); });
    serve::Inbox             inbox(wire, true);
    dec::DecoderStepper      none({1u, 128u, 8u, spec.vocab_size}, {}, [] { return uint64_t{0u}; });
    const auto               loop = dec::make_serve_loop(spec, none, wire, inbox, 0u);
    inbox.line("{\"cmd\":\"enqueue\",\"req_id\":1,\"prompt_ids\":[202047],\"max_tokens\":1}");
    serve::Request got;
    check(inbox.try_next(got) && got.prompt_ids == std::vector<int32_t>{202047}, "the last token of a large vocabulary passes");
}

// A card's room is the budget less what was taken; an allocation that failed took nothing.
void card_room() {
    dec::CardRoom        room;
    banz::weights::DmaOps ops;
    ops.alloc          = [](uint64_t bytes, uint64_t& va, std::string*) { return va = 1u, bytes != 13u; };
    const auto counted = room.counted(ops);
    uint64_t   va      = 0u;
    check(room.free_bytes() == ge::kGaudi2UsableHbmBytes, "an empty card has the whole budget");
    check(counted.alloc(4096u, va, nullptr) && !counted.alloc(13u, va, nullptr) && room.free_bytes() == ge::kGaudi2UsableHbmBytes - 4096u,
          "an allocation is counted, a failed one is not");
    room.take(ge::kGaudi2UsableHbmBytes);
    check(room.free_bytes() == 0u, "a full card has no room");
}

// Every ended chat carries the memory left on the fullest card: the HTTP server refuses new chats under its reserve, so
// a 0 here lets its boot check pass and then nobody in.
void free_memory(Engine& e, uint32_t vocab) {
    uint64_t least = ge::kGaudi2UsableHbmBytes;
    Session  s(e, {});
    s.ask(1u, prompt_of(0u, vocab));
    check(s.finish(), "a chat for its free memory report");
    for (const auto& r : e.rigs) least = std::min(least, r->room.free_bytes());
    check(least > 0u && least < ge::kGaudi2UsableHbmBytes && s.replies[1].free_bytes == least,
          "a done frame says " + std::to_string(s.replies[1].free_bytes) + " bytes are free, the fullest card has " + std::to_string(least));
    dec::DecoderCrew silent;
    std::string      err;
    const auto       open = [&](uint32_t, dec::CrewRank& out, std::string*) { return out.model = &e.rigs[0]->rank, out.port = &e.rigs[0]->port, true; };
    check(!silent.start(1u, open, {}, &err) && err.find("card memory") != std::string::npos, "a rank that does not say its free memory: " + err);
}

// One draw of the seeded rule over a row, written out: cap x tanh(x / cap), temperature, softmax over the 64 best.
std::vector<int32_t> drawn_text(Engine& e, const std::vector<int32_t>& prompt, float cap, float temperature,
                                uint64_t seed) {
    std::vector<int32_t> text = prompt, out;
    std::string          err;
    e.stepper->reset_slot(0u, err);
    for (uint32_t i = 0u; i < kReply; ++i) {
        std::vector<serve::BatchRow> rows;
        for (size_t p = i == 0u ? 0u : text.size() - 1u; p < text.size(); ++p) {
            rows.push_back({0u, static_cast<int32_t>(p), text[p], p + 1u == text.size()});
        }
        std::vector<std::vector<float>> logits;
        if (!e.stepper->step_batch(rows, 0u, false, logits, err)) return check(false, "drawn text: " + err), out;
        std::vector<banz_topk::TopkCandidate> c;
        for (const int32_t id : serve::best_ids(logits.back(), serve::kSampleTopK)) {
            const float x = banz_topk::bf16_to_f32(banz_topk::f32_to_bf16_rne(logits.back()[size_t(id)]));
            c.push_back({banz_topk::f32_to_bf16_rne(x), id});
        }
        banz_topk::TopkSamplingParams tp{};
        tp.temperature   = temperature;
        tp.seed          = seed;
        tp.final_softcap = cap;
        text.push_back(banz_topk::sample_from_topk64(c.data(), static_cast<uint32_t>(c.size()), tp, i).token_id);
        out.push_back(text.back());
    }
    return out;
}

void softcap(Engine& e, uint32_t vocab) {
    const auto        prompt = prompt_of(5u, vocab);
    const float       cap    = 0.5f, temperature = 0.4f;
    const std::string how    = ",\"do_sample\":true,\"temperature\":0.4,\"seed\":77";
    const auto        want = drawn_text(e, prompt, cap, temperature, 77u), open = drawn_text(e, prompt, 0.0f, temperature, 77u);
    Session           s(e, {}, cap), plain(e, {});
    s.ask(1u, prompt, how);
    plain.ask(1u, prompt, how);
    check(s.finish() && s.replies[1].tokens == want, "a sampled chat draws under the spec's softcap");
    check(plain.finish() && plain.replies[1].tokens == open && open != want, "without the cap it draws another text");
}

void stepper_refusals(Engine& e) {
    std::string                     err;
    std::vector<std::vector<float>> logits;
    e.stepper->reset_slot(1u, err);
    const auto refused = [&](std::vector<serve::BatchRow> rows, const std::string& what) {
        err.clear();
        const bool ran = e.stepper->step_batch(rows, 0u, false, logits, err);
        check(!ran && !err.empty() && e.stepper->last_step_refused(), what + " is refused before anything runs");
    };
    refused({{1u, 3, 1, true}}, "a gap in a chat's positions");
    refused({{kSlots, 0, 1, true}}, "a slot outside the rings");
    refused({}, "a step without rows");
    serve::BatchRow tree{1u, 0, 1, true};
    tree.tree_meta = 1u;
    refused({tree}, "a tree row");
    check(!e.stepper->reset_slot(kSlots, err), "a reset outside the rings");
    check(e.stepper->step_batch({{1u, 0, 1, true}}, 0u, false, logits, err) && logits.size() == 1u && logits[0].size() == e.spec.vocab_size,
          "a good step runs after refusals: " + err);
}

constexpr uint32_t kKeep = 120u;  // rows a chat may go back in the tests below: more than the rings hold without them

// The next turn of a chat: its text up to `cut` tokens before its end, then new ones.
std::vector<int32_t> next_turn(std::vector<int32_t> text, uint32_t cut, uint32_t more, uint32_t seed, uint32_t vocab) {
    text.resize(text.size() - cut);
    const auto rest = text_of(more, seed, vocab);
    text.insert(text.end(), rest.begin(), rest.end());
    return text;
}

// Chats that come back: each later turn reads only what is new and gets the text of a chat that read all of it, past the
// window (16 rows) and the ring, with the last tokens left out as a client does with the thinking, and beside others.
void next_turns(const Shape& m, uint32_t world) {
    Engine        kept(m, world, "", nullptr, kKeep), plain(m, world);
    const auto    first_turn = [&](uint32_t c) { return text_of(215u + 7u * c, 300u + c, m.vocab); };
    const auto    fresh = [&](const std::vector<int32_t>& prompt) {
        Session s(plain, {});
        s.ask(1u, prompt);
        check(s.finish() && s.replies[1].kept == 0u, "a chat without kept rows reads all of its prompt");
        return s.replies[1].tokens;
    };
    check(kept.rigs[0]->rank.kv().window_rows >= plain.rigs[0]->rank.kv().window_rows + kKeep - dec::kKvBlockRows + 1u, "the rings hold the rows to go back");
    Session s(kept, {});
    for (uint32_t c = 0u; c < 4u; ++c) s.ask(c + 1u, first_turn(c));
    check(s.finish(), "the first turns end");
    std::vector<std::vector<int32_t>> texts;
    for (uint32_t c = 0u; c < 4u; ++c) {
        texts.push_back(first_turn(c));
        texts.back().insert(texts.back().end(), s.replies[c + 1u].tokens.begin(), s.replies[c + 1u].tokens.end());
    }
    const std::array<uint32_t, 4> cut{0u, kReply, kKeep - 2u, kKeep + 2u};  // the third needs the larger ring, the last is further back than it holds
    std::vector<std::vector<int32_t>> turns;
    for (uint32_t c = 0u; c < 4u; ++c) turns.push_back(next_turn(texts[c], cut[c], 12u, 400u + c, m.vocab));
    for (uint32_t c = 0u; c < 4u; ++c) s.ask(11u + c, turns[c]);
    check(s.finish(), "the next turns end");
    for (uint32_t c = 0u; c < 4u; ++c) {
        const Reply&      r    = s.replies[11u + c];
        const uint32_t    all  = static_cast<uint32_t>(texts[c].size()) - cut[c];
        const std::string what = "next turn " + std::to_string(cut[c]) + " tokens back on " + std::to_string(world) + " cards: ";
        check(c == 3u ? r.kept == 0u : r.kept + 2u >= all && r.kept <= all, what + std::to_string(r.kept) + " of " + std::to_string(all) + " tokens kept");
        check(r.tokens == fresh(turns[c]), what + "the text of a chat that read it all");
    }
}

// New chats take empty seats, then the one idle for longest: a chat that came back a moment ago keeps its rows.
void seats_by_age(const Shape& m) {
    Engine  e(m, 1u, "", nullptr, kKeep);
    Session s(e, {});
    const auto turn = [&](uint64_t id, const std::vector<int32_t>& p) {
        s.ask(id, p, "", 2u);
        check(s.finish(), "chat " + std::to_string(id) + " ends");
        return s.replies[id].kept;
    };
    const auto first = text_of(90u, 900u, m.vocab);
    turn(1u, first);
    for (uint32_t c = 0u; c + 1u < kSlots; ++c) turn(2u + c, text_of(80u, 901u + c, m.vocab));
    check(turn(50u, next_turn(first, 0u, 9u, 950u, m.vocab)) >= 88u, "a chat is still there after as many others as there are seats");
    turn(51u, text_of(80u, 960u, m.vocab));
    check(turn(52u, next_turn(first, 0u, 12u, 951u, m.vocab)) >= 88u, "a new chat takes the seat idle for longest, not that one");
    const auto longer = text_of(200u, 970u, m.vocab);
    turn(60u, longer);
    check(turn(61u, next_turn(longer, 130u, 30u, 971u, m.vocab)) == 0u, "70 tokens in common do not take the seat of a chat that has 130 more");
    check(turn(62u, next_turn(longer, 0u, 9u, 952u, m.vocab)) >= 198u, "and that chat still has all of its rows");
}

// A chat stopped by its client while it writes, or while its prompt is read, goes on from the rows it has; and after a cut
// the rings no longer hold what a second, deeper one needs, though that one is near the newest token too.
void cancels_and_cuts(const Shape& m) {
    Engine     kept(m, 1u, "", nullptr, kKeep), plain(m, 1u);
    Session    s(kept, {}), fresh(plain, {});
    uint64_t   id   = 1u;
    const auto turn = [&](const std::vector<int32_t>& p, uint32_t least, uint32_t most, const std::string& what) {
        s.ask(++id, p), fresh.ask(id, p);
        check(s.finish() && fresh.finish() && s.replies[id].tokens == fresh.replies[id].tokens, what + ": the text of a chat that read it all");
        check(s.replies[id].kept >= least && s.replies[id].kept <= most, what + ": " + std::to_string(s.replies[id].kept) + " tokens kept");
    };
    const auto cancel_at = [&](const std::vector<int32_t>& p, uint32_t ticks, const std::string& what) {
        s.ask(++id, p, "", 100u);
        for (uint32_t t = 0u; t < 40u && (ticks > 0u ? t < ticks : s.replies[id].tokens.size() < 5u); ++t) s.tick();
        s.inbox.line("{\"cmd\":\"cancel\",\"id\":" + std::to_string(id) + "}");
        check(s.finish() && s.replies[id].end == "cancelled", what);
    };
    const auto writes = text_of(120u, 700u, m.vocab), reads = text_of(200u, 701u, m.vocab), cuts = text_of(220u, 702u, m.vocab);
    cancel_at(writes, 0u, "a writing chat is cancelled");
    turn(next_turn(writes, 0u, 20u, 703u, m.vocab), 120u, 120u, "after a cancel while it writes");
    cancel_at(reads, 2u, "a chat is cancelled while its prompt is read");
    turn(next_turn(reads, 0u, 20u, 704u, m.vocab), 64u, 198u, "after a cancel while it reads");
    turn(cuts, 0u, 0u, "a new chat");
    turn(next_turn(cuts, 50u, 10u, 705u, m.vocab), 170u, 170u, "a first cut");
    turn(next_turn(cuts, 116u, 10u, 706u, m.vocab), 0u, 0u, "a second, deeper cut");
}

}  // namespace

// The argument is the card count, 1 or 4: two CTests, so they run side by side.
// The greedy word and the finite check of a row are std::max_element's, wherever ties, infinities and NaNs stand.
void row_best() {
    std::mt19937       rng(1225u);
    std::vector<float> row(3000u);
    const std::vector<float> odd{NAN, INFINITY, -INFINITY, 7.5f, 7.5f};
    uint32_t           wrong = 0u;
    for (uint32_t round = 0u; round < 2000u; ++round) {
        for (float& v : row) v = round % 5u == 4u ? NAN : float(int32_t(rng() % 2000u)) / 256.0f;
        for (uint32_t k = 0u; k < round % 4u; ++k) row[rng() % 3u == 0u ? k : rng() % row.size()] = odd[rng() % odd.size()];
        const auto it   = std::max_element(row.begin(), row.end());
        const auto best = serve::best_ids(row, 1u), many = serve::best_ids(row, serve::kSampleTopK);
        const bool fin  = serve::has_finite_best(row, best);
        wrong += fin != std::isfinite(*it) || fin != serve::has_finite_best(row, many) || (fin && best[0] != it - row.begin()) ? 1u : 0u;
    }
    check(wrong == 0u, std::to_string(wrong) + " of 2000 rows part from std::max_element");
}

int main(int argc, char** argv) {
    const Shape m     = small_model();
    const bool  split = argc > 1 && std::string(argv[1]) == "4";
    if (!split) {
        token_bound();
        card_room();
        row_best();
        Engine     one(m, 1u);
        const auto alone = each_alone(one, m.vocab, kSlots);
        for (const uint32_t n : {1u, 2u, 4u, 8u, 12u, 16u}) side_by_side(one, m.vocab, alone, n);
        ends_and_cancel(one, m.vocab, alone);
        admission(one, m.vocab, alone);
        softcap(one, m.vocab);
        stepper_refusals(one);
        free_memory(one, m.vocab);
        next_turns(m, 1u);
        seats_by_age(m);
        cancels_and_cuts(m);
    } else {
        Engine     four(m, 4u);
        const auto alone = each_alone(four, m.vocab, kSlots);
        for (const uint32_t n : {1u, 2u, 4u, 8u, 12u, 16u}) side_by_side(four, m.vocab, alone, n);
        free_memory(four, m.vocab);
        next_turns(m, 4u);
    }
    std::printf("%s test_core_decoder_serve: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
