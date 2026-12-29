// SPDX-License-Identifier: Apache-2.0
// CTest test_core_decoder_drafts: chats on the core serve loop that check a block drafter's tokens in their steps, on
// simulated card memory. The greedy texts of 1, 2, 4, 8, 12 and 16 chats are those of the loop without a drafter: with
// the made up drafter's own tokens (nearly all refused), and with the right tokens put in up to a wrong one (many kept).
// The same once more with the drafts by measured price, on made up times that send it through every size.
// A chat that draws beside them, an end token inside a checked block, a full ring, and the refusals.
#include "decoder_serve_rig.hpp"

#include "banz/core/decoder/decoder_drafts.hpp"
#include "block_drafter_reference.hpp"

#include <sstream>

namespace {

constexpr uint32_t kLong = 24u, kShort = 10u;  // tokens of a reply: of up to 4 chats, and of more
const std::string  kRows = "1:8,2:7,4:6,8:4,12:3";

serve::draft_rows::Table table(const std::string& rows = kRows) { return *serve::draft_rows::parse(rows); }

using Texts = std::vector<std::vector<int32_t>>;

struct Drafted {
    Shape                         m;
    serve::draft_rows::Table      drafts;
    banz::testing::DrafterShape   d;
    banz::testing::DrafterSource  weights{d, m.hidden, m.vocab};
    Engine                        engine;
    dec::DecoderStepper           stepper{{kSlots, kContext, engine.sizes.rows, m.vocab, drafts.most() - 1u, engine.stepper->shape().keep},
                                [this](auto rows, uint32_t logit_rows, auto& logits, std::string* e) {
                                    if (at_step) at_step(rows, logit_rows);
                                    return engine.crew.step(rows, logit_rows, logits, e) || (check(false, "a step: " + *e), false);
                                },
                                [this] { return engine.crew.free_bytes(); }};
    std::map<int32_t, std::vector<int32_t>> right;  // by slot: a chat's whole text, its prompt first; empty: no help
    uint32_t                                calls = 0u;
    std::function<void()>                   at_draft;  // runs at each draft call when set
    std::function<void(std::span<const dec::StepRow>, uint32_t)> at_step;  // the same at each step whose logits come to the host

    // `heads` query heads on the model's two key heads; `keep`: rows an ended chat may go back.
    explicit Drafted(uint32_t heads = 16u, uint32_t keep = 0u, StepSizes steps = {}, const std::string& rows = kRows)
        : m(target(heads)), drafts(table(rows)), d(filling(drafts.most())), engine(m, 1u, banz::testing::with_drafter(spec_text(m), d), &weights, keep, steps) {}
    static banz::testing::DrafterShape filling(uint32_t block) {
        banz::testing::DrafterShape s;
        s.block = block;
        return s;
    }
    static Shape target(uint32_t heads) {
        Shape t = banz::testing::drafted_target();
        t.heads = heads;
        return t;
    }

    // The drafter runs in any case; `right` then puts the text's own next tokens in, every seventh one wrong.
    bool draft(std::span<const dec::DraftSeat> seats, uint32_t depth, Texts& out, std::string* err) {
        ++calls;
        if (at_draft) at_draft();
        if (!engine.crew.draft(seats, depth, out, err)) return check(false, "a draft: " + *err), false;
        for (size_t s = 0u; s < seats.size(); ++s) {
            const auto text = right.find(seats[s].slot);
            if (text == right.end()) continue;
            for (uint32_t i = 0u; i < depth; ++i) {
                const size_t at = size_t(seats[s].position) + 1u + i;
                if (at < text->second.size()) out[s][i] = at % 7u == 0u ? (text->second[at] + 1) % int32_t(m.vocab) : text->second[at];
            }
        }
        return true;
    }
};

// A session whose loop checks drafts.
struct DraftSession : Session {
    dec::DecoderDrafts drafts;
    serve::SpecDecoder spec;

    DraftSession(Drafted& d, std::vector<int32_t> ends = {}, bool priced = false)
        : Session(d.engine, d.stepper, std::move(ends)),
          drafts(d.drafts, d.engine.sizes.rows, [&d](auto seats, uint32_t depth, Texts& out, std::string* e) { return d.draft(seats, depth, out, e); }),
          spec(d.stepper, drafts, drafts.policy(), dec::DecoderDrafts::switches()) {
        loop->set_speculation(&spec);
        drafts.draft_beside(serve::beside_writers::drafts_asked());
        drafts.prompt_owed(serve::owed_rate::asked());
        if (!priced) return;
        dec::DecoderCrew& crew = d.engine.crew;
        dec::DecoderDrafts::Laid laid;
        if (dec::shared_checks_asked()) laid = [&crew](std::span<const uint32_t> rows) { return crew.laid_rows(rows); };
        drafts.follow_prices([&crew](uint32_t n) { return crew.run_rows(n); }, [&crew](uint32_t n) { return crew.run_seats(n); }, laid);
        for (uint32_t n = 1u; n <= d.engine.sizes.rows; ++n) {
            for (int i = 0; i < 3; ++i) drafts.step_took(n, 20.0 + 0.2 * n), drafts.draft_took(std::min(n, kSlots), 1.0);
        }
    }
};

Texts plain_texts(Drafted& d, uint32_t chats) {
    Session s(d.engine, {});
    const uint32_t reply = chats > 4u ? kShort : kLong;
    for (uint32_t c = 0u; c < chats; ++c) s.ask(c + 1u, prompt_of(c, d.m.vocab), "", reply);
    check(s.finish(), "the chats without drafts end");
    Texts out;
    for (uint32_t c = 0u; c < chats; ++c) {
        out.push_back(s.replies[c + 1u].tokens);
        check(out.back().size() == reply, "a chat without drafts writes its reply");
    }
    return out;
}

// The checks and the kept drafts that the lines of DecoderDrafts::kept_lines count.
std::pair<uint64_t, uint64_t> kept_sum(const std::string& lines) {
    std::istringstream            in(lines);
    std::pair<uint64_t, uint64_t> sum{0u, 0u};
    for (std::string line; std::getline(in, line);) {
        std::istringstream counts(line.substr(line.rfind(':') + 1u));
        uint64_t           n = 0u;
        for (uint64_t kept = 0u; counts >> n; ++kept) sum.first += n, sum.second += n * kept;
    }
    return sum;
}

void same_texts(Drafted& d, const Texts& plain, uint32_t chats, bool helped, bool priced = false) {
    const std::string tag = std::to_string(chats) + (helped ? " chats, right drafts" : " chats, the drafter's own") + (priced ? " by price" : "");
    const uint32_t    reply = chats > 4u ? kShort : kLong;
    DraftSession      s(d, {}, priced);
    d.right.clear();
    d.calls = 0u;
    for (uint32_t c = 0u; c < chats; ++c) {
        s.ask(c + 1u, prompt_of(c, d.m.vocab), "", reply);
        if (!helped) continue;
        auto text = prompt_of(c, d.m.vocab);
        text.insert(text.end(), plain[c].begin(), plain[c].end());
        d.right[int32_t(c)] = std::move(text);
    }
    const bool ok   = s.finish();
    uint32_t   same = 0u;
    for (uint32_t c = 0u; c < chats; ++c) {
        same += s.replies[c + 1u].tokens == std::vector<int32_t>(plain[c].begin(), plain[c].begin() + reply) ? 1u : 0u;
    }
    const serve::SpecStats& n = s.spec.stats();
    check(ok && same == chats, tag + ": " + std::to_string(same) + " texts equal those without drafts");
    check(d.calls > 0u && n.verifies > 0u && n.drafted > n.accepted, tag + ": drafts were checked and some refused");
    check(!helped || n.accepted * 2u > n.drafted, tag + ": most right drafts are kept");
    const auto [checks, kept] = kept_sum(s.drafts.kept_lines());  // the check that ends a chat is not settled, so not in them
    check(checks <= n.verifies && n.verifies - checks <= chats && kept <= n.accepted && (!helped || kept > 0u),
          tag + ": the kept lines hold every check but a chat's last");
    uint64_t placed = 0u;
    for (std::istringstream words(s.drafts.trace_lines()); words;) {
        std::string w;
        words >> w;
        placed += std::count(w.begin(), w.end(), ':') == 2 ? 1u : 0u;
    }
    check(placed == checks, tag + ": every settled check has its place in the trace");
    std::printf("[INFO] %s: %u of %u texts equal, %u draft calls, %llu checks, %llu of %llu drafts kept\n", tag.c_str(), same,
                chats, d.calls, (unsigned long long)n.verifies, (unsigned long long)n.accepted, (unsigned long long)n.drafted);
}

// The rule per chat: none beside prompt pieces, for a drawn chat only when asked, never past a chat's room or the step's rows.
void depths() {
    dec::DecoderDrafts    drafts(table(), 20u, {});
    std::vector<uint32_t> got;
    const auto            plan = [&](std::vector<uint32_t> rooms, std::vector<uint8_t> greedy, bool mixed, std::vector<uint8_t> masked = {}) {
        serve::DepthAsk ask;
        for (uint32_t i = 0u; i < rooms.size(); ++i) ask.slots.push_back(i);
        ask.rooms = std::move(rooms), ask.greedy = std::move(greedy), ask.mixed = mixed, ask.masked = std::move(masked);
        check(drafts.plan_depths(ask, got), "the drafter plans");
        return got;
    };
    using U = std::vector<uint32_t>;
    check(plan({99u}, {1u}, false) == U{7u}, "a lone chat checks the table's block");
    check(plan({4u}, {1u}, false) == U{4u}, "never past the room");
    check(plan({99u, 99u}, {1u, 0u}, false) == U{6u, 0u}, "a drawn chat has no drafts");
    check(plan({99u}, {1u}, true) == U{0u}, "none beside prompt pieces");
    check(dec::draft_rows_refusal(table(), 8u).empty() && !dec::draft_rows_refusal(table(), 7u).empty(),
          "a table that asks for more rows than a block has is refused");
    check(plan({99u, 99u, 99u, 99u}, {1u, 1u, 1u, 1u}, false) == U(4u, 4u), "never past the step's rows");
    drafts.draft_drawn(serve::draft_drawn::Mode::kOn);
    check(plan({99u, 99u}, {1u, 0u}, false) == U{6u, 6u} && plan({99u, 3u}, {0u, 0u}, false) == U{6u, 3u}, "asked for, a drawn chat has drafts");
    check(plan({99u, 99u}, {1u, 0u}, false, {0u, 1u}) == U{6u, 0u}, "a masked chat has none");
    check(plan({99u}, {0u}, true) == U{0u}, "none beside prompt pieces, drawn or not");
    check(!drafts.fits_beside(), "the loop keeps room for drafts as before");
    dec::DecoderDrafts wide(table(), 257u, {});
    wide.draft_beside(true);
    const auto beside = [&](uint32_t chats, uint32_t prompt_rows, uint32_t pieces) {
        serve::DepthAsk ask;
        for (uint32_t i = 0u; i < chats; ++i) ask.slots.push_back(i);
        ask.rooms.assign(chats, 99u), ask.greedy.assign(chats, 1u);
        ask.mixed = true, ask.prompt_rows = prompt_rows, ask.prompt_pieces = pieces;
        check(wide.plan_depths(ask, got), "the drafter plans beside a prompt");
        return got;
    };
    check(wide.fits_beside() && beside(1u, 64u, 1u) == U{7u} && beside(8u, 64u, 1u) == U(8u, 3u), "asked for, the table's drafts beside a prompt's piece");
    check(beside(12u, 200u, 2u) == U(12u, 0u), "no room left beside the pieces: no drafts");
}

void drawn_beside_greedy(Drafted& d, const Texts& plain) {
    const std::string how = ",\"do_sample\":true,\"temperature\":0.8,\"seed\":77";
    Session           p(d.engine, {});
    DraftSession      s(d);
    d.right.clear();
    for (Session* one : {&p, static_cast<Session*>(&s)}) {
        one->ask(1u, prompt_of(0u, d.m.vocab), "", kLong);
        one->ask(2u, prompt_of(1u, d.m.vocab), how, kLong);
        check(one->finish(), "a drawn chat beside a greedy one ends");
    }
    check(s.replies[1].tokens == plain[0] && s.replies[2].tokens == p.replies[2].tokens && s.spec.stats().verifies > 0u,
          "the drawn chat draws the same tokens, the greedy one keeps its text");
}

// BANZ_CORE_DRAFT_DRAWN: drawn chats of the simulated card check drafts, by the table and by price; the greedy one keeps its text.
void drawn_with_drafts(Drafted& d, const Texts& plain) {
    for (const bool priced : {false, true}) {
        const std::string tag = priced ? "drawn chats with drafts by price" : "drawn chats with drafts";
        DraftSession      s(d, {}, priced);
        s.drafts.draft_drawn(serve::draft_drawn::Mode::kOn);
        d.right.clear();
        s.ask(1u, prompt_of(0u, d.m.vocab), "", kLong);
        for (uint32_t c = 1u; c < 4u; ++c) s.ask(c + 1u, prompt_of(c, d.m.vocab), ",\"temperature\":1.0,\"top_k\":" + std::to_string(c) + ",\"top_p\":0.95,\"seed\":7", kLong);
        check(s.finish() && s.replies[1].tokens == plain[0], tag + ": the greedy chat keeps its text");
        check(s.replies[2].tokens == plain[1], tag + ": top_k 1 writes the greedy text");
        const std::string lines = s.drafts.trace_lines();
        for (uint32_t c = 1u; c <= 4u; ++c) {
            const size_t at = lines.find("[KEPT_AT] chat " + std::to_string(c) + ",");
            check(s.replies[c].tokens.size() == kLong && at != std::string::npos && lines.find(":", lines.find(": ", at) + 2u) < lines.find('\n', at),
                  tag + ": chat " + std::to_string(c) + " writes its reply and checks drafts");
        }
    }
}

// BANZ_CORE_DRAFT_CHATS=2: four chats, two of them short. No draft call while more than two write, by the table and by price;
// once the short ones have left, the other two draft again and keep right drafts. Every text stays the plain one.
void few_chats_only(Drafted& d, const Texts& plain) {
    for (const bool priced : {false, true}) {
        for (const char* most : {"2", "0"}) {
            const std::string tag = std::string("drafts up to ") + most + " chats" + (priced ? ", by price" : "");
            ::setenv("BANZ_CORE_DRAFT_CHATS", most, 1);
            DraftSession s(d, {}, priced);
            ::unsetenv("BANZ_CORE_DRAFT_CHATS");
            uint32_t crowded = 0u, few = 0u;
            const auto writing = [&s] {
                return std::count_if(s.replies.begin(), s.replies.end(), [](const auto& r) { return !r.second.tokens.empty() && r.second.end.empty(); });
            };
            d.at_draft = [&] { ++(writing() > 2 ? crowded : few); };
            d.right.clear();
            for (uint32_t c = 0u; c < 4u; ++c) {
                s.ask(c + 1u, prompt_of(c, d.m.vocab), "", c < 2u ? kShort : kLong);
                auto text = prompt_of(c, d.m.vocab);
                text.insert(text.end(), plain[c].begin(), plain[c].end());
                d.right[int32_t(c)] = std::move(text);
            }
            const bool ok = s.finish();
            d.at_draft    = nullptr;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const auto end = plain[c].begin() + std::ptrdiff_t(c < 2u ? kShort : kLong);
                check(ok && s.replies[c + 1u].tokens == std::vector<int32_t>(plain[c].begin(), end), tag + ": a text changed");
            }
            check((crowded == 0u) == (std::string(most) == "2"), tag + ": " + std::to_string(crowded) + " draft calls with more than two writers");
            check(few > 0u && s.spec.stats().accepted > 0u, tag + ": no drafts once two chats are left");
            std::printf("[INFO] %s: %u draft calls with more than two writers, %u with fewer\n", tag.c_str(), crowded, few);
        }
    }
}

// An end token among the kept drafts ends the reply there; the next chat on the ring keeps its text.
void end_inside_block(Drafted& d, const Texts& plain) {
    size_t at = 9u;
    while (at + 1u < plain[0].size() && std::find(plain[0].begin(), plain[0].begin() + std::ptrdiff_t(at), plain[0][at]) !=
                                            plain[0].begin() + std::ptrdiff_t(at)) ++at;
    DraftSession s(d, {plain[0][at]});
    d.right.clear();
    auto text = prompt_of(0u, d.m.vocab);
    text.insert(text.end(), plain[0].begin(), plain[0].end());
    d.right[0] = text;
    s.ask(1u, prompt_of(0u, d.m.vocab), "", kLong);
    check(s.finish() && s.replies[1].end == "stop" &&
              s.replies[1].tokens == std::vector<int32_t>(plain[0].begin(), plain[0].begin() + std::ptrdiff_t(at)),
          "an end token inside a block stops the reply before it: " + s.replies[1].end);
    same_texts(d, plain, 1u, false);
}

void full_ring(Drafted& d) {
    const auto   prompt = text_of(kContext - 20u, 6u, d.m.vocab);
    Session      p(d.engine, {});
    DraftSession s(d);
    d.right.clear();
    for (Session* one : {&p, static_cast<Session*>(&s)}) {
        one->ask(1u, prompt, "", 50u);
        check(one->finish() && one->replies[1].end == "length", "a reply ends where its ring is full");
    }
    check(s.replies[1].tokens == p.replies[1].tokens && !p.replies[1].tokens.empty(), "drafts change nothing at the ring's end");
}

// The free memory the frames name is what the target and its drafter leave.
void free_memory(const Drafted& d) {
    const auto&                  r = d.engine.rigs[0]->rank;
    const dec::BlockDrafterRank& b = *r.drafter();
    const uint64_t               held = r.weights().bytes + r.kv().bytes + b.weight_bytes() + b.kv().bytes + b.buffer_bytes();
    check(b.weight_bytes() > 0u && d.stepper.free_hbm_bytes() > 0u && d.stepper.free_hbm_bytes() <= ge::kGaudi2UsableHbmBytes - held,
          "the drafter's memory counts as taken: " + std::to_string(d.stepper.free_hbm_bytes()) + " bytes free beside " + std::to_string(held));
}

void refusals(Drafted& d) {
    std::string err;
    std::vector<std::vector<float>> logits;
    check(d.engine.stepper->max_verify_depth() == 0u && !d.engine.stepper->rollback_slot(0u, {}, 0u, err),
          "without drafts the stepper takes nothing back");
    d.stepper.reset_slot(0u, err);
    check(d.stepper.step_batch({{0u, 0, 1, true}, {0u, 1, 2, true}}, 0u, false, logits, err), "two rows: " + err);
    check(!d.stepper.rollback_slot(0u, {}, 3u, err), "no slot goes forward");
    check(!d.stepper.rollback_slot(kSlots, {}, 0u, err), "no slot outside the rings");
    check(d.stepper.rollback_slot(0u, {}, 1u, err) && d.stepper.step_batch({{0u, 1, 3, true}}, 0u, false, logits, err),
          "a row taken back is fed again: " + err);
}

}  // namespace

// "own" or "right" drafts for 1, 2, 4 and 8 chats, "own_many" or "right_many" for 12 and 16, "few" for the bound on the chats that draft: CTests side by side.
int main(int argc, char** argv) {
    const std::string what   = argc > 1 ? argv[1] : "own";
    const bool        helped = what.starts_with("right"), many = what.ends_with("_many");
    Drafted           d;
    const auto        plain = plain_texts(d, many ? kSlots : 4u), eight = plain_texts(d, many || what == "few" ? 0u : 8u);
    if (what == "few") few_chats_only(d, plain);
    for (const uint32_t n : what == "few" ? std::vector<uint32_t>{} : many ? std::vector<uint32_t>{12u, 16u} : std::vector<uint32_t>{1u, 2u, 4u, 8u}) {
        same_texts(d, n == 8u ? eight : plain, n, helped);
        same_texts(d, n == 8u ? eight : plain, n, helped, true);
    }
    if (what == "right") {
        end_inside_block(d, plain);
    } else if (what == "own") {
        depths();
        free_memory(d);
        drawn_beside_greedy(d, plain);
        drawn_with_drafts(d, plain);
        full_ring(d);
        refusals(d);
    }
    std::printf("%s test_core_decoder_drafts: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
