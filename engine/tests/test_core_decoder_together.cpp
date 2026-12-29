// SPDX-License-Identifier: Apache-2.0
// CTests core_decoder_together_table, _price and _deep, side by side: every switch of the row decoder at once, over simulated card memory: checked rows that share
// a reader, the merge by lines, quarter key buckets, whole prompt pieces, the drafter on the matrix engine, greedy tokens found on the card, kept
// rows, and drafts for greedy chats and for chats that draw their words. Chats write, come back, and write beside a new
// chat's prompt. The greedy texts are those of the decoder without drafts and without the switches; the drawn ones are the
// same whether the card or the host finds the greedy tokens. Last, rows past 4,096 keys, where the quarters begin.
#include "decoder_serve_rig.hpp"  // renames a main of its own, so it comes first

#define main test_core_decoder_drafts_main
#include "test_core_decoder_drafts.cpp"
#undef main

namespace {

constexpr uint32_t kHeads = 32u, kKeep = 64u, kChats = 5u, kGreedy = 2u, kNew = 9u;
// By price a prompt is read in two usual pieces a step with drafts beside them (serve/owed_rate.hpp), so the step has the served
// one's proportions, 64 and 257: two pieces, the row that may be read, and as many rows for the writers, whose drafter fills
// whole groups of 16 as there. The other tests' step of 48 rows with pieces of 24 has no row left beside two of them.
constexpr StepSizes kByPrice{65u, 16u};
const std::string   kByPriceRows = "1:16";
const std::string  kPick = "BANZ_CORE_DECODER_CARD_PICK";

void set(const std::vector<std::string>& names, const char* value) {
    for (const std::string& n : names) value != nullptr ? ::setenv(n.c_str(), value, 1) : ::unsetenv(n.c_str());
}
const std::vector<std::string> kSwitches{"BANZ_CORE_DECODER_SHARED_CHECKS", "BANZ_CORE_DECODER_MERGE_LINES", "BANZ_CORE_DECODER_KEY_QUARTERS",
                                         "BANZ_CORE_DRAFTER_MATRIX_ATTN", "BANZ_CORE_DECODER_MERGE_SPREAD",
                                         "BANZ_CORE_DRAFT_BESIDE", "BANZ_CORE_SHORT_BESIDE", "BANZ_CORE_PROMPT_OWED",
                                         "BANZ_CORE_DECODER_WHOLE_WAVES", "BANZ_CORE_DRAFTER_SEAT_SIZES"};
const std::string  kPieces = "BANZ_CORE_DECODER_PIECE_ATTN";  // whole prompt pieces, on top of the others

// How chat `c` asks: the first two greedy, the third drawn from its best token (and its equals in BF16, so not always the
// greedy one), the others from the 64 best.
std::string asking(uint32_t c) {
    if (c < kGreedy) return "";
    return ",\"temperature\":1.0,\"top_p\":0.95,\"seed\":" + std::to_string(40u + c) + ",\"top_k\":" + (c == 2u ? "1" : "64");
}
std::vector<int32_t> first_prompt(uint32_t c, uint32_t vocab) { return text_of(90u + 7u * c, 500u + c, vocab); }
// The chat so far without the last tokens its client leaves out, and a new question.
std::vector<int32_t> second_prompt(uint32_t c, const std::vector<int32_t>& reply, uint32_t vocab) {
    std::vector<int32_t> t = first_prompt(c, vocab);
    t.insert(t.end(), reply.begin(), reply.end() - 6);
    const auto more = text_of(14u, 600u + c, vocab);
    t.insert(t.end(), more.begin(), more.end());
    return t;
}

struct Told {
    Texts                first, second;
    std::vector<uint32_t> kept;             // rows the second turns did not read again
    std::vector<int32_t> fresh;            // the text of the chat that came new beside them
    uint32_t             asked = 0u, read = 0u;  // rows with an answer, and those whose logits came to the host
    uint64_t             verifies = 0u, accepted = 0u, beside = 0u, wide = 0u;  // steps that check drafts beside a prompt piece, and beside more rows than one usual piece
    std::map<std::string, int> launches;
};

// Two turns of five chats that check drafts, the second beside a new chat. `help`: the right words, most of them kept.
Told with_drafts(bool card_pick, bool priced, const Texts& first, const Texts& second) {
    set({kPick}, card_pick ? "1" : nullptr);
    Told    out;
    Drafted d(kHeads, kKeep, priced ? kByPrice : StepSizes{}, priced ? kByPriceRows : kRows);
    const auto note = [&](std::span<const dec::StepRow> rows, uint32_t want) {
        out.wide += dec::check_runs(rows.first(want)).size() < want && rows.size() - want > d.engine.sizes.prompt ? 1u : 0u;
    };
    d.at_step = note;
    if (card_pick) {
        d.stepper.pick_on_cards([&](std::span<const dec::StepRow> rows, uint32_t want, std::span<const uint8_t> full,
                                    std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* err) {
            out.asked += want, note(rows, want);
            for (const uint8_t f : full) out.read += f;
            return d.engine.crew.step_picked(rows, want, full, logits, picks, err) || (check(false, "a picked step: " + *err), false);
        });
    }
    DraftSession s(d, {}, priced);
    s.drafts.draft_drawn(serve::draft_drawn::Mode::kOn);
    const auto turn = [&](uint64_t from, const Texts& known, const auto& prompt, Texts& texts) {
        d.right.clear();
        for (uint32_t c = 0u; c < kChats; ++c) {
            const auto p = prompt(c);
            s.ask(from + c, p, asking(c), kLong);
            if (c >= kGreedy) continue;
            d.right[int32_t(c)] = p;
            d.right[int32_t(c)].insert(d.right[int32_t(c)].end(), known[c].begin(), known[c].end());
        }
        if (from > 1u) s.ask(kNew, text_of(130u, 700u, d.m.vocab), "", kShort);
        check(s.finish(), "the turn ends");
        for (uint32_t c = 0u; c < kChats; ++c) texts.push_back(s.replies[from + c].tokens);
    };
    turn(1u, first, [&](uint32_t c) { return first_prompt(c, d.m.vocab); }, out.first);
    // The greedy chats go on from their known texts, the drawn ones from what they wrote themselves.
    turn(11u, second, [&](uint32_t c) { return second_prompt(c, out.first[c], d.m.vocab); }, out.second);
    for (uint32_t c = 0u; c < kChats; ++c) out.kept.push_back(s.replies[11u + c].kept);
    out.fresh    = s.replies[kNew].tokens;
    out.verifies = s.spec.stats().verifies, out.accepted = s.spec.stats().accepted, out.beside = s.drafts.beside_steps();
    d.engine.crew.stop();
    for (const auto& [name, n] : d.engine.rigs[0]->port.launches) out.launches[std::string(name)] = int(n);
    set({kPick}, nullptr);
    return out;
}

// The greedy texts of both turns and of the new chat, each prompt read whole, without drafts.
Told alone() {
    Told    out;
    Drafted d(kHeads);
    const auto one = [&](const std::vector<int32_t>& prompt, uint32_t reply) {
        Session s(d.engine, {});
        s.ask(1u, prompt, "", reply);
        check(s.finish() && s.replies[1].tokens.size() == reply, "a chat alone writes its reply");
        return s.replies[1].tokens;
    };
    for (uint32_t c = 0u; c < kGreedy; ++c) {
        out.first.push_back(one(first_prompt(c, d.m.vocab), kLong));
        out.second.push_back(one(second_prompt(c, out.first[c], d.m.vocab), kLong));
    }
    out.fresh = one(text_of(130u, 700u, d.m.vocab), kShort);
    d.engine.crew.stop();
    return out;
}

void whole_replies(const Told& t, const std::string& tag) {
    for (uint32_t c = 0u; c < kChats; ++c) {
        const uint32_t all = uint32_t(first_prompt(c, 9u).size()) + kLong - 6u;
        check(t.first[c].size() == kLong && t.second[c].size() == kLong, tag + ": every chat writes its whole replies");
        check(t.kept[c] + 2u >= all && t.kept[c] <= all, tag + ": chat " + std::to_string(c) + " kept " + std::to_string(t.kept[c]) + " of " + std::to_string(all));
    }
}

// `kept`: the drafts kept are more than these.
void hold(const Told& t, const Told& plain, const std::string& tag, uint64_t kept = kLong) {
    for (uint32_t c = 0u; c < kGreedy; ++c) {
        const std::string chat = tag + ": chat " + std::to_string(c);
        check(t.first[c] == plain.first[c], chat + " writes the text without drafts");
        check(t.second[c] == plain.second[c], chat + " comes back and writes the text of a prompt read whole");
    }
    whole_replies(t, tag);
    check(t.fresh == plain.fresh, tag + ": the new chat beside them writes its text");
    check(t.verifies > 0u && t.accepted > kept, tag + ": drafts were checked, and more than " + std::to_string(kept) + " of them kept: " + std::to_string(t.accepted));
    std::printf("[INFO] %s: %llu checks, %llu drafts kept, %u of %u rows read back whole\n", tag.c_str(), (unsigned long long)t.verifies,
                (unsigned long long)t.accepted, t.read, t.asked);
}

void chats_that_come_back(bool priced) {
    set({"BANZ_CORE_DECODER_MATRIX_ATTN"}, "pick");
    const Told        plain = alone(), off = with_drafts(false, priced, plain.first, plain.second);
    const std::string by = priced ? ", drafts by price" : ", drafts by the table";
    set(kSwitches, "1");
    const Told host = with_drafts(false, priced, plain.first, plain.second), card = with_drafts(true, priced, plain.first, plain.second);
    set(kSwitches, nullptr), set({"BANZ_CORE_DECODER_MATRIX_ATTN"}, nullptr);
    check(off.beside == 0u && host.beside > 0u && card.beside > 0u, "drafts beside a prompt's pieces, and only with their switch");
    if (priced) check(off.wide == 0u && host.wide > 0u && card.wide > 0u, "by price drafts go beside two pieces of one prompt: " + std::to_string(host.wide) + " and " + std::to_string(card.wide) + " steps");
    // Without the switches nobody drafts while a prompt is read, and by price its pieces are smaller, so it is read in more steps.
    hold(off, plain, "switches off" + by, priced ? kLong / 2u : kLong), hold(host, plain, "all but the card's pick" + by), hold(card, plain, "all switches" + by);
    if (priced) check(host.accepted > off.accepted && card.accepted > off.accepted, "by price: more drafts kept than without drafts beside prompts");
    check(card.first == host.first && card.second == host.second, "drawn chats get their words from their logits, picks on the card or not");
    check(card.read > 0u && card.read < card.asked, "only the rows of drawn chats are read back whole");
    const auto n = [](const Told& t, const char* k) { const auto at = t.launches.find(k); return at == t.launches.end() ? 0 : at->second; };
    check(n(card, "merge by lines") > 0 && n(card, dec::kMatrixTileKernel) == 0 && n(off, "merge by lines") == 0, "the merge by lines ran, and only with its switch");
    check(n(card, ge::kRowPeakKernel) > 0 && n(host, ge::kRowPeakKernel) == 0, "the card looked for the greedy tokens");
    check(n(card, dec::kMatrixSoftmaxKernel) < n(off, dec::kMatrixSoftmaxKernel) + n(off, ge::kRingAttnKernel), "fewer waves than without the switches");
}

// Pieces and checks around 4,096 keys, where quarter buckets part from whole ones; the logits of every row with an answer.
// Whole prompt pieces on top of the others. They round otherwise, so a text may part from the plain one: what must hold is that
// the card's pick writes what the host's does, chats come back into their kept rows, and every reply is whole.
void pieces_beside_the_others() {
    set({"BANZ_CORE_DECODER_MATRIX_ATTN"}, "pick");
    const Told plain = alone();
    set(kSwitches, "1"), set({kPieces}, "1");
    const Told host = with_drafts(false, false, plain.first, plain.second), card = with_drafts(true, false, plain.first, plain.second);
    set(kSwitches, nullptr), set({kPieces, "BANZ_CORE_DECODER_MATRIX_ATTN"}, nullptr);
    whole_replies(host, "whole pieces"), whole_replies(card, "whole pieces, picks on the card");
    check(card.first == host.first && card.second == host.second && card.fresh == host.fresh, "whole pieces: the same texts, picks on the card or not");
    check(card.beside > 0u && host.beside > 0u, "whole pieces: drafts were checked beside a prompt's pieces");
    check(card.verifies > 0u && card.fresh.size() == kShort, "whole pieces: drafts were checked, the new chat writes its reply");
    const auto ran = card.launches.find(std::string(ge::kPieceAttnKernel));
    check(ran != card.launches.end() && ran->second > 0, "whole pieces ran");
}

std::vector<std::vector<float>> deep_logits(const Shape& m, const MemorySource& w, bool all_on, bool pieces) {
    set({"BANZ_CORE_DECODER_MATRIX_ATTN"}, "pick");
    set(kSwitches, all_on ? "1" : nullptr), set({kPieces}, pieces ? "1" : nullptr);
    std::string text = spec_text(m), err;
    const std::string most = "\"max_position_embeddings\":4096";
    text.replace(text.find(most), most.size(), "\"max_position_embeddings\":65536");
    dec::RankOptions o;
    o.context = 8192u, o.slots = 2u, o.max_rows = 145u, o.row_buckets = true, o.keep_rows = kKeep;
    Rig        rig;
    bool       ok   = rig.start(text, w, o, err);
    const auto far  = text_of(4400u, 31u, m.vocab), near = text_of(300u, 32u, m.vocab);
    std::vector<std::vector<float>> out;
    const auto step = [&](std::vector<dec::StepRow> rows, uint32_t want) {
        ok = ok && rig.rank.step(rows, want, rig.port, {}, {}, &err);
        for (uint32_t r = 0u; ok && r < want; ++r) out.emplace_back(), ok = rig.rank.logits(r, out.back(), &err);
    };
    const auto beside = [&](uint32_t a, uint32_t b, uint32_t from, uint32_t to) {
        auto rows = rows_of(far, a, b, 0);
        for (const dec::StepRow& r : rows_of(near, from, to, 1)) rows.push_back(r);
        return rows;
    };
    step(rows_of(far, 3930u, 4058u, 0), 1u);
    step(rows_of(near, 0u, 100u, 1), 1u);
    step(beside(4058u, 4074u, 100u, 105u), 21u);   // checks inside 4,096 keys
    step(beside(4070u, 4071u, 103u, 151u), 1u);    // drafts taken back; a piece of the other chat
    step(beside(4071u, 4119u, 151u, 152u), 49u);   // checks over the edge
    step(beside(4119u, 4231u, 152u, 153u), 1u);    // a piece past it
    step(beside(4190u, 4206u, 153u, 158u), 21u);   // an ended chat goes back into its rows and checks
    std::vector<dec::StepRow> writes = rows_of(near, 158u, 159u, 1);  // a chat that writes beside a deep piece of another
    for (const dec::StepRow& r : rows_of(far, 4206u, 4318u, 0)) writes.push_back(r);
    step(writes, 1u);
    step(beside(4318u, 4319u, 159u, 160u), 2u);
    std::vector<dec::StepRow> checks = rows_of(near, 160u, 165u, 1);  // the same with five checked rows
    for (const dec::StepRow& r : rows_of(far, 4319u, 4383u, 0)) checks.push_back(r);
    step(checks, 5u);
    check(ok, "rows past 4,096 keys: " + err);
    if (all_on) check(rig.port.launches["merge by lines"] > 0, "deep rows merge by lines");
    check((rig.port.launches[ge::kPieceAttnKernel] > 0) == pieces && (rig.port.launches[ge::kPiecePairsKernel] > 0) == pieces, "deep rows read as whole pieces, with their switch only");
    set(kSwitches, nullptr), set({kPieces, "BANZ_CORE_DECODER_MATRIX_ATTN"}, nullptr);
    return out;
}

// Whole pieces round otherwise than groups of 16, and 4 bit keys and values of a small model blow up any rounding: the old form
// itself, with a noise of 2^-12 on what its attention writes, moves these logits by 0.10 to 0.15. Twice that is the bar here;
// test_core_decoder holds the pieces to the exact layers.
constexpr double kPiecesNear = 0.3;

void near_logits(const std::vector<std::vector<float>>& off_all, const std::vector<std::vector<float>>& on, double bar, const std::string& how) {
    if (off_all.size() != on.size() || on.empty()) return check(false, "as many logits, " + how);
    double worst = 0.0, least = 1e9;
    for (size_t r = 0u; r < on.size(); ++r) {
        worst = std::max(worst, off(on[r], off_all[r]));
        if (r > 0u) least = std::min(least, off(on[r], off_all[r - 1u]));
    }
    std::printf("[INFO] %zu rows around 4,096 keys, %s: at most %.4f off those without the switches, a neighbour's at least %.4f\n", on.size(), how.c_str(), worst, least);
    check(worst < bar && least > 2.0 * bar, "the same logits with all switches past 4,096 keys, " + how);
}

void past_the_quarters() {
    Shape m;
    m.theta = {500000.0, 0.0};
    m.heads = kHeads;
    const MemorySource w(m);
    const auto         off_all = deep_logits(m, w, false, false);
    for (const bool pieces : {false, true}) near_logits(off_all, deep_logits(m, w, true, pieces), pieces ? kPiecesNear : kNear, pieces ? "with whole pieces" : "in groups of 16");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "table";
    if (what == "deep") past_the_quarters();
    else if (what == "pieces") pieces_beside_the_others();
    else chats_that_come_back(what == "price");
    std::printf("%s test_core_decoder_together: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
