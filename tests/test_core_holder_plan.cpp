// CPU unit test: the second holder of the busiest experts (banz/core/experts/holder_plan.hpp).
//
// A fixed copy list (layer, expert, extra card) is read at start from a file whose sha256 must match; every step each
// card picks, from the routes alone, which of an expert's two holders runs it WHOLE. Checked here:
//   1. the list: header, entries, comments, digest, refusals (planted wrong holder: extra equal to the owner or past
//      the cards, unknown layer or expert, a repeat, a wrong digest, more copies on a card and layer than its slots,
//      entries for 1 card);
//   2. the choice: the planted case by hand, both and neither holder never (every present expert runs on exactly
//      one card, cards agree with no message), a copied expert with 0 rows is not run, an evicted chat (padding ids)
//      changes nothing, rows load for prompt pieces, 1 to 24 chats at 2, 4 and 8 cards.

#include "banz/core/experts/holder_plan.hpp"
#include "banz/core/sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 25) std::printf("FAIL: %s\n", msg.c_str());
    }
}

std::string digest_of(const std::string& text) {
    banz::core::Sha256 h;
    h.update(text.data(), text.size());
    return h.hex();
}

bool parse(const std::string& text, ex::HolderList& out, std::string* err, uint32_t slots = 4u) {
    return ex::parse_holder_list(text, digest_of(text), slots, out, err);
}

void test_list_reads() {
    const std::string text = "# two layers\nholders 2 16 4\n0 5 2\n0 6 0\n1 5 3\n";
    ex::HolderList hl;
    std::string err;
    check(parse(text, hl, &err), "list reads: " + err);
    check(hl.layers == 2u && hl.experts == 16u && hl.cards == 4u && hl.entries.size() == 3u, "list numbers");
    check(hl.layer_begin.size() == 3u && hl.layer_begin[1] == 2u && hl.layer_begin[2] == 3u, "layer offsets");
    check(hl.entries[0].expert == 5u && hl.entries[0].extra == 2u && hl.entries[1].expert == 6u, "file order kept");
    check(hl.digest == digest_of(text), "digest kept");
    check(hl.slots_on(0u, 2u) == 1u && hl.slots_on(0u, 0u) == 1u && hl.slots_on(1u, 1u) == 0u, "slots a card");
    check(hl.most_slots() == 1u, "most slots");
    check(hl.copied_index(0u, 6u) == 1 && hl.copied_index(0u, 7u) == -1 && hl.copied_index(1u, 6u) == -1,
          "copied index");
}

void test_list_refusals() {
    const char* bad[] = {
        "holders 1 16 4\n0 5 1\n",          // planted wrong holder: extra is the owner (5 % 4 = 1)
        "holders 1 16 4\n0 5 4\n",          // extra past the cards
        "holders 1 16 4\n1 5 2\n",          // layer past the list
        "holders 1 16 4\n0 16 2\n",         // expert past the list
        "holders 1 16 4\n0 5 2\n0 5 3\n",   // a repeat
        "holders 1 16 1\n0 5 0\n",          // 1 card: nothing to hold twice
        "holders 1 16 4\n0 5\n",            // short line
        "holders 1 16 3\n0 5 1\n",          // cards not 1, 2, 4 or 8
        "0 5 2\n",                          // no header
        "holders 1 16 4\n0 1 2\n0 5 2\n0 9 2\n",  // 3 copies on card 2, layer 0, slots 2
    };
    for (const char* text : bad) {
        ex::HolderList hl;
        std::string err;
        check(!parse(text, hl, &err, 2u) && !err.empty(), std::string("refused: ") + text);
    }
    ex::HolderList hl;
    std::string err;
    const std::string text = "holders 1 16 4\n0 5 2\n";
    check(!ex::parse_holder_list(text, digest_of(text + " "), 4u, hl, &err) && err.find("digest") != std::string::npos,
          "wrong digest refused");
    check(parse("holders 1 16 1\n", hl, &err), "1 card with no entries reads: " + err);
}

// Which card runs each present expert of a layer, from one card's view.
std::vector<int> runner_of(const ex::HolderList& hl, uint32_t layer, const std::vector<int32_t>& ids, uint32_t rows,
                           uint32_t top_k, ex::HolderLoad load) {
    ex::HolderStep st;
    ex::choose_holders(hl, layer, ids.data(), rows, top_k, load, st);
    std::vector<int> run(hl.experts, -1);
    for (uint32_t e = 0u; e < hl.experts; ++e) {
        if (st.rows_of[e] != 0u) run[e] = static_cast<int>(ex::card_of(hl, layer, e, st));
    }
    return run;
}

void test_planted_choice() {
    // 4 cards, 16 experts (owner e % 4). Experts present: 0, 4, 8 (card 0), 1 (card 1), 2 (card 2). Copied: 0 -> 3.
    ex::HolderList hl;
    std::string err;
    check(parse("holders 1 16 4\n0 0 3\n", hl, &err), "planted list: " + err);
    const std::vector<int32_t> ids = {0, 4, 8, 1, 2, 0};
    const std::vector<int> run = runner_of(hl, 0u, ids, 1u, 6u, ex::HolderLoad::kExperts);
    check(run[0] == 3, "copied expert 0 runs on card 3 (0 planned there, 2 on its owner)");
    check(run[4] == 0 && run[8] == 0 && run[1] == 1 && run[2] == 2, "the others on their owners");
    ex::HolderStep st;
    ex::choose_holders(hl, 0u, ids.data(), 1u, 6u, ex::HolderLoad::kExperts, st);
    check(st.planned[0] == 2u && st.planned[3] == 1u && st.rows_of[0] == 2u, "planned counts and rows");
    // Tie goes to the owner: card 3 already has one.
    const std::vector<int32_t> tie = {0, 4, 3, 1, 2, -1};
    check(runner_of(hl, 0u, tie, 1u, 6u, ex::HolderLoad::kExperts)[0] == 0, "tie stays on the owner");
}

void test_zero_rows_and_evicted() {
    ex::HolderList hl;
    std::string err;
    check(parse("holders 1 16 4\n0 0 3\n0 5 2\n", hl, &err), "list: " + err);
    const std::vector<int32_t> ids = {4, 8, 1, 2, 6, 7};  // copied experts 0 and 5 absent
    ex::HolderStep st;
    ex::choose_holders(hl, 0u, ids.data(), 1u, 6u, ex::HolderLoad::kExperts, st);
    check(st.choice[0] == -1 && st.choice[1] == -1, "a copied expert with 0 rows is run by nobody");
    check(st.planned[0] == 2u && st.planned[3] == 1u, "no planned work for it");
    std::vector<int32_t> padded = ids;
    padded.insert(padded.end(), {-1, -1, -1, -1, -1, -1});  // an evicted chat's rows: padding ids
    check(runner_of(hl, 0u, padded, 2u, 6u, ex::HolderLoad::kExperts) ==
              runner_of(hl, 0u, ids, 1u, 6u, ex::HolderLoad::kExperts),
          "an evicted chat's padding changes nothing");
}

void test_rows_load() {
    // Prompt pieces: by rows. Card 0 owns copied expert 0 (10 rows) and expert 4 (5 rows); card 3 has experts 3 and 7
    // (1 row each): by rows the copy goes to card 3 (5 against 2), by experts it stays (1 against 2).
    ex::HolderList hl;
    std::string err;
    check(parse("holders 1 16 4\n0 0 3\n", hl, &err), "list: " + err);
    std::vector<int32_t> ids;
    for (int i = 0; i < 10; ++i) ids.push_back(0);
    for (int i = 0; i < 5; ++i) ids.push_back(4);
    ids.push_back(3);
    ids.push_back(7);
    const uint32_t rows = static_cast<uint32_t>(ids.size());
    check(runner_of(hl, 0u, ids, rows, 1u, ex::HolderLoad::kRows)[0] == 3, "rows: 5 on the owner against 2 moves it");
    check(runner_of(hl, 0u, ids, rows, 1u, ex::HolderLoad::kExperts)[0] == 0, "experts: 1 against 2 keeps it");
}

void one_case(std::mt19937& rng, uint32_t cards, uint32_t chats, ex::HolderLoad load) {
    const uint32_t experts = 64u * cards, top_k = 6u, layers = 3u;
    std::string text = "holders 3 " + std::to_string(experts) + " " + std::to_string(cards) + "\n";
    for (uint32_t l = 0u; l < layers; ++l) {
        for (uint32_t i = 0u; i < 2u * cards; ++i) {
            const uint32_t e = (i * 7u + l) % experts;
            text += std::to_string(l) + " " + std::to_string(e) + " " + std::to_string((e + 1u + i % (cards - 1u)) % cards) + "\n";
        }
    }
    ex::HolderList hl;
    std::string err;
    check(parse(text, hl, &err, 8u), "random list: " + err);
    const uint32_t rows = 6u * chats;
    std::vector<int32_t> ids(size_t(rows) * top_k);
    std::geometric_distribution<int> hot(0.08);
    for (auto& id : ids) id = static_cast<int32_t>(std::min<int>(hot(rng), static_cast<int>(experts) - 1));
    for (uint32_t l = 0u; l < layers; ++l) {
        const std::vector<int> run = runner_of(hl, l, ids, rows, top_k, load);
        std::vector<int32_t> mine = ids;  // another card's copy of the same routes
        check(runner_of(hl, l, mine, rows, top_k, load) == run, "cards agree with no message");
        std::vector<uint32_t> present(experts, 0u);
        for (int32_t id : ids) present[static_cast<uint32_t>(id)] = 1u;
        for (uint32_t e = 0u; e < experts; ++e) {
            const int idx = hl.copied_index(l, e);
            const bool ok_card = run[e] == static_cast<int>(e % cards) ||
                                 (idx >= 0 && run[e] == static_cast<int>(hl.entries[static_cast<size_t>(idx)].extra));
            check(present[e] ? ok_card : run[e] == -1, "exactly one holder runs each present expert, none an absent one");
        }
    }
}

void test_random_counts() {
    std::mt19937 rng(7u);
    const uint32_t cards_list[] = {2u, 4u, 8u};
    for (uint32_t cards : cards_list) {
        for (uint32_t chats = 1u; chats <= 24u; ++chats) {
            one_case(rng, cards, chats, ex::HolderLoad::kExperts);
            one_case(rng, cards, chats, ex::HolderLoad::kRows);
        }
    }
}

}  // namespace

int main() {
    test_list_reads();
    test_list_refusals();
    test_planted_choice();
    test_zero_rows_and_evicted();
    test_rows_load();
    test_random_counts();
    std::printf("core_holder_plan: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
