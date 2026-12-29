// SPDX-License-Identifier: Apache-2.0
// The serve scheduler's two piece rules a model's card may ask for (banz/core/serve/batch_sched.hpp): SchedConfig::beside
// cuts a read step while chats wait to write, SchedConfig::ends_apart keeps a longer prompt out of a step that ends a
// shorter one. Both off by default, then the plans are the old ones. Host only, no model.
#include "banz/core/serve/batch_sched.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace sc = banz::core::serve::sched;
using banz::core::rw::StepKind;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s\n", what);
}

sc::SchedConfig config() {
    sc::SchedConfig c{};
    c.max_slots           = 8u;
    c.max_positions       = 1u << 20;
    c.solo_prefill_budget = c.concurrent_prefill_budget = 4096u;
    c.shortest_remaining_prefill_first = true;
    return c;
}

// `writers` writing chats and one reader of `prompt` tokens; the rows a step of `kind` reads.
uint32_t rows_read(const sc::SchedConfig& cfg, uint32_t writers, uint32_t prompt, StepKind kind) {
    sc::BatchScheduler s(cfg);
    for (uint32_t i = 0u; i < writers; ++i) (void)s.admit(i + 1u, 8u, 64u, 0u, -1, nullptr, 8u);
    (void)s.admit(99u, prompt, 64u);
    return s.plan_step(writers, 8192u, kind).scheduled_prefill_tokens;
}

void beside_writers() {
    auto cfg = config();
    check(rows_read(cfg, 2u, 9000u, StepKind::kRead) == 4096u, "off: a read step takes the whole budget");
    cfg.beside = {4u, 1024u, 512u};
    check(rows_read(cfg, 0u, 9000u, StepKind::kRead) == 4096u, "nobody waits to write: the whole budget");
    check(rows_read(cfg, 1u, 9000u, StepKind::kRead) == 1024u, "one writer: the few rows");
    check(rows_read(cfg, 4u, 9000u, StepKind::kRead) == 1024u, "the last count of few");
    check(rows_read(cfg, 5u, 9000u, StepKind::kRead) == 512u, "more writers: the other rows");
    check(rows_read(cfg, 5u, 300u, StepKind::kRead) == 300u, "a short prompt is not filled up");
    check(rows_read(cfg, 5u, 9000u, StepKind::kMixed) == 4096u, "a mixed step is not cut by it");
    cfg.beside = {4u, 0u, 512u};
    check(rows_read(cfg, 2u, 9000u, StepKind::kRead) == 4096u, "0 rows: no cut");
}

std::vector<uint32_t> pieces(const sc::SchedConfig& cfg, const std::vector<uint32_t>& prompts) {
    sc::BatchScheduler s(cfg);
    uint64_t id = 0u;
    for (uint32_t p : prompts) (void)s.admit(++id, p, 64u);
    std::vector<uint32_t> rows;
    for (const auto& p : s.plan_step().prefills) rows.push_back(p.chunk_len);
    return rows;
}

void ends_apart() {
    using Rows = std::vector<uint32_t>;
    auto cfg = config();
    check(pieces(cfg, {9000u, 100u}) == Rows{100u, 3996u}, "off: the step is filled with the longer prompt");
    cfg.ends_apart = true;
    check(pieces(cfg, {9000u, 100u}) == Rows{100u}, "a step that ends a prompt starts no piece that does not");
    check(pieces(cfg, {200u, 100u}) == Rows{100u, 200u}, "two prompts that both end share it");
    check(pieces(cfg, {9000u, 8000u}) == Rows{4096u}, "no prompt ends: one whole piece");
    check(pieces(cfg, {9000u}) == Rows{4096u}, "a lone reader is not touched");
}

// Three chats write, one reads a prompt of 100,000 tokens, and a fourth writer asks its next question of 1,000: the steps
// until that question is read, 64 rows of prompts a step.
uint32_t steps_of_a_question(uint32_t shortest_beside) {
    sc::SchedConfig cfg{};
    cfg.max_slots = 8u, cfg.max_positions = 1u << 20;
    cfg.solo_prefill_budget = 256u, cfg.concurrent_prefill_budget = 64u;
    cfg.shortest_beside     = shortest_beside;
    sc::BatchScheduler s(cfg);
    for (uint32_t i = 0u; i < 3u; ++i) (void)s.admit(i + 1u, 8u, 64u, 0u, -1, nullptr, 8u);
    uint32_t question = 0u;
    (void)s.admit(50u, 100000u, 64u);
    (void)s.admit(51u, 1000u, 64u, 0u, -1, &question);
    for (uint32_t n = 1u; n < 100u; ++n) {
        for (const auto& p : s.plan_step(3u, 257u).prefills) s.commit_prefill(p.slot_id, p.chunk_len);
        if (s.slot(question).state == sc::SlotState::kDecode) return n;
    }
    return 100u;
}

// The same with a new question as soon as one is read: the rows of the long prompt read in 400 steps.
uint32_t long_rows_beside_questions(uint32_t shortest_beside) {
    sc::SchedConfig cfg{};
    cfg.max_slots = 8u, cfg.max_positions = 1u << 20;
    cfg.solo_prefill_budget = 256u, cfg.concurrent_prefill_budget = 64u;
    cfg.shortest_beside     = shortest_beside;
    sc::BatchScheduler s(cfg);
    for (uint32_t i = 0u; i < 3u; ++i) (void)s.admit(i + 1u, 8u, 64u, 0u, -1, nullptr, 8u);
    uint32_t deep = 0u;
    uint64_t id   = 100u;
    (void)s.admit(50u, 100000u, 64u, 0u, -1, &deep);
    for (uint32_t i = 0u; i < 4u; ++i) (void)s.admit(++id, 1000u, 64u);
    for (uint32_t n = 0u; n < 400u; ++n) {
        for (const auto& p : s.plan_step(3u, 257u).prefills) {
            s.commit_prefill(p.slot_id, p.chunk_len);
            if (p.is_final_chunk && s.release(p.slot_id)) (void)s.admit(++id, 1000u, 64u);
        }
    }
    return s.slot(deep).prefilled;
}

// Questions of like length are read in the order they came, whatever their seats; a much shorter one goes before them.
void first_come_among_like() {
    sc::SchedConfig cfg{};
    cfg.max_slots = 8u, cfg.max_positions = 1u << 20;
    cfg.solo_prefill_budget = 256u, cfg.concurrent_prefill_budget = 64u, cfg.shortest_beside = 4u;
    sc::BatchScheduler s(cfg);
    (void)s.admit(1u, 8u, 64u, 0u, 0, nullptr, 8u);
    (void)s.admit(50u, 100000u, 64u, 0u, 1);
    (void)s.admit(51u, 1000u, 64u, 0u, 5);
    (void)s.admit(52u, 990u, 64u, 0u, 2);
    check(s.plan_step(1u, 257u).prefills.at(0).req_id == 51u, "the question that came first goes first, not the lowest seat or the last few rows");
    (void)s.admit(53u, 100u, 64u, 0u, 3);
    check(s.plan_step(1u, 257u).prefills.at(0).req_id == 53u, "a much shorter one goes before both");
}

// A rule that weighs prompts against writers sees the load and has the word: whose rows, and how many.
void a_prompt_s_turn() {
    sc::SchedConfig cfg{};
    cfg.max_slots = 8u, cfg.max_positions = 1u << 20;
    cfg.solo_prefill_budget = 256u, cfg.concurrent_prefill_budget = 64u;
    sc::BatchScheduler s(cfg);
    (void)s.admit(1u, 8u, 64u, 0u, 0, nullptr, 8u);
    check(s.prompt_load().oldest == 0u && s.prompt_load().writers == 1u, "nobody reads: no load");
    (void)s.admit(51u, 1000u, 64u, 0u, 5);
    (void)s.admit(50u, 100000u, 64u, 0u, 1, nullptr, 400u);
    const sc::PromptLoad load = s.prompt_load();
    check(load.oldest == 51u && load.oldest_read == 0u && load.rows_read == 0u && load.piece == 64u, "the prompt that came first");
    s.commit_prefill(1u, 64u), s.commit_prefill(5u, 128u), s.commit_decode(0u), s.commit_decode(0u);
    check(s.prompt_load().oldest_read == 128u && s.prompt_load().rows_read == 192u && s.prompt_load().tokens == 2u, "its rows, those of all prompts, and the tokens written");
    s.set_prompt_turn(sc::PromptTurn{0u, true, 128u});
    auto plan = s.plan_step(1u, 257u);
    check(plan.prefills.size() == 1u && plan.prefills[0].req_id == 51u && plan.prefills[0].chunk_len == 128u, "its turn: the oldest, in the larger piece");
    (void)s.admit(54u, 40u, 64u, 0u, 3);
    s.set_prompt_turn(sc::PromptTurn{0u, false, 128u});
    check(s.plan_step(1u, 257u).prefills.size() > 1u, "the end of a prompt is filled up with another one's rows");
    s.set_prompt_turn(sc::PromptTurn{0u, false, 128u, true});
    plan = s.plan_step(1u, 257u);
    check(plan.prefills.size() == 1u && plan.prefills[0].req_id == 54u && plan.prefills[0].chunk_len == 40u, "one prompt a step: its end goes alone");
    s.set_prompt_turn(sc::PromptTurn{50u, false, 128u, true});
    check(s.plan_step(1u, 257u).prefills.at(0).req_id == 50u && s.prompt_load().reads.size() == 3u, "a request the rule names goes before the oldest and the shortest");
    (void)s.release(3u);
    s.set_prompt_turn(sc::PromptTurn{0u, false, 64u});
    (void)s.admit(52u, 300u, 64u, 0u, 2);
    plan = s.plan_step(1u, 257u);
    check(plan.prefills.at(0).req_id == 52u && plan.prefills[0].chunk_len == 64u, "not its turn: the shortest, in the usual piece");
    (void)s.release(5u);
    check(s.prompt_load().oldest == 50u && s.prompt_load().oldest_read == 464u, "then the next one, with the rows it was read");
    s.set_prompt_turn(std::nullopt);
    check(s.plan_step(1u, 257u).scheduled_prefill_tokens == 64u, "no word: as set up");
}

void a_question_beside_a_long_prompt() {
    check(long_rows_beside_questions(4u) >= 100u * 64u, "questions without end leave the long prompt every fourth step");
    check(steps_of_a_question(0u) == 32u, "off: a question takes turns with the long prompt, every other step");
    check(steps_of_a_question(4u) == 21u, "on: the question is read first, every fourth step is the long prompt's");
    auto cfg = config();
    cfg.shortest_remaining_prefill_first = false, cfg.shortest_beside = 4u;
    check(pieces(cfg, {9000u, 100u}) == std::vector<uint32_t>{4096u}, "nobody writes: prompts take turns as before");
}

}  // namespace

int main() {
    beside_writers();
    ends_apart();
    a_question_beside_a_long_prompt();
    first_come_among_like();
    a_prompt_s_turn();
    std::printf("%s test_core_sched_pieces: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
