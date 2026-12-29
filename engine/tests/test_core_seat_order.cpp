// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SEATS_BY_READ (banz/core/serve/seat_order.hpp) in the request loop: chats that wait together take their
// seats in the order they are read. A fake stepper notes every step's writers and the seats taken; a gap step is one
// whose writers have a seated chat between them that does not write (a card then runs the rows one by one). No card.
#include "banz/core/serve/batch_loop.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;

constexpr const char* kSwitch = "BANZ_CORE_SEATS_BY_READ";
constexpr uint32_t    kPiece = 4096u, kSeats = 8u;
constexpr size_t      kVocab = 256u;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

class NotingStepper final : public cs::BatchStepper {
public:
    std::vector<uint32_t> firsts;  // prompt lengths in the order their first words came
    size_t                gaps = 0u, steps = 0u;
    uint64_t              taken = 0u;  // the seats with a chat

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     seat_chat(uint32_t seat, const cs::Request&, const std::string&, std::string&) override {
        taken |= 1ull << seat;
        return true;
    }
    void seat_left(uint32_t seat) override { taken &= ~(1ull << seat); }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        std::vector<uint32_t> per(kSeats, 0u);
        for (const cs::BatchRow& r : rows) ++per[r.slot_id];
        uint64_t writers = 0u;
        for (uint32_t s = 0u; s < kSeats; ++s) writers |= per[s] == 1u ? 1ull << s : 0u;
        const uint64_t below = writers == 0u ? 0u : (1ull << (63 - __builtin_clzll(writers))) - 1u;
        gaps += (taken & ~writers & below) != 0u ? 1u : 0u;
        ++steps;
        out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            if (per[rows[i].slot_id] > 1u) firsts.push_back(uint32_t(rows[i].position) + 1u);
            out[i].assign(kVocab, 0.0f);
            out[i][11u] = 10.0f;
        }
        return true;
    }
};

std::string enqueue(uint64_t id, uint32_t len, uint32_t tokens) {
    std::string ids;
    for (uint32_t i = 0u; i < len; ++i) ids += (i == 0u ? "" : ",") + std::to_string(20u + (i * 7u + uint32_t(id) * 31u) % 200u);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids + "],\"max_tokens\":" +
           std::to_string(tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]," +
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

struct Rig {
    NotingStepper                  step;
    size_t                         done = 0u;
    cs::Wire                       wire{[this](const std::string& l) { done += l.find("\"done\":true") != std::string::npos; }};
    cs::Inbox                      inbox{wire, true, false};
    std::unique_ptr<cs::BatchLoop> loop;

    Rig(const char* value, bool shortest, uint32_t piece = kPiece) {
        cs::sched::SchedConfig cfg{};
        cfg.max_slots = kSeats;
        cfg.max_positions = 65536u;
        cfg.max_slot_prefill_chunk = cfg.solo_prefill_budget = cfg.concurrent_prefill_budget = piece;
        cfg.shortest_remaining_prefill_first = shortest;
        cfg.ends_apart                       = true;
        if (value != nullptr) ::setenv(kSwitch, value, 1);
        loop = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        ::unsetenv(kSwitch);
    }
    // The first chat reads alone; the others come while it reads.
    void run(const std::vector<uint32_t>& lens, uint32_t tokens) {
        for (size_t i = 0u; i < lens.size(); ++i) {
            inbox.line(enqueue(i + 1u, lens[i], tokens));
            if (i == 0u) check(loop->tick(), "first tick");
        }
        for (int i = 0; i < 4000 && !(loop->scheduler().empty() && loop->pending_count() == 0u); ++i) {
            check(loop->tick(), "tick ok");
        }
        check(done == lens.size(), "every chat ends: " + std::to_string(done));
    }
};

// The eight work prompts of session cu3 in the order its core arm's requests came.
const std::vector<uint32_t> kWork = {3605u, 4250u, 3795u, 4248u, 4265u, 4292u, 4117u, 4268u};

void test_no_gap_with_switch() {
    Rig off(nullptr, true), zero("0", true), on("1", true);
    off.run(kWork, 24u);
    zero.run(kWork, 24u);
    on.run(kWork, 24u);
    std::printf("gap steps off %zu, on %zu of %zu\n", off.step.gaps, on.step.gaps, on.step.steps);
    check(off.step.gaps > 0u, "without the switch the arrival order leaves gaps");
    check(zero.step.gaps == off.step.gaps && zero.step.firsts == off.step.firsts, "0 is off");
    check(on.step.gaps == 0u, "with the switch no writer sits behind a reader");
    check(on.step.firsts == off.step.firsts, "the chats are read in the same order");
    check(on.step.steps == off.step.steps, "in as many steps");
}

void test_queue_keeps_its_order() {
    std::vector<uint32_t> lens = {3605u};
    for (uint32_t i = 0u; i < 11u; ++i) lens.push_back(4300u - 10u * i);  // the shortest came last
    Rig on("1", true);
    on.run(lens, 24u);
    std::vector<uint32_t> first(on.step.firsts.begin(), on.step.firsts.begin() + kSeats);
    for (size_t i = 8u; i < lens.size(); ++i) {
        for (const uint32_t len : first) check(len != lens[i], "a later chat takes no earlier chat's seat");
    }
}

// Prompts read in turn, a piece each (a loop without shortest first): they end by their number of pieces, so the shortest
// first in the low seats leaves no gap either. Chats of one to five pieces, the shortest came last.
void test_read_in_turn() {
    const std::vector<uint32_t> lens = {900u, 9000u, 7000u, 5000u, 4500u, 3000u, 2500u, 1500u};
    for (const std::vector<uint32_t>& chats : {lens, kWork}) {
        Rig off(nullptr, false, 2048u), on("1", false, 2048u);
        off.run(chats, 24u);
        on.run(chats, 24u);
        std::printf("in turn: gap steps off %zu, on %zu of %zu\n", off.step.gaps, on.step.gaps, on.step.steps);
        check(off.step.gaps > 0u, "in turn, without the switch: the arrival order leaves gaps");
        check(on.step.gaps == 0u, "in turn, with the switch: no writer sits behind a reader");
        check(on.step.steps == off.step.steps, "in turn: in as many steps");
    }
}

}  // namespace

int main() {
    test_no_gap_with_switch();
    test_queue_keeps_its_order();
    test_read_in_turn();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
