// The last prompt row probe on the serving path (banz/core/prompt_last_probe.hpp, BANZ_PROMPT_LAST_PROBE=1): a
// greedy chat with prefix reuse off (the case where the last row brings only its greedy pick back) still prints one
// line for its prompt, with the prompt's length and the pick the chat then answers with. Its own binary, so prefix
// reuse stays off (read once per process).
#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;

constexpr size_t kVocab = 1000u;
int              g_checks = 0, g_fails = 0;
std::vector<std::string> g_lines;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

void keep_line(const std::string& line) { g_lines.push_back(line); }

// One slot; a row that wants logits gets token + 1 as its best score, a greedy row gets token + 1 as its pick.
class FakeGreedyStepper final : public sv::BatchStepper {
public:
    size_t logit_rows = 0u;
    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            ++logit_rows;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::string enqueue(uint64_t id, const std::vector<int32_t>& prompt) {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":2,\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[],"
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

void test_greedy_chat_prints_its_last_row() {
    FakeGreedyStepper               stepper;
    sv::Wire                        wire([](const std::string&) {});
    sv::Inbox                       inbox(wire, true, false);
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 1u;
    cfg.max_positions = 1200u;
    sv::BatchLoop              loop(stepper, wire, inbox, kVocab, cfg);
    std::vector<int32_t>       prompt;
    for (int32_t t = 0; t < 40; ++t) prompt.push_back(100 + t);
    inbox.line(enqueue(1u, prompt));
    for (int i = 0; i < 64; ++i) {
        check(loop.tick(), "probe: tick ok");
        if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
    check(g_lines.size() == 1u, "probe: a greedy chat with reuse off prints one line, got " +
                                    std::to_string(g_lines.size()));
    if (g_lines.size() != 1u) return;
    check(g_lines[0].find("req=1 len=40 best=140:10 ") != std::string::npos,
          "probe: the line names the prompt length and the last row's pick: " + g_lines[0]);
}

}  // namespace

int main() {
    ::unsetenv("BANZ_DSV41_PREFIX_REUSE");
    ::setenv("BANZ_PROMPT_LAST_PROBE", "1", 1);
    banz::core::last_row_sink() = keep_line;
    test_greedy_chat_prints_its_last_row();
    std::printf("test_dsv41_last_row_probe: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
