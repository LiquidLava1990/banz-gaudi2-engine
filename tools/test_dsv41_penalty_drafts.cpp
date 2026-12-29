// SPDX-License-Identifier: Apache-2.0
// test_dsv41_penalty_drafts: the DeepSeek runner never applies presence, frequency or repetition penalties (serve.hpp
// sample() and greedy() take none); a penalty only turned drafting off (SpecDecoder::depth), so such requests ran one
// row a step at about 37 tok/s. BANZ_DSV41_PENALTY_DRAFTS=1 keeps drafts on for them: same tokens as the request
// without a penalty, drafted path. Default off keeps today's one row path. No card.

#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr size_t kVocab = 256u;

// Greedy target is token + 1; records the widest decode step.
class SpyStepper final : public sv::BatchStepper {
public:
    size_t widest_decode = 0u;
    size_t steps         = 0u;

    uint32_t max_verify_depth() const override { return 5u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool,
                    std::vector<std::vector<float>>& logits, std::string&) override {
        if (steps++ > 0u && rows.size() > widest_decode) widest_decode = rows.size();
        logits.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits[i].assign(kVocab, -5.0f);
            logits[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded, bool,
                            std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy,
                            std::vector<sv::TopkRow>& topk, std::string& err) override {
        if (!step_batch(rows, padded, false, logits, err)) return false;
        greedy.assign(rows.size(), -1);
        topk.assign(rows.size(), sv::TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (rows[i].want_greedy) greedy[i] = (rows[i].token + 1) % int32_t(kVocab);
        }
        return true;
    }
};

// Drafts the true continuation (token + 1, + 2, ...), so every draft is accepted.
class ChainDrafts final : public sv::DraftSource {
public:
    bool draft(uint32_t, int32_t, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 1u; i <= depth; ++i) out.push_back((anchor + int32_t(i)) % int32_t(kVocab));
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
};

std::string enqueue(const std::string& extra) {
    return std::string("{\"cmd\":\"enqueue\",\"req_id\":1,\"prompt_ids\":[10,11,12,13,14,15,16,17],\"max_tokens\":16") +
           ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0" +
           ",\"prefix_block_hashes\":[],\"levers\":{}" + extra + "}";
}

struct Run {
    std::string tokens;         // every "tok":N in order
    size_t      widest_decode;  // most rows in one decode step (1 = no drafts)
};

std::string tokens_of(const std::vector<std::string>& frames) {
    std::string out;
    for (const std::string& f : frames) {
        for (size_t at = f.find("\"tok\":"); at != std::string::npos; at = f.find("\"tok\":", at + 6u)) {
            const size_t end = f.find_first_of(",}", at + 6u);
            out += f.substr(at + 6u, end - at - 6u) + " ";
        }
    }
    return out;
}

Run serve_one(const std::string& extra) {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&frames](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    SpyStepper                      stepper;
    ChainDrafts                     drafts;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 4u;
    cfg.max_positions = 512u;
    sv::BatchLoop   loop(stepper, wire, inbox, kVocab, cfg);
    sv::SpecDecoder spec(stepper, drafts, sv::mtp::parse_mtp_config("5"), sv::spec_switches());
    loop.set_speculation(&spec);
    inbox.line(enqueue(extra));
    for (int i = 0; i < 64; ++i) {
        if (!loop.tick()) break;
        if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
    return Run{tokens_of(frames), stepper.widest_decode};
}

void check_penalty(const char* kind, const std::string& extra, const Run& plain, bool flag_on) {
    const Run pen = serve_one(extra);
    const std::string tag = std::string(flag_on ? "flag on: " : "flag off: ") + kind;
    check(!pen.tokens.empty() && pen.tokens == plain.tokens, tag + " gives the no-penalty tokens");
    if (flag_on) {
        check(pen.widest_decode > 1u, tag + " takes the drafted path (widest step " +
                                          std::to_string(pen.widest_decode) + " rows)");
    } else {
        check(pen.widest_decode == 1u, tag + " stays on the one row path as today (widest step " +
                                           std::to_string(pen.widest_decode) + " rows)");
    }
}

void run_all(bool flag_on) {
    const Run plain = serve_one("");
    check(plain.widest_decode > 1u, "no penalty: drafted path (control)");
    check_penalty("presence 0.5", ",\"presence_penalty\":0.5", plain, flag_on);
    check_penalty("frequency 0.5", ",\"frequency_penalty\":0.5", plain, flag_on);
    check_penalty("repetition 1.1", ",\"repetition_penalty\":1.1", plain, flag_on);
}

}  // namespace

int main() {
    unsetenv("BANZ_DSV41_PENALTY_DRAFTS");
    run_all(false);
    setenv("BANZ_DSV41_PENALTY_DRAFTS", "1", 1);
    run_all(true);
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
