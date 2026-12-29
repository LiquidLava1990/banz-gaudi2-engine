// SPDX-License-Identifier: Apache-2.0
// CTest test_core_draft_drawn: chats that draw their words and check the drafts of a row decoder's drafter
// (core/decoder/decoder_drafts.hpp, BANZ_CORE_DRAFT_DRAWN) keep exactly the shares of drawing without drafts. A made up
// model whose logits after a word are known runs through the whole serve loop, request lines in and frames out; the
// shares are held by chi square against chances written out here in FP64, for the loop without drafts and with them:
// one chat and eight with a setting each, greedy chats beside drawn ones, the first word, and an end token inside a draft.
#include "banz/core/decoder/decoder_drafts.hpp"
#include "banz/core/serve/batch_loop.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace cs  = banz::core::serve;
namespace dec = banz::core::decoder;

constexpr uint32_t kVocab = 300u, kRows = 6u, kChats = 8u, kBlock = 8u;
constexpr int32_t  kEnd = 299;  // an end token: after row 5 one word in seven
int                g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failed;
}

// Row r after word t: r = t % kRows. One sure word, a slope, a nearly flat row, ties of four, few words, two words.
float logit_of(uint32_t r, uint32_t rank) {
    const float x = float(rank);
    switch (r) {
        case 0u: return rank == 0u ? 14.0f : 9.0f - 0.35f * x;
        case 1u: return 12.0f - 0.12f * x;
        case 2u: return 3.0f - 0.004f * x;
        case 3u: return 10.0f - 0.5f * float(rank / 4u);
        case 4u: return rank < 5u ? 18.0f - 0.4f * x : 4.0f - 0.01f * x;
        default: return rank < 2u ? 11.0f - 0.7f * x : 6.0f - 0.03f * x;
    }
}
const std::vector<float>& row_after(int32_t tok) {
    static const auto rows = [] {
        std::array<std::vector<float>, kRows> out;
        for (uint32_t r = 0u; r < kRows; ++r) {
            out[r].resize(kVocab);
            for (uint32_t k = 0u; k < kVocab; ++k) {
                out[r][(k * 181u + 37u * r + 5u) % (kVocab - 1u)] = banz_topk::bf16_to_f32(banz_topk::f32_to_bf16_rne(logit_of(r, k)));
            }
            out[r][size_t(kEnd)] = r == 5u ? 9.5f : -20.0f;
        }
        return out;
    }();
    return rows[uint32_t(tok) % kRows];
}

struct Setting {
    double  temperature = 1.0;
    int32_t top_k       = 0;
    double  top_p       = 1.0;
};
// The makers' common form, then the edges: one word left by top_k and by top_p, a cut inside a tie, none at all.
const std::array<Setting, kChats> kSettings{{{1.0, 64, 0.95}, {1.0, 0, 0.95}, {0.7, 20, 0.8}, {1.0, 6, 1.0},
                                             {1.3, 40, 0.9}, {1.0, 1, 1.0}, {1.0, 0, 0.01}, {1.0, 64, 1.0}}};

// The chances after row `r` under `s`: the 64 best, top_k with the words equal to its last one, top_p over what
// is left, cut at the lower id of a tie.
std::map<int32_t, double> law(uint32_t r, const Setting& s) {
    const std::vector<float>& row = row_after(int32_t(r));
    std::vector<std::pair<double, int32_t>> w;
    for (size_t i = 0u; i < row.size(); ++i) w.push_back({-double(row[i]) / s.temperature, int32_t(i)});
    std::sort(w.begin(), w.end());
    w.resize(std::min<size_t>(w.size(), 64u));
    while (s.top_k > 0 && w.size() > size_t(s.top_k) && w.back().first > w[size_t(s.top_k) - 1u].first) w.pop_back();
    double total = 0.0, run = 0.0;
    for (const auto& x : w) total += std::exp(w[0].first - x.first);
    size_t n = 0u;
    while (n < w.size() && (n == 0u || run < s.top_p * total * (1.0 - 1e-9))) run += std::exp(w[0].first - w[n++].first);
    std::map<int32_t, double> out;
    for (size_t i = 0u; i < n; ++i) out[w[i].second] = std::exp(w[0].first - w[i].first) / run;
    return out;
}

using Counts = std::array<std::map<int32_t, uint64_t>, kRows>;

// Chi square of `got` against `want` as a normal score (Wilson and Hilferty); cells under 5 expected words share one.
double shares_score(const std::map<int32_t, uint64_t>& got, const std::map<int32_t, double>& want, uint64_t n) {
    double     chi = 0.0, few_e = 0.0, few_o = 0.0;
    int        cells = 0;
    const auto add   = [&](double o, double e) { chi += (o - e) * (o - e) / e, ++cells; };
    for (const auto& [tok, p] : want) {
        const auto   it = got.find(tok);
        const double o = it == got.end() ? 0.0 : double(it->second), e = p * double(n);
        if (e >= 5.0) add(o, e);
        else few_e += e, few_o += o;
    }
    if (few_e >= 1.0) add(few_o, few_e);
    if (cells < 2) return 0.0;
    const double d = double(cells - 1), h = 2.0 / (9.0 * d);
    return (std::cbrt(chi / d) - (1.0 - h)) / std::sqrt(h);
}

struct Judged { uint64_t words = 0u, outside = 0u; double worst = -99.0; };
Judged judge(const Counts& got, const Setting& s) {
    Judged j;
    for (uint32_t r = 0u; r < kRows; ++r) {
        const auto want = law(r, s);
        uint64_t   n    = 0u;
        for (const auto& [tok, c] : got[r]) n += c, j.outside += want.count(tok) ? 0u : c;
        j.words += n;
        if (n >= 200u) j.worst = std::max(j.worst, shares_score(got[r], want, n));
    }
    return j;
}

class KnownStep final : public cs::BatchStepper {
public:
    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out, std::string&) override {
        out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) if (rows[i].want_logits) out[i] = row_after(rows[i].token);
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 64ull << 30u; }
    uint32_t max_verify_depth() const override { return kBlock - 1u; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
};

// A poor guesser: the model's row with every logit of an odd word lowered, so its best word is often not the model's.
int32_t guess(int32_t prev) {
    const std::vector<float>& row  = row_after(prev);
    int32_t                   best = 0;
    const auto                z    = [&](int32_t t) { return row[size_t(t)] - ((t & 1) != 0 ? 0.8f : 0.0f); };
    for (int32_t t = 1; t < int32_t(kVocab); ++t) if (z(t) > z(best)) best = t;
    return best;
}
bool draft(std::span<const dec::DraftSeat> seats, uint32_t depth, std::vector<std::vector<int32_t>>& out, std::string*) {
    out.assign(seats.size(), {});
    for (size_t s = 0u; s < seats.size(); ++s) {
        for (int32_t t = seats[s].token; out[s].size() < depth;) out[s].push_back(t = guess(t));
    }
    return true;
}

std::string field(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\":");
    if (at == std::string::npos) return "";
    const size_t from = at + key.size() + 3u;
    return line.substr(from, line.find_first_of(",}", from) - from);
}

// A serve session over the made up model. `got`: each chat's words by the row before them, an end token among them.
struct Session {
    KnownStep                      step;
    dec::DecoderDrafts             drafts{*cs::draft_rows::parse("1:8,2:5"), 64u, draft};
    cs::SpecDecoder                spec{step, drafts, drafts.policy(), dec::DecoderDrafts::switches()};
    std::map<uint64_t, int32_t>    last;
    std::map<uint64_t, Counts>     got;
    std::map<uint64_t, std::vector<int32_t>> text;
    uint64_t                       stops = 0u;
    std::string                    fault;
    cs::Wire                       wire{[this](const std::string& l) { take(l); }};
    cs::Inbox                      inbox{wire, true};
    std::unique_ptr<cs::BatchLoop> loop;

    explicit Session(bool drafted, bool ends = false) {
        cs::sched::SchedConfig cfg;
        cfg.max_slots = kChats, cfg.max_positions = 1u << 20u;
        loop = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        cs::ModelFacts facts;
        if (ends) facts.end_tokens = {kEnd};
        loop->set_model_facts(std::move(facts));
        if (drafted) drafts.draft_drawn(cs::draft_drawn::Mode::kOn), loop->set_speculation(&spec);
    }
    void count(uint64_t chat, int32_t t) {
        ++got[chat][uint32_t(last[chat]) % kRows][t];
        last[chat] = t;
    }
    void take(const std::string& l) {
        const std::string id = field(l, "id"), tok = field(l, "tok");
        if (l.find("\"error\"") != std::string::npos && fault.empty()) fault = l;
        if (id.empty()) return;
        const uint64_t chat = std::stoull(id);
        if (!tok.empty()) count(chat, std::stoi(tok)), text[chat].push_back(std::stoi(tok));
        else if (l.find("\"stop\"") != std::string::npos) count(chat, kEnd), ++stops;
    }
    void ask(uint64_t id, int32_t prompt_end, const Setting& s, uint64_t seed, uint32_t words) {
        last[id] = prompt_end;
        char line[300];
        std::snprintf(line, sizeof(line), "{\"cmd\":\"enqueue\",\"req_id\":%llu,\"prompt_ids\":[7,9,%d],\"max_tokens\":%u,\"temperature\":%g,"
                      "\"top_k\":%d,\"top_p\":%g,\"seed\":%llu}", (unsigned long long)id, prompt_end, words, s.temperature, s.top_k, s.top_p,
                      (unsigned long long)seed);
        inbox.line(line);
    }
    bool finish() {
        while (loop->tick()) if (loop->scheduler().empty() && loop->pending_count() == 0u) return fault.empty();
        return false;
    }
};

void verdict(const std::string& how, const Setting& s, const Judged& j, uint64_t want) {
    char t[240];
    std::snprintf(t, sizeof(t), "%s, T %g top_k %d top_p %g: %llu words, %llu outside, worst share score %.2f", how.c_str(), s.temperature,
                  s.top_k, s.top_p, (unsigned long long)j.words, (unsigned long long)j.outside, j.worst);
    check((want == 0u || j.words == want) && j.outside == 0u && j.worst < 4.5, t);
}
void drafts_ran(const Session& s, const std::string& how) {
    const cs::SpecStats& n = s.spec.stats();
    check(n.accepted > 100u && n.accepted < n.drafted, how + ": drafts kept and refused, " + cs::format_mtp_stats(n));
}

void side_by_side(bool drafted, uint32_t chats, uint32_t words) {
    const std::string how = std::to_string(chats) + (chats == 1u ? " chat, " : " chats, ") + (drafted ? "drafts" : "no drafts");
    Session           s(drafted);
    for (uint32_t c = 0u; c < chats; ++c) s.ask(c + 1u, int32_t(c), kSettings[c], 1225u + c, words);
    if (!s.finish()) return check(false, how + ": the session ended: " + s.fault);
    for (uint32_t c = 0u; c < chats; ++c) verdict(how, kSettings[c], judge(s.got[c + 1u], kSettings[c]), words);
    if (drafted) drafts_ran(s, how);
}

// Greedy chats (even places) beside drawn ones: the greedy texts are those without drafts, the drawn ones keep their shares.
void greedy_beside(uint32_t words) {
    Session p(false), s(true);
    for (Session* one : {&p, &s}) {
        for (uint32_t c = 0u; c < 6u; ++c) one->ask(c + 1u, int32_t(c), c % 2u == 0u ? Setting{0.0, 0, 1.0} : kSettings[c / 2u], 77u + c, words);
        if (!one->finish()) return check(false, "greedy beside drawn: the session ended: " + one->fault);
    }
    for (uint32_t c = 0u; c < 6u; ++c) {
        if (c % 2u == 0u) check(p.text[c + 1u].size() == words && p.text[c + 1u] == s.text[c + 1u], "a greedy chat beside drawn ones keeps its text");
        else verdict("drawn beside greedy", kSettings[c / 2u], judge(s.got[c + 1u], kSettings[c / 2u]), words);
    }
    drafts_ran(s, "greedy beside drawn");
}

// Short chats, a seed each: their first word, and an end token that ends a chat inside its draft, counted as a word.
void ends_and_firsts(bool drafted, uint32_t chats, uint32_t words) {
    const std::string how = std::string(words == 1u ? "first word" : "up to an end token") + (drafted ? ", drafts" : ", no drafts");
    Session           s(drafted, true);
    for (uint32_t c = 0u; c < chats; ++c) s.ask(c + 1u, int32_t(c % kRows), kSettings[c % 2u], c, words);
    if (!s.finish()) return check(false, how + ": the session ended: " + s.fault);
    for (uint32_t k = 0u; k < 2u; ++k) {
        Counts sum;
        for (uint32_t c = k; c < chats; c += 2u) {
            for (uint32_t r = 0u; r < kRows; ++r) for (const auto& [t, n] : s.got[c + 1u][r]) sum[r][t] += n;
        }
        verdict(how, kSettings[k], judge(sum, kSettings[k]), 0u);
    }
    check(s.stops > chats / 100u, how + ": " + std::to_string(s.stops) + " chats ended by the token");
    if (drafted && words > 1u) drafts_ran(s, how);
}

// The switch's words, and the turns: chats that follow others change the side, chats that join do not.
void switch_and_turns() {
    namespace dd = cs::draft_drawn;
    std::string err;
    const auto  read = [&err](const char* v) { return ::setenv("BANZ_CORE_DRAFT_DRAWN", v, 1), dd::from_env(err); };
    check(read("") == dd::Mode::kOff && read("0") == dd::Mode::kOff && err.empty() && read("1") == dd::Mode::kOn && read("turns") == dd::Mode::kTurns &&
              err.empty() && read("2") == dd::Mode::kOff && !err.empty(), "the switch's words, a misspelt one is off with the reason");
    ::unsetenv("BANZ_CORE_DRAFT_DRAWN");
    check(dd::from_env(err) == dd::Mode::kOff && err.empty(), "unset: off");
    dd::Side one, turns;
    one.set(dd::Mode::kOn), turns.set(dd::Mode::kTurns);
    std::string got;
    for (const std::vector<uint64_t>& chats : std::vector<std::vector<uint64_t>>{{1u}, {1u}, {2u}, {2u, 3u}, {3u}, {4u, 5u}, {6u}}) {
        one.step(chats), turns.step(chats);
        got += turns.on() ? '1' : '0';
    }
    check(one.on() && got == "0011101", "turns: " + got);
}

}  // namespace

// test_core_draft_drawn [WORDS a chat] [PART]: every part by default.
int main(int argc, char** argv) {
    const auto words = uint32_t(argc > 1 ? std::atoi(argv[1]) : 20000);
    const int  part  = argc > 2 ? std::atoi(argv[2]) : -1;
    const std::vector<std::function<void()>> parts{
        [&] { side_by_side(false, kChats, words); },
        [&] { side_by_side(true, 1u, words); },
        [&] { side_by_side(true, kChats, words); },
        [&] { greedy_beside(words); },
        [&] { ends_and_firsts(true, words, 1u); },
        [&] { ends_and_firsts(false, words / 2u, 24u); },
        [&] { ends_and_firsts(true, words / 2u, 24u); },
        [&] { switch_and_turns(); },
    };
    for (size_t i = 0u; i < parts.size(); ++i) if (part < 0 || size_t(part) == i) parts[i]();
    std::printf("SUMMARY draft_drawn: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
