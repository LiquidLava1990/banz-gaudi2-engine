// SPDX-License-Identifier: Apache-2.0
// CTest test_core_picker_set: every token the serve loop writes at a temperature lies in its chat's own min_p, top_k,
// top_p set and is drawn with that set's chances. A made up model whose logits after token t are known (row t % kRows)
// runs through the whole loop, request lines in and frames out: chats with different settings side by side in one step,
// without drafts and with every kind of draft, the first token after a prompt apart; then the two full row draws
// (host_row.hpp, row_sampler.hpp). The sets and chances are written out here in FP64, not taken from the engine.
#include "banz/core/drafts/pair_walk.hpp"
#include "banz/core/sampling/host_row.hpp"
#include "banz/core/sampling/row_sampler.hpp"
#include "banz/core/sampling/topk64.hpp"
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/row_draw.hpp"
#include "banz/core/serve/spec_decoder.hpp"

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

namespace cs = banz::core::serve;
namespace cd = banz::core::drafts;
namespace sv = banz::spec;

constexpr uint32_t kVocab = 600u, kRows = 6u, kChats = 8u;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failed;
}

float bf16(float x) { return banz_topk::bf16_to_f32(banz_topk::f32_to_bf16_rne(x)); }

// Row r: 0 one likely word, 1 a slow slope, 2 nearly flat (the 64 best hold a small part of the mass), 3 ties of four,
// 4 five words with nearly all the mass, 5 two words and a long tail.
// A repeating text (g_sure): every row holds one word of 97 percent and one of 3, as in a text that goes round.
bool g_sure = false;
float logit_of(uint32_t r, uint32_t rank, bool sure) {
    if (sure) return rank == 0u ? 10.0f : rank == 1u ? 6.5f : -8.0f;
    const float x = float(rank);
    switch (r) {
        case 0u: return rank == 0u ? 14.0f : 9.0f - 0.35f * x;
        case 1u: return 12.0f - 0.12f * x;
        case 2u: return 3.0f - 0.002f * x;
        case 3u: return 10.0f - 0.5f * float(rank / 4u);
        case 4u: return rank < 5u ? 18.0f - 0.4f * x : 4.0f - 0.01f * x;
        default: return rank < 2u ? 11.0f - 0.7f * x : 6.0f - 0.03f * x;
    }
}

const std::vector<float>& row_after(int32_t tok) {
    static const auto make = [](bool sure) {
        std::array<std::vector<float>, kRows> out;
        for (uint32_t r = 0u; r < kRows; ++r) {
            out[r].resize(kVocab);
            for (uint32_t k = 0u; k < kVocab; ++k) out[r][(k * 1181u + 37u * r + 5u) % kVocab] = bf16(logit_of(r, k, sure));
        }
        return out;
    };
    static const std::array<std::array<std::vector<float>, kRows>, 2> rows{make(false), make(true)};
    return rows[g_sure ? 1u : 0u][uint32_t(tok) % kRows];
}

struct Setting {
    double   temperature = 1.0;
    int32_t  top_k       = 0;
    double   top_p       = 1.0;
    double   min_p       = 0.0;
    double   cap         = 0.0;  // the model's final cap, the same for every chat of a run
};

const std::array<Setting, kChats> kSettings{{{1.0, 64, 0.95, 0.0}, {1.0, 0, 0.95, 0.0}, {0.7, 20, 0.8, 0.0},
                                             {1.0, 0, 1.0, 0.05}, {1.3, 40, 0.9, 0.02}, {1.0, 0, 1.0, 0.0},
                                             {0.6, 0, 0.5, 0.0}, {1.0, 5, 1.0, 0.0}}};

// For the repeating text: each keeps both words.
const std::array<Setting, kChats> kSureSettings{{{1.0, 64, 0.99, 0.0}, {1.0, 0, 0.98, 0.0}, {1.0, 0, 1.0, 0.0},
                                                 {1.0, 0, 1.0, 0.02}, {1.1, 40, 0.99, 0.02}, {1.2, 0, 0.99, 0.0},
                                                 {0.9, 0, 1.0, 0.0}, {1.0, 5, 1.0, 0.0}}};

struct Word { double z; int32_t id; };

// The chances of `row` under `s`, best first: the `held` best words, min_p, top_k with its ties, top_p over what is
// left. `ties`: words equal to the last one inside top_p stay too (the full row draws keep them, the top 64 one not).
std::map<int32_t, double> law(const std::vector<float>& row, const Setting& s, size_t held, bool ties) {
    std::vector<Word> w;
    for (size_t i = 0u; i < row.size(); ++i) {
        const double v = s.cap > 0.0 ? s.cap * std::tanh(double(row[i]) / s.cap) : double(row[i]);
        w.push_back({v / s.temperature, int32_t(i)});
    }
    std::sort(w.begin(), w.end(), [](const Word& a, const Word& b) { return a.z != b.z ? a.z > b.z : a.id < b.id; });
    w.resize(std::min(held, w.size()));
    const double best = w[0].z;
    while (s.min_p > 0.0 && w.back().z < best + std::log(s.min_p)) w.pop_back();
    if (s.top_k > 0 && size_t(s.top_k) < w.size()) {
        const double last = w[size_t(s.top_k) - 1u].z;
        while (w.back().z < last) w.pop_back();
    }
    double total = 0.0, run = 0.0;
    for (const Word& x : w) total += std::exp(x.z - best);
    size_t n = 0u;
    while (n < w.size() && (n == 0u || run < s.top_p * total * (1.0 - 1e-9))) run += std::exp(w[n++].z - best);
    while (ties && n < w.size() && w[n].z == w[n - 1u].z) run += std::exp(w[n++].z - best);
    std::map<int32_t, double> out;
    for (size_t i = 0u; i < n; ++i) out[w[i].id] = std::exp(w[i].z - best) / run;
    return out;
}

using Counts = std::map<int32_t, uint64_t>;

// Chi square of `got` against `want` as a normal score (Wilson and Hilferty); cells under 5 expected draws share one.
double shares_score(const Counts& got, const std::map<int32_t, double>& want, uint64_t n) {
    double chi = 0.0, few_e = 0.0, few_o = 0.0;
    int    cells = 0;
    const auto add = [&](double o, double e) { chi += (o - e) * (o - e) / e, ++cells; };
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

struct Judged { uint64_t draws = 0u, outside = 0u; double worst = -99.0; };

// Every word of a chat judged against the word before it. Outside: not in the set of the whole row, ties kept.
Judged judge(const std::array<Counts, kRows>& got, const Setting& s, size_t held, bool ties) {
    Judged j;
    for (uint32_t r = 0u; r < kRows; ++r) {
        uint64_t   n     = 0u;
        const auto whole = law(row_after(int32_t(r)), s, kVocab, true);
        for (const auto& [tok, c] : got[r]) n += c, j.outside += whole.count(tok) ? 0u : c;
        j.draws += n;
        if (n >= 200u) j.worst = std::max(j.worst, shares_score(got[r], law(row_after(int32_t(r)), s, held, ties), n));
    }
    return j;
}

// ---- The loop over the made up model.

class KnownStep final : public cs::BatchStepper {
public:
    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (rows[i].want_logits) out[i] = row_after(rows[i].token);
        }
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 64ull << 30u; }
    uint32_t max_verify_depth() const override { return 15u; }
    bool rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
    bool compact_tree_kv(uint32_t, int32_t, std::span<const cd::KvCompactMove>, std::string&) override { return true; }
};

enum class Drafts { kNone, kDrawn, kFixed, kGated, kTree, kWideTree, kSuffix };

bool is_tree(Drafts kind) { return kind == Drafts::kTree || kind == Drafts::kWideTree; }

cd::DraftPolicy policy_of(Drafts kind) {
    cd::DraftPolicy p;
    p.mode         = kind == Drafts::kNone ? cd::DraftMode::Off : cd::DraftMode::Fixed;
    p.fixed_nextn  = 5u;
    p.conf_gate    = kind == Drafts::kGated;
    p.tree_enabled = is_tree(kind);
    p.tree_max_rows = kind == Drafts::kWideTree ? 16u : 8u;
    return p;
}

// Drafts of a poor guesser: it reads row t % kRows with every logit of an odd word lowered.
class PoorDrafts final : public cs::DraftSource {
public:
    explicit PoorDrafts(Drafts kind) : kind_(kind) {}
    bool draft(uint32_t, int32_t, int32_t, uint32_t, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
    bool draft_batch(const std::vector<cs::DraftReq>& reqs, std::vector<cs::DraftOut>& outs, std::string&) override {
        outs.assign(reqs.size(), cs::DraftOut{});
        if (kind_ == Drafts::kSuffix) return true;
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (is_tree(kind_) && reqs[i].allow_tree) tree(reqs[i], outs[i]);
            else chain(reqs[i], outs[i]);
        }
        return true;
    }

private:
    static sv::SparseDist guess(int32_t prev, const sv::SampleShape& shape) {
        std::vector<int32_t> ids = cs::best_ids(row_after(prev), 48u);
        std::vector<float>   z;
        for (const int32_t id : ids) z.push_back(row_after(prev)[size_t(id)] - ((id & 1) ? 0.8f : 0.0f));
        sv::SparseDist q;
        sv::shape_dist(ids, z, shape, q);
        return q;
    }
    void chain(const cs::DraftReq& r, cs::DraftOut& o) const {
        int32_t prev = r.anchor;
        double  cum  = 1.0;
        const uint32_t depth = std::max(r.depth, r.max_depth);
        for (uint32_t s = 0u; s < depth; ++s) {
            sv::SparseDist q = guess(prev, r.shape);
            prev = kind_ == Drafts::kFixed ? q.ids[0]
                                           : sv::draw_from(q, sv::lane_uniforms(r.key, r.base_pos + s, sv::DrawStream::kDraft).a);
            cum *= q.prob_of(prev);
            o.tokens.push_back(prev);
            if (kind_ == Drafts::kGated) o.cum_probs.push_back(float(cum));
            if (kind_ != Drafts::kFixed) o.q_rows.push_back(std::move(q));
        }
    }
    // The core's own tree over the guesser's rows, which here do not follow the words before them (no pair term).
    static void tree(const cs::DraftReq& r, cs::DraftOut& o) {
        constexpr uint32_t kWide = 32u, kSteps = 5u;
        static const std::vector<float> none(kVocab, 0.0f);
        const sv::PairTables pairs{none.data(), none.data(), 1u, kVocab};
        std::vector<int32_t> ids;
        std::vector<float>   z;
        int32_t              prev = r.anchor;
        for (uint32_t s = 0u; s < kSteps; ++s) {
            const std::vector<int32_t> best = cs::best_ids(row_after(prev), kWide);
            for (const int32_t id : best) ids.push_back(id), z.push_back(row_after(prev)[size_t(id)]);
            prev = best[0];
        }
        cd::WalkPolicy p;
        static_cast<cd::DraftPolicy&>(p) = policy_of(Drafts::kWideTree);
        o.tree = cd::build_draft_tree_candidates(p, pairs, ids.data(), z.data(), kWide, kSteps, r.anchor,
                                                 r.max_tree_drafts, kSteps, r.shape, r.key, r.base_pos);
        for (size_t i = 1u; i < o.tree.nodes.size(); ++i) {
            o.tokens.push_back(o.tree.nodes[i].token);
            if (!o.tree.branched()) o.q_rows.push_back(o.tree.q_rows[i]);
        }
    }
    Drafts kind_;
};

std::string field(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\":");
    if (at == std::string::npos) return "";
    const size_t from = at + key.size() + 3u;
    return line.substr(from, line.find_first_of(",}", from) - from);
}

cs::SpecSwitches switches_of(Drafts kind) {
    cs::SpecSwitches sw;
    sw.suffix            = kind == Drafts::kSuffix;
    sw.suffix_per_chat   = true;
    sw.suffix_min_drafts = 5u;
    return sw;
}

// A serve session over the made up model; `last` the word each chat stands at, `got` its words by the row before them.
struct Session {
    KnownStep        step;
    PoorDrafts       drafts;
    cs::SpecDecoder  spec;
    std::map<uint64_t, int32_t>                   last;
    std::map<uint64_t, std::array<Counts, kRows>> got;
    std::string      fault;
    cs::Wire         wire{[this](const std::string& l) { take(l); }};
    cs::Inbox        inbox{wire, true};
    std::unique_ptr<cs::BatchLoop> loop;

    Session(Drafts kind, double cap) : drafts(kind), spec(step, drafts, policy_of(kind), switches_of(kind)) {
        cs::sched::SchedConfig cfg;
        cfg.max_slots     = kChats;
        cfg.max_positions = 1u << 20u;
        loop              = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        loop->set_final_softcap(float(cap));
        if (kind != Drafts::kNone) loop->set_speculation(&spec);
    }
    void take(const std::string& l) {
        const std::string id = field(l, "id"), tok = field(l, "tok");
        if (l.find("\"error\"") != std::string::npos && fault.empty()) fault = l;
        if (id.empty() || tok.empty()) return;
        const uint64_t chat = std::stoull(id);
        const int32_t  t    = std::stoi(tok);
        ++got[chat][uint32_t(last[chat]) % kRows][t];
        last[chat] = t;
    }
    void ask(uint64_t id, int32_t prompt_end, const Setting& s, uint64_t seed, uint32_t words) {
        last[id] = prompt_end;
        char text[320];
        std::snprintf(text, sizeof(text),
                      "{\"cmd\":\"enqueue\",\"req_id\":%llu,\"prompt_ids\":[7,9,%d],\"max_tokens\":%u,\"temperature\":%g,"
                      "\"top_k\":%d,\"top_p\":%g,\"min_p\":%g,\"seed\":%llu}",
                      static_cast<unsigned long long>(id), prompt_end, words, s.temperature, s.top_k, s.top_p, s.min_p,
                      static_cast<unsigned long long>(seed));
        inbox.line(text);
    }
    bool finish() {
        while (loop->tick()) {
            if (loop->scheduler().empty() && loop->pending_count() == 0u) return fault.empty();
        }
        return false;
    }
};

std::string text_of(const Setting& s) {
    char t[120];
    std::snprintf(t, sizeof(t), "T %g top_k %d top_p %g min_p %g cap %g", s.temperature, s.top_k, s.top_p, s.min_p, s.cap);
    return t;
}

void verdict(const std::string& how, const Setting& s, const Judged& j, uint64_t want) {
    char t[320];
    std::snprintf(t, sizeof(t), "%s, %s: %llu words, %llu outside, worst share score %.2f", how.c_str(),
                  text_of(s).c_str(), static_cast<unsigned long long>(j.draws),
                  static_cast<unsigned long long>(j.outside), j.worst);
    check(j.draws == want && j.outside == 0u && j.worst < 4.5, t);
}

// `chats` chats with a setting each, side by side in every step.
void side_by_side(const std::string& how, Drafts kind, uint32_t chats, double cap, uint32_t words) {
    Session     s(kind, cap);
    const auto& settings = g_sure ? kSureSettings : kSettings;
    for (uint32_t c = 0u; c < chats; ++c) s.ask(c + 1u, int32_t(c), settings[c], 1225u + c, words);
    if (!s.finish()) return check(false, how + ": the session ended: " + s.fault);
    for (uint32_t c = 0u; c < chats; ++c) {
        Setting set = settings[c];
        set.cap     = cap;
        verdict(how, set, judge(s.got[c + 1u], set, 64u, false), words);
    }
    const cs::SpecStats& st = s.spec.stats();
    if (kind != Drafts::kNone) {
        check(st.accepted > words / 100u && st.accepted < st.drafted, how + ": drafts kept and refused, " + cs::format_mtp_stats(st));
        if (kind == Drafts::kSuffix) check(st.suffix_hits > words / 200u, how + ": suffix drafts ran");
        if (is_tree(kind)) check(st.tree_verifies > words / 200u, how + ": trees ran");
    }
}

// The first word after a prompt, one chat a seed.
void first_words(uint32_t chats) {
    Session s(Drafts::kNone, 0.0);
    for (uint32_t c = 0u; c < chats; ++c) s.ask(c + 1u, int32_t(c % kRows), kSettings[c % 3u], c, 1u);
    if (!s.finish()) return check(false, "first words: the session ended: " + s.fault);
    for (uint32_t k = 0u; k < 3u; ++k) {
        std::array<Counts, kRows> sum;
        for (uint32_t c = k; c < chats; c += 3u) {
            for (uint32_t r = 0u; r < kRows; ++r) for (const auto& [t, n] : s.got[c + 1u][r]) sum[r][t] += n;
        }
        verdict("first word after a prompt", kSettings[k], judge(sum, kSettings[k], 64u, false), (chats - k + 2u) / 3u);
    }
}

// The full row draws: the host sampler, and the draw from the 64 best where it holds the set (else the row again).
void full_rows(uint32_t draws) {
    std::array<std::vector<uint16_t>, kRows> bits;
    for (uint32_t r = 0u; r < kRows; ++r) for (const float v : row_after(int32_t(r))) bits[r].push_back(banz_topk::f32_to_bf16_rne(v));
    for (const Setting& s : kSettings) {
        cs::Request req;
        req.sampling.temperature = float(s.temperature), req.sampling.top_k = s.top_k;
        req.sampling.top_p = float(s.top_p), req.sampling.min_p = float(s.min_p), req.sampling.seed = 1225u;
        const auto words = banz::rows::row_setting_from(cs::row_settings(req.sampling));
        std::array<Counts, kRows> host, best;
        uint64_t drawn = 0u;
        for (uint32_t i = 0u; i < draws; ++i) {
            const uint32_t r = i % kRows;
            ++host[r][cs::row_draw_bf16(req, bits[r], {}, i, 1.0f).token];
            if (!banz::rows::top64_eligible(words)) continue;
            static std::array<std::vector<int32_t>, kRows> ids;
            if (ids[r].empty()) ids[r] = cs::best_ids(row_after(int32_t(r)), 64u);
            std::array<uint16_t, 64> v{};
            for (size_t j = 0u; j < 64u; ++j) v[j] = bits[r][size_t(ids[r][j])];
            bool spill = false;
            const auto hash = [](uint64_t x) { return banz::rows::splitmix64_hash(x); };
            const auto d = banz::rows::sample_top64_row<banz::rows::HostSampleResult>(v.data(), ids[r].data(), words, i, hash, spill);
            if (!spill) ++best[r][d.tok], ++drawn;
        }
        verdict("full row on the host", s, judge(host, s, kVocab, true), draws);
        if (drawn > 0u) verdict("64 best of the card, drawn as the full row", s, judge(best, s, kVocab, true), drawn);
    }
}

}  // namespace

// test_core_picker_set [WORDS a chat] [PART]: every part by default.
int main(int argc, char** argv) {
    const auto words = uint32_t(argc > 1 ? std::atoi(argv[1]) : 20000);
    const int  part  = argc > 2 ? std::atoi(argv[2]) : -1;
    const std::vector<std::function<void()>> parts{
        [&] { side_by_side("8 chats, no drafts", Drafts::kNone, kChats, 0.0, words); },
        [&] { side_by_side("8 chats, no drafts, capped model", Drafts::kNone, kChats, 20.0, words); },
        [&] { side_by_side("1 chat, no drafts", Drafts::kNone, 1u, 0.0, words); },
        [&] { side_by_side("8 chats, drawn drafts", Drafts::kDrawn, kChats, 0.0, words); },
        [&] { side_by_side("8 chats, drawn drafts, capped model", Drafts::kDrawn, kChats, 20.0, words); },
        [&] { side_by_side("8 chats, fixed drafts", Drafts::kFixed, kChats, 0.0, words); },
        [&] { side_by_side("1 chat, a tree of drafts", Drafts::kTree, 1u, 0.0, words); },
        [&] { side_by_side("1 chat, a wide tree of drafts", Drafts::kWideTree, 1u, 0.0, words); },
        [&] { side_by_side("8 chats, suffix drafts", Drafts::kSuffix, kChats, 0.0, words); },
        [&] { side_by_side("8 chats, drafts behind the confidence gate", Drafts::kGated, kChats, 0.0, words); },
        [&] { g_sure = true, side_by_side("8 chats, a repeating text, suffix drafts", Drafts::kSuffix, kChats, 0.0, words), g_sure = false; },
        [&] { first_words(words); },
        [&] { full_rows(words); },
    };
    for (size_t i = 0u; i < parts.size(); ++i) if (part < 0 || size_t(part) == i) parts[i]();
    std::printf("SUMMARY picker_set: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
