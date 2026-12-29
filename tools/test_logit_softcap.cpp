// SPDX-License-Identifier: Apache-2.0
// The final logits softcap (engine/include/banz/core/sampling/logit_softcap.hpp, museglim S4): the spec value rule,
// the one FP32 rule shared with topk64, and every place that judges a row taking the chat's cap: the loop's seat
// stamp, the loop's top 64 draw, the check of the drafts (SpecDecoder::accept_sampled), the drafts' own rows
// (shape_dist through to_sample_shape) and the full row host draw (row_draw). Cap 0 changes not one bit anywhere.
// Also the spec field architecture.final_logit_softcap. Takes the models folder.
#include "banz/core/sampling/logit_softcap.hpp"
#include "banz/core/drafts/spec_verify.hpp"
#include "banz/core/sampling/host_row.hpp"
#include "banz/core/sampling/topk64.hpp"
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/row_draw.hpp"
#include "banz/core/serve/spec_decoder.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;
namespace sm = banz::core;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++g_failed;
}

uint32_t bits_of(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void test_spec_value() {
    check(sm::logit_softcap_from(30.0).cap == 30.0f, "spec 30: cap 30");
    check(!sm::logit_softcap_from(0.0).on() && !sm::logit_softcap_from(-5.0).on(), "spec 0 or below: off");
    check(!sm::logit_softcap_from(std::numeric_limits<double>::quiet_NaN()).on() &&
              !sm::logit_softcap_from(std::numeric_limits<double>::infinity()).on(),
          "spec NaN or infinite: off");
    const sm::LogitSoftcap huge = sm::logit_softcap_from(1e300);
    check(!huge.on() && huge.cap == 0.0f && huge.inv == 0.0, "spec past FP32 (1e300): off, not an infinite cap");
}

// The rule is topk64's own FP32 expression, rises strictly over logits within 6 caps and stays inside the cap.
void test_rule() {
    const float cap = 30.0f, inv = sm::softcap_inverse(cap);
    bool same = true, rising = true, inside = true;
    float prev = -std::numeric_limits<float>::infinity();
    for (int32_t i = -720; i <= 720; ++i) {
        const float x = 0.25f * float(i);
        const float y = sm::softcap_fp32(x, cap, inv);
        same   = same && bits_of(y) == bits_of(cap * std::tanh(x * (1.0f / cap)));
        rising = rising && y > prev;
        inside = inside && std::fabs(y) <= cap;
        prev   = y;
    }
    check(same, "softcap_fp32 equals topk64's cap x tanh(x x FP32(1 / cap)) bit for bit");
    check(rising && inside, "capped logits from -180 to 180 (step 0.25) rise strictly and stay within the cap");
    check(sm::softcap_inverse(0.0f) == 0.0f && !sm::softcap_on(-1.0f), "off: no inverse");
}

std::vector<float> ramp_row() {
    std::vector<float> row(16u);
    for (size_t i = 0u; i < row.size(); ++i) row[i] = 0.75f * float(i) - 3.0f;
    return row;
}

// The probability topk64 gives `tok` over the BF16 row with `sp` (cap included when set).
double topk_prob(const std::vector<float>& row, const banz_topk::TopkSamplingParams& tp, int32_t tok) {
    std::vector<banz_topk::TopkCandidate> cands;
    for (size_t i = 0u; i < row.size(); ++i) cands.push_back({banz_topk::f32_to_bf16_rne(row[i]), int32_t(i)});
    std::array<int32_t, 64> ids{};
    std::array<double, 64>  probs{};
    const uint32_t n = banz_topk::topk64_distribution(cands.data(), uint32_t(cands.size()), tp, ids.data(), probs.data());
    for (uint32_t i = 0u; i < n; ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0;
}

cs::Sampling sampled(float cap) {
    cs::Sampling s;
    s.temperature   = 1.0f;
    s.do_sample     = true;
    s.seed          = 77u;
    s.final_softcap = cap;
    return s;
}

// The loop: the seat stamp sets the model's cap on every chat (a client value is overwritten), the top 64 params carry
// it, and the loop's draw takes it.
void test_loop_draw() {
    cs::Request req;
    req.sampling.final_softcap = 9.0f;
    cs::stamp_final_softcap(req, 0.0f);
    check(bits_of(req.sampling.final_softcap) == 0u, "stamp: a model without a cap clears a client's value");
    cs::stamp_final_softcap(req, 2.5f);
    check(req.sampling.final_softcap == 2.5f, "stamp: the model's cap 2.5 on the chat");
    const banz_topk::TopkSamplingParams tp = cs::topk_params(sampled(2.5f));
    check(tp.final_softcap == 2.5f && tp.temperature == 1.0f && tp.seed == 77u, "topk_params carries the cap");
    const std::vector<float> row = ramp_row();
    const cs::Pick on  = cs::sample(row, sampled(2.5f), 3u);
    const cs::Pick off = cs::sample(row, sampled(0.0f), 3u);
    check(on.token >= 0 && std::fabs(on.prob - topk_prob(row, tp, on.token)) < 1e-12,
          "the loop's draw with cap 2.5 gives topk64's capped probability");
    check(off.token >= 0 && std::fabs(off.prob - topk_prob(row, cs::topk_params(sampled(0.0f)), off.token)) < 1e-12 &&
              std::fabs(topk_prob(row, tp, 15) - topk_prob(row, cs::topk_params(sampled(0.0f)), 15)) > 1e-3,
          "cap 0 draws the raw row; the cap moves the top token's probability");
}

class RowStep final : public cs::BatchStepper {
public:
    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(rows.size(), ramp_row());
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 0u; }
    uint32_t max_verify_depth() const override { return 4u; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
};

class NoDrafts final : public cs::DraftSource {
public:
    bool draft(uint32_t, int32_t, int32_t, uint32_t, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
};

// The check of the drafts judges with the capped row: every pick's probability is topk64's capped one.
void test_check_sees_cap() {
    RowStep  step;
    NoDrafts drafts;
    banz::core::drafts::DraftPolicy policy;
    policy.mode        = banz::core::drafts::DraftMode::Fixed;
    policy.fixed_nextn = 2u;
    cs::SpecDecoder spec(step, drafts, policy, cs::SpecSwitches{});
    const std::vector<std::vector<float>> logits(3u, ramp_row());
    for (const float cap : {2.5f, 0.0f}) {
        cs::SpecLane lane;
        lane.drafts = {15, 14};
        std::string  err;
        const cs::Sampling sp = sampled(cap);
        const bool ok = spec.accept_sampled(lane, logits, sp, cs::make_draw_key(1u, sp), 0u, err);
        bool match = ok && !lane.sampled_picks.empty();
        for (const cs::Pick& p : lane.sampled_picks) {
            match = match && std::fabs(p.prob - topk_prob(logits[0], cs::topk_params(sp), p.token)) < 1e-12;
        }
        check(match, std::string("accept_sampled with cap ") + (cap > 0.0f ? "2.5" : "0") +
                         ": every pick has topk64's probability of the same capped row " + err);
    }
}

// The drafts' rows: shape_dist with the cap equals shape_dist over the capped logits, bit for bit; cap 0 equals
// the raw rows; to_sample_shape carries the chat's cap to the drafter.
void test_draft_sees_cap() {
    const std::vector<int32_t> ids{3, 1, 4, 5, 9, 2, 6};
    const std::vector<float>   raw{4.0f, 3.5f, 2.0f, -1.0f, 6.0f, 0.25f, 5.5f};
    banz::spec::SampleShape shape = cs::to_sample_shape(sampled(2.5f));
    shape.temperature             = 0.7f;
    check(shape.final_softcap == 2.5f, "to_sample_shape carries the cap");
    std::vector<float> capped(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) capped[i] = sm::softcap_fp32(raw[i], 2.5f, sm::softcap_inverse(2.5f));
    banz::spec::SparseDist with_cap, pre_capped, plain, plain_off;
    banz::spec::shape_dist(ids, raw, shape, with_cap);
    banz::spec::SampleShape no_cap = shape;
    no_cap.final_softcap           = 0.0f;
    banz::spec::shape_dist(ids, capped, no_cap, pre_capped);
    banz::spec::shape_dist(ids, raw, no_cap, plain);
    check(with_cap.ids == pre_capped.ids && with_cap.probs == pre_capped.probs,
          "shape_dist with cap 2.5 equals shape_dist over the capped logits, bit for bit");
    banz::spec::SampleShape zero = no_cap;
    zero.final_softcap           = -0.0f;
    banz::spec::shape_dist(ids, raw, zero, plain_off);
    check(plain.probs != with_cap.probs && plain_off.ids == plain.ids && plain_off.probs == plain.probs,
          "cap 0 leaves the drafts' rows as they were; the cap changes them");
}

// The full row host draw: the probability of the drawn token is the softmax of the capped row; cap 0 keeps the raw
// row (both through the vector path, 16 values or more).
void test_host_row_sees_cap() {
    std::vector<float> row(48u);
    for (size_t i = 0u; i < row.size(); ++i) row[i] = 0.25f * float(i) - 4.0f;
    cs::Request req;
    req.sampling = sampled(2.5f);
    check(cs::row_settings(req.sampling).final_softcap == 2.5f, "row_settings carries the cap");
    for (const float cap : {2.5f, 0.0f}) {
        req.sampling.final_softcap = cap;
        const cs::Drawn d = cs::row_draw(req, row, {}, 5u, 1.0f);
        double z = 0.0, mine = 0.0;
        for (size_t i = 0u; i < row.size(); ++i) {
            const float v = banz_topk::bf16_to_f32(banz_topk::f32_to_bf16_rne(row[i]));
            const double c = cap > 0.0f ? double(sm::softcap_fp32(v, cap, sm::softcap_inverse(cap))) : double(v);
            z += std::exp(c);
            if (int32_t(i) == d.token) mine = std::exp(c);
        }
        check(d.token >= 0 && std::fabs(d.prob - mine / z) < 1e-5,
              std::string("row_draw with cap ") + (cap > 0.0f ? "2.5" : "0") + ": the drawn token's probability is "
              "the softmax of the " + (cap > 0.0f ? "capped" : "raw") + " row");
    }
}

// The head multiplier m before the cap c (both from the spec), folded into the chat's own numbers at its seat. Every
// draw must equal the plain formula: v = c x tanh(z x m / c) (v = z x m without a cap), the penalties of the held
// tokens on v, then softmax(v / temperature).
double plain_prob(const std::vector<float>& row, const cs::Sampling& client, double c, double m,
                  const std::vector<int32_t>& held, int32_t tok) {
    double sum = 0.0, mine = 0.0;
    for (size_t i = 0u; i < row.size(); ++i) {
        const double z = double(banz_topk::bf16_to_f32(banz_topk::f32_to_bf16_rne(row[i]))) * m;
        double       v = c > 0.0 ? c * std::tanh(z / c) : z;
        const auto   n = std::count(held.begin(), held.end(), int32_t(i));
        if (n > 0) {
            v = v > 0.0 ? v / client.repetition_penalty : v * client.repetition_penalty;
            v -= client.presence_penalty + client.frequency_penalty * double(n);
        }
        const double w = std::exp(v / client.temperature);
        sum += w;
        if (int32_t(i) == tok) mine = w;
    }
    return mine / sum;
}

void test_multiplier(float cap, float mult) {
    std::vector<float> row(48u);
    for (size_t i = 0u; i < row.size(); ++i) row[i] = 1.5f * float(i) - 30.0f;
    cs::Request req;
    req.sampling                    = sampled(0.0f);
    req.sampling.temperature        = 0.8f;
    const cs::Sampling client       = req.sampling;
    cs::Request        pen          = req;
    pen.sampling.repetition_penalty = 1.3f;
    pen.sampling.presence_penalty   = 0.4f;
    pen.sampling.frequency_penalty  = 0.2f;
    const cs::Sampling pen_client   = pen.sampling;
    cs::stamp_final_softcap(req, cap, mult);
    cs::stamp_final_softcap(pen, cap, mult);
    const std::string          at = " (cap " + std::to_string(cap) + ", multiplier " + std::to_string(mult) + ")";
    const std::vector<int32_t> held{47, 47, 46, 3};
    bool top = true, full = true, penal = true;
    for (uint64_t step = 0u; step < 24u; ++step) {
        const cs::Pick  p = cs::sample(row, req.sampling, step);
        const cs::Drawn d = cs::row_draw(req, row, {}, step, 1.0f);
        const cs::Drawn e = cs::row_draw(pen, row, held, step, 1.0f);
        top   = top && p.token >= 0 && std::fabs(p.prob - plain_prob(row, client, cap, mult, {}, p.token)) < 1e-5;
        full  = full && d.token >= 0 && std::fabs(d.prob - plain_prob(row, client, cap, mult, {}, d.token)) < 1e-5;
        penal = penal && e.token >= 0 &&
                std::fabs(e.prob - plain_prob(row, pen_client, cap, mult, held, e.token)) < 1e-5;
    }
    check(top, "multiplier: the top 64 draw equals the plain formula" + at);
    check(full, "multiplier: the full row draw equals the plain formula" + at);
    check(penal, "multiplier: with penalties too" + at);
    std::vector<int32_t> ids(row.size());
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = int32_t(i);
    banz::spec::SparseDist dist;
    banz::spec::shape_dist(ids, row, cs::to_sample_shape(req.sampling), dist);
    bool draft = !dist.ids.empty();
    for (size_t i = 0u; i < dist.ids.size(); ++i) {
        const double want = plain_prob(row, client, cap, mult, {}, dist.ids[i]);
        draft             = draft && std::fabs(double(dist.probs[i]) - want) < 1e-5;
    }
    check(draft, "multiplier: the drafts' rows equal the plain formula" + at);
}

// Greedy stays greedy, and a multiplier of 1 changes not one bit of a chat's settings.
void test_multiplier_off() {
    cs::Request a, b;
    a.sampling = b.sampling        = sampled(0.0f);
    a.sampling.presence_penalty    = b.sampling.presence_penalty = 0.3f;
    cs::stamp_final_softcap(a, 2.5f);
    cs::stamp_final_softcap(b, 2.5f, 1.0f);
    check(bits_of(a.sampling.final_softcap) == bits_of(b.sampling.final_softcap) &&
              bits_of(b.sampling.temperature) == bits_of(1.0f) && bits_of(b.sampling.presence_penalty) == bits_of(0.3f),
          "multiplier 1: the chat's settings keep every bit");
    cs::Request g;
    cs::stamp_final_softcap(g, 20.0f, 0.196f);
    check(g.sampling.temperature == 0.0f, "multiplier: a greedy chat stays greedy");
}

std::string read_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// architecture.final_logit_softcap is read (not an unread key); today's live specs give none (cap 0).
void test_spec_field(const std::string& models_dir) {
    std::string text = read_text(models_dir + "/diffusion_gemma.json");
    const size_t at  = text.find("\"architecture\": {");
    check(at != std::string::npos, "windowed spec read");
    if (at == std::string::npos) return;
    text.insert(text.find('{', at) + 1u, "\"final_logit_softcap\": 30.0, ");
    ge::ModelGraphSpec spec{};
    std::string        err;
    const bool         ok = ge::ModelGraphSpec::parse_json(text, spec, &err);
    bool               unread = false;
    for (const auto& k : spec.unhandled_keys) unread = unread || k == "architecture.final_logit_softcap";
    check(ok && spec.final_logit_softcap == 30.0 && !unread, "architecture.final_logit_softcap 30 is read: " + err);
    for (const char* name : {"/deepseek_v4_1_flash_1214.json", "/qwen4_35b_a3b.json"}) {
        ge::ModelGraphSpec live{};
        check(ge::ModelGraphSpec::load_file(models_dir + name, live, &err) && live.final_logit_softcap == 0.0 &&
                  !sm::logit_softcap_from(live.final_logit_softcap).on(),
              std::string(name + 1) + ": no cap, every draw as before");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string models_dir = argc > 1 ? argv[1] : "models";
    test_spec_value();
    test_rule();
    test_loop_draw();
    test_check_sees_cap();
    test_draft_sees_cap();
    test_host_row_sees_cap();
    test_multiplier(20.0f, 0.19611613513818404f);
    test_multiplier(0.0f, 0.5f);
    test_multiplier(6.0f, 1.7f);
    test_multiplier_off();
    test_spec_field(models_dir);
    std::printf("SUMMARY logit_softcap: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
