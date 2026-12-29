// SPDX-License-Identifier: Apache-2.0
// test_core_guided_serve: the serve loop with chats that bring an answer format, on a made up model whose best words
// break every format. Both draw forms (the loop's own draw, a model's full row sampler), greedy and sampled, with and
// without drafts, with thinking, with a kept prompt end; the chats beside them write what they write alone. No card.
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/row_draw.hpp"
#include "banz/core/serve/spec_decoder.hpp"
#include "guided_test_tokens.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;
namespace gd = banz::core::guided;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr size_t  kVocab = 280u;
constexpr int32_t kEnd = 270, kClose = 271, kOpen = 272;
constexpr const char* kPlan =
    R"({"root":0,"nodes":[{"kind":"object","keys":[{"text":"city","node":1,"required":true},{"text":"n","node":2,)"
    R"("required":true}]},{"kind":"string"},{"kind":"integer"}]})";

uint32_t mix(uint32_t a, uint32_t b) {
    uint64_t x = (uint64_t(a) << 32 | b) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return uint32_t((x * 0xBF58476D1CE4E5B9ull) >> 33);
}

// The made up model: a row depends on its token and position alone. Early it likes letters, blanks and the word hello;
// late the ends of things, so every answer ends.
std::vector<float> made_up_row(int32_t token, int32_t position) {
    std::vector<float> row(kVocab);
    for (size_t t = 0u; t < kVocab; ++t) {
        row[t] = float(mix(uint32_t(token) * 1000u + uint32_t(position), uint32_t(t)) % 1000u) / 250.0f;
        if (t >= 'a' && t <= 'z') row[t] += 3.0f;
        if (t >= 273u) row[t] = -50.0f;
    }
    row[260] += 4.0f;
    const float late = float(std::max(0, position - 40));
    for (const int32_t t : {int32_t('"'), int32_t('}'), kEnd}) row[size_t(t)] += late * (t == kEnd ? 0.5f : 0.4f);
    if (position == 20) row[size_t(kClose)] += 30.0f;
    row[size_t(kOpen)] = -50.0f;
    return row;
}

// Another one that wants nothing but blanks: new lines and tabs always, spaces and ends of things by position.
bool g_blanks = false;

// With this the made up model wants to end its reply inside its thinking.
bool g_ends_early = false;

std::vector<float> row_of(int32_t token, int32_t position) {
    std::vector<float> row = made_up_row(token, position);
    if (g_ends_early && position == 12) row[size_t(kEnd)] += 60.0f;
    if (!g_blanks) return row;
    const bool late = position > 80;
    row[264] = 61.0f;
    row['\n'] = 60.0f;
    row['\t'] = 59.0f;
    row[' ']  = late ? 0.0f : 58.0f;
    for (const char c : {'"', '}', ']'}) row[size_t(c)] = late ? 50.0f : 0.0f;
    for (const char c : {',', ':'}) row[size_t(c)] = 30.0f;
    return row;
}

int32_t best(const std::vector<float>& row) {
    return int32_t(std::max_element(row.begin(), row.end()) - row.begin());
}

class FakeCard final : public cs::BatchStepper {
public:
    uint32_t max_verify_depth() const override { return 5u; }
    uint32_t max_prefix_truncate_room() const override { return 512u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     resume_slot(uint32_t, std::span<const int32_t>, uint64_t, bool, std::string&) override { return true; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override {
        ++rollbacks;
        return true;
    }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits,
                    std::string&) override {
        logits.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (rows[i].want_logits) logits[i] = row_of(rows[i].token, rows[i].position);
        }
        return true;
    }
    bool step_batch_reduced(const std::vector<cs::BatchRow>& rows, uint32_t bucket, bool sync,
                            std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy,
                            std::vector<cs::TopkRow>& topk, std::string& err) override {
        for (const cs::BatchRow& r : rows) asked += std::to_string(r.slot_id) + (r.want_logits ? "L" : r.want_greedy ? "G" : r.want_topk ? "K" : "-");
        asked += "|";
        return cs::BatchStepper::step_batch_reduced(rows, bucket, sync, logits, greedy, topk, err);
    }
    std::string asked;
    size_t      rollbacks = 0u;
};

// Drafts what the model would write without a format: right inside strings, wrong at every place the format binds.
class FreeDrafts final : public cs::DraftSource {
public:
    bool draft(uint32_t, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 0u; i < depth; ++i) out.push_back(anchor = best(row_of(anchor, p + int32_t(i))));
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t kept, std::string&) override { return (rows_kept += kept, true); }
    bool past_limit() const override { return past; }
    size_t rows_kept = 0u;
    bool   past      = false;
};

struct Ask {
    uint64_t    id = 1u;
    bool        format = false;
    bool        think  = false;
    float       heat   = 0.0f;
    std::string extra;
    uint32_t    lead   = 0u;  // so many tokens more in front (the loop keeps prompts above 64 tokens)
    uint64_t    prompt = 0u;  // chats with the same number have the same prompt (0: the id)
    std::string plan   = kPlan;
    uint32_t    room   = 300u;  // max_tokens
};

std::string line_of(const Ask& a) {
    std::string prompt = "10,11,12,";
    for (uint32_t i = 0u; i < a.lead; ++i) prompt += std::to_string(30u + i % 40u) + ",";
    prompt +=  std::to_string(20 + (a.prompt != 0u ? a.prompt : a.id)) + (a.think ? ",272" : ",13");
    std::string out = "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(a.id) + ",\"prompt_ids\":[" + prompt +
                      "],\"max_tokens\":" + std::to_string(a.room) + ",\"temperature\":" + std::to_string(a.heat) + ",\"seed\":7" + a.extra;
    if (a.format) out += ",\"guided\":" + a.plan;
    return out + "}";
}

struct Setup {
    bool guide = true, drafts = false, model_draws = false, reuse = false, past = false;
};

struct Ran {
    std::map<uint64_t, std::vector<int32_t>> tokens;
    std::map<uint64_t, std::string>          ends;  // the last frame of each chat
    std::string                              asked;
    size_t                                   rollbacks = 0u, rows_kept = 0u;
};

uint64_t number_after(const std::string& frame, const std::string& key) {
    const size_t at = frame.find(key);
    return at == std::string::npos ? 0u : std::strtoull(frame.c_str() + at + key.size(), nullptr, 10);
}

std::shared_ptr<gd::Guide> guide() {
    gd::TokenText text;
    std::string   err;
    if (!gd::parse_token_text(guided_test::tokenizer_json(), kVocab, text, err)) std::exit(1);
    return std::make_shared<gd::Guide>(std::move(text), std::vector<int32_t>{kEnd});
}

// Serves each group of chats to its end, one group after the other, on one loop.
Ran serve(const Setup& s, const std::vector<std::vector<Ask>>& groups) {
    Ran       out;
    cs::Wire  wire([&out](const std::string& f) {
        const uint64_t id = number_after(f, "\"id\":");
        if (f.find("\"tok\":") != std::string::npos) out.tokens[id].push_back(int32_t(number_after(f, "\"tok\":")));
        out.ends[id] = f;
    });
    cs::Inbox inbox(wire, true, false);
    FakeCard  card;
    FreeDrafts drafts;
    drafts.past = s.past;
    cs::sched::SchedConfig cfg{};
    cfg.max_slots     = 8u;
    cfg.max_positions = 512u;
    cs::BatchLoop loop(card, wire, inbox, kVocab, cfg);
    cs::ModelFacts facts = cs::facts_last_token_thinking({kEnd}, kOpen, kClose);
    if (s.model_draws) facts.draw = cs::row_draw;
    loop.set_model_facts(facts);
    loop.set_prefix_reuse(s.reuse);
    if (s.guide) loop.set_guide(guide());
    banz::core::drafts::DraftPolicy mc{};
    mc.mode        = banz::core::drafts::DraftMode::Fixed;
    mc.fixed_nextn = 5u;
    mc.block_size  = 5u;
    cs::SpecDecoder spec(card, drafts, mc, cs::SpecSwitches{});
    if (s.drafts) loop.set_speculation(&spec);
    for (const auto& group : groups) {
        for (const Ask& a : group) inbox.line(line_of(a));
        for (int i = 0; i < 2000; ++i) {
            if (!loop.tick()) break;
            if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
        }
    }
    out.asked     = card.asked;
    out.rollbacks = card.rollbacks;
    out.rows_kept = drafts.rows_kept;
    return out;
}

std::string text_of(const std::vector<int32_t>& tokens, bool after_thinking) {
    static const auto text = [] {
        gd::TokenText t;
        std::string   err;
        (void)gd::parse_token_text(guided_test::tokenizer_json(), kVocab, t, err);
        return t;
    }();
    auto from = tokens.begin();
    if (after_thinking) {
        from = std::find(tokens.begin(), tokens.end(), kClose);
        if (from == tokens.end()) return "(the thinking never closed)";
        ++from;
    }
    std::string out;
    for (; from != tokens.end(); ++from) out += *from == kEnd ? "" : text.bytes[size_t(*from)].empty() ? "<?>" : text.bytes[size_t(*from)];
    return out;
}

// The answer parses with a reader of its own and has the two keys with their types and nothing else.
bool fits(const std::string& answer) {
    banz::core::stdio::JsonVal v;
    if (!banz::core::stdio::JsonParser(answer).parse(v) || v.obj.size() != 2u) return false;
    const auto* city = v.get("city");
    const auto* n    = v.get("n");
    return city != nullptr && city->as_str() && n != nullptr && !n->raw_slice.empty() &&
           n->raw_slice.find_first_not_of("-0123456789") == std::string::npos;
}

bool stopped(const Ran& r, uint64_t id) { return r.ends.at(id).find("\"stop\"") != std::string::npos; }

void test_one_chat(const Setup& s, const std::string& name) {
    for (const bool think : {false, true}) {
        for (const float heat : {0.0f, 1.0f}) {
            const Ran         r = serve(s, {{Ask{1u, true, think, heat, "", 0u, 0u, kPlan, 300u}}});
            const std::string a = text_of(r.tokens.at(1u), think);
            check(fits(a) && stopped(r, 1u), name + (think ? ", thinking" : "") + (heat > 0.0f ? ", sampled" : ", greedy") + ": " + a);
        }
    }
}

void test_drafts() {
    for (const bool think : {false, true}) {
        size_t refused = 0u, kept = 0u;
        bool   same    = true;
        for (uint32_t lead = 0u; lead < 8u; ++lead) {
            const std::vector<std::vector<Ask>> ask = {{Ask{1u, true, think, 0.0f, "", lead, 0u, kPlan, 300u}}};
            const Ran plain = serve({}, ask);
            const Ran spec  = serve({true, true, false, false}, ask);
            same = same && plain.tokens == spec.tokens;
            refused += spec.rollbacks;
            kept += spec.rows_kept;
        }
        check(same, std::string("greedy with drafts writes the same tokens") + (think ? ", thinking" : ""));
        check(refused > 0u && kept > refused,
              "drafts were refused (" + std::to_string(refused) + " times) and kept (" + std::to_string(kept) + " rows)");
    }
}

// A think guard (max_thinking_tokens) beside an answer format: the thinking closes once, at the cap or where the model
// wanted to end, the answer fits, and drafts, also those that may pass a chat's limit, change no token.
void test_think_guard() {
    for (const bool early : {false, true}) {
        g_ends_early = early;
        for (const uint32_t cap : {3u, 6u, 11u, 14u}) {
            const std::string tag = "think guard, cap " + std::to_string(cap) + (early ? ", a model that would end in its thinking" : "");
            const std::vector<std::vector<Ask>> ask = {{Ask{1u, true, true, 0.0f, ",\"max_thinking_tokens\":" + std::to_string(cap), 0u, 0u, kPlan, 300u}}};
            const Ran  plain = serve({}, ask);
            const auto& said = plain.tokens.at(1u);
            const auto close = std::find(said.begin(), said.end(), kClose);
            check(std::count(said.begin(), said.end(), kClose) == 1 && size_t(close - said.begin()) <= cap, tag + ": closed once, by the cap");
            check(fits(text_of(said, true)) && stopped(plain, 1u), tag + ": " + text_of(said, true));
            check(serve({true, true, false, false}, ask).tokens == plain.tokens, tag + ": the same with drafts");
            check(serve({true, true, false, false, true}, ask).tokens == plain.tokens, tag + ": the same with drafts past the limit");
        }
    }
    g_ends_early = false;
}

// Between two parts of `answer` stands nothing, one blank, or a new line with at most 16 blanks; none around the whole.
bool tidy(const std::string& answer) {
    const auto blank = [](char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
    bool       text  = false;
    if (answer.empty() || blank(answer.front()) || blank(answer.back())) return false;
    for (size_t i = 0u; i < answer.size(); ++i) {
        if (text && answer[i] == '\\') ++i;
        else if (answer[i] == '"') text = !text;
        if (text || !blank(answer[i])) continue;
        const size_t from = i;
        while (blank(answer[i + 1u])) ++i;
        const std::string run = answer.substr(from, i + 1u - from);
        if (run != " " && (run[0] != '\n' || run.size() > 17u || run.find('\n', 1u) != std::string::npos)) return false;
    }
    return !text;
}

bool whole(const std::string& answer, const std::string& plan) {
    banz::core::stdio::JsonVal v;
    gd::Plan                   p;
    if (!banz::core::stdio::JsonParser(answer).parse(v) || !gd::parse_plan(plan, p)) return false;
    gd::ChatFormat f(std::make_shared<gd::Plan>(std::move(p)));
    return f.take(answer) && f.walk().complete();
}

// Card session gj1: a model that wants blanks everywhere lost its answers in them. Every plan of the server's list
// alone, then all kinds in 8 chats at once: each ends by itself, whole, with no more blanks than the format gives.
void test_wants_blanks(const Setup& s, const std::string& name) {
    std::vector<Ask> all;
    for (const guided_test::ServerPlan& p : guided_test::server_plans()) {
        Ask a{all.size() + 1u, true, false, all.size() % 2u == 0u ? 0.0f : 0.8f, "", 0u, 0u, kPlan, 300u};
        a.plan = p.plan;
        a.room = 480u;
        // Free keys beside a missing required one: this model may write them for ever, blanks or not.
        if (p.schema.find("\"additionalProperties\":{") == std::string::npos) all.push_back(a);
    }
    g_blanks = all.size() >= 8u;
    if (!g_blanks) return check(false, "data/guided_plans.txt holds fewer than 8 plans");
    const auto judge = [&](const Ran& r, const Ask& a, const std::string& how) {
        const std::string t = text_of(r.tokens.at(a.id), false);
        check(stopped(r, a.id) && whole(t, a.plan) && tidy(t), name + ", wants blanks, " + how + ", plan " + std::to_string(a.id) + ": " + t);
    };
    for (const Ask& a : all) judge(serve(s, {{a}}), a, "alone");
    const std::vector<Ask> eight(all.end() - 8, all.end());
    const Ran              r = serve(s, {eight});
    for (const Ask& a : eight) judge(r, a, "8 chats");
    g_blanks = false;
}

// Four chats with a format beside four without: the four without write what they write with no format near them, and
// their rows ask the card for the same things.
void test_mixed(const Setup& s, const std::string& name) {
    std::vector<Ask> with, without;
    for (uint64_t id = 1u; id <= 8u; ++id) {
        Ask a{id, id % 2u == 0u, id > 4u, id % 4u < 2u ? 0.0f : 0.8f, "", 0u, 0u, kPlan, 300u};
        with.push_back(a);
        a.format = false;
        without.push_back(a);
    }
    const Ran a = serve(s, {with});
    const Ran b = serve(s, {without});
    bool others = true, held = true;
    for (uint64_t id = 1u; id <= 8u; ++id) {
        if (id % 2u == 0u) held = held && fits(text_of(a.tokens.at(id), id > 4u)) && stopped(a, id);
        else others = others && a.tokens.at(id) == b.tokens.at(id);
    }
    check(held, name + ": 8 chats, the four with a format fit it");
    check(others, name + ": 8 chats, the four without write their own texts");
    Setup off = s;
    off.guide = false;
    const Ran c = serve(off, {without});
    check(c.tokens == b.tokens && c.asked == b.asked && c.ends.size() == b.ends.size(), name + ": without a format the switch changes no row and no token");
}

void test_kept_prompt() {
    Setup s;
    s.reuse = true;
    const Ran r = serve(s, {{Ask{1u, false, false, 0.0f, "", 100u, 1u, kPlan, 300u}}, {Ask{2u, true, false, 0.0f, "", 100u, 1u, kPlan, 300u}}, {Ask{3u, true, false, 0.0f, "", 100u, 1u, kPlan, 300u}}});
    const std::string a = text_of(r.tokens.at(2u), false);
    check(fits(a) && a == text_of(r.tokens.at(3u), false), "a prompt read before, twice with a format: " + a);
    check(r.ends.at(3u).find("\"cached_tokens\":105") != std::string::npos, "the prompt was read once");
}

void test_refusals() {
    Setup off;
    off.guide = false;
    const Ran a = serve(off, {{Ask{1u, true, false, 0.0f, "", 0u, 0u, kPlan, 300u}}});
    check(a.tokens.empty() && a.ends.at(1u).find("follows no answer format") != std::string::npos, "off: a format is refused, not dropped: " + a.ends.at(1u));
    const Ran b = serve({}, {{Ask{1u, false, false, 0.0f, ",\"guided\":{\"nodes\":[]}", 0u, 0u, kPlan, 300u}}});
    check(b.tokens.empty() && b.ends.at(1u).find("not readable") != std::string::npos, "a plan that is none is refused");
}

// What a request with response_format reached the runner as before: a mask that allows every token.
void test_before() {
    const Ran r = serve({}, {{Ask{1u, false, false, 0.0f, ",\"vocab_bitmask\":{\"mode\":\"json_schema\",\"active_cols\":280,\"mask_tail\":true,"
        "\"words\":[4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,16777215]}", 0u, 0u, kPlan, 300u}}});
    check(!fits(text_of(r.tokens.at(1u), false)), "before: the all allowed mask leaves the format broken: " + text_of(r.tokens.at(1u), false));
}

// A request's own vocabulary mask that refuses tokens: letters, digits and the end are left. Every token the chat
// writes is one of them, and a greedy chat writes the best allowed token of each row, whoever draws, with drafts too.
bool mask_lets(int32_t t) { return (t >= 'a' && t <= 'z') || (t >= '0' && t <= '9') || t == kEnd; }

std::string mask_text() {
    std::vector<uint32_t> words((kVocab + 31u) / 32u, 0u);
    for (size_t t = 0u; t < kVocab; ++t) {
        if (mask_lets(int32_t(t))) words[t >> 5] |= 1u << (t & 31u);
    }
    std::string out = ",\"vocab_bitmask\":{\"mode\":\"json_object\",\"active_cols\":" + std::to_string(kVocab) + ",\"mask_tail\":true,\"words\":[";
    for (size_t w = 0u; w < words.size(); ++w) out += (w == 0u ? "" : ",") + std::to_string(words[w]);
    return out + "]}";
}

// The greedy reply after `prompt_tokens` tokens, the last one `token`, over the tokens the mask lets through; `coarse`:
// the model's own sampler reads the row in BF16.
std::vector<int32_t> masked_walk(int32_t token, int32_t prompt_tokens, uint32_t room, bool coarse) {
    std::vector<int32_t> out;
    for (int32_t p = prompt_tokens - 1; out.size() < room && (out.empty() || out.back() != kEnd); ++p) {
        std::vector<float> row = row_of(token, p);
        for (size_t t = 0u; t < kVocab; ++t) {
            if (coarse) row[t] = banz::rows::bf16_to_f32(banz_penalty::f32_to_bf16_rne(row[t]));
            if (!mask_lets(int32_t(t))) row[t] = -1000.0f;
        }
        out.push_back(token = best(row));
    }
    return out;
}

void test_request_mask(const Setup& s, const std::string& name) {
    const Ran greedy = serve(s, {{Ask{1u, false, false, 0.0f, mask_text(), 0u, 0u, kPlan, 40u}}});
    const Ran heated = serve(s, {{Ask{1u, false, false, 1.0f, mask_text(), 0u, 0u, kPlan, 40u}}});
    const Ran beside = serve(s, {{Ask{1u, false, false, 0.0f, mask_text(), 0u, 0u, kPlan, 40u}, Ask{2u, false, false, 0.0f, "", 0u, 0u, kPlan, 40u}}});
    const Ran alone  = serve(s, {{Ask{2u, false, false, 0.0f, "", 0u, 0u, kPlan, 40u}}});
    const std::vector<int32_t> want = masked_walk(13, 5, 40u, s.model_draws);
    check(greedy.tokens.at(1u) == want, name + ", request mask, greedy: the best allowed tokens");
    check(std::all_of(heated.tokens.at(1u).begin(), heated.tokens.at(1u).end(), mask_lets), name + ", request mask, sampled: allowed tokens only");
    check(beside.tokens.at(1u) == want && beside.tokens.at(2u) == alone.tokens.at(2u), name + ", request mask: the chat beside it writes its own text");
}

// A mask that lets every token through costs nothing: the same rows asked of the card, the same tokens, as with none.
void test_open_mask(const Setup& s, const std::string& name) {
    const std::string open = ",\"vocab_bitmask\":{\"mode\":\"all_allowed\",\"active_cols\":280,\"mask_tail\":true,\"words\":[" + std::string("4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,16777215]}");
    const Ran with = serve(s, {{Ask{1u, false, false, 0.0f, open, 0u, 0u, kPlan, 40u}}});
    const Ran none = serve(s, {{Ask{1u, false, false, 0.0f, "", 0u, 0u, kPlan, 40u}}});
    check(with.asked == none.asked && with.tokens == none.tokens, name + ", a mask that allows all: the same rows and tokens as with none");
}

}  // namespace

int main() {
    test_request_mask({}, "own draw");
    test_request_mask({true, true, false, false}, "own draw, drafts");
    test_request_mask({true, false, true, false}, "model's draw");
    test_request_mask({true, true, true, false}, "model's draw, drafts");
    test_open_mask({}, "own draw");
    test_open_mask({true, true, false, false}, "own draw, drafts");
    test_before();
    test_one_chat({}, "own draw");
    test_one_chat({true, true, false, false}, "own draw, drafts");
    test_one_chat({true, false, true, false}, "model's draw");
    test_one_chat({true, true, true, false}, "model's draw, drafts");
    test_drafts();
    test_think_guard();
    test_mixed({}, "own draw");
    test_mixed({true, true, false, false}, "own draw, drafts");
    test_mixed({true, true, true, false}, "model's draw, drafts");
    test_wants_blanks({}, "own draw");
    test_wants_blanks({true, true, false, false}, "own draw, drafts");
    test_wants_blanks({true, true, true, false}, "model's draw, drafts");
    test_kept_prompt();
    test_refusals();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
