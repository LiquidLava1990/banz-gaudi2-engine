// test_serve_request: the serve loop's one request type (engine/include/banz/core/serve/request.hpp). The protocol
// parser of the DeepSeek runner fills it directly (its request, command, sampling and mask types are the core types,
// not copies), so the core loop reads one type whatever model it serves. Cases: the core defaults, the mask rules,
// the parser on generate, enqueue, cancel, evict and ping lines.
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/request.hpp"
#include "banz_glm53_p3_helpers.hpp"

#include <cstdio>
#include <string>
#include <type_traits>

namespace cs = banz::core::serve;
namespace gp = banz_glm53_p3;

static_assert(std::is_same_v<gp::StdioGenerateReq, cs::Request>, "the DeepSeek parser fills the core request");
static_assert(std::is_same_v<gp::StdioCmd, cs::Cmd>, "the DeepSeek parser fills the core command");
static_assert(std::is_same_v<gp::StdioCmdKind, cs::CmdKind>, "one command kind");
static_assert(std::is_same_v<gp::SamplingParams, cs::Sampling>, "one sampling type");
static_assert(std::is_same_v<gp::VocabBitmaskPayload, cs::VocabMask>, "one vocabulary mask type");

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

void core_defaults() {
    const cs::Request r{};
    check(r.id == 0u && r.req_id.empty() && !r.is_v2_enqueue && r.prompt_ids.empty(), "default ids empty");
    check(r.max_tokens == cs::kDefaultMaxTokens && r.max_tokens == 256u, "default max_tokens 256");
    check(r.reasoning_effort.empty() && r.preserve_thinking && r.steer_enabled, "default effort and thinking");
    check(r.slot_affinity == -1 && !r.has_checkpoint_id && r.checkpoint_tag.empty(), "default seat and checkpoint");
    check(!r.vocab_bitmask.present && r.levers_json.empty(), "default mask and levers");
    const cs::Sampling s{};
    check(s.temperature == 0.0f && !s.do_sample && s.effective_inv_temp() == 0.0f && !s.has_penalties(),
          "default sampling is greedy");
}

void mask_rules() {
    cs::VocabMask m{};
    m.present     = true;
    m.active_cols = 40u;
    m.mask_words  = 2u;
    m.words       = {0x0000000Fu, 0x1u};
    check(m.valid(64u) && !m.valid(32u), "mask valid against the vocabulary");
    check(m.is_allowed(0u) && m.is_allowed(3u) && !m.is_allowed(4u) && m.is_allowed(32u), "mask bits");
    check(!m.is_allowed(50u), "mask tail refused");
    check(!m.is_all_allowed(64u), "mask is not all allowed");
    m.mode = "all_allowed";
    check(m.is_all_allowed(64u), "all_allowed mode");
}

void deepseek_parser() {
    std::string err;
    cs::Cmd     c{};
    const bool  ok = gp::parse_stdio_jsonl_line(
        "{\"cmd\":\"enqueue\",\"id\":42,\"req_id\":42,\"prompt_ids\":[1,2,3,4],\"max_tokens\":64,"
        "\"checkpoint_id\":101,\"checkpoint_tokens\":2,\"slot_affinity\":3,\"prefill_budget_tokens\":2048,"
        "\"temperature\":0.7,\"top_k\":40,\"seed\":9}",
        c, &err);
    check(ok && c.kind == cs::CmdKind::Enqueue && c.gen.is_v2_enqueue && c.gen.id == 42u, "enqueue parsed");
    check(c.gen.prompt_ids.size() == 4u && c.gen.max_tokens == 64u && c.gen.slot_affinity == 3, "enqueue fields");
    check(c.gen.has_checkpoint_id && c.gen.checkpoint_id == 101u && c.gen.checkpoint_tokens == 2u, "enqueue checkpoint");
    check(c.gen.prefill_budget_tokens == 2048u, "enqueue piece budget");
    check(c.gen.sampling.do_sample && c.gen.sampling.top_k == 40 && c.gen.sampling.has_seed && c.gen.sampling.seed == 9u,
          "enqueue sampling");
    check(gp::parse_stdio_jsonl_line("{\"id\":7,\"prompt_ids\":[5,6],\"max_tokens\":8}", c, &err) &&
              c.kind == cs::CmdKind::Generate && !c.gen.is_v2_enqueue && c.gen.max_tokens == 8u,
          "legacy generate parsed");
    check(gp::parse_stdio_jsonl_line("{\"id\":8,\"prompt_ids\":[5]}", c, &err) && c.gen.max_tokens == 256u,
          "generate keeps the 256 default");
    check(gp::parse_stdio_jsonl_line("{\"cmd\":\"cancel\",\"req_id\":42}", c, &err) && c.kind == cs::CmdKind::Cancel &&
              c.id == 42u,
          "cancel parsed");
    check(gp::parse_stdio_jsonl_line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":101,\"cmd_seq\":9}", c, &err) &&
              c.kind == cs::CmdKind::EvictSlot && c.checkpoint_id == 101u && c.has_cmd_seq && c.cmd_seq == 9u,
          "evict parsed");
    check(gp::parse_stdio_jsonl_line("{\"cmd\":\"ping\",\"seq\":5}", c, &err) && c.kind == cs::CmdKind::Ping &&
              c.seq == 5u,
          "ping parsed");
    const char* big = "{\"id\":9,\"prompt_ids\":[200000,5]}";
    check(!gp::parse_stdio_jsonl_line(big, c, &err), "token past the default bound refused");
    check(gp::parse_stdio_jsonl_line(big, c, &err, 248320u) && c.gen.prompt_ids.size() == 2u &&
              c.gen.prompt_ids[0] == 200000,
          "token bound from the model");
}

// The start of the prompt's last message (BANZ_CORE_LADDER_LAYERS 3): sent by a client that knows it, else the last
// turn opening token of the model's facts; 0 when neither.
void last_turn_start() {
    std::string err;
    cs::Cmd     c{};
    check(gp::parse_stdio_jsonl_line("{\"cmd\":\"enqueue\",\"id\":3,\"prompt_ids\":[1,2,3],\"last_turn_start\":2}", c,
                                     &err) &&
              c.gen.last_turn_start == 2u,
          "last turn start parsed");
    check(gp::parse_stdio_jsonl_line("{\"cmd\":\"enqueue\",\"id\":4,\"prompt_ids\":[1,2,3]}", c, &err) &&
              c.gen.last_turn_start == 0u,
          "last turn start absent: 0");
    check(!gp::parse_stdio_jsonl_line("{\"id\":5,\"prompt_ids\":[1],\"last_turn_start\":\"x\"}", c, &err),
          "last turn start not a number refused");
    check(gp::parse_stdio_jsonl_line("{\"id\":6,\"prompt_ids\":[1],\"max_thinking_tokens\":900}", c, &err) &&
              c.gen.max_thinking_tokens == 900u &&
              !gp::parse_stdio_jsonl_line("{\"id\":6,\"prompt_ids\":[1],\"max_thinking_tokens\":\"x\"}", c, &err),
          "most thinking tokens parsed, not a number refused");
    const cs::ModelFacts f = cs::with_turn_opens(cs::facts_last_token_thinking({1}, 7, 8), {11, 12});
    check(f.last_turn_start({0, 12, 5, 11, 6, 6, 3}) == 3u && f.last_turn_start({0, 12, 5}) == 1u,
          "facts: the last turn opening token");
    check(f.last_turn_start({0, 5, 6}) == 0u && f.last_turn_start({}) == 0u && f.is_end(1),
          "facts: none found is 0, the end tokens kept");
    check(cs::ModelFacts{}.last_turn_start({11, 12}) == 0u, "facts without turn tokens: 0");
}

}  // namespace

int main() {
    core_defaults();
    mask_rules();
    deepseek_parser();
    last_turn_start();
    std::printf("%s test_serve_request: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
