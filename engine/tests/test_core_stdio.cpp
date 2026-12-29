// SPDX-License-Identifier: Apache-2.0
// test_core_stdio: the core stdio protocol (engine/include/banz/core/stdio): the escape of every byte, the cancel set
// in both named settings (digests recorded from the two copies it replaces), the effort rule, the parser's token
// bound and effort setting, and the loop frames byte for byte against lines recorded from the code they came from.

#include "banz/core/stdio/cancel_set.hpp"
#include "banz/core/stdio/channel.hpp"
#include "banz/core/stdio/frames.hpp"
#include "banz/core/stdio/json_tree.hpp"
#include "banz/core/stdio/line_io.hpp"
#include "banz/core/stdio/request_line.hpp"
#include "banz/core/stdio/text.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace io = banz::core::stdio;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

void eq(const std::string& got, const std::string& want, const std::string& what) {
    check(got == want, what + "\n  got  " + got + "\n  want " + want);
}

void test_text() {
    for (int c = 0; c < 256; ++c) {
        const std::string in(1, char(c));
        std::string       want = in;
        if (c == '"') want = "\\\"";
        else if (c == '\\') want = "\\\\";
        else if (c == '\b') want = "\\b";
        else if (c == '\f') want = "\\f";
        else if (c == '\n') want = "\\n";
        else if (c == '\r') want = "\\r";
        else if (c == '\t') want = "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", unsigned(c));
            want = b;
        }
        check(io::json_escape_str(in) == want, "escape of byte " + std::to_string(c));
    }
    eq(io::to_lower_copy("AbC\xC3\x89"), "abc\xC3\x89", "lower copy leaves non ASCII bytes");
}

// The digest the two old copies printed for 20000 random inserts and erases over 97 ids (lane corestdio replay).
uint64_t cancel_digest(size_t cap, bool tidy, size_t& size) {
    io::BoundedCancelSet set(cap, tidy);
    std::mt19937_64      rng(cap + 1u);
    uint64_t             digest = 0u;
    for (int i = 0; i < 20000; ++i) {
        const uint64_t id = rng() % 97u;
        const unsigned op = unsigned(rng() % 3u);
        if (op == 0u) set.insert(id);
        if (op == 1u) set.erase(id);
        digest = digest * 31u + (set.contains(id) ? 1u : 2u) + set.size();
    }
    size = set.size();
    return digest;
}

void test_cancel_set() {
    struct Want {
        size_t   cap;
        size_t   size;
        uint64_t plain;
        uint64_t tidy;
    };
    const Want wants[] = {{0u, 0u, 0xae6210ae119a0d57ULL, 0xae6210ae119a0d57ULL},
                          {1u, 1u, 0x6f8539a4572c79f6ULL, 0x6f8539a4572c79f6ULL},
                          {4u, 4u, 0x65422c8d35669fa8ULL, 0x65422c8d35669fa8ULL},
                          {64u, 43u, 0x401b34db2c28e83fULL, 0x841ff965b07c481fULL}};
    for (const Want& w : wants) {
        size_t     n = 0u;
        const auto c = std::to_string(w.cap);
        check(cancel_digest(w.cap, false, n) == w.plain && n == w.size, "cancel set cap " + c + ": the core loop's");
        check(cancel_digest(w.cap, true, n) == w.tidy && n == w.size, "cancel set cap " + c + " tidy: the channel loop's");
    }
    // The case that tells them apart: an erased id at the queue's front comes back while its old entry is still
    // queued (plain), or after tidy dropped it.
    for (const bool tidy : {false, true}) {
        io::BoundedCancelSet s(2u, tidy);
        s.insert(1u);
        s.insert(5u);
        check(s.erase(1u) && !s.erase(1u), "erase reports whether the id was in");
        s.insert(1u);
        s.insert(3u);
        check(s.contains(1u) == tidy && s.contains(5u) == !tidy,
              tidy ? "tidy: the comeback id keeps its new place" : "plain: its old entry evicts the comeback id");
        check(s.capacity() == 2u && s.evictions() == 1u, "capacity and eviction count");
    }
}

void test_effort_and_parse() {
    std::string out;
    check(io::effort_high_max("XHIGH", out) && out == "max", "xhigh reads as max");
    check(io::effort_high_max("High", out) && out == "high", "high");
    check(!io::effort_high_max("low", out) && !io::effort_high_max("", out), "low and empty refused");

    io::StdioCmd cmd{};
    std::string  err;
    const std::string far = "{\"cmd\":\"enqueue\",\"req_id\":6,\"prompt_ids\":[154880]}";
    check(io::kDefaultTokenBound == 154880u, "default token bound");
    check(!io::parse_stdio_jsonl_line(far, cmd, &err) && err == "Out-of-range token ID in 'prompt_ids'",
          "default bound refuses 154880");
    check(io::parse_stdio_jsonl_line(far, cmd, &err, 248320u) && cmd.kind == io::StdioCmdKind::Enqueue,
          "a model's bound takes it");
    const std::string low = "{\"cmd\":\"enqueue\",\"req_id\":6,\"prompt_ids\":[1],\"reasoning_effort\":\"low\"}";
    check(!io::parse_stdio_jsonl_line(low, cmd, &err) && err == "Invalid reasoning_effort 'low' (expected high|max|xhigh)",
          "default effort rule refuses low");
    const io::EffortRule any = [](std::string_view raw, std::string& o) {
        o.assign(raw);
        return true;
    };
    check(io::parse_stdio_jsonl_line(low, cmd, &err, io::kDefaultTokenBound, any) && cmd.gen.reasoning_effort == "low",
          "a model's effort rule is used");
    const std::string plain = "{\"cmd\":\"enqueue\",\"req_id\":7,\"prompt_ids\":[1]", steer = plain + ",\"steer\":";
    check(io::parse_stdio_jsonl_line(plain + "}", cmd, &err) && cmd.gen.steer_enabled, "no steer field: steering stays on");
    check(io::parse_stdio_jsonl_line(steer + "false}", cmd, &err) && !cmd.gen.steer_enabled, "steer false turns a chat off");
    check(!io::parse_stdio_jsonl_line(steer + "3}", cmd, &err) && err == "Invalid 'steer'", "a steer value that is no bool");
    std::string many = "{\"cmd\":\"enqueue\",\"req_id\":5,\"prompt_ids\":[1],\"sys_ckpt_ends\":[";
    for (size_t i = 0u; i <= io::kMaxSysCkptItems; ++i) many += (i ? "," : "") + std::to_string(i);
    check(!io::parse_stdio_jsonl_line(many + "]}", cmd, &err) && err == "Too many entries in 'sys_ckpt_ends' (max 16)",
          "sys checkpoint cap");
    check(!io::parse_stdio_jsonl_line("{\"cmd\":\"cancel\"}", cmd, &err) && err == "cancel command missing 'id'",
          "cancel without id");
    io::detail::JsonCursor cur("{\"a\": [1, {\"b\": null}], \"c\": \"\\u00e9\"} ");
    check(cur.skip_value() && cur.eof(), "the cursor skips a nested object to the end");
}

io::StdioStats stats5() {
    io::StdioStats st{};
    st.prompt_tokens          = 105u;
    st.cached_tokens          = 15u;
    st.prefix_prefill_skipped = true;
    st.output_tokens          = 7u;
    st.draft_k                = 5u;
    st.accepted_drafts        = 6.25;
    st.step_ms                = 3.14159;
    st.ttft_ms                = 271.8281;
    st.decode_tok_s           = 49.75;
    st.free_hbm_bytes         = 123456789ULL;
    st.free_hbm_gib           = 0.115;
    st.checkpoint_id          = 905ULL;
    st.checkpoint_tokens      = 500u;
    st.checkpoint_bytes       = 4096ULL;
    st.slot_id                = 4;
    st.dsa_kpool_saved        = true;
    return st;
}

void test_frames() {
    eq(io::format_pong_jsonl(18446744073709551615ULL), "{\"event\":\"pong\",\"seq\":18446744073709551615}", "pong");
    eq(io::format_progress_jsonl(4, 99), "{\"event\":\"progress\",\"id\":4,\"done_tokens\":99}", "progress v1");
    eq(io::format_progress_v2_jsonl(5, 12, true),
       "{\"event\":\"progress\",\"id\":5,\"req_id\":5,\"done_tokens\":12,\"prefilled\":12,\"queued\":true}", "progress v2");
    eq(io::format_cancelled_jsonl(6, 77), "{\"event\":\"cancelled\",\"id\":6,\"req_id\":6,\"checkpoint_id\":77}",
       "cancelled");
    eq(io::format_cmd_error_jsonl("bad \"x\"\n", 4, true, true),
       "{\"event\":\"error\",\"cmd_seq\":4,\"error\":\"bad \\\"x\\\"\\n\",\"fatal\":true}", "command error");
    eq(io::format_token_jsonl(10, 128821, "t\xC3\xA9\"", false, 1.0, 0.0, true, true),
       "{\"event\":\"token\",\"req_id\":10,\"id\":10,\"tok\":128821,\"text\":\"t\xC3\xA9\\\"\",\"is_thinking\":false,"
       "\"score_nan\":true,\"done\":false}",
       "token v2 with a bad score");
    eq(io::format_terminal_jsonl(11, 77, false, "stop", stats5()),
       "{\"id\":11,\"tok\":77,\"is_thinking\":false,\"done\":true,\"finish_reason\":\"stop\",\"checkpoint_id\":905,"
       "\"checkpoint_tokens\":105,\"checkpoint_bytes\":4096,\"slot_id\":4,\"stats\":{\"prompt_tokens\":105,"
       "\"cached_tokens\":15,\"prefix_prefill_skipped\":true,\"output_tokens\":7,\"draft_k\":5,\"accepted_drafts\":6.250,"
       "\"step_ms\":3.142,\"ttft_ms\":271.828,\"decode_tok_s\":49.750,\"free_hbm_bytes\":123456789,\"free_hbm_gib\":0.115,"
       "\"checkpoint_id\":905,\"checkpoint_tokens\":105,\"checkpoint_bytes\":4096,\"spec_compatible\":false,"
       "\"dsa_kpool_saved\":true}}",
       "done v1 with a checkpoint");
    eq(io::format_checkpoint_evicted_jsonl({3, 0, 3, 4}),
       "{\"event\":\"checkpoint_evicted\",\"checkpoint_ids\":[3,4],\"reason\":\"lru\"}", "checkpoint evicted");
    eq(io::format_error_jsonl(12, "no \\ way", true),
       "{\"event\":\"error\",\"req_id\":12,\"id\":12,\"done\":true,\"error\":\"no \\\\ way\"}", "error v2");
}

void test_json_tree() {
    using K = io::JsonVal::Kind;
    io::JsonVal root{};
    std::string err;
    check(io::JsonParser("{\"id\":8,\"prompt_ids\":[1.5e0, 2e3, 3.0]}").parse(root, &err) &&
              root.get("id") != nullptr && root.get("id")->kind == K::Int && root.get("id")->ival == 8,
          "tree: an object with an int");
    const io::JsonVal* p = root.get("prompt_ids");
    check(p != nullptr && p->arr.size() == 3u && p->arr[0].kind == K::Double && p->arr[0].dval == 1.5 &&
              p->arr[1].dval == 2000.0 && p->raw_slice == "[1.5e0, 2e3, 3.0]",
          "tree: doubles and the raw slice");
    io::JsonVal big{};
    check(io::JsonParser("18446744073709551615").parse(big, &err) && big.kind == K::Uint &&
              big.uval == std::numeric_limits<uint64_t>::max(),
          "tree: the largest u64");
    const std::pair<const char*, const char*> bad[] = {{"\"bad \\x\"", "invalid JSON escape"},
                                                       {"\"ctl \x01\"", "unescaped control byte in JSON string"},
                                                       {"{\"a\":1} x", "trailing characters after JSON value"},
                                                       {"{\"a\":tru}", "unexpected token in JSON"}};
    for (const auto& [line, want] : bad) {
        io::JsonVal v{};
        err.clear();
        check(!io::JsonParser(line).parse(v, &err) && err == want, std::string("tree refuses: ") + want);
    }
}

std::string read_back(std::FILE* f) {
    std::string out;
    std::rewind(f);
    for (int c = std::fgetc(f); c != EOF; c = std::fgetc(f)) out.push_back(char(c));
    return out;
}

void test_channel() {
    using Ch = io::JsonlChannel;
    std::FILE* f = std::tmpfile();
    {
        Ch ch;
        ch.bind_file(f, false);
        ch.send_loading("dflash2", 0.8);
        ch.send_ready("m", 4, true, "high", 8, true, true, false, true, 0u, ",\"x\":1");
        ch.send_line("{\"x\":7}");
    }
    eq(read_back(f),
       "{\"event\":\"loading\",\"stage\":\"dflash2\",\"progress\":0.800}\n"
       "{\"event\":\"ready\",\"protocol_version\":2,\"max_slots\":8,\"continuous_batching\":true,\"chunked_prefill\":true,"
       "\"prefix_checkpoints\":false,\"queued_progress\":true,\"model\":\"m\",\"tp\":4,\"preserve_thinking\":true,"
       "\"reasoning_effort\":\"high\",\"x\":1}\n{\"x\":7}\n",
       "channel lines: loading, ready with the model's fields, a line of the loop");
    std::fclose(f);
}

void test_plumbing() {
    eq(io::format_loading_jsonl(), "{\"event\":\"loading\"}", "loading, bare");
    eq(io::format_loading_jsonl("x", 7.0), "{\"event\":\"loading\",\"stage\":\"x\",\"progress\":1.000}", "loading, clamped");
    eq(io::format_loading_jsonl("y"), "{\"event\":\"loading\",\"stage\":\"y\"}", "loading, no progress");
    eq(io::format_loop_ready_jsonl("m", 1, 1, false, false, ""),
       "{\"event\":\"ready\",\"model\":\"m\",\"tp\":1,\"protocol_version\":1,\"max_slots\":1}", "loop ready v1");
    eq(io::format_loop_ready_jsonl("m", 4, 24, true, true, ",\"queue_room\":5"),
       "{\"event\":\"ready\",\"model\":\"m\",\"tp\":4,\"protocol_version\":2,\"max_slots\":24,\"continuous_batching\":true,"
       "\"chunked_prefill\":true,\"prefix_checkpoints\":true,\"queued_progress\":true,\"queue_room\":5}",
       "loop ready v2 with the model's queue room");
    eq(io::format_loop_ready_jsonl("m", 4, 1, true, false, ""),
       "{\"event\":\"ready\",\"model\":\"m\",\"tp\":4,\"protocol_version\":2,\"max_slots\":1,\"continuous_batching\":false,"
       "\"chunked_prefill\":true,\"prefix_checkpoints\":false,\"queued_progress\":false}",
       "loop ready v2 with one place");
    std::FILE* f = std::tmpfile();
    check(io::write_line(f, "{\"a\":1}") && io::write_line(f, ""), "line writer");
    eq(read_back(f), "{\"a\":1}\n\n", "line writer bytes");
    std::fclose(f);
    // The take-over in a child whose fd 1 and 2 are pipes: frames on the old fd 1, prints on fd 2.
    for (const bool line_buffered : {false, true}) {
        int out_p[2];
        int err_p[2];
        check(::pipe(out_p) == 0 && ::pipe(err_p) == 0, "pipes");
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::dup2(out_p[1], STDOUT_FILENO);
            ::dup2(err_p[1], STDERR_FILENO);
            ::close(out_p[0]);
            ::close(err_p[0]);
            std::FILE* proto = io::take_stdout(line_buffered);
            const bool ok    = proto != nullptr && io::write_line(proto, "{\"event\":\"ready\"}");
            std::printf("noise\n");
            std::fflush(stdout);
            ::_exit(ok ? 0 : 3);
        }
        ::close(out_p[1]);
        ::close(err_p[1]);
        std::string out;
        std::string err;
        char        b[256];
        for (ssize_t n = ::read(out_p[0], b, sizeof(b)); n > 0; n = ::read(out_p[0], b, sizeof(b))) out.append(b, size_t(n));
        for (ssize_t n = ::read(err_p[0], b, sizeof(b)); n > 0; n = ::read(err_p[0], b, sizeof(b))) err.append(b, size_t(n));
        int status = -1;
        ::waitpid(pid, &status, 0);
        ::close(out_p[0]);
        ::close(err_p[0]);
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "take-over child exit");
        eq(out, "{\"event\":\"ready\"}\n", "take-over: frames on the old stdout");
        eq(err, "noise\n", "take-over: prints on stderr");
    }
}

}  // namespace

int main() {
    test_text();
    test_cancel_set();
    test_effort_and_parse();
    test_frames();
    test_json_tree();
    test_channel();
    test_plumbing();
    std::printf("test_core_stdio: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
