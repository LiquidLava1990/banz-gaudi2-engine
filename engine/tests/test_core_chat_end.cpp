// Core chat end rule (engine/include/banz/core/serve/chat_end.hpp): after a token is sent, the chat goes on or ends
// with the reason the client sees. An end token is "stop", a full reply is "length", a token that is not finite or
// not a token id is "error" (never "length": the client must not take a broken step for a full reply). No card.
#include "banz/core/serve/chat_end.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

namespace cs = banz::core::serve;

bool reason_is(cs::ChatEnd e, const char* want) {
    const char* got = cs::finish_reason(e);
    return got != nullptr && std::strcmp(got, want) == 0;
}

void check_rule() {
    check(cs::chat_end(5, false, false, 1u, 8u) == cs::ChatEnd::kGoOn, "a plain token in room goes on");
    check(cs::chat_end(7, false, true, 1u, 8u) == cs::ChatEnd::kStop, "an end token stops");
    check(cs::chat_end(5, false, false, 8u, 8u) == cs::ChatEnd::kLength, "the last token of the room is length");
    check(cs::chat_end(5, true, false, 1u, 8u) == cs::ChatEnd::kError, "a token that is not finite is error");
    check(cs::chat_end(-1, false, false, 1u, 8u) == cs::ChatEnd::kError, "a negative token id is error");
    check(cs::chat_end(-1, true, false, 3u, 8u) == cs::ChatEnd::kError, "not finite and negative is error, not length");
    check(cs::chat_end(7, false, true, 8u, 8u) == cs::ChatEnd::kStop, "an end token on the last place stops");
    check(cs::chat_end(5, true, false, 8u, 8u) == cs::ChatEnd::kLength,
          "a full room is length before a bad score (the order the live runner keeps)");
}

void check_reasons() {
    check(cs::finish_reason(cs::ChatEnd::kGoOn) == nullptr, "going on has no reason");
    check(reason_is(cs::ChatEnd::kStop, "stop"), "stop reads stop");
    check(reason_is(cs::ChatEnd::kLength, "length"), "length reads length");
    check(reason_is(cs::ChatEnd::kError, "error"), "error reads error");
}

}  // namespace

int main() {
    check_rule();
    check_reasons();
    std::printf("test_core_chat_end: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
