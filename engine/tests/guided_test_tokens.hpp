// SPDX-License-Identifier: Apache-2.0
// A small tokenizer.json for the tests of answer formats: every byte a token, some longer pieces, three added tokens.
#pragma once

#include "banz/core/guided/token_text.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace guided_test {

// Tokens 0 to 255 the single bytes, then pieces, then the added tokens 270 (end), 271 (closes the thinking) and 272 (opens it).
inline std::string tokenizer_json() {
    std::string out = R"({"decoder":{"type":"ByteLevel"},"added_tokens":[{"id":270,"content":"<end>"},{"id":271,"content":"<mark>"},{"id":272,"content":"<open>"}],)"
                      R"("model":{"type":"BPE","vocab":{)";
    const auto of = banz::core::guided::detail::byte_of_character();
    for (uint32_t c = 0u; c < of.size(); ++c) {
        if (of[c] < 0) continue;
        std::string spelt = c < 0x80u ? std::string(1u, char(c)) : std::string{char(0xC0u | c >> 6), char(0x80u | (c & 0x3Fu))};
        if (c == '"' || c == '\\') spelt.insert(0u, "\\");
        out += "\"" + spelt + "\":" + std::to_string(of[c]) + ",";
    }
    const char* pieces[] = {R"({\")", R"(\":)", "city", R"(\",\")", "hello", "\xC4\xA0" "world", "12", R"(\"}")", "\xC4\x8A\xC4\x8A", "true", R"(\"})", "}}"};
    uint32_t id = 256u;
    for (const char* p : pieces) {
        if (std::string(p) == R"(\"}")") p = R"(\"}\")";
        out += "\"" + std::string(p) + "\":" + std::to_string(id++) + ",";
    }
    return out + R"("<mark>":271}}})";
}

// One schema of data/guided_plans.txt: its table as the server writes it, and replies.
struct ServerPlan {
    std::string              schema, plan;
    std::vector<std::string> good, bad;
};

inline std::vector<ServerPlan> server_plans() {
    const std::string       here(__FILE__);
    std::ifstream           in(here.substr(0u, here.find_last_of('/')) + "/data/guided_plans.txt");
    std::vector<ServerPlan> out;
    for (std::string line; std::getline(in, line);) {
        const size_t      gap  = line.find(' ');
        const std::string word = line.substr(0u, gap), rest = gap == std::string::npos ? "" : line.substr(gap + 1u);
        if (word == "schema") out.push_back({rest, "", {}, {}});
        if (word == "plan") out.back().plan = rest;
        if (word == "good") out.back().good.push_back(rest);
        if (word == "bad") out.back().bad.push_back(rest);
    }
    return out;
}

}  // namespace guided_test
