// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's text helpers: lower case copy and the JSON string escape every frame uses.
#pragma once

#include <cctype>
#include <cstdio>
#include <string>
#include <string_view>

namespace banz::core::stdio {

inline std::string to_lower_copy(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (const unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

}  // namespace banz::core::stdio
