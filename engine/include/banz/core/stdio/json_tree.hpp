// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's tree parser: one JSON line into a value tree (RFC 8259, nesting to 64, the exact source
// slice of every value kept for forwarding). The channel loop reads its requests with it.
#pragma once

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::stdio {

struct JsonVal {
    enum class Kind : uint8_t { Null, Bool, Int, Uint, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    uint64_t uval = 0ULL;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;
    std::string raw_slice; // exact UTF-8 source slice for forwarding `"levers":{...}`

    const JsonVal* get(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::optional<std::string> as_str() const {
        return (kind == Kind::String) ? std::optional<std::string>(sval) : std::nullopt;
    }
    std::optional<bool> as_bool() const noexcept {
        return (kind == Kind::Bool) ? std::optional<bool>(bval) : std::nullopt;
    }
    std::optional<int64_t> as_i64() const noexcept {
        if (kind == Kind::Int) return ival;
        if (kind == Kind::Double && std::isfinite(dval)) return static_cast<int64_t>(dval);
        return std::nullopt;
    }
    std::optional<uint64_t> as_u64() const noexcept {
        if (kind == Kind::Uint) return uval;
        if (kind == Kind::Int && ival >= 0) return static_cast<uint64_t>(ival);
        if (kind == Kind::Double && std::isfinite(dval) && dval >= 0.0) return static_cast<uint64_t>(dval);
        return std::nullopt;
    }
    std::optional<double> as_f64() const noexcept {
        if (kind == Kind::Double) return dval;
        if (kind == Kind::Uint) return static_cast<double>(uval);
        if (kind == Kind::Int) return static_cast<double>(ival);
        return std::nullopt;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) noexcept : s_(s) {}

    bool parse(JsonVal& out, std::string* err = nullptr) {
        skip_ws();
        if (!parse_val(out, 0, err)) return false;
        skip_ws();
        if (p_ != s_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    std::string_view s_;
    size_t p_ = 0u;
    static constexpr int kMaxDepth = 64;

    void skip_ws() noexcept {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
            else break;
        }
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (p_ + 4u > s_.size()) return false;
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_str(std::string& out, std::string* err) {
        if (p_ >= s_.size() || s_[p_] != '"') {
            if (err) *err = "expected '\"'";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) { if (err) *err = "unterminated escape"; return false; }
                const char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) { if (err) *err = "bad \\uXXXX escape"; return false; }
                        append_utf8(out, cp);
                        break;
                    }
                    default: if (err) *err = "invalid JSON escape"; return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                if (err) *err = "unescaped control byte in JSON string";
                return false;
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "unterminated JSON string";
        return false;
    }

    bool parse_val(JsonVal& out, int depth, std::string* err) {
        if (depth > kMaxDepth) { if (err) *err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (p_ >= s_.size()) { if (err) *err = "unexpected EOF in JSON"; return false; }
        const size_t start = p_;
        const char c = s_[p_];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            if (!parse_str(out.sval, err)) return false;
        } else if (c == '{') {
            out.kind = JsonVal::Kind::Object;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
            } else {
                for (;;) {
                    skip_ws();
                    std::string k;
                    if (!parse_str(k, err)) return false;
                    skip_ws();
                    if (p_ >= s_.size() || s_[p_] != ':') { if (err) *err = "expected ':'"; return false; }
                    ++p_;
                    JsonVal v{};
                    if (!parse_val(v, depth + 1, err)) return false;
                    out.obj.emplace_back(std::move(k), std::move(v));
                    skip_ws();
                    if (p_ >= s_.size()) { if (err) *err = "unterminated object"; return false; }
                    if (s_[p_] == '}') { ++p_; break; }
                    if (s_[p_] != ',') { if (err) *err = "expected ',' or '}'"; return false; }
                    ++p_;
                }
            }
        } else if (c == '[') {
            out.kind = JsonVal::Kind::Array;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
            } else {
                for (;;) {
                    JsonVal v{};
                    if (!parse_val(v, depth + 1, err)) return false;
                    out.arr.push_back(std::move(v));
                    skip_ws();
                    if (p_ >= s_.size()) { if (err) *err = "unterminated array"; return false; }
                    if (s_[p_] == ']') { ++p_; break; }
                    if (s_[p_] != ',') { if (err) *err = "expected ',' or ']'"; return false; }
                    ++p_;
                }
            }
        } else if (s_.substr(p_, 4u) == "true") {
            out.kind = JsonVal::Kind::Bool; out.bval = true; p_ += 4u;
        } else if (s_.substr(p_, 5u) == "false") {
            out.kind = JsonVal::Kind::Bool; out.bval = false; p_ += 5u;
        } else if (s_.substr(p_, 4u) == "null") {
            out.kind = JsonVal::Kind::Null; p_ += 4u;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            bool is_flt = false;
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            if (p_ < s_.size() && s_[p_] == '.') {
                is_flt = true; ++p_;
                while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                is_flt = true; ++p_;
                if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
                while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            }
            const std::string num(s_.substr(start, p_ - start));
            char* ep = nullptr;
            if (!is_flt) {
                errno = 0;
                if (c != '-') {
                    const unsigned long long uv = std::strtoull(num.c_str(), &ep, 10);
                    if (errno == 0 && ep == num.c_str() + num.size()) {
                        out.uval = static_cast<uint64_t>(uv);
                        out.dval = static_cast<double>(uv);
                        if (out.uval <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                            out.kind = JsonVal::Kind::Int;
                            out.ival = static_cast<int64_t>(out.uval);
                        } else {
                            out.kind = JsonVal::Kind::Uint;
                        }
                    } else {
                        is_flt = true;
                    }
                } else {
                    const long long iv = std::strtoll(num.c_str(), &ep, 10);
                    if (errno == 0 && ep == num.c_str() + num.size()) {
                        out.kind = JsonVal::Kind::Int;
                        out.ival = static_cast<int64_t>(iv);
                        out.dval = static_cast<double>(iv);
                    } else {
                        is_flt = true;
                    }
                }
            }
            if (is_flt) {
                const double dv = std::strtod(num.c_str(), &ep);
                if (ep != num.c_str() + num.size()) { if (err) *err = "invalid JSON number"; return false; }
                out.kind = JsonVal::Kind::Double;
                out.dval = dv;
            }
        } else {
            if (err) *err = "unexpected token in JSON";
            return false;
        }
        out.raw_slice = std::string(s_.substr(start, p_ - start));
        return true;
    }
};

}  // namespace banz::core::stdio
