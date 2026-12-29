// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's request lines: the cursor (a no allocation JSON reader over one line) and the parser of a
// command line (generate, enqueue, cancel, evict, ping, shutdown) into the serve loop's request.
// Named settings: the token bound (kDefaultTokenBound unless the model gives its vocabulary) and the effort rule.
#pragma once

#include "banz/core/serve/request.hpp"
#include "banz/core/stdio/text.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::stdio {

using StdioCmdKind        = ::banz::core::serve::CmdKind;
using StdioGenerateReq    = ::banz::core::serve::Request;
using StdioCmd            = ::banz::core::serve::Cmd;
using SamplingParams      = ::banz::core::serve::Sampling;
using VocabBitmaskPayload = ::banz::core::serve::VocabMask;

// Prompt token ids at or past this are refused unless the model sets its vocabulary (the bound the parser had).
inline constexpr uint32_t kDefaultTokenBound = 154880u;
// Most entries a request's sys_ckpt_ends may hold.
inline constexpr size_t   kMaxSysCkptItems   = 16u;

namespace detail {

class JsonCursor {
public:
    explicit JsonCursor(std::string_view s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }
    bool eof() noexcept { skip_ws(); return pos_ >= s_.size(); }
    char peek() noexcept { skip_ws(); return (pos_ < s_.size()) ? s_[pos_] : '\0'; }
    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) { ++pos_; return true; }
        return false;
    }
    size_t pos() const noexcept { return pos_; }
    std::string_view slice(size_t a, size_t b) const noexcept {
        return (a <= b && b <= s_.size()) ? s_.substr(a, b - a) : std::string_view{};
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (!consume('\"')) return false;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '\"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '\"': out.push_back('\"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > s_.size()) return false;
                        uint32_t cp = 0u;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.substr(pos_, 4u) == "true")  { pos_ += 4u; out = true;  return true; }
        if (s_.substr(pos_, 5u) == "false") { pos_ += 5u; out = false; return true; }
        return false;
    }

    bool parse_null() {
        skip_ws();
        if (s_.substr(pos_, 4u) == "null") { pos_ += 4u; return true; }
        return false;
    }

    bool parse_number_token(std::string& tok) {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        bool any = false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
            any = true;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
                any = true;
            }
        }
        if (any && pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            bool exp_any = false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
                exp_any = true;
            }
            if (!exp_any) return false;
        }
        if (!any) return false;
        tok.assign(s_.substr(start, pos_ - start));
        return true;
    }

    bool parse_u64(uint64_t& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty() || tok[0] == '-' || tok.size() > 20u) return false;
        if (!std::isdigit(static_cast<unsigned char>(tok[0]))) return false;
        char* ep = nullptr;
        errno = 0;
        const unsigned long long v = std::strtoull(tok.c_str(), &ep, 10);
        if (errno == ERANGE || !ep || *ep != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    }

    bool parse_i64(int64_t& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty()) return false;
        char* ep = nullptr;
        const long long v = std::strtoll(tok.c_str(), &ep, 10);
        if (!ep || *ep != '\0') return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    bool parse_f64(double& out) {
        std::string tok;
        if (!parse_number_token(tok) || tok.empty()) return false;
        char* ep = nullptr;
        const double v = std::strtod(tok.c_str(), &ep);
        if (!ep || *ep != '\0' || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        const char c = peek();
        if (c == '\"') { std::string tmp; return parse_string(tmp); }
        if (c == 't' || c == 'f') { bool b = false; return parse_bool(b); }
        if (c == 'n') { return parse_null(); }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        std::string num;
        return parse_number_token(num);
    }

private:
    std::string_view s_;
    size_t           pos_ = 0u;
};

inline bool parse_bitmask_obj(JsonCursor& cur, VocabBitmaskPayload& bm) {
    bm = VocabBitmaskPayload{};
    if (cur.parse_null()) return true;
    if (!cur.consume('{')) return false;
    bm.present = true;
    if (cur.consume('}')) return true;
    for (;;) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) return false;
        if (k == "kernel") {
            if (!cur.parse_string(bm.kernel)) return false;
        } else if (k == "mode") {
            if (!cur.parse_string(bm.mode)) return false;
        } else if (k == "active_cols") {
            uint64_t v = 0ULL;
            if (!cur.parse_u64(v)) return false;
            bm.active_cols = static_cast<uint32_t>(v);
        } else if (k == "mask_words") {
            uint64_t v = 0ULL;
            if (!cur.parse_u64(v)) return false;
            bm.mask_words = static_cast<uint32_t>(v);
        } else if (k == "mask_tail") {
            if (!cur.parse_bool(bm.mask_tail)) return false;
        } else if (k == "words") {
            if (!cur.consume('[')) return false;
            bm.words.clear();
            if (!cur.consume(']')) {
                for (;;) {
                    uint64_t w = 0ULL;
                    if (!cur.parse_u64(w)) return false;
                    bm.words.push_back(static_cast<uint32_t>(w));
                    if (cur.consume(']')) break;
                    if (!cur.consume(',')) return false;
                }
            }
        } else {
            if (!cur.skip_value()) return false;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

} // namespace detail

// The effort rule of the parser: high, max and xhigh (read as max), any case; everything else is refused.
inline bool effort_high_max(std::string_view raw, std::string& out) {
    const std::string v = to_lower_copy(raw);
    if (v == "high") { out = "high"; return true; }
    if (v == "max" || v == "xhigh") { out = "max"; return true; } // xhigh -> max auto-map!
    return false;
}

// A model's effort rule: true with the value the request keeps, false to refuse the request.
using EffortRule = bool (*)(std::string_view raw, std::string& out);

// `token_bound`: prompt token ids at or past it are refused (the model's vocabulary). `effort_rule`: the model's
// reasoning_effort values (effort_high_max unless given).
inline bool parse_stdio_jsonl_line(std::string_view line, StdioCmd& out, std::string* err = nullptr,
                                   uint32_t token_bound = kDefaultTokenBound,
                                   EffortRule effort_rule = &effort_high_max) {
    out = StdioCmd{};
    detail::JsonCursor cur(line);
    if (!cur.consume('{')) {
        if (err) *err = "Expected JSON object";
        return false;
    }
    std::string cmd_str;
    bool has_id = false;
    bool has_req_id = false;
    bool has_temp = false;
    bool saw_do_sample = false;
    bool explicit_do_sample = false;
    std::string deferred_err;

    if (!cur.consume('}')) {
        for (;;) {
            std::string k;
            if (!cur.parse_string(k) || !cur.consume(':')) {
                if (err) *err = "Malformed JSON key/colon";
                return false;
            }
            if (k == "cmd") {
                if (!cur.parse_string(cmd_str)) {
                    if (err) *err = "Invalid 'cmd' string";
                    return false;
                }
            } else if (k == "seq") {
                if (!cur.parse_u64(out.seq)) {
                    if (err) *err = "Invalid 'seq' uint64";
                    return false;
                }
            } else if (k == "cmd_seq") {
                if (!cur.parse_null()) {
                    if (!cur.parse_u64(out.cmd_seq)) {
                        if (err) *err = "Invalid 'cmd_seq' uint64";
                        return false;
                    }
                    out.has_cmd_seq = true;
                }
            } else if (k == "req_id") {
                if (!cur.parse_u64(out.id)) {
                    if (err) *err = "Invalid 'req_id' uint64";
                    return false;
                }
                out.gen.id = out.id;
                has_id = true;
                has_req_id = true;
            } else if (k == "id") {
                uint64_t iv = 0ULL;
                if (!cur.parse_u64(iv)) {
                    if (err) *err = "Invalid 'id' uint64";
                    return false;
                }
                if (!has_req_id) {
                    out.id = iv;
                    out.gen.id = iv;
                }
                has_id = true;
            } else if (k == "checkpoint_id") {
                if (!cur.parse_null()) {
                    uint64_t cid = 0ULL;
                    bool cid_ok = false;
                    const char pk = cur.peek();
                    if (pk == '\"') {
                        std::string cs;
                        if (!cur.parse_string(cs)) {
                            if (err) *err = "Invalid 'checkpoint_id' string";
                            return false;
                        }
                        if (cs.empty()) {
                            if (deferred_err.empty()) deferred_err = "Invalid or empty 'checkpoint_id' string";
                        } else if (cs.size() > 20u || !std::isdigit(static_cast<unsigned char>(cs[0]))) {
                            if (deferred_err.empty()) deferred_err = "Invalid numeric 'checkpoint_id' string";
                        } else {
                            char* ep = nullptr;
                            errno = 0;
                            const unsigned long long v = std::strtoull(cs.c_str(), &ep, 10);
                            if (errno == ERANGE || !ep || *ep != '\0') {
                                if (deferred_err.empty()) deferred_err = "Invalid or overflowing 'checkpoint_id' string";
                            } else {
                                cid = static_cast<uint64_t>(v);
                                cid_ok = true;
                            }
                        }
                    } else if (std::isdigit(static_cast<unsigned char>(pk)) || pk == '-') {
                        if (cur.parse_u64(cid)) {
                            cid_ok = true;
                        } else if (deferred_err.empty()) {
                            deferred_err = "Invalid 'checkpoint_id' uint64";
                        }
                    } else {
                        if (!cur.skip_value()) {
                            if (err) *err = "Invalid 'checkpoint_id' uint64";
                            return false;
                        }
                        if (deferred_err.empty()) deferred_err = "Invalid 'checkpoint_id' uint64";
                    }
                    if (cid_ok) {
                        out.checkpoint_id = cid;
                        out.has_checkpoint_id = true;
                        out.gen.checkpoint_id = cid;
                        out.gen.has_checkpoint_id = true;
                    }
                }
            } else if (k == "checkpoint_tokens") {
                if (!cur.parse_null()) {
                    uint64_t ct = 0ULL;
                    if (!cur.parse_u64(ct)) {
                        if (err) *err = "Invalid 'checkpoint_tokens' uint64";
                        return false;
                    }
                    out.gen.checkpoint_tokens = static_cast<uint32_t>(std::min<uint64_t>(ct, 1048576ULL));
                    out.gen.has_checkpoint_tokens = true;
                }
            } else if (k == "slot_affinity") {
                if (!cur.parse_null()) {
                    int64_t sa = -1;
                    if (!cur.parse_i64(sa)) {
                        if (err) *err = "Invalid 'slot_affinity'";
                        return false;
                    }
                    out.slot_affinity = (sa >= 0 && sa < 1024) ? static_cast<int32_t>(sa) : -1;
                    out.gen.slot_affinity = out.slot_affinity;
                }
            } else if (k == "prefill_budget_tokens") {
                if (!cur.parse_null()) {
                    uint64_t pb = 0ULL;
                    if (!cur.parse_u64(pb)) {
                        if (err) *err = "Invalid 'prefill_budget_tokens'";
                        return false;
                    }
                    out.gen.prefill_budget_tokens = static_cast<uint32_t>(std::min<uint64_t>(pb, 1048576ULL));
                }
            } else if (k == "max_thinking_tokens") {
                if (!cur.parse_null()) {
                    uint64_t mt = 0ULL;
                    if (!cur.parse_u64(mt)) {
                        if (err) *err = "Invalid 'max_thinking_tokens' (a uint)";
                        return false;
                    }
                    out.gen.max_thinking_tokens = static_cast<uint32_t>(std::min<uint64_t>(mt, 1048576ULL));
                }
            } else if (k == "last_turn_start") {
                if (!cur.parse_null()) {
                    uint64_t lt = 0ULL;
                    if (!cur.parse_u64(lt)) {
                        if (err) *err = "Invalid 'last_turn_start' (the last message's first token, a uint)";
                        return false;
                    }
                    out.gen.last_turn_start = static_cast<uint32_t>(std::min<uint64_t>(lt, 1048576ULL));
                }
            } else if (k == "sys_ckpt_ends") {
                out.gen.sys_ckpt_ends.clear();
                if (!cur.parse_null()) {
                    if (!cur.consume('[')) {
                        if (err) *err = "Expected array for 'sys_ckpt_ends'";
                        return false;
                    }
                    if (!cur.consume(']')) {
                        for (;;) {
                            uint64_t end_off = 0ULL;
                            if (!cur.parse_u64(end_off)) {
                                if (err) *err = "Invalid unsigned integer in 'sys_ckpt_ends'";
                                return false;
                            }
                            if (out.gen.sys_ckpt_ends.size() >= kMaxSysCkptItems) {
                                if (err) *err = "Too many entries in 'sys_ckpt_ends' (max 16)";
                                return false;
                            }
                            out.gen.sys_ckpt_ends.push_back(end_off);
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) {
                                if (err) *err = "Expected ',' or ']' in 'sys_ckpt_ends'";
                                return false;
                            }
                        }
                    }
                }
            } else if (k == "offload_to_ddr") {
                if (!cur.parse_bool(out.offload_to_ddr)) {
                    if (err) *err = "Invalid 'offload_to_ddr'";
                    return false;
                }
            } else if (k == "prompt_ids") {
                if (!cur.consume('[')) {
                    if (err) *err = "Expected array for 'prompt_ids'";
                    return false;
                }
                out.gen.prompt_ids.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        int64_t tid = 0;
                        if (!cur.parse_i64(tid) || tid < 0 || tid >= static_cast<int64_t>(token_bound)) {
                            if (err) *err = "Out-of-range token ID in 'prompt_ids'";
                            return false;
                        }
                        out.gen.prompt_ids.push_back(static_cast<int32_t>(tid));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) {
                            if (err) *err = "Expected ',' in 'prompt_ids'";
                            return false;
                        }
                    }
                }
            } else if (k == "max_tokens") {
                uint64_t mt = 0ULL;
                if (!cur.parse_u64(mt)) {
                    if (err) *err = "Invalid 'max_tokens'";
                    return false;
                }
                out.gen.max_tokens = static_cast<uint32_t>(std::min<uint64_t>(mt, 1048576ULL));
            } else if (k == "temperature") {
                double t = 0.0;
                if (!cur.parse_f64(t) || t < 0.0) {
                    if (err) *err = "Invalid 'temperature'";
                    return false;
                }
                out.gen.sampling.temperature = static_cast<float>(t);
                has_temp = true;
            } else if (k == "steer") {
                if (!cur.parse_bool(out.gen.steer_enabled)) {
                    if (err) *err = "Invalid 'steer'";
                    return false;
                }
            } else if (k == "do_sample") {
                if (!cur.parse_bool(explicit_do_sample)) {
                    if (err) *err = "Invalid 'do_sample'";
                    return false;
                }
                saw_do_sample = true;
            } else if (k == "top_k") {
                int64_t tk = 0;
                if (!cur.parse_i64(tk)) {
                    if (err) *err = "Invalid 'top_k'";
                    return false;
                }
                out.gen.sampling.top_k = static_cast<int32_t>(std::max<int64_t>(0, tk));
            } else if (k == "top_p") {
                double tp = 1.0;
                if (!cur.parse_f64(tp)) {
                    if (err) *err = "Invalid 'top_p'";
                    return false;
                }
                out.gen.sampling.top_p = static_cast<float>(tp);
            } else if (k == "min_p") {
                double mp = 0.0;
                if (!cur.parse_f64(mp)) {
                    if (err) *err = "Invalid 'min_p'";
                    return false;
                }
                out.gen.sampling.min_p = static_cast<float>(mp);
            } else if (k == "seed") {
                if (!cur.parse_null()) {
                    if (!cur.parse_u64(out.gen.sampling.seed)) {
                        if (err) *err = "Invalid 'seed'";
                        return false;
                    }
                    out.gen.sampling.has_seed = true;
                }
            } else if (k == "repetition_penalty") {
                if (!cur.parse_null()) {
                    double v = 1.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'repetition_penalty'";
                        return false;
                    }
                    out.gen.sampling.repetition_penalty = static_cast<float>(v);
                }
            } else if (k == "presence_penalty") {
                if (!cur.parse_null()) {
                    double v = 0.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'presence_penalty'";
                        return false;
                    }
                    out.gen.sampling.presence_penalty = static_cast<float>(v);
                }
            } else if (k == "frequency_penalty") {
                if (!cur.parse_null()) {
                    double v = 0.0;
                    if (!cur.parse_f64(v)) {
                        if (err) *err = "Invalid 'frequency_penalty'";
                        return false;
                    }
                    out.gen.sampling.frequency_penalty = static_cast<float>(v);
                }
            } else if (k == "stop") {
                if (!cur.consume('[')) {
                    if (err) *err = "Expected array for 'stop'";
                    return false;
                }
                out.gen.stop.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        std::string sv;
                        if (!cur.parse_string(sv)) return false;
                        out.gen.stop.push_back(std::move(sv));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (k == "reasoning_effort") {
                if (!cur.parse_null()) {
                    std::string raw_eff;
                    if (!cur.parse_string(raw_eff)) {
                        if (err) *err = "Invalid 'reasoning_effort'";
                        return false;
                    }
                    if (!raw_eff.empty()) {
                        std::string norm;
                        if (!effort_rule(raw_eff, norm)) {
                            if (err) {
                                *err = "Invalid reasoning_effort '" + raw_eff +
                                       "' (expected high|max|xhigh)";
                            }
                            return false;
                        }
                        out.gen.reasoning_effort = std::move(norm);
                    }
                }
            } else if (k == "clear_thinking") {
                bool ct = false;
                if (!cur.parse_bool(ct)) {
                    if (err) *err = "Invalid 'clear_thinking'";
                    return false;
                }
                out.gen.has_clear_thinking = true;
                out.gen.clear_thinking = ct;
            } else if (k == "cached_prefix_tokens") {
                uint64_t cpt = 0ULL;
                if (!cur.parse_u64(cpt)) return false;
                out.gen.cached_prefix_tokens = static_cast<uint32_t>(cpt);
            } else if (k == "prefix_block_hashes") {
                if (!cur.consume('[')) return false;
                out.gen.prefix_block_hashes.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        std::string hv;
                        if (!cur.parse_string(hv)) return false;
                        out.gen.prefix_block_hashes.push_back(std::move(hv));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (k == "vocab_bitmask") {
                if (!detail::parse_bitmask_obj(cur, out.gen.vocab_bitmask)) {
                    if (err) *err = "Invalid 'vocab_bitmask' object";
                    return false;
                }
            } else if (k == "levers") {
                cur.skip_ws();
                if (!cur.parse_null()) {
                    const size_t b0 = cur.pos();
                    if (cur.peek() != '{' || !cur.skip_value()) {
                        if (err) *err = "Invalid 'levers' JSON object";
                        return false;
                    }
                    out.gen.levers_json.assign(cur.slice(b0, cur.pos()));
                }
            } else if (k == "guided") {
                cur.skip_ws();
                if (!cur.parse_null()) {
                    const size_t b0 = cur.pos();
                    if (cur.peek() != '{' || !cur.skip_value()) {
                        if (err) *err = "Invalid 'guided' JSON object";
                        return false;
                    }
                    out.gen.guided_json.assign(cur.slice(b0, cur.pos()));
                }
            } else {
                if (!cur.skip_value()) {
                    if (err) *err = "Invalid JSON value for key '" + k + "'";
                    return false;
                }
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err) *err = "Expected ',' or '}' in JSON object";
                return false;
            }
        }
    }
    if (!cur.eof()) {
        if (err) *err = "Trailing bytes after JSON object";
        return false;
    }
    if (!deferred_err.empty()) {
        out.gen.is_v2_enqueue = (to_lower_copy(cmd_str) == "enqueue");
        if (err) *err = deferred_err;
        return false;
    }

    const std::string cl = to_lower_copy(cmd_str);
    if (cl == "ping") {
        out.kind = StdioCmdKind::Ping;
        return true;
    }
    if (cl == "shutdown" || cl == "exit") {
        out.kind = StdioCmdKind::Shutdown;
        return true;
    }
    if (cl == "cancel") {
        if (!has_id) {
            if (err) *err = "cancel command missing 'id'";
            return false;
        }
        out.kind = StdioCmdKind::Cancel;
        return true;
    }
    if (cl == "evict_slot") {
        if (!out.has_checkpoint_id) {
            if (err) *err = "evict_slot command missing 'checkpoint_id'";
            return false;
        }
        out.kind = StdioCmdKind::EvictSlot;
        return true;
    }
    if (cl == "evict_idle_slot") {
        if (!out.has_checkpoint_id) {
            if (err) *err = "evict_idle_slot command missing 'checkpoint_id'";
            return false;
        }
        out.kind = StdioCmdKind::EvictIdleSlot;
        return true;
    }
    if (cl == "generate" || cl == "enqueue" || (cl.empty() && !out.gen.prompt_ids.empty())) {
        out.gen.is_v2_enqueue = (cl == "enqueue");
        if (!has_id) {
            if (err) *err = (cl == "enqueue") ? "enqueue command missing 'req_id'" : "generate command missing 'id'";
            return false;
        }
        if (out.gen.has_clear_thinking && out.gen.clear_thinking) {
            if (err) *err = "clear_thinking=true refused by owner policy (thinking always ON)";
            return false;
        }
        if (out.gen.prompt_ids.empty()) {
            if (err) *err = (cl == "enqueue") ? "enqueue command requires non-empty 'prompt_ids'"
                                              : "generate command requires non-empty 'prompt_ids'";
            return false;
        }
        out.gen.sampling.do_sample = saw_do_sample
                                         ? (explicit_do_sample && out.gen.sampling.temperature > 0.0f)
                                         : (has_temp && out.gen.sampling.temperature > 0.0f);
        if (cl == "enqueue") {
            out.gen.is_v2_enqueue = true;
            out.kind = StdioCmdKind::Enqueue;
        } else {
            out.gen.is_v2_enqueue = false;
            out.kind = StdioCmdKind::Generate;
        }
        return true;
    }
    if (err) *err = "Unknown cmd: '" + cmd_str + "'";
    return false;
}

}  // namespace banz::core::stdio
