// SPDX-License-Identifier: Apache-2.0
// The bytes of every token of a model, read from its tokenizer.json (a BPE vocabulary in the byte level spelling). Added
// tokens (turn marks, thinking marks, tool marks) have no bytes here: they never stand inside a formatted answer.
#pragma once

#include "banz/core/guided/machine.hpp"
#include "banz/core/stdio/json_tree.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::guided {

struct TokenText {
    std::vector<std::string> bytes;  // by token id; empty: never part of an answer
    std::vector<uint32_t>    plain;  // characters of a token that is whole text without quote, backslash, control byte
    std::vector<int32_t>     order;  // the tokens that have bytes, sorted by them
    std::vector<uint32_t>    alike;  // by place in `order`: the bytes shared with the token before
};

namespace detail {

// The byte level spelling: each byte is written as one printable character; `out[c]` is the byte of character c.
inline std::array<int16_t, 512> byte_of_character() {
    std::array<int16_t, 512> out;
    out.fill(-1);
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool shown = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        out[size_t(shown ? b : next++)] = static_cast<int16_t>(b);
    }
    return out;
}

// `spelt` back to its bytes; empty when a character is none of the spelling's.
inline std::string spelt_bytes(std::string_view spelt, const std::array<int16_t, 512>& of) {
    std::string out;
    for (size_t i = 0u; i < spelt.size(); ++i) {
        uint32_t c = uint8_t(spelt[i]);
        if (c >= 0x80u) {
            if ((c & 0xE0u) != 0xC0u || i + 1u >= spelt.size()) return {};
            c = (c & 0x1Fu) << 6 | (uint8_t(spelt[++i]) & 0x3Fu);
        }
        if (c >= of.size() || of[c] < 0) return {};
        out.push_back(static_cast<char>(of[c]));
    }
    return out;
}

inline uint32_t plain_characters(std::string_view bytes) noexcept {
    Utf8     utf8;
    uint32_t chars = 0u;
    for (const char ch : bytes) {
        const uint8_t c = uint8_t(ch);
        if (c < 0x20u || c == '"' || c == '\\') return 0u;
        if (utf8.owed == 0u) ++chars;
        if (!utf8.take(c)) return 0u;
    }
    return utf8.owed == 0u ? chars : 0u;
}

inline void sort_tokens(TokenText& t) {
    t.order.clear();
    t.alike.clear();
    for (size_t id = 0u; id < t.bytes.size(); ++id) {
        if (!t.bytes[id].empty()) t.order.push_back(static_cast<int32_t>(id));
    }
    const auto of = [&t](int32_t id) -> const std::string& { return t.bytes[size_t(id)]; };
    std::sort(t.order.begin(), t.order.end(), [&of](int32_t a, int32_t b) { return of(a) < of(b); });
    for (size_t i = 0u; i < t.order.size(); ++i) {
        const std::string  none;
        const std::string& a = i == 0u ? none : of(t.order[i - 1u]);
        const std::string& b = of(t.order[i]);
        const auto         m = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
        t.alike.push_back(static_cast<uint32_t>(m.first - a.begin()));
    }
}

}  // namespace detail

// `vocab` rows of a model's logits; ids past the tokenizer have no bytes. False with `err` when the file is not of the
// one form this reader knows (BPE with a byte level decoder).
inline bool parse_token_text(std::string_view json, size_t vocab, TokenText& out, std::string& err) {
    stdio::JsonVal root;
    std::string    why;
    if (!stdio::JsonParser(json).parse(root, &why)) return (err = "tokenizer: " + why, false);
    const stdio::JsonVal* model   = root.get("model");
    const stdio::JsonVal* decoder = root.get("decoder");
    const stdio::JsonVal* words   = model != nullptr ? model->get("vocab") : nullptr;
    const stdio::JsonVal* type    = decoder != nullptr ? decoder->get("type") : nullptr;
    if (words == nullptr || words->obj.empty()) return (err = "tokenizer: no model.vocab", false);
    if (type == nullptr || type->sval != "ByteLevel") return (err = "tokenizer: the decoder is not ByteLevel", false);
    out.bytes.assign(vocab, {});
    out.plain.assign(vocab, 0u);
    const auto of = detail::byte_of_character();
    for (const auto& [spelt, id] : words->obj) {
        const auto n = id.as_u64();
        if (n && *n < vocab) out.bytes[size_t(*n)] = detail::spelt_bytes(spelt, of);
    }
    if (const stdio::JsonVal* added = root.get("added_tokens"); added != nullptr) {
        for (const stdio::JsonVal& a : added->arr) {
            const stdio::JsonVal* id = a.get("id");
            const auto            n  = id != nullptr ? id->as_u64() : std::nullopt;
            if (n && *n < vocab) out.bytes[size_t(*n)].clear();
        }
    }
    for (size_t t = 0u; t < vocab; ++t) out.plain[t] = detail::plain_characters(out.bytes[t]);
    detail::sort_tokens(out);
    return true;
}

inline bool read_token_text(const std::string& path, size_t vocab, TokenText& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return (err = "tokenizer: cannot read " + path, false);
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_token_text(json, vocab, out, err);
}

}  // namespace banz::core::guided
