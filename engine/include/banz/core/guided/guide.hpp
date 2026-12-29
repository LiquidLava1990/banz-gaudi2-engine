// SPDX-License-Identifier: Apache-2.0
// The tokens a chat with an answer format may write next (BANZ_CORE_GUIDED=1). `Guide` is the model's side, one for all
// chats: token bytes and end tokens. `ChatFormat` is one chat's side: its plan and where its answer stands; it moves
// only on tokens the chat keeps, so a refused draft needs no way back. A draw first asks for the best token alone and
// builds the mask of all tokens only when the format refuses that one.
#pragma once

#include "banz/core/guided/machine.hpp"
#include "banz/core/guided/plan.hpp"
#include "banz/core/guided/token_text.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::guided {

inline constexpr const char* kSwitch        = "BANZ_CORE_GUIDED";
inline constexpr const char* kTokenizerPath = "BANZ_CORE_GUIDED_TOKENIZER";
// The ready line's field of a runner that follows formats.
inline constexpr const char* kReadyField = ",\"guided_json\":true";

class ChatFormat {
public:
    explicit ChatFormat(std::shared_ptr<const Plan> plan) : plan_(std::move(plan)), walk_(*plan_) {}
    const Walk& walk() const noexcept { return walk_; }
    // The chat keeps a token of these bytes; false: the format refuses it.
    bool take(std::string_view bytes) {
        for (const char c : bytes) {
            if (!walk_.take(uint8_t(c))) return false;
        }
        return !bytes.empty();
    }

private:
    std::shared_ptr<const Plan> plan_;
    Walk                        walk_;
};

class Guide {
public:
    Guide(TokenText text, std::vector<int32_t> ends) : text_(std::move(text)), ends_(std::move(ends)) {}

    size_t vocab() const noexcept { return text_.bytes.size(); }
    bool   is_end(int32_t tok) const noexcept { return std::find(ends_.begin(), ends_.end(), tok) != ends_.end(); }

    // The chat may write `tok` next.
    bool allows(const ChatFormat& chat, int32_t tok) const {
        if (tok < 0 || size_t(tok) >= vocab()) return false;
        if (is_end(tok)) return chat.walk().complete();
        const uint32_t chars = text_.plain[size_t(tok)];
        if (chars > 0u) {
            const Walk::Plain p = chat.walk().plain(chars);
            if (p != Walk::Plain::Try) return p == Walk::Plain::Taken;
        }
        ChatFormat probe = chat;
        return probe.take(text_.bytes[size_t(tok)]);
    }

    // The chat wrote `tok` (an end token moves nothing); false: the format refuses it.
    bool keep(ChatFormat& chat, int32_t tok) const {
        if (is_end(tok)) return true;
        return tok >= 0 && size_t(tok) < vocab() && chat.take(text_.bytes[size_t(tok)]);
    }

    // A bit per token the chat may write next, never all zero: a format that leaves nothing ends the chat. The last
    // kKept masks stay (a long text asks for the same one at every token). One thread asks at a time.
    const std::vector<uint32_t>& mask(const ChatFormat& chat) {
        for (Kept& k : kept_) {
            if (k.chat && k.chat->walk().same(chat.walk())) return k.words;
        }
        Kept& k = kept_[next_kept_++ % kKept];
        k.words = make_mask(chat.walk());
        k.chat  = chat;
        return k.words;
    }

    // The same without the kept ones.
    std::vector<uint32_t> make_mask(const Walk& walk) const {
        std::vector<uint32_t> words((vocab() + 31u) / 32u, 0u);
        const auto            set = [&words](size_t t) { words[t >> 5] |= 1u << (t & 31u); };
        std::vector<Walk>     at{walk};  // at[d]: after the first d bytes of the token in hand
        size_t                have = 0u;  // at[0 .. have] hold
        size_t                dead = 0u;  // the first `dead` bytes are refused (0: none)
        bool                  any  = false;
        for (size_t i = 0u; i < text_.order.size(); ++i) {
            const size_t alike = text_.alike[i];
            have               = std::min(have, alike);
            if (dead > 0u && alike >= dead) continue;
            const size_t t = size_t(text_.order[i]);
            dead           = 0u;
            if (!fits(walk, t, at, have, dead)) continue;
            set(t);
            any = true;
        }
        if (any && !walk.complete()) return words;
        for (const int32_t e : ends_) {
            if (e >= 0 && size_t(e) < vocab()) set(size_t(e));
        }
        return words;
    }

private:
    static constexpr size_t kKept = 32u;
    struct Kept {
        std::optional<ChatFormat> chat;
        std::vector<uint32_t>     words;
    };

    // Token `t` fits after `walk`; `at`, `have` and `dead` as in make_mask.
    bool fits(const Walk& walk, size_t t, std::vector<Walk>& at, size_t& have, size_t& dead) const {
        if (text_.plain[t] > 0u) {
            const Walk::Plain p = walk.plain(text_.plain[t]);
            if (p != Walk::Plain::Try) return p == Walk::Plain::Taken;
        }
        const std::string& b = text_.bytes[t];
        if (at.size() <= b.size()) at.resize(b.size() + 1u);
        while (have < b.size()) {
            at[have + 1u] = at[have];
            if (!at[have + 1u].take(uint8_t(b[have]))) return (dead = have + 1u, false);
            ++have;
        }
        return true;
    }

    std::array<Kept, kKept> kept_{};
    size_t                  next_kept_ = 0u;
    TokenText            text_;
    std::vector<int32_t> ends_;
};

// The ready line of a runner whose loop follows formats: the server refuses formats for a runner that does not say so.
inline std::string say_ready(std::string line, bool on) {
    const size_t end = line.rfind('}');
    if (on && end != std::string::npos) line.insert(end, kReadyField);
    return line;
}

// BANZ_CORE_GUIDED: unset or 0 off, 1 on; anything else is refused with `err`.
inline bool switched_on(std::string& err) {
    const char* v = std::getenv(kSwitch);
    if (v == nullptr || *v == '\0' || std::string_view(v) == "0") return false;
    if (std::string_view(v) == "1") return true;
    err = std::string(kSwitch) + " must be 0 or 1";
    return false;
}

// The guide of a model with these end tokens, nullptr while the switch is off. With the switch on a tokenizer that
// cannot be read is an error (`err`): no runner starts that would drop formats in silence.
inline std::shared_ptr<Guide> from_env(size_t vocab, std::vector<int32_t> ends, std::string& err) {
    if (!switched_on(err)) return nullptr;
    const char* path = std::getenv(kTokenizerPath);
    if (path == nullptr || *path == '\0') {
        err = std::string(kSwitch) + "=1 needs the model's tokenizer.json in " + kTokenizerPath;
        return nullptr;
    }
    TokenText text;
    if (!read_token_text(path, vocab, text, err)) return nullptr;
    std::fprintf(stderr, "[GUIDED] on: answer formats followed, %zu of %zu tokens have text\n", text.order.size(), vocab);
    return std::make_shared<Guide>(std::move(text), std::move(ends));
}

}  // namespace banz::core::guided
