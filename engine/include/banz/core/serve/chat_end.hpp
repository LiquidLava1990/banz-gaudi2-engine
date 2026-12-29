// SPDX-License-Identifier: Apache-2.0
// The end rule of a chat after one sent token, the same for every model's serve loop: the chat goes on, or ends with
// the reason its client sees. The model gives only its facts: whether the token is one of its end tokens and whether
// the step's score was finite. A broken step (score not finite, or no token id) is "error", never "length", so a
// client never takes it for a full reply. The order is the live loop's: end token, then full reply, then broken.
#pragma once

#include <cstdint>

namespace banz::core::serve {

enum class ChatEnd : uint8_t { kGoOn = 0, kStop = 1, kLength = 2, kError = 3 };

// `token` was just sent as the chat's `emitted`-th token of at most `max_tokens`; `non_finite`: its step's score was
// not finite; `is_end_token`: the model's end of reply token.
inline constexpr ChatEnd chat_end(int32_t token, bool non_finite, bool is_end_token, uint32_t emitted,
                                  uint32_t max_tokens) noexcept {
    if (is_end_token) return ChatEnd::kStop;
    if (emitted >= max_tokens) return ChatEnd::kLength;
    if (non_finite || token < 0) return ChatEnd::kError;
    return ChatEnd::kGoOn;
}

// The finish reason of the done frame; nullptr while the chat goes on.
inline constexpr const char* finish_reason(ChatEnd end) noexcept {
    switch (end) {
        case ChatEnd::kStop: return "stop";
        case ChatEnd::kLength: return "length";
        case ChatEnd::kError: return "error";
        case ChatEnd::kGoOn: break;
    }
    return nullptr;
}

}  // namespace banz::core::serve
