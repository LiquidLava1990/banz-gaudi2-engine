// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_warm.hpp"

#include "banz/core/decoder/decoder_matrix_attn.hpp"

#include <algorithm>
#include <charconv>

namespace banz::core::decoder {
namespace {

// `rows` rows of one chat that end at position `end`; with `last_first` the last one leads, as the row that is read does.
std::vector<StepRow> piece(uint32_t rows, uint32_t end, int32_t slot, bool last_first) {
    std::vector<StepRow> out;
    if (last_first) out.push_back({0, static_cast<int32_t>(end) - 1, slot});
    const uint32_t first = end - rows, stop = last_first ? end - 1u : end;
    for (uint32_t p = first; p < stop; ++p) out.push_back({0, static_cast<int32_t>(p), slot});
    return out;
}

// `count` chats that write, each at position `at`, then `more`.
WarmStep writers(uint32_t count, uint32_t at, const std::vector<StepRow>& more) {
    WarmStep s;
    s.logit_rows = count;
    for (uint32_t c = 0u; c < count; ++c) s.rows.push_back({0, static_cast<int32_t>(at), static_cast<int32_t>(c)});
    s.rows.insert(s.rows.end(), more.begin(), more.end());
    return s;
}

}  // namespace

std::vector<WarmStep> warm_steps(const WarmShape& s) {
    std::vector<WarmStep> out;
    const uint32_t        tokens = std::min(s.prompt_tokens, s.context > 0u ? s.context - 1u : 0u);
    if (tokens == 0u || s.slots == 0u || s.max_rows == 0u) return out;
    const uint32_t solo = s.solo_rows > 0u ? std::min(s.solo_rows, s.max_rows) : s.max_rows;
    for (uint32_t end = solo; end <= tokens; end += solo) out.push_back({piece(solo, end, 0, false), 1u});
    for (uint32_t rows = 1u + kSharedRows; rows <= std::min(s.max_rows, tokens); rows += kSharedRows) {
        out.push_back({piece(rows, tokens, 0, true), 1u});
    }
    for (uint32_t at = 256u; at < tokens; at *= 2u) out.push_back(writers(1u, at, {}));
    for (uint32_t c = 1u; c <= s.slots; ++c) out.push_back(writers(c, tokens, {}));
    const uint32_t full = s.max_rows > s.slots ? std::min(s.max_rows - s.slots, tokens) : 0u, some = std::min(s.prompt_rows, full);
    for (const uint32_t rows : {some, full}) {
        for (uint32_t c = 1u; rows > 0u && c < s.slots; ++c) {
            out.push_back(writers(c, tokens, piece(rows, tokens, static_cast<int32_t>(c), false)));
        }
    }
    const uint32_t checked = std::min(s.checked_rows, tokens);
    for (uint32_t c = 1u; checked > 1u && c <= s.slots && c * checked <= s.max_rows; ++c) {
        WarmStep step;
        step.logit_rows = c * checked;
        for (uint32_t slot = 0u; slot < c; ++slot) {
            const std::vector<StepRow> rows = piece(checked, tokens, static_cast<int32_t>(slot), false);
            step.rows.insert(step.rows.end(), rows.begin(), rows.end());
        }
        out.push_back(std::move(step));
    }
    return out;
}

bool warm_tokens_from(const std::string& text, uint32_t& tokens, std::string* err) {
    tokens = 0u;
    if (text.empty()) return true;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), tokens);
    if (ec == std::errc{} && end == text.data() + text.size()) return true;
    tokens = 0u;
    if (err != nullptr) *err = "BANZ_CORE_DECODER_WARM: '" + text + "' is not a number of tokens";
    return false;
}

}  // namespace banz::core::decoder
