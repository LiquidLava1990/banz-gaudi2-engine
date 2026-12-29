// SPDX-License-Identifier: Apache-2.0
// How the serve loop draws for a chat with an answer format (banz/core/guided): the thinking stays free, only closed by
// the format where the model would end the reply; from then on every token comes from its full row, held to the format.
#pragma once

#include "banz/core/guided/guide.hpp"
#include "banz/core/pick_rule.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/request.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::serve::guided_draw {

// The chat's format from its request; nullopt: it asked for none.
inline std::optional<guided::ChatFormat> format_of(const Request& req) {
    if (!req.guided) return std::nullopt;
    return guided::ChatFormat(req.guided);
}

// The request's `guided` text as a plan on the request; false with `err`: refused, never dropped.
inline bool read_format(Request& req, bool guide_on, std::string& err) {
    if (req.guided_json.empty()) return true;
    if (!guide_on) return (err = "guided: this runner follows no answer format (BANZ_CORE_GUIDED is off)", false);
    auto plan = std::make_shared<guided::Plan>();
    if (!guided::parse_plan(req.guided_json, *plan)) return (err = "guided: the answer format is not readable", false);
    req.guided = std::move(plan);
    req.guided_json.clear();
    return true;
}

// The drafts of a verify a chat still thinking may keep: up to the token that closes the thinking or ends the reply,
// which is then the verify's own pick (the rows after it were drawn without the format).
inline uint32_t keep_while_thinking(const ModelFacts& facts, std::span<const int32_t> drafts, uint32_t accepted) {
    for (uint32_t i = 0u; i < accepted; ++i) {
        if (drafts[i] == facts.think_close || facts.is_end(drafts[i])) return i;
    }
    return accepted;
}

// A chat with a format that would end inside its thinking closes the thinking instead: its answer is still owed.
inline int32_t close_not_end(const ModelFacts& facts, bool thinking, int32_t tok) {
    return thinking && facts.think_close >= 0 && facts.is_end(tok) ? facts.think_close : tok;
}

inline int32_t best_allowed(const std::vector<float>& row, const std::vector<uint32_t>& mask) {
    int32_t best = -1;
    float   top  = -std::numeric_limits<float>::infinity();
    bool    bad  = false;
    for (size_t w = 0u; w < mask.size(); ++w) {
        for (uint32_t bits = mask[w]; bits != 0u; bits &= bits - 1u) {
            const size_t t = (w << 5) + size_t(__builtin_ctz(bits));
            if (t < row.size()) pick::consider(row[t], t, top, best, bad);
        }
    }
    return bad ? -1 : best;
}

// The pick rule over a whole row: -1 when a value is NaN or +inf or none is finite.
inline int32_t best_of(const std::vector<float>& row) {
    float   top  = -std::numeric_limits<float>::infinity();
    int32_t best = -1;
    bool    bad  = false;
    pick::scan_shard_fast(row.data(), row.size(), top, best, bad);
    return bad ? -1 : best;
}

// The greedy token of `row` under the format; the mask is made only when the row's best token is refused.
inline int32_t greedy_token(guided::Guide& guide, const guided::ChatFormat& chat, const std::vector<float>& row) {
    const int32_t best = best_of(row);
    if (best < 0) return -1;
    return guide.allows(chat, best) ? best : best_allowed(row, guide.mask(chat));
}

// `row` with every token the format refuses at minus infinity.
inline std::vector<float> held_row(guided::Guide& guide, const guided::ChatFormat& chat, const std::vector<float>& row) {
    const std::vector<uint32_t>& mask = guide.mask(chat);
    std::vector<float>           out(row.size(), -std::numeric_limits<float>::infinity());
    for (size_t t = 0u; t < row.size(); ++t) {
        if ((mask[t >> 5] >> (t & 31u) & 1u) != 0u) out[t] = row[t];
    }
    return out;
}

// The request's own mask refuses some token: a mask that lets all of a `vocab` through (or fits none) changes nothing.
inline bool mask_binds(const VocabMask& m, size_t vocab) {
    const auto n = static_cast<uint32_t>(vocab);
    return m.present && m.valid(n) && !m.is_all_allowed(n);
}

// `row` with every token the request's mask refuses at minus infinity.
inline std::vector<float> masked_row(const VocabMask& m, const std::vector<float>& row) {
    std::vector<float> out(row);
    for (size_t t = 0u; t < out.size(); ++t) {
        if (!m.is_allowed(static_cast<uint32_t>(t))) out[t] = -std::numeric_limits<float>::infinity();
    }
    return out;
}

// The same as the request's own vocabulary mask, for a model that draws with its own sampler (ModelFacts::draw).
inline VocabMask as_request_mask(guided::Guide& guide, const guided::ChatFormat& chat) {
    VocabMask m;
    m.present     = true;
    m.words       = guide.mask(chat);
    m.active_cols = static_cast<uint32_t>(guide.vocab());
    m.mask_words  = static_cast<uint32_t>(m.words.size());
    return m;
}

}  // namespace banz::core::serve::guided_draw
