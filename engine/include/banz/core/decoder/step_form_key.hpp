// SPDX-License-Identifier: Apache-2.0
// Row-count form key and mixed-row bucket rounding for step_forms (off by default).
// Lets one tuned form serve any chat split with the same total row count, and collapses
// variable mixed prompt+draft row counts (e.g. 182..233) into compact reusable buckets.
// Pure header, model free, zero card dependency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace banz::core::decoder {

inline bool parse_step_forms_bool(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline uint32_t parse_step_forms_bucket(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0u;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || val == 0ul || val > 4096ul) return 0u;
    return static_cast<uint32_t>(val);
}

// BANZ_CORE_DECODER_STEP_FORMS_BY_ROWS: off by default. 1/on matches forms by row count regardless of chat split.
inline bool step_forms_by_rows() noexcept {
    return parse_step_forms_bool(std::getenv("BANZ_CORE_DECODER_STEP_FORMS_BY_ROWS"));
}

// BANZ_CORE_DECODER_STEP_ROW_BUCKET: 0 (off) by default. Positive N rounds rows up to multiples of N.
inline uint32_t step_forms_row_bucket() noexcept {
    return parse_step_forms_bucket(std::getenv("BANZ_CORE_DECODER_STEP_ROW_BUCKET"));
}

inline uint32_t bucket_step_rows(uint32_t rows, uint32_t bucket) noexcept {
    if (bucket <= 1u || rows == 0u) return rows;
    const uint64_t rounded = ((static_cast<uint64_t>(rows) + bucket - 1ull) / bucket) * bucket;
    return rounded > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max()
                                                          : static_cast<uint32_t>(rounded);
}

inline bool is_prompt_piece_step(uint32_t rows, uint32_t logit_rows) noexcept {
    return logit_rows < rows;
}

// Canonical step key independent of chat split: "p<bucketed_rows>" for prompt pieces, "r<bucketed_rows>" otherwise.
inline std::string step_rows_key(uint32_t rows, uint32_t logit_rows, uint32_t bucket = 0u) {
    const uint32_t b = bucket_step_rows(rows, bucket);
    return (is_prompt_piece_step(rows, logit_rows) ? "p" : "r") + std::to_string(b);
}

// Distance score for selecting the best tuned form (lower is better).
// When by_rows is false, reproduces the legacy log2 distance exactly.
inline double step_form_distance(uint32_t form_rows, uint32_t form_logits,
                                 uint32_t step_rows, uint32_t step_logits,
                                 bool by_rows, uint32_t bucket) noexcept {
    const bool other_kind = is_prompt_piece_step(form_rows, form_logits) != is_prompt_piece_step(step_rows, step_logits);
    const double kind_pen = other_kind ? 100.0 : 0.0;
    const uint32_t f_eff = by_rows ? bucket_step_rows(form_rows, bucket) : form_rows;
    const uint32_t s_eff = by_rows ? bucket_step_rows(step_rows, bucket) : step_rows;
    if (by_rows && !other_kind && f_eff == s_eff) return 0.0;
    const double ratio = double(std::max(1u, f_eff)) / double(std::max(1u, s_eff));
    return kind_pen + std::abs(std::log2(ratio));
}

// Returns true when a form with (form_rows, form_logits) covers (step_rows, step_logits) under row-count matching.
inline bool step_form_covers_rows(uint32_t form_rows, uint32_t form_logits,
                                  uint32_t step_rows, uint32_t step_logits,
                                  bool by_rows, uint32_t bucket) noexcept {
    if (!by_rows || form_rows == 0u || step_rows == 0u) return false;
    if (is_prompt_piece_step(form_rows, form_logits) != is_prompt_piece_step(step_rows, step_logits)) return false;
    return bucket_step_rows(form_rows, bucket) == bucket_step_rows(step_rows, bucket);
}

}  // namespace banz::core::decoder
