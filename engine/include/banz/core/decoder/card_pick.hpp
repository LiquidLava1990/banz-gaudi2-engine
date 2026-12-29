// SPDX-License-Identifier: Apache-2.0
// The greedy token of each logits row found on the card. Without it a step reads the whole vocabulary of every row back,
// scales it and looks for the largest value on the host. With it one more launch behind the head leaves each row's
// largest value and its id, part by part of the vocabulary, and the host reads a few bytes a row.
//   the same pick: the first id of the largest value, as std::max_element finds it, and none for a row that is not finite.
//   Only two values that differ before the logits' scale and are equal after it could part the two, one step of FP32 apart.
// Switch: BANZ_CORE_DECODER_CARD_PICK=1, off by default. Rows whose logits a caller asks for are read back as before.
// Model free.
#pragma once

#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::decoder {

inline constexpr uint32_t kPeakParts = 24u;  // parts of a row, one a core

bool card_pick_asked() noexcept;

struct RowPeak {
    float   value = 0.0f;
    int32_t id    = -1;
    bool    lost  = false;  // the row's first value is not a number: std::max_element would stay on it
};

// The bytes of the kernel's three lists for `rows` rows.
uint64_t peak_bytes(uint32_t rows) noexcept;

struct PeakAsk {
    uint64_t logits_va = 0u, lists_va = 0u;
    uint32_t rows = 0u, words = 0u, pitch = 0u;  // a row's own values, and the values from one row to the next
    uint32_t first_id = 0u;                      // of this rank's part of the vocabulary
};
bool peak_launch(const PeakAsk& ask, const binders::KernelImage& image, ge::TpcLaunchParams& out, std::string* err);

// The peak of row `row` from the lists as they were read back.
RowPeak peak_of(std::span<const uint8_t> lists, uint32_t rows, uint32_t row);
// The same row over ranks that hold one part of the vocabulary each, in their order: its token, -1 when it is not finite.
int32_t picked(std::span<const RowPeak> ranks) noexcept;

}  // namespace banz::core::decoder
