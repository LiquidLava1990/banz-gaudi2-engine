// SPDX-License-Identifier: Apache-2.0
// The mean of a row's residual streams, as a drafter reads a layer's output.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

// `rows` rows of {streams, hidden} BF16 (a row's streams one after another) to {rows, hidden} BF16: each column's FP32
// mean over the streams (((s0 + s1) + s2) + s3 then / streams), rounded to BF16 nearest even. From 32 rows on by up to
// 8 threads. Refuses bytes that are not rows * streams * hidden BF16 values.
bool mean_streams(const uint8_t* raw, size_t bytes, uint32_t rows, uint32_t streams, uint32_t hidden,
                  std::vector<uint16_t>& out, std::string* err);

}  // namespace banz::core
