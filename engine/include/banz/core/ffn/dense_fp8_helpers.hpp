// SPDX-License-Identifier: Apache-2.0
#pragma once
// What the planners around a rank's dense FP8 GEMMs (dense_fp8_gemms.hpp) ask of them, any model: whether the weights
// can be used now, whether a plain BF16 launch may still run on them, which fusions the switches allow, and where an
// uploaded tensor lies. The model gives the names of its switches. Header only, no switch of its own.
#include "banz/core/ffn/dense_fp8_gemms.hpp"
#include "banz/core/switch_text.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace banz::core::ffn {

// The weights are on the card as FP8 and both kernels are loaded.
inline bool dense_fp8_usable(const DenseFp8Gemms* gemms) noexcept {
    return gemms != nullptr && gemms->ready && gemms->kernels_ready;
}

// Whether a part that finds no usable FP8 GEMMs has to stay off: with the switch on, a plain BF16 matrix job could read
// weights that were turned to FP8 in place.
inline bool dense_fp8_missing(const char* dense_switch, const DenseFp8Gemms* gemms) noexcept {
    return sw::is_one(dense_switch) && !dense_fp8_usable(gemms);
}

// A fusion of a GEMM's quant or rescale into its neighbour: on with the dense GEMMs unless its switch is "0". Never
// while the step is timed op by op, where a launch taken into another has no time of its own.
inline bool dense_fp8_fusion_on(bool dense_on, const char* fusion_switch) noexcept {
    return dense_on && !sw::is_one("BANZ_STEP_FAMILY_TIMING") && sw::not_zero(fusion_switch);
}

inline bool skip_in_quant_paths_for_rows(bool skip_in_on, uint32_t rows, uint32_t min_rows) noexcept {
    return skip_in_on && rows >= min_rows;
}

// The op of a key "L<layer>.<op>" (dense_op_key), empty when there is none.
inline std::string_view op_of_key(std::string_view key) noexcept {
    const size_t dot = key.find('.');
    return dot == std::string_view::npos ? std::string_view{} : key.substr(dot + 1u);
}

// Card addresses of uploaded tensors by name; 0 counts as not there.
using SourceVas = std::unordered_map<std::string, uint64_t>;

inline bool has_source(const SourceVas& sources, const std::string& name) {
    const auto it = sources.find(name);
    return it != sources.end() && it->second != 0ULL;
}

}  // namespace banz::core::ffn
