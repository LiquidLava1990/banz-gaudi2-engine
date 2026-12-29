// SPDX-License-Identifier: Apache-2.0
// What the kernels' launches write, and which part of each tensor an index of their grid works on, from the head of each
// kernel's source. The rules of the foundry (step_rules.hpp) take nothing else for granted: a launch whose kernel is not
// here waits for all and all wait for it, a grid dimension that is not here is never split. Kernels only, any model.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::player {

// An index of grid dimension `grid` works on `step` places of dimension `dim` of tensor `tensor`, and on nothing else of it.
struct SpanOf {
    uint8_t tensor = 0u, grid = 0u, dim = 0u;
    uint8_t step = 1u;
};
struct KernelSpans {
    std::string         kernel;
    int32_t             mode = -1;    // the value of scalar argument 0 this line is for; -1: any
    uint32_t            writes = 0u;  // a bit a tensor
    std::vector<SpanOf> spans;
};

// Null for a kernel or mode nobody wrote down.
const KernelSpans* kernel_spans(const std::string& kernel, std::span<const uint32_t> scalars);

}  // namespace banz::core::player
