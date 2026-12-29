// SPDX-License-Identifier: Apache-2.0
// What rope_tail_bf16 does to one head, shared by the host model of the kernels (functional_port.hpp) and the simulator
// check that holds it against the built kernel (kernels/tests/rope_tail, kind turn), so the two cannot drift apart.
#pragma once

#include <cstddef>
#include <vector>

namespace banz::testing {

// The last 128 values of `x`: the kernel's vectors part a line into its even and its odd values, so value 2i turns with
// value 2i + 1, never with value i + 64. `table` is the position's 64 cosines, then 64 sines; the rope_dim / 2 pairs are
// the last ones.
inline void rope_tail_turn(std::vector<float>& x, const std::vector<float>& table, size_t rope_dim) {
    const size_t at = x.size() - 128u;
    for (size_t i = 64u - rope_dim / 2u; i < 64u; ++i) {
        const float c = table[i], s = table[64u + i], even = x[at + 2u * i], odd = x[at + 2u * i + 1u];
        x[at + 2u * i]      = even * c - odd * s;
        x[at + 2u * i + 1u] = odd * c + even * s;
    }
}

}  // namespace banz::testing
