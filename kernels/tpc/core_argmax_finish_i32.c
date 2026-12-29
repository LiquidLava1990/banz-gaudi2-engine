// SPDX-License-Identifier: Apache-2.0
// One work item per row. Inputs are [1, parts, rows], output is [rows].
// The third tensor preserves the launch ABI. NaN locations are diagnostic only.
#include "../common/tpc_math_safe.h"

void main(tensor maxima, tensor indices, tensor nan_indices, tensor result, int parts) {
  (void)nan_indices;
  const int5 first = get_index_space_offset();
  const int5 limit = first + get_index_space_size();
  const int no_id = 2147483647;
  for (int row = first[0]; row < limit[0]; ++row) {
    int winner = no_id;
    float best = 0.0f;
    for (int part = 0; part < parts; ++part) {
      const int5 slot = {0, part, row, 0, 0};
      const int id = s_i32_ld_g(gen_addr(slot, indices));
      const float value = s_f32_ld_g(gen_addr(slot, maxima));
      if (id == no_id || value != value) continue;
      // The first valid value may itself be negative infinity.
      if (winner == no_id || value > best || (value == best && id < winner)) {
        best = value;
        winner = id;
      }
    }
    const int5 out = {row, 0, 0, 0, 0};
    const int64 token = winner == no_id ? 0 : winner;
    v_i32_st_tnsr_partial(out, result, token, 0, 0, 0);
  }
}
