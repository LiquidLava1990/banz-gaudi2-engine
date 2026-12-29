// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/kernel_spans.hpp"

#include "banz/layer_graph.hpp"

#include <algorithm>

namespace banz::core::player {
namespace {

// {tensor, grid dimension, tensor dimension, places an index}
const std::vector<KernelSpans>& all() {
    static const std::vector<KernelSpans> list{
        {"banz_block_scale_bf16", -1, 1u << 3u, {{0, 0, 0, 128}, {1, 0, 0, 1}, {3, 0, 0, 128}, {0, 1, 1, 1}, {2, 1, 0, 1}, {3, 1, 1, 1}}},
        {"rms_norm_bf16", -1, 1u << 2u, {{0, 0, 1, 1}, {2, 0, 1, 1}}},
        {"residual_add_rms_norm_bf16", -1, 3u << 3u, {}},
        {"banz_norm_add_norm_bf16", -1, 3u << 4u, {{0, 0, 1, 1}, {1, 0, 1, 1}, {4, 0, 1, 1}, {5, 0, 1, 1}}},
        {"banz_row_quant_plain_bf16", -1, 3u << 1u, {{0, 0, 1, 1}, {1, 0, 1, 1}, {2, 0, 0, 1}}},
        {"banz_swiglu_f8quant_bf16", -1, 3u << 2u, {}},
        {"banz_scaled_swiglu_f8quant_f32", -1, 3u << 3u, {{0, 0, 1, 1}, {2, 0, 0, 1}, {3, 0, 1, 1}, {4, 0, 0, 1}}},
        // tools/banz_codegen_tpc.py --preset <kernel> --emit-spans writes these two lines
        {"core_fused_sigmoid_mul_row_quant_f8", -1, 3u << 2u, {{0, 0, 1, 1}, {1, 0, 1, 1}, {2, 0, 1, 1}, {3, 0, 0, 1}}},
        {"core_fused_scale_norm_row_quant_f8", -1, 7u << 4u, {{0, 0, 1, 1}, {1, 0, 0, 1}, {2, 0, 1, 1}, {4, 0, 1, 1}, {5, 0, 1, 1}, {6, 0, 0, 1}}},
        {"core_fused_post_norm_row_quant_f8", -1, 7u << 4u, {{0, 0, 1, 1}, {1, 0, 1, 1}, {4, 0, 1, 1}, {5, 0, 1, 1}, {6, 0, 0, 1}}},
        {"sigmoid_mul_bf16", 0, 1u << 2u, {{0, 1, 1, 1}, {1, 1, 1, 1}, {2, 1, 1, 1}, {0, 0, 0, 128}, {1, 0, 0, 128}, {2, 0, 0, 128}}},
        {"rope_tail_bf16", -1, 1u << 3u, {{0, 1, 3, 1}, {1, 1, 0, 1}, {3, 1, 3, 1}}},
        {"banz_ring_kv_write_fp4", -1, 1u << 2u, {{0, 0, 1, 1}, {1, 0, 1, 1}}},
        {"embedding_lookup_bf16", -1, 1u << 2u, {}},
        {ge::kRowPeakKernel, -1, 7u << 1u, {}},
        // mode 0 gathers keys or values, 1 and 2 merge
        {"banz_grouped_mme_lines_fp4_bf16", 0, 7u << 5u | 1u << 8u, {}},
        {"banz_grouped_mme_lines_fp4_bf16", 1, 3u << 5u | 1u << 8u, {}},
        {"banz_grouped_mme_lines_fp4_bf16", 2, 3u << 5u | 1u << 8u, {}},
        {"banz_grouped_mme_pairs_fp4_bf16", 0, 7u << 5u | 1u << 8u, {}},
        {"banz_mme_dsa_softmax_bf16", -1, 3u << 2u, {{0, 0, 1, 1}, {2, 0, 1, 1}, {3, 0, 1, 1}}},
        // queries, weigh, join: index = four heads of one row
        {"banz_piece_attn_bf16", 0, 1u << 5u, {{5, 0, 1, 4}}},
        {"banz_piece_attn_bf16", 1, 7u << 1u, {{0, 0, 1, 4}, {1, 0, 1, 4}, {2, 0, 2, 1}, {3, 0, 1, 1}}},
        {"banz_piece_attn_bf16", 2, 1u << 1u | 1u << 5u, {{0, 0, 1, 4}, {1, 0, 1, 4}, {3, 0, 1, 1}}},
    };
    return list;
}

}  // namespace

const KernelSpans* kernel_spans(const std::string& kernel, std::span<const uint32_t> scalars) {
    const auto it = std::find_if(all().begin(), all().end(), [&](const KernelSpans& k) {
        return k.kernel == kernel && (k.mode < 0 || (!scalars.empty() && scalars[0] == static_cast<uint32_t>(k.mode)));
    });
    return it == all().end() ? nullptr : &*it;
}

}  // namespace banz::core::player
