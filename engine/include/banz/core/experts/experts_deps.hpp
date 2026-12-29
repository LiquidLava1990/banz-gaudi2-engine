// SPDX-License-Identifier: Apache-2.0
#pragma once
// What the expert loop headers (compact_owner.hpp up to hot_set.hpp) take from other core parts, under the names they
// use. Core only: compact_loop.hpp also needs parts a model supplies, which that model's own header names.

#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/row_quant_params.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/experts/expert_scales.hpp"
#include "banz/core/experts/k_order.hpp"
#include "banz/core/experts/rank_shard.hpp"
#include "banz/core/experts/unpack_params.hpp"
#include "banz/core/ffn/fp8_gemm_launch.hpp"
#include "banz/core/scalar.hpp"

namespace banz::core::experts {
using RoceFp32Kernel = ::banz::core::KernelText;
using ::banz::core::load_roce_kernel_file;
using ::banz::core::chain::make_bf16_to_f8_quant_params;
using ::banz::core::chain::tpc_tensor_va;
using ::banz::core::ffn::choose_tpc_2d_box;
using ::banz::core::ffn::compile_fp8_mme_template;
using ::banz::core::ffn::dual_mme_shape_eligible;
using ::banz::core::ffn::make_f8_post_mme_rescale_batched_params;
using ::banz::core::ffn::make_f8_post_mme_rescale_params;
using ::banz::core::ffn::split_dual_mme_template;
namespace detail {
using ::banz::core::scalar::align_up_256;
} // namespace detail
} // namespace banz::core::experts
