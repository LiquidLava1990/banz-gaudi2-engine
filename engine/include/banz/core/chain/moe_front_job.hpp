// Core step chain: the front of an expert layer as a planned job (planned_job.hpp): the router's scores, the experts it
// picks, the shared expert whole and the input's FP8 rows for the routed experts. Shapes and rule come from the spec.
//   In:  ffn_in. Out: ffn_in_f8, ffn_in_scale, topk_ids, topk_weights, expert_hist, shared_out.
//   Between: router_logits and shared_gu, or router_shared when one GEMM makes both (joined), and shared_act.
#pragma once

#include "banz/core/chain/planned_job.hpp"

#include <string>

namespace banz::core::chain {

// The job at `rows` live rows; `joined`: the router and shared gate/up weights lie side by side and one GEMM reads both.
// False for a spec it does not describe (no experts, no shared expert, a scoring function the pick kernel lacks).
bool moe_front_job(const ::ge::ModelGraphSpec& spec, uint32_t rows, bool joined, JobSpec& out, std::string* err);

}  // namespace banz::core::chain
