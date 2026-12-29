// SPDX-License-Identifier: Apache-2.0
// One planned step size of a row decoder's rank: its executor, buffers, tables and chains. Of decoder_rank.cpp and
// step_bench.cpp only.
#pragma once

#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/decoder/oncard_sample_exec.hpp"

namespace banz::core::decoder {

struct DecoderRank::Shape {
    uint32_t                      rows       = 0u;
    uint32_t                      logit_rows = 0u;
    AttentionRows                 reads{};
    std::unique_ptr<StepExecutor> exec;
    StepRequest                   request{};
    StepExecTrace                 trace;
    act::ActivationPlan           plan;
    std::vector<ScaledQuant>      joins;  // decoder_joins.hpp
    std::vector<FusedQuant>       fused;  // the same
    std::vector<ge::TpcLaunchParams> fused_launches;  // one a pair of `fused`
    uint64_t                      arena_va = 0u;
    uint64_t                      peaks_va = 0u;  // card_pick.hpp's lists; 0: the switch is off
    ge::TpcLaunchParams           peaks{};
    core::oncard::ExecPlan        greedy;  // oncard_sample_exec.hpp; tokens_va 0: the host picks
    uint64_t                      greedy_va = 0u;  // the room of its lists
    Side                          side{};
    StepChains                    chains;
    std::vector<uint64_t>         tables;  // the card tables `attention` uploaded; before it, it writes here
    std::unique_ptr<MatrixAttention> attention;  // null: the vector form
    bool                          formed = false;  // its chains are a file's form (step_forms.hpp), which points at it
    bool                          asked = false, chained = false;  // whether it was tried, and runs as chains
};

}  // namespace banz::core::decoder
