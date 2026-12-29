// Launch fusions of a compiled layer with norms before and after each block, over the finished graph (LayerGraph::compile
// runs it before the kernel census). Three parts, each byte equal to the launches it replaces:
//   norms  a block's post norm, the residual add and the next block's pre norm in one launch, also across the layer
//          border and into the final norm (kNormAddNormKernel)
//   heads  the weightless q and k norm with the rope turn of the same head rows (kHeadNormRopeKernel)
//   gate   the attention's output gate inside the decode launch (kAttnDecodeGatedKernel)
// A fourth part goes by its name only, it is one launch more and also byte equal:
//   quant  the SwiGLU and FP8 codes of each row cut into chunks over the cores (kRowQuantCutKernel)
//   act    quant, and at step sizes whose rows fill the cores the matrix's scales and both passes as one launch
//          (kScaledRowQuantKernel): the graph stays that of quant, the row decoder joins (core/decoder/decoder_joins.hpp)
//   plain  the FP8 codes of rows without SwiGLU by a kernel of their own (kRowQuantPlainKernel), a launch for a launch
// Switch: BANZ_CORE_FUSE_LAUNCHES (or CompileOptions::fuse_launches): unset or 0 is off and leaves the graph as it was;
// 1 is the first three; a list such as "norms,gate" picks parts. Only shapes the kernels take are fused.
#pragma once

#include "banz/layer_graph.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

struct StepFusions {
    bool norms = false, heads = false, gate = false, quant = false, act = false, plain = false;
    bool any() const noexcept { return norms || heads || gate || quant || plain; }
};

struct StepFusionCount {
    uint32_t norms = 0u, heads = 0u, gates = 0u, quants = 0u, plains = 0u;
};

// The parts `text` names; an empty text reads BANZ_CORE_FUSE_LAUNCHES. False (err names the word) for an unknown part.
bool step_fusions_from(const std::string& text, StepFusions& out, std::string* err);

// Fuses in place; the layers' own cost sums follow.
StepFusionCount fuse_step_launches(const StepFusions& want, std::vector<ge::LayerPlan>& layers,
                                   std::vector<ge::LayerOpNode>& epilogue);

// Vector launches of one layer, its KV conversions apart.
struct LayerLaunches {
    uint32_t vector = 0u, kv_convert = 0u;
};
LayerLaunches layer_launches(const std::vector<ge::LayerOpNode>& ops);

}  // namespace banz::core
