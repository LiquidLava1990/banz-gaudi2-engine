#include "banz/core/step_fusions.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <variant>

namespace banz::core {
namespace {

using Ops = std::vector<ge::LayerOpNode>;

constexpr const char* kAddNorm  = "residual_add_rms_norm_bf16";
constexpr const char* kNorm     = "rms_norm_bf16";
constexpr const char* kGate     = "sigmoid_mul_bf16";
constexpr uint32_t    kHeadWide = 128u;  // the head row kHeadNormRopeKernel takes

// A prefetch runs beside the vector launches, so it does not part two of them.
bool is_prefetch(const ge::LayerOpNode& op) {
    const auto* e = std::get_if<ge::OpEngramPayload>(&op.payload);
    return op.kind == ge::LayerOpKind::OpEdmaPrefetch || (e != nullptr && e->phase == ge::EngramPhase::PrefetchPdmaTx0);
}

// One launch in place of two: the bytes between them are neither written nor read again.
void take_cost(ge::LayerOpNode& into, const ge::LayerOpNode& gone, uint64_t between) {
    const uint64_t bytes = into.hbm_bytes + gone.hbm_bytes, kept = bytes - std::min(bytes, between);
    into.est_us          = bytes == 0u ? into.est_us : (into.est_us + gone.est_us) * double(kept) / double(bytes);
    into.hbm_bytes       = kept;
    into.flops += gone.flops;
}

bool joins(const ge::OpNormPayload& post, const ge::LayerOpNode& next) {
    const auto* np = std::get_if<ge::OpNormPayload>(&next.payload);
    return np != nullptr && np->kernel_name == kAddNorm && np->hidden_size == post.hidden_size && np->rows == post.rows;
}

bool is_open_post_norm(const ge::LayerOpNode& op) {
    const auto* np = std::get_if<ge::OpNormPayload>(&op.payload);
    return np != nullptr && np->is_post_norm && !np->no_weight && np->kernel_name == kNorm &&
           ge::norm_add_norm_takes(np->hidden_size);
}

void join_norms(const ge::LayerOpNode& gone, ge::LayerOpNode& into) {
    const auto& post   = std::get<ge::OpNormPayload>(gone.payload);
    auto&       np     = std::get<ge::OpNormPayload>(into.payload);
    np.kernel_name     = ge::kNormAddNormKernel;
    np.post_norm_layer = gone.layer_id;
    np.post_eps        = post.eps;
    np.post_plus_one   = post.gemma_plus_one;
    take_cost(into, gone, uint64_t(post.rows) * post.hidden_size * 2u * sizeof(uint16_t));
}

// Walks the step in launch order; a post norm waits in `open` for the add and norm that follows it at once.
uint32_t fuse_norms(const std::vector<Ops*>& step) {
    uint32_t fused     = 0u;
    Ops*     open_list = nullptr;
    size_t   open_at   = 0u;
    for (Ops* ops : step) {
        for (size_t i = 0u; i < ops->size(); ++i) {
            if (is_prefetch((*ops)[i])) continue;
            if (open_list != nullptr && joins(std::get<ge::OpNormPayload>((*open_list)[open_at].payload), (*ops)[i])) {
                join_norms((*open_list)[open_at], (*ops)[i]);
                open_list->erase(open_list->begin() + std::ptrdiff_t(open_at));
                i -= open_list == ops ? 1u : 0u;
                ++fused;
            }
            open_list = is_open_post_norm((*ops)[i]) ? ops : nullptr;
            open_at   = i;
        }
    }
    return fused;
}

// The chain turns whole head rows of the width the kernel takes, right after a weightless norm of the same rows.
bool turns_normed_rows(const ge::LayerOpNode& norm, const ge::LayerOpNode& next) {
    const auto* np = std::get_if<ge::OpNormPayload>(&norm.payload);
    const auto* ap = std::get_if<ge::OpAttentionPayload>(&next.payload);
    return np != nullptr && ap != nullptr && np->is_qk_norm && np->no_weight && np->hidden_size == kHeadWide &&
           ap->head_dim == kHeadWide && ap->rope_table.rotary_dim == kHeadWide && !ap->is_mla &&
           np->rows_per_token == ap->num_q_heads_local + ap->num_kv_heads_local && !ap->kernels.empty() &&
           ap->kernels.front() == ge::kRopeTailKernel;
}

uint32_t fuse_heads(Ops& ops) {
    for (size_t i = 0u; i + 1u < ops.size(); ++i) {
        if (!turns_normed_rows(ops[i], ops[i + 1u])) continue;
        const auto& np     = std::get<ge::OpNormPayload>(ops[i].payload);
        auto&       ap     = std::get<ge::OpAttentionPayload>(ops[i + 1u].payload);
        ap.kernels.front() = ge::kHeadNormRopeKernel;
        ap.head_norm_eps   = np.eps;
        take_cost(ops[i + 1u], ops[i], uint64_t(np.rows) * np.rows_per_token * np.hidden_size * 2u * sizeof(uint16_t));
        ops.erase(ops.begin() + std::ptrdiff_t(i));
        return 1u;
    }
    return 0u;
}

uint32_t fuse_gate(Ops& ops) {
    uint32_t fused = 0u;
    for (auto& op : ops) {
        auto* ap = std::get_if<ge::OpAttentionPayload>(&op.payload);
        if (ap == nullptr || ap->emit_unnormalized || ap->has_attn_sink) continue;
        const auto decode = std::find(ap->kernels.begin(), ap->kernels.end(), ge::kAttnDecodeKernel);
        if (decode == ap->kernels.end() || decode + 1 == ap->kernels.end() || *(decode + 1) != kGate) continue;
        *decode = ge::kAttnDecodeGatedKernel;
        ap->kernels.erase(decode + 1);
        ++fused;
    }
    return fused;
}

// A row quant after SwiGLU becomes two launches: the chunks' peaks, then the codes under the scale they give.
uint32_t cut_quants(Ops& ops) {
    constexpr uint32_t kChunk = 1024u, kChunks = 64u, kStep = 256u;  // columns, the kernel's most chunks, its turn
    uint32_t           cut = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        auto* qp = std::get_if<ge::OpActQuantPayload>(&ops[i].payload);
        if (qp == nullptr || qp->kernel_name != ge::kRowQuantKernel || qp->mode != ge::kRowQuantSwiglu ||
            qp->width % 128u != 0u) {
            continue;
        }
        qp->kernel_name = ge::kRowQuantCutKernel;
        qp->block       = std::max(kChunk, (qp->width / kChunks + kStep - 1u) / kStep * kStep);
        ge::LayerOpNode peaks = ops[i];
        std::get<ge::OpActQuantPayload>(peaks.payload).peaks = true;
        peaks.name += "_peaks";
        ops.insert(ops.begin() + std::ptrdiff_t(i++), std::move(peaks));
        ++cut;
    }
    return cut;
}

// The row quants without SwiGLU by the kernel made for them.
uint32_t plain_quants(Ops& ops) {
    uint32_t n = 0u;
    for (auto& op : ops) {
        auto* qp = std::get_if<ge::OpActQuantPayload>(&op.payload);
        if (qp == nullptr || qp->kernel_name != ge::kRowQuantKernel || qp->mode != ge::kRowQuantPlain || qp->width % 128u != 0u) continue;
        qp->kernel_name = ge::kRowQuantPlainKernel;
        ++n;
    }
    return n;
}

bool add_part(const std::string& word, StepFusions& out) {
    const bool all = word == "1" || word == "all";
    out.norms |= all || word == "norms";
    out.heads |= all || word == "heads";
    out.gate |= all || word == "gate";
    out.quant |= word == "quant" || word == "act";
    out.act |= word == "act";
    out.plain |= word == "plain";
    return all || word == "norms" || word == "heads" || word == "gate" || word == "quant" || word == "act" || word == "plain";
}

}  // namespace

bool step_fusions_from(const std::string& text, StepFusions& out, std::string* err) {
    static constexpr const char* kSwitch = "BANZ_CORE_FUSE_LAUNCHES";
    const char* env = text.empty() ? std::getenv(kSwitch) : nullptr;
    std::istringstream words(env != nullptr ? std::string(env) : text);
    out = StepFusions{};
    if (words.str().empty() || words.str() == "0") return true;
    for (std::string word; std::getline(words, word, ',');) {
        if (add_part(word, out)) continue;
        if (err) *err = std::string(kSwitch) + ": '" + word + "' is not one of 0, 1, norms, heads, gate, quant, act, plain";
        return false;
    }
    return true;
}

StepFusionCount fuse_step_launches(const StepFusions& want, std::vector<ge::LayerPlan>& layers,
                                   std::vector<ge::LayerOpNode>& epilogue) {
    StepFusionCount   n;
    std::vector<Ops*> step;
    for (auto& lp : layers) {
        if (want.heads) n.heads += fuse_heads(lp.ops);
        if (want.gate) n.gates += fuse_gate(lp.ops);
        if (want.quant) n.quants += cut_quants(lp.ops);
        if (want.plain) n.plains += plain_quants(lp.ops);
        step.push_back(&lp.ops);
    }
    step.push_back(&epilogue);
    if (want.norms) n.norms = fuse_norms(step);
    if (want.plain) n.plains += plain_quants(epilogue);
    for (auto& lp : layers) {
        lp.est_layer_us = 0.0;
        for (const auto& op : lp.ops) lp.est_layer_us += op.est_us;
    }
    return n;
}

LayerLaunches layer_launches(const std::vector<ge::LayerOpNode>& ops) {
    LayerLaunches n;
    for (const auto& op : ops) {
        for (const std::string& k : op.referenced_kernels()) {
            (k.find("int4_kv") != std::string::npos ? n.kv_convert : n.vector) += 1u;
        }
    }
    return n;
}

}  // namespace banz::core
