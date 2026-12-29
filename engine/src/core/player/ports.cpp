// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/ports.hpp"

#include <algorithm>

namespace banz::core::player {
namespace {

// Kernels, grids, boxes, matrix shapes and waits: two chains with the same text cost the same on the card.
std::string form_of(const std::vector<ge::ChainOpSpec>& ops) {
    std::string text;
    const auto  put = [&text](uint64_t v) { text += std::to_string(v) + ","; };
    for (const ge::ChainOpSpec& op : ops) {
        put(op.engine_group), put(uint64_t(op.kind)), put(uint64_t(op.wait_before)), put(op.flags);
        if (op.mme_tmpl != nullptr) put(ge::MmeShapeKeyHash{}(op.mme_tmpl->key));
        if (op.engine_group != ge::kScalGroupTpc) continue;
        put(op.tpc.kernel_text_hbm_va);
        for (uint32_t d = 0u; d < 5u; ++d) put(op.tpc.grid_size[d]), put(op.tpc.box_size[d]);
    }
    return text;
}

std::string refusal(const std::vector<ge::ChainOpSpec>& ops) {
    for (const ge::ChainOpSpec& op : ops) {
        if (op.kind == ge::ChainOpKind::kRoceInChainAr) return "a sum over the cards inside: it needs all of them";
        if (op.kind != ge::ChainOpKind::kNormal) return "a launch whose job is written on the card";
        if (op.engine_group != ge::kScalGroupTpc && op.mme_tmpl == nullptr) return "a matrix launch without its job";
    }
    return ops.empty() ? "empty" : "";
}

}  // namespace

void HoldingPort::hold(const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts) {
    auto [at, fresh] = forms_.try_emplace(form_of(ops), nullptr);
    if (!fresh) return void(++at->second->times);
    auto c     = std::make_unique<HeldChain>();
    c->ops     = ops;
    c->opts    = opts;
    c->refused = refusal(ops);
    std::map<const ge::MmeDescriptorTemplate*, const ge::MmeDescriptorTemplate*> own;
    for (ge::ChainOpSpec& op : c->ops) {
        if (op.mme_tmpl == nullptr) continue;
        auto& mine = own[op.mme_tmpl];
        if (mine == nullptr) mine = &c->templates.emplace_back(*op.mme_tmpl);
        op.mme_tmpl = mine;
    }
    at->second = c.get();
    chains_.push_back(std::move(c));
}

ge::ChainSyncConfig IdlePort::sync() {
    ge::ChainSyncConfig c{};
    c.num_tpc = 24u, c.num_mme = 2u, c.sm_index = 1u;
    for (uint32_t k = 0u; k < 16u; ++k) c.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) c.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) c.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) c.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return c;
}

bool IdlePort::prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out, const ge::ChainBuildOptions& opts,
                             std::string* err) {
    ge::CompiledChainImages images;
    if (!ge::compile_chain_images(ops, sync(), opts, images, err)) return false;
    out                 = ge::PreparedChain{};
    out.tpc_exec_dev_va = next_ += 0x1000u;
    out.tpc_image_bytes = 256u;
    out.op_count        = static_cast<uint32_t>(ops.size());
    out.kernel_epoch    = kernel_epoch();
    return true;
}

bool IdlePort::image(ge::PreparedLaunch& out) {
    out              = ge::PreparedLaunch{};
    out.exec_dev_va  = next_ += 0x1000u;
    out.image_bytes  = 256u;
    out.kernel_epoch = kernel_epoch();
    return true;
}

}  // namespace banz::core::player
