// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/step_text.hpp"

#include "banz/core/player/kernel_spans.hpp"

#include <algorithm>
#include <cstdio>

namespace banz::core::player {
namespace {

uint64_t base_of(const ge::BlockTpcTensor& t) noexcept { return uint64_t(t.base_addr_high) << 32u | t.base_addr_low; }

std::string kernel_name(const ge::ChainOpSpec& op, const Kernels& kernels) {
    const auto it = kernels.names.find(op.tpc.kernel_text_hbm_va);
    return it == kernels.names.end() ? "?" : it->second;
}

std::string five(const uint32_t (&v)[5], uint32_t rest) {
    uint32_t n = 5u;
    while (n > 1u && v[n - 1u] == rest) --n;
    std::string out;
    for (uint32_t d = 0u; d < n; ++d) out += (d == 0u ? "" : ",") + std::to_string(v[d]);
    return out;
}

std::string sizes_of(const ge::BlockTpcTensor& t) {
    const uint32_t v[5] = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
    return "[" + five(v, 1u) + "]";
}

bool place(uint64_t va, const PlaceNames& places, std::string& out) {
    std::string name;
    if (!places.name_of(va, name)) {
        char at[48];
        std::snprintf(at, sizeof(at), "no name for the address %llx", static_cast<unsigned long long>(va));
        return out = at, false;
    }
    return out += " " + name, true;
}

std::string bare_name(uint64_t va, const PlaceNames& places) {
    std::string name;
    return places.name_of(va, name) ? layer_name(name).name : "?";
}

// The weight of a layer an address lies in: "attn_q_proj_scale"; empty for buffers and chat memory.
std::string weight_role(uint64_t va, const PlaceNames& places) {
    std::string name;
    if (!places.name_of(va, name) || name.find('|') == std::string::npos) return "";
    const std::string bare = layer_name(name).name;
    return bare.substr(0u, bare.find('|'));
}

}  // namespace

bool launch_text(const ge::ChainOpSpec& op, const Kernels& kernels, const PlaceNames& places, std::string& out) {
    if (op.engine_group != ge::kScalGroupTpc) {
        const ge::MmeShapeKey& k = op.mme_tmpl->key;
        out = "matrix " + std::to_string(k.m) + "x" + std::to_string(k.k) + "x" + std::to_string(k.n) + (k.batch > 1u ? "x" + std::to_string(k.batch) : "") + " :";
        return place(op.mme_addr_a, places, out) && place(op.mme_addr_b, places, out) && place(op.mme_addr_c, places, out);
    }
    const ge::TpcLaunchParams& p = op.tpc;
    out = "kernel " + kernel_name(op, kernels) + " grid " + five(p.grid_size, 1u) + " box " + five(p.box_size, 1u) + " base " + five(p.base_cord, 0u) + " srf";
    char word[16];
    for (const uint32_t s : p.srfs) std::snprintf(word, sizeof(word), " %x", s), out += word;
    out += " :";
    for (const ge::BlockTpcTensor& t : p.tensors) {
        if (!place(base_of(t), places, out)) return false;
        out += sizes_of(t);
    }
    return true;
}

std::string launch_kind(const ge::ChainOpSpec& op, const Kernels& kernels, const PlaceNames& places) {
    if (op.engine_group != ge::kScalGroupTpc) {
        const std::string weight = weight_role(op.mme_addr_b, places);
        return weight.empty() ? "matrix/" + bare_name(op.mme_addr_c, places) + (op.mme_tmpl->key.k > op.mme_tmpl->key.n ? "/narrow" : "") : "matrix/" + weight;
    }
    const std::string  kernel = kernel_name(op, kernels);
    const KernelSpans* k      = kernel_spans(kernel, op.tpc.srfs);
    std::string        weight, written;
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
        const uint64_t va = base_of(op.tpc.tensors[i]);
        if (weight.empty()) weight = weight_role(va, places);
        if (written.empty() && k != nullptr && (k->writes >> i & 1u) != 0u) written = bare_name(va, places);
    }
    if (k != nullptr && k->mode >= 0 && op.tpc.srfs[0] == uint32_t(k->mode) && weight.empty() && written == "chip") return kernel + "/mode" + std::to_string(k->mode);
    return kernel + "/" + (weight.empty() ? written : weight);
}

}  // namespace banz::core::player
