#pragma once
// The value of a Qwen4 patch tag as the chain resolved it before its values moved onto core/chain/patch_tags.hpp, copied
// as it was: the tests hold the chain's pick against this copy, not against itself.
#include "../../tools/banz_qwen4_direct_decode.hpp"

namespace banz::qwen4 {

inline bool resolve_va(const Qwen4PatchValues& pv, Qwen4PatchTag tag, uint16_t layer_idx, uint64_t& out_va) noexcept {
    if (layer_idx < Qwen4PatchValues::kLayers) {
        switch (tag) {
            case Qwen4PatchTag::kGdnConvInAddr:
                if (pv.has_gdn_conv_in && pv.gdn_conv_in[layer_idx] != 0ULL) {
                    out_va = pv.gdn_conv_in[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kGdnConvOutAddr:
                if (pv.has_gdn_conv_out && pv.gdn_conv_out[layer_idx] != 0ULL) {
                    out_va = pv.gdn_conv_out[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaKCacheAddr:
                if (pv.has_qsa_kv && pv.qsa_k_cache[layer_idx] != 0ULL) {
                    out_va = pv.qsa_k_cache[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaKScaleAddr:
                if (pv.has_qsa_kv && pv.qsa_k_scale[layer_idx] != 0ULL) {
                    out_va = pv.qsa_k_scale[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaVCacheAddr:
                if (pv.has_qsa_kv && pv.qsa_v_cache[layer_idx] != 0ULL) {
                    out_va = pv.qsa_v_cache[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaVScaleAddr:
                if (pv.has_qsa_kv && pv.qsa_v_scale[layer_idx] != 0ULL) {
                    out_va = pv.qsa_v_scale[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaIdxKRingAddr:
                if (pv.has_qsa_idx_kv && pv.qsa_idx_k_ring[layer_idx] != 0ULL) {
                    out_va = pv.qsa_idx_k_ring[layer_idx];
                    return true;
                }
                return false;
            case Qwen4PatchTag::kQsaIdxKPoolAddr:
                if (pv.has_qsa_idx_kv && pv.qsa_idx_k_pool[layer_idx] != 0ULL) {
                    out_va = pv.qsa_idx_k_pool[layer_idx];
                    return true;
                }
                return false;
            default:
                break;
        }
    }
    const size_t idx = static_cast<size_t>(tag);
    if (idx < Qwen4PatchValues::kN && pv.has[idx]) {
        out_va = pv.va[idx];
        return true;
    }
    return false;
}

inline bool resolve_srf(const Qwen4PatchValues& pv, Qwen4PatchTag tag, uint32_t& out_srf) noexcept {
    const size_t idx = static_cast<size_t>(tag);
    if (idx < Qwen4PatchValues::kN && pv.has[idx]) {
        out_srf = pv.srf[idx];
        return true;
    }
    return false;
}

}  // namespace banz::qwen4
