// The launches that pack K and V into the KV room, kept on the card and moved to a step's rows by patching four words:
// one copy for the one card runner and the TP runner. A kept launch is made once a layer and row; a step writes its
// bytes again with the addresses of the rows it fills.
#pragma once

#include "banz/core/scalar.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::qwen4 {

struct KvQuantPatch {
    ::ge::PreparedLaunch pl{};
    uint32_t             span_off = 0u;    // where the patched part starts in the launch
    uint32_t             rel[4]{};         // in it: the packed room's address (low, high), the scales' (low, high)
    uint32_t             warm_delta = 0u;  // distance to the launch's second copy, 0 = none
    std::vector<uint8_t> tmpl_bytes;       // the part as it was made
    bool valid() const noexcept { return pl.valid() && !tmpl_bytes.empty(); }

    // The part with these addresses, written to `to`.
    void fill(uint8_t* to, uint64_t packed, uint64_t scales) const noexcept {
        std::memcpy(to, tmpl_bytes.data(), tmpl_bytes.size());
        const uint32_t words[4] = {uint32_t(packed), uint32_t(packed >> 32), uint32_t(scales), uint32_t(scales >> 32)};
        for (int i = 0; i < 4; ++i) std::memcpy(to + rel[i], &words[i], 4u);
    }
};

// Runner needs: card, geom, max_batch, s_qsa_k, s_qsa_v, the KV rooms (Rooms), d2h, drafter_seqs and
// kv_quant_launch(launch, source, packed, scales, rows, stride): the launch, or false when its addresses are refused.
template <class E, uint32_t MaxBatch, uint32_t MaxSeqs, uint32_t MaxBlock>
class KvPatches {
  public:
    static constexpr uint32_t kKvLayers = 10u;

    KvQuantPatch              kv_qpatch_b1[kKvLayers][2]{};            // [layer][K, V], one row
    KvQuantPatch              kv_qpatch_bn[kKvLayers][2][MaxBatch]{};  // a step's row b
    std::vector<KvQuantPatch> kv_qpatch_v8[MaxBlock]{};                // blocks of 1 to MaxBlock rows a sequence, made when first used
    bool                      kv_qpatch_b1_ready       = false;
    uint32_t                  kv_qpatch_bn_ready_count = 0u;
    uint32_t                  kv_qpatch_v8_ready_count[MaxBlock]{};
    uint64_t                  kv_qpatch_gen = 1ULL;  // part of every kept chain's key: chains name the launches' addresses

    bool any_kv_qpatch_ready() const noexcept {
        bool any = kv_qpatch_b1_ready || kv_qpatch_bn_ready_count > 0u;
        for (const uint32_t n : kv_qpatch_v8_ready_count) any = any || n > 0u;
        return any;
    }
    KvQuantPatch& kv_qpatch_v8_at(uint32_t blk, uint32_t layer, uint32_t c, uint32_t b) noexcept {
        return kv_qpatch_v8[blk - 1u][(size_t(layer) * 2u + c) * MaxSeqs + b];
    }

    // The launches for a step of B single rows.
    bool ensure_kv_qpatch(uint32_t B) {
        if (B == 0u || B > MaxBatch || B > me().max_batch) return false;
        if (B == 1u) {
            for (uint32_t l = 0; !kv_qpatch_b1_ready && l < kKvLayers; ++l)
                if (!init_kv_pair(kv_qpatch_b1[l][0], kv_qpatch_b1[l][1], l, 0u)) return false;
            return kv_qpatch_b1_ready = true;
        }
        for (uint32_t l = 0; l < kKvLayers; ++l)
            for (uint32_t b = kv_qpatch_bn_ready_count; b < B; ++b)
                if (!init_kv_pair(kv_qpatch_bn[l][0][b], kv_qpatch_bn[l][1][b], l, b)) return false;
        kv_qpatch_bn_ready_count = std::max(kv_qpatch_bn_ready_count, B);
        return true;
    }
    // The launches for B sequences of `blk` rows each.
    bool ensure_kv_qpatch_v8(uint32_t B, uint32_t blk = 8u) {
        if (B == 0u || B > MaxSeqs || B > me().drafter_seqs() || blk == 0u || blk > MaxBlock) return false;
        uint32_t& ready = kv_qpatch_v8_ready_count[blk - 1u];
        if (kv_qpatch_v8[blk - 1u].empty()) kv_qpatch_v8[blk - 1u].resize(size_t(kKvLayers) * 2u * MaxSeqs);
        for (uint32_t l = 0; l < kKvLayers; ++l)
            for (uint32_t b = ready; b < B; ++b)
                if (!init_kv_pair(kv_qpatch_v8_at(blk, l, 0u, b), kv_qpatch_v8_at(blk, l, 1u, b), l, uint64_t(b) * blk, blk)) return false;
        ready = std::max(ready, B);
        return true;
    }

  protected:
    // Places a launch to keep; a runner whose cache makes room for one declares its own.
    bool keep_kv_launch(const ::ge::TpcLaunchParams& p, ::ge::PreparedLaunch& pl) {
        std::string err;
        return me().card.prepare_tpc_launch(p, pl, &err, true);
    }
    // K's and V's launch of a layer: `rows` rows from row `first` of the step, `stride` rows apart in the KV room.
    bool init_kv_pair(KvQuantPatch& k, KvQuantPatch& v, uint32_t layer, uint64_t first, uint32_t rows = 1u, uint32_t stride = 1u) {
        E&             e  = me();
        const uint64_t at = first * e.geom.qsa_kv_dim * 2u;
        return init_kv_qpatch_slot(k, e.s_qsa_k + at, e.qsa_k_int4[layer], e.qsa_k_scale[layer], rows, stride) &&
               init_kv_qpatch_slot(v, e.s_qsa_v + at, e.qsa_v_int4[layer], e.qsa_v_scale[layer], rows, stride);
    }
    bool init_kv_qpatch_slot(KvQuantPatch& kp, uint64_t src, uint64_t packed, uint64_t scales, uint32_t rows, uint32_t stride) {
        ::ge::TpcLaunchParams p{};
        if (!me().kv_quant_launch(p, src, packed, scales, rows, stride) || !me().keep_kv_launch(p, kp.pl)) return false;
        const auto& at = kp.pl.patch_offsets;
        if (at.size() < 6u || at[5] + 4u <= at[2] || at[5] + 4u - at[2] > 256u) return false;
        kp.span_off = at[2];
        for (int i = 0; i < 4; ++i) kp.rel[i] = at[2 + i] - at[2];
        kp.warm_delta = kp.pl.warm_shared_delta;
        kp.tmpl_bytes.resize(core::scalar::align_up(at[5] + 4u - at[2], 4u));
        return me().d2h(kp.tmpl_bytes.data(), kp.pl.exec_dev_va + kp.span_off, kp.tmpl_bytes.size());
    }
    // Frees every launch. The runner drops the chains that name them.
    void free_kv_patches() noexcept {
        const auto drop = [this](KvQuantPatch& kp) {
            me().card.free_prepared_launch(kp.pl);
            kp = KvQuantPatch{};
        };
        for (auto& layer : kv_qpatch_b1)
            for (auto& kp : layer) drop(kp);
        for (auto& layer : kv_qpatch_bn)
            for (auto& rows : layer)
                for (auto& kp : rows) drop(kp);
        for (auto& block : kv_qpatch_v8)
            for (auto& kp : block) drop(kp);
        kv_qpatch_b1_ready       = false;
        kv_qpatch_bn_ready_count = 0u;
        for (uint32_t& n : kv_qpatch_v8_ready_count) n = 0u;
        ++kv_qpatch_gen;
    }

  private:
    E& me() noexcept { return static_cast<E&>(*this); }
};

}  // namespace banz::qwen4
