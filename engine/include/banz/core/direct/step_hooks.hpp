// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a caller lists into the direct engine's hooks and hands it at a bucket's first step, over its own kernels and
// workspace: the scatter that ends a layer, an exact copy on the card, the planned paged attention launches, the sums'
// images and the whole step's chain. The model comes in as names, a layer's facts (LayerKinds) and buffers.
#include "banz/core/attention/kv_group_keys.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/sum_chain_card.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/direct/step_engine.hpp"
#include "banz/core/session/staged_chains.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace banz::core::direct::hooks {

namespace cs = ::banz::core::session;
using Ops    = std::vector<::ge::ChainOpSpec>;

// The launch of a bit exact copy of `bytes` bytes on the card with the row write kernel in `slot` (mode 0: every BF16
// word as it is, `zero_va`: a word that stays 0); false when the kernel or the zero word is not on the card or the bytes
// are not whole 256 byte vectors.
inline bool card_copy_params(const ::ge::TpcKernelSlot* slot, uint64_t zero_va, uint64_t dst_va, uint64_t src_va,
                             uint64_t bytes, ::ge::TpcLaunchParams& tp) {
    const uint64_t elems = bytes / sizeof(uint16_t);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL || zero_va == 0ULL || (bytes % 256ULL) != 0ULL ||
        elems == 0ULL || elems > 0x7FFFFFFFULL) {
        return false;
    }
    const uint32_t     W = static_cast<uint32_t>(elems), chunks = W / 128u;
    constexpr uint32_t kTpcs = kDirectDecodeDefaultTpcCores;
    ::banz::core::chain::put_kernel(tp, slot->hbm_va, slot->code_hash, slot->image.small_vlm);
    ::banz::core::chain::put_grid(tp, {chunks, 1u, 1u}, {std::max(1u, (chunks + kTpcs - 1u) / kTpcs), 1u, 1u});
    tp.tensors = {
        tpc_tensor_2d(src_va, ::ge::kTpcDtBf16, W, 1u),
        tpc_tensor_1d(zero_va, ::ge::kTpcDtInt32, 1u),
        tpc_tensor_1d(zero_va, ::ge::kTpcDtInt32, 1u),
        tpc_tensor_2d(zero_va, ::ge::kTpcDtInt32, 1u, 1u),
        tpc_tensor_4d(dst_va, ::ge::kTpcDtBf16, W, 1u, 1u, 1u),
    };
    tp.srfs = {0u /*mode=0: direct copy*/, 1u /*ratio*/};
    return true;
}

// The residual scatter (the streams' fused kernel, mode 0, no row scales) of the layer that just finished, so a hook's own
// ops ride the same chain instead of paying a second compile, launch and wait.
template <typename Engine>
bool append_layer_end(const Engine& eng, uint32_t rows, uint64_t comm_rx_va, Ops& ops, uint8_t& last_group, std::string* err) {
    const auto& k  = eng.kernels().hc_fused_fp8;
    const auto& ws = eng.workspace();
    const auto& d  = eng.dims();
    if (!k.valid() || ws.x_res_va == 0ULL || comm_rx_va == 0ULL) {
        return ::banz::core::chain::refusal(err)("direct_decode: mhc_post_ffn missing kernel or VA");
    }
    ::ge::TpcLaunchParams tp{};
    ::banz::core::chain::put_kernel(tp, k.hbm_va, k.code_hash, k.small_vlm);
    tp.grid_size[0] = rows;
    tp.box_size[0]  = std::max(1u, (rows + kDirectDecodeDefaultTpcCores - 1u) / kDirectDecodeDefaultTpcCores);
    tp.tensors = {
        tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
        tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        tpc_tensor_1d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size),
        tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
        tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
        tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
    };
    tp.srfs = {0u /*mode=0: scatter only*/, 16u /*skip the row scales*/, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows};
    cs::append_tpc_op(ops, last_group, std::move(tp));
    return true;
}

// Compiles every ring bank's launch for a bucket's sum (`rows * hidden` BF16) ahead: left to the first use, the first 16
// sums of a bucket each compile one inline (measured: 1.9 s on the first step of 96 rows). The ring keeps them by kernel
// epoch, so the caller repeats this when the epoch moves. A decline is not fatal.
template <typename Engine, typename Ring>
void precompile_sums(const Engine& eng, Ring& ring, uint32_t rows, uint32_t rank) {
    if (!ring.ready() || !ring.bf16_wire_ready()) return;
    const auto& ws = eng.workspace();
    std::string why;
    if (!ring.precompile_entry(/*is_fp32=*/false, ws.comm_tx_hbm_va, ws.comm_rx_hbm_va, size_t(rows) * eng.dims().hidden_size, &why) &&
        rank == 0u) {
        std::fprintf(stderr, "[WARN] rank 0 direct_decode b=%u kSob AllReduce precompile declined: %s\n", rows, why.c_str());
    }
}

// Every layer's paged attention launch (`kernel`) out of the step executor's plan of the bucket. A layer that writes key
// sources, or searches them (`indexed`), is split there: its hook runs between, reading the attention's input rows.
template <typename Driver>
bool paged_layers(Driver& d, uint64_t arena, const LayerKinds& kinds, bool indexed, const char* kernel,
                  std::vector<DirectDecodePagedAttnLayer>& layers, std::string* err) {
    const auto             no     = ::banz::core::chain::refusal(err);
    const uint32_t         n      = static_cast<uint32_t>(layers.size());
    banz::LiveStepBuffers& bufs   = d.step_buffers(arena);
    const auto             groups = ::banz::core::attn_group_keys_on()
                                        ? ::banz::core::kv_group_facts_from_spec(d.graph().spec(), n, indexed)
                                        : std::vector<::banz::core::KvGroupSpecFacts>{};
    for (const banz::OpDispatchRecord& op : d.trace().ops) {
        if (op.layer_idx < 0 || static_cast<uint32_t>(op.layer_idx) >= n) continue;
        if (op.op_kind != banz::StepOpKind::TPC || op.tpc_kernel_name != kernel) continue;
        const uint32_t              li = static_cast<uint32_t>(op.layer_idx);
        DirectDecodePagedAttnLayer& pa = layers[li];
        if (!cs::bind_tpc_op(d, bufs, op, pa.mla_attn, err)) return false;
        if (li < groups.size()) pa.group = groups[li];
        pa.split_for_idx = (((kinds.kv_source | (indexed ? kinds.index_source : 0ULL)) >> li) & 1ULL) != 0ULL;
        if (!pa.split_for_idx) continue;
        const std::string name = "L" + std::to_string(li) + ".attn_in";
        const auto*       pb   = d.activation_plan().find(name);
        if (pb == nullptr) return no("direct_decode: missing " + name + " buffer");
        pa.attn_in_va = arena + pb->offset;
    }
    for (uint32_t li = 0u; li < n; ++li) {
        if (!layers[li].valid()) return no("direct_decode: missing " + std::string(kernel) + " on L" + std::to_string(li));
    }
    return true;
}

// Attaches the whole step's chain (attention, sum, experts and sum of contiguous layers in as few chains as the hooks
// allow, every sum inside) where the ring and the card have it; any guard that says no leaves the chains per layer.
// `b`: the hooks the chains are built for.
template <typename Engine, typename Ring, typename Card>
void attach_whole_chain(Engine& eng, Ring& ring, Card& dev, uint32_t rows, DirectDecodeSingleChainArBinding b, bool say) {
    if (!eng.config().single_chain_ar || rows > whole_chain::max_rows(eng.dims()) || !ring.small_ring128_active() ||
        !eng.ep4_pingpong_active(rows)) {
        return;
    }
    ::banz::core::chain::SumChainReduceKernel reduce{};
    if (!::banz::core::chain::bind_sum_chain_card(ring, [&dev] { return dev.last_async_chain_target(); }, b, reduce)) return;
    b.bf16_reduce_kernel   = {reduce.hbm_va, reduce.code_hash, reduce.small_vlm};
    b.max_layers_per_chain = eng.config().single_chain_max_layers;
    std::string why;
    const bool  on = eng.attach_single_chain_ar(b, &why, rows);
    if (!say) return;
    if (!on) {
        std::fprintf(stderr, "[DIRECT] single_chain_ar=off b=%u reason=%s\n", rows, why.empty() ? "attach declined" : why.c_str());
        return;
    }
    std::fprintf(stderr, "[DIRECT] single_chain_ar=on b=%u segments=%u inchain_ars=%u mme_hbm_kib=%.1f tpc_host_kib=%.1f direct_rx=0\n",
                 rows, eng.single_chain_segment_count(rows), 2u * eng.dims().num_layers,
                 static_cast<double>(eng.single_chain_mme_hbm_bytes(rows)) / 1024.0,
                 static_cast<double>(eng.single_chain_tpc_host_bytes(rows)) / 1024.0);
}

template <typename State>
void say_mme_attention(const State& bs, const char* who) {
    const auto& sh = bs.mme_attn_plan.shape;
    std::fprintf(stderr,
                 "[INFO] %s direct_decode: batched MME paged attn active on b=%u "
                 "(keys=%u, groups=%u x %u, banks=%u, sram=%.2f MiB, ondev_kl=%d, mode=%s)\n",
                 who, bs.rows, sh.keys_per_row, sh.groups(), sh.group_rows, sh.banks,
                 double(bs.mme_attn_plan.sram.combined_bytes()) / double(1ULL << 20u), bs.mme_attn_ondev_keylist ? 1 : 0,
                 (bs.mme_attn_keylist_mode == kDdKvKeylistModeDense) ? "dense" : "sparse");
}

}  // namespace banz::core::direct::hooks
