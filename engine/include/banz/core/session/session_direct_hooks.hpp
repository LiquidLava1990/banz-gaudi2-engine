// SPDX-License-Identifier: Apache-2.0
#pragma once
// The host hooks of one direct decode step (DirectDecodeStepHooks in banz/core/direct/step_request.hpp), any model: the
// step inputs and the embedding, the table layers, the key sources, the drafter's hidden rows and the head, each one kept
// chain between the engine's own (banz/core/session/staged_chains.hpp). They read a bucket's records through an index made
// once a plan. `Facts` says:
//   Names kNames                       the records' names
//   is_key_source_op(name)             the records of a key source layer
//   kPingPongRows                      the expert ping pong's row limit
//   dual_mme(), keeps_chains(), prunes_head()   the switches
//   picture_rows(values, hidden, streams)       a picture row's streams
//   Parts                              the model's part of the key index (banz/core/session/chain_index.hpp)
// Header only, no switch of its own.
#include "banz/core/direct/step_hooks.hpp"
#include "banz/core/key_search/short_lists.hpp"
#include "banz/core/session/chain_index.hpp"
#include "banz/core/session/direct_experts.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/logits_rows.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/core/session/step_hooks.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

enum class DirectHook : uint8_t {
    kEmbed       = 0u,
    kEngram      = 1u,
    kKvPre       = 2u,
    kKvPost      = 3u,
    kAfterFull   = 4u,
    kAfterSkipLm = 5u,
    kTargetTap   = 6u,
};

struct DirectHookNames {
    std::string_view embedding;               // the records' first letters
    std::string_view streams;                 // the buffer the embedding fills
    std::string_view final_norm, head;
    std::string_view table_up, table_gate;    // a table layer's two records
};

struct TableLayerRecords {
    const banz::OpDispatchRecord* wkv_op  = nullptr;
    const banz::OpDispatchRecord* gate_op = nullptr;
};

// A bucket's hook records and step inputs, found once a (bucket, bind key, arena), so a step looks nothing up.
struct DirectHookIndex {
    uint64_t                                        bind_key      = 0ULL;
    uint64_t                                        arena_va      = 0ULL;
    const banz::OpDispatchRecord*                   trace_data    = nullptr;
    size_t                                          trace_size    = 0u;
    uint64_t                                        step_hc_va    = 0ULL;
    bool                                            has_step_hc   = false;
    std::vector<const act::PlannedBuffer*>          step_in_bufs;
    std::vector<const banz::OpDispatchRecord*>      emb_ops;
    std::unordered_map<uint32_t, TableLayerRecords> engram_layers;
    std::vector<KeySourceRecords>                   kv_layers;
    const banz::OpDispatchRecord*                   final_norm_op = nullptr;
    const banz::OpDispatchRecord*                   lm_head_op    = nullptr;
};

template <class Facts, class R, class B>
const DirectHookIndex& hook_index_for(R& r, uint32_t rows, const B& bp, const banz::LiveStepBuffers& bufs) {
    constexpr const DirectHookNames& names = Facts::kNames;
    const auto& plan      = bp.driver.activation_plan();
    const auto& trace_ops = bp.driver.trace().ops;
    auto&       idx       = r.direct_decode_live.bucket_hook_indices[rows];
    if (idx.bind_key == bufs.tpc_bind_key && idx.arena_va == bp.arena && idx.trace_data == trace_ops.data() &&
        idx.trace_size == trace_ops.size()) {
        return idx;
    }
    idx            = {};
    idx.bind_key   = bufs.tpc_bind_key;
    idx.arena_va   = bp.arena;
    idx.trace_data = trace_ops.data();
    idx.trace_size = trace_ops.size();
    for (const act::PlannedBuffer& pb : plan.buffers) {
        if (pb.kind == act::Role::StepIn) idx.step_in_bufs.push_back(&pb);
    }
    if (const act::PlannedBuffer* hc_pb = plan.find(std::string(names.streams)); hc_pb != nullptr) {
        idx.has_step_hc = true;
        idx.step_hc_va  = bp.arena + hc_pb->offset;
    }
    idx.kv_layers.resize(std::max<uint32_t>(r.direct_decode.dims().num_layers, bp.driver.graph().spec().num_hidden_layers));
    for (const banz::OpDispatchRecord& op : trace_ops) {
        if (op.layer_idx == -1) {
            if (op.op_kind == banz::StepOpKind::TPC && op.op_name.rfind(names.embedding, 0u) == 0u) idx.emb_ops.push_back(&op);
        } else if (op.layer_idx == -2) {
            if (op.op_name == names.final_norm) idx.final_norm_op = &op;
            else if (op.op_name == names.head) idx.lm_head_op = &op;
        } else if (op.layer_idx >= 0) {
            const uint32_t li = static_cast<uint32_t>(op.layer_idx);
            if (op.op_name == names.table_up) {
                idx.engram_layers[li].wkv_op = &op;
            } else if (op.op_name == names.table_gate) {
                idx.engram_layers[li].gate_op = &op;
            }
            if (li < idx.kv_layers.size() && Facts::is_key_source_op(op.op_name)) idx.kv_layers[li].add(op);
        }
    }
    for (KeySourceRecords& kv : idx.kv_layers) kv.find_sum(plan, bp.arena);
    return idx;
}

// ---- what a hook lists ----

// A dense FP8 matrix job with its quant and rescale launches; `skip_input_quant`: rows and scales lie at `a_f8_va` and
// `row_scale_va` already.
template <class R>
bool append_dense_fp8_op(R& r, const banz::OpDispatchRecord& rec, uint32_t rows, uint64_t a_bf16_va, uint64_t c_bf16_va,
                         uint64_t a_f8_va, uint64_t row_scale_va, ::ge::MmeMemorySpace mem_a, bool dual_mme, bool skip_input_quant,
                         std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group, std::string* err = nullptr) {
    using Dense     = std::remove_reference_t<decltype(r.dense_fp8)>;
    const auto* we  = r.dense_fp8.find(rec.layer_idx, rec.op_name);
    if (we == nullptr) return chain::refusal(err)("direct_decode: missing dense_fp8 entry for " + rec.op_name);
    typename Dense::DispatchArgs da{};
    da.rows             = (rec.mme_shape.m > 0u) ? rec.mme_shape.m : rows;
    da.a_bf16_va        = a_bf16_va;
    da.c_bf16_va        = c_bf16_va;
    da.a_f8_va          = a_f8_va;
    da.row_scale_va     = row_scale_va;
    da.mem_a            = mem_a;
    da.allow_dual_mme   = dual_mme;
    da.skip_input_quant = skip_input_quant;
    da.entry_wait       = wait_mode_after(last_group);
    const size_t before = ops.size();
    if (!r.dense_fp8.append_gemm_ops(*we, da, ops, err)) return false;
    if (ops.size() > before) last_group = ops.back().engine_group;
    return true;
}

// Steering in a hook's chain, right behind the scatter that ends `layer`; nothing on a step without steered rows.
inline constexpr uint8_t kHookSteered = 128u;  // HookKey::flags: the hook's chain holds steer launches
template <class R>
bool append_steer_ops(R& r, bool steered, uint32_t layer, uint32_t rows, std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                      std::string* err) {
    return !steered || r.steer_card.add_ops(layer, {r.direct_decode.workspace().x_res_va, rows}, ops, last_group, err);
}

// The launch of an exact copy on the card with the row write kernel; false: the caller copies through the host.
template <class R, class B>
bool card_copy_launch(const R& r, B& bp, const char* write_kernel, uint64_t to, uint64_t from, uint64_t bytes, ::ge::TpcLaunchParams& tp) {
    return direct::hooks::card_copy_params(bp.driver.registry().find(write_kernel), r.direct_decode.workspace().zero_post_va, to,
                                           from, bytes, tp);
}

// ---- the hooks: all of them live as long as the step ----

template <class Facts, class R, class B>
struct DirectStepHooks {
    using Ops       = std::vector<::ge::ChainOpSpec>;
    using PutSlice  = typename std::remove_reference_t<decltype(std::declval<R&>().card)>::PutSlice;
    using TokActive = std::array<int32_t, Facts::kPingPongRows>;
    using Workspace = std::remove_cvref_t<decltype(std::declval<R&>().direct_decode.workspace())>;
    using State     = std::remove_cvref_t<decltype(*std::declval<R&>().direct_decode.bucket_state(0u))>;

    R&                           r;
    B&                           bp;
    const Inputs&                in;
    const BatchRow*              rows;
    const Launch&                l;
    const LmHeadHint*            lm_hint;
    const std::vector<int32_t>*  rope_positions;  // moved positions, nullptr without them
    bool                         moved_positions;
    const banz::LiveStepBuffers& bufs;
    const DirectHookIndex&       bidx;
    const Workspace&             ws;
    const State&                 bs;
    const std::vector<int32_t>&  positions;
    const ChainIndexFacts&       index;
    const int32_t*               row_slots;
    uint32_t                     R_;  // the bucket's rows
    bool                         async, steered, host_lists;

    static bool refuse(std::string* e, const std::string& why) {
        if (e != nullptr) *e = "direct_decode " + why;
        return false;
    }
    HookKey key(DirectHook kind, uint64_t extra, uint32_t layer = 0u, uint32_t count = 0u, uint8_t flags = 0u) const {
        return {bufs.tpc_bind_key, extra, R_, layer, count, static_cast<uint8_t>(kind), flags};
    }
    template <class Build>
    bool run(const HookKey& k, bool behind, Build&& build, std::string* e) {
        return run_hook_chain(r.card.dev(), r.direct_decode_live.hook_chains, Facts::keeps_chains(), r.rank, k, behind,
                              std::forward<Build>(build), e);
    }

    // The step's inputs (arena, engine workspace, any skipped list tails) go up in one put, then the embedding is staged
    // into the workspace's streams.
    bool before_layers(std::string* e) {
        std::string                why;
        key_search::ShortListTails tails;  // the copies point into these until put_batch ran
        TokActive                  tok_active{};
        auto& slices = r.direct_decode_live.hook_put_slices;
        slices.clear();
        slices.reserve(bidx.step_in_bufs.size() + 6u + (index.short_layers != 0ULL ? size_t(R_) * 8u : 0u));
        const auto* overrides = r.step_in_dev_va.empty() ? nullptr : &r.step_in_dev_va;
        for (const act::PlannedBuffer* b : bidx.step_in_bufs) {
            if (!add_input(*b, bp.arena, in, slices, why, overrides)) return refuse(e, "before_layers fill_inputs: " + why);
        }
        if (!add_workspace_inputs(slices, tok_active, e)) return false;
        tails.fill(bp.driver.graph().spec(), bp.views.indexer, index.short_layers, positions, R_,
                   [&slices](uint64_t va, const int32_t* p, uint64_t n) { slices.push_back(PutSlice{va, p, n, 0ULL}); });
        if (!r.card.put_batch(slices, why)) {
            r.direct_decode_live.ep4_copy_words.clear();  // what the card holds is not known: the next step writes them again
            return refuse(e, "before_layers put_batch: " + why);
        }
        if (host_lists && !Facts::stage_key_lists(r, bp, bs, 0u, row_slots, e)) return false;
        // The late table rows go up beside the embedding and the first layers.
        return embed(e) && r.feed.try_submit(r.card.dev(), 0u, bp.arena, e) && r.feed.try_submit(r.card.dev(), 1u, bp.arena, e);
    }

    bool add_workspace_inputs(std::vector<PutSlice>& slices, TokActive& tok_active, std::string* e) {
        const auto add = [&](const char* name, uint64_t va) {
            if (va == 0ULL) return true;
            const auto it = in.find(name);
            if (it == in.end() || it->second.empty()) return refuse(e, std::string("before_layers missing input ") + name);
            slices.push_back(PutSlice{va, it->second.data(), it->second.size(), 0ULL});
            return true;
        };
        if (rope_positions != nullptr && rope_positions->size() == R_) {
            slices.push_back(PutSlice{ws.rope_pos_va, rope_positions->data(), rope_positions->size() * sizeof(int32_t), 0ULL});
        } else if (!add("step.positions", ws.rope_pos_va)) {
            return false;
        }
        if (ws.kv_pos_va != ws.rope_pos_va && !add("step.positions", ws.kv_pos_va)) return false;
        if (!add("step.row_slots", ws.row_slots_va) || !add("step.is_image", ws.is_image_va) || !add("step.ffn_pre", ws.pre_mix_va)) {
            return false;
        }
        auto& live = r.direct_decode_live;
        if (live.ep4_copy_slab.valid() && (live.ep4_copy_words.empty() || live.ep4_copy_depth != experts::holder_route_depth())) {
            fill_ep4_copy_words(r);
            slices.push_back(PutSlice{live.ep4_copy_slab.dev_va, live.ep4_copy_words.data(),
                                      live.ep4_copy_words.size() * sizeof(uint32_t), 0ULL});
        }
        if (!live.ep4_pp_on || live.ep4_pp_tok_active_va == 0ULL || !r.direct_decode.ep4_pingpong_active(bs.rows)) return true;
        static constexpr int32_t kNoOverflow = 0;
        for (uint32_t t = 0u; t < bs.rows && t < tok_active.size(); ++t) tok_active[t] = (t < l.at.size()) ? 1 : 0;
        slices.push_back(PutSlice{live.ep4_pp_tok_active_va, tok_active.data(), size_t(bs.rows) * sizeof(int32_t), 0ULL});
        if (live.ep4_pp_overflow_flag_va != 0ULL) {
            slices.push_back(PutSlice{live.ep4_pp_overflow_flag_va, &kNoOverflow, sizeof(kNoOverflow), 0ULL});
        }
        return true;
    }

    // The embedding into the workspace's streams, then the rows that hold a picture's values over it.
    bool embed(std::string* e) {
        const auto&                        spec = bp.driver.graph().spec();
        std::vector<std::vector<uint16_t>> payloads;
        std::vector<PutSlice>              slices;
        for (size_t j = 0u; j < l.at.size(); ++j) {
            const uint16_t* emb = rows[l.at[j]].embed;
            if (emb == nullptr) continue;
            payloads.push_back(Facts::picture_rows(emb, spec.hidden_size, spec.residual.hc_mult));
            const uint64_t row_bytes = uint64_t(spec.residual.hc_mult) * spec.hidden_size * sizeof(uint16_t);
            slices.push_back(PutSlice{ws.x_res_va + uint64_t(j) * row_bytes, payloads.back().data(),
                                      payloads.back().size() * sizeof(uint16_t), 0ULL});
        }
        const auto build = [this](Ops& ops, uint8_t& last_group, std::string* why) {
            if (!bidx.has_step_hc) return refuse(why, "before_layers: missing step.hc buffer");
            if (bidx.emb_ops.empty()) return refuse(why, "before_layers: no embedding_lookup ops found");
            for (const banz::OpDispatchRecord* op : bidx.emb_ops) {
                ::ge::TpcLaunchParams tp{};
                if (!bind_tpc_op(bp.driver, bufs, *op, tp, why)) return false;
                if (tp.tensors.size() < 3u) return refuse(why, "before_layers: embedding_lookup missing out tensor");
                const uint64_t planned = chain::tpc_tensor_va(tp.tensors[2]);
                set_tensor_va(tp.tensors[2], ws.x_res_va + ((planned >= bidx.step_hc_va) ? (planned - bidx.step_hc_va) : 0ULL));
                append_tpc_op(ops, last_group, std::move(tp));
            }
            return true;
        };
        if (!run(key(DirectHook::kEmbed, ws.x_res_va), async && slices.empty(), build, e)) return false;
        std::string why;
        return slices.empty() || r.card.put_batch(slices, why) || refuse(e, "before_layers vision put_batch: " + why);
    }

    // The late table rows, then one chain: the layer before's residual update and this layer's table projection and gate
    // into the streams. The rows go up on the host to card stream of their own, so nothing on the compute queue waits but
    // the projection.
    bool engram(uint32_t li, std::string* e) {
        const auto&  late = R::kFeed.late_layer;
        const size_t at   = li == late[0] ? 0u : 1u;
        if ((li == late[0] || li == late[1]) && r.feed.hook[at]) {
            auto fn = std::move(r.feed.hook[at]);
            r.feed.hook[at] = nullptr;
            if (!fn(bp.arena, e)) return false;
        }
        if (li == late[0] && !r.feed.try_submit(r.card.dev(), 1u, bp.arena, e)) return false;
        const bool    table = r.cfg->engram != nullptr;
        const bool    fp8   = table && r.dense_fp8.find(static_cast<int32_t>(li), Facts::kNames.table_up) != nullptr;
        const uint8_t flags = static_cast<uint8_t>((table ? 1u : 0u) | (fp8 ? 2u : 0u) | (steered ? kHookSteered : 0u));
        const auto    build = [&](Ops& ops, uint8_t& last_group, std::string* why) {
            ops.reserve(7u);
            return direct::hooks::append_layer_end(r.direct_decode, R_, ws.comm_rx_hbm_va, ops, last_group, why) &&
                   append_steer_ops(r, steered, li - 1u, R_, ops, last_group, why) &&
                   (!table || table_ops(li, fp8, ops, last_group, why));
        };
        return run(key(DirectHook::kEngram, ws.comm_rx_hbm_va, li, 0u, flags), async, build, e);
    }

    bool table_ops(uint32_t li, bool fp8, Ops& ops, uint8_t& last_group, std::string* e) {
        const auto it = bidx.engram_layers.find(li);
        if (it == bidx.engram_layers.end() || it->second.wkv_op == nullptr || it->second.gate_op == nullptr) return true;
        const banz::OpDispatchRecord& wkv = *it->second.wkv_op;
        if (fp8) {
            uint64_t a_va = 0ULL, c_va = 0ULL;
            if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(wkv, a_va, c_va, e) ||
                !append_dense_fp8_op(r, wkv, R_, a_va, c_va, 0ULL, 0ULL, ::ge::MmeMemorySpace::HBM, Facts::dual_mme(),
                                     /*skip_input_quant=*/false, ops, last_group, e)) {
                return false;
            }
        } else if (!append_mme_op(r.direct_decode_live.aux_bf16_tmpls, bufs, wkv, ops, last_group, e)) {
            return false;
        }
        ::ge::TpcLaunchParams tp{};
        if (!bind_tpc_op(bp.driver, bufs, *it->second.gate_op, tp, e)) return false;
        if (tp.tensors.size() < 5u) return refuse(e, "engram_gate: expected >= 5 tensors");
        set_tensor_va(tp.tensors[0], ws.x_res_va);
        set_tensor_va(tp.tensors[4], ws.x_res_va);
        append_tpc_op(ops, last_group, std::move(tp));
        return true;
    }

    // Key source compression and the key index in plan order between the two halves of the attention: the core's key index
    // of a chain step.
    bool key_source(uint32_t li, std::string* e) {
        for (size_t part = 0u; part < R::kFeed.late_layer.size(); ++part) {
            if (li < R::kFeed.late_layer[part] && !r.feed.try_submit(r.card.dev(), part, bp.arena, e)) return false;
        }
        static const KeySourceRecords kNone{};
        typename Facts::Parts                parts{r, bp, bufs, bs, R_, moved_positions};
        ChainIndex<R, typename Facts::Parts> hook{r, parts, index};
        return hook.run(li, li < bidx.kv_layers.size() ? bidx.kv_layers[li] : kNone, e) &&
               (!host_lists || Facts::stage_key_lists(r, bp, bs, li, row_slots, e));
    }

    // The hidden rows a drafter reads, ahead of each tapped layer: copied on the card, or through the host where the copy
    // kernel does not fit. Only on ranks with a sink.
    bool target_tap(uint32_t li, std::string* e) {
        const auto&    d     = r.direct_decode.dims();
        const uint32_t first = static_cast<uint32_t>(std::countr_zero(d.layers.tapped));
        const auto&    taps  = bp.driver.tap_buffers();
        if (li < first || !((r.rank == 0u && r.tap_sink) || r.behind_sink) || size_t(li - first) >= taps.size()) return true;
        const act::PlannedBuffer* pb = bp.driver.activation_plan().find(taps[li - first]);
        if (pb == nullptr) return refuse(e, "target_tap: missing tap buffer " + taps[li - first]);
        const uint64_t nbytes = std::min<uint64_t>(pb->bytes, uint64_t(R_) * d.hc_mult * d.hidden_size * sizeof(uint16_t));
        const uint64_t dst_va = bp.arena + pb->offset, src_va = ws.x_res_va;
        if (nbytes == 0ULL || dst_va == src_va) return true;
        ::ge::TpcLaunchParams tp{};
        if (card_copy_launch(r, bp, Facts::kRowWriteKernel, dst_va, src_va, nbytes, tp)) {
            const auto build = [&tp](Ops& ops, uint8_t& last_group, std::string*) {
                append_tpc_op(ops, last_group, std::move(tp));
                return true;
            };
            return run(key(DirectHook::kTargetTap, dst_va, li, static_cast<uint32_t>(nbytes)), async, build, e);
        }
        if (async && r.card.dev().has_async_chain() && !r.card.dev().wait_chain(e, 10000.0)) return false;
        return copy_through_host(r.card.dev(), r.tap_wb, dst_va, src_va, nbytes, e);
    }

    // One chain: the last layer's residual update, the final norm and this card's share of the head.
    bool after_layers(std::string* e) {
        const bool may_skip = lm_hint != nullptr && lm_hint->active && Facts::prunes_head();
        if (may_skip && lm_hint->runs.empty()) {
            const auto build = [this](Ops& ops, uint8_t& last_group, std::string* why) {
                return direct::hooks::append_layer_end(r.direct_decode, R_, ws.comm_rx_hbm_va, ops, last_group, why);
            };
            return run(key(DirectHook::kAfterSkipLm, ws.comm_rx_hbm_va), async, build, e);
        }
        const HookKey k      = key(DirectHook::kAfterFull, ws.comm_rx_hbm_va, 0u, 0u, steered ? kHookSteered : uint8_t(0u));
        bool          sliced = false;
        const auto    build  = [&](Ops& ops, uint8_t& last_group, std::string* why) {
            ops.reserve(5u);
            return direct::hooks::append_layer_end(r.direct_decode, R_, ws.comm_rx_hbm_va, ops, last_group, why) &&
                   append_steer_ops(r, steered, r.direct_decode.dims().num_layers - 1u, R_, ops, last_group, why) &&
                   head_ops(may_skip && R_ >= 64u, sliced, ops, last_group, why);
        };
        if (!may_skip || R_ < 64u) return run(k, async, build, e);
        // A head over some rows only: built anew each step, kept by key only when it stayed whole.
        Ops     ops;
        uint8_t last_group = 0xFFu;
        return build(ops, last_group, e) && launch_hook_chain(r.card.dev(), r.direct_decode_live.hook_chains, Facts::keeps_chains(),
                                                              r.rank, ops, async, e, sliced ? nullptr : &k);
    }

    bool head_ops(bool may_slice, bool& sliced, Ops& ops, uint8_t& last_group, std::string* e) {
        const banz::OpDispatchRecord *norm = bidx.final_norm_op, *head = bidx.lm_head_op;
        if (norm == nullptr || head == nullptr) return refuse(e, "after_layers: missing final_norm or lm_head_sram_shortlist");
        ::ge::TpcLaunchParams tp{};
        if (!bind_tpc_op(bp.driver, bufs, *norm, tp, e)) return false;
        if (tp.tensors.size() < 5u) return refuse(e, "final_norm: expected >= 5 tensors");
        // The trace binds the mix ahead of the last collapse to an arena buffer only the step executor writes. Direct decode
        // keeps that mix in its workspace, so both the streams and the mix come from there.
        set_tensor_va(tp.tensors[0], ws.x_res_va);
        set_tensor_va(tp.tensors[1], ws.pre_mix_va);
        append_tpc_op(ops, last_group, std::move(tp));
        uint64_t a_va = 0ULL, c_va = 0ULL;
        if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(*head, a_va, c_va, e)) return false;
        const uint64_t w_va = mme_weight_va(bufs, *head);
        if (a_va == 0ULL || w_va == 0ULL || c_va == 0ULL) return refuse(e, "lm_head: zero tensor VA");
        auto& kept = r.direct_decode_live.aux_bf16_tmpls;
        sliced = may_slice && append_head_slices(kept, head->mme_shape, R_, *lm_hint, a_va, w_va, c_va, ops, last_group);
        return sliced || append_mme_op(kept, bufs, *head, ops, last_group, e);
    }
};

}  // namespace banz::core::session
