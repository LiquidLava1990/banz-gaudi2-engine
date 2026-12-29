// SPDX-License-Identifier: Apache-2.0
#pragma once
// A card's second copies in the expert loop (BANZ_CORE_HOLDER_LIST, holder_copies.hpp): they lie behind the layers' own
// records from the weight load on (guest_records.hpp), so nothing is moved here; each layer's launches of its copies are
// built from their addresses and the rows the scale table keeps for them. Without a copy list nothing here runs.

#include "banz/core/experts/guest_records.hpp"
#include "banz/core/experts/holder_copies.hpp"
#include "banz/core/experts/layer_plan.hpp"
#include "banz/core/experts/unpack_params.hpp"

namespace banz::core::experts {

// Ready-to-launch TPC unpack + SRAM bank + FP8 column-scale descriptors for one replicated expert
// hosted on this rank (`dst_local_slot = n_local + replica_ordinal`), including pre-remapped
// Quad-SRAM slots so replicas hit the exact same zero-patch hot path as primary local experts.
struct EplbLayerReplicaSlot {
    uint32_t                            expert_id      = 0u;
    uint32_t                            dst_local_slot = 0u;
    std::vector<::ge::TpcLaunchParams>  w1_expands;
    std::vector<::ge::TpcLaunchParams>  w3_expands;
    std::vector<::ge::TpcLaunchParams>  w2_expands;
    bool                                has_up_slot1   = false;
    bool                                has_dn_base    = false;
    bool                                has_dn_quad    = false;
    std::vector<::ge::TpcLaunchParams>  w1_expands_slot1;
    std::vector<::ge::TpcLaunchParams>  w3_expands_slot1;
    bool                                has_w13_dual       = false;
    bool                                has_w13_dual_slot1 = false;
    ::ge::TpcLaunchParams               w13_dual_slot0{};
    ::ge::TpcLaunchParams               w13_dual_slot1{};
    std::array<std::vector<::ge::TpcLaunchParams>, 4> w2_expands_slot;
    uint64_t                            up_w1_bank_va  = 0ULL;
    uint64_t                            up_w3_bank_va  = 0ULL;
    uint64_t                            dn_w2_bank_va  = 0ULL;
    uint64_t                            up_c_scale_va  = 0ULL;
    uint64_t                            w2_c_scale_va  = 0ULL;
    CompactMoeLayerPlan::PairUnpackSrc  up_pair_src{};
    CompactMoeLayerPlan::PairUnpackSrc  dn_pair_src{};
};

// A layer's rows of the FP8 scale table, own experts and copies in one (`[n_local + n_rep]`): both go into ONE 24-TPC
// batched rescale launch.
struct EplbLayerMergedScales {
    uint64_t up_scale_va     = 0ULL;
    uint64_t w2_scale_va     = 0ULL;
    uint32_t up_stride_elems = 0u;
    uint32_t dn_stride_elems = 0u;
    uint32_t total_slots     = 0u;
    bool     valid           = false;
};

// One card's copies.
class EplbReplicaBank {
public:
    static void set_tpc_tensor_va(::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
        bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
    }

    bool is_registered() const noexcept { return registered_; }

    // This card's copies for the start line.
    std::string holder_line() const {
        if (!guests_) return "";
        const uint32_t n = guests_->holders->copies_on(rank_);
        return "copies behind the layers' own records: " + holder_start_text(*guests_->holders) + "; card " +
               std::to_string(rank_) + " " + std::to_string(n) + " copies, " +
               hot_budget::gib(n * geom_.expert_replica_bytes());
    }

    const EplbLayerMergedScales* merged_scales_for(int32_t lid, uint64_t plan_gen) const noexcept {
        if (lid < 0 || static_cast<size_t>(lid) >= merged_scales_.size() || merged_scale_gen_ != plan_gen) {
            return nullptr;
        }
        const EplbLayerMergedScales& ms = merged_scales_[static_cast<size_t>(lid)];
        return ms.valid ? &ms : nullptr;
    }

    void clear() noexcept {
        guests_.reset();
        registered_       = false;
        rank_             = 0u;
        scales_at_        = 0ULL;
        merged_scale_gen_ = 0ULL;
        merged_scales_.fill(EplbLayerMergedScales{});
        clear_slot_cache();
    }

    void clear_slot_cache() noexcept {
        slot_cache_gen_   = 0ULL;
        slot_cache_pi_    = nullptr;
        slot_cache_epoch_ = 0ULL;
        layer_slots_.clear();
        layer_slots_lut_.fill(nullptr);
    }

    // Takes card `rank`'s copies into the loop and gives `router` their plan, the same on every card. `swz`: the experts'
    // weights lie swizzled; `scales`: the table that keeps their rows (null: the loop runs without it).
    void install(const EplbGeometry& geom, uint32_t rank, std::shared_ptr<const GuestRecords> guests, bool swz,
                 const ExpertScaleTable* scales, EplbRouter& router) {
        if (!guests || !geom.valid() || geom.world <= 1u || rank >= geom.world) return;
        const uint64_t scales_at = scales != nullptr ? scales->scale_base_va : 0ULL;
        if (registered_ && guests_ == guests && swz_ == swz && scales_at_ == scales_at) return;
        auto plan = std::make_shared<EplbReplicaPlan>(eplb_plan_from_holders(*guests->holders, geom));
        if (!plan->active) return;
        clear();
        geom_       = geom;
        rank_       = rank;
        swz_        = swz;
        scales_at_  = scales_at;
        guests_     = std::move(guests);
        registered_ = true;
        if (scales != nullptr) note_scale_rows(*scales, plan->generation);
        plan->holders = guests_->holders;
        router.install_plan(std::move(plan));
    }

    // Lazily builds and returns ready-to-launch replica descriptors for `(pi, lid)` on `rank`.
    // Returns nullptr (fail-closed to baseline routing) if any replica slot cannot be bound cleanly.
    const std::vector<EplbLayerReplicaSlot>* layer_slots_for(const CompactMoePlanIndex& pi,
                                                             int32_t lid,
                                                             uint32_t rank,
                                                             const ExpertScaleTable& fp8_scales,
                                                             const EplbReplicaPlan& plan) {
        if (!plan.active || lid < 0 || !plan.has_layer_replicas(static_cast<uint32_t>(lid))) {
            return nullptr;
        }
        if (slot_cache_gen_ != plan.generation || slot_cache_pi_ != &pi || slot_cache_epoch_ != pi.epoch) {
            clear_slot_cache();
            slot_cache_gen_   = plan.generation;
            slot_cache_pi_    = &pi;
            slot_cache_epoch_ = pi.epoch;
        }
        if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
            if (const auto* cached = layer_slots_lut_[static_cast<size_t>(lid)]) {
                return cached;
            }
        }
        const auto it = layer_slots_.find(lid);
        if (it != layer_slots_.end()) {
            if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
                layer_slots_lut_[static_cast<size_t>(lid)] = &it->second;
            }
            return &it->second;
        }

        const uint32_t ulid    = static_cast<uint32_t>(lid);
        const uint32_t n_rep   = plan.replicas_on_rank(ulid, rank);
        const auto lp_it       = pi.layers.find(lid);
        if (lp_it == pi.layers.end()) return nullptr;
        const CompactMoeLayerPlan& lp = lp_it->second;

        std::vector<EplbLayerReplicaSlot> slots(n_rep);
        if (n_rep == 0u) {
            auto [ins, _] = layer_slots_.emplace(lid, std::move(slots));
            if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
                layer_slots_lut_[static_cast<size_t>(lid)] = &ins->second;
            }
            return &ins->second;
        }
        if (lp.up_bank_vas.size() < 2u || lp.down_bank_vas.empty() ||
            lp.up_bank_vas[0] == 0ULL || lp.up_bank_vas[1] == 0ULL || lp.down_bank_vas[0] == 0ULL) {
            return nullptr;
        }

        const std::vector<ExpertRecordVas> none;
        const std::vector<ExpertRecordVas>& records = guests_ ? guests_->of(lid) : none;
        std::vector<uint8_t> populated(n_rep, 0u);
        for (const EplbCopyOp& op : plan.copies) {
            if (op.layer_idx != ulid || op.dst_rank != rank) continue;
            if (op.dst_local_slot < lp.n_local) return nullptr;
            const uint32_t ord = op.dst_local_slot - lp.n_local;
            if (ord >= n_rep || ord >= records.size()) return nullptr;
            const ExpertRecordVas& v = records[ord];

            EplbLayerReplicaSlot rs{};
            rs.expert_id      = op.expert_id;
            rs.dst_local_slot = op.dst_local_slot;
            rs.up_w1_bank_va  = lp.up_bank_vas[0];
            rs.up_w3_bank_va  = lp.up_bank_vas[1];
            rs.dn_w2_bank_va  = lp.down_bank_vas[0];

            if (pi.use_fp8) {
                const uint32_t at = op.dst_local_slot;
                if (!fp8_scales.has_layer(lid) || at >= fp8_scales.rows() || fp8_scales.unpack_va == 0ULL) return nullptr;
                const uint64_t w1_code = fp8_scales.w1_code_va(lid, at), w3_code = fp8_scales.w3_code_va(lid, at);
                const uint64_t w2_code = fp8_scales.w2_code_va(lid, at);
                rs.up_c_scale_va = fp8_scales.up_scale_va(lid, at);
                rs.w2_c_scale_va = fp8_scales.w2_scale_va(lid, at);
                rs.w1_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    v.w1_weight_va, v.w1_scale_va, rs.up_w1_bank_va,
                    w1_code, rs.up_c_scale_va, lp.hidden, lp.inter, swz_));
                rs.w3_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    v.w3_weight_va, v.w3_scale_va, rs.up_w3_bank_va,
                    w3_code, rs.up_c_scale_va + uint64_t(lp.inter) * sizeof(float),
                    lp.hidden, lp.inter, swz_));
                rs.w2_expands.push_back(make_fp8_unpack_sram_params(
                    fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                    v.w2_weight_va, v.w2_scale_va, rs.dn_w2_bank_va,
                    w2_code, rs.w2_c_scale_va, lp.inter, lp.hidden, swz_));
                if (swz_) {
                    rs.w13_dual_slot0 = make_fp8_unpack_sram_dual_w13_params(
                        fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm,
                        v.w1_weight_va, v.w1_scale_va, rs.up_w1_bank_va, w1_code, rs.up_c_scale_va,
                        v.w3_weight_va, v.w3_scale_va, rs.up_w3_bank_va, w3_code,
                        lp.hidden, lp.inter);
                    rs.has_w13_dual = true;
                    const uint64_t w_stride  = uint64_t(lp.hidden / 2u) * uint64_t(lp.inter);
                    const uint64_t sc_stride = uint64_t(lp.hidden / 32u) * uint64_t(lp.inter);
                    if (v.w3_weight_va == v.w1_weight_va + w_stride &&
                        v.w3_scale_va == v.w1_scale_va + sc_stride &&
                        w3_code == w1_code + uint64_t(lp.inter)) {
                        rs.up_pair_src = CompactMoeLayerPlan::PairUnpackSrc{
                            v.w1_weight_va, v.w1_scale_va, w1_code, rs.up_c_scale_va, true};
                    }
                }
                if (swz_) {
                    rs.dn_pair_src = CompactMoeLayerPlan::PairUnpackSrc{
                        v.w2_weight_va, v.w2_scale_va, w2_code, rs.w2_c_scale_va, true};
                }
            } else {
                if (lp.up_expands.size() < 2u || lp.down_expands.empty() ||
                    lp.up_expands[0].size() != 1u || lp.up_expands[1].size() != 1u ||
                    lp.down_expands[0].size() != 1u ||
                    lp.up_expands[0][0].tensors.size() < 3u || lp.up_expands[1][0].tensors.size() < 3u ||
                    lp.down_expands[0][0].tensors.size() < 3u) {
                    return nullptr;
                }
                ::ge::TpcLaunchParams p_w1 = lp.up_expands[0][0];
                set_tpc_tensor_va(p_w1.tensors[0], v.w1_weight_va);
                set_tpc_tensor_va(p_w1.tensors[1], v.w1_scale_va);
                set_tpc_tensor_va(p_w1.tensors[2], rs.up_w1_bank_va);
                rs.w1_expands.push_back(std::move(p_w1));

                ::ge::TpcLaunchParams p_w3 = lp.up_expands[1][0];
                set_tpc_tensor_va(p_w3.tensors[0], v.w3_weight_va);
                set_tpc_tensor_va(p_w3.tensors[1], v.w3_scale_va);
                set_tpc_tensor_va(p_w3.tensors[2], rs.up_w3_bank_va);
                rs.w3_expands.push_back(std::move(p_w3));

                ::ge::TpcLaunchParams p_w2 = lp.down_expands[0][0];
                set_tpc_tensor_va(p_w2.tensors[0], v.w2_weight_va);
                set_tpc_tensor_va(p_w2.tensors[1], v.w2_scale_va);
                set_tpc_tensor_va(p_w2.tensors[2], rs.dn_w2_bank_va);
                rs.w2_expands.push_back(std::move(p_w2));
            }

            // Pre-remap Quad-SRAM expand descriptors for replicas (zero per-layer VA patching).
            auto remap_vec = [](const std::vector<::ge::TpcLaunchParams>& src,
                                uint64_t orig_va, uint64_t dst_va) -> std::vector<::ge::TpcLaunchParams> {
                std::vector<::ge::TpcLaunchParams> out = src;
                if (dst_va != 0ULL && orig_va != 0ULL && dst_va != orig_va) {
                    for (auto& p : out) {
                        for (::ge::BlockTpcTensor& bt : p.tensors) {
                            if (tpc_tensor_va(bt) == orig_va) set_tpc_tensor_va(bt, dst_va);
                        }
                    }
                }
                return out;
            };
            if (lp.has_up_slot1 && lp.up_quad_tile_bytes != 0ULL) {
                rs.w1_expands_slot1 = remap_vec(rs.w1_expands, rs.up_w1_bank_va,
                                                lp.up_bank_vas[0] + lp.up_quad_tile_bytes);
                rs.w3_expands_slot1 = remap_vec(rs.w3_expands, rs.up_w3_bank_va,
                                                lp.up_bank_vas[1] + lp.up_quad_tile_bytes);
                rs.has_up_slot1     = true;
                if (rs.has_w13_dual && rs.w13_dual_slot0.tensors.size() == 9u) {
                    rs.w13_dual_slot1 = rs.w13_dual_slot0;
                    set_tpc_tensor_va(rs.w13_dual_slot1.tensors[2], lp.up_bank_vas[0] + lp.up_quad_tile_bytes);
                    set_tpc_tensor_va(rs.w13_dual_slot1.tensors[7], lp.up_bank_vas[1] + lp.up_quad_tile_bytes);
                    rs.has_w13_dual_slot1 = true;
                }
            }
            if (lp.has_dn_base_slots && lp.down_bank_vas.size() >= 2u &&
                lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL) {
                const uint64_t db0 = lp.down_bank_vas[0];
                const uint64_t db1 = lp.down_bank_vas[1];
                rs.w2_expands_slot[0] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db0);
                rs.w2_expands_slot[1] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db1);
                rs.has_dn_base        = true;
                if (lp.has_dn_quad_slots && lp.dn_quad_tile_bytes != 0ULL) {
                    rs.w2_expands_slot[2] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db0 + lp.dn_quad_tile_bytes);
                    rs.w2_expands_slot[3] = remap_vec(rs.w2_expands, rs.dn_w2_bank_va, db1 + lp.dn_quad_tile_bytes);
                    rs.has_dn_quad        = true;
                }
            }

            slots[ord]     = std::move(rs);
            populated[ord] = 1u;
        }
        for (uint8_t ok : populated) {
            if (ok == 0u) return nullptr;
        }
        auto [ins, _] = layer_slots_.emplace(lid, std::move(slots));
        if (static_cast<size_t>(lid) < layer_slots_lut_.size()) {
            layer_slots_lut_[static_cast<size_t>(lid)] = &ins->second;
        }
        return &ins->second;
    }

private:
    // Each layer's rows of `t` as the batched rescale reads them; none where the table has no rows for its copies.
    void note_scale_rows(const ExpertScaleTable& t, uint64_t generation) noexcept {
        merged_scale_gen_ = generation;
        for (size_t l = 0u; l < merged_scales_.size() && l < guests_->layers.size(); ++l) {
            const auto     lid   = static_cast<int32_t>(l);
            const uint32_t slots = geom_.n_local + static_cast<uint32_t>(guests_->layers[l].size());
            if (slots == geom_.n_local || !t.has_layer(lid) || slots > t.rows()) continue;
            merged_scales_[l] = {t.up_scale_va(lid, 0u), t.w2_scale_va(lid, 0u),
                                 static_cast<uint32_t>(t.up_scale_stride / sizeof(float)),
                                 static_cast<uint32_t>(t.dn_scale_stride / sizeof(float)), slots, true};
        }
    }

    std::shared_ptr<const GuestRecords>                               guests_;
    EplbGeometry                                                      geom_{};
    bool                                                              swz_              = false;
    uint64_t                                                          scales_at_        = 0ULL;
    uint64_t                                                          merged_scale_gen_ = 0ULL;
    std::array<EplbLayerMergedScales, 128>                            merged_scales_{};
    bool                                                              registered_            = false;
    uint32_t                                                          rank_                  = 0u;
    uint64_t                                                          slot_cache_gen_        = 0ULL;
    const CompactMoePlanIndex*                                        slot_cache_pi_         = nullptr;
    uint64_t                                                          slot_cache_epoch_      = 0ULL;
    std::unordered_map<int32_t, std::vector<EplbLayerReplicaSlot>>    layer_slots_;
    std::array<const std::vector<EplbLayerReplicaSlot>*, 128>         layer_slots_lut_{};
};

} // namespace banz::core::experts
