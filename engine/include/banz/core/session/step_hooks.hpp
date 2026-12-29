// SPDX-License-Identifier: Apache-2.0
#pragma once
// Parts a step hangs on the executor's hooks for that step alone: the head's sums over the wanted rows only, embeddings
// of the host put over a step's first rows. Each part keeps the hooks it finds and asks them first. No model: the
// records' names, the rows and the sizes are fields, the card is any type with the session card's calls.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/serve/picture_rows.hpp"
#include "banz/core/session/logits_rows.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

// The step's first part that changes the hooks keeps them as they were; the step's end puts them back.
inline void keep_hooks(const banz::LiveStepBuffers& bufs, banz::StepOpHooks& saved, bool& wrapped) {
    if (wrapped) return;
    saved   = bufs.op_hooks;
    wrapped = true;
}
inline void put_hooks_back(banz::LiveStepBuffers& bufs, banz::StepOpHooks& saved, bool wrapped) {
    if (wrapped) bufs.op_hooks = std::move(saved);
}

// The 32 bit values of a step input by name; not `there` without the input or when it is no whole number of them.
struct StepInts {
    const int32_t* at    = nullptr;
    size_t         n     = 0u;
    bool           there = false;
};
template <class Inputs>
inline StepInts step_ints(const Inputs& in, const char* name) {
    const auto it = in.find(name);
    if (it == in.end() || (it->second.size() % sizeof(int32_t)) != 0u) return {};
    return {reinterpret_cast<const int32_t*>(it->second.data()), it->second.size() / sizeof(int32_t), true};
}

// A step's rows in use: up to the last row with a position, at most `rows` (all of them when no positions are given).
inline uint32_t rows_in_use(StepInts positions, uint32_t rows) noexcept {
    if (!positions.there) return rows;
    size_t last = positions.n;
    while (last > 0u && positions.at[last - 1u] < 0) --last;
    return static_cast<uint32_t>(std::min<size_t>(last, rows));
}

// The epilogue of a step: the norm over the last hidden rows and the head's matrix op behind it, both on `layer`.
struct HeadSpec {
    int32_t     layer = -2;
    const char* norm  = "";
    const char* head  = "";
    bool is_head(const banz::OpDispatchRecord& rec) const { return rec.layer_idx == layer && rec.op_name == head; }
    bool is_norm(const banz::OpDispatchRecord& rec) const { return rec.layer_idx == layer && rec.op_name == norm; }
};

using HeadTemplates = std::unordered_map<SlimLmHeadKey, ::ge::MmeDescriptorTemplate, SlimLmHeadKeyHash>;

// No row wants logits: neither the norm nor the head runs. With `steered` the steer op led into the last layer's norm
// goes with it.
inline void skip_head(banz::LiveStepBuffers& bufs, const HeadSpec& spec, bool steered, banz::StepOpHooks& saved,
                      bool& wrapped) {
    keep_hooks(bufs, saved, wrapped);
    bufs.op_hooks.skip = [orig = bufs.op_hooks.skip, spec](const banz::OpDispatchRecord& rec) -> bool {
        return (orig && orig(rec)) || spec.is_head(rec) || spec.is_norm(rec);
    };
    if (!steered) return;
    bufs.op_hooks.lead_pred = [lead = bufs.op_hooks.lead_pred, skip = bufs.op_hooks.skip,
                               spec](const banz::OpDispatchRecord& rec) {
        return lead && lead(rec) && !(rec.layer_idx == spec.layer && skip(rec));
    };
}

namespace detail {

struct HeadSlice {
    uint32_t                           first_row = 0u;
    const ::ge::MmeDescriptorTemplate* tmpl      = nullptr;
};

inline uint64_t head_weight_va(const banz::LiveStepBuffers& bufs, const std::string& name) {
    if (const auto it = bufs.op_weight_vas.find(name); it != bufs.op_weight_vas.end() && it->second != 0ULL) return it->second;
    if (bufs.weights == nullptr) return 0ULL;
    const auto* t = bufs.weights->find(name);
    return t != nullptr && t->valid() ? t->addr : 0ULL;
}

// The head as planned: a whole BF16 to FP32 matrix op over every row, its rows on 128 byte lines.
inline bool head_can_slice(const ::ge::MmeShapeKey& s, uint32_t rows) {
    return s.m == rows && s.k > 0u && s.n > 0u && s.batch <= 1u && s.trans_a == 0u && s.trans_b == 1u &&
           s.dtype == ::ge::MmeDType::BF16 && s.out_dtype == ::ge::MmeDType::FP32 &&
           (uint64_t(s.k) * sizeof(uint16_t)) % 128u == 0u && (uint64_t(s.n) * sizeof(float)) % 128u == 0u;
}

// One descriptor a slice, built once a row count; empty when one does not build.
inline std::vector<HeadSlice> head_slices(const ::ge::MmeShapeKey& s, const LmHeadHint& hint, HeadTemplates& kept) {
    std::vector<HeadSlice> out;
    for (const SlimLmHeadSlice& sl : plan_slim_lm_head_slices(s.m, hint.runs)) {
        const SlimLmHeadKey key{sl.rows, s.k, s.n};
        auto                it = kept.find(key);
        if (it == kept.end()) {
            auto made = mme::build_template(mme::bf16_shape(sl.rows, s.k, s.n, ::ge::MmeDType::FP32), {}, nullptr);
            if (!made.has_value()) return {};
            it = kept.emplace(key, std::move(*made)).first;
        }
        out.push_back({sl.first_row, &it->second});
    }
    return out;
}

}  // namespace detail

// Only some rows want logits: the head runs over their slices, one matrix op each, in place of the whole one. The head
// stays whole when its shape or its slices do not fit.
template <class Dev>
inline void slice_head(Dev& dev, banz::LiveStepBuffers& bufs, const std::vector<banz::OpDispatchRecord>& ops, uint32_t rows,
                       const HeadSpec& spec, const LmHeadHint& hint, HeadTemplates& kept, banz::StepOpHooks& saved,
                       bool& wrapped) {
    const auto op = std::find_if(ops.rbegin(), ops.rend(), [&](const auto& rec) { return spec.is_head(rec); });
    if (op == ops.rend() || op->op_kind != banz::StepOpKind::MME || op->rmw_fused) return;
    const ::ge::MmeShapeKey& s    = op->mme_shape;
    const uint64_t           w_va = detail::head_weight_va(bufs, op->op_name);
    if (w_va == 0ULL || !detail::head_can_slice(s, rows)) return;
    std::vector<detail::HeadSlice> slices = detail::head_slices(s, hint, kept);
    if (slices.empty()) return;
    keep_hooks(bufs, saved, wrapped);
    const uint64_t a_row = uint64_t(s.k) * sizeof(uint16_t), c_row = uint64_t(s.n) * sizeof(float);
    auto orig_pred = bufs.op_hooks.replace_pred;
    bufs.op_hooks.replace_pred = [orig_pred, spec](const banz::OpDispatchRecord& rec) -> bool {
        return (orig_pred && orig_pred(rec)) || spec.is_head(rec);
    };
    bufs.op_hooks.replace_fn = [&dev, orig_pred, orig_fn = bufs.op_hooks.replace_fn, addrs = bufs.mme_addrs_cb, w_va, a_row,
                                c_row, spec, slices = std::move(slices)](const banz::OpDispatchRecord& rec,
                                                                         std::string* e) -> bool {
        if (orig_pred && orig_fn && orig_pred(rec)) return orig_fn(rec, e);
        if (!spec.is_head(rec)) {
            if (e != nullptr) *e = "slim_lm_head: unexpected op in replace_fn: " + rec.op_name;
            return false;
        }
        uint64_t a_va = 0ULL, c_va = 0ULL;
        if (!addrs(rec, a_va, c_va, e)) return false;
        if (a_va == 0ULL || c_va == 0ULL) {
            if (e != nullptr) *e = "slim_lm_head: zero tensor VA";
            return false;
        }
        for (const detail::HeadSlice& sl : slices) {
            if (!dev.launch_mme_sync(*sl.tmpl, a_va + sl.first_row * a_row, w_va, c_va + sl.first_row * c_row, nullptr, e)) {
                return false;
            }
        }
        return true;
    };
}

// The same head in a chain's op list: one matrix op a slice behind `last_group`. False: it stays whole, `ops` unchanged.
inline bool append_head_slices(MmeTemplates& kept, const ::ge::MmeShapeKey& s, uint32_t rows, const LmHeadHint& hint, uint64_t a_va,
                               uint64_t w_va, uint64_t c_va, std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group) {
    if (!detail::head_can_slice(s, rows)) return false;
    std::vector<::ge::ChainOpSpec> cut;
    uint8_t                        last = last_group;
    for (const SlimLmHeadSlice& sl : plan_slim_lm_head_slices(s.m, hint.runs)) {
        ::ge::MmeShapeKey key = s;
        key.m = sl.rows;
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupMme;
        op.wait_before  = wait_mode_after(last);
        op.signal_after = true;
        op.mme_tmpl     = kept_mme_template(kept, key, nullptr);
        op.mme_addr_a   = a_va + uint64_t(sl.first_row) * uint64_t(s.k) * sizeof(uint16_t);
        op.mme_addr_b   = w_va;
        op.mme_addr_c   = c_va + uint64_t(sl.first_row) * uint64_t(s.n) * sizeof(float);
        if (op.mme_tmpl == nullptr) return false;
        cut.push_back(std::move(op));
        last = ::ge::kScalGroupMme;
    }
    if (cut.empty()) return false;
    for (::ge::ChainOpSpec& op : cut) ops.push_back(std::move(op));
    last_group = last;
    return true;
}

// The launch of one planned kernel op as the step binds it; `part` names the caller in a refusal.
template <class Registry, class Bind>
inline bool bind_record(const Registry& registry, const Bind& bind, const banz::OpDispatchRecord& rec, const char* part,
                        ::ge::TpcLaunchParams& tp, std::string* e) {
    const ::ge::TpcKernelSlot* slot = registry.find(rec.tpc_kernel_name);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) {
        if (e != nullptr) *e = std::string(part) + ": missing loaded slot for " + rec.tpc_kernel_name;
        return false;
    }
    chain::put_kernel(tp, *slot);
    return bind(rec, tp, e);
}

// Rows of the step's first hidden state that come from the host (pictures), put there right after the record that
// writes that state last. `rows` is the caller's and lives as long as the step.
struct RowSplice {
    const char* after  = "";    // the prologue's last record that writes the state
    uint64_t    va     = 0ULL;  // the state on the card, [rows][copies][width] BF16
    uint32_t    width  = 0u;
    uint32_t    copies = 1u;
    const std::vector<std::pair<uint32_t, const uint16_t*>>* rows = nullptr;
    bool is_after(const banz::OpDispatchRecord& rec) const {
        return rec.layer_idx == -1 && rec.op_kind == banz::StepOpKind::TPC && rec.op_name == after;
    }
};

template <class Card>
inline bool put_rows(Card& card, const RowSplice& sp, std::string* e) {
    std::vector<std::vector<uint16_t>>          data;
    std::vector<typename Card::PutSlice>        slices;
    const uint64_t                              row_bytes = uint64_t(sp.copies) * sp.width * sizeof(uint16_t);
    data.reserve(sp.rows->size());
    slices.reserve(sp.rows->size());
    for (const auto& [row, src] : *sp.rows) {
        if (src == nullptr) continue;
        data.push_back(serve::repeated_rows(src, 1u, sp.width, sp.copies));
        slices.push_back({sp.va + uint64_t(row) * row_bytes, data.back().data(), row_bytes, 0ULL});
    }
    std::string why;
    if (slices.empty() || card.put_batch(slices, why)) return true;
    if (e != nullptr) *e = "row splice put_batch: " + why;
    return false;
}

template <class Card, class Registry>
inline void splice_rows(Card& card, const Registry& registry, banz::LiveStepBuffers& bufs, const RowSplice& sp,
                        banz::StepOpHooks& saved, bool& wrapped) {
    keep_hooks(bufs, saved, wrapped);
    auto orig_pred = std::move(bufs.op_hooks.replace_pred);
    auto orig_fn   = std::move(bufs.op_hooks.replace_fn);
    bufs.op_hooks.replace_pred = [orig_pred, sp](const banz::OpDispatchRecord& rec) -> bool {
        return (orig_pred && orig_pred(rec)) || sp.is_after(rec);
    };
    bufs.op_hooks.replace_fn = [&card, &registry, orig_pred, orig_fn, bind = &bufs.tpc_params_cb, sp](
                                   const banz::OpDispatchRecord& rec, std::string* e) -> bool {
        if (orig_pred && orig_fn && orig_pred(rec)) return orig_fn(rec, e);
        if (!sp.is_after(rec)) return false;
        ::ge::TpcLaunchParams tp{};
        return bind_record(registry, *bind, rec, "row splice", tp, e) && card.dev().launch_tpc_sync(tp, nullptr, e) &&
               put_rows(card, sp, e);
    };
}

}  // namespace banz::core::session
