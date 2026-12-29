// SPDX-License-Identifier: Apache-2.0
#pragma once
// A step whose rotary positions are not its write positions (branches of a draft tree): the kernels that turn a
// position into a rotation read a second buffer, every other kernel keeps the step's own positions. The kernels, the
// tensor each reads the positions from and the chain keys are fields. Without second positions nothing here runs.
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The rank's buffer of the second positions; it grows by whole 4 KiB pages.
struct PositionRows {
    ::ge::HbmAlloc buf{};
    uint32_t       cap = 0u;

    template <class Dev>
    void clear(Dev& dev) {
        if (!buf.valid()) return;
        dev.free_hbm(buf);
        buf = {};
        cap = 0u;
    }
    template <class Dev>
    bool reserve(Dev& dev, uint32_t rows, std::string& err) {
        if (buf.valid() && cap >= rows) return true;
        clear(dev);
        const uint64_t bytes = std::max<uint64_t>((uint64_t(rows) * 4ULL + 4095ULL) & ~4095ULL, 4096ULL);
        buf = dev.alloc_hbm(bytes, &err);
        if (!buf.valid()) {
            if (err.empty()) err = "rope_positions: HBM alloc failed";
            return false;
        }
        cap = static_cast<uint32_t>(bytes / sizeof(int32_t));
        return true;
    }
};

struct RedirectSpec {
    struct Kernel {
        const char* name   = "";
        uint32_t    tensor = 0u;  // the tensor it reads the positions from
    };
    std::array<Kernel, 2u> kernels{};  // the first is also run by itself, as a planned op of its own
    uint64_t               key_within = 0ULL, key_alone = 0ULL;  // mixed into a changed chain's key
};

// Points the named kernels' position tensor from the step's positions to the second ones.
struct Redirect {
    struct Kernel {
        uint64_t va     = 0ULL;  // 0: not loaded
        uint32_t tensor = 0u;
    };
    std::array<Kernel, 2u> kernels{};
    const char*            alone   = "";
    uint64_t               from_va = 0ULL, to_va = 0ULL;

    bool any() const noexcept { return kernels[0].va != 0ULL || kernels[1].va != 0ULL; }
    bool is_alone(const banz::OpDispatchRecord& rec) const {
        return rec.op_kind == banz::StepOpKind::TPC && rec.tpc_kernel_name == alone;
    }
    bool patch(::ge::TpcLaunchParams& tp) const {
        for (const Kernel& k : kernels) {
            if (k.va == 0ULL || tp.kernel_text_hbm_va != k.va || tp.tensors.size() <= k.tensor) continue;
            if (chain::tpc_tensor_va(tp.tensors[k.tensor]) != from_va) continue;
            set_tensor_va(tp.tensors[k.tensor], to_va);
            return true;
        }
        return false;
    }
};

template <class Registry>
inline Redirect redirect_of(const Registry& registry, const RedirectSpec& spec, uint64_t from_va, uint64_t to_va) {
    Redirect out;
    out.alone   = spec.kernels[0].name;
    out.from_va = from_va;
    out.to_va   = to_va;
    for (size_t i = 0u; i < spec.kernels.size(); ++i) {
        const ::ge::TpcKernelSlot* slot = registry.find(spec.kernels[i].name);
        out.kernels[i] = {slot != nullptr && slot->loaded ? slot->hbm_va : 0ULL, spec.kernels[i].tensor};
    }
    return out;
}

namespace detail {

inline constexpr uint64_t kKeyPrime = 1099511628211ULL;

// Chains on: a hook that builds a record's ops keeps doing so and its new ops are patched; the lone kernel is built here.
template <class Registry>
inline void redirect_in_chains(const Registry& registry, banz::LiveStepBuffers& bufs, const Redirect& rd,
                               const RedirectSpec& spec) {
    auto pred = std::move(bufs.op_hooks.expand_pred);
    auto fn   = std::move(bufs.op_hooks.expand_fn);
    bufs.op_hooks.expand_pred = [pred, rd](const banz::OpDispatchRecord& rec) -> bool {
        return (pred && pred(rec)) || rd.is_alone(rec);
    };
    bufs.op_hooks.expand_fn = [pred, fn, &registry, bind = &bufs.tpc_params_cb, rd, spec](
                                  const banz::OpDispatchRecord& rec, uint8_t prev_group,
                                  std::vector<::ge::MmeDescriptorTemplate>& owned, std::vector<::ge::ChainOpSpec>& ops,
                                  uint64_t& key, uint8_t& last_group, std::string* e) -> bool {
        if (pred && fn && pred(rec)) {
            const size_t before = ops.size();
            if (!fn(rec, prev_group, owned, ops, key, last_group, e)) return false;
            bool patched = false;
            for (size_t k = before; k < ops.size(); ++k) {
                if (ops[k].engine_group == ::ge::kScalGroupTpc && rd.patch(ops[k].tpc)) patched = true;
            }
            if (patched) key = (key ^ rd.to_va ^ spec.key_within) * kKeyPrime;
            return true;
        }
        if (!rd.is_alone(rec)) {
            if (e != nullptr) *e = "rope_positions: unexpected op in expand_fn: " + rec.op_name;
            return false;
        }
        ::ge::ChainOpSpec op{};
        if (!bind_record(registry, *bind, rec, "rope_positions", op.tpc, e)) return false;
        (void)rd.patch(op.tpc);
        op.engine_group = ::ge::kScalGroupTpc;
        op.wait_before  = wait_mode_after(prev_group);
        op.signal_after = true;
        ops.push_back(std::move(op));
        last_group = ::ge::kScalGroupTpc;
        key = (key ^ rd.to_va ^ static_cast<uint64_t>(rec.dispatch_idx) ^ spec.key_alone) * kKeyPrime;
        return true;
    };
}

// Chains off: the lone kernel is launched by itself.
template <class Dev, class Registry>
inline void redirect_alone(Dev& dev, const Registry& registry, banz::LiveStepBuffers& bufs, const Redirect& rd) {
    auto pred = std::move(bufs.op_hooks.replace_pred);
    auto fn   = std::move(bufs.op_hooks.replace_fn);
    bufs.op_hooks.replace_pred = [pred, rd](const banz::OpDispatchRecord& rec) -> bool {
        return (pred && pred(rec)) || rd.is_alone(rec);
    };
    bufs.op_hooks.replace_fn = [&dev, pred, fn, &registry, bind = &bufs.tpc_params_cb, rd](
                                   const banz::OpDispatchRecord& rec, std::string* e) -> bool {
        if (pred && fn && pred(rec)) return fn(rec, e);
        if (!rd.is_alone(rec)) return false;
        ::ge::TpcLaunchParams tp{};
        if (!bind_record(registry, *bind, rec, "rope_positions", tp, e)) return false;
        (void)rd.patch(tp);
        return dev.launch_tpc_sync(tp, nullptr, e);
    };
}

}  // namespace detail

// Puts `rows` second positions on the card and hangs the redirect on the step; `from_va` is where the step's own
// positions lie. False with a reason when the buffer or the copy fails; the caller then puts the hooks back.
template <class Card, class Registry>
inline bool redirect_positions(Card& card, const Registry& registry, banz::LiveStepBuffers& bufs, const RedirectSpec& spec,
                               PositionRows& kept, const std::vector<int32_t>& rows, uint64_t from_va,
                               banz::StepOpHooks& saved, bool& wrapped, std::string& err) {
    auto& dev = card.dev();
    if (!kept.reserve(dev, static_cast<uint32_t>(rows.size()), err)) return false;
    if (!card.put(kept.buf.dev_va, rows.data(), rows.size() * sizeof(int32_t), err)) return false;
    const Redirect rd = redirect_of(registry, spec, from_va, kept.buf.dev_va);
    if (!rd.any()) return true;
    keep_hooks(bufs, saved, wrapped);
    if (!bufs.tpc_params_cb) return true;
    if (dev.has_qman_chain_sync()) {
        detail::redirect_in_chains(registry, bufs, rd, spec);
    } else {
        detail::redirect_alone(dev, registry, bufs, rd);
    }
    return true;
}

}  // namespace banz::core::session
