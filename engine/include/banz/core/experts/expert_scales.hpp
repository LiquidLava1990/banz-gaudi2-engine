// SPDX-License-Identifier: Apache-2.0
#pragma once
// The column scales of a rank's gated experts for FP8 matrix jobs, any model: a code (U8, for the unpack) and a scale
// (FP32, for the rescale behind the job) for every column of every local expert's w1, w3 (up) and w2 (down), built once
// on the card by the unpack kernel's mode 0 from the weights' block scales.
// w1's and w3's scales lie next to each other, [2 * inter] an expert, so that one launch rescales both up jobs.
// The model picks the unpack and the row quant kernel (ensure_table's `load_kernels`). Header only, no switch.
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/op_chains.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/experts/unpack_params.hpp"
#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace banz::core::experts {

struct ExpertScaleTable {
    struct LayerScaleSource {
        int32_t               layer_idx = -1;
        std::vector<uint64_t> up_scale_vas; // [2 * rows]: w1 then w3 per expert
        std::vector<uint64_t> dn_scale_vas; // [rows]: w2 per expert; rows past the own experts are guests, 0 = none
    };

    const char* who;       // names the table in its errors
    const char* log_name;  // and in its log line

    KernelText unpack_kernel{};
    bool       unpack_borrowed  = false;
    uint64_t   unpack_va        = 0ULL;
    uint64_t   unpack_hash      = 0ULL;
    bool       unpack_small_vlm = false;

    KernelText row_kernel{};
    bool       row_borrowed     = false;
    uint64_t   row_va           = 0ULL;
    uint64_t   row_hash         = 0ULL;
    bool       row_small_vlm    = false;

    bool       kernels_tried    = false;
    bool       kernels_ready    = false;

    ::ge::HbmAlloc scale_alloc{};
    uint64_t       epoch             = 0ULL;
    uint32_t       n_local           = 0u;
    uint32_t       guest_rows        = 0u;   // rows a layer behind the own experts' (second copies, record n_local + k)
    uint32_t       hidden            = 0u;
    uint32_t       inter             = 0u;
    uint32_t       num_layers        = 0u;
    bool           ready             = false;
    bool           attempted         = false;

    uint64_t       code_base_va      = 0ULL;
    uint64_t       scale_base_va     = 0ULL;
    uint64_t       w_up_code_stride  = 0ULL; // inter: w3's codes follow w1's with no gap (`cc13` is U8 [2 * inter, E])
    uint32_t       w2_k_blocks       = 0u;   // inter / 32 scale blocks along K of `w2`
    uint64_t       w_dn_code_stride  = 0ULL; // align_up_256(hidden)
    uint64_t       layer_code_bytes  = 0ULL;
    uint64_t       up_scale_stride   = 0ULL; // align_up_256(2 * inter * 4)
    uint64_t       dn_scale_stride   = 0ULL; // align_up_256(hidden * 4)
    uint64_t       layer_scale_bytes = 0ULL;
    uint64_t       total_code_bytes  = 0ULL;
    uint64_t       total_scale_bytes = 0ULL;

    std::array<int32_t, 128> layer_slot{};

    ExpertScaleTable(const char* names, const char* log) : who(names), log_name(log) { layer_slot.fill(-1); }

    // Experts a layer has rows for: the own ones, then the guests'.
    uint32_t rows() const noexcept { return n_local + guest_rows; }

    bool has_layer(int32_t lid) const noexcept {
        return ready && lid >= 0 && static_cast<size_t>(lid) < layer_slot.size() &&
               layer_slot[static_cast<size_t>(lid)] >= 0;
    }

    uint64_t w1_code_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        return code_base_va + slot * layer_code_bytes + uint64_t(l) * 2ULL * w_up_code_stride;
    }

    uint64_t w3_code_va(int32_t lid, uint32_t l) const noexcept {
        return w1_code_va(lid, l) + w_up_code_stride;
    }

    uint64_t w2_code_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        const uint64_t up_block = uint64_t(rows()) * 2ULL * w_up_code_stride;
        return code_base_va + slot * layer_code_bytes + up_block + uint64_t(l) * w_dn_code_stride;
    }

    // Contiguous `[2 * inter]` FP32 scales: `[0..inter)` = w1, `[inter..2*inter)` = w3.
    uint64_t up_scale_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        return scale_base_va + slot * layer_scale_bytes + uint64_t(l) * up_scale_stride;
    }

    uint64_t w1_scale_va(int32_t lid, uint32_t l) const noexcept {
        return up_scale_va(lid, l);
    }

    uint64_t w3_scale_va(int32_t lid, uint32_t l) const noexcept {
        return up_scale_va(lid, l) + uint64_t(inter) * sizeof(float);
    }

    uint64_t w2_scale_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        const uint64_t up_block = uint64_t(rows()) * up_scale_stride;
        return scale_base_va + slot * layer_scale_bytes + up_block + uint64_t(l) * dn_scale_stride;
    }

    // The table's strides and sizes for `in_n_local` experts a layer of [in_inter, in_hidden] (no device touched).
    void set_geometry(uint32_t in_n_local, uint32_t in_hidden, uint32_t in_inter, uint32_t in_num_layers,
                      uint32_t in_guest_rows = 0u) noexcept {
        n_local          = in_n_local;
        guest_rows       = in_guest_rows;
        hidden           = in_hidden;
        inter            = in_inter;
        num_layers       = in_num_layers;
        // One expert's codes are w1 then w3, `inter` each with no pad: the chains read them as one dense
        // U8 [2 * inter, E] tensor. (An intermediate of n x 256 gave the same stride when it was rounded up.)
        w_up_code_stride = inter;
        w2_k_blocks      = inter / 32u;
        w_dn_code_stride = scalar::align_up_256(hidden);
        layer_code_bytes = scalar::align_up_256(
            uint64_t(rows()) * (2ULL * w_up_code_stride + w_dn_code_stride));

        up_scale_stride   = scalar::align_up_256(uint64_t(2u * inter) * sizeof(float));
        dn_scale_stride   = scalar::align_up_256(uint64_t(hidden) * sizeof(float));
        layer_scale_bytes = scalar::align_up_256(
            uint64_t(rows()) * (up_scale_stride + dn_scale_stride));

        total_code_bytes  = scalar::align_up_256(uint64_t(num_layers) * layer_code_bytes);
        total_scale_bytes = scalar::align_up_256(uint64_t(num_layers) * layer_scale_bytes);
    }

    void free_table(::ge::DirectScalCard& dev) noexcept {
        if (scale_alloc.valid() && dev.is_open()) dev.free_hbm(scale_alloc);
        scale_alloc       = ::ge::HbmAlloc{};
        code_base_va      = 0ULL;
        scale_base_va     = 0ULL;
        total_code_bytes  = 0ULL;
        total_scale_bytes = 0ULL;
        num_layers        = 0u;
        ready             = false;
        layer_slot.fill(-1);
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        free_table(dev);
        if (dev.is_open()) {
            if (!unpack_borrowed && unpack_kernel.text_alloc.valid()) dev.free_hbm(unpack_kernel.text_alloc);
            if (!row_borrowed && row_kernel.text_alloc.valid()) dev.free_hbm(row_kernel.text_alloc);
        }
        unpack_kernel = KernelText{};
        row_kernel    = KernelText{};
        unpack_va     = 0ULL;
        row_va        = 0ULL;
        kernels_tried = false;
        kernels_ready = false;
        attempted     = false;
        epoch         = 0ULL;
    }

    // Builds the table of `sources` unless it stands. A failed try is not repeated before the card's kernels change.
    // `load_kernels(err)` loads the two kernels.
    template <class LoadKernels>
    bool ensure_table(::ge::DirectScalCard& dev, uint32_t in_n_local, uint32_t in_hidden, uint32_t in_inter,
                      const std::vector<LayerScaleSource>& sources, uint32_t rank, const LoadKernels& load_kernels,
                      std::string* err) {
        const uint64_t now = dev.kernel_epoch();
        if (epoch == now && covers(in_n_local, in_hidden, in_inter, sources)) return true;
        if (attempted && epoch == now && !ready) return false;
        free_table(dev);
        attempted = true;
        epoch     = now;
        if (sources.empty() || in_n_local == 0u || in_hidden == 0u || (in_hidden % 256u) != 0u || !fp8_chan_k_ok(in_inter)) {
            return part_ops::fail_text(err, std::string(who) + ": invalid expert dimensions (hidden must be n x 256, the "
                                                               "intermediate n x 256 or n x 256 + 64)");
        }
        if (!load_kernels(err)) return false;
        set_geometry(in_n_local, in_hidden, in_inter, static_cast<uint32_t>(sources.size()), guests_of(sources, in_n_local));
        const auto t0 = std::chrono::steady_clock::now();
        if (!place(dev, sources, err) || !fill(dev, sources, err)) {
            free_table(dev);
            return false;
        }
        ready = true;
        if (rank == 0u) log_built(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }

private:
    static constexpr size_t kMaxChunkOps = 128u;

    static uint32_t guests_of(const std::vector<LayerScaleSource>& sources, uint32_t own) noexcept {
        const size_t n = sources.empty() ? 0u : sources.front().dn_scale_vas.size();
        return n > own ? static_cast<uint32_t>(n - own) : 0u;
    }

    bool covers(uint32_t in_n_local, uint32_t in_hidden, uint32_t in_inter,
                const std::vector<LayerScaleSource>& sources) const noexcept {
        return ready && n_local == in_n_local && guest_rows == guests_of(sources, in_n_local) && hidden == in_hidden && inter == in_inter && !sources.empty() &&
               std::all_of(sources.begin(), sources.end(), [this](const LayerScaleSource& s) { return has_layer(s.layer_idx); });
    }

    // The table's memory and each layer's place in it.
    bool place(::ge::DirectScalCard& dev, const std::vector<LayerScaleSource>& sources, std::string* err) {
        scale_alloc = dev.alloc_hbm(scalar::align_up_256(total_code_bytes + total_scale_bytes), err);
        if (!scale_alloc.valid()) return false;
        code_base_va  = scale_alloc.dev_va;
        scale_base_va = scale_alloc.dev_va + total_code_bytes;
        for (size_t i = 0u; i < sources.size(); ++i) {
            const LayerScaleSource& s   = sources[i];
            const auto              lid = static_cast<size_t>(s.layer_idx);
            if (s.layer_idx < 0 || lid >= layer_slot.size() || s.up_scale_vas.size() != size_t(2u * rows()) ||
                s.dn_scale_vas.size() != size_t(rows())) {
                return part_ops::fail_text(err, std::string(who) + ": invalid layer scale source metadata");
            }
            layer_slot[lid] = static_cast<int32_t>(i);
        }
        return true;
    }

    // Three launches an expert, in chains of independent launches.
    bool fill(::ge::DirectScalCard& dev, const std::vector<LayerScaleSource>& sources, std::string* err) const {
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(kMaxChunkOps);
        const auto add = [&](uint64_t block_scales, uint64_t code_va, uint64_t scale_va, uint32_t k, uint32_t n) {
            ::ge::ChainOpSpec op{};
            op.engine_group = ::ge::kScalGroupTpc;
            op.wait_before  = ::ge::ChainBarrierMode::kNone;
            if (!ops.empty()) op.flags = static_cast<uint8_t>(op.flags | ::ge::kChainOpSameGroupAsPrev);
            op.tpc = make_fp8_chan_scale_params(unpack_va, unpack_hash, unpack_small_vlm, block_scales, code_va, scale_va, k, n);
            ops.push_back(std::move(op));
            return ops.size() < kMaxChunkOps || flush(dev, ops, err);
        };
        for (const LayerScaleSource& s : sources) {
            const int32_t lid = s.layer_idx;
            for (uint32_t l = 0u; l < rows(); ++l) {
                if (l >= n_local && s.dn_scale_vas[l] == 0ULL) continue;  // a layer with fewer guests than the most
                if (!add(s.up_scale_vas[2u * l], w1_code_va(lid, l), w1_scale_va(lid, l), hidden, inter) ||
                    !add(s.up_scale_vas[2u * l + 1u], w3_code_va(lid, l), w3_scale_va(lid, l), hidden, inter) ||
                    !add(s.dn_scale_vas[l], w2_code_va(lid, l), w2_scale_va(lid, l), inter, hidden)) {
                    return false;
                }
            }
        }
        return flush(dev, ops, err);
    }

    // Runs the launches gathered so far as one chain, or one by one when the chain does not go.
    bool flush(::ge::DirectScalCard& dev, std::vector<::ge::ChainOpSpec>& ops, std::string* err) const {
        if (ops.empty()) return true;
        if (dev.has_qman_chain_sync()) {
            std::string why;
            if (dev.launch_temp_chain_sync(ops, chain::op_chain_options(/*mme_b2b=*/false), &why, 10000.0)) {
                ops.clear();
                return true;
            }
            if (dev.poisoned()) return part_ops::fail_text(err, std::string(who) + ": Mode 0 chain poisoned device: " + why);
        }
        for (const ::ge::ChainOpSpec& op : ops) {
            if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
        }
        ops.clear();
        return true;
    }

    void log_built(double ms) const {
        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
        std::fprintf(stderr,
                     "[INFO] %s: PoT per-channel scale table ready "
                     "(layers=%u, local_e=%u%s, H=%u, I=%u, c_code=%.2f MiB, c_scale=%.2f MiB, "
                     "total=%.2f MiB, init=%.1f ms)\n",
                     log_name, num_layers, n_local, guest_rows > 0u ? ("+" + std::to_string(guest_rows)).c_str() : "", hidden, inter, mib(total_code_bytes), mib(total_scale_bytes),
                     mib(scalar::align_up_256(total_code_bytes + total_scale_bytes)), ms);
    }
};

}  // namespace banz::core::experts
