// SPDX-License-Identifier: Apache-2.0
// A prefill sum in half the wire bytes: a launch's FP32 rows cast to a BF16 staging buffer, summed there by the caller,
// cast back. The cast is the two way kernel the caller names (BF16 rows, an id table, a zero table, FP32 rows; its
// first word says which way); its launches are prepared once a shape and address. No model: the rows' width and count
// are the caller's.
#pragma once

#include "banz/core/chain/launch_fields.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

struct SumCast {
    struct PrepKey {
        uint64_t fp32_va = 0ULL;
        uint64_t bf16_va = 0ULL;
        uint32_t hidden  = 0u;
        uint32_t rows    = 0u;
        uint8_t  to_bf16 = 0u;
        uint64_t epoch   = 0ULL;
        bool operator==(const PrepKey& o) const noexcept {
            return fp32_va == o.fp32_va && bf16_va == o.bf16_va && hidden == o.hidden && rows == o.rows &&
                   to_bf16 == o.to_bf16 && epoch == o.epoch;
        }
    };
    struct PrepKeyHash {
        size_t operator()(const PrepKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            const uint64_t vs[5] = {k.fp32_va, k.bf16_va,
                                    (static_cast<uint64_t>(k.hidden) << 32u) | static_cast<uint64_t>(k.rows),
                                    static_cast<uint64_t>(k.to_bf16), k.epoch};
            for (uint64_t v : vs) {
                h ^= v;
                h *= 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };

    ::ge::HbmAlloc                                                bf16_buf{};
    size_t                                                        bf16_cap_bytes = 0u;
    ::ge::HbmAlloc                                                id_zero_buf{};
    uint64_t                                                      id_va   = 0ULL;
    uint64_t                                                      zero_va = 0ULL;
    uint32_t                                                      id_rows = 0u;
    std::unordered_map<PrepKey, ::ge::PreparedLaunch, PrepKeyHash> launches;
    bool                                                          logged_active = false;

    template <class Dev>
    void clear_launches(Dev& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : launches) {
                if (kv.second.valid()) dev.free_prepared_launch(kv.second);
            }
        }
        launches.clear();
    }

    template <class Dev>
    void clear(Dev& dev) noexcept {
        clear_launches(dev);
        if (dev.is_open()) {
            if (bf16_buf.valid()) dev.free_hbm(bf16_buf);
            if (id_zero_buf.valid()) dev.free_hbm(id_zero_buf);
        }
        bf16_buf       = {};
        bf16_cap_bytes = 0u;
        id_zero_buf    = {};
        id_va          = 0ULL;
        zero_va        = 0ULL;
        id_rows        = 0u;
    }

    template <class C>
    bool ensure_buffers(C& card, size_t need_bf16_bytes, uint32_t rows, std::string* err) {
        auto& dev = card.dev();
        if (!dev.is_open() || dev.poisoned()) {
            if (err != nullptr) *err = "prefill_ar_bf16: card is not open or is poisoned";
            return false;
        }
        if (!bf16_buf.valid() || bf16_cap_bytes < need_bf16_bytes) {
            clear_launches(dev);
            if (bf16_buf.valid()) {
                dev.free_hbm(bf16_buf);
                bf16_buf       = {};
                bf16_cap_bytes = 0u;
            }
            const uint64_t alloc_b = std::max<uint64_t>((static_cast<uint64_t>(need_bf16_bytes) + 255ULL) & ~255ULL,
                                                        4096ULL);
            bf16_buf = dev.alloc_hbm(alloc_b, err);
            if (!bf16_buf.valid()) {
                if (err != nullptr && err->empty()) *err = "prefill_ar_bf16: HBM alloc failed for BF16 staging";
                return false;
            }
            bf16_cap_bytes = static_cast<size_t>(alloc_b);
        }
        if (!id_zero_buf.valid() || id_rows < rows) {
            clear_launches(dev);
            if (id_zero_buf.valid()) {
                dev.free_hbm(id_zero_buf);
                id_zero_buf = {};
                id_va       = 0ULL;
                zero_va     = 0ULL;
                id_rows     = 0u;
            }
            const uint64_t id_bytes   = (static_cast<uint64_t>(rows) * sizeof(int32_t) + 255ULL) & ~255ULL;
            const uint64_t zero_bytes = std::max<uint64_t>(id_bytes, 256ULL);
            const uint64_t total_b    = std::max<uint64_t>(id_bytes + zero_bytes, 4096ULL);
            id_zero_buf = dev.alloc_hbm(total_b, err);
            if (!id_zero_buf.valid()) {
                if (err != nullptr && err->empty()) *err = "prefill_ar_bf16: HBM alloc failed for cast tables";
                return false;
            }
            std::vector<uint8_t> host_tbl(static_cast<size_t>(total_b), 0u);
            auto*                ip = reinterpret_cast<int32_t*>(host_tbl.data());
            for (uint32_t i = 0u; i < rows; ++i) ip[i] = static_cast<int32_t>(i);
            std::string perr;
            if (!card.put(id_zero_buf.dev_va, host_tbl.data(), static_cast<size_t>(total_b), perr)) {
                dev.free_hbm(id_zero_buf);
                id_zero_buf = {};
                if (err != nullptr) *err = "prefill_ar_bf16: upload cast tables failed: " + perr;
                return false;
            }
            id_va   = id_zero_buf.dev_va;
            zero_va = id_zero_buf.dev_va + id_bytes;
            id_rows = rows;
        }
        return true;
    }

    template <class Dev, class Kernel>
    bool run_cast(Dev& dev, const Kernel& slot, uint64_t fp32_va, uint32_t hidden, uint32_t rows, bool to_bf16,
                  std::string* err) {
        const uint64_t epoch = dev.kernel_epoch();
        const PrepKey  key{fp32_va, bf16_buf.dev_va, hidden, rows, to_bf16 ? uint8_t(1u) : uint8_t(0u), epoch};
        auto           it = launches.find(key);
        if (it == launches.end() || !it->second.valid()) {
            const uint32_t c_tiles = hidden / 128u;
            ::ge::TpcLaunchParams params{};
            ::banz::core::chain::put_kernel(params, slot);
            ::banz::core::chain::put_grid(params, {c_tiles, rows, 1u}, {c_tiles,
                                                  std::max<uint32_t>(1u, (rows + 23u) / 24u), 1u});

            const auto y_t         = ::ge::make_tpc_tensor_2d(fp32_va, ::ge::kTpcDtFp32, hidden, rows, false);
            const auto bf_t        = ::ge::make_tpc_tensor_2d(bf16_buf.dev_va, ::ge::kTpcDtBf16, hidden, rows, false);
            const auto id_t        = ::ge::make_tpc_tensor_2d(id_va, ::ge::kTpcDtInt32, 1u, rows, false);
            const auto zero_i32_t  = ::ge::make_tpc_tensor_2d(zero_va, ::ge::kTpcDtInt32, 1u, rows, false);
            // 1x2 zeroed BF16 descriptor (last_dim=1, padding_value=0) so every (col, tok) reads exact +0.0.
            const auto zero_bf16_t = ::ge::make_tpc_tensor_2d(zero_va, ::ge::kTpcDtBf16, 1u, 2u, false);
            if (to_bf16) {
                params.tensors = {bf_t, id_t, zero_i32_t, y_t, zero_bf16_t, bf_t};
                params.srfs    = {1u, 1u};
            } else {
                params.tensors = {bf_t, id_t, zero_i32_t, y_t, zero_bf16_t, zero_bf16_t};
                params.srfs    = {0u, 1u};
            }
            if (launches.size() >= 128u) {
                clear_launches(dev);
                it = launches.end();
            }
            ::ge::PreparedLaunch pl{};
            std::string          perr;
            if (!dev.prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
                return dev.launch_tpc_sync(params, nullptr, err);
            }
            if (it != launches.end() && it->second.valid()) dev.free_prepared_launch(it->second);
            it = launches.insert_or_assign(key, std::move(pl)).first;
        }
        return dev.launch_prepared_sync(it->second, nullptr, err, it->second.code_hash);
    }
};

}  // namespace banz::core::session
