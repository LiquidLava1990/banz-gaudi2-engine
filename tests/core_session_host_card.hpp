// SPDX-License-Identifier: Apache-2.0
#pragma once
// A made up card for the tests of banz/core/session whose addresses are the host's own: copies land at once, the mean
// kernel (2 streams of 8 values) runs on the host from the tensors it is launched with.
#include "banz/core/sampling/fast_logits.hpp"
#include "banz/core/session/tap_stage.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace banz::core {
inline const LogitsReadSwitches& logits_read_switches() noexcept {
    static constexpr LogitsReadSwitches kNames{"TOY_PIPE", "TOY_CHUNK", "TOY_THREADS"};
    return kNames;
}
}  // namespace banz::core

namespace hosttoy {

constexpr uint32_t kStreams = 2u, kHidden = 8u;

inline uint64_t va_of(const void* p) { return reinterpret_cast<uint64_t>(p); }
inline uint8_t* at(uint64_t va) { return reinterpret_cast<uint8_t*>(va); }

// Every address is the host's own. The mean kernel runs where it is launched, from the tensors it was given.
struct Dev {
    bool     maps = true, async = true;
    uint32_t launches = 0u, chains = 0u, pdma = 0u;
    int      fail_launch = -1;  // the launch that fails
    std::vector<std::unique_ptr<std::vector<uint8_t>>> held;
    std::vector<uint8_t> scratch = std::vector<uint8_t>(16384u);

    bool     is_open() const { return true; }
    bool     poisoned() const { return false; }
    bool     has_async_chain() const { return async; }
    void*    scratch_host_ptr() { return scratch.data(); }
    uint64_t scratch_dev_va() const { return va_of(scratch.data()); }
    uint64_t scratch_bytes() const { return scratch.size(); }
    uint64_t map_host(void* p, uint64_t, std::string* why) { return maps ? va_of(p) : (*why = "toy", 0u); }
    void     unmap_host(uint64_t) {}
    ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string*) {
        held.push_back(std::make_unique<std::vector<uint8_t>>(bytes, uint8_t(0xEE)));
        ge::HbmAlloc a;
        a.dev_va = va_of(held.back()->data()), a.bytes = bytes;
        return a;
    }
    void free_hbm(ge::HbmAlloc& a) { a = {}; }
    static bool copy(uint64_t dst, uint64_t src, uint64_t n) { return (std::memmove(at(dst), at(src), n), true); }
    bool memcpy_d2h(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) { return copy(dst, src, n); }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) { return copy(dst, src, n); }
    template <class Dir>
    bool submit_pdma_async(Dir, uint64_t dst, uint64_t src, uint64_t n, uint64_t* cg, std::string*) {
        return (*cg = ++pdma, copy(dst, src, n));
    }
    template <class Dir>
    bool wait_pdma_cg(Dir, uint64_t, double, std::string*) { return true; }
    bool wait_chain(std::string*, double) { return true; }
    std::optional<ge::SramWindow> query_sram_window() const { return ge::SramWindow{0x7000u, 4096u}; }
    bool launch_tpc_sync(const ge::TpcLaunchParams& p, std::nullptr_t, std::string* err) {
        if (int(launches++) == fail_launch) return (*err = "toy launch", false);
        const auto  va = [&](size_t i) { return uint64_t(p.tensors[i].base_addr_high) << 32u | p.tensors[i].base_addr_low; };
        const auto* src = reinterpret_cast<const uint16_t*>(at(va(0)));
        const auto* w   = reinterpret_cast<const float*>(at(va(1)));
        auto*       dst = reinterpret_cast<uint16_t*>(at(va(2)));
        for (uint32_t j = 0; j < p.tensors[0].dim_2_size; ++j) {
            for (uint32_t c = 0; c < kHidden; ++c) {
                float sum = 0.0f;
                for (uint32_t s = 0; s < kStreams; ++s) {
                    sum += banz::core::scalar::bf16_to_f32(src[(size_t(j) * kStreams + s) * kHidden + c]) * w[j + s];
                }
                dst[size_t(j) * p.tensors[2].dim_1_stride + c] = banz::core::scalar::f32_to_bf16_rne(sum);
            }
        }
        return true;
    }
    bool launch_temp_chain_async(const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions&,
                                 std::string* err, double) {
        ++chains;
        for (const auto& op : ops) {
            if (!launch_tpc_sync(op.tpc, nullptr, err)) return false;
        }
        return true;
    }
};

struct Kernel {
    ge::HbmAlloc text_alloc{};
    uint64_t     code_hash = 7u;
    bool         small_vlm = false;
    bool     valid() const { return text_alloc.valid(); }
    uint64_t dev_va() const { return text_alloc.dev_va; }
};
inline bool load_roce_kernel_file(Dev& dev, const std::string&, const char* file, Kernel& out, std::string& err) {
    out.text_alloc = dev.alloc_hbm(64u, &err);
    return std::string(file) == "toy_mean.o";
}

struct Card {
    Dev      d;
    uint32_t batches = 0u;
    Dev& dev() { return d; }
    uint64_t alloc(uint64_t bytes, std::string& err) { return d.alloc_hbm(bytes, &err).dev_va; }
    bool     put(uint64_t va, const void* src, uint64_t n, std::string&) { return (std::memcpy(at(va), src, n), true); }
    bool     get(uint64_t va, void* dst, uint64_t n, std::string&) { return (std::memcpy(dst, at(va), n), true); }
    template <class Slice>
    bool put_batch(const std::vector<Slice>& slices, std::string& err) {
        ++batches;
        for (const Slice& s : slices) (void)put(s.dst_va, s.src, s.bytes, err);
        return true;
    }
};

struct Slot {
    bool     loaded = false;
    uint64_t hbm_va = 0u, code_hash = 0u, fnv1a_hash = 3u;
    struct {
        bool small_vlm = false;
    } image;
};
struct Registry {
    Slot  mean;
    Slot* find(const char*) { return &mean; }
};

struct Workers {  // the shape the row scans ask for; every test runs without one
    bool share0_on_caller() const noexcept { return true; }
    template <class Job>
    void run(uint32_t n, uint32_t, const Job& job) {
        for (uint32_t i = n; i-- > 0u;) job(i, i, i + 1u);
    }
};

}  // namespace hosttoy
