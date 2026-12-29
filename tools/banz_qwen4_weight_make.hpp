// The Qwen4 tables the shared planner places but cannot make from pack bytes alone (Op::Computed, banz/load/image_plan.hpp):
// the rotary table and the FP8 mixer pairs in the layouts their kernels read.
#pragma once

#include "banz/load/image_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace banz::qwen4 {

using load::ToFp8;
using load::widen_bf16;

// The rotary table: row p holds cos(p f_i) twice, then sin(p f_i) twice, for the 32 frequencies f_i of the rotary half.
// Makes bytes [from, from + bytes); keeps nothing, so any range on any thread.
inline bool make_rope_table(const load::Block& b, uint64_t from, uint64_t bytes, uint8_t* out, std::string* err) {
    if (b.recipe != "rope_cos_sin") {
        if (err != nullptr) *err = "block " + b.name + ": the Qwen4 loader makes no " + b.recipe;
        return false;
    }
    constexpr uint64_t kRow = 128u * sizeof(float);
    double             freq[32];
    for (int i = 0; i < 32; ++i) freq[i] = 1.0 / std::pow(10000000.0, double(2 * i) / 64.0);
    float row[128];
    for (uint64_t p = from / kRow; p * kRow < from + bytes; ++p) {
        for (int i = 0; i < 32; ++i) {
            const double ang = double(p) * freq[i];
            row[i] = row[32 + i] = float(std::cos(ang));
            row[64 + i] = row[96 + i] = float(std::sin(ang));
        }
        const uint64_t lo = std::max(from, p * kRow), hi = std::min(from + bytes, (p + 1u) * kRow);
        std::memcpy(out + (lo - from), reinterpret_cast<const uint8_t*>(row) + (lo - p * kRow), hi - lo);
    }
    return true;
}

// The FP8 mixer pairs (region pair_fp8): one scale per 128 rows of the stored table; the down mixer [256, 8192] stored
// row first, card order [8192, 256]; the up mixer [8192, 256] as [32 groups of 64 channels][256][64 channels x 4 streams].
class MixerFp8 {
public:
    MixerFp8(const load::PackFiles& files, ToFp8 to_fp8) : files_(files), to_fp8_(to_fp8) {}

    // load::ComputedFn: makes a block when its first range is asked for and serves the rest from it.
    bool operator()(const load::Block& b, uint64_t from, uint64_t bytes, uint8_t* out, std::string* err) {
        if ((held_ != &b && !make(b, err)) || from + bytes > made_.size()) return false;
        held_ = &b;
        std::memcpy(out, made_.data() + from, bytes);
        return true;
    }

private:
    static constexpr uint32_t kGroup = 128u, kLow = 256u, kWide = 8192u, kHidden = 2048u;

    static float group_scale(const uint16_t* v, size_t n) {
        float amax = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float a = std::fabs(widen_bf16(v[i]));
            if (a > amax) amax = a;
        }
        return std::max(amax / 240.0f, 1e-12f);
    }

    // Where the value at stored row n, column k goes.
    static size_t place(bool down, uint32_t n, uint32_t k) {
        if (down) return size_t(k) * kLow + n;
        const uint32_t stream = n / kHidden, ch = n % kHidden;
        return (size_t(ch / 64u) * kLow + k) * 256u + 4u * (ch % 64u) + stream;
    }

    bool make(const load::Block& b, std::string* err) {
        held_            = nullptr;
        const bool down  = b.recipe.starts_with("pair_down_fp8"), scales = b.recipe.ends_with("_scale");
        const bool known = down || b.recipe.starts_with("pair_up_fp8");
        const uint32_t rows = down ? kLow : kWide, cols = down ? kWide : kLow;
        const auto*    v = b.srcs.empty() ? nullptr : files_.at(b.srcs[0].file, b.srcs[0].offset, b.srcs[0].bytes);
        if (!known || v == nullptr || b.srcs[0].bytes != uint64_t(rows) * cols * 2u) {
            if (err != nullptr) *err = "block " + b.name + ": not a BF16 mixer table for " + b.recipe;
            return false;
        }
        made_.assign(b.bytes, 0u);
        const auto* bf = reinterpret_cast<const uint16_t*>(v);
        for (uint32_t g = 0; g < rows / kGroup; ++g) {
            const float sc = group_scale(bf + size_t(g) * kGroup * cols, size_t(kGroup) * cols), inv = 1.0f / sc;
            if (scales) {
                std::memcpy(made_.data() + size_t(g) * 4u, &sc, 4u);
                continue;
            }
            for (uint32_t n = g * kGroup; n < (g + 1u) * kGroup; ++n) {
                for (uint32_t k = 0; k < cols; ++k) made_[place(down, n, k)] = to_fp8_(widen_bf16(bf[size_t(n) * cols + k]) * inv);
            }
        }
        return true;
    }

    const load::PackFiles& files_;
    ToFp8                  to_fp8_;
    const load::Block*     held_ = nullptr;
    std::vector<uint8_t>   made_;
};

} // namespace banz::qwen4
