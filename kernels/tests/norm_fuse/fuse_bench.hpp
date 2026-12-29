// The bench of the launch fusion check (test_norm_fuse.cpp): a chain of launches over one memory, run box by box as 24
// TPCs share it, its cycles (the slowest member of every launch), and the compare against the chain and the reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>

#include "../sim_ab.hpp"

namespace fuse {

constexpr uint32_t kMembers = 24u;
using Values = std::vector<uint16_t>;

inline float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline Values normal(std::mt19937& g, size_t n, float mean, float sd) {
    Values v(n);
    for (auto& x : v) x = simab::to_bf16(std::normal_distribution<float>(mean, sd)(g));
    return v;
}

// Rows of `width`: row 1 is tiny (about 1e-4), so a wrong epsilon shows; row 2 is all zeros and must stay finite.
inline Values rows_of(std::mt19937& g, uint32_t width, uint32_t rows, float sd) {
    Values v = normal(g, size_t(width) * rows, 0.0f, sd);
    for (size_t i = width; i < v.size() && i < 3u * size_t(width); ++i) {
        v[i] = i < 2u * size_t(width) ? simab::to_bf16(from_bf16(v[i]) * 1e-4f) : uint16_t(0);
    }
    return v;
}

struct Step {
    std::string             kernel;
    tsim::Launch            launch;
    std::array<uint32_t, 2> box{1u, 1u};
};

struct Chain {
    simab::Bench      b;
    std::vector<Step> steps;
    std::vector<int>  compared;  // regions both chains leave the same bytes in, in the same order
};

// Runs every box of a launch; returns the cycles of its slowest member (box i goes to member i modulo 24).
inline uint64_t run_step(const tsim::Api& api, const std::string& dir, simab::Bench& b, const Step& s) {
    const auto text = tsim::elf_text(dir + "/" + s.kernel + ".o");
    b.mem.text      = &text;
    const auto&           grid = s.launch.grid;
    std::vector<uint64_t> member(kMembers, 0u);
    uint32_t              at = 0u;
    for (uint32_t z = 0u; z < grid[2]; ++z) {
        for (uint32_t y = 0u; y < grid[1]; y += s.box[1]) {
            for (uint32_t x = 0u; x < grid[0]; x += s.box[0]) {
                const std::array<int, 5> size{int(std::min(s.box[0], grid[0] - x)), int(std::min(s.box[1], grid[1] - y)), 1, 1, 1};
                member[at++ % kMembers] += tsim::run_box(api, b.mem, text, s.launch, {int(x), int(y), int(z), 0, 0}, size, nullptr);
            }
        }
    }
    b.mem.text = nullptr;
    return *std::max_element(member.begin(), member.end());
}

inline std::string run_chain(const tsim::Api& api, const std::string& dir, Chain& c) {
    std::string out;
    for (const Step& s : c.steps) out += (out.empty() ? "" : "+") + std::to_string(run_step(api, dir, c.b, s));
    return out;
}

// Bytes that differ between the compared regions of the two chains.
inline size_t differing(const Chain& a, const Chain& b) {
    size_t n = a.compared.size() == b.compared.size() ? 0u : 1u;
    for (size_t i = 0u; i < std::min(a.compared.size(), b.compared.size()); ++i) {
        const auto& ra = a.b.mem.regions[size_t(a.compared[i])];
        const auto& rb = b.b.mem.regions[size_t(b.compared[i])];
        if (ra.bytes != rb.bytes) return size_t(-1);
        for (size_t at = 0u; at < ra.bytes; ++at) n += ra.data()[at] != rb.data()[at] ? 1u : 0u;
    }
    return n;
}

inline Values values_of(const Chain& c, int region) {
    const auto& r = c.b.mem.regions[size_t(region)];
    Values      v(r.bytes / 2u);
    std::memcpy(v.data(), r.data(), v.size() * 2u);
    return v;
}

inline double step_at(double v) { return std::exp2(std::floor(std::log2(std::max(std::fabs(v), 1e-37))) - 7.0); }

// One BF16 step off the FP64 value, and for a sum one more at the size of its `term` that was rounded before (0: none).
inline bool near(uint16_t got, double want, double term) {
    const double w = from_bf16(simab::to_bf16(float(want)));
    return std::fabs(from_bf16(got) - w) <= step_at(w) + (term != 0.0 ? step_at(term) : 0.0);
}

inline double inverse_rms(const uint16_t* row, uint32_t width, double eps) {
    double sum = 0.0;
    for (uint32_t i = 0u; i < width; ++i) sum += double(from_bf16(row[i])) * from_bf16(row[i]);
    return 1.0 / std::sqrt(sum / width + eps);
}

inline double rounded(double v) { return from_bf16(simab::to_bf16(float(v))); }

}  // namespace fuse
