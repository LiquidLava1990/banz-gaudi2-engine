// One launch of a kernel as the engine cuts it into boxes, and the count of what is wrong in its outputs: every value of
// the boxes that ran is claimed and compared with plain_ref.hpp; every byte nobody claimed must be as it was before.
#pragma once

#include <array>
#include <cstdlib>
#include <functional>
#include <random>

#include "plain_ref.hpp"

namespace plain {

constexpr uint32_t kCores = 24u;
inline uint32_t    ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline uint32_t    bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

using Grid = std::array<uint32_t, 3>;

class Rig {
  public:
    // `kernels`: one object, or several with commas between them (a chain; use() picks the next launch's).
    Rig(const tsim::Api& api, const std::string& kernels) : api_(api) {
        for (size_t at = 0; at != std::string::npos && at <= kernels.size();) {
            const size_t end = kernels.find(',', at);
            texts_.push_back(tsim::elf_text(kernels.substr(at, end == std::string::npos ? end : end - at)));
            at = end == std::string::npos ? end : end + 1u;
        }
    }
    void use(size_t kernel) { kernel_ = kernel; }

    template <typename T> int in(const std::vector<T>& v) { return simab::add_vec(b_, v, false); }
    template <typename T> int io(const std::vector<T>& v) { return simab::add_vec(b_, v, true); }
    int out(size_t bytes) { return simab::add_out(b_, bytes); }

    // Runs the grid in boxes, one a core; more than `most` boxes: that many, first and last among them. A chain calls it
    // once a launch, every region added before the first.
    void run(std::vector<tsim::Tensor> tensors, std::vector<uint32_t> srfs, Grid grid, Grid box, uint32_t most) {
        b_.launch.tensors = std::move(tensors);
        b_.launch.srfs    = std::move(srfs);
        grid_             = grid;
        for (size_t r = before_.size(); r < b_.mem.regions.size(); ++r) {
            before_.push_back(b_.mem.regions[r].raw), claimed_.emplace_back(before_.back().size(), 0);
        }
        std::vector<Grid> all;
        for (uint32_t k = 0; k < grid[2]; k += box[2])
            for (uint32_t j = 0; j < grid[1]; j += box[1])
                for (uint32_t i = 0; i < grid[0]; i += box[0]) all.push_back({i, j, k});
        const size_t n = std::min<size_t>(all.size(), most);
        b_.mem.text    = &texts_.at(kernel_);
        for (size_t t = 0; t < n; ++t) run_box(all[n == 1u ? 0u : t * (all.size() - 1u) / (n - 1u)], box);
        b_.mem.text = nullptr;
    }

    // Whether a box that ran owns this grid point.
    bool ran(uint32_t i, uint32_t j = 0u, uint32_t k = 0u) const {
        for (const auto& b : done_) {  // of any launch
            if (i >= b[0] && i < b[3] && j >= b[1] && j < b[4] && k >= b[2] && k < b[5]) return true;
        }
        return false;
    }

    template <typename T> const T* claim(int region, size_t first, size_t count) {
        auto& c = claimed_[size_t(region)];
        std::fill_n(c.begin() + std::ptrdiff_t(tsim::Region::kGuard + first * sizeof(T)), count * sizeof(T), uint8_t(1));
        return reinterpret_cast<const T*>(b_.mem.regions[size_t(region)].data()) + first;
    }
    template <typename T> Row row(int region, size_t first, size_t count) {
        const T* p = claim<T>(region, first, count);
        return Row(p, p + count);
    }

    void check(bool ok, const char* what, size_t row, size_t col, double got, double want) {
        ++values_;
        if (ok) return;
        if (wrong_++ < 4u) std::printf("    %s row %zu col %zu: got %.9g want %.9g\n", what, row, col, got, want);
    }
    void take(const char* what, size_t row, size_t col, uint16_t got, const Spread& want) {
        check(want.takes(got), what, row, col, from_bf16(got), from_bf16(want.mid));
    }

    // Prints the case line; true when nothing is wrong, nothing unclaimed moved and no access left its region.
    bool verdict(const std::string& name, uint32_t seed) {
        size_t stray = 0;
        for (size_t r = 0; r < before_.size(); ++r) {
            const auto& now = b_.mem.regions[r].raw;
            for (size_t i = 0; i < now.size(); ++i) stray += claimed_[r][i] == 0u && now[i] != before_[r][i] ? 1u : 0u;
        }
        const bool ok = simab::clean(b_) && wrong_ == 0u && stray == 0u && values_ > 0u;
        std::printf("case %s seed %u values %zu wrong %zu stray %zu boxes %zu %s\n", name.c_str(), seed, values_, wrong_, stray,
                    done_.size(), ok ? "EQUAL" : "DIFF");
        return ok;
    }

  private:
    void run_box(const Grid& at, const Grid& box) {
        std::array<int, 5> off{0, 0, 0, 0, 0}, size{1, 1, 1, 1, 1};
        std::array<uint32_t, 6> own{};
        for (size_t d = 0; d < 3u; ++d) {
            const uint32_t end = std::min(at[d] + box[d], grid_[d]);
            off[d]  = int(at[d]);
            size[d] = int(end - at[d]);
            own[d]  = at[d], own[d + 3u] = end;
        }
        tsim::run_box(api_, b_.mem, texts_.at(kernel_), b_.launch, off, size, nullptr);
        done_.push_back(own);
    }

    const tsim::Api&                     api_;
    std::vector<std::vector<uint8_t>>    texts_;
    size_t                               kernel_ = 0;
    simab::Bench                         b_;
    Grid                                 grid_{};
    std::vector<std::array<uint32_t, 6>> done_;
    std::vector<std::vector<uint8_t>>    before_, claimed_;
    size_t                               values_ = 0, wrong_ = 0;
};

// The codes and the scale of one row against the values they stand for. `lanes`: where value k of a 256 tile is stored.
inline void check_codes(Rig& rig, size_t r, const uint8_t* code, float scale, const Row& x, bool k_permuted = false) {
    const double want = row_amax(x) / 240.0;
    rig.check(near(scale, want, 4.0 * kStep), "row scale", r, 0, scale, want);
    for (size_t k = 0; k < x.size(); ++k) {
        const size_t j = k % 256u, at = k_permuted ? k - j + (j < 128u ? 2u * j : 2u * (j - 128u) + 1u) : k;
        rig.check(code_ok(code[at], finite(x[k]), scale), "code", r, k, f8_value(code[at]) * scale, finite(x[k]));
    }
}

struct Case {
    std::string                         name;
    std::function<void(Rig&, uint32_t)> run;  // builds and runs the launch, checks its outputs
};

inline Row random_row(std::mt19937& g, size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    Row                             v(n);
    for (uint16_t& x : v) x = simab::to_bf16(d(g));
    return v;
}
inline std::vector<float> uniform(std::mt19937& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) x = std::uniform_real_distribution<float>(lo, hi)(g);
    return v;
}
// Rows of mixed size: row 1 mod 5 tiny, 2 mod 5 all zero, 3 mod 5 one value far above the others.
inline Row mixed_rows(std::mt19937& g, size_t width, size_t rows, float sd) {
    Row v;
    for (size_t r = 0; r < rows; ++r) {
        Row one = random_row(g, width, r % 5u == 2u ? 0.0f : (r % 5u == 1u ? sd * 1e-5f : sd));
        if (r % 5u == 3u) one[g() % width] = simab::to_bf16(sd * 900.0f);
        v.insert(v.end(), one.begin(), one.end());
    }
    return v;
}
inline Row part(const Row& v, size_t first, size_t count) {
    return Row(v.begin() + std::ptrdiff_t(first), v.begin() + std::ptrdiff_t(first + count));
}

// usage: <test> (lists the cases) | <test> <libtpcsim.so> <kernel.o> <case> <seed>
inline int main_of(const std::vector<Case>& cases, int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : cases) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc != 5) return std::fprintf(stderr, "usage: %s <libtpcsim.so> <kernel.o> <case> <seed>\n", argv[0]), 2;
    tsim::Api api;
    api.load(argv[1]);
    for (const Case& c : cases) {
        if (c.name != argv[3]) continue;
        Rig rig(api, argv[2]);
        const uint32_t seed = uint32_t(std::atoi(argv[4]));
        c.run(rig, seed);
        return rig.verdict(c.name, seed) ? 0 : 1;
    }
    return std::fprintf(stderr, "unknown case %s\n", argv[3]), 2;
}

}  // namespace plain
