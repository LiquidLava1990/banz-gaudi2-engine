// SPDX-License-Identifier: Apache-2.0
// The block drafter's opt-in matrix engine lowering (tools/banz_dsv41_dspine2_mme_lower.hpp), without a card.
//
// The chains it emits run here: vector steps run the tracked kernel sources through a small intrinsic shim, GEMMs run on
// plain loops driven by the compiled descriptor's shape key, and the ring sum runs the tracked reduce kernel on four
// threads. The results are compared with a scalar reference that shares no code with the lowering. The shim models
// lanes and memory, not time, so every duration in the `model` section is computed from card measurements taken earlier.
//
//   test_dspine2_mme_lower <section> [metrics.json]
//   sections: descriptors, routes, parity <chats>, sums, refusals, model, glue <scratch>, all
#include "banz_dsv41_dspine2_mme_lower.hpp"

#include "banz/core/exchange_host_sum.hpp"
#include "banz/core/exchange_ksob.hpp"

#include <atomic>
#include <barrier>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <thread>

#define CHECK(x) \
    do { \
        if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); \
    } while (false)

namespace ml = banz::dsv41::dspine2::mme_lower;
namespace sp = banz::core::drafts::spine;
using ml::Bytes;
using Half = std::uint16_t;

namespace {
constexpr unsigned kThreads = 8;
constexpr std::array<unsigned, 5> kLoads{1, 4, 8, 12, 16};

template<class Job>
void parallel(unsigned n, const Job& job) {
    std::atomic<unsigned> next{0};
    std::array<std::exception_ptr, kThreads> failed{};
    const unsigned step = std::max(1u, n / (8 * kThreads));
    auto work = [&](unsigned t) {
        try {
            for (unsigned at = next.fetch_add(step); at < n; at = next.fetch_add(step))
                for (unsigned i = at; i < std::min(n, at + step); ++i) job(i);
        } catch (...) {
            failed[t] = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 1; t < std::min(kThreads, n); ++t) pool.emplace_back(work, t);
        work(0);
    }
    for (const auto& e : failed)
        if (e) std::rethrow_exception(e);
}

float wide(Half x) { return std::bit_cast<float>(std::uint32_t(x) << 16); }
Half narrow(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return Half((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
} // namespace

// ---- The vector engine's intrinsics, as far as the three kernels below use them ----

namespace cpu {
struct Tensor {
    unsigned char* data{};
    unsigned w{}, h{}, bytes{};
};
thread_local std::array<Tensor, 16> tensors;
thread_local int first_box = 0, box_count = 0;

struct int5 {
    int x = 0, y = 0, z = 0, w = 0, v = 0;
    int operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : i == 3 ? w : v; }
    friend int5 operator+(int5 a, int5 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w, a.v + b.v}; }
};
template<class T, int N>
struct Vec {
    T d[N];
    Vec() = default;
    Vec(T v) { std::fill_n(d, N, v); }
    template<class S, int M>
    explicit Vec(const Vec<S, M>& s) {
        static_assert(sizeof(s) == sizeof(d));
        std::memcpy(d, s.d, sizeof(d));
    }
    T& operator[](int i) { return d[i]; }
    T operator[](int i) const { return d[i]; }
#define VOP(op) \
    friend Vec operator op(Vec a, const Vec& b) { \
        for (int i = 0; i < N; ++i) a.d[i] = a.d[i] op b.d[i]; \
        return a; \
    }
    // The card's FP32 add reads and writes a subnormal as a zero of its sign and has one NaN.
    static T settle(T v) {
        if constexpr (std::is_same_v<T, float>) {
            const auto u = std::bit_cast<std::uint32_t>(v), size = u & 0x7fffffffu;
            return std::bit_cast<float>(size > 0x7f800000u ? 0x7fffffffu : size < 0x00800000u ? u & 0x80000000u : u);
        } else {
            return v;
        }
    }
    friend Vec operator+(Vec a, const Vec& b) {
        for (int i = 0; i < N; ++i) a.d[i] = settle(settle(a.d[i]) + settle(b.d[i]));
        return a;
    }
    VOP(-) VOP(*) VOP(>>) VOP(<<) VOP(&) VOP(|) VOP(^)
#undef VOP
    Vec operator-() const {
        Vec r;
        for (int i = 0; i < N; ++i) r.d[i] = -d[i];
        return r;
    }
    Vec& operator+=(const Vec& b) { return *this = *this + b; }
    Vec& operator-=(const Vec& b) { return *this = *this - b; }
    Vec& operator*=(const Vec& b) { return *this = *this * b; }
};
using float64 = Vec<float, 64>;
using uint64 = Vec<unsigned, 64>;
using int64 = Vec<int, 64>;
using bfloat128 = Vec<Half, 128>;
using uchar256 = Vec<unsigned char, 256>;
struct float128 { float64 v1, v2; };
struct uint256 { uint64 v1, v2, v3, v4; };
using tensor = int;

constexpr int SW_LINEAR = 0, SW_RHNE = 0, SW_L0CS = 0, SW_RZ = 1;
constexpr int SW_GROUP0_EN = 0, SW_GROUP1_EN = 0, SW_DUAL_GROUP0_EN = 0, SW_DUAL_GROUP1_EN = 0, SW_DUAL_GROUP2_EN = 0,
              SW_DUAL_GROUP3_EN = 0;
#define __local__ thread_local
#define MkWrA(...) 0

uint64 as_uint64(const int64& a) { return uint64(a); }
uint64 as_uint64(const float64& a) { return uint64(a); }
int64 as_int64(const uint64& a) { return int64(a); }
float64 as_float64(const uint64& a) { return float64(a); }
uint64 read_lane_id_4b_b() {
    uint64 a;
    std::iota(a.d, a.d + 64, 0u);
    return a;
}
#define SELECT(name, cmp_t, res_t, op) \
    res_t name(const cmp_t& a, const cmp_t& b, const res_t& x, const res_t& y) { \
        res_t r; \
        for (int i = 0; i < 64; ++i) r.d[i] = a.d[i] op b.d[i] ? x.d[i] : y.d[i]; \
        return r; \
    }
SELECT(v_f32_sel_less_u32_b, uint64, float64, <)
SELECT(v_u32_sel_less_u32_b, uint64, uint64, <)
SELECT(v_u32_sel_eq_u32_b, uint64, uint64, ==)
SELECT(v_f32_sel_grt_f32_b, float64, float64, >)
SELECT(v_f32_sel_less_f32_b, float64, float64, <)
#undef SELECT
float64 v_f32_min_b(const float64& a, const float64& b) { return v_f32_sel_less_f32_b(a, b, a, b); }
float64 v_f32_max_b(const float64& a, const float64& b) { return v_f32_sel_grt_f32_b(a, b, a, b); }
float64 v_convert_i32_to_f32_b(const int64& x) {
    float64 y;
    for (int i = 0; i < 64; ++i) y.d[i] = float(x.d[i]);
    return y;
}
int64 v_convert_f32_to_i32_b(const float64& x, int) {
    int64 y;
    for (int i = 0; i < 64; ++i) y.d[i] = int(x.d[i]);
    return y;
}
int s_convert_f32_to_i32(float x, int) { return int(x); }
float s_convert_bf16_to_f32(Half x) { return wide(x); }
Half s_convert_f32_to_bf16(float x, int) { return narrow(x); }
int s_i32_min(int a, int b) { return std::min(a, b); }
int s_i32_max(int a, int b) { return std::max(a, b); }
float128 convert_bfloat128_to_float128(const bfloat128& x, int) {
    float128 r;
    for (int i = 0; i < 64; ++i) {
        r.v1.d[i] = wide(x.d[i]);
        r.v2.d[i] = wide(x.d[i + 64]);
    }
    return r;
}
// On the card this pair works in a permuted lane order both ways, so the order cancels out.
float128 v_convert_bf16_to_f32_all_b(const bfloat128& x) { return convert_bfloat128_to_float128(x, SW_LINEAR); }
bfloat128 convert_float128_to_bfloat128(const float128& x, int) {
    bfloat128 r;
    for (int i = 0; i < 64; ++i) {
        r.d[i] = narrow(x.v1.d[i]);
        r.d[i + 64] = narrow(x.v2.d[i]);
    }
    return r;
}
uint256 convert_uchar256_to_uint256(const uchar256& x, int) {
    uint256 r;
    for (int i = 0; i < 64; ++i) {
        r.v1.d[i] = x.d[i];
        r.v2.d[i] = x.d[64 + i];
        r.v3.d[i] = x.d[128 + i];
        r.v4.d[i] = x.d[192 + i];
    }
    return r;
}
float64 v_f32_mov_group_b(const float64& x, unsigned, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.d[i] = x.d[i ^ 8];
    return r;
}
float64 v_f32_mov_dual_group_all_b(const float64& x, unsigned, int a, int b, int c, int d, int, const float64&) {
    const int src[]{a, b, c, d};
    float64 r;
    for (int i = 0; i < 64; ++i) r.d[i] = x.d[16 * src[i / 16] + i % 16];
    return r;
}
// Index bits 0 to 2 pick one of 8 lanes and bit 5 the group of 8 they are in, of the lane's own 16.
float64 v_f32_shuffle_b(const float64& x, const uchar256& sel, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.d[i] = x.d[(i & ~15) + ((sel.d[4 * i] & 32) >> 2) + (sel.d[4 * i] & 7)];
    return r;
}

int5 get_index_space_offset() { return {first_box}; }
int5 get_index_space_size() { return {box_count}; }
int get_dim_size(tensor t, int axis) { return int(axis == 0 ? tensors.at(std::size_t(t)).w : tensors.at(std::size_t(t)).h); }
// Only the gather and head phases rebase a descriptor. Neither runs here.
[[noreturn]] unsigned rebased() { throw std::logic_error("descriptor rebase in a phase this test does not run"); }
unsigned get_tensor_base_addr_low(tensor) { rebased(); }
unsigned get_tensor_base_addr_high(tensor) { rebased(); }
void set_tensor_base_addr_low(tensor, unsigned) { rebased(); }
void set_tensor_base_addr_high(tensor, unsigned) { rebased(); }
void set_dim_size(tensor, int, unsigned) { rebased(); }

unsigned char* gen_addr(int5 p, tensor t, int count = 1) {
    const Tensor& a = tensors.at(std::size_t(t));
    if (!a.data || p.x < 0 || p.y < 0 || unsigned(p.x + count) > a.w || unsigned(p.y) >= a.h)
        throw std::runtime_error("kernel left tensor " + std::to_string(t) + " at " + std::to_string(p.x) + "," + std::to_string(p.y));
    return a.data + (std::size_t(p.y) * a.w + std::size_t(p.x)) * a.bytes;
}
#define SCALAR(name, T) \
    T s_##name##_ld_g(const unsigned char* p) { \
        T v; \
        std::memcpy(&v, p, sizeof(v)); \
        return v; \
    } \
    void s_##name##_st_g(unsigned char* p, T v) { std::memcpy(p, &v, sizeof(v)); }
SCALAR(i32, int)
SCALAR(bf16, Half)
SCALAR(f32, float)
#undef SCALAR
#define VECTOR(name, T, N) \
    T v_##name##_ld_tnsr_partial_b(int5 p, tensor t, int last, int off) { \
        T r(0); \
        std::memcpy(r.d + off, gen_addr(p, t, last + 1), std::size_t(last + 1) * sizeof(r.d[0])); \
        return r; \
    } \
    T v_##name##_ld_tnsr_b(int5 p, tensor t, int = 0) { return v_##name##_ld_tnsr_partial_b(p, t, N - 1, 0); } \
    void v_##name##_st_tnsr_partial(int5 p, tensor t, const T& v, int last, int off) { \
        std::memcpy(gen_addr(p, t, last + 1), v.d + off, std::size_t(last + 1) * sizeof(v.d[0])); \
    } \
    void v_##name##_st_tnsr(int5 p, tensor t, const T& v) { v_##name##_st_tnsr_partial(p, t, v, N - 1, 0); }
VECTOR(i32, int64, 64)
VECTOR(bf16, bfloat128, 128)
VECTOR(f32, float64, 64)
#undef VECTOR

// The kernels are C with compound literals and short initializers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wparentheses"
#define main run
namespace unpack {
#include "banz_dsv41_dspine2_b8_unpack.c"
}
#undef GROUP
namespace finish {
#include "banz_dsv41_dspine2_b8_finish.c"
}
namespace reduce {
#include "banz_roce_reduce_bf16.c"
}
#undef main
#undef GROUP
#undef LOCAL
#undef ROLL
#undef AT
#undef B
#undef F
#undef I
#undef PB
#undef PI
#undef PF
#undef RN
#undef M
#undef H
#undef EMPTY
#undef LOOP
#undef PART
#undef SRFS
#undef ROWARGS
#undef BEGIN
#undef COUNT
#undef LD
#undef PACK
#pragma GCC diagnostic pop
} // namespace cpu

// ---- A card, its ring and a crew of four ----

namespace mock {
inline std::filesystem::path elf_dir() {
#ifdef BANZ_DSPINE2_ELF_DIR
    return BANZ_DSPINE2_ELF_DIR;
#else
    return {};
#endif
}

struct Device {
    struct Region {
        Bytes base;
        std::shared_ptr<std::vector<unsigned char>> data;
    };
    std::vector<Region> regions;
    std::vector<unsigned char> scratch = std::vector<unsigned char>(1u << 20);
    std::map<const ge::PreparedChain*, std::vector<ge::ChainOpSpec>> chains;
    Bytes next_alloc{}, last_alloc{}, skew{};
    std::string text[2];  // what the two images start with
    bool execute = true, open = true, dead = false;
    bool fail_alloc = false, fail_prepare = false, fail_launch = false, fail_read = false;
    unsigned allocs = 0, launches = 0;
    std::size_t launched_ops = 0;
    unsigned module = 0;

    bool is_open() const { return open; }
    bool poisoned() const { return dead; }
    unsigned module_id() const { return module; }
    Bytes scratch_dev_va() const { return 4096; }
    Bytes scratch_bytes() const { return scratch.size(); }
    void* scratch_host_ptr() { return scratch.data(); }

    unsigned char* at(Bytes va, Bytes n) {
        for (auto& r : regions)
            if (va >= r.base && va - r.base < r.data->size()) {
                CHECK(n <= r.data->size() - (va - r.base));
                return r.data->data() + (va - r.base);
            }
        throw std::runtime_error("address outside every region");
    }
    template<class T>
    T* view(Bytes va, std::size_t n) { return reinterpret_cast<T*>(at(va, n * sizeof(T))); }

    ge::HbmAlloc alloc_hbm(Bytes n, std::string* why) {
        if (fail_alloc) {
            *why = "injected";
            return {};
        }
        // Not a number everywhere: a value used before it is written shows up in the results.
        last_alloc = next_alloc + skew;
        next_alloc += (n + 511) & ~Bytes(255);
        regions.push_back({last_alloc, std::make_shared<std::vector<unsigned char>>(n, (unsigned char)0xff)});
        ++allocs;
        ge::HbmAlloc a{};
        a.dev_va = last_alloc;
        a.bytes = n;
        return a;
    }
    void free_hbm(ge::HbmAlloc& a) {
        --allocs;
        std::erase_if(regions, [&](const Region& r) { return r.base == a.dev_va; });
        a = {};
    }
    bool memcpy_h2d(Bytes va, Bytes host, Bytes n, double*, std::string*) {
        CHECK(host == scratch_dev_va() && n <= scratch.size());
        std::memcpy(at(va, n), scratch.data(), n);
        return true;
    }
    bool memcpy_d2h(Bytes host, Bytes va, Bytes n, double*, std::string* why) {
        CHECK(host == scratch_dev_va() && n <= scratch.size());
        if (fail_read) {
            *why = "injected";
            return false;
        }
        std::memcpy(scratch.data(), at(va, n), n);
        return true;
    }
    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& chain, const ge::ChainBuildOptions& o,
                       std::string* why) {
        CHECK(o.in_chain_sob_reset);
        if (fail_prepare) {
            *why = "injected";
            return false;
        }
        ge::CompiledChainImages images{};
        if (!ge::compile_chain_images(ops, ge::ChainSyncConfig{}, o, images, why)) return false;
        chains[&chain] = ops;
        return true;
    }
    void free_prepared_chain(ge::PreparedChain& chain) noexcept { chains.erase(&chain); }
    bool launch_chain_sync(const ge::PreparedChain& chain, ge::LaunchTimingUs*, std::string* why) {
        if (fail_launch) {
            *why = "injected";
            return false;
        }
        const auto& ops = chains.at(&chain);
        ++launches;
        launched_ops += ops.size();
        if (execute) run(ops);
        return true;
    }
    // For the seam test's backend, which prepares chains but launches none here.
    bool has_async_chain() const { return false; }
    bool wait_chain(std::string*) { return true; }
    Bytes compute_cg_target() const { return 0; }
    bool wait_compute_cg(Bytes, double, std::string*) { return true; }
    bool launch_chain_async(const ge::PreparedChain&, std::string*) { throw std::logic_error("no card"); }

    void run(const std::vector<ge::ChainOpSpec>& ops) {
        for (const auto& op : ops) op.engine_group == ge::kScalGroupMme ? matrix(op) : kernel(op.tpc);
    }

private:
    void kernel(const ge::TpcLaunchParams& p) {
        std::array<cpu::Tensor, 16> bound{};
        for (std::size_t i = 0; i < p.tensors.size(); ++i) {
            const auto& t = p.tensors[i];
            const unsigned size = (t.tensor_config & 15u) == ge::kTpcDtBf16 ? 2 : 4;
            CHECK(t.dim_1_size <= 1 || t.dim_1_stride == t.dim_0_size);
            const Bytes va = Bytes(t.base_addr_high) << 32 | t.base_addr_low;
            bound[i] = {at(va, Bytes(size) * t.dim_0_size * t.dim_1_size), t.dim_0_size, t.dim_1_size, size};
        }
        const std::string head(reinterpret_cast<const char*>(at(p.kernel_text_hbm_va, 4096)), 4096);
        CHECK(head == text[0] || head == text[1]);
        const bool is_unpack = head == text[0];
        const auto& s = p.srfs;
        CHECK(s.size() == 9);
        // The split of the engine's chain compiler: runs of box_size, the last one short.
        const unsigned grid = p.grid_size[0], run = p.box_size[0];
        parallel((grid + run - 1) / run, [&](unsigned part) {
            cpu::tensors = bound;
            cpu::first_box = int(part * run);
            cpu::box_count = int(std::min(run, grid - part * run));
            auto a = [&](unsigned i) { return int(s[i]); };
            if (is_unpack) cpu::unpack::run(0, 1, 2, 3, 4, 5, a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8));
            else cpu::finish::run(0, 1, 2, 3, a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8));
        });
    }
    void matrix(const ge::ChainOpSpec& op) {
        const auto& g = op.mme_tmpl->key;
        CHECK(g.trans_b && !g.trans_a && g.batch == 1 && g.dtype == ge::MmeDType::BF16);
        const std::size_t m = g.m, k = g.k, n = g.n, lda = g.a_pitch(), ldc = g.c_pitch();
        const bool fp32 = g.out_dtype == ge::MmeDType::FP32;
        const Half* a = view<Half>(op.mme_addr_a, (m - 1) * lda + k);
        const Half* b = view<Half>(op.mme_addr_b, n * k);
        unsigned char* c = at(op.mme_addr_c, ((m - 1) * ldc + n) * (fp32 ? 4 : 2));
        std::vector<float> columns(m * k);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < k; ++j) columns[j * m + i] = wide(a[i * lda + j]);
        parallel(unsigned(n), [&](unsigned out) {
            std::array<float, ml::kMaxRows> sum{};
            for (std::size_t j = 0; j < k; ++j) {
                const float w = wide(b[out * k + j]);
                const float* x = &columns[j * m];
                for (std::size_t i = 0; i < m; ++i) sum[i] += x[i] * w;
            }
            for (std::size_t i = 0; i < m; ++i) {
                if (fp32) reinterpret_cast<float*>(c)[i * ldc + out] = sum[i];
                else reinterpret_cast<Half*>(c)[i * ldc + out] = narrow(sum[i]);
            }
        });
    }
};

// Every card copies its part to all four receive slots, then runs the tracked reduce kernel, as the driver does.
struct Mesh {
    std::barrier<> gate{4};
    std::array<std::vector<Half>, 4> parts;
};
struct Ring {
    Mesh* mesh{};
    Device* dev{};
    unsigned self = 0, world = 4;
    bool ready = true, fail = false;
    std::size_t calls = 0, waits = 0;

    unsigned world_size() const { return world; }
    unsigned rank() const { return self; }
    bool supports_op(std::string_view op, std::uint32_t type, std::size_t bytes) const {
        return ready && op == "mixer_allreduce" && type == ge::kTpcDtBf16 && bytes % 2 == 0 && bytes >= 4096;
    }
    bool wait_inflight(double, std::string*) { return ++waits != 0; }
    bool allreduce_bf16(Bytes src, Bytes dst, std::size_t count, double, std::string* why) {
        ++calls;
        const Half* in = dev->view<Half>(src, count);
        mesh->parts[self].assign(in, in + count);
        mesh->gate.arrive_and_wait();
        auto all = mesh->parts;
        mesh->gate.arrive_and_wait();
        if (fail) {
            *why = "injected";
            return false;
        }
        cpu::tensors = {};
        Half* out = dev->view<Half>(dst, count);
        for (unsigned r = 0; r < 4; ++r)
            cpu::tensors[r] = {reinterpret_cast<unsigned char*>(r == self ? out : all[r].data()), unsigned(count), 1, 2};
        cpu::tensors[8] = {reinterpret_cast<unsigned char*>(out), unsigned(count), 1, 2};
        cpu::first_box = 0;
        cpu::box_count = int((count + 127) / 128);
        cpu::reduce::run(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4, int(count), 0);
        return true;
    }
};
struct Card {
    Device device;
    Device& dev() { return device; }
};
} // namespace mock

namespace banz::dsv41::session {
struct Rank {
    mock::Card card;
    unsigned rank{}, driver{}, mtp_compact_moe{};
    int* reduce{};
    mock::Ring roce_ksob;
};
} // namespace banz::dsv41::session

#ifdef BANZ_DSPINE2_GLUED
#include "banz_dsv41_dspine2_compile.hpp"
#endif

namespace {
using namespace mock;
using Rank = banz::dsv41::session::Rank;
struct Crew {
    Mesh mesh;
    int reducer{};
    std::array<std::unique_ptr<Rank>, 4> members;
    Bytes free = Bytes(8) << 30;

    auto& ranks() { return members; }
    Device& dev(unsigned r) { return members[r]->card.device; }
    Bytes free_hbm_bytes() const { return free; }
    bool dspine2_cards(const std::function<bool(unsigned, std::string&)>& job, std::string& err) {
        std::array<std::string, 4> why;
        std::array<char, 4> ok{};
        {
            std::vector<std::jthread> cards;
            for (unsigned r = 0; r < 4; ++r) cards.emplace_back([&, r] { ok[r] = job(r, why[r]); });
        }
        for (unsigned r = 0; r < 4; ++r)
            if (!ok[r]) return err = why[r], false;
        return true;
    }
    Crew() {
        for (unsigned r = 0; r < 4; ++r) {
            members[r] = std::make_unique<Rank>();
            members[r]->rank = members[r]->card.device.module = r;
            members[r]->reduce = &reducer;
            members[r]->roce_ksob.mesh = &mesh;
            members[r]->roce_ksob.dev = &dev(r);
            members[r]->roce_ksob.self = r;
            dev(r).next_alloc = 0x1001000200000000ull;
            for (unsigned i = 0; i < 2; ++i) {
                const auto path = elf_dir() / (std::string(ml::kImages[i]) + ".o");
                const auto image = ge::load_tpc_elf_text(path.string(), ml::kImages[i], true);
                CHECK(image && image->text_bytes.size() >= 4096);
                dev(r).text[i].assign(reinterpret_cast<const char*>(image->text_bytes.data()), 4096);
            }
        }
    }
};

// The production driver and a crew without a ring, against the same concepts.
struct RealRank {
    banz::dsv41::Dsv41KsobAllReduce roce_ksob;
};
struct PlainCrew {
    struct Member {
        Card card;
    };
    std::array<std::unique_ptr<Member>, 4> members;
    auto& ranks() { return members; }
};
static_assert(ml::HasRing<Rank> && ml::RunsOnCards<Crew> && ml::HasRing<RealRank>);
static_assert(!ml::HasRing<PlainCrew::Member> && !ml::RunsOnCards<PlainCrew>);

// ---- Tensors: packed weights shared by the four cards, everything else private to a card ----

constexpr Bytes kPool = 0x1001000000000000ull, kArena = 0x1001000100000000ull;
constexpr Bytes kFp4Bytes = Bytes(48) << 20, kFp8Bytes = Bytes(16) << 20, kScaleBytes = Bytes(8) << 20;

struct Pool {
    std::shared_ptr<std::vector<unsigned char>> fp4 = make(kFp4Bytes, 1, [](std::uint32_t x) { return x & 255; });
    // Exponent fields 5 to 9: values from 0.25 to 7.5, no special encodings.
    std::shared_ptr<std::vector<unsigned char>> fp8 =
        make(kFp8Bytes, 2, [](std::uint32_t x) { return (x & 0x87) | (5 + (x >> 8) % 5) << 3; });
    std::shared_ptr<std::vector<unsigned char>> scale = make(kScaleBytes, 3, [](std::uint32_t x) { return 119 + x % 3; });

    static std::shared_ptr<std::vector<unsigned char>> make(Bytes n, unsigned seed, unsigned (*byte)(std::uint32_t)) {
        std::mt19937 random(seed);
        auto v = std::make_shared<std::vector<unsigned char>>(n);
        for (auto& b : *v) b = (unsigned char)(byte(random() >> 8));
        return v;
    }
    void map(Device& d) const {
        d.regions.push_back({kPool, fp4});
        d.regions.push_back({kPool + kFp4Bytes, fp8});
        d.regions.push_back({kPool + kFp4Bytes + kFp8Bytes, scale});
    }
};
const Pool& pool() {
    static const Pool p;
    return p;
}

struct Packed {
    unsigned k, n;
    bool four;
    Bytes weight, scale;  // offsets into their pools
    Bytes weight_bytes() const { return Bytes(k) * n / (four ? 2 : 1); }
    Bytes scale_bytes() const { return Bytes(k / 32) * (four ? n : n / 32); }
    // Tensor `id` starts at its own 256 byte step, so no two share contents.
    static Packed make(unsigned k, unsigned n, bool four, unsigned id) {
        Packed p{k, n, four, 0, 0};
        p.weight = Bytes(id) * 7 * 256;
        p.scale = Bytes(id) * 5 * 256;
        CHECK(p.weight + p.weight_bytes() <= (four ? kFp4Bytes : kFp8Bytes) && p.scale + p.scale_bytes() <= kScaleBytes);
        return p;
    }
    sp::View weight_view() const {
        return {"weight", kPool + (four ? 0 : kFp4Bytes) + weight, {four ? k / 2 : k, n, 1}};
    }
    sp::View scale_view() const { return {"scale", kPool + kFp4Bytes + kFp8Bytes + scale, {k / 32, four ? n : n / 32, 1}}; }
};
// The packs of one stage in the order of the drafter's schema.
struct StageWeights {
    Packed wkv = Packed::make(5120, 512, false, 1), wqa = Packed::make(5120, 1280, false, 2),
           wqb = Packed::make(1280, 8192, false, 3), woa = Packed::make(4096, 2048, false, 4),
           wob = Packed::make(2048, 5120, false, 5), gate = Packed::make(5120, 576, false, 6),
           down = Packed::make(576, 5120, false, 7), up = Packed::make(5120, 576, false, 8);
    static std::array<Packed, 3> expert(unsigned id) {
        return {Packed::make(5120, 2304, true, 3 * id), Packed::make(2304, 5120, true, 3 * id + 1),
                Packed::make(5120, 2304, true, 3 * id + 2)};
    }
};

struct Arena {
    Bytes mark = kArena;
    unsigned rows;
    sp::View norm, position, kv_norm, q_norm, query, kv, heads, attention, routes, part;
    explicit Arena(unsigned chats) : rows(8 * chats) {
        norm = take("norm", 5120, rows, 2);
        position = take("position", 8, chats, 4);
        kv_norm = take("kv_norm", 512, 1, 2);
        q_norm = take("q_norm", 1280, 1, 2);
        query = take("query", 8192, rows, 2);
        kv = take("kv", 512, rows, 2);
        heads = take("heads", 8192, rows, 2);
        attention = take("part", 5120, rows, 2);
        routes = take("routes", 6, rows, 4);
        part = take("part", 5120, rows, 2);
    }
    sp::View take(const char* name, unsigned w, unsigned h, unsigned e) {
        sp::View v{name, mark, {w, h, e}};
        mark += (Bytes(w) * h * e + 511) & ~Bytes(255);  // one spare block between tensors
        return v;
    }
};
std::vector<sp::View> query_kv_args(const Arena& a, const StageWeights& w) {
    return {a.norm, a.position, a.kv_norm, a.q_norm, w.wkv.weight_view(), w.wkv.scale_view(), w.wqa.weight_view(),
            w.wqa.scale_view(), w.wqb.weight_view(), w.wqb.scale_view(), a.query, a.kv};
}
std::vector<sp::View> attention_out_args(const Arena& a, const StageWeights& w) {
    return {a.heads, w.woa.weight_view(), w.woa.scale_view(), w.wob.weight_view(), w.wob.scale_view(), a.attention};
}
std::vector<sp::View> shared_args(const Arena& a, const StageWeights& w) {
    return {a.norm, w.gate.weight_view(), w.gate.scale_view(), w.down.weight_view(), w.down.scale_view(),
            w.up.weight_view(), w.up.scale_view(), a.part};
}
std::vector<sp::View> expert_args(const Arena& a, unsigned id) {
    const auto w = StageWeights::expert(id);
    return {a.norm, a.routes, w[0].weight_view(), w[0].scale_view(), w[1].weight_view(), w[1].scale_view(),
            w[2].weight_view(), w[2].scale_view(), a.part};
}

struct Allocation {
    Bytes arena_bytes = 19639552;
    sp::Memory memory{};
};
std::array<Allocation, 4> allocations() {
    std::array<Allocation, 4> a{};
    for (auto& x : a) {
        x.memory.pack = 2116685824;
        x.memory.other_peak = 143889920;
    }
    return a;
}
using Lowering = ml::Lowering<Device>;
using Ops = std::vector<ge::ChainOpSpec>;

sp::Call call_of(sp::Op op, unsigned rank, unsigned chats, int stage) {
    sp::Call c{};
    c.op = op;
    c.rank = rank;
    c.chats = chats;
    c.stage = stage;
    return c;
}
sp::Quad quad_of(sp::Op op, unsigned chats, int stage) {
    return {call_of(op, 0, chats, stage), call_of(op, 1, chats, stage), call_of(op, 2, chats, stage),
            call_of(op, 3, chats, stage)};
}
struct Rig {
    Crew crew;
    Lowering lowering;
    explicit Rig(unsigned capacity = 16) {
        for (unsigned r = 0; r < 4; ++r) pool().map(crew.dev(r));
        lowering.install(crew, elf_dir().string(), allocations(), capacity, 129280, true);
        if (!lowering.active()) throw std::runtime_error("install refused: " + lowering.refusal());
        for (unsigned r = 0; r < 4; ++r)
            CHECK(crew.dev(r).allocs == 1 && lowering.resident(r) == ml::region_bytes(8 * capacity));
    }
    void place(const Arena& a) {
        for (unsigned r = 0; r < 4; ++r) {
            auto& regions = crew.dev(r).regions;
            std::erase_if(regions, [](const Device::Region& x) { return x.base == kArena; });
            regions.push_back({kArena, std::make_shared<std::vector<unsigned char>>(a.mark - kArena, (unsigned char)0)});
        }
    }
    Ops lower(sp::Op op, ml::Phase phase, unsigned rank, unsigned chats, int stage, const std::vector<sp::View>& args,
              unsigned extra = 0) {
        Ops ops;
        if (!lowering.lower(ops, call_of(op, rank, chats, stage), unsigned(phase), 8 * chats, args, extra))
            throw std::runtime_error("phase refused: " + lowering.refusal());
        return ops;
    }
    Bytes region(unsigned r) { return crew.dev(r).last_alloc; }
};

// ---- Checks on emitted chains ----

struct Range {
    Bytes va, bytes;
    bool meets(const Range& o) const { return va < o.va + o.bytes && o.va < va + bytes; }
    bool inside(const Range& o) const { return va >= o.va && va + bytes <= o.va + o.bytes; }
};
std::vector<Range> ranges_of(const ge::ChainOpSpec& op) {
    std::vector<Range> out;
    if (op.engine_group == ge::kScalGroupMme) {
        const auto& g = op.mme_tmpl->key;
        out.push_back({op.mme_addr_a, 2 * (Bytes(g.m - 1) * g.a_pitch() + g.k)});
        out.push_back({op.mme_addr_b, Bytes(2) * g.n * g.k});
        out.push_back({op.mme_addr_c, (g.out_dtype == ge::MmeDType::FP32 ? 4 : 2) * (Bytes(g.m - 1) * g.c_pitch() + g.n)});
    } else {
        for (const auto& t : op.tpc.tensors)
            out.push_back({Bytes(t.base_addr_high) << 32 | t.base_addr_low,
                           Bytes(t.dim_0_size) * t.dim_1_size * ((t.tensor_config & 15u) == ge::kTpcDtBf16 ? 2 : 4)});
    }
    return out;
}
// Every tensor is 256 byte aligned and lies wholly in the workspace or wholly in one of the phase's own tensors. A
// GEMM never writes what it reads.
std::size_t check_chain(const Ops& ops, Range code, Range work, const std::vector<sp::View>& args) {
    std::size_t matrices = 0;
    for (const auto& op : ops) {
        const auto used = ranges_of(op);
        for (const auto& r : used) {
            CHECK(r.va % 256 == 0 && r.bytes && !r.meets(code));
            bool held = r.inside(work);
            for (const auto& v : args) {
                const Range own{v.address, Bytes(v.shape.width) * v.shape.height * v.shape.element_bytes};
                CHECK(!own.meets(work) && !own.meets(code));
                held = held || r.inside(own);
            }
            CHECK(held);
        }
        if (op.engine_group == ge::kScalGroupMme) {
            std::string why;
            CHECK(op.mme_tmpl && ge::validate_gaudi2_mme_desc(*op.mme_tmpl, &why));
            CHECK(!used[2].meets(used[0]) && !used[2].meets(used[1]));
            ++matrices;
        } else {
            CHECK(Range({op.tpc.kernel_text_hbm_va, ml::kImageBytes}).inside(code) && op.tpc.kernel_text_hbm_va % 256 == 0);
            CHECK(op.tpc.grid_size[0] && op.tpc.srfs.size() == 9 && op.tpc.srfs[0] == ml::kMagic);
            CHECK(op.tpc.box_size[0] == (op.tpc.grid_size[0] + 23) / 24);
        }
    }
    return matrices;
}

// A kernel object the drafter needs is in no release this test was given.
struct Skip : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Totals {
    std::size_t descriptors = 0, engine_descs = 0, nan_inf = 0, passed = 0;
    double min_cosine = 1.0, max_error = 0.0;
};
Totals totals;

void descriptors() {
    Rig rig;
    const StageWeights w;
    for (const unsigned chats : kLoads) {
        const Arena a(chats);
        std::size_t ops = 0, gemms = 0;
        for (unsigned r = 0; r < 4; ++r) {
            const Range code{rig.region(r), ml::kCodeBytes};
            const Range work{code.va + ml::kCodeBytes, ml::region_bytes(128) - ml::kCodeBytes};
            auto take = [&](sp::Op op, ml::Phase phase, const std::vector<sp::View>& args, std::size_t steps, std::size_t mm) {
                const auto made = rig.lower(op, phase, r, chats, 0, args);
                CHECK(made.size() == steps && check_chain(made, code, work, args) == mm);
                ops += steps;
                gemms += mm;
            };
            take(sp::Op::mla, ml::Phase::query_kv, query_kv_args(a, w), 6, 2);
            take(sp::Op::mla, ml::Phase::attention_out, attention_out_args(a, w), 5, 3);
            take(sp::Op::moe, ml::Phase::shared, shared_args(a, w), 5, 2);
            // Every local expert, through the same plan the routed launch uses.
            for (unsigned j = 0; j < 32; ++j) {
                const auto args = expert_args(a, 4 * j + r);
                std::vector<ml::Buf> bufs;
                for (const auto& v : args) bufs.push_back(ml::buffer(v));
                const auto steps = ml::plan(ml::Phase::expert, bufs, 8 * chats, work.va, work.bytes, 4 * j + r).steps;
                CHECK(rig.lower(sp::Op::moe, ml::Phase::expert, r, chats, 0, args, 4 * j + r).empty());
                Ops made;
                for (const auto& s : steps)
                    made.push_back(ml::chain_op(s, rig.lowering.descriptors(), code.va, {r, chats, 0, 0, 0, 129280}));
                CHECK(made.size() == 6 && check_chain(made, code, work, args) == 2);
            }
        }
        std::cout << "chats " << chats << ": " << ops << " fixed steps, " << gemms << " of them GEMMs, expert plans 128\n";
    }
    for (const auto& [shape, made] : rig.lowering.descriptors().all()) {
        std::string why;
        CHECK(ge::validate_gaudi2_mme_desc(made, &why));
        CHECK(made.key.m == shape.m && made.key.k == shape.k && made.key.n == shape.n && made.key.trans_b == 1);
        totals.engine_descs += made.descs.size();
    }
    totals.descriptors = rig.lowering.descriptors().size();
    CHECK(totals.descriptors == 8 * kLoads.size());
    CHECK(rig.lowering.counters.phases_scalar == 0);
    std::cout << "descriptors: " << totals.descriptors << " validated, " << totals.engine_descs << " engine records\n";
}

// ---- The scalar reference ----

using Floats = std::vector<float>;
float decode(unsigned bits, bool four) {
    if (four) {
        static constexpr float magnitude[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
        return bits & 8 ? -magnitude[bits & 7] : magnitude[bits & 7];
    }
    const unsigned e = bits >> 3 & 15, f = bits & 7;
    const float v = e ? std::ldexp(1.f + float(f) / 8.f, int(e) - 7) : std::ldexp(float(f), -9);
    return bits & 128 ? -v : v;
}
// One input group of 32 at a time, its scale applied to the group's sum: the order of the scalar kernel.
Floats linear(const Floats& x, unsigned rows, unsigned stride, unsigned offset, const Packed& p) {
    const unsigned char* w = (p.four ? pool().fp4 : pool().fp8)->data() + p.weight;
    const unsigned char* s = pool().scale->data() + p.scale;
    Floats columns(std::size_t(rows) * p.k), out(std::size_t(rows) * p.n);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < p.k; ++j) columns[std::size_t(j) * rows + r] = x[std::size_t(r) * stride + offset + j];
    std::array<float, 256> table;
    for (unsigned i = 0; i < 256; ++i) table[i] = decode(i, p.four);
    parallel(p.n, [&](unsigned n) {
        std::array<float, ml::kMaxRows> total{};
        for (unsigned g = 0; g < p.k / 32; ++g) {
            std::array<float, ml::kMaxRows> sum{};
            for (unsigned j = 32 * g; j < 32 * g + 32; ++j) {
                const std::size_t at = std::size_t(n) * p.k + j;
                const float v = table[p.four ? w[at / 2] >> (4 * (at % 2)) & 15 : w[at]];
                const float* c = &columns[std::size_t(j) * rows];
                for (unsigned r = 0; r < rows; ++r) sum[r] += c[r] * v;
            }
            const float scale = std::ldexp(1.f, int(s[std::size_t(p.k / 32) * (p.four ? n : n / 32) + g]) - 127);
            for (unsigned r = 0; r < rows; ++r) total[r] += sum[r] * scale;
        }
        for (unsigned r = 0; r < rows; ++r) out[std::size_t(r) * p.n + n] = total[r];
    });
    return out;
}
float round16(float x) { return wide(narrow(x)); }
void round16(Floats& v) {
    for (float& x : v) x = round16(x);
}
// Unit RMS over `n` values at `x`, then an optional learned gain.
void normalize(float* x, unsigned n, const Half* gain) {
    double sum = 0;
    for (unsigned i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    const double scale = 1.0 / std::sqrt(sum / n + 1e-20);
    for (unsigned i = 0; i < n; ++i) x[i] = round16(float(x[i] * scale * (gain ? wide(gain[i]) : 1.f)));
}
// The last 64 values of a 512 value head are 32 pairs rotated by position: base 160000, factor 16 past ramp 15 to 25.
void rotate(float* head, int position) {
    for (int u = 0; u < 32; ++u) {
        const double ramp = u < 16 ? 0.0 : u >= 25 ? 1.0 : (u - 15) * 0.1;
        const double angle = position * std::pow(160000.0, -u / 32.0) * (1.0 - 0.9375 * ramp);
        const double c = std::cos(angle), s = std::sin(angle), re = head[448 + 2 * u], im = head[449 + 2 * u];
        head[448 + 2 * u] = round16(float(re * c - im * s));
        head[449 + 2 * u] = round16(float(im * c + re * s));
    }
}
Floats swiglu(Floats gate, Floats up) {
    round16(gate);
    round16(up);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const float g = std::min(gate[i], 10.f), u = std::clamp(up[i], -10.f, 10.f);
        gate[i] = round16(float(g / (1.0 + std::exp(-double(g))) * u));
    }
    return gate;
}

struct Score {
    double dot = 0, aa = 0, bb = 0, worst = 0, peak = 0;
    std::size_t bad = 0, n = 0, equal = 0;
    void add(float got, float want) {
        ++n;
        if (!std::isfinite(got) || !std::isfinite(want)) {
            ++bad;
            return;
        }
        dot += double(got) * want;
        aa += double(got) * got;
        bb += double(want) * want;
        worst = std::max(worst, std::abs(double(got) - want));
        peak = std::max(peak, std::abs(double(want)));
        equal += got == want;
    }
    double cosine() const { return dot / std::sqrt(aa * bb); }
};
void judge(const std::string& what, const Score& s) {
    std::printf("  %-16s cosine %.8f, largest error %.2e of peak, %.1f %% bit equal, %zu not finite\n", what.c_str(),
                s.cosine(), s.worst / s.peak, 100.0 * double(s.equal) / double(s.n), s.bad);
    totals.min_cosine = std::min(totals.min_cosine, s.cosine());
    totals.max_error = std::max(totals.max_error, s.worst / s.peak);
    totals.nan_inf += s.bad;
    CHECK(s.bad == 0 && s.aa > 0 && s.bb > 0 && s.cosine() >= 0.9999);
}
Score compare(Device& d, const sp::View& v, const Floats& want) {
    Score s;
    const Half* got = d.view<Half>(v.address, want.size());
    for (std::size_t i = 0; i < want.size(); ++i) s.add(wide(got[i]), want[i]);
    return s;
}

struct Inputs {
    std::mt19937 random;
    explicit Inputs(unsigned seed) : random(seed) {}
    void fill(Crew& crew, const sp::View& v, float mean, float spread, Floats* keep = nullptr) {
        std::normal_distribution<float> normal(mean, spread);
        const std::size_t n = std::size_t(v.shape.width) * v.shape.height;
        std::vector<Half> data(n);
        for (auto& x : data) x = narrow(normal(random));
        for (unsigned r = 0; r < 4; ++r) std::memcpy(crew.dev(r).at(v.address, 2 * n), data.data(), 2 * n);
        if (keep) {
            keep->resize(n);
            std::transform(data.begin(), data.end(), keep->begin(), wide);
        }
    }
};

using Wire = std::vector<std::uint32_t>;
constexpr std::uint32_t kNobody = 0xffffffffu;
// Three of four experts a row: two on card 0, one on card 1, one on card 3, none on card 2. Row 1 also names an expert
// with a zero gain and an empty place, which must cost nothing.
Wire few_routes(unsigned rows, std::mt19937& random) {
    constexpr std::array<std::uint32_t, 4> ids{0, 28, 5, 127};
    Wire wire(std::size_t(6) * rows);
    std::uniform_real_distribution<float> gain(.2f, 1.f);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < 3; ++j) {
            wire[6 * r + 2 * j] = ids[(r + j) % 4];
            wire[6 * r + 2 * j + 1] = std::bit_cast<std::uint32_t>(gain(random));
        }
    wire[6] = 64;
    wire[7] = 0;
    wire[8] = kNobody;
    return wire;
}
Floats expert_reference(const Floats& norm, unsigned rows, const Wire& wire, unsigned rank, Floats part) {
    std::set<std::uint32_t> ids;
    for (std::size_t i = 0; i < wire.size(); i += 2)
        if (wire[i] != kNobody && wire[i] % 4 == rank && std::bit_cast<float>(wire[i + 1]) != 0) ids.insert(wire[i]);
    for (const auto id : ids) {
        const auto w = StageWeights::expert(id);
        const Floats act = swiglu(linear(norm, rows, 5120, 0, w[0]), linear(norm, rows, 5120, 0, w[2]));
        const Floats out = linear(act, rows, 2304, 0, w[1]);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned j = 0; j < 3; ++j)
                if (wire[6 * r + 2 * j] == id) {
                    const float gain = std::bit_cast<float>(wire[6 * r + 2 * j + 1]);
                    for (unsigned u = 0; u < 5120; ++u) {
                        float& p = part[std::size_t(r) * 5120 + u];
                        p = round16(p + gain * out[std::size_t(r) * 5120 + u]);
                    }
                }
    }
    return part;
}

void attention_parity(Rig& rig, const Arena& a, unsigned chats, const Floats& norm, Inputs& inputs) {
    const StageWeights w;
    const unsigned rows = 8 * chats;
    Device& d = rig.crew.dev(0);
    Floats heads;
    inputs.fill(rig.crew, a.heads, 0, 1, &heads);
    inputs.fill(rig.crew, a.kv_norm, 1, .1f);
    inputs.fill(rig.crew, a.q_norm, 1, .1f);
    for (unsigned r = 0; r < rows; ++r) d.view<int>(a.position.address, rows)[r] = int(977 * (r / 8) + r % 8 + 3);

    d.run(rig.lower(sp::Op::mla, ml::Phase::query_kv, 0, chats, 1, query_kv_args(a, w)));
    d.run(rig.lower(sp::Op::mla, ml::Phase::attention_out, 0, chats, 1, attention_out_args(a, w)));

    Floats narrow_query = linear(norm, rows, 5120, 0, w.wqa), kv = linear(norm, rows, 5120, 0, w.wkv);
    round16(narrow_query);
    round16(kv);
    for (unsigned r = 0; r < rows; ++r) normalize(&narrow_query[std::size_t(r) * 1280], 1280, d.view<Half>(a.q_norm.address, 1280));
    Floats query = linear(narrow_query, rows, 1280, 0, w.wqb);
    round16(query);
    for (unsigned r = 0; r < rows; ++r) {
        const int position = d.view<int>(a.position.address, rows)[r];
        for (unsigned q = 0; q < 16; ++q) {
            normalize(&query[std::size_t(r) * 8192 + 512 * q], 512, nullptr);
            rotate(&query[std::size_t(r) * 8192 + 512 * q], position);
        }
        normalize(&kv[std::size_t(r) * 512], 512, d.view<Half>(a.kv_norm.address, 512));
        rotate(&kv[std::size_t(r) * 512], position);
    }
    judge("query", compare(d, a.query, query));
    judge("kv", compare(d, a.kv, kv));

    // Two groups: output u of the first projection reads the heads values from 4096 * (u / 1024).
    Floats mid(std::size_t(rows) * 2048);
    for (unsigned g = 0; g < 2; ++g) {
        const Floats half = linear(heads, rows, 8192, 4096 * g, w.woa);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned u = 1024 * g; u < 1024 * (g + 1); ++u)
                mid[std::size_t(r) * 2048 + u] = round16(half[std::size_t(r) * 2048 + u]);
    }
    Floats out = linear(mid, rows, 2048, 0, w.wob);
    round16(out);
    judge("attention_out", compare(d, a.attention, out));
}

void moe_parity(Rig& rig, const Arena& a, unsigned chats, const Floats& norm, Inputs& inputs) {
    const StageWeights w;
    const unsigned rows = 8 * chats;
    const Wire wire = few_routes(rows, inputs.random);
    for (unsigned r = 0; r < 4; ++r) {
        std::memcpy(rig.crew.dev(r).at(a.routes.address, wire.size() * 4), wire.data(), wire.size() * 4);
        rig.crew.dev(r).run(rig.lower(sp::Op::moe, ml::Phase::shared, r, chats, 2, shared_args(a, w)));
        for (unsigned j = 0; j < 32; ++j)
            CHECK(rig.lower(sp::Op::moe, ml::Phase::expert, r, chats, 2, expert_args(a, 4 * j + r), 4 * j + r).empty());
    }
    Floats shared = linear(swiglu(linear(norm, rows, 5120, 0, w.gate), linear(norm, rows, 5120, 0, w.up)), rows, 576, 0, w.down);
    round16(shared);
    judge("shared expert", compare(rig.crew.dev(2), a.part, shared));

    const auto moe = quad_of(sp::Op::moe, chats, 2);
    const std::array<Bytes, 4> va{a.part.address, a.part.address, a.part.address, a.part.address};
    CHECK(!rig.lowering.collective(rig.crew, moe, false, va, 5120, rows));  // the experts, no sum
    std::array<std::vector<Half>, 4> parts;
    for (unsigned r = 0; r < 4; ++r) {
        constexpr std::array<unsigned, 4> active{2, 1, 0, 1};
        Device& d = rig.crew.dev(r);
        CHECK(d.launches == (active[r] ? 1u : 0u) && d.launched_ops == 6 * active[r] && d.chains.empty());
        d.launches = 0;
        d.launched_ops = 0;
        judge("experts card " + std::to_string(r), compare(d, a.part, expert_reference(norm, rows, wire, r, shared)));
        const Half* p = d.view<Half>(a.part.address, std::size_t(rows) * 5120);
        parts[r].assign(p, p + std::size_t(rows) * 5120);
    }
    // The same values through the ring and through the host's sum: equal bit for bit.
    auto write = quad_of(sp::Op::write_reduce, chats, 2);
    for (auto& c : write) c.outputs.push_back(a.part);
    CHECK(rig.lowering.collective(rig.crew, write, true, va, 5120, rows));
    std::vector<Half> host(parts[0].size());
    const std::array<const Half*, 4> from{parts[0].data(), parts[1].data(), parts[2].data(), parts[3].data()};
    CHECK(banz::core::host_sum_bf16(from.data(), 4, host.size(), host.data()));
    for (unsigned r = 0; r < 4; ++r)
        CHECK(!std::memcmp(rig.crew.dev(r).at(a.part.address, 2 * host.size()), host.data(), 2 * host.size()));
    std::printf("  %-16s bit equal to the host sum on 4 cards, %zu bytes\n", "ring sum", 2 * host.size());
}

void parity(unsigned chats) {
    Rig rig(chats);
    const Arena a(chats);
    rig.place(a);
    Inputs inputs(100 + chats);
    Floats norm;
    inputs.fill(rig.crew, a.norm, 0, 1, &norm);
    std::cout << "chats " << chats << ", rows " << 8 * chats << "\n";
    attention_parity(rig, a, chats, norm, inputs);
    moe_parity(rig, a, chats, norm, inputs);
}

// ---- Which experts run: against the kernels' own rule, the last of a row's pairs with the id gives its gain ----

void routes() {
    std::mt19937 random(11);
    unsigned experts = 0, repeated = 0;
    for (unsigned round = 0; round < 4000; ++round) {
        const unsigned rows = 1 + random() % 3, span = round % 2 ? 8 : 128;  // few ids: many pairs of a row collide
        Wire wire;
        for (unsigned i = 0; i < 3 * rows; ++i) {
            wire.push_back(random() % 6 ? random() % span : kNobody);
            wire.push_back(std::array{0x3f800000u, 0xbf000000u, 0u, 0x80000000u}[random() % 4]);
        }
        for (unsigned rank = 0; rank < 4; ++rank) {
            std::uint32_t want = 0;
            for (unsigned j = 0; j < 32; ++j)
                for (unsigned r = 0; r < rows; ++r) {
                    float gain = 0;
                    unsigned named = 0;
                    for (unsigned z = 0; z < 3; ++z)
                        if (wire[6 * r + 2 * z] == 4 * j + rank) {
                            gain = std::bit_cast<float>(wire[6 * r + 2 * z + 1]);
                            ++named;
                        }
                    want |= gain != 0 ? 1u << j : 0u;
                    repeated += named > 1;
                }
            CHECK(ml::active_experts(wire, rows, rank) == want);
            experts += unsigned(std::popcount(want));
        }
    }
    CHECK(experts > 1000 && repeated > 1000);
    std::cout << "routes: 16000 tables, " << experts << " active experts, " << repeated << " rows naming one twice\n";
}

// ---- The ring sum against the host's, over the drafter's own payloads ----

void sums() {
    Rig rig;
    std::mt19937 random(7);
    for (const unsigned chats : kLoads) {
        for (const unsigned count : {5120u * chats, 7 * 5120u * chats, 8 * 5120u * chats}) {
            Arena a(16);
            rig.place(a);
            std::array<std::vector<Half>, 4> parts;
            std::array<const Half*, 4> from{};
            for (unsigned r = 0; r < 4; ++r) {
                parts[r].resize(count);
                // Any finite pattern: subnormals, both zeros and values that overflow or cancel in the sum.
                for (auto& x : parts[r])
                    do x = Half(random());
                    while ((x & 0x7f80) == 0x7f80);
                parts[r][0] = 0x8000;
                std::memcpy(rig.crew.dev(r).at(a.part.address, 2 * count), parts[r].data(), 2 * count);
                from[r] = parts[r].data();
            }
            std::vector<Half> host(count);
            CHECK(banz::core::host_sum_bf16(from.data(), 4, count, host.data()));
            CHECK(host[0] == 0x8000);
            auto q = quad_of(sp::Op::mla, chats, 0);
            CHECK(rig.lowering.collective(rig.crew, q, true, {a.part.address, a.part.address, a.part.address, a.part.address},
                                          5120, count / 5120));
            for (unsigned r = 0; r < 4; ++r) CHECK(!std::memcmp(rig.crew.dev(r).at(a.part.address, 2 * count), host.data(), 2 * count));
        }
    }
    CHECK(rig.lowering.counters.chain_sums == 3 * kLoads.size() && rig.lowering.counters.host_sums == 0);
    for (unsigned r = 0; r < 4; ++r) CHECK(rig.crew.members[r]->roce_ksob.waits == 3 * kLoads.size());
    std::cout << "ring sums: " << 3 * kLoads.size() << " payloads of 10240 to 1310720 bytes, every word equal on 4 cards\n";
}

// ---- Refusals ----

bool throws(const std::function<void()>& f, std::string_view part) {
    try {
        f();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(part) != std::string_view::npos) return true;
        std::cerr << "got: " << e.what() << "\n";
    }
    return false;
}
void refused_installs() {
    for (const char* v : {"", "0", "2", "1 ", " 1", "01", "true", "on"}) CHECK(!ml::switch_on(v));
    CHECK(!ml::switch_on(nullptr) && ml::switch_on("1"));

    auto attempt = [](Crew& crew, std::string_view why, const std::string& dir, unsigned capacity = 16, bool wanted = true) {
        Lowering l;
        l.install(crew, dir, allocations(), capacity, 129280, wanted);
        CHECK(!l.active() && l.refusal().find(why) != std::string::npos);
        Ops ops;
        const Arena a(1);
        const auto args = shared_args(a, StageWeights{});
        CHECK(!l.lower(ops, call_of(sp::Op::moe, 0, 1, 0), unsigned(ml::Phase::shared), 8, args, 0) && ops.empty());
        CHECK(!l.collective(crew, quad_of(sp::Op::moe, 1, 0), true, {256, 256, 256, 256}, 5120, 8));
        for (unsigned r = 0; r < 4; ++r) CHECK(!crew.dev(r).allocs && !l.resident(r) && !crew.members[r]->roce_ksob.calls);
    };
    const std::string dir = elf_dir().string();
    Crew crew;
    attempt(crew, "", dir, 16, false);
    attempt(crew, "missing or incompatible", dir + "/nowhere");
    attempt(crew, "chats or vocabulary", dir, 0);
    attempt(crew, "chats or vocabulary", dir, 17);
    // The margin is exact: one byte less than 4 GiB left over refuses.
    const auto memory = allocations()[0];
    const Bytes need = memory.memory.pack + memory.arena_bytes + memory.memory.other_peak + ml::region_bytes(128) +
                       ml::scalar_bytes(128) + ml::kMinFreeHbm;
    crew.free = need - 1;
    attempt(crew, "4.0 GiB", dir);
    crew.free = need;
    {
        Lowering l;
        l.install(crew, dir, allocations(), 16, 129280, true);
        CHECK(l.active());
    }
    for (unsigned r = 0; r < 4; ++r) CHECK(!crew.dev(r).allocs);
    crew.dev(2).fail_alloc = true;
    attempt(crew, "workspace", dir);
    crew.dev(2).fail_alloc = false;
    crew.dev(3).skew = 128;
    attempt(crew, "workspace", dir);

    PlainCrew plain;
    for (auto& m : plain.members) m = std::make_unique<PlainCrew::Member>();
    Lowering l;
    l.install(plain, dir, allocations(), 16, 129280, true);
    CHECK(!l.active() && l.refusal().find("no free HBM gauge") != std::string::npos);
    std::string why = ml::sum_refusal(plain, {256, 256, 256, 256}, 5120);
    CHECK(why == "no in-chain ring on this crew");
}
void refused_phases() {
    Rig rig;
    const Arena a(1);
    const StageWeights w;
    auto refuse = [&](std::string_view why, ml::Phase phase, std::vector<sp::View> args, unsigned rows = 8, unsigned extra = 0,
                      unsigned rank = 0) {
        Ops ops;
        CHECK(!rig.lowering.lower(ops, call_of(sp::Op::mla, rank, 1, 0), unsigned(phase), rows, args, extra) && ops.empty());
        if (rig.lowering.refusal().find(why) == std::string::npos) throw std::runtime_error("got " + rig.lowering.refusal());
    };
    auto changed = [](std::vector<sp::View> v, std::size_t i, auto edit) {
        edit(v[i]);
        return v;
    };
    Ops none;
    CHECK(!rig.lowering.lower(none, call_of(sp::Op::mla, 0, 1, 0), 8, 8, query_kv_args(a, w), 0));  // sparse attention
    CHECK(rig.lowering.counters.phases_scalar == 0);
    for (const Bytes shift : {2, 128}) {
        refuse("misaligned", ml::Phase::query_kv, changed(query_kv_args(a, w), 4, [&](auto& v) { v.address += shift; }));
        refuse("misaligned", ml::Phase::attention_out, changed(attention_out_args(a, w), 5, [&](auto& v) { v.address += shift; }));
        refuse("misaligned", ml::Phase::shared, changed(shared_args(a, w), 0, [&](auto& v) { v.address += shift; }));
        refuse("misaligned", ml::Phase::expert, changed(expert_args(a, 0), 8, [&](auto& v) { v.address += shift; }));
    }
    refuse("misaligned", ml::Phase::shared, changed(shared_args(a, w), 0, [](auto& v) { v.address = 0; }));
    refuse("inside the lowering workspace", ml::Phase::shared,
           changed(shared_args(a, w), 7, [&](auto& v) { v.address = rig.region(0) + ml::kCodeBytes; }));
    refuse("shape", ml::Phase::query_kv, changed(query_kv_args(a, w), 0, [](auto& v) { v.shape.width = 5000; }));
    refuse("shape", ml::Phase::query_kv, changed(query_kv_args(a, w), 10, [](auto& v) { v.shape.height = 7; }));
    refuse("shape", ml::Phase::attention_out, changed(attention_out_args(a, w), 1, [](auto& v) { v.shape.height = 2047; }));
    refuse("shape", ml::Phase::shared, changed(shared_args(a, w), 2, [](auto& v) { v.shape.height = 17; }));
    refuse("shape", ml::Phase::expert, changed(expert_args(a, 0), 3, [](auto& v) { v.shape.width = 80; }));
    refuse("lowering call", ml::Phase::shared, shared_args(a, w), 16);
    refuse("expert of another card", ml::Phase::expert, expert_args(a, 1), 8, 1);

    // A refused expert leaves every later one scalar, so none runs twice and none is lost.
    for (unsigned j = 0; j < 2; ++j) CHECK(rig.lower(sp::Op::moe, ml::Phase::expert, 0, 1, 0, expert_args(a, 4 * j), 4 * j).empty());
    refuse("misaligned", ml::Phase::expert, changed(expert_args(a, 8), 2, [](auto& v) { v.address += 2; }), 8, 8);
    for (unsigned j = 3; j < 32; ++j) refuse("earlier expert", ml::Phase::expert, expert_args(a, 4 * j), 8, 4 * j);
    rig.place(a);
    for (unsigned r = 0; r < 4; ++r) rig.crew.dev(r).execute = false;
    auto* wire = rig.crew.dev(0).view<std::uint32_t>(a.routes.address, 48);
    for (unsigned i = 0; i < 24; ++i) {
        wire[2 * i] = 4 * (i % 12);
        wire[2 * i + 1] = std::bit_cast<std::uint32_t>(1.f);
    }
    const std::array<Bytes, 4> va{a.part.address, a.part.address, a.part.address, a.part.address};
    CHECK(!rig.lowering.collective(rig.crew, quad_of(sp::Op::moe, 1, 0), false, va, 5120, 8));
    CHECK(rig.crew.dev(0).launches == 1 && rig.crew.dev(0).launched_ops == 12);

    // The hbm_shared budget: more stages than any drafter has, until the cap refuses.
    unsigned kept = 0;
    for (; kept < 100000; ++kept) {
        Ops ops;
        const auto call = call_of(sp::Op::mla, 1, 1, int(kept));
        if (!rig.lowering.lower(ops, call, unsigned(ml::Phase::query_kv), 8, query_kv_args(a, w), 0)) break;
    }
    CHECK(rig.lowering.refusal() == "hbm_shared budget" && rig.lowering.command_bytes(1) <= ml::kHbmSharedCap);
    CHECK(rig.lowering.command_bytes(1) > ml::kHbmSharedCap - (Bytes(1) << 20));
    std::cout << "hbm_shared cap refuses after " << kept << " kept query chains\n";
}
void refused_sums() {
    Rig rig;
    Arena a(1);
    rig.place(a);
    const std::array<Bytes, 4> va{a.part.address, a.part.address, a.part.address, a.part.address};
    auto q = quad_of(sp::Op::mla, 1, 0);
    std::uint64_t refusals = 0;
    auto refuse = [&](std::string_view why, std::array<Bytes, 4> at, unsigned width, unsigned rows) {
        CHECK(!rig.lowering.collective(rig.crew, q, true, at, width, rows));
        if (rig.lowering.refusal() != why) throw std::runtime_error("got " + rig.lowering.refusal());
        CHECK(rig.lowering.counters.host_sums == ++refusals && rig.lowering.counters.chain_sums == 0);
        for (auto& m : rig.crew.members) CHECK(m->roce_ksob.calls == 0);
    };
    auto off = va;
    off[2] += 2;
    refuse("misaligned sum buffer", off, 5120, 8);
    off[2] = 0;
    refuse("misaligned sum buffer", off, 5120, 8);
    refuse("payload over the cap", va, 5120, 129);
    refuse("payload over the cap", va, 5120, 0);
    refuse("ring not ready for this size", va, 1024, 1);
    auto& ring = rig.crew.members[3]->roce_ksob;
    ring.ready = false;
    refuse("ring not ready for this size", va, 5120, 8);
    ring.ready = true;
    ring.world = 2;
    refuse("ring is not this crew's", va, 5120, 8);
    ring.world = 4;
    ring.self = 1;
    refuse("ring is not this crew's", va, 5120, 8);
    ring.self = 3;
    q = quad_of(sp::Op::translate, 1, 0);
    refuse("sum is not in place", va, 5120, 8);  // no output at the summed address
    // The production driver before its bring-up.
    RealRank real;
    CHECK(!real.roce_ksob.supports_op("mixer_allreduce", ge::kTpcDtBf16, 81920));

    // Once started, a sum or an expert launch that fails is an error, never a second try on the host.
    q = quad_of(sp::Op::mla, 1, 0);
    ring.fail = true;
    CHECK(throws([&] { rig.lowering.collective(rig.crew, q, true, va, 5120, 8); }, "in-chain sum: injected"));
    ring.fail = false;
    CHECK(rig.lowering.counters.chain_sums == 0 && rig.lowering.counters.host_sums == refusals);

    Device& d = rig.crew.dev(1);
    d.execute = false;
    for (unsigned id = 1; id < 128; id += 4)
        CHECK(rig.lower(sp::Op::moe, ml::Phase::expert, 1, 1, 0, expert_args(a, id), id).empty());
    auto* wire = d.view<std::uint32_t>(a.routes.address, 48);
    auto run = [&] { rig.lowering.collective(rig.crew, quad_of(sp::Op::moe, 1, 0), false, va, 5120, 8); };
    wire[0] = 9;
    wire[1] = std::bit_cast<std::uint32_t>(1.f);
    for (bool Device::* fault : {&Device::fail_read, &Device::fail_prepare, &Device::fail_launch}) {
        d.*fault = true;
        CHECK(throws(run, "routed experts: card 1") && d.chains.empty() && d.launches == 0);
        d.*fault = false;
    }
    wire[0] = 128;
    CHECK(throws(run, "invalid expert id or gain"));
    wire[0] = 9;
    wire[1] = 0x7fc00000u;
    CHECK(throws(run, "invalid expert id or gain"));
    wire[1] = std::bit_cast<std::uint32_t>(1.f);
    run();
    CHECK(d.launches == 1 && d.launched_ops == 6);
}
void refusals() {
    refused_installs();
    refused_phases();
    refused_sums();
    std::cout << "refusals: installs, phases, sums and started work all fail closed\n";
}

// ---- Bytes, steps and time ----

// The scalar lowering's step for a phase: the same tensors, one box a row.
ge::ChainOpSpec scalar_step(unsigned phase, unsigned rows, const std::vector<sp::View>& args) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.tpc.kernel_text_hbm_va = kArena;
    op.tpc.grid_size[0] = rows;
    op.tpc.srfs = {ml::kMagic, phase, 0, rows / 8, 0, 0, 0, 0, 129280};
    for (const auto& v : args) {
        const auto b = ml::buffer(v);
        op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(b.va, b.kind == ml::Kind::bf16 ? ge::kTpcDtBf16 : ge::kTpcDtInt32, b.w, b.h));
    }
    return op;
}
struct Usage {
    unsigned chats{}, active{};  // experts on the busiest card
    Bytes packed{}, expanded{}, chains{}, scalar_chains{};
    std::size_t expert_steps{}, fixed_steps{}, scalar_steps{};
};
Usage usage(Rig& rig, unsigned chats) {
    const Arena a(chats);
    const StageWeights w;
    const unsigned rows = 8 * chats;
    rig.place(a);
    // Three distinct experts of 128 a row, uniformly: more spread than a trained router, so an upper estimate.
    std::mt19937 random(chats);
    Wire wire;
    for (unsigned r = 0; r < rows; ++r) {
        std::set<std::uint32_t> ids;
        while (ids.size() < 3) ids.insert(random() % 128);
        for (const auto id : ids) {
            wire.push_back(id);
            wire.push_back(std::bit_cast<std::uint32_t>(.5f));
        }
    }
    Usage u;
    u.chats = chats;
    std::vector<ge::ChainOpSpec> scalar_attention{scalar_step(7, rows, query_kv_args(a, w)),
                                                  scalar_step(9, rows, attention_out_args(a, w))};
    std::vector<ge::ChainOpSpec> scalar_moe{scalar_step(18, rows, shared_args(a, w))};
    for (unsigned r = 0; r < 4; ++r) {
        Device& d = rig.crew.dev(r);
        d.execute = false;
        d.launched_ops = 0;
        std::memcpy(d.at(a.routes.address, wire.size() * 4), wire.data(), wire.size() * 4);
        std::size_t fixed = 0;
        for (int stage = 0; stage < 3; ++stage) {
            fixed += rig.lower(sp::Op::mla, ml::Phase::query_kv, r, chats, stage, query_kv_args(a, w)).size();
            fixed += rig.lower(sp::Op::mla, ml::Phase::attention_out, r, chats, stage, attention_out_args(a, w)).size();
            fixed += rig.lower(sp::Op::moe, ml::Phase::shared, r, chats, stage, shared_args(a, w)).size();
            for (unsigned j = 0; j < 32; ++j) {
                rig.lower(sp::Op::moe, ml::Phase::expert, r, chats, stage, expert_args(a, 4 * j + r), 4 * j + r);
                if (r == 0 && stage == 0) scalar_moe.push_back(scalar_step(19, rows, expert_args(a, 4 * j)));
            }
        }
        u.chains = rig.lowering.command_bytes(r);
        u.fixed_steps = fixed;
    }
    u.scalar_chains = 3 * (ml::chain_bytes(scalar_attention) + ml::chain_bytes(scalar_moe));
    u.scalar_steps = 3 * (scalar_attention.size() + scalar_moe.size());
    const std::array<Bytes, 4> va{a.part.address, a.part.address, a.part.address, a.part.address};
    CHECK(!rig.lowering.collective(rig.crew, quad_of(sp::Op::moe, chats, 0), false, va, 5120, rows));
    for (unsigned r = 0; r < 4; ++r) {
        const auto active = unsigned(std::popcount(ml::active_experts(wire, rows, r)));
        CHECK(rig.crew.dev(r).launched_ops == 6 * active);
        u.active = std::max(u.active, active);
    }
    const auto e = StageWeights::expert(0);
    for (const auto& p : e) {
        u.packed += u.active * (p.weight_bytes() + p.scale_bytes());
        u.expanded += u.active * Bytes(2) * p.k * p.n;
    }
    u.expert_steps = 6 * u.active;
    return u;
}

// Median microseconds a phase took on a card, one chat, vocabulary 80, weights in SRAM (the live drafter keeps them in
// HBM, so these are low), and what grows with the chats: `boxes` index space members a chat on 24 cores, over a fixed
// part (`steady`: launch, or launch plus weight unpacking for the lowered phases).
struct Measured {
    unsigned phase, calls, boxes;
    double us, steady;
};
constexpr double kLaunchUs = 14.3;
constexpr Measured kPhases[]{
    {1, 1, 1, 74.82, kLaunchUs},    {2, 1, 1, 14.43, kLaunchUs},     {3, 1, 8, 14.30, kLaunchUs},   {4, 3, 1, 15.71, kLaunchUs},
    {5, 3, 1, 15.13, kLaunchUs},    {6, 3, 200, 113.46, kLaunchUs},  {7, 3, 136, 547.47, 354.0},    {8, 3, 128, 216.22, kLaunchUs},
    {9, 3, 8, 352.86, 352.86},      {10, 3, 320, 51.87, kLaunchUs},  {11, 2, 8, 35.42, kLaunchUs},  {12, 2, 8, 15.88, kLaunchUs},
    {14, 2, 8, 35.06, kLaunchUs},   {15, 2, 8, 14.38, kLaunchUs},    {16, 2, 8, 17.71, kLaunchUs},  {17, 3, 200, 130.88, kLaunchUs},
    {18, 3, 72, 244.18, 229.8},     {20, 3, 320, 51.21, kLaunchUs},  {21, 1, 8, 15.72, kLaunchUs},  {23, 1, 1, 14.97, kLaunchUs},
    {24, 1, 8, 15.06, kLaunchUs},   {25, 7, 1, 36.59, kLaunchUs},
};
constexpr double kExpertFixedUs = 91.93, kExpertUs = 473.23;  // measured dispatch: 565.15 for one, 1511.61 for three
constexpr double kExpertRowUs = (28.66 - kLaunchUs) + (29.69 - kLaunchUs);  // activation and accumulation, a chat's rows
constexpr std::array<double, 5> kActive{3.17, 10.92, 18.11, 22.85, 25.97};  // busiest card, drafter simulation
constexpr double kLiveDraftMs = 83956.914 / 242;  // live run on the matrix lowering this lane's phases match
constexpr double kDotFloorMs = 123.0 + 2 * 6.8;   // a chat's full vocabulary dots: 5120 dependent adds of 4 cycles

double phase_us(const Measured& p, unsigned chats) {
    const double passes = std::ceil(p.boxes * chats / 24.0) / std::ceil(p.boxes / 24.0);
    return p.steady + (p.us - p.steady) * passes;
}
// The 21 sums of a draft: 12 of a hidden row for every token, 8 of one hidden row, one of seven rows, a chat.
template<class Cost>
double sums_ms(unsigned chats, const Cost& cost) {
    return (12 * cost(81920.0 * chats) + 8 * cost(10240.0 * chats) + cost(71680.0 * chats)) / 1000;
}
double ring_us(double bytes) {
    constexpr double kWake = 10;  // assumed: handing the call to four card threads
    const double kib = bytes / 1024;
    if (kib <= 8) return kWake + 13.4;
    if (kib <= 128) return kWake + 13.4 + (kib - 8) * (28.8 - 13.4) / 120;
    return kWake + 28.8 + (kib - 128) * (42.0 - 28.8) / 352;
}
double host_us(double bytes) {  // four reads and four writes one after another, 20 GB/s assumed, then the CPU's sum
    return 8 * (10.25 + bytes / 20e3) + 4 * bytes / 20e3;
}
struct Draft {
    double attention{}, moe{}, other{}, ring{}, host{}, lane{};
};
Draft draft(unsigned chats, double active) {
    Draft d;
    for (const auto& p : kPhases) {
        const double ms = p.calls * phase_us(p, chats) / 1000;
        (p.phase >= 7 && p.phase <= 9 ? d.attention : p.phase == 18 ? d.moe : d.other) += ms;
    }
    d.moe += 3 * (kExpertFixedUs + active * (kExpertUs + kExpertRowUs * (chats - 1))) / 1000;
    d.ring = sums_ms(chats, ring_us);
    d.host = sums_ms(chats, host_us);
    d.lane = d.attention + d.moe + d.ring;
    return d;
}

struct Model {
    std::array<Usage, 5> use;
    std::array<double, 5> total{}, floor{}, lane{}, saved{};
    Bytes all_batches = 0;
    double delta_mib = 0;
};
Model model() {
    constexpr double kMib = 1024.0 * 1024.0;
    Model m;
    for (std::size_t i = 0; i < kLoads.size(); ++i) {
        Rig rig;
        m.use[i] = usage(rig, kLoads[i]);
    }
    {
        Rig rig;  // every batch size a crew may see, all kept
        for (unsigned chats = 1; chats <= 16; ++chats) usage(rig, chats);
        for (unsigned r = 0; r < 4; ++r) m.all_batches = std::max(m.all_batches, rig.lowering.command_bytes(r));
        CHECK(m.all_batches <= ml::kHbmSharedCap && rig.lowering.counters.phases_scalar == 0);
    }
    // What the live draft took beyond the measured phases, given to the vocabulary dots that no card test ran full size.
    const Draft one = draft(1, kActive[0]);
    const double rest = kLiveDraftMs - (one.attention + one.moe + one.other + one.host);
    CHECK(rest > kDotFloorMs);
    std::printf("beyond the measured phases at one chat: %.1f ms, at least %.1f ms of it vocabulary dots\n", rest, kDotFloorMs);
    std::printf("%5s %7s %11s %12s %6s %12s %12s | %9s %8s %8s %8s %9s %9s\n", "chats", "active", "packed B", "expanded B", "steps",
                "commands B", "scalar B", "attention", "experts", "ring", "lane ms", "floor ms", "draft ms");
    for (std::size_t i = 0; i < kLoads.size(); ++i) {
        const Usage& u = m.use[i];
        const Draft d = draft(u.chats, kActive[i]);
        const double phases = d.lane + d.other;
        m.lane[i] = d.lane;
        m.floor[i] = phases + kDotFloorMs * u.chats;
        m.total[i] = phases + rest * u.chats;
        m.saved[i] = d.host - d.ring;
        m.delta_mib = std::max(m.delta_mib, (double(u.chains) - double(u.scalar_chains)) / kMib);
        std::printf("%5u %7u %11llu %12llu %6zu %12llu %12llu | %9.2f %8.2f %8.2f %8.2f %9.1f %9.1f\n", u.chats, u.active,
                    (unsigned long long)u.packed, (unsigned long long)u.expanded, u.fixed_steps + u.expert_steps,
                    (unsigned long long)u.chains, (unsigned long long)u.scalar_chains, d.attention, d.moe, d.ring, d.lane, m.floor[i],
                    m.total[i]);
    }
    std::printf("commands of all 16 batch sizes: %.2f MiB of %.0f MiB\n", double(m.all_batches) / kMib, double(ml::kHbmSharedCap) / kMib);
    return m;
}

void write_metrics(const char* path, const Model& m) {
    constexpr double kGib = 1024.0 * 1024.0 * 1024.0, kMib = 1024.0 * 1024.0;
    const double free_live = 3.62 - double(ml::region_bytes(128)) / kGib;
    std::ofstream out(path);
    out.precision(8);
    const char* sep = "";
    auto put = [&](const std::string& key, const auto& value) {
        out << sep << "  \"" << key << "\": " << value;
        sep = ",\n";
    };
    auto each = [&](const std::string& key, const auto& of) {
        for (std::size_t i = 0; i < kLoads.size(); ++i) put(key + "_" + std::to_string(kLoads[i]) + "c", of(i));
    };
    out << "{\n";
    put("lane", "\"L12\"");
    put("status", "\"GREEN\"");
    put("mme_descs_validated", totals.descriptors);
    put("parity_min_cosine", totals.min_cosine);
    put("nan_inf_count", totals.nan_inf);
    each("draft_ms", [&](std::size_t i) { return std::round(m.total[i] * 10) / 10; });
    put("hbm_shared_delta_mib", std::round(m.delta_mib * 1000) / 1000);
    put("free_hbm_gib_est", std::round(free_live * 100) / 100);
    put("go_for_mme_lowering", m.total[0] <= 7.0 ? "true" : "false");
    put("tests_passed", totals.passed);
    put("tests_failed", 0);
    put("draft_ms_basis", "\"computed, not measured: earlier card medians at vocabulary 80 on the live matrix lowering, "
                          "plus this lane's ring sums, with the rest of the live 347 ms draft scaled by chats\"");
    each("draft_floor_ms", [&](std::size_t i) { return std::round(m.floor[i] * 10) / 10; });
    each("lane_ms", [&](std::size_t i) { return std::round(m.lane[i] * 100) / 100; });
    each("ring_saves_ms", [&](std::size_t i) { return std::round(m.saved[i] * 100) / 100; });
    each("active_experts_busiest_card", [&](std::size_t i) { return m.use[i].active; });
    each("active_packed_bytes", [&](std::size_t i) { return m.use[i].packed; });
    each("active_expanded_bytes", [&](std::size_t i) { return m.use[i].expanded; });
    each("lowered_steps", [&](std::size_t i) { return m.use[i].fixed_steps + m.use[i].expert_steps; });
    put("hbm_shared_all_batches_mib", std::round(double(m.all_batches) / kMib * 1000) / 1000);
    put("hbm_region_mib", std::round(double(ml::region_bytes(128)) / kMib * 1000) / 1000);
    put("free_hbm_guard_admits_live_settings", free_live >= 4.0 ? "true" : "false");
    out << "\n}\n";
    CHECK(out.good());
}

#ifdef BANZ_DSPINE2_GLUED
// ---- The call sites: the drafter's whole graph through the compile header, with the switch as the process has it ----

namespace d2 = banz::dsv41::dspine2;
using Backend = d2::Dsv41DSpine2Backend;
struct Seam {
    static constexpr sp::Settings settings{129280, 128799, 126, 16, 4, 16};
    Crew crew;
    std::array<d2::State, 4> states{};
    std::array<d2::Allocation, 4> alloc{};
    d2::lower::Binding<Crew> binding;
    std::vector<sp::Quad> graph;
    std::string err;

    Seam(unsigned chats, const std::filesystem::path& objects) {
        const auto scratch = sp::Scratch::plan(settings.capacity);
        for (unsigned r = 0; r < 4; ++r) {
            const Bytes payload = (1 + 4 * Bytes(r)) << 32, arena = payload + (Bytes(1) << 32);
            Device& d = crew.dev(r);
            d.execute = false;
            d.regions.push_back({arena, std::make_shared<std::vector<unsigned char>>(scratch.bytes, (unsigned char)0)});
            sp::for_each_weight(r, [&](const std::string& key, const sp::Spec& spec, unsigned) {
                auto& at = states[r].header.data_bytes;
                states[r].tensors.push_back({key, std::string(spec.dtype), at, spec.size()});
                at = (at + spec.size() + 255) & ~Bytes(255);
            });
            alloc[r] = {payload, arena, scratch.bytes, {}};
            alloc[r].memory.pack = states[r].header.data_bytes;
            sp::detail::Graph(graph, sp::Rank::loaded(states[r], payload, arena, scratch.bytes, {}), r, scratch, chats);
        }
        if (binding.install(crew, objects, states, alloc, settings, err)) return;
        if (err.find("incompatible ELF") != std::string::npos) throw Skip(err);
        throw std::runtime_error(err);
    }
    d2::lower::Plan compile(const sp::Quad& q) {
        auto lane = [&](unsigned r) {
            Rank& m = *crew.members[r];
            return Backend::Lane<Rank>{m, m.card.device, m.driver, m.mtp_compact_moe, *m.reduce};
        };
        auto plan = d2::dspine2_compile(crew, {lane(0), lane(1), lane(2), lane(3)}, q, err);
        if (plan.steps.empty()) throw std::runtime_error(err);
        return plan;
    }
};
bool summed(sp::Op op) {
    using enum sp::Op;
    return op == aux_reduce || op == context || op == mla || op == moe || op == translate || op == expectation ||
           op == write_reduce || op == tail_reduce;
}
struct Seen {
    std::map<unsigned, unsigned> scalar, lowered;  // steps on card 0 by kernel phase
    unsigned lowered_gemms = 0, sums = 0;
    Bytes sum_bytes = 0;
};
template<class Seam>
void look(Seam& s, const Ops& ops, Seen& seen) {
    if constexpr (requires { s.binding.mme; }) for (const auto& op : ops) {
        if (op.engine_group == ge::kScalGroupMme) {
            for (const auto& [shape, made] : s.binding.mme.descriptors().all()) seen.lowered_gemms += op.mme_tmpl == &made;
        } else {
            ++(op.tpc.kernel_text_hbm_va == s.binding.code(0) ? seen.scalar : seen.lowered)[op.tpc.srfs.at(1)];
        }
    }
}
// Four parts whose left to right sum is 2: a pairwise sum would give another value.
void run_sum(Seam& s, const sp::Quad& q, const Backend::Boundary& boundary, const d2::lower::Plan& plan, Seen& seen) {
    constexpr std::array<Half, 4> parts{0x4f80, 0x3f80, 0xcf80, 0x4000};
    const bool hidden = q[0].op == sp::Op::mla || q[0].op == sp::Op::moe;
    std::array<Bytes, 4> at{};
    std::size_t count = 0;
    for (unsigned r = 0; r < 4; ++r) {
        at[r] = q[r].outputs[0].address;
        count = std::size_t(q[r].outputs[0].shape.width) * q[r].outputs[0].shape.height;
        if (hidden) {  // the partial is the third tensor of the call's closing step
            const auto& t = std::get<d2::lower::Plan::Local>(plan.steps.back())[r].ops.at(0).tpc.tensors.at(2);
            at[r] = Bytes(t.base_addr_high) << 32 | t.base_addr_low;
            count = std::size_t(5120) * 8 * q[0].chats;
        }
        std::fill_n(s.crew.dev(r).view<Half>(at[r], count), count, parts[r]);
    }
    std::array<sp::Chat, 16> chats{};
    if (!boundary(q, sp::BatchViews{}, Backend::Chats(chats).first(q[0].chats), s.settings.mask, s.err)) throw std::runtime_error(s.err);
    for (unsigned r = 0; r < 4; ++r) {
        const Half* got = s.crew.dev(r).view<Half>(at[r], count);
        CHECK(std::all_of(got, got + count, [](Half x) { return x == 0x4000; }));
    }
    ++seen.sums;
    seen.sum_bytes += 2 * count;
}
// Every call of the graph compiled, every sum run once: all of them on the ring, or none.
template<class Seam>
Seen walk(Seam& s, unsigned chats, bool on) {
    Seen seen;
    for (const auto& q : s.graph) {
        if (q[0].kernel()) continue;
        const auto plan = s.compile(q);
        const Backend::Boundary* boundary = nullptr;
        for (const auto& step : plan.steps) {
            if (const auto* local = std::get_if<d2::lower::Plan::Local>(&step)) look(s, (*local)[0].ops, seen);
            else boundary = &std::get<Backend::Boundary>(step);
        }
        if (summed(q[0].op)) run_sum(s, q, *boundary, plan, seen);
    }
    CHECK(seen.sums == 21 && seen.sum_bytes == Bytes(1136640) * chats);
    for (unsigned r = 0; r < 4; ++r) {
        CHECK(s.crew.members[r]->roce_ksob.calls == (on ? 21u : 0u));
        CHECK(s.crew.dev(r).launches == 0);  // no row was routed: gains of zero
    }
    std::cout << "chats " << chats << ", switch " << on << ": 21 sums of " << seen.sum_bytes << " bytes "
              << (on ? "on the ring\n" : "on the host\n");
    return seen;
}
template<class Seam>
void owned_seam(Seam& s, unsigned chats, bool on) {
    CHECK(s.binding.mme.active() == on && s.binding.bytes(16) <= ml::scalar_bytes(128));
    for (unsigned r = 0; r < 4; ++r) {
        CHECK(s.crew.dev(r).allocs == (on ? 2u : 1u));
        CHECK(s.binding.resident(r) == s.binding.bytes(16) + (on ? ml::region_bytes(128) : 0));
    }
    Seen seen = walk(s, chats, on);
    // Scalar steps of a draft by phase, 1 to 26. The switch moves four phases, all of their steps and nothing else.
    constexpr std::array<unsigned, 27> steps{0, 1, 0, 1, 1, 1, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 3, 3, 96, 3, 1, 1, 1, 1, 7, 7};
    for (unsigned phase = 1; phase < steps.size(); ++phase) {
        if (phase >= 2 && phase <= 5) continue;  // several forms of the copies, checked by their own tests
        const unsigned got = seen.scalar[phase], want = on && ml::lowers(phase) ? 0 : steps[phase];
        if (got != want) throw std::runtime_error("phase " + std::to_string(phase) + " has " + std::to_string(got) + " scalar steps");
    }
    if (on) {
        // Three stages: joined unpacks 42, single unpacks 27, query finishes 32 and 33, shared activation 35.
        CHECK((seen.lowered == std::map<unsigned, unsigned>{{27, 12}, {32, 3}, {33, 3}, {35, 3}, {42, 6}}));
        CHECK(seen.lowered_gemms == 21 && s.binding.mme.counters.phases_scalar == 0);
        CHECK(s.binding.mme.counters.chain_sums == 21 && s.binding.mme.counters.host_sums == 0);
    } else {
        CHECK(seen.lowered.empty() && seen.lowered_gemms == 0);
    }
    std::cout << "  " << seen.lowered_gemms << " lowered GEMMs a draft\n";
}
// Two kinds of glue: a binding that owns the lowering, or one whose phases already run on the matrix engine and that
// only sends its sums to the ring.
template<class Seam>
void seam(unsigned chats, const std::filesystem::path& objects) {
    const bool on = ml::enabled();
    Seam s(chats, objects);
    if constexpr (requires { s.binding.mme; }) owned_seam(s, chats, on);
    else walk(s, chats, on);
}
void glue(const std::filesystem::path& objects) {
    std::filesystem::create_directories(objects);
    constexpr auto kReplace = std::filesystem::copy_options::overwrite_existing;
    for (const auto& file : std::filesystem::directory_iterator(elf_dir()))
        if (file.path().filename().string().find("dspine2") != std::string::npos)
            std::filesystem::copy_file(file, objects / file.path().filename(), kReplace);
    for (const char* name : d2::kLoweringElfs)  // one no release holds: any loadable object, nothing runs it
        if (const auto to = objects / (std::string(name) + ".o"); !std::filesystem::exists(to))
            std::filesystem::copy_file(elf_dir() / (std::string(ml::kImages[0]) + ".o"), to);
    for (const unsigned chats : {1u, 16u}) seam<Seam>(chats, objects);
}
#endif

int run(int argc, char** argv) {
    const std::string section = argc > 1 ? argv[1] : "all";
    if (elf_dir().empty() || !std::filesystem::exists(elf_dir() / (std::string(ml::kImages[0]) + ".o"))) {
        std::cout << "no kernel objects, skipped\n";
        return 77;
    }
    const bool all = section == "all";
    auto part = [&](const char* name, const auto& body) {
        if (!all && section != name) return;
        body();
        ++totals.passed;
        std::cout << "PASS " << name << std::endl;
    };
#ifdef BANZ_DSPINE2_GLUED
    if (section == "glue") {
        CHECK(argc > 2);
        part("glue", [&] { glue(argv[2]); });
        return 0;
    }
#endif
    Model numbers;
    part("descriptors", descriptors);
    part("routes", routes);
    part("sums", sums);
    part("refusals", refusals);
    part("model", [&] { numbers = model(); });
    if (all) {
        for (const unsigned chats : kLoads) part(("parity " + std::to_string(chats)).c_str(), [&] { parity(chats); });
        std::printf("least cosine %.8f, largest error %.2e of peak, %zu not finite\n", totals.min_cosine, totals.max_error, totals.nan_inf);
        if (argc > 2) write_metrics(argv[2], numbers);
    } else if (section == "parity") {
        CHECK(argc > 2);
        part("parity", [&] { parity(unsigned(std::stoul(argv[2]))); });
    }
    CHECK(totals.passed != 0);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const Skip& e) {
        std::cout << "skipped: " << e.what() << "\n";
        return 77;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
