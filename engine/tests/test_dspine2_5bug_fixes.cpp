// SPDX-License-Identifier: Apache-2.0
// The accuracy fixes of the DSpine2-b8 drafter, each against the published formula: the five on the list, and the query
// heads that replaying the real pack turned up. Four simulated ranks run the op
// streams the lowering really emits through the real kernel sources, so graph, lowering, descriptors, kernels and the
// committed store are all under test. Card timing, native matrix reduction order and TPC code generation are not.
//   fixes  <scratch folder>                       the lowering's contract, then one test a fix on made-up weights
//   replay <scratch folder> <pack> <recordings>   whole drafts on the real pack against recorded reference drafts
#include "../../tools/banz_dsv41_dspine2_port_core.hpp"
#include "../../tools/banz_dsv41_dspine2_backend.hpp"
#include "../../tools/banz_dsv41_dspine2_committed.hpp"
#include "synthetic_tpc_elf.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <random>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ds = banz::dsv41::dspine2;
namespace sp = banz::core::drafts::spine;
namespace sc = banz::core::drafts::sidecar;
using ds::Bytes;
using sp::Op;

namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what, int line, const std::string& note = {}) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s %s\n", line, what, note.c_str());
}
#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)
#define CHECK_OK(cond, note) check(static_cast<bool>(cond), #cond, __LINE__, note)
void demand(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

uint16_t to_bf16(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return std::isnan(x) ? uint16_t((u >> 16) | 64u) : uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

// ---------------------------------------------------------------- simulated card memory

struct Tensor {
    Bytes va;
    unsigned type, width, height;
};

// Separate zeroed or file backed regions with gaps between them. An access outside a region throws, as a stray DMA
// would fault. Untouched pages of a region cost no host memory, so a whole rank payload fits.
class Memory {
    struct Region {
        Bytes va, bytes;
        unsigned char* data;
    };
    std::vector<Region> regions;
    size_t last = 0;
    Bytes next;

    Bytes add(void* data, Bytes n) {
        demand(data != MAP_FAILED, "cannot map simulated memory");
        regions.push_back({next, n, static_cast<unsigned char*>(data)});
        next += ((n + 0xffff) & ~Bytes(0xffff)) + 0x10000;
        return regions.back().va;
    }

public:
    explicit Memory(Bytes base) : next(base) {}
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    ~Memory() { for (auto& r : regions) munmap(r.data, r.bytes); }

    Bytes make(Bytes n) {
        return add(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0), n);
    }
    Bytes map_file(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        demand(fd >= 0, "cannot open " + path.string());
        struct stat info {};
        const bool known = fstat(fd, &info) == 0 && info.st_size > 0;
        void* data = known ? mmap(nullptr, size_t(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        return add(data, Bytes(info.st_size));
    }
    void drop(Bytes va) {
        const auto it = std::find_if(regions.begin(), regions.end(), [&](const Region& r) { return r.va == va; });
        demand(it != regions.end(), "free of an unknown region");
        munmap(it->data, it->bytes);
        regions.erase(it);
        last = 0;
    }
    unsigned char* at(Bytes va, Bytes n) {
        const auto holds = [&](const Region& r) { return va >= r.va && va - r.va < r.bytes && n <= r.bytes - (va - r.va); };
        if (last >= regions.size() || !holds(regions[last])) {
            last = size_t(std::find_if(regions.begin(), regions.end(), holds) - regions.begin());
            demand(last < regions.size(), "access outside simulated memory at " + std::to_string(va));
        }
        return regions[last].data + (va - regions[last].va);
    }
};
}  // namespace

// ---------------------------------------------------------------- the kernel sources on the host

namespace sim {
thread_local Memory* memory = nullptr;
thread_local std::array<Tensor, 16> tensors;
thread_local int boxes = 0;

using tensor = int;
struct int5 { int x = 0, y = 0, z = 0, w = 0, v = 0; };
template<class T, int N> struct Vec {
    T lane[N];
    Vec() = default;
    Vec(T v) { std::fill_n(lane, N, v); }
    template<class S, int M> explicit Vec(const Vec<S, M>& src) {
        static_assert(sizeof(src) == sizeof(lane));
        std::memcpy(lane, src.lane, sizeof(lane));
    }
    T& operator[](int i) { return lane[i]; }
    T operator[](int i) const { return lane[i]; }
#define SIM_OP(op) friend Vec operator op(const Vec& a, const Vec& b) { \
        Vec r; for (int i = 0; i < N; ++i) r.lane[i] = T(a.lane[i] op b.lane[i]); return r; }
    SIM_OP(+) SIM_OP(-) SIM_OP(*) SIM_OP(>>) SIM_OP(<<) SIM_OP(&) SIM_OP(|) SIM_OP(^)
#undef SIM_OP
    Vec operator-() const { return Vec(T(0)) - *this; }
    Vec& operator+=(const Vec& b) { return *this = *this + b; }
    Vec& operator*=(const Vec& b) { return *this = *this * b; }
};
using float64 = Vec<float, 64>;
using uint64 = Vec<unsigned, 64>;
using int64 = Vec<int, 64>;
using bfloat128 = Vec<uint16_t, 128>;
using uchar256 = Vec<unsigned char, 256>;
struct float128 { float64 v1, v2; };
struct uint256 { uint64 v1, v2, v3, v4; };
constexpr int SW_LINEAR = 0, SW_RZ = 1, SW_RHNE = 2;
constexpr int SW_GROUP0_EN = 0, SW_GROUP1_EN = 0, SW_DUAL_GROUP0_EN = 0, SW_DUAL_GROUP1_EN = 0, SW_DUAL_GROUP2_EN = 0,
              SW_DUAL_GROUP3_EN = 0;

int to_int(float x, int mode) { return int(mode == SW_RZ ? x : std::nearbyint(x)); }
int s_convert_f32_to_i32(float x, int mode) { return to_int(x, mode); }
float s_convert_bf16_to_f32(uint16_t x) { return from_bf16(x); }
uint16_t s_convert_f32_to_bf16(float x, int) { return to_bf16(x); }
uint64 as_uint64(const int64& a) { return uint64(a); }
uint64 as_uint64(const float64& a) { return uint64(a); }
int64 as_int64(const uint64& a) { return int64(a); }
float64 as_float64(const uint64& a) { return float64(a); }
uint64 read_lane_id_4b_b() {
    uint64 a;
    std::iota(a.lane, a.lane + 64, 0u);
    return a;
}
#define SIM_SELECT(name, C, R, op) R name(const C& a, const C& b, const R& x, const R& y) { \
        R r; for (int i = 0; i < 64; ++i) r.lane[i] = a.lane[i] op b.lane[i] ? x.lane[i] : y.lane[i]; return r; }
SIM_SELECT(v_f32_sel_less_u32_b, uint64, float64, <)
SIM_SELECT(v_f32_sel_geq_u32_b, uint64, float64, >=)
SIM_SELECT(v_u32_sel_less_u32_b, uint64, uint64, <)
SIM_SELECT(v_u32_sel_eq_u32_b, uint64, uint64, ==)
SIM_SELECT(v_f32_sel_grt_f32_b, float64, float64, >)
SIM_SELECT(v_f32_sel_less_f32_b, float64, float64, <)
SIM_SELECT(v_f32_sel_eq_i32_b, int64, float64, ==)
SIM_SELECT(v_i32_sel_eq_i32_b, int64, int64, ==)
SIM_SELECT(v_i32_sel_less_i32_b, int64, int64, <)
SIM_SELECT(v_i32_sel_geq_i32_b, int64, int64, >=)
SIM_SELECT(v_i32_sel_grt_i32_b, int64, int64, >)
#undef SIM_SELECT
float64 v_f32_min_b(const float64& a, const float64& b) { return v_f32_sel_less_f32_b(a, b, a, b); }
float64 v_f32_max_b(const float64& a, const float64& b) { return v_f32_sel_grt_f32_b(a, b, a, b); }
float64 v_f32_add_b(const float64& a, const float64& b) { return a + b; }
float64 v_f32_mac_b(const float64& a, const float64& b, float64 c, int) {
    for (int i = 0; i < 64; ++i) c.lane[i] = std::fma(a.lane[i], b.lane[i], c.lane[i]);
    return c;
}
float64 v_convert_i32_to_f32_b(const int64& x, int = 0) {
    float64 y;
    std::copy_n(x.lane, 64, y.lane);
    return y;
}
int64 v_convert_f32_to_i32_b(const float64& x, int mode) {
    int64 y;
    for (int i = 0; i < 64; ++i) y.lane[i] = to_int(x.lane[i], mode);
    return y;
}
float128 convert_bfloat128_to_float128(const bfloat128& x, int) {
    uint64 a, b;
    for (int i = 0; i < 64; ++i) a.lane[i] = unsigned(x.lane[i]) << 16;
    for (int i = 0; i < 64; ++i) b.lane[i] = unsigned(x.lane[i + 64]) << 16;
    return {float64(a), float64(b)};
}
bfloat128 convert_float128_to_bfloat128(const float128& x, int) {
    bfloat128 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = to_bf16(x.v1.lane[i]);
    for (int i = 0; i < 64; ++i) r.lane[i + 64] = to_bf16(x.v2.lane[i]);
    return r;
}
uint256 convert_uchar256_to_uint256(const uchar256& x, int) {
    uint256 r;
    for (int i = 0; i < 64; ++i) {
        r.v1.lane[i] = x.lane[i];
        r.v2.lane[i] = x.lane[64 + i];
        r.v3.lane[i] = x.lane[128 + i];
        r.v4.lane[i] = x.lane[192 + i];
    }
    return r;
}
float64 v_f32_mov_group_b(const float64& x, unsigned, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[i ^ 8];
    return r;
}
struct Quarters { int from[4]; };
float64 mov_quarters(const float64& x, const Quarters& q) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[16 * q.from[i / 16] + i % 16];
    return r;
}
// Index bits 0 to 2 pick one of 8 lanes and bit 5 the group of 8 they are in, of the lane's own 16.
float64 v_f32_shuffle_b(const float64& x, const uchar256& pick, int, const float64&) {
    const int from = (pick.lane[0] & 7) + ((pick.lane[0] & 32) >> 2);
    demand(pick.lane[0] == pick.lane[255], "unexpected shuffle control");
    float64 r;
    for (int g = 0; g < 64; g += 16)
        for (int i = 0; i < 16; ++i) r.lane[g + i] = x.lane[g + from];
    return r;
}

std::array<int, 1> get_index_space_offset() { return {0}; }
std::array<int, 1> get_index_space_size() { return {boxes}; }
unsigned get_tensor_base_addr_low(int t) { return unsigned(tensors[size_t(t)].va); }
unsigned get_tensor_base_addr_high(int t) { return unsigned(tensors[size_t(t)].va >> 32); }
void set_tensor_base_addr_low(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (va & ~Bytes(0xffffffffu)) | v;
}
void set_tensor_base_addr_high(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (Bytes(v) << 32) | unsigned(va);
}
void set_dim_size(int t, int, unsigned n) { tensors[size_t(t)].width = n; }
unsigned char* gen_addr(int5 p, int t, int count = 1) {
    const auto& a = tensors[size_t(t)];
    if (p.x < 0 || p.y < 0 || unsigned(p.x + count) > a.width || unsigned(p.y) >= a.height)
        throw std::runtime_error("tensor " + std::to_string(t) + " read or written at " + std::to_string(p.x) + "," +
                                 std::to_string(p.y) + " of " + std::to_string(a.width) + "x" + std::to_string(a.height));
    const unsigned size = a.type == ge::kTpcDtBf16 ? 2u : 4u;
    return memory->at(a.va + (Bytes(p.y) * a.width + unsigned(p.x)) * size, Bytes(count) * size);
}
#define SIM_SCALAR(name, T) \
    T s_##name##_ld_g(const unsigned char* p) { T v; std::memcpy(&v, p, sizeof v); return v; } \
    void s_##name##_st_g(unsigned char* p, T v) { std::memcpy(p, &v, sizeof v); }
SIM_SCALAR(i32, int)
SIM_SCALAR(bf16, uint16_t)
SIM_SCALAR(f32, float)
#undef SIM_SCALAR
#define SIM_VECTOR(name, V, N) \
    V v_##name##_ld_tnsr_partial_b(int5 p, int t, int last, int off) { \
        V r(0); std::memcpy(r.lane + off, gen_addr(p, t, last + 1), size_t(last + 1) * sizeof r.lane[0]); return r; } \
    V v_##name##_ld_tnsr_b(int5 p, int t) { return v_##name##_ld_tnsr_partial_b(p, t, N - 1, 0); } \
    void v_##name##_st_tnsr_partial(int5 p, int t, const V& v, int last, int off) { \
        std::memcpy(gen_addr(p, t, last + 1), v.lane + off, size_t(last + 1) * sizeof v.lane[0]); } \
    void v_##name##_st_tnsr(int5 p, int t, const V& v) { v_##name##_st_tnsr_partial(p, t, v, N - 1, 0); }
SIM_VECTOR(i32, int64, 64)
SIM_VECTOR(bf16, bfloat128, 128)
SIM_VECTOR(f32, float64, 64)
#undef SIM_VECTOR

// The lowering's own kernels. A card runs one engine a rank thread here, so engine local memory is thread local.
#define MkWrA(...) 0
#define __local__ thread_local
#define v_f32_mov_dual_group_all_b(x, mask, a, b, c, d, write, old) mov_quarters(x, Quarters{{a, b, c, d}})
#define main run
namespace p0 {
#include <banz_dsv41_dspine2_b8_p0.c>
}
#undef GROUP
namespace p1 {
#include <banz_dsv41_dspine2_b8_p1.c>
}
#undef GROUP
namespace p2 {
#include <banz_dsv41_dspine2_b8_p2.c>
}
#undef GROUP
namespace p3 {
#include <banz_dsv41_dspine2_b8_p3.c>
}
#undef GROUP
namespace unpack {
#include <banz_dsv41_dspine2_b8_unpack.c>
}
#undef GROUP
namespace finish {
#include <banz_dsv41_dspine2_b8_finish.c>
}
#undef GROUP
#undef main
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
#undef BEGIN
#undef COUNT
#undef H
#undef M
#undef EMPTY
#undef LOOP
#undef ROWARGS
#undef SRFS
#undef PART
#undef LD
#undef PACK

// The graph's kernels, through the host half of core_dspine2_math.h.
namespace graph {
#define DS_HOST 1
#define DS_LOCAL thread_local
#define DS_EMPTY bfloat128(0)
#define DS_INSERT(t, j, r, k) std::memcpy(raw.lane + 8 * (k), gen_addr(int5{j, r}, t, 8), 16)
#define DS_UNROLL8
#define DS_ROLL
#define DS_BEGIN 0
#define DS_COUNT boxes
#define DS_LOAD(t, j, r) s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(int5{j, r}, t)))
#define DS_FLOAT(t, j, r) s_f32_ld_g(gen_addr(int5{j, r}, t))
#define DS_INT(t, j, r) s_i32_ld_g(gen_addr(int5{j, r}, t))
#define DS_STI(t, j, r, v) s_i32_st_g(gen_addr(int5{j, r}, t), v)
#define DS_SPLAT(x) float64(x)
#define DS_IV(x) int64(x)
#define DS_BITS(x) int64(x)
#define DS_ASF(x) float64(x)
#define DS_LANES int64(read_lane_id_4b_b())
#define DS_READ(t, j, r) v_bf16_ld_tnsr_partial_b(int5{j, r}, t, 63, 0)
#define DS_EXPAND(x) convert_bfloat128_to_float128(x, SW_LINEAR).v1
#define DS_PACK(x) convert_float128_to_bfloat128(float128{x, float64(0)}, SW_LINEAR | SW_RHNE)
#define DS_PUT(t, j, r, v) v_bf16_st_tnsr_partial(int5{j, r}, t, v, 63, 0)
#define DS_VF(t, j, r) v_f32_ld_tnsr_b(int5{j, r}, t)
#define DS_PUTF(t, j, r, v) v_f32_st_tnsr(int5{j, r}, t, v)
#define DS_VI(t, j, r) v_i32_ld_tnsr_b(int5{j, r}, t)
#define DS_PUTI(t, j, r, v) v_i32_st_tnsr(int5{j, r}, t, v)
float64 ds_shuffle(const float64& x, const int64& from) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[(i & ~7) | (from.lane[i] & 7)];
    return r;
}
float64 ds_sum(float64 x) {
    for (int step : {16, 32, 8, 4, 2, 1}) {
        const float64 y = x;
        for (int i = 0; i < 64; ++i) x.lane[i] += y.lane[i ^ step];
    }
    return x;
}
float64 ds_gain(const float64& x, int s) { return float64(x.lane[s * 8]); }
#define main aux
#include <core_dspine2_aux_fuse_slot_bf16.c>
#undef main
#define main swa
#include <core_dspine2_swa_residual_bf16.c>
#undef main
#define main bridge
#include <core_dspine2_spine_bridge_bf16.c>
#undef main
#define main tail
#include <core_dspine2_tail_proj_bf16.c>
#undef main
#define main union_lists
#include <core_dspine2_union_topk_i32.c>
#undef main
}  // namespace graph
#undef __local__

void run_lowering_kernel(const std::string& name, const std::vector<uint32_t>& s) {
    demand(s.size() == 9, "lowering kernels take nine scalars");
    const auto v = [&](size_t i) { return int(s[i]); };
#define SIM_SCALARS v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8)
#define SIM_ROW(part) part::run(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, SIM_SCALARS)
    if (name.ends_with("_p0")) return SIM_ROW(p0);
    if (name.ends_with("_p1")) return SIM_ROW(p1);
    if (name.ends_with("_p2")) return SIM_ROW(p2);
    if (name.ends_with("_p3")) return SIM_ROW(p3);
    if (name.ends_with("_unpack")) return unpack::run(0, 1, 2, 3, 4, 5, SIM_SCALARS);
    if (name.ends_with("_finish")) return finish::run(0, 1, 2, 3, SIM_SCALARS);
#undef SIM_ROW
#undef SIM_SCALARS
    throw std::runtime_error("no such lowering kernel: " + name);
}
void run_graph_kernel(const std::string& name, const std::vector<uint32_t>& s) {
    demand(s.size() == 4, "graph kernels take four scalars");
    const int tag = int(s[0]), mode = int(s[1]), rows = int(s[2]), arg = int(s[3]);
    if (name.find("aux") != name.npos) return graph::aux(0, 1, 2, 3, 4, 5, tag, mode, rows, arg);
    if (name.find("swa") != name.npos) return graph::swa(0, 1, 2, 3, 4, 5, tag, mode, rows, arg);
    if (name.find("bridge") != name.npos) return graph::bridge(0, 1, 2, 3, 4, 5, tag, mode, rows, arg);
    if (name.find("tail") != name.npos) return graph::tail(0, 1, 2, 3, 4, tag, mode, rows, arg);
    if (name.find("union") != name.npos) return graph::union_lists(0, 1, 2, 3, tag, mode, rows, arg);
    throw std::runtime_error("no such graph kernel: " + name);
}
void run_kernel(Memory& m, const std::string& name, std::span<const Tensor> args, const std::vector<uint32_t>& scalars,
                unsigned grid) {
    demand(args.size() <= tensors.size(), "too many tensors");
    memory = &m;
    tensors = {};
    std::copy(args.begin(), args.end(), tensors.begin());
    boxes = int(grid);
    name.starts_with("core_") ? run_graph_kernel(name, scalars) : run_lowering_kernel(name, scalars);
}

// c = a * b on the shape of a compiled descriptor, summed in K order.
void run_matrix(Memory& m, const ge::MmeShapeKey& key, Bytes a, Bytes b, Bytes c) {
    const size_t rows = key.m, inner = key.k, columns = key.n;
    const size_t pitch_a = key.a_row_stride ? key.a_row_stride : inner, pitch_c = key.c_row_stride ? key.c_row_stride : columns;
    const bool wide = key.out_dtype == ge::MmeDType::FP32;
    std::vector<float> left(inner * rows), sum(rows);
    for (size_t i = 0; i < rows; ++i) {
        const auto* row = reinterpret_cast<const uint16_t*>(m.at(a + i * pitch_a * 2, inner * 2));
        for (size_t k = 0; k < inner; ++k) left[k * rows + i] = from_bf16(row[k]);
    }
    for (size_t j = 0; j < columns; ++j) {
        const auto* weight = reinterpret_cast<const uint16_t*>(m.at(b + j * inner * 2, inner * 2));
        std::fill(sum.begin(), sum.end(), 0.f);
        for (size_t k = 0; k < inner; ++k) {
            const float w = from_bf16(weight[k]);
            if (w == 0.f) continue;
            const float* x = &left[k * rows];
            for (size_t i = 0; i < rows; ++i) sum[i] += x[i] * w;
        }
        for (size_t i = 0; i < rows; ++i) {
            const Bytes at = c + (i * pitch_c + j) * (wide ? 4 : 2);
            const uint16_t half = to_bf16(sum[i]);
            wide ? std::memcpy(m.at(at, 4), &sum[i], 4) : std::memcpy(m.at(at, 2), &half, 2);
        }
    }
}

// The card class the lowering, the backend and the store are written against.
struct Device {
    Memory memory;
    unsigned id;
    std::vector<unsigned char> dma = std::vector<unsigned char>(1 << 20);
    std::map<Bytes, std::vector<ge::ChainOpSpec>> chains;
    Bytes next_chain = 1;
    unsigned launches = 0;

    explicit Device(unsigned i) : memory(Bytes(i + 1) << 40), id(i) {}
    bool is_open() const { return true; }
    bool poisoned() const { return false; }
    void mark_poisoned() {}
    unsigned module_id() const { return id; }
    Bytes scratch_dev_va() const { return 0x1000; }
    Bytes scratch_bytes() const { return dma.size(); }
    void* scratch_host_ptr() { return dma.data(); }

    ge::HbmAlloc alloc_hbm(Bytes n, std::string*) {
        ge::HbmAlloc a{};
        a.dev_va = memory.make(n);
        a.bytes = n;
        return a;
    }
    void free_hbm(ge::HbmAlloc& a) {
        memory.drop(a.dev_va);
        a = {};
    }
    bool memcpy_h2d(Bytes va, Bytes host, Bytes n, double*, std::string*) {
        demand(host == scratch_dev_va() && n <= dma.size(), "bad upload");
        std::memcpy(memory.at(va, n), dma.data(), n);
        return true;
    }
    bool memcpy_d2h(Bytes host, Bytes va, Bytes n, double*, std::string*) {
        demand(host == scratch_dev_va() && n <= dma.size(), "bad readback");
        std::memcpy(dma.data(), memory.at(va, n), n);
        return true;
    }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& chain, const ge::ChainBuildOptions& options,
                       std::string*) {
        demand(!ops.empty() && options.in_chain_sob_reset, "bad chain");
        chain.op_count = uint32_t(ops.size());
        chain.tpc_exec_dev_va = next_chain;
        chain.tpc_image_bytes = 1;
        chains.emplace(next_chain++, ops);
        return true;
    }
    void free_prepared_chain(ge::PreparedChain& chain) {
        chains.erase(chain.tpc_exec_dev_va);
        chain = {};
    }
    bool launch_chain_sync(const ge::PreparedChain& chain, double*, std::string*) {
        ++launches;
        for (const auto& op : chains.at(chain.tpc_exec_dev_va)) run(op);
        return true;
    }
    bool launch_chain_async(const ge::PreparedChain& chain, std::string* err) { return launch_chain_sync(chain, nullptr, err); }
    bool has_async_chain() const { return false; }
    bool wait_chain(std::string*) { return true; }
    Bytes compute_cg_target() const { return 0; }
    bool wait_compute_cg(Bytes, double, std::string*) { return true; }

    // The committed store's side.
    ds::OwnedVA allocate(Bytes n, std::string&) {
        const Bytes va = memory.make(n);
        return {va, n, std::shared_ptr<const void>(this, [va](const void* d) {
                    static_cast<Device*>(const_cast<void*>(d))->memory.drop(va);
                })};
    }
    bool read(Bytes va, void* out, Bytes n, std::string&) { return std::memcpy(out, memory.at(va, n), n) != nullptr; }
    bool write(Bytes va, const void* in, Bytes n, std::string&) { return std::memcpy(memory.at(va, n), in, n) != nullptr; }

private:
    static Tensor decode(const ge::BlockTpcTensor& t) {
        demand(t.dim_0_stride == 1 && t.dim_1_stride == t.dim_0_size, "only dense tensors are simulated");
        return {(Bytes(t.base_addr_high) << 32) | t.base_addr_low, t.tensor_config & 0xfu, t.dim_0_size, t.dim_1_size};
    }
    void run(const ge::ChainOpSpec& op) {
        if (op.engine_group == ge::kScalGroupMme) {
            demand(op.mme_tmpl != nullptr, "matrix op without a descriptor");
            return run_matrix(memory, op.mme_tmpl->key, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        }
        std::vector<Tensor> args;
        for (const auto& t : op.tpc.tensors) args.push_back(decode(t));
        // Each made-up object starts with its own name, so the code address decides which kernel runs.
        const std::string name(reinterpret_cast<const char*>(memory.at(op.tpc.kernel_text_hbm_va, 64)));
        run_kernel(memory, name, args, op.tpc.srfs, op.tpc.grid_size[0]);
    }
};
}  // namespace sim

// ---------------------------------------------------------------- four ranks

struct Group {
    bool locked() const { return true; }
};
namespace banz::dsv41::session {
struct Kv {
    int layer;
    unsigned kv_row, window, ring, slots;
    Bytes cache_va;
};
struct Rank {
    struct Card {
        sim::Device device;
        sim::Device& dev() { return device; }
    } card;
    unsigned rank;
    int driver = 0, mtp_compact_moe = 0;
    Group* reduce;
    struct { Group* group; } dspine2_target;
    sim::Device& committed_device = card.device;
    std::unique_ptr<dspine2::CommittedStore<sim::Device>> committed;
    struct { std::vector<Kv> kv; } views;
    Bytes pool_va = 0, pool_bytes = 0, slot_bytes = 0;

    Rank(unsigned i, Group* g) : card{sim::Device(i)}, rank(i), reduce(g), dspine2_target{g} {}
};
bool dspine2_committed_inputs(const Rank& r, std::span<const sp::Chat> chats, dspine2::CommittedInputs& out,
                              std::shared_ptr<void>& lease, std::string& err) {
    return r.committed->pin(r, chats, out, lease, err);
}
}  // namespace banz::dsv41::session
#include "../../tools/banz_dsv41_dspine2_compile.hpp"

namespace {
using banz::dsv41::session::Rank;
constexpr unsigned kVocab = 129280, kMask = 128799, kHidden = 5120, kKv = 512, kRing = 136;
using Floats = std::vector<float>;

struct Crew {
    Group group;
    std::vector<std::unique_ptr<Rank>> all;
    Crew() { for (unsigned i = 0; i < 4; ++i) all.push_back(std::make_unique<Rank>(i, &group)); }
    const std::vector<std::unique_ptr<Rank>>& ranks() const { return all; }
    sim::Device& dev(unsigned r) { return all[r]->card.device; }
    // One thread a rank at the same time, as the runner's crew does.
    template<class Job> bool dspine2_cards(const Job& job, std::string& err) {
        std::array<std::string, 4> why;
        std::array<bool, 4> ok{};
        {
            std::vector<std::jthread> threads;
            for (unsigned i = 0; i < 4; ++i)
                threads.emplace_back([&, i] {
                    try { ok[i] = job(i, why[i]); } catch (const std::exception& e) { why[i] = e.what(); }
                });
        }
        for (unsigned i = 0; i < 4; ++i)
            if (!ok[i]) return (err = why[i], false);
        return true;
    }
};

// The runner's launch port over the simulated cards: the real backend for the lowered ops, the graph's kernels directly.
class Port final : public sp::LaunchPort {
    Crew& crew;
    ds::Dsv41DSpine2Backend backend;

public:
    Port(Crew& c, sp::Settings s) : crew(c), backend(s) {}
    bool prepare(const sp::Quad& q, std::string& err) override {
        if (q[0].kernel()) return true;
        return ds::detail::core_call(q[0].op, [&]<Op op> { return backend.prepare<op>(crew, q, err); }, err);
    }
    bool pin(std::span<const sp::Chat> chats, sp::Token mask, sp::BatchViews& out, std::string& err) override {
        return backend.pin_linear(crew, chats, mask, out, err);
    }
    bool launch(const sp::Quad& q, const sp::BatchViews& views, std::string& err) override {
        const auto* kernel = q[0].kernel();
        if (!kernel)
            return ds::detail::core_call(q[0].op, [&]<Op op> { return backend.run<op>(crew, q, views, err); }, err);
        return crew.dspine2_cards([&](unsigned r, std::string&) {
            std::vector<Tensor> args;
            const auto add = [&](const sp::View& v) {
                const auto type = q[r].op == Op::sparse_union ? ge::kTpcDtInt32
                                  : v.shape.element_bytes == 4 ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
                args.push_back({v.address, unsigned(type), v.shape.width, v.shape.height});
            };
            for (const auto& v : q[r].inputs) add(v);
            add(q[r].outputs[0]);
            const auto& p = q[r].params;
            sim::run_kernel(crew.dev(r).memory, std::string(kernel->symbol), args,
                            {unsigned(p.magic), unsigned(p.mode), unsigned(p.rows), unsigned(p.arg)}, 24);
            return true;
        }, err);
    }
    bool collect(const std::array<sp::View, 4>& tokens, std::span<sp::Tokens> out, std::string& err) override {
        for (unsigned r = 0; r < 4; ++r) {
            std::vector<sp::Tokens> rows(out.size());
            std::memcpy(rows.data(), crew.dev(r).memory.at(tokens[r].address, out.size_bytes()), out.size_bytes());
            if (r == 0) std::copy(rows.begin(), rows.end(), out.begin());
            else if (!std::equal(rows.begin(), rows.end(), out.begin())) return (err = "ranks drafted differently", false);
        }
        return true;
    }
    void release() noexcept override { backend.release(crew); }
};

// Objects that hold only their own name: the simulated card runs the sources, the loader still sees real files.
void write_objects(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    const auto put = [&](const std::string& name) {
        std::vector<uint8_t> text(128);
        std::copy(name.begin(), name.end(), text.begin());
        const auto elf = banz_test::make_synthetic_tpc_elf64(text, false);
        std::ofstream(folder / (name + ".o"), std::ios::binary).write(reinterpret_cast<const char*>(elf.data()),
                                                                      std::streamsize(elf.size()));
    };
    for (const auto& k : sp::kernels) put(std::string(k.symbol));
    for (const char* name : ds::kLoweringElfs) put(name);
}

// ---------------------------------------------------------------- made-up weights and rows

// Values in (-scale, scale) that BF16 holds exactly.
Floats noise(size_t n, float scale, uint32_t seed) {
    Floats v(n);
    uint32_t s = seed * 2654435761u + 17u;
    for (auto& x : v) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        x = from_bf16(to_bf16(scale * (float(s >> 8) / float(1u << 23) - 1.f)));
    }
    return v;
}
std::vector<uint16_t> halves(std::span<const float> v) {
    std::vector<uint16_t> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), to_bf16);
    return out;
}
double distance(std::span<const float> got, std::span<const float> want) {
    demand(got.size() == want.size(), "compared sizes differ");
    double off = 0, size = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        off += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        size += double(want[i]) * want[i];
    }
    return std::isfinite(off) ? std::sqrt(off / std::max(size, 1e-30)) : 1e30;
}
// BF16 keeps eight bits, and a value passes through a handful of them on its way.
constexpr double kClose = 0.02, kFar = 0.10;

// Everything the published formulas need, in plain FP32.
namespace published {
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
Floats norm(std::span<const float> x, std::span<const float> weight, double eps) {
    double square = 0;
    for (float v : x) square += double(v) * v;
    const double gain = 1. / std::sqrt(square / double(x.size()) + eps);
    Floats y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = float(x[i] * gain * weight[i]);
    return y;
}
Floats times(std::span<const float> weight, std::span<const float> x) {
    Floats y(weight.size() / x.size());
    for (size_t j = 0; j < y.size(); ++j) y[j] = std::inner_product(x.begin(), x.end(), weight.begin() + long(j * x.size()), 0.f);
    return y;
}
Floats join(std::initializer_list<Floats> parts) {
    Floats out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}
Floats collapse(std::span<const float> mix, std::span<const float> streams) {
    Floats y(kHidden);
    for (size_t z = 0; z < 4; ++z)
        for (size_t j = 0; j < kHidden; ++j) y[j] += mix[z] * streams[z * kHidden + j];
    return y;
}
}  // namespace published

struct Row {
    Floats taps, final;
    std::array<float, 64> phase;
};
Row make_row(unsigned chat, int32_t p) {
    const uint32_t seed = 1000u * (chat + 1) + uint32_t(p);
    Row row{noise(4 * kHidden, 1.f, seed), noise(kHidden, 1.f, seed + 500000u), {}};
    for (size_t i = 0; i < 32; ++i) {
        const double angle = double(p) * std::pow(10000., -double(i) / 32.);
        row.phase[2 * i] = float(std::cos(angle));
        row.phase[2 * i + 1] = float(std::sin(angle));
    }
    return row;
}
Floats raw_key(unsigned chat, unsigned stage, int32_t p) { return noise(kKv, .25f, 7000000u + 1000u * (3 * chat + stage) + uint32_t(p)); }

// A drafter on made-up weights: `chats` chats of a batch, their target rings and their committed stores.
class Scene {
    std::map<std::string, sp::Spec> specs;
    std::map<std::string, Bytes> offsets;
    std::map<std::string, sp::Buffer> buffers;

public:
    static constexpr unsigned capacity = 2;
    static constexpr sp::Settings settings{int(kVocab), int(kMask), 1, 128, 1, capacity};
    Crew crew;
    std::array<ds::State, 4> states{};
    std::array<ds::Allocation, 4> alloc{};
    ds::Lowering lowering;
    Port port{crew, settings};
    std::vector<sp::Quad> graph;
    std::array<int32_t, capacity> ends{};
    sp::BatchViews views{};
    std::array<sp::Chat, capacity> live{};
    std::map<std::string, Floats> weights;

    explicit Scene(const std::filesystem::path& objects) {
        const auto scratch = sp::Scratch::plan(capacity);
        for (const auto& b : scratch.buffers) buffers.emplace(b.name, b);
        for (unsigned r = 0; r < 4; ++r) {
            auto& state = states[r];
            Bytes at = 256;
            sp::for_each_weight(r, [&](const std::string& key, const sp::Spec& spec, unsigned) {
                specs.emplace(key, spec);
                offsets.emplace(key, at);
                state.tensors.push_back({key, std::string(spec.dtype), at, spec.size()});
                at = (at + spec.size() + 255) & ~Bytes(255);
            });
            state.header.data_bytes = at;
            auto& memory = crew.dev(r).memory;
            alloc[r] = {memory.make(at), memory.make(scratch.bytes), scratch.bytes, {}};
            alloc[r].memory.pack = at;
            place_target(*crew.all[r]);
        }
        std::string err;
        lowering = ds::dspine2_bind_lowering(crew, objects, states, alloc, settings, err);
        demand(lowering.owner != nullptr, err);
        for (unsigned r = 0; r < 4; ++r) {
            const auto rank = sp::Rank::loaded(states[r], alloc[r].payload, alloc[r].arena, scratch.bytes, alloc[r].memory);
            sp::detail::Graph(graph, rank, r, scratch, capacity);
        }
        for (const auto& q : graph) demand(port.prepare(q, err), err);
    }

    // Weights: one logical tensor, cut over the ranks as the pack cuts it.
    const Floats& weight(const std::string& name) const { return weights.at(name); }
    void set(const std::string& name, Floats values) {
        const auto& s = specs.at(name);
        const size_t columns = s.cols ? s.cols : 1, rows = s.rows, part = rows / 4;
        demand(values.size() == rows * columns, name + " has another size");
        for (unsigned r = 0; r < 4; ++r) {
            Floats local;
            const auto take = [&](size_t row, size_t first, size_t n) {
                const auto from = values.begin() + long(row * columns + first);
                local.insert(local.end(), from, from + long(n));
            };
            for (size_t i = 0; i < (s.cut == sp::Cut::out || s.cut == sp::Cut::slots ? part : rows); ++i) {
                if (s.cut == sp::Cut::in) take(i, r * columns / 4, columns / 4);
                else if (s.cut == sp::Cut::slots) take(i / 128 * 512 + r * 128 + i % 128, 0, columns);
                else take(i + (s.cut == sp::Cut::out ? r * part : 0), 0, columns);
            }
            put(r, alloc[r].payload + offsets.at(name), local, s.dtype == "BF16");
        }
        weights[name] = std::move(values);
    }
    void fill(const std::string& name, float scale) {
        const auto& s = specs.at(name);
        set(name, noise(size_t(s.rows) * (s.cols ? s.cols : 1), scale, uint32_t(std::hash<std::string>{}(name))));
    }

    // A packed FP8 weight and its 32 by 32 block exponents, the same on every rank. Returns what they decode to.
    Floats fill_packed(const std::string& stem, const std::function<int(size_t)>& exponent_of_row) {
        const auto &s = specs.at(stem + ".weight"), &e = specs.at(stem + ".scale");
        const size_t columns = s.cols, rows = s.cut == sp::Cut::out ? s.rows / 4 : s.rows;
        demand(s.dtype == "F8_E4M3" && e.dtype == "F8_E8M0" && size_t(e.cols) * 32 == columns, stem + " is not packed");
        std::mt19937 random(uint32_t(std::hash<std::string>{}(stem)));
        std::vector<uint8_t> codes(rows * columns), exponents(rows / 32 * e.cols);
        Floats values(codes.size());
        for (size_t i = 0; i < exponents.size(); ++i) exponents[i] = uint8_t(127 + exponent_of_row(i / e.cols * 32));
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = uint8_t((random() & 0x87u) | (4u + random() % 4) << 3);
            const float size = std::ldexp(1.f + float(codes[i] & 7) / 8.f, int(codes[i] >> 3 & 15) - 7);
            const int block = int(exponents[i / columns / 32 * e.cols + i % columns / 32]) - 127;
            values[i] = std::ldexp(codes[i] & 128 ? -size : size, block);
        }
        for (unsigned r = 0; r < 4; ++r) {
            const Bytes base = alloc[r].payload;
            std::memcpy(crew.dev(r).memory.at(base + offsets.at(stem + ".weight"), codes.size()), codes.data(), codes.size());
            std::memcpy(crew.dev(r).memory.at(base + offsets.at(stem + ".scale"), exponents.size()), exponents.data(), exponents.size());
        }
        return values;
    }

    // The graph's own buffers, the same on every rank.
    void put(unsigned r, Bytes va, const Floats& v, bool half) {
        const auto h = half ? halves(v) : std::vector<uint16_t>{};
        const void* from = half ? static_cast<const void*>(h.data()) : v.data();
        std::memcpy(crew.dev(r).memory.at(va, v.size() * (half ? 2 : 4)), from, v.size() * (half ? 2 : 4));
    }
    Floats get(unsigned r, Bytes va, size_t n, bool half = true) {
        Floats out(n);
        if (!half) return (std::memcpy(out.data(), crew.dev(r).memory.at(va, n * 4), n * 4), out);
        const auto* from = reinterpret_cast<const uint16_t*>(crew.dev(r).memory.at(va, n * 2));
        std::transform(from, from + n, out.begin(), from_bf16);
        return out;
    }
    Bytes address(unsigned r, const std::string& name) const { return alloc[r].arena + buffers.at(name).offset; }
    void put(const std::string& name, const Floats& v) {
        for (unsigned r = 0; r < 4; ++r) put(r, address(r, name), v, buffers.at(name).shape.element_bytes == 2);
    }
    Floats get(const std::string& name, unsigned r = 0) {
        const auto& s = buffers.at(name).shape;
        return get(r, address(r, name), size_t(s.width) * s.height, s.element_bytes == 2);
    }

    // The target: rings of raw keys, and rows it launched. `first` is the oldest row whose taps were captured.
    void add_rows(unsigned chat, int32_t end, int32_t first) {
        const int32_t begin = ends[chat];
        ends[chat] = end;
        for (auto& rank : crew.all) {
            std::string err;
            for (int32_t p = std::max(begin, end - 128); p < end; ++p)
                for (unsigned s = 0; s < 3; ++s)
                    put(rank->rank, rank->views.kv[s].cache_va + chat * rank->slot_bytes + Bytes(p % int32_t(kRing)) * 1024,
                        raw_key(chat, s, p), true);
            for (int32_t p = first; p < end; ++p)
                demand(rank->committed->stage(chat, p, capture(chat, p), err), err);
            demand(rank->committed->commit(chat, 1, uint32_t(begin), std::vector<int32_t>(size_t(end), 5), directory(end), err), err);
        }
    }
    bool pin(std::string& err) {
        for (unsigned c = 0; c < capacity; ++c) live[c] = {c, ends[c], 9, 1};
        return port.pin(live, settings.mask, views, err);
    }
    void run(const sp::Quad& q) {
        std::string err;
        demand(port.launch(q, views, err), err);
    }
    const sp::Quad& find(Op op, int stage = -1, int mode = -1) const {
        for (const auto& q : graph)
            if (q[0].op == op && (stage < 0 || q[0].stage == stage) && (mode < 0 || q[0].params.mode == mode)) return q;
        throw std::runtime_error("no such call");
    }
    unsigned launches() {
        unsigned n = 0;
        for (unsigned r = 0; r < 4; ++r) n += crew.dev(r).launches;
        return n;
    }

private:
    void place_target(Rank& rank) {
        auto& memory = rank.card.device.memory;
        rank.slot_bytes = 3 * kRing * 1024;
        rank.pool_bytes = capacity * rank.slot_bytes;
        rank.pool_va = memory.make(rank.pool_bytes);
        for (unsigned s = 0; s < 3; ++s)
            rank.views.kv.push_back({int(37 + s), kKv, 128, kRing, capacity, rank.pool_va + s * kRing * 1024});
        const Bytes tokens = memory.make(Bytes(kVocab) * kHidden * 2);  // embedding and head, all zero
        rank.committed = std::make_unique<ds::CommittedStore<sim::Device>>(rank.card.device, capacity, tokens, tokens, kVocab);
    }
    static ds::producer::Capture capture(unsigned chat, int32_t p) {
        const Row row = make_row(chat, p);
        ds::producer::Capture out;
        out.taps = halves(row.taps);
        std::ranges::copy(halves(row.final), out.final_hidden.begin());
        for (auto& list : out.lists) list.fill(-1);
        out.phase = row.phase;
        out.limit = p + 1;
        return out;
    }
    static ds::producer::Directory directory(int32_t end) {
        return {1, std::vector<Bytes>(size_t(end), 0x100), std::vector<int32_t>(size_t(end + 127) / 128, 0)};
    }
};

// ---------------------------------------------------------------- the lowering's contract

void test_lowering_contract(const std::filesystem::path& scratch) {
    const std::filesystem::path objects = scratch / "objects";
    CHECK(std::size(ds::kLoweringElfs) == 6);
    for (const char* name : ds::kLoweringElfs) CHECK(std::string(name).starts_with("banz_dsv41_dspine2_b8_"));

    Scene scene(objects);
    CHECK(scene.graph.size() == 104);  // every call of the graph lowers and compiles its descriptors
    using Binding = ds::lower::Binding<Crew>;
    for (Bytes held : scene.lowering.resident) CHECK(held >= Binding::bytes(Scene::capacity, kVocab));

    // A missing or renamed object refuses the bind and names the file.
    const auto partial = scratch / "partial";
    std::filesystem::remove_all(partial);
    std::filesystem::copy(objects, partial);
    std::filesystem::remove(partial / "core_dspine2_swa_residual_bf16.o");
    Crew other;
    std::string err;
    CHECK(ds::dspine2_bind_lowering(other, partial, scene.states, scene.alloc, Scene::settings, err).owner == nullptr);
    CHECK_OK(err.find("core_dspine2_swa_residual_bf16.o") != err.npos, err);

    // The aliasing refusal still stands: the translator fix reads another input, it does not share a buffer.
    sp::Quad aliased = scene.find(Op::translate);
    for (auto& call : aliased) call.outputs[0].address = call.inputs[1].address;
    CHECK(!scene.port.prepare(aliased, err));
    CHECK_OK(err.find("inconsistent borrowed VA") != err.npos || err.find("overlapping VA") != err.npos, err);
}

// ---------------------------------------------------------------- fix 1: the slot 0 fusion gate

void test_gate(Scene& scene) {
    const std::string name = "mtp.0.mtp_fusion.gate";
    scene.fill(name, 1.5f);
    const Floats anchor = noise(2 * kHidden, 1.f, 11), delta = noise(2 * kHidden, 2.f, 12), &gate = scene.weight(name);
    scene.put("anchor", anchor);
    scene.put("eh", delta);
    scene.run(scene.find(Op::aux, -1, 2));
    Floats want(anchor), old(anchor);
    for (size_t i = 0; i < want.size(); ++i) {
        want[i] += delta[i] * gate[i % kHidden];
        old[i] += delta[i] * published::sigmoid(gate[i % kHidden]);
    }
    for (unsigned r = 0; r < 4; ++r) CHECK(distance(scene.get("slot0", r), want) < 0.003);  // one rounding
    CHECK(distance(old, want) > kFar);
    std::printf("gate: error %.5f, with the old sigmoid %.3f\n", distance(scene.get("slot0"), want), distance(old, want));
}

// ---------------------------------------------------------------- fix 2: the slot contexts' activation

void test_context(Scene& scene) {
    const std::string stem = "mtp.0.ctx_slot_init.";
    scene.fill(stem + "down.weight", .02f);
    for (unsigned j = 0; j < 7; ++j) scene.fill(stem + "up." + std::to_string(j) + ".weight", .1f);
    const Floats token = noise(2 * kHidden, 1.f, 21), hidden = noise(2 * kHidden, 1.f, 22);
    scene.put("n0", token);
    scene.put("n1", hidden);
    scene.run(scene.find(Op::context));

    Floats want, linear;
    for (unsigned chat = 0; chat < 2; ++chat) {
        const auto of = [&](const Floats& v) { return Floats(v.begin() + chat * kHidden, v.begin() + (chat + 1) * kHidden); };
        const Floats low = published::times(scene.weight(stem + "down.weight"), published::join({of(token), of(hidden)}));
        for (unsigned j = 0; j < 7; ++j) {
            Floats part(low.begin() + j * 512, low.begin() + (j + 1) * 512);
            const auto& up = scene.weight(stem + "up." + std::to_string(j) + ".weight");
            linear = published::join({linear, published::times(up, part)});
            std::ranges::transform(part, part.begin(), published::silu);
            want = published::join({want, published::times(up, part)});
        }
    }
    for (unsigned r = 0; r < 4; ++r) CHECK(distance(scene.get("ctx", r), want) < kClose);
    CHECK(distance(linear, want) > kFar);
    std::printf("context: error %.5f, without the activation %.3f\n", distance(scene.get("ctx"), want), distance(linear, want));
}

// ---------------------------------------------------------------- fix 3: which mix collapses the streams

Floats own_mix(const Scene& scene, const std::string& stem, std::span<const float> streams) {
    double square = 0;
    for (float v : streams) square += double(v) * v;
    const float gain = float(1. / std::sqrt(square / double(streams.size()) + 1e-20));
    const auto &fn = scene.weight(stem + "fn"), &scale = scene.weight(stem + "scale"), &base = scene.weight(stem + "base");
    Floats mix(4);
    for (size_t z = 0; z < 4; ++z) {
        const float dot = std::inner_product(streams.begin(), streams.end(), fn.begin() + long(z * streams.size()), 0.f);
        mix[z] = published::sigmoid(dot * gain * scale[0] + base[z]) + 1e-6f;
    }
    return mix;
}

// Runs every sublayer in graph order on streams that differ, and follows the mix each one must read them through.
void test_mixes(Scene& scene) {
    for (unsigned s = 0; s < 3; ++s)
        for (const std::string part : {"attn", "ffn"}) {
            const std::string stem = "mtp." + std::to_string(s) + ".";
            scene.fill(stem + "hc_" + part + "_fn", .02f);
            scene.fill(stem + "hc_" + part + "_scale", 1.f);
            scene.fill(stem + "hc_" + part + "_base", 2.f);
            scene.fill(stem + part + "_norm.weight", 1.f);
        }
    const size_t rows = 8 * Scene::capacity, width = 4 * kHidden;
    scene.put("slots", noise(rows * kHidden, 1.f, 31));
    scene.run(scene.find(Op::expand));
    Floats carried(rows * 4);
    for (size_t row = 0; row < rows; ++row) carried[4 * row] = 1.f;

    double worst = 0, old_form = 1e30;
    std::string bank = "streams0";
    const auto sublayer = [&](const sp::Quad& q, const std::string& stem, const std::string& norm) {
        // The projections are zero, so without fresh streams all four would soon be the same mixture.
        scene.put(bank, noise(rows * width, 1.f, 32 + uint32_t(std::hash<std::string>{}(stem) % 1000)));
        const Floats streams = scene.get(bank);
        scene.run(q);
        const Bytes normed = static_cast<ds::lower::Binding<Crew>*>(scene.lowering.owner.get())->work(0);
        const Floats got = scene.get(0, normed, rows * kHidden);
        for (size_t row = 0; row < rows; ++row) {
            const std::span<const float> in(streams.data() + row * width, width), out(got.data() + row * kHidden, kHidden);
            const std::span<float> before(carried.data() + 4 * row, 4);
            const Floats own = own_mix(scene, stem, in);
            worst = std::max(worst, distance(out, published::norm(published::collapse(before, in), scene.weight(norm), 1e-20)));
            old_form = std::min(old_form, distance(out, published::norm(published::collapse(own, in), scene.weight(norm), 1e-20)));
            std::ranges::copy(own, before.begin());
        }
    };
    for (int s = 0; s < 3; ++s) {
        const std::string stem = "mtp." + std::to_string(s) + ".";
        sublayer(scene.find(Op::mla, s), stem + "hc_attn_", stem + "attn_norm.weight");
        const auto& experts = scene.find(Op::moe, s);
        bank = experts[0].inputs[0].name;
        sublayer(experts, stem + "hc_ffn_", stem + "ffn_norm.weight");
        bank = experts[0].outputs[0].name;
    }
    CHECK_OK(worst < kClose, std::to_string(worst));
    CHECK_OK(old_form > kFar, std::to_string(old_form));

    const auto& exit = scene.find(Op::collapse);
    CHECK(exit[0].inputs[0].name == bank);
    const Floats streams = noise(rows * width, 1.f, 77);
    scene.put(bank, streams);
    scene.run(exit);
    Floats want, mean;
    const Floats even(4, .25f);
    for (size_t row = 0; row < rows; ++row) {
        const std::span<const float> in(streams.data() + row * width, width);
        want = published::join({want, published::collapse(std::span<const float>(carried.data() + 4 * row, 4), in)});
        mean = published::join({mean, published::collapse(even, in)});
    }
    for (unsigned r = 0; r < 4; ++r) CHECK(distance(scene.get("collapsed", r), want) < kClose);
    CHECK(distance(mean, want) > kFar);
    std::printf("mixes: worst error %.5f, own mix at least %.3f, exit error %.5f, averaged exit %.3f\n", worst, old_form,
                distance(scene.get("collapsed"), want), distance(mean, want));
}

// ---------------------------------------------------------------- fix 4: the residual on the whole window

void set_window_weights(Scene& scene) {
    const std::string a = "aux_hidden_fusion.";
    for (unsigned i = 0; i < 4; ++i) scene.fill(a + "aux_norms." + std::to_string(i) + ".weight", 1.f);
    scene.fill(a + "l40_norm.weight", 1.f);
    scene.fill(a + "down.weight", .02f);
    scene.fill(a + "gate.weight", .03f);
    scene.fill(a + "gate.bias", 1.f);
    scene.fill(a + "up.weight", .1f);
    for (unsigned s = 0; s < 3; ++s) {
        const std::string w = "mtp." + std::to_string(s) + ".attn.swa_";
        scene.fill(w + "in_norm.weight", 1.f);
        scene.fill(w + "wkv.weight", .05f);
        scene.fill(w + "kv_norm.weight", 1.f);
        scene.fill(w + "gate", 1.f);
    }
}
Floats residual(const Scene& scene, unsigned chat, unsigned stage, int32_t p) {
    const Row row = make_row(chat, p);
    const std::string a = "aux_hidden_fusion.", w = "mtp." + std::to_string(stage) + ".attn.swa_";
    Floats taps;
    for (unsigned i = 0; i < 4; ++i)
        taps = published::join({taps, published::norm(std::span(row.taps).subspan(i * kHidden, kHidden),
                                                      scene.weight(a + "aux_norms." + std::to_string(i) + ".weight"), 1e-20)});
    Floats low = published::times(scene.weight(a + "down.weight"), taps);
    const Floats open = published::times(scene.weight(a + "gate.weight"),
                                         published::norm(row.final, scene.weight(a + "l40_norm.weight"), 1e-20));
    for (size_t i = 0; i < low.size(); ++i) low[i] = published::silu(low[i]) * published::sigmoid(open[i] + scene.weight(a + "gate.bias")[i]);
    Floats fused = published::times(scene.weight(a + "up.weight"), low);
    std::transform(fused.begin(), fused.end(), row.final.begin(), fused.begin(), std::plus<>());
    Floats key = published::times(scene.weight(w + "wkv.weight"), published::norm(fused, scene.weight(w + "in_norm.weight"), 1e-20));
    key = published::norm(key, scene.weight(w + "kv_norm.weight"), 1e-20);
    for (size_t i = 0; i < kKv; ++i) key[i] *= scene.weight(w + "gate")[i];
    for (size_t i = 0; i < 64; i += 2) {
        const float x = key[448 + i], y = key[449 + i], c = row.phase[i], s = row.phase[i + 1];
        key[448 + i] = x * c - y * s;
        key[449 + i] = y * c + x * s;
    }
    return key;
}

// One round up to the point where attention reads its windows. [chat][stage][place] rows of 512, checked equal on all ranks.
Floats draft_windows(Scene& scene) {
    std::string err;
    demand(scene.pin(err), err);
    bool fused = false;
    for (const auto& q : scene.graph) {
        const Op op = q[0].op;
        const bool window = op == Op::decode_window || op == Op::swa || op == Op::swa_mme_gather || op == Op::ring_update;
        if (!fused || window) scene.run(q);
        fused = fused || q[0].outputs[0].name == "fused";
    }
    scene.port.release();
    const Floats ring = scene.get("ring");
    for (unsigned r = 1; r < 4; ++r) CHECK(scene.get("ring", r) == ring);
    return ring;
}
Floats shown(const Floats& ring, unsigned chat, unsigned stage, int32_t p) {
    const auto at = ring.begin() + long(((chat * 3 + stage) * 128 + unsigned(p % 128)) * kKv);
    return Floats(at, at + kKv);
}
// How far the residual in a shown row is from the published one. 1 means it has none.
double residual_error(const Scene& scene, const Floats& ring, unsigned chat, unsigned stage, int32_t p) {
    Floats added = shown(ring, chat, stage, p);
    const Floats raw = raw_key(chat, stage, p);
    std::transform(added.begin(), added.end(), raw.begin(), added.begin(), std::minus<>());
    return distance(added, residual(scene, chat, stage, p));
}

void test_window(const std::filesystem::path& objects) {
    Scene scene(objects);
    set_window_weights(scene);
    // Chat 0 has a full window, all of it captured. Chat 1 is shorter than its window.
    scene.add_rows(0, 300, 172);
    scene.add_rows(1, 40, 0);
    const Floats first = draft_windows(scene);
    double worst = 0;
    for (unsigned stage = 0; stage < 3; ++stage) {
        for (int32_t p : {172, 173, 200, 255, 256, 298, 299}) worst = std::max(worst, residual_error(scene, first, 0, stage, p));
        for (int32_t p : {0, 1, 20, 38, 39}) worst = std::max(worst, residual_error(scene, first, 1, stage, p));
    }
    CHECK_OK(worst < kClose, std::to_string(worst));
    // No row of either window is left as the target wrote it, and nothing is made up before a chat's first row.
    unsigned raw_rows = 0;
    for (unsigned stage = 0; stage < 3; ++stage) {
        for (int32_t p = 172; p < 300; ++p) raw_rows += shown(first, 0, stage, p) == raw_key(0, stage, p);
        for (int32_t p = 0; p < 40; ++p) raw_rows += shown(first, 1, stage, p) == raw_key(1, stage, p);
        for (int32_t p = 40; p < 128; ++p) CHECK(shown(first, 1, stage, p) == Floats(kKv));
    }
    CHECK(raw_rows == 0);

    // The next round only owes the rows of the last one. The row the graph adjusted while it was the newest gets the
    // same bits from the other path.
    const auto owed = [&](unsigned chat) {
        std::vector<int32_t> rows;
        for (const auto& row : scene.crew.all[2]->committed->owed({chat, scene.ends[chat], 9, 1})) rows.push_back(row.position);
        return rows;
    };
    CHECK(owed(0).empty());
    scene.add_rows(0, 305, 300);
    scene.add_rows(1, 41, 40);
    std::string err;
    demand(scene.pin(err), err);
    CHECK((owed(0) == std::vector<int32_t>{299, 300, 301, 302, 303}));
    CHECK((owed(1) == std::vector<int32_t>{39}));
    scene.port.release();
    const Floats second = draft_windows(scene);
    for (unsigned stage = 0; stage < 3; ++stage) {
        for (int32_t p = 177; p < 300; ++p) CHECK(shown(second, 0, stage, p) == shown(first, 0, stage, p));
        for (int32_t p = 0; p < 40; ++p) CHECK(shown(second, 1, stage, p) == shown(first, 1, stage, p));
        for (int32_t p : {300, 303, 304}) CHECK(residual_error(scene, second, 0, stage, p) < kClose);
        CHECK(residual_error(scene, second, 1, stage, 40) < kClose);
    }
    // A repeat of the round has nothing left to do: only the graph's own chains run, and the windows stay.
    const unsigned before = scene.launches();
    const Floats third = draft_windows(scene);
    const unsigned graph_only = scene.launches() - before;
    CHECK(third == second);
    scene.add_rows(0, 306, 305);
    scene.add_rows(1, 42, 41);
    const unsigned again = scene.launches();
    draft_windows(scene);
    CHECK(scene.launches() - again == graph_only + 4 * 3);  // three chains a rank for both chats' rows together
    std::printf("window: worst residual error %.5f over 13 rows a stage, 0 raw rows left of 168\n", worst);
}

void test_window_limits(const std::filesystem::path& objects) {
    Scene scene(objects);
    set_window_weights(scene);
    // The engine feeds only the newest prompt row. The rows before it must stay exactly the target's.
    scene.add_rows(0, 200, 199);
    scene.add_rows(1, 200, 199);
    const Floats ring = draft_windows(scene);
    for (unsigned stage = 0; stage < 3; ++stage) {
        for (int32_t p = 72; p < 199; ++p) CHECK(shown(ring, 0, stage, p) == raw_key(0, stage, p));
        CHECK(residual_error(scene, ring, 0, stage, 199) < kClose);
    }
    // A chat that starts again in the slot sees nothing of the old one's adjusted rows.
    scene.add_rows(0, 210, 200);
    draft_windows(scene);
    for (auto& rank : scene.crew.all) rank->committed->rollback(0, 150);
    std::string err;
    CHECK(!scene.pin(err));
    scene.port.release();
    scene.ends[0] = 0;
    scene.add_rows(0, 205, 204);
    const Floats restarted = draft_windows(scene);
    for (unsigned stage = 0; stage < 3; ++stage)
        for (int32_t p = 77; p < 204; ++p) CHECK(shown(restarted, 0, stage, p) == raw_key(0, stage, p));
    // Ranks that disagree on the rows to adjust stop the round instead of drafting from different windows.
    scene.add_rows(0, 208, 205);
    demand(scene.pin(err), err);
    const std::array<uint16_t, 3 * kKv> keys{};
    demand(scene.crew.all[1]->committed->settle(scene.live[0], 204, keys, err), err);
    CHECK(!scene.port.launch(scene.graph[0], scene.views, err));
    CHECK_OK(err.find("ranks owe different window rows") != err.npos, err);
    // The store refuses keys for the newest row and for rows it does not owe.
    CHECK(!scene.crew.all[1]->committed->settle(scene.live[0], 207, keys, err));
    CHECK(!scene.crew.all[1]->committed->settle(scene.live[0], 100, keys, err));
    scene.port.release();
}

// ---------------------------------------------------------------- fix 5: what the translator adds to

void test_translator(Scene& scene) {
    const std::string b = "selected_prefix_bridge.";
    for (const std::string part : {"read_gate", "read_down"}) scene.fill(b + part + ".0.weight", .03f);
    scene.fill(b + "read_up.0.weight", .1f);
    scene.set(b + "fp32_controls.read_res_scales", {.75f, .5f});
    const size_t rows = 8 * Scene::capacity;
    const Floats state = noise(rows * kHidden, 4.f, 51), normed = noise(rows * kHidden, 1.f, 52);
    scene.put("state", state);
    scene.put("read_norm", normed);
    scene.run(scene.find(Op::translate, 1));
    Floats want, old;
    for (size_t row = 0; row < rows; ++row) {
        const std::span<const float> x(normed.data() + row * kHidden, kHidden);
        Floats low = published::times(scene.weight(b + "read_down.0.weight"), x);
        const Floats gate = published::times(scene.weight(b + "read_gate.0.weight"), x);
        for (size_t i = 0; i < low.size(); ++i) low[i] *= published::silu(gate[i]);
        Floats add = published::times(scene.weight(b + "read_up.0.weight"), low), raw = add;
        for (size_t i = 0; i < kHidden; ++i) {
            raw[i] = state[row * kHidden + i] + .75f * add[i];
            add[i] = x[i] + .75f * add[i];
        }
        want = published::join({want, add});
        old = published::join({old, raw});
    }
    for (unsigned r = 0; r < 4; ++r) CHECK(distance(scene.get("translated", r), want) < kClose);
    CHECK(distance(old, want) > kFar);
    CHECK(scene.get("state") == state && scene.get("read_norm") == normed);  // both inputs are still whole
    std::printf("translator: error %.5f, on the raw state %.3f\n", distance(scene.get("translated"), want), distance(old, want));
}

// ---------------------------------------------------------------- the query heads keep their scale

// The published position phases: base 160000, stretched 16 times from a context of 65536, ramp between pairs 15 and 25.
void turn(std::span<float> tail, int32_t p) {
    for (size_t i = 0; i < 32; ++i) {
        const double ramp = std::clamp((double(i) - 15.) / 10., 0., 1.);
        const double angle = double(p) * std::pow(160000., -double(i) / 32.) * (1. - ramp + ramp / 16.);
        const double re = tail[2 * i], im = tail[2 * i + 1];
        tail[2 * i] = float(re * std::cos(angle) - im * std::sin(angle));
        tail[2 * i + 1] = float(re * std::sin(angle) + im * std::cos(angle));
    }
}

void test_query(Scene& scene) {
    const std::string stem = "mtp.0.attn.";
    const auto even = [](size_t) { return -6; };
    const Floats down = scene.fill_packed(stem + "wq_a", even), key = scene.fill_packed(stem + "wkv", even);
    // Heads of one block of four differ up to eight times in size, as trained heads do.
    const Floats up = scene.fill_packed(stem + "wq_b", [](size_t row) { return -int(row / kKv % 4) - 5; });
    scene.fill(stem + "q_norm.weight", 1.f);
    scene.fill(stem + "kv_norm.weight", 1.f);
    const size_t rows = 8 * Scene::capacity, heads = 16;
    scene.put("streams0", noise(rows * 4 * kHidden, 1.f, 61));
    scene.run(scene.find(Op::mla, 0));

    // The attention's workspace: normed input, stream mixes, query heads, KV.
    const auto padded = [](Bytes n) { return (n + 255) & ~Bytes(255); };
    const Bytes input = static_cast<ds::lower::Binding<Crew>*>(scene.lowering.owner.get())->work(0);
    const Bytes query = input + padded(rows * kHidden * 2) + padded(rows * 24 * 4), kv = query + padded(rows * heads * kKv * 2);
    const Floats x = scene.get(0, input, rows * kHidden);
    Floats want, same_size, want_kv;
    for (size_t row = 0; row < rows; ++row) {
        const std::span<const float> in(x.data() + row * kHidden, kHidden);
        const int32_t p = scene.ends[row / 8] + int32_t(row % 8);
        Floats q = published::times(up, published::norm(published::times(down, in), scene.weight(stem + "q_norm.weight"), 1e-20));
        Floats own = published::norm(published::times(key, in), scene.weight(stem + "kv_norm.weight"), 1e-20);
        for (size_t h = 0; h < heads; ++h) turn(std::span(q).subspan(h * kKv + 448, 64), p);
        turn(std::span(own).last(64), p);
        want = published::join({want, q});
        want_kv = published::join({want_kv, own});
        const Floats ones(kKv, 1.f);
        for (size_t h = 0; h < heads; ++h)
            same_size = published::join({same_size, published::norm(std::span(q).subspan(h * kKv, kKv), ones, 1e-20)});
    }
    const double error = distance(scene.get(0, query, want.size()), want), kv_error = distance(scene.get(0, kv, want_kv.size()), want_kv);
    CHECK_OK(error < kClose, std::to_string(error));
    CHECK_OK(kv_error < kClose, std::to_string(kv_error));
    CHECK(distance(same_size, want) > kFar);
    std::printf("query: error %.5f, KV %.5f, with every head at one size %.3f\n", error, kv_error, distance(same_size, want));
}

int fixes(const std::filesystem::path& scratch) {
    const auto objects = scratch / "objects";
    write_objects(objects);
    test_lowering_contract(scratch);
    {
        Scene scene(objects);
        scene.add_rows(0, 200, 199);
        scene.add_rows(1, 40, 39);
        std::string err;
        demand(scene.pin(err), err);
        scene.run(scene.graph[0]);  // the gather binds the launch table the attention reads
        for (unsigned r = 0; r < 4; ++r)
            std::memset(scene.crew.dev(r).memory.at(scene.address(r, "union"), 2 * 768 * 4), 0xff, 2 * 768 * 4);
        test_gate(scene);
        test_context(scene);
        test_mixes(scene);
        test_translator(scene);
        test_query(scene);
        scene.port.release();
    }
    test_window(objects);
    test_window_limits(objects);
    return 0;
}

// ---------------------------------------------------------------- whole drafts on the real pack

// One recorded drafting position: what the target held there, what the reference drafted, what the target chose.
struct Recording {
    int32_t end = 0, rows = 0, anchor = 0;
    std::array<int32_t, 8> drafts{}, best{};
    std::vector<int32_t> tokens, lists;
    std::vector<uint16_t> taps, final, windows, globals;
    Floats phase;

    explicit Recording(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        const auto read = [&](auto* data, size_t n) { in.read(reinterpret_cast<char*>(data), std::streamsize(n * sizeof *data)); };
        const auto fill = [&](auto& v, size_t n) { v.resize(n); read(v.data(), n); };
        read(&end, 1);
        read(&rows, 1);
        read(&anchor, 1);
        demand(in && end > 0 && rows == std::min(end, 128), "bad recording " + path.string());
        read(drafts.data(), 8);
        read(best.data(), 8);
        const size_t n = size_t(rows), all = size_t(end);
        fill(tokens, all);
        fill(lists, 2 * 512);
        fill(taps, n * 4 * kHidden);
        fill(final, n * kHidden);
        fill(windows, 3 * n * kKv);
        fill(phase, n * 64);
        fill(globals, all * kKv);
        demand(bool(in), "short recording " + path.string());
    }
};

void load_recording(Rank& rank, unsigned slot, const Recording& at) {
    auto& memory = rank.card.device.memory;
    const Bytes globals = memory.make(at.globals.size() * 2);
    std::memcpy(memory.at(globals, at.globals.size() * 2), at.globals.data(), at.globals.size() * 2);
    ds::producer::Directory directory{1, {}, std::vector<int32_t>(size_t(at.end + 127) / 128, 0)};
    for (int32_t i = 0; i < at.end; ++i) directory.leaves.push_back(globals + Bytes(i) * 1024);
    std::string err;
    for (int32_t i = 0; i < at.rows; ++i) {
        const int32_t p = at.end - at.rows + i;
        const auto n = size_t(i);
        for (size_t s = 0; s < 3; ++s)
            std::memcpy(memory.at(rank.views.kv[s].cache_va + slot * rank.slot_bytes + Bytes(p % int32_t(kRing)) * 1024, 1024),
                        at.windows.data() + (s * size_t(at.rows) + n) * kKv, 1024);
        ds::producer::Capture row;
        row.taps.assign(at.taps.begin() + long(n * 4 * kHidden), at.taps.begin() + long((n + 1) * 4 * kHidden));
        std::copy_n(at.final.begin() + long(n * kHidden), kHidden, row.final_hidden.begin());
        std::copy_n(at.phase.begin() + long(n * 64), 64, row.phase.begin());
        for (size_t j = 0; j < 2; ++j) std::copy_n(at.lists.begin() + long(j * 512), 512, row.lists[j].begin());
        row.limit = p + 1;
        demand(rank.committed->stage(slot, p, std::move(row), err), err);
    }
    demand(rank.committed->commit(slot, 1, 0, at.tokens, directory, err), err);
}

// Rank payloads, embedding and head straight from their files, then the real stage runner over the simulated cards.
struct RealDrafter {
    Crew crew;
    std::array<ds::State, 4> states{};
    std::array<ds::Allocation, 4> alloc{};
    ds::Lowering lowering;
    sp::Settings settings;
    std::unique_ptr<Port> port;
    sp::DSpine2StageRunner runner;

    RealDrafter(const std::filesystem::path& objects, const std::string& pack, const std::filesystem::path& recordings,
                unsigned chats)
        : settings{int(kVocab), int(kMask), 1, 128, 1, chats}, port(std::make_unique<Port>(crew, settings)) {
        const auto cfg = sc::DSpine2Config::from("1", pack.c_str());
        const Bytes arena = sp::Scratch::plan(chats).bytes;
        std::string err;
        const bool loaded = crew.dspine2_cards([&](unsigned r, std::string& why) {
            if (!sc::load_sidecar(cfg, {r, 4, true}, states[r], &why)) return false;
            auto& memory = crew.dev(r).memory;
            alloc[r] = {memory.map_file(states[r].rank_path) + states[r].header.data_offset, memory.make(arena), arena, {}};
            alloc[r].memory = {0, states[r].manifest.replaces_aligned_bytes, states[r].header.data_bytes, 0, 0};
            place_target(*crew.all[r], recordings, chats);
            return true;
        }, err);
        demand(loaded, err);
        lowering = ds::dspine2_bind_lowering(crew, objects, states, alloc, settings, err);
        demand(lowering.owner != nullptr, err);
        std::array<sp::Rank, 4> ranks;
        for (unsigned r = 0; r < 4; ++r)
            ranks[r] = sp::Rank::loaded(states[r], alloc[r].payload, alloc[r].arena, arena, alloc[r].memory);
        demand(runner.bind(ranks, settings, *port, err), err);
    }
    static void place_target(Rank& rank, const std::filesystem::path& recordings, unsigned chats) {
        auto& memory = rank.card.device.memory;
        const Bytes embed = memory.map_file(recordings / "embed.bf16"), head = memory.map_file(recordings / "head.bf16");
        rank.slot_bytes = 3 * kRing * 1024;
        rank.pool_bytes = chats * rank.slot_bytes;
        rank.pool_va = memory.make(rank.pool_bytes);
        for (unsigned s = 0; s < 3; ++s)
            rank.views.kv.push_back({int(37 + s), kKv, 128, kRing, chats, rank.pool_va + s * kRing * 1024});
        rank.committed = std::make_unique<ds::CommittedStore<sim::Device>>(
            rank.card.device, chats, embed, head + Bytes(rank.rank) * kVocab / 4 * kHidden * 2, kVocab);
    }
};

unsigned kept(const std::array<int32_t, 8>& drafts, const std::array<int32_t, 8>& best) {
    return unsigned(std::mismatch(drafts.begin(), drafts.end(), best.begin()).first - drafts.begin());
}

int replay(const std::filesystem::path& scratch, const std::string& pack, const std::filesystem::path& folder) {
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(folder))
        for (const auto& f : std::filesystem::directory_iterator(folder))
            if (f.path().extension() == ".recording") files.push_back(f.path());
    if (files.empty() || !std::filesystem::exists(std::filesystem::path(pack) / "dspine2_manifest.json")) {
        std::printf("no pack at %s or no recordings in %s, skipped\n", pack.c_str(), folder.c_str());
        return 77;
    }
    std::ranges::sort(files);
    demand(files.size() <= 16, "at most 16 recordings a run");
    write_objects(scratch / "objects");
    RealDrafter drafter(scratch / "objects", pack, folder, unsigned(files.size()));
    std::vector<Recording> recordings;
    std::vector<sp::Chat> chats;
    for (const auto& f : files) {
        recordings.emplace_back(f);
        const auto slot = unsigned(chats.size());
        for (auto& rank : drafter.crew.all) load_recording(*rank, slot, recordings.back());
        chats.push_back({slot, recordings.back().end, recordings.back().anchor, 1});
    }
    std::vector<sp::Tokens> drafts;
    std::string err;
    CHECK_OK(drafter.runner.propose(chats, drafts, err), err);
    if (drafts.size() != files.size()) return 1;
    unsigned same = 0, whole = 0, ours = 0, reference = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& at = recordings[i];
        const unsigned agree = kept(drafts[i], at.drafts), mine = kept(drafts[i], at.best), theirs = kept(at.drafts, at.best);
        same += agree;
        whole += agree == 8;
        ours += mine;
        reference += theirs;
        std::printf("%s: %u of 8 drafts as the reference, kept %u, reference kept %u\n", files[i].stem().c_str(), agree, mine, theirs);
    }
    std::printf("replay: %zu positions, %u drafted as the reference, %u of %zu drafts agree, kept %u, reference kept %u\n",
                files.size(), whole, same, 8 * files.size(), ours, reference);
    // Card arithmetic is BF16 and the reference FP32, so a tie may fall the other way, and every later draft of that
    // position follows it. Ties are rare: most positions must match whole, and what the target keeps must not suffer.
    CHECK(whole * 4 >= files.size() * 3);
    CHECK(ours * 10 >= reference * 9);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    int status = 2;
    try {
        if (mode == "fixes" && argc == 3) status = fixes(argv[2]);
        if (mode == "replay" && argc == 5) status = replay(argv[2], argv[3], argv[4]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_failures;
    }
    if (status == 2 && !g_failures)
        std::fprintf(stderr, "usage: %s fixes <scratch> | replay <scratch> <pack> <recordings>\n", argv[0]);
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
    return g_failures ? 1 : status;
}
