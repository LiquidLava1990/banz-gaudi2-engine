// SPDX-License-Identifier: Apache-2.0
// The FP8 chains of the DeepSeek V4.1 matrix attention (BANZ_DSV41_MME_ATTN_FP8) against the BF16 chain, with no card.
//
// The test plans the SRAM and builds the op lists with the engine's own code, then runs those very lists: matrix ops on
// the host, vector ops either through a host model of the four kernels or through the real kernels in the vendor TPC
// simulator. So a wrong bank, scale address, stride, flag or number format shows up as a wrong answer.
//
//   plan                    switches, SRAM regions, data flow of each launch, waits, op counts and chain bytes, and that
//                           the kernel sources have every mode and flag a launch asks for
//   parity                  BF16, FP8 QK and FP8 QK + PV answers against an FP64 reference
//   sim <simulator> <elfs>  the same with the compiled kernels, and the host model held against them
//
// The column scaled layout is the planted fault: it is what BANZ_DSV41_MME_ATTN_FP8=1 used to pick, no kernel has it, and
// `plan` must name its launches while `parity` and `sim` must see its answer go wrong.
#include "banz/chained_step_ecb.hpp"
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/attention/mme_attn_shape.hpp"
#include "banz/core/chain/bank_order.hpp"
#include "banz/layer_graph.hpp"
#include "banz/native_mme_desc.hpp"
#include "tpcsim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dsv = banz::core::attention;
using Tile = dsv::MmeAttnCache::TileMeta;
using Ops  = std::vector<ge::ChainOpSpec>;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
}

constexpr uint64_t kMiB       = 1ULL << 20u;
constexpr uint64_t kSramBase  = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes = 47ULL * kMiB;
constexpr uint64_t kHbm       = 0x1001000000000000ULL;
constexpr uint64_t kTextVa    = kHbm;                   // four kernel texts, never read through this address
constexpr uint64_t kScratchVa = kHbm + 0x10000000ULL;   // key lists, slots and masks of every tile
constexpr uint64_t kQVa       = kHbm + 0x20000000ULL;
constexpr uint64_t kCacheVa   = kHbm + 0x40000000ULL;
constexpr uint64_t kWindowVa  = kHbm + 0x50000000ULL;
constexpr uint64_t kOutVa     = kHbm + 0x60000000ULL;
constexpr uint64_t kSinkVa    = kHbm + 0x80000000ULL;
constexpr uint32_t kPageRows  = 64u;    // rows a stored page holds
constexpr uint32_t kPages     = 64u;
constexpr uint32_t kRingRows  = 640u;   // rows of a chat's window ring
constexpr uint32_t kChats     = 3u;
constexpr uint8_t  kPoison    = 0x5Au;

// ---- number formats ----

float bf16_float(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t to_bf16(float f) {  // nearest, ties to even
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

// FP8 E4M3 as the kernels write it: clamped to 240, nearest, ties to even, subnormals of 2^-9. Their two steps (odd, then
// even) round once.
uint8_t to_fp8(float v) {
    const float   a    = std::min(std::fabs(v), 240.0f);
    const uint8_t sign = std::signbit(v) ? 0x80u : 0u;
    if (a < 0x1p-6f) return uint8_t(sign | uint8_t(std::nearbyintf(a * 512.0f)));
    int         e = 0;
    const float m = std::frexp(a, &e);  // a = m 2^e, m in [0.5, 1)
    return uint8_t(sign | uint8_t(((e + 6) << 3) + int(std::nearbyintf(m * 16.0f)) - 8));
}

float fp8_float(uint8_t c) {
    const int   e = (c >> 3u) & 15, m = c & 7;
    const float a = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
    return (c & 0x80u) ? -a : a;
}

const std::array<float, 256>& fp8_table() {
    static const std::array<float, 256> t = [] {
        std::array<float, 256> v{};
        for (size_t c = 0u; c < v.size(); ++c) v[c] = fp8_float(uint8_t(c));
        return v;
    }();
    return t;
}

void test_formats() {
    bool codes = true;
    for (uint32_t c = 0u; c < 256u; ++c) {
        if ((c & 0x7fu) < 0x78u) codes = codes && to_fp8(fp8_float(uint8_t(c))) == c;
    }
    check(codes, "every finite FP8 code reads back as itself");
    check(to_fp8(1e9f) == 0x77u && to_fp8(-1e9f) == 0xf7u && fp8_float(0x77u) == 240.0f, "FP8 clamps at 240");
    check(to_fp8(1.0625f) == to_fp8(1.0f) && to_fp8(1.1875f) == to_fp8(1.25f), "FP8 ties go to the even code");
    check(to_fp8(0x1p-6f * 0.99f) == 0x08u && to_fp8(0x1p-11f) == 0u, "FP8 rounds up into the normals and down to zero");
}

// ---- the card's memory ----

void parallel(uint32_t n, const std::function<void(uint32_t)>& fn) {
    const uint32_t workers = std::min({8u, std::max(1u, std::thread::hardware_concurrency()), std::max(1u, n)});
    std::vector<std::thread> pool;
    for (uint32_t w = 0u; w < workers; ++w) {
        pool.emplace_back([&fn, n, w, workers] {
            for (uint32_t i = n * w / workers; i < n * (w + 1u) / workers; ++i) fn(i);
        });
    }
    for (std::thread& t : pool) t.join();
}

struct Card {
    tsim::Memory mem;  // regions at the engine's addresses, each between guard bands

    void add(uint64_t va, uint64_t bytes, bool writable) {
        tsim::Region r;
        r.va       = va;
        r.bytes    = bytes;
        r.writable = writable;
        r.raw.assign(tsim::Region::kGuard * 2u + bytes, tsim::Region::kCanary);
        std::memset(r.data(), kPoison, bytes);
        mem.regions.push_back(std::move(r));
    }

    template <typename T>
    T* at(uint64_t va, uint64_t count) {
        tsim::Region* r = mem.find(va, count * sizeof(T));
        if (r != nullptr) return reinterpret_cast<T*>(r->data() + (va - r->va));
        mem.note("no region", va, count * sizeof(T));
        return nullptr;
    }

    bool clean() const {
        for (const std::string& v : mem.violations) std::fprintf(stderr, "    %s\n", v.c_str());
        return mem.violations.empty() &&
               std::all_of(mem.regions.begin(), mem.regions.end(), [](const tsim::Region& r) { return r.guards_ok(); });
    }
};

uint64_t va_of(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

std::array<uint32_t, 5> sizes_of(const ge::BlockTpcTensor& t) {
    return {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
}

std::array<uint32_t, 5> strides_of(const ge::BlockTpcTensor& t) {
    return {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
}

uint64_t elements_of(const ge::BlockTpcTensor& t) {
    uint64_t last = 0ULL;
    for (size_t d = 0u; d < 5u; ++d) last += uint64_t(std::max(1u, sizes_of(t)[d]) - 1u) * strides_of(t)[d];
    return last + 1ULL;
}

uint32_t type_of(const ge::BlockTpcTensor& t) { return t.tensor_config & 0xFu; }

uint64_t element_bytes(const ge::BlockTpcTensor& t) {
    const uint32_t dt = type_of(t);
    return dt == ge::kTpcDtBf16 ? 2ULL : (dt == ge::kTpcDtFp8_143 ? 1ULL : 4ULL);
}

ge::BlockTpcTensor tensor_nd(uint64_t va, ge::TpcTensorDataType dt, const std::vector<uint32_t>& dims) {
    ge::BlockTpcTensor t = ge::make_tpc_tensor_2d(va, dt, dims[0], dims.size() > 1u ? dims[1] : 1u);
    t.tensor_config      = (t.tensor_config & ~(7u << 16u)) | (uint32_t(dims.size() - 1u) << 16u);
    if (dims.size() > 2u) t.dim_2_size = dims[2], t.dim_2_stride = dims[0] * dims[1];
    if (dims.size() > 3u) t.dim_3_size = dims[3], t.dim_3_stride = dims[0] * dims[1] * dims[2];
    return t;
}

// ---- what the kernel sources can do ----

struct KernelAbi {
    uint32_t softmax_flags = 0u;
    uint32_t merge_flags   = 0u;
    bool     merge_mode3   = false;  // mode 3 is the only one
    bool     gather_012    = false;  // modes 0 to 2
};

std::string kernel_source(const char* name) {
    std::ifstream     f(std::string(BANZ_SOURCE_DIR) + "/kernels/src/" + name + ".c");
    std::stringstream s;
    s << f.rdbuf();
    check(!s.str().empty(), std::string("kernel source ") + name + " reads");
    return s.str();
}

uint32_t flag_bits(const std::string& src, const std::string& prefix) {
    const std::regex one("#define\\s+" + prefix + "\\w+\\s+\\(1 << (\\d+)\\)");
    uint32_t         bits = 0u;
    for (std::sregex_iterator it(src.begin(), src.end(), one), end; it != end; ++it) bits |= 1u << std::stoul((*it)[1]);
    return bits;
}

const KernelAbi& kernel_abi() {
    static const KernelAbi abi = [] {
        const std::string softmax = kernel_source("banz_mme_dsa_softmax_bf16");
        const std::string merge   = kernel_source("banz_mme_prefill_flash_sink_bf16");
        const std::string gather  = kernel_source("banz_dsv4_kv_gather_bf16");
        KernelAbi a{};
        a.softmax_flags = flag_bits(softmax, "DSA_SM_FLAG_");
        a.merge_flags   = flag_bits(merge, "PF_FLAG_");
        a.merge_mode3   = merge.find("if (mode != 3) return;") != std::string::npos;
        a.gather_012    = gather.find("if (mode < 0 || mode > 2 || count <= 0) return;") != std::string::npos;
        check(a.softmax_flags != 0u && a.merge_flags != 0u && a.merge_mode3 && a.gather_012, "kernel sources parse");
        return a;
    }();
    return abi;
}

enum class Kernel { Gather, Softmax, Merge, QuantQ, None };

Kernel kernel_of(const dsv::MmeAttnCache& c, const ge::ChainOpSpec& op) {
    const uint64_t va = op.tpc.kernel_text_hbm_va;
    if (va == c.gather_va) return Kernel::Gather;
    if (va == c.softmax_va) return Kernel::Softmax;
    if (va == c.merge_va) return Kernel::Merge;
    return va == c.bf16_to_f8_va ? Kernel::QuantQ : Kernel::None;
}

bool is_mme(const ge::ChainOpSpec& op) { return op.engine_group == ge::kScalGroupMme; }

// Why the kernel of `op` would not do what the launch asks for; empty when it does.
std::string refused(const dsv::MmeAttnCache& c, const ge::ChainOpSpec& op) {
    if (is_mme(op)) return "";
    const std::vector<uint32_t>& s = op.tpc.srfs;
    const KernelAbi&             a = kernel_abi();
    switch (kernel_of(c, op)) {
        case Kernel::Gather:  return s.size() == 2u && s[1] <= 2u ? "" : "gather mode";
        case Kernel::Softmax: return s.size() == 9u && (s[7] & ~a.softmax_flags) == 0u ? "" : "softmax flag";
        case Kernel::QuantQ:  return s.size() == 3u && s[0] == 0u ? "" : "quantizer mode";
        case Kernel::Merge:
            if (s.size() != 13u || s[0] != 3u) return "merge mode";
            return (s[1] & ~a.merge_flags) == 0u ? "" : "merge flag";
        case Kernel::None: break;
    }
    return "unknown kernel";
}

// ---- host model of the kernels ----

using Tensors = std::vector<ge::BlockTpcTensor>;

template <typename T>
T* whole(Card& card, const ge::BlockTpcTensor& t) {
    return card.at<T>(va_of(t), elements_of(t));
}

// 1 / x as the quantizers take it: a guess from the exponent, then three Newton steps whose product x y rounds on its own.
// Its last bit decides which way an exact tie goes, and the layer's rows, on an FP8 grid already, have many of those.
float kernel_reciprocal(float x) {
    int32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bits    = 0x7EF127EA - bits;
    float y = 0.0f;
    std::memcpy(&y, &bits, 4);
    for (int step = 0; step < 3; ++step) {
        const volatile float product = x * y;  // volatile: the compiler may not fuse it into the difference
        y = std::fma(y, 1.0f - product, y);
    }
    return y;
}

// max(amax, 1e-30) / 240 of one BF16 row, and its FP8 codes.
float quantize_row(const uint16_t* in, uint32_t n, uint8_t* out) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) amax = std::max(amax, std::fabs(bf16_float(in[i])));
    const float scale = std::max(amax, 1.0e-30f) * (1.0f / 240.0f), inverse = kernel_reciprocal(scale);
    for (uint32_t i = 0u; i < n; ++i) out[i] = to_fp8(bf16_float(in[i]) * inverse);
    return scale;
}

void host_quant_q(Card& card, const Tensors& t, const std::vector<uint32_t>& s) {
    const uint16_t* in    = whole<uint16_t>(card, t[0]);
    uint8_t*        out   = whole<uint8_t>(card, t[1]);
    float*          scale = whole<float>(card, t[2]);
    if (in == nullptr || out == nullptr || scale == nullptr) return;
    const uint32_t k = s[2];
    parallel(s[1], [&](uint32_t r) { scale[r] = quantize_row(in + size_t(r) * k, k, out + size_t(r) * k); });
}

void host_gather(Card& card, const Tensors& t, const std::vector<uint32_t>& s) {
    const uint32_t  count = s[0], mode = s[1], d = t[0].dim_0_size;
    const uint16_t* pages = whole<uint16_t>(card, t[0]);
    const uint16_t* ring  = whole<uint16_t>(card, t[1]);
    const int32_t*  block = whole<int32_t>(card, t[2]);
    const int32_t*  slot  = whole<int32_t>(card, t[3]);
    uint16_t*       bf    = mode <= 1u ? whole<uint16_t>(card, t[4]) : nullptr;
    uint8_t*        f8    = mode >= 1u ? whole<uint8_t>(card, t[5]) : nullptr;
    float*          scale = mode >= 1u ? whole<float>(card, t[6]) : nullptr;
    if (pages == nullptr || ring == nullptr || block == nullptr || slot == nullptr) return;
    if ((mode <= 1u && bf == nullptr) || (mode >= 1u && (f8 == nullptr || scale == nullptr))) return;
    const std::vector<uint16_t> zeros(d, 0u);
    parallel(count, [&](uint32_t i) {
        const bool                window = block[i] < 0;
        const ge::BlockTpcTensor& src    = window ? t[1] : t[0];
        const uint16_t*           row    = zeros.data();
        if (slot[i] >= 0) {
            row = (window ? ring : pages) + size_t(slot[i]) * src.dim_1_stride +
                  size_t(window ? ~block[i] : block[i]) * src.dim_3_stride;
        }
        if (bf != nullptr) std::memcpy(bf + size_t(i) * d, row, size_t(d) * 2u);
        if (f8 != nullptr) scale[i] = quantize_row(row, d, f8 + size_t(i) * d);
    });
}

void host_softmax(Card& card, const Tensors& t, const std::vector<uint32_t>& s) {
    const uint32_t  keys = s[0], heads = s[6], flags = s[7], rows = t[0].dim_1_size;
    const bool      qk = (flags & dsv::kDsaSmFlagFp8Qk) != 0u, pv = (flags & dsv::kDsaSmFlagFp8Pv) != 0u;
    float           log2_scale = 0.0f;
    std::memcpy(&log2_scale, &s[8], 4);
    const float*    score = whole<float>(card, t[0]);
    const uint32_t* mask  = whole<uint32_t>(card, t[1]);
    uint8_t*        p     = card.at<uint8_t>(va_of(t[2]), elements_of(t[2]) * element_bytes(t[2]));
    float*          ml    = whole<float>(card, t[3]);
    const float*    qsc   = qk ? whole<float>(card, t[4]) : nullptr;
    const float*    ksc   = qk ? whole<float>(card, t[5]) : nullptr;
    if (score == nullptr || mask == nullptr || p == nullptr || ml == nullptr) return;
    if (qk && (qsc == nullptr || ksc == nullptr)) return;
    parallel(rows, [&](uint32_t r) {
        const uint32_t* keep = mask + size_t(r / heads) * t[1].dim_1_stride;
        std::vector<float> x(keys, -1.0e37f);
        float m = -1.0e37f, top = -1.0e37f;
        bool  any = false;
        for (uint32_t c = 0u; c < keys; ++c) {
            if (((keep[c >> 5u] >> (c & 31u)) & 1u) == 0u) continue;
            x[c] = score[size_t(r) * keys + c] * (qk ? ksc[c] * qsc[r] : 1.0f) * log2_scale;
            m    = std::max(m, x[c]);
            if (pv) top = std::max(top, x[c] + std::log2(ksc[c]));
            any = true;
        }
        m = std::max(m, -1.0e30f);
        const float p_scale = pv && any ? std::max(std::exp2(top - m), 1.0e-30f) * (1.0f / 240.0f) : 1.0f;
        float       sum     = 0.0f;
        for (uint32_t c = 0u; c < keys; ++c) {
            const float e = x[c] - m < -125.0f ? 0.0f : std::exp2(x[c] - m);
            sum += e;
            if (pv) {
                p[size_t(r) * keys + c] = to_fp8(e * ksc[c] / p_scale);
            } else {
                const uint16_t b = to_bf16(e);
                std::memcpy(p + (size_t(r) * keys + c) * 2u, &b, 2);
            }
        }
        const float line[4] = {any ? m : -1.0e30f, sum, p_scale, any ? 1.0f : 0.0f};
        std::memcpy(ml + size_t(r) * 4u, line, sizeof(line));
    });
}

void host_merge(Card& card, const Tensors& t, const std::vector<uint32_t>& s) {
    const uint32_t flags = s[1], heads = s[4], q_start = s[5], tokens = s[7], d = t[0].dim_0_size, rows = t[0].dim_1_size;
    const bool     reset = (flags & dsv::kPfFlagResetAcc) != 0u, last = (flags & dsv::kPfFlagFinalize) != 0u;
    const bool     sink  = last && (flags & dsv::kPfFlagSink) != 0u;
    const float*   o     = whole<float>(card, t[0]);
    const float*   ml    = whole<float>(card, t[1]);
    float*         acc   = whole<float>(card, t[2]);
    float*         mla   = whole<float>(card, t[3]);
    uint16_t*      out   = last ? whole<uint16_t>(card, t[4]) : nullptr;
    const float*   sinks = sink ? whole<float>(card, t[6]) : nullptr;
    if (o == nullptr || ml == nullptr || acc == nullptr || mla == nullptr || (last && out == nullptr)) return;
    if (sink && sinks == nullptr) return;
    parallel(rows, [&](uint32_t r) {
        const uint32_t token = q_start + r / heads, head = r % heads;
        if (last && token >= std::min(tokens, t[4].dim_2_size)) return;
        const float mo = reset ? -1.0e30f : mla[size_t(r) * 2u], lo = reset ? 0.0f : mla[size_t(r) * 2u + 1u];
        const float mt = ml[size_t(r) * 4u], lt = ml[size_t(r) * 4u + 1u], p_scale = ml[size_t(r) * 4u + 2u];
        const float mn = std::max(lo > 0.0f ? mo : -1.0e30f, lt > 0.0f ? mt : -1.0e30f);
        const float ao = lo > 0.0f ? std::exp2(mo - mn) : 0.0f, an = lt > 0.0f ? std::exp2(mt - mn) : 0.0f;
        float       ln = lo * ao + lt * an;
        if (sink && ln > 0.0f) ln += std::exp2(sinks[head] * 1.4426950408889634f - mn);
        const float inv = last ? (ln > 0.0f ? 1.0f / ln : 0.0f) : 1.0f;
        for (uint32_t i = 0u; i < d; ++i) {
            const size_t at = size_t(r) * d + i;
            const float  v  = (lo > 0.0f ? acc[at] * (ao * inv) : 0.0f) + (lt > 0.0f ? o[at] * (an * p_scale * inv) : 0.0f);
            if (last) {
                out[size_t(token) * t[4].dim_2_stride + size_t(head) * t[4].dim_1_stride + i] = to_bf16(v);
            } else {
                acc[at] = v;
            }
        }
        if (!last) mla[size_t(r) * 2u] = mn, mla[size_t(r) * 2u + 1u] = ln;
    });
}

// ---- running an op list ----

using VectorRun = std::function<void(Card&, Kernel, const ge::TpcLaunchParams&)>;

void host_vector_op(Card& card, Kernel k, const ge::TpcLaunchParams& p) {
    switch (k) {
        case Kernel::Gather:  return host_gather(card, p.tensors, p.srfs);
        case Kernel::Softmax: return host_softmax(card, p.tensors, p.srfs);
        case Kernel::Merge:   return host_merge(card, p.tensors, p.srfs);
        case Kernel::QuantQ:  return host_quant_q(card, p.tensors, p.srfs);
        case Kernel::None:    return;
    }
}

// The operand of a matrix op as FP32: BF16 or FP8 E4M3.
std::vector<float> read_matrix(Card& card, uint64_t va, size_t n, ge::MmeDType dt) {
    std::vector<float> v(n, 0.0f);
    if (dt == ge::MmeDType::FP8_143) {
        const uint8_t* p = card.at<uint8_t>(va, n);
        for (size_t i = 0u; p != nullptr && i < n; ++i) v[i] = fp8_table()[p[i]];
    } else {
        const uint16_t* p = card.at<uint16_t>(va, n);
        for (size_t i = 0u; p != nullptr && i < n; ++i) v[i] = bf16_float(p[i]);
    }
    return v;
}

// C [n, m] = A [k, m] x B, B stored [n, k], or [k, n] when transposed; FP32 out.
void run_matrix_op(Card& card, const ge::ChainOpSpec& op) {
    const ge::MmeShapeKey& key = op.mme_tmpl->key;
    const size_t           m = key.m, k = key.k, n = key.n;
    const std::vector<float> a = read_matrix(card, op.mme_addr_a, m * k, key.dtype);
    std::vector<float>       b = read_matrix(card, op.mme_addr_b, n * k, key.dtype);
    float* const             c = card.at<float>(op.mme_addr_c, m * n);
    if (c == nullptr || key.out_dtype != ge::MmeDType::FP32) return check(false, "matrix op writes FP32 in the plan");
    if (key.trans_b != 0u) {
        std::vector<float> turned(n * k);
        for (size_t i = 0u; i < n; ++i) {
            for (size_t j = 0u; j < k; ++j) turned[j * n + i] = b[i * k + j];
        }
        b.swap(turned);
    }
    parallel(key.m, [&](uint32_t r) {
        std::vector<float> row(n, 0.0f);
        for (size_t j = 0u; j < k; ++j) {
            const float        x  = a[r * k + j];
            const float* const br = b.data() + j * n;
            if (x == 0.0f) continue;
            for (size_t i = 0u; i < n; ++i) row[i] += x * br[i];
        }
        std::memcpy(c + r * n, row.data(), n * sizeof(float));
    });
}

// Runs the list in order. A launch its kernel refuses writes nothing, as on the card.
void run_ops(Card& card, const dsv::MmeAttnCache& cache, const Ops& ops, const VectorRun& vector_op) {
    for (const ge::ChainOpSpec& op : ops) {
        if (is_mme(op)) {
            run_matrix_op(card, op);
        } else {
            vector_op(card, kernel_of(cache, op), op.tpc);
        }
    }
}

// ---- the session: switches, layouts, matrix templates ----

banz::core::MmeAttnShape live_shape() {
    ge::ModelGraphSpec spec{};
    std::string        err;
    const bool ok = ge::ModelGraphSpec::load_file(std::string(BANZ_SOURCE_DIR) + "/models/deepseek_v4_1_flash_1214.json",
                                                  spec, &err);
    check(ok, "model spec loads: " + err);
    return banz::core::mme_attn_shape_from_spec(spec.attention, 4u, dsv::kMmeAttnBk);
}

// The cache as MmeAttnCache::ensure_resources leaves it, from the switches of this process, without a card.
void set_up(dsv::MmeAttnCache& c) {
    c.shape = live_shape();
    std::string err;
    check(c.shape_supported(&err), "live shape supported: " + err);
    c.gather_va     = kTextVa;
    c.softmax_va    = kTextVa + 0x100000ULL;
    c.merge_va      = kTextVa + 0x200000ULL;
    c.bf16_to_f8_va = kTextVa + 0x300000ULL;
    c.dummy_va             = kScratchVa + c.scratch_slot_bytes();
    c.hbm_scr[0].dev_va    = c.hbm_scr[1].dev_va = kScratchVa;
    const dsv::MmeAttnCache::SramSpan sp{kSramBase, kSramBase + kSramBytes, kSramBytes};
    const auto z64  = dsv::MmeAttnCache::Bf16TileBytes::of(c.shape, dsv::kMmeAttnBq * c.shape.heads);
    const auto z128 = dsv::MmeAttnCache::Bf16TileBytes::of(c.shape, 128u * c.shape.heads);
    uint64_t   cur  = 0ULL;
    check(c.lay_out_bf16_banks(sp, z64, cur, &err), "BF16 banks fit: " + err);
    c.reset_optional_layouts();
    c.lay_out_bf16_128(sp, z128);
    if (c.sram128_dual_bank && dsv::mme_attn_deep_ks_on() && dsv::mme_attn_ks3_on()) c.lay_out_bf16_128_ks3(sp, z128);
    if (c.sram_dual_bank && dsv::mme_attn_ks3_on()) c.sram_ks3_ready = c.add_bf16_ks_bank(2u, sp, z64, cur);
    if (dsv::mme_attn_fp8_on() && c.sram_dual_bank) c.plan_fp8_layouts(sp);
    if (c.sram_ks3_ready && dsv::mme_attn_ks4_on()) c.sram_ks4_ready = c.add_bf16_ks_bank(3u, sp, z64, cur);
}

// The planted fault: the column scaled FP8 PV layouts the switch used to pick by default.
void plant_column_scale(dsv::MmeAttnCache& c) {
    c.sram64_fp8_pv  = dsv::MmeAttnFp8SramPlan::build(c.shape, kSramBase, kSramBytes, 64u, true, true, true);
    c.sram128_fp8_pv = dsv::MmeAttnFp8SramPlan::build(c.shape, kSramBase, kSramBytes, 128u, true, true, true);
    check(c.sram64_fp8_pv.ready && c.sram128_fp8_pv.ready, "column scaled layouts still plan");
}

void add_template(const ge::MmeShapeKey& key, ge::MmeDescriptorTemplate& tmpl, banz::MmeJobRange& range) {
    if (key.dtype == ge::MmeDType::FP8_143) {
        ge::NativeMmeOptions o{};
        o.mem_a = o.mem_b = o.mem_c = ge::MmeMemorySpace::SRAM;
        o.fp8_bias_a = o.fp8_bias_b = 7u;
        o.fp8_bias_out              = 0u;
        auto        res = ge::compile_gaudi2_mme_descriptor(key, o);
        std::string err;
        check(res.ok && !res.tmpl.descs.empty() && ge::validate_gaudi2_mme_desc(res.tmpl, &err, false),
              "FP8 matrix template compiles: " + err);
        tmpl = std::move(res.tmpl);
    } else {
        auto got = ge::synthesize_gaudi2_mme_template(key);
        check(got.has_value(), "BF16 matrix template compiles");
        if (got.has_value()) tmpl = std::move(*got);
    }
    range = banz::mme_job_range(tmpl);
}

dsv::MmeAttnPlanIndex templates(uint32_t bq, const banz::core::MmeAttnShape& sh) {
    using D = ge::MmeDType;
    dsv::MmeAttnPlanIndex pi{};
    pi.bq     = bq;
    pi.m_tile = bq * sh.heads;
    for (uint32_t t = 0u; t < dsv::kMmeAttnNumBkTiers; ++t) {
        const uint32_t bk = dsv::kMmeAttnBkTiers[t], m = pi.m_tile, d = sh.head_dim;
        add_template({m, d, bk, D::BF16, 0u, 1u, D::FP32, 1u}, pi.tmpl_qk[t], pi.fp_qk[t]);
        add_template({m, bk, d, D::BF16, 0u, 0u, D::FP32, 1u}, pi.tmpl_pv[t], pi.fp_pv[t]);
        add_template({m, d, bk, D::FP8_143, 0u, 1u, D::FP32, 1u}, pi.tmpl_qk_f8[t], pi.fp_qk_f8[t]);
        add_template({m, bk, d, D::FP8_143, 0u, 0u, D::FP32, 1u}, pi.tmpl_pv_f8[t], pi.fp_pv_f8[t]);
    }
    pi.fp8_usable = pi.fp8_pv_usable = true;
    return pi;
}

// The tiles of query chunks `chunks` over `keys` keys each, kinds and tail sizes as the engine's tile builder gives them.
std::vector<Tile> tiles_for(const std::vector<uint32_t>& chunks, uint32_t keys) {
    static constexpr uint32_t kMiddle[6] = {2u, 4u, 5u, 6u, 7u, 8u};
    const uint32_t    n = (keys + dsv::kMmeAttnBk - 1u) / dsv::kMmeAttnBk;
    std::vector<Tile> out;
    for (uint32_t qc : chunks) {
        for (uint32_t t = 0u; t < n; ++t) {
            const bool last = t + 1u == n;
            Tile       m{};
            m.qc   = qc;
            m.kind = n == 1u ? 0u : (t == 0u ? 1u : (last ? 3u : kMiddle[(t - 1u) % 6u]));
            m.bk   = last ? dsv::mme_attn_pick_tail_bk(keys - t * dsv::kMmeAttnBk) : dsv::kMmeAttnBk;
            out.push_back(m);
        }
    }
    return out;
}

enum class Mode { Bf16, Fp8Qk, Fp8Pv };

const char* name_of(Mode m) { return m == Mode::Bf16 ? "bf16" : (m == Mode::Fp8Qk ? "fp8 qk" : "fp8 qk+pv"); }

Ops build(const dsv::MmeAttnCache& c, const dsv::MmeAttnPlanIndex& pi, const dsv::MmeAttnLayerPlan& lp,
          const std::vector<Tile>& tiles, Mode mode) {
    Ops            ops;
    const uint32_t n = uint32_t(tiles.size());
    if (mode == Mode::Bf16) {
        c.build_pingpong_ops(pi, lp, tiles.data(), n, ops, pi.bq);
    } else {
        c.build_pingpong_ops_fp8(pi, lp, tiles.data(), n, mode == Mode::Fp8Pv, ops, pi.bq);
    }
    return ops;
}

dsv::MmeAttnLayerPlan layer_plan(const banz::core::MmeAttnShape& sh, uint32_t rows) {
    dsv::MmeAttnLayerPlan lp{};
    const float           scale = 1.4426950408889634f / std::sqrt(float(sh.head_dim));
    lp.layer_idx   = 0;
    lp.rows        = rows;
    std::memcpy(&lp.scale_log2e_bits, &scale, 4);
    lp.q_va        = kQVa;
    lp.k_cache_t   = tensor_nd(kCacheVa, ge::kTpcDtBf16, {sh.head_dim, kPageRows, 1u, kPages});
    lp.win_cache_t = tensor_nd(kWindowVa, ge::kTpcDtBf16, {sh.head_dim, kRingRows, 1u, kChats});
    lp.out_t       = tensor_nd(kOutVa, ge::kTpcDtBf16, {sh.head_dim, sh.heads, rows});
    lp.attn_sink_t = tensor_nd(kSinkVa, ge::kTpcDtFp32, {sh.heads});
    return lp;
}

// ---- plan: descriptors ----

const dsv::MmeAttnFp8SramPlan& plan_of(const dsv::MmeAttnCache& c, uint32_t bq, bool pv) {
    if (bq > 64u) return pv ? c.sram128_fp8_pv : c.sram128_fp8_qk;
    return pv ? c.sram64_fp8_pv : c.sram64_fp8_qk;
}

// Pairs of regions that overlap, plus regions off the 256 byte grid or outside the window.
uint32_t bad_regions(const dsv::MmeAttnFp8SramPlan& sp) {
    std::vector<dsv::MmeAttnFp8SramRegion> r = sp.regions();
    uint32_t bad = r.empty() ? 1u : 0u;
    std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.addr < b.addr; });
    for (size_t i = 0u; i < r.size(); ++i) {
        bad += (r[i].addr & 255ULL) != 0ULL ? 1u : 0u;
        bad += r[i].addr < kSramBase || r[i].addr + r[i].bytes > kSramBase + kSramBytes ? 1u : 0u;
        bad += i > 0u && r[i - 1u].addr + r[i - 1u].bytes > r[i].addr ? 1u : 0u;
    }
    return bad;
}

// Follows what each bank holds through the list (tile number, or query chunk for the Q banks) and tells the first launch
// that reads a bank holding something else than its own tile's data, is off its region, or refuses its launch.
struct FlowCheck {
    const dsv::MmeAttnCache&       c;
    const dsv::MmeAttnFp8SramPlan& sp;
    const std::vector<Tile>&       tiles;
    const dsv::MmeAttnLayerPlan&   lp;
    uint32_t                       bq;
    bool                           pv;
    std::map<uint64_t, uint32_t>   holds;  // bank address: tile, or chunk for Q_f8 and q_scale
    std::map<uint64_t, std::pair<std::string, uint64_t>> region;
    std::string                    bad;

    void fail(size_t op, const std::string& why) {
        if (bad.empty()) bad = "op " + std::to_string(op) + ": " + why;
    }
    // The bank at `va` is a whole region of the plan named `name`, holding at least `bytes`.
    void in_region(size_t op, uint64_t va, const char* name, uint64_t bytes) {
        const auto it = region.find(va);
        if (it == region.end() || it->second.first != name || it->second.second < bytes) fail(op, std::string("not in ") + name);
    }
    void reads(size_t op, uint64_t va, const char* name, uint64_t bytes, uint32_t what) {
        in_region(op, va, name, bytes);
        const auto it = holds.find(va);
        if (it == holds.end() || it->second != what) fail(op, std::string("reads another tile's ") + name);
    }
    void writes(size_t op, uint64_t va, const char* name, uint64_t bytes, uint32_t what) {
        in_region(op, va, name, bytes);
        holds[va] = what;
    }

    // The tile whose key lists or mask lie at `va` of the scratch bank.
    uint32_t tile_at(uint64_t va, uint64_t offset) const {
        const uint64_t slot = (va - offset - kScratchVa) / c.slot_bytes_for_bq(bq);
        for (uint32_t t = 0u; t < tiles.size(); ++t) {
            if (dsv::MmeAttnCache::scr_slot(tiles[t].qc, tiles[t].kind, lp.rows, bq) == slot) return t;
        }
        return UINT32_MAX;
    }

    void vector_op(size_t i, const ge::ChainOpSpec& op, uint32_t& merged) {
        const auto&    t = op.tpc.tensors;
        const auto&    s = op.tpc.srfs;
        const uint64_t m = uint64_t(bq) * c.shape.heads, d = c.shape.head_dim;
        const uint32_t box = op.tpc.box_size[0], grid = op.tpc.grid_size[0];
        if (box == 0u || uint64_t(box) * banz::kG2DefaultTpcCores < grid) fail(i, "boxes do not cover the grid");
        switch (kernel_of(c, op)) {
            case Kernel::QuantQ: {
                const uint32_t qc = uint32_t((va_of(t[0]) - lp.q_va) / (m * d * 2ULL));
                writes(i, va_of(t[1]), "Q_f8", m * d, qc);
                return writes(i, va_of(t[2]), "q_scale", m * 4ULL, qc);
            }
            case Kernel::Gather: {
                const uint32_t tile = tile_at(va_of(t[2]), 0ULL);
                const uint64_t bk   = s[0];
                if (tile == UINT32_MAX || tile_at(va_of(t[3]), 4096ULL) != tile || tiles[tile].bk != bk) return fail(i, "key list");
                if (s[1] != (pv ? 2u : 1u)) fail(i, "gather mode");
                if (!pv) writes(i, va_of(t[4]), "K_bf16", bk * d * 2ULL, tile);
                writes(i, va_of(t[5]), "K_f8", bk * d, tile);
                return writes(i, va_of(t[6]), "k_scale", bk * 4ULL, tile);
            }
            case Kernel::Softmax: {
                const uint32_t tile = tile_at(va_of(t[1]), 8192ULL);
                if (tile == UINT32_MAX || tiles[tile].bk != s[0]) return fail(i, "mask");
                reads(i, va_of(t[0]), "S_f32", m * s[0] * 4ULL, tile);
                reads(i, va_of(t[4]), "q_scale", m * 4ULL, tiles[tile].qc);
                reads(i, va_of(t[5]), "k_scale", uint64_t(s[0]) * 4ULL, tile);
                writes(i, va_of(t[2]), pv ? "P_f8" : "P_bf16", m * s[0] * (pv ? 1ULL : 2ULL), tile);
                if (type_of(t[2]) != uint32_t(pv ? ge::kTpcDtFp8_143 : ge::kTpcDtBf16)) fail(i, "type of P");
                return writes(i, va_of(t[3]), "ml_f32", m * 16ULL, tile);
            }
            case Kernel::Merge: {
                const uint32_t tile = merged++;
                reads(i, va_of(t[0]), "O_f32", m * d * 4ULL, tile);
                reads(i, va_of(t[1]), "ml_f32", m * 16ULL, tile);
                in_region(i, va_of(t[2]), "O_acc", m * d * 4ULL);
                in_region(i, va_of(t[3]), "ml_acc", m * 8ULL);
                const bool first = tiles[tile].kind <= 1u, last = tiles[tile].kind == 0u || tiles[tile].kind == 3u;
                const uint32_t want = (first ? dsv::kPfFlagResetAcc : 0u) |
                                      (last ? dsv::kPfFlagFinalize | dsv::kPfFlagSink : 0u);
                if (s[1] != want || s[5] != tiles[tile].qc * bq || s[7] != lp.rows) fail(i, "merge arguments");
                if (last && (va_of(t[4]) != kOutVa || va_of(t[6]) != kSinkVa)) fail(i, "output of the last merge");
                return;
            }
            case Kernel::None: return fail(i, "unknown kernel");
        }
    }

    void matrix_op(size_t i, const ge::ChainOpSpec& op) {
        const ge::MmeShapeKey& k = op.mme_tmpl->key;
        const uint64_t         m = k.m, bk = k.trans_b != 0u ? k.n : k.k, d = c.shape.head_dim;
        if (k.out_dtype != ge::MmeDType::FP32 || m != uint64_t(bq) * c.shape.heads) fail(i, "matrix shape");
        if (k.trans_b != 0u) {  // QK
            const uint32_t tile = holds.count(op.mme_addr_b) != 0u ? holds[op.mme_addr_b] : UINT32_MAX;
            if (tile >= tiles.size() || tiles[tile].bk != bk) return fail(i, "K tile");
            reads(i, op.mme_addr_a, "Q_f8", m * d, tiles[tile].qc);
            reads(i, op.mme_addr_b, "K_f8", bk * d, tile);
            return writes(i, op.mme_addr_c, "S_f32", m * bk * 4ULL, tile);
        }
        const uint32_t tile = holds.count(op.mme_addr_a) != 0u ? holds[op.mme_addr_a] : UINT32_MAX;
        if (tile >= tiles.size() || tiles[tile].bk != bk) return fail(i, "P tile");
        if ((k.dtype == ge::MmeDType::FP8_143) != pv) fail(i, "PV type");
        reads(i, op.mme_addr_a, pv ? "P_f8" : "P_bf16", m * bk * (pv ? 1ULL : 2ULL), tile);
        reads(i, op.mme_addr_b, pv ? "K_f8" : "K_bf16", bk * d * (pv ? 1ULL : 2ULL), tile);
        writes(i, op.mme_addr_c, "O_f32", m * d * 4ULL, tile);
    }

    std::string run(const Ops& ops) {
        for (const auto& r : sp.regions()) region[r.addr] = {r.name, r.bytes};
        uint32_t merged = 0u;
        for (size_t i = 0u; i < ops.size(); ++i) {
            is_mme(ops[i]) ? matrix_op(i, ops[i]) : vector_op(i, ops[i], merged);
        }
        if (merged != tiles.size()) fail(ops.size(), "a tile was not merged");
        return bad;
    }
};

uint32_t refused_launches(const dsv::MmeAttnCache& c, const Ops& ops) {
    return uint32_t(std::count_if(ops.begin(), ops.end(), [&](const auto& op) { return !refused(c, op).empty(); }));
}

// ---- plan: waits ----

// The SRAM banks an op reads and writes, by its kernel's tensor roles.
banz::core::OrderedOp ordered(const dsv::MmeAttnCache& c, const ge::ChainOpSpec& op) {
    banz::core::OrderedOp o{};
    o.signal_slot = (is_mme(op) ? int(ge::ChainSyncConfig::kNumTpcSobs) : 0) + int(op.signal_sob_slot);
    o.wait_mask   = op.wait_sob_mask;
    o.uses.reserve(8u);
    auto use = [&o](uint64_t va, bool write) {
        if (va >= kSramBase && va < kSramBase + kSramBytes) o.uses.push_back({va, write});
    };
    if (is_mme(op)) {
        use(op.mme_addr_a, false), use(op.mme_addr_b, false), use(op.mme_addr_c, true);
        return o;
    }
    static const std::map<Kernel, std::vector<size_t>> kWrites = {
        {Kernel::Gather, {4u, 5u, 6u}}, {Kernel::Softmax, {2u, 3u}}, {Kernel::Merge, {2u, 3u, 4u}}, {Kernel::QuantQ, {1u, 2u}}};
    const auto it = kWrites.find(kernel_of(c, op));
    if (it == kWrites.end()) return o;
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
        use(va_of(op.tpc.tensors[i]), std::find(it->second.begin(), it->second.end(), i) != it->second.end());
    }
    return o;
}

// The first two ops that use one bank, one writing, with nothing to order them; empty when there are none. Every engine of
// a group runs its own queue in order and a slot counts once all of them are done. So a wait on an op covers the ops before
// it in that group's queue, an op starts only after all that earlier ops of its queue waited for, and two vector ops with
// one row split run a row on the same core, one after the other.
std::string first_race(const dsv::MmeAttnCache& c, const Ops& ops) {
    std::vector<banz::core::OrderedOp> o;
    for (const auto& op : ops) o.push_back(ordered(c, op));
    const size_t                   n = ops.size();
    std::vector<std::vector<bool>> before(n, std::vector<bool>(n, false));
    for (size_t j = 0u; j < n; ++j) {
        for (size_t i = 0u; i < j; ++i) {
            if (ops[i].engine_group == ops[j].engine_group) banz::core::detail::add_all(before[j], before[i]);
            if (!banz::core::detail::waits_on(o[j], o[i])) continue;
            for (size_t k = 0u; k <= i; ++k) {
                if (k != i && ops[k].engine_group != ops[i].engine_group) continue;
                before[j][k] = true;
                banz::core::detail::add_all(before[j], before[k]);
            }
        }
        for (size_t i = 0u; i < j; ++i) {
            uint64_t   va        = 0ULL;
            const bool same_rows = !is_mme(ops[i]) && !is_mme(ops[j]) && ops[i].tpc.grid_size[0] == ops[j].tpc.grid_size[0] &&
                                   ops[i].tpc.box_size[0] == ops[j].tpc.box_size[0];
            if (before[j][i] || same_rows || !banz::core::detail::share_bank(o[i], o[j], va)) continue;
            return "ops " + std::to_string(i) + " and " + std::to_string(j);
        }
    }
    return "";
}

// ---- plan: chain images ----

ge::ChainSyncConfig sync_config() {
    ge::ChainSyncConfig s{};
    s.sm_index         = 0u;
    s.sm_base_addr     = 0x1000007FFC100000ULL;
    s.num_tpc          = 24u;
    s.num_mme          = 2u;
    s.tpc_sink_sob_lbw = 0xFC100100u;
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumTpcSobs; ++k) s.tpc_sobs[k] = uint16_t(100u + k);
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumMmeSobs; ++k) s.mme_sobs[k] = uint16_t(140u + k);
    for (uint32_t i = 0u; i < 24u; ++i) s.mon_tpc[i] = uint16_t(200u + i);
    for (uint32_t j = 0u; j < 2u; ++j) s.mon_mme[j] = uint16_t(230u + j);
    return s;
}

// Bytes of the compiled chain. Every op is a plain one: none takes its commands from HBM (kDynHbmQmanMme), the one kind
// that may not have its image spilled to the host.
size_t chain_bytes(const Ops& ops) {
    check(std::all_of(ops.begin(), ops.end(), [](const auto& op) { return op.kind == ge::ChainOpKind::kNormal; }),
          "every op is a plain chain op");
    ge::CompiledChainImages img{};
    std::string             err;
    const bool ok = ge::compile_chain_images(ops, sync_config(), dsv::MmeAttnCache::mme_attn_chain_opts(), img, &err);
    check(ok, "chain compiles: " + err);
    check(img.dyn_hbm_qman_count == 0u && img.dyn_hbm_tpc_count == 0u, "no commands read from HBM");
    return img.tpc_img.size() + img.mme_img.size();
}

struct Switches {
    bool fp8, pv, col;
};

Switches wanted_switches() {
    const auto is = [](const char* name, const char* v) {
        const char* got = std::getenv(name);
        return got != nullptr && std::strcmp(got, v) == 0;
    };
    const bool fp8 = is("BANZ_DSV41_MME_ATTN_FP8", "1");
    return {fp8, fp8 && !is("BANZ_DSV41_MME_ATTN_FP8_PV", "0"), is("BANZ_DSV41_MME_ATTN_FP8_PV_COLSCALE", "1")};
}

void test_switches(const dsv::MmeAttnCache& c) {
    const Switches w = wanted_switches();
    check(dsv::mme_attn_fp8_on() == w.fp8 && dsv::mme_attn_fp8_pv_on() == w.pv, "FP8 and FP8 PV follow their switches");
    check(!dsv::mme_attn_fp8_pv_colscale_on(), "column scale stays off, asked for or not");
    check(c.sram_fp8_ready == w.fp8 && c.sram128_fp8_ready == w.fp8, "FP8 QK layouts planned with the switch");
    check(c.fp8_pv_sram_ready == w.pv && c.sram128_fp8_pv_ready == w.pv, "FP8 PV layouts planned with the switch");
    check(!c.sram64_fp8_pv.col_scaled && !c.sram128_fp8_pv.col_scaled, "no planned layout is column scaled");
    using dsv::mme_attn_colscale_choice;
    check(!mme_attn_colscale_choice(true, nullptr, true) && !mme_attn_colscale_choice(true, "0", true) &&
              !mme_attn_colscale_choice(true, "10", true) && !mme_attn_colscale_choice(false, "1", true) &&
              !mme_attn_colscale_choice(true, "1", false) && mme_attn_colscale_choice(true, "1", true),
          "column scale is an opt in that needs its kernels");
    // Whoever writes the kernels sets the constant, and whoever sets the constant has the kernels.
    const KernelAbi& a = kernel_abi();
    const bool kernels = !a.merge_mode3 && (a.softmax_flags & dsv::kDsaSmFlagFp8PvCols) != 0u &&
                         (a.merge_flags & dsv::kPfFlagColScale) != 0u;
    check(kernels == dsv::kMmeAttnColScaleKernels, "kMmeAttnColScaleKernels says what the kernel sources have");
}

struct PlanTotals {
    uint32_t bad_regions = 0u;
    size_t   bf16_b48 = 0u, fp8_qk_b48 = 0u, fp8_pv_b48 = 0u;
};

void test_plan_rows(const dsv::MmeAttnCache& c, const dsv::MmeAttnCache& planted, uint32_t rows, PlanTotals& tot) {
    const Switches w  = wanted_switches();
    const uint32_t bq = dsv::mme_attn_select_bq(rows, dsv::MmeAttnCache::kMaxQChunks, rows >= 1024u);
    const auto     pi = templates(bq, c.shape);
    const auto     lp = layer_plan(c.shape, rows);
    const auto choice = dsv::MmeAttnFp8Choice::select(rows, bq, dsv::mme_attn_fp8_on(), pi.fp8_usable,
                                                      pi.fp8_pv_usable && dsv::mme_attn_fp8_pv_on(),
                                                      bq > 64u ? c.sram128_fp8_ready : c.sram_fp8_ready,
                                                      bq > 64u ? c.sram128_fp8_pv_ready : c.fp8_pv_sram_ready);
    check(choice.qk == (w.fp8 && rows >= 256u) && choice.pv == (w.pv && rows >= 256u),
          "FP8 only from 256 rows, rows " + std::to_string(rows));
    std::vector<uint32_t> chunks;
    for (uint32_t q = 0u; q < std::min(8u, rows / bq); ++q) chunks.push_back(q);
    const std::vector<Tile> tiles = tiles_for(chunks, 2500u);  // 1024, 1024 and a tail of 452 keys: 512
    const Ops               bf    = build(c, pi, lp, tiles, Mode::Bf16);
    const std::string       at    = " rows " + std::to_string(rows);
    check(bf.size() == tiles.size() * 5u && refused_launches(c, bf) == 0u, "BF16 op count and launches," + at);
    check(first_race(c, bf).empty(), "BF16 waits order every bank," + at + ": " + first_race(c, bf));
    const size_t bf_bytes = chain_bytes(bf);
    std::printf("  rows %4u bq %3u runs %-9s bf16 %3zu ops %6zu B", rows, bq,
                choice.pv ? "fp8 qk+pv" : (choice.qk ? "fp8 qk" : "bf16"), bf.size(), bf_bytes);
    if (rows == 48u) tot.bf16_b48 = bf_bytes;
    for (const bool pv : {false, true}) {  // also where BF16 is picked: the lists stay right if the floor ever moves
        const auto& sp = plan_of(c, bq, pv);
        if (!sp.ready) continue;
        const Ops   ops  = build(c, pi, lp, tiles, pv ? Mode::Fp8Pv : Mode::Fp8Qk);
        const std::string flow = FlowCheck{c, sp, tiles, lp, bq, pv, {}, {}, ""}.run(ops);
        const uint32_t    bad  = bad_regions(sp);
        tot.bad_regions += bad;
        const std::string what = std::string(pv ? " fp8 pv" : " fp8 qk") + at;
        check(bad == 0u && sp.total_bytes <= dsv::kMmeAttnFp8MaxSramBytes, "regions disjoint, aligned, in the window," + what);
        check(ops.size() == tiles.size() * 5u + chunks.size(), "op count," + what);
        check(flow.empty(), "data flow," + what + ": " + flow);
        check(refused_launches(c, ops) == 0u, "kernels have every launch," + what);
        check(first_race(c, ops).empty(), "waits order every bank," + what + ": " + first_race(c, ops));
        Ops loose = ops;  // control: the first softmax no longer waits for its scores
        for (auto& op : loose) {
            if (is_mme(op) || kernel_of(c, op) != Kernel::Softmax) continue;
            op.wait_sob_mask = 0u;
            break;
        }
        check(!first_race(c, loose).empty(), "a dropped wait is found," + what);
        const size_t bytes = chain_bytes(ops);
        std::printf(" | %s %3zu ops %6zu B (%+lld)", pv ? "qk+pv" : "qk", ops.size(), bytes,
                    static_cast<long long>(bytes) - static_cast<long long>(bf_bytes));
        if (rows == 48u) (pv ? tot.fp8_pv_b48 : tot.fp8_qk_b48) = bytes;
    }
    std::printf("\n");
    const Ops wrong = build(planted, pi, lp, tiles, Mode::Fp8Pv);
    check(refused_launches(planted, wrong) == tiles.size() * 3u, "planted fault: 3 launches a tile no kernel has," + at);
}

void test_plan() {
    dsv::MmeAttnCache c{}, planted{};
    set_up(c);
    set_up(planted);
    plant_column_scale(planted);
    test_switches(c);
    std::printf("launch list: 2500 keys a query chunk, up to 8 chunks; bytes: vector plus matrix image\n");
    PlanTotals tot{};
    for (uint32_t rows : {6u, 12u, 24u, 48u, 64u, 96u, 128u, 256u, 512u, 2048u}) test_plan_rows(c, planted, rows, tot);
    std::printf("METRIC sram_overlap_count %u\nMETRIC chain_bytes_bf16_b48 %zu\n", tot.bad_regions, tot.bf16_b48);
    std::printf("METRIC chain_bytes_fp8_qk_forced_b48 %zu\nMETRIC chain_bytes_fp8_pv_forced_b48 %zu\n", tot.fp8_qk_b48,
                tot.fp8_pv_b48);
}

// ---- parity: the layer's data ----

// The layer's numbers follow the model. Its stored rows are norm, RoPE, then FP8 block fake quant (kv_act_quant), so every
// row has about the same size and lies on a block grid. Spread: the deviation of the logit of a query and an unrelated
// key, a head. These come from the 1214 weights (kv_norm, q_norm and wq_b of rank 2's 16 heads, unit latents): layer 24 is
// a middle layer, 37 the widest, and 39 has four key dimensions far above the rest.
using Spreads = std::array<float, 16>;
constexpr Spreads kLayer24 = {0.53f, 0.54f, 0.55f, 0.55f, 0.57f, 0.57f, 0.59f, 0.59f, 0.60f, 0.60f, 0.62f, 0.63f, 0.65f, 0.67f, 0.69f, 0.71f};
constexpr Spreads kLayer37 = {0.62f, 0.64f, 0.64f, 0.69f, 0.71f, 0.72f, 0.73f, 0.79f, 0.81f, 0.88f, 0.91f, 0.93f, 1.01f, 1.02f, 1.03f, 1.17f};
constexpr Spreads kLayer39 = {0.38f, 0.40f, 0.42f, 0.46f, 0.47f, 0.47f, 0.48f, 0.52f, 0.54f, 0.55f, 0.58f, 0.60f, 0.61f, 0.70f, 0.76f, 0.85f};
constexpr std::array<float, 4> kWideDims39 = {9.59f, 5.58f, 4.04f, 3.13f};  // kv_norm over its rms

struct Case {
    const char*           name;
    uint32_t              rows, bq, keys;
    std::vector<uint32_t> chunks;
    Spreads               spread;
    float                 match     = 0.0f;   // logit of one planted key a query
    bool                  wide_dims = false;  // layer 39's four large key dimensions
    bool                  near_zero = false;  // every 5th key is zero or 1e-20, every 4th head's query 1e-20
    float                 big_keys  = 1.0f;   // size of every 97th key (the model's norm rules this out)
    bool                  in_model  = true;   // false: harsher than the model, held only against the format's ideal
};

// Least cosines asked of the cases in the model, against FP64 on the unrounded rows: of the whole answer, and of any single
// head. FP8 keeps 3 mantissa bits, so a head whose logits spread wide loses more than BF16 does; the format's own ideal
// loses the same (see run_case).
struct Floor {
    double whole, head;
};

Floor floor_of(Mode m) {
    if (m == Mode::Bf16) return {0.99999, 0.9999};
    return m == Mode::Fp8Qk ? Floor{0.999, 0.995} : Floor{0.998, 0.99};
}

struct LayerData {
    std::vector<float>   q, k;   // [rows][heads][d] and [keys][d], values BF16 holds exactly
    std::vector<float>   sink;
    std::vector<uint8_t> keep;   // [rows][keys]
    size_t               keys = 0u, heads = 0u, d = 0u;

    const float* q_row(size_t token, size_t head) const { return q.data() + (token * heads + head) * d; }
    const float* k_row(size_t key) const { return k.data() + key * d; }
};

// act_quant(x, 32, "ue8m0") of the model (kernels/src/fp8_fake_quant_b32_bf16.c): blocks of 32 on an E4M3 grid that tops
// out at 448, with a power of two scale.
void block_fake_quant(float* x, size_t n) {
    for (size_t b = 0u; b < n; b += 32u) {
        float amax = 1.0e-4f;
        for (size_t i = b; i < b + 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float scale = std::exp2(std::ceil(std::log2(amax / 448.0f)));
        for (size_t i = b; i < b + 32u; ++i) {
            const float a    = std::min(std::fabs(x[i]) / scale, 448.0f);
            const float step = a < 0x1p-6f ? 0x1p-9f : std::exp2(std::floor(std::log2(a)) - 3.0f);
            x[i]             = std::copysign(std::nearbyintf(a / step) * step * scale, x[i]);
        }
    }
}

std::vector<float> make_keys(const Case& cs, size_t d, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float>              k(size_t(cs.keys) * d);
    const auto wide = [&](size_t i) { return cs.wide_dims && i % 128u == 5u ? kWideDims39[i / 128u] : 1.0f; };
    for (size_t j = 0u; j < cs.keys; ++j) {
        float* const row = &k[j * d];
        for (size_t i = 0u; i < d; ++i) row[i] = normal(rng) * wide(i);
        block_fake_quant(row, d);
        const float size = cs.near_zero && j % 5u == 0u ? (j % 10u == 0u ? 0.0f : 1.0e-20f)
                                                        : (j % 97u == 0u ? cs.big_keys : 1.0f);
        for (size_t i = 0u; i < d; ++i) row[i] = bf16_float(to_bf16(row[i] * size));
    }
    return k;
}

// The query of one head: noise of the wanted spread, plus as much of the planted key as gives the wanted logit.
void make_query(const Case& cs, const float* key, size_t head, std::mt19937& rng, float* q, size_t d) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    float row = float(d) - 4.0f, norm = 0.0f;  // row: the expected squares of a key row
    for (float w : kWideDims39) row += cs.wide_dims ? w * w : 1.0f;
    for (size_t i = 0u; i < d; ++i) norm += key[i] * key[i];
    const float pull = cs.match > 0.0f && norm > 1.0f ? cs.match * std::sqrt(float(d)) / norm : 0.0f;
    const float size = cs.near_zero && head % 4u == 1u ? 1.0e-20f : cs.spread[head] * std::sqrt(float(d) / row);
    for (size_t i = 0u; i < d; ++i) q[i] = bf16_float(to_bf16(size * normal(rng) + pull * key[i]));
}

LayerData make_data(const Case& cs, const banz::core::MmeAttnShape& sh, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::normal_distribution<float>       normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    LayerData l;
    l.keys = cs.keys, l.heads = sh.heads, l.d = sh.head_dim;
    l.k = make_keys(cs, l.d, rng);
    l.q.assign(size_t(cs.rows) * l.heads * l.d, 0.0f);
    l.keep.assign(size_t(cs.rows) * l.keys, 0u);
    for (size_t h = 0u; h < l.heads; ++h) l.sink.push_back(normal(rng));
    for (uint32_t qc : cs.chunks) {
        for (size_t token = size_t(qc) * cs.bq; token < size_t(qc + 1u) * cs.bq; ++token) {
            uint8_t* const keep  = &l.keep[token * l.keys];
            const float    share = token % 7u == 0u ? 1.0f : 0.35f;  // some tokens see every key, the rest a sparse pick
            for (size_t j = 0u; j < l.keys; ++j) keep[j] = unit(rng) < share ? 1u : 0u;
            // One token in eleven sees no key of the second tile.
            if (token % 11u == 3u && l.keys > 1024u) std::memset(keep + 1024u, 0, std::min<size_t>(1024u, l.keys - 1024u));
            for (size_t h = 0u; h < l.heads; ++h) {
                const size_t target = 1u + size_t(unit(rng) * float(l.keys - 2u));
                keep[target]        = 1u;
                make_query(cs, l.k_row(target), h, rng, &l.q[(token * l.heads + h) * l.d], l.d);
            }
        }
    }
    return l;
}

// The same layer with its rows rounded to FP8 the way the chain does, for the loss that is the number format's own.
std::vector<float> fp8_rows(const std::vector<float>& x, size_t d) {
    std::vector<float> out(x.size());
    parallel(uint32_t(x.size() / d), [&](uint32_t r) {
        std::vector<uint16_t> bits(d);
        std::vector<uint8_t>  codes(d);
        for (size_t i = 0u; i < d; ++i) bits[i] = to_bf16(x[r * d + i]);
        const float scale = quantize_row(bits.data(), uint32_t(d), codes.data());
        for (size_t i = 0u; i < d; ++i) out[r * d + i] = fp8_table()[codes[i]] * scale;
    });
    return out;
}

// Puts the layer on the card: pages for the older keys, the window ring of chat 1 for the newest, and each tile's lists.
void load_layer(Card& card, const dsv::MmeAttnCache& c, const Case& cs, const LayerData& l, const std::vector<Tile>& tiles) {
    uint16_t* const q     = card.at<uint16_t>(kQVa, l.q.size());
    uint16_t* const pages = card.at<uint16_t>(kCacheVa, size_t(kPages) * kPageRows * l.d);
    uint16_t* const ring  = card.at<uint16_t>(kWindowVa, size_t(kChats) * kRingRows * l.d);
    for (size_t i = 0u; i < l.q.size(); ++i) q[i] = to_bf16(l.q[i]);
    const size_t   window = l.keys > 200u ? l.keys - 70u : l.keys;  // first key held by the ring
    const uint32_t ring0  = kRingRows - 40u;                       // so the ring wraps
    const auto place = [&](size_t j) -> std::pair<int32_t, int32_t> {
        if (j < window) return {int32_t(j / kPageRows), int32_t(j % kPageRows)};
        return {~1, int32_t((ring0 + (j - window)) % kRingRows)};
    };
    for (size_t j = 0u; j < l.keys; ++j) {
        const auto [block, slot] = place(j);
        uint16_t* const row = block >= 0 ? pages + (size_t(block) * kPageRows + size_t(slot)) * l.d
                                         : ring + (size_t(~block) * kRingRows + size_t(slot)) * l.d;
        for (size_t i = 0u; i < l.d; ++i) row[i] = to_bf16(l.k_row(j)[i]);
    }
    std::memcpy(card.at<float>(kSinkVa, l.heads), l.sink.data(), l.heads * 4u);
    size_t   first = 0u;
    uint32_t chunk = UINT32_MAX;
    for (const Tile& t : tiles) {
        first = t.qc == chunk ? first + dsv::kMmeAttnBk : 0u;
        chunk = t.qc;
        const uint64_t slot = kScratchVa + uint64_t(dsv::MmeAttnCache::scr_slot(t.qc, t.kind, cs.rows, cs.bq)) * c.slot_bytes_for_bq(cs.bq);
        int32_t* const  blocks = card.at<int32_t>(slot, 1024u);
        int32_t* const  slots  = card.at<int32_t>(slot + 4096u, 1024u);
        uint32_t* const mask   = card.at<uint32_t>(slot + 8192u, size_t(cs.bq) * dsv::kMmeAttnMaskW);
        std::memset(mask, 0, size_t(cs.bq) * dsv::kMmeAttnMaskW * 4u);
        for (size_t j = 0u; j < dsv::kMmeAttnBk; ++j) {
            const bool real = first + j < l.keys;
            const auto [block, at] = real ? place(first + j) : std::pair<int32_t, int32_t>{0, -1};
            blocks[j] = block, slots[j] = at;
            for (uint32_t r = 0u; real && r < cs.bq; ++r) {
                if (l.keep[(size_t(t.qc) * cs.bq + r) * l.keys + first + j] != 0u) mask[r * dsv::kMmeAttnMaskW + j / 32u] |= 1u << (j % 32u);
            }
        }
    }
}

// The answer in FP64: softmax of the scaled products of q and k over the kept keys and the head's sink, times v.
std::vector<double> reference(const Case& cs, const LayerData& l, const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& v) {
    std::vector<double>   out(size_t(cs.rows) * l.heads * l.d, 0.0);
    std::vector<uint32_t> tokens;
    for (uint32_t qc : cs.chunks) {
        for (uint32_t r = 0u; r < cs.bq; ++r) tokens.push_back(qc * cs.bq + r);
    }
    parallel(uint32_t(tokens.size()), [&](uint32_t n) {
        const size_t token = tokens[n];
        for (size_t h = 0u; h < l.heads; ++h) {
            std::vector<std::pair<double, size_t>> logit;
            const float* const qr  = &q[(token * l.heads + h) * l.d];
            double             top = l.sink[h];
            for (size_t j = 0u; j < l.keys; ++j) {
                if (l.keep[token * l.keys + j] == 0u) continue;
                double dot = 0.0;
                for (size_t i = 0u; i < l.d; ++i) dot += double(qr[i]) * double(k[j * l.d + i]);
                logit.push_back({dot / std::sqrt(double(l.d)), j});
                top = std::max(top, logit.back().first);
            }
            double sum = std::exp(double(l.sink[h]) - top);
            for (const auto& x : logit) sum += std::exp(x.first - top);
            double* const o = &out[(token * l.heads + h) * l.d];
            for (const auto& x : logit) {
                const double p = std::exp(x.first - top) / sum;
                for (size_t i = 0u; i < l.d; ++i) o[i] += p * double(v[x.second * l.d + i]);
            }
        }
    });
    return out;
}

struct Score {
    double   min_cos = 1.0, all_cos = 1.0, max_err = 0.0, rel_err = 0.0;
    uint32_t bad_values = 0u, silent_zeros = 0u, unwritten = 0u;
};

// Per head answer of 512 values: cosine and error against the reference, NaN and Inf in either, all zero answers where
// the reference is not, and answers still holding the fill.
Score score(Card& card, const Case& cs, const LayerData& l, const std::vector<double>& want) {
    Score  s{};
    double dot = 0.0, gg = 0.0, ww = 0.0;
    const uint16_t* const out = card.at<uint16_t>(kOutVa, want.size());
    for (uint32_t qc : cs.chunks) {
        for (size_t row = size_t(qc) * cs.bq * l.heads; row < size_t(qc + 1u) * cs.bq * l.heads; ++row) {
            double a = 0.0, g = 0.0, w = 0.0;
            size_t fill = 0u;
            for (size_t i = 0u; i < l.d; ++i) {
                const uint16_t bits = out[row * l.d + i];
                const double   x = bf16_float(bits), y = want[row * l.d + i];
                fill += bits == 0x5A5Au ? 1u : 0u;
                s.bad_values += std::isfinite(x) && std::isfinite(y) ? 0u : 1u;
                s.max_err = std::max(s.max_err, std::fabs(x - y));
                a += x * y, g += x * x, w += y * y;
            }
            s.unwritten += fill == l.d ? 1u : 0u;
            s.silent_zeros += g == 0.0 && w > 1.0e-60 ? 1u : 0u;
            if (w > 1.0e-60) s.min_cos = std::min(s.min_cos, g > 0.0 ? a / std::sqrt(g * w) : 0.0);
            if (w > 1.0e-60) s.rel_err = std::max(s.rel_err, std::sqrt(std::max(0.0, g - 2.0 * a + w) / w));
            dot += a, gg += g, ww += w;
        }
    }
    s.all_cos = gg > 0.0 && ww > 0.0 ? dot / std::sqrt(gg * ww) : 0.0;
    if (!std::isfinite(s.min_cos)) s.min_cos = 0.0;
    if (!std::isfinite(s.all_cos)) s.all_cos = 0.0;
    return s;
}

void add_regions(Card& card, const dsv::MmeAttnCache& c, uint32_t rows) {
    const uint64_t row = uint64_t(c.shape.head_dim) * 2ULL;
    card.add(kSramBase, kSramBytes, true);
    card.add(kScratchVa, c.scratch_slot_bytes() + 16384ULL, false);
    card.add(kQVa, uint64_t(rows) * c.shape.heads * row, false);
    card.add(kCacheVa, uint64_t(kPages) * kPageRows * row, false);
    card.add(kWindowVa, uint64_t(kChats) * kRingRows * row, false);
    card.add(kOutVa, uint64_t(rows) * c.shape.heads * row, true);
    card.add(kSinkVa, uint64_t(c.shape.heads) * 4ULL, false);
}

// Runs one chain; its answer stays in the card's output region.
void run_mode(Card& card, const dsv::MmeAttnCache& c, const dsv::MmeAttnPlanIndex& pi, const Case& cs,
              const std::vector<Tile>& tiles, Mode mode, const VectorRun& vector_op) {
    tsim::Region* const out = card.mem.find(kOutVa, 1u);
    std::memset(out->data(), kPoison, out->bytes);  // SRAM keeps what the last chain left, as on the card
    run_ops(card, c, build(c, pi, layer_plan(c.shape, cs.rows), tiles, mode), vector_op);
}

VectorRun host_run(const dsv::MmeAttnCache& c) {
    return [&c](Card& card, Kernel k, const ge::TpcLaunchParams& p) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.tpc          = p;
        if (refused(c, op).empty()) host_vector_op(card, k, p);
    };
}

void print_score(const char* what, const Score& s) {
    std::printf("    %-10s min cosine %.6f  whole %.6f  max abs err %.4g  max rel err %.4g  nan/inf %u  zero %u  unwritten %u",
                what, s.min_cos, s.all_cos, s.max_err, s.rel_err, s.bad_values, s.silent_zeros, s.unwritten);
}

struct Worst {
    std::map<Mode, double> cos{{Mode::Bf16, 1.0}, {Mode::Fp8Qk, 1.0}, {Mode::Fp8Pv, 1.0}};
    std::map<Mode, double> whole = cos, stress = cos, chain = cos;  // chain: against the ideal FP8 answer
    std::map<Mode, double> err;
    uint32_t               bad_values = 0u, silent_zeros = 0u;
    double                 planted_best = 0.0;  // the best whole answer cosine of the planted fault

    void add(Mode m, const Score& s, const Score& ideal, bool in_model) {
        std::map<Mode, double>& least = in_model ? cos : stress;
        least[m] = std::min(least[m], s.min_cos);
        chain[m] = std::min(chain[m], ideal.min_cos);
        if (in_model) whole[m] = std::min(whole[m], s.all_cos);
        if (in_model) err[m] = std::max(err[m], s.max_err);
        bad_values += s.bad_values;
        silent_zeros += s.silent_zeros;
    }
};

void run_case(const dsv::MmeAttnCache& c, const dsv::MmeAttnCache& planted, const Case& cs, const VectorRun& vector_op,
              const VectorRun& planted_op, Worst& worst) {
    Card card;
    add_regions(card, c, cs.rows);
    const auto              pi    = templates(cs.bq, c.shape);
    const std::vector<Tile> tiles = tiles_for(cs.chunks, cs.keys);
    const LayerData         l     = make_data(cs, c.shape, 7u + cs.keys);
    load_layer(card, c, cs, l, tiles);
    const std::vector<float> q8 = fp8_rows(l.q, l.d), k8 = fp8_rows(l.k, l.d);
    const std::vector<double> want = reference(cs, l, l.q, l.k, l.k);
    const std::map<Mode, std::vector<double>> ideal = {
        {Mode::Bf16, want}, {Mode::Fp8Qk, reference(cs, l, q8, k8, l.k)}, {Mode::Fp8Pv, reference(cs, l, q8, k8, k8)}};
    std::printf("  %s: rows %u, query chunk %u, %zu chunks, %u keys, %zu tiles\n", cs.name, cs.rows, cs.bq, cs.chunks.size(),
                cs.keys, tiles.size());
    for (Mode mode : {Mode::Bf16, Mode::Fp8Qk, Mode::Fp8Pv}) {
        run_mode(card, c, pi, cs, tiles, mode, vector_op);
        const Score       s = score(card, cs, l, want), own = score(card, cs, l, ideal.at(mode));
        const std::string at = std::string(cs.name) + ", " + name_of(mode);
        print_score(name_of(mode), s);
        std::printf("  | ideal of the format %.6f\n", own.min_cos);
        check(s.bad_values == 0u && s.silent_zeros == 0u && s.unwritten == 0u, "finite, written, not zero: " + at);
        const Floor floor = floor_of(mode);
        check(!cs.in_model || (s.all_cos >= floor.whole && s.min_cos >= floor.head), "cosine floors: " + at);
        // FP8 PV also rounds P, a few percent a key, which the ideal keeps exact.
        check(own.min_cos >= (mode == Mode::Fp8Pv ? 0.999 : 0.99999), "the chain adds nothing to the format's loss: " + at);
        worst.add(mode, s, own, cs.in_model);
    }
    run_mode(card, planted, pi, cs, tiles, Mode::Fp8Pv, planted_op);
    const Score s = score(card, cs, l, want);
    print_score("planted", s);
    std::printf("\n");
    check(s.all_cos < 0.9, std::string("the planted column scale fault shows: ") + cs.name);
    worst.planted_best = std::max(worst.planted_best, s.all_cos);
    check(card.clean(), std::string("no access left its region: ") + cs.name);
}

void print_worst(const char* prefix, const Worst& w) {
    for (const auto& [mode, unused] : w.err) {
        (void)unused;
        std::printf("METRIC %s%s: min cosine %.6f, least whole answer cosine %.6f, max abs err %.4g, harsher than the model %.6f, "
                    "against the ideal of the format %.6f\n", prefix, name_of(mode), w.cos.at(mode), w.whole.at(mode),
                    w.err.at(mode), w.stress.at(mode), w.chain.at(mode));
    }
    std::printf("METRIC %snan_inf_count %u\nMETRIC %ssilent_zeros %u\nMETRIC %splanted_fault_best_cosine %.6f\n", prefix,
                w.bad_values, prefix, w.silent_zeros, prefix, w.planted_best);
}

struct Pair {
    dsv::MmeAttnCache good{}, planted{};
    Pair() {
        set_up(good);
        set_up(planted);
        plant_column_scale(planted);
        check(good.fp8_pv_sram_ready && good.sram128_fp8_pv_ready, "BANZ_DSV41_MME_ATTN_FP8=1 plans FP8 PV");
    }
};

std::vector<Case> parity_cases() {
    std::vector<Case> v = {
        {"layer 24, 128 keys", 256u, 64u, 128u, {0u, 3u}, kLayer24},
        {"layer 24, 700 keys", 256u, 64u, 700u, {0u, 3u}, kLayer24},
        {"layer 24, 4096 keys", 256u, 64u, 4096u, {0u, 1u, 3u}, kLayer24},
        {"layer 37, 2048 keys", 512u, 64u, 2048u, {0u, 7u}, kLayer37},
        {"layer 37, 4096 keys, deep", 2048u, 128u, 4096u, {0u, 15u}, kLayer37},
        {"layer 39, 3000 keys", 256u, 64u, 3000u, {0u, 2u}, kLayer39},
        {"one match at logit 8, 1500 keys", 256u, 64u, 1500u, {0u, 3u}, kLayer24},
        {"extreme logits of 200, 2048 keys", 256u, 64u, 2048u, {1u, 2u}, kLayer37},
        {"near zero rows, 2048 keys", 256u, 64u, 2048u, {0u, 2u}, kLayer24},
        {"harsher than the model: 80x keys, 2048 keys", 256u, 64u, 2048u, {0u, 1u}, kLayer24},
        {"harsher than the model: near ties at a spread of 30, 2048 keys", 256u, 64u, 2048u, {0u, 1u}, {}},
    };
    v[5].wide_dims = true, v[6].match = 8.0f, v[7].match = 200.0f, v[8].near_zero = true;
    v[9].big_keys = 80.0f, v[9].in_model = false;
    v[10].spread.fill(30.0f), v[10].in_model = false;
    return v;
}

void test_parity() {
    const Pair p;
    Worst      worst;
    for (const Case& cs : parity_cases()) run_case(p.good, p.planted, cs, host_run(p.good), host_run(p.planted), worst);
    print_worst("", worst);
}

// ---- the real kernels ----

struct Simulator {
    tsim::Api                              api;
    std::map<Kernel, std::vector<uint8_t>> text;
    std::map<Kernel, uint64_t>             written;   // bytes each kernel changed
    std::map<Kernel, double>               model_gap;  // largest gap of the host model, as 1 - cosine of a tensor
    uint32_t                               launches = 0u;

    Simulator(const char* lib, const std::string& elfs) {
        api.load(lib);
        text[Kernel::Gather]  = tsim::elf_text(elfs + "/banz_dsv4_kv_gather_bf16.o");
        text[Kernel::Softmax] = tsim::elf_text(elfs + "/banz_mme_dsa_softmax_bf16.o");
        text[Kernel::Merge]   = tsim::elf_text(elfs + "/banz_mme_prefill_flash_sink_bf16.o");
        text[Kernel::QuantQ]  = tsim::elf_text(elfs + "/banz_dsv4_bf16_to_f8_row.o");
    }

    tsim::Tensor tensor(Card& card, const ge::BlockTpcTensor& t) const {
        const uint64_t va = va_of(t);
        tsim::Tensor   s{};
        for (size_t i = 0u; i < card.mem.regions.size(); ++i) {
            const tsim::Region& r = card.mem.regions[i];
            if (va >= r.va && va < r.va + r.bytes) s.region = int(i), s.offset = va - r.va;
        }
        check(s.region >= 0, "a tensor of the launch lies on the card");
        s.region = std::max(s.region, 0);
        s.dt     = static_cast<tsim::Dt>(type_of(t));
        s.rank   = ((t.tensor_config >> 16u) & 7u) + 1u;
        s.size   = sizes_of(t);
        s.stride = strides_of(t);
        return s;
    }

    // Every core's box of the launch, one after the other.
    void run(Card& card, Kernel k, const ge::TpcLaunchParams& p) {
        tsim::Launch l;
        for (const auto& t : p.tensors) l.tensors.push_back(tensor(card, t));
        l.srfs             = p.srfs;
        l.grid             = {p.grid_size[0], 1u, 1u, 1u, 1u};
        const auto& kernel = text.at(k);
        card.mem.text      = &kernel;
        for (uint32_t at = 0u; at < p.grid_size[0]; at += p.box_size[0]) {
            tsim::run_slice(api, card.mem, kernel, l, at, std::min(p.box_size[0], p.grid_size[0] - at), nullptr);
        }
        card.mem.text = nullptr;
        ++launches;
    }
};

std::vector<uint8_t> bytes_of(Card& card, const ge::BlockTpcTensor& t) {
    const uint64_t       n = elements_of(t) * element_bytes(t);
    const uint8_t* const p = card.at<uint8_t>(va_of(t), n);
    return p == nullptr ? std::vector<uint8_t>{} : std::vector<uint8_t>(p, p + n);
}

double cosine_gap(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, uint32_t dt) {
    if (a == b) return 0.0;
    double     dot = 0.0, aa = 0.0, bb = 0.0;
    const auto value = [dt](const std::vector<uint8_t>& v, size_t i) -> double {
        if (dt == ge::kTpcDtFp8_143) return fp8_table()[v[i]];
        uint32_t u = 0u;
        std::memcpy(&u, v.data() + i, dt == ge::kTpcDtBf16 ? 2u : 4u);
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return dt == ge::kTpcDtBf16 ? bf16_float(uint16_t(u)) : f;
    };
    const size_t step = dt == ge::kTpcDtFp8_143 ? 1u : (dt == ge::kTpcDtBf16 ? 2u : 4u);
    for (size_t i = 0u; i < a.size(); i += step) {
        const double x = value(a, i), y = value(b, i);
        dot += x * y, aa += x * x, bb += y * y;
    }
    return aa > 0.0 && bb > 0.0 ? 1.0 - dot / std::sqrt(aa * bb) : 1.0;
}

// Runs a launch in the simulator; with `compare`, runs the host model from the same memory first and keeps the largest gap.
VectorRun sim_run(Simulator& sim, bool compare) {
    return [&sim, compare](Card& card, Kernel k, const ge::TpcLaunchParams& p) {
        static const std::map<Kernel, std::vector<size_t>> kOut = {
            {Kernel::Gather, {4u, 5u, 6u}}, {Kernel::Softmax, {2u, 3u}}, {Kernel::Merge, {2u, 3u, 4u}}, {Kernel::QuantQ, {1u, 2u}}};
        std::vector<std::vector<uint8_t>> before, model;
        std::vector<size_t>               outs;
        for (size_t i : kOut.at(k)) {
            if (i < p.tensors.size() && elements_of(p.tensors[i]) > 1u) outs.push_back(i);
        }
        for (size_t i : outs) before.push_back(bytes_of(card, p.tensors[i]));
        if (compare) {
            host_vector_op(card, k, p);
            for (size_t i : outs) model.push_back(bytes_of(card, p.tensors[i]));
            for (size_t n = 0u; n < outs.size(); ++n) {
                std::memcpy(card.at<uint8_t>(va_of(p.tensors[outs[n]]), before[n].size()), before[n].data(), before[n].size());
            }
        }
        sim.run(card, k, p);
        for (size_t n = 0u; n < outs.size(); ++n) {
            const std::vector<uint8_t> now = bytes_of(card, p.tensors[outs[n]]);
            for (size_t i = 0u; i < now.size(); ++i) sim.written[k] += now[i] != before[n][i] ? 1u : 0u;
            if (compare) sim.model_gap[k] = std::max(sim.model_gap[k], cosine_gap(model[n], now, type_of(p.tensors[outs[n]])));
        }
    };
}

// The launches of the planted fault on their own: the softmax and the merge's mode 4 change no byte of the card.
void test_planted_launches(Simulator& sim, const Pair& p, const Case& cs) {
    Card card;
    add_regions(card, p.good, cs.rows);
    const auto              pi    = templates(cs.bq, p.good.shape);
    const std::vector<Tile> tiles = tiles_for(cs.chunks, cs.keys);
    load_layer(card, p.good, cs, make_data(cs, p.good.shape, 3u), tiles);
    const Ops ops = build(p.planted, pi, layer_plan(p.good.shape, cs.rows), tiles, Mode::Fp8Pv);
    uint64_t  softmax = 0ULL, mode4 = 0ULL;
    uint32_t  seen = 0u;
    for (const ge::ChainOpSpec& op : ops) {
        const Kernel k = is_mme(op) ? Kernel::None : kernel_of(p.planted, op);
        const bool   quant_v = k == Kernel::Merge && op.tpc.srfs[0] == 4u;
        if (k != Kernel::Softmax && !quant_v) continue;
        const std::vector<uint8_t> before = card.mem.find(kSramBase, 1u)->raw;
        sim.run(card, k, op.tpc);
        const std::vector<uint8_t>& after = card.mem.find(kSramBase, 1u)->raw;
        uint64_t changed = 0ULL;
        for (size_t i = 0u; i < after.size(); ++i) changed += after[i] != before[i] ? 1u : 0u;
        (quant_v ? mode4 : softmax) += changed;
        ++seen;
    }
    std::printf("  planted launches run: %u, bytes written: softmax %llu, merge mode 4 %llu\n", seen,
                static_cast<unsigned long long>(softmax), static_cast<unsigned long long>(mode4));
    check(seen == tiles.size() * 2u && softmax == 0ULL && mode4 == 0ULL, "the real kernels refuse the planted launches");
    check(card.clean(), "planted launches touch nothing else");
}

void test_sim(const char* lib, const std::string& elfs) {
    std::vector<Case> cases = {
        {"one match at logit 8, 1500 keys", 256u, 64u, 1500u, {0u, 3u}, kLayer24},
        {"near zero rows, 1100 keys", 256u, 64u, 1100u, {2u}, kLayer24},
        {"layer 37, 1500 keys, deep", 2048u, 128u, 1500u, {15u}, kLayer37},
        {"harsher than the model: 80x keys, 1100 keys", 256u, 64u, 1100u, {1u}, kLayer24},
    };
    cases[0].match = 8.0f, cases[1].near_zero = true, cases[3].big_keys = 80.0f, cases[3].in_model = false;
    const Pair p;
    Simulator  sim(lib, elfs);
    Worst      worst;
    test_planted_launches(sim, p, cases[0]);
    for (const Case& cs : cases) run_case(p.good, p.planted, cs, sim_run(sim, true), sim_run(sim, false), worst);
    const std::map<Kernel, double>& gap = sim.model_gap;
    std::printf("  %u simulator launches, host model against the kernels, largest 1 - cosine of a tensor: gather %.3g, "
                "quantizer %.3g, softmax %.3g, merge %.3g\n", sim.launches, gap.at(Kernel::Gather), gap.at(Kernel::QuantQ),
                gap.at(Kernel::Softmax), gap.at(Kernel::Merge));
    check(gap.at(Kernel::Gather) == 0.0 && gap.at(Kernel::QuantQ) == 0.0, "the quantizers' codes and scales, bit for bit");
    // These two take exp2 from a polynomial, the host model from the math library.
    check(gap.at(Kernel::Softmax) < 1.0e-4 && gap.at(Kernel::Merge) < 1.0e-9, "the softmax and the merge, near enough");
    print_worst("sim_", worst);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    const bool        sim  = what == "sim" && argc == 4;
    if (what != "plan" && what != "parity" && !sim) {
        std::fprintf(stderr, "usage: %s plan | parity | sim <simulator library> <kernel elf folder>\n", argv[0]);
        return 2;
    }
    if (what != "plan") setenv("BANZ_DSV41_MME_ATTN_FP8", "1", 1);  // before the first read of the switch
    try {
        test_formats();
        if (what == "plan") test_plan();
        if (what == "parity") test_parity();
        if (sim) test_sim(argv[2], argv[3]);
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("mme_attn_fp8 %s: %d passed, %d failed\n", what.c_str(), g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
