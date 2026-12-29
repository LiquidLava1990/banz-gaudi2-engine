// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#ifdef QKV_HOST_FIXTURE
// Standalone host build only. Supply the missing SDK surface, then compile the
// actual patched joins. Unrelated graph operations are never executed.
namespace ge {
enum TpcTensorDataType { kTpcDtUint8, kTpcDtInt32, kTpcDtBf16, kTpcDtFp32, kTpcDtFp8_143 };
struct BlockTpcTensor {
    uint32_t base_addr_low, base_addr_high, padding_value, tensor_config;
    uint32_t dim_0_size, dim_0_stride, dim_1_size, dim_1_stride, dim_2_size, dim_2_stride;
    uint32_t dim_3_size, dim_3_stride, dim_4_size, dim_4_stride, pref_stride, high[5];
    bool operator==(const BlockTpcTensor&) const = default;
};
static_assert(sizeof(BlockTpcTensor) == 80);
BlockTpcTensor make_tpc_tensor_2d(uint64_t va, TpcTensorDataType type, uint32_t x, uint32_t y, bool) {
    BlockTpcTensor t{};
    t.base_addr_low = uint32_t(va);
    t.base_addr_high = uint32_t(va >> 32);
    t.tensor_config = (0x1fu << 8) | (1u << 16) | uint32_t(type);
    t.dim_0_size = x;
    t.dim_0_stride = 1;
    t.dim_1_size = y;
    t.dim_1_stride = x;
    return t;
}
struct TpcLaunchParams {
    uint64_t kernel_text_hbm_va{}, code_hash{};
    std::vector<BlockTpcTensor> tensors;
    std::vector<uint32_t> srfs;
    uint32_t base_cord[5]{}, grid_size[5]{}, box_size[5]{};
    bool small_vlm{};
    bool operator==(const TpcLaunchParams&) const = default;
};
struct TpcKernelSlot {
    bool loaded{};
    std::string name;
    uint64_t hbm_va{}, code_hash{};
    struct { bool small_vlm{}, has_metadata{}, special_function_used{}; uint32_t rodata_size{}; } image;
};
enum class MmeDType { FP8_143, FP32 };
struct MmeShapeKey {
    uint32_t m, n, k, batch, trans_a, trans_b, c_row_stride;
    MmeDType dtype, out_dtype;
    uint32_t c_pitch() const { std::abort(); }
};
constexpr auto kBlockScaleKernel = "scale", kRowQuantCutKernel = "cut", kRowQuantKernel = "quant";
constexpr auto kRowQuantPlainKernel = "plain", kNormAddNormKernel = "norm";
constexpr uint32_t kRowQuantPlain = 0;
bool scaled_row_quant_takes(uint32_t) { std::abort(); }
}  // namespace ge
namespace banz::core::decoder {
struct OpDispatchRecord { std::string tpc_kernel_name; uint32_t layer_idx, microbatch_lane, rows; };
struct StepExecTrace { std::vector<OpDispatchRecord> ops; };
namespace act {
enum class Role { External, Weight, Gap };
struct ParamBinding { std::string param; std::optional<int> view; Role role; uint32_t buffer; uint64_t span; };
struct PlannedBuffer { uint32_t row_elems, last, dtype; uint64_t offset, bytes; };
struct Record { std::vector<ParamBinding> params; };
struct ActivationPlan { std::vector<Record> records; std::vector<PlannedBuffer> buffers; };
}
namespace binders {
constexpr auto kFusedSigmoidMulRowQuantKernel = "gate", kFusedScaleNormRowQuantKernel = "norm";
struct LayoutRegistry {};
enum class ArgType { Float };
struct Scalar { ArgType type; uint32_t bits; };
struct Kernel { uint64_t va, hash; bool small; };
struct ArgTable {
    ArgTable& tensor(const char*, int) { std::abort(); }
    ArgTable& scalar(const char*, Scalar) { std::abort(); }
    void space(int) { std::abort(); }
};
int tensor_2d(uint64_t, ge::TpcTensorDataType, uint32_t, uint32_t) { std::abort(); }
int tensor_1d(uint64_t, ge::TpcTensorDataType, uint32_t) { std::abort(); }
int space3(std::array<uint32_t, 3>, std::array<uint32_t, 3>) { std::abort(); }
bool fused_row_quant_f8_from_env() { std::abort(); }
void add_fused_row_quant_f8(LayoutRegistry&) { std::abort(); }
bool bind_fused_row_quant_f8(const char*, ArgTable&, Kernel, ge::TpcLaunchParams&,
                             std::string*, const LayoutRegistry*) { std::abort(); }
}
}  // namespace banz::core::decoder
#include <decoder_joins.cpp>  // Use the patched source on the fixture include path.
#endif

#include "banz/core/decoder/qkv_rope_kvwrite.hpp"

namespace {
namespace qkv = banz::core::decoder::qkv;
constexpr qkv::Shape sample{7, 3, 5, 512, 7, 1e-6f};
constexpr uint64_t code = 0x100000000ull, hash = 0xf123456789abcdefull;
unsigned accepted = 0, refused = 0;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

qkv::Buffers storage(qkv::Shape s) {
    const uint64_t q = 256ull * s.hq * s.rows, kv = 256ull * s.hk * s.rows, pool = 8704ull * s.pages;
    const uint64_t sizes[]{q, kv, kv, 4ull*s.rows, 512ull*s.positions, 8ull*s.hk*s.rows, q, pool, pool};
    qkv::Buffers b{};
    for (unsigned i = 0; i < b.size(); ++i)
        b[i] = {((i + 2ull) << 36) + ((i == 3 || i == 5) ? 4u : 256u), sizes[i]};
    return b;
}

void valid(qkv::Shape s, const qkv::Buffers& b) {
    ge::TpcLaunchParams p{};
    p.small_vlm = true;
    p.srfs = {99, 100};
    p.base_cord[4] = 9;
    CHECK(qkv::bind(s, b, code, hash, p));
    CHECK(p.kernel_text_hbm_va == code && p.code_hash == hash && !p.small_vlm);
    CHECK(p.srfs.size() == 1 && p.srfs[0] == std::bit_cast<uint32_t>(s.epsilon));
    const uint32_t grid[]{s.hq + s.hk, s.rows, 1, 1, 1};
    for (unsigned i = 0; i < 5; ++i)
        CHECK(p.base_cord[i] == 0 && p.grid_size[i] == grid[i] && p.box_size[i] == 1);
    using namespace ge;
    const TpcTensorDataType types[]{kTpcDtBf16,kTpcDtBf16,kTpcDtBf16,kTpcDtInt32,kTpcDtFp32,
                                    kTpcDtInt32,kTpcDtBf16,kTpcDtUint8,kTpcDtUint8};
    const uint32_t dims[][5]{
        {128,s.hq,s.rows,1,1}, {128,s.hk,s.rows,1,1}, {128,s.hk,s.rows,1,1},
        {s.rows,1,1,1,1}, {128,s.positions,1,1,1}, {2,s.hk,s.rows,1,1},
        {128,s.hq,s.rows,1,1}, {256,34,1,s.pages,1}, {256,34,1,s.pages,1}};
    CHECK(p.tensors.size() == b.size());
    for (unsigned i = 0; i < b.size(); ++i) {
        const auto& t = p.tensors[i];
        CHECK(((uint64_t(t.base_addr_high) << 32) | t.base_addr_low) == b[i].device_va);
        CHECK((t.tensor_config & 15u) == uint32_t(types[i]));
        CHECK(((t.tensor_config >> 8) & 31u) == 31u);
        const uint32_t sizes[]{t.dim_0_size,t.dim_1_size,t.dim_2_size,t.dim_3_size,t.dim_4_size};
        const uint32_t strides[]{t.dim_0_stride,t.dim_1_stride,t.dim_2_stride,t.dim_3_stride,t.dim_4_stride};
        uint32_t stride = 1, last = 0;
        for (unsigned j = 0; j < 5; ++j) {
            CHECK(sizes[j] == dims[i][j] && strides[j] == stride);
            if (sizes[j] != 1) last = j;
            stride *= sizes[j];
        }
        CHECK(((t.tensor_config >> 16) & 7u) == last);
    }
    ++accepted;
}

void reject(qkv::Shape s, const qkv::Buffers& b, uint64_t kernel = code) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 73;
    p.code_hash = 47;
    p.small_vlm = true;
    p.grid_size[2] = 57;
    p.box_size[3] = 37;
    p.base_cord[1] = 19;
    p.tensors.resize(1);
    p.tensors[0].dim_0_size = 123;
    p.srfs = {13, 17};
    const auto before = p;
    CHECK(!qkv::bind(s, b, kernel, hash, p));
#ifdef QKV_HOST_FIXTURE
    CHECK(p == before);
#else
    CHECK(p.kernel_text_hbm_va == 73 && p.code_hash == 47 && p.small_vlm && p.srfs == before.srfs);
    CHECK(p.grid_size[2] == 57 && p.box_size[3] == 37 && p.base_cord[1] == 19);
    CHECK(p.tensors.size() == 1 && p.tensors[0].dim_0_size == 123);
#endif
    ++refused;
}

#ifdef QKV_HOST_FIXTURE
void wire() {
    using banz::core::decoder::join_qkv_rope_kvwrite;
    const auto b = storage(sample);
    ge::TpcKernelSlot slot{true, "core_fused_qkv_rope_kv_write", code, hash, {false,true,false,0}};
    ge::TpcLaunchParams p{}, expected{};
    std::string err;
    CHECK(qkv::bind(sample, b, code, hash, expected));
    CHECK(join_qkv_rope_kvwrite(true, sample, b, &slot, p, &err) && p == expected);
    p.srfs = {99};
    const auto saved = p;
    err = "untouched";
    CHECK(!join_qkv_rope_kvwrite(false, sample, b, &slot, p, &err) && p == saved && err == "untouched");
    auto incompatible = [&](const ge::TpcKernelSlot* k) {
        err.clear();
        CHECK(!join_qkv_rope_kvwrite(true, sample, b, k, p, &err) && p == saved);
        CHECK(err == "unavailable or incompatible QKV FP4 image");
    };
    incompatible(nullptr);
    auto bad = slot;
    bad.loaded = false; incompatible(&bad);
    bad = slot; bad.name += "x"; incompatible(&bad);
    bad = slot; bad.image.small_vlm = true; incompatible(&bad);
    bad = slot; bad.image.has_metadata = false; incompatible(&bad);
    bad = slot; bad.image.special_function_used = true; incompatible(&bad);
    bad = slot; bad.image.rodata_size = 1; incompatible(&bad);
    slot.hbm_va = 0;
    CHECK(!join_qkv_rope_kvwrite(true, sample, b, &slot, p, &err) && p == saved);
    CHECK(err == "invalid QKV shape, address, span or overlap");
    std::puts("PASS patched join: 1 accept, 9 refusals");
}
#endif
}  // namespace

int main() {
    CHECK(std::string(qkv::name) == "core_fused_qkv_rope_kv_write");
    for (auto r : {1u, 5u, 64u, 256u}) {
        auto s = sample;
        s.rows = r;
        valid(s, storage(s));
    }
    const qkv::Shape one{1,1,1,1,1,std::numeric_limits<float>::denorm_min()};
    valid(one, storage(one));
    const auto b = storage(sample);
    auto a = b;
    a[2] = a[1];  // Shared reads.
    a[6].device_va = a[0].device_va + a[0].available_bytes;
    a[0].available_bytes *= 2;  // Unused capacity may extend past the read.
    a[8].device_va = a[7].device_va + a[7].available_bytes;
    valid(sample, a);
    reject(sample, b, 0);
    reject(sample, b, b[6].device_va + 256);
    for (unsigned i = 0; i < b.size(); ++i) {
        a = b; --a[i].available_bytes; reject(sample, a);
        a = b; a[i].device_va = 0; reject(sample, a);
        a = b; a[i].device_va += (i == 3 || i == 5) ? 2 : 128; reject(sample, a);
        a = b; a[i].available_bytes = UINT64_MAX; reject(sample, a);
    }
    a = b; a[7].device_va = UINT64_MAX - 255; reject(sample, a);
    for (unsigned i = 6; i < b.size(); ++i) {
        for (unsigned j = 0; j < i; ++j) {
            a = b;
            a[j].device_va = a[i].device_va + a[i].available_bytes - 256;
            reject(sample, a);
        }
    }
    a = b; a[6].device_va = a[0].device_va + a[0].available_bytes - 256; reject(sample, a);
    for (uint32_t bits : {0u,0x80000000u,0xbf800000u,0x7f800000u,0xff800000u,0x7fc00001u}) {
        auto s = sample;
        s.epsilon = std::bit_cast<float>(bits);
        reject(s, b);
    }
    for (auto member : {&qkv::Shape::hq, &qkv::Shape::hk, &qkv::Shape::rows,
                        &qkv::Shape::positions, &qkv::Shape::pages}) {
        for (auto value : {0u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
            auto s = sample;
            s.*member = value;
            reject(s, storage(s));
        }
    }
    // Give every view sufficient space so only the stride bound decides.
    for (const auto s : {qkv::Shape{4096,1,4096,1,1,1.f}, qkv::Shape{1,4096,4096,1,1,1.f},
                         qkv::Shape{1,1,1,1u << 24,1,1.f}, qkv::Shape{1,1,1,1,INT32_MAX/8704u+1,1.f}})
        reject(s, storage(s));
    const qkv::Shape edge{1,1,1,(1u << 24)-1,INT32_MAX/8704u,1.f};
    valid(edge, storage(edge));
    std::printf("PASS QKV binder: %u accepts, %u refusals\n", accepted, refused);
#ifdef QKV_HOST_FIXTURE
    wire();
#endif
}
