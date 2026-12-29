// SPDX-License-Identifier: Apache-2.0
// core_mxfp4_unpack_fast_f8 in the compact loop's scale table (BANZ_CORE_MXFP4_UNPACK_FAST_F8, core/ffn/fp8_mme_plan.hpp):
// which tables load it, what sends them back to the kernel they had, and the launch against the linear kernel's own.
#include "banz_dsv41_unpack_form.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace ex = banz::core::experts;

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails, std::fprintf(stderr, "FAIL: %s\n", what);
}

constexpr uint64_t kFastVa = 0x9000ULL, kBaseVa = 0x7000ULL;
const std::string  kFastFile = "core_mxfp4_unpack_fast_f8.o";

struct FakeLoad {
    std::vector<std::string> files;
    std::string*             err  = nullptr;
    bool                     fast = true;  // the fast file loads
    bool operator()(const char*, const char* file, dw::RoceFp32Kernel&, bool& borrowed, uint64_t& va, uint64_t& hash,
                    bool& small_vlm) {
        files.emplace_back(file);
        const bool is_fast = file == kFastFile;
        borrowed = true, hash = is_fast ? 2ULL : 1ULL, small_vlm = is_fast;
        va = is_fast ? kFastVa : kBaseVa;
        if (is_fast && !fast && err != nullptr) *err = "no such file";
        return !is_fast || fast;
    }
};

struct Table {
    dw::MoeChanScaleTable t;
    std::string           err;
    FakeLoad              load{};
    Table(dw::ChanScaleReader reader, bool linear, bool fast_loads) : t(reader) {
        t.prefer_fast_linear_unpack = linear, t.prefer_fast_swz_unpack = !linear;
        load.err = &err, load.fast = fast_loads;
        check(t.load_unpack_kernel(load, &err), "the table's own unpack loads");
        t.load_fast_f8(load, &err);
    }
    bool asked() const { return load.files.back() == kFastFile; }
};

void test_tables() {
    const Table lin(dw::ChanScaleReader::kCompactMoe, true, true);
    check(lin.asked() && lin.t.fast_f8_takes(false, 4096u) && lin.t.fast_f8_takes(false, 2304u), "linear table: whole tiles run it");
    check(!lin.t.fast_f8_takes(false, 576u) && !lin.t.fast_f8_takes(true, 4096u) && !lin.t.fast_f8_takes(false, 0u),
          "a 64 wide tail, a swizzled matrix and an empty one do not");
    const auto one = lin.t.one_matrix_ref(false, 4096u), tail = lin.t.one_matrix_ref(false, 576u);
    check(one.va == kFastVa && one.hash == 2ULL && one.small_vlm && one.fast_f8, "its launches name the fast kernel");
    check(tail.va == kBaseVa && tail.hash == 1ULL && !tail.fast_f8 && lin.t.unpack_va == kBaseVa,
          "the others, and the table's mode 0, keep the kernel they had");

    const Table swz(dw::ChanScaleReader::kCompactMoe, false, true);
    check(!swz.asked() && !swz.t.fast_f8_takes(false, 4096u), "swizzled table: not loaded");
    const Table scales(dw::ChanScaleReader::kScalesOnly, true, true);
    check(!scales.asked() && !scales.t.fast_f8_takes(false, 4096u), "a table read for its scales only: not loaded");
    const Table gone(dw::ChanScaleReader::kCompactMoe, true, false);
    check(gone.asked() && gone.err.empty() && !gone.t.one_matrix_ref(false, 4096u).fast_f8 && gone.t.unpack_is_fast_linear,
          "the file is missing: no error is left and every launch keeps the kernel it had");
}

bool same_tensor(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) {
    return dw::tpc_tensor_va(a) == dw::tpc_tensor_va(b) && a.dim_0_size == b.dim_0_size && a.dim_1_size == b.dim_1_size;
}

void test_launch() {
    const ex::UnpackSource src{0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, false};
    for (const auto& [k, n] : {std::pair<uint32_t, uint32_t>{4096u, 2304u}, {2304u, 4096u}, {4096u, 576u}}) {
        const auto base = ex::unpack_one({kBaseVa, 1ULL, false}, src, 0x50000ULL, k, n);
        const auto fast = ex::unpack_one({kFastVa, 2ULL, true, true}, src, 0x50000ULL, k, n);
        check(base.tensors.size() == 5u && base.srfs == std::vector<uint32_t>{k / 256u, n, 2u}, "linear kernel: launch as before");
        check(fast.tensors.size() == 4u && fast.srfs == std::vector<uint32_t>{k / 256u, n} && fast.kernel_text_hbm_va == kFastVa &&
                  fast.code_hash == 2ULL && fast.small_vlm,
              "fast kernel: weights, scales, out, codes and tiles, columns");
        bool same = fast.tensors.size() == 4u;
        for (size_t i = 0u; same && i < 4u; ++i) same = same_tensor(base.tensors[i], fast.tensors[i]);
        for (size_t i = 0u; i < 2u; ++i) same = same && base.grid_size[i] == fast.grid_size[i] && base.box_size[i] == fast.box_size[i];
        check(same, "same tensors, grid and box");
    }
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2 && ::banz::core::ffn::mxfp4_unpack_fast_f8_on() == (argv[1][0] == '1'), "the switch is on at \"1\" alone");
    test_tables();
    test_launch();
    std::printf("test_dsv41_unpack_fast_f8: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
