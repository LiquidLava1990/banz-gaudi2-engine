// SPDX-License-Identifier: Apache-2.0
// The argument tables of the fused FP8 row quant kernels, see banz/kernel_binders.hpp. tests/test_banz_codegen_spans.py
// holds every line against `tools/banz_codegen_tpc.py --preset <kernel> --emit-binder`.
#include "banz/kernel_binders.hpp"

#include <cstdlib>

namespace banz::binders {
namespace {

struct FusedArg {
    const char*           name;
    ArgType               type;
    ge::TpcTensorDataType dtype;  // of a tensor
    std::string_view      dims;   // of a tensor: W columns, R rows
};
struct FusedKernel {
    const char*           name;
    std::vector<FusedArg> args;
};

constexpr uint32_t kWidthMultiple = 128u;

const std::vector<FusedKernel>& fused_kernels() {
    static const std::vector<FusedKernel> list{
        {kFusedSigmoidMulRowQuantKernel,
         {
             {"x", ArgType::Tensor, ge::kTpcDtBf16, "WR"},
             {"gate", ArgType::Tensor, ge::kTpcDtBf16, "WR"},
             {"codes", ArgType::Tensor, ge::kTpcDtUint8, "WR"},
             {"scales", ArgType::Tensor, ge::kTpcDtFp32, "R"},
         }},
        {kFusedScaleNormRowQuantKernel,
         {
             {"x", ArgType::Tensor, ge::kTpcDtBf16, "WR"},
             {"block_scale", ArgType::Tensor, ge::kTpcDtFp32, "R"},
             {"res_in", ArgType::Tensor, ge::kTpcDtBf16, "WR"},
             {"gamma", ArgType::Tensor, ge::kTpcDtBf16, "W"},
             {"res_out", ArgType::Tensor, ge::kTpcDtBf16, "WR"},
             {"codes", ArgType::Tensor, ge::kTpcDtUint8, "WR"},
             {"scales", ArgType::Tensor, ge::kTpcDtFp32, "R"},
             {"epsilon", ArgType::Float, {}, ""},
             {"weight_offset", ArgType::Float, {}, ""},
         }},
    };
    return list;
}

bool refuse(std::string* err, std::string_view kernel, const std::string& why) {
    if (err != nullptr) *err = std::string(kernel) + ": " + why;
    return false;
}

}  // namespace

bool fused_row_quant_f8_from_env() noexcept {
    const char* v = std::getenv("BANZ_CORE_FUSED_ROW_QUANT_F8");
    return v != nullptr && (std::string_view(v) == "1" || std::string_view(v) == "on");
}

void add_fused_row_quant_f8(LayoutRegistry& reg) {
    for (const FusedKernel& k : fused_kernels()) {
        KernelArgLayout l;
        l.kernel = k.name;
        l.source = "tools/banz_codegen_tpc.py";
        for (const FusedArg& a : k.args) l.args.push_back({a.name, a.type});
        reg.add(std::move(l));
    }
}

bool bind_fused_row_quant_f8(std::string_view kernel, const ArgTable& args, const KernelImage& image,
                             ge::TpcLaunchParams& out, std::string* err, const LayoutRegistry* registry) {
    const FusedKernel* k = nullptr;
    for (const FusedKernel& f : fused_kernels()) k = kernel == f.name ? &f : k;
    if (k == nullptr) return refuse(err, kernel, "not a fused row quant kernel");
    ge::TpcLaunchParams p{};
    if (!bind_named(kernel, args, image, p, err, registry)) return false;
    if (p.tensors.size() + p.srfs.size() != k->args.size()) return refuse(err, kernel, "every argument is needed");
    const auto&    first = args.tensors().at("x").size;  // the pack above found every tensor
    const uint32_t w = first[0], r = first[1];
    if (w == 0u || r == 0u || w % kWidthMultiple != 0u) return refuse(err, kernel, "rows of " + std::to_string(w) + " values, not of whole 128s");
    for (const FusedArg& a : k->args) {
        if (a.type != ArgType::Tensor) continue;
        const TensorArg&              t = args.tensors().at(a.name);
        std::array<uint32_t, 5>       want{1u, 1u, 1u, 1u, 1u};
        for (size_t d = 0u; d < a.dims.size(); ++d) want[d] = a.dims[d] == 'W' ? w : r;
        if (t.dtype != a.dtype) return refuse(err, kernel, std::string(a.name) + " has another data type than the kernel reads");
        if (t.size != want) return refuse(err, kernel, std::string(a.name) + " has another shape than the kernel reads");
    }
    if (args.index_space().grid != std::array<uint32_t, 5>{r, 1u, 1u, 1u, 1u}) return refuse(err, kernel, "the index space is not one member a row");
    out = std::move(p);
    return true;
}

}  // namespace banz::binders
