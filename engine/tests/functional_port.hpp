// SPDX-License-Identifier: Apache-2.0
#pragma once

// A LaunchPort that computes: every launch of a row decoder step (core/decoder) runs in plain C++ over host memory,
// from nothing but its descriptors (addresses, sizes, strides, scalars, MME shape), so a wrong route, view, weight,
// table or scalar gives a wrong number. Each kernel follows the contract its source states, in FP32 with BF16 stores;
// it proves what the launches ask for, not the kernels themselves. An address outside every allocation fails the step.
#include "banz/core/decoder/decoder_kv.hpp"
#include "banz/core/decoder/decoder_matrix_attn.hpp"
#include "banz/core/decoder/oncard_sample.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/launch_port.hpp"
#include "banz/runtime_patch.hpp"
#include "rope_turn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace banz::testing {

using HostMemory = std::function<uint8_t*(uint64_t va, uint64_t bytes)>;  // nullptr outside every allocation

// A row of values as the card keeps it: FP8 codes under one scale (kRowQuantKernel), or 32 values as FP4 codes under one
// scale byte (kRingWriteKernel). The kernels' own checks hold the kernels to the same two forms.
struct Fp8Row {
    std::vector<uint8_t> code;
    float                scale = 0.0f;

    explicit Fp8Row(const std::vector<float>& x) : code(x.size()) {
        float top = 0.0f;
        for (const float v : x) top = std::max(top, std::fabs(v));
        scale = std::max(top / 240.0f, 1e-12f);
        for (size_t i = 0u; i < x.size(); ++i) code[i] = nearest(x[i] / scale);
    }
    float at(size_t i) const { return value(code[i]) * scale; }

    static float value(uint8_t c) {
        static const std::array<float, 256> table = [] {
            std::array<float, 256> t{};
            for (uint32_t i = 0u; i < 256u; ++i) {
                const auto  e = static_cast<int>(i >> 3u & 15u), m = static_cast<int>(i & 7u);
                const float v = std::ldexp(static_cast<float>(e == 0 ? m : 8 + m), e == 0 ? -9 : e - 10);
                t[i]          = e == 15 ? std::nanf("") : i >= 128u ? -v : v;
            }
            return t;
        }();
        return table[c];
    }
    static uint8_t nearest(float x) {  // ties to the even code
        uint32_t lo = 0u, hi = 0x77u;
        const float a = std::fabs(x);
        while (hi - lo > 1u) (value(static_cast<uint8_t>((lo + hi) / 2u)) <= a ? lo : hi) = (lo + hi) / 2u;
        const float    below = a - value(static_cast<uint8_t>(lo)), above = value(static_cast<uint8_t>(hi)) - a;
        const uint32_t c = below < above || (below == above && lo % 2u == 0u) ? lo : hi;
        return static_cast<uint8_t>(c | (x < 0.0f ? 0x80u : 0u));
    }
};

struct Fp4Group {
    static constexpr size_t kValues = 32u;
    static constexpr float  kLevel[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::array<uint8_t, kValues> code{};
    uint8_t                      scale = 0u;

    explicit Fp4Group(const float* x) {
        float top = 0.0f;
        for (size_t i = 0u; i < kValues; ++i) top = std::max(top, std::fabs(x[i]));
        const float sixth = top * (1.0f / 6.0f);
        uint32_t    bits  = 0u;
        std::memcpy(&bits, &sixth, 4u);
        bits  = std::clamp((bits + 0xFFFFFu) & 0xFFF00000u, 0x36000000u, 0x45F00000u);  // 3 mantissa bits, rounded up
        scale = static_cast<uint8_t>((bits - 0x36000000u) >> 20u);
        for (size_t i = 0u; i < kValues; ++i) {
            uint8_t c = 0u;
            while (c < 7u && std::fabs(x[i]) > (kLevel[c] + kLevel[c + 1u]) / 2.0f * scale_of(scale)) ++c;
            code[i] = static_cast<uint8_t>(c | (c != 0u && x[i] < 0.0f ? 8u : 0u));
        }
    }
    static float scale_of(uint8_t byte) { return patch::bf16_to_f32(static_cast<uint16_t>(0x3600u + 16u * byte)); }
    static float value(uint8_t code, uint8_t byte) { return (code & 8u ? -1.0f : 1.0f) * kLevel[code & 7u] * scale_of(byte); }
    float        at(size_t i) const { return value(code[i], scale); }
};

class FunctionalPort final : public LaunchPort {
public:
    explicit FunctionalPort(HostMemory mem) : mem_(std::move(mem)) {}

    void                       name_kernel(uint64_t text_va, const std::string& kernel) { kernels_[text_va] = kernel; }
    std::map<std::string, int> launches;  // by kernel name, "mme" for a GEMM
    // The fused quants round the rows between their two halves to BF16, as the two launches do and the kernels do not: what
    // is left between a fused step and a plain one is then the wiring alone.
    bool round_between = false;
    // The kernels here always do the whole of their tensors. A test that launches parts of a grid keeps the rest of the memory itself.
    std::function<void(const ge::TpcLaunchParams& p, const std::function<void()>& whole)> around;

    bool               is_open() const noexcept override { return true; }
    bool               poisoned() const noexcept override { return false; }
    void               set_abort(ge::AbortCoordinator*, uint64_t) noexcept override {}
    uint64_t           kernel_epoch() const noexcept override { return 1u; }
    bool               has_qman_chain_sync() const noexcept override { return false; }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return {}; }
    uint32_t           chain_num_tpc() const noexcept override { return 24u; }
    bool prepare_chain(const std::vector<ge::ChainOpSpec>&, ge::PreparedChain&, const ge::ChainBuildOptions&,
                       std::string* err) override { return no(err); }
    bool launch_chain_sync(const ge::PreparedChain&, ge::LaunchTimingUs*, std::string* err) override { return no(err); }
    void free_prepared_chain(ge::PreparedChain&) noexcept override {}
    std::shared_ptr<ge::ChainHome> chain_home() const noexcept override { return nullptr; }
    bool has_async_chain() const noexcept override { return false; }
    bool launch_chain_async(const ge::PreparedChain&, std::string* err) override { return no(err); }
    bool wait_chain(std::string*) override { return true; }
    bool prepare_tpc_launch(const ge::TpcLaunchParams&, ge::PreparedLaunch&, std::string* err, bool) override {
        return no(err);
    }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::PreparedLaunch&,
                            std::string* err) override { return no(err); }
    bool launch_prepared_sync(const ge::PreparedLaunch&, ge::LaunchTimingUs*, std::string* err, uint64_t) override {
        return no(err);
    }
    void free_prepared_launch(ge::PreparedLaunch&) noexcept override {}
    bool memcpy_h2d(uint64_t, uint64_t, uint64_t, double*, std::string* err) override { return no(err); }

    bool launch_mme_sync(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, ge::LaunchTimingUs*,
                         std::string* err) override {
        return guarded("mme", err, [&] { t.key.batch > 1u || t.key.trans_b == 0u ? batch_gemm(t.key, a, b, c) : gemm(t.key, a, b, c); });
    }
    bool launch_tpc_sync(const ge::TpcLaunchParams& p, ge::LaunchTimingUs*, std::string* err) override {
        const auto it = kernels_.find(p.kernel_text_hbm_va);
        if (it == kernels_.end()) return no(err);
        return guarded(it->second, err, [&] { around ? around(p, [&] { run(it->second, p); }) : run(it->second, p); });
    }

private:
    // One tensor argument: element addresses from its own sizes and strides.
    struct View {
        const HostMemory*       mem = nullptr;
        uint64_t                va  = 0u;
        uint32_t                dt  = 0u;
        std::array<uint32_t, 5> n{}, s{};

        uint8_t* at(uint64_t i, uint64_t j = 0u, uint64_t k = 0u, uint64_t l = 0u) const {
            if (i >= n[0] || j >= std::max(1u, n[1]) || k >= std::max(1u, n[2]) || l >= std::max(1u, n[3])) {
                throw std::runtime_error("an index past a tensor's sizes");
            }
            const uint64_t size = dt == ge::kTpcDtBf16 ? 2u : dt == ge::kTpcDtUint8 || dt == ge::kTpcDtFp8_143 ? 1u : 4u;
            uint8_t*       p    = (*mem)(va + (i * s[0] + j * s[1] + k * s[2] + l * s[3]) * size, size);
            if (p == nullptr) throw std::runtime_error("an address outside every allocation");
            return p;
        }
        float get(uint64_t i, uint64_t j = 0u, uint64_t k = 0u, uint64_t l = 0u) const {
            if (dt == ge::kTpcDtBf16) return patch::bf16_to_f32(load<uint16_t>(at(i, j, k, l)));
            if (dt == ge::kTpcDtFp8_143) return Fp8Row::value(*at(i, j, k, l));
            if (dt != ge::kTpcDtFp32) throw std::runtime_error("a tensor of another type is read as numbers");
            return load<float>(at(i, j, k, l));
        }
        void put(float v, uint64_t i, uint64_t j = 0u, uint64_t k = 0u, uint64_t l = 0u) const {
            if (dt == ge::kTpcDtBf16) store(at(i, j, k, l), patch::f32_to_bf16_rtne(v));
            else if (dt == ge::kTpcDtFp32) store(at(i, j, k, l), v);
            else throw std::runtime_error("numbers are stored into a tensor of another type");
        }
        int32_t i32(uint64_t i, uint64_t j = 0u) const {
            if (dt != ge::kTpcDtInt32) throw std::runtime_error("a tensor of another type is read as I32");
            return load<int32_t>(at(i, j));
        }
        // Row j of a dense matrix: the values get() gives one by one; a BF16 row is looked up once.
        void row(uint64_t j, float* out) const {
            if (j >= n[1]) throw std::runtime_error("an index past a tensor's sizes");
            if (dt != ge::kTpcDtBf16 && dt != ge::kTpcDtFp8_143) throw std::runtime_error("a row of a tensor of another type");
            const uint64_t size = dt == ge::kTpcDtBf16 ? 2u : 1u;
            const uint8_t* p    = (*mem)(va + j * s[1] * size, uint64_t(n[0]) * size);
            if (p == nullptr) throw std::runtime_error("an address outside every allocation");
            for (uint32_t i = 0u; i < n[0]; ++i) {
                out[i] = size == 2u ? patch::bf16_to_f32(load<uint16_t>(p + 2u * i)) : Fp8Row::value(p[i]);
            }
        }
    };
    struct Args {
        std::map<std::string, View>     t;
        std::map<std::string, uint32_t> s;
        const View& operator[](const char* name) const { return t.at(name); }
        int32_t     i(const char* name) const { return static_cast<int32_t>(s.at(name)); }
        float       f(const char* name) const { return load<float>(reinterpret_cast<const uint8_t*>(&s.at(name))); }
    };

    template <typename T>
    static T load(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }
    template <typename T>
    static void store(uint8_t* p, T v) { std::memcpy(p, &v, sizeof(T)); }
    static bool no(std::string* err) {
        if (err != nullptr) *err = "functional port: only single launches of named kernels run";
        return false;
    }
    bool guarded(const std::string& what, std::string* err, const std::function<void()>& body) {
        ++launches[what];
        try {
            body();
        } catch (const std::exception& e) {
            if (err != nullptr) *err = "functional port: " + what + ": " + e.what();
            return false;
        }
        return true;
    }

    Args args_of(const std::string& kernel, const ge::TpcLaunchParams& p) const {
        const binders::KernelArgLayout* layout = binders::LayoutRegistry::builtin().find(kernel);
        if (layout == nullptr) throw std::runtime_error("no argument layout");
        Args   a;
        size_t t = 0u, s = 0u;
        for (const binders::KernelArg& arg : layout->args) {
            if (arg.type != binders::ArgType::Tensor) {
                if (s < p.srfs.size()) a.s[arg.name] = p.srfs[s++];
                continue;
            }
            if (t >= p.tensors.size()) continue;
            a.t[arg.name] = view_of(p.tensors[t++]);
        }
        return a;
    }
    View view_of(const ge::BlockTpcTensor& b) const {
        return View{&mem_, (uint64_t(b.base_addr_high) << 32u) | b.base_addr_low, b.tensor_config & 0xFu,
                    {b.dim_0_size, b.dim_1_size, b.dim_2_size, b.dim_3_size, b.dim_4_size},
                    {b.dim_0_stride, b.dim_1_stride, b.dim_2_stride, b.dim_3_stride, b.dim_4_stride}};
    }

    // Kernels without a source under kernels/src, so without a layout: tensors and scalars in the order of their main().
    bool run_by_place(const std::string& kernel, const ge::TpcLaunchParams& p) const {
        const bool gate = kernel == binders::kFusedSigmoidMulRowQuantKernel, norm = kernel == binders::kFusedScaleNormRowQuantKernel;
        const bool post = kernel == ge::kFusedPostNormQuantKernel;
        const bool part = kernel == core::decoder::oncard::kArgmaxPartKernel, finish = kernel == core::decoder::oncard::kArgmaxFinishKernel;
        if (!gate && !norm && !post && !part && !finish) return false;
        std::vector<View> t;
        for (const ge::BlockTpcTensor& b : p.tensors) t.push_back(view_of(b));
        if (t.size() != (gate || part || finish ? 4u : 7u) || p.srfs.size() != (gate ? 0u : finish ? 1u : norm ? 2u : post ? 4u : 3u)) throw std::runtime_error("another count of arguments");
        if (gate) fused_gate(t);
        else if (norm) fused_norm(t, load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[0])), load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[1])));
        else if (post) fused_post_norm(t, load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[0])), load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[1])), load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[2])), load<float>(reinterpret_cast<const uint8_t*>(&p.srfs[3])));
        else if (part) argmax_part(t, p.srfs[0], p.srfs[1], static_cast<int32_t>(p.srfs[2]));
        else argmax_finish(t, p.srfs[0]);
        return true;
    }

    void put_quant(std::vector<float> x, const View& codes, const View& scales, uint32_t r) const {
        for (float& v : x) v = round_between ? patch::bf16_to_f32(patch::f32_to_bf16_rtne(v)) : v;
        const Fp8Row row(x);
        for (uint32_t c = 0u; c < x.size(); ++c) *codes.at(c, r) = row.code[c];
        scales.put(row.scale, r);
    }
    // x, gate, codes, scales: x * sigmoid(gate), not rounded before its codes.
    void fused_gate(const std::vector<View>& t) const {
        for (uint32_t r = 0u; r < t[2].n[1]; ++r) {
            std::vector<float> x(t[2].n[0]);
            for (uint32_t c = 0u; c < x.size(); ++c) x[c] = t[0].get(c, r) / (1.0f + std::exp(-t[1].get(c, r)));
            put_quant(x, t[2], t[3], r);
        }
    }
    // x, row scale, stream in, gamma, stream out, codes, scales: the add, then the norm of the new stream row.
    void fused_norm(const std::vector<View>& t, float eps, float offset) const {
        for (uint32_t r = 0u; r < t[5].n[1]; ++r) {
            std::vector<float> x(t[5].n[0]);
            double             sum = 0.0;
            for (uint32_t c = 0u; c < x.size(); ++c) {
                t[4].put(t[0].get(c, r) * t[1].get(r) + t[2].get(c, r), c, r);
                x[c] = t[4].get(c, r);
                sum += double(x[c]) * x[c];
            }
            const double inv = 1.0 / std::sqrt(sum / double(x.size()) + eps);
            for (uint32_t c = 0u; c < x.size(); ++c) x[c] = static_cast<float>(x[c] * inv * (t[3].get(c) + offset));
            put_quant(x, t[5], t[6], r);
        }
    }
    // kernels/tpc/core_fused_post_norm_row_quant_f8.c: post norm, add into residual_out, norm, quant.
    void fused_post_norm(const std::vector<View>& t, float post_eps, float post_offset, float eps, float offset) const {
        for (uint32_t r = 0u; r < t[5].n[1]; ++r) {
            const uint32_t     width = t[5].n[0];
            std::vector<float> y(width), now(width), norm(width);
            double             sum = 0.0;
            for (uint32_t c = 0u; c < width; ++c) {
                const float v = t[0].get(c, r);
                sum += double(v) * v;
            }
            const double post_inv = 1.0 / std::sqrt(sum / double(width) + post_eps);
            sum = 0.0;
            for (uint32_t c = 0u; c < width; ++c) {
                float f = static_cast<float>(t[0].get(c, r) * post_inv);
                if (post_offset == 0.0f) f = patch::bf16_to_f32(patch::f32_to_bf16_rtne(f));
                y[c] = patch::bf16_to_f32(patch::f32_to_bf16_rtne(static_cast<float>(f * (t[2].get(c) + post_offset))));
                t[4].put(y[c] + t[1].get(c, r), c, r);
                now[c] = t[4].get(c, r);
                sum += double(now[c]) * now[c];
            }
            const double inv = 1.0 / std::sqrt(sum / double(width) + eps);
            for (uint32_t c = 0u; c < width; ++c) {
                float f = static_cast<float>(now[c] * inv);
                if (offset == 0.0f) f = patch::bf16_to_f32(patch::f32_to_bf16_rtne(f));
                norm[c] = patch::bf16_to_f32(patch::f32_to_bf16_rtne(static_cast<float>(f * (t[3].get(c) + offset))));
            }
            put_quant(norm, t[5], t[6], r);
        }
    }
    // kernels/tpc/core_argmax_part_f32.c: a value that is no number never wins; a part without one has no id.
    static void argmax_part(const std::vector<View>& t, uint32_t parts, uint32_t part_offset, int32_t vocab_offset) {
        constexpr int32_t kNone = std::numeric_limits<int32_t>::max();
        const uint32_t    span  = ((t[0].n[0] + parts - 1u) / parts + 63u) / 64u * 64u;
        for (uint32_t r = 0u; r < t[0].n[1]; ++r) {
            for (uint32_t p = 0u; p < parts; ++p) {
                float   best = -std::numeric_limits<float>::infinity();
                int32_t id = kNone, nan = kNone;
                for (uint32_t c = p * span; c < std::min(t[0].n[0], (p + 1u) * span); ++c) {
                    const float v = t[0].get(c, r);
                    if (std::isnan(v)) nan = std::min(nan, vocab_offset + int32_t(c));
                    else if (id == kNone || v > best) best = v, id = vocab_offset + int32_t(c);
                }
                t[1].put(best, 0u, part_offset + p, r);
                store(t[2].at(0u, part_offset + p, r), id), store(t[3].at(0u, part_offset + p, r), nan);
            }
        }
    }
    // kernels/tpc/core_argmax_finish_i32.c: the lowest id of the largest value, 0 without one.
    static void argmax_finish(const std::vector<View>& t, uint32_t parts) {
        constexpr int32_t kNone = std::numeric_limits<int32_t>::max();
        for (uint32_t r = 0u; r < t[3].n[0]; ++r) {
            float   best = 0.0f;
            int32_t token = kNone;
            for (uint32_t p = 0u; p < parts; ++p) {
                const float v  = t[0].get(0u, p, r);
                const auto  id = load<int32_t>(t[1].at(0u, p, r));
                if (id == kNone || std::isnan(v)) continue;
                if (token == kNone || v > best || (v == best && id < token)) best = v, token = id;
            }
            store(t[3].at(r), token == kNone ? 0 : token);
        }
    }

    void run(const std::string& kernel, const ge::TpcLaunchParams& p) {
        if (run_by_place(kernel, p)) return;
        const Args a = args_of(kernel, p);
        if (kernel == "embedding_lookup_bf16") embed(a);
        else if (kernel == "rms_norm_bf16") norm(a, false);
        else if (kernel == "residual_add_rms_norm_bf16") norm(a, true);
        else if (kernel == ge::kNormAddNormKernel) norm_add_norm(a);
        else if (kernel == "rope_tail_bf16") rope(a);
        else if (kernel == ge::kRingWriteKernel) page_write(a);
        else if (kernel == ge::kRingAttnKernel) a.i("mode") == 0 ? ring_keys(a) : ring_merge(a);
        else if (kernel == ge::kRowQuantKernel) row_quant(a);
        else if (kernel == ge::kRowQuantCutKernel) row_quant_cut(a);
        else if (kernel == ge::kBlockScaleKernel) block_scale(a);
        else if (kernel == ge::kScaledRowQuantKernel) scaled_row_quant(a);
        else if (kernel == ge::kRowQuantPlainKernel) row_quant_plain(a);
        else if (kernel == core::decoder::kMatrixTileKernel || kernel == core::decoder::kMatrixLinesKernel) a.i("mode") == 0 ? tile_gather(a) : (launches["merge by lines"] += a.i("mode") == 2 ? 1 : 0, tile_merge(a));
        else if (kernel == core::decoder::kMatrixSoftmaxKernel) tile_softmax(a);
        else if (kernel == ge::kPiecePairsKernel) tile_gather(a, true);
        else if (kernel == ge::kPieceAttnKernel) piece_attention(a);
        else if (kernel == "sigmoid_mul_bf16") gate(a);
        else if (kernel == "swiglu_bf16") swiglu(a);
        else if (kernel == "dflash2_conv_bf16") block_conv(a);
        else if (kernel == ge::kShardBestKernel) shard_best(a);
        else if (kernel == ge::kPairWalkKernel) pair_walk(a);
        else if (kernel == ge::kRowPeakKernel) row_peaks(a);
        else throw std::runtime_error("no model of this kernel");
    }

    // C[r, n] = sum over k of A[r, k] * B[n, k]: BF16 in, or FP8 in and FP32 out.
    void gemm(const ge::MmeShapeKey& s, uint64_t a, uint64_t b, uint64_t c) {
        const bool f32 = s.out_dtype == ge::MmeDType::FP32, fp8 = s.dtype == ge::MmeDType::FP8_143;
        if (s.trans_a != 0u || s.trans_b != 1u || s.batch != 1u || (fp8 ? !f32 : s.dtype != ge::MmeDType::BF16)) {
            throw std::runtime_error("only BF16 or FP8 to FP32 [m, k] x [n, k] GEMMs are modelled");
        }
        const uint32_t     dt = fp8 ? ge::kTpcDtFp8_143 : ge::kTpcDtBf16;
        const View         bv{&mem_, b, dt, {s.k, s.n, 1u, 1u, 1u}, {1u, s.k, 0u, 0u, 0u}};
        const View         av{&mem_, a, dt, {s.k, s.m, 1u, 1u, 1u}, {1u, s.a_pitch(), 0u, 0u, 0u}};
        const View         cv{&mem_, c, f32 ? ge::kTpcDtFp32 : ge::kTpcDtBf16, {s.n, s.m, 1u, 1u, 1u},
                              {1u, s.c_pitch(), 0u, 0u, 0u}};
        // Eight outputs side by side; each sum still adds its products in the order of k.
        constexpr uint32_t kWide = 8u;
        std::vector<float> x(size_t(s.m) * s.k), row(s.k), w(size_t(s.k) * kWide);
        for (uint32_t r = 0u; r < s.m; ++r) av.row(r, x.data() + size_t(r) * s.k);
        for (uint32_t n = 0u; n < s.n; n += kWide) {
            const uint32_t wide = std::min(kWide, s.n - n);
            for (uint32_t j = 0u; j < wide; ++j) {
                bv.row(n + j, row.data());
                for (uint32_t k = 0u; k < s.k; ++k) w[size_t(k) * kWide + j] = row[k];
            }
            for (uint32_t r = 0u; r < s.m; ++r) {
                float        sum[kWide] = {};
                const float* xr         = x.data() + size_t(r) * s.k;
                for (uint32_t k = 0u; k < s.k; ++k) {
                    for (uint32_t j = 0u; j < kWide; ++j) sum[j] += xr[k] * w[size_t(k) * kWide + j];
                }
                for (uint32_t j = 0u; j < wide; ++j) cv.put(sum[j], n + j, r);
            }
        }
    }

    // C[i, r, x] = the sum over k of A[i, r, k] * B[i], B[i] as [k, n] or, with trans_b, [n, k]: BF16 to FP32.
    void batch_gemm(const ge::MmeShapeKey& s, uint64_t a, uint64_t b, uint64_t c) {
        if (s.dtype != ge::MmeDType::BF16 || s.out_dtype != ge::MmeDType::FP32 || s.trans_a != 0u) {
            throw std::runtime_error("only BF16 to FP32 batches are modelled");
        }
        const uint32_t wide = s.trans_b != 0u ? s.k : s.n, tall = s.trans_b != 0u ? s.n : s.k;
        const View av{&mem_, a, ge::kTpcDtBf16, {s.k, s.m * s.batch, 1u, 1u, 1u}, {1u, s.k, 0u, 0u, 0u}};
        const View bv{&mem_, b, ge::kTpcDtBf16, {wide, tall * s.batch, 1u, 1u, 1u}, {1u, wide, 0u, 0u, 0u}};
        const View cv{&mem_, c, ge::kTpcDtFp32, {s.n, s.m * s.batch, 1u, 1u, 1u}, {1u, s.n, 0u, 0u, 0u}};
        std::vector<float> x(s.k), m(size_t(wide) * tall);
        for (uint32_t i = 0u; i < s.batch; ++i) {
            for (uint32_t l = 0u; l < tall; ++l) bv.row(i * tall + l, m.data() + size_t(l) * wide);
            for (uint32_t r = 0u; r < s.m; ++r) {
                av.row(i * s.m + r, x.data());
                std::vector<float> sum(s.n, 0.0f);
                for (uint32_t k = 0u; k < s.k; ++k) {
                    if (x[k] == 0.0f) continue;
                    for (uint32_t n = 0u; n < s.n; ++n) sum[n] += x[k] * (s.trans_b != 0u ? m[size_t(n) * wide + k] : m[size_t(k) * wide + n]);
                }
                for (uint32_t n = 0u; n < s.n; ++n) cv.put(sum[n], n, i * s.m + r);
            }
        }
    }

    static void embed(const Args& a) {
        const View &table = a["emb_table"], &ids = a["token_ids"], &out = a["out"];
        for (int32_t r = 0; r < a.i("num_tokens"); ++r) {
            for (uint32_t c = 0u; c < out.n[0]; ++c) out.put(table.get(c, ids.i32(r)) * a.f("embed_scale"), c, r);
        }
    }

    // `row` through an RMS norm of weight `gamma`, into row r of `out`.
    static void norm_row(const std::vector<float>& row, const View& gamma, float eps, float offset, const View& out, uint32_t r) {
        double sum = 0.0;
        for (const float v : row) sum += double(v) * v;
        const double inv = 1.0 / std::sqrt(sum / double(row.size()) + eps);
        for (uint32_t c = 0u; c < row.size(); ++c) out.put(static_cast<float>(row[c] * inv * (gamma.get(c) + offset)), c, r);
    }

    // Row r of `x` added to the stream: the new stream row.
    static std::vector<float> add_row(const Args& a, const View& x, uint32_t r) {
        std::vector<float> row(x.n[0]);
        for (uint32_t c = 0u; c < row.size(); ++c) {
            a["residual_out"].put(x.get(c, r) + a["residual"].get(c, r), c, r);
            row[c] = a["residual_out"].get(c, r);
        }
        return row;
    }

    static std::vector<float> row_of(const View& x, uint32_t r) {
        std::vector<float> row(x.n[0]);
        for (uint32_t c = 0u; c < row.size(); ++c) row[c] = x.get(c, r);
        return row;
    }

    static void norm(const Args& a, bool add) {
        for (uint32_t r = 0u; r < a["x"].n[1]; ++r) {
            const std::vector<float> row = add ? add_row(a, a["x"], r) : row_of(a["x"], r);
            norm_row(row, a["gamma"], a.f("epsilon"), a.f("weight_offset"), a["norm_out"], r);
        }
    }

    // The post norm lands in norm_out first (a BF16 row, as the kernel rounds it), then the add and the next norm.
    static void norm_add_norm(const Args& a) {
        for (uint32_t r = 0u; r < a["x"].n[1]; ++r) {
            norm_row(row_of(a["x"], r), a["post_gamma"], a.f("post_eps"), a.f("post_offset"), a["norm_out"], r);
            norm_row(add_row(a, a["norm_out"], r), a["gamma"], a.f("eps"), a.f("offset"), a["norm_out"], r);
        }
    }

    static void rope(const Args& a) {
        const View &in = a["input"], &pos = a["positions"], &tab = a["table"], &out = a["output"];
        const uint32_t w = in.n[0], dim = static_cast<uint32_t>(a.i("rope_dim"));
        if (dim > 128u || tab.n[0] != 128u || w < 128u || a.i("inverse") != 0 || a.i("grouped") != 0) {
            throw std::runtime_error("rope form not modelled");
        }
        for (uint32_t t = 0u; t < std::max(1u, in.n[3]); ++t) {
            const std::vector<float> table = row_of(tab, static_cast<uint32_t>(pos.i32(t)));
            for (uint32_t g = 0u; g < std::max(1u, in.n[2]); ++g) {
                for (uint32_t h = 0u; h < in.n[1]; ++h) {
                    std::vector<float> v(w);
                    for (uint32_t c = 0u; c < w; ++c) v[c] = in.get(c, h, g, t);
                    rope_tail_turn(v, table, dim);
                    for (uint32_t c = 0u; c < w; ++c) out.put(v[c], c, h, g, t);
                }
            }
        }
    }

    // A row of BF16 to FP8 and its scale; mode 0 makes SwiGLU of the packed gate and up halves first.
    static void row_quant(const Args& a) {
        const View &in = a["t_in"], &out = a["t_out_f8"], &scales = a["t_scales"];
        const int32_t mode = a.i("mode");
        if ((mode != 0 && mode != 2) || a.f("param0") != 0.0f) throw std::runtime_error("quant form not modelled");
        for (int32_t r = 0; r < a.i("num_rows"); ++r) {
            std::vector<float> x(out.n[0]);
            for (uint32_t c = 0u; c < x.size(); ++c) {
                x[c] = in.get(c, r);
                if (mode == 0) x[c] = x[c] / (1.0f + std::exp(-a.f("param1") * x[c])) * in.get(x.size() + c, r);
            }
            const Fp8Row row(x);
            for (uint32_t c = 0u; c < x.size(); ++c) *out.at(c, r) = row.code[c];
            scales.put(row.scale, r);
        }
    }

    // The same in two passes: the peak of each chunk of columns, then codes under the scale all peaks of a row give.
    static void row_quant_cut(const Args& a) {
        const View &   in = a["t_in"], &peaks = a["t_peaks"], &out = a["t_codes"];
        const uint32_t wide = out.n[0], cols = static_cast<uint32_t>(a.i("chunk_cols"));
        const bool     glu = a.i("form") == 0;
        for (uint32_t r = 0u; r < out.n[1]; ++r) {
            std::vector<float> x(wide), top(peaks.n[0], 0.0f);
            for (uint32_t c = 0u; c < wide; ++c) {
                x[c] = in.get(c, r);
                if (glu) x[c] = x[c] / (1.0f + std::exp(-x[c])) * in.get(wide + c, r);
                top.at(c / cols) = std::max(top.at(c / cols), std::fabs(x[c]));
            }
            if (a.i("pass") == 0) {
                for (uint32_t k = 0u; k < top.size(); ++k) peaks.put(top[k], k, r);
                continue;
            }
            float peak = 0.0f;
            for (uint32_t k = 0u; k < top.size(); ++k) peak = std::max(peak, peaks.get(k, r));
            const float scale = std::max(peak / 240.0f, 1e-12f);
            for (uint32_t c = 0u; c < wide; ++c) *out.at(c, r) = Fp8Row::nearest(x[c] / scale);
            a["t_scales"].put(scale, r);
        }
    }

    // Mode 2 with one part, FP32 in: every value times the scale of its 128 outputs and of its row.
    static void block_scale(const Args& a) {
        const View &in = a["in"], &blocks = a["weight_scales"], &rows = a["row_scales"], &out = a["out"];
        if ((a.i("fp32_out") == 1) != (out.dt == ge::kTpcDtFp32)) throw std::runtime_error("scale form not modelled");
        for (uint32_t r = 0u; r < in.n[1]; ++r) {
            for (uint32_t c = 0u; c < in.n[0]; ++c) out.put(in.get(c, r) * (blocks.get(c / 128u) * rows.get(r)), c, r);
        }
    }

    static void row_quant_plain(const Args& a) {
        const View &in = a["t_in"], &out = a["t_codes"];
        for (uint32_t r = 0u; r < out.n[1]; ++r) {
            std::vector<float> x(out.n[0]);
            for (uint32_t c = 0u; c < x.size(); ++c) x[c] = in.get(c, r);
            const Fp8Row row(x);
            for (uint32_t c = 0u; c < x.size(); ++c) *out.at(c, r) = row.code[c];
            a["t_scales"].put(row.scale, r);
        }
    }

    // banz_dsv4_argmax_part_f32.c with part_offset 0.
    static void row_peaks(const Args& a) {
        const View &   in = a["logits"], &maxima = a["maxima"], &ids = a["indices"], &nans = a["nan_idx"];
        const uint32_t parts = static_cast<uint32_t>(a.i("parts")), span = ((in.n[0] + parts - 1u) / parts + 63u) / 64u * 64u;
        const auto     first_id = a.i("vocab_offset");
        for (uint32_t r = 0u; r < in.n[1]; ++r) {
            for (uint32_t p = 0u; p < parts; ++p) {
                float   best = -std::numeric_limits<float>::infinity();
                int32_t id = std::numeric_limits<int32_t>::max(), nan = id;
                for (uint32_t c = p * span; c < std::min(in.n[0], (p + 1u) * span); ++c) {
                    const float v = in.get(c, r);
                    if (id == std::numeric_limits<int32_t>::max()) id = first_id + int32_t(c);
                    if (v > best) best = v, id = first_id + int32_t(c);
                    if (std::isnan(v)) nan = std::min(nan, first_id + int32_t(c));
                }
                maxima.put(best, 0u, p, r);
                std::memcpy(ids.at(0u, p, r), &id, 4u);
                std::memcpy(nans.at(0u, p, r), &nan, 4u);
            }
        }
    }

    // block_scale to BF16, then both passes of row_quant_cut with SwiGLU.
    static void scaled_row_quant(const Args& a) {
        const View &   in = a["t_in"], &blocks = a["t_weight_scales"], &rows = a["t_row_scales"], &out = a["t_codes"];
        const uint32_t wide = out.n[0];
        const auto     at   = [&](uint32_t c, uint32_t r) {
            return patch::bf16_to_f32(patch::f32_to_bf16_rtne(in.get(c, r) * (blocks.get(c / 128u) * rows.get(r))));
        };
        for (uint32_t r = 0u; r < out.n[1]; ++r) {
            std::vector<float> x(wide);
            for (uint32_t c = 0u; c < wide; ++c) x[c] = at(c, r) / (1.0f + std::exp(-at(c, r))) * at(wide + c, r);
            const Fp8Row row(x);
            for (uint32_t c = 0u; c < wide; ++c) *out.at(c, r) = row.code[c];
            a["t_scales"].put(row.scale, r);
        }
    }

    // Where value c of key row `row` lies in a page: its code's nibble and its scale byte (banz_kv_fp4.h).
    struct InPage {
        uint32_t byte, line, shift, scale_byte, scale_line;
        InPage(uint32_t row, uint32_t c)
            : byte(row % 4u * 64u + c % 32u * 2u + c / 64u), line(row / 4u), shift(c / 32u % 2u * 4u),
              scale_byte(row % 64u * 4u + c / 32u), scale_line(32u + row / 64u) {}
    };
    static void is_page(const View& t) {
        if (t.dt != ge::kTpcDtUint8 || t.n[0] != 256u || t.n[1] != core::decoder::kKvPageLines) {
            throw std::runtime_error("keys and values lie in 4 bit pages of 128 rows only");
        }
    }
    // The pages of one launch, each expanded once: [row x 128 + value].
    class Pages {
    public:
        explicit Pages(const View& t) : t_(t) { is_page(t); }
        const std::vector<float>& operator[](uint32_t page) {
            std::vector<float>& x = kept_[page];
            for (uint32_t i = static_cast<uint32_t>(x.size()); i < 128u * 128u; ++i) {
                const InPage at(i / 128u, i % 128u);
                const auto   code = static_cast<uint8_t>((*t_.at(at.byte, at.line, 0u, page) >> at.shift) & 15u);
                x.push_back(Fp4Group::value(code, *t_.at(at.scale_byte, at.scale_line, 0u, page)));
            }
            return x;
        }

    private:
        const View&                            t_;
        std::map<uint32_t, std::vector<float>> kept_;
    };

    static void page_write(const Args& a) {
        const View &src = a["src"], &where = a["at"], &dst = a["dst"];
        is_page(dst);
        if (src.n[0] != 128u) throw std::runtime_error("write form not modelled");
        for (uint32_t r = 0u; r < src.n[1]; ++r) {
            const int32_t row = where.i32(0u, r), page = where.i32(1u, r);
            if (row < 0 || row >= 128 || page < 0 || page >= static_cast<int32_t>(dst.n[3])) continue;
            std::vector<float> x(128u);
            for (uint32_t c = 0u; c < 128u; ++c) x[c] = src.get(c, r);
            for (uint32_t g = 0u; g < 4u; ++g) {
                const Fp4Group packed(x.data() + g * 32u);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const InPage at(row, g * 32u + c);
                    uint8_t*     to = dst.at(at.byte, at.line, 0u, page);
                    *to = static_cast<uint8_t>((*to & (0xF0u >> at.shift)) | packed.code[c] << at.shift);
                    *dst.at(at.scale_byte, at.scale_line, 0u, page) = packed.scale;
                }
            }
        }
    }

    // One box of the pass over the keys: positions [from, to) of query head h of row r into split s.
    struct Split { uint32_t h, r, s; int32_t from, to; };
    static void split_sums(const Args& a, Pages& k, Pages& v, const Split& b) {
        const View &   q = a["q"], &table = a["table"];
        const int32_t  ring = a.i("ring"), kv_heads = a.i("kv_heads");
        const uint32_t kh = b.h / (q.n[1] / static_cast<uint32_t>(kv_heads));
        const auto     page = [&](int32_t p) {
            const int32_t at = table.i32(static_cast<uint32_t>(ring > 0 ? p / 128 % ring : p / 128), b.r);
            if (at < 0) throw std::runtime_error("a visible key has no block");
            return static_cast<uint32_t>(at * kv_heads) + kh;
        };
        std::vector<double> x(128u), score, sum(128u, 0.0);
        double              top = -1e30, z = 0.0;
        for (uint32_t c = 0u; c < 128u; ++c) x[c] = q.get(c, b.h, b.r);
        for (int32_t p = b.from; p < b.to; ++p) {
            const float* key = &k[page(p)][static_cast<size_t>(p % 128) * 128u];
            double       d   = 0.0;
            for (uint32_t c = 0u; c < 128u; ++c) d += x[c] * key[c];
            score.push_back(d * a.f("scale"));
            top = std::max(top, score.back());
        }
        for (int32_t p = b.from; p < b.to; ++p) {
            const float* value = &v[page(p)][static_cast<size_t>(p % 128) * 128u];
            const double w     = std::exp(score[static_cast<size_t>(p - b.from)] - top);
            z += w;
            for (uint32_t c = 0u; c < 128u; ++c) sum[c] += w * value[c];
        }
        for (uint32_t c = 0u; c < 128u; ++c) a["part"].put(static_cast<float>(sum[c]), c % 2u * 64u + c / 2u, b.h, b.r, b.s);
        for (uint32_t l = b.h % 4u * 16u; l < (b.h % 4u + 1u) * 16u; ++l) {
            a["stat"].put(static_cast<float>(top), l, b.h / 4u, b.r, b.s);
            a["stat"].put(static_cast<float>(z), 64u + l, b.h / 4u, b.r, b.s);
        }
    }

    // The unnormalised sums of every split of every head: split s of the blocks a row's window touches.
    static void ring_keys(const Args& a) {
        const View&   q = a["q"];
        const int32_t window = a.i("window"), ring = a.i("ring"), splits = a.i("splits");
        if (splits < 2 || q.n[1] % 4u != 0u || (ring > 0 && ring * 128 < window)) throw std::runtime_error("not covered");
        Pages k(a["k"]), v(a["v"]);
        for (uint32_t r = 0u; r < q.n[2]; ++r) {
            const int32_t last = a["meta"].i32(1u, r), first = window > 0 ? std::max(0, last - window + 1) : 0;
            const int32_t b0 = first / 128, n = last / 128 - b0 + 1;
            for (uint32_t h = 0u; h < q.n[1]; ++h) {
                for (int32_t s = 0; s < splits; ++s) {
                    split_sums(a, k, v, {h, r, static_cast<uint32_t>(s), std::max(first, (b0 + n * s / splits) * 128),
                                         std::min(last + 1, (b0 + n * (s + 1) / splits) * 128)});
                }
            }
        }
    }

    static void ring_merge(const Args& a) {
        const View &part = a["part"], &stat = a["stat"], &out = a["out"];
        const auto splits = static_cast<uint32_t>(a.i("splits"));
        for (uint32_t r = 0u; r < out.n[2]; ++r) {
            for (uint32_t h = 0u; h < out.n[1]; ++h) {
                const auto top = [&](uint32_t s) { return double(stat.get(h % 4u * 16u, h / 4u, r, s)); };
                double     most = top(0u), z = 0.0;
                for (uint32_t s = 1u; s < splits; ++s) most = std::max(most, top(s));
                for (uint32_t s = 0u; s < splits; ++s) z += std::exp(top(s) - most) * stat.get(64u + h % 4u * 16u, h / 4u, r, s);
                for (uint32_t c = 0u; c < 128u; ++c) {
                    double sum = 0.0;
                    for (uint32_t s = 0u; s < splits; ++s) {
                        sum += std::exp(top(s) - most) * part.get(c % 2u * 64u + c / 2u, h, r, s);
                    }
                    out.put(static_cast<float>(sum / z), c, h, r);
                }
            }
        }
    }

    // Which positions the rows of an item's unit read (grouped_mme_attn.hpp): `share` rows of one chat a unit.
    struct Reader {
        int32_t unit, share, row, head, window;
        Reader(const Args& a, int32_t u)
            : unit(u), share(a.i("share")), row(u / a.i("kv_heads") * share), head(u % a.i("kv_heads")), window(a.i("window")) {}
        int32_t last(const View& meta, int32_t r) const { return meta.i32(1u, uint32_t(row + r)); }
        int32_t first(const View& meta, int32_t r) const { return window > 0 ? std::max(0, last(meta, r) - window + 1) : 0; }
    };

    // Side 0: the keys of each item's tile, a mask a row and the queries; side 1: the values.
    // `pairs`: row 2 i of a block is its row i, row 2 i + 1 its row 64 + i.
    static uint32_t pair_row(uint32_t p) { return p / 128u * 128u + p % 128u / 2u + p % 2u * 64u; }
    static void tile_gather(const Args& a, bool pairs = false) {
        const View &items = a["t2"], &table = a["t3"], &meta = a["t4"], &tile = a["t5"], &mask = a["t6"], &q = a["t7"], &to = a["t8"];
        const int32_t  blocks = a.i("tile_blocks"), ring = a.i("ring");
        const uint32_t n = items.n[1];
        Pages          pages(a["t0"]);
        for (uint32_t i = 0u; i < n; ++i) {
            const Reader u(a, std::max(0, items.i32(0u, i)));
            const bool   real = items.i32(0u, i) >= 0, keys = a.i("side") == 0;
            const int32_t begin = (u.first(meta, 0) / 128 + items.i32(1u, i)) * 128, end = u.last(meta, u.share - 1);
            for (uint32_t w = 0u; keys && w < uint32_t(u.share) * mask.n[0]; ++w) store(mask.at(w % mask.n[0], i * uint32_t(u.share) + w / mask.n[0]), 0u);
            for (uint32_t h = 0u; keys && real && h < to.n[1]; ++h) {
                const uint32_t heads = to.n[1] / uint32_t(u.share);
                for (uint32_t c = 0u; c < 128u; ++c) to.put(q.get(c, uint32_t(u.head) * heads + h % heads, uint32_t(u.row) + h / heads), c, h, i);
            }
            for (int32_t p = 0; p < blocks * 128; ++p) {
                const bool     there = real && begin + p <= end;
                const uint32_t line = i * uint32_t(blocks) * 128u + (pairs ? pair_row(uint32_t(p)) : uint32_t(p));
                const int32_t  col = (begin + p) / 128, block = there ? table.i32(uint32_t(ring > 0 ? col % ring : col), uint32_t(u.row + u.share - 1)) : 0;
                if (block < 0) throw std::runtime_error("a visible key has no block");
                const float* x = there ? &pages[uint32_t(block * a.i("kv_heads") + u.head)][size_t(p % 128) * 128u] : nullptr;
                for (uint32_t c = 0u; c < 128u; ++c) tile.put(there ? x[c] : 0.0f, c, line);
                for (int32_t r = 0; keys && there && r < u.share; ++r) {
                    if (begin + p < u.first(meta, r) || begin + p > u.last(meta, r)) continue;
                    uint8_t* bits = mask.at(uint32_t(p) / 32u, i * uint32_t(u.share) + uint32_t(r));
                    store(bits, load<uint32_t>(bits) | 1u << (uint32_t(p) % 32u));
                }
            }
        }
    }

    // Weights exp2(score x scale - top) of the keys a row's mask lets through, with {top, sum} a row.
    static void tile_softmax(const Args& a) {
        const View &   x = a["t0"], &mask = a["t1"], &out = a["t2"], &stat = a["t3"];
        const uint32_t keys = uint32_t(a.i("tile_len")), rows = x.n[1], heads = uint32_t(a.i("q_per_kv"));
        if (a.i("flags") != 0 || a.i("k_start") != 0 || a.i("t_kv") != int32_t(keys) || rows != heads * uint32_t(a.i("t_q"))) {
            throw std::runtime_error("softmax form not modelled");
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            const auto seen = [&](uint32_t k) { return (uint32_t(mask.i32(k / 32u, r / heads)) >> (k % 32u) & 1u) != 0u; };
            double     top = -1e30, sum = 0.0;
            for (uint32_t k = 0u; k < keys; ++k) top = seen(k) ? std::max(top, double(x.get(k, r)) * a.f("scale_log2e")) : top;
            for (uint32_t k = 0u; k < keys; ++k) {
                const double w = seen(k) ? std::exp2(double(x.get(k, r)) * a.f("scale_log2e") - top) : 0.0;
                out.put(static_cast<float>(w), k, r);
                sum += w;
            }
            stat.put(static_cast<float>(top), 0u, r);
            stat.put(static_cast<float>(sum), 1u, r);
        }
    }

    // The items of a wave into the running sums of their units; the last wave writes the rows' results. Mode 2 visits only
    // units with items in the wave, each with its own first and last wave, and its statistics have four numbers a head in line.
    static void tile_merge(const Args& a) {
        const View &x = a["t0"], &stat = a["t1"], &units = a["t2"], &meta = a["t4"], &sums = a["t5"], &run = a["t6"], &out = a["t8"];
        const bool  lines = a.i("mode") == 2;
        const auto  at = [&](const View& t, uint32_t k, uint32_t h, uint32_t i) { return lines ? t.get(4u * h + k, i) : t.get(k, h, i); };
        for (uint32_t u = 0u; u < units.n[1]; ++u) {
            if (lines && units.i32(1u, u) == 0) continue;
            const int32_t  flags = lines ? units.i32(3u, u) : a.i("side");
            const bool     fresh = (flags & 1) != 0, final = (flags & 2) != 0;
            const Reader   who(a, int32_t(u));
            const uint32_t heads = x.n[1] / uint32_t(who.share), first = uint32_t(units.i32(0u, u));
            for (uint32_t h = 0u; h < x.n[1]; ++h) {
                double              top = fresh ? -1e30 : double(at(run, 0u, h, u)), z = fresh ? 0.0 : double(at(run, 1u, h, u));
                std::vector<double> sum(128u, 0.0);
                for (uint32_t c = 0u; c < 128u && !fresh; ++c) sum[c] = sums.get(c, h, u);
                for (uint32_t i = first; i < first + uint32_t(units.i32(1u, u)); ++i) {
                    if (at(stat, 1u, h, i) == 0.0f) continue;
                    const double most = std::max(top, double(at(stat, 0u, h, i))), was = z > 0.0 ? std::exp2(top - most) : 0.0;
                    const double now = std::exp2(at(stat, 0u, h, i) - most);
                    for (uint32_t c = 0u; c < 128u; ++c) sum[c] = sum[c] * was + x.get(c, h, i) * now;
                    z   = z * was + at(stat, 1u, h, i) * now;
                    top = most;
                }
                const int32_t r = int32_t(h / heads);
                if (final && who.last(meta, r) / 128 - who.first(meta, 0) / 128 >= units.i32(2u, u)) throw std::runtime_error("the tiles miss keys of a row");
                for (uint32_t c = 0u; c < 128u; ++c) {
                    if (final) out.put(static_cast<float>(sum[c] / z), c, uint32_t(who.head) * heads + h % heads, uint32_t(who.row + r));
                    else sums.put(static_cast<float>(sum[c]), c, h, u);
                }
                if (final) continue;
                for (const auto& [k, value] : {std::pair{0u, top}, std::pair{1u, z}}) lines ? run.put(static_cast<float>(value), 4u * h + k, u) : run.put(static_cast<float>(value), k, h, u);
            }
        }
    }

    // A block of rows of a whole prompt piece (banz_piece_attn_bf16): its queries, the weights of a tile, the running sums.
    static void piece_attention(const Args& a) {
        const View &   x = a["t0"], &y = a["t1"], &run = a["t2"], &step = a["t3"], &meta = a["t4"], &out = a["t5"];
        const int32_t  mode = a.i("mode"), window = a.i("window"), base = a.i("first_block");
        const uint32_t per_row = 4u * uint32_t(a.i("quads_row")), kv = uint32_t(a.i("kv_heads")), lines = mode == 0 ? out.n[1] : x.n[1];
        const auto     first_key = [&](int32_t r) { return window > 0 ? std::max(0, meta.i32(1u, uint32_t(r)) - window + 1) : 0; };
        const bool     fresh = (a.i("flags") & 1) != 0, final = (a.i("flags") & 2) != 0;
        for (uint32_t l = 0u; l < lines; ++l) {
            const uint32_t in_head = l % (lines / kv), row = in_head / per_row, head = l / (lines / kv) * per_row + in_head % per_row;
            const int32_t  at = a.i("row0") + int32_t(row), last = meta.i32(1u, uint32_t(at)), begin = (first_key(0) / 128 + base) * 128;
            const uint32_t lane = l % 4u * 16u, quad = l / 4u;
            if (mode == 0) {
                for (uint32_t c = 0u; c < 128u; ++c) out.put(x.get(c, head, row), c, l);
            } else if (mode == 1) {
                const auto seen = [&](uint32_t k) { return begin + int32_t(k) >= first_key(at) && begin + int32_t(k) <= last; };
                const auto log2 = [&](uint32_t k) { return double(x.get(pair_row(k), l)) * a.f("scale"); };
                double     top = -1e5, z = 0.0;
                for (uint32_t k = 0u; k < x.n[0]; ++k) top = seen(k) ? std::max(top, double(static_cast<float>(log2(k)))) : top;
                const double old = fresh ? top : double(run.get(lane, 0u, quad)), ref = std::max(top, old);
                for (uint32_t k = 0u; k < x.n[0]; ++k) {
                    y.put(seen(k) ? static_cast<float>(std::exp2(log2(k) - ref)) : 0.0f, k, l);
                    z += y.get(k, l);
                }
                if (!fresh) z += double(run.get(lane, 1u, quad)) * std::exp2(old - ref);
                for (uint32_t i = lane; i < lane + 16u; ++i) {
                    run.put(static_cast<float>(ref), i, 0u, quad), run.put(static_cast<float>(z), i, 1u, quad);
                    step.put(static_cast<float>(std::exp2(old - ref)), i, quad);
                }
            } else {
                if (final && last / 128 - first_key(0) / 128 >= a.i("covered")) throw std::runtime_error("the tiles miss keys of a row");
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const double sum = double(x.get(c, l)) + (fresh ? 0.0 : double(y.get(c, l)) * step.get(lane, quad));
                    final ? out.put(static_cast<float>(sum / run.get(lane, 1u, quad)), c, head, row) : y.put(static_cast<float>(sum), c, l);
                }
            }
        }
    }

    static void gate(const Args& a) {
        const View &x = a["attn"], &g = a["gate"], &out = a["out"];
        if (a.i("gate_mode") != 0) throw std::runtime_error("only the separate gate is modelled");
        for (uint32_t r = 0u; r < x.n[1]; ++r) {
            for (uint32_t c = 0u; c < x.n[0]; ++c) out.put(x.get(c, r) / (1.0f + std::exp(-g.get(c, r))), c, r);
        }
    }

    static void swiglu(const Args& a) {
        const View &x = a["gate_up"], &out = a["output"];
        if (a.i("act_mode") != 0 || a.f("limit") != 0.0f) throw std::runtime_error("only SwiGLU is modelled");
        for (uint32_t r = 0u; r < out.n[1]; ++r) {
            for (uint32_t c = 0u; c < out.n[0]; ++c) {
                const float g = x.get(c, r);
                out.put(g / (1.0f + std::exp(-a.f("alpha") * g)) * x.get(out.n[0] + c, r), c, r);
            }
        }
    }

    // Mode 0: two taps over rows of a block, a base kernel a channel and a correction a group of 16 channels and row.
    static void block_conv(const Args& a) {
        const View &x = a["t0"], &delta = a["t1"], &base = a["t2"], &out = a["out"];
        const uint32_t w = x.n[0], groups = w / 16u, side = static_cast<uint32_t>(a.i("param0"));
        if (a.i("mode") != 0 || side > 1u || w % 128u != 0u || base.n[1] < 4u || delta.n[0] < 4u * groups) {
            throw std::runtime_error("convolution form not modelled");
        }
        for (uint32_t r = 0u; r < x.n[1]; ++r) {
            const auto kernel = [&](uint32_t tap, uint32_t c) {
                return base.get(c, 2u * side + tap) + delta.get((2u * side + tap) * groups + c / 16u, r);
            };
            const bool first = r % static_cast<uint32_t>(a.i("param1")) == 0u;
            for (uint32_t c = 0u; c < w; ++c) {
                out.put(kernel(0u, c) * x.get(c, r) + (first ? 0.0f : kernel(1u, c) * x.get(c, r - 1u)), c, r);
            }
        }
    }

    // The best 16 values of each shard of a row, by value and then the lower local id.
    static void shard_best(const Args& a) {
        const View &   x = a["logits"], &ids = a["out_ids"], &scores = a["out_scs"];
        const uint32_t splits = static_cast<uint32_t>(a.i("splits")), chunk = static_cast<uint32_t>(a.i("chunk"));
        const uint32_t vocab = static_cast<uint32_t>(a.i("vocab"));
        if (a.i("k_out") != 16 || chunk > 65536u || chunk % 128u != 0u || vocab % 128u != 0u) {
            throw std::runtime_error("top 16 form not modelled");
        }
        for (uint32_t at = 0u; at < static_cast<uint32_t>(a.i("rows")) * splits; ++at) {
            const uint32_t from = at % splits * chunk;
            std::vector<std::pair<float, int32_t>> best;
            for (uint32_t c = from; c < std::min(from + chunk, vocab); ++c) {
                best.emplace_back(-x.get(c, at / splits), static_cast<int32_t>(c - from));
            }
            std::sort(best.begin(), best.end());
            best.resize(16u, {INFINITY, -1});
            for (uint32_t k = 0u; k < 16u; ++k) {
                store(ids.at(k, at), best[k].second);
                scores.put(-best[k].first, k, at);
            }
        }
    }

    // Mode 1, the anchor's row skipped: the shards of a row joined, then from the anchor on the candidate with the
    // highest score plus pair score.
    static void pair_walk(const Args& a) {
        const View &   ids = a["split_ids"], &scores = a["split_scs"], &link = a["hproj"], &out = a["out_ids"];
        const uint32_t splits = static_cast<uint32_t>(a.i("splits")), block = static_cast<uint32_t>(a.i("m_or_blk"));
        if (a.i("mode") != 1 || a.i("flags") != 2 || a.i("k_out") != 16) throw std::runtime_error("walk form not modelled");
        for (uint32_t b = 0u; b < a["bonus_ids"].n[0]; ++b) {
            int32_t token = a["bonus_ids"].i32(b);
            store(out.at(0u, b), token);
            for (uint32_t s = 1u; s < block; ++s) {
                std::vector<std::pair<float, int32_t>> all;
                for (uint32_t i = 0u; i < splits * static_cast<uint32_t>(a.i("k_per_shard")); ++i) {
                    const uint32_t k = i / splits, shard = i % splits, row = (b * block + s) * splits + shard;
                    const int32_t  local = ids.i32(k, row), id = local + static_cast<int32_t>(shard) * a.i("shard_chunk_128");
                    if (local >= 0 && id < a.i("active_vocab")) all.emplace_back(-scores.get(k, row), id);
                }
                std::sort(all.begin(), all.end());
                all.resize(std::min<size_t>(all.size(), 16u));
                token = best_pair(a, all, link, b * block + s, token);
                store(out.at(s, b), token);
            }
        }
    }
    static int32_t best_pair(const Args& a, const std::vector<std::pair<float, int32_t>>& all, const View& link, uint32_t row,
                             int32_t before) {
        const View &before_of = a["pred_emb"], &after = a["succ_emb"];
        int32_t     best = -1;
        float       top  = 0.0f;
        for (const auto& [score, id] : all) {
            float sum = 0.0f;
            for (uint32_t r = 0u; r < link.n[0]; ++r) {
                const float w = before_of.get(r, static_cast<uint32_t>(before)) * link.get(r, row);
                sum += patch::bf16_to_f32(patch::f32_to_bf16_rtne(w)) * after.get(r, static_cast<uint32_t>(id));
            }
            if (best < 0 || sum - score > top) best = id, top = sum - score;
        }
        return best;
    }

    HostMemory                      mem_;
    std::map<uint64_t, std::string> kernels_;
};

}  // namespace banz::testing
