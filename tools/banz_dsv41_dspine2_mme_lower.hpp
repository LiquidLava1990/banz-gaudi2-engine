// SPDX-License-Identifier: Apache-2.0
// Opt-in matrix engine lowering of the block drafter's dense work: BANZ_CORE_DSPINE2_MME=1, any other value is off and
// leaves the scalar lowering untouched.
//
// On, four phases of the scalar kernel become unpack (TPC), GEMM (matrix engine) and finish (TPC) steps, and the four
// card BF16 sums run on the in-chain RoCE ring instead of the host:
//   query_kv       two joined projections of the normed row, then the query heads
//   attention_out  two grouped projections, then the output projection
//   shared         gate and up joined, clamped SwiGLU, down
//   expert         the same with FP4 weights, only for experts a row of this card was routed to
// The sparse attention kernel is not touched.
//
// Fail closed, in three grades:
//   - at install (no ELF, no matrix descriptor, no proven HBM margin): the lowering stays off, the scalar path serves
//   - at compile (a shape, alignment, overlap or budget check): that phase stays scalar
//   - at run time (a launch or a started sum fails): an exception. A started in-place sum may have overwritten its
//     input, so it is never retried on the host.
#pragma once

#include "banz/core/drafts/dspine2_stage_runner.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace banz::dsv41::dspine2::mme_lower {
namespace sp = ::banz::core::drafts::spine;
using Bytes = std::uint64_t;

inline constexpr const char* kSwitch = "BANZ_CORE_DSPINE2_MME";
inline constexpr unsigned kMagic = 0x44534231;  // the kernels' tag, first scalar argument
inline constexpr unsigned kCards = 4, kLocalExperts = 32, kMaxRows = 128, kCores = 24;
inline constexpr unsigned kHidden = 5120, kExpertWidth = 2304, kSharedWidth = 576;
inline constexpr Bytes kAlign = 256, kImageBytes = 65536;
inline constexpr std::array<const char*, 2> kImages{"banz_dsv41_dspine2_b8_unpack", "banz_dsv41_dspine2_b8_finish"};
inline constexpr Bytes kCodeBytes = kImageBytes * kImages.size();
// Largest unpacked weight: an expert's gate and up, BF16. Largest row: its activations, BF16, and its output, FP32.
inline constexpr Bytes kWeightBytes = Bytes(2) * kHidden * 2 * kExpertWidth;
inline constexpr Bytes kRowBytes = Bytes(2) * 2 * kExpertWidth + Bytes(4) * kHidden;
inline constexpr Bytes kHbmSharedCap = Bytes(200) << 20;
inline constexpr Bytes kMinFreeHbm = Bytes(4) << 30;
inline constexpr Bytes kMaxSumBytes = Bytes(2) * kMaxRows * kHidden;  // the graph's largest sum, 16 chats
inline constexpr double kSumTimeoutMs = 30000.0;

inline bool switch_on(const char* value) noexcept { return value != nullptr && std::string_view(value) == "1"; }
inline bool enabled() noexcept {
    static const bool on = switch_on(std::getenv(kSwitch));
    return on;
}
inline void demand(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
constexpr Bytes region_bytes(unsigned rows) noexcept { return kCodeBytes + kWeightBytes + kRowBytes * rows; }
// What the scalar lowering holds beside it: 64 KiB of code, 64 KiB a row and a small table, rounded up.
constexpr Bytes scalar_bytes(unsigned rows) noexcept { return Bytes(65536) * (rows + 2); }

enum class Phase : unsigned { query_kv = 7, attention_out = 9, shared = 18, expert = 19 };
constexpr bool lowers(unsigned phase) noexcept {
    return phase == unsigned(Phase::query_kv) || phase == unsigned(Phase::attention_out) ||
           phase == unsigned(Phase::shared) || phase == unsigned(Phase::expert);
}

// ---- Tensors and steps ----

enum class Kind { bf16, word, fp32 };
struct Buf {
    Bytes va{};
    unsigned w{}, h{};
    Kind kind{Kind::bf16};
    constexpr Bytes bytes() const noexcept { return Bytes(w) * h * (kind == Kind::bf16 ? 2 : 4); }
    constexpr bool is(Kind k, unsigned width, unsigned height) const noexcept {
        return kind == k && w == width && h == height;
    }
};
constexpr bool overlaps(const Buf& a, const Buf& b) noexcept {
    return a.va < b.va + b.bytes() && b.va < a.va + a.bytes();
}

// The scalar lowering's view as the kernels read it. Packed bytes are described as whole words, so an 18 byte scale
// row becomes half of a nine word row.
template<class View>
Buf buffer(const View& v) {
    const auto& s = v.shape;
    if (s.element_bytes == 2) return {v.address, s.width, s.height, Kind::bf16};
    if (v.weight && v.weight->dtype == "F32") return {v.address, s.width, s.height, Kind::fp32};
    const unsigned pitch = s.width * s.element_bytes;
    const unsigned group = pitch % 4 == 0 ? 1 : pitch % 2 == 0 ? 2 : 4;
    demand(s.height % group == 0, "incomplete packed word");
    return {v.address, pitch * group / 4, s.height / group, Kind::word};
}

struct Gemm {
    unsigned m{}, k{}, n{}, lda{}, ldc{};
    bool fp32{};
    auto operator<=>(const Gemm&) const = default;
};
struct Step {
    int image = -1;  // index into kImages, -1 for the matrix engine
    unsigned phase{}, boxes{}, extra{};
    int expert = -1;
    std::vector<Buf> args;  // matrix engine: A, B, C
    Gemm gemm{};
};

// Steps of one phase in the card's private region. Each step waits for all earlier ones, so the unpacked weights of a
// projection are overwritten only after the GEMM that read them.
class Schedule {
    Bytes mark, end;
    unsigned rows;

    Buf take(unsigned w, unsigned h, Kind kind = Kind::bf16) {
        const Buf b{mark, w, h, kind};
        const Bytes size = (b.bytes() + kAlign - 1) & ~(kAlign - 1);
        demand(size && size <= end - mark, "lowering workspace exhausted");
        mark += size;
        return b;
    }
    void tpc(int image, unsigned phase, unsigned boxes, std::initializer_list<Buf> args, unsigned extra = 0,
             int expert = -1) {
        demand(boxes != 0, "empty TPC grid");
        steps.push_back({image, phase, boxes, extra, expert, args, {}});
    }
    void gemm(Buf a, Buf b, Buf c, unsigned lda = 0, unsigned ldc = 0) {
        demand(a.kind == Kind::bf16 && b.kind == Kind::bf16 && c.kind != Kind::word && a.h == rows && c.h == rows &&
               a.w == b.w && b.h == c.w && (!lda || lda >= a.w) && (!ldc || ldc >= c.w), "GEMM shape or pitch");
        steps.push_back({-1, 0, 0, 0, -1, {a, b, c}, {rows, a.w, c.w, lda, ldc, c.kind == Kind::fp32}});
    }
    // FP8 weights with one scale byte per 32 by 32 tile.
    static void check_fp8(const Buf& w, const Buf& s, unsigned k, unsigned n) {
        demand(w.is(Kind::word, k / 4, n) && s.kind == Kind::word && s.w == (k == kSharedWidth ? 9 : k / 128) &&
               s.bytes() == Bytes(k / 32) * (n / 32), "FP8 weight or scale shape");
    }
    // FP4 weights, two a byte, with one scale byte per 32 inputs of each output.
    static void check_fp4(const Buf& w, const Buf& s, unsigned k, unsigned n) {
        demand(w.is(Kind::word, k / 8, n) && s.is(Kind::word, k / 128, n), "FP4 weight or scale shape");
    }
    void project(Buf a, Buf w, Buf s, Buf c, unsigned lda = 0, unsigned ldc = 0) {
        check_fp8(w, s, a.w, c.w);
        const Bytes saved = mark;
        const Buf b = take(a.w, c.w);
        tpc(0, 27, 24, {w, s, b}, a.w | (c.w << 16));
        gemm(a, b, c, lda, ldc);
        mark = saved;
    }
    // Two projections of one input, their outputs side by side in each row.
    Buf joined(Buf a, Buf w0, Buf s0, unsigned n0, Buf w1, Buf s1, unsigned n1) {
        demand(a.is(Kind::bf16, kHidden, rows), "joined input shape");
        check_fp8(w0, s0, kHidden, n0);
        check_fp8(w1, s1, kHidden, n1);
        const Buf c = take(n0 + n1, rows);
        const Bytes saved = mark;
        const Buf b = take(kHidden, n0 + n1);
        tpc(0, 42, 24, {w0, s0, b, w1, s1}, kHidden | ((n0 + n1) << 16));
        gemm(a, b, c);
        mark = saved;
        return c;
    }

public:
    std::vector<Step> steps;

    Schedule(Bytes base, Bytes bytes, unsigned r) : mark(base), end(base + bytes), rows(r) {
        demand(base && base % kAlign == 0 && bytes && base <= UINT64_MAX - bytes, "lowering region");
        demand(rows && rows <= kMaxRows && rows % 8 == 0, "lowering rows");
    }

    // norm pos kv_norm q_norm wkv skv wqa sqa wqb sqb > query kv
    void query_kv(std::span<const Buf> t) {
        demand(t.size() == 12 && t[1].is(Kind::word, 8, rows / 8) && t[2].is(Kind::bf16, 512, 1) &&
               t[3].is(Kind::bf16, 1280, 1) && t[10].is(Kind::bf16, 8192, rows) &&
               t[11].is(Kind::bf16, 512, rows), "query and KV shapes");
        const Buf qkv = joined(t[0], t[6], t[7], 1280, t[4], t[5], 512);
        tpc(1, 32, rows, {qkv, t[3], t[11]});
        project({qkv.va, 1280, rows, Kind::bf16}, t[8], t[9], t[10], 1792);
        tpc(1, 33, rows * 17, {t[10], t[11], t[1], t[2]});
    }

    // heads wo_a so_a wo_b so_b > part. The first projection is two groups of 4096 heads values.
    void attention_out(std::span<const Buf> t) {
        demand(t.size() == 6 && t[0].is(Kind::bf16, 8192, rows) && t[5].is(Kind::bf16, kHidden, rows),
               "attention output shapes");
        check_fp8(t[1], t[2], 4096, 2048);
        const Buf mid = take(2048, rows);
        const Bytes saved = mark;
        const Buf both = take(4096, 2048);
        tpc(0, 27, 24, {t[1], t[2], both}, 4096 | (2048u << 16));
        for (unsigned g = 0; g < 2; ++g)
            gemm({t[0].va + g * 8192, 4096, rows, Kind::bf16}, {both.va + g * Bytes(4096 * 1024 * 2), 4096, 1024, Kind::bf16},
                 {mid.va + g * 2048, 1024, rows, Kind::bf16}, 8192, 2048);
        mark = saved;
        project(mid, t[3], t[4], t[5]);
    }

    // norm w1 s1 w2 s2 w3 s3 > part
    void shared(std::span<const Buf> t) {
        demand(t.size() == 8 && t[7].is(Kind::bf16, kHidden, rows), "shared expert shapes");
        const Buf pair = joined(t[0], t[1], t[2], kSharedWidth, t[5], t[6], kSharedWidth);
        tpc(1, 35, rows * (kSharedWidth / 64), {pair, pair}, kSharedWidth);
        project({pair.va, kSharedWidth, rows, Kind::bf16}, t[3], t[4], t[7], 2 * kSharedWidth);
    }

    // norm routes w1 s1 w2 s2 w3 s3 > part (added to). The kernels skip rows that did not pick `expert`.
    void expert(std::span<const Buf> t, unsigned id) {
        demand(t.size() == 9 && id < kCards * kLocalExperts && t[0].is(Kind::bf16, kHidden, rows) &&
               t[1].is(Kind::word, 6, rows) && t[8].is(Kind::bf16, kHidden, rows), "expert shapes");
        check_fp4(t[2], t[3], kHidden, kExpertWidth);
        check_fp4(t[4], t[5], kExpertWidth, kHidden);
        check_fp4(t[6], t[7], kHidden, kExpertWidth);
        const Bytes start = mark;
        const Buf pair = take(2 * kExpertWidth, rows), out = take(kHidden, rows, Kind::fp32);
        const Bytes saved = mark;
        const Buf up_gate = take(kHidden, 2 * kExpertWidth);
        tpc(0, 28, 24, {t[2], t[3], up_gate, t[1], t[6], t[7]}, kHidden | ((2 * kExpertWidth) << 16), int(id));
        gemm(t[0], up_gate, pair);
        tpc(1, 35, rows * (kExpertWidth / 64), {pair, pair, t[1]}, kExpertWidth, int(id));
        mark = saved;
        const Buf down = take(kExpertWidth, kHidden);
        tpc(0, 28, 24, {t[4], t[5], down, t[1]}, kExpertWidth | (kHidden << 16), int(id));
        gemm({pair.va, kExpertWidth, rows, Kind::bf16}, down, out, 2 * kExpertWidth);
        tpc(1, 36, rows * 40, {out, t[1], t[8]}, id);
        mark = start;
    }
};

inline Schedule plan(Phase phase, std::span<const Buf> args, unsigned rows, Bytes work, Bytes bytes, unsigned expert) {
    Schedule s(work, bytes, rows);
    for (const Buf& b : args) {
        demand(b.va && b.va % kAlign == 0 && b.bytes() && b.va <= UINT64_MAX - b.bytes(), "misaligned or empty tensor");
        demand(b.va + b.bytes() <= work || work + bytes <= b.va, "tensor inside the lowering workspace");
    }
    switch (phase) {
        case Phase::query_kv: s.query_kv(args); break;
        case Phase::attention_out: s.attention_out(args); break;
        case Phase::shared: s.shared(args); break;
        case Phase::expert: s.expert(args, expert); break;
    }
    for (const Step& step : s.steps) {
        for (const Buf& b : step.args) demand(b.va % kAlign == 0, "misaligned step tensor");
        if (step.image < 0)
            demand(!overlaps(step.args[2], step.args[0]) && !overlaps(step.args[2], step.args[1]), "GEMM output overlap");
    }
    return s;
}

// ---- Matrix engine descriptors: compiled and checked once a shape, on the compiling thread only ----

class Matrices {
    std::map<Gemm, ge::MmeDescriptorTemplate> kept;

public:
    std::size_t size() const noexcept { return kept.size(); }
    const auto& all() const noexcept { return kept; }
    void compile(const Gemm& g) {
        if (kept.contains(g)) return;
        ge::MmeShapeKey key{};
        key.m = g.m;
        key.k = g.k;
        key.n = g.n;
        key.trans_b = 1;
        key.a_row_stride = g.lda;
        key.c_row_stride = g.ldc;
        key.out_dtype = g.fp32 ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
        auto made = ge::compile_gaudi2_mme_descriptor(key, ge::NativeMmeOptions{});
        if (!made.ok || made.tmpl.descs.empty()) throw std::runtime_error("matrix descriptor: " + made.error);
        std::string why;
        if (!ge::validate_gaudi2_mme_desc(made.tmpl, &why)) throw std::runtime_error("matrix descriptor check: " + why);
        kept.emplace(g, std::move(made.tmpl));
    }
    void compile(const std::vector<Step>& steps) {
        for (const Step& s : steps)
            if (s.image < 0) compile(s.gemm);
    }
    // Safe from the card threads: it never adds one.
    const ge::MmeDescriptorTemplate* find(const Gemm& g) const {
        const auto it = kept.find(g);
        if (it == kept.end()) throw std::runtime_error("matrix descriptor was not compiled");
        return &it->second;
    }
};

struct Place {
    unsigned rank{}, chats{}, stage{}, hop{}, slot{}, vocab{};
};
inline ge::ChainOpSpec chain_op(const Step& s, const Matrices& matrices, Bytes code, const Place& at) {
    ge::ChainOpSpec op{};
    if (s.image < 0) {
        op.engine_group = ge::kScalGroupMme;
        op.mme_tmpl = matrices.find(s.gemm);
        op.mme_addr_a = s.args[0].va;
        op.mme_addr_b = s.args[1].va;
        op.mme_addr_c = s.args[2].va;
        return op;
    }
    op.engine_group = ge::kScalGroupTpc;
    op.tpc.kernel_text_hbm_va = code + kImageBytes * Bytes(s.image);
    // One run of boxes a core: each core does as much as with single boxes, for a fraction of the commands. At 16 chats
    // single boxes cost 1 MiB of commands an expert.
    op.tpc.grid_size[0] = s.boxes;
    op.tpc.box_size[0] = (s.boxes + kCores - 1) / kCores;
    op.tpc.srfs = {kMagic, s.phase, at.rank, at.chats, at.stage, at.hop,
                   s.expert < 0 ? at.slot : unsigned(s.expert), s.extra, at.vocab};
    for (const Buf& b : s.args) {
        const auto type = b.kind == Kind::bf16 ? ge::kTpcDtBf16 : b.kind == Kind::word ? ge::kTpcDtInt32 : ge::kTpcDtFp32;
        op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(b.va, type, b.w, b.h));
    }
    return op;
}

// Command bytes a chain of `ops` holds in hbm_shared, from the engine's own compiler.
inline Bytes chain_bytes(const std::vector<ge::ChainOpSpec>& ops) {
    if (ops.empty()) return 0;
    ge::ChainBuildOptions options{};
    options.in_chain_sob_reset = true;
    ge::CompiledChainImages images{};
    std::string why;
    if (!ge::compile_chain_images(ops, ge::ChainSyncConfig{}, options, images, &why))
        throw std::runtime_error("chain size: " + why);
    return ((images.tpc_img.size() + kAlign - 1) & ~(kAlign - 1)) + ((images.mme_img.size() + kAlign - 1) & ~(kAlign - 1));
}

// ---- Routed experts ----

// Bit j: a row routes to this card's local expert j with a nonzero gain. A row holds three (global id, FP32 gain)
// pairs; the last pair of an id wins, as in the kernels.
inline std::uint32_t active_experts(std::span<const std::uint32_t> wire, unsigned rows, unsigned rank) {
    demand(rank < kCards && rows && rows <= kMaxRows && wire.size() == std::size_t(6) * rows, "route table shape");
    std::uint32_t mask = 0;
    for (unsigned row = 0; row < rows; ++row) {
        std::uint32_t live = 0;
        for (unsigned j = 0; j < 3; ++j) {
            const std::uint32_t id = wire[6 * row + 2 * j], gain = wire[6 * row + 2 * j + 1] & 0x7fffffffu;
            if (id == 0xffffffffu) continue;
            demand(id < kCards * kLocalExperts && gain < 0x7f800000u, "invalid expert id or gain");
            if (id % kCards != rank) continue;
            const std::uint32_t bit = 1u << (id / kCards);
            live = gain ? live | bit : live & ~bit;
        }
        mask |= live;
    }
    return mask;
}

// ---- In-chain sums ----

template<class Rank>
concept HasRing = requires(Rank& r, std::string* why) {
    { r.roce_ksob.supports_op(std::string_view{}, std::uint32_t{}, std::size_t{}) } -> std::convertible_to<bool>;
    { r.roce_ksob.allreduce_bf16(Bytes{}, Bytes{}, std::size_t{}, 0.0, why) } -> std::convertible_to<bool>;
    { r.roce_ksob.wait_inflight(0.0, why) } -> std::convertible_to<bool>;
    { r.roce_ksob.world_size() } -> std::convertible_to<unsigned>;
    { r.roce_ksob.rank() } -> std::convertible_to<unsigned>;
};
template<class Crew>
concept RunsOnCards = requires(Crew& c, const std::function<bool(unsigned, std::string&)>& job, std::string& why) {
    { c.dspine2_cards(job, why) } -> std::convertible_to<bool>;
};

// Why this in-place sum of `count` BF16 values must stay on the host; empty when every card's ring takes it. Decided
// for the four cards together before any of them starts.
template<class Crew>
std::string sum_refusal(Crew& crew, const std::array<Bytes, kCards>& va, Bytes count) {
    using Rank = std::remove_reference_t<decltype(*crew.ranks()[0])>;
    if constexpr (!HasRing<Rank> || !RunsOnCards<Crew>) {
        return "no in-chain ring on this crew";
    } else {
        if (!count || count > kMaxSumBytes / 2) return "payload over the cap";
        for (unsigned i = 0; i < kCards; ++i) {
            const auto& ring = crew.ranks()[i]->roce_ksob;
            if (!va[i] || va[i] % kAlign || va[i] > UINT64_MAX - 2 * count) return "misaligned sum buffer";
            if (unsigned(ring.world_size()) != kCards || unsigned(ring.rank()) != i) return "ring is not this crew's";
            if (!ring.supports_op("mixer_allreduce", ge::kTpcDtBf16, std::size_t(2 * count))) return "ring not ready for this size";
        }
        return {};
    }
}

template<class Crew>
void on_cards(Crew& crew, const std::function<bool(unsigned, std::string&)>& job, const char* what) {
    std::string why;
    bool ok = true;
    if constexpr (RunsOnCards<Crew>) ok = crew.dspine2_cards(job, why);
    else for (unsigned i = 0; ok && i < kCards; ++i) ok = job(i, why);
    if (!ok) throw std::runtime_error(std::string(what) + ": " + why);
}

// The ring sums in place. The hidden sums of attention and MoE are read where they were written, every other sum must
// already sit in the call's output, else the host path has to publish it.
template<class Quad>
bool in_place(const Quad& q, const std::array<Bytes, kCards>& va) {
    if (q[0].op == sp::Op::mla || q[0].op == sp::Op::moe) return true;
    for (unsigned i = 0; i < kCards; ++i)
        if (q[i].outputs.empty() || q[i].outputs[0].address != va[i]) return false;
    return true;
}

// One sum of `count` BF16 values on the ring, all cards idle. False, with the reason, before any card started: the
// host serves it. Throws once a card started. Needs no card memory of its own, so a compile header whose phases
// already run on the matrix engine can call it alone.
template<class Crew, class Quad>
bool ring_sum(Crew& crew, const Quad& q, const std::array<Bytes, kCards>& va, Bytes count, std::string* refusal = nullptr) {
    if (auto why = in_place(q, va) ? sum_refusal(crew, va, count) : std::string("sum is not in place"); !why.empty()) {
        if (refusal) *refusal = std::move(why);
        return false;
    }
    if constexpr (HasRing<std::remove_reference_t<decltype(*crew.ranks()[0])>>) {
        on_cards(crew, [&](unsigned i, std::string& why) {
            auto& ring = crew.ranks()[i]->roce_ksob;
            return ring.allreduce_bf16(va[i], va[i], std::size_t(count), kSumTimeoutMs, &why) &&
                   ring.wait_inflight(kSumTimeoutMs, &why);
        }, "in-chain sum");
    }
    return true;
}

// ---- The lowering one crew's binding owns ----

struct Counters {
    unsigned phases_lowered{}, phases_scalar{};
    std::uint64_t chain_sums{}, host_sums{};
};

template<class Device>
class Lowering {
    struct Block {
        Device* dev{};
        ge::HbmAlloc mem{};
    };
    using Args = std::vector<Buf>;
    struct Experts {
        std::array<std::array<Args, kLocalExperts>, kCards> args;
        Place at;
    };
    std::array<Block, kCards> blocks{};
    std::array<std::map<std::array<unsigned, 3>, Bytes>, kCards> charged;  // (chats, stage, phase) to command bytes
    std::map<std::array<unsigned, 2>, Experts> experts;                    // (chats, stage)
    Matrices matrices;
    Bytes work_bytes{};
    unsigned vocab{};
    bool on{};
    std::string last_refusal;

    Bytes work(unsigned r) const { return blocks[r].mem.dev_va + kCodeBytes; }
    void release() noexcept {
        for (Block& b : blocks) {
            if (b.mem.valid() && b.dev->is_open() && !b.dev->poisoned()) b.dev->free_hbm(b.mem);
            b = {};
        }
    }
    static void move(Device& dev, Bytes va, void* host, Bytes n, bool to_card) {
        auto* bytes = static_cast<unsigned char*>(host);
        const Bytes room = dev.scratch_bytes(), scratch = dev.scratch_dev_va();
        demand(va && n && room && scratch && dev.scratch_host_ptr(), "PDMA buffer");
        for (Bytes at = 0; at < n; at += room) {
            const Bytes part = std::min(n - at, room);
            std::string why;
            if (to_card) std::memcpy(dev.scratch_host_ptr(), bytes + at, part);
            if (!(to_card ? dev.memcpy_h2d(va + at, scratch, part, nullptr, &why)
                          : dev.memcpy_d2h(scratch, va + at, part, nullptr, &why)))
                throw std::runtime_error("PDMA: " + why);
            if (!to_card) std::memcpy(bytes + at, dev.scratch_host_ptr(), part);
        }
    }
    static std::vector<unsigned char> load(const std::string& dir, const char* name) {
        const auto image = ge::load_tpc_elf_text(dir + "/" + name + ".o", name, true);
        if (!image || !image->has_metadata || !image->raw_size || image->raw_size >= kImageBytes || image->rodata_size ||
            image->special_function_used || image->small_vlm || image->text_bytes.size() > kImageBytes)
            throw std::runtime_error(std::string("missing or incompatible ") + name + ".o in " + dir);
        return image->text_bytes;
    }
    // The crew's gauge is read at its start, before the drafter's own memory is placed.
    template<class Crew, class Memory>
    static void check_free_hbm(Crew& crew, const Memory& memory, Bytes arena, Bytes extra) {
        if constexpr (requires { { crew.free_hbm_bytes() } -> std::convertible_to<Bytes>; }) {
            Bytes free = crew.free_hbm_bytes();
            for (const Bytes held : {Bytes(memory.pack), arena, Bytes(memory.other_peak), extra, kMinFreeHbm}) {
                if (held > free) throw std::runtime_error("less than 4.0 GiB of card HBM would stay free");
                free -= held;
            }
        } else {
            throw std::runtime_error("no free HBM gauge, the 4.0 GiB margin is not proven");
        }
    }
    // Prepared phases stay and add up. Routed expert chains live one at a time, so only the largest counts.
    void charge(unsigned rank, const Place& at, Phase phase, Bytes bytes) {
        auto next = charged[rank];
        if (phase == Phase::expert) {
            Bytes& largest = next[{0, 0, unsigned(phase)}];
            largest = std::max(largest, bytes);
        } else {
            next[{at.chats, at.stage, unsigned(phase)}] = bytes;
        }
        Bytes total = 0;
        for (const auto& [key, held] : next) total += held;
        demand(total <= kHbmSharedCap, "hbm_shared budget");
        charged[rank] = std::move(next);
    }
    std::vector<ge::ChainOpSpec> chain(const std::vector<Step>& steps, const Place& at) const {
        std::vector<ge::ChainOpSpec> ops;
        ops.reserve(steps.size());
        for (const Step& s : steps) ops.push_back(chain_op(s, matrices, blocks[at.rank].mem.dev_va, at));
        return ops;
    }
    // An expert is only recorded here. Its chain is built after the routes are known (run_experts); its largest form,
    // every local expert active, is charged now. The list starts over at local expert 0 and has no gaps: after one
    // refusal the later experts stay scalar too, so no expert is ever added twice.
    void record_expert(const Place& at, unsigned id, Args args, const std::vector<ge::ChainOpSpec>& one) {
        demand(id % kCards == at.rank, "expert of another card");
        if (id / kCards != 0) {
            const auto it = experts.find({at.chats, at.stage});
            demand(it != experts.end() && !it->second.args[at.rank][id / kCards - 1].empty(), "an earlier expert stayed scalar");
        } else {
            std::vector<ge::ChainOpSpec> full;
            for (unsigned j = 0; j < kLocalExperts; ++j) full.insert(full.end(), one.begin(), one.end());
            charge(at.rank, at, Phase::expert, chain_bytes(full));
        }
        Experts& kept = experts[{at.chats, at.stage}];
        kept.at = at;
        kept.args[at.rank][id / kCards] = std::move(args);
    }
    void run_card(const Experts& job, unsigned rank, unsigned rows) {
        const auto& args = job.args[rank];
        if (args[0].empty()) return;  // the scalar chain ran them all
        Device& dev = *blocks[rank].dev;
        std::vector<std::uint32_t> wire(std::size_t(6) * rows);
        move(dev, args[0][1].va, wire.data(), wire.size() * 4, false);
        Place at = job.at;
        at.rank = rank;
        std::vector<ge::ChainOpSpec> ops;
        for (std::uint32_t left = active_experts(wire, rows, rank); left; left &= left - 1) {
            const auto local = unsigned(std::countr_zero(left));
            if (args[local].empty()) break;  // it and the later ones ran in the scalar chain
            const auto steps = plan(Phase::expert, args[local], rows, work(rank), work_bytes, kCards * local + rank).steps;
            const auto one = chain(steps, at);
            ops.insert(ops.end(), one.begin(), one.end());
        }
        if (!ops.empty()) launch(dev, ops);
    }
    static void launch(Device& dev, const std::vector<ge::ChainOpSpec>& ops) {
        struct Held {
            Device& dev;
            ge::PreparedChain chain{};
            ~Held() { if (!dev.poisoned()) dev.free_prepared_chain(chain); }
        } held{dev};
        ge::ChainBuildOptions options{};
        options.in_chain_sob_reset = true;
        std::string why;
        if (!dev.prepare_chain(ops, held.chain, options, &why)) throw std::runtime_error("expert prepare: " + why);
        if (!dev.launch_chain_sync(held.chain, nullptr, &why)) throw std::runtime_error("expert launch: " + why);
    }
    template<class Crew>
    void run_experts(Crew& crew, unsigned chats, unsigned stage) {
        const auto it = experts.find({chats, stage});
        if (it == experts.end()) return;
        on_cards(crew, [&](unsigned i, std::string& why) {
            try {
                run_card(it->second, i, 8 * chats);
                return true;
            } catch (const std::exception& e) {
                why = "card " + std::to_string(i) + " " + e.what();
                return false;
            }
        }, "routed experts");
    }

public:
    Counters counters;

    Lowering() = default;
    Lowering(const Lowering&) = delete;
    Lowering& operator=(const Lowering&) = delete;
    ~Lowering() { release(); }

    bool active() const noexcept { return on; }
    const std::string& refusal() const noexcept { return last_refusal; }
    const Matrices& descriptors() const noexcept { return matrices; }
    Bytes resident(unsigned r) const { return blocks.at(r).mem.bytes; }
    Bytes command_bytes(unsigned r) const {
        Bytes total = 0;
        for (const auto& [key, held] : charged.at(r)) total += held;
        return total;
    }

    // Never throws: without everything it needs the lowering stays off and says why.
    template<class Crew, class Allocations>
    void install(Crew& crew, const std::string& dir, const Allocations& alloc, unsigned capacity, unsigned words,
                 bool wanted = enabled()) noexcept {
        if (!wanted || on) return;
        try {
            const unsigned rows = 8 * capacity;
            demand(rows && rows <= kMaxRows && words, "chats or vocabulary");
            std::array<std::vector<unsigned char>, kImages.size()> text;
            for (std::size_t i = 0; i < kImages.size(); ++i) text[i] = load(dir, kImages[i]);
            matrices.compile(Gemm{rows, kHidden, 2 * kExpertWidth, 0, 0, false});
            matrices.compile(Gemm{rows, kExpertWidth, kHidden, 2 * kExpertWidth, 0, true});
            const Bytes size = region_bytes(rows);
            for (unsigned r = 0; r < kCards; ++r)
                check_free_hbm(crew, alloc[r].memory, alloc[r].arena_bytes, size + scalar_bytes(rows));
            for (unsigned r = 0; r < kCards; ++r) {
                Block& b = blocks[r];
                b.dev = &crew.ranks()[r]->card.dev();
                std::string why;
                b.mem = b.dev->alloc_hbm(size, &why);
                if (!b.mem.valid() || b.mem.bytes < size || b.mem.dev_va % kAlign)
                    throw std::runtime_error("workspace: " + why);
                for (std::size_t i = 0; i < text.size(); ++i)
                    move(*b.dev, b.mem.dev_va + kImageBytes * i, text[i].data(), text[i].size(), true);
            }
            work_bytes = size - kCodeBytes;
            vocab = words;
            on = true;
        } catch (const std::exception& e) {
            release();
            last_refusal = e.what();
            std::fprintf(stderr, "[DSPINE2] %s=1 refused, the scalar lowering serves: %s\n", kSwitch, e.what());
        }
    }

    // True when the phase's steps were added to `ops` (an expert: recorded for run_experts); false leaves it scalar.
    template<class Call, class Views>
    bool lower(std::vector<ge::ChainOpSpec>& ops, const Call& c, unsigned phase, unsigned rows, const Views& views,
               unsigned extra) {
        if (!on || !lowers(phase)) return false;
        try {
            demand(c.rank < kCards && rows == 8 * c.chats, "lowering call");
            if (Phase(phase) == Phase::expert && extra / kCards == 0)
                if (const auto it = experts.find({c.chats, unsigned(c.stage)}); it != experts.end())
                    it->second.args[c.rank] = {};
            Args args;
            for (const auto& v : views) args.push_back(buffer(v));
            const Place at{c.rank, c.chats, unsigned(c.stage), unsigned(c.hop), unsigned(c.slot), vocab};
            const auto steps = plan(Phase(phase), args, rows, work(c.rank), work_bytes, extra).steps;
            matrices.compile(steps);
            auto made = chain(steps, at);
            if (Phase(phase) == Phase::expert) record_expert(at, extra, std::move(args), made);
            else {
                charge(at.rank, at, Phase(phase), chain_bytes(made));
                ops.insert(ops.end(), std::make_move_iterator(made.begin()), std::make_move_iterator(made.end()));
            }
            ++counters.phases_lowered;
            return true;
        } catch (const std::exception& e) {
            last_refusal = e.what();
            ++counters.phases_scalar;
            return false;
        }
    }

    // At a call's exchange, all cards idle: the routed experts of a MoE call, then the sum on the ring. False leaves
    // the exchange to the host.
    template<class Crew, class Quad>
    bool collective(Crew& crew, const Quad& q, bool sum, const std::array<Bytes, kCards>& va, unsigned width,
                    unsigned rows) {
        if (!on) return false;
        if (q[0].op == sp::Op::moe) run_experts(crew, q[0].chats, unsigned(q[0].stage));
        if (!sum) return false;
        const bool done = ring_sum(crew, q, va, Bytes(width) * rows, &last_refusal);
        ++(done ? counters.chain_sums : counters.host_sums);
        return done;
    }
};
}  // namespace banz::dsv41::dspine2::mme_lower
