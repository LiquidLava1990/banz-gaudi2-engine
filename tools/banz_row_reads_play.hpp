// SPDX-License-Identifier: Apache-2.0
#pragma once
// Rows that read stored keys, played as launches on one test card (any model): recorded key lists, random keys and queries,
// one form of the work at a time (core/attention/bundle_plan.hpp, bundle_chain.hpp, row_order.hpp). What the method bench
// (banz_core_method_bench.cpp) and the timing desk (banz_desk.cpp) share.
#include "banz/core/attention/bundle_chain.hpp"
#include "banz/core/attention/row_order.hpp"
#include "banz/core/attention/softmax_step_kinds.hpp"
#include "banz/core/chain/step_chain_opts.hpp"
#include "banz/runtime_patch.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_chain_bench.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <random>

namespace banz::row_reads {

namespace at = banz::core::attention;
using banz::bench::Dev;
using banz::bench::Region;
using Ops = std::vector<ge::ChainOpSpec>;

inline constexpr uint32_t kRows = 2048u, kHeads = 16u, kDim = 512u, kWindow = 128u, kListWidth = 640u, kPageRows = 128u, kPool = 1024u;
inline constexpr uint32_t kRingRows = 4096u, kSample = 8u;  // the order looks at one key in eight
inline constexpr double   kBar = 2.0e-2;

enum class Order { kText, kGroup, kPiece };  // rows as in the text, in an order a key group, in one order a piece
enum class Sort { kShared, kMiddle };       // row_order.hpp: rows that share keys, or by the middle key

struct Form {
    std::string     name;
    at::BundleShape shape;
    bool            once  = false;  // stored keys gathered once a key group into card memory; else tile by tile on chip
    bool            dealt = true;
    Order           order = Order::kText;
    Sort            sort  = Sort::kShared;
    uint32_t        sample = kSample, common = 512u;    // RowOrder: one key in `sample`, none that more rows read
    uint32_t        ahead = 2u, gather_cores = 0u;      // BundleBuffers
};

// A key group: its list's file and how many layers of a piece read it.
struct Group {
    std::string list;
    uint32_t    layers = 0u;
};

// ---- the recorded lists ----

inline bool read_words(const std::string& path, size_t words, std::vector<int32_t>& out) {
    std::ifstream f(path, std::ios::binary);
    out.resize(words);
    return bool(f.read(reinterpret_cast<char*>(out.data()), std::streamsize(words * 4u)));
}

// Rows of one list: the ring rows of the window, then the picked slots as recorded.
inline bool read_rows(const std::string& base, std::vector<at::RowKeys>& rows) {
    std::vector<int32_t> ids, meta;
    if (!read_words(base + ".list", size_t(kRows) * kListWidth, ids) || !read_words(base + ".meta", size_t(kRows) * 4u, meta)) return false;
    rows.assign(kRows, {});
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t w = 0u; w < kWindow; ++w) rows[r].push_back(~int32_t(r + w + 1u));
        const uint32_t n = std::clamp<uint32_t>(uint32_t(meta[size_t(r) * 4u + 3u]), kWindow, kListWidth);
        for (uint32_t i = kWindow; i < n; ++i)
            if (const int32_t slot = ids[size_t(r) * kListWidth + i] - int32_t(kWindow); slot >= 0) rows[r].push_back(slot);
    }
    return true;
}

// ---- one form on one list ----

struct Lists {  // gather entries as the kernel reads them: page or ~ring slot, row; a row below 0 writes zeros
    std::vector<int32_t> pb, sl;
    explicit Lists(const std::vector<int32_t>& keys) {
        for (const int32_t k : keys) {
            const bool none = k == at::kNoKey, ring = k < 0 && !none;
            pb.push_back(none ? 0 : ring ? -1 : int32_t(uint32_t(k) / kPageRows * 613u % kPool));
            sl.push_back(none ? -1 : ring ? ~k : int32_t(uint32_t(k) % kPageRows));
        }
    }
};

struct Played {
    const Form*         form = nullptr;
    uint32_t            layers = 0u;
    double              order_ms = 0.0, plan_ms = 0.0;  // the host's time for the rows' order and the plan, one core
    std::vector<uint32_t>    order;  // sorted: the piece's row at each place
    std::vector<at::RowKeys> rows;   // in that order
    at::BundlePlan      plan;
    at::BundleTemplates mme;
    at::BundleBuffers   buf;
    Ops                 store, layer;
};

struct World {
    uint64_t base = 0u, used = 0u, sram = 0u, sram_bytes = 0u;
    std::vector<Region> regions;
    uint64_t pages = 0u, ring = 0u, q = 0u, out = 0u, moved = 0u, sink = 0u, dummy = 0u, store = 0u, window = 0u;
    std::vector<uint16_t> q_rows;  // the queries as uploaded
    at::BundleKernels::At gather, merge, quad, dealt;
    uint64_t take(uint64_t bytes) {
        const uint64_t va = base + used;
        used += (bytes + 65535u) / 65536u * 65536u;
        regions.push_back({va, bytes});
        return va;
    }
};
inline constexpr uint64_t kPagesBytes = uint64_t(kPool) * kPageRows * kDim * 2u, kRingBytes = uint64_t(kRingRows) * kDim * 2u, kQBytes = uint64_t(kRows) * kHeads * kDim * 2u;
inline constexpr uint64_t kStoreBytes = 1200ull << 20u, kWindowBytes = 260ull << 20u, kListBytes = 512ull << 20u;

inline World make_world(uint64_t base, uint64_t sram, uint64_t sram_bytes) {
    World w;
    w.base = base, w.sram = (sram + ge::kSramReservedBottom + 255u) & ~uint64_t(255u), w.sram_bytes = 46ull << 20u;
    if (w.sram + w.sram_bytes > sram + sram_bytes) w.sram_bytes = sram + sram_bytes - w.sram;
    w.regions.push_back({w.sram, w.sram_bytes});
    w.pages = w.take(kPagesBytes), w.ring = w.take(kRingBytes), w.q = w.take(kQBytes), w.out = w.take(kQBytes), w.moved = w.take(kQBytes);
    w.sink = w.take(4096u), w.dummy = w.take(4096u), w.store = w.take(kStoreBytes), w.window = w.take(kWindowBytes);
    return w;
}

inline ge::BlockTpcTensor tensor(uint64_t va, ge::TpcTensorDataType type, std::array<uint32_t, 5> d) {
    std::array<uint64_t, 5> stride{1u, 0u, 0u, 0u, 0u};
    for (size_t i = 1u; i < 5u; ++i) stride[i] = stride[i - 1u] * d[i - 1u];
    auto t = ge::make_tpc_tensor_2d(va, type, d[0], d[1]);
    t.tensor_config = (t.tensor_config & ~(7u << 16u)) | (3u << 16u);
    t.dim_2_size = d[2], t.dim_2_stride = uint32_t(stride[2]), t.dim_3_size = d[3], t.dim_3_stride = uint32_t(stride[3]);
    return t;
}

// Where a form's lists and masks go; `put` writes them.
struct Uploads {
    uint64_t at = 0u, end = 0u;
    std::function<bool(uint64_t, const void*, uint64_t)> put;
    template <class T>
    uint64_t operator()(const std::vector<T>& v) {
        const uint64_t va = at, bytes = std::max<uint64_t>(v.size() * sizeof(T), 4u);
        at += (bytes + 4095u) & ~uint64_t(4095u);
        return at <= end && (v.empty() || !put || put(va, v.data(), v.size() * sizeof(T))) ? va : 0u;
    }
};

struct Rows {  // of the key group at hand and of the piece's first
    std::vector<at::RowKeys> here, first;
};

inline void put_in_order(const Rows& all, Played& p) {
    p.rows = all.here;
    if (p.form->order == Order::kText) return;
    const double t0 = banz::bench::now_us();
    const auto&  by = p.form->order == Order::kPiece ? all.first : all.here;
    p.order         = p.form->sort == Sort::kMiddle ? at::order_rows_by_middle(by) : at::order_rows(by, p.form->shape.block_rows, p.form->sample, p.form->common);
    p.order_ms      = (banz::bench::now_us() - t0) / 1e3;
    for (size_t i = 0u; i < p.order.size(); ++i) p.rows[i] = all.here[p.order[i]];
}

// The queries in the form's order, and the moves that stand in for the move of the hidden rows.
inline void move_rows(const World& w, Uploads& up, Played& p, uint32_t moves) {
    constexpr size_t      width = size_t(kHeads) * kDim;
    std::vector<uint16_t> q(w.q_rows.size());
    std::vector<int32_t>  pb, sl;
    for (size_t i = 0u; i < p.order.size(); ++i) {
        if (!q.empty()) std::copy_n(w.q_rows.begin() + std::ptrdiff_t(p.order[i] * width), width, q.begin() + std::ptrdiff_t(i * width));
        for (uint32_t h = 0u; h < kHeads; ++h) pb.push_back(int32_t(p.order[i])), sl.push_back(int32_t(h));
    }
    auto& b      = p.buf;
    b.q          = q.empty() ? w.q : up(q);
    b.moved_from = tensor(w.q, ge::kTpcDtBf16, {kDim, kHeads, 1u, kRows, 1u});
    b.move_pb = up(pb), b.move_sl = up(sl), b.moved = w.moved, b.moves = moves, b.move_rows = kRows * kHeads;
}

// first: the piece's first key group, where the one order of a piece is made and its rows are moved.
inline bool build(const World& w, const Form& f, uint32_t layers, bool first, const Rows& rows, Uploads& up, Played& p, std::string& err) {
    p.form = &f, p.layers = layers;
    put_in_order(rows, p);
    const double t0 = banz::bench::now_us();
    p.plan    = at::plan_bundles(p.rows, f.shape);
    p.plan_ms = (banz::bench::now_us() - t0) / 1e3;
    if (!p.mme.make(p.plan, kHeads, kDim, err)) return false;
    const Lists store(p.plan.store), window(p.plan.window);
    auto&       b = p.buf;
    b.pages = tensor(w.pages, ge::kTpcDtBf16, {kDim, kPageRows, 1u, kPool, 1u}), b.ring = tensor(w.ring, ge::kTpcDtBf16, {kDim, kRingRows, 1u, 1u, 1u});
    b.out = tensor(w.out, ge::kTpcDtBf16, {kDim, kHeads, kRows, 1u, 1u}), b.sink = ge::make_tpc_tensor_2d(w.sink, ge::kTpcDtFp32, kHeads, 1u);
    b.q = w.q, b.store = w.store, b.window = w.window, b.dummy = w.dummy, b.sram = w.sram, b.heads = kHeads, b.dim = kDim;
    b.scale_log2e = 1.4426950408889634f / std::sqrt(float(kDim));
    b.tiles_in_sram = !f.once, b.ahead = f.ahead, b.gather_cores = f.gather_cores;
    b.store_pb = up(store.pb), b.store_sl = up(store.sl), b.window_pb = up(window.pb), b.window_sl = up(window.sl);
    if (f.order != Order::kText) move_rows(w, up, p, f.order == Order::kGroup || first ? 2u : 0u);
    b.mask = up(p.plan.mask), b.kinds = up(banz::core::softmax_step_kinds(p.plan.mask, at::kBundleMaskWords, at::kBundleTileKeys));
    if (b.kinds == 0u || b.mask == 0u) return err = "the lists do not fit their buffer or were not written", false;
    if (p.plan.store.size() * kDim * 2u > kStoreBytes || p.plan.window.size() * kDim * 2u > kWindowBytes) return err = "the gathered keys do not fit", false;
    if (at::bundle_sram(w.sram, f.shape.rows() * kHeads, f.shape.blocks, kDim, b.tiles_in_sram, f.shape.tile_keys, f.ahead).end > w.sram + w.sram_bytes) return err = "the banks do not fit on chip memory", false;
    const at::BundleKernels k{w.gather, f.dealt ? w.dealt : w.quad, w.merge, f.dealt};
    at::BundleChain         chain(p.plan, b, k, p.mme);
    if (!b.tiles_in_sram) p.store = chain.fill_store();
    p.layer = chain.layer();
    return true;
}

inline ge::ChainBuildOptions chain_options() {  // as prompt attention builds its chains (mme_attn.hpp, mme_attn_chain_opts)
    ge::ChainBuildOptions o = banz::core::chain::step_chain_opts();
    o.in_chain_sob_reset = o.enable_tpc_shadow_preload_fix = o.enable_qman_compaction = true;
    o.enable_mme_hw_autosignal = o.enable_mme_b2b_no_eb = true;
    return o;
}

// ---- on a card ----

struct Bench {
    Dev                          d;
    World                        w;
    std::vector<ge::TpcCodeArena> arenas;
    std::string                  err;

    bool load(const std::string& dir, const char* name, at::BundleKernels::At& k) {
        const auto img = ge::load_tpc_elf_text(dir + "/" + name + ".o", name, true);
        if (!img || img->text_bytes.empty()) return err = std::string("kernel object ") + name + " missing", false;
        const ge::TpcCodeText          text{name, img->text_bytes};
        const ge::TpcCodeUploadRequest req{"method bench", {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
        ge::DirectScalCodeCard         card(d.card);
        ge::TpcCodeArena               arena;
        if (!ge::upload_tpc_code_arena(card, req, ge::tpc_code_upload_setting_from_env(), arena, &err)) return false;
        k = {arena.text_va[0], uint64_t(arenas.size()) + 0x51u, img->small_vlm};
        return arenas.push_back(std::move(arena)), true;
    }
    bool put(uint64_t va, const void* src, uint64_t n) { return banz::bench::upload(d, va, src, n) || (err = d.err, false); }
    bool get(std::vector<uint16_t>& to, uint64_t va) {
        auto* dst = reinterpret_cast<uint8_t*>(to.data());
        for (uint64_t o = 0u, n = to.size() * 2u; o < n; o += d.card.scratch_bytes()) {
            const uint64_t k = std::min<uint64_t>(d.card.scratch_bytes(), n - o);
            if (!d.card.memcpy_d2h(d.card.scratch_dev_va(), va + o, k, nullptr, &d.err)) return err = d.err, false;
            std::memcpy(dst + o, d.card.scratch_host_ptr(), k);
        }
        return true;
    }
};

inline std::vector<uint16_t> random_rows(size_t n, uint32_t seed) {
    std::mt19937                    g(seed);
    std::normal_distribution<float> d;
    std::vector<uint16_t>           v(n);
    for (auto& x : v) x = banz::patch::f32_to_bf16_rtne(d(g));
    return v;
}

struct Set {  // one form over all groups of a depth, prepared
    std::vector<std::unique_ptr<Played>> parts;
    std::vector<std::unique_ptr<ge::PreparedChain>> store, layer;
    std::vector<const ge::PreparedChain*> piece;  // in launch order
    std::vector<double> ms;
};

inline bool prepare(Bench& b, Set& s, std::unique_ptr<Played> p) {
    const auto one = [&](const Ops& ops, auto& to) {
        to.push_back(std::make_unique<ge::PreparedChain>());
        return ops.empty() || b.d.card.prepare_chain(ops, *to.back(), chain_options(), &b.err);
    };
    if (!one(p->store, s.store) || !one(p->layer, s.layer)) return false;
    for (uint32_t l = 0u; l < p->layers; ++l) {
        if (!p->store.empty() && (l == 0u || !p->form->once)) s.piece.push_back(s.store.back().get());
        s.piece.push_back(s.layer.back().get());
    }
    return s.parts.push_back(std::move(p)), true;
}

// ms from the submit to the card's last signal; below 0: stuck.
inline double run(Bench& b, const std::vector<const ge::PreparedChain*>& chains) {
    const double t0 = banz::bench::now_us();
    for (const auto* c : chains)
        if (!b.d.card.launch_chain_async(*c, &b.err)) return -1.0;
    return b.d.card.wait_chain(&b.err, 5000.0) ? (banz::bench::now_us() - t0) / 1e3 : -1.0;
}

inline double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[size_t(q * double(v.size() - 1u) + 0.5)];
}

// The worst head's distance of two results against its own size; the rows of `a` stand in `order` (empty: as in `b`).
inline double apart(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, const std::vector<uint32_t>& order) {
    constexpr size_t width = size_t(kHeads) * kDim;
    double           worst = 0.0;
    for (size_t i = 0u; i < a.size(); i += kDim) {
        const size_t j = order.empty() ? i : order[i / width] * width + i % width;
        double       d = 0.0, n = 0.0;
        for (size_t k = 0u; k < kDim; ++k) {
            const double x = banz::patch::bf16_to_f32(a[i + k]), y = banz::patch::bf16_to_f32(b[j + k]);
            d += (x - y) * (x - y), n += y * y;
        }
        const double e = std::sqrt(d / n);
        worst          = std::isfinite(e) ? std::max(worst, e) : 1.0;
    }
    return worst;
}

inline void drop(Bench& b, Set& s) {
    for (auto* list : {&s.store, &s.layer})
        for (auto& c : *list)
            if (c->valid()) b.d.card.free_prepared_chain(*c);
}

}  // namespace banz::row_reads
