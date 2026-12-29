// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a drafter reads of a layer: the residual streams' mean of every launch row of the pinned taps. The card takes
// the mean in one small launch a piece while the piece before it is copied; without its kernel the raw streams come
// over and the host takes it. And the same mean straight into a commit plan's input, with no host read. No model: the
// kernel and its stream count come in as StreamMean, the taps from the driver's plan.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/drafts/commit_behind.hpp"
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz/core/pinned_host.hpp"
#include "banz/core/stream_mean.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kernel_binders.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The card kernel that takes the mean of `streams` residual streams, over tiles of `tile` values.
struct StreamMean {
    const char* name;  // in the driver's registry
    const char* file;  // in the kernel folder, when the registry has none loaded
    uint32_t    streams;
    uint32_t    tile = 128u;
};

// A loaded kernel as a launch names it.
struct LoadedKernel {
    uint64_t va = 0ULL, hash = 0ULL;
    bool     svlm = false;
};

template <class Driver>
inline auto* registry_kernel(const Driver& d, const char* name) {
    auto* slot = const_cast<Driver&>(d).registry().find(name);
    return slot != nullptr && slot->loaded && slot->hbm_va != 0ULL ? slot : nullptr;
}

// The card's mapped host memory for reads, with the mean's kernel, its weights and two output pieces on the card.
template <class Kernel>
struct TapStage : ::banz::core::PinnedHost {
    static constexpr uint32_t kMaxPieceRows = 1024u;
    static constexpr size_t   kBytes = 32u * 1024u * 1024u, kPage = 4096u;

    const StreamMean mean;
    bool             failed = false;
    std::string      elf_dir;
    Kernel           kern{};
    ::ge::HbmAlloc   weights{}, out{};
    uint32_t         hidden = 0u, piece_rows = 0u;
    size_t           slot_bytes  = 0u;
    bool             mean_failed = false;

    explicit TapStage(const StreamMean& m) : mean(m) {}

    template <class Dev>
    void clear(Dev& dev) noexcept {
        if (dev.is_open()) {
            if (kern.text_alloc.valid()) dev.free_hbm(kern.text_alloc);
            if (weights.valid()) dev.free_hbm(weights);
            if (out.valid()) dev.free_hbm(out);
        }
        kern    = {};
        weights = out = {};
        hidden = piece_rows = 0u;
        slot_bytes          = 0u;
        close(dev);
    }

    template <class Dev>
    bool ensure(Dev& dev) noexcept {
        if (!failed && host == nullptr && dev.is_open()) {
            std::string merr;
            failed = !open(dev, kBytes, 0u, ::banz::core::huge_hint(), merr, "the taps");
        }
        return ready();
    }

    size_t half() const noexcept { return (bytes / 2u) & ~(kPage - 1u); }

    // The card's mean ready for rows of `width` values; false for good after a failure (the host takes the mean then).
    template <class C, class Driver>
    bool ensure_mean(C& card, const Driver& d, uint32_t width) noexcept {
        auto& dev = card.dev();
        if (mean_failed || width == 0u || width % mean.tile != 0u || !dev.is_open() || dev.poisoned()) return false;
        const bool loaded = registry_kernel(d, mean.name) != nullptr;
        if (weights.valid() && out.valid() && hidden == width && (kern.valid() || loaded)) return true;
        mean_failed = !((loaded || load_kernel(dev)) && put_weights(card) && make_room(dev, width));
        return !mean_failed;
    }

private:
    template <class Dev>
    bool load_kernel(Dev& dev) noexcept {
        std::string err;
        return kern.valid() || (!elf_dir.empty() && load_roce_kernel_file(dev, elf_dir, mean.file, kern, err));
    }

    template <class C>
    bool put_weights(C& card) noexcept {
        if (weights.valid()) return true;
        auto&                    dev = card.dev();
        const std::vector<float> w(size_t(kMaxPieceRows) * mean.streams, 1.0f / float(mean.streams));
        std::string              err;
        weights = dev.alloc_hbm(std::max<uint64_t>((w.size() * 4u + 255u) & ~size_t(255u), kPage), &err);
        if (!weights.valid()) return false;
        if (card.put(weights.dev_va, w.data(), w.size() * 4u, err)) return true;
        dev.free_hbm(weights);
        weights = {};
        return false;
    }

    template <class Dev>
    bool make_room(Dev& dev, uint32_t width) noexcept {
        const size_t   row  = size_t(width) * 2u;
        const uint32_t rows = std::min<uint32_t>(kMaxPieceRows, static_cast<uint32_t>(half() / row));
        if (rows == 0u) return false;
        if (out.valid() && hidden == width && piece_rows == rows) return true;
        if (out.valid()) dev.free_hbm(out);
        std::string err;
        slot_bytes = (size_t(rows) * row + kPage - 1u) & ~(kPage - 1u);
        out        = dev.alloc_hbm(uint64_t(slot_bytes) * 2u, &err);
        hidden = width, piece_rows = rows;
        return out.valid();
    }
};

// The mean's kernel on this rank: the registry's copy when loaded, else the stage's own; false: none.
template <class Driver, class Stage>
inline bool mean_kernel(const Driver& d, const Stage& st, LoadedKernel& k) {
    if (const auto* reg = registry_kernel(d, st.mean.name); reg != nullptr) {
        k = {reg->hbm_va, reg->code_hash != 0ULL ? reg->code_hash : reg->fnv1a_hash, reg->image.small_vlm};
    } else {
        k = {st.kern.dev_va(), st.kern.code_hash, st.kern.small_vlm};
    }
    return k.va != 0ULL;
}

// One mean launch of `rows` launch rows of the tap at `src` into rows at `dst`, `stride` values apart.
template <class Stage>
inline ::ge::TpcLaunchParams mean_launch(const Stage& st, const LoadedKernel& k, uint32_t hidden, uint32_t rows,
                                         uint64_t src, uint64_t dst, uint32_t stride) {
    namespace bd = ::banz::binders;
    ::ge::TpcLaunchParams lp{};
    const uint32_t        tiles = hidden / st.mean.tile;
    const bool            many  = rows >= 24u;
    chain::put_kernel(lp, k.va, k.hash, k.svlm);
    chain::put_grid(lp, {tiles, rows, 1u},
                    {many ? tiles : std::max<uint32_t>(1u, (tiles + 3u) / 4u), many ? (rows + 23u) / 24u : 1u, 1u});
    lp.tensors = {
        bd::to_block(bd::tensor_3d(src, ::ge::kTpcDtBf16, hidden, st.mean.streams, rows)),
        bd::to_block(bd::tensor_2d(st.weights.dev_va, ::ge::kTpcDtFp32, rows, st.mean.streams)),
        bd::to_block(stride == hidden ? bd::tensor_2d(dst, ::ge::kTpcDtBf16, hidden, rows)
                                      : bd::tensor_2d_strided(dst, ::ge::kTpcDtBf16, hidden, rows, stride)),
    };
    return lp;
}

inline ::ge::ChainOpSpec mean_op(::ge::TpcLaunchParams lp) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.wait_before  = ::ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc          = std::move(lp);
    return op;
}

inline ::ge::ChainBuildOptions mean_chain_options() {
    ::ge::ChainBuildOptions o{};
    o.in_chain_sob_reset           = true;
    o.enable_qman_delta_compaction = false;
    o.enable_qman_compaction       = true;
    return o;
}

inline constexpr double kTapWaitMs = 5000.0;

// ---- Reading the taps of launch rows [first, first + n) ----

// A read's shape: `taps` buffers of {rows, streams, hidden} BF16, the wanted rows into {n, taps * hidden} BF16.
struct TapRead {
    uint32_t                 streams = 0u, hidden = 0u, n = 0u;
    size_t                   taps = 0u;
    std::vector<uint64_t>    va;     // each tap's first wanted row
    std::vector<std::string> names;
    size_t row_bytes() const noexcept { return size_t(streams) * hidden * 2u; }
};

// One piece of a read: rows [row, row + rows) of tap `tap`.
struct TapPiece {
    size_t   tap  = 0u;
    uint32_t row  = 0u;
    uint32_t rows = 0u;
};

template <class Driver>
inline bool tap_read(const Driver& d, uint64_t arena, uint32_t first, uint32_t n, TapRead& t, std::string& err) {
    t.streams = d.graph().spec().residual.hc_mult, t.hidden = d.graph().spec().hidden_size;
    t.taps = d.tap_buffers().size(), t.n = n;
    if (t.taps == 0u || n == 0u || first + n > d.rows()) {
        return (err = "hidden tap rows " + std::to_string(first) + " + " + std::to_string(n) + " of " +
                      std::to_string(d.rows()) + " (" + std::to_string(t.taps) + " taps)",
                false);
    }
    for (const std::string& name : d.tap_buffers()) {
        const act::PlannedBuffer* b = d.activation_plan().find(name);
        if (b == nullptr || b->bytes != t.row_bytes() * d.rows()) return (err = "tap " + name + " off shape", false);
        t.va.push_back(arena + b->offset + t.row_bytes() * first);
        t.names.push_back(name);
    }
    return true;
}

inline std::vector<TapPiece> tap_pieces(const TapRead& t, uint32_t piece_rows) {
    std::vector<TapPiece> out;
    for (size_t k = 0u; k < t.taps; ++k) {
        for (uint32_t at = 0u; at < t.n; at += piece_rows) out.push_back({k, at, std::min(piece_rows, t.n - at)});
    }
    return out;
}

// A piece's rows ({rows, hidden} at `src`) to their places in `out`.
inline void scatter_piece(const TapRead& t, const TapPiece& p, const uint16_t* src, std::vector<uint16_t>& out) {
    for (uint32_t j = 0u; j < p.rows; ++j) {
        std::memcpy(out.data() + ((size_t(p.row) + j) * t.taps + p.tap) * t.hidden, src + size_t(j) * t.hidden,
                    size_t(t.hidden) * 2u);
    }
}

// Two halves of mapped host memory the pieces land in, turn by turn.
struct HostHalves {
    const uint8_t* host = nullptr;
    uint64_t       dev  = 0ULL;
    size_t         half = 0u;
    uint64_t       cg[2] = {0ULL, 0ULL};
    const uint8_t* at(size_t i) const noexcept { return host + (i & 1u) * half; }
    template <class Dev>
    bool start(Dev& dev_, size_t i, uint64_t src, uint64_t bytes, std::string& err) {
        return dev_.submit_pdma_async(::ge::kPdmaDev2Host, dev + (i & 1u) * half, src, bytes, &cg[i & 1u], &err);
    }
    template <class Dev>
    bool wait(Dev& dev_, size_t i, std::string& err) {
        return dev_.wait_pdma_cg(::ge::kPdmaDev2Host, cg[i & 1u], kTapWaitMs, &err);
    }
    // A failed step leaves no copy or chain running behind it.
    template <class Dev>
    void drain(Dev& dev_, size_t i) {
        std::string ignored;
        (void)wait(dev_, i, ignored);
    }
};

// The raw streams through the host halves, the mean on the host while the next piece lands.
template <class Dev>
inline bool read_raw_taps(Dev& dev, const TapRead& t, HostHalves h, std::vector<uint16_t>& out, std::string& err) {
    const uint32_t rows   = std::min<uint32_t>(t.n, static_cast<uint32_t>(h.half / t.row_bytes()));
    const auto     pieces = tap_pieces(t, rows);
    const auto     start  = [&](size_t i) {
        const TapPiece& p = pieces[i];
        return h.start(dev, i, t.va[p.tap] + t.row_bytes() * p.row, t.row_bytes() * p.rows, err);
    };
    const auto fail = [&](size_t i) { return (err = "tap " + t.names[pieces[i].tap] + ": " + err, false); };
    thread_local std::vector<uint16_t> one;
    if (!start(0u)) return fail(0u);
    for (size_t i = 0u; i < pieces.size(); ++i) {
        const TapPiece& p    = pieces[i];
        const bool      more = i + 1u < pieces.size();
        if (!h.wait(dev, i, err)) return fail(i);
        if (more && !start(i + 1u)) return fail(i + 1u);
        if (!::banz::core::mean_streams(h.at(i), t.row_bytes() * p.rows, p.rows, t.streams, t.hidden, one, &err)) {
            if (more) h.drain(dev, i + 1u);
            return fail(i);
        }
        scatter_piece(t, p, one.data(), out);
    }
    return true;
}

// The mean on the card, piece by piece into two card pieces, each copied while the next one is computed: on the async
// chain when the card has one, else by launches that wait.
template <class Dev, class Stage>
inline bool read_mean_taps(Dev& dev, const TapRead& t, const Stage& st, const LoadedKernel& k, HostHalves h,
                           std::vector<uint16_t>& out, std::string& err) {
    const size_t   row    = size_t(t.hidden) * 2u;
    const uint32_t rows   = std::min({t.n, st.piece_rows, static_cast<uint32_t>(h.half / row)});
    const auto     pieces = tap_pieces(t, rows);
    const bool     async  = dev.has_async_chain();
    const auto     place  = [&](size_t i) { return st.out.dev_va + (i & 1u) * st.slot_bytes; };
    const auto     fail   = [&](const char* what, size_t i) {
        return (err = what + t.names[pieces[i].tap] + ": " + err, false);
    };
    const auto launch = [&](size_t i) {
        const TapPiece& p  = pieces[i];
        auto            lp = mean_launch(st, k, t.hidden, p.rows, t.va[p.tap] + t.row_bytes() * p.row, place(i),
                                         t.hidden);
        return async ? dev.launch_temp_chain_async({mean_op(std::move(lp))}, mean_chain_options(), &err, kTapWaitMs)
                     : dev.launch_tpc_sync(lp, nullptr, &err);
    };
    const auto copy   = [&](size_t i) { return h.start(dev, i, place(i), pieces[i].rows * row, err); };
    const auto landed = [&]() { return !async || dev.wait_chain(&err, kTapWaitMs); };
    if (!launch(0u) || !landed()) return fail("tap collapse ", 0u);
    if (!copy(0u)) return fail("tap ", 0u);
    if (async && pieces.size() > 1u && !launch(1u)) return (h.drain(dev, 0u), fail("tap collapse ", 1u));
    for (size_t i = 0u; i < pieces.size(); ++i) {
        const bool more = i + 1u < pieces.size();
        if (!async && more && !launch(i + 1u)) return (h.drain(dev, i), fail("tap collapse ", i + 1u));
        if (!h.wait(dev, i, err)) {
            std::string ignored;
            if (async && more) (void)dev.wait_chain(&ignored, kTapWaitMs);
            return fail("tap ", i);
        }
        if (more && !landed()) return fail("tap collapse ", i + 1u);
        if (more && !copy(i + 1u)) return fail("tap ", i + 1u);
        // Piece i's place on the card is idle once its copy landed: the piece after the next is computed into it.
        if (async && i + 2u < pieces.size() && !launch(i + 2u)) {
            return (h.drain(dev, i + 1u), fail("tap collapse ", i + 2u));
        }
        scatter_piece(t, pieces[i], reinterpret_cast<const uint16_t*>(h.at(i)), out);
    }
    return true;
}

// Launch rows [first, first + n) of the driver's pinned taps at `arena`, each tap's streams' mean, placed a row at a
// time in tap order: {n, taps * hidden} BF16. From `card_rows` rows on the card takes the mean when `stage` has its
// kernel; the copies run through the stage's mapped memory, else the card's scratch, else one at a time.
template <class C, class Driver, class Stage>
inline bool read_taps(C& card, const Driver& d, uint64_t arena, uint32_t first, uint32_t n, std::vector<uint16_t>& out,
                      std::string& err, Stage* stage, uint32_t card_rows) {
    TapRead t;
    if (!tap_read(d, arena, first, n, t, err)) return false;
    auto& dev = card.dev();
    out.resize(size_t(n) * t.taps * t.hidden);
    const bool   mapped = stage != nullptr && stage->ensure(dev) && stage->bytes >= 2u * t.row_bytes();
    LoadedKernel k;
    if (mapped && n >= card_rows && t.streams == stage->mean.streams && stage->ensure_mean(card, d, t.hidden) &&
        mean_kernel(d, *stage, k)) {
        return read_mean_taps(dev, t, *stage, k,
                              HostHalves{static_cast<const uint8_t*>(stage->host), stage->dev_va, stage->half()}, out,
                              err);
    }
    HostHalves h{static_cast<const uint8_t*>(dev.scratch_host_ptr()), dev.scratch_dev_va(),
                 (dev.scratch_bytes() / 2u) & ~size_t(4095u)};
    if (mapped) h = HostHalves{static_cast<const uint8_t*>(stage->host), stage->dev_va, stage->half()};
    if (h.host != nullptr && h.dev != 0ULL && h.half >= t.row_bytes()) return read_raw_taps(dev, t, h, out, err);
    std::vector<uint8_t>  raw(t.row_bytes() * n);
    std::vector<uint16_t> one;
    for (size_t i = 0; i < t.taps; ++i) {
        if (!card.get(t.va[i], raw.data(), raw.size(), err) ||
            !::banz::core::mean_streams(raw.data(), raw.size(), n, t.streams, t.hidden, one, &err)) {
            return (err = "tap " + t.names[i] + ": " + err, false);
        }
        scatter_piece(t, TapPiece{i, 0u, n}, one.data(), out);
    }
    return true;
}

// The mean of every copy run's taps straight into a commit plan's tap input at `tap_va` (row j, tap t at (j * taps +
// t) * hidden, the order the host read uses), one chain, waited.
template <class C, class Driver, class Stage>
inline bool mean_into_commit(C& card, const Driver& d, uint64_t arena, uint64_t tap_va, Stage& st,
                             const std::vector<drafts::behind::CopyRun>& runs, std::string& err) {
    TapRead      t;
    LoadedKernel k;
    if (!tap_read(d, arena, 0u, d.rows(), t, err)) return (err = "commit behind: " + err, false);
    auto& dev = card.dev();
    if (t.streams != st.mean.streams || !st.ensure(dev) || !st.ensure_mean(card, d, t.hidden) ||
        !mean_kernel(d, st, k)) {
        return (err = "commit behind: no tap collapse on this rank", false);
    }
    std::vector<::ge::ChainOpSpec> ops;
    for (const drafts::behind::CopyRun& run : runs) {
        for (size_t i = 0u; i < t.taps; ++i) {
            const uint64_t dst = tap_va + (uint64_t(run.commit_first) * t.taps + i) * t.hidden * 2u;
            ops.push_back(mean_op(mean_launch(st, k, t.hidden, run.count, t.va[i] + t.row_bytes() * run.launch_first,
                                              dst, uint32_t(t.taps * t.hidden))));
        }
    }
    if (ops.empty()) return true;
    return (dev.launch_temp_chain_async(ops, mean_chain_options(), &err, kTapWaitMs) &&
            dev.wait_chain(&err, kTapWaitMs)) ||
           (err = "commit behind: collapse: " + err, false);
}

}  // namespace banz::core::session
