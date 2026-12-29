// SPDX-License-Identifier: Apache-2.0
#pragma once
// The copies of a chat's rows a rank makes besides its steps: pages out to pinned host RAM and back (kv_host.hpp), a
// prompt stop saved from one chat slot and put into another (serve/stops.hpp). No model: `R` is the caller's rank as in
// chat_memory.hpp, with its host frames.
#include "banz/core/host_pages.hpp"
#include "banz/core/kv_host.hpp"
#include "banz/core/kv_host_regions.hpp"
#include "banz/core/serve/stops.hpp"
#include "banz/core/session/chat_memory.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::core::session {

namespace prefix_stops = ::banz::core::serve::prefix_stops;

// A rank's pinned host RAM for KV pages (map_host_frames), in chunks of 1 GiB mapped on its card, freed with the rank.
struct HostFrames {
    static constexpr uint64_t kChunk = 1ull << 30u;
    std::vector<std::pair<void*, uint64_t>> chunks;  // host address, device address
    uint32_t                                per_chunk = 0u;  // whole frames a chunk holds
    uint32_t                                frame     = 0u;  // bytes a frame: one page
    std::vector<kvhost::PagedRegion>    regions;         // the page's blocks when it is not one run; empty: one run

    HostFrames()                             = default;
    HostFrames(const HostFrames&)            = delete;
    HostFrames& operator=(const HostFrames&) = delete;
    ~HostFrames() {
#if defined(__linux__)
        for (const auto& [host, va] : chunks) ::munmap(host, kChunk);  // the card closed first: nothing copies any more
#endif
    }
    uint32_t count() const noexcept { return uint32_t(chunks.size()) * per_chunk; }
    uint64_t va(uint32_t frame, uint64_t bytes) const noexcept {
        return chunks[frame / per_chunk].second + uint64_t(frame % per_chunk) * bytes;
    }
};

// The blocks of one card page that is not one run: each kv source's compressed rows (its write table's blocks in the
// one pool) and each owned index key pool (identity blocks), by the rule of their shared page tables (the read
// split's write table spans pool.rows / block rows). Empty with packed pages, whose page is one run (alloc_pages).
template <class R>
inline bool host_page_regions(const R& r, std::vector<kvhost::PagedRegion>& out, std::string& err) {
    out.clear();
    if (r.page_va != 0u) return true;
    const uint32_t slice = slice_pages(r);
    for (size_t i = 0u; i < r.views.kv.size() && i < r.pool.write.size(); ++i) {
        const auto& kv = r.views.kv[i];
        if (kv.ratio == 0u || r.pool.write[i].empty()) continue;
        const uint32_t rows = R::kChat.block / kv.ratio;
        out.push_back({kv.pool_va, uint64_t(rows) * kv.kv_row * 2u, uint32_t(r.pool.write[i].size()),
                       r.pool.rows / rows,
                       r.pool.write[i]});
    }
    for (const auto& x : r.views.indexer) {
        if (x.key_source != x.layer || x.keys_va == 0u || x.ratio == 0u) continue;
        const uint32_t rows = R::kChat.block / x.ratio;
        out.push_back({x.keys_va, uint64_t(rows) * x.head_dim * 2u, x.slice_blocks, x.slice_blocks, {}});
    }
    for (const kvhost::PagedRegion& g : out) {
        if (g.slice_blocks != slice) {
            return (err = "host KV pages: a region of " + std::to_string(g.slice_blocks) + " pages a slot, the pool " +
                          std::to_string(slice), false);
        }
    }
    const std::string fault = kvhost::regions_fault(out);
    return fault.empty() || (err = "host KV pages: " + fault, false);
}

// Gives back every chunk mapped so far: the tier stays off on this rank.
template <class R>
inline void drop_host_frames(R& r) {
#if defined(__linux__)
    for (const auto& [host, va] : r.host_frames.chunks) {
        if (va != 0u) r.card.dev().unmap_host(va);
        ::munmap(host, HostFrames::kChunk);
    }
#endif
    r.host_frames.chunks.clear();
}

// `bytes` of pinned host RAM mapped on the card, whole chunks, on plain 4 KiB pages: a huge page hint would take the
// whole 2 MiB blocks a card open needs (errno 12). Touched here, on the rank's thread after every card is open, so it
// lands on the card's own NUMA node. Host memory the host cannot give turns the tier off on this rank with one line;
// the start goes on as without it (Crew::start turns it off on all ranks). False only for a page form it cannot copy.
template <class R>
inline bool map_host_frames(R& r, uint64_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (!host_page_regions(r, r.host_frames.regions, err)) return false;
    r.host_frames.frame = r.host_frames.regions.empty() ? r.page.bytes
                                                        : uint32_t(kvhost::page_bytes(r.host_frames.regions));
    if (r.host_frames.frame == 0u) return (err = "host KV: pages of 0 B", false);
#if defined(__linux__)
    r.host_frames.per_chunk = uint32_t(HostFrames::kChunk / r.host_frames.frame);
    for (uint64_t at = 0u; at + HostFrames::kChunk <= bytes; at += HostFrames::kChunk) {
        std::string why;
        void*       p = banz::core::map_host_pages(HostFrames::kChunk, 0u, banz::core::HugeHint::Never);
        const uint64_t va = p == nullptr ? 0u : r.card.dev().map_host(p, HostFrames::kChunk, &why);
        if (p != nullptr) r.host_frames.chunks.emplace_back(p, va);
        if (va != 0u) continue;
        std::fprintf(stderr,
                     "[KV_HOST] off: rank %u got no host memory for GiB %llu (%s); chats past the card pool are "
                             "read again as without the tier\n", r.rank, static_cast<unsigned long long>(at >> 30u),
                     p == nullptr ? "map failed" : why.c_str());
        drop_host_frames(r);
        return true;
    }
    std::printf("[INFO] rank %u host KV: %u pages of %u B pinned, page form %s, %zu blocks a page\n", r.rank,
                r.host_frames.count(), r.host_frames.frame, r.host_frames.regions.empty() ? "fp4" : "full",
                std::max<size_t>(1u, r.host_frames.regions.size()));
    return true;
#else
    (void)r;
    return (err = "host KV needs Linux", false);
#endif
}

// Host frames one window takes: R::kChat.window ring rows of every sink layer.
template <class R>
inline uint32_t window_frames(const R& r) {
    uint64_t bytes = 0u;
    for (const auto& kv : r.views.kv) bytes += uint64_t(R::kChat.window) * kv.kv_row * 2u;
    return uint32_t((bytes + r.host_frames.frame - 1u) / r.host_frames.frame);
}

// Row `row` of chat slot `slot` from `base` (kv.pool_va: the slot's pool rows; kv.cache_va: its ring) of sink layer
// `kv`'s pool, a slice of pool_rows / slots rows a slot.
template <class Kv>
inline uint64_t slot_row_va(const Kv& kv, uint64_t base, uint32_t slot, uint64_t row) {
    return base + (uint64_t(slot) * (kv.pool_rows / kv.slots) + row) * kv.kv_row * 2u;
}

// Ring rows [first, first + n) of `kv` for slot `slot` as pieces of job `j`, from byte `off` of its frames on.
template <class R, class Kv>
inline void ring_pieces(const R& r, const kvhost::Job& j, const Kv& kv, uint32_t first, uint32_t n,
                        uint64_t& off, std::vector<kvhost::Piece>& out) {
    const uint64_t frame = r.host_frames.frame;
    uint64_t       va    = slot_row_va(kv, kv.cache_va, j.slot, first);
    const uint64_t row   = uint64_t(kv.kv_row) * 2u;
    for (uint64_t left = n * row; left > 0u;) {
        const uint64_t take = std::min(left, frame - off % frame);
        out.push_back({va, r.host_frames.va(j.frames[size_t(off / frame)], frame) + off % frame, take});
        va += take;
        off += take;
        left -= take;
    }
}

// The compress ratios this rank's graph runs (kv sources, compressor tails, index keys): a stop distance must hold
// whole groups of each.
template <class R>
inline std::vector<uint32_t> stop_ratios(const R& r) {
    std::vector<uint32_t> out;
    for (const auto& kv : r.views.kv) out.push_back(kv.ratio);
    for (const auto& t : r.views.tails) out.push_back(t.ratio);
    for (const auto& x : r.views.indexer) out.push_back(x.ratio);
    return out;
}

// Waits until no launch on the card still reads or writes a slot: attention, the KV and index key writes, the
// compressor and the drafter's commits all run on compute0, and the copies below are synchronous or waited for.
template <class R>
inline bool stop_quiet(R& r, std::string& err) {
    auto& dev = r.card.dev();
    std::string         why;
    if (dev.wait_compute_cg(dev.compute_cg_target(), 5000.0, &why)) return true;
    return (err = "the card's launches did not finish (" + why + "); restart the runner", false);
}

// One run of window ring rows a stop keeps: its layer, card address and bytes.
struct WindowRun {
    int32_t  layer = -1;
    uint64_t va = 0u, bytes = 0u;
};

// The window ring rows of slot `slot` the stop at `end` keeps, every sink layer's in turn, in the order the stop's
// window bytes hold them (the R::kChat.window positions before `end`, position q at ring row q % ring).
template <class R>
inline std::vector<WindowRun> window_runs(const R& r, uint32_t slot, uint32_t end) {
    std::vector<WindowRun> out;
    for (const auto& kv : r.views.kv) {
        for (const prefix_stops::Run& run : prefix_stops::ring_runs(end, R::kChat.window, kv.ring)) {
            const uint64_t bytes = run.rows * (uint64_t(kv.kv_row) * 2u);  // widened before it multiplies
            out.push_back({kv.layer, slot_row_va(kv, kv.cache_va, slot, run.first), bytes});
        }
    }
    return out;
}

// The window ring rows of slot `slot` the stop at `end` keeps (window_runs): read into `bytes` (save), or written
// back from it, which must then hold exactly those rows.
template <class R>
inline bool move_window(R& r, uint32_t slot, uint32_t end, std::vector<uint8_t>& bytes, bool save,
                        std::string& err) {
    uint64_t off = 0u;
    if (save) bytes.clear();
    for (const WindowRun& w : window_runs(r, slot, end)) {
        if (save) bytes.resize(size_t(off + w.bytes));
        if (off + w.bytes > bytes.size()) return (err = "the stop's window holds fewer rows than the rings", false);
        const bool ok = save ? r.card.get(w.va, bytes.data() + off, w.bytes, err)
                             : r.card.put(w.va, bytes.data() + off, w.bytes, err);
        if (!ok) return (err = "window of layer " + std::to_string(w.layer) + ": " + err, false);
        off += w.bytes;
    }
    if (off == bytes.size()) return true;
    return (err = "the stop's window holds " + std::to_string(bytes.size()) + " B, the rings " + std::to_string(off),
            false);
}

struct StopPiece {
    uint64_t dst = 0u, src = 0u, bytes = 0u;
};

// The card copies of a stop of `o.depth` rows from slot `o.donor` into slot `o.target`: every kv source's compressed
// rows (the blocks of its write table) and every index key pool's rows, into the same rows of the target's slice.
template <class R>
inline bool stop_pieces(const R& r, const prefix_stops::Order& o, std::vector<StopPiece>& out, std::string& err) {
    for (size_t i = 0u; i < r.views.kv.size() && i < r.pool.write.size(); ++i) {
        const auto& kv = r.views.kv[i];
        if (kv.ratio == 0u) continue;
        const uint64_t block = R::kChat.block / kv.ratio, row = uint64_t(kv.kv_row) * 2u;
        const auto     runs  = prefix_stops::table_runs(r.pool.write[i], block, o.depth / kv.ratio);
        if (runs.empty()) return (err = "layer " + std::to_string(kv.layer) + " has no compressed rows to copy", false);
        for (const prefix_stops::Run& run : runs) {
            out.push_back({slot_row_va(kv, kv.pool_va, o.target, run.first),
                           slot_row_va(kv, kv.pool_va, o.donor, run.first), run.rows * row});
        }
    }
    for (const auto& x : r.views.indexer) {
        if (x.key_source != x.layer || x.keys_va == 0u) continue;
        const uint64_t slice = uint64_t(x.slice_blocks) * (R::kChat.block / x.ratio) * x.head_dim * 2u;
        const uint64_t n     = uint64_t(o.depth / x.ratio) * x.head_dim * 2u;
        if (n > slice) return (err = "index keys of layer " + std::to_string(x.layer) + " past the slot slice", false);
        out.push_back({x.keys_va + o.target * slice, x.keys_va + o.donor * slice, n});
    }
    return true;
}

// `pieces` copied on the card (D2D PDMA) by prefix_stops::copy_batched: waited for every 32, at the end and before a
// refused submit returns.
template <class R>
inline bool copy_pieces(R& r, const std::vector<StopPiece>& pieces, std::string& err) {
    auto& dev    = r.card.dev();
    const auto          submit = [&](size_t i, uint64_t& target, std::string& e) {
        const StopPiece& p = pieces[i];
        return dev.submit_pdma_async(ge::kPdmaDev2Dev, p.dst, p.src, p.bytes, &target, &e);
    };
    const auto wait = [&dev](uint64_t target, std::string& e) {
        return dev.wait_pdma_cg(ge::kPdmaDev2Dev, target, 5000.0, &e);
    };
    return prefix_stops::copy_batched(pieces.size(), submit, wait, err);
}

// Why this rank cannot run stop order `o`; empty when it can.
template <class R>
inline std::string stop_order_refusal(const R& r, const prefix_stops::Order& o) {
    const uint32_t slots = slots_of(r);
    if (o.window == nullptr || o.donor >= slots || o.target >= slots || r.rank >= o.window->ranks.size()) {
        return "the order names slots past " + std::to_string(slots) + " or has no window for this rank";
    }
    if (r.page_va != 0u || r.cfg->kv_pages != nullptr) {
        return R::kChat.dense_only;
    }
    if (o.kind == prefix_stops::Order::Kind::Copy &&
        o.donor == o.target) return "a stop copied into its own donor slot";
    return {};
}

// One stop order on this rank, the card quiet first: Save reads the reader's window to host; Copy moves the stop's
// rows card side into the target slot, waits for them and writes the window back. The target was reset as a fresh
// slot first (its compressor tails at their start: a stop holds whole groups only).
template <class R>
inline bool prefix_stop(R& r, prefix_stops::Order& o, std::string& err) {
    std::string why = stop_order_refusal(r, o);
    bool        ok  = why.empty() && stop_quiet(r, why);
    if (ok && o.kind == prefix_stops::Order::Kind::Save) {
        ok = move_window(r, o.donor, o.depth, o.window->ranks[r.rank], true, why);
    } else if (ok) {
        std::vector<StopPiece> pieces;
        ok = stop_pieces(r, o, pieces, why) && copy_pieces(r, pieces, why) &&
             move_window(r, o.target, o.depth, o.window->ranks[r.rank], false, why);
    }
    if (!ok) err = "rank " + std::to_string(r.rank) + ": prefix stop at " + std::to_string(o.depth) + ": " + why;
    return ok;
}

// The rank's card as the host tier's lanes drive it (kvhost::Lane).
template <class R>
struct HostIo {
    R& r;

    // A page may be read once nothing that writes it still runs. A card that always has work queued is waited for every
    // 32nd order, so a long prefill cannot hold back every save.
    bool idle() {
        constexpr uint32_t kPatience = 32u;
        auto& dev      = r.card.dev();
        if (dev.compute_busy() && ++r.host_misses < kPatience) return false;
        r.host_misses = 0u;
        std::string why;
        return dev.wait_compute_cg(dev.compute_cg_target(), 5000.0, &why);
    }
    void pieces(const kvhost::Job& j, std::vector<kvhost::Piece>& out) const {
        const uint64_t frame = r.host_frames.frame;
        if (j.end == 0u && !r.host_frames.regions.empty()) {
            return kvhost::page_pieces(r.host_frames.regions, j.page, r.host_frames.va(j.frames.front(), frame), out);
        }
        if (j.end == 0u) {
            out.push_back({r.page_va + uint64_t(j.page) * frame, r.host_frames.va(j.frames.front(), frame), frame});
            return;
        }
        uint64_t off = 0u;
        for (const auto& kv : r.views.kv) {
            const uint32_t first = (j.end - R::kChat.window) % kv.ring,
                head = std::min(R::kChat.window, kv.ring - first);
            ring_pieces(r, j, kv, first, head, off, out);
            ring_pieces(r, j, kv, 0u, R::kChat.window - head, off, out);  // the rest where the ring wraps
        }
    }
    bool submit(kvhost::Dir d, const kvhost::Piece& p, uint64_t& target, std::string& err) {
        const bool save = d == kvhost::kSpill;
        return r.card.dev().submit_pdma_async(stream(d), save ? p.host_va : p.card_va, save ? p.card_va : p.host_va,
                                              p.bytes, &target, &err);
    }
    bool reached(kvhost::Dir d, uint64_t target) { return r.card.dev().pdma_cg_reached(stream(d), target); }
    bool wait(kvhost::Dir d, uint64_t target, std::string& err) {
        return r.card.dev().wait_pdma_cg(stream(d), target, 5000.0, &err);
    }
    static ge::SchedPdmaDir stream(kvhost::Dir d) {
        return d == kvhost::kSpill ? ge::kPdmaDev2Host : ge::kPdmaHost2Dev;
    }
};

}  // namespace banz::core::session
