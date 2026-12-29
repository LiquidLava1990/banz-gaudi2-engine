// Copying a planned card image to card memory (banz/load/execute_image.hpp).
#include "banz/load/execute_image.hpp"

#include "job_pool.hpp"
#include "read_window.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

namespace banz::load {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "execute image: " + why;
    return false;
}

bool made_region(const Region& r) { return r.kind != RegionKind::Stored; }

// Fills the chunks of one made region from its blocks: gaps zero, blocks as produce_block (or the model's `computed`)
// makes them. Blocks inside a chunk and single-range Copy blocks are made on the pool; Computed blocks are made on the
// calling thread in ascending range order (their producer may keep state); an Interleave cut between two rows is made in
// its parts; any other transformed block cut by a chunk edge is made once, in a scratch buffer the next chunk reads its
// other part from.
class RegionFill {
public:
    RegionFill(const ImagePlan& plan, uint32_t region, const PackBytes& files, const ComputedFn& computed, JobPool& pool,
               bool computed_any_order = false)
        : files_(files), computed_(computed), pool_(pool), computed_any_order_(computed_any_order) {
        for (const Block& b : plan.blocks) {
            if (b.region == region) order_.push_back(&b);
        }
        std::sort(order_.begin(), order_.end(), [](const Block* a, const Block* b) { return a->offset < b->offset; });
    }

    bool operator()(const weights::UploadSpan& span, uint64_t done, uint64_t n, uint8_t* dst, std::string* err) {
        const auto     t0 = std::chrono::steady_clock::now();
        const uint64_t lo = span.hbm_offset + done, hi = lo + n;
        pieces_.clear();
        auto it = first_at(lo);
        uint64_t zero_from = lo; // the gaps between blocks are zeroed, the block bytes are written once
        for (; it != order_.end() && (*it)->offset < hi; ++it) {
            if ((*it)->offset > zero_from) std::memset(dst + (zero_from - lo), 0, static_cast<size_t>((*it)->offset - zero_from));
            zero_from = std::max(zero_from, std::min(hi, (*it)->offset + (*it)->bytes));
            if (!collect(**it, lo, hi, dst, err)) return false;
        }
        if (hi > zero_from) std::memset(dst + (zero_from - lo), 0, static_cast<size_t>(hi - zero_from));
        const bool ok = run_pieces(err);
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    double seconds() const noexcept { return seconds_; }

    // The pack ranges bytes [lo, hi) of the region are made from (Computed blocks read the mapped file).
    std::vector<Source> sources(uint64_t lo, uint64_t hi) const {
        std::vector<Source> out;
        for (auto it = first_at(lo); it != order_.end() && (*it)->offset < hi; ++it) {
            const Block&   b    = **it;
            const uint64_t from = std::max(lo, b.offset) - b.offset, to = std::min(hi, b.offset + b.bytes) - b.offset;
            if (b.op == Op::Computed) continue;
            if (b.op == Op::Copy && b.srcs.size() == 1u) {
                out.push_back({b.srcs[0].file, b.srcs[0].offset + from, to - from});
            } else if (on_row_edges(b, from, to)) {
                const uint64_t row = uint64_t(b.w0) + b.w1, r0 = from / row, n = to / row - r0;
                out.push_back({b.srcs[0].file, b.srcs[0].offset + r0 * b.w0, n * b.w0});
                out.push_back({b.srcs[1].file, b.srcs[1].offset + r0 * b.w1, n * b.w1});
            } else {
                out.insert(out.end(), b.srcs.begin(), b.srcs.end());
            }
        }
        return out;
    }

    // The byte ranges of the region a stream writes: the whole region, or without the gaps every row of touching blocks.
    std::vector<std::pair<uint64_t, uint64_t>> runs(bool with_gaps) const {
        std::vector<std::pair<uint64_t, uint64_t>> out;
        for (const Block* b : order_) {
            const uint64_t end = b->offset + b->bytes;
            if (out.empty()) out.push_back({with_gaps ? 0u : b->offset, end});
            else if (with_gaps || out.back().second == b->offset) out.back().second = end;
            else out.push_back({b->offset, end});
        }
        return out;
    }

private:
    // The part of block `b` that lands in a chunk: where it starts in the block, where it ends, and where it goes.
    struct Piece {
        const Block* b;
        uint64_t     from, to;
        uint8_t*     out;
    };

    // The first block that ends behind `lo`.
    std::vector<const Block*>::const_iterator first_at(uint64_t lo) const {
        auto it = std::upper_bound(order_.begin(), order_.end(), lo, [](uint64_t v, const Block* b) { return v < b->offset; });
        if (it != order_.begin() && (*(it - 1))->offset + (*(it - 1))->bytes > lo) --it;
        return it;
    }

    // Computed and cut blocks are made at once; the rest are queued for the pool.
    bool collect(const Block& b, uint64_t lo, uint64_t hi, uint8_t* dst, std::string* err) {
        const uint64_t from = std::max(lo, b.offset), to = std::min(hi, b.offset + b.bytes);
        uint8_t*       out  = dst + (from - lo);
        if (b.op == Op::Computed && !computed_any_order_) return computed_(b, from - b.offset, to - from, out, err);
        const bool whole = from == b.offset && to == b.offset + b.bytes;
        if (whole || b.op == Op::Computed || (b.op == Op::Copy && b.srcs.size() == 1u) || on_row_edges(b, from - b.offset, to - b.offset)) {
            queue(b, from - b.offset, to - b.offset, out);
            return true;
        }
        if (scratch_of_ != &b) { // made once; the chunk after this one takes its other part from the same buffer
            scratch_.resize(static_cast<size_t>(b.bytes));
            if (!produce_block(files_, b, scratch_.data(), err)) return false;
            scratch_of_ = &b;
        }
        std::memcpy(out, scratch_.data() + (from - b.offset), static_cast<size_t>(to - from));
        return true;
    }

    // True when bytes [from, to) of `b` are whole output rows of an Interleave.
    static bool on_row_edges(const Block& b, uint64_t from, uint64_t to) {
        const uint64_t row = uint64_t(b.w0) + b.w1;
        return b.op == Op::Interleave && row != 0u && from % row == 0u && to % row == 0u;
    }

    // A large single-range Copy or Interleave part goes to the pool in parts of about kGrain bytes (an Interleave cut on
    // row edges), so every thread of the pool works on a chunk of a few large blocks; the rest is one piece.
    void queue(const Block& b, uint64_t from, uint64_t to, uint8_t* out) {
        constexpr uint64_t kGrain = 256u << 10;
        const bool copy  = b.op == Op::Computed || (b.op == Op::Copy && b.srcs.size() == 1u);
        const bool inter = on_row_edges(b, from, to);
        if (to - from <= kGrain || !(copy || inter)) {
            pieces_.push_back({&b, from, to, out});
            return;
        }
        const uint64_t step = copy ? kGrain : std::max<uint64_t>(1u, kGrain / (uint64_t(b.w0) + b.w1)) * (uint64_t(b.w0) + b.w1);
        for (uint64_t at = from; at < to; at += step) pieces_.push_back({&b, at, std::min(to, at + step), out + (at - from)});
    }

    bool make_piece(const Piece& p, std::string* err) const {
        const Block& b = *p.b;
        if (b.op == Op::Computed) return computed_(b, p.from, p.to - p.from, p.out, err);
        if (p.from == 0u && p.to == b.bytes) return produce_block(files_, b, p.out, err);
        if (b.op == Op::Interleave) {
            const uint64_t row = uint64_t(b.w0) + b.w1;
            return produce_interleave_rows(files_, b, static_cast<uint32_t>(p.from / row), static_cast<uint32_t>(p.to / row), p.out, err);
        }
        const uint8_t* src = files_.at(b.srcs[0].file, b.srcs[0].offset + p.from, p.to - p.from);
        if (src == nullptr) return fail(err, "block " + b.name + " reads outside its pack file");
        std::memcpy(p.out, src, static_cast<size_t>(p.to - p.from));
        return true;
    }

    bool run_pieces(std::string* err) {
        std::atomic<bool> bad{false};
        std::mutex        m;
        std::string       first;
        pool_.run(pieces_.size(), [&](size_t i) {
            std::string why;
            if (bad.load() || make_piece(pieces_[i], &why)) return;
            std::lock_guard<std::mutex> lock(m);
            if (!bad.exchange(true)) first = why;
        });
        if (bad.load() && err != nullptr) *err = first;
        return !bad.load();
    }

    const PackBytes&          files_;
    const ComputedFn&         computed_;
    JobPool&                  pool_;
    bool                      computed_any_order_ = false;
    std::vector<const Block*> order_;
    std::vector<Piece>        pieces_;
    std::vector<uint8_t>      scratch_;
    const Block*              scratch_of_ = nullptr;
    double                    seconds_    = 0.0;
};

// The upload plan of a made region: one span over the whole region, one tensor per block carrying its planned CRC32
// (from `hashes` when given) so the streaming pass checks every byte it copies.
weights::PlacementPlan made_placement(const ImagePlan& plan, uint32_t region, const ImageHashes* hashes, bool check_crc) {
    const Region&          r = plan.regions[region];
    weights::PlacementPlan p;
    p.pack_file      = "image:" + r.name;
    p.rank           = plan.rank;
    p.weights_bytes  = r.bytes;
    p.peak_hbm_bytes = r.bytes;
    p.budget_bytes   = plan.capacity_bytes;
    p.fits           = true;
    p.spans.push_back({"", 0u, r.bytes, 0u});
    for (size_t i = 0; i < plan.blocks.size(); ++i) {
        const Block& b = plan.blocks[i];
        if (b.region != region) continue;
        weights::TensorPlacement t;
        t.name       = b.name;
        t.hbm_offset = b.offset;
        t.bytes      = b.bytes;
        t.has_crc32  = check_crc && b.has_crc;
        t.crc32      = b.crc;
        if (check_crc && hashes != nullptr && i < hashes->known.size() && hashes->known[i] != 0u) {
            t.has_crc32 = true;
            t.crc32     = hashes->crc[i];
        }
        p.tensors.push_back(std::move(t));
    }
    std::sort(p.tensors.begin(), p.tensors.end(), [](const auto& a, const auto& b) { return a.hbm_offset < b.hbm_offset; });
    return p;
}

// A Computed block with no producer is known before the first byte moves.
bool producers_present(const ImagePlan& plan, const ExecOptions& opt, std::string* err) {
    if (opt.computed) return true;
    for (const Block& b : plan.blocks) {
        if (b.op == Op::Computed && made_region(plan.regions[b.region])) {
            return fail(err, "block " + b.name + " is made by the model (" + b.recipe + ") and ExecOptions::computed is empty; "
                                 "nothing was copied");
        }
    }
    return true;
}

bool upload_region(const ImagePlan& plan, uint32_t region, const PackFiles& files, const ExecOptions& opt, JobPool& pool,
                   weights::UploadReport& rep, double& produce_seconds, std::string* err) {
    if (!made_region(plan.regions[region])) {
        weights::PlacementPlan stored = plan.placements[region];
        if (!opt.check_crc) {
            for (weights::TensorPlacement& t : stored.tensors) t.has_crc32 = false;
        }
        return weights::upload_rank(stored, opt.dma, opt.verify_read_back, rep, err);
    }
    RegionFill fill(plan, region, files, opt.computed, pool);
    const bool ok = weights::upload_rank(made_placement(plan, region, opt.hashes, opt.check_crc), opt.dma, opt.verify_read_back, rep, err, std::ref(fill));
    produce_seconds += fill.seconds();
    return ok;
}

} // namespace

bool execute_image(const ImagePlan& plan, const PackFiles& files, const ExecOptions& opt, ExecReport& out, std::string* err) {
    out = ExecReport{};
    if (plan.placements.size() != plan.regions.size()) return fail(err, "the plan's placements do not match its regions");
    if (!producers_present(plan, opt, err) || !files.unchanged(err)) return false;
    JobPool pool(opt.threads);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < plan.regions.size(); ++i) {
        weights::UploadReport rep;
        std::string           why;
        if (!files.unchanged(&why) || !upload_region(plan, i, files, opt, pool, rep, out.produce_seconds, &why)) {
            release_image(opt.dma, out);
            return fail(err, "region " + plan.regions[i].name + ": " + why);
        }
        out.region_va.push_back(rep.region_va);
        out.bytes_copied += rep.bytes_copied;
        out.crc_verified += rep.crc_verified;
        out.uploads.push_back(std::move(rep));
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

uint64_t block_address(const ExecReport& rep, const Block& b) { return rep.region_va.at(b.region) + b.offset; }

void release_image(const weights::DmaOps& dma, ExecReport& rep) {
    for (uint64_t& va : rep.region_va) {
        if (va != 0u && dma.release) dma.release(va);
        va = 0u;
    }
}

uint32_t region_index(const ImagePlan& plan, const std::string& name) {
    for (uint32_t i = 0; i < plan.regions.size(); ++i) {
        if (plan.regions[i].name == name) return i;
    }
    return static_cast<uint32_t>(plan.regions.size());
}

uint64_t region_end(const ImagePlan& plan, uint32_t region) {
    uint64_t end = 0u;
    for (const Block& b : plan.blocks) {
        if (b.region == region) end = std::max(end, b.offset + b.bytes);
    }
    return end;
}

bool block_offset(const ImagePlan& plan, uint32_t region, const std::string& name, uint64_t& offset) {
    for (const Block& b : plan.blocks) {
        if (b.region != region || b.name != name) continue;
        offset = b.offset;
        return true;
    }
    return false;
}

namespace {

struct ChunkRange {
    uint64_t at = 0u, bytes = 0u;
};

std::vector<ChunkRange> chunks_of(const RegionFill& fill, const StreamOptions& opt) {
    std::vector<ChunkRange> out;
    for (const auto& [from, to] : fill.runs(opt.zero_gaps)) {
        for (uint64_t at = from; at < to; at += opt.chunk_bytes) out.push_back({at, std::min(opt.chunk_bytes, to - at)});
    }
    return out;
}

// Keeps the window full: the reads of the chunks behind chunk `i`, then chunk `i` itself ready to be made.
bool advance(ReadWindow& window, const RegionFill& fill, const std::vector<ChunkRange>& chunks, size_t i, std::string* err) {
    for (size_t next = i + window.waiting(); next < chunks.size() && window.waiting() <= ReadWindow::kChunks; ++next) {
        if (!window.post(fill.sources(chunks[next].at, chunks[next].at + chunks[next].bytes), err)) return false;
    }
    return window.take(err);
}

void say_reads(const std::string& region, const ReadWindow& window) {
    const core::FileReadCounts c = window.counts();
    std::fprintf(stderr, "[UPLOAD_READS] region %s: %llu reads ahead, %.2f GB past the page cache\n", region.c_str(),
                 static_cast<unsigned long long>(c.reads), static_cast<double>(c.direct_bytes) / 1e9);
}

} // namespace

bool stream_region(const ImagePlan& plan, uint32_t region, const PackFiles& files, const StreamOptions& opt,
                   core::StagedCopy& stage, uint64_t dst_va, std::string* err) {
    if (region >= plan.regions.size() || !made_region(plan.regions[region])) {
        return fail(err, "region " + std::to_string(region) + " is not a made region of the plan; stored regions stream through upload_rank");
    }
    const std::string& name = plan.regions[region].name;
    if (opt.chunk_bytes == 0u) return fail(err, "region " + name + ": a chunk of 0 bytes");
    if (!files.unchanged(err)) return false;
    std::unique_ptr<ReadWindow> window;
    if (core::upload_reads_on()) window = std::make_unique<ReadWindow>(files, plan.files);
    const PackBytes&              bytes = window ? static_cast<const PackBytes&>(*window) : files;
    JobPool                       pool(opt.threads, opt.worker_start);
    RegionFill                    fill(plan, region, bytes, opt.computed, pool, opt.computed_any_order);
    const std::vector<ChunkRange> chunks = chunks_of(fill, opt);
    for (size_t i = 0u; i < chunks.size(); ++i) {
        const ChunkRange& c     = chunks[i];
        const std::string where = "region " + name + " byte " + std::to_string(c.at) + ": ";
        std::string       why;
        if (window && !advance(*window, fill, chunks, i, &why)) return fail(err, where + why);
        uint8_t* buf = stage.acquire();
        if (buf == nullptr) return fail(err, where + (stage.waited() ? "the staging slot has no buffer" : "the wait for a staging slot failed"));
        if (!fill(weights::UploadSpan{}, c.at, c.bytes, buf, err)) return false;
        if (!stage.send(dst_va + c.at, c.bytes)) return fail(err, where + "the copy did not start");
    }
    if (window) say_reads(name, *window);
    return true;
}

} // namespace banz::load
