// Weight upload streaming: spans through rotating DMA staging slots, one CRC32 pass per byte (combined into
// each pack tensor and each span), device read-back, device views, and op_weight_vas.
#include "banz/load/weight_upload.hpp"
#include "banz/core/staged_copy.hpp"

#include "banz/core/file_reads.hpp"
#include "banz/layer_graph.hpp"
#include "weight_upload_detail.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <unistd.h>

namespace banz::weights {
namespace {

using detail::crc_update;
using detail::fail;
using detail::hex32;

using Clock = std::chrono::steady_clock;
double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// Where one upload's time went (BANZ_CORE_UPLOAD_TIMES=1 prints it): waits for a staging slot's earlier copy, file
// reads (page cache or disk), CRC passes, copy submits; the rest of the wall is the final drain and the views.
struct UploadTimes {
    double slot_wait_s = 0.0;
    double read_s      = 0.0;
    double crc_s       = 0.0;
    double submit_s    = 0.0;
};

bool upload_times_on() {
    const char* raw = std::getenv("BANZ_CORE_UPLOAD_TIMES");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

class PackFile {
public:
    explicit PackFile(const std::string& path) : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ >= 0) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    ~PackFile() {
        if (fd_ >= 0) ::close(fd_);
    }
    PackFile(const PackFile&)            = delete;
    PackFile& operator=(const PackFile&) = delete;

    bool ok() const { return fd_ >= 0; }
    bool read_at(uint8_t* dst, uint64_t n, uint64_t off) const {
        while (n > 0u) {
            const ssize_t r = ::pread(fd_, dst, n, static_cast<off_t>(off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            dst += r;
            n -= static_cast<uint64_t>(r);
            off += static_cast<uint64_t>(r);
        }
        return true;
    }

private:
    int fd_ = -1;
};

// Walks the CRC-carrying (pack) tensors in region order. Each streamed chunk is cut into segments (gaps and
// tensor parts); every segment is CRC'd once and combined into its tensor and its span. Without a read-back the span
// CRC32 is never used, so only the bytes of CRC-carrying tensors are CRC'd.
// One segment's CRC worked out ahead (on a read thread), keyed by its place so feed() takes it only where it matches.
struct SegCrc {
    uint64_t pos = 0u;
    uint64_t len = 0u;
    uint32_t crc = 0u;
};

class CrcWalk {
public:
    CrcWalk(const PlacementPlan& plan, bool span_crc) : span_crc_(span_crc) {
        for (const auto& t : plan.tensors) {
            if (t.has_crc32) t_.push_back(&t);
            if (t.has_crc32 && t.bytes > 0u) {
                filled_.push_back(&t);
                ends_.push_back(t.hbm_offset + t.bytes);
            }
        }
    }

    // The segment CRCs feed() computes for [off, off + n), found without the walk's state (any thread may run it).
    // A segment it cuts differently from feed() is only computed again there, never taken wrong.
    void piece_crcs(uint64_t off, const uint8_t* data, uint64_t n, std::vector<SegCrc>& out) const {
        out.clear();
        for (uint64_t pos = off; pos < off + n;) {
            const auto             it  = std::upper_bound(ends_.begin(), ends_.end(), pos);
            const TensorPlacement* t   = it == ends_.end() ? nullptr : filled_[size_t(it - ends_.begin())];
            const bool             in  = t != nullptr && t->hbm_offset <= pos;
            const uint64_t         lim = t == nullptr ? off + n : (in ? t->hbm_offset + t->bytes : t->hbm_offset);
            if (lim <= pos) return;
            const uint64_t len = std::min(lim, off + n) - pos;
            if (in || span_crc_) out.push_back(SegCrc{pos, len, crc_update(0u, data + (pos - off), len)});
            pos += len;
        }
    }

    bool feed(uint64_t off, const uint8_t* data, uint64_t n, uint32_t& span_crc, std::string* err,
              const std::vector<SegCrc>* ahead = nullptr) {
        size_t next = 0u;
        for (uint64_t pos = off; pos < off + n;) {
            if (!settle_empty(err)) return false;
            const TensorPlacement* t   = k_ < t_.size() ? t_[k_] : nullptr;
            const bool             in  = t != nullptr && t->hbm_offset <= pos;
            const uint64_t         lim = t == nullptr ? off + n : (in ? t->hbm_offset + t->bytes : t->hbm_offset);
            if (lim <= pos) return fail(err, "tensor " + t->name + " was skipped by the upload spans");
            const uint64_t         len = std::min(lim, off + n) - pos;
            const bool have = ahead != nullptr && next < ahead->size() && (*ahead)[next].pos == pos &&
                              (*ahead)[next].len == len;
            if ((in || span_crc_) && !have && data == nullptr) {
                return fail(err, "no CRC worked out ahead for region bytes " + std::to_string(pos) + " to " +
                                     std::to_string(pos + len) + " (read thread and walk cut the chunk differently)");
            }
            uint32_t c = 0u;
            if (in || span_crc_) c = have ? (*ahead)[next++].crc : crc_update(0u, data + (pos - off), len);
            if (span_crc_) span_crc = ge::bnzw_crc32_combine(span_crc, c, len);
            pos += len;
            if (in && !add_to_tensor(c, len, err)) return false;
        }
        return true;
    }

    bool all_done(std::string* err) {
        if (!settle_empty(err)) return false;
        return k_ == t_.size() || fail(err, "tensor " + t_[k_]->name + " was not fully streamed (plan and spans disagree)");
    }
    uint32_t verified() const { return verified_; }

private:
    bool add_to_tensor(uint32_t c, uint64_t len, std::string* err) {
        crc_ = ge::bnzw_crc32_combine(crc_, c, len);
        seen_ += len;
        return seen_ < t_[k_]->bytes || finish(err);
    }
    bool settle_empty(std::string* err) {
        while (k_ < t_.size() && t_[k_]->bytes == 0u) {
            if (!finish(err)) return false;
        }
        return true;
    }
    bool finish(std::string* err) {
        const TensorPlacement& t = *t_[k_];
        if (crc_ != t.crc32) {
            return fail(err, "CRC32 mismatch in " + t.name + " (TOC " + hex32(t.crc32) + ", file bytes " + hex32(crc_) +
                                 "): the pack file is damaged; recopy or repack it");
        }
        ++verified_;
        ++k_;
        crc_  = 0u;
        seen_ = 0u;
        return true;
    }

    std::vector<const TensorPlacement*> t_;
    std::vector<const TensorPlacement*> filled_; // CRC-carrying tensors with bytes, region order
    std::vector<uint64_t>               ends_;   // their end offsets (ascending)
    bool                                span_crc_ = true;
    size_t                              k_        = 0u;
    uint32_t                            crc_      = 0u;
    uint64_t                            seen_     = 0u;
    uint32_t                            verified_ = 0u;
};

std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    return buf;
}

class Streamer {
public:
    Streamer(const PlacementPlan& plan, const DmaOps& dma, UploadReport& rep, const SpanFill& fill, bool verify_read_back)
        : plan_(plan), dma_(dma), rep_(rep), fill_(fill), pending_(dma.slots), span_crc_(plan.spans.size(), 0u),
          crc_(plan, verify_read_back), slots_(slot_hooks()) {}

    // On failure the copies already submitted may still be in flight: upload_rank settles them before it frees.
    bool run(bool verify_read_back, std::string* err) {
        if (reads_ahead()) {
            if (!stream_ahead(err)) return false;
        } else {
            for (size_t s = 0; s < plan_.spans.size(); ++s) {
                if (!stream_span(s, err)) return false;
            }
        }
        if (!drain(err) || !crc_.all_done(err)) return false;
        rep_.crc_verified = crc_.verified();
        for (size_t s = 0; verify_read_back && s < plan_.spans.size(); ++s) {
            if (!read_back_span(s, err)) return false;
        }
        return true;
    }

    // True once no submitted copy can still read a staging slot or write the region: every one confirmed by a
    // wait, or aborted. A wait that already timed out is not retried (on a card the timeout poisons the stream).
    bool settle(std::string* why) {
        const std::optional<uint64_t> last = last_pending();
        if (!last) return true;
        const bool done = (!stalled_ && dma_.wait(*last, why)) || dma_.abort(*last, why);
        if (done) clear_pending();
        return done;
    }

    uint64_t last_ticket() const { return last_pending().value_or(0u); }
    const UploadTimes& times() const { return times_; }
    const core::FileReadCounts& read_counts() const { return read_counts_; }
    uint64_t pieces() const { return pieces_; }
    uint64_t cached_pieces() const { return cached_pieces_; }
    // BANZ_CORE_UPLOAD_READS=1 and the stream reads files itself (a SpanFill keeps its own path) over 2+ slots.
    bool reads_ahead() const { return core::upload_reads_on() && !fill_ && dma_.slots >= 2u; }

    void publish_views() {
        rep_.weights.rank       = plan_.rank;
        rep_.weights.world_size = plan_.world_size;
        rep_.weights.by_name.reserve(plan_.tensors.size());
        for (const auto& t : plan_.tensors) {
            ge::BnzwTensorView v;
            v.addr   = rep_.region_va + t.hbm_offset;
            v.nbytes = t.bytes;
            v.dtype  = t.dtype;
            v.shape  = t.shape;
            rep_.weights.by_name.emplace(t.name, std::move(v));
        }
    }

private:
    std::optional<uint64_t> last_pending() const {
        std::optional<uint64_t> last;
        for (const auto& p : pending_) {
            if (p && (!last || *p > *last)) last = p;
        }
        return last;
    }

    void clear_pending() {
        for (auto& p : pending_) p.reset();
    }

    // Waits for every copy up to `ticket`; a failed wait marks the stream stalled (its copies stay pending).
    bool wait_for(uint64_t ticket, std::string* err) {
        if (dma_.wait(ticket, err)) return true;
        stalled_ = true;
        return false;
    }

    bool free_slot(uint32_t slot, std::string* err) {
        if (!pending_[slot]) return true;
        const Clock::time_point t_wait = Clock::now();
        const bool              done   = wait_for(*pending_[slot], err);
        times_.slot_wait_s += secs_since(t_wait);
        if (!done) return false;
        pending_[slot].reset();
        return true;
    }

    bool drain(std::string* err) {
        const std::optional<uint64_t> last = last_pending();
        if (last && !wait_for(*last, err)) return false;
        clear_pending();
        return true;
    }

    // The core slot rotation (banz/core/staged_copy.hpp) over this stream's DMA hooks: a slot is free once its last
    // ticket is waited for, a send submits the copy and keeps its ticket pending.
    banz::core::StagedCopyHooks slot_hooks() {
        banz::core::StagedCopyHooks h;
        h.host  = [this](int s) { return dma_.staging(static_cast<uint32_t>(s)); };
        h.wait  = [this](int s) { return free_slot(static_cast<uint32_t>(s), err_); };
        h.fire  = [this](int s, uint64_t dst_va, uint64_t bytes) {
            return submit(static_cast<uint32_t>(s), dst_va, bytes, err_);
        };
        h.slots = static_cast<int>(dma_.slots);
        return h;
    }

    // One copy started from `slot`, its ticket kept pending, the chunk counted.
    bool submit(uint32_t slot, uint64_t dst_va, uint64_t bytes, std::string* err) {
        uint64_t                tick  = 0u;
        const Clock::time_point t_sub = Clock::now();
        if (!dma_.submit_h2d(slot, dst_va, bytes, tick, err)) return false;
        times_.submit_s += secs_since(t_sub);
        pending_[slot] = tick;
        ++rep_.chunks;
        rep_.bytes_copied += bytes;
        return true;
    }

    bool slot_held(uint32_t slot, std::string* err) {
        return fail(err, "staging slot " + std::to_string(slot) + " is held by an unconfirmed DMA of an earlier "
                         "upload; close and reopen the card (or let that DMA complete) before uploading again");
    }

    // The current slot's staging buffer filled with the next n file bytes; nullptr (err set) when it cannot be.
    uint8_t* stage(const PackFile* f, const UploadSpan& sp, uint64_t done, uint64_t n, std::string* err) {
        uint8_t* buf = slots_.acquire();
        if (!slots_.waited()) return nullptr;
        const Clock::time_point t_read = Clock::now();
        uint8_t*                got    = fill_stage(f, sp, done, n, buf, err);
        times_.read_s += secs_since(t_read);
        return got;
    }

    uint8_t* fill_stage(const PackFile* f, const UploadSpan& sp, uint64_t done, uint64_t n, uint8_t* buf,
                        std::string* err) {
        if (buf == nullptr) {
            (void)slot_held(static_cast<uint32_t>(slots_.slot()), err);
            return nullptr;
        }
        if (fill_) return fill_(sp, done, n, buf, err) ? buf : nullptr;
        if (!f->read_at(buf, n, sp.file_offset + done)) {
            (void)fail(err, "short read of " + sp.file + " at byte " + std::to_string(sp.file_offset + done));
            return nullptr;
        }
        return buf;
    }

    bool stream_span(size_t s, std::string* err) {
        const UploadSpan& sp = plan_.spans[s];
        std::optional<PackFile> f;
        if (!fill_) {
            f.emplace(sp.file);
            if (!f->ok()) return fail(err, "cannot open " + sp.file);
        }
        err_ = err;
        for (uint64_t done = 0u; done < sp.bytes;) {
            const uint64_t n   = std::min(dma_.chunk_bytes, sp.bytes - done);
            uint8_t*       buf = stage(f ? &*f : nullptr, sp, done, n, err);
            if (buf == nullptr || !feed_chunk(s, done, n, buf, err)) return false;
            if (!slots_.send(rep_.region_va + sp.hbm_offset + done, n)) return false;
            done += n;
        }
        return true;
    }

    // One staged chunk CRC'd into its tensors and span.
    bool feed_chunk(size_t s, uint64_t done, uint64_t n, const uint8_t* buf, std::string* err) {
        const Clock::time_point t_crc = Clock::now();
        const bool              ok    = crc_.feed(plan_.spans[s].hbm_offset + done, buf, n, span_crc_[s], err);
        times_.crc_s += secs_since(t_crc);
        return ok;
    }

    // BANZ_CORE_UPLOAD_READS=1. The chunks ("pieces") of every span are read on FileReads threads straight into the
    // staging slots, slots - 1 ahead of the copy, and each is CRC'd on its read thread. A slot is handed to a read only
    // after the copy that last read it is confirmed. A span's first piece is cut short so that it ends at a 4 KiB file
    // offset (every later piece can then be read past the page cache).
    // Order: the pieces in the page cache and the ones on disk are taken interleaved by bytes, so the disk stays busy
    // while cached pieces are copied beside it (in region order every rank read its uncached head first, all at once,
    // and the cached tails after, with the disk idle). The CRC walk then runs once in region order over the CRCs made
    // ahead: the same tensor and span CRCs as without the switch, the same bytes at the same region places.
    struct Piece {
        size_t              span   = 0u;
        uint64_t            done   = 0u;
        uint64_t            n      = 0u;
        int                 file   = -1;
        bool                cached = false; // at least half in the page cache when planned
        uint64_t            ticket = 0u;
        std::vector<SegCrc> seg; // its segment CRCs, made on the read thread
    };

    bool plan_pieces(core::FileReads& reads, std::vector<Piece>& out, std::string* err) {
        const uint64_t a   = core::FileReads::kAlign;
        const bool     cut = dma_.chunk_bytes % a == 0u;
        for (size_t s = 0; s < plan_.spans.size(); ++s) {
            const UploadSpan& sp = plan_.spans[s];
            const int         id = reads.open(sp.file, err);
            if (id < 0) return false;
            for (uint64_t done = 0u; done < sp.bytes;) {
                const uint64_t head   = done == 0u && cut ? (sp.file_offset % a) : 0u;
                const uint64_t n      = std::min(dma_.chunk_bytes - head, sp.bytes - done);
                const bool     cached = reads.mostly_resident(id, sp.file_offset + done, n);
                out.push_back(Piece{s, done, n, id, cached, 0u, {}});
                done += n;
            }
        }
        return true;
    }

    // Piece indexes, cached and uncached interleaved so each side has moved the same share of its bytes; each side
    // keeps region order.
    static std::vector<size_t> mixed_order(const std::vector<Piece>& ps) {
        std::vector<size_t> side[2];
        uint64_t            total[2] = {0u, 0u};
        for (size_t i = 0; i < ps.size(); ++i) {
            side[ps[i].cached ? 1 : 0].push_back(i);
            total[ps[i].cached ? 1 : 0] += ps[i].n;
        }
        std::vector<size_t> order;
        order.reserve(ps.size());
        size_t      at[2]   = {0u, 0u};
        uint64_t    took[2] = {0u, 0u};
        while (order.size() < ps.size()) {
            const bool cold_left = at[0] < side[0].size();
            const bool warm_left = at[1] < side[1].size();
            // took[0] / total[0] <= took[1] / total[1], in integers (both totals are nonzero when both sides are left)
            const int  pick = !warm_left || (cold_left && took[0] * total[1] <= took[1] * total[0]) ? 0 : 1;
            const size_t i  = side[pick][at[pick]++];
            took[pick] += ps[i].n;
            order.push_back(i);
        }
        return order;
    }

    // The piece at position j of the order read into slot j % slots once that slot's last copy is confirmed.
    bool post_piece(core::FileReads& reads, Piece& p, size_t j, std::string* err) {
        const uint32_t slot = static_cast<uint32_t>(j % dma_.slots);
        if (!free_slot(slot, err)) return false;
        uint8_t* buf = dma_.staging(slot);
        if (buf == nullptr) return slot_held(slot, err);
        const uint64_t at = plan_.spans[p.span].hbm_offset + p.done;
        p.ticket          = reads.post(p.file, plan_.spans[p.span].file_offset + p.done, p.n, buf, dma_.chunk_bytes,
                                       [this, &p, at](const uint8_t* bytes, uint64_t n, std::string*) {
                                  crc_.piece_crcs(at, bytes, n, p.seg);
                                  return true;
                              });
        return true;
    }

    // Needs two slots or more: with slots - 1 reads ahead, position k + slots - 1 takes the slot of position k - 1,
    // never the one position k still sits in.
    bool stream_ahead(std::string* err) {
        const uint32_t     depth = dma_.slots - 1u;
        std::vector<Piece> ps;           // declared first: it outlives the reads, whose CRC steps write into it
        core::FileReads    reads(depth); // its destructor waits for every read still writing a slot or a piece
        if (!plan_pieces(reads, ps, err)) return false;
        const std::vector<size_t> order  = mixed_order(ps);
        size_t                    posted = 0u;
        bool                      ok     = true;
        for (; ok && posted < order.size() && posted < depth; ++posted) {
            ok = post_piece(reads, ps[order[posted]], posted, err);
        }
        for (size_t k = 0; ok && k < order.size(); ++k) {
            const Piece&            p      = ps[order[k]];
            const Clock::time_point t_read = Clock::now();
            ok = reads.wait(p.ticket, err);
            times_.read_s += secs_since(t_read);
            if (ok && posted < order.size()) {
                ok = post_piece(reads, ps[order[posted]], posted, err);
                ++posted;
            }
            ok = ok && submit(static_cast<uint32_t>(k % dma_.slots), rep_.region_va + plan_.spans[p.span].hbm_offset + p.done,
                              p.n, err);
        }
        reads.wait_all();
        read_counts_ = reads.counts();
        pieces_ = ps.size();
        for (const Piece& p : ps) cached_pieces_ += p.cached ? 1u : 0u;
        return ok && walk_ahead(ps, err);
    }

    // The CRC walk in region order over the CRCs made on the read threads (no bytes needed).
    bool walk_ahead(const std::vector<Piece>& ps, std::string* err) {
        const Clock::time_point t_crc = Clock::now();
        for (const Piece& p : ps) {
            if (!crc_.feed(plan_.spans[p.span].hbm_offset + p.done, nullptr, p.n, span_crc_[p.span], err, &p.seg)) {
                return false;
            }
        }
        times_.crc_s += secs_since(t_crc);
        return true;
    }

    bool read_back_span(size_t s, std::string* err) {
        const UploadSpan&    sp = plan_.spans[s];
        std::vector<uint8_t> buf(static_cast<size_t>(std::min(dma_.chunk_bytes, sp.bytes)));
        uint32_t             c = 0u;
        for (uint64_t done = 0u; done < sp.bytes;) {
            const uint64_t n = std::min(dma_.chunk_bytes, sp.bytes - done);
            if (!dma_.read_back(rep_.region_va + sp.hbm_offset + done, buf.data(), n, err)) return false;
            c = crc_update(c, buf.data(), n);
            done += n;
        }
        if (c != span_crc_[s]) {
            return fail(err, "read-back CRC32 mismatch in span " + std::to_string(s) + " of " + sp.file + " (file " +
                                 hex32(span_crc_[s]) + ", device " + hex32(c) + "): DMA or HBM fault; reload this rank");
        }
        ++rep_.read_back_verified;
        return true;
    }

    const PlacementPlan&                 plan_;
    const DmaOps&                        dma_;
    UploadReport&                        rep_;
    const SpanFill&                      fill_;
    std::vector<std::optional<uint64_t>> pending_;
    std::vector<uint32_t>                span_crc_;
    CrcWalk                              crc_;
    bool                                 stalled_ = false; // a wait failed: its copies may still be in flight
    std::string*                         err_     = nullptr; // where the slot hooks report (the running span's)
    banz::core::StagedCopy               slots_;
    UploadTimes                          times_;
    core::FileReadCounts                 read_counts_;
    uint64_t                             pieces_        = 0u; // pieces of a read ahead upload
    uint64_t                             cached_pieces_ = 0u; // of them planned as page cache reads
};

bool dma_ready(const DmaOps& d, std::string* err) {
    const bool hooks = d.alloc && d.release && d.staging && d.submit_h2d && d.wait && d.read_back && d.abort &&
                       d.release_after;
    if (!hooks) {
        return fail(err, "DmaOps is missing a hook (alloc, release, staging, submit_h2d, wait, read_back, abort, "
                         "release_after)");
    }
    if (d.slots == 0u || d.chunk_bytes == 0u) return fail(err, "DmaOps needs at least one staging slot and a chunk size");
    return true;
}

// A failed upload frees its region only once no copy can still write it. Otherwise the backend holds the region
// (and the staging buffers stay unavailable) until the copies are confirmed or aborted; the report names it.
bool release_failed(Streamer& st, const DmaOps& dma, UploadReport& out, std::string* err) {
    std::string why;
    if (st.settle(&why)) {
        dma.release(out.region_va);
    } else {
        dma.release_after(out.region_va, st.last_ticket());
        out.held_va = out.region_va;
        if (err != nullptr) {
            *err += "; region " + hex64(out.region_va) + " and the staging buffers stay held until DMA ticket " +
                    std::to_string(st.last_ticket()) + " is confirmed or aborted (" + why + ")";
        }
    }
    out.region_va = 0u;
    return false;
}

} // namespace

bool upload_rank(const PlacementPlan& plan, const DmaOps& dma, bool verify_read_back, UploadReport& out,
                 std::string* err, const SpanFill& fill) {
    out = UploadReport{};
    if (!plan.fits) return fail(err, "refused before allocating: " + format_budget(plan));
    if (!dma_ready(dma, err) || !validate_plan(plan, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (!dma.alloc(plan.weights_bytes, out.region_va, err)) return false;
    Streamer st(plan, dma, out, fill, verify_read_back);
    if (!st.run(verify_read_back, err)) return release_failed(st, dma, out, err);
    st.publish_views();
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (upload_times_on()) {
        const UploadTimes& t = st.times();
        std::fprintf(stderr,
                     "[UPLOAD_TIMES] rank %u: %.2f GiB in %.2f s (slot wait %.2f s, read %.2f s, crc %.2f s, submit "
                     "%.2f s), %llu chunks of %.1f MiB, %u slots (BANZ_CORE_UPLOAD_TIMES=1)\n",
                     plan.rank, double(out.bytes_copied) / double(1ull << 30), out.seconds, t.slot_wait_s, t.read_s,
                     t.crc_s, t.submit_s, static_cast<unsigned long long>(out.chunks),
                     double(dma.chunk_bytes) / double(1ull << 20), dma.slots);
    }
    if (st.reads_ahead()) {
        const core::FileReadCounts& r = st.read_counts();
        std::fprintf(stderr,
                     "[UPLOAD_READS] rank %u: %u reads in flight, %.2f GiB direct past the page cache, %.2f GiB "
                     "buffered, %llu reads, %llu of %llu pieces planned from the page cache and mixed in, %.2f s "
                     "(BANZ_CORE_UPLOAD_READS=1)\n",
                     plan.rank, dma.slots - 1u, double(r.direct_bytes) / double(1ull << 30),
                     double(r.cached_bytes) / double(1ull << 30), static_cast<unsigned long long>(r.reads),
                     static_cast<unsigned long long>(st.cached_pieces()), static_cast<unsigned long long>(st.pieces()),
                     out.seconds);
    }
    return true;
}

std::unordered_map<std::string, uint64_t> op_weight_vas(const ge::WeightBindingTable& table) {
    std::unordered_map<std::string, uint64_t> out;
    const auto key = [](const ge::WeightSlotBinding& b) {
        return (b.layer_id >= 0 ? "L" + std::to_string(b.layer_id) + "." : std::string()) + b.op_name;
    };
    for (const auto& b : table.bindings) {
        if (b.slot_role == "weight" && b.view.valid()) out[key(b)] = b.view.addr;
    }
    for (const auto& b : table.bindings) {
        if (b.view.valid()) out.emplace(key(b), b.view.addr);
    }
    return out;
}

} // namespace banz::weights
