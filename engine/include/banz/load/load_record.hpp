// Host record of a weight load: a LoadPort (banz/load/pack_load.hpp) with no card behind it.
//
// The loader's allocations get fixed fake addresses (allocation i at kBase + i * kStride) and every card write is cut on
// a 1 MiB grid of its allocation and kept as (allocation, offset, length, CRC32 of the bytes); the addresses the loader
// binds are kept by name. The record lists the written ranges merged per grid cell, so two loads that write the same
// bytes to the same places and bind the same addresses give the same record however they cut their writes.
#pragma once

#include "banz/bnzw_loader.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/load/pack_load.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace banz::load {

class LoadRecorder {
public:
    static constexpr uint64_t kBase         = 0x100000000000ull;
    static constexpr uint64_t kStride       = 0x1000000000ull; // 64 GiB between allocations
    static constexpr uint64_t kCell         = 1ull << 20;
    static constexpr uint64_t kStagingBytes = 4ull << 20;

    LoadRecorder() : staging_{std::vector<uint8_t>(kStagingBytes), std::vector<uint8_t>(kStagingBytes)} {}

    ge::HbmAlloc alloc(uint64_t bytes) {
        ge::HbmAlloc a;
        a.dev_va = kBase + allocs_.size() * kStride;
        a.bytes  = bytes;
        allocs_.push_back(bytes);
        return a;
    }

    void release(ge::HbmAlloc& a) {
        lines_.push_back("freed " + where(a.dev_va));
        a = ge::HbmAlloc{};
    }

    // The recording card as a weight load sees it: every copy is done when it is started.
    LoadPort port() {
        LoadPort p;
        p.alloc      = [this](uint64_t bytes, std::string*) { return alloc(bytes); };
        p.release    = [this](ge::HbmAlloc& a) { release(a); };
        p.slots.host = [this](int s) { return staging(s); };
        p.slots.fire = [this](int s, uint64_t va, uint64_t bytes) { return put(va, staging(s), bytes); };
        p.slots.wait = [](int) { return true; };
        return p;
    }

    uint8_t* staging(int slot) { return staging_[static_cast<size_t>(slot & 1)].data(); }

    // One card write of `bytes` bytes at `va`. False (and noted) for a write outside every allocation.
    bool put(uint64_t va, const void* src, uint64_t bytes) {
        uint32_t idx = 0u;
        uint64_t off = 0u;
        if (!locate(va, bytes, idx, off)) {
            lines_.push_back("stray write " + hex(va) + " " + std::to_string(bytes));
            return false;
        }
        const auto* p = static_cast<const uint8_t*>(src);
        for (uint64_t done = 0u; done < bytes;) {
            const uint64_t at = off + done;
            const uint64_t n  = std::min(bytes - done, (at / kCell + 1u) * kCell - at);
            pieces_.push_back({idx, at, n, ge::bnzw_crc32_update(0u, p + done, static_cast<size_t>(n))});
            done += n;
        }
        ++writes_;
        return true;
    }

    void bind(const std::string& name, uint64_t va) { lines_.push_back("bind " + name + " " + where(va)); }
    void note(const std::string& name, const std::string& value) { lines_.push_back("note " + name + " " + value); }

    // The record, `model` in its first line: allocations, merged writes, binds and notes, totals. False with the cause when the file cannot be written.
    bool write(const std::string& path, const char* model, bool load_ok, std::string* err) const {
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (f == nullptr) {
            if (err != nullptr) *err = "cannot write " + path;
            return false;
        }
        std::fprintf(f, "# %s load record v1, load %s\n", model, load_ok ? "ok" : "FAILED");
        for (size_t i = 0; i < allocs_.size(); ++i) std::fprintf(f, "alloc a%zu %" PRIu64 "\n", i, allocs_[i]);
        const Merged m = merged();
        for (const Piece& p : m.pieces) {
            std::fprintf(f, "w a%u+0x%" PRIx64 " %" PRIu64 " %08x\n", p.alloc, p.off, p.bytes, p.crc);
        }
        for (const std::string& l : lines_) std::fprintf(f, "%s\n", l.c_str());
        std::fprintf(f, "total bytes %" PRIu64 " overlaps %" PRIu64 "\n", m.bytes, m.overlaps);
        if (std::fclose(f) == 0) return true;
        if (err != nullptr) *err = "cannot close " + path;
        return false;
    }

    // Card writes made, however cut (a load time figure, not part of the record).
    uint64_t writes() const noexcept { return writes_; }

private:
    struct Piece {
        uint32_t alloc = 0u;
        uint64_t off = 0u, bytes = 0u;
        uint32_t crc = 0u;
    };
    struct Merged {
        std::vector<Piece> pieces;
        uint64_t           bytes = 0u, overlaps = 0u;
    };

    bool locate(uint64_t va, uint64_t bytes, uint32_t& idx, uint64_t& off) const {
        if (va < kBase) return false;
        const uint64_t i = (va - kBase) / kStride;
        off              = (va - kBase) % kStride;
        idx              = static_cast<uint32_t>(i);
        return i < allocs_.size() && off <= allocs_[i] && bytes <= allocs_[i] - off;
    }

    // Pieces sorted by place; a piece that continues the one before inside the same grid cell joins it.
    Merged merged() const {
        std::vector<Piece> s = pieces_;
        std::stable_sort(s.begin(), s.end(), [](const Piece& a, const Piece& b) {
            return a.alloc != b.alloc ? a.alloc < b.alloc : a.off < b.off;
        });
        Merged m;
        for (const Piece& p : s) {
            m.bytes += p.bytes;
            Piece* last = m.pieces.empty() ? nullptr : &m.pieces.back();
            const bool same = last != nullptr && last->alloc == p.alloc;
            if (same && p.off < last->off + last->bytes) ++m.overlaps;
            if (same && p.off == last->off + last->bytes && p.off / kCell == last->off / kCell) {
                last->crc = ge::bnzw_crc32_combine(last->crc, p.crc, p.bytes);
                last->bytes += p.bytes;
            } else {
                m.pieces.push_back(p);
            }
        }
        return m;
    }

    static std::string hex(uint64_t v) {
        char b[24];
        std::snprintf(b, sizeof b, "0x%" PRIx64, v);
        return b;
    }

    // "a<i>+0x<offset>" inside an allocation, "0" for none, the raw address otherwise.
    std::string where(uint64_t va) const {
        if (va == 0u) return "0";
        uint32_t idx = 0u;
        uint64_t off = 0u;
        if (!locate(va, 0u, idx, off)) return "raw " + hex(va);
        return "a" + std::to_string(idx) + "+" + hex(off);
    }

    std::vector<std::vector<uint8_t>> staging_;
    std::vector<uint64_t>             allocs_;
    std::vector<Piece>                pieces_;
    std::vector<std::string>          lines_;
    uint64_t                          writes_ = 0u;
};

} // namespace banz::load
