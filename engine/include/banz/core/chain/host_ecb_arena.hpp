// Core step chain: the Host-ECB arena. Chain images of a step live in PCIe mapped host memory (`host_shared` SCAL
// slabs) so a patch is a host write; on the host (tests, dry runs) the slabs are CPU memory at synthetic addresses.
// Slices are 256 B aligned, first fit over the slabs, a new slab when none has room, up to a byte cap; with the chain
// pool budget set, each new slab is placed through it. Header only.
#pragma once

#include "banz/core/chain/chain_math.hpp"
#include "banz/core/chain_pool_budget.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace banz::core {

struct HostEcbSlice {
    uint8_t* host_ptr  = nullptr;
    uint64_t dev_va    = 0ULL;
    uint32_t core_addr = 0u;
    uint32_t bytes     = 0u;
    bool     valid() const noexcept { return host_ptr != nullptr && dev_va != 0ULL && bytes > 0u; }
};

class HostEcbArena {
public:
    HostEcbArena() = default;
    ~HostEcbArena() { reset(); }

    HostEcbArena(const HostEcbArena&)            = delete;
    HostEcbArena& operator=(const HostEcbArena&) = delete;

    // Allocates an offline CPU-backed multi-slab arena (for unit tests and dry-run plan verification).
    bool init_cpu(size_t initial_bytes, uint64_t synth_dev_va = 0x0000100080000000ULL,
                  uint32_t synth_core_addr = 0x50000000u, size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
        use_scal_        = false;
        slab_bytes_      = std::max<size_t>(4u * 1024u * 1024u,
                                            static_cast<size_t>(chain_align_up(initial_bytes, ::ge::kEcbChunkBytes)));
        max_bytes_       = std::max<size_t>(slab_bytes_, max_bytes);
        next_synth_dev_  = synth_dev_va;
        next_synth_core_ = synth_core_addr;
        return first_slab(nullptr);
    }

    // Allocates real PCIe-mapped `host_shared` SCAL slabs on demand from an open `DirectScalCard` handle.
    bool init_scal(void* scal_handle, size_t initial_bytes, std::string* err = nullptr,
                   size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
#if defined(__linux__)
        if (scal_handle == nullptr) {
            if (err != nullptr) *err = "HostEcbArena::init_scal called with null scal_handle";
            return false;
        }
        using GetPoolFn  = int (*)(void*, const char*, void**);
        using AllocBufFn = int (*)(void*, uint64_t, void**);
        using FreeBufFn  = int (*)(void*);
        struct ScalBufInfo {
            void*    pool;
            uint32_t core_address;
            void*    host_address;
            uint64_t device_address;
        };
        using BufInfoFn = int (*)(void*, ScalBufInfo*);

        void* dl = ::dlopen("libscal.so", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == nullptr) dl = ::dlopen("libscal.so", RTLD_LAZY);
        if (dl == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: libscal.so not loaded";
            return false;
        }
        auto fn_pool  = reinterpret_cast<GetPoolFn>(::dlsym(dl, "scal_get_pool_handle_by_name"));
        auto fn_alloc = reinterpret_cast<AllocBufFn>(::dlsym(dl, "scal_allocate_buffer"));
        auto fn_free  = reinterpret_cast<FreeBufFn>(::dlsym(dl, "scal_free_buffer"));
        auto fn_info  = reinterpret_cast<BufInfoFn>(::dlsym(dl, "scal_buffer_get_info"));
        if (!fn_pool || !fn_alloc || !fn_free || !fn_info) {
            if (err != nullptr) *err = "HostEcbArena: missing SCAL pool/buffer symbols";
            return false;
        }
        void* pool = nullptr;
        if (fn_pool(scal_handle, "host_shared", &pool) != 0 || pool == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: host_shared pool lookup failed";
            return false;
        }
        use_scal_      = true;
        scal_pool_     = pool;
        scal_alloc_fn_ = reinterpret_cast<void*>(fn_alloc);
        scal_free_fn_  = reinterpret_cast<void*>(fn_free);
        scal_info_fn_  = reinterpret_cast<void*>(fn_info);
        slab_bytes_    = std::max<size_t>(4u * 1024u * 1024u,
                                          static_cast<size_t>(chain_align_up(initial_bytes, 4096ULL)));
        max_bytes_     = std::max<size_t>(slab_bytes_, max_bytes);
        return first_slab(err);
#else
        (void)scal_handle;
        (void)initial_bytes;
        (void)max_bytes;
        if (err != nullptr) *err = "HostEcbArena::init_scal is Linux-only";
        return false;
#endif
    }

    HostEcbSlice alloc(size_t bytes) noexcept {
        if (bytes == 0u || slab_bytes_ == 0u) return {};
        const size_t aligned = static_cast<size_t>(chain_align_up(bytes, ::ge::kEcbChunkBytes));
        // Best-fit reuse from individually released slices before bumping or allocating new slabs.
        size_t best_idx = free_slices_.size();
        for (size_t i = 0u; i < free_slices_.size(); ++i) {
            const HostEcbSlice& fs = free_slices_[i];
            if (fs.bytes >= aligned && (best_idx == free_slices_.size() || fs.bytes < free_slices_[best_idx].bytes)) {
                best_idx = i;
            }
        }
        if (best_idx < free_slices_.size()) {
            HostEcbSlice& fs = free_slices_[best_idx];
            HostEcbSlice  s{};
            s.host_ptr  = fs.host_ptr;
            s.dev_va    = fs.dev_va;
            s.core_addr = fs.core_addr;
            s.bytes     = static_cast<uint32_t>(aligned);
            if (fs.bytes == aligned) {
                free_slices_.erase(free_slices_.begin() + static_cast<std::ptrdiff_t>(best_idx));
            } else {
                fs.host_ptr += aligned;
                fs.dev_va += aligned;
                fs.core_addr += static_cast<uint32_t>(aligned);
                fs.bytes -= static_cast<uint32_t>(aligned);
            }
            total_used_ += aligned;
            return s;
        }
        Slab* target = nullptr;
        for (auto& sl : slabs_) {
            if (sl.cursor + aligned <= sl.cap) {
                target = &sl;
                break;
            }
        }
        if (target == nullptr) {
            const size_t next_sz = std::max<size_t>(slab_bytes_, static_cast<size_t>(chain_align_up(aligned, 4096ULL)));
            if (!add_slab(next_sz, nullptr)) return {};
            target = &slabs_.back();
        }
        if (target->cursor + aligned > target->cap) return {};
        HostEcbSlice s{};
        s.host_ptr  = target->host_base + target->cursor;
        s.dev_va    = target->dev_base + target->cursor;
        s.core_addr = target->core_base + static_cast<uint32_t>(target->cursor);
        s.bytes     = static_cast<uint32_t>(aligned);
        target->cursor += aligned;
        total_used_ += aligned;
        return s;
    }

    // Returns one slice to the sorted coalescing free list (only when no launch reads it).
    void release(const HostEcbSlice& s) noexcept {
        if (!s.valid()) return;
        total_used_ = (s.bytes <= total_used_) ? (total_used_ - s.bytes) : 0u;
        auto pos    = std::lower_bound(free_slices_.begin(), free_slices_.end(), s.dev_va,
                                       [](const HostEcbSlice& a, uint64_t va) { return a.dev_va < va; });
        pos         = free_slices_.insert(pos, s);
        // Merge with previous neighbor if contiguous.
        if (pos != free_slices_.begin()) {
            auto prev = std::prev(pos);
            if (prev->host_ptr + prev->bytes == pos->host_ptr && prev->dev_va + prev->bytes == pos->dev_va &&
                prev->core_addr + prev->bytes == pos->core_addr) {
                prev->bytes += pos->bytes;
                pos = free_slices_.erase(pos);
                --pos;
            }
        }
        // Merge with next neighbor if contiguous.
        auto next = std::next(pos);
        if (next != free_slices_.end() && pos->host_ptr + pos->bytes == next->host_ptr &&
            pos->dev_va + pos->bytes == next->dev_va && pos->core_addr + pos->bytes == next->core_addr) {
            pos->bytes += next->bytes;
            free_slices_.erase(next);
        }
    }

    void rewind_slabs() noexcept {
        for (auto& sl : slabs_) sl.cursor = 0u;
        free_slices_.clear();
        total_used_ = 0u;
    }

    // Gives every slab back to the pool; the arena stays open and the next alloc takes new ones. Only when no launch
    // reads a slice of it any more.
    void give_back() noexcept {
#if defined(__linux__)
        if (scal_free_fn_ != nullptr) {
            using FreeBufFn = int (*)(void*);
            auto fn_free = reinterpret_cast<FreeBufFn>(scal_free_fn_);
            for (auto& sl : slabs_) {
                if (sl.scal_buf != nullptr) fn_free(sl.scal_buf);
            }
        }
#endif
        slabs_.clear();
        free_slices_.clear();
        total_used_ = 0u;
        total_cap_  = 0u;
    }

    void reset() noexcept {
        give_back();
        use_scal_        = false;
        scal_pool_       = nullptr;
        scal_alloc_fn_   = nullptr;
        scal_free_fn_    = nullptr;
        scal_info_fn_    = nullptr;
        slab_bytes_      = 0u;
        max_bytes_       = 0u;
        next_synth_dev_  = 0ULL;
        next_synth_core_ = 0u;
    }

    size_t used_bytes() const noexcept { return total_used_; }
    size_t capacity_bytes() const noexcept { return total_cap_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t slab_count() const noexcept { return slabs_.size(); }

    // The card's chain pool budget (BANZ_CHAIN_POOL_BUDGET=1, else nullptr): each new host_shared slab is placed
    // through it, so slabs count in the same byte bound as the chain images and a full pool is a refusal, not a
    // crash. Set before init; kept across reset and init.
    void set_budget(ChainPoolBudget* budget) noexcept { budget_ = budget; }
    // Host tests: the room a CPU arena's pool has (true: a slab of `bytes` fits and is taken). Kept across reset.
    void set_cpu_room(std::function<bool(size_t bytes)> room) { cpu_room_ = std::move(room); }
    // Why the last slab was refused (empty when none was).
    const std::string& last_refusal() const noexcept { return last_refusal_; }

    bool overlaps_dev_va(uint64_t va, uint64_t bytes) const noexcept {
        if (va == 0ULL || bytes == 0ULL) return false;
        const uint64_t end = (va <= std::numeric_limits<uint64_t>::max() - bytes)
                                 ? (va + bytes)
                                 : std::numeric_limits<uint64_t>::max();
        for (const Slab& sl : slabs_) {
            if (sl.dev_base == 0ULL || sl.cap == 0u) continue;
            const uint64_t sl_end = sl.dev_base + static_cast<uint64_t>(sl.cap);
            if (va < sl_end && sl.dev_base < end) return true;
        }
        return false;
    }

private:
    struct Slab {
        void*                scal_buf  = nullptr;
        std::vector<uint8_t> cpu_buf;
        uint8_t*             host_base = nullptr;
        uint64_t             dev_base  = 0ULL;
        uint32_t             core_base = 0u;
        size_t               cap       = 0u;
        size_t               cursor    = 0u;
    };

    // An arena without its first slab is closed: it gives nothing.
    bool first_slab(std::string* err) noexcept {
        if (add_slab(slab_bytes_, err)) return true;
        slab_bytes_ = 0u;
        return false;
    }

    bool add_slab(size_t bytes, std::string* err) noexcept {
        const size_t sz = static_cast<size_t>(chain_align_up(bytes, 4096ULL));
        if (sz == 0u || total_cap_ + sz > max_bytes_) {
            if (err != nullptr) *err = "HostEcbArena: max capacity exceeded";
            return false;
        }
        Slab sl{};
        const std::function<bool()> take = [&] { return use_scal_ ? scal_slab(sz, sl, err) : cpu_slab(sz, sl); };
        const bool ok = budget_ != nullptr ? budget_->place(sz, take) : take();
        if (!ok) return refuse_slab(sz, err);
        total_cap_ += sz;
        slabs_.push_back(std::move(sl));
        if (use_scal_ && budget_ != nullptr) {  // silent with BANZ_CHAIN_POOL_BUDGET off
            std::fprintf(stderr, "[INFO] HostEcbArena: host_shared slab %zu of %zu MiB taken, %zu MiB in all\n",
                         slabs_.size(), sz >> 20u, total_cap_ >> 20u);
        }
        return true;
    }

    // A slab the pool did not give: the reason, kept and handed back (with the budget: the pool was full after it
    // freed every idle chain it could).
    bool refuse_slab(size_t sz, std::string* err) {
        const std::string what = budget_ != nullptr
                                     ? "HostEcbArena: host_shared full under the chain pool budget (" +
                                           budget_->label() + ")"
                                     : std::string("HostEcbArena: host_shared slab allocation failed");
        last_refusal_ = what + ": a slab of " + std::to_string(sz >> 20u) + " MiB refused, the arena holds " +
                        std::to_string(total_cap_ >> 20u) + " MiB in " + std::to_string(slabs_.size()) + " slabs";
        if (err != nullptr) *err = last_refusal_;
        return false;
    }

    bool scal_slab(size_t sz, Slab& sl, std::string* err) noexcept {
#if defined(__linux__)
        using AllocBufFn = int (*)(void*, uint64_t, void**);
        struct ScalBufInfo {
            void*    pool;
            uint32_t core_address;
            void*    host_address;
            uint64_t device_address;
        };
        using BufInfoFn = int (*)(void*, ScalBufInfo*);
        using FreeBufFn = int (*)(void*);
        if (!scal_pool_ || !scal_alloc_fn_ || !scal_free_fn_ || !scal_info_fn_) return false;
        auto fn_alloc = reinterpret_cast<AllocBufFn>(scal_alloc_fn_);
        auto fn_info  = reinterpret_cast<BufInfoFn>(scal_info_fn_);
        auto fn_free  = reinterpret_cast<FreeBufFn>(scal_free_fn_);
        void* buf = nullptr;
        if (fn_alloc(scal_pool_, sz, &buf) != 0 || buf == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: host_shared slab allocation failed";
            return false;
        }
        ScalBufInfo info{};
        if (fn_info(buf, &info) != 0 || info.host_address == nullptr || info.device_address == 0ULL) {
            fn_free(buf);
            if (err != nullptr) *err = "HostEcbArena: scal_buffer_get_info failed";
            return false;
        }
        sl.scal_buf  = buf;
        sl.host_base = static_cast<uint8_t*>(info.host_address);
        sl.dev_base  = info.device_address;
        sl.core_base = info.core_address;
        sl.cap       = sz;
        return true;
#else
        (void)sz;
        (void)sl;
        (void)err;
        return false;
#endif
    }

    bool cpu_slab(size_t sz, Slab& sl) noexcept {
        if (cpu_room_ && !cpu_room_(sz)) return false;
        try {
            sl.cpu_buf.assign(sz, 0u);
        } catch (...) {
            return false;
        }
        sl.host_base = sl.cpu_buf.data();
        sl.dev_base  = next_synth_dev_;
        sl.core_base = next_synth_core_;
        sl.cap       = sz;
        next_synth_dev_ += sz;
        next_synth_core_ += static_cast<uint32_t>(sz);
        return true;
    }

    std::vector<Slab>         slabs_;
    std::vector<HostEcbSlice> free_slices_;
    ChainPoolBudget*   budget_ = nullptr;
    std::function<bool(size_t)>      cpu_room_;
    std::string                      last_refusal_;
    bool              use_scal_        = false;
    void*             scal_pool_       = nullptr;
    void*             scal_alloc_fn_   = nullptr;
    void*             scal_free_fn_    = nullptr;
    void*             scal_info_fn_    = nullptr;
    size_t            slab_bytes_      = 0u;
    size_t            max_bytes_       = 0u;
    size_t            total_used_      = 0u;
    size_t            total_cap_       = 0u;
    uint64_t          next_synth_dev_  = 0ULL;
    uint32_t          next_synth_core_ = 0u;
};

}  // namespace banz::core
