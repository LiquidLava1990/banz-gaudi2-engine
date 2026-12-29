// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core KV page pool (`engine/include/banz/core/kv_page_pool.hpp`, moved from `tools/banz_unified_kv_pool.hpp`).
//
// Namespace `banz::kvpool`: one shared pool of KV page frames for every chat slot of any model.
//   1. Uniform 4 KiB aligned page frames indexed by a flat device ready page table `[max_slots, max_pages_per_slot]`
//      (`int32_t`, `-1` = unmapped), backed by an O(1) 4 level 64 ary low first bitmap allocator (keeps high frames
//      free for contiguous tail borrowing).
//   2. Copy on write shared prefix frames with reference counting, reverse owner tracking, trailing partial page copy
//      on write and token rollback (`rollback_slot`) for rejected drafts.
//   3. High frame tail borrowing (`borrow_tail_contiguous` / `return_tail_contiguous`): a contiguous range of idle
//      high frames lent out as a transient workspace, with fail closed evacuation of occupied frames.
//   4. Host RAM slab spill (`HostSlabTracker`, 2.25 MiB slabs returned to the OS when empty).
//
// The slot layer every model uses on top of it (extents with the cut floor, lent read copies, checkpoint reserve, step
// drain, sizing from the card layout) is `banz/core/kv_slot_pool.hpp`.
//
// Opt-in environment controls (fail closed defaults):
//   - BANZ_UNIFIED_KV_POOL        : master toggle (default "0"; "1" enables).
//   - BANZ_UNIFIED_KV_TAIL_BORROW : high frame tail borrowing (default "0"; "1" enables when the pool is on).

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::kvpool {

// ============================================================================
// 1. Constants, alignment and environment controls
// ============================================================================

inline constexpr uint64_t kHbmPageAlignBytes       = 4096ULL;
inline constexpr uint64_t kDefaultPageBytes        = 544ULL * 1024ULL;          // 544 KiB uniform frame
inline constexpr uint32_t kDefaultPageTokens       = 64u;                       // Default tokens per page
inline constexpr uint64_t kDefaultHostSlabBytes    = 2359296ULL;                // 2.25 MiB OS-reclaimable slab
inline constexpr uint32_t kMaxSupportedFrames      = 16777216u;                 // 64^4 frames in 4-level bitmap
inline constexpr int32_t  kInvalidFrame            = -1;                        // Unmapped / non-resident HBM page
inline constexpr uint64_t kInvalidLeaseId          = 0ULL;

inline constexpr const char* kEnvUnifiedKvPool       = "BANZ_UNIFIED_KV_POOL";
inline constexpr const char* kEnvUnifiedKvTailBorrow = "BANZ_UNIFIED_KV_TAIL_BORROW";

// Writes `msg` to `err` when given; always false, so a check can `return fail(err, "...")`.
inline bool fail(std::string* err, const char* msg) {
    if (err != nullptr) {
        *err = msg;
    }
    return false;
}

inline constexpr uint64_t align_up_bytes(uint64_t value, uint64_t align) noexcept {
    return (align == 0ULL) ? value : ((value + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr uint32_t pages_for_tokens(uint32_t tokens, uint32_t page_tokens) noexcept {
    if (tokens == 0u || page_tokens == 0u) {
        return 0u;
    }
    const uint64_t num = static_cast<uint64_t>(tokens) + static_cast<uint64_t>(page_tokens) - 1ULL;
    return static_cast<uint32_t>(num / static_cast<uint64_t>(page_tokens));
}

inline constexpr uint32_t frames_for_bytes(uint64_t bytes, uint64_t page_bytes) noexcept {
    if (bytes == 0ULL || page_bytes == 0ULL) {
        return 0u;
    }
    const uint64_t q = bytes / page_bytes;
    const uint64_t r = bytes % page_bytes;
    const uint64_t total = q + (r != 0ULL ? 1ULL : 0ULL);
    if (total > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(total);
}

struct UnifiedKvPoolEnvConfig {
    bool        enabled             = false;
    bool        tail_borrow_enabled = false;
    bool        valid               = true;
    std::string error;

    // Effective tail-borrow gate: fail-closed unless master pool toggle is also enabled.
    bool effective_tail_borrow() const noexcept {
        return valid && enabled && tail_borrow_enabled;
    }

    static bool parse_strict_bool_env(const char* name, const char* raw, bool& out, std::string& err) {
        if (raw == nullptr || raw[0] == '\0') {
            out = false;
            return true;
        }
        if (std::strcmp(raw, "0") == 0) {
            out = false;
            return true;
        }
        if (std::strcmp(raw, "1") == 0) {
            out = true;
            return true;
        }
        out = false;
        err = std::string(name) + "=" + raw + " is invalid (expected '0' or '1'; failing closed)";
        return false;
    }

    static UnifiedKvPoolEnvConfig from_values(const char* pool_raw, const char* tail_raw) {
        UnifiedKvPoolEnvConfig cfg{};
        std::string err1;
        std::string err2;
        const bool ok1 = parse_strict_bool_env(kEnvUnifiedKvPool, pool_raw, cfg.enabled, err1);
        const bool ok2 = parse_strict_bool_env(kEnvUnifiedKvTailBorrow, tail_raw, cfg.tail_borrow_enabled, err2);
        if (!ok1 || !ok2) {
            cfg.valid               = false;
            cfg.enabled             = false;
            cfg.tail_borrow_enabled = false;
            cfg.error               = !ok1 ? err1 : err2;
            if (!ok1 && !ok2) {
                cfg.error += "; " + err2;
            }
        }
        return cfg;
    }

    static UnifiedKvPoolEnvConfig from_env() {
        return from_values(std::getenv(kEnvUnifiedKvPool), std::getenv(kEnvUnifiedKvTailBorrow));
    }
};

// ============================================================================
// 2. O(1) 4-level 64-ary low-first free frame bitmap
// ============================================================================
// Tracks free frames in `[0, capacity)` with 1 = free, 0 = occupied/borrowed, up to 64^4 frames:
//   - alloc_lowest(): 4 x std::countr_zero + upward clear propagation.
//   - mark_free(f) / mark_used(f): 1 bit op + up to 3 parent updates.
//   - is_free(f): 1 bit test.

class LowFirstFrameBitmap {
public:
    LowFirstFrameBitmap() = default;

    bool init(uint32_t capacity) {
        if (capacity == 0u || capacity > kMaxSupportedFrames) {
            reset();
            return false;
        }
        capacity_   = capacity;
        free_count_ = capacity;

        const uint32_t l0_words = (capacity + 63u) / 64u;
        l0_.assign(l0_words, ~0ULL);
        const uint32_t rem0 = capacity & 63u;
        if (rem0 != 0u) {
            l0_.back() = (1ULL << rem0) - 1ULL;
        }
        summarize(l0_, l1_);
        summarize(l1_, l2_);
        l3_ = 0ULL;
        for (size_t i = 0u; i < l2_.size(); ++i) {
            if (l2_[i] != 0ULL) {
                l3_ |= (1ULL << (i & 63u));
            }
        }
        return true;
    }

    void reset() noexcept {
        capacity_   = 0u;
        free_count_ = 0u;
        l3_         = 0ULL;
        l0_.clear();
        l1_.clear();
        l2_.clear();
    }

    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t free_count() const noexcept { return free_count_; }

    bool is_free(uint32_t frame) const noexcept {
        if (frame >= capacity_) {
            return false;
        }
        return ((l0_[frame >> 6u] >> (frame & 63u)) & 1ULL) != 0ULL;
    }

    // Returns exact lowest free frame ID in O(1), or kInvalidFrame if none.
    int32_t peek_lowest() const noexcept {
        if (l3_ == 0ULL) {
            return kInvalidFrame;
        }
        const uint32_t i2  = static_cast<uint32_t>(std::countr_zero(l3_));
        const uint32_t i1  = (i2 << 6u) | static_cast<uint32_t>(std::countr_zero(l2_[i2]));
        const uint32_t i0  = (i1 << 6u) | static_cast<uint32_t>(std::countr_zero(l1_[i1]));
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(l0_[i0]));
        const uint32_t f   = (i0 << 6u) | bit;
        return (f < capacity_) ? static_cast<int32_t>(f) : kInvalidFrame;
    }

    // Allocates and returns exact lowest free frame ID in O(1), or kInvalidFrame if empty.
    int32_t alloc_lowest() noexcept {
        const int32_t f = peek_lowest();
        if (f < 0) {
            return kInvalidFrame;
        }
        mark_used(static_cast<uint32_t>(f));
        return f;
    }

    bool mark_used(uint32_t frame) noexcept {
        if (frame >= capacity_) {
            return false;
        }
        const uint32_t i0   = frame >> 6u;
        const uint64_t mask = 1ULL << (frame & 63u);
        if ((l0_[i0] & mask) == 0ULL) {
            return false;
        }
        l0_[i0] &= ~mask;
        --free_count_;
        if (l0_[i0] == 0ULL) {
            const uint32_t i1 = i0 >> 6u;
            l1_[i1] &= ~(1ULL << (i0 & 63u));
            if (l1_[i1] == 0ULL) {
                const uint32_t i2 = i1 >> 6u;
                l2_[i2] &= ~(1ULL << (i1 & 63u));
                if (l2_[i2] == 0ULL) {
                    l3_ &= ~(1ULL << (i2 & 63u));
                }
            }
        }
        return true;
    }

    bool mark_free(uint32_t frame) noexcept {
        if (frame >= capacity_) {
            return false;
        }
        const uint32_t i0   = frame >> 6u;
        const uint64_t mask = 1ULL << (frame & 63u);
        if ((l0_[i0] & mask) != 0ULL) {
            return false;
        }
        const bool was_zero0 = (l0_[i0] == 0ULL);
        l0_[i0] |= mask;
        ++free_count_;
        if (was_zero0) {
            const uint32_t i1    = i0 >> 6u;
            const bool was_zero1 = (l1_[i1] == 0ULL);
            l1_[i1] |= (1ULL << (i0 & 63u));
            if (was_zero1) {
                const uint32_t i2    = i1 >> 6u;
                const bool was_zero2 = (l2_[i2] == 0ULL);
                l2_[i2] |= (1ULL << (i1 & 63u));
                if (was_zero2) {
                    l3_ |= (1ULL << (i2 & 63u));
                }
            }
        }
        return true;
    }

private:
    // One summary bit for each non-empty word of `lower`.
    static void summarize(const std::vector<uint64_t>& lower, std::vector<uint64_t>& upper) {
        upper.assign((lower.size() + 63u) / 64u, 0ULL);
        for (size_t i = 0u; i < lower.size(); ++i) {
            if (lower[i] != 0ULL) {
                upper[i >> 6u] |= (1ULL << (i & 63u));
            }
        }
    }

    uint32_t              capacity_   = 0u;
    uint32_t              free_count_ = 0u;
    uint64_t              l3_         = 0ULL;
    std::vector<uint64_t> l2_;
    std::vector<uint64_t> l1_;
    std::vector<uint64_t> l0_;
};

// ============================================================================
// 3. Host RAM slab spill metadata (`HostSlabTracker`)
// ============================================================================
// Host RAM slabs (default 2.25 MiB) for cold KV pages spilled out of card memory. A slab whose occupancy drops to zero
// goes back to the OS (or the custom allocator callback) at once.

enum class HostSlabBackingMode : uint8_t {
    MetadataOnly = 0, // Tracks slab allocations & OS returns without allocating host buffers
    HostMemory   = 1, // Allocates aligned host-RAM byte buffers and frees them immediately on empty
    CustomHooks  = 2, // Uses caller-supplied alloc_slab_fn / free_slab_fn (e.g., mmap/munmap, pinned host RAM)
};

struct HostSlabConfig {
    uint64_t            slab_bytes    = kDefaultHostSlabBytes; // Default 2.25 MiB
    uint64_t            page_bytes    = kDefaultPageBytes;     // Uniform KV page size
    uint32_t            max_slabs     = 0u;                    // 0 = unlimited
    HostSlabBackingMode backing_mode  = HostSlabBackingMode::MetadataOnly;
    std::function<void*(uint64_t bytes)>      alloc_slab_fn;
    std::function<void(void* ptr, uint64_t)>  free_slab_fn;

    bool validate(std::string* err = nullptr) const {
        if (page_bytes == 0ULL || (page_bytes % kHbmPageAlignBytes) != 0ULL) {
            return fail(err, "HostSlabConfig::page_bytes must be a positive multiple of 4096");
        }
        if (slab_bytes < page_bytes || (slab_bytes % kHbmPageAlignBytes) != 0ULL) {
            return fail(err, "HostSlabConfig::slab_bytes must be >= page_bytes and a multiple of 4096");
        }
        if (backing_mode == HostSlabBackingMode::CustomHooks && (!alloc_slab_fn || !free_slab_fn)) {
            return fail(err, "HostSlabBackingMode::CustomHooks requires both alloc_slab_fn and free_slab_fn");
        }
        return true;
    }

    uint32_t pages_per_slab() const noexcept {
        return (page_bytes == 0ULL) ? 0u : static_cast<uint32_t>(slab_bytes / page_bytes);
    }
};

struct HostSpillLocation {
    uint64_t slab_id     = 0ULL;
    uint32_t sub_index   = 0u;
    uint64_t byte_offset = 0ULL;
    uint64_t bytes       = 0ULL;
    void*    host_ptr    = nullptr; // Non-null in HostMemory / CustomHooks modes
    bool     valid       = false;
};

struct HostSlabStats {
    uint64_t slab_bytes             = 0ULL;
    uint32_t pages_per_slab         = 0u;
    uint64_t active_slabs           = 0ULL;
    uint64_t peak_slabs             = 0ULL;
    uint64_t total_slabs_allocated  = 0ULL;
    uint64_t total_slabs_returned   = 0ULL; // Slabs freed back to OS on empty
    uint64_t active_spilled_pages   = 0ULL;
    uint64_t active_host_bytes      = 0ULL; // active_slabs * slab_bytes
    uint64_t peak_host_bytes        = 0ULL;
};

class HostSlabTracker {
public:
    HostSlabTracker() = default;

    ~HostSlabTracker() {
        release_all();
    }

    HostSlabTracker(const HostSlabTracker&)            = delete;
    HostSlabTracker& operator=(const HostSlabTracker&) = delete;

    bool init(const HostSlabConfig& cfg, std::string* err = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        release_all_locked();
        if (!cfg.validate(err)) {
            initialized_ = false;
            return false;
        }
        cfg_            = cfg;
        pages_per_slab_ = cfg.pages_per_slab();
        next_slab_id_   = 1ULL;
        stats_          = HostSlabStats{};
        stats_.slab_bytes     = cfg.slab_bytes;
        stats_.pages_per_slab = pages_per_slab_;
        initialized_    = true;
        return true;
    }

    bool initialized() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return initialized_;
    }

    HostSpillLocation allocate_page(uint32_t slot, uint32_t page_idx, std::string* err = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        HostSpillLocation out{};
        if (!initialized_) {
            fail(err, "HostSlabTracker not initialized");
            return out;
        }
        const uint64_t key = make_key(slot, page_idx);
        if (page_map_.find(key) != page_map_.end()) {
            fail(err, "page already spilled in HostSlabTracker");
            return out;
        }
        SlabRecord* target_slab = partial_slab_locked();
        if (target_slab == nullptr) {
            target_slab = new_slab_locked(err);
        }
        if (target_slab == nullptr) {
            return out;
        }
        const uint32_t sub = first_free_sub(*target_slab);
        if (sub >= pages_per_slab_) {
            fail(err, "HostSlabTracker internal slab full inconsistency");
            return out;
        }
        out = claim_sub_locked(*target_slab, sub);
        page_map_.emplace(key, out);
        slot_pages_[slot].push_back(page_idx);
        ++stats_.active_spilled_pages;
        return out;
    }

    bool lookup_page(uint32_t slot, uint32_t page_idx, HostSpillLocation& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = page_map_.find(make_key(slot, page_idx));
        if (it == page_map_.end()) {
            out = HostSpillLocation{};
            return false;
        }
        out = it->second;
        return true;
    }

    bool has_slot_pages(uint32_t slot) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = slot_pages_.find(slot);
        return it != slot_pages_.end() && !it->second.empty();
    }

    bool release_page(uint32_t slot, uint32_t page_idx) {
        std::lock_guard<std::mutex> lock(mu_);
        return release_page_locked(slot, page_idx, /*update_slot_list=*/true);
    }

    // Releases all spilled pages for `slot` with page index >= `keep_pages`.
    uint32_t release_pages_from(uint32_t slot, uint32_t keep_pages) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto sit = slot_pages_.find(slot);
        if (sit == slot_pages_.end() || sit->second.empty()) {
            return 0u;
        }
        uint32_t freed = 0u;
        auto& pages    = sit->second;
        size_t write   = 0u;
        for (size_t i = 0u; i < pages.size(); ++i) {
            const uint32_t p = pages[i];
            if (p < keep_pages) {
                pages[write++] = p;
            } else if (release_page_locked(slot, p, /*update_slot_list=*/false)) {
                ++freed;
            }
        }
        pages.resize(write);
        if (pages.empty()) {
            slot_pages_.erase(sit);
        }
        return freed;
    }

    uint32_t release_slot(uint32_t slot) {
        return release_pages_from(slot, 0u);
    }

    void release_all() {
        std::lock_guard<std::mutex> lock(mu_);
        release_all_locked();
    }

    HostSlabStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }

private:
    struct SlabRecord {
        uint64_t             slab_id        = 0ULL;
        void*                backing_ptr    = nullptr;
        uint32_t             occupied_count = 0u;
        std::vector<uint8_t> occupied_mask;
    };

    static constexpr uint64_t make_key(uint32_t slot, uint32_t page_idx) noexcept {
        return (static_cast<uint64_t>(slot) << 32u) | static_cast<uint64_t>(page_idx);
    }

    // A partly filled slab, reused first to keep the count of OS slabs low; nullptr when none.
    SlabRecord* partial_slab_locked() {
        for (auto& kv : slabs_) {
            if (kv.second.occupied_count < pages_per_slab_) {
                return &kv.second;
            }
        }
        return nullptr;
    }

    // Backing memory of a new slab: nullptr with `ok` true in MetadataOnly mode, `ok` false on a failed allocation.
    void* alloc_backing_locked(bool& ok, std::string* err) {
        ok = true;
        if (cfg_.backing_mode == HostSlabBackingMode::HostMemory) {
            void* p = ::operator new(static_cast<size_t>(cfg_.slab_bytes),
                                     std::align_val_t(static_cast<size_t>(kHbmPageAlignBytes)), std::nothrow);
            ok = p != nullptr || fail(err, "HostSlabTracker host memory allocation failed");
            return p;
        }
        if (cfg_.backing_mode == HostSlabBackingMode::CustomHooks) {
            void* p = cfg_.alloc_slab_fn(cfg_.slab_bytes);
            ok = p != nullptr || fail(err, "HostSlabTracker custom alloc_slab_fn returned nullptr");
            return p;
        }
        return nullptr;
    }

    SlabRecord* new_slab_locked(std::string* err) {
        if (cfg_.max_slabs != 0u && slabs_.size() >= cfg_.max_slabs) {
            fail(err, "HostSlabTracker reached max_slabs limit");
            return nullptr;
        }
        bool  ok      = false;
        void* backing = alloc_backing_locked(ok, err);
        if (!ok) {
            return nullptr;
        }
        const uint64_t new_id = next_slab_id_++;
        SlabRecord rec{};
        rec.slab_id        = new_id;
        rec.backing_ptr    = backing;
        rec.occupied_count = 0u;
        rec.occupied_mask.assign(pages_per_slab_, 0u);
        auto [it, inserted] = slabs_.emplace(new_id, std::move(rec));
        (void)inserted;

        ++stats_.total_slabs_allocated;
        stats_.active_slabs      = slabs_.size();
        stats_.active_host_bytes = stats_.active_slabs * cfg_.slab_bytes;
        stats_.peak_slabs        = std::max(stats_.peak_slabs, stats_.active_slabs);
        stats_.peak_host_bytes   = std::max(stats_.peak_host_bytes, stats_.active_host_bytes);
        return &it->second;
    }

    uint32_t first_free_sub(const SlabRecord& slab) const noexcept {
        for (uint32_t i = 0u; i < pages_per_slab_; ++i) {
            if (slab.occupied_mask[i] == 0u) {
                return i;
            }
        }
        return pages_per_slab_;
    }

    HostSpillLocation claim_sub_locked(SlabRecord& slab, uint32_t sub) {
        slab.occupied_mask[sub] = 1u;
        ++slab.occupied_count;
        const uint64_t offset = static_cast<uint64_t>(sub) * cfg_.page_bytes;
        HostSpillLocation out{};
        out.slab_id     = slab.slab_id;
        out.sub_index   = sub;
        out.byte_offset = offset;
        out.bytes       = cfg_.page_bytes;
        out.host_ptr    = (slab.backing_ptr != nullptr)
                              ? static_cast<void*>(static_cast<uint8_t*>(slab.backing_ptr) + offset)
                              : nullptr;
        out.valid       = true;
        return out;
    }

    void free_slab_backing_locked(SlabRecord& slab) noexcept {
        if (slab.backing_ptr == nullptr) {
            return;
        }
        if (cfg_.backing_mode == HostSlabBackingMode::HostMemory) {
            ::operator delete(slab.backing_ptr, std::align_val_t(static_cast<size_t>(kHbmPageAlignBytes)));
        } else if (cfg_.backing_mode == HostSlabBackingMode::CustomHooks && cfg_.free_slab_fn) {
            cfg_.free_slab_fn(slab.backing_ptr, cfg_.slab_bytes);
        }
        slab.backing_ptr = nullptr;
    }

    void forget_slot_page_locked(uint32_t slot, uint32_t page_idx) {
        const auto sit = slot_pages_.find(slot);
        if (sit == slot_pages_.end()) {
            return;
        }
        auto& vec = sit->second;
        const auto at = std::find(vec.begin(), vec.end(), page_idx);
        if (at != vec.end()) {
            *at = vec.back();
            vec.pop_back();
        }
        if (vec.empty()) {
            slot_pages_.erase(sit);
        }
    }

    // Frees one sub page of its slab, and the slab itself once it is empty.
    void release_sub_locked(const HostSpillLocation& loc) {
        const auto slab_it = slabs_.find(loc.slab_id);
        if (slab_it == slabs_.end()) {
            return;
        }
        SlabRecord& rec = slab_it->second;
        if (loc.sub_index < rec.occupied_mask.size() && rec.occupied_mask[loc.sub_index] != 0u) {
            rec.occupied_mask[loc.sub_index] = 0u;
            rec.occupied_count -= rec.occupied_count > 0u ? 1u : 0u;
        }
        if (rec.occupied_count != 0u) {
            return;
        }
        free_slab_backing_locked(rec);
        slabs_.erase(slab_it);
        ++stats_.total_slabs_returned;
        stats_.active_slabs      = slabs_.size();
        stats_.active_host_bytes = stats_.active_slabs * cfg_.slab_bytes;
    }

    bool release_page_locked(uint32_t slot, uint32_t page_idx, bool update_slot_list) {
        const auto pit = page_map_.find(make_key(slot, page_idx));
        if (pit == page_map_.end()) {
            return false;
        }
        const HostSpillLocation loc = pit->second;
        page_map_.erase(pit);
        if (update_slot_list) {
            forget_slot_page_locked(slot, page_idx);
        }
        stats_.active_spilled_pages -= stats_.active_spilled_pages > 0ULL ? 1ULL : 0ULL;
        release_sub_locked(loc);
        return true;
    }

    void release_all_locked() noexcept {
        for (auto& kv : slabs_) {
            free_slab_backing_locked(kv.second);
            ++stats_.total_slabs_returned;
        }
        slabs_.clear();
        page_map_.clear();
        slot_pages_.clear();
        stats_.active_slabs         = 0ULL;
        stats_.active_spilled_pages = 0ULL;
        stats_.active_host_bytes    = 0ULL;
    }

    mutable std::mutex                                mu_;
    bool                                              initialized_    = false;
    HostSlabConfig                                    cfg_{};
    uint32_t                                          pages_per_slab_ = 0u;
    uint64_t                                          next_slab_id_   = 1ULL;
    std::unordered_map<uint64_t, SlabRecord>          slabs_;
    std::unordered_map<uint64_t, HostSpillLocation>   page_map_;
    std::unordered_map<uint32_t, std::vector<uint32_t>> slot_pages_;
    HostSlabStats                                     stats_{};
};

// ============================================================================
// 4. Unified paged KV pool (`UnifiedKvPagePool`)
// ============================================================================

#if defined(BANZ_KV_POOL_TEST_FAULTS)
// Faults planted on purpose by the fuzz test's controls; compiled in only for the tests (BANZ_KV_POOL_TEST_FAULTS).
enum class PoolFault : uint8_t {
    kNone                 = 0,
    kShareWithoutRefcount = 1,  // share_prefix_cow maps the frames without counting the new owner
};
#endif

struct UnifiedKvPoolConfig {
    uint64_t            base_va             = 0ULL;
    uint32_t            total_frames        = 0u;
    uint32_t            page_tokens         = kDefaultPageTokens;
    uint64_t            page_bytes          = kDefaultPageBytes;
    uint32_t            max_slots           = 32u;
    uint32_t            max_pages_per_slot  = 0u;
    bool                tail_borrow_enabled = false;
    bool                verify_invariants   = true;
    uint64_t            host_slab_bytes     = kDefaultHostSlabBytes;
    uint32_t            host_max_slabs      = 0u; // 0 = unlimited
    HostSlabBackingMode host_backing_mode   = HostSlabBackingMode::MetadataOnly;
    std::function<void*(uint64_t)>        host_alloc_slab_fn;
    std::function<void(void*, uint64_t)>  host_free_slab_fn;
#if defined(BANZ_KV_POOL_TEST_FAULTS)
    PoolFault           planted_fault       = PoolFault::kNone;
#endif

    bool validate(std::string* err = nullptr) const {
        if (total_frames == 0u || total_frames > kMaxSupportedFrames) {
            return fail(err, "UnifiedKvPoolConfig::total_frames must be in [1 .. 16777216]");
        }
        if (page_tokens == 0u) {
            return fail(err, "UnifiedKvPoolConfig::page_tokens must be > 0");
        }
        if (page_bytes == 0ULL || (page_bytes % kHbmPageAlignBytes) != 0ULL) {
            return fail(err, "UnifiedKvPoolConfig::page_bytes must be a positive multiple of 4096");
        }
        if ((base_va % kHbmPageAlignBytes) != 0ULL) {
            return fail(err, "UnifiedKvPoolConfig::base_va must be 4096-byte aligned");
        }
        return validate_sizes(err) && make_host_slab_config().validate(err);
    }

    HostSlabConfig make_host_slab_config() const {
        HostSlabConfig hcfg{};
        hcfg.page_bytes    = page_bytes;
        hcfg.slab_bytes    = (host_slab_bytes >= page_bytes)
                                 ? align_up_bytes(host_slab_bytes, kHbmPageAlignBytes)
                                 : align_up_bytes(page_bytes, kHbmPageAlignBytes);
        hcfg.max_slabs     = host_max_slabs;
        hcfg.backing_mode  = host_backing_mode;
        hcfg.alloc_slab_fn = host_alloc_slab_fn;
        hcfg.free_slab_fn  = host_free_slab_fn;
        return hcfg;
    }

private:
    bool validate_sizes(std::string* err) const {
        const uint64_t pool_bytes = static_cast<uint64_t>(total_frames) * page_bytes;
        if (pool_bytes / page_bytes != static_cast<uint64_t>(total_frames)) {
            return fail(err, "UnifiedKvPoolConfig pool byte size overflow");
        }
        if (base_va > std::numeric_limits<uint64_t>::max() - pool_bytes) {
            return fail(err, "UnifiedKvPoolConfig base_va + pool_bytes overflow");
        }
        if (max_slots == 0u || max_pages_per_slot == 0u) {
            return fail(err, "UnifiedKvPoolConfig::max_slots and max_pages_per_slot must be > 0");
        }
        if (static_cast<uint64_t>(max_slots) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / static_cast<uint64_t>(max_pages_per_slot)) {
            return fail(err, "UnifiedKvPoolConfig page table size overflow");
        }
        return true;
    }
};

// Device-side HBM frame copy / relocation callback:
//   (src_frame, dst_frame, src_va, dst_va, page_bytes) -> bool (true on success).
// Must NOT call back into the same UnifiedKvPagePool instance.
using CopyFrameFn = std::function<bool(int32_t src_frame, int32_t dst_frame,
                                       uint64_t src_va, uint64_t dst_va, uint64_t bytes)>;

// HBM <-> Host slab transfer callback for spill / restore:
//   (hbm_frame, hbm_va, host_loc) -> bool (true on success).
using SpillTransferFn = std::function<bool(int32_t hbm_frame, uint64_t hbm_va, const HostSpillLocation& host_loc)>;

struct AllocateResult {
    bool        ok                        = false;
    uint32_t    old_tokens                = 0u;
    uint32_t    new_tokens                = 0u;
    uint32_t    old_pages                 = 0u;
    uint32_t    new_pages                 = 0u;
    uint32_t    newly_allocated_frames    = 0u;
    bool        cow_materialized_trailing = false;
    int32_t     cow_src_frame             = kInvalidFrame;
    int32_t     cow_dst_frame             = kInvalidFrame;
    std::string error;
};

struct ShareCowResult {
    bool        ok                  = false;
    uint32_t    shared_pages        = 0u;
    uint32_t    shared_tokens       = 0u;
    bool        partial_tail_shared = false;
    std::string error;
};

struct MaterializeCowResult {
    bool        ok           = false;
    bool        materialized = false; // false if frame was already private (refcount == 1)
    int32_t     src_frame    = kInvalidFrame;
    int32_t     dst_frame    = kInvalidFrame;
    std::string error;
};

struct RollbackResult {
    bool        ok                    = false;
    uint32_t    old_tokens            = 0u;
    uint32_t    new_tokens            = 0u;
    uint32_t    freed_physical_frames = 0u;
    uint32_t    detached_shared_pages = 0u;
    uint32_t    freed_host_pages      = 0u;
    std::string error;
};

struct FreeSlotResult {
    bool        ok                    = false;
    uint32_t    freed_physical_frames = 0u;
    uint32_t    detached_shared_pages = 0u;
    uint32_t    freed_host_pages      = 0u;
    std::string error;
};

struct TailLease {
    uint64_t lease_id         = kInvalidLeaseId;
    uint32_t start_frame      = 0u;
    uint32_t frame_count      = 0u;
    uint64_t base_va          = 0ULL;
    uint64_t bytes_granted    = 0ULL;
    uint32_t evacuated_frames = 0u;
    bool     active           = false;
};

struct TailBorrowResult {
    bool        ok    = false;
    TailLease   lease{};
    std::string error;
};

struct SpillPageResult {
    bool              ok                   = false;
    bool              hbm_frame_released   = false;
    int32_t           evicted_hbm_frame    = kInvalidFrame;
    HostSpillLocation host_location{};
    std::string       error;
};

struct RestorePageResult {
    bool        ok             = false;
    int32_t     restored_frame = kInvalidFrame;
    uint64_t    restored_va    = 0ULL;
    std::string error;
};

struct UnifiedKvPoolStats {
    uint32_t      total_frames          = 0u;
    uint32_t      free_frames           = 0u;
    uint32_t      allocated_frames      = 0u; // Unique physical frames with refcount >= 1
    uint32_t      borrowed_frames       = 0u; // Contiguous high frames currently lent out
    uint32_t      shared_frames         = 0u; // Unique physical frames with refcount > 1
    uint64_t      total_refcounts       = 0ULL; // Sum of refcounts across all frames (== mapped_page_entries)
    uint64_t      cow_saved_frames      = 0ULL; // total_refcounts - allocated_frames
    uint64_t      mapped_page_entries   = 0ULL; // Number of page_table[slot, page] >= 0
    uint64_t      cow_materializations  = 0ULL;
    uint64_t      tail_borrows          = 0ULL;
    uint64_t      tail_returns          = 0ULL;
    uint64_t      tail_evacuations      = 0ULL;
    uint64_t      active_tail_leases    = 0ULL;
    uint64_t      page_table_generation = 0ULL;
    HostSlabStats host_slabs{};
};

class UnifiedKvPagePool {
public:
    UnifiedKvPagePool() = default;

    UnifiedKvPagePool(const UnifiedKvPagePool&)            = delete;
    UnifiedKvPagePool& operator=(const UnifiedKvPagePool&) = delete;

    bool init(const UnifiedKvPoolConfig& cfg, std::string* err = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        reset_locked();
        if (!cfg.validate(err)) {
            return false;
        }
        if (!free_bitmap_.init(cfg.total_frames)) {
            return fail(err, "LowFirstFrameBitmap initialization failed");
        }
        if (!host_slabs_.init(cfg.make_host_slab_config(), err)) {
            free_bitmap_.reset();
            return false;
        }
        cfg_ = cfg;
        frames_.assign(cfg.total_frames, FrameMeta{});
        const size_t pt_elems = static_cast<size_t>(cfg.max_slots) * static_cast<size_t>(cfg.max_pages_per_slot);
        page_table_.assign(pt_elems, kInvalidFrame);
        slot_tokens_.assign(cfg.max_slots, 0u);
        slot_pages_.assign(cfg.max_slots, 0u);
        free_frames_    = cfg.total_frames;
        next_lease_id_  = 1ULL;
        page_table_gen_ = 1ULL;
        initialized_    = true;

        std::string inv_err;
        if (!verify_fast_invariants_locked(&inv_err)) {
            reset_locked();
            return fail(err, inv_err.c_str());
        }
        return true;
    }

    bool initialized() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return initialized_;
    }

    const UnifiedKvPoolConfig& config() const noexcept {
        return cfg_;
    }

    // Flat device-ready 2D page-table view `[max_slots, max_pages_per_slot]` (`int32_t`).
    // Callers performing concurrent host mutations should prefer `snapshot_page_table_i32()`
    // before launching async H2D DMA transfers.
    const int32_t* page_table_i32() const noexcept {
        return page_table_.data();
    }

    size_t page_table_elements() const noexcept {
        return page_table_.size();
    }

    size_t page_table_bytes() const noexcept {
        return page_table_.size() * sizeof(int32_t);
    }

    std::vector<int32_t> snapshot_page_table_i32() const {
        std::lock_guard<std::mutex> lock(mu_);
        return page_table_;
    }

    uint64_t page_table_generation() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return page_table_gen_;
    }

    uint64_t frame_va(int32_t frame_id) const noexcept {
        if (frame_id < 0 || static_cast<uint32_t>(frame_id) >= cfg_.total_frames) {
            return 0ULL;
        }
        return cfg_.base_va + static_cast<uint64_t>(frame_id) * cfg_.page_bytes;
    }

    int32_t slot_page_frame(uint32_t slot, uint32_t page_idx) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || slot >= cfg_.max_slots || page_idx >= cfg_.max_pages_per_slot) {
            return kInvalidFrame;
        }
        return page_table_[pt_index_locked(slot, page_idx)];
    }

    uint32_t slot_tokens(uint32_t slot) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || slot >= cfg_.max_slots) {
            return 0u;
        }
        return slot_tokens_[slot];
    }

    uint32_t slot_pages(uint32_t slot) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || slot >= cfg_.max_slots) {
            return 0u;
        }
        return slot_pages_[slot];
    }

    uint32_t frame_refcount(int32_t frame_id) const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ || frame_id < 0 || static_cast<uint32_t>(frame_id) >= cfg_.total_frames) {
            return 0u;
        }
        return frames_[static_cast<size_t>(frame_id)].refcount;
    }

    UnifiedKvPoolStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        UnifiedKvPoolStats s{};
        s.total_frames          = cfg_.total_frames;
        s.free_frames           = free_frames_;
        s.allocated_frames      = allocated_frames_;
        s.borrowed_frames       = borrowed_frames_;
        s.shared_frames         = shared_frames_;
        s.total_refcounts       = total_refcounts_;
        s.cow_saved_frames      = (total_refcounts_ >= allocated_frames_)
                                      ? (total_refcounts_ - static_cast<uint64_t>(allocated_frames_))
                                      : 0ULL;
        s.mapped_page_entries   = mapped_page_entries_;
        s.cow_materializations  = cow_materializations_;
        s.tail_borrows          = tail_borrows_;
        s.tail_returns          = tail_returns_;
        s.tail_evacuations      = tail_evacuations_;
        s.active_tail_leases    = active_leases_.size();
        s.page_table_generation = page_table_gen_;
        s.host_slabs            = host_slabs_.stats();
        return s;
    }

    // Appends `new_tokens` to `slot`, allocating required low-first HBM frames.
    // If `slot` currently ends on a CoW-shared partial page (refcount > 1),
    // automatically copies-on-write that trailing partial page first (atomically).
    AllocateResult allocate_slot_pages(uint32_t slot, uint32_t new_tokens, const CopyFrameFn& copy_fn = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        AllocateResult res{};
        if (!slot_usable_locked(slot, res.error)) {
            return res;
        }
        res.old_tokens = res.new_tokens = slot_tokens_[slot];
        res.old_pages  = res.new_pages  = slot_pages_[slot];
        if (new_tokens == 0u) {
            res.ok = true;
            return res;
        }
        if (new_tokens > std::numeric_limits<uint32_t>::max() - res.old_tokens) {
            res.error = "token count overflow";
            return res;
        }
        const uint32_t target_tokens = res.old_tokens + new_tokens;
        const uint32_t target_pages  = pages_for_tokens(target_tokens, cfg_.page_tokens);
        if (target_pages > cfg_.max_pages_per_slot) {
            res.error = "slot exceeds max_pages_per_slot";
            return res;
        }
        uint32_t needed_frames = 0u;
        if (!cow_trailing_page_locked(slot, target_pages, copy_fn, needed_frames, res)) {
            return res;
        }
        if (!append_pages_locked(slot, target_pages, res.error)) {
            return res;
        }
        slot_tokens_[slot] = target_tokens;
        slot_pages_[slot]  = target_pages;
        ++page_table_gen_;
        res.ok                     = true;
        res.new_tokens             = target_tokens;
        res.new_pages              = target_pages;
        res.newly_allocated_frames = needed_frames;
        return finish_locked(res);
    }

    // Convenience helper: ensures `slot` has at least `target_tokens` allocated.
    AllocateResult ensure_slot_tokens(uint32_t slot, uint32_t target_tokens, const CopyFrameFn& copy_fn = {}) {
        uint32_t cur = 0u;
        {
            std::lock_guard<std::mutex> lock(mu_);
            AllocateResult r{};
            if (!slot_usable_locked(slot, r.error)) {
                return r;
            }
            cur = slot_tokens_[slot];
        }
        if (target_tokens <= cur) {
            AllocateResult r{};
            r.ok         = true;
            r.old_tokens = cur;
            r.new_tokens = cur;
            r.old_pages  = pages_for_tokens(cur, cfg_.page_tokens);
            r.new_pages  = r.old_pages;
            return r;
        }
        return allocate_slot_pages(slot, target_tokens - cur, copy_fn);
    }

    // Shares the first `prefix_tokens` of `src_slot` into an empty `dst_slot` zero-copy (CoW).
    ShareCowResult share_prefix_cow(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_tokens) {
        std::lock_guard<std::mutex> lock(mu_);
        ShareCowResult res{};
        if (!share_allowed_locked(src_slot, dst_slot, prefix_tokens, res.error)) {
            return res;
        }
        const uint32_t prefix_pages = pages_for_tokens(prefix_tokens, cfg_.page_tokens);
        for (uint32_t p = 0u; p < prefix_pages; ++p) {
            const uint32_t f = static_cast<uint32_t>(page_table_[pt_index_locked(src_slot, p)]);
            attach_shared_frame_locked(f, dst_slot, p);
        }
        slot_tokens_[dst_slot] = prefix_tokens;
        slot_pages_[dst_slot]  = prefix_pages;
        ++page_table_gen_;

        res.ok                  = true;
        res.shared_pages        = prefix_pages;
        res.shared_tokens       = prefix_tokens;
        res.partial_tail_shared = (prefix_tokens % cfg_.page_tokens) != 0u;
        return finish_locked(res);
    }

    // Materializes a private writable copy of `(slot, page_idx)` if its refcount > 1.
    // No-op (returns `ok = true, materialized = false`) if already private (`refcount == 1`).
    MaterializeCowResult materialize_cow_page(uint32_t slot, uint32_t page_idx, const CopyFrameFn& copy_fn = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        MaterializeCowResult res{};
        if (!initialized_) {
            res.error = "UnifiedKvPagePool not initialized";
            return res;
        }
        if (slot >= cfg_.max_slots || page_idx >= slot_pages_[slot]) {
            res.error = "slot or page_idx out of bounds";
            return res;
        }
        const int32_t src_frame = page_table_[pt_index_locked(slot, page_idx)];
        if (src_frame < 0) {
            res.error = "page is not resident in HBM";
            return res;
        }
        if (frames_[static_cast<size_t>(src_frame)].refcount <= 1u) {
            res.ok        = true;
            res.src_frame = res.dst_frame = src_frame;
            return res;
        }
        if (free_frames_ == 0u) {
            res.error = "insufficient free HBM frames for CoW materialization";
            return res;
        }
        const int32_t dst = copy_to_fresh_frame_locked(slot, page_idx, src_frame, copy_fn, res.error,
                                                       "low-first bitmap failed during CoW materialization",
                                                       "copy_fn failed during materialize_cow_page");
        if (dst < 0) {
            return res;
        }
        ++page_table_gen_;
        res.ok           = true;
        res.materialized = true;
        res.src_frame    = src_frame;
        res.dst_frame    = dst;
        return finish_locked(res);
    }

    // Rolls `slot` back to `keep_tokens` (e.g., speculative decoding rejection),
    // releasing any trailing pages beyond `pages_for_tokens(keep_tokens)`.
    RollbackResult rollback_slot(uint32_t slot, uint32_t keep_tokens) {
        std::lock_guard<std::mutex> lock(mu_);
        RollbackResult res{};
        if (!slot_usable_locked(slot, res.error)) {
            return res;
        }
        const uint32_t old_tokens = slot_tokens_[slot];
        if (keep_tokens > old_tokens) {
            res.error = "keep_tokens exceeds current slot token count";
            return res;
        }
        res.old_tokens = old_tokens;
        res.new_tokens = keep_tokens;

        const uint32_t old_pages  = slot_pages_[slot];
        const uint32_t keep_pages = pages_for_tokens(keep_tokens, cfg_.page_tokens);
        detach_pages_locked(slot, keep_pages, old_pages, res.freed_physical_frames, res.detached_shared_pages);
        res.freed_host_pages = host_slabs_.release_pages_from(slot, keep_pages);
        slot_tokens_[slot]   = keep_tokens;
        slot_pages_[slot]    = keep_pages;
        if (old_pages != keep_pages || old_tokens != keep_tokens) {
            ++page_table_gen_;
        }
        res.ok = true;
        return finish_locked(res);
    }

    // Frees all HBM and host-spilled pages belonging to `slot` (idempotent on empty slots).
    FreeSlotResult free_slot(uint32_t slot) {
        std::lock_guard<std::mutex> lock(mu_);
        FreeSlotResult res{};
        if (!slot_usable_locked(slot, res.error)) {
            return res;
        }
        const uint32_t old_pages = slot_pages_[slot];
        detach_pages_locked(slot, 0u, old_pages, res.freed_physical_frames, res.detached_shared_pages);
        res.freed_host_pages = host_slabs_.release_slot(slot);
        if (slot_tokens_[slot] != 0u || old_pages != 0u || res.freed_host_pages != 0u) {
            slot_tokens_[slot] = 0u;
            slot_pages_[slot]  = 0u;
            ++page_table_gen_;
        }
        res.ok = true;
        return finish_locked(res);
    }

    // Borrows a strictly contiguous range of high-index frames covering `bytes_needed` (a transient prefill
    // workspace). Occupied KV frames inside the target top range are evacuated to low free frames through
    // `relocate_frame_fn` (all CoW page-table owners updated), all or nothing.
    TailBorrowResult borrow_tail_contiguous(uint64_t bytes_needed, const CopyFrameFn& relocate_frame_fn = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        TailBorrowResult res{};
        uint32_t k = 0u;
        if (!tail_borrow_allowed_locked(bytes_needed, k, res.error)) {
            return res;
        }
        uint32_t cand_start = 0u;
        if (!find_tail_window_locked(k, cand_start)) {
            res.error = "no contiguous non-borrowed high-frame window of requested size available";
            return res;
        }
        TailPlan plan = plan_tail_window_locked(cand_start, k);
        if (!plan.occupied.empty() && !relocate_frame_fn) {
            res.error = "high-frame evacuation required but relocate_frame_fn was not provided";
            return res;
        }
        if (!reserve_evacuation_locked(plan, res.error) || !relocate_all_locked(plan, relocate_frame_fn, res.error)) {
            return res;
        }
        commit_evacuation_locked(plan);
        res.lease = grant_tail_lease_locked(cand_start, k, static_cast<uint32_t>(plan.occupied.size()));
        res.ok    = true;
        return finish_locked(res);
    }

    // Convenience overload matching pointer output style:
    //   borrow_tail_contiguous(bytes_needed, &lease, relocate_frame_fn, &err)
    bool borrow_tail_contiguous(uint64_t bytes_needed,
                                TailLease* out_lease,
                                const CopyFrameFn& relocate_frame_fn = {},
                                std::string* err = nullptr) {
        if (out_lease == nullptr) {
            return fail(err, "out_lease pointer is null");
        }
        *out_lease = TailLease{};
        TailBorrowResult r = borrow_tail_contiguous(bytes_needed, relocate_frame_fn);
        if (!r.ok) {
            return fail(err, r.error.c_str());
        }
        *out_lease = r.lease;
        return true;
    }

    // Returns a previously borrowed contiguous high-frame tail lease back to the pool.
    // Fails closed on inactive, unknown, mismatched, or double-returned leases.
    bool return_tail_contiguous(TailLease& lease, std::string* err = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_) {
            return fail(err, "UnifiedKvPagePool not initialized");
        }
        if (!lease.active || lease.lease_id == kInvalidLeaseId) {
            return fail(err, "cannot return inactive or invalid TailLease");
        }
        const auto it = active_leases_.find(lease.lease_id);
        if (it == active_leases_.end()) {
            return fail(err, "double-return or unrecognized TailLease id");
        }
        const TailLease stored = it->second;
        if (stored.start_frame != lease.start_frame || stored.frame_count != lease.frame_count ||
            stored.base_va != lease.base_va) {
            return fail(err, "TailLease metadata mismatch against active lease record");
        }
        for (uint32_t f = stored.start_frame; f < stored.start_frame + stored.frame_count; ++f) {
            frames_[f].state    = FrameState::Free;
            frames_[f].refcount = 0u;
            frames_[f].owners.clear();
            free_bitmap_.mark_free(f);
        }
        borrowed_frames_ -= stored.frame_count;
        free_frames_     += stored.frame_count;
        ++tail_returns_;
        active_leases_.erase(it);
        lease.active = false;
        return !cfg_.verify_invariants || verify_fast_invariants_locked(err);
    }

    // Spills a resident HBM page `(slot, page_idx)` into a dynamic 2.25 MiB host slab.
    // Releases the physical HBM frame immediately if private (or decrements refcount if shared).
    SpillPageResult spill_page_to_host(uint32_t slot, uint32_t page_idx, const SpillTransferFn& d2h_fn = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        SpillPageResult res{};
        if (!page_in_range_locked(slot, page_idx, res.error)) {
            return res;
        }
        const int32_t f = page_table_[pt_index_locked(slot, page_idx)];
        if (f < 0) {
            res.error = "page is already offloaded or unallocated";
            return res;
        }
        std::string alloc_err;
        HostSpillLocation loc = host_slabs_.allocate_page(slot, page_idx, &alloc_err);
        if (!loc.valid) {
            res.error = alloc_err;
            return res;
        }
        if (d2h_fn && !d2h_fn(f, frame_va_locked(f), loc)) {
            host_slabs_.release_page(slot, page_idx);
            res.error = "d2h_fn failed during spill_page_to_host";
            return res;
        }
        const bool released = detach_owner_locked(static_cast<uint32_t>(f), slot, page_idx);
        ++page_table_gen_;
        res.ok                 = true;
        res.hbm_frame_released = released;
        res.evicted_hbm_frame  = f;
        res.host_location      = loc;
        return finish_locked(res);
    }

    // Restores a host-spilled page `(slot, page_idx)` back into a low-first HBM frame,
    // releasing its host slab entry (and returning the host slab to OS if empty).
    RestorePageResult restore_page_from_host(uint32_t slot, uint32_t page_idx, const SpillTransferFn& h2d_fn = {}) {
        std::lock_guard<std::mutex> lock(mu_);
        RestorePageResult res{};
        HostSpillLocation loc{};
        if (!restore_allowed_locked(slot, page_idx, loc, res.error)) {
            return res;
        }
        const int32_t dst_f = free_bitmap_.alloc_lowest();
        if (dst_f < 0) {
            res.error = "low-first bitmap failed during restore_page_from_host";
            return res;
        }
        if (h2d_fn && !h2d_fn(dst_f, frame_va_locked(dst_f), loc)) {
            free_bitmap_.mark_free(static_cast<uint32_t>(dst_f));
            res.error = "h2d_fn failed during restore_page_from_host";
            return res;
        }
        attach_fresh_frame_locked(static_cast<uint32_t>(dst_f), slot, page_idx);
        host_slabs_.release_page(slot, page_idx);
        ++page_table_gen_;
        res.ok             = true;
        res.restored_frame = dst_f;
        res.restored_va    = frame_va_locked(dst_f);
        return finish_locked(res);
    }

    // Full O(N) structural invariant audit (for tests and debug diagnostics).
    bool audit_invariants_full(std::string* err = nullptr) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_) {
            return fail(err, "pool not initialized");
        }
        FrameCounts counts{};
        uint64_t    pt_mapped = 0ULL;
        if (!verify_fast_invariants_locked(err) || !audit_frames_locked(counts, err) ||
            !audit_page_table_locked(pt_mapped, err)) {
            return false;
        }
        if (pt_mapped != mapped_page_entries_ || pt_mapped != counts.refs) {
            return fail(err, "page_table mapped entry count does not equal sum(refcounts)");
        }
        return audit_leases_locked(err);
    }

private:
    enum class FrameState : uint8_t {
        Free         = 0,
        Allocated    = 1,
        TailBorrowed = 2,
    };

    struct SlotPageRef {
        uint32_t slot = 0u;
        uint32_t page = 0u;
    };

    struct FrameMeta {
        FrameState               state    = FrameState::Free;
        uint32_t                 refcount = 0u;
        std::vector<SlotPageRef> owners;
    };

    struct FrameCounts {
        uint32_t free     = 0u;
        uint32_t alloc    = 0u;
        uint32_t borrowed = 0u;
        uint32_t shared   = 0u;
        uint64_t refs     = 0ULL;
    };

    struct TailPlan {
        std::vector<uint32_t> occupied;     // allocated frames inside the window, to evacuate
        std::vector<uint32_t> window_free;  // free frames inside the window, reserved first
        std::vector<uint32_t> dst;          // evacuation targets outside the window
    };

    size_t pt_index_locked(uint32_t slot, uint32_t page_idx) const noexcept {
        return static_cast<size_t>(slot) * static_cast<size_t>(cfg_.max_pages_per_slot) +
               static_cast<size_t>(page_idx);
    }

    uint64_t frame_va_locked(int32_t frame_id) const noexcept {
        return cfg_.base_va + static_cast<uint64_t>(frame_id) * cfg_.page_bytes;
    }

    // False in every product build; only the fuzz test's control builds plant the fault.
    bool share_fault_planted() const noexcept {
#if defined(BANZ_KV_POOL_TEST_FAULTS)
        return cfg_.planted_fault == PoolFault::kShareWithoutRefcount;
#else
        return false;
#endif
    }

    bool slot_usable_locked(uint32_t slot, std::string& error) const {
        if (!initialized_) {
            error = "UnifiedKvPagePool not initialized";
            return false;
        }
        if (slot >= cfg_.max_slots) {
            error = "slot index out of bounds";
            return false;
        }
        return true;
    }

    bool page_in_range_locked(uint32_t slot, uint32_t page_idx, std::string& error) const {
        if (!initialized_) {
            error = "UnifiedKvPagePool not initialized";
            return false;
        }
        if (slot >= cfg_.max_slots || page_idx >= slot_pages_[slot]) {
            error = "slot or page_idx out of bounds";
            return false;
        }
        return true;
    }

    // Runs the per-operation invariant check when configured; clears `ok` when it fails.
    template <class Result>
    Result& finish_locked(Result& res) const {
        if (cfg_.verify_invariants && !verify_fast_invariants_locked(&res.error)) {
            res.ok = false;
        }
        return res;
    }

    void reset_locked() {
        initialized_          = false;
        cfg_                  = UnifiedKvPoolConfig{};
        free_bitmap_.reset();
        host_slabs_.release_all();
        frames_.clear();
        page_table_.clear();
        slot_tokens_.clear();
        slot_pages_.clear();
        active_leases_.clear();
        free_frames_          = 0u;
        allocated_frames_     = 0u;
        borrowed_frames_      = 0u;
        shared_frames_        = 0u;
        total_refcounts_      = 0ULL;
        mapped_page_entries_  = 0ULL;
        cow_materializations_ = 0ULL;
        tail_borrows_         = 0ULL;
        tail_returns_         = 0ULL;
        tail_evacuations_     = 0ULL;
        next_lease_id_        = 1ULL;
        page_table_gen_       = 0ULL;
    }

    // Copies frame `src` of `(slot, page_idx)` into a fresh low frame and swaps the page over to it. Returns the new
    // frame, or kInvalidFrame with `error` set (the pool is unchanged then). Without a copy function the page stays:
    // a fresh frame without the page's rows would hand the slot rows it never wrote.
    int32_t copy_to_fresh_frame_locked(uint32_t slot, uint32_t page_idx, int32_t src, const CopyFrameFn& copy_fn,
                                       std::string& error, const char* alloc_msg, const char* copy_msg) {
        if (!copy_fn) {
            error = "a shared page moves to a fresh frame only with a copy function";
            return kInvalidFrame;
        }
        const int32_t dst = free_bitmap_.alloc_lowest();
        if (dst < 0) {
            error = alloc_msg;
            return kInvalidFrame;
        }
        if (copy_fn && !copy_fn(src, dst, frame_va_locked(src), frame_va_locked(dst), cfg_.page_bytes)) {
            free_bitmap_.mark_free(static_cast<uint32_t>(dst));
            error = copy_msg;
            return kInvalidFrame;
        }
        detach_owner_locked(static_cast<uint32_t>(src), slot, page_idx);
        attach_fresh_frame_locked(static_cast<uint32_t>(dst), slot, page_idx);
        ++cow_materializations_;
        return dst;
    }

    // Before an append: the frames it needs are free, and a shared trailing partial page is made private first so a
    // failed copy leaves the pool untouched.
    bool cow_trailing_page_locked(uint32_t slot, uint32_t target_pages, const CopyFrameFn& copy_fn,
                                  uint32_t& needed_frames, AllocateResult& res) {
        const uint32_t old_pages = res.old_pages;
        int32_t        tail_src  = kInvalidFrame;
        if ((res.old_tokens % cfg_.page_tokens) != 0u && old_pages > 0u) {
            tail_src = page_table_[pt_index_locked(slot, old_pages - 1u)];
            if (tail_src < 0) {
                res.error = "trailing partial page is offloaded to host; restore before appending";
                return false;
            }
        }
        const bool     need_cow = tail_src >= 0 && frames_[static_cast<size_t>(tail_src)].refcount > 1u;
        const uint32_t add      = (target_pages > old_pages) ? (target_pages - old_pages) : 0u;
        needed_frames = add + (need_cow ? 1u : 0u);
        if (free_frames_ < needed_frames) {
            res.error = "insufficient free HBM frames";
            return false;
        }
        if (!need_cow) {
            return true;
        }
        const int32_t dst = copy_to_fresh_frame_locked(slot, old_pages - 1u, tail_src, copy_fn, res.error,
                                                       "low-first bitmap returned invalid frame during CoW tail allocation",
                                                       "copy_fn failed during trailing partial-page CoW");
        if (dst < 0) {
            return false;
        }
        res.cow_materialized_trailing = true;
        res.cow_src_frame             = tail_src;
        res.cow_dst_frame             = dst;
        return true;
    }

    bool append_pages_locked(uint32_t slot, uint32_t target_pages, std::string& error) {
        for (uint32_t p = slot_pages_[slot]; p < target_pages; ++p) {
            const int32_t f = free_bitmap_.alloc_lowest();
            if (f < 0) {
                error = "unexpected OOM during page allocation";
                return false;
            }
            attach_fresh_frame_locked(static_cast<uint32_t>(f), slot, p);
        }
        return true;
    }

    bool share_allowed_locked(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_tokens,
                              std::string& error) const {
        if (!slot_usable_locked(src_slot, error) || !slot_usable_locked(dst_slot, error)) {
            return false;
        }
        if (src_slot == dst_slot) {
            error = "src_slot and dst_slot must differ";
            return false;
        }
        if (slot_tokens_[dst_slot] != 0u || slot_pages_[dst_slot] != 0u || host_slabs_.has_slot_pages(dst_slot)) {
            error = "dst_slot must be empty before share_prefix_cow";
            return false;
        }
        if (prefix_tokens > slot_tokens_[src_slot]) {
            error = "prefix_tokens exceeds src_slot token count";
            return false;
        }
        const uint32_t prefix_pages = pages_for_tokens(prefix_tokens, cfg_.page_tokens);
        if (prefix_pages > cfg_.max_pages_per_slot) {
            error = "prefix_pages exceeds max_pages_per_slot";
            return false;
        }
        // Fail-closed: all prefix pages must currently be resident in HBM.
        for (uint32_t p = 0u; p < prefix_pages; ++p) {
            const int32_t f = page_table_[pt_index_locked(src_slot, p)];
            if (f < 0 || static_cast<uint32_t>(f) >= cfg_.total_frames) {
                error = "src_slot prefix page is not resident in HBM";
                return false;
            }
        }
        return true;
    }

    bool restore_allowed_locked(uint32_t slot, uint32_t page_idx, HostSpillLocation& loc, std::string& error) const {
        if (!page_in_range_locked(slot, page_idx, error)) {
            return false;
        }
        if (page_table_[pt_index_locked(slot, page_idx)] >= 0) {
            error = "page is already resident in HBM";
            return false;
        }
        if (!host_slabs_.lookup_page(slot, page_idx, loc)) {
            error = "page not found in HostSlabTracker";
            return false;
        }
        if (free_frames_ == 0u) {
            error = "insufficient free HBM frames to restore host page";
            return false;
        }
        return true;
    }

    // Detaches pages [first, last) of `slot`, counting frames freed and shared pages merely detached.
    void detach_pages_locked(uint32_t slot, uint32_t first, uint32_t last, uint32_t& freed, uint32_t& detached) {
        for (uint32_t p = first; p < last; ++p) {
            const int32_t f = page_table_[pt_index_locked(slot, p)];
            if (f < 0) {
                continue;
            }
            if (detach_owner_locked(static_cast<uint32_t>(f), slot, p)) {
                ++freed;
            } else {
                ++detached;
            }
        }
    }

    bool tail_borrow_allowed_locked(uint64_t bytes_needed, uint32_t& k, std::string& error) const {
        if (!initialized_) {
            error = "UnifiedKvPagePool not initialized";
            return false;
        }
        if (!cfg_.tail_borrow_enabled) {
            error = "BANZ_UNIFIED_KV_TAIL_BORROW is disabled";
            return false;
        }
        if (bytes_needed == 0ULL) {
            error = "bytes_needed must be > 0";
            return false;
        }
        k = frames_for_bytes(bytes_needed, cfg_.page_bytes);
        if (k == 0u || k > cfg_.total_frames) {
            error = "requested contiguous tail region exceeds total pool frames";
            return false;
        }
        if (free_frames_ < k) {
            error = "insufficient free HBM frames for contiguous tail borrow";
            return false;
        }
        return true;
    }

    // The highest window [start, start + k) holding no frame that is already lent out.
    bool find_tail_window_locked(uint32_t k, uint32_t& start) const {
        uint32_t run = 0u;
        for (uint32_t i = cfg_.total_frames; i > 0u; --i) {
            const uint32_t f = i - 1u;
            run = (frames_[f].state == FrameState::TailBorrowed) ? 0u : run + 1u;
            if (run == k) {
                start = f;
                return true;
            }
        }
        return false;
    }

    TailPlan plan_tail_window_locked(uint32_t start, uint32_t k) const {
        TailPlan plan{};
        plan.window_free.reserve(k);
        for (uint32_t f = start; f < start + k; ++f) {
            if (frames_[f].state == FrameState::Allocated) {
                plan.occupied.push_back(f);
            } else if (frames_[f].state == FrameState::Free) {
                plan.window_free.push_back(f);
            }
        }
        return plan;
    }

    void undo_reservations_locked(const TailPlan& plan) {
        for (uint32_t df : plan.dst) {
            free_bitmap_.mark_free(df);
        }
        for (uint32_t wf : plan.window_free) {
            free_bitmap_.mark_free(wf);
        }
    }

    // Reserves the window's free frames first, so every evacuation target popped next lies outside the window.
    bool reserve_evacuation_locked(TailPlan& plan, std::string& error) {
        for (uint32_t wf : plan.window_free) {
            free_bitmap_.mark_used(wf);
        }
        plan.dst.reserve(plan.occupied.size());
        for (size_t i = 0u; i < plan.occupied.size(); ++i) {
            const int32_t dst = free_bitmap_.alloc_lowest();
            if (dst < 0) {
                undo_reservations_locked(plan);
                error = "insufficient free frames outside target tail window for evacuation";
                return false;
            }
            plan.dst.push_back(static_cast<uint32_t>(dst));
        }
        return true;
    }

    // Every physical copy runs before any page table changes; one failed copy rolls the reservations back.
    bool relocate_all_locked(const TailPlan& plan, const CopyFrameFn& relocate, std::string& error) {
        for (size_t i = 0u; i < plan.occupied.size(); ++i) {
            const int32_t src = static_cast<int32_t>(plan.occupied[i]);
            const int32_t dst = static_cast<int32_t>(plan.dst[i]);
            if (!relocate(src, dst, frame_va_locked(src), frame_va_locked(dst), cfg_.page_bytes)) {
                undo_reservations_locked(plan);
                error = "relocate_frame_fn failed during high-frame evacuation";
                return false;
            }
        }
        return true;
    }

    // Moves refcounts and owner sets to the evacuation targets and repoints every owner's page table entry.
    void commit_evacuation_locked(const TailPlan& plan) {
        for (size_t i = 0u; i < plan.occupied.size(); ++i) {
            FrameMeta& src_meta = frames_[plan.occupied[i]];
            FrameMeta& dst_meta = frames_[plan.dst[i]];
            dst_meta.state    = FrameState::Allocated;
            dst_meta.refcount = src_meta.refcount;
            dst_meta.owners   = std::move(src_meta.owners);
            src_meta.owners.clear();
            src_meta.refcount = 0u;
            for (const SlotPageRef& owner : dst_meta.owners) {
                page_table_[pt_index_locked(owner.slot, owner.page)] = static_cast<int32_t>(plan.dst[i]);
            }
        }
        if (!plan.occupied.empty()) {
            ++page_table_gen_;
        }
        tail_evacuations_ += static_cast<uint64_t>(plan.occupied.size());
    }

    TailLease grant_tail_lease_locked(uint32_t start, uint32_t k, uint32_t evacuated) {
        for (uint32_t f = start; f < start + k; ++f) {
            frames_[f].state    = FrameState::TailBorrowed;
            frames_[f].refcount = 0u;
            frames_[f].owners.clear();
        }
        free_frames_     -= k;
        borrowed_frames_ += k;
        ++tail_borrows_;

        TailLease lease{};
        lease.lease_id         = next_lease_id_++;
        lease.start_frame      = start;
        lease.frame_count      = k;
        lease.base_va          = frame_va_locked(static_cast<int32_t>(start));
        lease.bytes_granted    = static_cast<uint64_t>(k) * cfg_.page_bytes;
        lease.evacuated_frames = evacuated;
        lease.active           = true;
        active_leases_.emplace(lease.lease_id, lease);
        return lease;
    }

    bool audit_owners_locked(uint32_t f, std::string* err) const {
        for (const SlotPageRef& owner : frames_[f].owners) {
            if (owner.slot >= cfg_.max_slots || owner.page >= slot_pages_[owner.slot]) {
                return fail(err, "owner out of active slot bounds");
            }
            if (page_table_[pt_index_locked(owner.slot, owner.page)] != static_cast<int32_t>(f)) {
                return fail(err, "reverse-owner / page_table mismatch");
            }
        }
        return true;
    }

    bool audit_one_frame_locked(uint32_t f, FrameCounts& c, std::string* err) const {
        const FrameMeta& m       = frames_[f];
        const bool       bm_free = free_bitmap_.is_free(f);
        if (m.state == FrameState::Free) {
            ++c.free;
            return (bm_free && m.refcount == 0u && m.owners.empty()) ||
                   fail(err, ("Free frame invariant violation at frame " + std::to_string(f)).c_str());
        }
        if (m.state == FrameState::TailBorrowed) {
            ++c.borrowed;
            return (!bm_free && m.refcount == 0u && m.owners.empty()) ||
                   fail(err, ("TailBorrowed frame invariant violation at frame " + std::to_string(f)).c_str());
        }
        if (bm_free || m.refcount == 0u || m.owners.size() != m.refcount) {
            return fail(err, ("Allocated frame invariant violation at frame " + std::to_string(f)).c_str());
        }
        ++c.alloc;
        c.shared += m.refcount > 1u ? 1u : 0u;
        c.refs += m.refcount;
        return audit_owners_locked(f, err);
    }

    bool audit_frames_locked(FrameCounts& c, std::string* err) const {
        for (uint32_t f = 0u; f < cfg_.total_frames; ++f) {
            if (!audit_one_frame_locked(f, c, err)) {
                return false;
            }
        }
        if (c.free != free_frames_ || c.alloc != allocated_frames_ || c.borrowed != borrowed_frames_ ||
            c.shared != shared_frames_ || c.refs != total_refcounts_) {
            return fail(err, "frame summary counters diverged from per-frame state");
        }
        return true;
    }

    bool audit_slot_row_locked(uint32_t s, uint64_t& mapped, std::string* err) const {
        if (slot_pages_[s] != pages_for_tokens(slot_tokens_[s], cfg_.page_tokens)) {
            return fail(err, "slot_pages mismatch against slot_tokens");
        }
        for (uint32_t p = 0u; p < cfg_.max_pages_per_slot; ++p) {
            const int32_t f = page_table_[pt_index_locked(s, p)];
            if (p >= slot_pages_[s] && f != kInvalidFrame) {
                return fail(err, "stale non-negative page_table entry past slot_pages");
            }
            if (p >= slot_pages_[s] || f < 0) {
                continue;
            }
            if (static_cast<uint32_t>(f) >= cfg_.total_frames ||
                frames_[static_cast<size_t>(f)].state != FrameState::Allocated) {
                return fail(err, "page_table points to non-allocated frame");
            }
            ++mapped;
        }
        return true;
    }

    bool audit_page_table_locked(uint64_t& mapped, std::string* err) const {
        for (uint32_t s = 0u; s < cfg_.max_slots; ++s) {
            if (!audit_slot_row_locked(s, mapped, err)) {
                return false;
            }
        }
        return true;
    }

    // Active tail leases are disjoint, cover only lent frames, and sum exactly to borrowed_frames_.
    bool audit_leases_locked(std::string* err) const {
        std::vector<uint8_t> lease_mark(cfg_.total_frames, 0u);
        uint32_t             lease_frames = 0u;
        for (const auto& kv : active_leases_) {
            const TailLease& l = kv.second;
            if (!l.active || l.frame_count == 0u || l.start_frame > cfg_.total_frames ||
                l.frame_count > cfg_.total_frames - l.start_frame) {
                return fail(err, "invalid active tail lease bounds");
            }
            for (uint32_t f = l.start_frame; f < l.start_frame + l.frame_count; ++f) {
                if (lease_mark[f] != 0u || frames_[f].state != FrameState::TailBorrowed) {
                    return fail(err, "overlapping or non-borrowed frame in active tail lease");
                }
                lease_mark[f] = 1u;
            }
            lease_frames += l.frame_count;
        }
        return lease_frames == borrowed_frames_ || fail(err, "sum of active tail lease frames != borrowed_frames");
    }

    // Attaches a newly popped low-first frame `f` (already cleared from free_bitmap_)
    // as a private (refcount = 1) page for `(slot, page_idx)`.
    void attach_fresh_frame_locked(uint32_t f, uint32_t slot, uint32_t page_idx) {
        FrameMeta& m = frames_[f];
        m.state      = FrameState::Allocated;
        m.refcount   = 1u;
        m.owners.clear();
        m.owners.push_back(SlotPageRef{slot, page_idx});
        page_table_[pt_index_locked(slot, page_idx)] = static_cast<int32_t>(f);

        --free_frames_;
        ++allocated_frames_;
        ++total_refcounts_;
        ++mapped_page_entries_;
    }

    // Attaches an already-allocated frame `f` to `(slot, page_idx)` via CoW sharing.
    void attach_shared_frame_locked(uint32_t f, uint32_t slot, uint32_t page_idx) {
        page_table_[pt_index_locked(slot, page_idx)] = static_cast<int32_t>(f);
        if (share_fault_planted()) {
            return;  // test control only: the frame does not know its new owner
        }
        FrameMeta& m = frames_[f];
        if (m.refcount == 1u) {
            ++shared_frames_;
        }
        ++m.refcount;
        m.owners.push_back(SlotPageRef{slot, page_idx});
        ++total_refcounts_;
        ++mapped_page_entries_;
    }

    // Detaches `(slot, page_idx)` from allocated frame `f`. Returns true if the
    // physical HBM frame transitioned to Free (`refcount == 0`).
    bool detach_owner_locked(uint32_t f, uint32_t slot, uint32_t page_idx) {
        FrameMeta& m = frames_[f];
        page_table_[pt_index_locked(slot, page_idx)] = kInvalidFrame;
        const auto it = std::find_if(m.owners.begin(), m.owners.end(), [&](const SlotPageRef& o) {
            return o.slot == slot && o.page == page_idx;
        });
        if (it == m.owners.end() && share_fault_planted()) {
            return false;  // test control only: an uncounted owner lets go of nothing
        }
        if (it != m.owners.end()) {
            *it = m.owners.back();
            m.owners.pop_back();
        }
        if (m.refcount == 2u) {
            --shared_frames_;
        }
        --m.refcount;
        --total_refcounts_;
        --mapped_page_entries_;
        if (m.refcount != 0u) {
            return false;
        }
        m.state = FrameState::Free;
        m.owners.clear();
        free_bitmap_.mark_free(f);
        --allocated_frames_;
        ++free_frames_;
        return true;
    }

    // O(1) strict invariant verification executed on every mutating operation:
    //   1. allocated_frames + free_frames + borrowed_frames == total_frames
    //   2. total_refcounts == mapped_page_entries == allocated_frames + cow_saved_frames
    //   3. free_bitmap_.free_count() == free_frames_
    bool verify_fast_invariants_locked(std::string* err = nullptr) const {
        const uint64_t frame_sum = static_cast<uint64_t>(allocated_frames_) +
                                   static_cast<uint64_t>(free_frames_) +
                                   static_cast<uint64_t>(borrowed_frames_);
        if (frame_sum != static_cast<uint64_t>(cfg_.total_frames)) {
            return fail(err, "invariant failure: allocated + free + borrowed != total_frames");
        }
        if (free_bitmap_.free_count() != free_frames_) {
            return fail(err, "invariant failure: free_bitmap.free_count() != free_frames");
        }
        if (total_refcounts_ != mapped_page_entries_) {
            return fail(err, "invariant failure: sum(refcounts) != mapped_page_entries");
        }
        if (total_refcounts_ < static_cast<uint64_t>(allocated_frames_)) {
            return fail(err, "invariant failure: sum(refcounts) < allocated_frames");
        }
        if (shared_frames_ > allocated_frames_) {
            return fail(err, "invariant failure: shared_frames > allocated_frames");
        }
        if (shared_frames_ == 0u && total_refcounts_ != static_cast<uint64_t>(allocated_frames_)) {
            return fail(err, "invariant failure: unshared pool has sum(refcounts) != allocated_frames");
        }
        return true;
    }

    mutable std::mutex                      mu_;
    bool                                    initialized_          = false;
    UnifiedKvPoolConfig                     cfg_{};
    LowFirstFrameBitmap                     free_bitmap_;
    HostSlabTracker                         host_slabs_;
    std::vector<FrameMeta>                  frames_;
    std::vector<int32_t>                    page_table_;
    std::vector<uint32_t>                   slot_tokens_;
    std::vector<uint32_t>                   slot_pages_;
    std::unordered_map<uint64_t, TailLease> active_leases_;

    uint32_t free_frames_          = 0u;
    uint32_t allocated_frames_     = 0u;
    uint32_t borrowed_frames_      = 0u;
    uint32_t shared_frames_        = 0u;
    uint64_t total_refcounts_      = 0ULL;
    uint64_t mapped_page_entries_  = 0ULL;
    uint64_t cow_materializations_ = 0ULL;
    uint64_t tail_borrows_         = 0ULL;
    uint64_t tail_returns_         = 0ULL;
    uint64_t tail_evacuations_     = 0ULL;
    uint64_t next_lease_id_        = 1ULL;
    uint64_t page_table_gen_       = 0ULL;
};

} // namespace banz::kvpool
