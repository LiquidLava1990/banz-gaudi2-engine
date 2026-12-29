// SPDX-License-Identifier: Apache-2.0
#pragma once
// Prepared images of short lived chains (stage_image.hpp), kept where the card runs them: each image lies in a slice of
// host_shared memory (host_ecb_arena.hpp) from its first launch on, and a launch of the same shape writes only the words
// that change, in place. host_shared is ordinary cached memory the card reads coherently, so in place means plain stores
// and no copy of the image.
//
// THE REUSE RULE. The card reads an image while its chain runs, so an image may be written again only when its last
// launch is proven done: the compute completion counter has reached that launch's target. take() writes an image only
// then, else it counts a busy image and gives none (the caller compiles as before, nothing waits). The same rule guards
// a slice that changes hands. Between take() and launched() an image counts as in flight, so a launch whose target was
// never told is never written again.
//
// A caller's key only finds a candidate; StageImage::matches() decides. A list with no image is kept by want() and
// built by prepare(), which the caller runs when the host waits anyway; one list is kept at a time. A list that was
// refused stays known and is not built again.

#include "banz/core/chain/chain_math.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/stage_image.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::chain {

struct StageStoreStats {
    uint64_t hits     = 0u;
    uint64_t misses   = 0u;  // no image of this shape
    uint64_t busy     = 0u;  // an image was there, its last launch not proven done
    uint64_t prepared = 0u;
    uint64_t refused  = 0u;  // lists no image can stand in for
    uint64_t no_room  = 0u;  // images built with no slice to lie in
};

class StageStore {
public:
    using Ops = std::vector<::ge::ChainOpSpec>;

    explicit StageStore(size_t max_images) : cap_(max_images == 0u ? 1u : max_images) {}

    // The memory of the images; the caller opens it (init_scal on a card, init_cpu in tests) before prepare().
    ::banz::core::HostEcbArena& arena() noexcept { return arena_; }

    // The chain to launch `ops` with, its image patched to their addresses, or nullptr: compile as before. The caller
    // tells the launch's completion target with launched(), or not_launched(). done(target): is that launch over?
    template <class Done>
    const ::ge::PreparedChain* take(uint64_t key, const Ops& ops, Done&& done) {
        const auto it = by_key_.find(key);
        if (it == by_key_.end() || !it->second->image.matches(ops)) return ++stats_.misses, nullptr;
        Entry& e = *it->second;
        if (!idle(e, done)) return ++stats_.busy, nullptr;
        e.image.patch_at(ops, e.slice.host_ptr);
        e.target = kInFlight;
        taken_   = &e;
        order_.splice(order_.begin(), order_, it->second);
        ++stats_.hits;
        return &e.chain;
    }

    void launched(uint64_t target) noexcept {
        if (taken_ != nullptr) taken_->target = target;
        taken_ = nullptr;
    }
    // The card never saw the chain take() gave: its image is as idle as before.
    void not_launched() noexcept { launched(0u); }

    // Bytes of the image take() gave last, for a check against a fresh compile.
    bool taken_equals(const ::ge::CompiledChainImages& c) const noexcept {
        if (taken_ == nullptr || c.tpc_img.size() != taken_->chain.tpc_image_bytes ||
            c.mme_img.size() != taken_->chain.mme_image_bytes) {
            return false;
        }
        return std::memcmp(taken_->slice.host_ptr, c.tpc_img.data(), c.tpc_img.size()) == 0 &&
               std::memcmp(taken_->slice.host_ptr + aligned(c.tpc_img.size()), c.mme_img.data(), c.mme_img.size()) == 0;
    }

    void want(uint64_t key, const Ops& ops) {
        if (key == 0u || pending_key_ != 0u) return;
        const auto it = by_key_.find(key);
        if (it != by_key_.end() && it->second->refused) return;
        pending_     = ops;
        pending_key_ = key;
    }

    bool pending() const noexcept { return pending_key_ != 0u; }

    // Builds the kept list's image and places it. `owner` gives the card's facts (owner_scal, owner_instance_id,
    // kernel_epoch). True when the image is ready.
    template <class Compile, class Done>
    bool prepare(const ::ge::PreparedChain& owner, Compile&& compile, Done&& done) {
        if (pending_key_ == 0u) return false;
        const uint64_t key = std::exchange(pending_key_, 0u);
        StageImage     image;
        const bool     ok = image.build(pending_, compile, &last_refusal_);
        Entry* const   e  = entry(key, done);
        if (e == nullptr) return ++stats_.busy, false;
        e->image   = StageImage{};  // from here on its slice may go to another image
        e->refused = !ok;
        if (!ok) return ++stats_.refused, false;
        const ::ge::CompiledChainImages& c = image.compiled();
        if (!place(*e, aligned(c.tpc_img.size()) + c.mme_img.size(), done)) return ++stats_.no_room, false;
        put(*e, owner, c);
        image.drop_bytes();
        e->image = std::move(image);
        ++stats_.prepared;
        return true;
    }

    // No image answers any more (the kernels they name were loaded anew); slices stay, still under the reuse rule.
    void forget() {
        for (Entry& e : order_) {
            e.image   = StageImage{};
            e.refused = false;
        }
        pending_key_ = 0u;
    }

    size_t                 size() const noexcept { return order_.size(); }
    const StageStoreStats& stats() const noexcept { return stats_; }
    const std::string&     last_refusal() const noexcept { return last_refusal_; }

private:
    static constexpr uint64_t kInFlight = std::numeric_limits<uint64_t>::max();
    static constexpr size_t   kGrain    = 8192u;  // slices come in these steps, so that they fit the next image too

    struct Entry {
        uint64_t                   key     = 0u;
        bool                       refused = false;
        uint64_t                   target  = 0u;  // completion target of the last launch; 0: none
        ::banz::core::HostEcbSlice slice;
        ::ge::PreparedChain        chain;
        StageImage                 image;
    };
    using Order = std::list<Entry>;

    static size_t aligned(size_t bytes) noexcept {
        return static_cast<size_t>(::banz::core::chain_align_up(bytes, ::ge::kEcbChunkBytes));
    }

    // The reuse rule. A counter only grows, so a target at or below a proven one needs no look.
    template <class Done>
    bool idle(const Entry& e, Done&& done) {
        if (e.target <= proven_) return true;
        if (e.target == kInFlight || !done(e.target)) return false;
        proven_ = e.target;
        return true;
    }

    // The entry of `key`, free to be written: its own, or a new one (at the cap in place of the least recently used
    // idle one). nullptr when the card may still read what would be overwritten.
    template <class Done>
    Entry* entry(uint64_t key, Done&& done) {
        const auto it = by_key_.find(key);
        if (it != by_key_.end()) return idle(*it->second, done) ? &*it->second : nullptr;
        if (order_.size() >= cap_ && !evict(0u, done)) return nullptr;
        order_.emplace_front();
        order_.front().key = key;
        by_key_[key]       = order_.begin();
        return &order_.front();
    }

    // Drops the least recently used idle entry whose slice holds `bytes`; its slice becomes free.
    template <class Done>
    bool evict(size_t bytes, Done&& done, const Entry* keep = nullptr) {
        for (auto it = order_.end(); it != order_.begin();) {
            --it;
            if (&*it == keep || it->slice.bytes < bytes || !idle(*it, done)) continue;
            if (it->slice.valid()) free_.push_back(it->slice);
            by_key_.erase(it->key);
            order_.erase(it);
            return true;
        }
        return false;
    }

    // Gives `e` a slice of at least `bytes`: its own, a free one, new memory, or that of the least recently used one.
    template <class Done>
    bool place(Entry& e, size_t bytes, Done&& done) {
        if (e.slice.valid() && e.slice.bytes >= bytes) return true;
        if (e.slice.valid()) free_.push_back(std::exchange(e.slice, {}));
        if (from_free(e, bytes)) return true;
        if (!arena_full_) {
            e.slice     = arena_.alloc(static_cast<size_t>(::banz::core::chain_align_up(bytes, kGrain)));
            arena_full_ = !e.slice.valid();
            if (!arena_full_) return true;
        }
        return evict(bytes, done, &e) && from_free(e, bytes);
    }

    // The smallest free slice that holds `bytes`.
    bool from_free(Entry& e, size_t bytes) {
        size_t best = free_.size();
        for (size_t i = 0u; i < free_.size(); ++i) {
            if (free_[i].bytes >= bytes && (best == free_.size() || free_[i].bytes < free_[best].bytes)) best = i;
        }
        if (best == free_.size()) return false;
        e.slice = std::exchange(free_[best], free_.back());
        free_.pop_back();
        return true;
    }

    // Copies the image into the entry's slice and names it for the launch: the TPC part, then the matrix engine part.
    static void put(Entry& e, const ::ge::PreparedChain& owner, const ::ge::CompiledChainImages& c) {
        const size_t mme_off = aligned(c.tpc_img.size());
        std::memcpy(e.slice.host_ptr, c.tpc_img.data(), c.tpc_img.size());
        std::memcpy(e.slice.host_ptr + mme_off, c.mme_img.data(), c.mme_img.size());
        ::ge::PreparedChain& p = e.chain;
        p                      = ::ge::PreparedChain{};
        p.owner_scal           = owner.owner_scal;
        p.owner_instance_id    = owner.owner_instance_id;
        p.kernel_epoch         = owner.kernel_epoch;
        p.op_count             = c.op_count;
        p.tpc_op_count         = c.tpc_op_count;
        p.mme_op_count         = c.mme_op_count;
        p.barrier_count        = c.barrier_count;
        p.in_chain_sob_reset   = c.in_chain_sob_reset;
        p.used_sobs            = c.used_sobs;
        p.tpc_exec_dev_va      = c.tpc_img.empty() ? 0ULL : e.slice.dev_va;
        p.tpc_dyn_core_addr    = e.slice.core_addr;
        p.tpc_stat_chunks      = c.tpc_stat_chunks;
        p.tpc_eng_off_chunks   = c.tpc_eng_off_chunks;
        p.tpc_single_static    = c.tpc_single_static;
        p.tpc_image_bytes      = static_cast<uint32_t>(c.tpc_img.size());
        p.mme_exec_dev_va      = c.mme_img.empty() ? 0ULL : e.slice.dev_va + mme_off;
        p.mme_dyn_core_addr    = e.slice.core_addr + static_cast<uint32_t>(mme_off);
        p.mme_stat_chunks      = c.mme_stat_chunks;
        p.mme_eng_off_chunks   = c.mme_eng_off_chunks;
        p.mme_single_static    = c.mme_single_static;
        p.mme_image_bytes      = static_cast<uint32_t>(c.mme_img.size());
    }

    size_t                                        cap_;
    ::banz::core::HostEcbArena                    arena_;
    bool                                          arena_full_ = false;
    std::vector<::banz::core::HostEcbSlice>       free_;
    Order                                         order_;  // most recently used first
    std::unordered_map<uint64_t, Order::iterator> by_key_;
    Entry*                                        taken_  = nullptr;
    uint64_t                                      proven_ = 0u;  // the highest target known done
    Ops                                           pending_;
    uint64_t                                      pending_key_ = 0u;
    StageStoreStats                               stats_;
    std::string                                   last_refusal_;
};

}  // namespace banz::core::chain
