// SPDX-License-Identifier: Apache-2.0
#pragma once
// Stage 1 of the many row expert loop launched from a prepared image (BANZ_CORE_PATCHED_STAGE1, off by default). Stage 1
// is the first chain after the route read, so the cards wait for its compile; its shape repeats from layer to layer, only
// addresses change. On a hit the image of that shape (banz/core/chain/stage_store.hpp, in card visible memory) gets the
// new addresses and is launched; on a miss, or while the card may still read the image, the caller compiles as before,
// and prepare() builds the image while the host waits for a later layer's route.
//
//   0 off   1 on   2 on, and every hit is compiled anew as well and compared (with 1: the first kCheckedHits hits of a
//                    start); a difference is counted, said, and the compiled chain runs in its place
// With 1 or 2 the caller also orders the plan's resident groups last and rounds the gather up to whole classes of rows
// (stage1_shape.hpp), so that shapes repeat.

#include "banz/core/ab_switch.hpp"
#include "banz/core/chain/stage_store.hpp"
#include "banz/core/chain/chain_record.hpp"
#include "banz/core/experts/stage1_shape.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kPatchedStage1Env = "BANZ_CORE_PATCHED_STAGE1";
inline constexpr uint32_t    kStage1GatherStep = 64u;

inline bool parse_patched_stage1(const std::string& text, uint32_t& out) {
    return ab::parse_u32(text, out) && out <= 2u;
}
inline ab::Live<uint32_t> g_patched_stage1{kPatchedStage1Env, parse_patched_stage1};

// 0 with the switch unset, on any other text, and in builds or runs that must see every chain compiled.
inline uint32_t patched_stage1_mode() {
#ifdef BANZ_DEVICE_TIMELINE
    return 0u;
#else
    static const uint32_t own = [] {
        const char* v   = std::getenv(kPatchedStage1Env);
        uint32_t    out = 0u;
        return v != nullptr && parse_patched_stage1(v, out) ? out : 0u;
    }();
    const uint32_t mode = g_patched_stage1.pick(own);
    return mode != 0u && ::ge::chain_record::on() ? 0u : mode;
#endif
}

// `key` with the facts of the caller's buffers mixed in; 0 stays 0 (no image).
inline uint64_t stage1_key_with(uint64_t key, std::initializer_list<uint64_t> facts) noexcept {
    if (key == 0u) return 0u;
    for (uint64_t f : facts) key = stage1_detail::mix(key, f);
    return key == 0u ? 1u : key;
}

// Marks the plan's experts whose weights are resident.
template <class Resident>
void mark_resident(const SlotPlan& plan, uint32_t n_slots, std::vector<uint8_t>& flags, Resident&& resident) {
    flags.assign(n_slots, 0u);
    for (const SlotRun& g : plan.groups) {
        if (g.local_e < n_slots && resident(g.local_e)) flags[g.local_e] = 1u;
    }
}

// Card visible memory for images, at most `max_bytes` in steps of `slab_bytes`, counted in the card's chain pool budget.
inline bool open_image_memory(::ge::DirectScalCard& dev, ::banz::core::HostEcbArena& arena, size_t slab_bytes,
                              size_t max_bytes, std::string* err) {
    arena.set_budget(dev.chain_pool_budget());
    return arena.init_scal(dev.scal_handle(), slab_bytes, err, max_bytes);
}

// `Card` is ::ge::DirectScalCard, or a stand in for host tests with an open_image_memory of its own.
template <class Card>
class Stage1Images {
public:
    using Ops = std::vector<::ge::ChainOpSpec>;

    // Launches `ops` from the image of `key` after the table copy `table_copy` (0: none pending; set to 0 once it is
    // done). False: the caller compiles and launches `ops` itself, exactly as without images.
    bool launch(Card& dev, uint64_t key, const Ops& ops, const ::ge::ChainBuildOptions& opts, uint64_t& table_copy) {
        if (key == 0u || !bind(dev)) return false;
        const auto  t0 = Clock::now();
        const auto* p  = store_->take(key, ops, done_on(dev));
        if (p == nullptr) {
            opts_ = opts;
            store_->want(key, ops);
            return false;
        }
        const auto t1 = Clock::now();
        if ((checked_ < kCheckedHits || patched_stage1_mode() == 2u) && !check_hit(dev, ops, opts)) return store_->not_launched(), false;
        const auto t2 = Clock::now();
        if (table_copy != 0u) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, table_copy, 5000.0, nullptr)) return store_->not_launched(), false;
            table_copy = 0u;
        }
        const auto t3 = Clock::now();
        // A launch that fails tells no target: the card may have seen it, so the image is never written again.
        if (!dev.launch_chain_async(*p, nullptr)) return false;
        store_->launched(dev.last_async_chain_target());
        hit_us_ += us(t0, t1) + us(t3, Clock::now());
        copy_us_ += us(t2, t3);
        note_layer(dev);
        return true;
    }

    // The host time of a launch the caller compiled itself, for the [STATS] line.
    void note_compiled(Card& dev, double micros) {
        ++compiled_;
        compiled_us_ += micros;
        note_layer(dev);
    }

    // Builds the image of the last miss. To be called when the host waits for the card anyway.
    void prepare(Card& dev) {
        if (store_ == nullptr || !store_->pending() || !bind(dev) || !open_memory(dev)) return;
        const auto          t0 = Clock::now();
        ::ge::PreparedChain owner{};
        owner.owner_scal        = dev.scal_handle();
        owner.owner_instance_id = dev.scal_instance_id();
        owner.kernel_epoch      = dev.kernel_epoch();
        store_->prepare(
            owner,
            [&](const Ops& ops, ::ge::CompiledChainImages& out, std::string* err) {
                return dev.compile_temp_images(ops, opts_, out, err);
            },
            done_on(dev));
        prepare_us_ += us(t0, Clock::now());
    }

    // Drops every image and its memory; the card must be open and idle.
    void clear() {
        if (store_ != nullptr && layers() != 0u) say();
        store_.reset();
    }

    const chain::StageStoreStats* stats() const noexcept { return store_ != nullptr ? &store_->stats() : nullptr; }
    uint64_t                      checked() const noexcept { return checked_; }
    uint64_t                      wrong() const noexcept { return wrong_; }

private:
    using Clock = std::chrono::steady_clock;

    static constexpr size_t   kMaxImages = 1024u;
    static constexpr size_t   kSlabBytes = 16u << 20u;
    static constexpr size_t   kMaxBytes  = 64u << 20u;
    static constexpr uint64_t kCheckedHits = 2000u;
    static constexpr uint64_t kFirstLine = 2000u, kEveryLine = 20000u;  // layers

    static double us(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    }
    static auto done_on(Card& dev) {
        return [&dev](uint64_t target) { return dev.compute_done(target); };
    }

    // The store of this opening of the card; images made before a kernel was loaded anew are forgotten. False when the
    // card gave no memory for images.
    bool bind(Card& dev) {
        if (store_ == nullptr || instance_ != dev.scal_instance_id()) {
            store_    = std::make_unique<chain::StageStore>(kMaxImages);
            instance_ = dev.scal_instance_id();
            epoch_    = dev.kernel_epoch();
            no_memory_ = opened_ = false;
        }
        if (epoch_ != dev.kernel_epoch()) {
            store_->forget();
            epoch_ = dev.kernel_epoch();
        }
        return !no_memory_;
    }

    bool open_memory(Card& dev) {
        if (opened_) return true;
        std::string err;
        opened_    = open_image_memory(dev, store_->arena(), kSlabBytes, kMaxBytes, &err);
        no_memory_ = !opened_;
        if (no_memory_) std::fprintf(stderr, "[WARN] prepared stage 1 images off: %s\n", err.c_str());
        return opened_;
    }

    bool check_hit(Card& dev, const Ops& ops, const ::ge::ChainBuildOptions& opts) {
        const bool first = checked_++ == 0u;
        if (dev.compile_temp_images(ops, opts, fresh_, nullptr) && store_->taken_equals(fresh_)) {
            if (first) {
                std::fprintf(stderr, "[INFO] prepared stage 1 on module %u: first launch from an image, equal to its "
                                     "compile, %zu bytes\n",
                             dev.module_id(), fresh_.tpc_img.size() + fresh_.mme_img.size());
            }
            return true;
        }
        if (wrong_++ == 0u) std::fprintf(stderr, "[ERROR] prepared stage 1 image differs from its compile: compiled\n");
        return false;
    }

    uint64_t layers() const { return store_->stats().hits + compiled_; }
    void     note_layer(Card& dev) {
        const uint64_t n = layers();
        module_          = dev.module_id();
        if (n == kFirstLine || n % kEveryLine == 0u) say();
    }

    void say() const {
        const chain::StageStoreStats& s = store_->stats();
        const auto a = [](double sum, uint64_t n) { return n != 0u ? sum / static_cast<double>(n) : 0.0; };
        std::fprintf(stderr,
                     "[STATS] prepared stage 1 on module %u: layers=%llu hits=%llu misses=%llu busy=%llu | us a layer: "
                     "hit=%.1f (table copy wait %.1f) compiled=%.1f | images=%zu MiB=%zu prepared=%llu us=%.0f "
                     "refused=%llu no_room=%llu checked=%llu wrong=%llu\n",
                     module_, ull(layers()), ull(s.hits), ull(s.misses), ull(s.busy), a(hit_us_, s.hits),
                     a(copy_us_, s.hits), a(compiled_us_, compiled_), store_->size(),
                     store_->arena().capacity_bytes() >> 20u, ull(s.prepared), a(prepare_us_, s.prepared),
                     ull(s.refused), ull(s.no_room), ull(checked_), ull(wrong_));
    }
    static unsigned long long ull(uint64_t v) noexcept { return v; }

    std::unique_ptr<chain::StageStore> store_;
    ::ge::ChainBuildOptions            opts_{};
    ::ge::CompiledChainImages          fresh_;
    uint64_t                           instance_ = 0u, epoch_ = 0u, compiled_ = 0u, checked_ = 0u, wrong_ = 0u;
    uint32_t                           module_ = 0u;
    bool                               opened_ = false, no_memory_ = false;
    double                             hit_us_ = 0.0, copy_us_ = 0.0, compiled_us_ = 0.0, prepare_us_ = 0.0;
};

}  // namespace banz::core::experts
