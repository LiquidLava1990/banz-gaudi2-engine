// Test helper: one number for a launch list, over every field of every launch (order, slots, waits, barriers, flags,
// kernel, grid, tensors, SRFs, matrix addresses and footprint). A matrix template counts by its place in the bank it
// comes from, so two trees with the same bank compare. Also fills plain blocks of addresses with distinct values.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace launch_hash {

inline constexpr uint64_t kSeed = 1469598103934665603ULL;

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
    return h * 0xFF51AFD7ED558CCDULL;
}

inline uint64_t mix_ranges(uint64_t h, const ::ge::ChainOpSpec& op) noexcept {
    for (const auto* list : {&op.mme_b2b_reads, &op.mme_b2b_writes}) {
        for (const auto& r : *list) h = mix(mix(h, r.lo), r.hi);
    }
    return mix(mix(mix(h, op.mme_b2b_read_count), op.mme_b2b_write_count), op.mme_b2b_footprint_valid ? 1u : 0u);
}

inline uint64_t mix_tpc(uint64_t h, const ::ge::TpcLaunchParams& p) noexcept {
    h = mix(mix(mix(h, p.kernel_text_hbm_va), p.code_hash), p.small_vlm ? 1u : 0u);
    for (uint32_t i = 0u; i < 5u; ++i) h = mix(mix(h, p.grid_size[i]), p.box_size[i]);
    h = mix(h, p.tensors.size());
    static_assert(sizeof(::ge::BlockTpcTensor) % 4u == 0u);
    for (const auto& t : p.tensors) {
        uint32_t w[sizeof(::ge::BlockTpcTensor) / 4u];
        std::memcpy(w, &t, sizeof(w));
        for (uint32_t v : w) h = mix(h, v);
    }
    h = mix(h, p.srfs.size());
    for (uint32_t s : p.srfs) h = mix(h, s);
    return h;
}

inline uint64_t of(const std::vector<::ge::ChainOpSpec>& ops, const void* bank, uint64_t h = kSeed) {
    h = mix(h, ops.size());
    for (const auto& op : ops) {
        const auto at = op.mme_tmpl == nullptr ? 0LL : 1LL + (reinterpret_cast<const char*>(op.mme_tmpl) - static_cast<const char*>(bank));
        for (uint64_t v : {uint64_t(op.engine_group), uint64_t(op.kind), uint64_t(op.wait_before), uint64_t(op.signal_after),
                           uint64_t(op.tpc_start_engine), uint64_t(op.flags), uint64_t(op.signal_sob_slot),
                           uint64_t(op.wait_sob_mask), uint64_t(at), op.mme_addr_a, op.mme_addr_b, op.mme_addr_c,
                           op.mme_addr_cout1, uint64_t(op.row_balance.lane) << 8u | op.row_balance.peer_rows, uint64_t(op.row_balance.mode),
                           uint64_t(op.mme_engine_mask), uint64_t(op.dyn_qman_off[0]), uint64_t(op.dyn_qman_off[1]),
                           uint64_t(op.dyn_qman_size[0]), uint64_t(op.dyn_qman_size[1]), uint64_t(op.dyn_tpc_qman_off),
                           uint64_t(op.dyn_tpc_qman_size), uint64_t(op.wave_op9 != nullptr),
                           uint64_t(op.roce_inchain_ar != nullptr)}) {
            h = mix(h, v);
        }
        h = mix_ranges(mix_tpc(h, op.tpc), op);
    }
    return h;
}

// Distinct 1 MiB spaced addresses for every uint64_t in [first, end).
inline void fill_vas(uint64_t* first, const uint64_t* end, uint64_t& next) noexcept {
    for (; first < end; ++first, next += 0x100000ULL) *first = next;
}

struct Group {
    uint64_t hash  = kSeed;
    uint64_t lists = 0u, launches = 0u;
};

// The groups of a run against the frozen table; `--print` writes the table, `--all` every single list.
class Book {
  public:
    explicit Book(bool all) : all_(all) {}
    void add(const std::string& group, const std::string& name, const std::vector<::ge::ChainOpSpec>& ops, const void* bank,
             uint64_t seed = kSeed) {
        add(group, name, of(ops, bank, seed), ops.size());
    }
    // One value that is not a launch list (a queue image, a refusal) under its own group.
    void add(const std::string& group, const std::string& name, uint64_t one, uint64_t launches) {
        Group& g = groups_[group];
        g.hash   = mix(g.hash, one);
        g.launches += launches;
        ++g.lists;
        if (all_) {
            std::printf("%s | %s | %llu | %016llx\n", group.c_str(), name.c_str(), static_cast<unsigned long long>(launches),
                        static_cast<unsigned long long>(one));
        }
    }
    void print() const {
        for (const auto& [n, g] : groups_) {
            std::printf("    {\"%s\", 0x%016llxULL, %lluu, %lluu},\n", n.c_str(), static_cast<unsigned long long>(g.hash),
                        static_cast<unsigned long long>(g.lists), static_cast<unsigned long long>(g.launches));
        }
    }
    struct Frozen {
        const char* group;
        uint64_t    hash, lists, launches;
    };
    template <size_t N>
    int check(const Frozen (&want)[N]) const {
        int bad = groups_.size() == N ? 0 : 1;
        uint64_t lists = 0u, launches = 0u;
        for (const Frozen& w : want) {
            const auto it = groups_.find(w.group);
            const bool ok = it != groups_.end() && it->second.hash == w.hash && it->second.lists == w.lists &&
                            it->second.launches == w.launches;
            if (!ok) std::fprintf(stderr, "FAIL: %s differs from the frozen launch lists\n", w.group), ++bad;
            lists += w.lists, launches += w.launches;
        }
        std::printf("%zu groups, %llu lists, %llu launches, %d differ\n", N, static_cast<unsigned long long>(lists),
                    static_cast<unsigned long long>(launches), bad);
        return bad == 0 ? 0 : 1;
    }

  private:
    bool                         all_ = false;
    std::map<std::string, Group> groups_;
};

}  // namespace launch_hash
