#pragma once
// Core part launch, any model and card layout (sheet core/sheets/core_launch_interface.md): a part that runs its own
// kernels (a start up oracle, a sampler, a copy) names the kernel, binds tensors, scalars and a grid, and runs it in
// one of three ways, all through the LaunchPort the step executor already uses, so a recording port checks it on CPU
// and DirectScalLaunchPort runs it on a card: run_sync (staged each call), run_prepared (the owner's prepared launch
// cache, then a bounds checked raw launch on a miss) and join_chain (the launch becomes an op of the step chain the
// caller is building; the chain's owner launches and waits). No second way to launch: this only builds
// TpcLaunchParams and calls LaunchPort. fingerprint gives a dry run one line a launch that any changed byte shows.
#include "banz/launch_port.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::part_launch {

// A kernel image on the card: from the registry (find) or from a part's own loaded file.
struct KernelRef {
    std::string name;
    uint64_t    text_va   = 0u;
    bool        small_vlm = false;
    uint64_t    code_hash = 0u;  // 0: not recorded on the launch (as the hand built launches did)

    bool valid() const noexcept { return text_va != 0u; }
};

// The registry's loaded kernel `name`, or an empty ref carrying the name.
inline KernelRef find(const ::ge::TpcKernelRegistry& registry, const std::string& name) {
    const ::ge::TpcKernelSlot* slot = registry.find(name);
    if (slot == nullptr || !slot->loaded) return KernelRef{name, 0u, false, 0u};
    return KernelRef{name, slot->hbm_va, slot->image.small_vlm, 0u};
}

// Members on grid axes 0 and 1; the longer axis is split into boxes over `num_tpcs` TPCs.
struct Grid {
    uint32_t axis0 = 1u;
    uint32_t axis1 = 1u;
};

// One launch of `k`: its tensors and scalars, the grid, and box rows of ceil(members / num_tpcs) on the grid's long
// axis (axis 1 when it has more than one member). A TPC count of 0 leaves the boxes at 0, which every mode refuses.
inline ::ge::TpcLaunchParams bind(const KernelRef& k, std::vector<::ge::BlockTpcTensor> tensors,
                                  std::vector<uint32_t> srfs, Grid grid, uint32_t num_tpcs) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = k.text_va;
    p.small_vlm          = k.small_vlm;
    p.code_hash          = k.code_hash;
    p.tensors            = std::move(tensors);
    p.srfs               = std::move(srfs);
    p.grid_size[0]       = grid.axis0;
    p.grid_size[1]       = grid.axis1;
    const uint32_t members = std::max(grid.axis0, grid.axis1);
    p.box_size[grid.axis1 > 1u ? 1 : 0] = num_tpcs == 0u ? 0u : (members + num_tpcs - 1u) / num_tpcs;
    return p;
}

// Why a bound launch must not reach the card, or nullptr when it may. The one rule for every mode.
inline const char* refusal(const ::ge::TpcLaunchParams& p) noexcept {
    if (p.kernel_text_hbm_va == 0u) return "kernel not loaded";
    if (p.box_size[0] == 0u || p.box_size[1] == 0u) return "box of 0";
    return nullptr;
}

// FNV-1a over every byte a launch hands the card (kernel, code hash, flags, rate tokens, coordinates, grid, boxes,
// scalars, tensors), for dry launch lines: equal prints are the same launch, one changed byte changes the print.
inline uint64_t fingerprint(const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t   h   = 1469598103934665603ull;
    const auto mix = [&h](const void* data, size_t bytes) {
        const auto* b = static_cast<const unsigned char*>(data);
        for (size_t i = 0u; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    const uint8_t  flags[3] = {uint8_t(p.small_vlm ? 1u : 0u), p.wr_rate_limit_rst_token, p.rd_rate_limit_rst_token};
    const uint64_t counts[2] = {p.srfs.size(), p.tensors.size()};
    mix(&p.kernel_text_hbm_va, sizeof p.kernel_text_hbm_va);
    mix(&p.code_hash, sizeof p.code_hash);
    mix(flags, sizeof flags);
    mix(p.base_cord, sizeof p.base_cord);
    mix(p.grid_size, sizeof p.grid_size);
    mix(p.box_size, sizeof p.box_size);
    mix(counts, sizeof counts);
    mix(p.srfs.data(), p.srfs.size() * sizeof(uint32_t));
    mix(p.tensors.data(), p.tensors.size() * sizeof(::ge::BlockTpcTensor));
    return h;
}

// The owner's prepared launch cache for run_prepared: `lookup` gives the cached image for a launch (a hit, or one it
// builds now, the owner's choice) or nullptr; `raw_ok` is the owner's bounds check before a raw launch on a miss,
// asked with the part's name. Either may be empty: no cache launches raw, no check skips it.
struct Prepared {
    std::function<const ::ge::PreparedLaunch*(const ::ge::TpcLaunchParams&)> lookup;
    std::function<bool(const ::ge::TpcLaunchParams&, const char*)>         raw_ok;
};

// Joins a bound launch to the step chain being built: the op shell (waits, signal slot, flags) takes the launch as
// its TPC launch. A refused launch joins nothing, and the chain's builder gives up the chain as it did by hand.
inline bool join_chain(std::vector<::ge::ChainOpSpec>& ops, ::ge::ChainOpSpec shell, ::ge::TpcLaunchParams p) {
    if (refusal(p) != nullptr) return false;
    shell.tpc = std::move(p);
    ops.push_back(std::move(shell));
    return true;
}

struct Stats {
    uint64_t launches = 0u;  // handed to the port
    uint64_t prepared = 0u;  // of them, prepared relaunches that ran
    uint64_t refused  = 0u;  // stopped before the port (no kernel, no box, the owner's bounds check)
    uint64_t failed   = 0u;  // the port said no
};

// Runs bound launches on one card's port and counts them; errors name the part.
class Launcher {
public:
    // A dry run's printer: takes each launch that passes the refusal rule instead of the card.
    using DrySink = std::function<void(const ::ge::TpcLaunchParams&, const char*)>;

    explicit Launcher(LaunchPort& port) noexcept : port_(port) {}

    // Dry mode (no card, fake addresses): every launch goes to `sink`, never to the port, the owner's cache or its
    // bounds check. An empty sink ends dry mode.
    void set_dry(DrySink sink) { dry_ = std::move(sink); }

    bool run_sync(const ::ge::TpcLaunchParams& p, const char* part, std::string& err) {
        if (const char* why = refusal(p)) return refuse(part, why, err);
        ++stats_.launches;
        if (dry_) {
            dry_(p, part);
            return true;
        }
        std::string why;
        return port_.launch_tpc_sync(p, nullptr, &why) || fail(part, why, err);
    }

    // A cache hit relaunches the prepared image; a miss passes the owner's bounds check, then launches raw. A failed
    // relaunch is not retried raw.
    bool run_prepared(const ::ge::TpcLaunchParams& p, const char* part, const Prepared& cache, std::string& err) {
        if (const char* why = refusal(p)) return refuse(part, why, err);
        if (dry_) return run_sync(p, part, err);
        const ::ge::PreparedLaunch* image = cache.lookup ? cache.lookup(p) : nullptr;
        if (image == nullptr) {
            if (cache.raw_ok && !cache.raw_ok(p, part)) return refuse(part, "TPC VA bounds guard rejected", err);
            return run_sync(p, part, err);
        }
        ++stats_.launches;
        std::string why;
        if (!port_.launch_prepared_sync(*image, nullptr, &why, 0u)) return fail(part, why, err);
        ++stats_.prepared;
        return true;
    }

    Stats stats() const noexcept { return stats_; }

private:
    static std::string who(const char* part) { return part != nullptr ? part : "a core part"; }

    bool refuse(const char* part, const char* why, std::string& err) {
        ++stats_.refused;
        err = who(part) + ": refused before launch (" + why + ")";
        return false;
    }

    bool fail(const char* part, const std::string& why, std::string& err) {
        ++stats_.failed;
        err = who(part) + ": launch failed: " + why;
        return false;
    }

    LaunchPort& port_;
    Stats       stats_{};
    DrySink     dry_{};
};

}  // namespace banz::core::part_launch
