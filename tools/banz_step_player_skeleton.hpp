// SPDX-License-Identifier: Apache-2.0
// The step player's third use (tools/banz_step_player.cpp --skeleton A,B,..): launch lists written by hand
// (core/player/skeleton.hpp), timed on one card in turns with the first of them. SPEED ONLY: no weights, no result, no
// check of one; a list that wins here still has to be built, held against today's outputs and tested like any other.
#pragma once

#include "banz/core/decoder/decoder_chain.hpp"
#include "banz/core/player/play.hpp"
#include "banz/core/player/ports.hpp"
#include "banz/core/player/skeleton.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_decoder_card.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace banz::step_player {

// Where skeletons run: a card with every kernel of a folder and no model, or (dry) none.
class SkeletonCard {
public:
    using Link = std::unique_ptr<core::decoder::ChainLink>;

    bool open(const std::string& elfs, bool dry, const std::function<Link()>& no_card_link, std::string* err) {
        dry_ = dry;
        elfs_ = elfs, no_link_ = no_card_link;
        if (dry) return chip_ = ge::kSyntheticCpuSramBaseAddr, chip_bytes_ = ge::kSramTotalBytes, true;
        if (!ge::open_rank_cards_first(1u, *err) || !card_.open(0u, *err)) return false;
        const auto window = card_.dev().query_sram_window();
        if (!window.has_value() || !window->valid()) return *err = "no SRAM window", false;
        chip_ = window->base, chip_bytes_ = window->bytes;
        port_.reset(&card_.dev());
        return true;
    }

    core::player::SkeletonHost host() {
        chip_used_ = 0u;  // every list has the whole of the on chip memory
        core::player::SkeletonHost h;
        h.place = [this](bool chip, uint64_t bytes, uint64_t& va, std::string* err) { return place(chip, bytes, va, err); };
        h.kernel = [this](const std::string& name, core::player::KernelAt& at) { return kernel(name, at); };
        return h;
    }
    bool link(Link& out, std::string* err) {
        if (dry_) return out = no_link_(), true;
        out       = std::make_unique<core::decoder::ChainLink>();
        out->mode = core::chain::StepListMode::kBarrier;
        return decoder_card::bind_chain(*out, card_.dev(), nullptr, 1u, err);
    }
    LaunchPort& port() noexcept { return dry_ ? static_cast<LaunchPort&>(idle_) : port_; }

private:
    static constexpr uint64_t kEdge = 4096u;

    // <elfs>/<name>.o, any file: a kernel no engine list names yet can be timed too.
    bool kernel(const std::string& name, core::player::KernelAt& at) {
        const auto kept = kernels_.find(name);
        if (kept != kernels_.end()) return at = kept->second, true;
        const std::string path = elfs_ + "/" + name + ".o";
        if (!std::ifstream(path).good()) return false;
        const auto img = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        if (!img.has_value() || !place_code(*img, at.va)) return false;
        at.hash = ge::TpcKernelRegistry::compute_code_hash(*img), at.small_vlm = img->small_vlm;
        return kernels_[name] = at, true;
    }
    bool place_code(const ge::TpcKernelImage& img, uint64_t& va) {
        if (dry_) return va = next_, next_ += 1u << 20u, true;
        const ge::TpcCodeText          text{img.name, img.text_bytes};
        const ge::TpcCodeUploadRequest one{"skeleton", {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
        ge::DirectScalCodeCard         code(card_.dev());
        ge::TpcCodeArena               arena;
        std::string                    err;
        if (!ge::upload_tpc_code_arena(code, one, ge::tpc_code_upload_setting_from_env(), arena, &err)) {
            return std::fprintf(stderr, "[FAIL] %s: %s\n", img.name.c_str(), err.c_str()), false;
        }
        card_.dev().invalidate_tpc_icache();
        card_.held().push_back(arena.alloc);
        return va = arena.text_va[0], true;
    }
    bool place(bool chip, uint64_t bytes, uint64_t& va, std::string* err) {
        const uint64_t room = (bytes + kEdge - 1u) / kEdge * kEdge;
        if (chip) {
            if (chip_used_ + room > chip_bytes_) return *err = "more than the on chip memory", false;
            return va = chip_ + chip_used_, chip_used_ += room, true;
        }
        if (dry_) return va = next_, next_ += room, true;
        va = card_.alloc(room, *err);
        const std::vector<uint8_t> zeros(std::min<uint64_t>(room, 64ull << 20u), 0u);
        for (uint64_t at = 0u; va != 0u && at < room; at += zeros.size()) {
            if (!card_.put(va + at, zeros.data(), std::min<uint64_t>(zeros.size(), room - at), *err)) return false;
        }
        return va != 0u;
    }

    bool                          dry_ = false;
    std::string                   elfs_;
    std::function<Link()>         no_link_;
    core::session::Card         card_;
    DirectScalLaunchPort          port_;
    core::player::IdlePort        idle_;
    std::map<std::string, core::player::KernelAt> kernels_;
    uint64_t                      chip_ = 0u, chip_bytes_ = 0u, chip_used_ = 0u, next_ = 1ull << 36u;
};

struct SkeletonRun {
    std::string                 name;
    core::player::Skeleton      list;
    SkeletonCard::Link          link;
    core::decoder::StepChains   chains;

    bool read(SkeletonCard& card, const std::string& text, std::string* err) { return core::player::read_skeleton(text, card.host(), list, err); }
    // After every list is read: a kernel loaded later voids the chains that are there.
    bool build(SkeletonCard& card, std::string* err) {
        if (!card.link(link, err)) return false;
        core::decoder::StepRecorder rec(card.port());
        rec.keep_groups(list.groups);
        return chains.build(rec, *link, 1u, 1u, err);
    }
    bool run(double& ms, std::string* err) {
        const auto from = std::chrono::steady_clock::now();
        if (!chains.run(*link, err)) return false;
        return ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(), true;
    }
};

// The first list against itself (the clock's own noise), then every other one in turns with it: a b b a.
inline bool time_skeletons(std::vector<std::unique_ptr<SkeletonRun>>& all, uint32_t runs, std::string* err) {
    double floor = 0.0;
    for (size_t i = 0u; i < all.size(); ++i) {
        core::player::Times t;
        double              ms = 0.0;
        if (!all[0]->run(ms, err) || !all[i]->run(ms, err)) return false;
        for (uint32_t block = 0u; block < (runs + 1u) / 2u; ++block) {
            for (const bool trial : {false, true, true, false}) {
                if (!all[trial ? i : 0u]->run(ms, err)) return false;
                (trial ? t.trial : t.base).push_back(ms);
            }
        }
        const core::player::Score s = core::player::score(t);
        if (i == 0u) floor = std::abs(s.saved);
        std::printf("[SKELETON] SPEED ONLY | %s | %u launches in %zu groups | %.3f ms | saved %.3f spread %.3f ms against %s, %u runs | %s\n", all[i]->name.c_str(),
                    all[i]->list.launches, all[i]->list.groups.size(), s.ms, s.saved, s.spread, all[0]->name.c_str(), s.runs,
                    i == 0u ? "against itself: the noise" : s.beats && s.saved > floor ? "beats its spread" : "no difference shown");
    }
    return true;
}

}  // namespace banz::step_player
