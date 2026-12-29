// SPDX-License-Identifier: Apache-2.0
// A row decoder's rank without a card, on the real spec, pack and kernels: every step planned, placed and compiled into chains, nothing
// launched. What banz_step_player --dry plays on and banz_decoder_serve --no-card starts on. It says nothing about results or times.
#pragma once

#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/decoder_weights.hpp"
#include "banz/core/decoder/step_forms.hpp"
#include "banz/core/player/ports.hpp"
#include "banz_decoder_card.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace banz::decoder_card {

namespace dec = ::banz::core::decoder;

// Weights that are only counted: names and shapes of the real pack, no bytes.
class ShapesOnly final : public dec::TensorSource {
public:
    explicit ShapesOnly(const dec::PackSource& p) : p_(p) {}
    std::vector<std::string> names() const override { return p_.names(); }
    bool shape(const std::string& n, uint64_t& r, uint64_t& c, dec::Stored& as) const override { return p_.shape(n, r, c, as); }
    bool read(const std::string&, uint64_t, uint64_t, uint64_t, uint64_t, uint8_t*, std::string*) const override { return true; }
    bool scales(const std::string&, uint64_t, uint64_t blocks, float* out, std::string*) const override { return std::fill_n(out, blocks, 1.0f), true; }

private:
    const dec::PackSource& p_;
};

// No card: addresses are given out, chains are compiled by the engine's own compiler, a launch does nothing and leaves
// nothing. A dry play walks the whole path and says nothing about results or times.
class NoCard {
public:
    static constexpr uint32_t kThreads = 8u;
    weights::DmaOps ops() {
        weights::DmaOps d;
        d.slots       = kThreads;
        d.chunk_bytes = staging_.size() / kThreads;
        d.alloc       = [this](uint64_t n, uint64_t& va, std::string*) { return va = next_, next_ += (n + 4095u) / 4096u * 4096u, true; };
        d.release     = [](uint64_t) {};
        d.staging     = [this](uint32_t slot) { return staging_.data() + slot * (staging_.size() / kThreads); };
        d.submit_h2d  = [](uint32_t, uint64_t, uint64_t, uint64_t&, std::string*) { return true; };
        d.wait        = [](uint64_t, std::string*) { return true; };
        d.read_back   = [](uint64_t, uint8_t* dst, uint64_t n, std::string*) { return std::fill_n(dst, n, uint8_t(0u)), true; };
        return d;
    }
    static std::unique_ptr<dec::ChainLink> link() {
        auto l  = std::make_unique<dec::ChainLink>();
        l->mode = core::chain::tp_step_chain_mode();
        l->backend.compile_fn = [](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o, ge::CompiledChainImages& out,
                                   std::string* e) { return ge::compile_chain_images(ops, core::player::IdlePort::sync(), o, out, e); };
        l->backend.launch_async_fn = [](const ge::PreparedChain&, std::string*) { return true; };
        l->backend.wait_chain_fn   = [](double, std::string*) { return true; };
        l->arena.init_cpu(1u << 20u);
        return l;
    }

    // Compiles the spec and gives weights, rings and buffers made up addresses.
    bool open(const Model& m, dec::RankOptions o, std::string* err) {
        size_t loaded = 0u;
        o.sram_base = ge::kSyntheticCpuSramBaseAddr, o.sram_bytes = ge::kSramTotalBytes;
        model_ = std::make_unique<dec::DecoderRank>();
        if (!model_->compile(m.spec, o, err) || !dec::load_decoder_kernels(model_->kernels(), m.elfs, err)) return false;
        if (m.draft_pack != nullptr && !dec::load_block_drafter_kernels(model_->kernels(), m.elfs, err)) return false;
        if (!model_->kernels().reload_from_dir(m.elfs, {}, 1ull << 35u, &loaded, err, nullptr)) return false;
        uint64_t va = 1ull << 34u;  // the kernels the row decoder brings have no place without a card
        for (const std::string& name : dec::decoder_kernel_names()) {
            const ge::TpcKernelSlot* slot = model_->kernels().find(name);
            if (slot == nullptr || !slot->loaded) continue;
            const ge::TpcKernelImage img = slot->image;
            if (!model_->kernels().register_image(img, va, err)) return false;
            va += 1u << 20u;
        }
        if (!model_->load(ShapesOnly(m.pack), ops(), kThreads, err)) return false;
        if (m.draft_pack != nullptr && !model_->load_drafter(ShapesOnly(*m.draft_pack), kThreads, err)) return false;
        return model_->set_chain(link()), true;
    }
    dec::DecoderRank&       model() noexcept { return *model_; }
    core::player::IdlePort& port() noexcept { return port_; }
    uint64_t                held_bytes() const noexcept { return next_ - kFirst; }

private:
    std::vector<uint8_t> staging_ = std::vector<uint8_t>(128u << 20u);
    static constexpr uint64_t kFirst = 1ull << 36u;
    uint64_t             next_    = kFirst;
    core::player::IdlePort            port_;
    std::unique_ptr<dec::DecoderRank> model_;  // last: it goes first
};

// One rank for a crew, as open_rank (banz_decoder_card.hpp) opens it on a card, with the forms the environment names.
inline bool open_no_card(const Model& m, const dec::RankOptions& o, dec::CrewRank& out, std::string* err) {
    if (o.world != 1u) return *err = "without a card one rank is planned", false;
    auto r = std::make_shared<NoCard>();
    if (!r->open(m, o, err)) return false;
    use_step_forms(r->model(), r->port());
    out.model      = &r->model();
    out.port       = &r->port();
    out.free_bytes = [r = r.get()] { return (96ull << 30u) - std::min<uint64_t>(96ull << 30u, r->held_bytes()); };
    out.owned      = std::move(r);
    return true;
}

}  // namespace banz::decoder_card
