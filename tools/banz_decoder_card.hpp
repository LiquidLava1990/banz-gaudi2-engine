// SPDX-License-Identifier: Apache-2.0
// The card side of a row decoder's ranks, shared by banz_decoder_runner and banz_decoder_serve: one rank opened on its
// card with kernels, weights and rings, the ranks' sums, and the binding of a rank's step chains.
//
// Sums: through the host in rank order (always there), or card to card over the core kSob exchange at two or four cards
// (BANZ_CORE_KSOB_SUMS=1). Chains: BANZ_CORE_TP_STEP_CHAIN=1 (barrier order) or 2 and 3 (dependency order; this step
// has no ordered host work, so 3 is 2), at two or four cards with the kSob sums inside, at one card without any sum; it needs
// BANZ_CHAIN_POOL_BUDGET=1. All off: every launch and every sum waits on the host, as before.
#pragma once

#include "banz/core/chain/sum_chain_card.hpp"
#include "banz/core/decoder/card_room.hpp"
#include "banz/core/decoder/decoder_crew.hpp"
#include "banz/core/decoder/step_forms.hpp"
#include "banz/core/exchange_ksob.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/dsv41_driver.hpp"

#ifdef BANZ_MG_CARD_DRIVER
#include "banz_mg_vision_card.hpp"
#include BANZ_MG_CARD_DRIVER
#endif

#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace banz::decoder_card {

namespace dec = ::banz::core::decoder;
namespace scc = ::banz::core::chain;

// What every rank opens.
struct Model {
    const ge::ModelGraphSpec& spec;
    const dec::PackSource&    pack;
    std::string               elfs;
    const dec::PackSource*    draft_pack = nullptr;  // the block drafter's weights; null: none
};

// True when every rank says yes. False too when the ranks were released by an abort.
inline bool all_agree(RankOrderReduce& meet, uint32_t rank, bool mine) {
    float no = mine ? 0.0f : 1.0f;
    return meet.all_reduce(rank, &no, sizeof(no), ReduceDtype::Fp32, nullptr) && no == 0.0f;
}

// One rank on its card; made, used and destroyed on one thread.
class RankCard {
public:
    bool start(const Model& m, dec::RankOptions o, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!card_.open(o.rank, err)) return false;
        const auto win = card_.dev().query_sram_window();
        if (!win.has_value() || !win->valid()) return err = "no SRAM window", false;
        o.sram_base  = win->base;
        o.sram_bytes = win->bytes;
        if (!model_.compile(m.spec, o, &err)) return false;
        card_.held().emplace_back();
        // The decoder's own kernels first: load_card_kernels then uploads every kernel the registry names.
        if (!dec::load_decoder_kernels(model_.kernels(), m.elfs, &err)) return false;
        if (m.draft_pack != nullptr && !dec::load_block_drafter_kernels(model_.kernels(), m.elfs, &err)) return false;
        if (!dsv41::load_card_kernels(card_.dev(), m.elfs, model_.kernels(), card_.held().back(), &err)) return false;
        dma_ = std::make_unique<weights::CardDma>(card_.dev(), 64ull << 20u, 2u);
        if (!dma_->ready(&err) || !model_.load(m.pack, room_.counted(dma_->ops()), 8u, &err)) return false;
        if (m.draft_pack != nullptr && !load_drafter(*m.draft_pack, err)) return false;
        for (const ge::HbmAlloc& a : card_.held()) room_.take(a.bytes);
        port_.reset(&card_.dev());
        std::printf("[INFO] rank %u loaded %.2f GiB in %.1f s\n", o.rank, double(model_.weights().bytes) / (1u << 30u),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
        return true;
    }

    bool load_drafter(const dec::PackSource& pack, std::string& err) {
        if (!model_.load_drafter(pack, 8u, &err)) return false;
        const dec::BlockDrafterRank& d = *model_.drafter();
        std::fprintf(stderr, "[INFO] block drafter: %.2f GiB weights, %.2f GiB rings, %.2f GiB buffers\n",
                     double(d.weight_bytes()) / (1u << 30u), double(d.kv().bytes) / (1u << 30u),
                     double(d.buffer_bytes()) / (1u << 30u));
        return true;
    }

    bool sum_on_host(RankOrderReduce& reduce, uint32_t rank, uint64_t va, uint64_t values, std::string* err) {
        host_.resize(values * 2u);
        return card_.get(va, host_.data(), host_.size(), *err) &&
               reduce.all_reduce(rank, host_.data(), host_.size(), ReduceDtype::Bf16, err) &&
               card_.put(va, host_.data(), host_.size(), *err);
    }

#ifdef BANZ_MG_CARD_DRIVER
    // Called after all ranks open and before warm-up, on rank 0's thread.
    bool start_vision(const std::string& dir, std::string* err) {
        auto state = std::make_unique<Vision>();
        auto& ops = state->ops;
        ops.alloc = [this, v = state.get()](uint64_t n, ge::HbmAlloc& a, std::string& e) {
            if (!mg_card_driver::allocate(card_, n, a, e)) return false;
            v->bytes = a.bytes;
            return true;
        };
        ops.release = [this](ge::HbmAlloc& a) noexcept { mg_card_driver::release(card_, a); };
        ops.put = [this](uint64_t va, const void* src, uint64_t n, std::string& e) {
            return card_.put(va, src, n, e);
        };
        ops.get = [this](uint64_t va, void* dst, uint64_t n, std::string& e) {
            return card_.get(va, dst, n, e);
        };
        ops.mme_gemm = mg_vision::exact_mme_gemm(
            [](const ge::MmeShapeKey& key) { return mg_card_driver::exact_mme_template(key); },
            [this](const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, std::string& e) {
                return mg_card_driver::launch(port(), t, a, b, c, e);
            });
        if (!state->tower.init(dir, ops, err)) return false;
        room_.take(state->bytes);
        vision_ = std::move(state);
        return true;
    }
    bool encode_vision(const std::string& path, mg_vision::OverrideRows* rows,
                       std::vector<int8_t>* types, std::string* err) {
        return vision_ && vision_->tower.encode_stage_file(path, rows, types, err);
    }
#endif

    core::session::Card& card() noexcept { return card_; }
    dec::DecoderRank&      model() noexcept { return model_; }
    LaunchPort&            port() noexcept { return port_; }
    const dec::CardRoom&   room() const noexcept { return room_; }

private:
    dec::CardRoom                      room_;
    core::session::Card                card_;
    std::unique_ptr<weights::CardDma>  dma_;
    DirectScalLaunchPort               port_;
    dec::DecoderRank                   model_;
    std::vector<uint8_t>               host_;
#ifdef BANZ_MG_CARD_DRIVER
    struct Vision {
        uint64_t bytes = 0;
        mg_vision::CardOps<ge::HbmAlloc> ops;
        mg_vision::MgVisionCard<decltype(ops)> tower;
    };
    std::unique_ptr<Vision> vision_; // destroyed before port_, dma_ and card_
#endif
};

// The sums of all ranks. Every rank's thread calls start once, with its card open, then sum; and stop before its card
// closes.
class Sums {
public:
    explicit Sums(uint32_t world) : reduce_(world), world_(world), devs_(world), links_(world) {}

    RankOrderReduce& meet() noexcept { return reduce_; }
    void             abort() { reduce_.abort(); }
    bool             on_cards() const noexcept { return up_; }

    // Brings the exchange up when asked for; without it the sums go through the host, said in one line.
    void start(uint32_t rank, RankCard& r, const std::string& elfs, bool small_ring) {
        if (world_ == 1u) return;
        std::string why;
        bool        ok = core::ksob_sums_on() && dsv41::ksob_world_ok(world_);
        if (ok) ok = open_links(rank, r, elfs, small_ring, why);
        else why = core::ksob_sums_on() ? "the exchange is for 2 or 4 cards" : "BANZ_CORE_KSOB_SUMS is off";
        if (rank != 0u) return;
        up_ = ok;  // the same verdict on every rank; the next meeting of the ranks orders the write
        if (ok) std::fprintf(stderr, "[INFO] decoder sums: card to card over kSob\n");
        else std::fprintf(stderr, "[INFO] decoder sums: through the host (%s)\n", why.c_str());
    }

    bool sum(uint32_t rank, RankCard& r, uint64_t va, uint64_t values, std::string* err) {
        if (!up_ || !links_[rank]->supports_payload(values * 2u)) return r.sum_on_host(reduce_, rank, va, values, err);
        return links_[rank]->allreduce_bf16(va, va, values, 5000.0, err);
    }

    dsv41::Dsv41KsobAllReduce* link(uint32_t rank) noexcept { return up_ ? links_[rank].get() : nullptr; }

    void stop(uint32_t rank) { links_[rank].reset(); }

private:
    bool open_links(uint32_t rank, RankCard& r, const std::string& elfs, bool small_ring, std::string& why) {
        devs_[rank] = &r.card().dev();
        if (!all_agree(reduce_, rank, true)) return false;
        const bool opened = rank != 0u || open_mesh(why);
        if (!all_agree(reduce_, rank, opened)) return why = why.empty() ? "rank 0 opened no mesh" : why, false;
        core::KsobSettings s{};
        s.on            = true;
        s.two_cards     = true;
        s.small_ring128 = small_ring;
        links_[rank]    = std::make_unique<dsv41::Dsv41KsobAllReduce>();
        const bool up   = links_[rank]->init(r.card().dev(), *mesh_, elfs, rank, world_, s, &why);
        return all_agree(reduce_, rank, up) || (why = why.empty() ? "another rank's exchange did not start" : why, false);
    }

    bool open_mesh(std::string& why) {
        RoceCollectiveConfig cfg{};
        for (const ge::DirectScalCard* c : devs_) cfg.module_ids.push_back(c->module_id());
        cfg.roce_scratch_bytes = 16u << 20u;
        cfg.prefer_direct_roce = true;
        cfg.provision_ksob_qps = true;
        mesh_                  = std::make_unique<RoceOrShmCollective>();
        if (mesh_->init(cfg, devs_, &why) && mesh_->active_backend() == RoceBackendKind::DirectHblRoce) return true;
        if (why.empty()) why = mesh_->fallback_reason();
        mesh_->shutdown();
        return false;
    }

    RankOrderReduce                                         reduce_;
    uint32_t                                                world_;
    std::vector<ge::DirectScalCard*>                        devs_;
    std::unique_ptr<RoceOrShmCollective>                    mesh_;
    std::vector<std::unique_ptr<dsv41::Dsv41KsobAllReduce>> links_;
    std::atomic<bool>                                       up_{false};
};

inline constexpr size_t kChainSlabBytes = 16u << 20u, kChainMaxBytes = 768u << 20u;  // under it the pool's own size and budget rule

inline size_t chain_max_bytes() noexcept {
    static const size_t v = []() -> size_t {
        const char* s = std::getenv("BANZ_CORE_DECODER_CHAIN_MAX_MIB");
        if (s == nullptr || s[0] < '0' || s[0] > '9') return kChainMaxBytes;
        char*               end = nullptr;
        const unsigned long mib = std::strtoul(s, &end, 10);
        if (end == s || *end != '\0') return kChainMaxBytes;
        const unsigned long clamped = mib < 256ul ? 256ul : (mib > 4096ul ? 4096ul : mib);
        return static_cast<size_t>(clamped) << 20u;
    }();
    return v;
}

// Binds the chains of one rank to its card and to its exchange.
inline bool bind_chain(dec::ChainLink& l, ge::DirectScalCard& dev, dsv41::Dsv41KsobAllReduce* sums, uint32_t world,
                       std::string* err) {
    scc::bind_direct_scal_card(dev, l.backend);
    if (!l.backend.ordered_async) return *err = "the card's compute queue is not ordered", false;
    if (l.backend.chain_pool_budget == nullptr) return *err = "BANZ_CHAIN_POOL_BUDGET=1 is needed", false;
    if (world > 1u && sums == nullptr) return *err = "no card to card sums (BANZ_CORE_KSOB_SUMS=1 at 2 or 4 cards)", false;
    if (world > 1u &&
        !scc::bind_sum_chain_card(*sums, [&dev] { return dev.last_async_chain_target(); }, l.card, l.reduce, err)) {
        return false;
    }
    l.arena.set_budget(l.backend.chain_pool_budget);
    return l.arena.init_scal(l.backend.owner_scal, kChainSlabBytes, err, chain_max_bytes());
}

// The forms of the folder the environment names, for a rank whose steps run as chains (core/decoder/step_forms.hpp).
inline void use_step_forms(dec::DecoderRank& model, const LaunchPort& port) {
    const std::string folder = dec::step_forms_folder();
    std::string       why;
    if (!folder.empty() && !model.use_forms(folder, port, why)) std::fprintf(stderr, "[STEP_FORM] off, every step as today: %s\n", why.c_str());
}

// Gives the rank its chains when the switch asks for them and every rank can bind; else one line says why not.
inline void start_chains(uint32_t rank, uint32_t world, RankCard& r, Sums& sums) {
    const scc::StepListMode mode = scc::tp_step_chain_mode();
    if (mode == scc::StepListMode::kOff) return;
    auto        l = std::make_unique<dec::ChainLink>();
    std::string why;
    l->mode         = mode;
    const bool mine = bind_chain(*l, r.card().dev(), sums.link(rank), world, &why);
    if (!all_agree(sums.meet(), rank, mine)) {
        std::fprintf(stderr, "[WARN] decoder chain: rank %u launches one by one: %s\n", rank,
                     mine ? "another rank did not bind" : why.c_str());
        return;
    }
    l->all_agree = [&sums, rank](bool yes) { return all_agree(sums.meet(), rank, yes); };
    if (rank == 0u) std::fprintf(stderr, "[INFO] decoder chain: steps run as chains (BANZ_CORE_TP_STEP_CHAIN)\n");
    r.model().set_chain(std::move(l));
    use_step_forms(r.model(), r.port());
}

// Opens a rank for a crew: card, sums, chains. The crew lets go of it on the rank's own thread.
inline bool open_rank(const Model& m, const dec::RankOptions& o, Sums& sums, dec::CrewRank& out, std::string* err) {
    std::shared_ptr<RankCard> r(new RankCard, [&sums, rank = o.rank](RankCard* c) {
        c->model().set_chain(nullptr);
        sums.stop(rank);
        delete c;
    });
    if (!r->start(m, o, *err)) return false;
    sums.start(o.rank, *r, m.elfs, scc::tp_step_chain_mode() != scc::StepListMode::kOff);
    if (!all_agree(sums.meet(), o.rank, true)) return *err = "the ranks were released before they were open", false;
    start_chains(o.rank, o.world, *r, sums);
    out.model = &r->model();
    out.port  = &r->port();
    out.free_bytes = [room = &r->room()] { return room->free_bytes(); };
    out.put        = [c = r.get()](uint64_t va, const void* host, uint64_t n, std::string* e) { return c->card().put(va, host, n, *e); };
    if (o.world > 1u) {
        out.sum = [&sums, rank = o.rank, c = r.get()](uint64_t va, uint64_t values, std::string* e) {
            return sums.sum(rank, *c, va, values, e);
        };
    }
    out.owned = std::move(r);
    return true;
}

}  // namespace banz::decoder_card
