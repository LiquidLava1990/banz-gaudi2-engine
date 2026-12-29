// SPDX-License-Identifier: Apache-2.0
// A made up card for a row decoder's step chains (core/decoder/decoder_chain.hpp): it runs the ops of a launched chain in
// order over a rig's simulated memory. The chains come from the engine's own compiler. Taken in after test_core_decoder.cpp.
#pragma once

#include "fake_sum_card.hpp"

#include <deque>

namespace {

namespace sc = banz::core::chain;

constexpr uint64_t kReduceVa = 0x0000001900000000ull;

struct Setup {
    uint32_t         world = 1u;
    sc::StepListMode mode  = sc::StepListMode::kOff;  // off: launch by launch
    int              no_arena = -1;                   // the rank whose arena is missing
    uint32_t         ring_slot = 65536u;
    uint32_t         per_chain = 0u;
    size_t           room      = 0u;  // bytes of images the card's pool takes; 0: no bound
};

// One rank's made up card: compiled ops kept, run at the launch.
class ChainCard {
public:
    ChainCard(Rig& rig, banz::RankOrderReduce& reduce, const Setup& how, uint32_t rank)
        : rig_(rig), reduce_(reduce), how_(how), rank_(rank) {}

    std::unique_ptr<dec::ChainLink> link() {
        auto l            = std::make_unique<dec::ChainLink>();
        l->mode           = how_.mode;
        l->sums_per_chain = how_.per_chain;
        l->backend.num_tpc    = banz::testing::kNumTpc;
        l->backend.compile_fn = [this](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o,
                                       ge::CompiledChainImages& out, std::string* e) {
            if (!ge::compile_chain_images(ops, banz::testing::sm1_sync(), o, out, e)) {
                compiled_.resize(next_);  // the step size is given up: none of its chains is launched
                return false;
            }
            keep(ops);
            ++compiles;
            return true;
        };
        l->backend.launch_async_fn = [this](const ge::PreparedChain& ch, std::string* e) { return launch(ch, e); };
        l->backend.wait_chain_fn   = [this](double, std::string*) { return ++waits, true; };
        // The room is asked before a slab is taken; the arena counts what it holds.
        if (how_.room != 0u) {
            l->arena.set_cpu_room([this, a = &l->arena](size_t bytes) {
                if (a->capacity_bytes() + bytes <= how_.room) return true;
                compiled_.resize(next_);  // this try of the step size is given up
                refused = true;
                return false;
            });
        }
        if (static_cast<int>(rank_) != how_.no_arena) l->arena.init_cpu(1u << 20u);
        if (how_.world > 1u) bind_sums(*l);
        arena = &l->arena;
        return l;
    }

    size_t   compiled() const { return compiled_.size(); }  // chains so far; a launch finds its own when they launch in that order first
    uint32_t launches = 0u, waits = 0u, compiles = 0u;
    bool     refused = false;  // the pool had no room once
    bool     reverse_groups = false;  // launches that do not wait for each other run last first: the result must not change
    uint32_t side_by_side = 0u;       // ops of the compiled chains that do not wait for the one before them
    bool     fail_next = false, ordered = true;  // ordered: every compiled op waits for the one before it
    banz::testing::CardLog log;
    const banz::core::HostEcbArena* arena = nullptr;  // of the link the rank holds

private:
    struct Sum {
        uint64_t src = 0u, dst = 0u, bytes = 0u;
    };

    void bind_sums(dec::ChainLink& l) {
        l.card             = banz::testing::make_card(how_.world, rank_, log);
        l.card.small_rx_peer_stride_bytes = how_.ring_slot;
        l.reduce.hbm_va    = kReduceVa;
        l.reduce.code_hash = 0xC0DEu;
        l.card.prepare_batch_fn = [this, made = l.card.prepare_batch_fn](
                                      const uint64_t* src, const uint64_t* dst, uint32_t n, size_t elems,
                                      std::vector<sc::SumChainSlotPatch>& out, std::string* e) {
            for (uint32_t i = 0u; i < n; ++i) staged_.push_back({src[i], dst[i], elems * 2u});
            return made(src, dst, n, elems, out, e);
        };
        l.card.abort_collective_fn = [this](const std::string&) { ++log.aborted, reduce_.abort(); };
        l.all_agree = [this](bool mine) {
            float no = mine ? 0.0f : 1.0f;
            return reduce_.all_reduce(rank_, &no, sizeof(no), banz::ReduceDtype::Fp32, nullptr) && no == 0.0f;
        };
    }

    // Copies the ops with their templates and holds that each waits for the one before it. The parts of one split sum
    // touch memory of their own: a later part may skip the part before it, but waits for all the first one waited for.
    void keep(const std::vector<ge::ChainOpSpec>& ops) {
        for (size_t i = 1u; i < ops.size(); ++i) {
            const uint32_t slot = ops[i - 1u].signal_sob_slot;
            const uint32_t bit  = ops[i - 1u].engine_group == ge::kScalGroupMme ? sc::mme_sob_bit(slot) : sc::tpc_sob_bit(slot);
            const bool     part = i >= 2u && ops[i].kind == ge::ChainOpKind::kRoceInChainAr &&
                              ops[i - 2u].kind == ge::ChainOpKind::kRoceInChainAr;
            const uint32_t need = part ? ops[i - 2u].wait_sob_mask : bit;
            ordered = ordered && ops[i - 1u].signal_after && (ops[i].wait_sob_mask & need) == need;
            side_by_side += sibling(ops[i]) ? 1u : 0u;
        }
        compiled_.push_back(ops);
        for (ge::ChainOpSpec& op : compiled_.back()) {
            if (op.mme_tmpl == nullptr) continue;
            templates_.push_back(*op.mme_tmpl);
            op.mme_tmpl = &templates_.back();
        }
    }

    // A step size is compiled and then launched before the next one is: a new image is the next compiled chain.
    bool launch(const ge::PreparedChain& ch, std::string* err) {
        if (fail_next) return *err = "launch refused", false;
        if (!arena->overlaps_dev_va(ch.tpc_exec_dev_va, 1u)) return *err = "an image whose memory was given back", false;
        ++launches;
        const auto [it, fresh] = images_.try_emplace(ch.tpc_exec_dev_va, next_);
        next_ += fresh ? 1u : 0u;
        const std::vector<ge::ChainOpSpec>& ops = compiled_[it->second];
        for (size_t i = 0u, end = 0u; i < ops.size(); i = end) {
            for (end = i + 1u; reverse_groups && end < ops.size() && sibling(ops[end]);) ++end;
            for (size_t k = end; k > i; --k) {
                if (!run(ops[k - 1u], err)) return false;
            }
        }
        return true;
    }

    static bool sibling(const ge::ChainOpSpec& op) { return (op.flags & ge::kChainOpSameGroupAsPrev) != 0u; }

    bool run(const ge::ChainOpSpec& op, std::string* err) {
        if (op.kind == ge::ChainOpKind::kRoceInChainAr) return sum(err);
        if (op.engine_group == ge::kScalGroupMme) {
            return rig_.port.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr, err);
        }
        return op.tpc.kernel_text_hbm_va == kReduceVa || rig_.port.launch_tpc_sync(op.tpc, nullptr, err);
    }

    bool sum(std::string* err) {
        const Sum s = staged_.front();
        staged_.pop_front();
        if (s.src != s.dst) return *err = "a sum that is not in place", false;
        return reduce_.all_reduce(rank_, const_cast<uint8_t*>(rig_.hbm.at(s.src, s.bytes)), s.bytes,
                                  banz::ReduceDtype::Bf16, err);
    }

    Rig&                                      rig_;
    banz::RankOrderReduce&                    reduce_;
    const Setup                               how_;
    const uint32_t                            rank_;
    std::deque<Sum>                           staged_;
    std::vector<std::vector<ge::ChainOpSpec>> compiled_;
    std::deque<ge::MmeDescriptorTemplate>     templates_;
    std::map<uint64_t, size_t>                images_;
    size_t                                    next_ = 0u;
};

}  // namespace
