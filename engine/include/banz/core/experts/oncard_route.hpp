// SPDX-License-Identifier: Apache-2.0
#pragma once
// The many row expert loop's tables made on the card (BANZ_CORE_MOE_ONCARD_ROUTE=1, off by default). Off, the host reads a
// layer's picks and weights, places the rows and writes four tables back. On, core_moe_route_bucket_oncard places them
// behind the router's op, in the memory the loop's launches read, and the host reads the counts alone: it still needs
// them, because the count of matrix jobs, their heights and their weights are in the chain it compiles. The host plans
// the slots from the counts as before and takes the card's tables only when both came to the same layout.
//
//   ensure()   loads the kernel once; without it one [WARN], and every step stays as it was
//   launch()   the kernel behind the router's op; false: the host places this layer
//   take()     the counts and the slot plan of a launched layer, or the reason the host places it after all
// The first kCheckedLayers layers of a start are placed by the host as well and compared word by word; a difference is
// said, the host's tables run and the card's are not asked again. The kernel's contract: MOE_ONCARD_ROUTE_ABI.md.
#include "banz/core/chain/route_bucket.hpp"
#include "banz/core/experts/tight_m_plan.hpp"
#include "banz/core/experts/wc_copy.hpp"
#include "banz/core/switch_text.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::experts {

inline bool moe_oncard_route_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_CORE_MOE_ONCARD_ROUTE");
    return on;
}

// What a step brings that decides whether the card may place its rows.
struct OncardRouteStep {
    bool     tight         = false;  // rows packed at tight heights (the fixed chain has rows of its own)
    bool     async_chain   = false;  // chains go out without a wait
    bool     second_copies = false;  // experts of other cards may run here: the host picks who runs them
    bool     stage1_images = false;  // the host puts resident experts last
    bool     observed      = false;  // somebody reads the picks on the host
    uint32_t bucket_rows   = 0u;
};

// nullptr: the card may; else why the host places the rows.
inline constexpr const char* oncard_route_blocker(const OncardRouteStep& s) noexcept {
    if (!s.tight) return "the fixed bucket chain runs";
    if (!s.async_chain) return "chains are launched one by one";
    if (s.second_copies) return "second expert copies are placed by the host";
    if (s.stage1_images) return "prepared stage 1 images order the experts on the host";
    if (s.observed) return "the picks are counted on the host";
    if (s.bucket_rows == 0u || s.bucket_rows > chain::kRouteBucketMaxRows) return "more rows than the kernel takes";
    return nullptr;
}

// `Card` is ::ge::DirectScalCard, or a stand in for host tests.
template <class Card>
class OncardRoute {
public:
    using Ask  = chain::RouteBucketAsk;
    using Head = chain::RouteBucketHead;
    enum class Take : uint8_t { kFailed, kHost, kCard };  // the card failed, the host places the rows, they are placed

    static constexpr uint32_t kMaxLayers     = 128u;
    static constexpr uint64_t kCheckedLayers = 2000u;

    // `load(code, err)` puts the kernel on the card.
    template <class Load>
    void ensure(Card& dev, Load&& load) {
        if (tried_) return;
        tried_ = true;
        std::string err;
        if (load(code_, err) && code_.va != 0u && open_tables(dev, err)) return;
        code_ = {};
        static std::atomic<bool> said{false};
        if (said.exchange(true)) return;
        std::fprintf(stderr, "[WARN] BANZ_CORE_MOE_ONCARD_ROUTE: %s is not used (%s); the host places the experts' rows as before\n",
                     chain::kRouteBucketFile, err.c_str());
    }
    bool ready() const noexcept { return code_.va != 0u && !off_; }

    // Sends the kernel for layer `lid`; `a` without the plan, last and seq fields. False: nothing was sent.
    bool launch(Card& dev, int32_t lid, Ask a, const ::ge::ChainBuildOptions& opts) {
        pending_ = -1;
        if (!ready() || lid < 0 || static_cast<uint32_t>(lid) >= kMaxLayers) return false;
        a.plan_va = tables_.dev_va;
        a.last_va = tables_.dev_va + kPlanBytes + uint64_t(lid) * kLineBytes;
        a.seq     = ++seq_;
        if (chain::route_bucket_refusal(a) != nullptr) return false;
        ops_.resize(1u);
        ops_[0]              = ::ge::ChainOpSpec{};
        ops_[0].engine_group = ::ge::kScalGroupTpc;
        ops_[0].wait_before  = ::ge::ChainBarrierMode::kNone;
        ops_[0].tpc          = chain::route_bucket_launch(code_, a);
        if (!dev.launch_temp_chain_async(ops_, opts, nullptr, 5000.0)) return false;
        ask_     = a;
        pending_ = lid;
        return true;
    }
    bool pending(int32_t lid) const noexcept { return pending_ >= 0 && pending_ == lid; }

    // After the wait for the launch: kCard with counts[0, n_local) and the slot plan the card's tables follow.
    Take take(Card& dev, int32_t lid, uint32_t* counts, TightMPackPlan& plan, std::string* err) {
        if (!pending(lid)) return Take::kHost;
        pending_ = -1;
        const uint32_t line = chain::route_bucket_line(ask_.n_local);
        words_.resize(size_t(line) * 2u);
        if (!fetch(dev, ask_.plan_va, words_.data(), words_.size() * 4u, err)) return Take::kFailed;
        std::memcpy(static_cast<void*>(&head_), words_.data(), sizeof(head_));
        if (head_.magic != chain::kRouteBucketMagic) return turn_off("another version of the contract in its answer");
        if (head_.seq != ask_.seq) return turn_off("the answer of another launch");
        if (head_.status == chain::kRouteOverCap) return ++host_, Take::kHost;
        if (head_.status != chain::kRouteOk) return turn_off("it refused its values");
        if (!build_tight_m_plan(ask_.n_local, ask_.cap, static_cast<uint8_t>(ask_.heights), words_.data() + line, plan,
                                ask_.n_local) || !agrees(plan)) {
            return turn_off("its rows are not laid out as the host lays them out");
        }
        if (checked_ < kCheckedLayers) {
            bool same = false;
            if (!compare(dev, words_.data() + line, plan, same, err)) return Take::kFailed;
            if (!same) return turn_off("its tables differ from the host's");
            ++checked_;
        }
        std::memcpy(counts, words_.data() + line, size_t(ask_.n_local) * 4u);
        ++card_;
        return Take::kCard;
    }
    const Head& head() const noexcept { return head_; }

    void note_host() noexcept { ++host_; }
    // One line a step beside [PROF_CM]: the layers the card placed and those the host placed.
    void print_step(uint32_t rows) {
        if (code_.va != 0u) std::fprintf(stderr, "[PROF_CM_ROUTE] rows=%u card=%u host=%u\n", rows, card_, host_);
        card_ = host_ = 0u;
    }
    uint64_t checked() const noexcept { return checked_; }

    // The card open and idle, or closed.
    void clear(Card& dev) noexcept {
        if (tables_.valid() && dev.is_open()) dev.free_hbm(tables_);
        *this = OncardRoute{};
    }

private:
    static constexpr uint64_t kLineBytes  = uint64_t(chain::route_bucket_line(chain::kRouteBucketMaxExpert)) * 4u;
    static constexpr uint64_t kPlanBytes  = kLineBytes * chain::kRouteLines;
    static constexpr uint64_t kTableBytes = kPlanBytes + kLineBytes * kMaxLayers;

    bool open_tables(Card& dev, std::string& err) {
        tables_ = dev.alloc_hbm(kTableBytes, &err);
        if (!tables_.valid()) return false;
        uint64_t at = 0u;  // no expert had rows before the first step
        const bool zeroed = dev.scratch_host_ptr() != nullptr && dev.scratch_bytes() >= kTableBytes &&
                            (std::memset(dev.scratch_host_ptr(), 0, kTableBytes), __atomic_thread_fence(__ATOMIC_RELEASE), true) &&
                            dev.submit_pdma_async(::ge::kPdmaHost2Dev, tables_.dev_va, dev.scratch_dev_va(), kTableBytes, &at, &err) &&
                            dev.wait_pdma_cg(::ge::kPdmaHost2Dev, at, 5000.0, &err);
        if (zeroed) return true;
        if (err.empty()) err = "no host memory to clear its tables";
        dev.free_hbm(tables_);
        tables_ = {};
        return false;
    }

    bool fetch(Card& dev, uint64_t va, void* dst, uint64_t bytes, std::string* err) {
        uint64_t at = 0u;
        if (dev.scratch_host_ptr() == nullptr || bytes > dev.scratch_bytes()) {
            if (err != nullptr) *err = "on card expert route: the host scratch does not hold its tables";
            return false;
        }
        if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va(), va, bytes, &at, err) ||
            !dev.wait_pdma_cg(::ge::kPdmaDev2Host, at, 5000.0, err)) {
            return false;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        copy_from_wc_scratch(dst, dev.scratch_host_ptr(), bytes);
        return true;
    }

    bool agrees(const TightMPackPlan& plan) const noexcept {
        uint32_t sum = 0u, routed = 0u;
        for (const TightMExpertGroup& g : plan.groups) {
            sum += chain::route_bucket_layout_term(g.local_e, g.row_off);
            routed += g.real_cnt;
        }
        return plan.runs_flat && head_.total_rows == plan.total_packed_rows && head_.active == plan.active_experts &&
               head_.skipped == plan.skipped_experts && head_.routed == routed && head_.layout_sum == sum;
    }

    // Places the rows from the picks as the host path does and compares every word the launches read. False: a copy failed.
    bool compare(Card& dev, const uint32_t* counts, const TightMPackPlan& plan, bool& same, std::string* err) {
        const size_t picks = size_t(ask_.bucket_rows) * ask_.top_k, used = size_t(ask_.rows) * ask_.top_k;
        const size_t rows  = plan.total_packed_rows;
        std::vector<int32_t>  ids(picks), tok(rows), ex(rows), slot(picks), card(std::max(picks, rows));
        std::vector<float>    w(picks), rw(rows);
        std::vector<uint32_t> cnt(ask_.n_local, 0u), cursor;
        if (!fetch(dev, ask_.ids_va, ids.data(), picks * 4u, err) || !fetch(dev, ask_.w_va, w.data(), picks * 4u, err)) return false;
        std::vector<TightMRoutedItem> items(used);
        const uint32_t n = collect_tight_m_routed_into(ids.data(), w.data(), ask_.rows, ask_.top_k, ask_.rank, ask_.world,
                                                       ask_.n_local, cnt.data(), items.data());
        same = std::memcmp(cnt.data(), counts, cnt.size() * 4u) == 0;
        if (!same) return true;
        scatter_tight_m_tokens_span(plan, ask_.n_local, items.data(), n, cursor, tok.data(), rw.data(), slot.data(), picks,
                                    /*clear_slot_row=*/true, ex.data(), ask_.n_local);
        const struct { uint64_t va; const void* host; size_t words; } tables[] = {
            {ask_.tok_va, tok.data(), rows}, {ask_.rw_va, rw.data(), rows}, {ask_.exp_va, ex.data(), rows}, {ask_.row_va, slot.data(), picks}};
        for (const auto& t : tables) {
            if (t.words == 0u) continue;
            if (!fetch(dev, t.va, card.data(), t.words * 4u, err)) return false;
            same = same && std::memcmp(card.data(), t.host, t.words * 4u) == 0;
        }
        return true;
    }

    Take turn_off(const char* why) {
        off_ = true;
        ++host_;
        std::fprintf(stderr, "[ERROR] BANZ_CORE_MOE_ONCARD_ROUTE: %s: %s; the host places the experts' rows from here on\n",
                     chain::kRouteBucketKernel, why);
        return Take::kHost;
    }

    chain::RouteBucketCode         code_{};
    ::ge::HbmAlloc                 tables_{};
    std::vector<::ge::ChainOpSpec> ops_;
    std::vector<uint32_t>          words_;
    Ask                            ask_{};
    Head                           head_{};
    int32_t                        pending_ = -1;
    uint32_t                       seq_ = 0u, card_ = 0u, host_ = 0u;
    uint64_t                       checked_ = 0u;
    bool                           tried_ = false, off_ = false;
};

}  // namespace banz::core::experts
