// SPDX-License-Identifier: Apache-2.0
#pragma once
// The launches of a bundle plan (bundle_plan.hpp): gather, scores, softmax, sums, merge, with the waits of the prompt
// attention chain (three key and score banks, two banks of weights, one of sums). Core, any model; host code.
#include "banz/core/attention/bundle_plan.hpp"
#include "banz/core/attention/softmax_deal.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/mme_job_range.hpp"
#include "banz/native_mme_desc.hpp"

#include <cstring>
#include <map>
#include <string>

namespace banz::core::attention {

struct BundleKernels {
    struct At {
        uint64_t va = 0u, hash = 0u;
        bool     small_vlm = false;
    };
    At gather, softmax, merge;
    bool dealt = true;  // the softmax takes its rows dealt over the cores and the step kinds
};

struct BundleBuffers {
    ge::BlockTpcTensor pages{}, ring{}, out{}, sink{};
    uint64_t q = 0u, store = 0u, window = 0u;                      // key tiles in card memory
    uint64_t store_pb = 0u, store_sl = 0u, window_pb = 0u, window_sl = 0u;  // gather lists
    uint64_t mask = 0u, kinds = 0u, dummy = 0u;
    uint64_t sram = 0u;
    uint32_t heads = 0u, dim = 0u, cores = 24u;
    float    scale_log2e = 1.0f;
    ge::BlockTpcTensor moved_from{};                               // rows put in another order at the start of a key group:
    uint64_t move_pb = 0u, move_sl = 0u, moved = 0u;               // where from, where to,
    uint32_t moves = 0u, move_rows = 0u;                           // how often and how many rows of `dim`
    bool     tiles_in_sram = false;  // gather each tile into a bank just before it is used
    uint32_t ahead = 2u;             // tiles scored ahead of the softmax, 1 or 2: a bank of scores (and keys) each, and one
    uint32_t gather_cores = 0u;      // vector cores that only gather tiles, taken from the others; 0: all do everything
};

// Bytes of on chip memory the banks take.
struct BundleSram {
    uint64_t k[3]{}, s[3]{}, p[2]{}, ml[2]{}, o = 0u, oacc = 0u, mlacc = 0u, end = 0u;
};

inline BundleSram bundle_sram(uint64_t base, uint32_t matrix_rows, uint32_t blocks, uint32_t dim, bool keys, uint32_t tile_keys = kBundleTileKeys, uint32_t ahead = 2u) {
    BundleSram  s;
    uint64_t    at   = base;
    const auto  take = [&](uint64_t bytes) { const uint64_t v = at; at += (bytes + 255u) & ~uint64_t(255u); return v; };
    const uint64_t t = tile_keys, m = matrix_rows;
    for (uint32_t b = 0u; b <= ahead; ++b) s.k[b] = keys ? take(t * blocks * dim * 2u) : 0u, s.s[b] = take(m * t * 4u);
    for (int b = 0; b < 2; ++b) s.p[b] = take(m * t * 2u), s.ml[b] = take(m * 16u);
    s.o = take(m * dim * 4u), s.oacc = take(m * dim * 4u), s.mlacc = take(m * 8u);
    s.end = at;
    return s;
}

// A matrix job's ranges, batched jobs included (from its descriptors): with them two jobs over different banks may overlap.
inline MmeJobRange bundle_job_range(const ge::MmeDescriptorTemplate& t) {
    if (t.key.batch <= 1u) return mme_job_range(t);
    constexpr uint64_t a = 1ull << 40u, b = 2ull << 40u, c = 3ull << 40u;  // any three places far apart
    const auto         f = ge::mme_footprint::footprint(t, a, b, c);
    if (!f.unknown.empty() || f.reads.size() != 2u || f.writes.size() != 1u) return {};
    if (!f.reads[0].exact || !f.reads[1].exact || !f.writes[0].exact || f.reads[0].lo != a || f.reads[1].lo != b || f.writes[0].lo != c) return {};
    return {f.reads[0].hi - a, f.reads[1].hi - b, f.writes[0].hi - c, true};
}

// Matrix templates by tier; they must outlive the launches.
struct BundleTemplates {
    struct Job {
        ge::MmeDescriptorTemplate t;
        MmeJobRange               range;
    };
    std::map<uint32_t, Job> scores, sums;
    bool make(const BundlePlan& p, uint32_t heads, uint32_t dim, std::string& err) {
        for (const BundleTile& t : p.tiles) {
            if (scores.contains(t.keys)) continue;
            const uint32_t m = p.shape.block_rows * heads, n = p.shape.blocks;
            auto qk = ge::synthesize_gaudi2_mme_template({m, dim, t.keys, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, n});
            auto pv = ge::synthesize_gaudi2_mme_template({m, t.keys, dim, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, n});
            if (!qk || !pv) return err = "no matrix template for " + std::to_string(n) + " x " + std::to_string(m) + " rows, " + std::to_string(t.keys) + " keys", false;
            const MmeJobRange a = bundle_job_range(*qk), b = bundle_job_range(*pv);
            scores.emplace(t.keys, Job{std::move(*qk), a}), sums.emplace(t.keys, Job{std::move(*pv), b});
        }
        return true;
    }
};

class BundleChain {
public:
    using Ops = std::vector<ge::ChainOpSpec>;
    BundleChain(const BundlePlan& p, const BundleBuffers& b, const BundleKernels& k, const BundleTemplates& t)
        : p_(p), b_(b), k_(k), t_(t), m_(p.shape.rows() * b.heads), ahead_(b.ahead), banks_(b.ahead + 1u),
          s_(bundle_sram(b.sram, m_, p.shape.blocks, b.dim, b.tiles_in_sram, p.shape.tile_keys, b.ahead)) {}

    // Fills the stored tiles of a key group and puts its rows in order.
    Ops fill_store() {
        gather(b_.store_pb, b_.store_sl, b_.store, uint32_t(p_.store.size()), kGather, 0u);
        for (uint32_t i = 0u; i < b_.moves; ++i) {
            gather(b_.move_pb, b_.move_sl, b_.moved, b_.move_rows, kGather + 1u + i % 2u, i == 0u ? 0u : 1u << (kGather + 1u + (i - 1u) % 2u));
            ops_.back().tpc.tensors[0] = b_.moved_from;
        }
        return std::move(ops_);
    }

    // One layer.
    Ops layer() {
        const uint32_t n = uint32_t(p_.tiles.size());
        if (!p_.window.empty() && !b_.tiles_in_sram) gather(b_.window_pb, b_.window_sl, b_.window, uint32_t(p_.window.size()), kWindow, 0u);
        for (uint32_t t = 0u; t < std::min(ahead_, n); ++t) keys_and_scores(t);
        for (uint32_t t = 0u; t < n; ++t) {
            softmax(t);
            if (t >= 1u) merge(t - 1u);
            if (t + ahead_ < n && b_.tiles_in_sram) bank_gather(t + ahead_);
            sums(t);
            if (t + ahead_ < n) scores(t + ahead_);
        }
        merge(n - 1u);
        return std::move(ops_);
    }

private:
    static constexpr uint32_t kGather = 0u, kSoftmax = 3u, kMerge = 5u, kWindow = 6u;  // vector signal slots
    static constexpr uint32_t kScores = 0u, kSums = 3u;                                // matrix signal slots
    static constexpr uint32_t matrix_bit(uint32_t slot) { return 1u << (ge::ChainSyncConfig::kNumTpcSobs + slot); }
    using Wait = ge::ChainBarrierMode;

    ge::ChainOpSpec& tpc(const BundleKernels::At& k, uint32_t slot, uint32_t waits, uint32_t grid, uint32_t box) {
        ge::ChainOpSpec& op = ops_.emplace_back();
        op.engine_group    = ge::kScalGroupTpc;
        op.flags           = ge::kChainOpExplicitSobSlots;
        op.wait_before     = waits == 0u ? Wait::kNone : waits >> ge::ChainSyncConfig::kNumTpcSobs ? Wait::kWaitMme : Wait::kWaitTpc;
        op.signal_sob_slot = uint8_t(slot), op.wait_sob_mask = waits;
        op.tpc.kernel_text_hbm_va = k.va, op.tpc.code_hash = k.hash, op.tpc.small_vlm = k.small_vlm;
        for (int d = 0; d < 5; ++d) op.tpc.grid_size[d] = op.tpc.box_size[d] = 1u;
        op.tpc.grid_size[0] = grid, op.tpc.box_size[0] = box;
        return op;
    }

    void matrix(const BundleTemplates::Job& t, uint64_t a, uint64_t b, uint64_t c, uint32_t slot, uint32_t waits) {
        ge::ChainOpSpec& op = ops_.emplace_back();
        op.engine_group    = ge::kScalGroupMme;
        op.flags           = ge::kChainOpExplicitSobSlots;
        op.wait_before     = waits == 0u ? Wait::kNone : Wait::kWaitTpc;
        op.signal_sob_slot = uint8_t(slot), op.wait_sob_mask = waits;
        op.mme_tmpl = &t.t, op.mme_addr_a = a, op.mme_addr_b = b, op.mme_addr_c = c;
        ::banz::stamp_mme_job_range(op, t.range);
    }

    static ge::BlockTpcTensor flat(uint64_t va, ge::TpcTensorDataType type, uint32_t d0, uint32_t d1) { return ge::make_tpc_tensor_2d(va, type, d0, d1); }
    uint32_t cores() const { return b_.cores - b_.gather_cores; }  // of everything but the gathers of a split
    uint32_t box(uint32_t n) const { return (n + cores() - 1u) / cores(); }

    void gather(uint64_t pb, uint64_t sl, uint64_t to, uint32_t count, uint32_t slot, uint32_t waits) {
        auto& op = tpc(k_.gather, slot, waits, count, box(count));
        op.tpc.tensors = {b_.pages, b_.ring, flat(pb, ge::kTpcDtInt32, count, 1u), flat(sl, ge::kTpcDtInt32, count, 1u), flat(to, ge::kTpcDtBf16, b_.dim, count)};
        op.tpc.srfs = {count, 0u};
    }

    uint64_t keys_at(uint32_t t) const {
        const BundleTile& x = p_.tiles[t];
        return b_.tiles_in_sram ? s_.k[t % banks_] : (x.window ? b_.window : b_.store) + x.first * b_.dim * 2u;
    }

    void bank_gather(uint32_t t) {  // its bank is free after the sums of the last tile that used it
        const BundleTile& x = p_.tiles[t];
        const uint64_t pb = x.window ? b_.window_pb : b_.store_pb, sl = x.window ? b_.window_sl : b_.store_sl;
        gather(pb + x.first * 4u, sl + x.first * 4u, s_.k[t % banks_], x.keys * p_.shape.blocks, kGather + t % banks_, t < banks_ ? 0u : matrix_bit(kSums));
        if (b_.gather_cores == 0u) return;
        auto& op = ops_.back();
        op.tpc.box_size[0] = (op.tpc.grid_size[0] + b_.gather_cores - 1u) / b_.gather_cores;
        op.flags = uint8_t(op.flags | ge::kChainOpExplicitTpcStart), op.tpc_start_engine = uint8_t(b_.cores - b_.gather_cores);
    }

    void scores(uint32_t t) {  // the score bank is free after the softmax of the last tile that used it
        const BundleTile& x = p_.tiles[t];
        uint32_t          w = b_.tiles_in_sram ? 1u << (kGather + t % banks_) : x.window ? 1u << kWindow : 0u;
        if ((!b_.tiles_in_sram || ahead_ != 2u) && t >= banks_) w |= 1u << (kSoftmax + (t - banks_) % 2u);
        matrix(t_.scores.at(x.keys), b_.q + uint64_t(x.bundle) * m_ * b_.dim * 2u, keys_at(t), s_.s[t % banks_], kScores + t % banks_, w);
    }

    void keys_and_scores(uint32_t t) {
        if (b_.tiles_in_sram) bank_gather(t);
        scores(t);
    }

    void softmax(uint32_t t) {
        const uint32_t keys = p_.tiles[t].keys, rows = p_.shape.rows();
        auto& op = tpc(k_.softmax, kSoftmax + t % 2u, matrix_bit(kScores + t % banks_) | (t >= 2u ? 1u << kMerge : 0u), m_, box(m_));
        if (t >= 2u) op.wait_before = Wait::kWaitAll;
        op.tpc.tensors = {flat(s_.s[t % banks_], ge::kTpcDtFp32, keys, m_), flat(b_.mask + uint64_t(t) * rows * kBundleMaskWords * 4u, ge::kTpcDtUint32, kBundleMaskWords, rows),
                          flat(s_.p[t % 2u], ge::kTpcDtBf16, keys, m_), flat(s_.ml[t % 2u], ge::kTpcDtFp32, 4u, m_)};
        uint32_t scale = 0u;
        std::memcpy(&scale, &b_.scale_log2e, 4u);
        op.tpc.srfs = {keys, 0u, 0u, rows, keys, 0u, b_.heads, 0u, scale};
        if (!k_.dealt) return;
        const uint32_t members = softmax_deal_members(m_, b_.heads, cores());
        op.tpc.grid_size[0] = members, op.tpc.box_size[0] = 1u;
        op.tpc.srfs[7] |= members << kSoftmaxDealShift;
        op.tpc.tensors.push_back(flat(b_.kinds + uint64_t(t) * rows * 4u, ge::kTpcDtInt32, rows, 1u));
    }

    void sums(uint32_t t) {
        matrix(t_.sums.at(p_.tiles[t].keys), s_.p[t % 2u], keys_at(t), s_.o, kSums, 1u << (kSoftmax + t % 2u) | (t >= 1u ? 1u << kMerge : 0u));
    }

    void merge(uint32_t t) {
        const BundleTile& x = p_.tiles[t];
        const auto        none = flat(b_.dummy, ge::kTpcDtFp32, 1u, 1u);
        auto& op = tpc(k_.merge, kMerge, matrix_bit(kSums), m_, box(m_));
        op.tpc.tensors = {flat(s_.o, ge::kTpcDtFp32, b_.dim, m_), flat(s_.ml[t % 2u], ge::kTpcDtFp32, 4u, m_), flat(s_.oacc, ge::kTpcDtFp32, b_.dim, m_),
                          flat(s_.mlacc, ge::kTpcDtFp32, 2u, m_), x.end ? b_.out : none, none, x.end ? b_.sink : none, none};
        const uint32_t flags = (x.start ? 1u << 10u : 0u) | (x.end ? 1u << 11u | 1u << 16u : 0u);  // reset; finish with the sink
        op.tpc.srfs = {3u, flags, 0u, 0u, b_.heads, x.bundle * p_.shape.rows(), 0u, b_.out.dim_2_size, 0u, 0u, 0u, 0u, 0u};
    }

    const BundlePlan&      p_;
    const BundleBuffers&   b_;
    const BundleKernels&   k_;
    const BundleTemplates& t_;
    uint32_t               m_, ahead_, banks_;
    BundleSram             s_;
    Ops                    ops_;
};

}  // namespace banz::core::attention
