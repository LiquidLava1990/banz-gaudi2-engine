// SPDX-License-Identifier: Apache-2.0
#pragma once
// What the kernel benches on one test card share: launch chains range checked without a card, uploaded, prepared and timed.
#include "banz/contracts.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace banz::bench {

namespace ch = banz::core::chain;
using Ops    = std::vector<ge::ChainOpSpec>;

struct Region {
    uint64_t va = 0u, bytes = 0u;
};

inline ge::ChainBuildOptions options() { return ch::step_chain_options(ch::StepChainChoices{}); }

inline bool inside(std::span<const Region> w, uint64_t lo, uint64_t hi) {
    return std::any_of(w.begin(), w.end(), [&](const Region& r) { return lo >= r.va && hi <= r.va + r.bytes; });
}

inline std::string bad_range(std::span<const Region> w, const Ops& ops) {
    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        for (size_t n = 0u; n < op.tpc.tensors.size(); ++n) {
            const auto&    t = op.tpc.tensors[n];
            const uint32_t type = t.tensor_config & 0xFu;
            const uint64_t eb = type == ge::kTpcDtBf16 ? 2u : type == ge::kTpcDtFp8_143 || type == ge::kTpcDtUint8 ? 1u : 4u, va = ch::tpc_tensor_va(t);
            if (!inside(w, va, va + eb * t.dim_0_size * t.dim_1_size * t.dim_2_size * t.dim_3_size))
                return "launch " + std::to_string(i) + ": tensor " + std::to_string(n) + " outside its region";
        }
        if (op.engine_group != ge::kScalGroupMme) continue;
        const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        if (!f.unknown.empty()) return "launch " + std::to_string(i) + ": " + f.unknown;
        for (const auto* side : {&f.reads, &f.writes})
            for (const auto& s : *side)
                if (!inside(w, s.lo, s.hi)) return "launch " + std::to_string(i) + ": a matrix job outside its region";
    }
    return {};
}

struct Dev {
    ge::DirectScalCard card;
    std::string        err;
};

inline bool upload(Dev& d, uint64_t va, const void* src, uint64_t n) {
    for (uint64_t o = 0u; o < n; o += d.card.scratch_bytes()) {
        const uint64_t k = std::min<uint64_t>(d.card.scratch_bytes(), n - o);
        std::memcpy(d.card.scratch_host_ptr(), static_cast<const uint8_t*>(src) + o, k);
        if (!d.card.memcpy_h2d(va + o, d.card.scratch_dev_va(), k, nullptr, &d.err)) return false;
    }
    return true;
}

inline double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Chains {
    Dev&                                              d;
    std::vector<std::unique_ptr<ge::PreparedChain>>   c;
    explicit Chains(Dev& dev) : d(dev) {}
    ~Chains() { for (auto& x : c) d.card.free_prepared_chain(*x); }
    bool prepare(const std::vector<Ops>& list) {
        for (const Ops& ops : list) {
            c.push_back(std::make_unique<ge::PreparedChain>());
            if (!d.card.prepare_chain(ops, *c.back(), options(), &d.err)) return false;
        }
        return true;
    }
    // Median time of all chains one after the other; below 0: a launch got stuck.
    double p50(uint32_t reps) {
        std::vector<double> us;
        for (uint32_t i = 0u; i < reps + 5u; ++i) {
            const double t0 = now_us();
            for (auto& x : c)
                if (!d.card.launch_chain_sync(*x, nullptr, &d.err, 2000.0)) return -1.0;
            if (i >= 5u) us.push_back(now_us() - t0);
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2u];
    }
};

}  // namespace banz::bench
