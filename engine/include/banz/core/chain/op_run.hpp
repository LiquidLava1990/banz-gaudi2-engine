// Common core: a run of single launches with no host step between them goes to the card as ONE transient chain on the
// ordered compute queue, instead of one host wait per launch (BANZ_CORE_PROMPT_OP_RUN; off unless 1 or on).
//
// Every op of a run waits for every op before it (ChainBarrierMode::kWaitAll), the order a host wait per op gives, so
// each op reads and writes what it did before; only the host waits between ops go. A caller opens a run where its code
// launches ops only and closes it before any host step (a copy, an exchange, a part that launches its own images); a
// closed run is sent and waited for once. A run that reaches `max_ops` is sent at once and the run stays open.
// 12-24: a 4 card prompt piece of 2,048 rows waited on the host after each of its about 1,300 launches (lane q4prompt).
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// "1" and "on" are on; unset and anything else are off.
inline bool parse_op_run_switch(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool op_run_from_env() noexcept {
    static const bool on = parse_op_run_switch(std::getenv("BANZ_CORE_PROMPT_OP_RUN"));
    return on;
}

struct OpRunCounts {
    uint64_t runs        = 0u;  // chains sent
    uint64_t ops         = 0u;  // ops sent inside them
    uint64_t waits_saved = 0u;  // host waits a wait per op would have taken on top
};

class OpRun {
public:
    // Sends one run as one chain and waits for it; false with `err` set when the card refuses.
    using SendFn = std::function<bool(const std::vector<::ge::ChainOpSpec>&, std::string*)>;

    explicit OpRun(uint32_t max_ops = 256u) : max_ops_(max_ops == 0u ? 1u : max_ops) {}

    bool open() const noexcept { return open_; }
    size_t queued() const noexcept { return ops_.size(); }
    const OpRunCounts& counts() const noexcept { return counts_; }

    void begin() noexcept { open_ = true; }

    // Sends what is queued and closes the run.
    bool end(const SendFn& send, std::string* err) {
        open_ = false;
        return flush(send, err);
    }

    bool add_tpc(const ::ge::TpcLaunchParams& p, const SendFn& send, std::string* err) {
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupTpc;
        op.wait_before  = ::ge::ChainBarrierMode::kWaitAll;
        op.tpc          = p;
        return add(std::move(op), send, err);
    }

    bool add_mme(const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c, const SendFn& send,
                 std::string* err) {
        if (tmpl == nullptr) {
            if (err != nullptr) *err = "op run: an MME op without a template";
            return false;
        }
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupMme;
        op.wait_before  = ::ge::ChainBarrierMode::kWaitAll;
        op.mme_tmpl     = tmpl;
        op.mme_addr_a   = a;
        op.mme_addr_b   = b;
        op.mme_addr_c   = c;
        return add(std::move(op), send, err);
    }

    // Drops what is queued unsent and closes the run: for a caller that leaves on an error, so no later launch lands in
    // a stale run.
    void discard() noexcept {
        ops_.clear();
        open_ = false;
    }

    // Sends what is queued (nothing to send is a success); the queue is empty afterwards either way.
    bool flush(const SendFn& send, std::string* err) {
        if (ops_.empty()) return true;
        const bool ok = send(ops_, err);
        if (ok) {
            ++counts_.runs;
            counts_.ops += ops_.size();
            counts_.waits_saved += ops_.size() - 1u;
        }
        ops_.clear();
        return ok;
    }

private:
    bool add(::ge::ChainOpSpec op, const SendFn& send, std::string* err) {
        ops_.push_back(std::move(op));
        return ops_.size() < max_ops_ || flush(send, err);
    }

    uint32_t                       max_ops_;
    bool                           open_ = false;
    std::vector<::ge::ChainOpSpec> ops_;
    OpRunCounts                    counts_;
};

}  // namespace banz::core::chain
