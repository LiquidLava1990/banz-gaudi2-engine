// SPDX-License-Identifier: Apache-2.0
// The one row step interface (protocol v1 and tests) and the adapter that runs a batch over it row by row.
#pragma once

#include "banz/core/serve/batch_stepper.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::serve {

// One step of every rank: on the cards (the runner's crew) or a fake (the CPU test).
class Stepper {
public:
    virtual ~Stepper() = default;
    // A new sequence: fresh KV, compressor tails and n-gram history on every rank.
    virtual bool reset(std::string& err) = 0;
    // Token `token` at position `p`; with `want` the gathered FP32 logits of the whole vocab into `logits`.
    virtual bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) = 0;
    // Per-slot reset hook (defaults to reset() for single-slot Steppers).
    virtual bool reset_slot(uint32_t slot_id, std::string& err) {
        (void)slot_id;
        return reset(err);
    }
    // Per-slot step hook (defaults to step() for single-slot Steppers).
    virtual bool step_slot(uint32_t slot_id, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                           std::string& err) {
        (void)slot_id;
        return step(p, token, want, logits, err);
    }
    // The least free HBM of any rank; every terminal frame reports it (the server's admission reads it).
    virtual uint64_t free_hbm_bytes() const = 0;
    // The chats' steering values, nullptr while steering is off (BatchStepper::steering).
    virtual ::banz::core::steer::Chats* steering() { return nullptr; }
};

// The rows of a batch one after another over a one row Stepper.
class SerialBatchStepper final : public BatchStepper {
public:
    explicit SerialBatchStepper(Stepper& inner) : inner_(inner) {}

    bool reset_slot(uint32_t slot_id, std::string& err) override { return inner_.reset_slot(slot_id, err); }

    bool step_batch(const std::vector<BatchRow>& rows,
                    uint32_t padded_bucket,
                    bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out,
                    std::string& err) override {
        (void)padded_bucket;
        (void)zero_overhead_sync;
        logits_out.resize(rows.size());
        for (size_t i = 0u; i < rows.size(); ++i) {
            const BatchRow& r = rows[i];
            if (!r.want_logits) logits_out[i].clear();
            if (!inner_.step_slot(r.slot_id, r.position, r.token, r.want_logits, logits_out[i], err)) return false;
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return inner_.free_hbm_bytes(); }
    ::banz::core::steer::Chats* steering() override { return inner_.steering(); }

private:
    Stepper& inner_;
};

}  // namespace banz::core::serve
