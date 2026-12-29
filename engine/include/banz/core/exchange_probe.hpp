// Core exchange probe: one all-reduce and one all-gather over a group of 2 to 8 cards on the engine's own collective
// (RoceOrShmCollective), every card's output bytes compared with the host's rank order result, every call timed.
// Model free; the group size comes from the collective. The same run code drives the cards
// (tools/banz_core_exchange_probe.cpp) and the CPU synthetic mesh (engine/tests/test_core_exchange_probe.cpp), so the
// host test runs the exact calls the card program makes. Every call has a time limit; on the first failure every rank
// stops after its current call and the run returns, so a stuck exchange ends on its own.
#pragma once

#include "banz/core/exchange_plan.hpp"
#include "banz/direct_roce_nic.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace banz::core {

// Largest message one probe call moves a card (2 MiB); sizes are multiples of 128 B.
inline constexpr uint32_t kExchangeProbeMaxBytes = 2u * 1024u * 1024u;

// The BF16 input of `rank` for a message of `numel` elements: finite, different for every rank and offset, with
// mantissas whose FP32 sum rounds, so a sum in another rank order differs.
void fill_exchange_input(uint32_t rank, size_t numel, std::vector<uint16_t>& out);

// out[i] = BF16 round to nearest even of (in[0][i] + in[1][i] + ... ) summed in FP32 in rank order.
void rank_order_sum_bf16(const std::vector<std::vector<uint16_t>>& in, std::vector<uint16_t>& out);

// Parses "4096,65536" into sizes; refuses, naming the text, an empty list, a size of 0, one not a multiple of 128 and
// one above kExchangeProbeMaxBytes.
bool parse_exchange_sizes(const std::string& list, std::vector<uint32_t>& out, std::string* err);

struct CallTimes {
    uint32_t calls  = 0u;
    double   min_us = 0.0, p50_us = 0.0, p90_us = 0.0, max_us = 0.0;
};

// Min, median, 90th percentile and max of the samples (nearest rank); all 0 for none.
CallTimes summarize_times(std::vector<double> us);

// Card or host memory by rank and device address.
class ExchangeMemory {
public:
    virtual ~ExchangeMemory() = default;
    virtual bool put(uint32_t rank, uint64_t va, const uint8_t* data, size_t bytes, std::string* err) = 0;
    virtual bool get(uint32_t rank, uint64_t va, uint8_t* out, size_t bytes, std::string* err) = 0;
};

// One rank's buffers: the input (src), the all-reduce output (dst) of kExchangeProbeMaxBytes each, and the all-gather
// output of world x kExchangeProbeMaxBytes.
struct ExchangeRankBuffers {
    uint64_t src = 0u, dst = 0u, gather = 0u;
};

// One lasting thread a rank, for the whole run: a card's launches must come from the thread that opened it
// (DirectScalCard's ECB owner check), so the card program opens, drives and closes rank r's card on thread r only.
class RankWorkers {
public:
    explicit RankWorkers(uint32_t ways);
    ~RankWorkers();  // ends and joins every thread after its current job
    RankWorkers(const RankWorkers&)            = delete;
    RankWorkers& operator=(const RankWorkers&) = delete;

    uint32_t        size() const;
    std::thread::id thread_of(uint32_t rank) const;
    // Runs `job` on rank `rank`'s thread and waits; false with the job's cause, or for a rank outside the group.
    bool on(uint32_t rank, const std::function<bool(std::string*)>& job, std::string* err);
    // Runs job(r) on every rank's own thread at once and waits for all.
    void all(const std::function<void(uint32_t)>& job);

private:
    struct Worker;
    std::vector<std::unique_ptr<Worker>> workers_;
};

struct ExchangeRun {
    RoceOrShmCollective*             coll = nullptr;
    ExchangeMemory*                  mem  = nullptr;
    std::vector<ExchangeRankBuffers> bufs;           // one per rank of coll
    uint32_t                         iters      = 1u;
    double                           timeout_ms = 2000.0;
    RankWorkers*                     workers    = nullptr;  // one per rank of coll; every rank call runs on its own
    ExchangeWire                     wire{};                // optional wire settings (apply_env_exchange_wire_overrides)
};

struct ExchangeOutcome {
    bool        called    = false;  // every call of every rank returned true
    bool        equal     = false;  // every rank's output equals the host result, after the first and the last call
    bool        timed_out = false;  // a call failed on its time limit
    int32_t     bad_rank  = -1;     // first rank whose output differs, -1 when none
    int64_t     bad_byte  = -1;     // its first differing byte
    CallTimes   times;              // per call: from the common start to the last rank's return, host clock
    std::string err;
};

// Rank order BF16 all-reduce of `bytes` on every rank with algorithm `algo` (DirectFullMesh or
// FullMeshScatterGather). The collective needs deterministic_fixed_order and a reduce hook.
ExchangeOutcome run_allreduce_case(const ExchangeRun& run, uint32_t bytes, DeterministicArAlgorithm algo);

// All-gather: every rank's `bytes` land at offset rank x bytes of every rank's gather buffer (alltoall_roce_rank
// with one source; the own slice is written by the host before the first call).
ExchangeOutcome run_allgather_case(const ExchangeRun& run, uint32_t bytes);

}  // namespace banz::core
