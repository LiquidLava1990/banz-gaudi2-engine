// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace banz::core::chain::dual_mb {

inline constexpr uint64_t KiB = 1024;
inline constexpr uint64_t MiB = 1024 * KiB;
inline constexpr uint64_t sram_limit = 3006 * KiB;  // after RMW and guards
inline constexpr uint64_t ring_limit = 32 * MiB;
inline constexpr uint32_t min_rows = 16;
inline constexpr uint32_t last_sram_rows = 48;

inline bool enabled() noexcept {
    const char* v = std::getenv("BANZ_CORE_DUAL_MICROBATCH");
    return v && v[0] == '1' && v[1] == '\0';
}

enum class Placement { single, sram, rx_tx_hbm };
enum class Batch : uint8_t { A, B };
enum class Stream : uint8_t { mme_unpack, roce_tpc };
enum class Op : uint8_t { wait, work, signal, advance_cg };
enum class Admission { single, dual, error };
enum class Result { declined, completed, failed };

struct Arena {
    uint64_t va = 0, bytes = 0;
};

// Only the unoccupied middle of the KSOB pool, after both rings and before PChain.
// Scratch is a contiguous, exclusively leasable extent. Never sum disjoint VAs.
struct Resources {
    uint32_t first_sob = 0, sob_count = 0, sm_dcore = 0;
    Arena sram{}, rx_tx_hbm{};
};

struct Slice {
    uint32_t first_row = 0, rows = 0;
    Arena slot{};
};

struct Fences {
    uint32_t SOB_A_MME_DONE, SOB_A_ROCE_DONE, SOB_B_MME_DONE, SOB_B_ROCE_DONE;
};

struct Plan {
    Placement placement = Placement::single;
    uint32_t layers = 0, sm_dcore = 0;
    std::array<Slice, 2> batch{};
    Fences sob{};
    explicit operator bool() const noexcept { return placement != Placement::single; }
};

inline Plan plan(uint32_t rows, uint32_t layers, const Resources& r,
                 uint64_t bytes_per_row = 10 * KiB) noexcept {
    const uint32_t first = r.first_sob;
    if (!enabled() || rows < min_rows || !layers || layers > 0x7fff ||
        r.sob_count < 4 || first > 8191 - 3 || first / 2048 != (first + 3) / 2048 ||
        r.sm_dcore > 3 || !bytes_per_row || bytes_per_row % 256) return {};

    const bool local = rows <= last_sram_rows;
    const Arena arena = local ? r.sram : r.rx_tx_hbm;
    const uint64_t cap = local ? sram_limit : ring_limit;
    if (!arena.va || arena.va % 256 || bytes_per_row > cap / rows) return {};
    const uint64_t total = rows * bytes_per_row;
    if (total > arena.bytes || arena.va > UINT64_MAX - total) return {};

    const uint32_t a = rows / 2;
    const uint64_t offset = a * bytes_per_row;
    Plan p{};
    p.placement = local ? Placement::sram : Placement::rx_tx_hbm;
    p.layers = layers;
    p.sm_dcore = r.sm_dcore;
    p.batch[0] = {0, a, {arena.va, offset}};
    p.batch[1] = {a, rows - a, {arena.va + offset, total - offset}};
    p.sob = {first, first + 1, first + 2, first + 3};
    return p;
}

struct Event {
    Stream stream;
    Op op;
    uint32_t layer;
    Batch batch;
    uint32_t sob = 0, target = 0;
};

// Append to two ordered device queues. Wait is >= target, signal publishes
// target after all stage writes. Start with four zeroed SOBs after prior drain.
// Never block the host on a wait while encoding its producer. Work includes
// all dependent sub-operations for the slice, including the final TPC tail.
template<class Append>
bool emit(const Plan& p, Append&& append) {
    if (!p) return false;
    constexpr auto compute = Stream::mme_unpack, comm = Stream::roce_tpc;
    for (uint32_t l = 0; l < p.layers; ++l) {
        for (const Batch b : {Batch::A, Batch::B}) {
            const auto m = b == Batch::A ? p.sob.SOB_A_MME_DONE : p.sob.SOB_B_MME_DONE;
            const auto r = b == Batch::A ? p.sob.SOB_A_ROCE_DONE : p.sob.SOB_B_ROCE_DONE;
            if (l && !append(Event{compute, Op::wait, l, b, r, l})) return false;
            if (!append(Event{compute, Op::work, l, b}) ||
                !append(Event{compute, Op::signal, l, b, m, l + 1}) ||
                !append(Event{comm, Op::wait, l, b, m, l + 1}) ||
                !append(Event{comm, Op::work, l, b}) ||
                !append(Event{comm, Op::signal, l, b, r, l + 1})) return false;
        }
        // FIFO order on comm joins A and B. A can already start the next layer.
        if (!append(Event{comm, Op::advance_cg, l, Batch::B})) return false;
    }
    return append(Event{compute, Op::wait, p.layers - 1, Batch::B,
                        p.sob.SOB_B_ROCE_DONE, p.layers});
}

// All ranks vote, including those with insufficient local resources. Only a
// unanimous serial decision permits replay on the normal walk. begin() must
// drain the previous epoch and zero the SOBs before either queue runs.
template<class Exchange, class Encoder, class Request, class Stats>
Result execute(Exchange& exchange, Encoder& encoder, const Request& req, uint32_t layers,
               uint32_t hidden, Stats& stats, std::string* err, bool eligible = true) {
    if (!enabled() || req.bucket_rows < min_rows) return Result::declined;
    Plan p{};
    if (eligible && req.active_rows == req.bucket_rows) {
        auto resources = exchange.dual_mb_resources();
        resources.sram = encoder.free_sram();
        p = plan(req.bucket_rows, layers, resources, uint64_t{hidden} * sizeof(uint16_t));
    }
    const auto vote = encoder.agree(req, p, err);
    if (vote == Admission::single) return Result::declined;
    if (vote != Admission::dual || !p) {
        exchange.signal_external_abort("dual microbatch admission failed");
        return Result::failed;
    }
    const bool ok = exchange.with_dual_mb_slots(p.placement == Placement::rx_tx_hbm, [&] {
        if (encoder.begin(req, p, err) &&
            emit(p, [&](const Event& ev) { return encoder.append(ev, err); }) &&
            encoder.submit_and_wait(stats, err)) return true;
        exchange.signal_external_abort("dual microbatch encoding or launch failed");
        encoder.abort_and_drain();
        return false;
    });
    return ok ? Result::completed : Result::failed;
}

}  // namespace banz::core::chain::dual_mb
