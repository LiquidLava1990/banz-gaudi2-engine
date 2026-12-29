// SPDX-License-Identifier: Apache-2.0
// Host unit and dry-chain parity tests for DualMicrobatchEncoder and TwoQueueOrderVerifier.
// Verifies default-off gating, even split byte thresholds (< 256 KiB per half vs RS+AG),
// odd/small row fallback safety, zero fence/SOB hazards across 40 layers, overlap windows,
// RX arena lease lifecycle, rank veto consensus, abort-and-drain, and BF16 reduction parity.

#include "banz/core/chain/dual_microbatch_encoder.hpp"
#include "banz/core/chain/sum_chain_card.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace banz::core::chain::dual_mb;

namespace {

constexpr uint32_t kLayers = 40u;
constexpr uint32_t kHidden = 5120u;
constexpr uint64_t kRowBytes = uint64_t{kHidden} * sizeof(uint16_t);  // 10 KiB BF16

struct EnvGuard {
    static constexpr const char* kName = "BANZ_CORE_DUAL_MICROBATCH";
    std::string prev;
    bool had = false;
    EnvGuard() {
        if (const char* v = std::getenv(kName)) {
            had = true;
            prev = v;
        }
    }
    ~EnvGuard() {
        if (had) setenv(kName, prev.c_str(), 1);
        else unsetenv(kName);
    }
    void set(const char* v) { setenv(kName, v, 1); }
    void clear() { unsetenv(kName); }
};

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct FakeReq {
    uint32_t bucket_rows = 0u;
    uint32_t active_rows = 0u;
};

struct FakeStats {
    uint64_t dual_steps = 0u;
    uint64_t overlap_windows = 0u;
    uint64_t max_half_bytes = 0u;
};

struct FakeExchange {
    Resources room{1074u, 54u, 0u, {}, {0x40000000ULL, 32ULL * MiB}};
    int probes = 0;
    int aborts = 0;
    int leases = 0;
    bool rx_leased = false;
    bool lease_ok = true;
    bool leased_during_run = false;

    Resources dual_mb_resources() {
        ++probes;
        return room;
    }
    void signal_external_abort(const char*) { ++aborts; }

    template <class Run>
    bool with_dual_mb_slots(bool borrow_rx, Run&& run) {
        if (!borrow_rx) return run();
        if (!lease_ok) {
            ++aborts;
            return false;
        }
        ++leases;
        rx_leased = true;
        const bool ok = run();
        leased_during_run = rx_leased;
        rx_leased = false;
        return ok;
    }
};

struct FakePort {
    Arena sram{0x10000000ULL, sram_limit};
    Admission force_vote = Admission::dual;
    bool force_use_local_vote = true;
    bool fail_drain = false;
    bool fail_zero = false;
    bool fail_submit = false;
    int votes = 0;
    int last_local_ok = -1;
    int drains = 0;
    int zeros = 0;
    int submits = 0;
    int aborts = 0;
    bool rx_held_at_abort = false;
    const FakeExchange* ex = nullptr;
    OrderVerifyResult last_verify{};

    Arena free_sram() const noexcept { return sram; }

    Admission all_rank_vote(const FakeReq&, bool local_ok, const Plan&, std::string*) {
        ++votes;
        last_local_ok = local_ok ? 1 : 0;
        if (force_use_local_vote) return local_ok ? Admission::dual : Admission::single;
        return force_vote;
    }

    bool drain_both(std::string* err) {
        ++drains;
        if (fail_drain) {
            if (err) *err = "injected drain failure";
            return false;
        }
        return true;
    }

    bool zero_sobs(const Fences& sob, uint32_t sm_dcore, std::string* err) {
        ++zeros;
        if (fail_zero || !validate_quartet(sob, sm_dcore)) {
            if (err) *err = "injected zero failure";
            return false;
        }
        return true;
    }

    bool submit_and_wait(const QueueBuffers& q, const Plan& p, FakeStats& st, std::string* err) {
        ++submits;
        last_verify = verify_two_queue_order(p, q);
        if (!last_verify.ok) {
            if (err) *err = last_verify.error;
            return false;
        }
        if (fail_submit) {
            if (err) *err = "injected submit failure";
            return false;
        }
        ++st.dual_steps;
        st.overlap_windows = last_verify.overlap_windows;
        st.max_half_bytes = p.batch[0].slot.bytes > p.batch[1].slot.bytes
                                ? p.batch[0].slot.bytes
                                : p.batch[1].slot.bytes;
        return true;
    }

    void abort_and_drain() noexcept {
        ++aborts;
        if (ex) rx_held_at_abort = ex->rx_leased;
    }
};

struct FakeBackend {
    std::function<Result(const FakeReq&, uint32_t, uint32_t, FakeStats&, std::string*, bool)> dual_microbatch_fn;
};

// Minimal BF16 <-> FP32 RNE conversion for exact rank-order sum parity testing.
float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

std::vector<uint16_t> rank_order_sum_slice(const std::vector<std::vector<uint16_t>>& ranks,
                                           size_t first_row,
                                           size_t rows) {
    const size_t begin = first_row * kHidden;
    const size_t count = rows * kHidden;
    std::vector<uint16_t> out(count, 0u);
    for (size_t i = 0; i < count; ++i) {
        float acc = bf16_to_f32(ranks[0][begin + i]);
        for (size_t r = 1; r < ranks.size(); ++r) acc += bf16_to_f32(ranks[r][begin + i]);
        out[i] = f32_to_bf16_rne(acc);
    }
    return out;
}

void test_default_off_and_explicit_zero() {
    EnvGuard env;
    FakeExchange ex;
    FakePort port;
    DualMicrobatchEncoder<FakePort> enc(port);
    FakeStats st;
    std::string err;

    env.clear();
    require(!enabled(), "unset env must be disabled");
    require(execute(ex, enc, FakeReq{32u, 32u}, kLayers, kHidden, st, &err) == Result::declined,
            "unset env must decline");
    require(ex.probes == 0 && port.votes == 0 && port.submits == 0 && ex.aborts == 0,
            "unset env must touch nothing");

    env.set("0");
    require(!enabled(), "env=0 must be disabled");
    require(execute(ex, enc, FakeReq{32u, 32u}, kLayers, kHidden, st, &err) == Result::declined,
            "env=0 must decline");
    require(ex.probes == 0 && port.votes == 0 && port.submits == 0 && ex.aborts == 0,
            "env=0 must touch nothing");
}

void test_rs_ag_byte_thresholds_and_splits() {
    EnvGuard env;
    env.set("1");

    // 32 -> 16+16 (160 KiB each < 256 KiB; full 32 rows = 320 KiB >= 256 KiB)
    const SplitCheck s32 = check_split(32u, kRowBytes);
    require(static_cast<bool>(s32) && s32.slice_a_rows == 16u && s32.slice_b_rows == 16u &&
                s32.slice_a_bytes == 160ULL * KiB && s32.all_halves_one_hop,
            "32 rows must split 16+16 at 160 KiB (< 256 KiB)");

    // 48 -> 24+24 (240 KiB each < 256 KiB; full 48 rows = 480 KiB >= 256 KiB)
    const SplitCheck s48 = check_split(48u, kRowBytes);
    require(static_cast<bool>(s48) && s48.slice_a_rows == 24u && s48.slice_b_rows == 24u &&
                s48.slice_a_bytes == 240ULL * KiB && s48.all_halves_one_hop,
            "48 rows must split 24+24 at 240 KiB (< 256 KiB)");

    // 52 rows at 10 KiB -> 260 KiB/half >= 256 KiB (not one-hop)
    const SplitCheck s52 = check_split(52u, kRowBytes, kSplitMinRows, kRsAgMinBytes, true);
    require(!s52.all_halves_one_hop && s52.slice_a_bytes == 260ULL * KiB,
            "52 rows halves must exceed 256 KiB threshold");

    // Small & odd row counts fall back safely by default.
    for (uint32_t rows : {0u, 1u, 8u, 15u, 16u, 17u, 24u, 25u, 31u, 33u, 47u, 49u}) {
        const SplitCheck sc = check_split(rows, kRowBytes);
        require(!sc, "small or odd row count must decline under default split policy");
    }

    // Verify 16 and 24 remain admissible when caller explicitly lowers split_min_rows to 16.
    const SplitCheck s16 = check_split(16u, kRowBytes, min_rows);
    const SplitCheck s24 = check_split(24u, kRowBytes, min_rows);
    require(static_cast<bool>(s16) && s16.slice_a_bytes == 80ULL * KiB &&
                static_cast<bool>(s24) && s24.slice_a_bytes == 120ULL * KiB,
            "16 and 24 split cleanly when split_min_rows=16");
}

void test_execute_sram_and_hbm_40_layers() {
    EnvGuard env;
    env.set("1");

    // SRAM tier: 32 and 48 rows
    for (uint32_t rows : {32u, 48u}) {
        FakeExchange ex;
        FakePort port;
        port.ex = &ex;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeBackend backend;
        banz::core::chain::bind_dual_microbatch_card(backend, ex, enc);
        FakeStats st;
        std::string err;

        const Result r = backend.dual_microbatch_fn(FakeReq{rows, rows}, kLayers, kHidden, st, &err, true);
        require(r == Result::completed, "SRAM even bucket must complete");
        require(ex.leases == 0 && ex.aborts == 0, "SRAM path must not lease HBM RX or abort");
        require(port.drains == 1 && port.zeros == 1 && port.submits == 1, "expected 1 drain/zero/submit");
        require(port.last_verify.ok, "two-queue order verifier must pass");
        require(port.last_verify.signals == 4u * kLayers, "expected 160 release signals");
        require(port.last_verify.waits == 4u * kLayers - 1u, "expected 159 waits (incl. final join)");
        require(port.last_verify.cg_advances == kLayers, "expected 40 CG advances");
        require(port.last_verify.overlap_windows >= kLayers, "expected genuine MME || RoCE overlap");
        require(enc.stats().all_halves_one_hop, "both SRAM halves must stay < 256 KiB");
        require(st.max_half_bytes == uint64_t{rows / 2u} * kRowBytes, "wrong half wire bytes");
        require(st.max_half_bytes < kRsAgMinBytes, "half wire bytes must be < 256 KiB");
        for (const auto& cmd : enc.queues().roce_tpc) {
            require(cmd.one_hop_fused_eligible && !cmd.rs_ag_required,
                    "roce_tpc command must mark one-hop fused reduce eligible");
        }
    }

    // HBM tier: 512, 1024, 2048 rows (RX lease acquired & released)
    for (uint32_t rows : {512u, 1024u, 2048u}) {
        FakeExchange ex;
        FakePort port;
        port.ex = &ex;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeStats st;
        std::string err;

        const Result r = execute(ex, enc, FakeReq{rows, rows}, kLayers, kHidden, st, &err, true);
        require(r == Result::completed, "HBM even bucket must complete");
        require(ex.leases == 1 && ex.leased_during_run && !ex.rx_leased,
                "HBM RX lease must be held during execution and released after");
        require(port.last_verify.ok && port.last_verify.cg_advances == kLayers,
                "HBM two-queue order verifier must pass");
        require(!enc.stats().all_halves_one_hop, "HBM >= 512 halves exceed 256 KiB RS+AG threshold");
        for (const auto& cmd : enc.queues().roce_tpc) {
            require(cmd.rs_ag_required && !cmd.one_hop_fused_eligible,
                    "HBM roce_tpc command must mark rs_ag_required");
        }
    }
}

void test_fallback_veto_and_abort_paths() {
    EnvGuard env;
    env.set("1");

    // Odd rows (33) and small rows (16 under default split_min_rows=32) fall back with zero abort.
    for (uint32_t rows : {1u, 8u, 15u, 16u, 17u, 24u, 31u, 33u, 49u}) {
        FakeExchange ex;
        FakePort port;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeStats st;
        std::string err;
        const Result r = execute(ex, enc, FakeReq{rows, rows}, kLayers, kHidden, st, &err, true);
        require(r == Result::declined, "odd/small bucket must decline cleanly");
        require(ex.aborts == 0 && ex.leases == 0 && port.submits == 0,
                "clean decline must not abort, lease, or submit");
    }

    // Padded bucket declines cleanly.
    {
        FakeExchange ex;
        FakePort port;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeStats st;
        std::string err;
        require(execute(ex, enc, FakeReq{32u, 30u}, kLayers, kHidden, st, &err, true) == Result::declined,
                "padded bucket must decline");
        require(port.votes == 1 && port.last_local_ok == 0 && ex.aborts == 0,
                "padded bucket must still participate in rank vote");
    }

    // Single-rank veto causes unanimous decline.
    {
        FakeExchange ex;
        FakePort port;
        port.force_use_local_vote = false;
        port.force_vote = Admission::single;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeStats st;
        std::string err;
        require(execute(ex, enc, FakeReq{32u, 32u}, kLayers, kHidden, st, &err, true) == Result::declined,
                "rank veto must decline cleanly");
        require(ex.aborts == 0 && port.submits == 0, "rank veto must not abort or launch");
    }

    // Post-admission submit failure aborts and drains BEFORE releasing HBM RX lease.
    {
        FakeExchange ex;
        FakePort port;
        port.ex = &ex;
        port.fail_submit = true;
        DualMicrobatchEncoder<FakePort> enc(port);
        FakeStats st;
        std::string err;
        require(execute(ex, enc, FakeReq{512u, 512u}, kLayers, kHidden, st, &err, true) == Result::failed,
                "submit failure must return failed");
        require(ex.aborts == 1 && port.aborts == 1 && port.rx_held_at_abort && !ex.rx_leased,
                "abort_and_drain must run while RX lease is still held, then release");
    }

    // Invalid quartet (cross-bank-group, duplicate ID, out-of-range) rejected.
    require(!validate_quartet({2046u, 2047u, 2048u, 2049u}, 0u), "cross-bank-group quartet must fail");
    require(!validate_quartet({100u, 100u, 102u, 103u}, 0u), "duplicate SOB quartet must fail");
    require(!validate_quartet({8189u, 8190u, 8191u, 8192u}, 0u), "out-of-range SOB quartet must fail");
    require(!validate_quartet({100u, 101u, 102u, 103u}, 4u), "invalid sm_dcore must fail");
}

void test_bf16_partition_parity() {
    EnvGuard env;
    env.set("1");
    constexpr uint32_t rows = 48u;
    std::vector<std::vector<uint16_t>> ranks(4, std::vector<uint16_t>(rows * kHidden, 0u));
    for (uint32_t r = 0; r < 4; ++r) {
        for (size_t i = 0; i < rows * kHidden; ++i) {
            const float val = (i % 7 == 0) ? -0.0f : static_cast<float>(((i + r * 13u) % 19u) - 9) * 0.25f;
            ranks[r][i] = f32_to_bf16_rne(val);
        }
    }
    const auto full = rank_order_sum_slice(ranks, 0u, rows);
    const Plan p = plan(rows, kLayers, Resources{1074u, 54u, 0u, {0x10000000ULL, sram_limit}, {}});
    require(static_cast<bool>(p), "plan(48) must succeed");
    const auto half_a = rank_order_sum_slice(ranks, p.batch[0].first_row, p.batch[0].rows);
    const auto half_b = rank_order_sum_slice(ranks, p.batch[1].first_row, p.batch[1].rows);
    std::vector<uint16_t> joined;
    joined.reserve(full.size());
    joined.insert(joined.end(), half_a.begin(), half_a.end());
    joined.insert(joined.end(), half_b.begin(), half_b.end());
    require(joined == full, "split microbatch rank-order BF16 reduction must be bit-identical to full");
}

void test_negative_hazard_detection() {
    EnvGuard env;
    env.set("1");
    const Plan p = plan(32u, 2u, Resources{1074u, 54u, 0u, {0x10000000ULL, sram_limit}, {}});
    require(static_cast<bool>(p), "plan(32) must succeed");
    QueueBuffers q;
    FakePort port;
    DualMicrobatchEncoder<FakePort> enc(port);
    std::string err;
    require(enc.begin(FakeReq{32u, 32u}, p, &err), "begin failed");
    require(emit(p, [&](const Event& ev) { return enc.append(ev, &err); }), "emit failed");
    q = enc.queues();
    require(verify_two_queue_order(p, q).ok, "valid schedule must verify");

    // Corrupt by removing the cross-layer recycle wait on layer 1 Batch A -> must catch WAW hazard.
    for (auto it = q.mme_unpack.begin(); it != q.mme_unpack.end(); ++it) {
        if (it->op == Op::wait && it->layer == 1u && it->batch == Batch::A) {
            q.mme_unpack.erase(it);
            break;
        }
    }
    const auto bad = verify_two_queue_order(p, q);
    require(!bad.ok, "missing recycle wait must be caught as a hazard");
}

}  // namespace

int main() try {
    test_default_off_and_explicit_zero();
    test_rs_ag_byte_thresholds_and_splits();
    test_execute_sram_and_hbm_40_layers();
    test_fallback_veto_and_abort_paths();
    test_bf16_partition_parity();
    test_negative_hazard_detection();
    std::puts("PASS dual_microbatch_encoder: default-off, 32->16+16 (160 KiB) & 48->24+24 (240 KiB), "
              "40L 160 signals / 159 waits / 40 CG advances, zero hazards, veto/abort, bit-exact parity");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
