// SPDX-License-Identifier: Apache-2.0
// Host unit test of the BANZ_CORE_DUAL_MICROBATCH runner wire (dual_mb_live_runner.patch). It compiles the patch's
// own "dual_mb_wire core" block, cut from the patched banz_dsv41_session.hpp into dual_mb_wire_core.inc by
// build_and_run_wire_test.sh, beside the real dual_microbatch.hpp and dual_microbatch_encoder.hpp, and drives
// dmb::execute end to end with four in-process ranks. No card, no engine tree.
//
// Checks: admission (32 and 48 split, 16, 24, 33, 52 stay whole), default-off identity, single-rank veto and
// timeout veto, compute1 absent fails closed, clean fallback (declined: zero drains, aborts, submits), the full split
// path's two queues, a failed submit's abort, the SOB lever, the input split and the SRAM tail carve.

#include "banz/core/chain/dual_microbatch_encoder.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace banz::dsv41::session {
#include "dual_mb_wire_core.inc"
}  // namespace banz::dsv41::session

namespace {

namespace dmb = ::banz::core::chain::dual_mb;
namespace w   = ::banz::dsv41::session::dual_wire;

constexpr uint32_t kHidden   = 5120u;
constexpr uint64_t kRowBytes = w::row_bytes_bf16(kHidden);
constexpr uint32_t kWorld    = 4u;
constexpr uint32_t kLayers   = 4u;
constexpr char     kSwitch[] = "BANZ_CORE_DUAL_MICROBATCH";

int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct Req {
    uint32_t bucket_rows = 0u, active_rows = 0u;
};

// Counts packet bytes the way ge::CommandStreamBuilder does for this test: 16 B a command, padded to 256 B.
struct FakeBuilder {
    std::vector<uint8_t>  buf;
    std::vector<uint32_t> lbw_addr, lbw_val;
    void                  set_command_alignment(uint32_t) {}
    void                  emit_lbw_write(uint32_t addr, uint32_t value) {
        lbw_addr.push_back(addr);
        lbw_val.push_back(value);
        buf.resize(buf.size() + 16u, 0u);
    }
    void   emit_raw() { buf.resize(buf.size() + 16u, 0u); }
    void   pad_to_256() { buf.resize((buf.size() + 255u) & ~size_t{255u}, 0u); }
    size_t size() const { return buf.size(); }
};

struct QueueCounts {
    uint32_t q0_signals = 0u, q1_signals = 0u, q0_bars = 0u, q1_bars = 0u, works = 0u, waits = 0u;
    bool     built      = false;
};

// Stands in for DualMbLivePort: the same vote fold (local and compute1 and a plan), the vote through dual_wire's
// callback, and the real dual_wire::build_queue on submit.
struct FakePort {
    std::function<dmb::Admission(const Req&, bool, const dmb::Plan&, std::string*)> vote;
    bool        compute1  = true;
    bool        submit_ok = true;
    dmb::Arena  sram{0x100000ULL, 480ULL * 1024ULL};
    int         votes = 0, drains = 0, zeros = 0, submits = 0, aborts = 0;
    QueueCounts counts;

    dmb::Arena     free_sram() const noexcept { return sram; }
    dmb::Admission all_rank_vote(const Req& r, bool local_ok, const dmb::Plan& p, std::string* e) {
        ++votes;
        return vote(r, local_ok && compute1 && static_cast<bool>(p), p, e);
    }
    bool drain_both(std::string*) { return ++drains > 0; }
    bool zero_sobs(const dmb::Fences&, uint32_t, std::string*) { return ++zeros > 0; }
    bool submit_and_wait(const dmb::QueueBuffers& q, const dmb::Plan& p, dmb::EncoderStats&, std::string* e) {
        ++submits;
        const std::array<uint32_t, 4> lbu{0xA0u, 0xA4u, 0xA8u, 0xACu};
        const auto encode = [this](const dmb::QueueCommand& c, int, FakeBuilder& cb, uint32_t&, std::string*) {
            counts.works += c.op == dmb::Op::work ? 1u : 0u;
            counts.waits += c.op == dmb::Op::wait ? 1u : 0u;
            cb.emit_raw();
            return true;
        };
        FakeBuilder b0, b1;
        counts.built = w::build_queue(q.mme_unpack, p, lbu, b0, encode, counts.q0_bars, e) &&
                       w::build_queue(q.roce_tpc, p, lbu, b1, encode, counts.q1_bars, e);
        counts.q0_signals = uint32_t(b0.lbw_addr.size());
        counts.q1_signals = uint32_t(b1.lbw_addr.size());
        return counts.built && submit_ok;
    }
    void abort_and_drain() noexcept { ++aborts; }
};

struct RankRun {
    FakePort          port;
    w::SramExchange   ex;
    dmb::Result       result = dmb::Result::declined;
    dmb::EncoderStats stats{};
    bool              eligible = true;
    uint64_t          epoch    = 0u;
    std::string       err;
};

// Four ranks through dmb::execute at once, each on its own thread, voting on one board.
std::vector<RankRun> run_crew(uint32_t rows, const std::function<void(uint32_t, RankRun&)>& tune) {
    auto                 board = std::make_shared<w::VoteBoard>(kWorld);
    std::vector<RankRun> runs(kWorld);
    w::SobSpan           sobs{0u, 4000u, true};
    for (uint32_t r = 0u; r < kWorld; ++r) {
        runs[r].port.vote = w::vote_fn<Req>(board, r, runs[r].epoch, 1000.0);
        runs[r].ex.res    = w::resources_of(sobs);
        tune(r, runs[r]);
    }
    std::vector<std::thread> threads;
    for (uint32_t r = 0u; r < kWorld; ++r) {
        threads.emplace_back([&runs, r, rows] {
            RankRun&                            run = runs[r];
            dmb::DualMicrobatchEncoder<FakePort> enc(run.port);
            const Req                            req{rows, rows};
            run.result = dmb::execute(run.ex, enc, req, kLayers, kHidden, run.stats, &run.err, run.eligible);
        });
    }
    for (std::thread& t : threads) t.join();
    check(board->open_epochs() == 0u, "every epoch closes after all ranks leave");
    return runs;
}

bool all_result(const std::vector<RankRun>& runs, dmb::Result want) {
    return std::all_of(runs.begin(), runs.end(), [want](const RankRun& r) { return r.result == want; });
}

bool clean_decline(const std::vector<RankRun>& runs) {
    return std::all_of(runs.begin(), runs.end(), [](const RankRun& r) {
        return r.result == dmb::Result::declined && r.port.drains == 0 && r.port.zeros == 0 &&
               r.port.submits == 0 && r.port.aborts == 0 && r.ex.aborts == 0u &&
               w::route_of(r.result) == w::Route::single;
    });
}

void test_admission() {
    set_env(kSwitch, "1");
    struct Case {
        uint32_t         rows;
        dmb::SplitReason want;
        uint64_t         half_bytes;
    };
    const Case cases[] = {
        {32u, dmb::SplitReason::ok, 16u * kRowBytes},
        {48u, dmb::SplitReason::ok, 24u * kRowBytes},
        {16u, dmb::SplitReason::below_min_rows, 0u},
        {24u, dmb::SplitReason::below_min_rows, 0u},
        {33u, dmb::SplitReason::odd_rows, 0u},
        {52u, dmb::SplitReason::half_exceeds_rs_ag, 0u},
        {64u, dmb::SplitReason::half_exceeds_rs_ag, 0u},
        {1u, dmb::SplitReason::below_min_rows, 0u},
    };
    for (const Case& c : cases) {
        const w::Admit a = w::admit_rows(c.rows, kRowBytes, dmb::enabled());
        check(a.reason == c.want, "admit rows " + std::to_string(c.rows) + " -> " + dmb::split_reason_name(a.reason));
        check(a.half_bytes == c.half_bytes, "half bytes of rows " + std::to_string(c.rows));
        if (a) check(a.half == c.rows / 2u && a.half_bytes < dmb::kRsAgMinBytes, "half strictly below 256 KiB");
    }
    check(w::admit_rows(32u, kRowBytes, true).half_bytes == 160u * 1024u, "32 -> 16+16 = 160 KiB");
    check(w::admit_rows(48u, kRowBytes, true).half_bytes == 240u * 1024u, "48 -> 24+24 = 240 KiB");
    const std::array<uint32_t, 11> padded{1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};
    check(w::split_buckets(padded, kRowBytes, true) == std::vector<uint32_t>({32u, 48u}), "boot splits 32 and 48 only");
}

void test_default_off() {
    const char* offs[] = {nullptr, "0", "", "true", "1 ", "01", "on"};
    for (const char* v : offs) {
        set_env(kSwitch, v);
        const std::string tag = v == nullptr ? "unset" : std::string("'") + v + "'";
        check(!dmb::enabled(), "switch " + tag + " is off");
        check(w::admit_rows(32u, kRowBytes, dmb::enabled()).reason == dmb::SplitReason::disabled, "off: 32 whole");
        const std::array<uint32_t, 2> b{32u, 48u};
        check(w::split_buckets(b, kRowBytes, dmb::enabled()).empty(), "off: no half plan compiles");
    }
    set_env(kSwitch, nullptr);
    const std::vector<RankRun> runs = run_crew(32u, [](uint32_t, RankRun&) {});
    check(clean_decline(runs), "off: execute declines with no vote side effect");
    check(std::all_of(runs.begin(), runs.end(), [](const RankRun& r) { return r.port.votes == 0 && r.epoch == 0u; }),
          "off: no rank even votes");
}

void test_vote_board() {
    const auto vote_all = [](w::VoteBoard& board, uint64_t epoch, uint32_t no_rank, uint32_t skip_rank) {
        std::vector<dmb::Admission> out(kWorld, dmb::Admission::error);
        std::vector<std::thread>    th;
        for (uint32_t r = 0u; r < kWorld; ++r) {
            if (r == skip_rank) continue;
            th.emplace_back([&, r] { out[r] = board.vote(r, epoch, r != no_rank, 60.0); });
        }
        for (std::thread& t : th) t.join();
        return out;
    };
    w::VoteBoard board(kWorld);
    const auto   yes = vote_all(board, 1u, kWorld, kWorld);
    check(std::all_of(yes.begin(), yes.end(), [](dmb::Admission a) { return a == dmb::Admission::dual; }),
          "four yes votes split");
    const auto veto = vote_all(board, 2u, 2u, kWorld);
    check(std::all_of(veto.begin(), veto.end(), [](dmb::Admission a) { return a == dmb::Admission::single; }),
          "rank 2 alone declines: every rank single");
    const auto late = vote_all(board, 3u, kWorld, 3u);
    check(late[0] == dmb::Admission::single && late[1] == dmb::Admission::single && late[2] == dmb::Admission::single,
          "a missing rank times the others out to single");
    check(board.vote(3u, 3u, true, 60.0) == dmb::Admission::single, "the late rank reads the veto, never dual");
    check(board.open_epochs() == 0u, "board empty after every epoch closes");
    w::VoteBoard bad(kWorld);
    check(bad.vote(kWorld, 1u, true, 1.0) == dmb::Admission::single, "a rank outside the world votes single");
    check(w::VoteBoard(0u).vote(0u, 1u, true, 1.0) == dmb::Admission::single, "an empty world votes single");
    check(w::board_for(&bad, kWorld) == w::board_for(&bad, kWorld), "one board per crew");
}

void test_compute1_absent_and_fallback() {
    set_env(kSwitch, "1");
    auto runs = run_crew(32u, [](uint32_t r, RankRun& run) { run.port.compute1 = r != 1u; });
    check(clean_decline(runs), "compute1 absent on rank 1: every rank single, nothing drained or aborted");
    check(std::all_of(runs.begin(), runs.end(), [](const RankRun& r) { return r.port.votes == 1; }), "every rank voted");
    runs = run_crew(48u, [](uint32_t r, RankRun& run) { run.eligible = r != 3u; });
    check(clean_decline(runs), "halves not staged on rank 3: every rank single");
    runs = run_crew(52u, [](uint32_t, RankRun&) {});
    check(all_result(runs, dmb::Result::declined), "52 rows never split");
    w::Ready ready{true, true, true, true, true};
    check(std::string(w::missing(ready)).empty(), "all parts present: may vote yes");
    ready.compute1 = false;
    check(std::string(w::missing(ready)).find("compute1") != std::string::npos, "names compute1 when it is absent");
    ready = w::Ready{true, true, false, true, true};
    check(std::string(w::missing(ready)).find("encode_dual_slice") != std::string::npos, "names the slice encoder");
    ready = w::Ready{false, true, true, true, true};
    check(std::string(w::missing(ready)).find("INCHAIN_SRAM") != std::string::npos, "names the SRAM tail conflict");
}

void test_split_path() {
    set_env(kSwitch, "1");
    for (const uint32_t rows : {32u, 48u}) {
        const auto runs = run_crew(rows, [](uint32_t, RankRun&) {});
        check(all_result(runs, dmb::Result::completed), "rows " + std::to_string(rows) + ": every rank split");
        for (const RankRun& r : runs) {
            check(r.port.drains == 1 && r.port.zeros == 1 && r.port.submits == 1 && r.port.aborts == 0,
                  "split: one drain, one SOB zero, one submit");
            check(r.port.counts.built && r.port.counts.q0_signals == 2u * kLayers &&
                      r.port.counts.q1_signals == 2u * kLayers,
                  "split: each queue signals its two SOBs every layer");
            check(r.port.counts.q1_bars == kLayers && r.port.counts.q0_bars == 0u, "split: compute1 advances CG a layer");
            check(r.port.counts.works == 4u * kLayers && r.port.counts.waits == 4u * kLayers - 1u, "split: 4L works");
            check(r.stats.slice_a_bytes == r.stats.slice_b_bytes && r.stats.max_half_bytes < dmb::kRsAgMinBytes,
                  "split: halves equal and one hop");
            check(w::route_of(r.result) == w::Route::dual_done, "split: route done");
        }
    }
    const auto runs = run_crew(32u, [](uint32_t r, RankRun& run) { run.port.submit_ok = r != 0u; });
    check(runs[0].result == dmb::Result::failed && runs[0].port.aborts == 1 && runs[0].ex.aborts == 1u,
          "failed submit: abort and drain, external abort signalled");
    check(w::route_of(runs[0].result) == w::Route::failed, "failed submit: the step stops");
}

void test_sob_lever() {
    w::SobSpan  s;
    std::string why;
    check(w::parse_sobs(nullptr, s, why) && !s.set, "unset lever: no quartet, no refusal");
    check(w::parse_sobs("", s, why) && !s.set, "empty lever: no quartet");
    check(w::parse_sobs("2:4000", s, why) && s.set && s.sm_dcore == 2u && s.first == 4000u, "2:4000 parses");
    const char* bad[] = {"4:4000", "0:8189", "0:2046", "0:8182", "x:1", "0:", ":5", "0:99999999999", "0:4000:1"};
    for (const char* v : bad) {
        why.clear();
        check(!w::parse_sobs(v, s, why) && !s.set && !why.empty(), std::string("lever refuses ") + v);
    }
    const dmb::Resources r = w::resources_of(w::SobSpan{1u, 6000u, true});
    check(r.first_sob == 6000u && r.sob_count == 4u && r.sm_dcore == 1u, "resources from the lever");
    check(w::resources_of(w::SobSpan{}).sob_count == 0u, "no lever: no SOBs, plan() declines");
}

void test_inputs_and_carve() {
    using Map = std::map<std::string, std::vector<uint8_t>>;
    Map in;
    for (uint32_t j = 0u; j < 4u; ++j) in["step.tokens"].push_back(uint8_t(j));
    std::vector<uint8_t> pre(4u * 2u * 4u);
    for (size_t i = 0u; i < pre.size() / 4u; ++i) std::memcpy(&pre[i * 4u], &i, 1u);
    in["step.ffn_pre"] = pre;  // {rows=4, values=2} row fastest: value c of row j at j + 4c
    Map         a, b;
    std::string why;
    const auto  fastest = [](const std::string& n) { return n == "step.ffn_pre"; };
    check(w::split_rows(in, 4u, fastest, a, b, why), "inputs split");
    check(a["step.tokens"] == std::vector<uint8_t>({0u, 1u}) && b["step.tokens"] == std::vector<uint8_t>({2u, 3u}),
          "row-major tensor splits at its middle");
    check(a["step.ffn_pre"][0] == 0u && a["step.ffn_pre"][4] == 1u && a["step.ffn_pre"][8] == 4u &&
              a["step.ffn_pre"][12] == 5u && b["step.ffn_pre"][0] == 2u && b["step.ffn_pre"][8] == 6u,
          "row-fastest tensor splits by rows");
    in["step.odd"] = {1u, 2u, 3u};
    check(!w::split_rows(in, 4u, fastest, a, b, why) && !why.empty(), "a tensor of no whole rows refuses the split");
    check(w::int32_rows(std::vector<uint8_t>{7u, 0u, 0u, 0u, 9u, 0u, 0u, 0u}) == std::vector<int32_t>({7, 9}),
          "positions read as int32 rows");
    const w::Carve c = w::carve_tail(0x1000000ULL, 3006ULL * 1024ULL, 48u, kRowBytes);
    check(c.slots.bytes == 480u * 1024u && c.slots.va % 256u == 0u && c.slots.va + c.slots.bytes <= 0x1000000ULL + 3006ULL * 1024ULL,
          "the slots take 480 KiB off the window top");
    check(c.half_window_bytes == c.slots.va - 0x1000000ULL, "the halves compile below the slots");
    check(w::carve_tail(0x1000ULL, 100u * 1024u, 48u, kRowBytes).slots.bytes == 0u, "a small window carves nothing");
    const dmb::Fences f{10u, 11u, 12u, 13u};
    check(w::sob_index(f, 12u) == 2 && w::sob_index(f, 99u) == -1, "quartet slots");
    dmb::Plan p{};
    p.sob = f;
    std::vector<dmb::QueueCommand> q(1u);
    q[0].op     = dmb::Op::signal;
    q[0].sob_id = 77u;
    FakeBuilder cb;
    uint32_t    bars = 0u;
    std::string err;
    const auto  never = [](const dmb::QueueCommand&, int, FakeBuilder&, uint32_t&, std::string*) { return true; };
    check(!w::build_queue(q, p, {}, cb, never, bars, &err) && !err.empty(), "a SOB outside the quartet refuses");
}

}  // namespace

int main() {
    test_admission();
    test_default_off();
    test_vote_board();
    test_compute1_absent_and_fallback();
    test_split_path();
    test_sob_lever();
    test_inputs_and_carve();
    set_env(kSwitch, nullptr);
    std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
