// SPDX-License-Identifier: Apache-2.0
#include "banz/core/chain/dual_microbatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace banz::core::chain::dual_mb;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + " " #x); } while (false)

static void set_switch(const char* value) {
    constexpr auto name = "BANZ_CORE_DUAL_MICROBATCH";
#ifdef _WIN32
    CHECK(_putenv_s(name, value) == 0);
#else
    CHECK((*value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

// Synthetic VAs. The captured small ring ends at 1072, pre=1073.
constexpr Resources room{1074, 256 - 202, 1, {0x10000000, sram_limit}, {0x20000000, 24 * MiB}};
constexpr unsigned layers = 40;

static void boundaries() {
    for (const char* off : {"", "0", "true", "10", "1 "}) {
        set_switch(off);
        int calls = 0;
        const auto p = plan(32, layers, room);
        CHECK(!p && !emit(p, [&](Event) { ++calls; return true; }) && calls == 0);
    }
    set_switch("1");
    for (unsigned n = 0; n < 16; ++n) CHECK(!plan(n, layers, room));
    for (unsigned n : {16u, 17u, 24u, 32u, 48u, 49u, 511u, 512u, 1024u, 2048u}) {
        const auto p = plan(n, layers, room);
        CHECK(p && p.placement == (n <= 48 ? Placement::sram : Placement::rx_tx_hbm));
        const auto& [a, b] = p.batch;
        CHECK(a.first_row == 0 && a.rows == n / 2 && b.first_row == a.rows && b.rows == n - a.rows);
        CHECK(a.slot.va == (n <= 48 ? room.sram.va : room.rx_tx_hbm.va));
        CHECK(b.slot.va == a.slot.va + a.slot.bytes);
        CHECK(a.slot.bytes == a.rows * 10 * KiB && b.slot.bytes == b.rows * 10 * KiB);
    }
    auto r = room;
    r.sram.bytes = 160 * KiB - 1;
    r.rx_tx_hbm.bytes = 5120 * KiB - 1;
    CHECK(!plan(16, layers, r) && !plan(512, layers, r));
    ++r.sram.bytes;
    ++r.rx_tx_hbm.bytes;
    CHECK(plan(16, layers, r) && plan(512, layers, r));
    r = room;
    r.sram.bytes = r.rx_tx_hbm.bytes = UINT64_MAX;
    CHECK(!plan(48, layers, r, 65 * KiB) && !plan(3277, layers, r));
    CHECK(!plan(UINT32_MAX, layers, r, UINT64_MAX - 255));
    CHECK(!plan(16, 0, r) && !plan(16, 32768, r) && !plan(16, layers, r, 0));
    r.sram.va = UINT64_MAX - 255;
    CHECK(!plan(16, layers, r));
    r = room;
    r.sob_count = 3;
    CHECK(!plan(16, layers, r));
    r.sob_count = 4;
    for (auto id : {2046u, 8190u, UINT32_MAX}) {
        r.first_sob = id;
        CHECK(!plan(16, layers, r));
    }
}

// Replay two FIFO clocks. A wait alone imports time from the opposite queue.
// Check the exact generation consumed before each read and slot overwrite,
// including when the network is slower than compute.
struct Timeline {
    double clock[2]{}, published[4]{}, last_compute = 0;
    unsigned signals[4]{}, waited[4]{}, works[4]{}, cg = 0;

    void apply(Event e, double a, double b) {
        const unsigned q = unsigned(e.stream), mb = unsigned(e.batch), l = e.layer;
        CHECK(q < 2 && mb < 2 && l < layers);
        const unsigned out = 2 * mb + q, in = out ^ 1u;
        if (e.op == Op::wait) {
            CHECK(e.sob == room.first_sob + in && e.target == waited[in] + 1);
            CHECK(signals[in] == e.target);
            clock[q] = std::max(clock[q], published[in]);
            ++waited[in];
        } else if (e.op == Op::work) {
            CHECK(works[out] == l && signals[out] == l && waited[in] == l + q);
            CHECK(clock[q] >= published[in]);
            clock[q] += q ? b : a;
            ++works[out];
            if (!q) last_compute = clock[q];
        } else if (e.op == Op::signal) {
            CHECK(e.sob == room.first_sob + out && e.target == l + 1);
            CHECK(works[out] == l + 1 && signals[out] == l && waited[out] == l);
            published[out] = clock[q];
            ++signals[out];
        } else {
            CHECK(q == 1 && mb == 1 && cg == l && signals[1] == l + 1 && signals[3] == l + 1);
            ++cg;
        }
    }
};

static Timeline simulate(const Plan& p, double a, double b) {
    Timeline t;
    CHECK(emit(p, [&](Event e) { t.apply(e, a, b); return true; }));
    CHECK(t.cg == layers && t.clock[0] == t.clock[1]);
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(t.signals[i] == layers && t.works[i] == layers);
        CHECK(t.waited[i] == layers - (i == 1)); // final B joins A on the same FIFO
    }
    CHECK(std::abs(t.clock[1] - (2 * layers * std::max(a, b) + std::min(a, b))) < 1e-6);
    return t;
}

struct Request { unsigned bucket_rows, active_rows; };
struct FakeCard {
    bool borrowed = false, poisoned = false, drained = false, decline = false;
    unsigned probes = 0, votes = 0, events = 0, fail_at = 0;
    Resources dual_mb_resources() { ++probes; return room; }
    Arena free_sram() const { return room.sram; }
    Admission agree(Request, const Plan& p, std::string*) {
        ++votes;
        return p && !decline ? Admission::dual : Admission::single;
    }
    bool with_dual_mb_slots(bool rx, auto run) {
        borrowed = rx;
        const bool ok = run();
        borrowed = false;
        return ok;
    }
    bool begin(Request, const Plan& p, std::string*) const {
        CHECK(borrowed == (p.placement == Placement::rx_tx_hbm));
        return true;
    }
    bool append(Event, std::string*) { return ++events != fail_at; }
    bool submit_and_wait(unsigned& stats, std::string*) { stats = events; return true; }
    void signal_external_abort(const char*) { poisoned = true; }
    void abort_and_drain() { CHECK(poisoned && borrowed); drained = true; }
};

static void dispatch() {
    FakeCard card;
    unsigned stats = 123;
    const auto run = [&](Request req) { return execute(card, card, req, layers, 5120, stats, nullptr); };
    set_switch("0");
    CHECK(run({32, 32}) == Result::declined && stats == 123 && !card.probes && !card.votes);
    set_switch("1");
    CHECK(run({32, 15}) == Result::declined && run({8, 8}) == Result::declined && !card.probes);
    CHECK(card.votes == 1);
    CHECK(execute(card, card, Request{32, 32}, layers, 5120, stats, nullptr, false) == Result::declined);
    CHECK(card.votes == 2 && !card.probes && !card.events);
    card.decline = true;
    CHECK(run({32, 32}) == Result::declined && stats == 123 && !card.events);
    card.decline = false;
    CHECK(run({4096, 4096}) == Result::declined && !card.events);
    CHECK(run({32, 32}) == Result::completed && stats == 13 * layers - 1);
    card = {};
    card.fail_at = 17;
    CHECK(run({512, 512}) == Result::failed && card.events == 17);
    CHECK(card.poisoned && card.drained && !card.borrowed);
}

// Read the supplied numeric fixture directly. Only the seven bucket objects
// use the exact "rows" key. A missing field or extra bucket fails the test.
static double number(std::string_view obj, const std::string& key) {
    const auto pos = obj.find("\"" + key + "\"");
    CHECK(pos != obj.npos);
    const auto colon = obj.find(':', pos);
    CHECK(colon != obj.npos);
    const char* start = obj.data() + colon + 1;
    char* end = nullptr;
    const double value = std::strtod(start, &end);
    CHECK(end > start && end <= obj.data() + obj.size() && std::isfinite(value));
    return value;
}

static void compare(const char* path) {
    std::ifstream file(path);
    CHECK(file.good());
    const std::string json{std::istreambuf_iterator<char>(file), {}};
    std::string_view rest(json);
    std::vector<std::string_view> buckets;
    constexpr std::string_view key = "\"rows\"";
    CHECK(rest.find(key) != rest.npos);
    rest.remove_prefix(rest.find(key));
    while (!rest.empty()) {
        const auto next = rest.find(key, key.size());
        buckets.push_back(rest.substr(0, next));
        rest.remove_prefix(buckets.back().size());
    }
    CHECK(buckets.size() == 7);
    constexpr unsigned expected[] = {16, 24, 32, 48, 512, 1024, 2048};
    double residual_ms_per_row = 0;
    std::puts("rows    raw finite ms   fitted steady ms   JSON ms   fitted gain %");
    for (size_t i = buckets.size(); i-- > 0;) {
        const auto read = [&](const char* name) { return number(buckets[i], name); };
        const unsigned n = expected[i];
        CHECK(read("rows") == n && read("mb_rows") == n / 2);
        const auto p = plan(n, layers, room);
        CHECK((p.batch[0].slot.bytes + p.batch[1].slot.bytes) == KiB * read("mb_2slot_buf_kib"));
        const double serial = read("serial_40l_ms"), target = read("pingpong_40l_ms");
        const double a = read("stream_a_mb"), b = read("stream_b_mb");
        const auto t = simulate(p, a, b);
        const double mme = read("mme_unpack_total"), tpc = b - read("roce_mb");
        CHECK(std::abs(2 * a - mme - read("dense_reread_tax") - read("exp_split_tax")) < 0.21);
        // Replace serial MME, RoCE and the overlapping vector work. Retain all
        // other serial work. The JSON has no complete cycle or drain equation.
        const double other = serial - layers * (mme + read("roce_serial") + 2 * tpc - read("sob_barrier_tax")) / 1000;
        const double finite = other + t.clock[1] / 1000;
        CHECK(std::abs(finite / target - 1) < 0.006 && finite < serial);
        const double steady = other + t.last_compute / 1000;
        // Calibrate one residual on 2048 only. Six smaller buckets are held out.
        if (n == 2048) residual_ms_per_row = (target - steady) / n;
        const double fitted = steady + n * residual_ms_per_row;
        const double gain = 100 * (serial / fitted - 1);
        CHECK(std::abs(fitted - target) < 0.011);
        CHECK(std::abs(serial - fitted - read("ms_saved")) < 0.011);
        CHECK(std::abs(gain - read("speedup_pct")) < 0.05);
        CHECK(std::abs(serial - target - read("ms_saved")) < 0.0011);
        CHECK(std::abs(100 * (serial / target - 1) - read("speedup_pct")) < 0.01);
        std::printf("%4u %16.4f %18.4f %9.3f %14.3f\n", n, finite, fitted, target, gain);
    }
}

int main(int argc, char** argv) try {
    boundaries();
    dispatch();
    simulate(plan(17, layers, room), 1, 5);
    simulate(plan(48, layers, room), 2, 2);
    compare(argc > 1 ? argv[1] : "wall1_dual_mb_blueprint.json");
    std::puts("PASS host only: fallback, placement, abort, 40 CG joins, 160 signals, zero fence hazards");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
