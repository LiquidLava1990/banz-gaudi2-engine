// SPDX-License-Identifier: Apache-2.0
// Byte buffers for saves, touched before they are asked for (banz/core/serve/warm_bytes.hpp): off, a buffer is a fresh
// zero filled one as before; on, a size asked for before comes ready, and the asking thread takes no page faults for it.
#include "banz/core/serve/warm_bytes.hpp"

#include <sys/resource.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace sv = banz::core::serve;
constexpr size_t kState = size_t{63} << 20;  // larger than any size malloc keeps, so each fresh one is mapped anew

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s\n", what);
}

long faults() {
    rusage u{};
    getrusage(RUSAGE_THREAD, &u);
    return u.ru_minflt;
}

// Page faults of this thread while it takes a buffer of `n` bytes and writes all of it.
long faults_of_a_save(sv::WarmBytes& w, size_t n) {
    const long           before = faults();
    std::vector<uint8_t> b      = w.take(n);
    std::memset(b.data(), 7, b.size());
    check(b.size() == n, "the buffer has the size asked for");
    return faults() - before;
}

void off_is_a_fresh_zero_filled_buffer() {
    sv::WarmBytes w(0u);
    check(!w.on(), "0 spares: off");
    for (int i = 0; i < 2; ++i) {
        const std::vector<uint8_t> b = w.take(4096u);
        check(b == std::vector<uint8_t>(4096u, 0u), "off: zero filled");
    }
    w.settle();
    check(w.counts().ready == 0u && w.counts().fresh == 2u, "off: nothing is kept ready");
}

void on_a_known_size_comes_ready() {
    sv::WarmBytes w(2u);
    const long    cold = faults_of_a_save(w, kState);
    w.settle();
    const long warm = faults_of_a_save(w, kState);
    std::printf("page faults of a save: fresh %ld, ready %ld\n", cold, warm);
    check(cold > 1000, "the first buffer of a size faults its pages in");
    check(warm * 100 < cold, "a ready buffer costs the asking thread next to no page faults");
    check(w.counts().ready == 1u && w.counts().fresh == 1u, "one fresh, one ready");
}

void spares_are_a_size_each_and_apart() {
    sv::WarmBytes w(2u);
    (void)w.take(100u);
    (void)w.take(300u);
    w.settle();
    auto a = w.take(100u), b = w.take(100u), c = w.take(300u);
    check(a.size() == 100u && b.size() == 100u && c.size() == 300u, "each size has its own spares");
    check(a.data() != b.data(), "two buffers, not one twice");
    check(w.counts().ready == 3u, "two spares of a size are ready together");
    check(w.take(0u).empty(), "no bytes: an empty buffer");
    w.settle();
    check(w.spare_bytes() == 2u * 100u + 2u * 300u, "taken spares are made again, no more than asked for");
}

void prepared_sizes_are_ready_at_once() {
    sv::WarmBytes w(1u);
    w.prepare(200u);
    w.settle();
    check(w.take(200u).size() == 200u && w.counts().ready == 1u && w.counts().fresh == 0u, "prepared: no fresh buffer");
}

void ends_while_it_fills() {
    for (int i = 0; i < 20; ++i) {
        sv::WarmBytes w(4u);
        w.prepare(kState / 8u);
    }
}

}  // namespace

int main() {
    off_is_a_fresh_zero_filled_buffer();
    on_a_known_size_comes_ready();
    spares_are_a_size_each_and_apart();
    prepared_sizes_are_ready_at_once();
    ends_while_it_fills();
    std::printf("%s test_core_warm_bytes: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
