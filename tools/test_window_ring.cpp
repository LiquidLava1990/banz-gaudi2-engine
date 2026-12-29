// CTest core_window_ring: the slot math of a decode window ring for a plain grouped attention layer (any model; the
// window and the rows a step writes come from the spec and the engine). Ring rows hold every key a step's query rows
// need, a position lands on pos % ring rows, a query reads exactly its window as at most two spans in position order,
// a cut may go back ring_room rows and no further, and a windowed layer holds ring rows a chat where a full layer holds
// the context. Checked against a brute force model of the ring (write every position, read back by position). No card.
#include "banz/core/attention/window_ring.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using banz::core::attention::RingRead;
using banz::core::attention::WindowRing;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void check_ring_rows() {
    namespace wa = banz::core::attention;
    const WindowRing plain = wa::make_window_ring(2048u, 1u, 1u);
    check(plain.valid() && plain.window == 2048u && plain.ring_rows == 2048u, "plain decode: ring rows = window");
    check(wa::ring_room(plain) == 0u, "plain decode: no room to go back");
    const WindowRing verify = wa::make_window_ring(2048u, 8u, 1u);
    check(verify.ring_rows == 2055u && wa::ring_room(verify) == 7u, "verify of 8 rows: window + 7");
    const WindowRing tiled = wa::make_window_ring(2048u, 8u, 128u);
    check(tiled.ring_rows == 2176u && wa::ring_room(tiled) == 128u, "rounded up to a 128 row tile");
    check(!wa::make_window_ring(0u, 1u, 1u).valid(), "window 0 refused");
    check(!wa::make_window_ring(2048u, 0u, 1u).valid(), "0 step rows refused");
    check(!wa::make_window_ring(2048u, 1u, 0u).valid(), "round 0 refused");
    check(!wa::make_window_ring(0xFFFFFFF0u, 64u, 1u).valid(), "ring rows past 32 bits refused");
}

// Brute force: write positions 0..newest into a ring of ring_rows, then read the query's window by position.
std::vector<uint64_t> brute_ring(const WindowRing& r, uint64_t newest) {
    std::vector<uint64_t> held(r.ring_rows, ~0ull);
    for (uint64_t p = 0u; p <= newest; ++p) held[p % r.ring_rows] = p;
    return held;
}

bool read_matches(const WindowRing& r, uint64_t newest, uint64_t q_pos, std::string& why) {
    namespace wa = banz::core::attention;
    const std::vector<uint64_t> held = brute_ring(r, newest);
    const RingRead rd = wa::ring_read(r, q_pos);
    const uint64_t first = q_pos + 1u > r.window ? q_pos + 1u - r.window : 0u;
    if (rd.first_pos != first || rd.keys != q_pos + 1u - first) return (why = "first or keys", false);
    uint64_t want = first;
    uint32_t total = 0u;
    for (uint32_t s = 0u; s < rd.spans; ++s) {
        for (uint32_t i = 0u; i < rd.span[s].count; ++i, ++want) {
            const uint32_t row = rd.span[s].first + i;
            if (row >= r.ring_rows || held[row] != want) return (why = "row " + std::to_string(row), false);
        }
        total += rd.span[s].count;
    }
    if (total != rd.keys || want != q_pos + 1u) return (why = "span total", false);
    return true;
}

void check_reads() {
    namespace wa = banz::core::attention;
    for (const uint32_t step_rows : {1u, 4u, 8u}) {
        const WindowRing r = wa::make_window_ring(16u, step_rows, 1u);
        for (uint64_t newest = 0u; newest < 70u; ++newest) {
            // Every query row of the last step (newest - step_rows + 1 .. newest) reads its whole window.
            for (uint64_t back = 0u; back < step_rows && back <= newest; ++back) {
                std::string why;
                const uint64_t q = newest - back;
                check(wa::ring_holds(r, newest, q), "ring holds q " + std::to_string(q) + " newest " +
                                                        std::to_string(newest));
                check(read_matches(r, newest, q, why), "read q " + std::to_string(q) + " newest " +
                                                           std::to_string(newest) + " rows " +
                                                           std::to_string(step_rows) + ": " + why);
            }
        }
    }
    const WindowRing r = wa::make_window_ring(2048u, 1u, 1u);
    const RingRead wrap = wa::ring_read(r, 5000u);
    check(wrap.spans == 2u && wrap.span[0].first == 905u && wrap.span[0].count == 1143u &&
              wrap.span[1].first == 0u && wrap.span[1].count == 905u,
          "position 5000: rows 905..2047 then 0..904");
    const RingRead young = wa::ring_read(r, 99u);
    check(young.spans == 1u && young.span[0].first == 0u && young.keys == 100u, "a young chat reads its 100 rows");
    const RingRead edge = wa::ring_read(r, 4095u);
    check(edge.spans == 1u && edge.span[0].first == 0u && edge.span[0].count == 2048u, "aligned end: one span");
}

// ring_holds agrees with the brute ring for every query of every chat length: true exactly when each key is there.
void check_holds_brute() {
    namespace wa = banz::core::attention;
    for (const uint32_t step_rows : {1u, 3u, 8u}) {
        const WindowRing r = wa::make_window_ring(16u, step_rows, 4u);
        for (uint64_t newest = 0u; newest < 60u; ++newest) {
            const std::vector<uint64_t> held = brute_ring(r, newest);
            for (uint64_t q = 0u; q <= newest; ++q) {
                const uint64_t first = q + 1u > r.window ? q + 1u - r.window : 0u;
                bool all = true;
                for (uint64_t p = first; p <= q; ++p) all = all && held[p % r.ring_rows] == p;
                check(wa::ring_holds(r, newest, q) == all,
                      "holds q " + std::to_string(q) + " newest " + std::to_string(newest));
            }
        }
    }
}

void check_holds_and_room() {
    namespace wa = banz::core::attention;
    const WindowRing r = wa::make_window_ring(2048u, 8u, 1u);
    check(wa::ring_holds(r, 10000u, 10000u - 7u), "room 7: q 7 back held");
    check(!wa::ring_holds(r, 10000u, 10000u - 8u), "room 7: q 8 back overwritten");
    check(!wa::ring_holds(r, 10000u, 10001u), "a query past the newest row is refused");
    check(wa::ring_holds(r, 100u, 0u), "a chat shorter than the ring holds every row");
    // The cut rule of the core slot pool: a cut to L needs L >= high_mark - ring_room.
    check(wa::ring_room(r) == r.ring_rows - r.window, "ring_room feeds KvSlotPoolConfig::ring_room");
}

void check_chat_rows_and_bytes() {
    namespace wa = banz::core::attention;
    const WindowRing r = wa::make_window_ring(2048u, 1u, 1u);
    check(wa::chat_rows(r, true, 131072u) == 2048u, "windowed layer at 128K: ring rows");
    check(wa::chat_rows(r, true, 1000u) == 1000u, "windowed layer, short chat: its rows");
    check(wa::chat_rows(r, false, 131072u) == 131072u, "full layer: the context");
    // 1 KV head a card (2 KV heads on 4 cards), head 128, FP8 values: K and V = 256 B a row.
    check(wa::ring_kv_bytes(r, 1u, 128u, 1u) == 2048ull * 256u, "ring bytes: rows x K and V");
    check(wa::ring_kv_bytes(r, 2u, 128u, 2u) == 2048ull * 1024u, "ring bytes: 2 heads BF16");
}

}  // namespace

int main() {
    check_ring_rows();
    check_reads();
    check_holds_brute();
    check_holds_and_room();
    check_chat_rows_and_bytes();
    std::printf("core_window_ring: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
