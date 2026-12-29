// Checks of the read shadow lease (speed4 engine, BANZ_QWEN4_READ_SHADOW).
#include "banz/qwen4_read_shadow.hpp"

#include <cstdlib>
#include <cstdio>
#include <vector>

using namespace banz::qwen4;

namespace {

int g_failed = 0;
// The build defines NDEBUG, so checks do not use assert.
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ++g_failed;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

std::vector<int32_t> toks(uint32_t n, int32_t seed) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0u; i < n; ++i) v[i] = seed + int32_t(i);
    return v;
}

void test_budget_and_cap() {
    constexpr uint64_t kG = 1ULL << 30;
    CHECK(read_shadow_budget_bytes(4u, 14ULL * kG, 8ULL * kG) == 4ULL * kG);
    CHECK(read_shadow_budget_bytes(4u, 10ULL * kG, 8ULL * kG) == 2ULL * kG);
    CHECK(read_shadow_budget_bytes(4u, 7ULL * kG, 8ULL * kG) == 0u);
    CHECK(read_shadow_cap_tokens(4ULL * kG, 524288u) == 209715u);
    CHECK(read_shadow_cap_tokens(64ULL * kG, 524288u) == 524288u);
}

void test_off_never_lends() {
    ReadShadowLease l;
    const auto p = l.begin_piece(1u, 0u, 4096u, nullptr, 0u);
    CHECK(!p.use && l.owner() == kNoReadShadowOwner);
}

void test_one_read_in_pieces() {
    ReadShadowLease l;
    l.configure(16384u);
    const auto a = toks(4096u, 7), b = toks(4096u, 9000);
    const auto p0 = l.begin_piece(2u, 0u, 4096u, nullptr, 5u);  // stale tokens before a fresh read do not matter
    CHECK(p0.use && p0.valid_before == 0u && l.owner() == 2u);
    l.end_piece(2u, a.data(), 4096u, false);
    std::vector<int32_t> slot_toks = a;
    const auto p1 = l.begin_piece(2u, 4096u, 4096u, slot_toks.data(), slot_toks.size());
    CHECK(p1.use && p1.valid_before == 4096u);
    l.end_piece(2u, b.data(), 4096u, true);  // last piece ends the lease
    CHECK(l.owner() == kNoReadShadowOwner);
    slot_toks.insert(slot_toks.end(), b.begin(), b.end());
    CHECK(!l.begin_piece(2u, 8192u, 4096u, slot_toks.data(), slot_toks.size()).use);
}

void test_changed_prefix_is_refused() {
    ReadShadowLease l;
    l.configure(16384u);
    auto a = toks(4096u, 7);
    CHECK(l.begin_piece(3u, 0u, 4096u, nullptr, 0u).use);
    l.end_piece(3u, a.data(), 4096u, false);
    a[100] = -1;  // another prompt restored into the slot with the same length
    CHECK(!l.begin_piece(3u, 4096u, 4096u, a.data(), a.size()).use);
    CHECK(l.owner() == kNoReadShadowOwner);
    const auto short_prefix = toks(4095u, 7);  // tokens do not reach pos0
    CHECK(l.begin_piece(3u, 0u, 4096u, nullptr, 0u).use);
    l.end_piece(3u, toks(4096u, 7).data(), 4096u, false);
    CHECK(!l.begin_piece(3u, 4096u, 4096u, short_prefix.data(), short_prefix.size()).use);
}

void test_other_slot_takes_the_lease() {
    ReadShadowLease l;
    l.configure(16384u);
    const auto a = toks(4096u, 7);
    CHECK(l.begin_piece(1u, 0u, 4096u, nullptr, 0u).use);
    l.end_piece(1u, a.data(), 4096u, false);
    CHECK(l.begin_piece(4u, 0u, 4096u, nullptr, 0u).use && l.owner() == 4u);
    l.end_piece(1u, a.data(), 4096u, false);  // a stale end from the old owner changes nothing
    CHECK(l.owner() == 4u && l.valid_rows() == 0u);
    CHECK(!l.begin_piece(1u, 4096u, 4096u, a.data(), a.size()).use);
    CHECK(l.owner() == 4u);  // the refused old owner does not drop the new lease
}

void test_cap_and_gaps() {
    ReadShadowLease l;
    l.configure(8192u);
    const auto a = toks(4096u, 7);
    CHECK(!l.begin_piece(1u, 0u, 8193u, nullptr, 0u).use);  // longer than the arena
    CHECK(l.begin_piece(1u, 0u, 4096u, nullptr, 0u).use);
    l.end_piece(1u, a.data(), 4096u, false);
    CHECK(!l.begin_piece(1u, 4096u, 4097u, a.data(), a.size()).use);  // runs past the arena: lease ends
    CHECK(l.owner() == kNoReadShadowOwner);
    CHECK(!l.begin_piece(1u, 0u, 0u, nullptr, 0u).use);
}

}  // namespace

int main() {
    test_budget_and_cap();
    test_off_never_lends();
    test_one_read_in_pieces();
    test_changed_prefix_is_refused();
    test_other_slot_takes_the_lease();
    test_cap_and_gaps();
    if (g_failed != 0) {
        std::printf("[FAIL] qwen4_read_shadow: %d checks failed\n", g_failed);
        return EXIT_FAILURE;
    }
    std::printf("[PASS] qwen4_read_shadow 6/6\n");
    return 0;
}
