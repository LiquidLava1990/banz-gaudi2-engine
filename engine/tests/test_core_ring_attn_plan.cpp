// CTest core_ring_attn_plan: the launch numbers of the grouped head ring attention (banz/core/attention/ring_attn_plan.hpp).
// Splits keep the cores busy without a merge that costs more than it saves, a ring is taken only in whole blocks that
// hold the widest window, and shapes the kernel does not cover are refused. No card.
#include "banz/core/attention/ring_attn_plan.hpp"

#include <cstdio>

namespace {

namespace at   = banz::core::attention;
int g_failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

at::RingAttnStep step(uint32_t heads, uint32_t kv, uint32_t rows, uint32_t longest, uint32_t window) {
    at::RingAttnStep s{};
    s.heads    = heads;
    s.kv_heads = kv;
    s.head_dim = 128u;
    s.rows     = rows;
    s.longest  = longest;
    s.scale    = 0.5f;
    if (window > 0u) s.ring = at::make_window_ring(window, 1u, 128u);
    return s;
}

void check_splits() {
    check(at::ring_attn_plan(step(32u, 2u, 1u, 9000u, 2048u)).splits == 3u, "8 head groups, 1 row: 3 splits fill 24 cores");
    check(at::ring_attn_plan(step(8u, 1u, 1u, 100000u, 0u)).splits == 12u, "2 head groups, 1 row: 12 splits");
    check(at::ring_attn_plan(step(32u, 2u, 3u, 9000u, 2048u)).splits == 1u, "24 boxes need no split");
    check(at::ring_attn_plan(step(8u, 1u, 1u, 100u, 0u)).splits == 1u, "one block is never split");
    at::RingAttnStep forced = step(8u, 1u, 1u, 1000u, 0u);
    forced.splits           = 5u;
    check(at::ring_attn_plan(forced).splits == 5u, "a given split count is taken");
}

void check_numbers() {
    const auto p = at::ring_attn_plan(step(32u, 2u, 2u, 9000u, 2048u));
    check(p.valid() && p.keys.grid[0] == 32u && p.keys.grid[1] == 2u && p.keys.grid[2] == p.splits, "key pass grid");
    check(p.merge.grid[2] == 1u && p.keys.box_heads == 4u && p.merge.box_heads == 4u, "merge pass grid and boxes");
    check(p.keys.srfs == std::array<uint32_t, 6>{0x3F000000u, 0u, 2048u, 16u, 2u, p.splits}, "key pass scalars");
    check(p.merge.srfs[1] == 1u && p.merge.srfs[5] == p.splits, "merge pass scalars");
    check(p.part_bytes == 512ull * 32u * 2u * p.splits && p.stat_bytes == 512ull * 8u * 2u * p.splits, "scratch bytes");
    const auto full = at::ring_attn_plan(step(32u, 2u, 2u, 9000u, 0u));
    check(full.keys.srfs[2] == 0u && full.keys.srfs[3] == 0u, "a full layer has no window and no ring");
}

void check_refusals() {
    at::RingAttnStep s = step(32u, 2u, 1u, 100u, 0u);
    s.head_dim         = 256u;
    check(!at::ring_attn_plan(s).valid(), "head size 256");
    check(!at::ring_attn_plan(step(6u, 1u, 1u, 100u, 0u)).valid(), "heads not in groups of 4");
    check(!at::ring_attn_plan(step(8u, 4u, 1u, 100u, 0u)).valid(), "fewer than 4 heads a KV head");
    check(!at::ring_attn_plan(step(16u, 3u, 1u, 100u, 0u)).valid(), "heads not divided by the KV heads");
    check(!at::ring_attn_plan(step(8u, 1u, 0u, 100u, 0u)).valid(), "no rows");
    s      = step(8u, 1u, 1u, 100u, 0u);
    s.ring = at::WindowRing{2048u, 2055u};
    check(!at::ring_attn_plan(s).valid(), "a ring of broken blocks");
}

}  // namespace

int main() {
    check_splits();
    check_numbers();
    check_refusals();
    std::printf("core_ring_attn_plan: %d failures\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
