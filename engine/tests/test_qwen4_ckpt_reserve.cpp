// Host test for the checkpoint slab reserve (banz/pinned_hugepage_cache.hpp). Saving a chat's end-of-prompt
// checkpoint must not map new huge pages while the chat is writing. No card needed.
#include "banz/pinned_hugepage_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using banz::host_mem::AllocBacking;
using banz::host_mem::PinnedBuffer;
using banz::host_mem::PinnedHugePagePool;
using banz::host_mem::PinnedPoolConfig;
using banz::host_mem::ReservePages;

constexpr size_t kSlab = size_t(6u) << 20;
int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

PinnedPoolConfig config() {
    PinnedPoolConfig c{};
    c.slab_bytes = size_t(4u) << 20;
    c.max_pool_bytes = size_t(256u) << 20;
    return c;
}

void test_saves_after_reserve_never_map_huge_pages() {
    PinnedHugePagePool pool(config());
    check(pool.reserve(3u, kSlab, 60000.0) == 3u, "three slabs are reserved");
    const auto before = pool.stats();
    std::vector<PinnedBuffer> live;
    for (int i = 0; i < 3; ++i) live.push_back(pool.allocate(kSlab));
    check(pool.stats().slab_count == before.slab_count, "the first saves map nothing new");
    live.push_back(pool.allocate(kSlab));
    check(live.back().valid(), "a save past the reserve still gets memory");
    check(live.back().backing == AllocBacking::FallbackAligned2MiB, "and it comes from base pages");
    check(pool.stats().hugepage_bytes == before.hugepage_bytes, "no huge page is mapped while serving");
    for (const auto& b : live) check(pool.release(b), "release");
    check(pool.allocate(kSlab).valid() && pool.stats().slab_count == before.slab_count + 1u, "slabs are reused");
}

void test_base_page_reserve() {
    PinnedHugePagePool pool(config());
    check(pool.reserve(3u, kSlab, 60000.0, ReservePages::Base) == 3u, "three base page slabs are reserved");
    check(pool.stats().hugepage_bytes == 0u, "and none of them asks for huge pages");
    const auto slabs = pool.stats().slab_count;
    const PinnedBuffer b = pool.allocate(kSlab);
    check(b.valid() && b.backing == AllocBacking::FallbackAligned2MiB, "a save gets a base page slab");
    check(pool.stats().slab_count == slabs, "and maps nothing new");
}

void test_limits() {
    PinnedHugePagePool timed(config());
    check(timed.reserve(4u, kSlab, -1.0) == 0u, "no time means no slabs");
    PinnedPoolConfig small = config();
    small.max_pool_bytes = size_t(13u) << 20;
    PinnedHugePagePool capped(small);
    check(capped.reserve(4u, kSlab, 60000.0) == 2u, "the pool cap bounds the reserve");
}

#if defined(__linux__)
void test_today_without_reserve() {
    PinnedHugePagePool pool(config());
    const PinnedBuffer b = pool.allocate(kSlab);
    check(b.valid() && b.backing != AllocBacking::FallbackAligned2MiB, "without a reserve a save maps huge pages");
}
#endif

}  // namespace

int main() {
    test_saves_after_reserve_never_map_huge_pages();
    test_base_page_reserve();
    test_limits();
#if defined(__linux__)
    test_today_without_reserve();
#endif
    if (g_failures) {
        std::printf("test_qwen4_ckpt_reserve: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_qwen4_ckpt_reserve: all passed\n");
    return 0;
}
