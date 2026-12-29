// Host test of the chunk scan template cache pick (banz/core/attention/chunk_scan_cache.hpp), lane q4gdn 12-24.
// Card session q4p1 (12-24 6:48 PM ET, 4 cards) read the linear attention of every 2,048 row prompt piece with the
// one row at a time recurrence: phases wy_gdn 812 ms against about 67 on one card, "wy_layers":0, and no refusal line.
// The 4 card runner asked its main template cache (the pack's mme_tp4.bzf1: no batched template at all) whether a chunk
// scan fits; the batched chunk templates sit in the pack's second cache, which nothing loaded. pick_scan_cache names
// the first loaded cache that holds a chunk step's two batched templates for the card's value heads (or twice them,
// padded), or says which keys none holds.
//
// Optional: test_core_chunk_scan_cache <main.bzf1> <second.bzf1> checks the real pack files as well.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "banz/core/attention/chunk_scan_cache.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

void put(ge::MmeDescriptorCache& c, const ge::MmeShapeKey& key) {
    ge::MmeDescriptorTemplate t{};
    t.key = key;
    c.insert(t);
}

void put_step(ge::MmeDescriptorCache& c, uint32_t chunk, uint32_t v_heads) {
    put(c, banz::core::attention::scan_state_key(chunk, v_heads));
    put(c, banz::core::attention::scan_grad_key(chunk, v_heads));
}

void part1_switch() {
    namespace at = banz::core::attention;
    check(!at::parse_scan_cache_switch(nullptr), "unset is off");
    check(!at::parse_scan_cache_switch(""), "empty is off");
    check(!at::parse_scan_cache_switch("0"), "0 is off");
    check(!at::parse_scan_cache_switch("off"), "off is off");
    check(!at::parse_scan_cache_switch("yes"), "anything else is off");
    check(at::parse_scan_cache_switch("1"), "1 is on");
    check(at::parse_scan_cache_switch("on"), "on is on");
}

void part2_keys() {
    namespace at = banz::core::attention;
    const ge::MmeShapeKey s = at::scan_state_key(64u, 16u);
    check(s.m == 64u && s.k == 128u && s.n == 128u && s.trans_a == 0u && s.trans_b == 1u && s.batch == 16u &&
              s.dtype == ge::MmeDType::BF16 && s.out_dtype == ge::MmeDType::BF16,
          "state key: C x 128 x 128, B transposed, BF16 out, batch = value heads");
    const ge::MmeShapeKey g = at::scan_grad_key(16u, 8u);
    check(g.m == 128u && g.k == 16u && g.n == 128u && g.trans_a == 1u && g.trans_b == 0u && g.batch == 8u &&
              g.dtype == ge::MmeDType::BF16 && g.out_dtype == ge::MmeDType::FP32,
          "grad key: 128 x C x 128, A transposed, FP32 out, batch = value heads");
}

void part3_pick() {
    namespace at = banz::core::attention;
    ge::MmeDescriptorCache empty;
    const at::ScanCachePick none = at::pick_scan_cache({&empty}, 8u);
    check(none.cache == nullptr, "a cache without batched templates is not picked");
    check(none.why.find("M=64 K=128 N=128") != std::string::npos && none.why.find("batch 8") != std::string::npos &&
              none.why.find("batch 16") != std::string::npos,
          "the reason names the step shape and both head counts tried (" + none.why + ")");

    const at::ScanCachePick nothing = at::pick_scan_cache({}, 8u);
    check(nothing.cache == nullptr && !nothing.why.empty(), "no cache: none picked, with a reason");
    const at::ScanCachePick zero = at::pick_scan_cache({&empty}, 0u);
    check(zero.cache == nullptr && !zero.why.empty(), "0 value heads: none picked, with a reason");

    ge::MmeDescriptorCache padded;
    put_step(padded, 64u, 16u);
    const at::ScanCachePick p = at::pick_scan_cache({&empty, nullptr, &padded}, 8u);
    check(p.cache == &padded && p.index == 2u && p.v_heads == 16u && p.chunk == 64u,
          "8 heads take the cache holding the padded 16 head step (nullptr skipped, index counts it)");

    ge::MmeDescriptorCache native;
    put_step(native, 16u, 8u);
    const at::ScanCachePick n = at::pick_scan_cache({&padded, &native}, 8u);
    check(n.cache == &native && n.v_heads == 8u && n.chunk == 16u, "the card's own head count wins over padding");

    ge::MmeDescriptorCache half;
    put(half, at::scan_state_key(64u, 8u));
    const at::ScanCachePick h = at::pick_scan_cache({&half}, 8u);
    check(h.cache == nullptr, "one of the two step templates is not enough");

    ge::MmeDescriptorCache one_card;
    put_step(one_card, 64u, 32u);
    const at::ScanCachePick o = at::pick_scan_cache({&one_card}, 32u);
    check(o.cache == &one_card && o.v_heads == 32u, "32 heads (one card) pick their own step");
    const at::ScanCachePick o4 = at::pick_scan_cache({&one_card}, 4u);
    check(o4.cache == nullptr, "4 heads (8 cards) find no 4 or 8 head step in a 32 head cache");
}

// The real pack: its main cache holds no chunk step, its second cache holds the padded one.
void part4_pack(const char* main_path, const char* second_path) {
    namespace at = banz::core::attention;
    ge::MmeDescriptorCache main_c, second_c;
    check(main_c.load_binary(main_path), std::string("load ") + main_path);
    check(second_c.load_binary(second_path), std::string("load ") + second_path);
    const at::ScanCachePick only_main = at::pick_scan_cache({&main_c}, 8u);
    check(only_main.cache == nullptr, "main pack cache alone: no chunk scan (what q4p1 ran with)");
    const at::ScanCachePick both = at::pick_scan_cache({&second_c, &main_c}, 8u);
    check(both.cache == &second_c && both.v_heads == 16u, "second pack cache: the padded 16 head step is there");
    std::printf("[info] pack: main %zu shapes, second %zu shapes; main alone: %s; picked %s at %u heads chunk %u\n",
                main_c.size(), second_c.size(), only_main.why.c_str(), both.cache == &second_c ? "second" : "none",
                both.v_heads, both.chunk);
}

}  // namespace

int main(int argc, char** argv) {
    part1_switch();
    part2_keys();
    part3_pick();
    if (argc >= 3) part4_pack(argv[1], argv[2]);
    std::printf("core_chunk_scan_cache: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
