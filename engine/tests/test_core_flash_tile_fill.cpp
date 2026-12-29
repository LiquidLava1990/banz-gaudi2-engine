// Host test of the prompt flash tile fill through the core lookup rule (banz/core/attention/flash_tile_fill.hpp), lane
// q4prompt 12-24. Card session q4b1 (12-24 5:09 PM, 4 cards) read every 2,048 row prompt piece's attention on the
// vector units: "[P5-FLASH-ATTN] ... no cached BF16 flash tile fits SRAM window" (the 4 card pack holds no tile of 4
// query heads a key head). fill_flash_tiles gives the tile picker every (rows, keys) pair of a head ratio, copied from a
// source cache when one holds it (same bytes) or built; the picker then finds a tile for the 4 card pieces (2,048 rows,
// 4,096 keys) in the SRAM window the runner hands it.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

#include "banz/contracts.hpp"
#include "banz/core/attention/flash_tile_fill.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

void put(ge::MmeDescriptorCache& c, const ge::MmeShapeKey& key, uint32_t mark) {
    ge::MmeDescriptorTemplate t{};
    t.key           = key;
    t.a_addr_lo_idx = static_cast<uint16_t>(mark);  // tells a copied template from a built one
    c.insert(t);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

banz_mme_flash::PrefillFlashConfig piece_cfg(uint32_t h_q, uint32_t h_kv, uint32_t t_q, uint32_t q_off) {
    banz_mme_flash::PrefillFlashConfig cfg{};
    cfg.d_head   = 256u;
    cfg.h_q      = h_q;
    cfg.h_kv     = h_kv;
    cfg.t_q      = t_q;
    cfg.q_offset = q_off;
    cfg.t_kv     = q_off + t_q;
    return cfg;
}

// The runner's prompt flash window (q4b1 runner.log "flash_win=43.26 MiB"), at the SRAM floor above the reserve.
constexpr uint64_t kWinBase  = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
constexpr uint64_t kWinBytes = 43ULL << 20;

void part2_flash() {
    namespace att = banz::core::attention;
    const ge::MmeDType bf = ge::MmeDType::BF16;
    uint32_t           bq = 0u, bk = 0u;

    ge::MmeDescriptorCache picker;
    const att::FlashTileFill none = att::fill_flash_tiles(picker, {}, 4u, 256u, bf, false);
    check(none.tiles == 30u && none.missing == 30u && none.built == 0u && !none.first_why.empty(),
          "switch off, no source: every pair missing with a reason (" + none.first_why + ")");
    check(!banz_mme_flash::auto_pick_tile(picker, piece_cfg(4u, 1u, 2048u, 0u), kWinBase, kWinBytes, bq, bk),
          "without the pairs the picker refuses the 4 card piece (q4b1)");

    const auto               t0    = std::chrono::steady_clock::now();
    const att::FlashTileFill built = att::fill_flash_tiles(picker, {}, 4u, 256u, bf, true);
    std::printf("[info] flash tiles: %u pairs, %u templates built in %.1f ms\n", built.tiles, built.built,
                ms_since(t0));
    check(built.missing == 0u && built.built == 60u && built.copied == 0u, "switch on: all 30 pairs built");
    check(banz_mme_flash::auto_pick_tile(picker, piece_cfg(4u, 1u, 2048u, 0u), kWinBase, kWinBytes, bq, bk) &&
              bq > 0u && bk > 0u,
          "4 card first piece (2,048 rows, 4 heads a key head) gets a tile");
    check(banz_mme_flash::auto_pick_tile(picker, piece_cfg(4u, 1u, 1558u, 2048u), kWinBase, kWinBytes, bq, bk),
          "4 card second piece (1,558 rows after 2,048) gets a tile");
    const att::FlashTileFill again = att::fill_flash_tiles(picker, {}, 4u, 256u, bf, true);
    check(again.held == 30u && again.built == 0u && again.copied == 0u, "a second fill finds every pair held");

    // A source cache holding every pair: copied with its bytes, nothing built (a cached pair keeps its bytes).
    ge::MmeDescriptorCache src;
    for (uint32_t m : banz_mme_flash::detail::kFlashTileMs) {
        for (uint32_t k : banz_mme_flash::detail::kFlashTileBks) {
            put(src, banz_mme_flash::detail::flash_qk_key(m, 256u, k, bf), 7u);
            put(src, banz_mme_flash::detail::flash_pv_key(m, 256u, k, bf), 7u);
        }
    }
    ge::MmeDescriptorCache   one;
    const att::FlashTileFill cp = att::fill_flash_tiles(one, {nullptr, &src}, 8u, 256u, bf, true);
    const auto qk = one.lookup(banz_mme_flash::detail::flash_qk_key(512u, 256u, 1024u, bf));
    check(cp.copied == 60u && cp.built == 0u && cp.missing == 0u && qk && qk->a_addr_lo_idx == 7u,
          "pairs a source holds are copied as they are, none built");

    // FP8 tiles start at 256 keys: 5 row sizes x 5 key lengths.
    ge::MmeDescriptorCache   f8;
    const att::FlashTileFill f8n = att::fill_flash_tiles(f8, {}, 4u, 256u, ge::MmeDType::FP8_143, false);
    check(f8n.tiles == 25u, "FP8 pairs start at 256 keys");
    // Rows must split into whole query rows a key head: 3 query heads a key head leave no tile row size.
    const att::FlashTileFill odd = att::fill_flash_tiles(f8, {}, 3u, 256u, bf, false);
    check(odd.tiles == 0u, "a head ratio no tile row size divides has no pairs");
}
}  // namespace

int main() {
    part2_flash();
    std::printf("%s core_flash_tile_fill: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks,
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
