// CTest core_sum_chain: the core single chain sum on 2, 4 and 8 cards, and its refusals. The plan (card count, sums,
// SOB slots, buffers, kernel) and the card binding refuse 1 card (no sum) and every count but 2, 4 and 8; a sum rings
// (cards - 1) x links doorbells with the links capped to the in-chain op's limit; the reduce op names every peer's
// slot by a sentinel the scanner finds and the patch fills; the segment planner splits at the layer breaks it is
// given. Model free.
#include "banz/core/chain/sum_chain.hpp"

#include <cstdio>
#include <set>
#include <utility>
#include <string>
#include <vector>

namespace {

namespace sc  = banz::core::chain;
namespace icr = banz::inchain_roce;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kHbm    = 0x1001000100000000ull;
constexpr uint32_t kNumTpc = 24u;
constexpr uint32_t kElems  = 6u * 5120u;  // 60 KiB: the links are not cut to one

sc::SumChainPlan make_plan(uint32_t cards) {
    sc::SumChainPlan p{};
    p.world_size       = cards;
    p.sums_per_step    = 80u;
    p.max_rows         = 6u;
    p.ring_banks       = 128u;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = kElems;
    p.num_tpc          = kNumTpc;
    p.sobs             = sc::SumChainSobs{13, 14, 15};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

sc::SumChainCard make_card(uint32_t cards, uint32_t rank, uint32_t endpoints) {
    sc::SumChainCard c{};
    c.rank                = rank;
    c.world_size          = cards;
    c.provisioned_links   = 3u;
    c.single_link_bytes   = 0u;  // every payload takes all provisioned links
    c.small_ring128_ready = true;
    c.has_rwq             = true;
    c.num_endpoints       = endpoints;
    for (uint32_t i = 0u; i < endpoints && i < sc::kSumChainMaxDoorbells; ++i) {
        c.ep_db_fifo_lbw64[i] = icr::kG2Nic0Umr0Doorbell0Base + i * icr::kG2NicUmrPageStride;
        c.ep_db_dw1[i]        = (i << 24u) | (3000u + i);
    }
    for (uint32_t k = 0u; k < sc::kSumChainRingBanks; ++k) c.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    c.prepare_batch_fn = [](const uint64_t*, const uint64_t*, uint32_t, size_t, std::vector<sc::SumChainSlotPatch>&, std::string*) { return true; };
    return c;
}

uint32_t endpoints_for(uint32_t cards) {
    return std::min<uint32_t>(sc::kSumChainMaxDoorbells, (cards - 1u) * 3u);
}

void check_plan_refusals() {
    for (const uint32_t cards : {0u, 1u, 3u, 5u, 6u, 7u, 9u, 16u}) {
        std::string err;
        check(!make_plan(cards).valid(&err), "plan refuses " + std::to_string(cards) + " cards");
        check(cards != 1u || err.find("one card has no sum") != std::string::npos, "one card: the refusal says why");
    }
    for (const uint32_t cards : {2u, 4u, 8u}) check(make_plan(cards).valid(nullptr), "plan takes " + std::to_string(cards));
    sc::SumChainPlan p = make_plan(4u);
    p.sobs.done        = p.sobs.prod;
    check(!p.valid(nullptr), "plan refuses two equal SOB slots");
    p      = make_plan(4u);
    p.sobs = sc::SumChainSobs{13, 14, 16};
    check(!p.valid(nullptr), "plan refuses a SOB slot past 15");
    for (const uint32_t banks : {0u, 129u}) {
        p            = make_plan(4u);
        p.ring_banks = banks;
        check(!p.valid(nullptr), "plan refuses " + std::to_string(banks) + " ring banks");
    }
}

void check_card_refusals() {
    for (const uint32_t cards : {2u, 4u, 8u}) {
        const std::string n = std::to_string(cards);
        check(make_card(cards, cards - 1u, endpoints_for(cards)).valid(), "card valid at " + n + " cards");
        check(!make_card(cards, cards, endpoints_for(cards)).valid(), "card refuses rank " + n + " of " + n);
        check(!make_card(cards, 0u, cards - 2u).valid(), "card refuses too few endpoints at " + n);
    }
    for (const uint32_t cards : {1u, 3u, 16u}) {
        check(!make_card(cards, 0u, 3u).valid(), "card refuses " + std::to_string(cards) + " cards");
    }
}

ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = kNumTpc;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

// Two sums (slots 0 and 1) with their reduce ops, compiled; sites scanned for this card count.
bool build_two_sums(uint32_t cards, uint32_t rank, ge::CompiledChainImages& img, sc::SumChainSegment& seg,
                    std::vector<ge::RoceInChainArOpSpec>& specs) {
    const sc::SumChainCard card = make_card(cards, rank, endpoints_for(cards));
    const sc::SumChainPlan plan = make_plan(cards);
    std::vector<ge::ChainOpSpec> ops;
    specs.reserve(2u);
    const uint32_t prod = 1u << 15u;
    std::string    err;
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        if (!sc::append_chain_sum(ops, specs, card, plan, slot, kHbm + 0x1000000ull, kHbm + 0x2000000ull, prod, &err)) {
            std::fprintf(stderr, "append: %s\n", err.c_str());
            return false;
        }
    }
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    if (!ge::compile_chain_images(ops, sm1_sync(), opts, img, &err)) return false;
    seg.ar_bindings = img.roce_inchain_ar_bindings;
    return sc::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, kNumTpc, cards,
                                    seg.va_sites, &err);
}

void check_sums_by_cards() {
    for (const uint32_t cards : {2u, 4u, 8u}) {
        for (const uint32_t rank : {0u, cards - 1u}) {
            const std::string tag = std::to_string(cards) + " cards rank " + std::to_string(rank);
            ge::CompiledChainImages              img{};
            sc::SumChainSegment                  seg{};
            std::vector<ge::RoceInChainArOpSpec> specs;
            check(build_two_sums(cards, rank, img, seg, specs), tag + ": two sums build and compile");
            const uint32_t want_db = (cards == 8u) ? 7u : (cards - 1u) * 3u;
            check(specs.size() == 2u && specs[0].num_doorbells == want_db,
                  tag + ": doorbells " + std::to_string(specs.empty() ? 0u : specs[0].num_doorbells));
            std::set<uint32_t>                      subs;
            std::set<std::pair<uint32_t, uint32_t>> pairs;
            for (const auto& s : seg.va_sites) {
                if (s.kind != sc::SumChainPatchKind::kArReduce) continue;
                pairs.insert({s.index, s.sub});
                if (s.index == 1u) subs.insert(s.sub);
            }
            check(pairs.size() == 2u * (cards - 1u), tag + ": reduce sites for each peer and sum (" +
                                                         std::to_string(pairs.size()) + " pairs)");
            check(subs.size() == cards - 1u && subs.count(rank) == 0u, tag + ": the sites name every peer, not self");
        }
    }
}

void check_one_card_and_codec() {
    std::vector<ge::ChainOpSpec>         ops;
    std::vector<ge::RoceInChainArOpSpec> specs;
    std::string                          err;
    check(!sc::append_chain_sum(ops, specs, make_card(1u, 0u, 0u), make_plan(1u), 0u, kHbm, kHbm + 64u, 0u, &err) && ops.empty(),
          "one card: no sum op");
    const sc::SumChainCodec c8{8u};
    sc::SumChainVaSite      s{};
    check(c8.va(sc::make_sum_reduce_sentinel(127u, 7u, 8u) + 0x40u, 0u, 4u, s) && s.index == 127u && s.sub == 7u &&
              s.addend == 0x40,
          "8 cards: the last slot and rank decode");
    check(!c8.va(sc::make_sum_reduce_sentinel(128u, 0u, 8u), 0u, 4u, s), "8 cards: slot 128 is past the band");
    check(sc::make_sum_reduce_sentinel(79u, 2u, 4u) == 0x0000D59000000000ULL + (79ULL * 4ULL + 2ULL) * 0x1000000ULL,
          "4 cards: the reduce sentinel keeps its address");
}

void check_planner() {
    std::vector<sc::SumChainLayer> layers(6u);
    layers[3].starts_segment = true;
    layers[4].hook_after_sum = true;
    const auto segs          = sc::plan_sum_chain_segments(layers, 10u);
    check(segs.size() == 3u, "planner: a start break and a sum break make 3 segments");
    if (segs.size() != 3u) return;
    uint32_t sums = 0u;
    for (const auto& seg : segs) {
        uint32_t slot = 0u;
        for (const auto& st : seg.steps) {
            if (st.kind != sc::SumChainStepKind::kAttnAr && st.kind != sc::SumChainStepKind::kFfnAr) continue;
            check(st.ar_slot == slot++, "planner: sum slots count from 0 in each segment");
            ++sums;
        }
    }
    check(sums == 12u, "planner: two sums a layer");
    check(segs[1].pre_hooks.size() == 1u && segs[1].pre_hooks[0].kind == sc::SumChainHookKind::kLayerStart &&
              segs[2].pre_hooks.size() == 1u && segs[2].pre_hooks[0].kind == sc::SumChainHookKind::kAfterSum,
          "planner: the hooks open the segments after the breaks");
    check(sc::plan_sum_chain_segments(layers, 2u).size() == 4u, "planner: a cap of two layers adds one segment");
}

void check_patch_8_cards() {
    ge::CompiledChainImages              img{};
    sc::SumChainSegment                  seg{};
    std::vector<ge::RoceInChainArOpSpec> specs;
    if (!build_two_sums(8u, 3u, img, seg, specs)) {
        check(false, "8 card patch: build");
        return;
    }
    std::vector<sc::SumChainSlotPatch> patches(2u);
    for (uint32_t i = 0u; i < 2u; ++i) {
        patches[i].num_doorbells = img.roce_inchain_ar_bindings[i].num_doorbells;
        patches[i].wait_target   = img.roce_inchain_ar_bindings[i].wait_target;
        patches[i].rx_sob_id     = 2100u;
        patches[i].rx_sob_lbw64  = 0x1000007E00000000ull + i;
        for (uint32_t r = 0u; r < 8u; ++r) patches[i].rank_rx_va[r] = kHbm + 0x100000ull * (10u * i + r + 1u);
    }
    std::vector<uint8_t> tpc = img.tpc_img;
    const auto none = [](sc::SumChainPatchKind, uint32_t, uint64_t&) { return false; };
    std::string err;
    check(sc::patch_sum_chain_segment(seg, tpc.data(), tpc.size(), patches, none, &err), "8 card patch: " + err);
    for (const auto& s : seg.va_sites) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, tpc.data() + s.offset_lo, 4u);
        std::memcpy(&hi, tpc.data() + s.offset_hi, 4u);
        const uint64_t want = patches[s.index].rank_rx_va[s.sub] + static_cast<uint64_t>(s.addend);
        check((uint64_t(hi) << 32u | lo) == want, "8 card patch: slot " + std::to_string(s.index) + " rank " +
                                                      std::to_string(s.sub));
    }
}

// A step writes the layers' sites only when a layer moved or the image is another one; the sums' sites every time.
void check_layers_are_written_once() {
    ge::CompiledChainImages              img{};
    sc::SumChainSegment                  seg{};
    std::vector<ge::RoceInChainArOpSpec> specs;
    if (!build_two_sums(4u, 1u, img, seg, specs)) return check(false, "layer sites: build");
    const auto end = static_cast<uint32_t>(img.tpc_img.size());
    img.tpc_img.resize(end + 64u);
    seg.va_sites.push_back({sc::SumChainPatchKind::kLayerA, end, end + 4u, 0x40, 3u, 0u});
    seg.va_sites.insert(seg.va_sites.begin(), {sc::SumChainPatchKind::kLayerB, end + 8u, end + 12u, 0, 5u, 0u});
    seg.va_sites.push_back({sc::SumChainPatchKind::kLayerA, end + 16u, end + 20u, 0, 3u, 0u});
    const auto all = seg.va_sites;
    sc::gather_layer_sites(seg);
    check(seg.layer_sites.sites == 3u && seg.layer_sites.layers.size() == 2u && seg.va_sites.size() == all.size(), "three sites of two layers");

    uint64_t   layer[2] = {kHbm + 0x5000000ull, kHbm + 0x6000000ull};
    bool       known    = true;
    const auto va       = [&](sc::SumChainPatchKind k, uint32_t, uint64_t& out) { return out = layer[k == sc::SumChainPatchKind::kLayerA ? 0 : 1], known; };
    const auto sums     = [&](uint64_t step) {
        std::vector<sc::SumChainSlotPatch> p(2u);
        for (uint32_t i = 0u; i < 2u; ++i) {
            p[i].num_doorbells = seg.ar_bindings[i].num_doorbells, p[i].wait_target = seg.ar_bindings[i].wait_target, p[i].rx_sob_lbw64 = 0x1000007E00000000ull + step;
            for (uint32_t r = 0u; r < 8u; ++r) p[i].rank_rx_va[r] = kHbm + 0x100000ull * (step * 20u + 10u * i + r + 1u);
        }
        return p;
    };
    const auto whole = [&](uint64_t step) {  // the same step into a fresh image, every site written
        sc::SumChainSegment plain{};
        plain.ar_bindings = seg.ar_bindings, plain.va_sites = all;
        std::vector<uint8_t> out = img.tpc_img;
        check(sc::patch_sum_chain_segment(plain, out.data(), out.size(), sums(step), va), "whole patch");
        return out;
    };
    const auto step = [&](std::vector<uint8_t>& tpc, uint64_t n) { return sc::patch_sum_chain_segment(seg, tpc.data(), tpc.size(), sums(n), va); };

    std::vector<uint8_t> tpc = img.tpc_img, other = img.tpc_img;
    check(step(tpc, 1u) && tpc == whole(1u), "the first step writes every site");
    check(step(tpc, 2u) && tpc == whole(2u), "the next one moves the sums");
    tpc[end] ^= 0xFFu;
    check(step(tpc, 3u) && tpc != whole(3u), "a layer that stays is not written again");
    layer[1] += 0x1000u;
    check(step(tpc, 4u) && tpc == whole(4u), "one layer that moves writes the layers again");
    check(step(other, 5u) && other == whole(5u), "another image gets every site");
    layer[0] += 0x1000u, known = false;
    check(!step(other, 6u), "a layer without an address is refused");
    known = true;
    check(step(other, 6u) && other == whole(6u), "and the step after writes every site");
    layer[0] += 0x1000u;
    auto lost = sums(7u);
    for (auto& r : lost[1].rank_rx_va) r = 0ull;
    check(!sc::patch_sum_chain_segment(seg, other.data(), other.size(), lost, va) && step(other, 8u) && other == whole(8u), "a sum without a peer is refused, the next step is whole");
    layer[0] += 0x1000u;
    check(!sc::patch_sum_chain_segment(seg, other.data(), end, sums(9u), va) && step(other, 9u) && other == whole(9u), "a step refused at a layer's site leaves the layers to the next one");
}

}  // namespace

int main() {
    check_layers_are_written_once();
    check_plan_refusals();
    check_card_refusals();
    check_sums_by_cards();
    check_one_card_and_codec();
    check_planner();
    check_patch_8_cards();
    std::printf("test_core_sum_chain: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
