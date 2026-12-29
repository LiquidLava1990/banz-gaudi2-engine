// CTest dsv41_sum_chain_frozen: the single chain sum, now built from a plan the caller hands in (card count, sums,
// SOB slots, buffers, kernel), builds word for word what DeepSeek's own header built at 21f1bf0. The frozen copy of
// that header (tests/frozen/dsv41_single_chain_ar_21f1bf0.hpp, namespace banz::dsv41::frozen) is the oracle for:
// segment plans, stitched sublayer ops, sum ops compiled to TPC image bytes, scanned sentinel sites and patched
// images, on four cards (DeepSeek's layout) with DeepSeek's SOB plan.
#include "banz_dsv41_direct_decode.hpp"
namespace banz::dsv41 {
inline constexpr uint32_t kDirectDecodeInvalidOffset = ::banz::core::kChainInvalidOffset;  // a name the frozen copy reads
}
#include "frozen/dsv41_single_chain_ar_21f1bf0.hpp"

#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace dd  = banz::dsv41;
namespace old = banz::dsv41::frozen;
namespace sc  = banz::core::chain;
namespace icr = banz::inchain_roce;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Lcg {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33u);
    }
    uint32_t below(uint32_t n) { return next() % n; }
};

constexpr uint64_t kHbm    = 0x1001000100000000ull;
constexpr uint32_t kWorld  = 4u;
constexpr uint32_t kNumTpc = 24u;

// ---- 1. segment plans ----

bool same_segments(const std::vector<old::detail_single_chain::PlannedSegmentSpec>& a, const std::vector<sc::SumChainPlannedSegment>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (a[i].pre_hooks.size() != b[i].pre_hooks.size() || a[i].steps.size() != b[i].steps.size()) {
            return false;
        }
        for (size_t h = 0u; h < a[i].pre_hooks.size(); ++h) {
            if (static_cast<uint8_t>(a[i].pre_hooks[h].kind) != static_cast<uint8_t>(b[i].pre_hooks[h].kind) ||
                a[i].pre_hooks[h].layer_id != b[i].pre_hooks[h].layer_id) {
                return false;
            }
        }
        for (size_t s = 0u; s < a[i].steps.size(); ++s) {
            const auto& x = a[i].steps[s];
            const auto& y = b[i].steps[s];
            if (static_cast<uint8_t>(x.kind) != static_cast<uint8_t>(y.kind) || x.layer_id != y.layer_id ||
                x.ar_slot != y.ar_slot) {
                return false;
            }
        }
    }
    return true;
}

std::vector<std::vector<bool>> split_masks(uint32_t n) {
    std::vector<bool> none(n, false), live(n, false), third(n, false);
    for (uint32_t li : {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}) {
        if (li < n) live[li] = true;
    }
    for (uint32_t li = 0u; li < n; li += 3u) third[li] = true;
    return {none, live, third, std::vector<bool>{}};
}

dd::DirectDecodeDims dims_of(uint32_t layers) {
    dd::DirectDecodeDims d{};
    d.num_layers = layers;
    return d;
}

void check_planner() {
    for (const uint32_t n : {1u, 7u, 15u, 40u, 43u}) {
        for (uint32_t flags = 0u; flags < 32u; ++flags) {
            const bool engram = flags & 1u, kv = flags & 2u, idx = flags & 4u, taps = flags & 8u;
            const bool paged = flags & 16u;
            for (const auto& mask : split_masks(n)) {
                for (const uint32_t cap : {1u, 2u, 3u, 5u, 7u, 10u, 13u, 20u, 39u, 40u, 64u}) {
                    const auto a = old::detail_single_chain::plan_single_chain_segments(n, engram, kv, idx, taps, paged,
                                                                                        mask, false, cap);
                    const auto b = dd::whole_chain::plan_segments(dims_of(n), engram, kv, idx, taps, paged, mask, cap);
                    check(same_segments(a, b), "plan n " + std::to_string(n) + " flags " + std::to_string(flags) +
                                                   " cap " + std::to_string(cap));
                }
            }
        }
    }
}

// ---- 2. stitched ops ----

std::vector<ge::ChainOpSpec> random_ops(Lcg& g) {
    std::vector<ge::ChainOpSpec> ops(1u + g.below(9u));
    for (auto& op : ops) {
        op.engine_group    = g.below(3u) == 0u ? ge::kScalGroupMme : ge::kScalGroupTpc;
        op.wait_sob_mask   = g.below(2u) == 0u ? 0u : (1u << g.below(16u)) | (g.below(2u) << (16u + g.below(8u)));
        op.signal_after    = g.below(2u) == 0u;
        op.signal_sob_slot = static_cast<uint8_t>(g.below(op.engine_group == ge::kScalGroupMme ? 8u : 16u));
        op.flags           = g.below(2u) == 0u ? 0u : 0x10u;
    }
    return ops;
}

bool same_ops(const std::vector<ge::ChainOpSpec>& a, const std::vector<ge::ChainOpSpec>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (a[i].flags != b[i].flags || a[i].wait_sob_mask != b[i].wait_sob_mask ||
            a[i].signal_after != b[i].signal_after || a[i].signal_sob_slot != b[i].signal_sob_slot ||
            a[i].engine_group != b[i].engine_group) {
            return false;
        }
    }
    return true;
}

void check_stitch() {
    Lcg            g{};
    const auto     plan = dd::whole_chain::sum_plan(dd::DirectDecodeDims{});
    for (uint32_t c = 0u; c < 4000u; ++c) {
        const bool wait = g.below(2u) == 0u, sig = g.below(2u) == 0u;
        auto       sub_a = random_ops(g);
        auto       sub_b = sub_a;
        std::vector<ge::ChainOpSpec> dst_a, dst_b;
        const uint32_t ma = old::detail_single_chain::stitch_sublayer_into_mega_chain(dst_a, sub_a, wait, sig);
        const uint32_t mb = sc::stitch_into_sum_chain(dst_b, sub_b, wait, sig, plan.sobs);
        check(ma == mb && same_ops(dst_a, dst_b), "stitch case " + std::to_string(c));
    }
}

// ---- 3. sum ops compiled ----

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

bool compile(const std::vector<ge::ChainOpSpec>& ops, ge::CompiledChainImages& img, std::string* err) {
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;
    return ge::compile_chain_images(ops, sm1_sync(), opts, img, err);
}

struct CardCase {
    uint32_t rank = 0u, links = 3u, single_link = 65536u;
    bool     tx_sync = true;
};

template <typename Binding>
void fill_card(Binding& b, const CardCase& c) {
    b.rank                = c.rank;
    b.world_size          = kWorld;
    b.provisioned_links   = c.links;
    b.single_link_bytes   = c.single_link;
    b.small_ring128_ready = true;
    b.tx_sync_cfg         = c.tx_sync;
    b.has_rwq             = true;
    b.num_endpoints       = (kWorld - 1u) * c.links;
    for (uint32_t i = 0u; i < b.num_endpoints; ++i) {
        b.ep_db_fifo_lbw64[i] = icr::kG2Nic0Umr0Doorbell0Base + i * icr::kG2NicUmrPageStride;
        b.ep_db_dw1[i]        = (i << 24u) | (2000u + i);
    }
    for (uint32_t k = 0u; k < 128u; ++k) b.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    b.bf16_reduce_kernel.hbm_va    = kHbm;
    b.bf16_reduce_kernel.code_hash = 0xC0DEu;
}

bool same_images(const ge::CompiledChainImages& a, const ge::CompiledChainImages& b) {
    if (a.tpc_img != b.tpc_img || a.mme_img != b.mme_img || a.used_sobs != b.used_sobs ||
        a.roce_inchain_ar_bindings.size() != b.roce_inchain_ar_bindings.size()) {
        return false;
    }
    for (size_t i = 0u; i < a.roce_inchain_ar_bindings.size(); ++i) {
        const auto& x = a.roce_inchain_ar_bindings[i];
        const auto& y = b.roce_inchain_ar_bindings[i];
        if (x.ar_index != y.ar_index || x.num_doorbells != y.num_doorbells || x.wait_target != y.wait_target ||
            x.initial_rx_sob_id != y.initial_rx_sob_id || x.dw0_value_offsets != y.dw0_value_offsets ||
            x.mon_arm_value_offset != y.mon_arm_value_offset || x.sob_reset_addr_offset != y.sob_reset_addr_offset) {
            return false;
        }
    }
    return true;
}

// Two sums back to back (the second waits on the first's done slot too), old against new; both refuse alike.
void check_sum_case(const CardCase& c, uint32_t elems, uint32_t slot) {
    const std::string tag = "sum r" + std::to_string(c.rank) + " links " + std::to_string(c.links) + " elems " +
                            std::to_string(elems) + " slot " + std::to_string(slot) + (c.tx_sync ? " tx" : "");
    old::DirectDecodeSingleChainArBinding ob{};
    dd::DirectDecodeSingleChainArBinding  nb{};
    fill_card(ob, c);
    fill_card(nb, c);
    sc::SumChainPlan plan = dd::whole_chain::sum_plan(dd::DirectDecodeDims{});
    plan.sum_elems        = elems;
    plan.num_tpc          = kNumTpc;
    plan.reduce           = dd::whole_chain::reduce_kernel_of(nb.bf16_reduce_kernel);
    const uint64_t src = kHbm + 0x01000000ull, dst = kHbm + 0x02000000ull;
    const uint32_t prod = 1u << dd::kDdScTpcProdSob, hold = prod | (1u << dd::kDdScTpcDoneSob);
    std::vector<ge::ChainOpSpec>         oa, na;
    std::vector<ge::RoceInChainArOpSpec> os, ns;
    os.reserve(2u);
    ns.reserve(2u);
    std::string e1, e2;
    const bool okA = old::detail_single_chain::append_inchain_ar_op(oa, os, ob, slot, elems, src, dst, prod, false,
                                                                    kNumTpc, &e1) &&
                     old::detail_single_chain::append_inchain_ar_op(oa, os, ob, slot + 1u, elems, src, dst, hold, false,
                                                                    kNumTpc, &e1);
    const bool okB = sc::append_chain_sum(na, ns, nb, plan, slot, src, dst, prod, &e2) &&
                     sc::append_chain_sum(na, ns, nb, plan, slot + 1u, src, dst, hold, &e2);
    check(okA == okB, tag + ": same answer (" + e1 + " / " + e2 + ")");
    if (!okA || !okB) return;
    ge::CompiledChainImages a{}, b{};
    std::string             err;
    check(compile(oa, a, &err) && compile(na, b, &err), tag + ": both compile (" + err + ")");
    check(!a.tpc_img.empty() && same_images(a, b), tag + ": TPC image, MME image, SOBs and bindings equal");
}

void check_sums() {
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        for (const uint32_t links : {1u, 2u, 3u}) {
            for (const uint32_t single : {65536u, 16384u}) {
                for (const bool tx : {false, true}) {
                    const CardCase c{rank, links, single, tx};
                    for (const uint32_t elems : {4096u, 3u * 5120u, 6u * 5120u, 32768u, 32769u}) {
                        for (const uint32_t slot : {0u, 7u, 79u, 126u}) {
                            check_sum_case(c, elems, slot);
                        }
                    }
                }
            }
        }
    }
}

// ---- 4. scanned sites and 5. patched images ----

// A reduce op whose eight tensors carry sentinels of every band (with addends), plus two real sums.
bool sentinel_image(uint32_t rank, ge::CompiledChainImages& img, std::vector<ge::RoceInChainArOpSpec>& specs) {
    const CardCase c{rank, 3u, 65536u, true};
    dd::DirectDecodeSingleChainArBinding nb{};
    fill_card(nb, c);
    sc::SumChainPlan plan = dd::whole_chain::sum_plan(dd::DirectDecodeDims{});
    plan.sum_elems        = 6u * 5120u;
    plan.num_tpc          = kNumTpc;
    plan.reduce           = dd::whole_chain::reduce_kernel_of(nb.bf16_reduce_kernel);
    std::vector<ge::ChainOpSpec> ops;
    specs.reserve(2u);
    const uint32_t prod = 1u << dd::kDdScTpcProdSob;
    if (!sc::append_chain_sum(ops, specs, nb, plan, 0u, kHbm + 0x1000000ull, kHbm + 0x2000000ull, prod, nullptr) ||
        !sc::append_chain_sum(ops, specs, nb, plan, 1u, kHbm + 0x1000000ull, kHbm + 0x2000000ull, prod, nullptr)) {
        return false;
    }
    banz::DeterministicReduceDesc desc{};
    desc.world_size      = 8u;
    desc.local_rank      = 0u;
    desc.numel           = 4096u;
    desc.dst_hbm_va      = sc::make_sum_layer_a_sentinel(3u) + 0x400u;
    desc.slot_hbm_vas[0] = sc::make_sum_layer_b_sentinel(7u);
    desc.slot_hbm_vas[1] = sc::make_sum_layer_b_sentinel(5u) + 0x80u;
    desc.slot_hbm_vas[2] = sc::make_sum_layer_b_sentinel(9u);
    desc.slot_hbm_vas[3] = sc::make_sum_layer_a_sentinel(39u) + sc::kSumChainSentinelMaxDelta;
    desc.slot_hbm_vas[4] = sc::make_sum_layer_a_sentinel(39u) + sc::kSumChainSentinelMaxDelta + 2u;  // no site
    desc.slot_hbm_vas[5] = kHbm;
    desc.slot_hbm_vas[6] = sc::make_sum_layer_b_sentinel(0u) + 0x10u;
    desc.slot_hbm_vas[7] = sc::make_sum_layer_b_sentinel(63u);
    ge::TpcLaunchParams tp{};
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16, kHbm, 0xC0DEu, desc, tp,
                                            0ULL, kNumTpc, nullptr)) {
        return false;
    }
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.flags        = ge::kChainOpExplicitSobSlots;
    op.tpc          = std::move(tp);
    ops.push_back(std::move(op));
    std::string err;
    return compile(ops, img, &err);
}

bool same_sites(const std::vector<old::SingleChainVaPatchSite>& a, const std::vector<sc::SumChainVaSite>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (static_cast<uint8_t>(a[i].kind) != static_cast<uint8_t>(b[i].kind) || a[i].offset_lo != b[i].offset_lo ||
            a[i].offset_hi != b[i].offset_hi || a[i].addend != b[i].addend || a[i].index != b[i].index ||
            a[i].sub != b[i].sub) {
            return false;
        }
    }
    return true;
}

template <typename Patch>
std::vector<Patch> make_patches(const ge::CompiledChainImages& img, Lcg& g) {
    std::vector<Patch> out(img.roce_inchain_ar_bindings.size());
    for (size_t i = 0u; i < out.size(); ++i) {
        const auto& b   = img.roce_inchain_ar_bindings[i];
        out[i].bank          = g.below(128u);
        out[i].rx_sob_id     = static_cast<uint16_t>(2100u + out[i].bank);
        out[i].wait_target   = b.wait_target;
        out[i].num_doorbells = b.num_doorbells;
        out[i].rx_sob_lbw64  = 0x1000007E00000000ull + g.next();
        for (uint32_t d = 0u; d < b.num_doorbells; ++d) out[i].dw0[d] = g.next();
        for (uint32_t r = 0u; r < 4u; ++r) out[i].rank_rx_va[r] = kHbm + (uint64_t(g.next()) << 8u);
    }
    return out;
}

template <typename Seg, typename Patch>
bool patch_one(const ge::CompiledChainImages& img, const std::vector<Patch>& p, std::vector<uint8_t>& out) {
    Seg seg{};
    seg.chain.tpc_cpu_copy             = img.tpc_img;
    seg.chain.prepared.tpc_image_bytes = img.tpc_img.size();
    seg.ar_bindings                    = img.roce_inchain_ar_bindings;
    std::vector<dd::DirectDecodeLayerWeights> layers(64u);
    for (uint32_t li = 0u; li < 64u; ++li) {
        layers[li].win_kv_base_va  = kHbm + 0x10000000ull * (li + 1u);
        layers[li].comp_kv_base_va = kHbm + 0x08000000ull * (li + 1u);
    }
    dd::DirectDecodeStepRequest req{};
    req.layer_win_kv_va.assign(40u, 0ULL);
    req.layer_win_kv_va[3] = kHbm + 0x777000ull;
    req.layer_comp_kv_va.assign(8u, kHbm + 0x555000ull);
    bool ok = false;
    if constexpr (std::is_same_v<Seg, old::SingleChainCompiledSegment>) {
        if (!old::detail_single_chain::scan_sc_tpc_image_va_sites(img.tpc_img, img.tpc_stat_chunks,
                                                                  img.tpc_eng_off_chunks, kNumTpc, seg.va_sites)) {
            return false;
        }
        ok = old::detail_single_chain::patch_single_chain_segment(seg, layers, req, p, nullptr);
    } else {
        if (!sc::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, kNumTpc, kWorld,
                                      seg.va_sites)) {
            return false;
        }
        const auto layer_va = [&](sc::SumChainPatchKind kind, uint32_t li, uint64_t& va) {
            const bool  a    = kind == sc::SumChainPatchKind::kLayerA;
            const auto& step = a ? req.layer_win_kv_va : req.layer_comp_kv_va;
            va = li < step.size() && step[li] != 0ULL ? step[li] : (a ? layers[li].win_kv_base_va : layers[li].comp_kv_base_va);
            return true;
        };
        ok = sc::patch_sum_chain_segment(seg, seg.chain.tpc_cpu_copy.data(), seg.chain.tpc_cpu_copy.size(), p, layer_va);
    }
    out = seg.chain.tpc_cpu_copy;
    return ok;
}

template <typename A, typename B>
void copy_patches(const std::vector<A>& a, std::vector<B>& b) {
    b.resize(a.size());
    for (size_t i = 0u; i < a.size(); ++i) {
        b[i].bank          = a[i].bank;
        b[i].rx_sob_id     = a[i].rx_sob_id;
        b[i].wait_target   = a[i].wait_target;
        b[i].rx_sob_lbw64  = a[i].rx_sob_lbw64;
        b[i].num_doorbells = a[i].num_doorbells;
        for (size_t d = 0u; d < a[i].dw0.size(); ++d) b[i].dw0[d] = a[i].dw0[d];
        for (uint32_t r = 0u; r < 4u; ++r) b[i].rank_rx_va[r] = a[i].rank_rx_va[r];
    }
}

void check_scan_and_patch() {
    Lcg g{};
    for (uint32_t rank = 0u; rank < kWorld; ++rank) {
        const std::string               tag = "scan/patch r" + std::to_string(rank);
        ge::CompiledChainImages         img{};
        std::vector<ge::RoceInChainArOpSpec> specs;
        check(sentinel_image(rank, img, specs), tag + ": sentinel image compiles");
        std::vector<old::SingleChainVaPatchSite> sa;
        std::vector<sc::SumChainVaSite>          sb;
        check(old::detail_single_chain::scan_sc_tpc_image_va_sites(img.tpc_img, img.tpc_stat_chunks,
                                                                    img.tpc_eng_off_chunks, kNumTpc, sa) &&
                  sc::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, kNumTpc, kWorld,
                                           sb),
              tag + ": both scan");
        check(sa.size() >= 10u && same_sites(sa, sb), tag + ": same sites (" + std::to_string(sa.size()) + ")");
        for (uint32_t trial = 0u; trial < 8u; ++trial) {
            const auto pa = make_patches<old::SingleChainArSlotPatch>(img, g);
            std::vector<dd::SingleChainArSlotPatch> pb;
            copy_patches(pa, pb);
            std::vector<uint8_t> ia, ib;
            const bool oka = patch_one<old::SingleChainCompiledSegment>(img, pa, ia);
            const bool okb = patch_one<dd::SingleChainCompiledSegment>(img, pb, ib);
            check(oka && okb, tag + ": same answer, trial " + std::to_string(trial));
            check(!oka || ia == ib, tag + ": patched TPC image equal, trial " + std::to_string(trial));
        }
    }
}

}  // namespace

int main() {
    check_planner();
    check_stitch();
    check_sums();
    check_scan_and_patch();
    std::printf("test_dsv41_sum_chain_frozen: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
