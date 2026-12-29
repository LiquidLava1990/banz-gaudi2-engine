// CTest test_dsv41_many_row_chains_frozen: what one layer of the many row expert loop sends to the card (every launch of
// the tight chain, of the overflow chain and of the fixed chain, their build options, every copy) is that of 22b85f8 (cases with second copies: of 534654c5, routed by a copy list).
// The loop itself runs; the card's launch calls are recorders here, so no card is opened. 6 to 96 rows; each switch
// setting is read once a process, so each runs in a child of its own.
//   --print writes the table below, --all one line a list, --wide every plan at every row count (minutes).
#include "banz_dsv41_experts.hpp"

#include "launch_list_hash.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace {

using banz::core::experts::EplbReplicaBank;
using Cache = banz::dsv41::CompactMoeCache;
using Ops   = std::vector<::ge::ChainOpSpec>;
using banz::core::experts::CompactMoeLayerPlan;
using banz::core::experts::CompactMoePlanIndex;
using banz::core::experts::kTightMBucketCount;
using banz::core::experts::kTightMBuckets;

constexpr launch_hash::Book::Frozen kFrozen[] = {
#include "dsv41_many_row_chains_frozen.inc"
};

constexpr int32_t  kLayer = 5;
constexpr uint32_t kExperts = 32u, kWorld = 4u, kTopK = 6u, kReplicas = 5u, kHot = 8u, kHidden = 5120u, kInter = 2304u;
constexpr uint64_t kTile = uint64_t(kHidden) * kInter;

// The fields of a vector launch that the shared hash leaves out.
uint64_t mix_rest(uint64_t h, const ::ge::TpcLaunchParams& p) noexcept {
    for (const uint32_t v : p.base_cord) h = launch_hash::mix(h, v);
    return launch_hash::mix(launch_hash::mix(h, p.wr_rate_limit_rst_token), p.rd_rate_limit_rst_token);
}

// What a child sends its parent: a list or a run's other calls, by its hash.
struct Line {
    char     group[48];
    char     name[80];
    uint64_t hash, launches;
};

struct Recorder {
    const CompactMoePlanIndex* pi = nullptr;
    const int32_t*             ids = nullptr;
    const float*               weights = nullptr;
    size_t                     longest = ~size_t(0);  // A longer temp chain is refused, as by a full staging ring
    std::string                group, name;
    bool                       fixed_ran = false;      // The fixed chain went out: what follows is the overflow chain
    uint64_t                   calls = 0u, n_calls = 0u;
    std::vector<Line>          lines;
    void call(std::initializer_list<uint64_t> vs) {
        for (uint64_t v : vs) calls = launch_hash::mix(calls, v);
        ++n_calls;
    }
    void line(const std::string& g, uint64_t hash, uint64_t launches) {
        Line l{};
        std::snprintf(l.group, sizeof(l.group), "%s", g.c_str());
        std::snprintf(l.name, sizeof(l.name), "%s", name.c_str());
        l.hash = hash, l.launches = launches;
        lines.push_back(l);
    }
    bool list(const char* kind, const Ops& ops, const ::ge::ChainBuildOptions& o) {
        uint64_t h = launch_hash::of(ops, pi);
        for (const auto& op : ops) h = mix_rest(h, op.tpc);
        for (bool b : {o.in_chain_sob_reset, o.initial_cold_icache, o.enable_qman_compaction, o.enable_qman_delta_compaction}) h = launch_hash::mix(h, b);
        line(group + (fixed_ran ? "_overflow_" : "_") + kind, h, ops.size());
        call({h, ops.size() > longest});
        return ops.size() <= longest;
    }
} g_rec;

// The card's scratch and async state, set without opening it.
template <auto Host, auto Va, auto Sync, auto Compute>
struct OpenCard {
    friend void set_card(::ge::DirectScalCard& c, void* host, bool async) {
        c.*Host = host, c.*Va = host == nullptr ? 0ULL : 0x0000700000000000ULL;
        (c.*Sync).ready = async, (c.*Sync).num_tpc = 24u, (c.*Compute).force_order = async;
    }
};
void set_card(::ge::DirectScalCard& c, void* host, bool async);
template struct OpenCard<&::ge::DirectScalCard::scratch_host_, &::ge::DirectScalCard::scratch_dev_va_,
                         &::ge::DirectScalCard::chain_sync_, &::ge::DirectScalCard::compute_>;

template <auto Exec, auto Reg, auto Slots>
struct OpenDriver {
    friend void set_driver(banz::dsv41::RankDriver& d, std::unique_ptr<banz::StepExecutor> x, const ::ge::TpcKernelSlot& s) {
        (d.*Reg).*Slots = {{s.name, s}};
        d.*Exec = std::move(x);
    }
};
void set_driver(banz::dsv41::RankDriver& d, std::unique_ptr<banz::StepExecutor> x, const ::ge::TpcKernelSlot& s);
template struct OpenDriver<&banz::dsv41::RankDriver::exec_, &banz::dsv41::RankDriver::reg_, &::ge::TpcKernelRegistry::slots_>;

using Replicas = std::vector<banz::core::experts::EplbLayerReplicaSlot>;
template <auto On, auto Gen, auto Pi, auto Slots, auto Merged, auto MergedGen>
struct OpenBank {
    friend void set_bank(EplbReplicaBank& b, const CompactMoePlanIndex* pi, Replicas slots, bool merged) {
        b.*On = pi != nullptr, b.*Gen = 1u, b.*Pi = pi, b.*MergedGen = 1u;
        (b.*Slots)[kLayer] = std::move(slots);
        (b.*Merged)[size_t(kLayer)] = {0x510000000000ULL, 0x520000000000ULL, 0x1200u, 0x1400u, kExperts + kReplicas, merged};
    }
};
void set_bank(EplbReplicaBank& b, const CompactMoePlanIndex* pi, Replicas slots, bool merged);
template struct OpenBank<&EplbReplicaBank::registered_, &EplbReplicaBank::slot_cache_gen_, &EplbReplicaBank::slot_cache_pi_,
                         &EplbReplicaBank::layer_slots_, &EplbReplicaBank::merged_scales_, &EplbReplicaBank::merged_scale_gen_>;

uint8_t g_scratch[1u << 20u];
constexpr uint64_t kScratchVa = 0x0000700000000000ULL, kIdsVa = 0x0000300000000000ULL, kWeightsVa = 0x0000300100000000ULL;

bool copy_call(bool to_card, uint64_t card_va, uint64_t host_va, uint64_t bytes) {
    uint8_t* host = g_scratch + (host_va - kScratchVa);
    if (!to_card && card_va == kIdsVa) std::memcpy(host, g_rec.ids, bytes);
    if (!to_card && card_va == kWeightsVa) std::memcpy(host, g_rec.weights, bytes);
    uint64_t h = 7u;
    for (uint64_t i = 0u; i + 4u <= bytes; i += 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, host + i, 4u);
        h = launch_hash::mix(h, w);
    }
    g_rec.call({to_card, card_va, host_va, bytes, h});
    return true;
}

}  // namespace

// The card calls of the loop. The program's own definitions stand before the library's.
namespace ge {
bool DirectScalCard::submit_pdma_async(SchedPdmaDir dir, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t* target, std::string*) {
    if (target != nullptr) *target = 1u;
    return dir == kPdmaHost2Dev ? copy_call(true, dst, src, bytes) : copy_call(false, src, dst, bytes);
}
bool DirectScalCard::wait_pdma_cg(SchedPdmaDir dir, uint64_t, double, std::string*) { return g_rec.call({1u, uint64_t(dir)}), true; }
bool DirectScalCard::memcpy_h2d(uint64_t dst, uint64_t src, uint64_t bytes, double*, std::string*) { return copy_call(true, dst, src, bytes); }
bool DirectScalCard::memcpy_d2h(uint64_t dst, uint64_t src, uint64_t bytes, double*, std::string*) { return copy_call(false, src, dst, bytes); }
bool DirectScalCard::launch_temp_chain_async(const std::vector<ChainOpSpec>& ops, const ChainBuildOptions& o, std::string*, double) { return g_rec.list("async", ops, o); }
bool DirectScalCard::launch_temp_chain_sync(const std::vector<ChainOpSpec>& ops, const ChainBuildOptions& o, std::string*, double) { return g_rec.list("sync", ops, o); }
bool DirectScalCard::prepare_chain(const std::vector<ChainOpSpec>& ops, PreparedChain& out, const ChainBuildOptions& o, std::string*) {
    out.op_count = uint32_t(ops.size()), out.tpc_exec_dev_va = 1u, out.tpc_image_bytes = 1u;
    (void)g_rec.list("fixed", ops, o);
    return true;
}
bool DirectScalCard::launch_chain_async(const PreparedChain& c, std::string*) { return g_rec.fixed_ran = true, g_rec.call({2u, c.op_count}), true; }
bool DirectScalCard::launch_chain_sync(const PreparedChain& c, LaunchTimingUs*, std::string*, double) { return g_rec.fixed_ran = true, g_rec.call({3u, c.op_count}), true; }
bool DirectScalCard::wait_chain(std::string*, double) { return g_rec.call({4u}), true; }
bool DirectScalCard::launch_tpc_sync(const TpcLaunchParams& p, LaunchTimingUs*, std::string*) { return g_rec.call({5u, mix_rest(launch_hash::mix_tpc(1u, p), p)}), true; }
bool DirectScalCard::launch_mme_sync(const MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, LaunchTimingUs*, std::string*, uint64_t c1) {
    const auto at = reinterpret_cast<const char*>(&t) - reinterpret_cast<const char*>(g_rec.pi);
    return g_rec.call({6u, uint64_t(at), a, b, c, c1}), true;
}
}  // namespace ge

namespace {

struct Case {
    bool     tight, fp8, hot, replicas, merged, duals, small_menu, async, close_scales, chunks;
    size_t   longest;
    uint32_t banks;  // 0: one bank, 1: two near ones, 2: two with room for four tiles
    uint32_t form;   // Of the unpack launches: 0 as recorded, 1 lists a slot, 2 one launch a slot, 3 w1 and w3 in one, 4 two experts in one
    uint32_t each;   // Rows an expert has in the fixed chain
    static Case of(uint64_t bits) {
        const auto take = [&bits](uint32_t n) { const uint32_t v = uint32_t(bits % n); bits /= n; return v; };
        Case c{};
        c.banks = 2u - take(3u), c.form = 4u - take(5u), c.tight = take(4u) != 3u, c.fp8 = take(4u) != 3u;
        for (bool* b : {&c.hot, &c.replicas, &c.merged, &c.small_menu, &c.chunks}) *b = take(2u) != 0u;
        c.duals = take(4u) != 3u, c.async = take(4u) != 3u, c.close_scales = take(4u) != 3u, c.each = 4u << take(3u);
        const uint32_t full = take(6u);  // How soon the staging ring is full: one time in two never
        c.longest = full < 3u ? ~size_t(0) : full == 3u ? 25u : full == 4u ? 70u : 140u;
        c.chunks = c.chunks && c.tight;
        return c;
    }
    static constexpr uint64_t kCount = 3u * 5u * 4u * 4u * 32u * 4u * 4u * 4u * 3u * 6u;
};

::ge::TpcLaunchParams unpack_launch(uint32_t kind, uint32_t what, uint32_t tensors, uint64_t out0, uint64_t out1) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x7000ULL + kind, p.code_hash = kind + 1u;
    for (uint32_t i = 0u; i < tensors; ++i) {
        const uint64_t va = i == 2u ? out0 : i == 7u ? out1 : 0x0000200000000000ULL + (uint64_t(what) * 64u + kind * 16u + i) * 0x10000ULL;
        p.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtUint8, 64u + i, 8u));
    }
    p.srfs = {kind, what};
    return p;
}

using List = std::vector<::ge::TpcLaunchParams>;
List unpack_list(uint32_t kind, uint32_t what, uint64_t out) {
    List l;
    for (uint32_t j = 0u; j <= what % 3u; ++j) l.push_back(unpack_launch(kind + j, what, 4u, out, 0u));
    return l;
}
CompactMoeLayerPlan::PairUnpackSrc pair_src(uint32_t what) {
    const uint64_t va = 0x0000210000000000ULL + uint64_t(what) * 0x100000ULL;
    return {va, va + 0x1000ULL, va + 0x2000ULL, va + 0x3000ULL, what % 7u != 3u};
}

struct Slots { uint64_t va[4]; };
Slots slots_of(const Case& k) {
    const uint64_t b0 = 0x1001000000ULL, b1 = k.banks == 0u ? b0 : b0 + (k.banks == 1u ? kTile : 2u * kTile);
    return {{b0, b1, b0 + kTile, b1 + kTile}};
}

void set_unpacks(CompactMoeLayerPlan& lp, const Case& k) {
    const Slots s = slots_of(k);
    for (uint32_t ti = 0u; ti < 2u * kExperts; ++ti) {
        lp.up_bank_vas.push_back(s.va[ti & 1u]);
        lp.up_expands.push_back(unpack_list(0x10u, ti, s.va[ti & 1u]));
        lp.up_expands_slot0.push_back(unpack_list(0x20u, ti, s.va[ti & 1u]));
        lp.up_expands_slot1.push_back(unpack_list(0x30u, ti, s.va[2u + (ti & 1u)]));
        lp.up_fast_slot0.push_back(unpack_launch(0x40u, ti, 4u, s.va[ti & 1u], 0u));
        lp.up_fast_slot1.push_back(unpack_launch(0x41u, ti, 4u, s.va[2u + (ti & 1u)], 0u));
    }
    for (uint32_t e = 0u; e < kExperts; ++e) {
        lp.down_bank_vas.push_back(s.va[e & 1u]);
        lp.down_expands.push_back(unpack_list(0x50u, e, s.va[e & 1u]));
        for (uint32_t i = 0u; i < 4u; ++i) {
            lp.down_expands_slot[i].push_back(unpack_list(0x60u + 4u * i, e, s.va[i]));
            lp.down_fast_slot[i].push_back(unpack_launch(0x80u + i, e, 4u, s.va[i], 0u));
        }
        lp.up_dual_fast_slot0.push_back(unpack_launch(0x90u, e, 9u, s.va[0], s.va[1]));
        lp.up_dual_fast_slot1.push_back(unpack_launch(0x91u, e, 9u, s.va[2], s.va[3]));
        lp.up_pair_src.push_back(pair_src(e)), lp.dn_pair_src.push_back(pair_src(100u + e));
    }
    lp.up_pair_tmpl = unpack_launch(0xA0u, 0u, 9u, 0u, 0u), lp.dn_pair_tmpl = unpack_launch(0xA1u, 0u, 9u, 0u, 0u);
    lp.has_up_slot0 = lp.has_up_slot1 = lp.has_dn_base_slots = lp.has_dn_quad_slots = k.form >= 1u;
    lp.has_up_fast_slot0 = lp.has_up_fast_slot1 = lp.has_dn_fast_base = lp.has_dn_fast_quad = k.form >= 2u;
    lp.has_up_dual_slot0 = lp.has_up_dual_slot1 = k.form >= 3u;
    lp.has_up_pair_tmpl = lp.has_dn_pair_tmpl = k.form >= 4u;
    lp.up_quad_tile_bytes = lp.dn_quad_tile_bytes = kTile;
}

void set_layer(CompactMoeLayerPlan& lp, const Case& k, uint32_t rows) {
    uint64_t va = 0x0000310000000000ULL;
    launch_hash::fill_vas(&lp.ffn_in_q8_va, &lp.dummy_sc_va + 1, va);
    launch_hash::fill_vas(&lp.x_f8_va, &lp.ovf_row_scale_va + 1, va);
    lp.topk_ids_va = kIdsVa, lp.topk_w_va = kWeightsVa;
    lp.layer_idx = kLayer, lp.rows = rows, lp.hidden = kHidden, lp.inter = kInter, lp.top_k = kTopK;
    lp.n_local = kExperts, lp.m_exp = k.each, lp.cap = kExperts * k.each, lp.max_ovf = 4096u;
    const uint64_t cap_b = banz::core::experts::detail::align_up_256(uint64_t(lp.cap) * 4u);
    if (rows % 2u == 0u) lp.ovf_tok_va = lp.bkt_tok_va + cap_b, lp.ovf_w_va = lp.ovf_tok_va + cap_b;
    lp.act_row_scale_va = k.close_scales ? lp.x_row_scale_va + 0x4000ULL : lp.x_row_scale_va - 0x4000ULL;
    set_unpacks(lp, k);
    if (k.banks == 0u) lp.chain.op_count = 1u, lp.chain.tpc_exec_dev_va = 1u, lp.chain.tpc_image_bytes = 1u;  // Its fixed chain is another form
    lp.rmw_sram_ready = k.banks == 2u, lp.rmw_max_m = 128u;
    lp.rmw_gu_sram_va = {0x1008000000ULL, 0x1008100000ULL}, lp.rmw_act_f8_sram_va = {0x1008200000ULL, 0x1008300000ULL};
}

::ge::MmeDescriptorTemplate gemm(uint32_t m, uint32_t k, uint32_t n) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m = m, t.key.k = k, t.key.n = n;
    t.key.dtype = ::ge::MmeDType::FP8_143, t.key.out_dtype = ::ge::MmeDType::BF16;
    return t;
}

void set_templates(CompactMoePlanIndex& pi, const Case& k) {
    auto* fixed = &pi.tmpl_up;
    for (uint32_t i = 0u; i < 12u; ++i) fixed[i] = gemm(k.each, 512u + 128u * i, 256u);
    uint64_t n = 1u;
    for (auto* fps : {&pi.tight_up_fp, &pi.tight_down_fp, &pi.tight_up_e0_fp, &pi.tight_up_e1_fp, &pi.tight_down_e0_fp, &pi.tight_down_e1_fp,
                      &pi.tight_up_hbm_fp, &pi.tight_down_hbm_fp, &pi.tight_up_hbm_e0_fp, &pi.tight_up_hbm_e1_fp, &pi.tight_down_hbm_e0_fp,
                      &pi.tight_down_hbm_e1_fp}) {
        for (auto& fp : *fps) fp = {n * 0x100u, n * 0x200u, n * 0x300u, true}, ++n;
    }
    pi.tight_m_mask = k.small_menu ? 0x03u : 0x7Fu;
    pi.tight_dual_up = pi.tight_dual_down = k.duals ? 0x7Fu : 0u;
    pi.tight_hbm_mask = 0x7Fu, pi.tight_dual_up_hbm = pi.tight_dual_down_hbm = k.duals ? 0x7Fu : 0u;
    pi.has_ovf32 = k.each == 4u, pi.has_ovf64 = k.form == 1u;
}

void set_plan(CompactMoePlanIndex& pi, const Case& k, uint32_t rows) {
    set_templates(pi, k);
    pi.usable = true, pi.use_fp8 = k.fp8, pi.tight_m_ready = k.tight, pi.lazy_fixed_chain = true, pi.dual_up = pi.dual_down = k.banks != 0u;
    pi.rows = rows, pi.m_exp = k.each, pi.n_local = kExperts, pi.rmw_max_m = 128u;
    pi.owner = {kWorld, 0u, kExperts, kInter, false};
    pi.first_layer_idx = 3, pi.last_layer_idx = 40;  // The step's own first and last layer work stays out
    pi.swiglu_va = 0x40000ULL, pi.swiglu_hash = 0x41ULL, pi.swiglu_small_vlm = true;
    set_layer(pi.layers[kLayer], k, rows);
    pi.layer_lut[size_t(kLayer)] = &pi.layers[kLayer];
}

// Hot copies of every third expert, given by a bank outside the loop.
int32_t g_hot_slot[kExperts];
void set_hot(Cache& c, ::ge::DirectScalCard& dev, const CompactMoePlanIndex& pi) {
    for (uint32_t e = 0u; e < kExperts; ++e) g_hot_slot[e] = e % 3u == 1u && e / 3u < kHot ? int32_t(e / 3u) : -1;
    banz::dsv41::ExternalHotFp8Provider p{};
    p.ctx = &g_hot_slot;
    p.is_active = [](const void*) noexcept { return true; };
    p.k_per_layer = [](const void*) noexcept { return kHot; };
    p.lookup = [](const void*, int32_t, uint32_t, banz::dsv41::HotFp8ExpertSlot*) noexcept { return false; };
    p.layer_view = [](const void*, int32_t, banz::dsv41::ExternalHotFp8LayerView* v) noexcept {
        *v = {g_hot_slot, kExperts, kHot, 0x0000600000000000ULL, 3u * kTile, kTile};
        return true;
    };
    c.hot_fp8_cache.attach_external(p);
    std::string err;
    if (!c.hot_fp8_cache.ensure_initialized(dev, pi, kHidden, kInter, 1u, &err) && pi.use_fp8) std::abort();
}

// Second copies of the first experts of the next card, each with its own unpacks.
Replicas replica_slots(const Case& k) {
    const Slots s = slots_of(k);
    Replicas    out(kReplicas);
    for (uint32_t r = 0u; r < kReplicas; ++r) {
        auto& rs = out[r];
        rs.w1_expands = unpack_list(0xB0u, r, s.va[0]), rs.w3_expands = unpack_list(0xB4u, r, s.va[1]), rs.w2_expands = unpack_list(0xB8u, r, s.va[0]);
        rs.w1_expands_slot1 = unpack_list(0xC0u, r, s.va[2]), rs.w3_expands_slot1 = unpack_list(0xC4u, r, s.va[3]);
        rs.w13_dual_slot0 = unpack_launch(0xD0u, r, 9u, s.va[0], s.va[1]), rs.w13_dual_slot1 = unpack_launch(0xD1u, r, 9u, s.va[2], s.va[3]);
        for (uint32_t i = 0u; i < 4u; ++i) rs.w2_expands_slot[i] = unpack_list(0xE0u + 4u * i, r, s.va[i]);
        rs.has_up_slot1 = rs.has_dn_base = rs.has_dn_quad = k.form >= 1u;
        rs.has_w13_dual = rs.has_w13_dual_slot1 = k.form >= 3u;
        rs.up_w1_bank_va = s.va[0], rs.up_w3_bank_va = s.va[1], rs.dn_w2_bank_va = s.va[0];
        rs.up_c_scale_va = 0x530000000000ULL + r * 0x10000ULL, rs.w2_c_scale_va = 0x540000000000ULL + r * 0x10000ULL;
        rs.up_pair_src = pair_src(200u + r), rs.dn_pair_src = pair_src(300u + r);
    }
    return out;
}

// The copy list behind them: card 0 is the second holder of experts 1, 5, 9, 13 and 17 of the layer.
std::shared_ptr<const banz::core::experts::HolderTable> copy_list(const banz::core::experts::EplbGeometry& g) {
    namespace ex = banz::core::experts;
    std::string text = "holders " + std::to_string(g.num_layers) + " " + std::to_string(g.num_experts) + " " + std::to_string(kWorld) + "\n", err;
    for (uint32_t r = 0u; r < kReplicas; ++r) text += std::to_string(kLayer) + " " + std::to_string(r * kWorld + 1u) + " 0\n";
    banz::core::Sha256 digest;
    digest.update(text.data(), text.size());
    auto t = std::make_shared<ex::HolderTable>();
    if (!ex::parse_holder_list(text, digest.hex(), kReplicas, t->list, &err)) std::abort();
    t->n_local = kExperts;
    ex::holder_detail::fill_slots(*t);
    return t;
}

void set_replicas(Cache& c, const CompactMoePlanIndex& pi, const Case& k) {
    banz::core::experts::EplbGeometry g{};
    g.num_layers = 8u, g.num_experts = kExperts * kWorld, g.world = kWorld, g.n_local = kExperts;
    g.hidden = kHidden, g.inter = kInter;
    auto plan = std::make_shared<banz::core::experts::EplbReplicaPlan>();
    plan->init_identity(g, 0u, 1u);
    plan->active = true, plan->layer_has_rep[size_t(kLayer)] = 1u;
    plan->layer_rank_reps[size_t(kLayer) * kWorld] = kReplicas;
    c.eplb_router.install_holders(copy_list(g));
    c.eplb_router.install_plan(std::move(plan));
    set_bank(c.eplb_bank, &pi, replica_slots(k), k.merged);
}

void set_cache(Cache& c) {
    c.gather_va = 0x20000ULL, c.gather_hash = 0x21ULL, c.gather_small_vlm = true;
    auto& s = c.fp8_scales;
    s.row_va = 0x30000ULL, s.row_hash = 0x31ULL, s.n_local = kExperts, s.scale_base_va = 0x0000500000000000ULL;
    s.up_scale_stride = 0x5000ULL, s.dn_scale_stride = 0x6000ULL, s.layer_scale_bytes = 0x1000000ULL;
    s.layer_slot[size_t(kLayer)] = 3;
}

// The router's picks: even, or half of them on the first experts of this card and of the next one.
struct Picks {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
    Picks(uint32_t rows, uint64_t seed) {
        uint64_t x = seed * 2u + 1u;
        for (uint32_t i = 0u; i < rows * kTopK; ++i) {
            x = launch_hash::mix(x, i);
            const uint32_t any = uint32_t(x >> 20u) % (kExperts * kWorld), few = (uint32_t(x >> 40u) % 5u) * kWorld;
            const uint32_t kind = seed % 3u == 0u ? 3u : uint32_t(x >> 60u) & 3u;
            ids.push_back(int32_t(kind == 0u ? few : kind == 1u ? few + 1u : any));
            weights.push_back(float(i % 97u + 1u) / 97.0f);
        }
    }
};

struct Chunks {
    uint32_t active[2];
    banz::core::experts::MultiChunkMoeExecArgs args{};
    Chunks(const CompactMoeLayerPlan& lp, const Picks& picks, bool sync) : active{lp.rows / 2u, lp.rows / 2u - 1u} {
        args.total_rows = lp.rows, args.cap = 2048u, args.num_chunks = 2u, args.chunk_rows = lp.rows / 2u, args.chunk_active_rows = active;
        args.host_topk_ids = picks.ids.data(), args.host_topk_w = picks.weights.data();
        uint64_t va = 0x0000330000000000ULL;
        launch_hash::fill_vas(&args.ffn_in_q8_va, &args.dummy_sc_va + 1, va);
        args.act_row_scale_va = args.x_row_scale_va + 0x4000ULL, args.force_sync_chain = sync;
    }
};

struct Loop {
    ::ge::DirectScalCard       card;
    banz::dsv41::RankDriver    driver;
    ::ge::MmeDescriptorCache   mme;
    ::ge::SramArena            sram{0x1000000000ULL};
    Loop() {
        ::ge::TpcKernelSlot s{};
        s.name = banz::core::experts::expert_kernel_names().swiglu;
        s.hbm_va = 0x40000ULL, s.code_hash = 0x41ULL, s.loaded = true, s.image.small_vlm = true;
        set_driver(driver, std::make_unique<banz::StepExecutor>(driver.graph(), mme, driver.registry(), sram), s);
    }
    ~Loop() { set_card(card, nullptr, false); }

    void run(const std::string& env, uint64_t bits, uint32_t rows) {
        const Case  k  = Case::of(bits);
        const auto  pi = std::make_unique<CompactMoePlanIndex>();
        const auto  c  = std::make_unique<Cache>();
        const Picks picks(rows, bits + rows);
        set_card(card, g_scratch, k.async);
        set_plan(*pi, k, rows), set_cache(*c);
        if (k.hot && k.fp8) set_hot(*c, card, *pi);
        if (k.replicas) set_replicas(*c, *pi, k);
        g_rec.pi = pi.get(), g_rec.ids = picks.ids.data(), g_rec.weights = picks.weights.data();
        g_rec.longest = k.longest, g_rec.fixed_ran = false, g_rec.calls = 1u, g_rec.n_calls = 0u;
        g_rec.group = env, g_rec.name = "r" + std::to_string(rows) + "b" + std::to_string(bits);
        const Chunks chunks(pi->layers[kLayer], picks, k.merged);
        std::string  err;
        const bool ok = c->run_layer(card, driver, *pi, kLayer, 0u, kWorld, rows, &err, k.chunks && rows % 2u == 0u ? &chunks.args : nullptr);
        for (char ch : err) g_rec.call({uint64_t(ch)});
        g_rec.call({ok, c->ovf_chunks_run});
        g_rec.line(g_rec.group + "_calls", g_rec.calls, g_rec.n_calls);
        set_bank(c->eplb_bank, nullptr, {}, false);
    }
};

struct Setting {
    const char* name;
    std::vector<std::pair<const char*, const char*>> vars;
};
// The first is what a live server sets (hourly/ds22.env and its start script); the others move one part each.
const std::vector<Setting>& settings() {
    static const std::vector<std::pair<const char*, const char*>> kLive = {
        {"BANZ_DSV41_CM_HOT_DECODE", "16"}, {"BANZ_DSV41_CM_HOT_INTERLEAVE", "0"}, {"BANZ_DSV41_CM_KICKOFF_SCALE", "1"},
        {"BANZ_DSV41_CM_TURN_OVERLAP", "3"}, {"BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT", "0"},
        {"BANZ_DSV41_COMPACT_MOE_SMALL_M8", "1"}, {"BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER", "1"}};
    static const std::vector<Setting> k = {
        {"live", kLive}, {"plain", {}}, {"turns", {{"BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP", "0"}}},
        {"turns_one_chain", {{"BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP", "0"}, {"BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT", "0"}}},
        {"one_chain", {{"BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT", "0"}, {"BANZ_DSV41_COMPACT_MOE_KICKOFF_E", "0"}}},
        {"three_chains", {{"BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT", "1"}}},
        {"kickoff3", {{"BANZ_DSV41_COMPACT_MOE_SMALL_M8", "1"}, {"BANZ_DSV41_CM_KICKOFF_SCALE", "1"}, {"BANZ_DSV41_CM_KICKOFF_3STAGE", "1"}}},
        {"pairs_off", {{"BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK", "0"}, {"BANZ_DSV41_CM_TURN_OVERLAP", "2"}}},
        {"up_overlap", {{"BANZ_DSV41_CM_UP_OVERLAP", "1"}, {"BANZ_DSV41_CM_TURN_OVERLAP", "3"}}},
        {"w13_off", {{"BANZ_DSV41_COMPACT_MOE_FUSED_UNPACK_W13", "0"}, {"BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK", "0"}}},
        {"mid_off", {{"BANZ_DSV41_COMPACT_MOE_FUSED_MID", "0"}, {"BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8", "0"}}},
        {"rescale_each", {{"BANZ_DSV41_TIGHT_M_BATCH_RESCALE", "0"}}},
        {"hot_between", {{"BANZ_DSV41_CM_HOT_INTERLEAVE", "1"}, {"BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER", "1"}}},
        {"one_loop", {{"BANZ_DSV41_COMPACT_MOE_RMW3OP", "1"}}}, {"small_m8", {{"BANZ_DSV41_COMPACT_MOE_SMALL_M8", "1"}}},
        {"pipe_off", {{"BANZ_DSV41_OVF_PIPE", "0"}}}, {"batch_off", {{"BANZ_DSV41_BATCH_OVF", "0"}}},
        {"delta_on", {{"BANZ_TEMP_ECB_FAST_COMPILE", "0"}}}};
    return k;
}

// Runs one setting in a child and gives its lines to the book.
void run_setting(const Setting& s, bool wide, launch_hash::Book& book) {
    int fds[2];
    if (pipe(fds) != 0) std::abort();
    std::fflush(stdout);
    const pid_t child = fork();
    if (child == 0) {
        close(fds[0]);
        setenv("BANZ_DSV41_COMPACT_MOE_TIGHT_M", "1", 1);   // As live's start script; unset, the loop takes 256 rows and more
        for (const auto& [n, v] : s.vars) setenv(n, v, 1);
        const auto     loop  = std::make_unique<Loop>();
        const uint64_t plans = wide ? 3000u : 24u;
        for (uint32_t rows = 6u; rows <= 96u; ++rows) {
            for (uint64_t i = 0u; i < plans; ++i) loop->run(s.name, launch_hash::mix(rows, i) % Case::kCount, rows);
            const size_t bytes = g_rec.lines.size() * sizeof(Line);
            for (size_t at = 0u; at < bytes;) {
                const ssize_t n = write(fds[1], reinterpret_cast<const char*>(g_rec.lines.data()) + at, bytes - at);
                if (n <= 0) _exit(3);
                at += size_t(n);
            }
            g_rec.lines.clear();
        }
        std::exit(0);
    }
    close(fds[1]);
    std::FILE* in = fdopen(fds[0], "rb");
    for (Line l; std::fread(&l, sizeof(l), 1u, in) == 1u;) book.add(l.group, l.name, l.hash, l.launches);
    std::fclose(in);
    int status = 0;
    if (waitpid(child, &status, 0) != child || status != 0) {
        std::fprintf(stderr, "FAIL: setting %s ended with status %d\n", s.name, status);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto has = [&](const char* a) { return std::any_of(argv + 1, argv + argc, [a](const char* v) { return std::strcmp(v, a) == 0; }); };
    std::vector<std::string> names;
    for (char** e = environ; *e != nullptr; ++e) if (std::strncmp(*e, "BANZ_", 5u) == 0) names.emplace_back(*e, std::strcspn(*e, "="));
    for (const std::string& n : names) unsetenv(n.c_str());
    launch_hash::Book book(has("--all"));
    for (const Setting& s : settings()) run_setting(s, has("--wide"), book);
    if (has("--print")) return book.print(), 0;
    return has("--all") ? 0 : book.check(kFrozen);
}
