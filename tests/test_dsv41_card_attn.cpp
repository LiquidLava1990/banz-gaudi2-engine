// SPDX-License-Identifier: Apache-2.0
// CPU test of the writing step card attention binder (engine/include/banz/core/attention/card_attn_chains.hpp) over route b
// (engine/include/banz/core/attention/dd_mme_attn.hpp):
//   1. Splits: every writing step row count from 2 to 24 chats (12 to 144 rows) splits at 1, 2, 4 and 8 cards inside
//      the host path's 43 MiB attention scratch, every launch on all 24 TPC cores, with real MME descriptors.
//   2. Chains: the key list launch only on the first layer of each run of equal list inputs, the run's other layers
//      bind its lists, every layer binds its own q, pages, ring, sink and output, and the gather waits for the list.
//   3. Numerics: route b's math (one max a row, BF16 P, degree 3 exp2) against the paged TPC kernel's (64 key blocks,
//      running max) on the same picks: cosine and largest difference. Not bit exact by design; the text gate decides.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include -Itools -I. tests/test_dsv41_card_attn.cpp

#include "banz_dsv41_session.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace banz::dsv41;

int g_fail = 0;

#define CHECK(cond, msg)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
            ++g_fail;                                                                            \
        }                                                                                        \
    } while (0)

constexpr uint64_t kSramBase = 0x0000010000000000ULL;
constexpr uint64_t kListBase = 0x0000100400000000ULL;

::banz::core::MmeAttnShape spec_attn(uint32_t tp) {
    ::ge::AttentionSpec a{};
    a.num_attention_heads = 64u;
    a.num_key_value_heads = 1u;
    a.kv_lora_rank        = 512u;
    return ::banz::core::mme_attn_shape_from_spec(a, tp, kDdMmeAttnKeyStep);
}

bool real_tmpl(const ::ge::MmeShapeKey& key, ::ge::MmeMemorySpace a, ::ge::MmeDescriptorTemplate& t) {
    ::ge::NativeMmeOptions o{};
    o.mem_a  = a;
    o.mem_b  = ::ge::MmeMemorySpace::SRAM;
    o.mem_c  = ::ge::MmeMemorySpace::SRAM;
    auto r   = ::ge::compile_gaudi2_mme_descriptor(key, o);
    std::string verr;
    if (!r.ok || r.tmpl.descs.empty() || !::ge::validate_gaudi2_mme_desc(r.tmpl, &verr, false)) return false;
    t = std::move(r.tmpl);
    return true;
}

bool covers_24(const ::ge::ChainOpSpec& op) {
    if (op.engine_group != ::ge::kScalGroupTpc) return true;
    return grid_covers_all_cores(op.tpc.grid_size[0]) ||
           grid_covers_all_cores(dd_tpc_padded_grid_for_24_cores(op.tpc.grid_size[0]));
}

void test_every_step_row_count_splits() {
    for (uint32_t tp : {1u, 2u, 4u, 8u}) {
        const ::banz::core::MmeAttnShape attn = spec_attn(tp);
        for (uint32_t rows : {12u, 18u, 24u, 30u, 36u, 48u, 60u, 72u, 96u, 120u, 144u}) {
            CardAttnRowsPlan rp{};
            std::string      err;
            const std::string label = "tp=" + std::to_string(tp) + " rows=" + std::to_string(rows) + ": ";
            const bool ok = card_attn_plan_rows(attn, rows, 640u, kSramBase, kCardAttnSramCap, rp, &err);
            CHECK(ok, label + err);
            if (!ok) continue;
            const DdMmeAttnShape& sh = rp.plan.shape;
            CHECK(sh.valid() && sh.groups() * sh.group_rows == rows && sh.groups() <= kDdMmeAttnDefaultMaxGroups,
                  label + "groups tile the rows");
            CHECK(sh.heads == attn.heads && sh.keys_per_row == 640u, label + "heads and keys from the spec");
            CHECK(rp.plan.sram.ready() && rp.plan.sram.total_bytes <= kCardAttnSramCap &&
                      rp.plan.sram.base == kSramBase,
                  label + "tiles inside the scratch");
            ::ge::MmeDescriptorTemplate qk{}, pv{};
            CHECK(real_tmpl(sh.qk_key(), ::ge::MmeMemorySpace::HBM, qk) &&
                      real_tmpl(sh.pv_key(), ::ge::MmeMemorySpace::SRAM, pv),
                  label + "real MME descriptors for QK (q in HBM) and PV");
            if (tp == 4u) std::printf("split tp4 rows=%u groups=%u group_rows=%u\n", rows, sh.groups(), sh.group_rows);
        }
    }
    CardAttnRowsPlan rp{};
    std::string      err;
    CHECK(!card_attn_plan_rows(spec_attn(4u), 1u, 640u, kSramBase, kCardAttnSramCap, rp, &err), "one row is refused");
    CHECK(!card_attn_plan_rows(spec_attn(4u), 144u, 640u, kSramBase, 4ULL << 20u, rp, &err), "4 MiB is too little");
}

// A 40 layer stack with ten runs, as the core test lays it out: q, out, pages and ring of each layer its own.
struct FakeStack {
    std::vector<MmeAttnLayerPlan> lps;

    static ::ge::BlockTpcTensor i32(uint64_t va, uint32_t d0, uint32_t d1) {
        return tpc_tensor_2d(va, ::ge::kTpcDtInt32, d0, d1);
    }

    // 4-bit pages under every layer that lists stored rows; the first two list ring rows only and keep a BF16 view.
    void use_fp4_pages() {
        for (MmeAttnLayerPlan& lp : lps) {
            if (lp.list_width <= lp.sliding_window) continue;
            lp.k_cache_t = tpc_tensor_4d(tpc_tensor_va(lp.k_cache_t), ::ge::kTpcDtUint8, kKvqLine,
                                                 kvq_latent_lines(lp.block_tokens), 1u, lp.num_cache_blocks);
        }
    }

    static FakeStack make(uint32_t bucket_rows, uint32_t heads) {
        FakeStack s{};
        for (uint32_t l = 0u; l < 40u; ++l) {
            const uint32_t run  = l < 2u ? l : (l < 20u ? 2u + (l - 2u) / 6u * 6u : 20u + (l - 20u) / 4u * 4u);
            const uint32_t pool = l < 20u ? run : 20u;
            MmeAttnLayerPlan lp{};
            lp.layer_idx        = static_cast<int32_t>(l);
            lp.rows             = bucket_rows;
            lp.block_tokens     = 64u;
            lp.num_cache_blocks = 4096u;
            lp.read_blocks      = 256u;
            lp.list_width       = l < 2u ? 128u : 640u;
            lp.ring_rows        = 128u;
            lp.ring_slots       = 64u;
            lp.sliding_window   = 128u;
            lp.scale_log2e_bits = 0x3D3504F3u;
            lp.q_va             = 0x0000200000000000ULL + uint64_t(l) * 0x1000000ULL;
            lp.list_t           = i32(0x0000300000000000ULL + uint64_t(run) * 0x100000ULL, lp.list_width, bucket_rows);
            lp.seq_meta_t       = i32(0x0000310000000000ULL + uint64_t(pool) * 0x10000ULL, 4u, bucket_rows);
            lp.block_table_t    = i32(0x0000320000000000ULL + uint64_t(pool) * 0x100000ULL, 256u, bucket_rows);
            lp.row_slots_t      = i32(0x0000330000000000ULL, bucket_rows, 1u);
            lp.k_cache_t = tpc_tensor_4d(0x0000400000000000ULL + uint64_t(pool) * 0x10000000ULL,
                                                 ::ge::kTpcDtBf16, 512u, 64u, 1u, 4096u);
            lp.win_cache_t = tpc_tensor_4d(0x0000500000000000ULL + uint64_t(l) * 0x1000000ULL,
                                                   ::ge::kTpcDtBf16, 512u, 128u, 1u, 64u);
            lp.out_t = tpc_tensor_3d(0x0000600000000000ULL + uint64_t(l) * 0x1000000ULL, ::ge::kTpcDtBf16,
                                             512u, heads, bucket_rows);
            lp.attn_sink_t = tpc_tensor_1d(0x0000700000000000ULL + uint64_t(l) * 0x1000ULL,
                                                   ::ge::kTpcDtFp32, heads);
            s.lps.push_back(lp);
        }
        return s;
    }
    std::vector<const MmeAttnLayerPlan*> ptrs() const {
        std::vector<const MmeAttnLayerPlan*> v;
        for (const MmeAttnLayerPlan& lp : lps) v.push_back(&lp);
        return v;
    }
};

void check_layer_chain(const CardAttnRowsPlan& rp, size_t i, const std::vector<::ge::ChainOpSpec>& ops) {
    const MmeAttnLayerPlan& lp  = *rp.layers[i];
    const CardAttnLists&    ls  = rp.lists[rp.sources[i]];
    const DdMmeAttnShape&   sh  = rp.plan.shape;
    const bool              src = rp.sources[i] == i;
    const std::string       label = "rows=" + std::to_string(rp.rows) + " layer " + std::to_string(i) + ": ";
    CHECK(ops.size() == 5u * sh.groups() + (src ? 1u : 0u), label + "five launches a group, plus the list on a run start");
    const size_t first = src ? 1u : 0u;
    if (src) {
        const ::ge::ChainOpSpec& kl = ops[0];
        CHECK(kl.tpc.kernel_text_hbm_va == rp.keylist.hbm_va && kl.tpc.grid_size[0] == rp.rows &&
                  kl.signal_sob_slot == static_cast<uint32_t>(rp.plan.keylist_slot()),
              label + "key list launch: its kernel, one row a box, the list slot");
        CHECK(tpc_tensor_va(kl.tpc.tensors[2]) == tpc_tensor_va(lp.list_t) &&
                  tpc_tensor_va(kl.tpc.tensors[1]) == tpc_tensor_va(lp.seq_meta_t) &&
                  tpc_tensor_va(kl.tpc.tensors[4]) == ls.pb && tpc_tensor_va(kl.tpc.tensors[5]) == ls.sl &&
                  tpc_tensor_va(kl.tpc.tensors[6]) == ls.mask,
              label + "key list reads the sink launch's inputs and writes the run's lists");
        CHECK((ops[1].wait_sob_mask & detail_dag::tpc_sob_bit(static_cast<uint32_t>(rp.plan.keylist_slot()))) != 0u,
              label + "the first gather waits for the list");
    }
    for (size_t k = first; k < ops.size(); ++k) {
        const ::ge::ChainOpSpec& op = ops[k];
        CHECK(op.engine_group != ::ge::kScalGroupTpc || op.tpc.kernel_text_hbm_va != rp.keylist.hbm_va,
              label + "no key list launch on a run's later layer");
        CHECK(covers_24(op), label + "every route b launch on all 24 cores");
    }
    for (uint32_t g = 0u; g < sh.groups(); ++g) {
        const size_t   base = first;
        const uint64_t row0 = uint64_t(g) * sh.group_rows;
        bool           gather_ok = false, qk_ok = false, merge_ok = false;
        for (size_t k = base; k < ops.size(); ++k) {
            const ::ge::ChainOpSpec& op = ops[k];
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == rp.plan.kernels.gather.hbm_va) {
                gather_ok |= tpc_tensor_va(op.tpc.tensors[2]) == ls.pb + row0 * sh.keys_per_row * 4u &&
                             tpc_tensor_va(op.tpc.tensors[3]) == ls.sl + row0 * sh.keys_per_row * 4u &&
                             tpc_tensor_va(op.tpc.tensors[0]) == tpc_tensor_va(lp.k_cache_t) &&
                             tpc_tensor_va(op.tpc.tensors[1]) == tpc_tensor_va(lp.win_cache_t);
            }
            if (op.engine_group == ::ge::kScalGroupMme && op.mme_tmpl == rp.plan.qk_tmpl) {
                qk_ok |= op.mme_addr_a == lp.q_va + row0 * sh.heads * sh.head_dim * 2u;
            }
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == rp.plan.kernels.merge.hbm_va) {
                merge_ok |= tpc_tensor_va(op.tpc.tensors[4]) == tpc_tensor_va(lp.out_t) &&
                            tpc_tensor_va(op.tpc.tensors[6]) == tpc_tensor_va(lp.attn_sink_t);
            }
        }
        CHECK(gather_ok && qk_ok && merge_ok,
              label + "group " + std::to_string(g) + ": the run's lists, the layer's pages, q, out and sink");
    }
}

void test_chains_bind_runs(uint32_t tp, uint32_t rows, bool fp4) {
    const ::banz::core::MmeAttnShape attn = spec_attn(tp);
    FakeStack                        st   = FakeStack::make(rows <= 48u ? 48u : 2048u, attn.heads);
    if (fp4) st.use_fp4_pages();
    CardAttnRowsPlan                 rp{};
    std::string                      err;
    CHECK(card_attn_plan_rows(attn, rows, card_attn_keys(st.ptrs()), kSramBase, kCardAttnSramCap, rp, &err), err);
    ::ge::MmeDescriptorTemplate qk{}, pv{};
    CHECK(real_tmpl(rp.plan.shape.qk_key(), ::ge::MmeMemorySpace::HBM, qk) &&
              real_tmpl(rp.plan.shape.pv_key(), ::ge::MmeMemorySpace::SRAM, pv),
          "templates");
    rp.plan.qk_tmpl         = &qk;
    rp.plan.pv_tmpl         = &pv;
    rp.plan.kernels.gather  = DirectDecodeKernelEntry{0x0000100020100000ULL, 1u, false, -1};
    rp.plan.kernels.softmax = DirectDecodeKernelEntry{0x0000100020110000ULL, 2u, false, -1};
    rp.plan.kernels.merge   = DirectDecodeKernelEntry{0x0000100020120000ULL, 3u, false, -1};
    rp.keylist              = DirectDecodeKernelEntry{0x0000100020130000ULL, 4u, false, -1};
    CHECK(card_attn_bind_layers(rp, st.ptrs(), kListBase, &err), err);
    CHECK(::banz::core::card_attn_source_count(rp.sources) == 10u, "ten runs make lists");
    std::set<uint64_t> list_bases;
    for (size_t i = 0u; i < rp.layers.size(); ++i) {
        if (rp.sources[i] == i) list_bases.insert(rp.lists[i].pb);
        std::vector<::ge::ChainOpSpec> ops;
        CHECK(card_attn_layer_ops(rp, i, ops, &err), "layer " + std::to_string(i) + ": " + err);
        check_layer_chain(rp, i, ops);
    }
    CHECK(list_bases.size() == 10u && *list_bases.begin() == kListBase, "each run its own lists, packed from the base");
    const uint64_t step = card_attn_list_bytes(rows, rp.plan.shape.keys_per_row);
    CHECK(*list_bases.rbegin() == kListBase + 9u * step, "lists packed back to back");
    std::vector<::ge::ChainOpSpec> ops;
    CHECK(!card_attn_layer_ops(rp, rp.layers.size(), ops, &err) && ops.empty(), "no such layer, no chain");
}

void test_short_inputs_refused() {
    const ::banz::core::MmeAttnShape attn = spec_attn(4u);
    FakeStack                        st   = FakeStack::make(48u, attn.heads);
    CardAttnRowsPlan                 rp{};
    std::string                      err;
    CHECK(card_attn_plan_rows(attn, 48u, 640u, kSramBase, kCardAttnSramCap, rp, &err), err);
    st.lps[5].list_t = ::ge::BlockTpcTensor{};
    CHECK(!card_attn_bind_layers(rp, st.ptrs(), kListBase, &err) && !err.empty(), "a layer without its list");
    st               = FakeStack::make(48u, attn.heads);
    st.lps[7].list_width = 1024u;
    CHECK(!card_attn_bind_layers(rp, st.ptrs(), kListBase, &err), "a list wider than a row's keys");
    CHECK(card_attn_keys(st.ptrs()) == 1024u && card_attn_window(st.ptrs()) == 128u, "keys and window from layers");
}

// Which pool views the card path takes: BF16 pages as they are; 4-bit pages only with the gather built for them.
void test_page_formats() {
    const uint32_t dim = 512u;
    FakeStack      bf  = FakeStack::make(48u, 16u), fp4 = FakeStack::make(48u, 16u);
    fp4.use_fp4_pages();
    for (size_t i = 0u; i < bf.lps.size(); ++i) {
        const bool stored = bf.lps[i].list_width > bf.lps[i].sliding_window;
        CHECK(card_attn_reads_pages(bf.lps[i], dim, false), "BF16 pages, BF16 gather");
        CHECK(card_attn_reads_pages(fp4.lps[i], dim, true), "4-bit pages, 4-bit gather, layer " + std::to_string(i));
        CHECK(card_attn_reads_pages(fp4.lps[i], dim, false) == !stored, "4-bit pages refused by the BF16 gather");
    }
    fp4.lps[5].k_cache_t.dim_1_size = 70u;
    CHECK(!card_attn_reads_pages(fp4.lps[5], dim, true), "70 lines are no 4-bit page");
    CHECK(std::string(kv_gather_kernel(false).name) == "banz_dsv4_kv_gather_bf16" &&
              std::string(kv_gather_kernel(true).name) == "banz_dsv4_kv_gather_fp4",
          "each page format has its gather build");
}

float bf16_round(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, 4u);
    return x;
}

void test_numerics(uint32_t rows) {
    const uint32_t heads = 16u, dim = 512u, keys = 640u;
    std::mt19937   rng(1234u + rows);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>    q(size_t(rows) * heads * dim), k(size_t(rows) * keys * dim), sink(heads);
    std::vector<uint32_t> mask(size_t(rows) * (keys / 32u), 0xFFFFFFFFu);
    for (float& v : q) v = bf16_round(nd(rng) * 0.5f);
    for (float& v : k) v = bf16_round(nd(rng) * 0.5f);
    for (float& v : sink) v = nd(rng);
    for (uint32_t w = 300u / 32u; w < keys / 32u; ++w) mask[w] = 0u; // row 0: a short row of 288 keys
    DdMmeAttnRefInput in{};
    in.rows = rows; in.keys = keys; in.q = q.data(); in.k = k.data(); in.mask = mask.data(); in.sink = sink.data();
    in.scale = 0.044194174f; in.heads = heads; in.head_dim = dim;
    CardAttnRowsPlan rp{};
    std::string      err;
    CHECK(card_attn_plan_rows(spec_attn(4u), rows, keys, kSramBase, kCardAttnSramCap, rp, &err), err);
    std::vector<float> paged, card;
    dd_mme_attn_reference_direct(in, true, paged);
    dd_mme_attn_reference_batched(in, rp.plan.shape, DdMmeAttnRefOptions{true, true}, card);
    double dot = 0.0, na = 0.0, nb = 0.0, worst = 0.0, top = 0.0;
    size_t differ = 0u;
    for (size_t i = 0u; i < paged.size(); ++i) {
        dot += double(paged[i]) * card[i];
        na += double(paged[i]) * paged[i];
        nb += double(card[i]) * card[i];
        worst = std::max(worst, double(std::fabs(paged[i] - card[i])));
        top   = std::max(top, double(std::fabs(paged[i])));
        differ += (bf16_round(paged[i]) != bf16_round(card[i])) ? 1u : 0u;
    }
    const double cosine = dot / std::sqrt(na * nb);
    std::printf("numerics rows=%u cosine=%.7f largest_diff=%.3g (largest value %.3g) bf16_differ=%.2f%%\n", rows,
                cosine, worst, top, 100.0 * double(differ) / double(paged.size()));
    CHECK(cosine > 0.9999 && worst <= 0.02 * top, "route b against the paged kernel's math, rows " + std::to_string(rows));
}

} // namespace

int main() {
    test_every_step_row_count_splits();
    for (uint32_t tp : {1u, 2u, 4u, 8u}) {
        for (uint32_t rows : {12u, 48u, 144u}) {
            for (bool fp4 : {false, true}) test_chains_bind_runs(tp, rows, fp4);
        }
    }
    test_short_inputs_refused();
    test_page_formats();
    for (uint32_t rows : {12u, 48u, 144u}) test_numerics(rows);
    if (g_fail != 0) {
        std::fprintf(stderr, "SUMMARY: %d failed\n", g_fail);
        return 1;
    }
    std::printf("SUMMARY: all passed\n");
    return 0;
}
