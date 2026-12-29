// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_DSV41_KV_QUANT_ORACLE=1: before the runner serves, the start check of 4 bit pages (core kv_page_check.hpp: rows,
// order, comparison) goes through the card's own FP4 page write and both gathers, for every kv source, and every BF16 bit
// must come back. The same check with the same rows runs without a card: kernels/tests/fp4_pages/sim_check.sh check.
#include "banz/core/attention/kv_page_check.hpp"
#include "banz/core/part_launch.hpp"
#include "banz_dsv41_session.hpp"

#include <cstring>

namespace banz::dsv41::session {

namespace page_check = banz::core::attention::page_check;

// One launch of `k` over `grid` members, each its own box of rows (core part launch, 24 TPCs as before).
inline bool oracle_launch(Rank& r, uint64_t text_va, bool small_vlm, uint32_t g0, uint32_t g1,
                          std::vector<ge::BlockTpcTensor> tensors, std::vector<uint32_t> srfs, std::string& err) {
    namespace pl = banz::core::part_launch;
    banz::DirectScalLaunchPort port(&r.card.dev());
    pl::Launcher               launcher(port);
    const pl::KernelRef        k{"kv oracle kernel", text_va, small_vlm, 0u};
    return launcher.run_sync(pl::bind(k, std::move(tensors), std::move(srfs), {g0, g1}, 24u), "KV oracle", err);
}

// One part of the check on the card: `in` into its block of the last page, then the block's rows into `back`.
inline bool oracle_part(Rank& r, const page_check::Part& part, const dw::RoceFp32Kernel& gather, uint64_t scratch,
                        const std::vector<uint16_t>& in, std::vector<uint16_t>& back, std::string& err) {
    const uint32_t width = part.width(), rows = part.rows(), lines = part.lines(), page = r.page_count - 1u;
    const dw::KvPageLayout::Source& src = *r.page.find(part.source.layer);
    const auto pages = banz::binders::to_block(banz::binders::tensor_4d_strided(
        r.page_va + (part.keys ? src.key : src.latent), ge::kTpcDtUint8, dw::kKvqLine, lines, 1u, r.page_count,
        dw::kKvqLine, dw::kKvqLine * lines, r.page.bytes));
    std::vector<int32_t> at = ct::iota_positions(0u, 128u);  // positions, which are also the row slots' list
    std::vector<int32_t> table(128u, int32_t(page));
    const uint64_t src_va = scratch, pos_va = scratch + (256u << 10u), tab_va = pos_va + 4096u;
    const uint64_t out_va = scratch + (512u << 10u);
    const ge::TpcKernelSlot* write = r.driver.registry().find(ge::kDsv41KvWriteKernel);
    if (write == nullptr || !r.card.put(src_va, in.data(), in.size() * 2u, err) ||
        !r.card.put(pos_va, at.data(), at.size() * 4u, err) || !r.card.put(tab_va, table.data(), table.size() * 4u, err)) {
        return (err = "KV oracle set up: " + err, false);
    }
    const auto i32 = [](uint64_t va, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(va, ge::kTpcDtInt32, a, b); };
    const auto out = ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, width, rows);
    if (!oracle_launch(r, write->hbm_va, write->image.small_vlm, 1u, 128u,
                       {ge::make_tpc_tensor_2d(src_va, ge::kTpcDtBf16, width, 128u), i32(pos_va, 128u, 1u),
                        i32(pos_va, 128u, 1u), i32(tab_va, 1u, 128u), pages}, {1u, part.source.ratio}, err)) {
        return false;
    }
    const std::vector<ge::BlockTpcTensor> views =
        part.keys ? std::vector<ge::BlockTpcTensor>{pages, i32(tab_va, 1u, 1u), i32(tab_va, 1u, 1u), out}
                  : std::vector<ge::BlockTpcTensor>{pages, pages, i32(tab_va, rows, 1u), i32(pos_va, rows, 1u), out};
    const std::vector<uint32_t> srfs = part.keys ? std::vector<uint32_t>{0u, 0u, rows, rows, 0u, 0u}
                                                 : std::vector<uint32_t>{rows, 0u};
    return oracle_launch(r, gather.dev_va(), gather.small_vlm, rows, 1u, views, srfs, err) &&
           r.card.get(out_va, back.data(), back.size() * 2u, err);
}

// The page's kv sources; a source of ratio 1 holds 128 latent rows, one of ratio 2 holds 64.
inline std::vector<page_check::Source> oracle_sources(const dw::KvPageLayout& page) {
    std::vector<page_check::Source> out;
    for (const dw::KvPageLayout::Source& s : page.sources) {
        out.push_back({s.layer, s.key - s.latent == dw::kvq_latent_lines(128u) * dw::kKvqLine ? 1u : 2u});
    }
    return out;
}

inline bool kv_quant_oracle(Rank& r, std::string& err) {
    const char* v = std::getenv("BANZ_DSV41_KV_QUANT_ORACLE");
    if (r.page_va == 0u || v == nullptr || v[0] != '1') return true;
    dw::RoceFp32Kernel latents, keys;
    ge::HbmAlloc       scratch = r.card.dev().alloc_hbm(1u << 20u, &err);
    page_check::Tally  tally;
    const auto         load = [&](const char* file, dw::RoceFp32Kernel& k) {
        return dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file, k, err);
    };
    const auto on_card = [&](const page_check::Part& part, const std::vector<uint16_t>& in, std::vector<uint16_t>& back) {
        return oracle_part(r, part, part.keys ? keys : latents, scratch.dev_va, in, back, err);
    };
    const bool ok = scratch.valid() && load("banz_dsv4_kv_gather_fp4.o", latents) &&
                    load("banz_dsv41_idx_k_gather_fp4.o", keys) &&
                    page_check::run(r.rank, oracle_sources(r.page), on_card, tally);
    for (ge::HbmAlloc* a : {&scratch, &latents.text_alloc, &keys.text_alloc}) r.card.dev().free_hbm(*a);
    if (!ok) return (err = "KV oracle: " + err, false);
    std::string text = "[INFO] rank " + std::to_string(r.rank) + " KV oracle: " + std::to_string(tally.wrong) + " of " +
                       std::to_string(tally.total) + " BF16 values differ\n";
    for (const std::string& part : tally.parts) {
        text += "[INFO] rank " + std::to_string(r.rank) + " KV oracle, wrong part: " + part + "\n";
    }
    std::fputs(text.c_str(), stdout);
    return tally.wrong == 0u ||
           (err = "start refused: the FP4 KV pages do not give back the rows written (KV oracle lines above)", false);
}

} // namespace banz::dsv41::session
