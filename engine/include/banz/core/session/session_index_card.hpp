// SPDX-License-Identifier: Apache-2.0
#pragma once
// A rank's card as the direct decode's index score hook asks for it (banz/core/direct/index_scores.hpp), any model: card
// memory, the prompt index's gather and reduce kernels, the SRAM window with every region the bucket keeps there, and the
// pick kernel, from the plan's registry or loaded beside it. Header only, no switch.
#include "banz/core/direct/index_scores.hpp"
#include "banz/core/key_search/idx_score_mme_card.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/core/session/staged_chains.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace banz::core::session {

// `Card` is the hook's card type (DdIdxCard), `regions(bucket state, window base, tiles)` what the bucket holds in SRAM.
template <class Card, class R, class B, class State, class Regions>
Card index_score_card(R& r, B& bp, const State& bs, const char* pick_kernel, const Regions& regions) {
    Card c;
    c.rank    = r.rank;
    c.alloc   = [&r](uint64_t bytes) { std::string e; return r.card.alloc(bytes, e); };
    c.put     = [&r](uint64_t va, const void* p, uint64_t n) { std::string e; return r.card.put(va, p, n, e); };
    c.kernels = [&r, &bp](banz::IdxExecKernels& k, std::string& why) {
        if (!r.mme_indexer.ensure_resources(r.card.dev(), bp.driver, r.cfg->elfs, &why)) return false;
        k.gather = {r.mme_indexer.kg_va, r.mme_indexer.kg_hash, r.mme_indexer.kg_sv};
        k.reduce = {r.mme_indexer.red_va, r.mme_indexer.red_hash, r.mme_indexer.red_sv};
        return true;
    };
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value()) return c;
    c.win_base    = win->base;
    c.win_bytes   = win->bytes;
    c.live        = regions(bs, win->base, bp.driver.budget().buffer_bytes);
    c.read        = [&r](uint64_t va, void* dst, uint64_t n) {
        std::string e;
        return r.card.dev().wait_chain(&e, 10000.0) && banz::idx_mme_read_card(r.card.dev(), va, dst, n, &e);
    };
    c.pick_kernel = [&r, &bp, pick_kernel](banz::IdxExecKernel& k, std::string& why) {
        if (const ::ge::TpcKernelSlot* s = bp.driver.executor().tpc_registry().find(pick_kernel)) {
            k = {s->hbm_va, s->code_hash != 0ULL ? s->code_hash : s->fnv1a_hash, s->image.small_vlm};
            return true;
        }
        const std::string file = std::string(pick_kernel) + ".o";
        if (!load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file.c_str(), r.dd_pick_k, why)) return false;
        k = {r.dd_pick_k.dev_va(), r.dd_pick_k.code_hash, r.dd_pick_k.small_vlm};
        return true;
    };
    c.run_tpc     = [&r](const ::ge::TpcLaunchParams& tp) {
        std::string                    e;
        std::vector<::ge::ChainOpSpec> ops(1u);
        ops[0].engine_group = ::ge::kScalGroupTpc;
        ops[0].tpc          = tp;
        return r.card.dev().launch_temp_chain_sync(ops, hook_chain_options(), &e, 10000.0);
    };
    return c;
}

// The run proof of BANZ_KEY_LIST_SQUEEZE (rank 0): one count a list emit launched behind the scores.
template <class R>
void note_list_emits(R& r, const std::vector<const banz::OpDispatchRecord*>& recs, uint32_t rows) {
    if (r.rank != 0u || !key_search::list_squeeze_needed()) return;
    for (const banz::OpDispatchRecord* op : recs) {
        if (!key_search::is_list_emit(op->tpc_kernel_name)) continue;
        const std::string line = r.dd_list_form.note(rows, key_search::list_squeeze());
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    }
}

}  // namespace banz::core::session
