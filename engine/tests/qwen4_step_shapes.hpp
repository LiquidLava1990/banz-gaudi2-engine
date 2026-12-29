// SPDX-License-Identifier: Apache-2.0
// The 88 Qwen4 step shapes of the chain hash proof (test_qwen4_parts_chain_hash.cpp), which the planned launch test
// (test_qwen4_planned_moe_front.cpp) compares off against on. Include after test_qwen4_direct_decode.cpp: the shapes
// use its synthetic fixture.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace {

// Short, the index-only band (1,025 to 2,048), long, and the longest the synthetic dims hold (max_seq 65,536).
constexpr uint32_t kContexts[] = {512u, 1536u, 40000u, 65000u};

// Drafted steps: chats x tokens a chat in the bucket of exactly that many rows (q5a refuses a dummy row in a
// drafted step). 5 and 7 chats give 10 and 14 rows, which are no bucket: the reference records them refused.
struct DraftShape {
    uint32_t chats, tokens, bucket;
};
constexpr DraftShape kDraftShapes[] = {{1u, 4u, 4u},   {2u, 4u, 8u},   {3u, 4u, 12u}, {3u, 2u, 6u}, {4u, 2u, 8u},
                                       {5u, 2u, 10u},  {6u, 2u, 12u},  {7u, 2u, 14u}, {8u, 2u, 16u}};

// The exact step widths of the runner (tools/banz_qwen4_runner.cpp sets bucket_rows to chats x 4): 20, 24 and 28 rows
// (12 rows are c3x4 above). They are built on demand after the prewarmed buckets, as the runner does, under the
// widest max_rows; 20 and 28 are in no prewarm list. Recorded on the parent of the decode part (f530c00).
constexpr DraftShape kWideShapes[] = {{5u, 4u, 20u}, {6u, 4u, 24u}, {7u, 4u, 28u}};
constexpr uint32_t   kWidePrewarm  = 8u;
constexpr uint32_t   kWideMaxRows  = 32u;
constexpr uint32_t   kNarrowMaxRows = 16u;

struct HashCase {
    std::string                        name;
    uint32_t                           bucket = 0u;  // MME bank and bucket the engine needs
    bool                               fused  = false;
    bool                               any_slot = false;  // q5a's chats in any slots: KV row table and save pools
    std::function<Qwen4StepRequest()>  make;
    uint32_t                           prewarm  = 0u;     // 0: init builds the bucket; else the one bucket init builds
    uint32_t                           max_rows = kNarrowMaxRows;
};

// Plain step of `chats` chats in the bucket `bucket` (padding rows above the chats carry the dummy mask).
Qwen4StepRequest plain_request(const SyntheticFusedSpecFixture& fx, uint32_t chats, uint32_t context,
                               uint32_t bucket = 0u) {
    Qwen4StepRequest req{};
    req.bucket_rows         = bucket == 0u ? chats : bucket;
    req.active_rows         = chats;
    for (uint32_t r = chats; r < req.bucket_rows; ++r) req.dummy_slot_mask |= 1ULL << r;
    req.tokens_per_sequence = 1u;
    req.seq_len             = context;
    req.kv_pos              = context - 1u;
    req.has_initial_state   = true;
    req.slot_ids_va         = fx.ws.slot_ids_va;
    req.qsa_k_sparse        = context > 2048u ? fx.dims.qsa_idx_topk : 0u;
    req.index_only          = context > 1024u && context <= 2048u;
    return req;
}

// Drafted step of several chats without the fused path: each chat checks `tokens` rows.
Qwen4StepRequest verify_request(const SyntheticFusedSpecFixture& fx, uint32_t chats, uint32_t tokens,
                                uint32_t context, uint32_t bucket) {
    Qwen4StepRequest req = plain_request(fx, chats * tokens, context, bucket);
    req.tokens_per_sequence = tokens;
    req.is_spec_verify      = true;
    req.kv_pos              = context - tokens;
    req.kv_rows_va          = 0x0000103000000000ULL;
    return req;
}

// The dims and layers of q5a's chats in any slots (BANZ_QWEN4_BDF2_LONG=<n>any) and its index rule; the index arena
// takes a checked step of up to `max_rows` rows (16: 8 chats x 2 rows).
void make_any_slot(const SyntheticFusedSpecFixture& fx, Qwen4DirectDims& dims, std::vector<Qwen4LayerWeights>& layers,
                   Qwen4KernelBank& kb, uint32_t max_rows) {
    kb.qsa_idx_rule.hbm_va    = 0x000010002E030000ULL;
    kb.qsa_idx_rule.code_hash = 0x33333333ULL;
    kb.qsa_idx_pick.hbm_va    = 0x000010002E040000ULL;
    kb.qsa_idx_pick.code_hash = 0x44444444ULL;
    dims                = fx.dims;
    dims.kv_row_table   = true;
    dims.qsa_idx_work_rows = max_rows;
    dims.qsa_idx_rule   = true;  // q5a sets BANZ_QWEN4_IDX_RULE: long chats checked together use the rule
    dims.conv_cow_slots = dims.cow_stride * dims.max_batch;
    layers              = fx.layers;
    for (auto& lw : layers) {
        if (!lw.is_qsa) lw.conv_cow_va = lw.gdn_conv_state_a_va + 0x4000000ULL;
    }
}

std::vector<HashCase> hash_cases(const SyntheticFusedSpecFixture& fx) {
    std::vector<HashCase> cases;
    for (uint32_t context : kContexts) {
        const std::string ctx = std::to_string(context);
        for (uint32_t chats = 1u; chats <= 8u; ++chats) {
            const uint32_t bucket = chats == 3u ? 4u : chats == 7u ? 8u : chats;
            cases.push_back({"plain c" + std::to_string(chats) + " ctx" + ctx, bucket, false, false,
                             [&fx, chats, context, bucket] { return plain_request(fx, chats, context, bucket); }});
        }
        for (const DraftShape d : kDraftShapes) {
            cases.push_back({"verify c" + std::to_string(d.chats) + "x" + std::to_string(d.tokens) + " ctx" + ctx,
                             d.bucket, false, true,
                             [&fx, d, context] { return verify_request(fx, d.chats, d.tokens, context, d.bucket); }});
        }
        for (const DraftShape d : kWideShapes) {
            cases.push_back({"verify c" + std::to_string(d.chats) + "x" + std::to_string(d.tokens) + " ctx" + ctx,
                             d.bucket, false, true,
                             [&fx, d, context] { return verify_request(fx, d.chats, d.tokens, context, d.bucket); },
                             kWidePrewarm, kWideMaxRows});
        }
        for (uint32_t slot : {0u, 3u}) {
            cases.push_back({"fused c1x8 slot" + std::to_string(slot) + " ctx" + ctx, 8u, true, false,
                             [&fx, slot, context] {
                                 const uint32_t k = context > 2048u ? fx.dims.qsa_idx_topk : 0u;
                                 return fx.make_fused_req(8u, slot, context, k, true, false, false, slot != 0u);
                             }});
        }
    }
    return cases;
}

Qwen4DirectConfig hash_config(bool fused, uint32_t max_rows) {
    Qwen4DirectConfig cfg{};
    cfg.enabled               = true;
    cfg.max_rows              = max_rows;
    cfg.use_hc_pre_mix_t1_fp8 = true;
    cfg.use_qsa_sparse_idx    = true;
    cfg.fused_spec            = fused;
    return cfg;
}

}  // namespace
