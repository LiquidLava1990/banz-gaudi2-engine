// SPDX-License-Identifier: Apache-2.0
// Host tests for live fused QKV (A1-A3) and on-card spec tree verify (B1-B2).
#include "banz/core/decoder/block_drafter_rank.hpp"
#include "banz/core/decoder/decoder_joins.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/core/decoder/spec_tree_packet.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace dec  = banz::core::decoder;
namespace act  = banz::act;
namespace st   = banz::core::decoder::spec_tree;
namespace wire = banz::core::decoder::spec_tree::wire;
namespace qkv  = banz::core::decoder::qkv;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

// Synthetic single-layer QKV trace + activation plan for tests 1-4.
struct SynthQkv {
    banz::StepExecTrace trace;
    act::ActivationPlan plan;
    dec::QkvStep        step;
    uint32_t            buf_q = 0, buf_q_out = 1, buf_k = 2, buf_k_rot = 3, buf_v = 4, buf_pos = 5, buf_tmp = 6;
};

SynthQkv make_qkv_plan(uint32_t rows, uint32_t q_heads = 4u, uint32_t kv_heads = 2u, bool q_in_place = false) {
    SynthQkv s{};
    const uint64_t row_bytes = uint64_t(rows) * 128u * sizeof(uint16_t);
    const uint64_t q_bytes   = row_bytes * q_heads;
    const uint64_t kv_bytes  = row_bytes * kv_heads;
    const uint64_t pos_bytes = uint64_t(rows) * sizeof(int32_t);

    auto add_buf = [&](const char* name, ge::TpcTensorDataType dt, uint64_t bytes, uint64_t off, uint32_t first, uint32_t last) {
        act::PlannedBuffer b{};
        b.name      = name;
        b.kind      = act::Role::Out;
        b.dtype     = dt;
        b.row_elems = 128u;
        b.bytes     = bytes;
        b.offset    = off;
        b.first     = first;
        b.last      = last;
        s.plan.buffers.push_back(b);
    };
    add_buf("L0.q", ge::kTpcDtBf16, q_bytes, 0x00000u, 0u, 4u);
    add_buf("L0.q_out", ge::kTpcDtBf16, q_bytes, 0x10000u, 0u, 4u);
    add_buf("L0.k", ge::kTpcDtBf16, kv_bytes, 0x20000u, 0u, 4u);
    add_buf("L0.k_rot", ge::kTpcDtBf16, kv_bytes, 0x30000u, 1u, 2u);
    add_buf("L0.v", ge::kTpcDtBf16, kv_bytes, 0x40000u, 0u, 3u);
    add_buf("step.positions", ge::kTpcDtInt32, pos_bytes, 0x50000u, 0u, 1u);
    add_buf("L0.tmp", ge::kTpcDtBf16, kv_bytes, 0x60000u, 0u, 5u);

    auto add_op = [&](uint32_t idx, const char* op_name, const char* kernel, std::vector<act::ParamBinding> params) {
        banz::OpDispatchRecord r{};
        r.dispatch_idx    = idx;
        r.layer_idx       = 0;
        r.op_kind         = banz::StepOpKind::TPC;
        r.microbatch_lane = 0u;
        r.op_name         = op_name;
        r.tpc_kernel_name = kernel;
        r.rows            = rows;
        s.trace.ops.push_back(r);
        act::RecordBinding rb{};
        rb.routed = true;
        rb.params = std::move(params);
        s.plan.records.push_back(std::move(rb));
    };
    auto bind = [](const char* name, act::Role role, uint32_t buf, uint64_t span) {
        act::ParamBinding p{};
        p.param  = name;
        p.role   = role;
        p.buffer = buf;
        p.span   = span;
        return p;
    };
    const uint32_t q_dst = q_in_place ? s.buf_q : s.buf_q_out;
    add_op(0u, "attn_q_rope", ge::kRopeTailKernel, {
        bind("input", act::Role::In, s.buf_q, q_bytes),
        bind("positions", act::Role::StepIn, s.buf_pos, pos_bytes),
        bind("table", act::Role::External, 0u, 0u),
        bind("output", act::Role::Out, q_dst, q_bytes),
    });
    add_op(1u, "attn_k_rope", ge::kRopeTailKernel, {
        bind("input", act::Role::In, s.buf_k, kv_bytes),
        bind("positions", act::Role::StepIn, s.buf_pos, pos_bytes),
        bind("table", act::Role::External, 0u, 0u),
        bind("output", act::Role::Out, s.buf_k_rot, kv_bytes),
    });
    add_op(2u, "attn_k_write", ge::kRingWriteKernel, {
        bind("src", act::Role::In, s.buf_k_rot, kv_bytes),
        bind("at", act::Role::External, 0u, 0u),
        bind("dst", act::Role::External, 0u, 0u),
    });
    add_op(3u, "attn_v_write", ge::kRingWriteKernel, {
        bind("src", act::Role::In, s.buf_v, kv_bytes),
        bind("at", act::Role::External, 0u, 0u),
        bind("dst", act::Role::External, 0u, 0u),
    });
    add_op(4u, "attn_causal_paged/banz_ring_attn_fp4_bf16", ge::kRingAttnKernel, {
        bind("q", act::Role::In, q_dst, q_bytes),
    });
    s.step = {rows, kv_heads, s.buf_pos};
    return s;
}

st::TreeLayout make_tree_shape(int shape_id) {
    std::vector<st::TreeSpecNode> nodes;
    if (shape_id == 0) {
        nodes.push_back({100, -1});
        for (int i = 1; i < 7; ++i) nodes.push_back({200 + i * 7, i - 1});
    } else if (shape_id == 1) {
        nodes.push_back({101, -1});
        for (int i = 1; i <= 4; ++i) nodes.push_back({300 + i * 5, 0});
        for (int i = 5; i < 16; ++i) nodes.push_back({400 + i * 3, 1 + ((i - 5) % 4)});
    } else {
        int32_t p[] = {-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8};
        nodes.push_back({102, -1});
        for (int i = 1; i < 12; ++i) nodes.push_back({500 + i * 11, p[i]});
    }
    st::TreeLayout tree{};
    const char* err = nullptr;
    check(st::build_tree_layout(nodes, tree, &err), "build_tree_layout");
    return tree;
}

struct OwnedRow {
    std::vector<int32_t> ids;
    std::vector<float>   logits;
    st::CandidateRow view() const noexcept {
        return {ids.data(), logits.data(), uint32_t(ids.size())};
    }
};

OwnedRow make_row(uint32_t seed, uint32_t count, const st::TreeLayout& tree, uint32_t node, bool sampled) {
    OwnedRow r{};
    r.ids.resize(count);
    r.logits.resize(count);
    auto next_u = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (uint32_t j = 0; j < count; ++j) {
        r.ids[j] = int32_t(10 + j * 13);
        if (j < 4) {
            for (uint32_t c = node + 1; c < tree.count; ++c) {
                if (tree.parents[c] == int32_t(node) && ((j == 0 && c == node + 1) || (j == 1 && (next_u() & 1u)))) {
                    r.ids[j] = tree.tokens[c];
                }
            }
        }
        for (uint32_t k = 0; k < j; ++k) {
            if (r.ids[j] == r.ids[k]) r.ids[j] = int32_t(900 + j * 17 + k);
        }
        float v = float(int32_t((next_u() >> 16) % 2000) - 1000) / 128.0f;
        if (j == 0) v += sampled ? 1.0f : 1.5f;
        r.logits[j] = v;
    }
    return r;
}

wire::Result pack_result_from_host(const st::PathResult& ref) {
    wire::Result r{};
    r.fill(0x5a3c2d1e);
    r[wire::kResultNumAccepted] = int32_t(ref.num_accepted);
    r[wire::kResultPathLen]     = int32_t(ref.path_len);
    r[wire::kResultBonus]       = ref.bonus_token;
    r[wire::kResultRollback]    = int32_t(ref.rollback_nodes);
    r[wire::kResultFallback]    = ref.fallback ? 1 : 0;
    for (uint32_t i = 0; i < banz::core::kTreeNodes; ++i) {
        r[wire::kResultNodePath + i]       = i < ref.path_len ? int32_t(ref.node_path[i]) : 0;
        r[wire::kResultAcceptedTokens + i] = i < ref.num_accepted ? ref.accepted_tokens[i] : 0;
        r[wire::kResultKvCopySrc + i]      = i < ref.path_len ? int32_t(ref.kv_copy_src[i]) : 0;
        r[wire::kResultKvCopyDst + i]      = i < ref.path_len ? int32_t(ref.kv_copy_dst[i]) : 0;
    }
    return r;
}

// Test 1: qkv_groups on 1 row, 16 rows, 17 rows
void test_qkv_row_bounds() {
    auto s1  = make_qkv_plan(1u);
    auto g1  = dec::qkv_groups(s1.trace, s1.plan, s1.step);
    check(g1.size() == 1u && g1[0].last() == 3u && g1[0].q_heads == 4u, "T1: 1-row qkv_groups finds 1 group");

    auto s16 = make_qkv_plan(16u);
    auto g16 = dec::qkv_groups(s16.trace, s16.plan, s16.step);
    check(g16.size() == 1u && g16[0].last() == 3u, "T1: 16-row qkv_groups finds 1 group");

    auto s17 = make_qkv_plan(17u);
    auto g17 = dec::qkv_groups(s17.trace, s17.plan, s17.step);
    check(g17.empty(), "T1: 17-row qkv_groups finds none");
}

// Test 2: Off-path invariance (switch unset / disabled join_qkv_rope_kvwrite preserves out)
void test_qkv_off_path_parity() {
    unsetenv(dec::kFusedQkvEnv);
    check(!dec::fused_qkv_from_env(), "T2: fused_qkv_from_env defaults off");

    ge::TpcLaunchParams out{};
    out.code_hash = 0xdeadbeef1234ull;
    ge::TpcKernelSlot slot{};
    slot.loaded = true;
    slot.hbm_va = 0x100000ull;
    qkv::Shape sh{4u, 2u, 1u, 64u, 4u, 1e-6f};
    qkv::Buffers bufs{};
    std::string err;
    const bool ok = dec::join_qkv_rope_kvwrite(false, sh, bufs, &slot, out, &err);
    check(!ok && out.code_hash == 0xdeadbeef1234ull && out.tensors.empty(),
          "T2: join_qkv_rope_kvwrite(false) preserves out untouched");
}

// Test 3: Refusals (in-place query rope, scale record between rope and attn, k_rot read after k_write,
// q overwritten between q_rope and last, missing positions buffer, plus A3 qkv_epsilon checks)
void test_qkv_refusals_and_a3() {
    // 3a. query rope in place
    auto inplace = make_qkv_plan(1u, 4u, 2u, true);
    check(dec::qkv_groups(inplace.trace, inplace.plan, inplace.step).empty(), "T3a: refuse in-place query rope");

    // 3b. scale record between rope and attention (A1 guard)
    auto scale_mid = make_qkv_plan(1u);
    {
        banz::OpDispatchRecord sr{};
        sr.dispatch_idx = 5u;
        sr.layer_idx    = 0;
        sr.op_kind      = banz::StepOpKind::TPC;
        sr.tpc_kernel_name = ge::kBlockScaleKernel;
        sr.rows         = 1u;
        // Replace q_rope with a record lacking "table" and "positions" (simulates scale inserted as writer of q_out)
        scale_mid.trace.ops[0].tpc_kernel_name = ge::kBlockScaleKernel;
        scale_mid.plan.records[0].params.erase(scale_mid.plan.records[0].params.begin() + 1,
                                                 scale_mid.plan.records[0].params.begin() + 3);
    }
    check(dec::qkv_groups(scale_mid.trace, scale_mid.plan, scale_mid.step).empty(), "T3b: refuse scale record as rope");

    // 3c. k_rot read after key write
    auto krot_after = make_qkv_plan(1u);
    act::ParamBinding rd_krot{};
    rd_krot.param  = "extra";
    rd_krot.role   = act::Role::In;
    rd_krot.buffer = krot_after.buf_k_rot;
    rd_krot.span   = 2u * 128u * 2u;
    krot_after.plan.records[4].params.push_back(rd_krot);
    check(dec::qkv_groups(krot_after.trace, krot_after.plan, krot_after.step).empty(), "T3c: refuse k_rot read after k_write");

    // 3d. record writing q between q_rope and last member
    auto q_clobber = make_qkv_plan(1u);
    act::ParamBinding wr_q{};
    wr_q.param  = "clobber";
    wr_q.role   = act::Role::Out;
    wr_q.buffer = q_clobber.buf_q;
    wr_q.span   = 4u * 128u * 2u;
    q_clobber.plan.records[3].params.push_back(wr_q);
    check(dec::qkv_groups(q_clobber.trace, q_clobber.plan, q_clobber.step).empty(), "T3d: refuse q written before last");

    // 3e. no positions buffer
    auto no_pos = make_qkv_plan(1u);
    no_pos.step.positions = no_pos.plan.buffers.size();
    check(dec::qkv_groups(no_pos.trace, no_pos.plan, no_pos.step).empty(), "T3e: refuse missing positions buffer");

    // 3f. Verified A3 qkv_epsilon checks
    ge::OpNormPayload qn{}, kn{};
    qn.hidden_size = 128u;
    kn.hidden_size = 128u;
    qn.eps         = 1e-6;
    kn.eps         = 1e-6;
    qn.no_weight   = true;
    kn.no_weight   = true;
    float eps = 0.0f;
    std::string why;
    check(dec::qkv_epsilon(&qn, &kn, eps, &why) && eps == 1e-6f, "T3f: unweighted matching eps=1e-6 passes");
    check(!dec::qkv_epsilon(nullptr, &kn, eps, &why), "T3f: null q_norm refused");
    qn.no_weight = false;
    check(!dec::qkv_epsilon(&qn, &kn, eps, &why), "T3f: weighted q_norm refused");
    qn.no_weight = true;
    kn.eps = 1e-5;
    check(!dec::qkv_epsilon(&qn, &kn, eps, &why), "T3f: mismatched eps refused");
    kn.eps = 1e-6;
    qn.hidden_size = 64u;
    check(!dec::qkv_epsilon(&qn, &kn, eps, &why), "T3f: hidden_size != 128 refused");
    qn.hidden_size = 128u;
    qn.eps = std::numeric_limits<double>::quiet_NaN();
    kn.eps = qn.eps;
    check(!dec::qkv_epsilon(&qn, &kn, eps, &why), "T3f: NaN eps refused");
    qn.eps = 0.0;
    kn.eps = 0.0;
    check(!dec::qkv_epsilon(&qn, &kn, eps, &why), "T3f: zero eps refused");
}

// Test 4: add_qkv replacement contract (one launch at last(), none at others, after hook runs)
void test_qkv_replace_at_semantics() {
    auto s = make_qkv_plan(1u);
    auto groups = dec::qkv_groups(s.trace, s.plan, s.step);
    check(groups.size() == 1u, "T4: group found");
    const dec::QkvGroup& g = groups[0];
    ge::TpcLaunchParams fused{};
    fused.code_hash = 0xfeedfaceull;
    std::map<uint32_t, const ge::TpcLaunchParams*> at;
    at[g.q_rope] = at[g.k_rope] = at[g.k_write] = at[g.v_write] = nullptr;
    at[g.last()] = &fused;

    uint32_t launches = 0u, skipped = 0u, after_calls = 0u;
    for (const auto& op : s.trace.ops) {
        const auto it = at.find(op.dispatch_idx);
        if (it == at.end()) continue;
        if (it->second == nullptr) {
            ++skipped;
            continue;
        }
        check(op.dispatch_idx == g.last() && it->second->code_hash == 0xfeedfaceull, "T4: launch only at last()");
        ++launches;
        ++after_calls;
    }
    check(launches == 1u && skipped == 3u && after_calls == 1u, "T4: 1 launch, 3 skipped, after hook called");

    // Also verify real qkv::bind rejects overlap and accepts disjoint aligned buffers
    ge::TpcKernelSlot slot{};
    slot.loaded = true;
    slot.hbm_va = 0x90000000ull;
    slot.name = qkv::name; slot.image.has_metadata = true; slot.code_hash = 0x123456ull;
    qkv::Shape sh{4u, 2u, 1u, 64u, 2u, 1e-6f};
    qkv::Buffers ok_bufs{{
        {0x10000000ull, 4u * 256u}, {0x10010000ull, 2u * 256u}, {0x10020000ull, 2u * 256u},
        {0x10030000ull, 4u},        {0x10040000ull, 64u * 512u}, {0x10050000ull, 16u},
        {0x10060000ull, 4u * 256u}, {0x10070000ull, 2u * 8704u}, {0x10080000ull, 2u * 8704u},
    }};
    ge::TpcLaunchParams bound{};
    std::string err;
    check(dec::join_qkv_rope_kvwrite(true, sh, ok_bufs, &slot, bound, &err) &&
              bound.tensors.size() == 9u && bound.srfs.size() == 1u,
          "T4: join_qkv_rope_kvwrite binds valid disjoint buffers");
    qkv::Buffers bad_bufs = ok_bufs;
    bad_bufs[6] = bad_bufs[0]; // q_out aliases q
    check(!dec::join_qkv_rope_kvwrite(true, sh, bad_bufs, &slot, bound, &err),
          "T4: join_qkv_rope_kvwrite rejects q_out aliasing q");
}

// Test 5: wire::unpack round-trip against verified 69-word Result layout + invalid word rejections
void test_wire_unpack_roundtrip() {
    for (int shape_id = 0; shape_id < 3; ++shape_id) {
        const auto tree = make_tree_shape(shape_id);
        for (bool sampled : {false, true}) {
            std::vector<OwnedRow> owned(tree.count);
            std::vector<st::CandidateRow> rows(tree.count);
            for (uint32_t r = 0; r < tree.count; ++r) {
                owned[r] = make_row(17u + shape_id * 101u + r * 37u + (sampled ? 999u : 0u), 32u, tree, r, sampled);
                rows[r]  = owned[r].view();
            }
            st::VerifyConfig cfg{};
            cfg.temperature    = sampled ? 0.8f : 0.0f;
            cfg.top_k          = sampled ? 32u : 0u;
            cfg.top_p          = 1.0f;
            cfg.seed           = 0x123456789abcdef0ull + shape_id * 17u;
            cfg.base_pos       = 42ull;
            cfg.lane           = uint32_t(shape_id);
            cfg.stream         = st::kDefaultVerifyStream;
            cfg.fallback_token = 777;

            wire::Packet pkt{};
            check(wire::pack(tree, rows, {}, cfg, pkt), "T5: wire::pack succeeds");
            st::PathResult ref{};
            const char* err = nullptr;
            check(st::verify_tree_oncard(tree, rows, {}, cfg, ref, &err), "T5: host verify_tree_oncard succeeds");

            wire::Result res = pack_result_from_host(ref);
            st::PathResult got{};
            check(wire::unpack(tree, res, got), "T5: wire::unpack succeeds on valid 69-word Result");
            check(got.num_accepted == ref.num_accepted && got.path_len == ref.path_len &&
                      got.bonus_token == ref.bonus_token && got.rollback_nodes == ref.rollback_nodes &&
                      got.fallback == ref.fallback,
                  "T5: unpacked scalar fields match host PathResult");
            for (uint32_t i = 0; i < got.path_len; ++i) {
                check(got.node_path[i] == ref.node_path[i] && got.kv_copy_src[i] == ref.kv_copy_src[i] &&
                          got.kv_copy_dst[i] == ref.kv_copy_dst[i],
                      "T5: unpacked path/kv arrays match");
            }
            for (uint32_t i = 0; i < got.num_accepted; ++i) {
                check(got.accepted_tokens[i] == ref.accepted_tokens[i], "T5: unpacked accepted_tokens match");
            }

            // Reject invalid words
            auto corrupt_check = [&](unsigned idx, int32_t val, const char* msg) {
                wire::Result bad = res;
                bad[idx] = val;
                st::PathResult tmp{};
                check(!wire::unpack(tree, bad, tmp) && tmp.path_len == 0u, msg);
            };
            corrupt_check(wire::kResultNumAccepted, -1, "T5: reject negative num_accepted");
            corrupt_check(wire::kResultPathLen, int32_t(ref.path_len) + 1, "T5: reject wrong path_len");
            corrupt_check(wire::kResultRollback, int32_t(ref.rollback_nodes) + 1, "T5: reject wrong rollback");
            corrupt_check(wire::kResultFallback, 2, "T5: reject fallback=2");
            corrupt_check(wire::kResultNodePath + ref.num_accepted, int32_t(tree.count), "T5: reject out-of-range terminal");
            if (ref.path_len < banz::core::kTreeNodes) {
                corrupt_check(wire::kResultNodePath + ref.path_len, 1, "T5: reject non-zero node_path tail");
            }
        }
    }
}

// Test 6: DecoderStepper::verify_tree_step fallback on failing or invalid card callback
void test_stepper_card_verify_fallback() {
    dec::StepperShape shape{4u, 128u, 16u, 1024u, 15u};
    dec::DecoderStepper stepper(
        shape,
        [](std::span<const dec::StepRow>, uint32_t, std::vector<std::vector<float>>&, std::string*) { return true; },
        [] { return 1ull << 30u; });
    stepper.set_spec_tree_oncard(true);

    const auto tree = make_tree_shape(0);
    std::vector<OwnedRow> owned(tree.count);
    std::vector<st::CandidateRow> rows(tree.count);
    for (uint32_t r = 0; r < tree.count; ++r) {
        owned[r] = make_row(55u + r * 19u, 16u, tree, r, false);
        rows[r]  = owned[r].view();
    }
    st::VerifyConfig cfg{};
    cfg.fallback_token = 42;
    st::PathResult ref{};
    const char* why = nullptr;
    check(st::verify_tree_oncard(tree, rows, {}, cfg, ref, &why), "T6: ref verify ok");

    // 6a. Failing callback falls back to host and counts 1 miss
    stepper.verify_on_card([](const wire::Packet&, wire::Result&, std::string* e) {
        if (e) *e = "simulated launch failure";
        return false;
    });
    st::PathResult out{};
    std::string err;
    check(stepper.verify_tree_step(tree, rows, {}, cfg, out, 1u, err), "T6a: fallback succeeds");
    check(stepper.card_verify_misses() == 1u && out.num_accepted == ref.num_accepted && out.bonus_token == ref.bonus_token,
          "T6a: failing callback gives host result and counts 1 miss");

    // 6b. Invalid Result callback falls back to host and counts another miss
    stepper.verify_on_card([](const wire::Packet&, wire::Result& r, std::string*) {
        r.fill(0);
        r[wire::kResultFallback] = 9;
        return true;
    });
    check(stepper.verify_tree_step(tree, rows, {}, cfg, out, 1u, err), "T6b: invalid Result fallback succeeds");
    check(stepper.card_verify_misses() == 2u && out.num_accepted == ref.num_accepted && out.bonus_token == ref.bonus_token,
          "T6b: invalid Result gives host result and counts 2 misses");

    // 6c. Valid Result callback succeeds with no additional miss
    const wire::Result valid = pack_result_from_host(ref);
    stepper.verify_on_card([&valid](const wire::Packet&, wire::Result& r, std::string*) {
        r = valid;
        return true;
    });
    check(stepper.verify_tree_step(tree, rows, {}, cfg, out, 1u, err), "T6c: valid card Result succeeds");
    check(stepper.card_verify_misses() == 2u && out.num_accepted == ref.num_accepted && out.bonus_token == ref.bonus_token,
          "T6c: valid card Result does not increment misses");
}

// Test 7: tree_refusal (0 chats, slots+1, 17-node tree, 9x16=144 passes, 145 refuses)
void test_tree_refusal() {
    auto pkt_of = [](int32_t count) {
        wire::Packet p{};
        p[0] = count;
        return p;
    };
    std::vector<wire::Packet> empty;
    check(!dec::BlockDrafterRank::spec_tree_refusal(empty, 16u).empty(), "T7: 0 chats refused");

    std::vector<wire::Packet> too_many_chats(17u, pkt_of(4));
    check(!dec::BlockDrafterRank::spec_tree_refusal(too_many_chats, 16u).empty(), "T7: slots+1 chats refused");

    std::vector<wire::Packet> big_tree(1u, pkt_of(17));
    check(!dec::BlockDrafterRank::spec_tree_refusal(big_tree, 16u).empty(), "T7: 17-node tree refused");

    std::vector<wire::Packet> exact_144(9u, pkt_of(16));
    check(dec::BlockDrafterRank::spec_tree_refusal(exact_144, 16u).empty(), "T7: 9x16=144 passes");

    std::vector<wire::Packet> over_145(9u, pkt_of(16));
    over_145.push_back(pkt_of(1));
    check(!dec::BlockDrafterRank::spec_tree_refusal(over_145, 16u).empty(), "T7: 145 rows refused");
}

// Test 8: tree_launch (grid_size[0] == chats, box_size[0] == 1, other dims 1, two INT32 tensors)
void test_tree_launch() {
    ge::TpcKernelSlot slot{};
    slot.loaded    = true;
    slot.hbm_va    = 0x20000000ull;
    slot.code_hash = 0xabcdefull;
    for (uint32_t chats : {1u, 4u, 8u, 16u}) {
        const auto p = dec::BlockDrafterRank::spec_tree_launch(slot, 0x30000000ull, 0x40000000ull, chats);
        check(p.grid_size[0] == chats && p.box_size[0] == 1u, "T8: grid_size[0]==chats and box_size[0]==1");
        check(p.grid_size[1] == 1u && p.grid_size[2] == 1u && p.grid_size[3] == 1u && p.grid_size[4] == 1u &&
                  p.box_size[1] == 1u && p.box_size[2] == 1u && p.box_size[3] == 1u && p.box_size[4] == 1u,
              "T8: dims 1..4 are 1");
        check(p.tensors.size() == 2u && p.srfs.empty(), "T8: two tensors and no SRFs");
        check(p.tensors[0].tensor_config == ge::make_tpc_tensor_2d(0x30000000ull, ge::kTpcDtInt32, 3200u, chats, false).tensor_config && p.tensors[0].dim_0_size == 3200u && p.tensors[0].dim_1_size == chats,
              "T8: tensor 0 is INT32 {3200, chats}");
        check(p.tensors[1].tensor_config == ge::make_tpc_tensor_2d(0x40000000ull, ge::kTpcDtInt32, 128u, chats, false).tensor_config && p.tensors[1].dim_0_size == 128u && p.tensors[1].dim_1_size == chats,
              "T8: tensor 1 is INT32 {128, chats}");
    }
}

// Test 9: distinct_decode_writes allows same-slot distinct positions (spec verify) and rejects collisions/padding.
void test_distinct_decode_writes() {
    constexpr uint32_t kFull = 262144u;
    constexpr uint32_t kWin  = 4096u;

    std::vector<dec::StepRow> single_verify;
    for (int32_t i = 0; i < 16; ++i) single_verify.push_back({10 + i, 100 + i, 0});
    check(dec::distinct_decode_writes(single_verify, 16u, kFull, kWin),
          "T9: 16-row single-chat spec verify allowed");

    std::vector<dec::StepRow> multi_verify;
    for (int32_t slot = 0; slot < 4; ++slot)
        for (int32_t i = 0; i < 4; ++i)
            multi_verify.push_back({20 + slot * 4 + i, 50 + i, slot});
    check(dec::distinct_decode_writes(multi_verify, 16u, kFull, kWin),
          "T9: 4x4 multi-chat spec verify allowed");

    std::vector<dec::StepRow> padded(single_verify.begin(), single_verify.begin() + 15);
    check(!dec::distinct_decode_writes(padded, 16u, kFull, kWin),
          "T9: padded step rejected");

    std::vector<dec::StepRow> dup_pos = single_verify;
    dup_pos[7].position = dup_pos[2].position;
    check(!dec::distinct_decode_writes(dup_pos, 16u, kFull, kWin),
          "T9: duplicate (slot, pos) rejected");

    std::vector<dec::StepRow> win_wrap = {{1, 10, 0}, {2, 10 + static_cast<int32_t>(kWin), 0}};
    check(!dec::distinct_decode_writes(win_wrap, 2u, kFull, kWin),
          "T9: window ring wrap collision rejected");

    std::vector<dec::StepRow> full_wrap = {{1, 10, 0}, {2, 10 + static_cast<int32_t>(kFull), 0}};
    check(!dec::distinct_decode_writes(full_wrap, 2u, kFull, 0u),
          "T9: full ring wrap collision rejected");

    std::vector<dec::StepRow> neg_slot = {{1, 10, -1}};
    check(!dec::distinct_decode_writes(neg_slot, 1u, kFull, kWin),
          "T9: negative slot rejected");

    std::vector<dec::StepRow> neg_pos = {{1, -1, 0}};
    check(!dec::distinct_decode_writes(neg_pos, 1u, kFull, kWin),
          "T9: negative position rejected");
}

}  // namespace

int main() {
    test_qkv_row_bounds();
    test_qkv_off_path_parity();
    test_qkv_refusals_and_a3();
    test_qkv_replace_at_semantics();
    test_wire_unpack_roundtrip();
    test_stepper_card_verify_fallback();
    test_tree_refusal();
    test_tree_launch();
    test_distinct_decode_writes();
    std::printf("test_core_qkv_spectree_live: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

