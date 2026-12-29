// SPDX-License-Identifier: Apache-2.0
// CPU unit tests for Wave 21 Lane 2:
//   1. Spec-tree planner 144-row cap enforcement (never routes 256 rows) via BlockDrafterRank & DecoderStepper
//   2. Switch-off identity, greedy parity, and seeded Philox-4x32-10 parity for wired tree verification
//   3. Cold prefill chunk isolation scheduling (chunk=1024 default, clamping, zero mixed cold steps, no starvation)
//   4. Thermal/power spec-depth guard (579W/75C keep, 580W/76C keep, 581W or 77C drop -1, floor at 1, 0 stays 0)
// Pure CPU, zero card access, zero model names.
#include "banz/core/decoder/block_drafter_rank.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/prefill_thermal_guard.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace dec = banz::core::decoder;
namespace st  = banz::core::decoder::spec_tree;
namespace sc  = banz::core::serve::sched;
namespace pt  = banz::core::serve::prefill_thermal;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::printf("FAIL: %s\n", what.c_str());
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

void test_env_switches() {
    set_env(pt::kPrefillChunkIsolateEnv, nullptr);
    set_env(pt::kThermalSpecGuardEnv, nullptr);
    check(!pt::prefill_chunk_isolate_from_env(), "prefill isolate unset defaults off");
    check(!pt::thermal_spec_guard_from_env(), "thermal guard unset defaults off");

    for (const char* v : {"0", "off", "false", "", "maybe"}) {
        set_env(pt::kPrefillChunkIsolateEnv, v);
        set_env(pt::kThermalSpecGuardEnv, v);
        check(!pt::prefill_chunk_isolate_from_env(), std::string("prefill isolate off for ") + v);
        check(!pt::thermal_spec_guard_from_env(), std::string("thermal guard off for ") + v);
    }
    for (const char* v : {"1", "on", "ON", "true", "yes"}) {
        set_env(pt::kPrefillChunkIsolateEnv, v);
        set_env(pt::kThermalSpecGuardEnv, v);
        check(pt::prefill_chunk_isolate_from_env(), std::string("prefill isolate on for ") + v);
        check(pt::thermal_spec_guard_from_env(), std::string("thermal guard on for ") + v);
    }
    set_env(pt::kPrefillChunkIsolateEnv, nullptr);
    set_env(pt::kThermalSpecGuardEnv, nullptr);
}

void test_drafter_spec_tree_cap_and_parity() {
    dec::BlockDrafterRank drafter;

    // Switch off -> single-row identity
    {
        const st::TreeBudget b = drafter.plan_tree_budget(16u, 0.65f, false);
        check(!b.enabled && b.width == 1u && b.depth == 0u && b.nodes == 1u,
              "drafter plan_tree_budget off returns plain decode");
    }

    // Never exceed 144 verify rows across any chat count, alpha, or profile (including UnconstrainedSpine outlier)
    const std::array<uint32_t, 9> chats_list{1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 200u};
    const std::array<float, 7> alphas{0.0f, 0.2f, 0.55f, 0.65f, 0.75f, 0.85f, 1.0f};
    const std::array<st::TreeProfile, 3> profiles{
        st::TreeProfile::DenseTree,
        st::TreeProfile::LinearSpine,
        st::TreeProfile::UnconstrainedSpine,
    };

    for (const st::TreeProfile prof : profiles) {
        for (const uint32_t chats : chats_list) {
            for (const float alpha : alphas) {
                st::TreeBudgetConfig cfg{};
                cfg.profile        = prof;
                cfg.max_batch_rows = 512u;  // deliberately over 144 to verify clamping
                const st::TreeBudget b = drafter.plan_tree_budget(chats, alpha, true, cfg);
                const uint64_t total_rows = uint64_t(chats) * uint64_t(b.nodes);
                if (chats <= 144u) {
                    check(b.enabled && total_rows <= dec::BlockDrafterRank::kMaxSpecTreeBatchRows,
                          "drafter budget <= 144 rows (got " + std::to_string(total_rows) + ")");
                } else {
                    check(b.enabled && b.nodes == 1u,
                          "drafter budget forces nodes=1 when active_chats > 144");
                }
            }
        }
    }

    // Explicit regression check for the 16 chats x 16 nodes = 256-row outlier at alpha=0.65
    {
        st::TreeBudgetConfig cfg{};
        cfg.profile        = st::TreeProfile::UnconstrainedSpine;
        cfg.max_batch_rows = 0u;  // unbounded request must still clamp to 144
        const st::TreeBudget b = drafter.plan_tree_budget(16u, 0.65f, true, cfg);
        check(uint64_t(16u) * b.nodes <= 144u && b.nodes < 16u,
              "16x16=256 outlier is capped below 144 rows");
    }

    // Build linear draft tree and verify exact greedy + seeded parity vs direct spec_tree_oncard
    const std::array<int32_t, 4> drafts{11, 22, 33, 44};
    st::TreeLayout tree{};
    std::string err;
    check(drafter.build_draft_tree(5, drafts, 5u, tree, &err), "build_draft_tree succeeds: " + err);
    check(tree.count == 5u && st::tree_masks_match_row_meta(tree), "build_draft_tree matches row_meta");

    const std::array<float, 4> l0{-1.0f, 5.0f, 1.0f, 0.5f};   // argmax idx 1 -> token 11
    const std::array<float, 4> l1{-1.0f, 0.0f, 6.0f, 0.5f};   // argmax idx 2 -> token 22
    const std::array<float, 4> l2{-1.0f, 0.0f, 1.0f, 7.0f};   // argmax idx 3 -> token 33
    const std::array<float, 4> l3{8.0f, 0.0f, 1.0f, 0.5f};    // argmax idx 0 -> token 99 (reject 44)
    const std::array<float, 4> l4{0.0f, 1.0f, 2.0f, 3.0f};
    const std::array<int32_t, 4> ids0{10, 11, 12, 13};
    const std::array<int32_t, 4> ids1{20, 21, 22, 23};
    const std::array<int32_t, 4> ids2{30, 31, 32, 33};
    const std::array<int32_t, 4> ids3{99, 44, 45, 46};
    const std::array<int32_t, 4> ids4{50, 51, 52, 53};
    const std::array<st::CandidateRow, 5> rows{{
        {ids0.data(), l0.data(), 4u},
        {ids1.data(), l1.data(), 4u},
        {ids2.data(), l2.data(), 4u},
        {ids3.data(), l3.data(), 4u},
        {ids4.data(), l4.data(), 4u},
    }};

    st::VerifyConfig gcfg{};
    gcfg.temperature = 0.0f;
    st::PathResult got_off{}, got_on{}, ref_on{};
    check(drafter.verify_draft_tree(false, tree, rows, {}, gcfg, got_off, 1u, &err),
          "verify_draft_tree off succeeds");
    check(got_off.num_accepted == 0u && got_off.path_len == 1u && got_off.bonus_token == 11,
          "verify_draft_tree off evaluates only root row 0");

    check(drafter.verify_draft_tree(true, tree, rows, {}, gcfg, got_on, 1u, &err),
          "verify_draft_tree on greedy succeeds");
    check(st::verify_tree_oncard(tree, rows, {}, gcfg, ref_on), "direct greedy reference succeeds");
    check(got_on.num_accepted == 3u && got_on.bonus_token == 99 &&
              got_on.num_accepted == ref_on.num_accepted && got_on.bonus_token == ref_on.bonus_token,
          "verify_draft_tree greedy parity exact");

    // Seeded Philox rejection-sampling parity
    for (uint64_t seed = 1u; seed <= 8u; ++seed) {
        st::VerifyConfig scfg{};
        scfg.temperature = 0.8f;
        scfg.top_k       = 4;
        scfg.seed        = seed;
        scfg.base_pos    = 100u + seed;
        st::PathResult s_got{}, s_ref{};
        check(drafter.verify_draft_tree(true, tree, rows, {}, scfg, s_got, 4u, &err),
              "verify_draft_tree seeded succeeds");
        check(st::verify_tree_oncard(tree, rows, {}, scfg, s_ref), "direct seeded reference succeeds");
        check(s_got.num_accepted == s_ref.num_accepted && s_got.bonus_token == s_ref.bonus_token &&
                  s_got.path_len == s_ref.path_len,
              "verify_draft_tree seeded parity exact for seed " + std::to_string(seed));
    }

    // Refuse > 144 rows (e.g., 16 chats x 16 nodes = 256 rows), allow exact 144 (9 x 16)
    std::array<st::TreeSpecNode, 16> n16{};
    n16[0] = {1, -1};
    for (uint32_t i = 1u; i < 16u; ++i) n16[i] = {static_cast<int32_t>(100 + i), static_cast<int32_t>(i - 1u)};
    st::TreeLayout t16{};
    check(st::build_tree_layout(n16, t16), "build 16-node tree");
    std::vector<st::CandidateRow> r16(16u, {ids0.data(), l0.data(), 4u});

    st::PathResult p_res{};
    std::string cap_err;
    check(!drafter.verify_draft_tree(true, t16, r16, {}, gcfg, p_res, 16u, &cap_err) &&
              cap_err.find("144") != std::string::npos,
          "verify_draft_tree rejects 16x16=256 rows");
    cap_err.clear();
    check(drafter.verify_draft_tree(true, t16, r16, {}, gcfg, p_res, 9u, &cap_err),
          "verify_draft_tree allows exact 9x16=144 rows: " + cap_err);

    st::wire::Packet pkt{};
    cap_err.clear();
    check(!drafter.pack_draft_tree_packet(t16, r16, {}, gcfg, pkt, 16u, &cap_err) &&
              cap_err.find("144") != std::string::npos,
          "pack_draft_tree_packet rejects 16x16=256 rows");
    cap_err.clear();
    check(drafter.pack_draft_tree_packet(t16, r16, {}, gcfg, pkt, 9u, &cap_err) && pkt[0] == 16,
          "pack_draft_tree_packet succeeds at exact 9x16=144 rows: " + cap_err);
}

void test_decoder_stepper_tree_wiring() {
    dec::StepperShape shape{};
    shape.slots    = 16u;
    shape.context  = 512u;
    shape.max_rows = 256u;
    shape.vocab    = 128u;
    shape.verify   = 16u;

    auto step_fn = [](std::span<const dec::StepRow>, uint32_t want,
                      std::vector<std::vector<float>>& logits, std::string*) {
        logits.assign(want, std::vector<float>(128u, 0.0f));
        return true;
    };
    dec::DecoderStepper stepper(shape, step_fn, [] { return 1ull << 30u; });
    check(!stepper.spec_tree_oncard(), "DecoderStepper defaults spec_tree_oncard off");

    std::vector<banz::core::serve::BatchRow> tree_rows(4u);
    for (uint32_t i = 0u; i < 4u; ++i) {
        tree_rows[i].slot_id   = 0u;
        tree_rows[i].position  = static_cast<int32_t>(i);
        tree_rows[i].token     = static_cast<int32_t>(i + 1u);
        tree_rows[i].tree_meta = banz::core::pack_tree_word(i, static_cast<uint16_t>((1u << (i + 1u)) - 1u));
    }

    std::vector<std::vector<float>> logits;
    std::string err;
    check(!stepper.step_batch(tree_rows, 4u, false, logits, err),
          "DecoderStepper refuses tree_meta rows when switch is off");

    stepper.set_spec_tree_oncard(true);
    err.clear();
    check(stepper.step_batch(tree_rows, 4u, false, logits, err),
          "DecoderStepper accepts valid tree_meta rows when switch is on: " + err);

    // Reject invalid empty ancestor mask
    std::vector<banz::core::serve::BatchRow> bad_mask(1u);
    bad_mask[0].slot_id   = 1u;
    bad_mask[0].position  = 0;
    bad_mask[0].token     = 1;
    bad_mask[0].tree_meta = 1u << 16u;  // empty low 16-bit mask
    err.clear();
    check(!stepper.step_batch(bad_mask, 1u, false, logits, err),
          "DecoderStepper rejects empty tree ancestor mask");

    // Reject > 144 tree rows
    std::vector<banz::core::serve::BatchRow> too_big(145u);
    for (uint32_t i = 0u; i < 145u; ++i) {
        const uint32_t slot    = 2u + (i / 16u);
        const uint32_t node    = i % 16u;
        too_big[i].slot_id     = slot;
        too_big[i].position    = static_cast<int32_t>(node);
        too_big[i].token       = 1;
        too_big[i].tree_meta   = banz::core::pack_tree_word(node, static_cast<uint16_t>((1u << (node + 1u)) - 1u));
    }
    err.clear();
    check(!stepper.step_batch(too_big, 145u, false, logits, err) &&
              err.find("144") != std::string::npos,
          "DecoderStepper rejects 145-row tree batch");

    // Accept exact 144 tree rows (9 slots x 16 nodes)
    std::vector<banz::core::serve::BatchRow> exact144(144u);
    for (uint32_t i = 0u; i < 144u; ++i) {
        const uint32_t slot    = 2u + (i / 16u);  // slots 2..10 fresh at pos 0
        const uint32_t node    = i % 16u;
        exact144[i].slot_id    = slot;
        exact144[i].position   = static_cast<int32_t>(node);
        exact144[i].token      = 1;
        exact144[i].tree_meta  = banz::core::pack_tree_word(node, static_cast<uint16_t>((1u << (node + 1u)) - 1u));
    }
    err.clear();
    check(stepper.step_batch(exact144, 144u, false, logits, err),
          "DecoderStepper accepts exact 144-row tree batch: " + err);
}

void test_cold_prefill_chunk_isolation() {
    // Clamping checks
    check(pt::clamp_cold_prefill_chunk(0u) == 1024u, "clamp 0 -> default 1024");
    check(pt::clamp_cold_prefill_chunk(16u) == 64u, "clamp 16 -> min 64");
    check(pt::clamp_cold_prefill_chunk(1024u) == 1024u, "clamp 1024 -> 1024");
    check(pt::clamp_cold_prefill_chunk(99999u) == 4096u, "clamp 99999 -> max 4096");

    // Off (default): cold prompt mixes with decode slot
    {
        sc::SchedConfig cfg{};
        cfg.max_slots                 = 8u;
        cfg.max_positions             = 1u << 16;
        cfg.solo_prefill_budget       = 2048u;
        cfg.concurrent_prefill_budget = 512u;
        sc::BatchScheduler sched(cfg);
        (void)sched.admit(1u, 16u, 64u, 0u, -1, nullptr, 16u);  // active decode
        (void)sched.admit(2u, 8192u, 64u);                      // cold prefill >= 4096
        const sc::StepPlan plan = sched.plan_step();
        check(!plan.decodes.empty() && !plan.prefills.empty() && !plan.cold_prefill_isolated,
              "default off preserves mixed cold prefill + decode");
    }

    // On, idle: cold prompt 8192 uses chunk=1024 default
    {
        sc::SchedConfig cfg{};
        cfg.max_slots             = 8u;
        cfg.max_positions         = 1u << 16;
        cfg.solo_prefill_budget   = 2048u;
        cfg.prefill_chunk_isolate = true;
        sc::BatchScheduler sched(cfg);
        (void)sched.admit(10u, 8192u, 64u);
        const sc::StepPlan plan = sched.plan_step();
        check(plan.decodes.empty() && plan.prefills.size() == 1u &&
                  plan.prefills[0].chunk_len == 1024u && plan.cold_prefill_isolated,
              "idle cold prefill uses isolated chunk=1024");
    }

    // On, clamped extreme chunk sizes through SchedConfig normalize
    {
        sc::SchedConfig low{};
        low.max_positions         = 1u << 16;
        low.prefill_chunk_isolate = true;
        low.cold_prefill_chunk    = 8u;
        sc::BatchScheduler s_low(low);
        (void)s_low.admit(1u, 8192u, 64u);
        check(s_low.plan_step().prefills[0].chunk_len == 64u, "cold_prefill_chunk 8 clamps to 64");

        sc::SchedConfig high{};
        high.max_positions         = 1u << 16;
        high.solo_prefill_budget   = 8192u;
        high.prefill_chunk_isolate = true;
        high.cold_prefill_chunk    = 99999u;
        sc::BatchScheduler s_high(high);
        (void)s_high.admit(1u, 8192u, 64u);
        check(s_high.plan_step().prefills[0].chunk_len == 4096u, "cold_prefill_chunk 99999 clamps to 4096");
    }

    // On, decode + cold prompt 8192: zero mixed steps, forward progress for both, chunks <= 1024
    {
        sc::SchedConfig cfg{};
        cfg.max_slots                 = 8u;
        cfg.max_positions             = 1u << 16;
        cfg.solo_prefill_budget       = 2048u;
        cfg.concurrent_prefill_budget = 512u;
        cfg.prefill_chunk_isolate     = true;
        sc::BatchScheduler sched(cfg);
        (void)sched.admit(1u, 16u, 128u, 0u, -1, nullptr, 16u);
        (void)sched.admit(2u, 8192u, 64u);

        uint32_t mixed_steps   = 0u;
        uint32_t decode_steps  = 0u;
        uint32_t prefill_steps = 0u;
        uint32_t prefill_toks  = 0u;
        bool     all_chunks_ok = true;
        for (int i = 0; i < 16; ++i) {
            const sc::StepPlan plan = sched.plan_step();
            if (!plan.decodes.empty() && !plan.prefills.empty()) ++mixed_steps;
            if (!plan.decodes.empty() && plan.prefills.empty()) {
                ++decode_steps;
                for (const auto& d : plan.decodes) sched.commit_decode(d.slot_id);
            }
            if (plan.decodes.empty() && !plan.prefills.empty()) {
                ++prefill_steps;
                for (const auto& p : plan.prefills) {
                    if (p.chunk_len > 1024u) all_chunks_ok = false;
                    prefill_toks += p.chunk_len;
                    sched.commit_prefill(p.slot_id, p.chunk_len);
                }
            }
        }
        check(mixed_steps == 0u, "zero mixed steps with cold prefill isolation on");
        check(decode_steps == 8u && prefill_steps == 8u && prefill_toks == 8192u && all_chunks_ok,
              "cold prefill isolation alternates cleanly with zero starvation and chunk <= 1024");
    }

    // On, short warm prompt (512 < 4096) + cold prompt (8192) + decode: cold prompt never mixes
    {
        sc::SchedConfig cfg{};
        cfg.max_slots                 = 8u;
        cfg.max_positions             = 1u << 16;
        cfg.solo_prefill_budget       = 2048u;
        cfg.concurrent_prefill_budget = 512u;
        cfg.prefill_chunk_isolate     = true;
        sc::BatchScheduler sched(cfg);
        (void)sched.admit(1u, 16u, 128u, 0u, -1, nullptr, 16u);
        (void)sched.admit(2u, 8192u, 64u);
        (void)sched.admit(3u, 512u, 64u);
        const sc::StepPlan plan = sched.plan_step();
        bool cold_mixed = false;
        for (const auto& p : plan.prefills) {
            if (p.req_id == 2u) cold_mixed = true;
        }
        check(!cold_mixed && plan.cold_prefill_isolated,
              "cold prompt excluded from mixed step when short prompt shares step with decode");
    }
}

void test_thermal_spec_depth_guard() {
    pt::ThermalPolicyConfig cfg{};
    cfg.enabled = true;

    // 579 W / 75 C: keep depth 5
    auto d = pt::apply_thermal_spec_guard(5u, {579.0f, 75.0f, true}, cfg);
    check(d.depth == 5u && !d.throttled && !d.over_power && !d.over_temp, "579W/75C keeps depth 5");

    // 580 W / 76 C: exact boundary (strict >) keeps depth 5
    d = pt::apply_thermal_spec_guard(5u, {580.0f, 76.0f, true}, cfg);
    check(d.depth == 5u && !d.throttled, "580W/76C boundary keeps depth 5");

    // 581 W / 75 C: drop -1 -> 4
    d = pt::apply_thermal_spec_guard(5u, {581.0f, 75.0f, true}, cfg);
    check(d.depth == 4u && d.throttled && d.over_power && !d.over_temp, "581W/75C drops 5->4");

    // 579 W / 77 C: drop -1 -> 4
    d = pt::apply_thermal_spec_guard(5u, {579.0f, 77.0f, true}, cfg);
    check(d.depth == 4u && d.throttled && !d.over_power && d.over_temp, "579W/77C drops 5->4");

    // 581 W / 77 C: drop -1 (not -2) -> 4
    d = pt::apply_thermal_spec_guard(5u, {581.0f, 77.0f, true}, cfg);
    check(d.depth == 4u && d.throttled && d.over_power && d.over_temp, "581W/77C drops 5->4");

    // Floor at 1
    d = pt::apply_thermal_spec_guard(2u, {581.0f, 75.0f, true}, cfg);
    check(d.depth == 1u && d.throttled, "581W drops depth 2->1");
    d = pt::apply_thermal_spec_guard(1u, {581.0f, 75.0f, true}, cfg);
    check(d.depth == 1u && d.throttled, "581W floors depth 1 at 1");
    d = pt::apply_thermal_spec_guard(1u, {579.0f, 77.0f, true}, cfg);
    check(d.depth == 1u && d.throttled, "77C floors depth 1 at 1");

    // Depth 0 stays 0 (never turns non-speculative decode into speculation)
    d = pt::apply_thermal_spec_guard(0u, {600.0f, 85.0f, true}, cfg);
    check(d.depth == 0u && !d.throttled, "depth 0 stays 0 even above limit");

    // Invalid reading, disabled policy, and NaN safety
    d = pt::apply_thermal_spec_guard(5u, {620.0f, 90.0f, false}, cfg);
    check(d.depth == 5u && !d.throttled, "invalid reading keeps depth 5");
    d = pt::apply_thermal_spec_guard(5u, {std::numeric_limits<float>::quiet_NaN(),
                                          std::numeric_limits<float>::quiet_NaN(), true}, cfg);
    check(d.depth == 5u && !d.throttled, "NaN reading keeps depth 5");

    pt::ThermalPolicyConfig off{};
    off.enabled = false;
    d = pt::apply_thermal_spec_guard(5u, {620.0f, 90.0f, true}, off);
    check(d.depth == 5u && !d.throttled, "disabled policy keeps depth 5");

    // BatchScheduler integration
    sc::SchedConfig scfg{};
    scfg.max_slots             = 4u;
    scfg.max_positions         = 1024u;
    scfg.thermal_guard.enabled = true;
    sc::BatchScheduler sched(scfg);
    (void)sched.admit(1u, 16u, 64u, 0u, -1, nullptr, 16u);
    sched.set_thermal_reading({579.0f, 75.0f, true});
    check(sched.guard_spec_depth(5u).depth == 5u && !sched.plan_step().spec_depth_throttled,
          "scheduler 579W/75C keeps depth 5 and flag false");
    sched.set_thermal_reading({581.0f, 75.0f, true});
    check(sched.guard_spec_depth(5u).depth == 4u && sched.plan_step().spec_depth_throttled,
          "scheduler 581W drops depth 5->4 and sets throttled flag");
    sched.set_thermal_reading({579.0f, 77.0f, true});
    check(sched.guard_spec_depth(1u).depth == 1u && sched.plan_step().spec_depth_throttled,
          "scheduler 77C floors depth 1 at 1 and sets throttled flag");
}

}  // namespace

int main() {
    test_env_switches();
    test_drafter_spec_tree_cap_and_parity();
    test_decoder_stepper_tree_wiring();
    test_cold_prefill_chunk_isolation();
    test_thermal_spec_depth_guard();
    std::printf("test_core_w21_spec_prefill: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
