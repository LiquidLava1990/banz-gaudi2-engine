// WP-S (forge/NEW_MODEL_PLAN.md I.2): StepExecutor drives parts. Host tests on the CPU recording port:
//   Buckets: the default BucketProvider gives today's kPaddedRowBuckets bucket for rows 0 to 5,000; a provider over
//       the shape planner's list (ShapePlan::buckets) holds its own copy and refuses an empty, zero or unsorted
//       one, naming the bucket; a list made with exact widths gives a step with drafts of up to that many rows
//       its own width (20 stay 20, not 24); a plain step and every other provider pad as before.
//   Install: a missing, doubled, misnamed or overlapping part, or one that does not serve the layout, stops the
//       install with the part's name; the six required layouts install on every rank and hand the part its layout.
//   Compose: over a plan, a part's chain ops stand in at the first record of each run it claims, the run's other
//       records add none, and a refused run stays on the general path and counts one fallback.
//   The step: a fake part claiming the expert range of a 2 layer DeepSeek graph gives the same port bytes as the
//       hand written hook; a refusing part or an empty selection gives the bytes of parts off and counts a fallback
//       a refused run; a failing build or a record a hand hook also claims ends the step naming the part.
//   The executor: a layout of another card count, or an executor that cannot chain, stops the install; a step
//       without chains stops naming the part; two ranks stepping at once build one shared part one at a time.
//   Per record claims: each claimed record is a run of its own whose shape carries the record and the engine group
//       before it, a record may add no op, a selection narrows the claim; on every rank of 4 the part equals its
//       hand hook's bytes, and a part whose waits ignore the group before them is caught.
// register_part is a fake here until the parts folder's body (WP3) is in the library.
#include "banz/core/parts_registry.hpp"
#include "banz/core/prompt_pass.hpp"
#include "banz/core/step_parts.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"
#include "dsv41_step_window.hpp"
#include "recording_port.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace core = banz::core;
namespace dw   = banz::dsv41;

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

constexpr uint64_t             kArenaVa      = 0x0000004000000000ull;
constexpr const char*          kFamily       = "deepseek_v4";
const std::vector<std::string> kMoeOps       = {"dsv4_moe_gate", "moe_route", "moe_slots", "dsv4_moe_up", "moe_act",
                                                "dsv4_moe_down"};
const std::vector<std::string> kExpertRange  = {"dsv4_moe_up", "moe_act", "dsv4_moe_down"};

// The chain ops the fake expert part puts in place of one run: three TPC ops marked with the run's layer.
std::vector<ge::ChainOpSpec> fake_expert_ops(int32_t layer, uint64_t kernel_va = 0u) {
    std::vector<ge::ChainOpSpec> ops(3u);
    for (size_t i = 0; i < ops.size(); ++i) {
        ops[i].tpc.kernel_text_hbm_va = kernel_va;
        ops[i].engine_group     = ge::kScalGroupTpc;
        ops[i].wait_before      = i == 0u ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kWaitTpc;
        ops[i].flags            = ge::kChainOpExplicitTpcStart;
        ops[i].tpc_start_engine = static_cast<uint8_t>((layer + 1) * 4 + static_cast<int32_t>(i));
    }
    return ops;
}

class FakePart final : public core::ChainPart {
public:
    FakePart(std::string name, core::PartBounds bounds) : name_(std::move(name)), bounds_(std::move(bounds)) {}
    std::string_view name() const override { return name_; }
    core::PartBounds bounds() const override { return bounds_; }
    core::Refusal    refuse(const core::StepShape& shape) const override {
        last_shape = shape;
        return {refusal};
    }
    bool build(const core::StepShape& shape, std::vector<ge::ChainOpSpec>& out, std::string* err) override {
        ++builds;
        if (inside.fetch_add(1) > 0) overlapped = true;
        for (int ms = 0; ms < build_wait_ms && !overlapped; ++ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        inside.fetch_sub(1);
        if (fail_build) {
            if (err != nullptr) *err = "planted build failure";
            return false;
        }
        const std::vector<ge::ChainOpSpec> ops = fake_expert_ops(shape.layer, kernel_va);
        out.insert(out.end(), ops.begin(), ops.end());
        return true;
    }
    bool chain_options(ge::ChainBuildOptions& opts) const override {
        if (!options) return false;
        opts                        = ge::ChainBuildOptions{};
        opts.in_chain_sob_reset     = true;
        opts.omit_mme_qman_delay    = true;
        opts.enable_qman_compaction = true;
        return true;
    }

    std::string             refusal;
    bool                    fail_build = false;
    int                     build_wait_ms = 0;  // a build waits this long for another rank to enter it too
    uint64_t                kernel_va     = 0u;  // the kernel of every op it builds
    bool                    options       = false;  // sets the chain's build options (chain_options)
    std::atomic<int>        builds{0};
    std::atomic<int>        inside{0};
    std::atomic<bool>       overlapped{false};
    mutable core::StepShape last_shape{};

private:
    std::string      name_;
    core::PartBounds bounds_;
};

// The fake registry register_part fills (WP3's parts folder owns the real one).
std::map<std::string, std::vector<std::unique_ptr<core::ChainPart>>>& fake_registry() {
    static std::map<std::string, std::vector<std::unique_ptr<core::ChainPart>>> parts;
    return parts;
}

// Registers a fresh FakePart under `family` and returns it.
FakePart* add_fake(const std::string& family, const std::string& name, core::PartBounds bounds = {}) {
    auto  part = std::make_unique<FakePart>(name, std::move(bounds));
    auto* raw  = part.get();
    core::register_part(family, std::move(part));
    return raw;
}

core::ChainPart* registered(const std::string& family, const std::string& name) {
    for (const auto& p : fake_registry()[family]) {
        if (p->name() == name) return p.get();
    }
    return nullptr;
}

core::PartClaim expert_claim(int32_t first = 0, int32_t end = 2) {
    core::PartClaim c;
    c.layer_begin = first;
    c.layer_end   = end;
    c.op_names    = kExpertRange;
    return c;
}

core::PartsSelection selection(core::LayoutKey layout, std::vector<core::SelectedPart> parts) {
    core::PartsSelection s;
    s.family = kFamily;
    s.layout = layout;
    s.parts  = std::move(parts);
    return s;
}

constexpr core::LayoutKey kEp4{core::LayoutKind::kExpert, 4u};

}  // namespace

// The fake register_part (see the file head).
void banz::core::register_part(std::string_view family, std::unique_ptr<ChainPart> part) {
    fake_registry()[std::string(family)].push_back(std::move(part));
}

namespace {

// ---- Buckets ----

uint32_t array_bucket(uint32_t rows) {
    for (const uint32_t b : banz::kPaddedRowBuckets) {
        if (rows <= b) return rows == 0u ? 0u : b;
    }
    return rows;
}

void check_default_buckets() {
    const banz::BucketProvider p;
    bool same = true;
    for (uint32_t rows = 0u; rows <= 5000u; ++rows) {
        same = same && p.bucket(rows) == array_bucket(rows) && banz::padded_row_bucket(rows) == array_bucket(rows);
    }
    check(same, "the default provider and padded_row_bucket give the array's bucket for rows 0 to 5,000");
    check(p.largest() == banz::kPaddedRowBuckets.back() &&
              std::equal(p.buckets().begin(), p.buckets().end(), banz::kPaddedRowBuckets.begin(),
                         banz::kPaddedRowBuckets.end()),
          "the default provider holds kPaddedRowBuckets");
}

// The provider owns its list: the planner's list changed or gone after over() changes no bucket.
void check_buckets_owned() {
    banz::BucketProvider p;
    std::string          err;
    {
        std::vector<uint32_t> plan = {8u, 24u, 48u};
        check(banz::BucketProvider::over(plan, p, &err), "a provider over a list that goes away: " + err);
        check(p.buckets().data() != plan.data(), "the provider holds its own copy of the list");
        plan.assign({1u, 2u, 3u});
    }
    check(p.bucket(9u) == 24u && p.largest() == 48u, "the list changed and gone, rows 9 still take bucket 24");
}

void check_plan_buckets() {
    const std::vector<uint32_t> plan = {8u, 24u, 48u};  // as ShapePlan::buckets hands them over
    banz::BucketProvider        p;
    std::string                 err;
    check(banz::BucketProvider::over(plan, p, &err), "a provider over the planner's list: " + err);
    check(p.bucket(0u) == 0u && p.bucket(1u) == 8u && p.bucket(9u) == 24u && p.bucket(48u) == 48u &&
              p.bucket(49u) == 49u,
          "rows 0, 1, 9, 48 and 49 take buckets 0, 8, 24, 48 and none");
    const std::vector<std::pair<std::vector<uint32_t>, std::string>> bad = {
        {{}, "empty"}, {{0u, 8u}, "bucket 0"}, {{8u, 8u}, "bucket 8"}, {{24u, 8u}, "bucket 8"}};
    for (const auto& [list, named] : bad) {
        banz::BucketProvider q;
        err.clear();
        check(!banz::BucketProvider::over(list, q, &err) && has(err, named), "a bad list is refused naming " + named +
                                                                                  " (" + err + ")");
    }
}

// A part that builds a chain of exactly its drafting step's rows asks the list for exact widths: a step with drafts of
// up to `exact_draft_rows` keeps its own width in place of the next bucket (20 rows stay 20, not 24; the executor test
// below). bucket() is the padded width for every other step: a plain step pads to the list as always, whatever the
// list was made with; a list made without the count pads every width, the default provider included.
void check_exact_widths() {
    const std::vector<uint32_t> list = {1u, 8u, 24u, 48u};
    banz::BucketProvider        exact;
    std::string                 err;
    check(banz::BucketProvider::over(list, exact, &err, 32u), "a provider over a list with exact widths to 32: " + err);
    check(exact.bucket(0u) == 0u && exact.bucket(1u) == 1u && exact.bucket(20u) == 24u && exact.bucket(24u) == 24u &&
              exact.bucket(28u) == 48u && exact.bucket(32u) == 48u,
          "bucket() still pads a plain step: rows 0, 1, 20, 24, 28 and 32 take buckets 0, 1, 24, 24, 48 and 48");
    check(exact.bucket(33u) == 48u && exact.bucket(48u) == 48u && exact.bucket(49u) == 49u,
          "above the exact widths the list pads as before: rows 33, 48 and 49 take buckets 48, 48 and none");
    check(exact.largest() == 48u, "the largest bucket is the list's when it is above the exact widths");

    banz::BucketProvider wide;
    check(banz::BucketProvider::over(list, wide, &err, 64u) && wide.bucket(60u) == 60u && wide.largest() == 64u,
          "exact widths above the list: the largest width is 64 (" + err + ")");

    banz::BucketProvider padded;
    check(banz::BucketProvider::over(list, padded, &err) && padded.bucket(20u) == 24u && padded.bucket(28u) == 48u,
          "a list made without exact widths pads 20 rows to 24 and 28 rows to 48");
    const banz::BucketProvider standard;
    check(standard.bucket(20u) == 24u && standard.bucket(28u) == 32u && banz::padded_row_bucket(20u) == 24u,
          "the default provider still pads 20 rows to 24 and 28 rows to 32");

    // step_bucket: the width a step is keyed by.
    check(exact.step_bucket(0u, true) == 0u && exact.step_bucket(20u, true) == 20u &&
              exact.step_bucket(28u, true) == 28u && exact.step_bucket(32u, true) == 32u,
          "a step with drafts keeps its own rows up to the exact widths: rows 0, 20, 28 and 32");
    check(exact.step_bucket(20u, false) == 24u && exact.step_bucket(28u, false) == 48u &&
              exact.step_bucket(33u, true) == 48u && exact.step_bucket(49u, true) == 49u,
          "a plain step, and a step with drafts above the exact widths, are padded to the list");
    check(wide.step_bucket(60u, true) == 60u && padded.step_bucket(20u, true) == 24u &&
              standard.step_bucket(20u, true) == 24u && standard.step_bucket(28u, true) == 32u,
          "a list or the default provider made without exact widths pads a step with drafts too");
}

// ---- Install ----

void check_install_refusals() {
    const std::string fam   = kFamily;
    FakePart*         moe   = add_fake(fam, "fake_experts");
    FakePart*         other = add_fake(fam, "fake_other");
    FakePart*         tp4   = add_fake(fam, "fake_tp4_only",
                                       core::PartBounds{0u, 1u, {{core::LayoutKind::kTensor, 4u}}, true});
    std::string       err;
    const auto        refused = [&](const core::PartsSelection& s, const std::string& what,
                                    const std::vector<std::string>& named) {
        err.clear();
        bool ok = core::InstalledParts::make(s, 0u, &err) == nullptr;
        for (const std::string& n : named) ok = ok && has(err, n);
        check(ok, what + " (" + err + ")");
    };
    refused(selection(kEp4, {{"fake_missing", registered(fam, "fake_missing"), expert_claim()}}),
            "a part that is not registered stops the install with its name", {"fake_missing", "not registered"});
    refused(selection(kEp4, {{"fake_experts", moe, expert_claim()}, {"fake_experts", moe, expert_claim(5, 6)}}),
            "a part selected twice stops the install with its name", {"fake_experts", "twice"});
    refused(selection(kEp4, {{"fake_alias", moe, expert_claim()}}),
            "a part registered under another name stops the install", {"fake_alias", "fake_experts"});
    refused(selection(kEp4, {{"fake_experts", moe, expert_claim(0, 2)}, {"fake_other", other, expert_claim(1, 3)}}),
            "two parts claiming one record stop the install naming both", {"fake_experts", "fake_other"});
    refused(selection(kEp4, {{"fake_tp4_only", tp4, expert_claim()}}),
            "a part that does not serve the layout stops the install", {"fake_tp4_only", "EP4"});
    refused(selection(kEp4, {{"fake_experts", moe, core::PartClaim{}}}),
            "a part that claims nothing stops the install", {"fake_experts"});
    refused(selection({core::LayoutKind::kExpert, 1u}, {{"fake_experts", moe, expert_claim()}}),
            "a layout make_layout refuses stops the install", {"EP"});
}

// Synthetic records of `layers` layers: a norm, the six MoE records (the up and down projections in two tiles each)
// and an output record a layer.
std::vector<banz::OpDispatchRecord> synthetic_plan(int32_t layers) {
    std::vector<banz::OpDispatchRecord> plan;
    for (int32_t l = 0; l < layers; ++l) {
        for (const char* n : {"norm", "dsv4_moe_gate", "moe_route", "moe_slots", "dsv4_moe_up/t0", "dsv4_moe_up/t1",
                              "moe_act", "dsv4_moe_down/t0", "dsv4_moe_down/t1", "out"}) {
            banz::OpDispatchRecord r;
            r.dispatch_idx = static_cast<uint32_t>(plan.size());
            r.layer_idx    = l;
            r.op_name      = n;
            plan.push_back(r);
        }
    }
    return plan;
}

// Every expansion of `hooks` over `plan`: chain ops a record, from a fresh chain each record.
std::vector<size_t> expansions(const banz::StepOpHooks& hooks, const std::vector<banz::OpDispatchRecord>& plan,
                               std::string& err) {
    std::vector<size_t> added;
    for (const auto& rec : plan) {
        if (!hooks.expand_pred || !hooks.expand_pred(rec)) {
            added.push_back(0u);
            continue;
        }
        std::vector<ge::MmeDescriptorTemplate> tmpls;
        std::vector<ge::ChainOpSpec>           ops;
        uint64_t                               sig  = 0u;
        uint8_t                                last = 0xFFu;
        if (!hooks.expand_fn(rec, 0xFFu, tmpls, ops, sig, last, &err)) return {};
        added.push_back(ops.size() + 100u);  // 100: claimed, plus what it added
    }
    return added;
}

// What expansions() gives over synthetic_plan(3) with the expert range of layers 0 and 1 claimed: per layer norm,
// gate, route and slots unclaimed; up/t0 heads the run (3 ops); up/t1, act and the two down tiles add none.
std::vector<size_t> expected_expansions() {
    const std::vector<size_t> claimed_layer = {0u, 0u, 0u, 0u, 103u, 100u, 100u, 100u, 100u, 0u};
    std::vector<size_t>       want(claimed_layer.begin(), claimed_layer.end());
    want.insert(want.end(), claimed_layer.begin(), claimed_layer.end());
    want.resize(want.size() + claimed_layer.size(), 0u);  // layer 2 is not claimed
    return want;
}

void check_layouts_and_compose() {
    FakePart* part = add_fake("compose_family", "fake_compose");
    const std::vector<banz::OpDispatchRecord> plan = synthetic_plan(3);
    const std::vector<size_t>                 want = expected_expansions();
    for (const core::LayoutKey key : core::required_layouts()) {
        const std::string name = core::layout_name(key);
        for (uint32_t rank = 0u; rank < key.world; ++rank) {
            std::string err;
            core::PartsSelection s = selection(key, {{"fake_compose", part, expert_claim(0, 2)}});
            s.family               = "compose_family";
            const auto installed   = core::InstalledParts::make(s, rank, &err);
            check(installed != nullptr, name + " rank " + std::to_string(rank) + " installs: " + err);
            if (installed == nullptr) continue;
            core::StepShape shape;
            shape.rows   = 8u;
            shape.layout = installed->layout();
            banz::StepOpHooks hooks;
            check(installed->compose(shape, plan, banz::StepOpHooks{}, hooks, &err), name + " composes: " + err);
            const std::vector<size_t> got = expansions(hooks, plan, err);
            check(got == want, name + " rank " + std::to_string(rank) + ": a run's ops at its head, layer 2 untouched");
            check(part->last_shape.layout.world == key.world && part->last_shape.layout.rank == rank &&
                      part->last_shape.layer == 1,
                  name + " rank " + std::to_string(rank) + ": the part sees its layout and the run's layer");
        }
    }
}

// A part may claim the whole step: one run from the plan's first record (layer -1 in its shape), every record held.
// It shares the step with no other part, and only such a part may set the chain's build options.
void check_whole_step() {
    FakePart*       whole = add_fake("whole_family", "fake_whole");
    FakePart*       moe   = add_fake("whole_family", "fake_whole_experts");
    core::PartClaim all;
    all.whole_step         = true;
    whole->options         = true;
    core::PartsSelection s = selection({core::LayoutKind::kTensor, 1u}, {{"fake_whole", whole, all}});
    s.family               = "whole_family";
    std::string err;
    const auto  installed = core::InstalledParts::make(s, 0u, &err);
    check(installed != nullptr, "a whole step claim installs: " + err);
    if (installed == nullptr) return;
    const std::vector<banz::OpDispatchRecord> plan = synthetic_plan(2);
    banz::StepOpHooks                         hooks;
    check(installed->compose(core::StepShape{}, plan, banz::StepOpHooks{}, hooks, &err),
          "a whole step composes: " + err);
    std::vector<size_t> want(plan.size(), 100u);
    want[0] = 103u;
    check(expansions(hooks, plan, err) == want && whole->last_shape.layer == -1,
          "the whole step is one run with its ops at the plan's first record");
    ge::ChainBuildOptions opts{};
    check(hooks.chain_options_fn && hooks.chain_options_fn(plan[0], opts) && opts.enable_qman_compaction,
          "the chain at a whole step part's record takes the part's build options");
    s.parts.push_back({"fake_whole_experts", moe, expert_claim()});
    err.clear();
    check(core::InstalledParts::make(s, 0u, &err) == nullptr && has(err, "fake_whole") && has(err, "whole step"),
          "a whole step part shares the step with no other part (" + err + ")");
    moe->options = true;
    s.parts      = {{"fake_whole_experts", moe, expert_claim()}};
    err.clear();
    check(core::InstalledParts::make(s, 0u, &err) == nullptr && has(err, "fake_whole_experts") &&
              has(err, "build options"),
          "only a whole step part may set the chain's build options (" + err + ")");
    moe->options = false;
}

void check_compose_refusal() {
    FakePart* part = add_fake("refuse_family", "fake_refuser");
    part->refusal  = "planted refusal";
    core::PartsSelection s = selection(kEp4, {{"fake_refuser", part, expert_claim(0, 2)}});
    s.family               = "refuse_family";
    std::string err;
    const auto  installed  = core::InstalledParts::make(s, 0u, &err);
    check(installed != nullptr, "a refusing part installs: " + err);
    if (installed == nullptr) return;
    const uint64_t    before = banz::fallback_count();
    banz::StepOpHooks hooks;
    check(installed->compose(core::StepShape{}, synthetic_plan(2), banz::StepOpHooks{}, hooks, &err) &&
              !hooks.expand_pred,
          "a part that refuses every run leaves the hooks as they were: " + err);
    check(banz::fallback_count() - before == 2u, "each refused run counts one fallback (2 runs)");
    s.parts[0].claim.layer_begin = 7;
    s.parts[0].claim.layer_end   = 9;
    part->refusal.clear();
    const auto absent = core::InstalledParts::make(s, 0u, &err);
    err.clear();
    check(absent != nullptr && !absent->compose(core::StepShape{}, synthetic_plan(2), {}, hooks, &err) &&
              has(err, "fake_refuser"),
          "a part that claims no record of the plan ends the step with its name (" + err + ")");
}

// ---- The step on the CPU recording port ----

// The MoE records of layers 0 and 1 of the 1214 (the 2 layer synthetic graph), planned at `rows` rows on `rank` of 4.
bool moe_two_layers(const std::string& repo, dw::RankDriver& d, uint32_t rows, std::string& err, uint32_t rank = 0u,
                    bool prepared = true) {
    banz::testing::StepWindow w;
    w.op_names    = kMoeOps;
    w.rows        = rows;
    w.rank        = rank;
    w.prepared    = prepared;
    w.step_inputs = {"L0.ffn_in", "L0.ffn_in_q8", "L1.ffn_in", "L1.ffn_in_q8"};
    return banz::testing::plan_step_window(repo, w, d, err);
}

// A record of the expert range of layers 0 and 1.
bool in_expert_range(const banz::OpDispatchRecord& rec) {
    const std::string base = rec.op_name.substr(0u, rec.op_name.find('/'));
    return rec.layer_idx >= 0 && rec.layer_idx < 2 &&
           std::find(kExpertRange.begin(), kExpertRange.end(), base) != kExpertRange.end();
}

// The hand written hook the fake part replaces: the expert range of each layer as the part's ops at its first record.
void hand_hooks(banz::StepOpHooks& hooks) {
    const auto done   = std::make_shared<std::set<int32_t>>();
    hooks.expand_pred = in_expert_range;
    hooks.expand_fn   = [done](const banz::OpDispatchRecord& rec, uint8_t prev_group,
                             std::vector<ge::MmeDescriptorTemplate>&, std::vector<ge::ChainOpSpec>& out, uint64_t&,
                             uint8_t& last, std::string*) {
        last = prev_group;
        if (!done->insert(rec.layer_idx).second) return true;
        const std::vector<ge::ChainOpSpec> ops = fake_expert_ops(rec.layer_idx);
        out.insert(out.end(), ops.begin(), ops.end());
        last = ops.back().engine_group;
        return true;
    };
}

struct StepRun {
    bool        ok = false;
    std::string error;
    std::string bytes;
    uint64_t    fallbacks = 0u;
    size_t      ops       = 0u;  // the ops the executor ran (last_step_ops)
    size_t      plan_ops  = 0u;
};

// One step of the 2 layer MoE window on `rank` of 4 on a recording port (chain sync unless `chain_sync` is false);
// `setup` installs parts or hand hooks.
StepRun run_step(const std::string& repo, const std::function<bool(dw::RankDriver&, banz::LiveStepBuffers&)>& setup,
                 bool chain_sync = true, uint32_t rank = 0u) {
    StepRun        r;
    dw::RankDriver d;
    if (!moe_two_layers(repo, d, 4u, r.error, rank)) return r;
    banz::testing::RecordingPort port;
    port.chain_sync = chain_sync;
    d.executor().set_launch_port(&port);
    d.executor().set_chained_launches(true);
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    if (!setup(d, b)) {
        r.error = "setup refused";
        return r;
    }
    const uint64_t            before = banz::fallback_count();
    const banz::StepExecTrace t      = d.executor().execute_live_step(d.request(), b);
    r.fallbacks                      = banz::fallback_count() - before;
    r.ok                             = t.ok;
    r.error                          = t.errors.empty() ? std::string() : t.errors.front();
    r.bytes                          = port.log.bytes();
    r.ops                            = d.executor().last_step_ops();
    r.plan_ops                       = d.executor().last_step_plan_ops();
    d.executor().set_launch_port(nullptr);
    return r;
}

bool install(dw::RankDriver& d, core::ChainPart* part, const std::string& name) {
    std::string err;
    const bool  ok = d.executor().install_parts(selection(kEp4, {{name, part, expert_claim()}}), &err);
    if (!ok) std::fprintf(stderr, "install: %s\n", err.c_str());
    return ok;
}

void check_step_traces(const std::string& repo) {
    FakePart* part = add_fake(kFamily, "fake_step_experts");
    const StepRun off  = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&) { return true; });
    const StepRun hand = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers& b) {
        hand_hooks(b.op_hooks);
        return true;
    });
    const StepRun on   = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
        return install(d, part, "fake_step_experts");
    });
    check(off.ok && hand.ok && on.ok, "the three steps run: " + off.error + hand.error + on.error);
    check(!on.bytes.empty() && on.bytes == hand.bytes, "parts on give the hand hook's port bytes");
    check(on.bytes != off.bytes, "the part's ops are in the step (parts on differ from parts off)");
    check(on.fallbacks == 0u && hand.fallbacks == 0u, "a part that runs counts no fallback");

    part->refusal           = "planted refusal";
    const StepRun refused   = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
        return install(d, part, "fake_step_experts");
    });
    part->refusal.clear();
    check(refused.ok && refused.bytes == off.bytes, "a refusing part gives the bytes of parts off");
    check(refused.fallbacks == off.fallbacks + 2u, "each refused run counts one fallback (layers 0 and 1)");

    const StepRun empty = run_step(repo, [](dw::RankDriver& d, banz::LiveStepBuffers&) {
        std::string err;
        return d.executor().install_parts(selection(kEp4, {}), &err);
    });
    check(empty.ok && empty.bytes == off.bytes && empty.fallbacks == off.fallbacks,
          "an empty selection gives the bytes of parts off");

    part->fail_build     = true;
    const StepRun broken = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
        return install(d, part, "fake_step_experts");
    });
    part->fail_build = false;
    check(!broken.ok && has(broken.error, "fake_step_experts") && has(broken.error, "planted build failure"),
          "a failing build ends the step naming the part (" + broken.error + ")");

    const StepRun twice = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
        hand_hooks(b.op_hooks);
        return install(d, part, "fake_step_experts");
    });
    check(!twice.ok && has(twice.error, "fake_step_experts") && has(twice.error, "hand hook"),
          "a record a hand hook also claims ends the step naming the part (" + twice.error + ")");
}

// The rows (StepShape::rows) a part is handed for a 4 row step through the list {1, 8, 24, 48} with exact widths to 32,
// the step asking `draft_k` drafts; 0 with `err` set when the step does not run.
uint32_t rows_handed(const std::string& repo, const std::string& name, uint32_t draft_k, std::string& err) {
    FakePart*      part = add_fake(kFamily, name);
    dw::RankDriver d;
    if (!moe_two_layers(repo, d, 4u, err)) return 0u;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    d.executor().set_chained_launches(true);
    banz::BucketProvider        list;
    const std::vector<uint32_t> plan = {1u, 8u, 24u, 48u};
    if (!banz::BucketProvider::over(plan, list, &err, 32u)) return 0u;
    d.executor().set_bucket_provider(list);
    if (!install(d, part, name)) {
        err = "install refused";
        return 0u;
    }
    banz::LiveStepBuffers b   = d.buffers(kArenaVa);
    banz::StepRequest     req = d.request();
    req.num_draft_k           = draft_k;
    const banz::StepExecTrace t = d.executor().execute_live_step(req, b);
    d.executor().set_launch_port(nullptr);
    if (!t.ok) {
        err = t.errors.empty() ? std::string("step failed") : t.errors.front();
        return 0u;
    }
    return part->last_shape.rows;
}

// The exact widths are for the steps that draft (the rule of the Qwen4 request gate): a plain step reaches the part
// padded to the bucket, as every step did, a step with drafts keeps its own rows.
void check_exact_widths_are_for_drafts(const std::string& repo) {
    std::string err;
    const uint32_t plain = rows_handed(repo, "fake_width_plain", 0u, err);
    check(plain == 8u, "a plain 4 row step is handed the bucket 8, not 4 rows (" + std::to_string(plain) + " " + err + ")");
    err.clear();
    const uint32_t drafting = rows_handed(repo, "fake_width_drafting", 3u, err);
    check(drafting == 4u,
          "a 4 row step with 3 drafts keeps its 4 rows (" + std::to_string(drafting) + " " + err + ")");
}

// The executor's own install checks: the layout spans the executor's cards, and its launches can chain.
void check_executor_install(const std::string& repo) {
    FakePart*      part = add_fake(kFamily, "fake_exec_install");
    dw::RankDriver d;
    dw::RankDriver staged;
    std::string    err;
    if (!moe_two_layers(repo, d, 4u, err) || !moe_two_layers(repo, staged, 4u, err, 0u, false)) {
        check(false, "the install checks' plans: " + err);
        return;
    }
    err.clear();
    const core::LayoutKey tp8{core::LayoutKind::kTensor, 8u};
    check(!d.executor().install_parts(selection(tp8, {{"fake_exec_install", part, expert_claim()}}), &err) &&
              has(err, "TP8") && has(err, "4 cards"),
          "a layout of another card count stops the install naming both (" + err + ")");
    err.clear();
    check(!staged.executor().install_parts(selection(kEp4, {{"fake_exec_install", part, expert_claim()}}), &err) &&
              has(err, "fake_exec_install") && has(err, "prepared launches"),
          "an executor that cannot chain stops the install naming the part (" + err + ")");
}

// A step that runs without chains while a part holds records stops naming the part, never skipping it.
void check_chains_off(const std::string& repo) {
    FakePart*     part = add_fake(kFamily, "fake_unchained");
    const StepRun r    = run_step(
        repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) { return install(d, part, "fake_unchained"); }, false);
    check(!r.ok && has(r.error, "fake_unchained") && has(r.error, "chain sync"),
          "a step without chains stops naming the part and why (" + r.error + ")");
    check(part->builds == 0, "the part's records never run on the general path");
}

// One rank's executor on its own recording port with the shared part installed.
struct RankSeat {
    banz::testing::RecordingPort port;
    dw::RankDriver               d;
    banz::LiveStepBuffers        b;
    bool                         ok = true;
};

bool seat_up(const std::string& repo, RankSeat& s, uint32_t rank, core::ChainPart* part, std::string& err) {
    if (!moe_two_layers(repo, s.d, 4u, err, rank)) return false;
    s.port.chain_sync = true;
    s.d.executor().set_launch_port(&s.port);
    s.d.executor().set_chained_launches(true);
    s.b = s.d.buffers(kArenaVa);
    return install(s.d, part, "fake_shared_experts");
}

// Two ranks step at once over one registered part: its builds never overlap.
void check_shared_part_ranks(const std::string& repo) {
    FakePart* part = add_fake(kFamily, "fake_shared_experts");
    part->build_wait_ms = 200;
    std::vector<std::unique_ptr<RankSeat>> seats;
    std::string                            err;
    for (uint32_t rank = 0u; rank < 2u; ++rank) {
        seats.push_back(std::make_unique<RankSeat>());
        if (!seat_up(repo, *seats.back(), rank, part, err)) {
            check(false, "rank " + std::to_string(rank) + " set up: " + err);
            return;
        }
    }
    std::vector<std::thread> threads;
    for (auto& s : seats) {
        threads.emplace_back([&s]() {
            for (int i = 0; i < 6 && s->ok; ++i) s->ok = s->d.executor().execute_live_step(s->d.request(), s->b).ok;
        });
    }
    for (auto& t : threads) t.join();
    check(seats[0]->ok && seats[1]->ok, "two ranks step over one shared part");
    // Each rank builds each layer's run at least once (later steps may launch the chain it keeps).
    check(part->builds >= 4 && !part->overlapped,
          "the shared part builds one rank at a time (builds " + std::to_string(part->builds.load()) + ")");
}

// A whole step part on the 2 layer window: the step is its ops, and its build options reach prepare_chain.
void check_whole_step_options(const std::string& repo) {
    FakePart*  part = add_fake(kFamily, "fake_whole_step");
    const auto with = [&](bool options) {
        part->options = options;
        return run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
            core::PartClaim all;
            all.whole_step = true;
            std::string err;
            const bool  ok = d.executor().install_parts(selection(kEp4, {{"fake_whole_step", part, all}}), &err);
            if (!ok) std::fprintf(stderr, "install: %s\n", err.c_str());
            return ok;
        });
    };
    const StepRun plain = with(false);
    const StepRun set   = with(true);
    part->options       = false;
    check(plain.ok && set.ok, "a whole step part runs the step: " + plain.error + set.error);
    check(set.bytes != plain.bytes && set.bytes.size() == plain.bytes.size(),
          "the part's build options reach prepare_chain (the same ops, other options)");
}

size_t prepares(const banz::testing::RecordingPort& port) {
    const auto names = port.log.names();
    return static_cast<size_t>(std::count(names.begin(), names.end(), std::string("prepare_chain")));
}

// With no bind key a kept chain is reused while its segment signature holds: the signature covers what the part
// built, so a part that builds other ops gets a new chain.
void check_part_content_signature(const std::string& repo) {
    FakePart* part = add_fake(kFamily, "fake_shared_experts_sig");
    RankSeat  s;
    std::string err;
    if (!moe_two_layers(repo, s.d, 4u, err)) {
        check(false, "the signature check's plan: " + err);
        return;
    }
    s.port.chain_sync = true;
    s.d.executor().set_launch_port(&s.port);
    s.d.executor().set_chained_launches(true);
    s.b              = s.d.buffers(kArenaVa);
    s.b.tpc_bind_key = 0u;
    check(install(s.d, part, "fake_shared_experts_sig"), "the signature check installs its part");
    part->kernel_va   = 0x0000001900000000ull;
    const bool first  = s.d.executor().execute_live_step(s.d.request(), s.b).ok;
    const size_t once = prepares(s.port);
    part->kernel_va   = 0x0000001900010000ull;
    const bool second = s.d.executor().execute_live_step(s.d.request(), s.b).ok;
    check(first && second, "two steps over the part run");
    check(prepares(s.port) > once, "a part that builds another kernel gets a new chain, not the kept one");
}

// The wait a record's op takes after the op before it (0xFF: it opens the chain).
ge::ChainBarrierMode wait_after(uint8_t prev_group) {
    if (prev_group == ge::kScalGroupMme) return ge::ChainBarrierMode::kWaitMme;
    if (prev_group == ge::kScalGroupTpc) return ge::ChainBarrierMode::kWaitTpc;
    return prev_group == 0xFFu ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitAll;
}

// A moe_act record adds no op: the op of the up record before it stands for both.
bool absorbed(const banz::OpDispatchRecord& rec) {
    return rec.op_name.rfind("moe_act", 0u) == 0u;
}

// One op for one record, its start engine marking the record.
ge::ChainOpSpec record_op(const banz::OpDispatchRecord& rec, ge::ChainBarrierMode wait) {
    ge::ChainOpSpec op;
    op.engine_group     = ge::kScalGroupTpc;
    op.wait_before      = wait;
    op.signal_after     = true;
    op.flags            = ge::kChainOpExplicitTpcStart;
    op.tpc_start_engine = static_cast<uint8_t>(rec.dispatch_idx & 0x3Fu);
    return op;
}

// A per record part over the expert range: one op a record, waiting on the op before it; none at moe_act.
class RecordPart final : public core::ChainPart {
public:
    explicit RecordPart(std::string name) : name_(std::move(name)) {}
    std::string_view name() const override { return name_; }
    core::PartBounds bounds() const override { return {}; }
    core::Refusal    refuse(const core::StepShape&) const override { return {}; }
    bool build(const core::StepShape& shape, std::vector<ge::ChainOpSpec>& out, std::string* err) override {
        if (shape.record == nullptr) {
            if (err != nullptr) *err = "no record in the shape";
            return false;
        }
        layers_ok = layers_ok && shape.layer == shape.record->layer_idx;
        if (absorbed(*shape.record)) return true;
        out.push_back(record_op(*shape.record, ignore_prev ? ge::ChainBarrierMode::kWaitAll
                                                           : wait_after(shape.prev_group)));
        return true;
    }

    bool ignore_prev = false;  // planted fault: the op waits on all engines whatever ran before it
    bool layers_ok   = true;   // every build saw its record's layer

private:
    std::string name_;
};

// The hand hook a RecordPart replaces, over the expert range records `pick` accepts.
void record_hand_hooks(banz::StepOpHooks& hooks, const std::function<bool(const banz::OpDispatchRecord&)>& pick) {
    hooks.expand_pred = [pick](const banz::OpDispatchRecord& rec) { return in_expert_range(rec) && pick(rec); };
    hooks.expand_fn   = [](const banz::OpDispatchRecord& rec, uint8_t prev_group, std::vector<ge::MmeDescriptorTemplate>&,
                         std::vector<ge::ChainOpSpec>& out, uint64_t&, uint8_t& last, std::string*) {
        last = prev_group;
        if (absorbed(rec)) return true;
        out.push_back(record_op(rec, wait_after(prev_group)));
        last = ge::kScalGroupTpc;
        return true;
    };
}

core::PartClaim record_claim(std::function<bool(const banz::OpDispatchRecord&)> select) {
    core::PartClaim c = expert_claim();
    c.per_record      = true;
    c.select          = std::move(select);
    return c;
}

bool install_claim(dw::RankDriver& d, core::ChainPart* part, const core::PartClaim& claim) {
    std::string err;
    const bool  ok = d.executor().install_parts(selection(kEp4, {{std::string(part->name()), part, claim}}), &err);
    if (!ok) std::fprintf(stderr, "install: %s\n", err.c_str());
    return ok;
}

// A per record claim: each record its own run with the record and the group before it in its shape, a record may
// add no op, and `select` narrows the claim. On every rank of 4 the part gives its hand hook's port bytes, and a part
// whose waits ignore the op before them is seen.
void check_per_record_parts(const std::string& repo) {
    auto  owned = std::make_unique<RecordPart>("fake_record_part");
    auto* part  = owned.get();
    core::register_part(kFamily, std::move(owned));
    using Pick        = std::function<bool(const banz::OpDispatchRecord&)>;
    const Pick any    = [](const banz::OpDispatchRecord&) { return true; };
    const Pick layer1 = [](const banz::OpDispatchRecord& rec) { return rec.layer_idx == 1; };
    StepRun    hand0;
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        for (const Pick& pick : {any, layer1}) {
            const StepRun hand = run_step(repo, [&](dw::RankDriver&, banz::LiveStepBuffers& b) {
                record_hand_hooks(b.op_hooks, pick);
                return true;
            }, true, rank);
            const StepRun on   = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
                return install_claim(d, part, record_claim(pick));
            }, true, rank);
            check(hand.ok && on.ok, "per record steps run on rank " + std::to_string(rank) + ": " + hand.error + on.error);
            check(!on.bytes.empty() && on.bytes == hand.bytes,
                  "rank " + std::to_string(rank) + ": a per record part gives its hand hook's port bytes");
            if (rank == 0u && hand0.bytes.empty()) hand0 = hand;
        }
    }
    check(part->layers_ok, "a per record build sees its record's layer");
    part->ignore_prev   = true;
    const StepRun wrong = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers&) {
        return install_claim(d, part, record_claim(any));
    });
    part->ignore_prev = false;
    check(wrong.ok && wrong.bytes != hand0.bytes, "a part whose waits ignore the op before them changes the bytes");
    core::PartClaim whole = record_claim(any);
    whole.whole_step      = true;
    dw::RankDriver d;
    std::string    err;
    check(moe_two_layers(repo, d, 4u, err) &&
              !d.executor().install_parts(selection(kEp4, {{"fake_record_part", part, whole}}), &err) &&
              has(err, "fake_record_part") && has(err, "whole step"),
          "a whole step claim with a record selection is refused naming the part (" + err + ")");
}

}  // namespace

// StepOpHooks::op_range_begin/end (the prompt ladder's cut, banz/core/prompt_pass.hpp, and the layer major slices): a
// step of ops [0, cut) gives the port bytes of the same step whose hooks skip every op from the cut on, with chains
// and without, with parts installed too; range end 0 is the whole step.
void check_op_range(const std::string& repo) {
    const auto cut_of = [](dw::RankDriver& d) { return banz::core::ladder_cut_op(d.trace().ops, 1u); };
    const auto ranged = [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
        b.op_hooks.op_range_end = cut_of(d);
        return b.op_hooks.op_range_end > 0u;
    };
    const auto skipped = [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
        const size_t cut = cut_of(d);
        b.op_hooks.skip  = [cut](const banz::OpDispatchRecord& rec) { return rec.dispatch_idx >= cut; };
        return cut > 0u;
    };
    const StepRun whole = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers& b) {
        b.op_hooks.op_range_end = 0u;
        return true;
    });
    const StepRun off = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&) { return true; });
    check(whole.ok && whole.bytes == off.bytes, "range end 0 runs the whole step");
    for (const bool chain : {true, false}) {
        const StepRun r = run_step(repo, ranged, chain);
        const StepRun s = run_step(repo, skipped, chain);
        check(r.ok && s.ok, "the cut steps run: " + r.error + s.error);
        check(!r.bytes.empty() && r.bytes == s.bytes, "ops [0, cut) give the bytes of skipping the rest");
        const StepRun o = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&) { return true; }, chain);
        check(r.bytes != o.bytes, "the cut step leaves out layer 1");
    }
    FakePart*  part     = add_fake(kFamily, "fake_range_experts");
    const auto layer0   = [&](dw::RankDriver& d) {  // a part wholly below the cut (layer 0's experts)
        std::string err;
        return d.executor().install_parts(selection(kEp4, {{"fake_range_experts", part, expert_claim(0, 1)}}), &err);
    };
    const StepRun pr = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) { return layer0(d) && ranged(d, b); });
    const StepRun ps = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) { return layer0(d) && skipped(d, b); });
    check(pr.ok && ps.ok && pr.bytes == ps.bytes, "the range holds with parts installed: " + pr.error + ps.error);
}

// The layer a ranged step stops before (the ladder's first upper layer) and the parts: a part whose layers reach both
// sides of it (or the whole step) is refused at install, and the cut is refused while such a part is installed, each
// naming the part and the layer; a part wholly on one side installs.
void check_cut_layer_refusal(const std::string& repo) {
    FakePart*      part = add_fake(kFamily, "fake_cut_span");
    dw::RankDriver d;
    std::string    err;
    if (!moe_two_layers(repo, d, 4u, err)) {
        check(false, "the cut layer checks' plan: " + err);
        return;
    }
    const auto install_claim = [&](core::PartClaim c) {
        err.clear();
        return d.executor().install_parts(selection(kEp4, {{"fake_cut_span", part, std::move(c)}}), &err);
    };
    check(install_claim(expert_claim(0, 2)), "a part across layer 1 installs while no cut is set (" + err + ")");
    err.clear();
    check(!d.executor().set_op_cut_layer(1u, &err) && has(err, "fake_cut_span") && has(err, "layer 1"),
          "the cut is refused while a part spans it, naming both (" + err + ")");
    check(d.executor().install_parts(selection(kEp4, {}), &err), "the parts come out");
    err.clear();
    check(d.executor().set_op_cut_layer(1u, &err), "the cut is set with no part (" + err + ")");
    check(!install_claim(expert_claim(0, 2)) && has(err, "fake_cut_span") && has(err, "layer 1"),
          "a part across the cut is refused at install, naming both (" + err + ")");
    core::PartClaim whole = expert_claim(0, 1);
    whole.whole_step      = true;
    check(!install_claim(whole) && has(err, "fake_cut_span"), "a whole step part is refused under a cut (" + err + ")");
    check(install_claim(expert_claim(0, 1)) && install_claim(expert_claim(1, 2)),
          "a part wholly below or wholly from the cut installs (" + err + ")");
    check(d.executor().install_parts(selection(kEp4, {}), &err) && d.executor().set_op_cut_layer(0u, &err) &&
              install_claim(expert_claim(0, 2)),
          "cut 0 takes the cut away (" + err + ")");
    // BANZ_CORE_LADDER_LAYERS cuts one plan at several layers: every cut set is held until cut 0
    err.clear();
    check(d.executor().install_parts(selection(kEp4, {}), &err) && d.executor().set_op_cut_layer(1u, &err) &&
              d.executor().set_op_cut_layer(5u, &err),
          "two cuts are set with no part (" + err + ")");
    check(!install_claim(expert_claim(0, 2)) && has(err, "layer 1") && has(err, "cuts held at layers 1, 5"),
          "a part across the first of two cuts is refused at install, naming every cut held (" + err + ")");
    check(d.executor().set_op_cut_layer(0u, &err) && install_claim(expert_claim(0, 2)),
          "cut 0 takes every cut away (" + err + ")");
}

// The ladder's range through the driver, as the DeepSeek launch takes it: the range is set on the driver, and the step
// buffers are taken again inside the launch (execute_on calls step_buffers, which gives a fresh step's hooks). On
// every rank of 4 the step must launch the bytes of the range set on the buffers directly, the executor must say it
// ran the ops below the cut, and range 0 must give the whole step back.
void check_driver_keeps_range(const std::string& repo) {
    const auto cut_of = [](dw::RankDriver& d) { return banz::core::ladder_cut_op(d.trace().ops, 1u); };
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        size_t        cut = 0u;
        const StepRun direct = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            b.op_hooks.op_range_end = cut_of(d);
            return b.op_hooks.op_range_end > 0u;
        }, true, rank);
        const StepRun kept = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            cut = cut_of(d);
            d.set_step_op_range_end(cut);
            b = d.step_buffers(kArenaVa);  // once in the launch, once more in execute_on
            b = d.step_buffers(kArenaVa);
            return cut > 0u;
        }, true, rank);
        const StepRun whole = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            d.set_step_op_range_end(cut_of(d));
            d.set_step_op_range_end(0u);
            b = d.step_buffers(kArenaVa);
            return true;
        }, true, rank);
        const StepRun off = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&) { return true; }, true, rank);
        const StepRun count = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            d.set_step_op_range_end(cut_of(d));
            b = d.step_buffers(kArenaVa);
            return true;
        }, true, rank);
        const std::string r = " (rank " + std::to_string(rank) + ")";
        check(direct.ok && kept.ok && !kept.bytes.empty() && kept.bytes == direct.bytes,
              "a range set on the driver survives the launch taking the buffers again" + r + kept.error);
        check(kept.bytes != off.bytes, "the driver range leaves the upper layer out" + r);
        check(whole.ok && whole.bytes == off.bytes, "driver range 0 runs the whole step" + r);
        check(count.ok && count.ops == cut && count.plan_ops > cut,
              "the executor says it ran the ops below the cut" + r);
    }
}

// A launch in two legs (BANZ_CORE_LADDER_ROWS): the driver's leg start holds as its range end does. The leg from the
// cut on gives the bytes of skipping every op below it, the two legs one after the other launch every op of the whole
// step once, and leg start 0 gives the whole step back.
void check_driver_leg(const std::string& repo) {
    const auto cut_of = [](dw::RankDriver& d) { return banz::core::ladder_cut_op(d.trace().ops, 1u); };
    const auto leg    = [&](bool upper, bool reset) {
        return [&cut_of, upper, reset](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            const size_t cut = cut_of(d);
            d.set_step_op_range_end(upper ? 0u : cut);
            d.set_step_leg(upper ? cut : 0u, !upper);
            if (reset) d.set_step_op_range_end(0u), d.set_step_leg(0u, false);
            b = d.step_buffers(kArenaVa);
            return cut > 0u && d.step_goes_on() == (!upper && !reset);
        };
    };
    for (const bool chain : {true, false}) {
        const StepRun whole = run_step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&) { return true; }, chain);
        const StepRun low = run_step(repo, leg(false, false), chain), up = run_step(repo, leg(true, false), chain);
        const StepRun back    = run_step(repo, leg(true, true), chain);
        const StepRun skipped = run_step(repo, [&](dw::RankDriver& d, banz::LiveStepBuffers& b) {
            const size_t cut = cut_of(d);
            b.op_hooks.skip  = [cut](const banz::OpDispatchRecord& rec) { return rec.dispatch_idx < cut; };
            return cut > 0u;
        }, chain);
        check(low.ok && up.ok && skipped.ok && !up.bytes.empty() && up.bytes == skipped.bytes,
              "the leg from the cut on gives the bytes of skipping the ops below it: " + up.error + skipped.error);
        check(low.ops + up.ops == whole.ops && low.ops > 0u && up.ops > 0u && up.plan_ops == whole.plan_ops,
              "the two legs run every op of the step once");
        check(back.ok && back.bytes == whole.bytes, "leg start 0 gives the whole step back: " + back.error);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_step_parts_hooks REPO_ROOT\n");
        return 2;
    }
    check_default_buckets();
    check_plan_buckets();
    check_buckets_owned();
    check_exact_widths();
    check_install_refusals();
    check_layouts_and_compose();
    check_compose_refusal();
    check_whole_step();
    check_step_traces(argv[1]);
    check_exact_widths_are_for_drafts(argv[1]);
    check_executor_install(argv[1]);
    check_chains_off(argv[1]);
    check_shared_part_ranks(argv[1]);
    check_part_content_signature(argv[1]);
    check_whole_step_options(argv[1]);
    check_per_record_parts(argv[1]);
    check_op_range(argv[1]);
    check_cut_layer_refusal(argv[1]);
    check_driver_keeps_range(argv[1]);
    check_driver_leg(argv[1]);
    std::printf("test_step_parts_hooks: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
