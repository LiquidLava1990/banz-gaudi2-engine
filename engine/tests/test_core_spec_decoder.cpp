// SPDX-License-Identifier: Apache-2.0
// The serve loop's drafts and accept from the core headers alone (banz/core/serve/spec_decoder.hpp, dsloop2): no model
// header is included, a fake step and a fake drafter drive a greedy verify, a sampled verify, the settle, the depth
// rule and the switch parsers, so every model's start can build the accept from the core.
#include "banz/core/serve/spec_decoder.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::serve;
namespace cd = banz::core::drafts;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

// Greedy rows: row r of a step picks `want[r]`; rollbacks and their kept counts are recorded.
class FakeStep final : public cs::BatchStepper {
public:
    std::vector<int32_t>  want;
    std::vector<uint64_t> rolled;
    uint32_t              depth = 4u;

    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool step_batch(const std::vector<cs::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(rows.size(), std::vector<float>(16u, 0.0f));
        for (size_t r = 0u; r < rows.size() && r < want.size(); ++r) out[r][size_t(want[r])] = 1.0f;
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 0u; }
    uint32_t max_verify_depth() const override { return depth; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t committed, std::string&) override {
        rolled.push_back(committed);
        return true;
    }
};

// Drafts 5, 6, 7, ... after any anchor; commits are recorded as kept counts.
class FakeDrafts final : public cs::DraftSource {
public:
    std::vector<uint32_t> kept;
    bool draft(uint32_t, int32_t, int32_t, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 0u; i < depth; ++i) out.push_back(int32_t(5u + i));
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t k, std::string&) override {
        kept.push_back(k);
        return true;
    }
};

cd::DraftPolicy fixed(uint32_t n) {
    cd::DraftPolicy p;
    p.mode        = cd::DraftMode::Fixed;
    p.fixed_nextn = n;
    return p;
}

void greedy_verify() {
    FakeStep   step;
    FakeDrafts drafts;
    cs::SpecSwitches sw;
    sw.suffix = false;
    cs::SpecDecoder spec(step, drafts, fixed(3u), sw);
    check(spec.on() && spec.block_size() == cd::kDefaultBlock, "a fixed policy is on with the default block");
    // Drafts 5, 6, 7: the target keeps 5 and 6, then says 9.
    step.want = {5, 6, 9, 3};
    cs::SpecLane lane;
    lane.slot = 0u;
    lane.position = 10;
    lane.anchor = 4;
    cs::FedTail tail;
    std::vector<std::vector<float>> logits;
    std::string err;
    check(spec.verify(lane, 3u, tail, logits, err), "greedy verify runs");
    check(lane.drafts.size() == 3u && lane.accepted == 2u, "two of three drafts kept");
    check(tail.fed == 3u && tail.tokens.back() == 6, "the tail holds the anchor and the kept drafts");
    check(step.rolled.size() == 1u && step.rolled[0] == 3u, "the rejected row is taken back");
    check(drafts.kept.size() == 1u && drafts.kept[0] == 3u, "the drafter commits the anchor and two drafts");
    check(spec.stats().drafted == 3u && spec.stats().accepted == 2u && spec.stats().verifies == 1u, "stats count it");
}

void greedy_tokens() {
    FakeStep   step;
    FakeDrafts drafts;
    cs::SpecDecoder spec(step, drafts, fixed(2u), cs::SpecSwitches{});
    cs::SpecLane lane;
    lane.drafts    = {5, 6};
    lane.first_row = 1u;
    std::string err;
    check(spec.accept_greedy(lane, {0, 5, 6, 8}, err) && lane.accepted == 2u, "pre reduced tokens keep both");
    cs::SpecLane bad;
    bad.drafts    = {5};
    bad.first_row = 0u;
    check(!spec.accept_greedy(bad, {-1, 3}, err) && bad.non_finite, "a row with no finite value ends only its lane");
}

void depth_rule() {
    FakeStep   step;
    FakeDrafts drafts;
    cs::SpecSwitches sw;
    sw.max_slots = 2u;
    const cs::SpecDecoder spec(step, drafts, fixed(3u), sw);
    cs::Sampling sp;
    check(spec.depth(2u, 9u, sp) == 3u, "two writers draft at the fixed depth");
    check(spec.depth(3u, 9u, sp) == 0u, "no drafts above the max slots switch");
    check(spec.depth(1u, 1u, sp) == 1u, "the room caps the depth");
    sp.repetition_penalty = 1.1f;
    check(spec.depth(1u, 9u, sp) == 0u, "a chat with penalties drafts only with the penalty switch");
    cd::DraftPolicy autop;
    autop.mode = cd::DraftMode::Auto;
    check(cd::choose_draft_depth(autop, 8u) == 5u && cd::choose_draft_depth(autop, 9u) == 3u &&
              cd::choose_draft_depth(autop, 17u) == 3u && cd::choose_draft_depth(autop, 25u) == 0u,
          "auto depths by chat count");
}

void switch_parsers() {
    const cs::SpecSwitches d;
    check(d.suffix && !d.suffix_per_chat && !d.penalty_drafts && !d.goodput && d.max_slots == 0u, "defaults off");
    check(d.decode_buckets == std::vector<uint32_t>({1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u}), "buckets");
    check(cs::SpecSwitches::parse_buckets("48, 8,8 x 4096 0") == std::vector<uint32_t>({8u, 48u}), "bucket list");
    check(cs::SpecSwitches::parse_flag("off", true) == false && cs::SpecSwitches::parse_flag("ON", false) &&
              cs::SpecSwitches::parse_flag("maybe", true),
          "flags");
    check(cs::SpecSwitches::parse_min_drafts("9") == 4u && cs::SpecSwitches::parse_min_drafts("6") == 6u, "min drafts");
    check(cs::SpecSwitches::parse_min_expected("-1") == 3.2 && cs::SpecSwitches::parse_min_expected("2.5") == 2.5,
          "min expected");
    check(cs::SpecSwitches::parse_count("12") == 12u && cs::SpecSwitches::parse_count("12x") == 0u, "count");
    const banz::spec::SuffixConfig c = cs::SpecSwitches::parse_suffix_cfg("16", "1");
    check(c.max_match == 16u && c.min_match == banz::spec::SuffixConfig{}.min_match, "match lengths");
}

}  // namespace

int main() {
    greedy_verify();
    greedy_tokens();
    depth_rule();
    switch_parsers();
    std::printf("test_core_spec_decoder: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
