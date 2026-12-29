#pragma once

// Standalone DSpark / MTP (nextn=5) draft walk, adaptive depth policy, and greedy verification helpers for
// DeepSeek-V4.1-Flash-1214. Header-only; delegates low-rank Markov stepping, speculative chain verification, and
// bucketed lane budgeting to the shared primitives in engine/include/banz/core/drafts/spec_verify.hpp.

#include "banz/core/attention/row_meta.hpp"
#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/drafts/early_commit.hpp"
#include "banz/core/drafts/mtp_runtime.hpp"
#include "banz/core/drafts/pair_walk.hpp"
#include "banz/core/drafts/spec_verify.hpp"
#include "banz/dsv41_weights.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace banz::dsv41::mtp {

inline constexpr std::string_view kEnvNextN           = "BANZ_DSV41_NEXTN";
inline constexpr std::string_view kEnvMtpTree         = "BANZ_DSV41_MTP_TREE";
inline constexpr std::string_view kEnvMtpTreeSplitP   = "BANZ_DSV41_MTP_TREE_SPLIT_P";
inline constexpr std::string_view kEnvMtpTreeMinP2    = "BANZ_DSV41_MTP_TREE_MIN_P2";
inline constexpr std::string_view kEnvMtpTreeMaxRows  = "BANZ_DSV41_MTP_TREE_MAX_ROWS";
inline constexpr std::string_view kEnvMtpConfGate          = "BANZ_DSV41_MTP_CONF_GATE";
inline constexpr std::string_view kEnvMtpConfMinP          = "BANZ_DSV41_MTP_CONF_MIN_P";
inline constexpr std::string_view kEnvMtpHighBatchBlock    = "BANZ_DSV41_MTP_HIGH_BATCH_BLOCK";
inline constexpr std::string_view kEnvMtpHighBatchMinSlots = "BANZ_DSV41_MTP_HIGH_BATCH_MIN_SLOTS";
// The last chat count Auto drafts at full depth for, 8 .. 24 (kAutoFullSlots when unset or anything else).
// BANZ_DSV41_MTP_MAX_SLOTS still stops drafting above its count.
inline constexpr std::string_view kEnvMtpFullSlots = "BANZ_DSV41_MTP_FULL_SLOTS";
inline constexpr ::banz::core::drafts::PolicySwitches kPolicySwitches{
    kEnvMtpTree.data(),     kEnvMtpTreeSplitP.data(),     kEnvMtpTreeMinP2.data(),         kEnvMtpTreeMaxRows.data(), kEnvMtpConfGate.data(),
    kEnvMtpConfMinP.data(), kEnvMtpHighBatchBlock.data(), kEnvMtpHighBatchMinSlots.data(), kEnvMtpFullSlots.data()};
using ::banz::core::drafts::kAutoFullSlots;
using ::banz::core::drafts::kAutoMedSlots;
using ::banz::core::drafts::kDefaultBlock;
using ::banz::core::drafts::kDefaultHighBatchBlock;
using ::banz::core::drafts::kDefaultHighBatchMinSlots;
using ::banz::core::drafts::kMediumBlock;
using ::banz::core::drafts::kMaxHighBatchMinSlots;
using ::banz::core::drafts::kMinHighBatchMinSlots;
inline constexpr int32_t          kDefaultNoiseId     = 128799;
inline constexpr uint32_t         kDefaultRank        = 256u;
inline constexpr uint32_t         kDefaultWindow      = 128u;
inline constexpr uint32_t         kNumTargetLayer     = 3u;
using ::banz::core::drafts::kDefaultConfHighP;
using ::banz::core::drafts::kDefaultConfMinP;
using ::banz::core::drafts::kDefaultTreeMaxRows;
using ::banz::core::drafts::kDefaultTreeMinP2;
using ::banz::core::drafts::kDefaultTreeMinP2Large;
using ::banz::core::drafts::kDefaultTreeSplitP;
using ::banz::core::drafts::kMaxTreeDrafts;
using ::banz::core::drafts::kMaxTreeNodes;

using MtpMode = ::banz::core::drafts::DraftMode;

// The DeepSeek drafter's config: the core draft policy (depths, tree rows, confidence gate) and its own stage facts.
struct MtpConfig : ::banz::core::drafts::WalkPolicy {
    int32_t                             noise_token_id       = kDefaultNoiseId;
    uint32_t                            markov_rank          = kDefaultRank;
    uint32_t                            sliding_window       = kDefaultWindow;
    uint32_t                            num_stages           = kDefaultMtpLayers;
    std::array<uint32_t, kNumTargetLayer> target_layers      = {37u, 38u, 39u};
};

// The draft tree, the verify and the depth rules live in the core (banz/core/drafts/draft_tree.hpp,
// draft_policy.hpp); the DeepSeek drafter keeps their names here.
using ::banz::core::drafts::choose_draft_depth;
using ::banz::core::drafts::compute_tree_masks;
using ::banz::core::drafts::DraftTree;
using ::banz::core::drafts::finalize_tree_kv_copies;
using ::banz::core::drafts::KvCompactMove;
using ::banz::core::drafts::pack_tree_meta;
using ::banz::core::drafts::plan_bucket_capped_draft_depths;
using ::banz::core::drafts::redistribute_conf_gated_depths;
using ::banz::core::drafts::SlotConfBudgetInput;
using ::banz::core::drafts::TreeNode;
using ::banz::core::drafts::TreeSplitKind;
using ::banz::core::drafts::TreeVerifyResult;
using ::banz::core::drafts::MarkovWalkResult;
using ::banz::core::drafts::sample_markov_walk_candidates;
using ::banz::core::drafts::greedy_markov_walk_candidates;
using ::banz::core::drafts::greedy_markov_walk;
using ::banz::core::drafts::build_draft_tree_candidates;
using ::banz::core::drafts::verify_draft_greedy;
using ::banz::core::drafts::verify_draft_greedy_rows;
using ::banz::core::drafts::verify_draft_tree_greedy_rows;
using ::banz::core::drafts::verify_draft_tree_greedy_tokens;
using ::banz::core::drafts::verify_draft_tree_sampled;
using ::banz::core::drafts::VerifyResult;

namespace detail {
using namespace ::banz::core::drafts::detail;
}

// Parses BANZ_DSV41_NEXTN:
//   nullptr / "" / "0" / "off" (any case, trimmed) -> Off, *ok = true
//   "auto" (any case, trimmed)                     -> Auto, *ok = true
//   "1".."5" (1..kDefaultBlock)                    -> Fixed(val), *ok = true
//   anything else (negative, >5, overflow, text)   -> Off, *ok = false
inline MtpConfig parse_mtp_config(const char* env_val, bool* ok = nullptr) {
    MtpConfig  cfg{};
    const bool read = ::banz::core::drafts::parse_draft_mode(env_val, cfg);
    if (ok != nullptr) *ok = read;
    return cfg;
}

// Populates tree drafting & confidence-gate policy knobs from process environment variables.
inline void apply_mtp_policy_env(MtpConfig& cfg) noexcept { ::banz::core::drafts::apply_policy_env(cfg, kPolicySwitches); }

// The session step tree (BANZ_DSV41_MTP_TREE, BANZ_DSV41_MTP_TREE_MAX_ROWS) is refused at the boot
// (banz/core/drafts/mtp_runtime.hpp step_tree_refusal); empty: neither is set.
inline std::string old_tree_refusal(const char* tree, const char* max_rows) {
    return ::banz::core::drafts::step_tree_refusal(kPolicySwitches, tree, max_rows, "web GW_DSV41_TREE_BORDER_FAULT");
}

// Convenience wrapper reading BANZ_DSV41_NEXTN and optional tree/confidence env vars from the process environment.
inline MtpConfig parse_mtp_config_from_env(bool* ok = nullptr) {
    MtpConfig cfg = parse_mtp_config(std::getenv("BANZ_DSV41_NEXTN"), ok);
    apply_mtp_policy_env(cfg);
    return cfg;
}

// Emits [anchor_token, noise_token_id, ..., noise_token_id] of exact length `depth`.
inline void build_draft_input_tokens(int32_t anchor_token, uint32_t depth, std::vector<int32_t>& out,
                                     int32_t noise_token_id = kDefaultNoiseId) {
    ::banz::core::drafts::draft_input_tokens(anchor_token, depth, out, noise_token_id);
}

} // namespace banz::dsv41::mtp

// BANZ_DSV41_DRAFT_CHAIN: the cuts of the gap between two DeepSeek decode steps (banz/core/drafts/early_commit.hpp, bit
// values; unset or 0 is off, and off runs the live code unchanged).
namespace banz::dsv41::draft_chain {

using ::banz::core::drafts::kCardTapCollapse;
using ::banz::core::drafts::kEarlyCommit;
using ::banz::core::drafts::kLiveTapCollapseRows;
using ::banz::core::drafts::tap_collapse_min_rows;
inline constexpr uint32_t kKnownBits = ::banz::core::drafts::kGapBits;

inline uint32_t parse_bits(const char* text) noexcept { return ::banz::core::drafts::parse_known_bits(text, kKnownBits); }

// This process's bits (BANZ_DSV41_DRAFT_CHAIN, read once).
inline uint32_t bits() noexcept {
    static const uint32_t cached = parse_bits(std::getenv("BANZ_DSV41_DRAFT_CHAIN"));
    return cached;
}

using ::banz::core::drafts::early_commit_ends;
using ::banz::core::drafts::early_launch_hit;
using ::banz::core::drafts::EarlyRun;
using ::banz::core::drafts::SettledRows;

}  // namespace banz::dsv41::draft_chain
