// SPDX-License-Identifier: Apache-2.0
// The start of a drafter whose stages guess the next tokens (MTP), any model: how its switches read, the walk policy they
// give, the refusal of a step tree its compressor cannot follow, and the tokens a draft block is fed. The model names its
// switches (PolicySwitches) and gives its noise token. Host logic only. Header only, no switch of its own.
#pragma once

#include "banz/core/drafts/direct_chain_tree.hpp"
#include "banz/core/drafts/dspine2_sidecar.hpp"
#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/drafts/dspark_branch_tree.hpp"
#include "banz/core/drafts/pair_walk.hpp"
#include "banz/core/switch_rows.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::drafts {

inline constexpr uint32_t kMinHighBatchMinSlots = 2u;
inline constexpr uint32_t kMaxHighBatchMinSlots = 64u;

namespace detail {

inline std::string trim_ascii(const char* raw) {
    if (raw == nullptr) return {};
    const std::string_view sv(raw);
    size_t                 begin = 0u;
    while (begin < sv.size() && std::isspace(static_cast<unsigned char>(sv[begin])) != 0) ++begin;
    size_t end = sv.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(sv[end - 1u])) != 0) --end;
    return std::string(sv.substr(begin, end - begin));
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool parse_bool_flag(const char* raw, bool default_val) noexcept {
    (void)::banz::core::parse_switch_bool(to_lower_ascii(trim_ascii(raw)), default_val);  // another word keeps the default
    return default_val;
}

inline float parse_unit_prob(const char* raw, float default_val) noexcept {
    const std::string s = trim_ascii(raw);
    if (s.empty()) return default_val;
    char*       end = nullptr;
    errno           = 0;
    const float val = std::strtof(s.c_str(), &end);
    if (errno == ERANGE || end == s.c_str() || *end != '\0' || !std::isfinite(val)) return default_val;
    return val <= 0.0f || val >= 1.0f ? default_val : val;
}

// A whole number `lo` .. `hi`, else `fallback`.
inline uint32_t parse_count(const char* raw, uint32_t lo, uint32_t hi, uint32_t fallback) noexcept {
    const std::string trimmed = trim_ascii(raw);
    if (trimmed.empty() || std::isdigit(static_cast<unsigned char>(trimmed[0])) == 0) return fallback;
    char* end                    = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(trimmed.c_str(), &end, 10);
    return errno != ERANGE && *end == '\0' && val >= lo && val <= hi ? static_cast<uint32_t>(val) : fallback;
}

}  // namespace detail

// How many tokens a step guesses, from a switch's text: empty, "0" or "off" gives none; "auto" follows the chat count;
// "1" .. the block size is a fixed depth (any case, trimmed). Anything else gives none and false.
inline bool parse_draft_mode(const char* text, DraftPolicy& cfg) {
    const std::string word = detail::to_lower_ascii(detail::trim_ascii(text));
    if (word.empty() || word == "off") return true;
    if (word == "auto") return (cfg.mode = DraftMode::Auto, true);
    if (std::isdigit(static_cast<unsigned char>(word[0])) == 0) return false;
    char* tail                   = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(word.c_str(), &tail, 10);
    if (errno == ERANGE || *tail != '\0' || val > cfg.block_size) return false;
    if (val == 0ull) return true;
    cfg.mode        = DraftMode::Fixed;
    cfg.fixed_nextn = static_cast<uint32_t>(val);
    return true;
}

// A model's names of the switches a walk policy reads.
struct PolicySwitches {
    const char *tree, *tree_split_p, *tree_min_p2, *tree_max_rows, *conf_gate, *conf_min_p, *high_batch_block,
        *high_batch_min_slots;
    const char* full_slots;  // the last chat count Auto drafts at full depth for, kAutoFullSlots .. kAutoMedSlots
};

// The tree and confidence gate settings of the environment; the default for each that is unset or out of range.
inline void apply_policy_env(WalkPolicy& cfg, const PolicySwitches& n) noexcept {
    const auto prob  = [](const char* name, float other) { return detail::parse_unit_prob(std::getenv(name), other); };
    const auto count = [](const char* name, uint32_t lo, uint32_t hi, uint32_t other) {
        return detail::parse_count(std::getenv(name), lo, hi, other);
    };
    cfg.tree_enabled  = detail::parse_bool_flag(std::getenv(n.tree), false);
    cfg.tree_split_p  = prob(n.tree_split_p, kDefaultTreeSplitP);
    cfg.tree_max_rows = count(n.tree_max_rows, 3u, kMaxTreeNodes, kDefaultTreeMaxRows);
    cfg.tree_min_p2   = prob(n.tree_min_p2, cfg.tree_max_rows > 8u ? kDefaultTreeMinP2Large : kDefaultTreeMinP2);
    cfg.conf_gate     = detail::parse_bool_flag(std::getenv(n.conf_gate), false);
    cfg.conf_min_p    = prob(n.conf_min_p, kDefaultConfMinP);
    cfg.high_batch_block     = count(n.high_batch_block, 1u, kDefaultBlock, kDefaultHighBatchBlock);
    cfg.high_batch_min_slots = count(n.high_batch_min_slots, kMinHighBatchMinSlots, kMaxHighBatchMinSlots, kDefaultHighBatchMinSlots);
    cfg.full_slots           = count(n.full_slots, kAutoFullSlots, kAutoMedSlots, kAutoFullSlots);
}

// Import the existing proposal, never a physical batched launch. Keep the
// legacy environment refusal below independent of the new opt-in.
template<class Proposal>
inline std::optional<direct_chain::Tree> direct_chain_plan(const Proposal& proposal) {
    const auto n = proposal.nodes.size();
    if (!n || n > direct_chain::capacity) return {};
    std::array<direct_chain::Node, direct_chain::capacity> nodes{};
    std::array<uint16_t, direct_chain::capacity> masks{};
    for (size_t i = 0; i < n; ++i) {
        const auto& row = proposal.nodes[i];
        nodes[i] = {row.token, row.parent};
        masks[i] = row.tree_mask;
    }
    auto tree = direct_chain::Tree::build({nodes.data(), n}, {masks.data(), n});
    if (!tree) return {};
    for (unsigned i = 0; i < n; ++i)
        if (proposal.nodes[i].depth != tree->depth(i)) return {};
    return tree;
}

// BANZ_CORE_DIRECT_CHAIN_TREE=1: a batch's drafter rows as proposals for verify_direct_chain, a tree where the budget and
// the rows' chances pay for one, else a chain as long as the step's rows are worth (dspark_branch_tree.hpp). Empty with
// the switch off: the caller keeps its linear proposals. A chat with none (sampled, or a plan the direct chain's own check
// refuses) keeps its own.
inline std::vector<std::optional<DraftTree>> dspark_proposals(std::span<const dspark::ChatRows> chats, const dspark::Load& load,
                                                              bool on = direct_chain::enabled()) {
    std::vector<std::optional<DraftTree>> out;
    for (const std::optional<dspark::BranchPlan>& plan : dspark::plan_batch(chats, load, on)) {
        std::optional<DraftTree> tree;
        if (plan) tree = dspark::to_proposal(*plan);
        if (tree && !direct_chain_plan(*tree)) tree.reset();
        out.push_back(std::move(tree));
    }
    return out;
}

// A step tree feeds physical row slots to a compressor pool and moves only window rows after the accept, so a kept branch
// other than the first leaves wrong compressor tails and pooled groups. A model with such a pool refuses the start: the
// reason when the tree is on (`tree`, any on spelling) or its row switch (`max_rows`) is set, else empty. `note`: where
// the model wrote the fault down.
inline std::string step_tree_refusal(const PolicySwitches& n, const char* tree, const char* max_rows, const char* note) {
    const std::string rows = detail::trim_ascii(max_rows);
    std::string       why;
    const char        c         = tree != nullptr ? tree[0] : '0';  // the attention binder reads the first character
    const bool        binder_on = c == '1' || c == 't' || c == 'T' || c == 'y' || c == 'Y';
    if (detail::parse_bool_flag(tree, false) || binder_on) why = std::string(n.tree) + "=" + detail::trim_ascii(tree);
    if (!rows.empty()) why += (why.empty() ? "" : " and ") + std::string(n.tree_max_rows) + "=" + rows;
    if (why.empty()) return why;
    return why + " refused: the session step draft tree pools rejected branch rows into the compressed keys at a "
                 "block border (" + note + "); unset it, the direct chain tree will replace it";
}

// A draft block's tokens: [anchor, noise, .., noise], `depth` of them.
inline void draft_input_tokens(int32_t anchor_token, uint32_t depth, std::vector<int32_t>& out, int32_t noise_token) {
    out.assign(depth, noise_token);
    if (depth > 0u) out[0] = anchor_token;
}

// BANZ_CORE_DSPINE2=1 (dspine2_sidecar.hpp): a block draft sidecar stands in for the built-in stages. It reads one block
// of `block_size` inputs (draft_input_tokens at that depth: [anchor, noise, .., noise]) and guesses `gamma` tokens, checked
// as the chain [anchor, y0 .. y(gamma - 1)] (dspine2_verify_adapter.hpp). Off: `fallback`, the model's own value.
inline uint32_t sidecar_block_inputs(const sidecar::DSpine2Config& spine, uint32_t fallback) noexcept {
    return spine.enabled ? spine.block_size : fallback;
}
inline uint32_t sidecar_draft_depth(const sidecar::DSpine2Config& spine, uint32_t fallback) noexcept {
    return spine.enabled ? spine.gamma : fallback;
}

// A switch that is a sum of known bits: a plain decimal number made of `known`; anything else is 0 (off).
inline uint32_t parse_known_bits(const char* text, uint32_t known) noexcept {
    if (text == nullptr || text[0] == '\0') return 0u;
    uint32_t value = 0u;
    for (const char* c = text; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9' || value > known) return 0u;
        value = value * 10u + static_cast<uint32_t>(*c - '0');
    }
    return (value & ~known) == 0u ? value : 0u;
}

}  // namespace banz::core::drafts
