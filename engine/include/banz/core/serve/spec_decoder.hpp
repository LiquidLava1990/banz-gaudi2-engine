// SPDX-License-Identifier: Apache-2.0
// The serve loop's drafts and their accept, the same for every model: where drafts come from (DraftSource, with its
// draft and commit requests and the depth ask of a drafter that plans its own depths), one writer's verify lane
// (SpecLane) and SpecDecoder, the greedy and lossless sampled verify of chains and trees against the step's rows, the
// cross chat suffix drafts, the goodput depth plan, and the settle (tree KV moves, take back, the drafter's commit).
// A model gives its drafter (a DraftSource), its draft policy (banz/core/drafts/draft_policy.hpp) and its switches
// (SpecSwitches, read under its own names). Moved from the tools serve header (dsloop2).
#pragma once

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz/core/drafts/dspine2_stage_runner.hpp"
#endif
#include "banz/core/ab_switch.hpp"
#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/drafts/spec_goodput.hpp"
#include "banz/core/drafts/spec_verify.hpp"
#include "banz/core/drafts/suffix_draft.hpp"
#include "banz/core/jobs_behind.hpp"
#include "banz/core/sampling/topk64.hpp"
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/batch_stepper.hpp"
#include "banz/core/serve/best_ids.hpp"
#include "banz/core/serve/draft_chats.hpp"
#include "banz/core/serve/request.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::serve {

// ---- Speculative decode: drafts, their verify and their settle ----

// The draft switches a model's start reads under its own names (the tools serve header's spec_switches);
// the defaults are those of every switch unset. The parsers take the raw value (nullptr: unset).
// The suffix index filled on the loop's thread and behind it may take turns in one start (core/ab_turns.hpp).
inline ab::Live<bool> g_suffix_behind_turns{"BANZ_CORE_SUFFIX_BEHIND", ab::parse_01};

struct SpecSwitches {
    static constexpr uint32_t kSuffixMinDrafts   = 4u;
    static constexpr double   kSuffixMinExpected = 3.2;
    static constexpr uint32_t kSuffixMaxDraft    = 7u;

    bool                     suffix              = true;   // the cross chat suffix drafts
    bool                     suffix_per_chat     = false;  // one suffix trie a chat instead of one shared
    bool                     penalty_drafts      = false;  // a chat with penalties drafts too
    uint32_t                 max_slots           = 0u;     // no drafts above this many writers (0: no bound)
    uint32_t                 suffix_min_drafts   = kSuffixMinDrafts;
    double                   suffix_min_expected = kSuffixMinExpected;
    bool                     goodput             = false;  // GoodputController plans the verify depths
    std::vector<uint32_t>    decode_buckets      = parse_buckets(nullptr);
    banz::spec::SuffixConfig suffix_cfg{};
    bool                     suffix_behind       = false;  // the suffix index filled behind the loop's launches

    // An on or off switch: unset, empty or another word keeps `fallback`.
    static bool parse_flag(const char* v, bool fallback) noexcept {
        if (v == nullptr || v[0] == '\0') return fallback;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0 ||
            std::strcmp(v, "OFF") == 0) {
            return false;
        }
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0 ||
            std::strcmp(v, "ON") == 0) {
            return true;
        }
        return fallback;
    }

    // A whole number (the max slots switch): anything else is 0.
    static uint32_t parse_count(const char* v) noexcept {
        if (v == nullptr || v[0] == '\0') return 0u;
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        return (end != v && *end == '\0') ? static_cast<uint32_t>(n) : 0u;
    }

    static uint32_t parse_min_drafts(const char* raw) noexcept {
        if (raw == nullptr || raw[0] == '\0') return kSuffixMinDrafts;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0' || v < 1ul || v > kSuffixMaxDraft) return kSuffixMinDrafts;
        return static_cast<uint32_t>(v);
    }

    // A match length switch: unset, empty or outside 2 to 23 keeps `fallback`.
    static uint32_t parse_match(const char* raw, uint32_t fallback) noexcept {
        if (raw == nullptr || raw[0] == '\0') return fallback;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0' || v < 2ul || v > 23ul) return fallback;
        return static_cast<uint32_t>(v);
    }

    // The copy guesser's trie: `max_match` caps the tail match so a long copy keeps room for guesses (16 leaves 7 of
    // the 24 token path; unset: 23), `min_match` is the shortest match that may guess (unset: 2).
    static banz::spec::SuffixConfig parse_suffix_cfg(const char* max_match, const char* min_match) noexcept {
        banz::spec::SuffixConfig cfg{};
        cfg.max_match = parse_match(max_match, cfg.max_match);
        cfg.min_match = parse_match(min_match, cfg.min_match);
        return cfg;
    }

    static double parse_min_expected(const char* raw) noexcept {
        if (raw == nullptr || raw[0] == '\0') return kSuffixMinExpected;
        char*        end = nullptr;
        const double v   = std::strtod(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(v) || v <= 0.0) return kSuffixMinExpected;
        return v;
    }

    // The verify row buckets, a list of 1 to 2048 (unset or nothing valid: the default list).
    static std::vector<uint32_t> parse_buckets(const char* raw) {
        std::vector<uint32_t> out;
        if (raw != nullptr && raw[0] != '\0') {
            const char* cur = raw;
            while (*cur != '\0') {
                while (*cur == ' ' || *cur == '\t' || *cur == ',') ++cur;
                if (*cur == '\0') break;
                char* end = nullptr;
                const unsigned long v = std::strtoul(cur, &end, 10);
                if (end == cur) {
                    ++cur;
                    continue;
                }
                if (v > 0ul && v <= 2048ul) out.push_back(static_cast<uint32_t>(v));
                cur = end;
            }
        }
        if (out.empty()) out = {1u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

// The tokens a slot fed last, at most kTailTokens (the engram n-gram look back, max_ngram - 1), and how many it fed.
inline constexpr size_t kTailTokens = 7u;

struct FedTail {
    std::vector<int32_t> tokens;  // the latest last
    uint64_t             fed = 0u;

    void push(int32_t token) {
        tokens.push_back(token);
        if (tokens.size() > kTailTokens) tokens.erase(tokens.begin());
        ++fed;
    }
    void reset(const std::vector<int32_t>& prompt) {
        const size_t keep = std::min(prompt.size(), kTailTokens);
        tokens.assign(prompt.end() - std::ptrdiff_t(keep), prompt.end());
        fed = prompt.size();
    }
};

// Batched multi-slot draft / commit descriptors (w74A batched MTP + w74B lossless sampled MTP + W23B tree/conf-gate).
struct DraftReq {
    uint32_t                slot            = 0u;
    int32_t                 p               = 0;
    int32_t                 anchor          = 0;
    uint32_t                depth           = 0u;
    banz::spec::SampleShape shape{};
    banz::spec::DrawKey     key{};
    uint64_t                base_pos        = 0u;
    uint64_t                chat_id         = 0u;
    uint32_t                suffix_depth    = 0u;
    bool                    allow_tree      = false;
    uint32_t                max_tree_drafts = 0u;
    uint32_t                max_depth       = 0u;  // room-bounded cap (up to block_size=5) for conf-gate promotion
    uint32_t                draft_cap       = 0u;  // verify-bucket headroom cap for MtpDraft rows (0 => use depth)
};

struct DraftOut {
    std::vector<int32_t>                tokens{};
    std::vector<banz::spec::SparseDist> q_rows{};
    std::vector<float>                  cum_probs{};
    drafts::DraftTree                      tree{};
};

struct CommitReq {
    uint32_t                         slot        = 0u;
    int32_t                          p           = 0;
    uint32_t                         kept        = 0u;
    bool                             from_suffix = false;
    std::vector<drafts::KvCompactMove>  kv_copies{};
};

// One step's writers, for a drafter that plans their depths itself (DraftSource::plan_depths).
struct DepthAsk {
    std::vector<uint32_t> slots;
    std::vector<uint64_t> chats;
    std::vector<int32_t>  positions;  // each anchor's position
    std::vector<uint32_t> rooms;      // the drafts that fit each writer (its max tokens and the positions)
    std::vector<uint8_t>  greedy;     // 1: the chat takes the greedy token
    std::vector<uint8_t>  masked;     // 1: the chat has a vocabulary mask (empty: none has)
    bool                  mixed = false;  // prompt pieces ride in the step
    uint32_t              prompt_rows = 0u, prompt_pieces = 0u;  // theirs
    bool                  plain = false;  // the core lets no chat draft in this step (draft_chats.hpp)
};

// Where drafts come from: the on-card DSpark stages (Wave 13), another model's drafter or a test's fake.
class DraftSource {
public:
    virtual ~DraftSource() = default;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    virtual bool sidecar_enabled() const noexcept { return false; }
    virtual bool linear_b8() const noexcept { return false; }

    virtual drafts::spine::Session* sidecar_session() noexcept { return nullptr; }
#endif
    // A drafter that plans its writers' depths itself fills `depths` (one a writer of `ask`) and returns true; the
    // loop then cuts each to its room and skips its own plan (bucket fill and caps, prefill gate). False (the
    // default): the loop plans the depths.
    virtual bool plan_depths(const DepthAsk& ask, std::vector<uint32_t>& depths) {
        (void)ask;
        (void)depths;
        return false;
    }
    // True: beside prompt pieces it plans drafts for the rows they leave, so the loop keeps one row a writer for it.
    virtual bool fits_beside() const { return false; }
    // True: it wants to be asked prompt_turn; the loop makes the load for no other.
    virtual bool asks_load() const { return false; }
    // Asked before each step is planned: which prompt goes first beside the writers and with how many rows; none: as set up.
    virtual std::optional<sched::PromptTurn> prompt_turn(const sched::PromptLoad& load) { return (void)load, std::nullopt; }
    // True: a chat's last block may run past its token limit (whole blocks to the end; the loop sends up to the limit).
    virtual bool past_limit() const { return false; }
    // Up to `depth` drafts following `anchor`, the token chat slot `slot` feeds at position `p`.
    virtual bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
                       std::string& err) = 0;
    // A verify kept `kept` fed rows of slot `slot` from position `p` (the anchor's): their hidden tap rows commit.
    virtual bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) = 0;

    // Batched multi-slot draft (defaults to serial `draft()` for unit tests / fake drafters).
    virtual bool draft_batch(const std::vector<DraftReq>& reqs, std::vector<DraftOut>& outs, std::string& err) {
        outs.assign(reqs.size(), DraftOut{});
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (reqs[i].depth == 0u) continue;
            if (!draft(reqs[i].slot, reqs[i].p, reqs[i].anchor, reqs[i].depth, outs[i].tokens, err)) return false;
        }
        return true;
    }

    // Batched multi-slot commit (defaults to serial `commit()` for unit tests / fake drafters).
    virtual bool commit_batch(const std::vector<CommitReq>& reqs, std::string& err) {
        for (const CommitReq& r : reqs) {
            if (!commit(r.slot, r.p, r.kept, err)) return false;
        }
        return true;
    }
};

struct SpecStats {
    uint64_t drafted            = 0u;
    uint64_t accepted           = 0u;
    uint64_t verifies           = 0u;
    uint64_t suffix_hits        = 0u;
    uint64_t suffix_drafted     = 0u;
    uint64_t suffix_accepted    = 0u;
    uint64_t tree_verifies      = 0u;
    uint64_t tree_branch_b_wins = 0u;
    uint64_t conf_pruned_rows   = 0u;
    uint64_t conf_promoted_rows = 0u;
};

inline std::string format_mtp_stats(const SpecStats& s) {
    std::string out = "[STATS] mtp accepted=" + std::to_string(s.accepted) +
                      " drafted=" + std::to_string(s.drafted) +
                      " verifies=" + std::to_string(s.verifies);
    if (s.suffix_hits > 0u || s.suffix_drafted > 0u) {
        out += " suffix_hits=" + std::to_string(s.suffix_hits) +
               " suffix_accepted=" + std::to_string(s.suffix_accepted) +
               " suffix_drafted=" + std::to_string(s.suffix_drafted);
    }
    if (s.tree_verifies > 0u) {
        out += " tree_verifies=" + std::to_string(s.tree_verifies) +
               " tree_branch_b_wins=" + std::to_string(s.tree_branch_b_wins);
    }
    if (s.conf_pruned_rows > 0u || s.conf_promoted_rows > 0u) {
        out += " conf_pruned=" + std::to_string(s.conf_pruned_rows) +
               " conf_promoted=" + std::to_string(s.conf_promoted_rows);
    }
    return out;
}

// One slot's verify in a step: its anchor at `position`, the drafts after it (rows first_row .. first_row + drafts)
// and, once verified, how many drafts the target kept.
struct SpecLane {
    uint32_t                            slot             = 0u;
    int32_t                             position         = 0;
    int32_t                             anchor           = 0;
    std::vector<int32_t>                drafts{};
    size_t                              first_row        = 0u;
    uint32_t                            accepted         = 0u;
    std::vector<banz::spec::SparseDist> q_rows{};
    std::vector<Pick>                   sampled_picks{};
    uint64_t                            chat_id          = 0u;
    bool                                from_suffix      = false;
    drafts::DraftTree                      tree{};
    std::vector<uint32_t>               win_nodes{};
    std::vector<int32_t>                accepted_tokens{};
    std::vector<drafts::KvCompactMove>     kv_copies{};
    int32_t                             tree_bonus_token = -1;
    bool                                non_finite       = false;  // the accept failed on a row with no finite value
};

// An accept that met a row with no finite value: the lane says so (only its chat ends), `err` names the verify.
inline bool no_finite_row(SpecLane& lane, const char* what, std::string& err) {
    lane.non_finite = true;
    err             = std::string(what) + " of slot " + std::to_string(lane.slot) + ": non-finite logits";
    return false;
}

// Helper: Sampling -> banz::spec::SampleShape.
inline banz::spec::SampleShape to_sample_shape(const Sampling& sp) noexcept {
    banz::spec::SampleShape s{};
    s.temperature   = sp.temperature;
    s.top_k         = sp.top_k;
    s.top_p         = sp.top_p;
    s.final_softcap = sp.final_softcap;  // the drafts' rows see the chat's cap too
    return s;
}

// Helper: Sampling -> banz_topk::TopkSamplingParams, the one top 64 rule of the loop's draw and the drafts' check.
inline banz_topk::TopkSamplingParams topk_params(const Sampling& sp) noexcept {
    banz_topk::TopkSamplingParams tp{};
    tp.temperature   = sp.temperature;
    tp.top_k         = sp.top_k;
    tp.top_p         = sp.top_p;
    tp.min_p         = sp.min_p;
    tp.seed          = sp.seed;
    tp.final_softcap = sp.final_softcap;
    return tp;
}

inline banz::spec::DrawKey make_draw_key(uint64_t req_id, const Sampling& sp) noexcept {
    banz::spec::DrawKey k{};
    k.seed = sp.seed;
    k.lane = static_cast<uint32_t>(req_id ^ (req_id >> 32u));
    return k;
}

// The greedy and lossless-sampled verify of DSpark + cross-chat suffix drafts over a BatchStepper.
class SpecDecoder {
public:
    static constexpr size_t   kSuffixTailCap      = 24u;
    static constexpr uint32_t kSuffixMinDrafts    = SpecSwitches::kSuffixMinDrafts;
    static constexpr double   kSuffixMinExpected  = SpecSwitches::kSuffixMinExpected;
    static constexpr uint32_t kSuffixMaxDraft     = SpecSwitches::kSuffixMaxDraft;
    static constexpr size_t   kMaxSeen4Grams      = 262144u;
    static constexpr uint32_t kGoodputProbeEvery  = 32u;
    static constexpr size_t   kBehindMin          = 64u;  // tokens worth a hand over to the index's thread

    // `sw`: the model's draft switches (its start reads them under its own names).
    SpecDecoder(BatchStepper& stepper, DraftSource& draft, drafts::DraftPolicy cfg, SpecSwitches sw)
        : stepper_(stepper),
          draft_(draft),
          cfg_(cfg),
          suffix_enabled_(sw.suffix),
          suffix_per_chat_(sw.suffix_per_chat),
          penalty_drafts_(sw.penalty_drafts),
          max_slots_(sw.max_slots),
          suffix_min_drafts_(sw.suffix_min_drafts),
          suffix_min_expected_(sw.suffix_min_expected),
          goodput_enabled_(sw.goodput),
          decode_buckets_(std::move(sw.decode_buckets)),
          suffix_cfg_(sw.suffix_cfg),
          goodput_(banz::spec::GoodputConfig{
              std::max<uint32_t>(cfg.block_size, 1u), sched::kMaxSlots, 0.2, kGoodputProbeEvery}) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (draft_.sidecar_enabled() || draft_.linear_b8()) {
            cfg_.mode = drafts::DraftMode::Fixed;
            cfg_.block_size = cfg_.fixed_nextn = 8u;
            cfg_.conf_gate = cfg_.tree_enabled = suffix_enabled_ = goodput_enabled_ = false;
            return;
        }
#endif
        const auto pts = banz::spec::parse_step_curve(std::getenv("BANZ_SPEC_STEP_CURVE"));
        has_custom_step_curve_ = !pts.empty();
        goodput_.seed_curve(pts);
        std::string why;
        if (const uint32_t most = draft_chats::from_env(why); most > 0u) {
            max_slots_ = draft_chats::tighter(max_slots_, most);
            std::fprintf(stderr, "[DRAFT_CHATS] on: no drafts in a step of more than %u writing chats\n", max_slots_);
        }
        if (!why.empty()) std::fprintf(stderr, "[DRAFT_CHATS] off: %s\n", why.c_str());
        suffix_behind_ = sw.suffix_behind;
        if (suffix_enabled_ && g_suffix_behind_turns.any(suffix_behind_, [](bool on) { return on; })) {
            behind_ = std::make_unique<banz::core::JobsBehind>();
            std::fprintf(stderr, "[SUFFIX] index behind the launches on (BANZ_CORE_SUFFIX_BEHIND=1)\n");
        }
        if (suffix_cfg_.child_index) std::fprintf(stderr, "[SUFFIX] child index on (BANZ_CORE_SUFFIX_INDEX=1)\n");
    }

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    bool sidecar_enabled() const noexcept { return draft_.sidecar_enabled(); }
    bool linear_b8() const noexcept { return draft_.linear_b8(); }
    using PublishRows = std::function<bool(uint32_t, uint64_t, uint32_t, std::span<const int32_t>, std::string&)>;
    PublishRows publish_rows;
    bool publish_linear(uint32_t slot, uint64_t id, uint32_t first, std::span<const int32_t> ids, std::string& err) {
        if (!publish_rows) return (err = "missing linear commit sink", false);
        return publish_rows(slot, id, first, ids, err);
    }


    // A whole greedy step. Results carry their own logits and correction/bonus.
    // Do not feed these rows to step_batch, rollback_slots_batch or settle again.
    bool verify_sidecar_batch(std::span<SpecLane> lanes, std::span<FedTail> tails,
                              std::vector<drafts::spine::Result>& results, std::string& err,
                              bool want_logits=false) {
        results.clear();
        auto* session=draft_.sidecar_session();
        if (!sidecar_enabled() || !session || !session->runner.bound())
            return (err="sidecar requested without a bound TP4 session",false);
        if (lanes.empty() || lanes.size()!=tails.size() || lanes.size()>16)
            return (err="invalid sidecar batch",false);
        std::vector<drafts::spine::Chat> chats;
        chats.reserve(lanes.size());
        for (size_t i=0;i<lanes.size();++i) {
            auto& lane=lanes[i];
            chats.push_back({lane.slot,lane.position,lane.anchor,lane.chat_id});
            lane.drafts.reserve(8);
            tails[i].tokens.reserve(kTailTokens+1);
        }
        if (!session->runner.step(chats,session->target,results,err,want_logits)) return false;
        for (size_t i=0;i<lanes.size();++i) {
            auto& lane=lanes[i];
            const auto& r=results[i];
            lane.tree={};
            lane.from_suffix=lane.non_finite=false;
            lane.q_rows.clear();
            lane.sampled_picks.clear();
            lane.win_nodes.clear();
            lane.accepted_tokens.clear();
            lane.kv_copies.clear();
            lane.first_row=0;
            lane.drafts.assign(r.drafts.begin(),r.drafts.end());
            lane.accepted=r.outcome.accepted;
            lane.tree_bonus_token=r.outcome.next_anchor;
            tails[i].push(lane.anchor);
            for (uint32_t j=0;j<lane.accepted;++j) tails[i].push(lane.drafts[j]);
            record_accept(lane,lane.accepted);
        }
        return true;
    }
#endif
    bool             on() const noexcept { return cfg_.mode != drafts::DraftMode::Off; }
    // More chats write than may draft (SpecSwitches::max_slots, BANZ_CORE_DRAFT_CHATS).
    bool crowded(size_t writers) const noexcept { return max_slots_ > 0u && writers > max_slots_; }
    // The drafter's own depth plan for one step (DraftSource::plan_depths), all zero in a crowded one; false: the loop plans.
    bool drafter_plans(DepthAsk& ask, std::vector<uint32_t>& depths) {
        ask.plain          = crowded(ask.slots.size());
        const bool planned = draft_.plan_depths(ask, depths);
        if (!ask.plain) return planned;
        std::fill(depths.begin(), depths.end(), 0u);
        if (crowded_steps_++ == 0u) std::fprintf(stderr, "[DRAFT_CHATS] first step without drafts: %zu chats write\n", ask.slots.size());
        return planned;
    }
    bool             past_limit() const { return draft_.past_limit(); }
    bool             fits_beside() const { return draft_.fits_beside(); }
    bool             asks_load() const { return draft_.asks_load(); }
    std::optional<sched::PromptTurn> prompt_turn(const sched::PromptLoad& load) { return draft_.prompt_turn(load); }
    uint32_t         block_size() const noexcept { return cfg_.block_size; }
    const drafts::DraftPolicy& config() const noexcept { return cfg_; }
    bool             tree_enabled() const noexcept { return cfg_.tree_enabled; }
    void             set_tree_enabled(bool en) noexcept { cfg_.tree_enabled = en; }
    bool             conf_gate_enabled() const noexcept { return cfg_.conf_gate; }
    void             set_conf_gate_enabled(bool en) noexcept { cfg_.conf_gate = en; }
    const SpecStats& stats() const noexcept { return stats_; }
    bool             suffix_enabled() const noexcept { return suffix_enabled_; }
    void             set_suffix_enabled(bool en) noexcept { suffix_enabled_ = en; }
    bool             goodput_enabled() const noexcept { return goodput_enabled_; }
    void             set_goodput_enabled(bool en) noexcept { goodput_enabled_ = en; }
    banz::spec::GoodputController&       goodput() noexcept { return goodput_; }
    const banz::spec::GoodputController& goodput() const noexcept { return goodput_; }

    const std::vector<uint32_t>& decode_buckets() const noexcept { return decode_buckets_; }
    // Most drafts one writer takes: the block within the deepest verify.
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    uint32_t lane_max_drafts() const noexcept {
        return sidecar_enabled() ? 8u : std::min(cfg_.block_size,stepper_.max_verify_depth());
    }
#else
    uint32_t lane_max_drafts() const noexcept { return std::min(cfg_.block_size, stepper_.max_verify_depth()); }
#endif

    uint32_t decode_bucket_for(uint32_t rows) const noexcept {
        for (const uint32_t b : decode_buckets_) {
            if (b >= rows) return b;
        }
        return rows;
    }

    // Feeds committed prompt or reply tokens of `chat_id` into the suffix index. With the index behind the loop
    // (SpecSwitches::suffix_behind) a prompt piece is handed to the host thread, and so is anything that comes while
    // one still runs: the index takes every call in its order, and whoever reads or drops a part of it joins first.
    void observe_chat(uint64_t chat_id, std::span<const int32_t> tokens) {
        if (!suffix_enabled_ || tokens.empty()) return;
        const bool behind = behind_ != nullptr && tokens.size() >= kBehindMin && g_suffix_behind_turns.pick(suffix_behind_);
        if (behind_ == nullptr || (!behind && behind_->idle())) return index_tokens(chat_id, tokens);
        if (behind && indexed_behind_++ == 0u) {
            std::fprintf(stderr, "[SUFFIX] first piece of %zu tokens indexed behind\n", tokens.size());
        }
        behind_->post([this, chat_id, own = std::vector<int32_t>(tokens.begin(), tokens.end())] {
            index_tokens(chat_id, own);
        });
    }
    // Prompt pieces indexed behind the loop so far.
    uint64_t indexed_behind() const noexcept { return indexed_behind_; }

    void observe_token(uint64_t chat_id, int32_t token) {
        if (!suffix_enabled_ || token < 0) return;
        const int32_t one[1] = {token};
        observe_chat(chat_id, one);
    }

    // Fast path for warm prefix-reuse hits: when using the shared cross-chat suffix trie
    // (`!suffix_per_chat_`), the cached prefix was already indexed on cold prefill, so only the
    // trailing `kSuffixTailCap` tokens need seeding to restore open suffix paths and boundary 4-grams.
    void observe_warm_prefix(uint64_t chat_id, std::span<const int32_t> tokens) {
        if (!suffix_enabled_ || tokens.empty()) return;
        const size_t cap = suffix_per_chat_ ? 256u : kSuffixTailCap;
        if (tokens.size() <= cap) {
            observe_chat(chat_id, tokens);
            return;
        }
        const size_t skip = tokens.size() - cap;
        observe_chat(chat_id, tokens.subspan(skip));
    }

    // Releases open suffix paths, tail cache, suffix gate, and acceptance tracker for a finished or cancelled chat.
    void forget_chat(uint64_t chat_id) {
        join_index();
        if (suffix_per_chat_) {
            chat_suffix_drafters_.erase(chat_id);
            chat_4grams_.erase(chat_id);
        } else {
            suffix_drafter_.forget(chat_id);
        }
        chat_tails_.erase(chat_id);
        suffix_gates_.erase(chat_id);
        trackers_.erase(chat_id);
        conf_priors_.erase(chat_id);
    }

    double slot_accept_rate(uint64_t chat_id, uint32_t slot = 0u) const noexcept {
        const auto it = trackers_.find(tracker_key(chat_id, slot));
        return it != trackers_.end() ? it->second.accept() : 0.5;
    }

    double slot_conf_prior(uint64_t chat_id, uint32_t slot = 0u) const noexcept {
        const uint64_t key = tracker_key(chat_id, slot);
        const auto     cit = conf_priors_.find(key);
        const double   acc = slot_accept_rate(chat_id, slot);
        if (cit == conf_priors_.end()) return acc;
        // A low-confidence slot pruned to k=1 can still have high 1-token accept rate; taking min with the
        // observed step-2 cumulative draft probability keeps low-confidence slots from hogging MtpDraft rows.
        return std::min(acc, cit->second);
    }

    void observe_step_time(uint32_t decode_lanes, uint32_t extra_verify_rows, double step_ms) noexcept {
        if (decode_lanes == 0u || !(step_ms > 0.0)) return;
        goodput_.observe_rows(decode_lanes, extra_verify_rows, step_ms);
    }

    // Chooses per-lane verify depths via GoodputController when the goodput switch is on, clamped to `caps` and
    // aligned to already-paid decode buckets (so step-function MtpDraft + bucket costs never throw away free
    // verify slots inside the same bucket on B=1 prose/code or multi-slot batches).
    std::vector<uint32_t> plan_depths(const std::vector<uint64_t>& chat_ids,
                                      const std::vector<uint32_t>& slots,
                                      const std::vector<uint32_t>& caps) noexcept {
        if (!goodput_enabled_ || caps.empty()) return caps;
        const size_t        n = caps.size();
        std::vector<double> accepts(n, 0.5);
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t cid = i < chat_ids.size() ? chat_ids[i] : 0u;
            const uint32_t sid = i < slots.size() ? slots[i] : static_cast<uint32_t>(i);
            accepts[i]         = slot_accept_rate(cid, sid);
        }
        ++goodput_calls_;
        const bool            is_probe = (goodput_calls_ % kGoodputProbeEvery) == 0u;
        std::vector<uint32_t> ks       = goodput_.next_lane_ks(accepts);
        if (ks.size() != n) return caps;
        for (size_t i = 0u; i < n; ++i) {
            if (ks[i] > caps[i]) ks[i] = caps[i];
        }
        if (is_probe) return ks;
        if (n == 1u) {
            if (ks[0] > 0u && ks[0] < caps[0] &&
                decode_bucket_for(1u + caps[0]) == decode_bucket_for(1u + ks[0])) {
                ks[0] = caps[0];
            } else if (ks[0] == 0u && caps[0] > 0u && !has_custom_step_curve_) {
                const auto& ln = goodput_.line(1u);
                if (ln.known()) {
                    const double r0 = 1.0 / ln.predict(0.0);
                    const double rk = banz::spec::expected_tokens(accepts[0], caps[0]) /
                                      ln.predict(double(caps[0]));
                    if (rk > r0 * (1.0 + 1e-9)) ks[0] = caps[0];
                }
            }
            return ks;
        }
        uint32_t used_rows = static_cast<uint32_t>(n);
        for (const uint32_t k : ks) used_rows += k;
        const uint32_t target_bucket = decode_bucket_for(used_rows);
        if (target_bucket > used_rows) {
            std::vector<uint32_t> active_caps(n, 0u);
            for (size_t i = 0u; i < n; ++i) {
                if (ks[i] > 0u) active_caps[i] = caps[i];
            }
            while (used_rows < target_bucket) {
                const size_t pick = banz::spec::likeliest_lane(ks, accepts, active_caps);
                if (pick >= n) break;
                ++ks[pick];
                ++used_rows;
            }
        }
        return ks;
    }

    // Drafts for a request (greedy or lossless sampled when penalties are off) among `active` decoding slots.
    // sample() and greedy() apply no penalty, so with the penalty drafts switch a penalty request drafts too and
    // keeps the tokens it gets today. No drafts above the max slots switch's chat count (0: no bound).
    uint32_t depth(uint32_t active, uint32_t room, const Sampling& sp) const {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (linear_b8())
            return !crowded(active) && active<=16 && room>=8 && stepper_.max_verify_depth()>=8 &&
                   sp.temperature<=0 && !sp.has_penalties() ? 8u : 0u;
        if (sidecar_enabled()) return active<=16 && room>=8 && sp.temperature<=0 && !sp.has_penalties() ? 8u : 0u;
#endif
        if (!on() || (sp.has_penalties() && !penalty_drafts_)) return 0u;
        if (crowded(active)) return 0u;
        return std::min({drafts::choose_draft_depth(cfg_, active), stepper_.max_verify_depth(), room});
    }

    // `lane`'s drafts (at most `depth`) and its rows appended to `rows`: the anchor, then every draft, all wanting
    // logits at consecutive positions. Checks cross-chat SuffixDrafter before invoking neural MTP.
    bool propose(SpecLane& lane, uint32_t depth, std::vector<BatchRow>& rows, std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled()) return (err="use direct sidecar verification",false);
#endif
        lane.drafts.clear();
        lane.q_rows.clear();
        lane.sampled_picks.clear();
        lane.from_suffix = false;
        if (depth > 0u) {
            if (try_suffix_draft(lane.chat_id, lane.anchor, depth, nullptr, 0u, lane.drafts, lane.q_rows)) {
                lane.from_suffix = true;
                stats_.suffix_hits += 1u;
            } else if (!draft_.draft(lane.slot, lane.position, lane.anchor, depth, lane.drafts, err)) {
                return false;
            }
        }
        if (lane.drafts.size() > depth) lane.drafts.resize(depth);
        lane.first_row = rows.size();
        rows.push_back(BatchRow{lane.slot, lane.position, lane.anchor, true});
        for (size_t i = 0; i < lane.drafts.size(); ++i) {
            rows.push_back(BatchRow{lane.slot, lane.position + int32_t(i + 1u), lane.drafts[i], true});
        }
        return true;
    }

    // Batched multi-slot propose: checks SuffixDrafter per lane first, runs neural DraftSource::draft_batch
    // only for lanes without a high-confidence suffix hit, applies confidence-gated budget redistribution
    // when the policy's conf_gate on multi-slot batches (B >= 4), and emits tree verify rows when
    // the policy's tree produces a branched single-user tree.
    bool propose_batch(std::vector<SpecLane>& lanes, const std::vector<size_t>& draft_indices,
                       const std::vector<DraftReq>& reqs, std::vector<BatchRow>& rows, std::string& err,
                       uint32_t target_bucket = 0u) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled()) return (err="use verify_sidecar_batch before step_batch",false);
#endif
        std::vector<DraftOut> outs(reqs.size());
        std::vector<uint8_t>  from_suffix(reqs.size(), 0u);
        std::vector<size_t>   neural_req_pos;
        std::vector<DraftReq> neural_reqs;
        neural_req_pos.reserve(reqs.size());
        neural_reqs.reserve(reqs.size());
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const DraftReq&            r       = reqs[i];
            const banz::spec::DrawKey* key_ptr = r.shape.greedy() ? nullptr : &r.key;
            const uint32_t             scap    = (r.suffix_depth > r.depth) ? r.suffix_depth : r.depth;
            if (r.depth > 0u &&
                try_suffix_draft(r.chat_id, r.anchor, scap, key_ptr, r.base_pos, outs[i].tokens, outs[i].q_rows)) {
                from_suffix[i] = 1u;
                stats_.suffix_hits += 1u;
            } else {
                neural_req_pos.push_back(i);
                neural_reqs.push_back(r);
            }
        }
        if (!neural_reqs.empty()) {
            std::vector<DraftOut> neural_outs;
            if (!draft_.draft_batch(neural_reqs, neural_outs, err)) return false;
            if (neural_outs.size() != neural_reqs.size()) {
                return (err = "draft_batch returned mismatched output count", false);
            }
            for (size_t k = 0u; k < neural_reqs.size(); ++k) {
                outs[neural_req_pos[k]] = std::move(neural_outs[k]);
            }
        }
        // Update per-slot confidence priors from observed cumulative probabilities.
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (outs[i].cum_probs.empty()) continue;
            const uint64_t tk = tracker_key(reqs[i].chat_id, reqs[i].slot);
            const size_t   mi = std::min<size_t>(outs[i].cum_probs.size() - 1u, 1u);
            const double   cp = std::clamp(static_cast<double>(outs[i].cum_probs[mi]), 0.0, 1.0);
            auto           it = conf_priors_.find(tk);
            conf_priors_[tk]  = (it == conf_priors_.end()) ? cp : (0.65 * it->second + 0.35 * cp);
        }
        // Confidence-gated adaptive budget redistribution for multi-slot batches (B >= 4).
        std::vector<uint32_t> gated_caps;
        if (cfg_.conf_gate && reqs.size() >= 4u) {
            uint32_t eff_bucket = target_bucket;
            if (eff_bucket == 0u) {
                uint32_t base_rows = static_cast<uint32_t>(lanes.size());
                for (const DraftReq& r : reqs) base_rows += r.depth;
                eff_bucket = decode_bucket_for(base_rows);
            }
            const uint32_t non_draft_lanes =
                lanes.size() > reqs.size() ? static_cast<uint32_t>(lanes.size() - reqs.size()) : 0u;
            const uint32_t draft_bucket = eff_bucket > non_draft_lanes ? (eff_bucket - non_draft_lanes) : 0u;
            std::vector<drafts::SlotConfBudgetInput> binputs(reqs.size());
            std::vector<std::vector<float>>          drawn_cum(reqs.size());  // sampled lanes: drafts::gate_chances
            for (size_t i = 0u; i < reqs.size(); ++i) {
                const uint32_t cap_hi = (reqs[i].max_depth > 0u) ? reqs[i].max_depth : reqs[i].depth;
                const uint32_t walked = static_cast<uint32_t>(outs[i].tokens.size());
                binputs[i].base_depth = std::min(reqs[i].depth, walked);
                binputs[i].max_depth  = std::min(cap_hi, walked);
                binputs[i].cum_probs  = outs[i].cum_probs;
                if (reqs[i].shape.greedy() || outs[i].cum_probs.empty()) continue;
                drawn_cum[i]         = drafts::gate_chances(outs[i].tokens, outs[i].q_rows);
                binputs[i].cum_probs = drawn_cum[i];
            }
            gated_caps = drafts::redistribute_conf_gated_depths(binputs, draft_bucket, cfg_.conf_min_p, cfg_.conf_high_p);
            for (size_t i = 0u; i < reqs.size(); ++i) {
                if (gated_caps[i] < binputs[i].base_depth) {
                    stats_.conf_pruned_rows += (binputs[i].base_depth - gated_caps[i]);
                } else if (gated_caps[i] > binputs[i].base_depth) {
                    stats_.conf_promoted_rows += (gated_caps[i] - binputs[i].base_depth);
                }
            }
        }
        std::vector<int32_t> lane_to_req(lanes.size(), -1);
        for (size_t i = 0u; i < draft_indices.size(); ++i) {
            lane_to_req[draft_indices[i]] = static_cast<int32_t>(i);
        }
        for (size_t li = 0u; li < lanes.size(); ++li) {
            SpecLane& lane = lanes[li];
            lane.drafts.clear();
            lane.q_rows.clear();
            lane.sampled_picks.clear();
            lane.tree = drafts::DraftTree{};
            lane.win_nodes.clear();
            lane.accepted_tokens.clear();
            lane.kv_copies.clear();
            lane.tree_bonus_token = -1;
            lane.from_suffix      = false;
            const int32_t ri      = lane_to_req[li];
            if (ri >= 0) {
                const size_t   ridx      = static_cast<size_t>(ri);
                DraftOut&      o         = outs[ridx];
                const bool     sfx       = (from_suffix[ridx] != 0u);
                const bool     is_greedy = reqs[ridx].shape.greedy();
                lane.from_suffix         = sfx;
                lane.first_row           = rows.size();
                if (!sfx && o.tree.branched()) {
                    lane.tree = std::move(o.tree);
                    const uint32_t nn = lane.tree.num_nodes();
                    lane.drafts.reserve(nn > 0u ? nn - 1u : 0u);
                    for (uint32_t j = 1u; j < nn; ++j) lane.drafts.push_back(lane.tree.nodes[j].token);
                    for (uint32_t j = 0u; j < nn; ++j) {
                        const drafts::TreeNode& nd = lane.tree.nodes[j];
                        const uint32_t       tm = j < lane.tree.meta_words.size()
                                                      ? lane.tree.meta_words[j]
                                                      : drafts::pack_tree_meta(j, nd.tree_mask);
                        rows.push_back(BatchRow{lane.slot, lane.position + int32_t(j), nd.token, false, is_greedy,
                                                !is_greedy, true, lane.position + int32_t(nd.depth), tm});
                    }
                    continue;
                }
                uint32_t cap = (sfx && reqs[ridx].suffix_depth > reqs[ridx].depth) ? reqs[ridx].suffix_depth
                                                                                   : reqs[ridx].depth;
                if (!gated_caps.empty() && ridx < gated_caps.size()) cap = gated_caps[ridx];
                if (o.tokens.size() > cap) {
                    o.tokens.resize(cap);
                    if (o.q_rows.size() > cap) o.q_rows.resize(cap);
                }
                lane.drafts = std::move(o.tokens);
                lane.q_rows = std::move(o.q_rows);
                rows.push_back(BatchRow{lane.slot, lane.position, lane.anchor, false, is_greedy, !is_greedy});
                for (size_t j = 0u; j < lane.drafts.size(); ++j) {
                    rows.push_back(BatchRow{lane.slot, lane.position + int32_t(j + 1u), lane.drafts[j],
                                            false, is_greedy, !is_greedy});
                }
            }
        }
        return true;
    }

    // The drafts the target keeps (lane.accepted) from the lane's rows of `logits` (a whole vocab a row).
    bool accept(SpecLane& lane, const std::vector<std::vector<float>>& logits, std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > logits.size() || logits[lane.first_row].empty()) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": rows past the step's logits", false);
        }
        const size_t vocab = logits[lane.first_row].size();
        for (size_t i = 0; i < rows; ++i) {
            if (logits[lane.first_row + i].size() != vocab) return (err = "verify rows of unequal vocab", false);
        }
        if (lane.tree.branched()) {
            const drafts::TreeVerifyResult tv =
                drafts::verify_draft_tree_greedy_rows(lane.tree, logits, lane.first_row, uint32_t(vocab));
            if (tv.bonus_token < 0) {
                return no_finite_row(lane, "tree verify", err);
            }
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const drafts::VerifyResult v = drafts::verify_draft_greedy_rows(lane.drafts, logits, lane.first_row, uint32_t(vocab));
        if (v.bonus_token < 0) return no_finite_row(lane, "verify", err);
        lane.accepted = v.num_accepted;
        record_accept(lane, v.num_accepted);
        return true;
    }

    // A verify of a chat the model draws (ModelFacts::draw): `draw_row(i)` is row i's token (-1: the row has no
    // finite value). Draft i is kept while row i draws it and it ends nothing; the first other row's pick is the next
    // token (an end token, or an empty pick the loop ends the chat on, after the kept rows).
    void accept_drawn(SpecLane& lane, const std::function<Pick(uint32_t row)>& draw_row,
                      const std::function<bool(int32_t tok)>& is_end) {
        lane.sampled_picks.clear();
        uint32_t kept = 0u;
        for (;;) {
            const Pick p = draw_row(kept);
            lane.sampled_picks.push_back(p);
            if (kept >= lane.drafts.size() || p.token < 0 || is_end(p.token) || p.token != lane.drafts[kept]) break;
            ++kept;
        }
        lane.accepted = kept;
        record_accept(lane, kept);
    }

    // A verify the card accepted itself (a joined cycle, banz/core/serve/joined_cycle.hpp): counted as one of ours.
    void note_joined(const SpecLane& lane) noexcept { record_accept(lane, lane.accepted); }

    // Zero-gather greedy verify using per-rank pre-reduced argmax token IDs.
    bool accept_greedy(SpecLane& lane, const std::vector<int32_t>& greedy_tokens, std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > greedy_tokens.size()) {
            return (err = "verify of slot " + std::to_string(lane.slot) + ": rows past the step's greedy tokens", false);
        }
        if (lane.tree.branched()) {
            const std::span<const int32_t> slice(greedy_tokens.data() + lane.first_row, rows);
            const drafts::TreeVerifyResult    tv = drafts::verify_draft_tree_greedy_tokens(lane.tree, slice);
            if (tv.bonus_token < 0) {
                return no_finite_row(lane, "tree verify", err);
            }
            apply_tree_verify_result(lane, tv);
            return true;
        }
        uint32_t accepted = 0u;
        while (accepted < lane.drafts.size()) {
            const int32_t tok = greedy_tokens[lane.first_row + accepted];
            if (tok < 0) return no_finite_row(lane, "verify", err);
            if (tok != lane.drafts[accepted]) break;
            ++accepted;
        }
        if (greedy_tokens[lane.first_row + accepted] < 0) {
            return no_finite_row(lane, "verify", err);
        }
        lane.accepted = accepted;
        record_accept(lane, accepted);
        return true;
    }

    // Lossless rejection-sampled verify for temperature > 0 matching sample()'s exact top-64 BF16 distribution.
    bool accept_sampled(SpecLane& lane, const std::vector<std::vector<float>>& logits,
                        const Sampling& sp, const banz::spec::DrawKey& key, uint64_t base_pos,
                        std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > logits.size() || logits[lane.first_row].empty()) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": rows past the step's logits",
                    false);
        }
        const banz_topk::TopkSamplingParams tp = topk_params(sp);

        std::vector<banz::spec::SparseDist> p_rows(rows);
        std::array<banz_topk::TopkCandidate, kSampleTopK> cands{};
        std::array<int32_t, kSampleTopK> dist_ids{};
        std::array<double, kSampleTopK>  dist_probs{};
        for (size_t r = 0u; r < rows; ++r) {
            const std::vector<float>& row = logits[lane.first_row + r];
            if (row.empty() || !std::isfinite(*std::max_element(row.begin(), row.end()))) {
                return no_finite_row(lane, "sampled verify", err);
            }
            const std::vector<int32_t> top = best_ids(row, kSampleTopK);
            for (size_t j = 0u; j < top.size(); ++j) {
                cands[j] = {banz_topk::f32_to_bf16_rne(row[size_t(top[j])]), top[j]};
            }
            const uint32_t n = banz_topk::topk64_distribution(cands.data(), uint32_t(top.size()), tp,
                                                              dist_ids.data(), dist_probs.data());
            if (n == 0u) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": empty target distribution",
                        false);
            }
            p_rows[r].ids.assign(dist_ids.begin(), dist_ids.begin() + std::ptrdiff_t(n));
            p_rows[r].probs.assign(dist_probs.begin(), dist_probs.begin() + std::ptrdiff_t(n));
        }
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        if (lane.tree.branched()) {
            const drafts::TreeVerifyResult tv = drafts::verify_draft_tree_sampled(lane.tree, p_rows, key, base_pos);
            if (tv.bonus_token < 0) {
                return (err = "sampled tree verify of slot " + std::to_string(lane.slot) + ": failed", false);
            }
            lane.sampled_picks.clear();
            lane.sampled_picks.reserve(size_t(tv.num_accepted) + 1u);
            for (uint32_t i = 0u; i < tv.num_accepted; ++i) {
                lane.sampled_picks.push_back(make_pick(tv.accepted_tokens[i], p_rows[tv.win_nodes[i]]));
            }
            lane.sampled_picks.push_back(make_pick(tv.bonus_token, p_rows[tv.win_nodes[tv.num_accepted]]));
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const std::span<const banz::spec::SparseDist> q_span =
            (lane.q_rows.size() == lane.drafts.size()) ? std::span<const banz::spec::SparseDist>(lane.q_rows)
                                                       : std::span<const banz::spec::SparseDist>{};
        const banz::spec::ChainResult res = banz::spec::verify_chain(p_rows, q_span, lane.drafts, key, base_pos);
        if (res.next < 0) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": verify_chain failed", false);
        }
        lane.accepted = res.kept;
        lane.sampled_picks.clear();
        lane.sampled_picks.reserve(size_t(res.kept) + 1u);
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        record_accept(lane, res.kept);
        return true;
    }

    // Zero-gather lossless rejection-sampled verify using per-rank pre-reduced top-64 BF16 candidates.
    bool accept_sampled_topk(SpecLane& lane, const std::vector<TopkRow>& topk_rows,
                             const Sampling& sp, const banz::spec::DrawKey& key, uint64_t base_pos,
                             std::string& err) {
        const size_t rows = lane.drafts.size() + 1u;
        if (lane.first_row + rows > topk_rows.size()) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": rows past the step's topk rows",
                    false);
        }
        const banz_topk::TopkSamplingParams tp = topk_params(sp);

        std::vector<banz::spec::SparseDist> p_rows(rows);
        std::array<int32_t, kSampleTopK> dist_ids{};
        std::array<double, kSampleTopK>  dist_probs{};
        for (size_t r = 0u; r < rows; ++r) {
            const TopkRow& tr = topk_rows[lane.first_row + r];
            if (!tr.valid || tr.count == 0u) {
                return no_finite_row(lane, "sampled verify", err);
            }
            const uint32_t n = banz_topk::topk64_distribution(tr.cands.data(), tr.count, tp,
                                                              dist_ids.data(), dist_probs.data());
            if (n == 0u) {
                return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": empty target distribution",
                        false);
            }
            p_rows[r].ids.assign(dist_ids.begin(), dist_ids.begin() + std::ptrdiff_t(n));
            p_rows[r].probs.assign(dist_probs.begin(), dist_probs.begin() + std::ptrdiff_t(n));
        }
        auto make_pick = [](int32_t tok, const banz::spec::SparseDist& p) noexcept {
            const double pr = p.prob_of(tok);
            const double lp = pr > 0.0 ? std::log(pr) : -std::numeric_limits<double>::infinity();
            return Pick{tok, pr, lp};
        };
        if (lane.tree.branched()) {
            const drafts::TreeVerifyResult tv = drafts::verify_draft_tree_sampled(lane.tree, p_rows, key, base_pos);
            if (tv.bonus_token < 0) {
                return (err = "sampled tree verify of slot " + std::to_string(lane.slot) + ": failed", false);
            }
            lane.sampled_picks.clear();
            lane.sampled_picks.reserve(size_t(tv.num_accepted) + 1u);
            for (uint32_t i = 0u; i < tv.num_accepted; ++i) {
                lane.sampled_picks.push_back(make_pick(tv.accepted_tokens[i], p_rows[tv.win_nodes[i]]));
            }
            lane.sampled_picks.push_back(make_pick(tv.bonus_token, p_rows[tv.win_nodes[tv.num_accepted]]));
            apply_tree_verify_result(lane, tv);
            return true;
        }
        const std::span<const banz::spec::SparseDist> q_span =
            (lane.q_rows.size() == lane.drafts.size()) ? std::span<const banz::spec::SparseDist>(lane.q_rows)
                                                       : std::span<const banz::spec::SparseDist>{};
        const banz::spec::ChainResult res = banz::spec::verify_chain(p_rows, q_span, lane.drafts, key, base_pos);
        if (res.next < 0) {
            return (err = "sampled verify of slot " + std::to_string(lane.slot) + ": verify_chain failed", false);
        }
        lane.accepted = res.kept;
        lane.sampled_picks.clear();
        lane.sampled_picks.reserve(size_t(res.kept) + 1u);
        for (uint32_t i = 0u; i < res.kept; ++i) {
            lane.sampled_picks.push_back(make_pick(lane.drafts[i], p_rows[i]));
        }
        lane.sampled_picks.push_back(make_pick(res.next, p_rows[res.kept]));
        record_accept(lane, res.kept);
        return true;
    }

    // After the lane's tokens were emitted and `tail` holds its kept fed tokens: compacts non-contiguous winning
    // tree KV rows (zero copy when Branch A wins), takes back rejected rows, then commits kept rows to the drafter.
    bool settle(const SpecLane& lane, const FedTail& tail, std::string& err) {
        if (!lane.kv_copies.empty() && !stepper_.compact_tree_kv(lane.slot, lane.position, lane.kv_copies, err)) {
            return false;
        }
        const bool rejected = lane.accepted < lane.drafts.size();
        if (rejected && !stepper_.rollback_slot(lane.slot, tail.tokens, tail.fed, err)) return false;
        if (!lane.kv_copies.empty()) {
            const std::vector<CommitReq> creqs = {
                CommitReq{lane.slot, lane.position, lane.accepted + 1u, lane.from_suffix, lane.kv_copies}};
            return draft_.commit_batch(creqs, err);
        }
        return draft_.commit(lane.slot, lane.position, lane.accepted + 1u, err);
    }

    // Batched multi-slot settle: compacts any Branch-B tree KV rows, rolls back rejected slots in ONE
    // rollback_slots_batch call, and runs ONE commit_batch.
    bool settle_batch(const std::vector<std::pair<const SpecLane*, const FedTail*>>& settled, std::string& err) {
        if (settled.empty()) return true;
        std::vector<RollbackReq> rreqs;
        std::vector<CommitReq>   creqs;
        rreqs.reserve(settled.size());
        creqs.reserve(settled.size());
        for (const auto& [lane, tail] : settled) {
            if (!lane->kv_copies.empty() &&
                !stepper_.compact_tree_kv(lane->slot, lane->position, lane->kv_copies, err)) {
                return false;
            }
            const bool rejected = lane->accepted < lane->drafts.size();
            if (rejected) {
                rreqs.push_back(RollbackReq{lane->slot, tail->tokens, tail->fed});
            }
            creqs.push_back(
                CommitReq{lane->slot, lane->position, lane->accepted + 1u, lane->from_suffix, lane->kv_copies});
        }
        if (!rreqs.empty() && !stepper_.rollback_slots_batch(rreqs, err)) return false;
        return draft_.commit_batch(creqs, err);
    }

    // One slot's verify step (protocol v1): propose, step_batch, accept, `tail` advanced over the kept tokens, settle.
    // `logits` gets every row's logits.
    bool verify(SpecLane& lane, uint32_t depth, FedTail& tail, std::vector<std::vector<float>>& logits,
                std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled()) {
            if (depth<8) return (err="sidecar requires room for eight drafts",false);
            std::vector<drafts::spine::Result> results;
            if (!verify_sidecar_batch({&lane,1},{&tail,1},results,err,true)) return false;
            logits=std::move(results.front().logits);
            return true;
        }
#endif
        std::vector<BatchRow> rows;
        const uint32_t cfg_tree_d = cfg_.tree_max_rows > 1u ? (cfg_.tree_max_rows - 1u) : 0u;
        if (cfg_.tree_enabled && cfg_tree_d >= 2u && depth >= 2u && stepper_.max_verify_depth() >= 2u) {
            std::vector<SpecLane> lanes{lane};
            DraftReq              dr{};
            dr.slot            = lane.slot;
            dr.p               = lane.position;
            dr.anchor          = lane.anchor;
            dr.depth           = depth;
            dr.chat_id         = lane.chat_id;
            dr.allow_tree      = true;
            dr.max_tree_drafts = std::min<uint32_t>({cfg_tree_d, drafts::kMaxTreeDrafts, stepper_.max_verify_depth()});
            dr.max_depth       = depth;
            dr.draft_cap       = depth;
            if (!propose_batch(lanes, {0u}, {dr}, rows, err)) return false;
            lane = std::move(lanes[0]);
            for (BatchRow& r : rows) {
                r.want_logits = true;
                r.want_greedy = false;
                r.want_topk   = false;
            }
            const uint32_t bkt = lane.tree.branched() ? decode_bucket_for(uint32_t(rows.size())) : 0u;
            if (!stepper_.step_batch(rows, bkt, false, logits, err) || !accept(lane, logits, err)) return false;
        } else {
            if (!propose(lane, depth, rows, err) || !stepper_.step_batch(rows, 0u, false, logits, err) ||
                !accept(lane, logits, err)) {
                return false;
            }
        }
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) {
            tail.push(lane.tree.branched() ? lane.accepted_tokens[i] : lane.drafts[i]);
        }
        return settle(lane, tail, err);
    }

    // One slot's sampled verify step (protocol v1, temperature > 0).
    bool verify_sampled(SpecLane& lane, uint32_t depth, const Sampling& sp,
                        const banz::spec::DrawKey& key, uint64_t base_pos, FedTail& tail,
                        std::vector<std::vector<float>>& logits, std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled()) return (err="sidecar supports greedy direct verification only",false);
#endif
        std::vector<SpecLane> lanes{lane};
        std::vector<BatchRow> brows;
        DraftReq              dr{};
        dr.slot            = lane.slot;
        dr.p               = lane.position;
        dr.anchor          = lane.anchor;
        dr.depth           = depth;
        dr.shape           = to_sample_shape(sp);
        dr.key             = key;
        dr.base_pos        = base_pos;
        dr.chat_id         = lane.chat_id;
        const uint32_t cfg_tree_d = cfg_.tree_max_rows > 1u ? (cfg_.tree_max_rows - 1u) : 0u;
        dr.allow_tree      = (cfg_.tree_enabled && cfg_tree_d >= 2u && depth >= 2u && stepper_.max_verify_depth() >= 2u);
        dr.max_tree_drafts = dr.allow_tree
                                 ? std::min<uint32_t>({cfg_tree_d, drafts::kMaxTreeDrafts, stepper_.max_verify_depth()})
                                 : 0u;
        dr.max_depth       = depth;
        dr.draft_cap       = depth;
        if (!propose_batch(lanes, {0u}, {dr}, brows, err)) return false;
        for (BatchRow& r : brows) {
            r.want_logits = true;
            r.want_greedy = false;
            r.want_topk   = false;
        }
        const uint32_t bkt = lanes[0].tree.branched() ? decode_bucket_for(uint32_t(brows.size())) : 0u;
        if (!stepper_.step_batch(brows, bkt, false, logits, err)) return false;
        lane = std::move(lanes[0]);
        if (lane.drafts.empty()) {
            tail.push(lane.anchor);
            return true;
        }
        if (!accept_sampled(lane, logits, sp, key, base_pos, err)) return false;
        tail.push(lane.anchor);
        for (uint32_t i = 0; i < lane.accepted; ++i) {
            tail.push(lane.tree.branched() ? lane.accepted_tokens[i] : lane.drafts[i]);
        }
        return settle(lane, tail, err);
    }

private:
    struct SuffixGate {
        uint32_t cooldown      = 0u;
        uint32_t streak_misses = 0u;
    };

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        auto mix = [&](uint32_t v) noexcept {
            h ^= static_cast<uint64_t>(v) + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
        };
        mix(static_cast<uint32_t>(a));
        mix(static_cast<uint32_t>(b));
        mix(static_cast<uint32_t>(c));
        mix(static_cast<uint32_t>(d));
        return h;
    }

    static uint64_t tracker_key(uint64_t chat_id, uint32_t slot) noexcept {
        return chat_id != 0u ? chat_id : (static_cast<uint64_t>(slot) | (1ull << 63u));
    }

    void apply_tree_verify_result(SpecLane& lane, const drafts::TreeVerifyResult& tv) noexcept {
        lane.accepted         = tv.num_accepted;
        lane.win_nodes        = tv.win_nodes;
        lane.accepted_tokens  = tv.accepted_tokens;
        lane.kv_copies        = tv.kv_copies;
        lane.tree_bonus_token = tv.bonus_token;
        stats_.tree_verifies += 1u;
        if (tv.needs_kv_copy) stats_.tree_branch_b_wins += 1u;
        record_accept(lane, tv.num_accepted);
    }

    void record_accept(const SpecLane& lane, uint32_t accepted) noexcept {
        stats_.drafted += lane.drafts.size();
        stats_.accepted += accepted;
        stats_.verifies += 1u;
        if (lane.from_suffix) {
            stats_.suffix_drafted += lane.drafts.size();
            stats_.suffix_accepted += accepted;
            SuffixGate& g = suffix_gates_[lane.chat_id];
            if (accepted < 2u) {
                ++g.streak_misses;
                const uint32_t shift = std::min<uint32_t>(g.streak_misses - 1u, 3u);
                g.cooldown           = std::min<uint32_t>(32u, 4u << shift);
            } else {
                g.streak_misses = 0u;
                g.cooldown      = 0u;
            }
        }
        if (!lane.drafts.empty() && (!lane.from_suffix || accepted >= 2u)) {
            trackers_[tracker_key(lane.chat_id, lane.slot)].observe(
                static_cast<uint32_t>(lane.drafts.size()), accepted);
        }
    }

    // One observe_chat on the index: the suffix trie, the 4-gram continuation index (filters out 2/3-gram false
    // positives on prose) and the bounded tail.
    void index_tokens(uint64_t chat_id, std::span<const int32_t> tokens) {
        if (suffix_per_chat_) {
            chat_suffix_drafters_.try_emplace(chat_id, suffix_cfg_).first->second.observe(chat_id, tokens);
        } else {
            suffix_drafter_.observe(chat_id, tokens);
        }
        std::vector<int32_t>&         tail  = chat_tails_[chat_id];
        std::unordered_set<uint64_t>& grams = suffix_per_chat_ ? chat_4grams_[chat_id] : seen_4grams_;
        std::array<int32_t, 4>        win{};
        size_t                        wlen = std::min<size_t>(tail.size(), 4u);
        for (size_t i = 0u; i < wlen; ++i) win[i] = tail[tail.size() - wlen + i];
        for (const int32_t tok : tokens) {
            if (wlen == 4u) {
                if (grams.size() >= kMaxSeen4Grams) grams.clear();
                grams.insert(hash4(win[0], win[1], win[2], win[3]));
                win[0] = win[1];
                win[1] = win[2];
                win[2] = win[3];
                win[3] = tok;
            } else {
                win[wlen++] = tok;
            }
        }
        if (tokens.size() >= kSuffixTailCap) {
            const size_t skip = tokens.size() - kSuffixTailCap;
            tail.assign(tokens.begin() + std::ptrdiff_t(skip), tokens.end());
        } else {
            tail.insert(tail.end(), tokens.begin(), tokens.end());
            if (tail.size() > kSuffixTailCap) {
                tail.erase(tail.begin(), tail.begin() + std::ptrdiff_t(tail.size() - kSuffixTailCap));
            }
        }
    }

    // The index as if every observe_chat so far had run at its call.
    void join_index() {
        if (behind_ != nullptr) behind_->join();
    }

    bool try_suffix_draft(uint64_t chat_id, int32_t anchor, uint32_t cap, const banz::spec::DrawKey* key,
                          uint64_t base_pos, std::vector<int32_t>& drafts_out,
                          std::vector<banz::spec::SparseDist>& q_out) {
        if (!suffix_enabled_ || cap < 2u) return false;
        const uint32_t eff_min_drafts = std::min(suffix_min_drafts_, cap);
        const double   eff_min_expected =
            (cap < suffix_min_drafts_) ? std::min(suffix_min_expected_, static_cast<double>(cap) - 0.1)
                                       : suffix_min_expected_;
        if (const auto git = suffix_gates_.find(chat_id); git != suffix_gates_.end() && git->second.cooldown > 0u) {
            --git->second.cooldown;
            return false;
        }
        join_index();
        const auto it = chat_tails_.find(chat_id);
        if (it == chat_tails_.end() || it->second.empty()) return false;
        std::vector<int32_t>     tmp_tail;
        std::span<const int32_t> tail_span(it->second);
        if (it->second.back() != anchor) {
            tmp_tail = it->second;
            tmp_tail.push_back(anchor);
            if (tmp_tail.size() > kSuffixTailCap) {
                tmp_tail.erase(tmp_tail.begin(), tmp_tail.begin() + std::ptrdiff_t(tmp_tail.size() - kSuffixTailCap));
            }
            tail_span = tmp_tail;
        }
        const banz::spec::SuffixDrafter* drafter_ptr = &suffix_drafter_;
        const std::unordered_set<uint64_t>* grams_ptr = &seen_4grams_;
        if (suffix_per_chat_) {
            const auto dit = chat_suffix_drafters_.find(chat_id);
            if (dit == chat_suffix_drafters_.end()) return false;
            drafter_ptr = &dit->second;
            const auto g4it = chat_4grams_.find(chat_id);
            grams_ptr       = (g4it != chat_4grams_.end()) ? &g4it->second : nullptr;
        }
        // Require a >= 4-token suffix continuation match whenever the chat tail has >= 4 tokens so common
        // 2/3-token prose bigrams never falsely hijack the 3-layer neural DSpark drafter.
        if (tail_span.size() >= 4u) {
            if (grams_ptr == nullptr) return false;
            const size_t n = tail_span.size();
            if (!grams_ptr->contains(hash4(tail_span[n - 4u], tail_span[n - 3u], tail_span[n - 2u],
                                           tail_span[n - 1u]))) {
                return false;
            }
        }
        banz::spec::SuffixProposal prop = drafter_ptr->propose(tail_span, key, base_pos);
        if (prop.drafts.size() < eff_min_drafts || prop.expected_kept < eff_min_expected) return false;
        if (prop.drafts.size() > cap) {
            prop.drafts.resize(cap);
            if (prop.q_rows.size() > cap) prop.q_rows.resize(cap);
        }
        drafts_out = std::move(prop.drafts);
        q_out      = std::move(prop.q_rows);
        return true;
    }

    BatchStepper&                                              stepper_;
    DraftSource&                                               draft_;
    drafts::DraftPolicy                                             cfg_;
    SpecStats                                                  stats_{};
    bool                                                       suffix_enabled_        = true;
    bool                                                       suffix_per_chat_       = false;
    bool                                                       penalty_drafts_        = false;
    uint32_t                                                   max_slots_             = 0u;
    uint32_t                                                   suffix_min_drafts_     = kSuffixMinDrafts;
    double                                                     suffix_min_expected_   = kSuffixMinExpected;
    bool                                                       goodput_enabled_       = false;
    bool                                                       has_custom_step_curve_ = false;
    uint64_t                                                   goodput_calls_         = 0u;
    uint64_t                                                   crowded_steps_         = 0u;
    std::vector<uint32_t>                                      decode_buckets_;
    banz::spec::SuffixConfig                                   suffix_cfg_{};
    banz::spec::SuffixDrafter                                  suffix_drafter_{suffix_cfg_};
    std::unordered_set<uint64_t>                               seen_4grams_;
    std::unordered_map<uint64_t, banz::spec::SuffixDrafter>    chat_suffix_drafters_;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> chat_4grams_;
    std::unordered_map<uint64_t, SuffixGate>                   suffix_gates_;
    std::unordered_map<uint64_t, std::vector<int32_t>>         chat_tails_;
    std::unordered_map<uint64_t, banz::spec::AcceptanceTracker> trackers_;
    std::unordered_map<uint64_t, double>                       conf_priors_;
    banz::spec::GoodputController                              goodput_;
    bool                                                       suffix_behind_  = false;
    uint64_t                                                   indexed_behind_ = 0u;
    std::unique_ptr<banz::core::JobsBehind>                    behind_;  // last: its jobs write the index above
};

}  // namespace banz::core::serve
