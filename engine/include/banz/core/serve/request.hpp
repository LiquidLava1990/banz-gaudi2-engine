// SPDX-License-Identifier: Apache-2.0
// The serve loop's one request type, the same for every model: a client command (Cmd), the chat it asks for
// (Request), its sampling settings (Sampling) and its optional vocabulary mask (VocabMask). Every protocol parser
// fills these; a model adds nothing here. The fields are the union of the runners' parsers: numeric ids with an
// optional string echo (req_id), a numeric checkpoint id with an optional string tag, per request levers as raw JSON.
// A parser whose protocol has other defaults (max tokens, effort) sets them before it reads a line.
#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::guided {
struct Plan;
}

namespace banz::core::serve {

inline constexpr uint32_t kDefaultMaxTokens = 256u;

enum class CmdKind : uint8_t {
    Invalid       = 0u,
    Ping          = 1u,
    Generate      = 2u,
    Cancel        = 3u,
    Shutdown      = 4u,
    Enqueue       = 5u,  // protocol v2: a chat for a free seat of the continuous batch
    EvictSlot     = 6u,  // protocol v2: drop a saved prefix checkpoint
    EvictIdleSlot = 7u,  // protocol v2: move an idle chat's state off the card
    GetLevers     = 8u,  // the runner's live levers as flat JSON
};

// A bit per vocabulary entry: set bits may be sampled. Columns at or past `active_cols` follow `mask_tail` (true:
// refused). `mode` "all_allowed" lets every entry through.
struct VocabMask {
    bool                  present = false;
    std::string           kernel;
    std::string           mode;
    uint32_t              active_cols = 0u;
    uint32_t              mask_words  = 0u;
    bool                  mask_tail   = true;
    std::vector<uint32_t> words;

    bool valid(uint32_t vocab_size) const noexcept {
        if (words.empty() || active_cols == 0u || active_cols > vocab_size) return false;
        return words.size() >= (active_cols + 31u) / 32u;
    }
    bool is_allowed(uint32_t tok) const noexcept {
        if (tok >= active_cols) return !mask_tail;
        const uint32_t wi = tok >> 5;
        if (wi >= words.size()) return !mask_tail;
        return ((words[wi] >> (tok & 31u)) & 1u) != 0u;
    }
    bool is_all_allowed(uint32_t vocab_size) const noexcept {
        if (mode == "all_allowed") return true;
        if (active_cols < vocab_size && mask_tail) return false;
        const uint32_t cols = active_cols < vocab_size ? active_cols : vocab_size;
        const uint32_t full = cols >> 5;
        if (words.size() < ((cols + 31u) >> 5)) return false;
        for (uint32_t w = 0u; w < full; ++w) {
            if (words[w] != 0xFFFFFFFFu) return false;
        }
        const uint32_t rem = cols & 31u;
        if (rem == 0u) return true;
        const uint32_t m = (1u << rem) - 1u;
        return (words[full] & m) == m;
    }
};

struct Sampling {
    float    temperature        = 0.0f;   // <= 0: greedy
    int32_t  top_k              = 0;      // <= 0 or >= vocabulary: off
    float    top_p              = 1.0f;   // (0, 1): nucleus
    float    min_p              = 0.0f;   // > 0: min-p (at most 1)
    float    repetition_penalty = 1.0f;   // 1: off
    float    presence_penalty   = 0.0f;   // 0: off
    float    frequency_penalty  = 0.0f;   // 0: off
    uint64_t seed               = 0ULL;
    bool     has_seed           = false;  // the client sent a seed
    bool     do_sample          = false;
    float    final_softcap      = 0.0f;   // <= 0: off
    bool     seed_explicit      = false;  // the client chose the seed: draws take the host rule on every route

    float effective_inv_temp() const noexcept {
        if (!do_sample || !(temperature > 0.0f) || !std::isfinite(temperature)) return 0.0f;
        return 1.0f / temperature;
    }
    bool has_penalties() const noexcept {
        return (repetition_penalty != 1.0f && std::isfinite(repetition_penalty)) ||
               (presence_penalty != 0.0f && std::isfinite(presence_penalty)) ||
               (frequency_penalty != 0.0f && std::isfinite(frequency_penalty));
    }
};

struct Request {
    uint64_t                 id            = 0ULL;
    bool                     is_v2_enqueue = false;
    std::vector<int32_t>     prompt_ids;
    uint32_t                 max_tokens = kDefaultMaxTokens;
    Sampling                 sampling{};
    std::vector<std::string> stop;
    std::string              reasoning_effort;  // empty: keep the runner's
    bool                     has_clear_thinking = false;
    bool                     clear_thinking     = false;
    uint32_t                 cached_prefix_tokens = 0u;
    uint64_t                 checkpoint_id        = 0ULL;
    bool                     has_checkpoint_id    = false;
    uint32_t                 checkpoint_tokens    = 0u;
    bool                     has_checkpoint_tokens = false;
    int32_t                  slot_affinity         = -1;
    uint32_t                 prefill_budget_tokens = 0u;  // most prompt tokens a piece (0: the runner's)
    std::vector<uint64_t>    sys_ckpt_ends;                // up to 2 ascending mid prompt checkpoint ends
    uint32_t                 max_thinking_tokens = 0u;  // most thinking tokens (think_guard.hpp; 0: the start's rule)
    uint32_t                 last_turn_start = 0u;  // the first token of the prompt's last message (0: not sent)
    std::vector<std::string> prefix_block_hashes;
    VocabMask                vocab_bitmask{};
    std::string              levers_json;  // the raw flat JSON object, if sent
    std::string              guided_json;  // the raw answer format (banz/core/guided/plan.hpp), if sent
    std::shared_ptr<const ::banz::core::guided::Plan> guided;  // the same, read
    std::string              req_id;            // the client's id as sent (string or digits), echoed on frames
    std::string              checkpoint_tag;    // a checkpoint id that is not a number
    bool                     preserve_thinking = true;
    std::vector<int32_t>     key_ids;           // prefix cache key when the prompt holds non text spans
    bool                     steer_enabled = true;
    std::string              patch_name;
};

struct Cmd {
    CmdKind  kind              = CmdKind::Invalid;
    uint64_t seq               = 0ULL;  // ping
    uint64_t id                = 0ULL;  // cancel, generate, enqueue
    uint64_t checkpoint_id     = 0ULL;
    bool     has_checkpoint_id = false;
    int32_t  slot_affinity     = -1;
    bool     offload_to_ddr    = true;
    uint64_t cmd_seq           = 0ULL;
    bool     has_cmd_seq       = false;
    Request  gen{};
};

}  // namespace banz::core::serve
