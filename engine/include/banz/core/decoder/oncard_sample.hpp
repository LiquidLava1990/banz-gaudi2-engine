// SPDX-License-Identifier: Apache-2.0
// Which rows of a step can be picked on the card, and the lists a card argmax over a split vocabulary leaves behind.
// Without it every row's whole vocabulary (128K to 256K values of 4 bytes) crosses to the host for one token. A greedy
// row needs one id; a row drawn from its best few needs those few.
//   greedy: each block records its non-NaN maximum, lowest winning id and first NaN id in three [1, slots, rows]
//     lists. Empty and all-NaN blocks have no winner. core_argmax_finish_i32 ignores the diagnostic NaN list
//     and returns token 0 if no block has a winner.
//   drawn: only with top_k in 1 .. kCandidates - 1, since the host keeps ties at the k-th value: see candidates_decide.
//   else the host reads the row as before.
// Switch: BANZ_CORE_ONCARD_SAMPLE=1 or on, off by default. This header plans and checks; it launches nothing.
// DecoderRank, on one rank, launches the two kernels behind the head of each step size and reads one id a greedy row
// (oncard_sample_exec.hpp); without a kernel or with more ranks it says so in the log and the host picks as before.
// Pure header, model free, zero card dependency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>

namespace banz::core::decoder::oncard {

inline constexpr const char* kArgmaxPartKernel   = "core_argmax_part_f32";  // kernels/tpc, the two always together
inline constexpr const char* kArgmaxFinishKernel = "core_argmax_finish_i32";

inline constexpr uint32_t kCores      = 24u;
inline constexpr uint32_t kBlockAlign = 64u;         // the argmax kernel's blocks are whole vectors of FP32
inline constexpr uint32_t kCandidates = 64u;         // values the card's top-k leaves of a row
inline constexpr uint32_t kIdLimit    = 1u << 24u;   // ids ride in FP32 lanes
inline constexpr uint64_t kListAlign  = 256u;
inline constexpr int32_t  kNoId       = std::numeric_limits<int32_t>::max();

inline bool parse_switch(const char* v) noexcept { return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0); }
inline bool oncard_sample_from_env() noexcept { return parse_switch(std::getenv("BANZ_CORE_ONCARD_SAMPLE")); }

// ---------------------------------------------------------------------------------------- which rows

struct RowAsk {
    float   temperature = 0.0f;
    int32_t top_k       = 0;
    bool    host_edits  = false;  // the host still changes the logits (penalties, masks, steering) or the caller reads them
};
struct Loaded {  // kernels at hand for the type of this step's logits
    bool argmax = false, topk = false;
};
enum class Pick : uint8_t { kHost, kArgmax, kTopK };

// As the host sampler reads it: a temperature that is no number, or about 0, is greedy, whatever top_k says.
inline bool greedy(const RowAsk& r) noexcept { return !std::isfinite(r.temperature) || r.temperature <= 1e-6f; }

inline Pick pick_of(const RowAsk& r, const Loaded& has, bool on) noexcept {
    if (!on || r.host_edits) return Pick::kHost;
    if (greedy(r)) return has.argmax ? Pick::kArgmax : Pick::kHost;
    return has.topk && r.top_k >= 1 && uint32_t(r.top_k) < kCandidates ? Pick::kTopK : Pick::kHost;
}

// Whether a row's candidates (falling values, all ranks merged, NaN and -inf left out) hold everything top_k keeps. False
// when a tie with the k-th value reaches the last candidate: more of them may lie behind it, and the host needs the row.
inline bool candidates_decide(std::span<const float> falling, uint32_t top_k) noexcept {
    if (top_k == 0u || top_k >= kCandidates || falling.size() < top_k) return false;
    for (size_t i = 0u; i < falling.size(); ++i) {
        if (!std::isfinite(falling[i])) return false;
        if (i > 0u && falling[i] > falling[i - 1u]) return false;
    }
    return falling.size() < kCandidates || falling[top_k - 1u] > falling[kCandidates - 1u];
}

// ---------------------------------------------------------------------------------------- the argmax lists

struct Shape {
    uint32_t rows  = 0u;
    uint32_t vocab = 0u;  // of all ranks
    uint32_t shard = 0u;  // values a rank holds; the last rank may hold fewer
    uint32_t rank = 0u, ranks = 1u;
};

struct ArgmaxLayout {
    uint32_t parts = 0u, part_offset = 0u, vocab_offset = 0u;  // the kernel's scalars
    uint32_t own = 0u, block = 0u;                             // this rank's values, and those of one block
    uint32_t slots = 0u, rows = 0u;                            // the lists are [1, slots, rows]; the grid is {parts, rows}
    uint64_t maxima = 0u, indices = 0u, nan_ids = 0u, tokens = 0u, bytes = 0u;  // places in one buffer, and its size
};

// The block the kernel works out from its scalar `parts`: part p holds [p * block, (p + 1) * block) of the rank's values.
inline uint32_t block_of(uint32_t values, uint32_t parts) noexcept {
    return static_cast<uint32_t>((uint64_t(values) + parts - 1u) / parts + kBlockAlign - 1u) / kBlockAlign * kBlockAlign;
}

// Blocks a row: the fewest that give all cores the same number of them, and none without values on a full shard.
inline uint32_t parts_for(uint32_t rows, uint32_t shard) noexcept {
    const uint32_t even = kCores / std::gcd(kCores, rows), parts = std::min(even, (shard + kBlockAlign - 1u) / kBlockAlign);
    const uint32_t block = block_of(shard, parts);
    return (shard + block - 1u) / block;
}

inline const char* shape_fault(const Shape& s) noexcept {
    if (s.rows == 0u || s.vocab == 0u || s.shard == 0u || s.ranks == 0u) return "an empty step";
    if (s.rank >= s.ranks) return "no such rank";
    if (s.vocab > kIdLimit || s.shard > s.vocab) return "ids past what an FP32 lane holds, or a shard past the vocabulary";
    if (uint64_t(s.shard) * s.ranks < s.vocab) return "the shards do not hold the vocabulary";
    if (uint64_t(s.shard) * (s.ranks - 1u) >= s.vocab) return "a rank without values";
    return nullptr;
}

inline uint64_t list_bytes(uint32_t slots, uint32_t rows) noexcept { return (uint64_t(slots) * rows * 4u + kListAlign - 1u) / kListAlign * kListAlign; }

// What is wrong with a layout for a step, null when nothing is. Worked out from the shape alone, not from plan_argmax.
inline const char* layout_fault(const Shape& s, const ArgmaxLayout& l) noexcept {
    if (const char* why = shape_fault(s)) return why;
    const uint64_t first = uint64_t(s.rank) * s.shard, own = std::min<uint64_t>(s.shard, s.vocab - first);
    if (l.vocab_offset != first || l.own != own) return "not this rank's part of the vocabulary";
    if (l.rows != s.rows) return "not the rows of the step";
    if (l.parts == 0u || l.block != block_of(l.own, l.parts)) return "not the block the kernel works out";
    if (uint64_t(l.parts) * l.block < l.own) return "values that no block holds";
    if (uint64_t(l.parts) * s.ranks != l.slots || uint64_t(s.rank) * l.parts != l.part_offset) return "slots that ranks share or leave empty";
    const uint64_t list = list_bytes(l.slots, l.rows), at[] = {l.maxima, l.indices, l.nan_ids};
    for (int i = 0; i < 3; ++i) {
        if (at[i] % kListAlign != 0u || at[i] > l.tokens || list > l.tokens - at[i]) return "a list off its place";
        for (int j = 0; j < i; ++j) if (at[i] < at[j] + list && at[j] < at[i] + list) return "two lists on the same bytes";
    }
    const uint64_t tok_bytes = list_bytes(1u, l.rows);
    if (l.tokens % kListAlign != 0u || l.tokens > l.bytes || tok_bytes > l.bytes - l.tokens) return "tokens past the buffer";
    return nullptr;
}

// Every rank gets the same `parts`, also one whose shard is shorter: its last blocks may be empty, which the kernel says
// with kNoId. False: `why` names what the step cannot have.
inline bool plan_argmax(const Shape& s, ArgmaxLayout& out, const char*& why) noexcept {
    out = {};
    if ((why = shape_fault(s)) != nullptr) return false;
    out.rows = s.rows, out.parts = parts_for(s.rows, s.shard);
    out.part_offset = s.rank * out.parts, out.slots = s.ranks * out.parts;
    out.vocab_offset = s.rank * s.shard, out.own = std::min(s.shard, s.vocab - out.vocab_offset);
    out.block           = block_of(out.own, out.parts);
    const uint64_t list = list_bytes(out.slots, s.rows);
    out.indices = list, out.nan_ids = 2u * list, out.tokens = 3u * list, out.bytes = out.tokens + list_bytes(1u, s.rows);
    return (why = layout_fault(s, out)) == nullptr;
}

// ---------------------------------------------------------------------------------------- the merge, on the host

struct Peak {
    float   value  = -std::numeric_limits<float>::infinity();
    int32_t id     = kNoId;  // empty or all-NaN block
    int32_t nan_id = kNoId;  // kNoId: no NaN in the block
};
struct Token {
    int32_t id  = kNoId;
    bool    nan = false;  // retained for callers, a NaN never wins
};

// Both infinities participate. Lowest id wins ties. No numeric candidate gives token 0.
inline Token merge(std::span<const Peak> slots) noexcept {
    Peak best;
    for (const Peak& p : slots) {
        if (p.id == kNoId || std::isnan(p.value)) continue;
        if (p.value > best.value || (p.value == best.value && p.id < best.id)) best.value = p.value, best.id = p.id;
    }
    return Token{best.id == kNoId ? 0 : best.id, false};
}

// ---------------------------------------------------------------------------------------- bytes to the host

// What the host reads of one row, over all ranks; `value_bytes` is the size of one logit.
inline uint64_t row_bytes(Pick pick, uint32_t vocab, uint32_t ranks, uint32_t value_bytes) noexcept {
    switch (pick) {
        case Pick::kArgmax: return 4u;
        case Pick::kTopK: return uint64_t(ranks) * kCandidates * (value_bytes + 4u);
        case Pick::kHost: break;
    }
    return uint64_t(vocab) * value_bytes;
}

// ---------------------------------------------------------------------------------------- one step size

struct StepPlan {
    Pick         pick = Pick::kHost;
    const char*  why  = nullptr;  // of kHost
    ArgmaxLayout lists;           // of kArgmax
};

// What a rank could do for the rows of `s` if all of them were greedy: a step's rows say nothing of their temperature.
inline StepPlan plan_step(const Shape& s, const Loaded& has, bool host_edits, bool on) noexcept {
    StepPlan p;
    if (pick_of({0.0f, 0, host_edits}, has, on) != Pick::kArgmax) {
        p.why = !on ? "the switch is off" : host_edits ? "the host changes the logits" : "no argmax kernel is loaded";
    } else if (plan_argmax(s, p.lists, p.why)) {
        p.pick = Pick::kArgmax;
    }
    return p;
}

}  // namespace banz::core::decoder::oncard
