// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_serve: the DeepSeek V4.1 1214 runner's request loop, card free so CPU tests drive
// it with a fake stepper. Supports protocol v1 (FIFO, one request at a time, max_slots == 1)
// and protocol v2 (continuous batching with enqueue/cancel and chunked prefill via BatchLoop).
// Parsing and frames are the core's (banz/core/stdio); sampling reuses banz/core/sampling/topk64.hpp.
// The 1214's effort lives in its rendered prompt, so the runner ignores reasoning_effort.
#pragma once

#include "banz/core/kv_host.hpp"
#include "banz/core/kv_host_regions.hpp"
#include "banz/core/kv_pages.hpp"
#include "banz/core/kv_pool_plan.hpp"
#include "banz/core/prewarm.hpp"
#include "banz/core/serve/runtime_serve.hpp"
#include "banz/core/serve/sched_switch.hpp"
#include "banz/core/step_rerun.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/tight_step_buckets.hpp"
#include "banz/dsv41_kv_quant.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_dsv41_vision.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <utility>

// The boot warm list (banz/core/prewarm.hpp): BANZ_DSV41_PREWARM_BUCKETS under BANZ_DSV41_BUCKETS and
// BANZ_DSV41_MAX_BATCH_BUCKET, its marks in BANZ_DSV41_PREWARM_MARKS.
namespace banz::core::prewarm {

inline const Names& names() noexcept {
    static constexpr Names kNames{"BANZ_DSV41_BUCKETS", "BANZ_DSV41_PREWARM_MARKS", "dsv41_prewarm_marks.tsv",
                                  "6,8,24,48,64,96"};
    return kNames;
}

}  // namespace banz::core::prewarm

namespace banz::dsv41 {
namespace prewarm = ::banz::core::prewarm;
}

// The chat page tables (banz/core/kv_pages.hpp, BANZ_UNIFIED_KV_POOL=1): pages of 128 tokens (ge::kDsv41KvBlockTokens),
// 400 KiB a page (128 tokens x 3,200 B over the 8 pools: 4 kv sources, 4 index key pools), and the host RAM tier.
namespace banz::dsv41 {

using KvPages = banz::core::KvPages<128u, 400ull * 1024ull>;

} // namespace banz::dsv41

namespace banz::dsv41::kvhost {

// The DeepSeek form of the core host RAM tier (engine/include/banz/core/kv_host.hpp, BANZ_DSV41_HOST_KV_GIB).
inline constexpr uint32_t kPageTokens = KvPages::kPageTokens;
using Store = banz::core::kvhost::Store<kPageTokens>;
using banz::core::kvhost::Dir;
using banz::core::kvhost::Job;
using banz::core::kvhost::kRestore;
using banz::core::kvhost::kSpill;
using banz::core::kvhost::Lane;
using banz::core::kvhost::page_bytes;
using banz::core::kvhost::page_pieces;
using banz::core::kvhost::PagedRegion;
using banz::core::kvhost::Piece;
using banz::core::kvhost::regions_fault;
using banz::core::kvhost::Queue;

} // namespace banz::dsv41::kvhost

// The KV shape for the core pool rules (banz/core/kv_pool_plan.hpp, BANZ_CORE_KV_POOL).
namespace banz::dsv41::core_kv {

using namespace ::banz::core::kv_plan;
inline constexpr const char* kPoolTokensEnv = "BANZ_DSV41_KV_POOL_TOKENS";

// One latent KV head copied on every card, the serve's own KV page (KvPages: 128 tokens of 3,200 B over the 8 pools),
// and 85 MiB of window rings a slot that do not grow with the context. `fp4_pages`: the 4 bit pages of
// BANZ_DSV41_KV_QUANT=1, 890 B a token, so the floor and the pool count what the card really holds.
inline banz::core::KvShape shape(bool fp4_pages = false) noexcept {
    banz::core::KvShape s{};
    s.page_tokens      = KvPages::kPageTokens;
    s.page_bytes       = fp4_pages ? uint64_t{kFp4PageBytes} : KvPages::kPageBytes;
    s.kv_heads         = 1u;
    s.slot_fixed_bytes = 85ull * 1024u * 1024u;
    return s;
}

// The shape of the pages this process serves with.
inline banz::core::KvShape serve_shape() noexcept { return shape(kv_quant_on()); }

}  // namespace banz::dsv41::core_kv

namespace banz::dsv41 {

// The read and write order hook, used by this model's runner and by the serve loop while it sits in this namespace.
namespace rw_hook = ::banz::core::serve::rw_hook;
// The serve loop's scheduler and the position ceiling of a sequence (the key index lifts the 512 top-k bound).
namespace sched = ::banz::core::serve::sched;
using ::banz::core::serve::resolve_max_positions;

}  // namespace banz::dsv41

// BANZ_DSV41_PREFIX_STOPS=1 (off by default): the serve loop's prefix stops (banz/core/serve/stops.hpp) with this model's
// switch, its measured reading speed and its own reasons to keep the stops off.
namespace banz::dsv41::prefix_stops {

using namespace ::banz::core::serve::prefix_stops;

inline constexpr const char* kEnvSwitch = "BANZ_DSV41_PREFIX_STOPS";
inline constexpr double      kRowsPerMs = 1.7;  // 8 chats of 34,581 tokens read one after another: 162 s (12-23)

inline constexpr const char* kDenseOnly =
    "the stops copy dense slot slices; unset BANZ_UNIFIED_KV_POOL and BANZ_DSV41_KV_QUANT";

inline bool on(const char* v) noexcept { return ::banz::core::sw::text_is_one(v); }
inline bool on() noexcept {
    static const bool v = on(std::getenv(kEnvSwitch));
    return v;
}

// Empty when the stops can run under `s` and `g`; else the one reason they stay off.
inline std::string setup_refusal(const Setup& s, const Gates& g) {
    return loop_refusal(s, g, {kDenseOnly, "BANZ_DSV41_BATCH_STEP", "BANZ_DSV41_PREFILL_CHUNK"});
}

}  // namespace banz::dsv41::prefix_stops

namespace banz::dsv41::serve {

// The scheduler hook points, which the core switch (banz/core/serve/sched_switch.hpp, BANZ_CORE_SCHED) implements.
using ::banz::core::serve::AdmitCall;
using ::banz::core::serve::SchedHooks;
using ::banz::core::serve::WriterRows;

namespace p3  = ::banz::core::stdio;
namespace mtp = banz::dsv41::mtp;

// The serve loop's core types (banz/core/serve: the step interface, the drafts and their accept, the pick),
// seen here under their old names while the loop itself sits in this namespace.
using namespace ::banz::core::serve;
static_assert(::banz::dsv41::kvhost::kPageTokens == kKvHostPageTokens, "the loop's host tier page");

constexpr int32_t  kEosId        = 1;      // <|end of sentence|>, config.json eos_token_id
constexpr int32_t  kThinkOpen     = 128821; // <think>
constexpr int32_t  kThinkClose    = 128822; // </think>
// The tokens that open a message the model did not write (the chat template's user turn, tool results included, and a
// system turn after the first): server/tests/fixtures/dsv41_1214_golden.jsonl ids.
constexpr int32_t  kUserTurnOpen   = 128803; // <|User|>
constexpr int32_t  kSystemTurnOpen = 128799; // <|System|>
constexpr uint32_t kMaxPositions  = 512u;   // default top-k bound when the indexer is off
constexpr const char* kModelName  = "deepseek_v4.1_flash_1214";

using Clock = std::chrono::steady_clock;

// An on or off switch by name (the core rule, SpecSwitches::parse_flag).
inline bool env_flag_enabled(const char* name, bool default_val) noexcept {
    return SpecSwitches::parse_flag(std::getenv(name), default_val);
}

// DeepSeek's draft switches for the core accept, read when a SpecDecoder starts.
inline SpecSwitches spec_switches() {
    return read_spec_switches({"BANZ_DSV41_SUFFIX_DRAFT", "BANZ_DSV41_SUFFIX_PER_CHAT", "BANZ_DSV41_PENALTY_DRAFTS",
                               "BANZ_DSV41_MTP_MAX_SLOTS", "BANZ_DSV41_SUFFIX_MIN_DRAFTS", "BANZ_DSV41_SUFFIX_MIN_EXPECTED",
                               "BANZ_DSV41_GOODPUT_K", "BANZ_DSV41_BUCKETS", "BANZ_DSV41_SUFFIX_MAX_MATCH",
                               "BANZ_DSV41_SUFFIX_MIN_MATCH"});
}

// The same switches for a runner whose steps launch at `launch_sizes` (rising). With BANZ_CORE_TIGHT_STEP_BUCKETS=1 the
// drafts fill up to those sizes: the ladder spec_switches() makes of the list alone knows no row edges, so it can hold
// sizes no step launches at, and a fill that stops at one of them leaves rows of the launch paid and empty. With the
// switch off, or no sizes given, nothing changes.
inline SpecSwitches spec_switches(std::span<const uint32_t> launch_sizes) {
    SpecSwitches sw = spec_switches();
    if (::banz::core::tight::on() && !launch_sizes.empty()) {
        sw.decode_buckets.assign(launch_sizes.begin(), launch_sizes.end());
    }
    return sw;
}

// The boot warm list `list` with every launch size up to `max_bucket` that is not one of `today` (rising): the finer
// sizes BANZ_CORE_TIGHT_STEP_BUCKETS=1 adds, so none of them builds a chain in a chat's step. A size the list names
// already stays once. An empty list (warming turned off) stays empty.
inline ::banz::core::prewarm::Parsed with_finer_sizes(::banz::core::prewarm::Parsed list, std::span<const uint32_t> today,
                                                      std::span<const uint32_t> launch_sizes, uint32_t max_bucket) {
    if (list.buckets.empty()) return list;
    for (const uint32_t b : launch_sizes) {
        const bool fine   = !std::binary_search(today.begin(), today.end(), b);
        const bool listed = std::find(list.buckets.begin(), list.buckets.end(), b) != list.buckets.end();
        if (b <= max_bucket && fine && !listed) list.buckets.push_back(b);
    }
    std::sort(list.buckets.begin(), list.buckets.end());
    return list;
}

// What a start runs beside the 4 bit KV pages of BANZ_DSV41_KV_QUANT=1.
struct KvQuantSetup {
    bool quant          = false;  // BANZ_DSV41_KV_QUANT=1
    bool split          = false;  // the read split (the session's Config::split)
    bool indexer        = false;  // --indexer-on-card 1
    bool mme_idx        = false;  // BANZ_DSV41_MME_IDX=1: reads 4 bit key pages too, so it refuses nothing
    bool attn_fp8       = false;  // BANZ_DSV41_MME_ATTN_FP8=1
    bool cascade_prefix = false;  // BANZ_DSV41_CASCADE_PREFIX_ATTN=1
};

// Empty when the start may run; else why not: the last two read stored KV rows as BF16, which 4 bit pages do not hold.
// The matrix key index (mme_idx) unpacks the pages, on the card's own indexer alone, which every start here needs.
inline std::string kv_quant_refusal(const KvQuantSetup& s) {
    if (!s.quant) return {};
    const bool bf16_reader = s.attn_fp8 || s.cascade_prefix;
    if (s.split && s.indexer && !bf16_reader) return {};
    return "BANZ_DSV41_KV_QUANT=1 needs --indexer-on-card 1, with BANZ_DSV41_MME_ATTN_FP8 and "
           "BANZ_DSV41_CASCADE_PREFIX_ATTN off";
}

static_assert(kMaxPositions == kShortPositions, "the refusal's key index note bound");
static_assert(mtp::kDefaultWindow == ::banz::core::drafts::kDraftTapRows, "the prompt rows that keep drafter taps");

// Opt-in flag enabling server-managed v2 radix prefix checkpoints (`prefix_checkpoints: true`).
// Default OFF until silicon-verified so existing deployments see zero behavior change.
inline bool radix_checkpoints_env_enabled() noexcept {
    return env_flag_enabled("BANZ_DSV41_RADIX_CHECKPOINTS", false);
}

// The runner's ready line: exact protocol v1 frame when `max_slots == 1 && !proto_v2`,
// otherwise protocol v2 announcing `max_slots` and continuous-batching capabilities.
inline std::string format_ready(uint32_t tp,
                                uint32_t max_slots = 1u,
                                bool proto_v2 = false,
                                std::optional<bool> prefix_checkpoints = std::nullopt,
                                uint32_t queue_room = 0u) {
    return format_loop_ready(kModelName, tp, max_slots, proto_v2, prefix_checkpoints.value_or(radix_checkpoints_env_enabled()),
                             queue_room);
}

// The runner's ready frame before its optional caps: format_ready over the clamped places, naming a queue room only
// while the prefix stops hold chats (`stops_on`), so with them off the bytes stay as before.
inline std::string ready_frame(uint32_t tp, uint32_t max_seqs, bool proto_v2, bool stops_on) {
    const uint32_t places = sched::clamp_slots(max_seqs);
    return format_ready(tp, places, proto_v2, std::nullopt, prefix_stops::queue_room_for(stops_on, places));
}

// BANZ_DSV41_PREFIX_REUSE=1: the loop reuses a slot's prefix in card memory (read once a process).
inline bool prefix_reuse_switch() noexcept {
    static const bool on = ::banz::core::sw::starts_one("BANZ_DSV41_PREFIX_REUSE");
    return on;
}

// BANZ_DSV41_MTP_PREFILL_GATE: no drafts in a step with at least this many prompt rows (0: none; read once a process).
inline uint32_t draft_prefill_gate_switch() noexcept {
    static const uint32_t gate =
        static_cast<uint32_t>(::banz::core::sw::text_number(std::getenv("BANZ_DSV41_MTP_PREFILL_GATE")).value_or(0ul));
    return gate;
}

// The core Inbox with DeepSeek's defaults: radix checkpoints from BANZ_DSV41_RADIX_CHECKPOINTS unless given, and its
// picture stage reader (the "vision_stage" path; a bad one is refused with the reader's error).
class Inbox : public ::banz::core::serve::Inbox {
public:
    explicit Inbox(Wire& wire, bool allow_v2 = false, std::optional<bool> allow_radix_checkpoints = std::nullopt)
        : ::banz::core::serve::Inbox(wire, allow_v2, allow_radix_checkpoints.value_or(radix_checkpoints_env_enabled())) {
        set_stage_reader(&::banz::dsv41::vision_cpu::stage_path_from_request);
    }
};

// The core loop with DeepSeek's token facts (end of sentence, thinking and turn opening tokens) and its loop
// switches.
class BatchLoop : public ::banz::core::serve::BatchLoop {
public:
    BatchLoop(BatchStepper& stepper, Wire& wire, ::banz::core::serve::Inbox& inbox, size_t vocab,
              ::banz::core::serve::sched::SchedConfig cfg)
        : ::banz::core::serve::BatchLoop(stepper, wire, inbox, vocab, cfg) {
        set_model_facts(::banz::core::serve::with_turn_opens(
            ::banz::core::serve::facts_last_token_thinking({kEosId}, kThinkOpen, kThinkClose),
            {kUserTurnOpen, kSystemTurnOpen}));
        set_prefix_reuse(prefix_reuse_switch());
        set_draft_prefill_gate(draft_prefill_gate_switch());
    }
};

// Protocol v1 loop: one request to its terminal frame. serve() returns false only when the stepper failed.
class Loop : public ::banz::core::serve::OneChatLoop {
public:
    Loop(Stepper& stepper, Wire& wire, const Inbox& inbox, size_t vocab, uint32_t max_positions = kMaxPositions)
        : OneChatLoop(stepper, wire, inbox, vocab, max_positions, {kEosId, kThinkOpen, kThinkClose}, "1214 runner") {}
};

} // namespace banz::dsv41::serve

// BANZ_CORE_SCHED in the runner's serve start: the core switch (banz/core/serve/sched_switch.hpp) with the loop settings
// this model's serve loop reads. The mode comes from banz::core::sched::read_start_mode, read before anything loads.
namespace banz::dsv41::core_start {

using namespace ::banz::core::serve::core_switch;

// The loop settings the core follows: the loop's row cap, the switches the loop reads (BANZ_DSV41_MTP_PREFILL_GATE stops
// drafts beside a prompt, BANZ_DSV41_MTP_MAX_SLOTS caps the drafting chats) and the bucket fill of `spec`.
inline ev::LoopSettings loop_settings(uint32_t launch_rows, const serve::SpecDecoder* spec = nullptr) {
    const auto       count = [](const char* name) { return ::banz::core::sw::in_range<uint32_t>(name, 0u, ~0u, 0u); };
    ev::LoopSettings l{};
    l.launch_rows   = launch_rows;
    l.drafts_beside = count("BANZ_DSV41_MTP_PREFILL_GATE") == 0u;
    l.mtp_max       = count("BANZ_DSV41_MTP_MAX_SLOTS");
    add_fill(l, spec);
    return l;
}

// The core KV pool copy beside the switch: the serve's own pool of `pool_tokens` tokens on `world` cards. False with
// `err` when the core refuses that pool; the line names the reason either way and the switch runs on (it only counts).
inline bool attach_pool(CoreSwitch& k, uint32_t world, uint64_t pool_tokens, std::string& err) {
    return banz::core::sched::attach_and_say(k, {core_kv::serve_shape(), core_kv::layout(world), pool_tokens}, err);
}

} // namespace banz::dsv41::core_start
