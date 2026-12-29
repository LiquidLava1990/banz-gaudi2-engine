#pragma once
// Shape planner (graph compiler seat 1), the autotune family's shape picker. From the chat counts to serve, the
// rows a chat (1 plus drafts), a cost table of one step by rows and the card layout, it picks the padded row
// buckets, the warm set, the matrix engine attention threshold and the large expert tile threshold with the least
// loss of tokens a second a chat over all counts, within memory and boot limits, and lists the holes: counts that
// lose more than a set share against the best bucket, path, tile and draft option the engine allows.
//
// Same rule as autotune_cache.hpp: answers never change silently. A (bucket, attention path, expert tile) shape
// outside today's plan needs the bit-exact gate before live, so the planner returns the best plan for 0, 1, 2 ...
// new shapes. Pure CPU, no model names: everything comes from the layout and the cost table.
//
// The cost table's parts are figures taken on one layout. Parts say what shrinks them: the dense split (heads and
// dense matrices) or nothing (copied work), and may carry a factor by context a chat (KV positions). Routed experts
// follow the distinct experts a card, which scale with the expert split, and the expert slice a card computes. The
// exchange between cards is computed for the asked layout from operations a step, bytes a row, latency and link
// rate. Today's plan (buckets, attention and tile thresholds) and measured whole steps are data a layout: a
// measured step answers on its own layout and context; elsewhere a step is the model plus the measured residual of
// its bucket on that layout (or the table's layout), or the median residual.

#include "banz/shape_plan.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::shapes {

// Piecewise linear in x; outside the points the end segment's slope carries on, never below 0.
struct Curve {
    std::vector<double> x;
    std::vector<double> y;
    double at(double v) const noexcept;
};

enum class Follows : uint8_t { Bucket, Rows };  // padded rows or real rows
enum class Scale : uint8_t { Copied, Dense };   // what shrinks a part when more cards split it
enum class Tile : uint8_t { Small = 0, Large = 1 };

struct Part {
    std::string name;
    Follows     follows = Follows::Bucket;
    Scale       scale   = Scale::Copied;
    Curve       ms;
    Curve       pos;  // factor by context a chat, 1 at the table's reference context; empty: none
};

// Routed experts at the table's layout: ms of one distinct expert on one card summed over the layers, the slowest
// card's share above the mean, the distinct experts a card by real rows, and (optional) the factor on the expert
// term by real rows when the large expert tile runs. Without `large_tile` the tile threshold stays today's.
struct ExpertCost {
    double total         = 0.0;
    double ms_per_expert = 0.0;
    double imbalance     = 0.0;
    Curve  distinct;
    Curve  large_tile;
};

// Exchange between cards: operations a step, payload bytes a padded row, fixed latency of one operation (us) and
// the rate of one link (GB/s). One operation moves 2 x payload / cards over the links of each card.
struct ExchangeCost {
    double per_step      = 0.0;
    double bytes_per_row = 0.0;
    double latency_us    = 0.0;
    double link_gbps     = 0.0;
};

// Rows a chat (1 plus drafts), tokens a chat keeps a step, and the host and drafter ms a step by chats.
struct DraftOption {
    std::string name;
    uint32_t    rows_per_chat   = 1u;
    double      tokens_per_step = 1.0;
    Curve       host_ms;
};

// Repeats of one step (same layout, bucket, rows, context, attention path, and both measured or both estimates)
// answer with their mean only when the largest is at most this share above the smallest; farther apart the table
// is refused, naming both sources. A measured step answers over an estimate of the same step.
inline constexpr double kRepeatShare = 0.05;

// A whole step on a card or the step builder's estimate, and where it came from: "line N" plus the `source=` word
// for a parsed table, the caller's words for a table built in code.
struct MeasuredStep {
    StepCostPoint step;
    std::string   source;
};

struct CostTable {
    Layout                     layout;  // where the parts were taken
    double                     fixed_ms = 0.0;
    std::vector<Part>          parts;
    Part                       attn_tpc;
    Part                       attn_mme;
    std::vector<uint32_t>      mme_buckets;  // buckets whose attention can run on the matrix engine
    ExpertCost                 experts;
    ExchangeCost               exchange;
    std::vector<DraftOption>   drafts;
    std::vector<MeasuredStep>  measured;      // whole steps, each on its own layout and context
    std::vector<BucketCost>    bucket_costs;  // per bucket; 0 fields fall back to the defaults below
    double                     arena_bytes_per_row = 0.0;
    double                     warm_ms_per_bucket  = 0.0;
    std::vector<uint32_t>      allowed;       // buckets the engine can build, ascending
    std::vector<uint32_t>      fixed;         // always kept (prompt chunks), never searched
    std::vector<LayoutPlan>    live;          // today's plan a layout; its shapes passed the gate
};

// One chat count to serve: its weight in the loss, the draft options it may use, the one it uses today and the
// context a chat (0: the table's reference context).
struct CountTarget {
    uint32_t                 chats  = 1u;
    double                   weight = 1.0;
    std::vector<std::string> options;
    std::string              live;
    uint32_t                 positions = 0u;
};

// Limits and prices. The planner minimises loss + loss_per_gib x arena GiB + loss_per_boot_s x warm build seconds,
// so a bucket stays only when the step time it saves outweighs its card memory and start time.
struct Limits {
    uint64_t arena_bytes     = 0u;    // all kept buckets on one card, 0: no limit
    double   boot_ms         = 0.0;   // warm builds, 0: no limit
    uint32_t max_new_shapes  = 2u;
    double   hole_loss       = 0.05;  // a count losing more than this share is a hole
    double   draft_margin    = 0.01;  // another draft option replaces today's only above this gain
    double   loss_per_gib    = 0.0;   // price of a GiB of plan arena in loss points
    double   loss_per_boot_s = 0.0;   // price of a second of warm builds in loss points
};

// What one searched bucket of a plan is worth: the loss the plan would have without it (same thresholds) minus the
// plan's loss, what it costs to keep and to build at boot, and the chat counts whose steps run in it.
struct BucketValue {
    uint32_t              bucket      = 0u;
    AttnPath              attn        = AttnPath::Tpc;
    double                loss_saved  = 0.0;
    uint64_t              arena_bytes = 0u;
    double                warm_ms     = 0.0;  // 0 when the plan does not build it at boot
    std::vector<uint32_t> serves;
};

struct CountResult {
    uint32_t    chats     = 0u;
    uint32_t    positions = 0u;
    uint32_t    rows      = 0u;
    uint32_t    bucket   = 0u;
    uint32_t    launches = 1u;
    AttnPath    attn     = AttnPath::Tpc;
    Tile        tile     = Tile::Small;
    std::string option;
    double      step_ms         = 0.0;  // all launches
    double      host_ms         = 0.0;
    double      tok_s_chat      = 0.0;
    double      best_tok_s_chat = 0.0;
    double      loss            = 0.0;
    bool        measured        = false;
};

struct Hole {
    uint32_t    chats     = 0u;
    uint32_t    positions = 0u;
    double      loss      = 0.0;
    std::string why;
};

struct PlanChoice {
    ShapePlan                plan;
    uint32_t                 new_shapes    = 0u;  // shapes outside today's plan
    uint32_t                 draft_changes = 0u;  // counts whose draft option differs from today's
    double                   loss          = 0.0;
    double                   cost          = 0.0;  // loss plus the memory and start time prices
    uint64_t                 arena_bytes   = 0u;
    double                   boot_ms       = 0.0;
    std::vector<CountResult> counts;
    std::vector<Hole>        holes;
    std::vector<BucketValue> values;  // the searched buckets of the plan
};

struct PlanResult {
    PlanChoice              live;     // today's plan with today's draft options
    std::vector<PlanChoice> best;     // least cost with at most k new shapes, k ascending, cost falling
    std::string             refusal;  // empty on success
};

// Text form, one item a line, `#` starts a comment; NAME is a layout name (TP4, EP8, TP8EP4), default the table's:
//   layout cards=4 dense=4 expert=4
//   fixed ms=10.6
//   part name=N follows=bucket|rows scale=copied|dense pts=x:y,x:y [pos=x:y,...]
//   attn path=tpc|mme follows=bucket|rows scale=copied|dense pts=x:y,... [pos=x:y,...] [buckets=a,b,...]
//   experts total=E ms_per_expert=M imbalance=I distinct=x:y,... [large_tile=x:y,...]
//   exchange per_step=N bytes_per_row=B latency_us=L link_gbps=G
//   draft name=N rows=R tokens=T host=x:y,...
//   memory arena_bytes_per_row=B warm_ms=W
//   bucket_cost bucket=B [arena_bytes=A] [warm_ms=W]
//   allowed buckets=... | fixed_buckets buckets=...
//   live [layout=NAME] buckets=... warm=... attn_mme_min_rows=R [large_expert_tile_min_rows=R]
//   measured [layout=NAME] bucket=B rows=R [positions=P] attn=tpc|mme ms=M [source=WORD]
// A measured step's source is "line N" plus its WORD; repeats of one step that disagree refuse the table.
bool parse_cost_table(std::string_view text, CostTable& out, std::string* err);

// False, naming both steps' times and sources, when two repeats of one step of one kind are more than kRepeatShare
// apart. parse_cost_table and plan_shapes refuse such a table.
bool repeats_agree(const std::vector<MeasuredStep>& steps, std::string* why);

std::string layout_name(const Layout& l);  // TP4, EP8, TP8EP4
bool        parse_layout_name(std::string_view name, Layout& out);
bool        layout_ok(const Layout& l, std::string* why);

// Today's plan on `l`: its own entry, else the entry of the table's layout; nullptr when neither exists.
const ShapePlan* live_plan(const CostTable& t, const Layout& l);

// One step of `rows` real rows in `bucket` at layout `l` and `positions` context a chat with today's expert tile;
// `measured` tells whether a measured step answered.
double step_ms(const CostTable& t, const Layout& l, uint32_t bucket, uint32_t rows, AttnPath attn, bool* measured,
               uint32_t positions = 0u);

PlanResult plan_shapes(const CostTable& t, const Layout& l, const std::vector<CountTarget>& counts,
                       const Limits& lim);

// A plan line (buckets with their attention path, warm set, thresholds, new shapes, arena, boot, measured=k/n: the
// counts a measured step answers, the rest are estimates, loss, cost), one line a count (chats, rows, bucket,
// launches, path, option, step ms with M measured or E estimate, host ms, tok/s, best, loss), one line a searched
// bucket (loss saved, arena, warm build, counts served), the holes.
std::string format_choice(const PlanChoice& c);

}  // namespace banz::shapes
