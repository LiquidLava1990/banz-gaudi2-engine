// Core parts registry: the interface a model part implements to turn one step shape into chain ops, and the card
// layout every part reads as data (CORE_RULES.md rule 2: TP1, TP2, TP4, TP8, EP4, EP8; no fixed card count, no rank
// list written out). The spec names a part's family; StepExecutor drives registered parts through StepOpHooks.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace banz {
struct OpDispatchRecord;
}  // namespace banz

namespace banz::core {

// How the routed experts sit on the cards: each expert's columns split over the tensor group (kSharded), or each
// expert whole on one card with the experts spread over the expert group (kWhole).
enum class ExpertPlacement : uint8_t { kSharded = 0u, kWhole = 1u };

// One rank's view of the card layout. What is split comes from the counts: a group of 1 means copied on every card.
struct CardLayout {
    uint32_t        world        = 1u;  // cards in the step
    uint32_t        rank         = 0u;  // this card, 0 .. world - 1
    uint32_t        tensor_ways  = 1u;  // cards that split attention heads and dense columns
    uint32_t        expert_ways  = 1u;  // cards the routed experts are spread over (kWhole) or split over (kSharded)
    ExpertPlacement experts      = ExpertPlacement::kSharded;

    bool attention_split() const noexcept { return tensor_ways > 1u; }
    bool dense_split() const noexcept { return tensor_ways > 1u; }
    bool experts_whole() const noexcept { return experts == ExpertPlacement::kWhole; }
};

// The layout families of CORE_RULES.md: TP splits everything over all cards; EP keeps attention and dense split over
// all cards and places every routed expert whole on one card.
enum class LayoutKind : uint8_t { kTensor = 0u, kExpert = 1u };

struct LayoutKey {
    LayoutKind kind  = LayoutKind::kTensor;
    uint32_t   world = 1u;
    bool operator==(const LayoutKey&) const noexcept = default;
};

// The layout of `rank` in `key`; false (with `err`) for a world of 0, a rank out of range, or EP on one card.
inline bool make_layout(LayoutKey key, uint32_t rank, CardLayout& out, std::string* err) {
    const auto refuse = [err](const char* why) {
        if (err != nullptr) *err = why;
        return false;
    };
    if (key.world == 0u) return refuse("card layout: world must be at least 1");
    if (rank >= key.world) return refuse("card layout: rank must be below world");
    if (key.kind == LayoutKind::kExpert && key.world < 2u) return refuse("card layout: EP needs at least 2 cards");
    out             = CardLayout{};
    out.world       = key.world;
    out.rank        = rank;
    out.tensor_ways = key.world;
    out.expert_ways = key.world;
    out.experts     = key.kind == LayoutKind::kExpert ? ExpertPlacement::kWhole : ExpertPlacement::kSharded;
    return true;
}

// Short name, e.g. "TP4" or "EP8", for reports and test output.
inline std::string layout_name(LayoutKey key) {
    return std::string(key.kind == LayoutKind::kExpert ? "EP" : "TP") + std::to_string(key.world);
}

// The six layouts every core part is tested on (CORE_RULES.md rule 7). A test list, not a limit: parts take any
// LayoutKey that make_layout accepts.
inline std::vector<LayoutKey> required_layouts() {
    return {{LayoutKind::kTensor, 1u}, {LayoutKind::kTensor, 2u}, {LayoutKind::kTensor, 4u},
            {LayoutKind::kTensor, 8u}, {LayoutKind::kExpert, 4u}, {LayoutKind::kExpert, 8u}};
}

// One step as a part sees it.
struct StepShape {
    uint32_t   rows           = 0u;  // decode rows of the step (padded bucket)
    uint32_t   prefill_tokens = 0u;
    uint32_t   chats          = 0u;
    uint32_t   draft_k        = 0u;
    CardLayout layout{};
    int32_t    layer          = -1;  // the layer of the run the part stands in for; -1: a run over several layers
    // A per record run (PartClaim::per_record): the record it stands for, read in place while the step runs;
    // nullptr for other runs.
    const ::banz::OpDispatchRecord* record = nullptr;
    // The engine group of the chain op before the run (0xFF: the run opens its chain). Set for build only; refuse
    // sees 0xFF.
    uint8_t prev_group = 0xFFu;
};

// What a part can take. `layouts` empty means every layout make_layout accepts.
struct PartBounds {
    uint32_t               max_rows           = 0u;  // 0: no limit
    uint32_t               k_align            = 1u;
    std::vector<LayoutKey> layouts;
    bool                   exact_vs_reference = false;  // same output bytes as the reference path
};

// Why a part cannot run a shape; empty reason means it can.
struct Refusal {
    std::string reason;
    bool        empty() const noexcept { return reason.empty(); }
};

// One model part that turns a step shape into chain ops.
class ChainPart {
public:
    virtual ~ChainPart() = default;
    virtual std::string_view name() const = 0;
    virtual PartBounds       bounds() const = 0;
    virtual Refusal          refuse(const StepShape& shape) const = 0;  // empty Refusal = can run
    // Appends the chain ops of `shape` to `out` (ops already in `out` stay as they are). The ops depend on `shape` and
    // on what the part was made with only: StepExecutor keeps the chain of a step's plan and launches it again
    // without a new build.
    virtual bool build(const StepShape& shape, std::vector<::ge::ChainOpSpec>& out, std::string* err) = 0;
    // The build options the chain of this part's ops compiles with: true with `opts` set, false (the default) for the
    // executor's own. Only a part that claims the whole step may set them (PartClaim::whole_step).
    virtual bool chain_options(::ge::ChainBuildOptions& opts) const {
        (void)opts;
        return false;
    }

    // Every rank's executor shares one registered part: StepExecutor holds this lock around each refuse and build, so
    // ranks stepping at once take the part one at a time.
    std::mutex& use_lock() const noexcept { return use_lock_; }

private:
    mutable std::mutex use_lock_;
};

// Registers `part` under `family` (the spec names the family). Parts of one family are tried in registration order.
void register_part(std::string_view family, std::unique_ptr<ChainPart> part);

// The records a part takes over in a step plan: those of layers [layer_begin, layer_end) whose op name, up to its
// first '/', is one of `op_names`. Consecutive claimed records form a run; with `per_layer` a new run starts at each
// layer (the part builds once a layer), without it one run spans the layers (the part builds once for all of them).
// With `whole_step` the part claims every record of the plan as one run (layers and names unused, the shape's layer
// -1): the step is the part's ops alone, and no other part shares it.
// With `per_record` each claimed record is a run of its own (the shape carries the record), and its build may add no
// op: the record is then absorbed into an op the part built at another record. `select`, when set, narrows the claim
// to the records it accepts (a part's own plan of which records it fuses). Neither goes with `whole_step`.
struct PartClaim {
    int32_t                  layer_begin = 0;
    int32_t                  layer_end   = 0;
    std::vector<std::string> op_names;
    bool                     per_layer   = true;
    bool                     whole_step  = false;
    bool                     per_record  = false;
    std::function<bool(const ::banz::OpDispatchRecord&)> select;
};

// One part the spec selects: its name, the registered part (nullptr when none of that name is registered for the
// family) and what it claims.
struct SelectedPart {
    std::string name;
    ChainPart*  part = nullptr;
    PartClaim   claim;
};

// The parts a spec selects for one family on one layout, read from the registry by the engine front (WP3) and handed
// to StepExecutor::install_parts. The registry keeps owning the parts.
struct PartsSelection {
    std::string               family;
    LayoutKey                 layout{};
    std::vector<SelectedPart> parts;
};

}  // namespace banz::core
