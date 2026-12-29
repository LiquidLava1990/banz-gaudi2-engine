// Plans the card image of one rank from a pack, a model spec and a layout (banz/load/image_plan.hpp).
//
// The planner is driven by three inputs and holds no model name:
//   LoadSpec   what the model spec says: dims, supported layouts, sharding rules, which layers are recurrent.
//   LoadRules  naming conventions of one pack family, as data (templates with {L} for a layer and {E} for an expert).
//   LoadOptions switches: which derived tables the runner wants, expert order, shared host tables, rates.
// Which transform a tensor gets follows from the pack table: header flags, tensor presence and stored shapes.
#pragma once

#include "banz/load/image_plan.hpp"
#include "banz/load/layout.hpp"
#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::load {

struct LoadSpec {
    std::string              model_id;
    std::vector<uint32_t>    supported_tp;
    std::string              ep_mode; // the spec's own expert placement
    uint32_t                 layers  = 0u;
    uint32_t                 hidden  = 0u;
    uint32_t                 experts = 0u; // routed experts
    uint32_t                 expert_inter = 0u;
    std::vector<uint32_t>    recurrent_layers;
    std::vector<std::string> column_parallel;
    std::vector<std::string> row_parallel;
    std::vector<std::string> replicated;
    std::vector<std::string> host_ram_only;
};

// How one routed expert's tensors are named in the pack; "{L}" is the layer, "{E}" the expert. An empty `gate` means
// the pack's experts are placed as stored (no fused expert region).
struct ExpertNames {
    std::string gate, up, down;
    std::string gate_scale, up_scale, down_scale;
    std::string c2_gate_up_scale, c2_down_scale; // one tensor a layer holding every expert's pre-packed scales
};

enum class PrepKind : uint8_t {
    ConvT,  // [channels, taps] BF16 stored, wanted [taps, channels]
    F32Vec, // 32 values, BF16 or F32 stored, wanted F32
};

struct PrepItem {
    std::string name; // template, "{L}" the layer
    PrepKind    kind = PrepKind::ConvT;
    bool        per_card = false; // a vector stored whole on every card of which each card takes its 1 / world part
};

// Two dense tensors a kernel reads as one table: when the pack does not place `second` straight behind `first`, the dense
// region gets one more block `name` holding both.
struct JoinRule {
    std::string name, first, second; // templates, "{L}" the layer
};

// A pair of per-layer square-ish tables the runner wants transposed or split (the hyper-connection mixers).
struct PairRules {
    std::vector<std::string> per_layer_up;   // templates with {L}, one block per layer and entry
    std::vector<std::string> per_layer_down;
    std::vector<std::string> final_up;       // single tensors
    std::vector<std::string> final_down;
};

struct LoadRules {
    // Stored region: which pack tensors are plain dense blocks (the rest is placed by the rules below or not at all).
    weights::NameFilter dense_skip;
    std::vector<std::string> dense_first;      // templates placed ahead of the rest when opts.dense_first_on: those without
                                               // "{L}", then layer by layer; a name the pack lacks is passed over
    std::vector<JoinRule>    joins;            // only with opts.dense_blocks
    // The files of other ranks whose tensors every card also loads (name prefixes with {L}), as pieces.
    std::vector<std::string> own_prefixes;     // empty: every tensor of the rank file
    std::vector<std::string> foreign_prefixes; // templates with {L}; read from the other ranks' files
    std::vector<uint32_t>    window_layers;    // layers the prefix templates range over; empty: all spec layers
    ExpertNames              experts;
    std::vector<PrepItem>    prep_once;          // placed once, before the layer entries
    std::vector<PrepItem>    prep_recurrent;     // per recurrent layer
    PairRules                pairs;
    std::string              lm_head;            // tensor name; empty: no head table
    std::vector<std::string> host_table_files;   // files of the pack folder kept in host RAM, zero card memory
    uint32_t                 rope_row_bytes = 0u; // bytes of one position of the rotary table; 0: none
};

struct LoadOptions {
    bool     c2_scales          = true;   // place the pre-packed expert scales when the pack carries them
    bool     transpose_pairs    = true;   // the transposed up mixers
    bool     split_down_pairs   = false;  // the K split down mixers
    bool     quantize_pairs     = false;  // the FP8 mixer pairs (sized only)
    bool     quantize_head      = false;  // the FP8 head (sized only)
    uint32_t rope_positions     = 0u;     // rotary table length; with rope_row_bytes sizes the table
    bool     shared_host_tables = true;   // one mapping of the host tables for every rank of the host
    bool     dense_blocks       = false;  // place the rank file's dense tensors one by one on the block grid, as a made
                                          // region a runner streams into its own memory (default: a stored region)
    bool     dense_first_on     = false;  // rules.dense_first ahead of the rest (needs dense_blocks)
    bool     tp_sharded_moe     = false;  // the pack's layer experts are 1 / world slices (its moe_layout says so)
    std::vector<uint32_t> expert_order;   // slot i holds expert expert_order[i]; empty: expert order as stored
    uint64_t staging_slot_bytes = 4ull << 20;
    uint32_t staging_slots      = 2u;
    double   h2d_bytes_per_s    = 3.59e9; // planned copy rate (today's loader, measured warm)
};

struct PlanInput {
    std::string         pack;   // pack folder (manifest.json beside the rank files)
    uint32_t            rank = 0u;
    Layout              layout;
    LoadSpec            spec;
    LoadRules           rules;
    LoadOptions         opts;
    weights::HbmBudget  budget;
};

// Plans every region and block of rank `in.rank`. False with the cause for a layout the spec does not support, a pack
// cut for another world, a missing or misshapen tensor, or an image the card cannot hold; nothing is copied either way.
bool plan_card_image(const PlanInput& in, ImagePlan& out, std::string* err);

// Each template with "{L}" once for every layer in `layers` (in order); a template without it once as it is.
std::vector<std::string> expand_prefixes(const std::vector<std::string>& templates, const std::vector<uint32_t>& layers);

// "@r<rank>": the suffix a tensor read from another rank's file carries in the plan and in the bound name map.
std::string piece_suffix(uint32_t rank);

// The host tables of a pack folder: each of `files` that exists and is not empty, in order.
std::vector<HostTable> find_host_tables(const std::string& pack_dir, const std::vector<std::string>& files, bool shared);

// Host RAM the tables take for `ranks` ranks of one host: shared tables once, the others once per rank.
uint64_t host_tables_total(const std::vector<HostTable>& tables, uint32_t ranks);

// Seconds the plan expects the copy to take at in.opts.h2d_bytes_per_s, host-side transforms not counted.
double planned_copy_seconds(const ImagePlan& plan, double h2d_bytes_per_s);

} // namespace banz::load
