// A dry run of a layout: which tensors each card would hold, worked out from a reference pack's tables and the layout,
// with no pack at that layout and no data read (banz/load/layout.hpp).
//
// The reference pack is any pack of the model whose tables say how every tensor is cut (shard_mode, shard_axis,
// global_shape): the live TP4 DeepSeek pack, or a TP4 Qwen4 pack. The dry run re-cuts each tensor for the layout:
//   rep           whole on every card (shared on purpose)
//   shard, fused  1 / world slice on every card along the stored axis
//   kv_rep_shard  one KV group per card, groups repeated over the cards when there are more cards than groups
//   ep            one whole expert on card id % world (a Whole expert layout), or sliced like `shard` (a Sliced one)
// and checks the result covers every tensor exactly once (or on purpose) and that nothing is missing.
#pragma once

#include "banz/load/layout.hpp"
#include "banz/load/plan_card.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace banz::load {

struct RefTensor {
    std::string          name;
    std::string          mode;      // "rep", "shard", "fused2", "fused3", "kv_rep_shard", "ep"
    int32_t              axis = -1;
    std::vector<int64_t> global;    // the whole tensor's shape
    uint64_t             unit = 0u; // kv_rep_shard: extent along `axis` of one card's group in the reference pack
    uint64_t             numel = 0u;       // of the reference entry
    uint64_t             nbytes = 0u;      // of the reference entry
    uint64_t             entry_numel = 0u; // numel of the reference entry's own shape
    int64_t              expert = -1;      // the expert id in the name, or -1
};

// The tensors of every rank file of the pack folder, each once (the first rank file that lists it).
bool read_reference(const std::string& pack_dir, std::vector<RefTensor>& out, std::string* err);

struct DryRun {
    Layout                                                   layout;
    ExpertSplit                                              experts = ExpertSplit::BySpec;
    std::vector<std::map<std::string, std::vector<int64_t>>> held;       // per card: tensor name -> its shape there
    std::vector<uint64_t>                                    card_bytes; // per card
    uint64_t                                                 on_purpose = 0u; // tensors held whole on more than one card
};

// Cuts every reference tensor for `layout`. False with the tensor and the cause when one cannot be cut (an axis that does
// not divide, experts that do not divide over the cards) or, when `enforce_spec`, the layout is not in the spec's
// supported_tp. With enforce_spec off it answers whether the cut is possible at all, whatever the spec says.
bool dry_run(const std::vector<RefTensor>& ref, const LoadSpec& spec, const Layout& layout, bool enforce_spec, DryRun& out,
             std::string* err);

// Every reference tensor is on at least one card, slices tile their tensor exactly, a whole expert is on exactly one card.
bool check_coverage(const std::vector<RefTensor>& ref, const DryRun& run, std::string* err);

// The dry run against a real pack at that layout: the same tensors with the same shapes on every card. `compared` counts
// the tensor placements checked.
bool same_as_pack(const DryRun& run, const std::string& pack_dir, uint64_t* compared, std::string* err);

} // namespace banz::load
