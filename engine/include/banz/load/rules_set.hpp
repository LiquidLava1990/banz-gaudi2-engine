// Naming rules of the pack families the engine loads today, and the spec adapter (banz/load/plan_card.hpp).
//
// The planner holds no model name; these are the data it is given. They are what the model spec cannot say yet (the
// spec parser reads no tensor names), kept in one place so the entry that starts a model picks a set by the spec's
// family, and so a new family is a new set, not a change to the planner. Each set names its source of truth.
#pragma once

#include "banz/load/plan_card.hpp"

#include <string>

namespace ge {
struct ModelGraphSpec;
}

namespace banz::load {

// What the planner reads of a parsed model spec.
LoadSpec load_spec_of(const ge::ModelGraphSpec& spec);

// Qwen4 35B-A3B packs (the TP1 runner's loader, tools/banz_qwen4_runner.cpp load_weights_transposed).
LoadRules rules_qwen4();

// The one draft layer of the same packs (names under "mtp."), loaded on demand by both runners.
LoadRules rules_draft_layer();

// DeepSeek V4.1 1214 packs (addons/dsv41/src/load/dsv41_upload.cpp): own window, shared expert pieces of every rank.
LoadRules rules_dsv41();

} // namespace banz::load
