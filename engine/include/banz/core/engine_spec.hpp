// Core engine spec: what banz_engine reads before it picks a backend. The model spec names the family (the backend
// key) and the card layouts it supports; the layout (TP1, TP2, TP4, TP8, EP4, EP8, any world) is data from the spec
// and the command line, never a fixed card count. No model names here: every model fact comes from the spec file.
#pragma once

#include "banz/core/parts_registry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ge {
struct ModelGraphSpec;
}

namespace banz::core {

// The engine's own flags; every other argument goes to the backend unchanged.
//   --model-spec FILE  required, also passed on
//   --layout TP4|EP8   engine only: the layout by name
//   --ep N             engine only: EP over N cards
//   --tp N             the world; passed on as the backend's world flag
//   --firmware-dir DIR engine only: our engine firmware folder (default: the front's)
//   --firmware-manifest FILE  engine only: the sha256 manifest a release names (default: the compiled one)
struct EngineArgs {
    std::string              spec_path;
    std::string              layout;  // as given, empty when not
    uint32_t                 tp = 0u;
    uint32_t                 ep = 0u;
    std::string              firmware_dir;
    std::string              firmware_manifest;
    std::vector<std::string> rest;    // backend arguments in order, --model-spec and --tp among them
};

bool parse_engine_args(const std::vector<std::string>& args, EngineArgs& out, std::string* err);

// "TP4", "EP8" (either case), any world of 1 or more; EP needs at least 2.
bool parse_layout(const std::string& text, LayoutKey& out, std::string* err);

// The spec's facts banz_engine needs.
struct SpecFacts {
    std::string           model_id;
    std::string           family;
    std::vector<uint32_t> supported_worlds;  // sharding.supported_tp; empty: any
    uint32_t              default_world = 1u;
    bool                  experts_whole = false;  // sharding.ep_mode places each expert whole on one card
};

SpecFacts spec_facts(const ge::ModelGraphSpec& spec);
bool      load_spec_facts(const std::string& path, SpecFacts& out, std::string* err);

// The layout: --layout, else --ep, else --tp or the spec's default world with the spec's expert placement (EP when
// the spec keeps experts whole and the world is 2 or more). Refused when the spec does not support the world or two
// flags disagree.
bool resolve_layout(const SpecFacts& spec, const EngineArgs& args, LayoutKey& out, std::string* err);

}  // namespace banz::core
