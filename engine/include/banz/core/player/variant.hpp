// SPDX-License-Identifier: Apache-2.0
// The step player's variants (core, any model): each changes ONE thing of a recorded step (a list of launches,
// core/chain/step_list.hpp) between two runs of it, with no new start. A line of text a variant:
//
//   same                       nothing: what the clock alone does (the noise floor of the table)
//   kernel <name> <tag>        another build of a kernel, placed on the card before (<tag>: its folder's name)
//   box <name> <dim> half|double   the part of a launch one core takes at a time
//   order plain|levels|deps    launches one after another, joined by level, or waiting only for what they touch
//   submit <launches>          launches a submit holds
//   stream whole|b2b|start0    whole packets; no barrier between matrix jobs of disjoint memory; no turning of single boxes
//   cut <rows>:<outputs>[:<least bytes>]   matrix products in pieces side by side (decoder_joins.hpp MatrixCut)
//   tile <MiB>                 the attention's tiles laid out for so much on chip memory
//   move <buffer>              a buffer of every layer in on chip memory
//   room <layers>              every buffer of a layer in memory of its own, taken again after so many layers
//   split, late, waits, join, order tight|path     the rules of core/player/step_rules.hpp
//   file <path>                a form written down by an earlier start (core/player/step_file.hpp), played as it stands
//   <variant> + <variant> ..   all of them at once
//   drop <name>                a PLANTED FAULT: the kernel's first launch is left out; the player has to call it
#pragma once

#include "banz/mme_cache.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::player {

enum class Kind : uint8_t { kSame, kKernel, kBox, kOrder, kSubmit, kStream, kCut, kTile, kMove, kDrop, kRoom, kSplit, kLate, kWaits, kJoin, kFile, kStack };

struct Variant {
    Kind        kind = Kind::kSame;
    std::string text = "same";
    std::string what;           // the kernel, the buffer, or the word behind the kind
    std::string to;             // a kernel's tag
    uint32_t    dim = 0u;       // of a box
    bool        up  = false;    // a box twice as large, not half
    uint32_t    number = 0u;    // launches, MiB, layers, parts
    std::vector<Variant> parts;  // of a stack
};
// The parts of a stack, else the variant itself.
std::vector<const Variant*> parts_of(const Variant& v);

// False (err names the line) for anything but the forms above.
bool parse_variant(const std::string& line, Variant& out, std::string* err);
// The lines of a list; empty ones and those that start with # are left out.
bool parse_list(const std::string& text, std::vector<Variant>& out, std::string* err);

// What a recorded step offers to change.
struct Facts {
    struct Box {
        std::string kernel;
        uint32_t    dim = 0u;
        bool        half = false, twice = false;  // twice only up to a box this kernel has today at some step size
    };
    uint32_t                                         rows = 0u;
    std::vector<std::pair<std::string, std::string>> builds;    // {kernel, tag} of the kernels this step launches
    std::vector<Box>                                 boxes;
    std::vector<ge::MmeShapeKey>                     products;  // the matrix shapes, each once
    std::vector<std::string>                         buffers;   // by their name in a layer
    uint32_t                                         sram_mib = 0u;
    bool                                             tiles = false;  // the step has attention tiles
    bool                                             whole_step = true;  // false: a finished chain, its order and submits are set
    struct Work {
        std::string kind;          // of launches, the same in every layer
        uint32_t    launches = 0u;
        bool        matrix = false, parts = false;  // parts: it can be split
    };
    std::vector<Work>                                works;          // for the rules
    std::string                                      first_kernel;   // for the planted fault
};

// Every variant the facts allow: the two controls (same, drop) first, the kinds in turns, so that a list cut short by the
// clock still has some of each.
std::vector<Variant> automatic_list(const Facts& facts);

}  // namespace banz::core::player
