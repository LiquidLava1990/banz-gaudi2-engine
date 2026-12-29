// SPDX-License-Identifier: Apache-2.0
// A step's form as a file: launches by kernel name and buffer name, their groups and what each group waits for, no address.
// A fresh start records its own step, finds each line's launch in it by that text, and gets the same form; a launch that is
// missing, left over or cut otherwise refuses the file. Core, any model.
//
//   foundry 1
//   says <the variant it came from>
//   record <variant>             how the step is recorded: builds, cut, boxes, stream, submit; "same" for as it is
//   place <buffer> room|chip <offset>
//   group <groups it waits for>
//   job <part> | <launch text>   part "whole", or "base 0,24 grid 32,24 box 8,4 at 12"
//   end <launches>
#pragma once

#include "banz/core/player/step_rules.hpp"
#include "banz/core/player/step_text.hpp"

#include <string>
#include <vector>

namespace banz::core::player {

struct FilePlace {
    std::string buffer;
    bool        chip   = false;
    uint64_t    offset = 0u;
};
struct StepFile {
    std::string            says, record = "same";
    std::vector<FilePlace> places;
    struct Line {
        std::string part, launch;
    };
    std::vector<std::vector<uint32_t>> after;  // a group
    std::vector<std::vector<Line>>     groups;
};

bool read_step_file(const std::string& text, StepFile& out, std::string* err);
std::string step_file_text(const StepFile& f);

// The plan's lines. `today`: the recorded launches by origin. False: an address without a name.
bool lines_of_plan(const StepPlan& plan, const std::vector<Job>& today, const Kernels& kernels, const PlaceNames& places, StepFile& out,
                   std::string& why);
// The plan of the lines, over the launches of this start. Every launch of the file has to be there. `more` set: launches the file does
// not have (another part of the engine runs beside the step) each go in as a group of their own (add_launch), and it gets their
// number; null: one launch too many refuses the file.
bool plan_of_lines(const StepFile& f, const std::vector<Job>& today, const Kernels& kernels, const PlaceNames& places, StepPlan& out,
                   std::string& why, uint32_t* more = nullptr);

}  // namespace banz::core::player
