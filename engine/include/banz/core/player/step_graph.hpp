// SPDX-License-Identifier: Apache-2.0
// A recorded step as jobs that know which memory they read and write, and which earlier job each one has to wait for. The
// rules of the foundry (step_rules.hpp) change the jobs and their order; what they may do follows from this alone. Core,
// any model.
#pragma once

#include "banz/core/chain/step_list.hpp"
#include "banz/core/player/launch_edit.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::player {

// Memory of a tensor or of a part of it: all of [lo, hi), or, with a pitch, the first `row` bytes of every `pitch` from lo on.
struct Area {
    uint64_t lo = 0u, hi = 0u, pitch = 0u, row = 0u;
};
bool apart(const Area& a, const Area& b) noexcept;

struct Job {
    ge::ChainOpSpec   op{};
    std::vector<Area> reads, writes;
    bool              known  = false;  // false: it may touch anything
    uint32_t          origin = 0u;     // its place in the recorded list; the parts of one launch share it
    std::string       kind;            // the same in every layer: "<kernel>", with its weight or its mode; "matrix/<weight>"

    bool matrix() const noexcept { return op.engine_group != ge::kScalGroupTpc; }
};
// Whether the later one has to wait for the earlier one. The parts of one launch never wait for each other: the card runs
// the boxes of a launch in any order and side by side anyway.
bool meets(const Job& a, const Job& b) noexcept;

// Reads and writes of a job from its launch. `kernels` names the kernel, core/player/kernel_spans.hpp says what it does.
void find_areas(Job& j, const Kernels& kernels);

// The jobs of a recorded step in its order; `groups` gets the first job of each recorded group and the end.
std::vector<Job> jobs_of(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, std::vector<uint32_t>& groups);

// For each job the earlier ones it has to wait for. Those that wait through another are mostly left out.
using Before = std::vector<std::vector<uint32_t>>;
Before before_of(const std::vector<Job>& jobs);

// The last grid dimension with more than one place: the rows, for every kernel of kernel_spans.hpp.
uint32_t rows_dim(const Job& j) noexcept;
// A launch cut into `parts` along grid dimension `dim`, whole boxes each. False: `why` names the rule that forbids it.
bool split_job(const Job& j, uint32_t dim, uint32_t parts, const Kernels& kernels, std::vector<Job>& out, std::string& why);

}  // namespace banz::core::player
