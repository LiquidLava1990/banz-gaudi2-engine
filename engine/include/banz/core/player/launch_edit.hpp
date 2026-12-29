// SPDX-License-Identifier: Apache-2.0
// What a variant (variant.hpp) does to the launches of a recorded step, and where a buffer finds room in on chip memory.
// Core, any model: it sees launches and addresses only.
#pragma once

#include "banz/core/chain/step_list.hpp"
#include "banz/core/player/variant.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::player {

struct KernelAt {
    uint64_t va = 0u, hash = 0u;
    bool     small_vlm = false;
};
struct Kernels {
    std::map<uint64_t, std::string>                          names;   // of the kernels a step launches, by address
    std::map<std::pair<std::string, std::string>, KernelAt> builds;  // {name, tag}
};

// The change of single launches: another build, another box, a launch left out, or the memory of a matrix job written on it
// ("stream b2b": the compiler drops a barrier only between jobs that both carry it). One object a recording.
class LaunchEdit {
public:
    LaunchEdit(const Variant& v, const Kernels& kernels);
    // False: the launch is left out.
    bool     operator()(ge::ChainOpSpec& op);
    // The first change that found no launch; empty: each found some.
    std::string idle() const;
    uint32_t    changed() const noexcept;
    bool        any() const noexcept { return !edits_.empty(); }
private:
    struct Edit {
        const Variant* v = nullptr;
        uint32_t       changed = 0u;
    };
    static bool edits(const Variant& v) noexcept {
        return v.kind == Kind::kKernel || v.kind == Kind::kBox || v.kind == Kind::kDrop || marks(v);
    }

    static bool marks(const Variant& v) noexcept { return v.kind == Kind::kStream && v.what == "b2b"; }
    static bool mark(ge::ChainOpSpec& op);
    static bool rebox(const Variant& v, ge::TpcLaunchParams& p);
    bool        apply(Edit& e, ge::ChainOpSpec& op) const;

    std::vector<Edit> edits_;
    const Kernels&    kernels_;
};

// The memory a launch may touch, reads and writes alike; false when a tensor or matrix job does not tell.
bool touched(const ge::ChainOpSpec& op, std::vector<chain::StepListRange>& out);

// A buffer to be moved. Its launches were recorded with the address `from`, which nothing else of the step is near.
struct Moved {
    std::string name;
    uint64_t    from = 0u, bytes = 0u;
    uint64_t    to = 0u;  // where it goes
};
// Finds each buffer a place in [lo, hi) that no other launch touches from the buffer's first launch to its last, the
// highest one there is. False: `why` names the rule that forbids it.
bool place_moved(const std::vector<chain::StepListPiece>& step, uint64_t lo, uint64_t hi, std::vector<Moved>& all,
                 std::string& why);

// Whether each buffer has its place to itself from its first launch to its last. `aside`: the step recorded with every buffer at `from`;
// `placed`: the same launches with it at `to`. False: `why` names two that share bytes at the same time.
bool places_hold(const std::vector<chain::StepListPiece>& aside, const std::vector<chain::StepListPiece>& placed,
                 const std::vector<Moved>& all, std::string& why);

// What the launches of a step offer to change; `largest` keeps the largest box a kernel has had at any step size so far.
using LargestBoxes = std::map<std::pair<std::string, uint32_t>, uint32_t>;
void note_boxes(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, LargestBoxes& largest);
void read_facts(const std::vector<chain::StepListPiece>& step, const Kernels& kernels, const LargestBoxes& largest,
                Facts& out);

}  // namespace banz::core::player
