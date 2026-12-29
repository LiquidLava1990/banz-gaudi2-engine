// SPDX-License-Identifier: Apache-2.0
// A planned step size of a rank recorded, placed and laid into chains in another form than today's: other places for its buffers,
// another order, other waits, other kernel builds, boxes, streams and submits (core/player). One implementation for the bench that
// tries forms (step_bench.hpp) and for the rank that runs the one a file names (step_forms.hpp). Runs only when asked to compare. Model free.
#pragma once

#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/player/launch_edit.hpp"
#include "banz/core/player/place_names.hpp"
#include "banz/core/player/play.hpp"
#include "banz/core/player/step_file.hpp"
#include "banz/core/player/step_rules.hpp"

#include <memory>
#include <string>
#include <vector>

namespace banz::core::decoder {

class StepFormer {
public:
    // Both outlive it.
    StepFormer(DecoderRank& rank, const LaunchPort& port);

    // Puts another build of a kernel on the card. False when the rank has no such kernel.
    bool place_kernel(const std::string& name, const std::string& tag, const ge::TpcKernelImage& img, std::string* err);
    uint64_t kernel_va(const std::string& name, const std::string& tag) const;
    // The kernels by address, and the other builds.
    const player::Kernels& kernels() const noexcept { return kernels_; }

    // The form made last by the rules or from a file: its groups and waits, and what a rule was refused for. Empty for others.
    struct Built {
        player::StepPlan plan;
        player::RuleLog  log;
        uint32_t         groups = 0u, waits = 0u, launches = 0u;  // waits: signals the groups look at, all together
        uint32_t         more = 0u;  // launches the step has beside the file's (player::plan_of_lines)
    };
    const Built& built() const noexcept { return built_; }

protected:
    using Places = std::vector<player::Moved>;
    struct Asked {  // a form taken apart
        player::Variant  record;  // how the step is recorded and compiled; of a file: what the file says
        player::RuleAsk  rules;
        player::StepFile file;
        bool             from_file = false;
        bool             more = false;  // of a file: the step may have launches of its own beside the file's
        std::vector<std::string> moves;
        uint32_t         room = 0u;
        bool             spare = false;  // a move that finds no room on chip is left out, not the whole form
    };
    bool        take_apart(const player::Variant& v, Asked& out, std::string& illegal) const;
    // Places the asked buffers and says what of the ask this card lacks.
    bool        ready(const Asked& a, Places& moved, std::string& illegal);
    bool        places_proved(const Asked& a, const Places& moved, std::string& illegal);
    bool        places_asked(const Asked& a, Places& out, std::string& illegal);
    bool        chip_places(const Asked& a, Places& chip, std::string& illegal);
    bool        room_places(uint32_t layers, Places& out, std::string& illegal);
    bool        file_places(const player::StepFile& f, Places& out, std::string& illegal, bool room = true);  // room false: aside only
    bool        hold_room(uint64_t bytes, std::string& illegal);
    Places      all_buffers() const;  // those a layer owns: nothing outside the step reads or fills them
    bool        kinds_of(const player::Variant& record, std::vector<std::string>& out, std::string* err);
    bool        plan_of(const Asked& a, const Places& moved, const std::vector<chain::StepListPiece>& step, std::string& illegal);
    ChainForm   laid(const Asked& a, const Places& moved);
    player::PlaceNames places(const Places& moved) const;  // the memory the step touches, by name

    // Runs of a form or of today's chains over the step's rows, and all they leave: logits and chat memory.
    bool put_tokens(const std::vector<StepRow>& rows, bool others, std::string* err);
    static bool timed_run(StepChains& chains, ChainLink& link, double& ms, std::string* err);
    bool outputs(const std::vector<StepRow>& rows, uint32_t logit_rows, player::Outputs& out, std::string* err);
    std::vector<std::pair<uint64_t, uint64_t>> written_pages(const std::vector<StepRow>& rows) const;

    void      learn_kernels();
    bool      record(const player::Variant& v, const Places& moved, bool placed, StepRecorder& rec, std::string* err);
    RecordHow how_of(const player::Variant& v, player::LaunchEdit& edit, bool plain = false) const;  // plain: one group a launch
    bool      tiles_of(const player::Variant& v, std::string& illegal);

    DecoderRank&                     rank_;
    const LaunchPort&                card_;
    DecoderRank::Shape*              step_ = nullptr;  // the step size at hand
    player::Kernels                  kernels_;
    std::unique_ptr<MatrixAttention> tiles_;  // of a form's own tiles
    Built                            built_;
    player::Prices                   prices_;
    uint64_t                         room_va_ = 0u, room_bytes_ = 0u;  // where buffers with memory of their own lie
    bool                             rooms_stay_ = false;  // a larger room leaves the ones before in place: forms made there still run
    uint64_t                         rooms_bytes_ = 0u;    // of all rooms held
};

}  // namespace banz::core::decoder
