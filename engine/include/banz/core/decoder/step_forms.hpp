// SPDX-License-Identifier: Apache-2.0
// The forms a tuner wrote down (core/player/step_file.hpp), run by the rank itself: a step size whose recorded launches are those of a
// file gets the file's form when its chains are built at the start: places of buffers, order, waits, kernel builds, boxes, streams
// and submits. Every form is proved before it is taken: no launch missing, no place shared, each launch waits for all it needs.
// Anything else leaves the step size as it is today, with one line that says why; no form is taken in part. Model free.
//
// The folder: any number of files "<name>.txt" whose first line is "foundry 1" (others are passed over), and the kernel builds they
// name as builds/<tag>/<kernel>.o. Launches the file does not have (a drafter's, beside the step) keep their place between the others.
//
// A step size no file has the launches of gets the changes a file was made by ("says"), worked out on its own launches by the rules of
// core/player/step_rules.hpp and proved the same way: those of the nearest file, a prompt piece's for prompt pieces. A rule that names a
// launch the step does not have is skipped and said. Larger boxes are left out (a kernel's own memory was only tried at the file's size),
// and so is a move that finds no room on chip. Nobody has timed such a form: step_forms_check() does, at the start, on the card.
#pragma once

#include "banz/core/decoder/step_former.hpp"
#include "banz/core/decoder/step_form_key.hpp"

#include <memory>
#include <string>
#include <vector>

namespace banz::core::decoder {

// BANZ_CORE_DECODER_STEP_FORMS=<folder>, empty when unset (off, the default).
std::string step_forms_folder();
// BANZ_CORE_DECODER_STEP_FORMS_CHECK, off by default. 1: each form runs once at the start beside today's chains, over the same rows, and
// is only kept when it leaves the same bytes. fast: and when its shortest run is not longer than today's.
enum class StepFormCheck : uint8_t { kOff, kBytes, kFast };
StepFormCheck step_forms_check() noexcept;

class StepForms final : private StepFormer {
public:
    // Reads the folder and puts the builds its files name on the card. Null: nothing in it can be used, `why` says what is wrong. A file
    // that cannot be read or lacks a build is left out with a line of its own.
    static std::unique_ptr<StepForms> open(DecoderRank& rank, const LaunchPort& port, const std::string& folder, std::string& why);

    // The chains of the step size `s` in the form of the first file that has its launches, else by the rules of the nearest. False: `s`
    // has no chains yet and gets today's; a line on stderr says why. `rows`: the step's, as they run; no chat may have rows yet.
    bool build(DecoderRank::Shape& s, ChainLink& link, const std::vector<StepRow>& rows);
    // The line of a step size that is met first by a step: a form takes too long to build there.
    void too_late(const DecoderRank::Shape& s) const;
    size_t size() const noexcept { return forms_.size(); }

private:
    struct Form {
        std::string name;
        Asked       ask;
        Asked       rules;  // what the file was made by, without its larger boxes
        uint32_t    rows = 0u, logit_rows = 0u;
    };
    using StepFormer::StepFormer;
    static constexpr uint32_t kCheckRuns = 3u;

    bool add(const std::string& folder, const std::string& name, const std::string& text, std::string& why);
    bool place_builds(const std::string& folder, const Asked& ask, std::string& why);
    bool fits(const Form& f, Places& moved, std::string& why);
    // The chains of `s` by a form whose launches are known to be there.
    bool make(const Asked& ask, DecoderRank::Shape& s, ChainLink& link, std::string& why);
    bool rules_of(Form& f, std::string& why) const;
    static void read_size(Form& f);
    std::vector<const Form*> nearest(const DecoderRank::Shape& s) const;
    std::string skipped(const Asked& a);
    bool played(StepChains& chains, ChainLink& link, const std::vector<StepRow>& rows, player::Outputs& others, player::Outputs& out, double& ms, std::string& why);
    bool checked(DecoderRank::Shape& s, ChainLink& link, const std::vector<StepRow>& rows, std::string& why);
    bool taken(const DecoderRank::Shape& s, const Form& f, const char* how, const std::string& without) const;

    std::vector<Form> forms_;
    StepFormCheck     check_      = StepFormCheck::kOff;
    bool              by_rows_    = false;
    uint32_t          row_bucket_ = 0u;
};

}  // namespace banz::core::decoder
