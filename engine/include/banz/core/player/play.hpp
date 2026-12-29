// SPDX-License-Identifier: Apache-2.0
// The step player (core, any model): runs one recorded step again and again on a card and changes ONE thing between the
// runs (variant.hpp), without a new start. A model's side hands in a Bench; everything here is host code.
//
// One variant: build its chains; run the base over OTHER inputs, so that no buffer, chat row or logit of the true step is
// left; put the true inputs back, run the variant once and hold what it leaves against the base, byte for byte; time it in
// turns with the base (b v v b, at least 20 runs a side); then the other inputs and the comparison once more. A variant
// whose results differ is not timed, unless they lie inside the caller's bar. A failed run ends the whole play: the card
// may hang, and nothing after it could be trusted.
#pragma once

#include "banz/core/player/variant.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::player {

// What a step leaves behind.
struct Outputs {
    std::vector<float>   values;      // logits, `width` a row
    uint32_t             width = 0u;
    std::vector<uint8_t> memory;      // the chat memory rows it wrote
};
struct Match {
    bool     equal     = false;  // every byte
    double   worst     = 0.0;    // largest distance of two values; infinite when one is not finite or a size differs
    uint32_t moved     = 0u;     // rows whose largest value is another word
    uint64_t bytes_off = 0u;     // of the chat memory
};
Match compare(const Outputs& base, const Outputs& got);

struct Times {
    std::vector<double> base, trial;  // ms, in the order they ran; two of each a block
};
struct Score {
    double   base_ms = 0.0, ms = 0.0;  // medians
    double   saved   = 0.0;            // median over the blocks of base less variant
    double   spread  = 0.0;            // half the way from the 10th to the 90th of a hundred of the blocks' differences
    uint32_t runs    = 0u;             // a side
    bool     beats   = false;          // saved is over the spread, and nine of ten blocks say so
};
Score score(const Times& t);

struct Bench {
    // Makes the variant's chains. True with `illegal` set: a rule forbids it. False: the bench itself failed.
    std::function<bool(const Variant& v, std::string& illegal, std::string* err)> build;
    // One run of the base or of the variant built last, `ms` from the submit to the card's last signal.
    std::function<bool(bool trial, double& ms, std::string* err)> run;
    // The base over other inputs, and a variant with memory of its own as well, then the true inputs in place again.
    std::function<bool(std::string* err)>               dirty;
    std::function<bool(Outputs& out, std::string* err)> outputs;
};

struct Ask {
    uint32_t runs = 20u;   // a side, at least
    double   bar  = 0.0;   // largest distance of two logits still taken as close; 0: byte for byte only
    uint32_t look = 0u;    // a variant that clearly loses after so many runs a side is timed no longer; 0: all are timed to the end
};
enum class Verdict : uint8_t { kEqual, kClose, kDiffers, kIllegal };
const char* verdict_name(Verdict v) noexcept;

struct Row {
    std::string step;
    Variant     variant;
    Verdict     verdict = Verdict::kIllegal;
    std::string why;    // the rule, or how the results differ
    Match       match;  // the worse one of the two comparisons
    Score       score;
};

// Plays one variant against `base`, the outputs of the true step. False: the bench failed (err), the play is over.
bool play_one(const Bench& bench, const Variant& v, const Outputs& base, const Ask& ask, Row& out, std::string* err);

// The largest gain or loss the clock showed for "same": nothing under it is a gain.
double noise_floor(const std::vector<Row>& rows, const std::string& step);
// Whether every planted fault was called and every "same" was equal: without it no line of the table counts.
bool controls_hold(const std::vector<Row>& rows, std::string& why);
// The table: gains first, by ms saved, only what beats its spread and the floor; then what a rule forbids or what
// differs, and how many made no difference.
std::string table(const std::vector<Row>& rows);
// One line of JSON a row.
std::string json(const Row& r);

}  // namespace banz::core::player
