// SPDX-License-Identifier: Apache-2.0
// Which rows of a checking step read their keys together. A chat that checks drafts brings its rows as a run: one chat,
// positions one after the other. Read alone, each row widens the same keys again; as a group of `share` rows they are
// widened once and each row keeps its own mask, as the rows of a prompt piece do. The layout of a step whose rows all get
// logits: the rows that stand alone first, then whole groups, each filled with copies of its last row, which write the
// same bytes to the same ring row. The share is the one with the fewest waves of the matrix form
// (attention/grouped_mme_attn.hpp): on the card a wave takes about as long with six rows alone as with nineteen in groups.
// Switch: BANZ_CORE_DECODER_SHARED_CHECKS=1, off by default; it needs the matrix form with the pick. Results differ from
// rows read alone in rounding only. Model free.
#pragma once

#include "banz/core/attention/grouped_mme_attn.hpp"
#include "banz/core/decoder/decoder_kv.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace banz::core::decoder {

bool shared_checks_asked() noexcept;
// BANZ_CORE_DECODER_WHOLE_WAVES=1 (with shared checks): the rows that stand alone beside groups are filled up to whole waves of
// the matrix form, at most a row a chat. A wave takes as long half empty, and writers that come and go beside groups then meet
// two or three step sizes, not one a count, each with its image to build. Off by default.
bool whole_waves_asked() noexcept;
// The few sizes groups and draft calls run at: 1, 2, 3, 4, 6, 8, 12, 16, ...
uint32_t group_bucket(uint32_t groups) noexcept;

// How a checking step is laid out; share 0: every row alone, in the order it came.
struct CheckLayout {
    uint32_t singles = 0u, share = 0u, groups = 0u;
    uint32_t rows() const noexcept { return singles + groups * share; }
    auto     operator<=>(const CheckLayout&) const = default;
};

// The rows of `rows` a chat brings, in order: the lengths of its runs.
std::vector<uint32_t> check_runs(std::span<const StepRow> rows);

struct CheckRows {
    std::vector<StepRow>  rows;
    std::vector<uint32_t> at;  // where each given row runs
};
// `rows`, whose runs `layout` was made for, in its order with its copies.
CheckRows lay_checks(std::span<const StepRow> rows, const CheckLayout& layout);

// Picks the layouts of one rank and remembers them.
class SharedChecks {
public:
    struct Kind {  // the window layers or the full ones; row_keys and share are filled in here
        attention::GroupedMmeStep step{};
        uint32_t                  layers = 0u, keys = 0u;
    };
    struct Facts {
        std::vector<Kind>                 kinds;
        attention::GroupedAttnRates       rates{};
        uint32_t                          most = 0u;           // rows of the largest step
        std::function<uint32_t(uint32_t)> singles_run{};       // the size n rows alone run at
    };
    explicit SharedChecks(Facts facts) : facts_(std::move(facts)) {}

    // The layout for chats that bring `runs` rows each. share 0 where groups take no fewer waves or do not fit.
    CheckLayout layout(std::span<const uint32_t> runs);

private:
    CheckLayout with_share(std::span<const uint32_t> runs, uint32_t share) const;
    uint64_t    waves(uint32_t rows, uint32_t share);  // of all layers; 0 rows: 0, no plan: the largest value
    uint64_t    waves(const CheckLayout& l);

    Facts                                             facts_;
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> waves_;    // by rows, share
    std::map<std::vector<uint32_t>, CheckLayout>      layouts_;  // by the sorted runs
};

}  // namespace banz::core::decoder
