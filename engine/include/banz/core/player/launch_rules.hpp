// SPDX-License-Identifier: Apache-2.0
// The rules a launch list must keep before it may run on a card (core, any model). Lists come from a search, not from an
// engine that was tested, so each is proven on the host first:
//   every launch waits, itself or through others, for the last launch that wrote what it reads or used what it writes;
//   nothing is read from scratch memory before a launch of the list wrote it;
//   nothing lies outside the memory it was given.
// Signals count up, so a wait for a slot is a wait for every earlier launch of that slot. Matrix jobs keep their own order:
// the chain builder starts one beside the last only when their ranges are apart.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace banz::core::player {

struct MemorySpan {
    uint64_t lo = 0u, hi = 0u;
};

class LaunchRules {
public:
    std::map<uint64_t, uint32_t> writes;   // a kernel's address: a bit a tensor it writes; a kernel that is missing is refused
    std::vector<MemorySpan>      memory;   // what the list may touch
    std::vector<MemorySpan>      scratch;  // the part that holds nothing until the list writes it

    // The first broken rule of one more chain, "" when it keeps them. Chains run one after the other; what they wrote stays.
    std::string fault(std::span<const ge::ChainOpSpec> ops);

private:
    struct Use {
        std::vector<MemorySpan> reads, writes, fresh;  // fresh: read and not written by the launch itself
        bool                    matrix = false;
    };
    std::string use_of(const ge::ChainOpSpec& op, Use& use) const;
    std::string places(const Use& use) const;
    std::string unwritten(const Use& use) const;
    void        wrote(MemorySpan s);

    std::map<uint64_t, uint64_t> filled_;  // scratch written so far: from, to
};

}  // namespace banz::core::player
