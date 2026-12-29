// SPDX-License-Identifier: Apache-2.0
// One chain of any engine on the step player's bench (play.hpp): held by a HoldingPort with everything it reads still in
// place, launched alone again and again with one thing changed. The model is not asked for: launches and addresses only.
//
// The memory the chain may write is read before its first run. Before a compared run it is put back; what the chain only
// writes is filled with a pattern, so that a lost launch cannot hide behind the result of the run before.
#pragma once

#include "banz/core/player/launch_edit.hpp"
#include "banz/core/player/play.hpp"
#include "banz/core/player/ports.hpp"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace banz::core::player {

// Both unset: no card, chains are only built (a dry play).
struct CardMemory {
    std::function<bool(uint64_t va, uint8_t* dst, uint64_t bytes, std::string* err)>       read;
    std::function<bool(uint64_t va, const uint8_t* src, uint64_t bytes, std::string* err)> write;
};
// Which tensors of a kernel's launches are written, by the kernel's address. Every tensor of a kernel that is not here
// counts as read and written.
using Written = std::map<uint64_t, std::vector<bool>>;

class ChainBench {
public:
    // The most bytes a chain may write and still be played: they are copied to the host for every compared run.
    static constexpr uint64_t kMostBytes = 1ull << 30u;

    ChainBench(LaunchPort& port, CardMemory memory, const Kernels& kernels, Written written)
        : port_(port), memory_(std::move(memory)), kernels_(kernels), written_(std::move(written)) {}
    ~ChainBench();
    ChainBench(const ChainBench&)            = delete;
    ChainBench& operator=(const ChainBench&) = delete;

    // Holds the chain's memory, runs it and keeps what it leaves. False with the reason: it cannot be played alone.
    bool take(const HeldChain& chain, LargestBoxes& largest, std::string* err);

    const Facts&   facts() const noexcept { return facts_; }
    const Outputs& base() const noexcept { return want_; }
    Bench          bench();

private:
    struct Span {
        uint64_t lo = 0u, hi = 0u;
        bool     fresh = false;  // written before anything of the chain reads it
    };
    bool spans_of(const HeldChain& chain, std::string* err);
    void note(const chain::StepListRange& r, bool reads, bool writes);
    bool settle(std::string* err);
    bool put_back(std::string* err);
    bool outputs(Outputs& out, std::string* err);
    bool build(const Variant& v, std::string& illegal, std::string* err);
    bool run(bool trial, double& ms, std::string* err);

    LaunchPort&          port_;
    CardMemory           memory_;
    const Kernels&       kernels_;
    Written              written_;
    const HeldChain*     chain_ = nullptr;
    std::vector<Span>    old_, spans_;  // what is read before the chain wrote it; what it writes, joined
    std::vector<uint8_t> before_;
    Outputs              want_;
    Facts                facts_;
    ge::PreparedChain    base_{}, trial_{};
};

}  // namespace banz::core::player
