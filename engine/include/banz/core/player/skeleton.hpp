// SPDX-License-Identifier: Apache-2.0
// A skeleton (core, any model): a launch list written by hand, with sizes and places but no weights and no meaning. It
// answers one question, how long such a list takes; what it computes is worthless and never checked. One line a launch:
//
//   skeleton 1                                       the form's version, first line; # starts a comment
//   buffer <name> <bytes> card|chip [<filling>]      a place in card memory or on chip memory; card memory starts as zeros, or
//                                                    with what the host makes of <filling> (a file's name, say)
//   matrix <M>x<K>x<N>[x<batch>] <in> <out> <A> <B> <C>     types bf16, fp8, fp32; A, B, C: <buffer>[+<bytes>]
//                                                    <in> with a t behind it (fp8t): B lies as N rows of K
//   kernel <name> grid <n,..> box <n,..> <arg>=<value> ...  every argument by the kernel's own name for it: a tensor is
//                                                    <buffer>[+<bytes>]:<type>:<n0>x<n1>.., dense, n0 the values a row
//                                                    (types also i32, u32, u16, u8, i8); a scalar is its number
//   + matrix ... | + kernel ...                      may run beside the launch of the line before
//   repeat <N>  ...  end                             the lines between, N times
//
//   ... @<slot>[<<slot>,..]                          last word of a launch: its own signal and what it waits for, in place of +:
//                                                    0 to 15 vector launches, m0 to m7 products ("@m1<3,m0"); all launches or none
//
// A line without + waits for every launch before it. Refused, with the line: a tensor or product past its buffer, an unknown
// kernel, argument or type, a tensor of indices on chip (what lies there is another list's rest: only zeros are in range).
// The box is taken as written: it has to be one the kernel runs with today, a larger one can overrun its own memory.
#pragma once

#include "banz/core/player/launch_edit.hpp"
#include "banz/kernel_binders.hpp"

#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace banz::core::player {

struct SkeletonHost {
    std::function<bool(bool chip, uint64_t bytes, uint64_t& va, std::string* err)> place;   // a buffer's address
    std::function<bool(const std::string& kernel, KernelAt& at)>                    kernel;  // a kernel on the card
    std::function<bool(uint64_t va, uint64_t bytes, const std::string& filling, std::string* err)> fill;  // none: fillings are refused
};

struct Skeleton {
    std::vector<std::vector<ge::ChainOpSpec>> groups;  // launches of a group may run side by side; they point into `templates`
    std::deque<ge::MmeDescriptorTemplate>     templates;
    uint32_t                                  launches = 0u, own_waits = 0u;  // own_waits: launches with a word @

    Skeleton() = default;
    Skeleton(const Skeleton&)            = delete;
    Skeleton& operator=(const Skeleton&) = delete;
};

bool read_skeleton(const std::string& text, const SkeletonHost& host, Skeleton& out, std::string* err);

// The launches as one chain that names every wait: those of the list, or a wait of each group for the one before.
std::vector<ge::ChainOpSpec> skeleton_chain(const Skeleton& list);

}  // namespace banz::core::player
