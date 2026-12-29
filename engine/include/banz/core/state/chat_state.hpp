// SPDX-License-Identifier: Apache-2.0
// A chat's recurrent state on the card, beside its keys and values: what a hybrid model's linear attention layers carry
// from token to token. Keys of old rows stand, so a chat memory is cut back by counting; a state holds the whole past in
// one place, so going back needs a copy of it taken there. A model names its state as parts (StateLayout), each with its
// buffer in every layer that keeps it; one walk over them keeps a state, puts it back, copies it and clears it.
// Card free: the caller's functions do the copies.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace banz::core::state {

// One part of the state: a buffer in each of some layers, with room for every chat.
struct StatePart {
    const char*               name = "";       // for a refused copy
    std::span<const uint64_t> at;              // the buffer's address in each layer that keeps it
    uint64_t                  bytes  = 0u;     // of one chat in one layer
    bool                      moving = false;  // a step writes the next state to another place: the chat's place moves
};

// Where a chat's state lies: its seat, and the place its moving parts are at now.
struct ChatPlace {
    uint64_t seat  = 0u;
    uint64_t place = 0u;
};

// One copy of the walk: `bytes` at `va`, which are the bytes from `off` on of part `part`.
struct Slice {
    size_t      part  = 0u;
    uint64_t    off   = 0u;
    uint64_t    va    = 0u;
    uint64_t    bytes = 0u;
    const char* name  = "";
};

using KeptParts = std::vector<std::vector<uint8_t>>;  // a state in host memory, one buffer a part, layer after layer

class StateLayout {
public:
    explicit StateLayout(std::vector<StatePart> parts) : parts_(std::move(parts)) {}

    const std::vector<StatePart>& parts() const noexcept { return parts_; }
    // Bytes of every part of one chat. Two states fit each other when their shapes are equal.
    std::vector<uint64_t> shape() const {
        std::vector<uint64_t> out;
        for (const StatePart& p : parts_) out.push_back(p.bytes * p.at.size());
        return out;
    }
    // Where part `part` starts when a chat's parts lie one after another, each on a multiple of `align`.
    uint64_t start(size_t part, uint64_t align = 1u) const noexcept {
        uint64_t at = 0u;
        for (size_t p = 0u; p < part; ++p) at += (parts_[p].bytes * parts_[p].at.size() + align - 1u) / align * align;
        return at;
    }
    uint64_t bytes(uint64_t align = 1u) const noexcept { return start(parts_.size(), align); }

    // The walk: f(Slice) for every part of the chat, false ends it. Neighbours kept by as many layers go layer by layer.
    template <class F>
    bool each(const ChatPlace& chat, F&& f) const {
        for (size_t first = 0u, end = 0u; first < parts_.size(); first = end) {
            const size_t layers = parts_[first].at.size();
            while (end < parts_.size() && parts_[end].at.size() == layers) ++end;
            for (size_t l = 0u; l < layers; ++l) {
                for (size_t p = first; p < end; ++p) {
                    if (!f(slice(p, l, chat))) return false;
                }
            }
        }
        return true;
    }

    // Reads the chat's state into `out`: take(bytes) hands a part's buffer, read(dst, slice) copies from the card.
    template <class Take, class Read>
    bool keep(const ChatPlace& chat, KeptParts& out, Take&& take, Read&& read) const {
        out.clear();
        for (const StatePart& p : parts_) out.push_back(take(size_t(p.bytes * p.at.size())));
        return each(chat, [&](const Slice& s) { return read(out[s.part].data() + s.off, s); });
    }
    // Writes a kept state to the chat's place: write(slice, src). A state of another shape writes nothing.
    template <class Write>
    bool go_back(const ChatPlace& chat, const KeptParts& kept, Write&& write) const {
        if (!fits(kept)) return false;
        return each(chat, [&](const Slice& s) { return write(s, kept[s.part].data() + s.off); });
    }
    // Card to card: copy(dst, src, bytes).
    template <class Copy>
    bool copy(const ChatPlace& from, const ChatPlace& to, Copy&& copy) const {
        return each(from, [&](const Slice& s) {
            const StatePart& p = parts_[s.part];
            return copy(p.at[size_t(s.off / p.bytes)] + row(p, to) * p.bytes, s.va, s.bytes);
        });
    }
    // Fresh chats on `seats` seats from `first` on: the parts that stay in place are zeroed, one zero(va, bytes) a layer.
    // A moving part needs none: a chat's first step does not read it.
    template <class Zero>
    bool clear_fixed(uint64_t first, uint64_t seats, Zero&& zero) const {
        return each({first, 0u}, [&](const Slice& s) { return parts_[s.part].moving || zero(s.va, s.bytes * seats); });
    }
    // Zeroes the moving parts of one place too.
    template <class Zero>
    bool clear_moving(uint64_t place, Zero&& zero) const {
        return each({0u, place}, [&](const Slice& s) { return !parts_[s.part].moving || zero(s.va, s.bytes); });
    }

private:
    static uint64_t row(const StatePart& p, const ChatPlace& chat) noexcept { return p.moving ? chat.place : chat.seat; }
    Slice slice(size_t part, size_t layer, const ChatPlace& chat) const noexcept {
        const StatePart& p = parts_[part];
        return {part, layer * p.bytes, p.at[layer] + row(p, chat) * p.bytes, p.bytes, p.name};
    }
    bool fits(const KeptParts& kept) const noexcept {
        return std::equal(parts_.begin(), parts_.end(), kept.begin(), kept.end(),
                          [](const StatePart& p, const auto& k) { return k.size() == p.bytes * p.at.size(); });
    }

    std::vector<StatePart> parts_;
};

}  // namespace banz::core::state
