#pragma once
// Common core: up to which token each chat's grouped index keys are complete, per index layer, for sparse attention that
// picks key groups. The keys of a chat's unfinished group are rebuilt from a ring of its raw keys (one ring a slot). A padding
// row of a decode step that borrows a slot writes ring place 0, so a chat whose open group starts at ring place 0 has lost a
// raw key, unless its own writes put that place back. A prompt piece puts back the places of its last rows, so the mark
// is kept per layer and cleared by any own write of ring place 0. A chat that is not covered makes its step read every
// token; gap() names why, so such a step is counted and named, never silent.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace banz::core {

enum class IndexGap : uint8_t { kNone = 0, kUnknownSlot, kRawKeyLost, kKeysBehind };
inline constexpr size_t kIndexGapCount = 4u;

// Group: tokens a key group holds; Ring: raw key places a slot keeps; Layers: index layers (at most 32).
template <uint32_t Group, uint32_t Ring, uint32_t Layers>
class IndexCoverage {
    static_assert(Group > 0u && Ring >= Group && Ring % Group == 0u, "a group lies inside the ring");
    static_assert(Layers > 0u && Layers <= 32u, "one mark bit a layer");
    static constexpr uint32_t kAllLayers = (Layers == 32u) ? ~0u : ((1u << Layers) - 1u);

public:
    void configure(uint32_t slots) {
        covered_.assign(slots, {});
        borrowed_.assign(slots, 0u);
    }
    // Keys of tokens [from, from + rows) in one layer; the ring then holds the raw keys of the last min(rows, Ring) rows.
    void wrote_layer(uint32_t layer, uint32_t slot, uint32_t from, uint32_t rows) {
        if (slot >= covered_.size() || layer >= Layers) return;
        if (from <= covered_[slot][layer]) covered_[slot][layer] = from + rows;  // rows past it were refused drafts
        if (writes_ring_place0(from, rows)) borrowed_[slot] &= ~(1u << layer);
    }
    // A step's rows of one chat in every layer. False when the chat met a lost raw key: it is cut to its last full group
    // and reads every token from here.
    bool wrote(uint32_t slot, uint32_t from, uint32_t rows) {
        const bool lost = lost_raw_key(slot, from);
        if (lost) {
            cut(slot, from / Group * Group);
            ++raw_key_losses_;
        }
        for (uint32_t layer = 0u; layer < Layers; ++layer) wrote_layer(layer, slot, from, rows);
        if (slot < borrowed_.size()) borrowed_[slot] = 0u;
        return !lost;
    }
    // A padding row used this slot at token 0: ring place 0 of every layer holds a foreign raw key.
    void borrowed(uint32_t slot) {
        if (slot < borrowed_.size()) borrowed_[slot] = kAllLayers;
    }
    // The chat's raw keys up to `len` were written back.
    void restored(uint32_t slot, uint32_t len) {
        cut(slot, len);
        if (slot < borrowed_.size()) borrowed_[slot] = 0u;
    }
    void cut(uint32_t slot, uint32_t len) {
        if (slot >= covered_.size()) return;
        for (uint32_t& c : covered_[slot]) c = std::min(c, len);
    }
    void copy(uint32_t from, uint32_t to, uint32_t len) {
        if (from >= covered_.size() || to >= covered_.size()) return;
        covered_[to] = covered_[from];
        cut(to, len);
    }
    void clear() { configure(uint32_t(covered_.size())); }

    // Why a chat of `len` tokens in `slot` may not pick; kNone when it may.
    IndexGap gap(uint32_t slot, uint32_t len) const {
        if (slot >= covered_.size()) return IndexGap::kUnknownSlot;
        if (lost_raw_key(slot, len)) return IndexGap::kRawKeyLost;
        if (*std::min_element(covered_[slot].begin(), covered_[slot].end()) < len) return IndexGap::kKeysBehind;
        return IndexGap::kNone;
    }
    bool covers(uint32_t slot, uint32_t len) const { return gap(slot, len) == IndexGap::kNone; }
    uint64_t raw_key_losses() const noexcept { return raw_key_losses_; }

private:
    // The ring keeps the last min(rows, Ring) rows of a write; true when one of them sits at ring place 0.
    static constexpr bool writes_ring_place0(uint32_t from, uint32_t rows) noexcept {
        if (rows == 0u) return false;
        const uint32_t end = from + rows, first = end - std::min(rows, Ring);
        return (first % Ring == 0u) || (first / Ring != (end - 1u) / Ring);
    }
    // A chat of `len` tokens still needs ring place 0 while its open group began there.
    bool lost_raw_key(uint32_t slot, uint32_t len) const {
        return slot < borrowed_.size() && borrowed_[slot] != 0u && len % Ring != 0u && len % Ring < Group;
    }

    std::vector<std::array<uint32_t, Layers>> covered_;
    std::vector<uint32_t>                     borrowed_;  // bit per layer: ring place 0 written by a padding row since
    uint64_t                                  raw_key_losses_ = 0u;
};

// Counts the steps that read every token because a chat in them may not pick, by the first gap found.
class IndexGapStats {
public:
    void note(IndexGap g) noexcept {
        if (g == IndexGap::kNone) return;
        ++steps_;
        ++by_gap_[static_cast<size_t>(g) < kIndexGapCount ? static_cast<size_t>(g) : 0u];
    }
    uint64_t steps() const noexcept { return steps_; }
    uint64_t count(IndexGap g) const noexcept {
        const auto i = static_cast<size_t>(g);
        return i < kIndexGapCount ? by_gap_[i] : 0u;
    }

private:
    uint64_t                                steps_ = 0u;
    std::array<uint64_t, kIndexGapCount>    by_gap_{};
};

}  // namespace banz::core
