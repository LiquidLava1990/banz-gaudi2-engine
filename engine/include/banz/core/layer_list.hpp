// SPDX-License-Identifier: Apache-2.0
// What each layer of a model is: how it mixes tokens (attention over every row, over a window, over picked rows, or a
// recurrent state) and how it feeds forward (dense or experts). A hybrid model mixes the kinds in any order; its memory
// and its step go by the kind and by how manieth of its kind a layer is. The list comes from the model's description
// (layer_schedule, LayerList::of) or, where a runner has none at hand, from the pattern the description repeats.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace ge {
struct ModelGraphSpec;
}

namespace banz::core {

enum class Mixing : uint8_t { kFull, kWindow, kSparse, kState };  // kState: linear attention with a recurrent state
enum class Feeding : uint8_t { kDense, kExperts };
inline constexpr size_t kMixings = 4u;

struct LayerKind {
    Mixing  mixing  = Mixing::kFull;
    Feeding feeding = Feeding::kDense;
    bool    operator==(const LayerKind&) const = default;
};

class LayerList {
public:
    static constexpr uint32_t kMostLayers = 256u;

    // The list of a description; none, with `why`, when a layer has no kind or two of them.
    static std::optional<LayerList> of(const ::ge::ModelGraphSpec& spec, std::string* why);

    // `layers` layers that repeat `pattern` (at most kMostLayers).
    static constexpr LayerList repeating(std::span<const LayerKind> pattern, uint32_t layers) noexcept {
        LayerList l;
        for (uint32_t i = 0u; i < layers && !pattern.empty(); ++i) l.add(pattern[i % pattern.size()]);
        return l;
    }

    constexpr uint32_t  size() const noexcept { return size_; }
    constexpr LayerKind at(uint32_t layer) const noexcept { return kinds_[layer]; }
    constexpr bool      is(uint32_t layer, Mixing m) const noexcept { return layer < size_ && kinds_[layer].mixing == m; }
    constexpr bool      experts(uint32_t layer) const noexcept {
        return layer < size_ && kinds_[layer].feeding == Feeding::kExperts;
    }
    constexpr uint32_t count(Mixing m) const noexcept { return counts_[size_t(m)]; }
    // How manieth layer of its mixing `layer` is, from 0: the place of its memory among the layers of its kind.
    constexpr uint32_t index(uint32_t layer) const noexcept { return index_[layer]; }
    // The n-th layer of a mixing; size() when there are fewer.
    constexpr uint32_t layer_of(Mixing m, uint32_t n) const noexcept {
        for (uint32_t l = 0u; l < size_; ++l) {
            if (kinds_[l].mixing == m && index_[l] == n) return l;
        }
        return size_;
    }
    bool operator==(const LayerList&) const = default;

private:
    constexpr void add(LayerKind k) noexcept {
        if (size_ >= kMostLayers) return;
        kinds_[size_]   = k;
        index_[size_++] = uint16_t(counts_[size_t(k.mixing)]++);
    }

    std::array<LayerKind, kMostLayers> kinds_{};
    std::array<uint16_t, kMostLayers>  index_{};
    std::array<uint32_t, kMixings>     counts_{};
    uint32_t                           size_ = 0u;
};

}  // namespace banz::core
