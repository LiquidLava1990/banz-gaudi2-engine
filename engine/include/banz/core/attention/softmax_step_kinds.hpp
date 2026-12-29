#pragma once
// Step kinds of one query row of a key tile's bitmask, two bits a step of 128 keys, step 0 in the low bits:
// 0 no key picked, 1 some, 2 all. The dealt softmax that reads its mask as vectors
// (kernels/src/banz_mme_dsa_softmax_deal_vmask_bf16.c) branches on this word: a vector core cannot move a vector lane
// into a scalar register, so the host, which builds the mask, says which steps can be skipped.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kSoftmaxStepWords = 4u;     // mask words of one step
inline constexpr uint32_t kSoftmaxStepKeys  = 128u;   // keys of one step
inline constexpr uint32_t kSoftmaxKindKeys  = 1024u;  // keys one word is used for (8 steps)

inline uint32_t softmax_step_kinds(const uint32_t* row, uint32_t tile_keys) noexcept {
    uint32_t kinds = 0u;
    for (uint32_t s = 0u; s < tile_keys / kSoftmaxStepKeys; ++s, row += kSoftmaxStepWords) {
        const uint32_t any = row[0] | row[1] | row[2] | row[3], all = row[0] & row[1] & row[2] & row[3];
        kinds |= (uint32_t(any != 0u) + uint32_t(all == 0xFFFFFFFFu)) << (2u * s);  // no branch: the bits are random
    }
    return kinds;
}

// One word a row for `rows` rows of `words` mask words each, into `out`.
inline void softmax_step_kinds(const uint32_t* mask, uint32_t rows, uint32_t words, uint32_t tile_keys,
                               uint32_t* out) noexcept {
    for (uint32_t r = 0u; r < rows; ++r) out[r] = softmax_step_kinds(mask + size_t(r) * words, tile_keys);
}

// One word a query row of a mask of `words` words a row.
inline std::vector<uint32_t> softmax_step_kinds(const std::vector<uint32_t>& mask, uint32_t words, uint32_t tile_keys) {
    std::vector<uint32_t> kinds(mask.size() / words);
    softmax_step_kinds(mask.data(), static_cast<uint32_t>(kinds.size()), words, tile_keys, kinds.data());
    return kinds;
}

}  // namespace banz::core
