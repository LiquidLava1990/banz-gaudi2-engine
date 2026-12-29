#pragma once
// Bitmask softmax of a matrix attention chain with its rows dealt over the vector cores.
//   A block union hands out key ids in insertion order, so in a key tile the early query rows pick almost nothing and
//   the late rows nearly every step of keys. Boxes of consecutive rows then give a few cores all the work, and the job
//   lasts as long as the slowest. Dealt, member i of `members` takes the groups of 8 rows i, i + members, ...; same
//   scalars, same output bytes. The kernel reads its mask as vectors (kernels/src/banz_mme_dsa_softmax_deal_vmask_bf16.c)
//   and takes one more tensor: a word of step kinds a query row (softmax_step_kinds.hpp), which the tile plan builder
//   writes behind the mask rows of the tile. Card bench mb1, 40K masks: 32 to 39 us a late tile against 51.3. The form
//   with scalar mask reads (banz_mme_dsa_softmax_deal_bf16) won nothing on the card (at1b) and has no switch.
//   Switch BANZ_CORE_ATTN_DEAL, on only at "1" (off by default: the launch of today).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace banz::core {

inline constexpr const char* kSoftmaxDealKernel = "banz_mme_dsa_softmax_deal_vmask_bf16";
inline constexpr const char* kSoftmaxDealFile   = "banz_mme_dsa_softmax_deal_vmask_bf16.o";
inline constexpr uint32_t    kSoftmaxDealRows   = 8u;    // rows of one group (DSA_DEAL_ROWS)
inline constexpr uint32_t    kSoftmaxDealShift  = 8u;    // members in the flags scalar (DSA_DEAL_SHIFT)
inline constexpr uint32_t    kSoftmaxDealTokens = 128u;  // query rows of a tile that carries step kinds words
inline constexpr uint32_t    kSoftmaxDealMax    = 255u;  // members the flags scalar can hold

inline bool attn_deal_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_CORE_ATTN_DEAL");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Members (launch boxes) a dealt softmax of `rows` matrix rows takes, `rows_per_token` rows a query token; 0 when the
// kernel cannot deal them (no whole groups) and the launch stays as it is.
inline uint32_t softmax_deal_members(uint32_t rows, uint32_t rows_per_token, uint32_t cores) noexcept {
    if (rows == 0u || rows_per_token == 0u || cores == 0u) return 0u;
    if (rows % kSoftmaxDealRows != 0u || rows_per_token % kSoftmaxDealRows != 0u) return 0u;
    return std::min({rows / kSoftmaxDealRows, cores, kSoftmaxDealMax});
}

// Start check: true with the switch off or the kernel file in place; else false and `err` names both ways out.
inline bool softmax_deal_ready(const std::string& elfs_dir, bool on, std::string& err) {
    if (!on) return true;
    const std::filesystem::path elf = std::filesystem::path(elfs_dir) / kSoftmaxDealFile;
    std::error_code ec;
    if (std::filesystem::is_regular_file(elf, ec)) return true;
    err = "BANZ_CORE_ATTN_DEAL=1 but " + elf.string() + " is missing; build it (kernels/src/" + kSoftmaxDealKernel +
          ".c) or unset BANZ_CORE_ATTN_DEAL";
    return false;
}

}  // namespace banz::core
