// Which packs the Qwen4 weight loader takes. Every weight it streams comes from the shared planner (banz/load), which
// serves the N-fastest pack as stored; the kinds nothing starts any more are refused by name before the first card write.
#pragma once

#include <string>

namespace banz::qwen4 {

// What the pack is, and what the start asks the loader to make of it.
struct PackKind {
    bool n_fastest    = false; // expert matrices stored [hidden, inter], already halved to the card's FP8
    bool dense_fp8    = false; // dense projections stored as FP8
    bool c2_scales    = false; // carries one ready scale per 128 columns of each expert (tools/banz_repack_c2_bnzw)
    bool want_c2      = false; // the scale mode of this start needs those scales
    bool want_swizzle = false; // --swz-f8 or swz_f8=on
};

// Empty when the loader takes the pack, else the refused kind and what to do.
inline std::string refused_pack_kind(const PackKind& k) {
    const std::string own = " Its own release's runner still loads it.";
    if (!k.n_fastest) {
        return "K-fastest: the experts are stored [inter, hidden]; pack them N-fastest (tools/banz_pack.py)." + own;
    }
    if (k.dense_fp8) return "dense FP8: the dense projections are stored as FP8; use a pack with BF16 projections." + own;
    if (k.want_swizzle) return "swizzled: weights are loaded as stored; start without --swz-f8 and swz_f8=on.";
    if (k.want_c2 && !k.c2_scales) {
        return "online c2: this start needs c2 scales and the pack has none; use a pack made by tools/banz_repack_c2_bnzw, "
               "or start with --moe-scale-mode sram_bf16.";
    }
    return {};
}

} // namespace banz::qwen4
