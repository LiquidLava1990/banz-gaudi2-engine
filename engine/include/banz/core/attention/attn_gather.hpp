// Common gather attention: which launches the kernels banz_attn_gather_int4_bf16 (today's output bytes) and
// banz_attn_gather_block_int4_bf16 (keys 128 at a time, other rounding) take, and which of the two the host asks for.
// Both are drop-ins for the split-KV INT4 kernel; a launch they do not cover would write nothing, so the host asks
// attn_gather_refusal() first and keeps its own kernel on any refusal. Off by default (BANZ_ATTN_GATHER unset).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace banz {

enum class AttnGatherForm : uint8_t { kOff, kExact, kBlock };

// Heads one card holds. A card layout only changes these two numbers for this kernel.
struct AttnCardHeads {
    uint32_t kv = 0u;
    uint32_t each = 0u;  // query heads per KV head
};

struct AttnGatherShape {
    AttnCardHeads heads;
    uint32_t      head_dim      = 256u;
    bool          int4_swizzled = true;    // KV rows of 128 bytes, low nibble dim i, high nibble dim 128 + i
    bool          paged_kv      = false;
    uint64_t      slot_positions = 0u;     // positions of one chat's slot
    uint64_t      slots          = 0u;
};

// Heads of one card when `cards` cards share a layer of `q_heads` query and `kv_heads` KV heads. With fewer KV heads
// than cards, each KV head is copied to the cards that share its queries.
inline AttnCardHeads attn_card_heads(uint32_t q_heads, uint32_t kv_heads, uint32_t cards) {
    if (q_heads == 0u || kv_heads == 0u || cards == 0u || q_heads % cards != 0u || q_heads % kv_heads != 0u)
        throw std::invalid_argument("attention heads " + std::to_string(q_heads) + " x " + std::to_string(kv_heads) +
                                    " do not divide over " + std::to_string(cards) + " cards");
    if (kv_heads % cards != 0u && cards % kv_heads != 0u)
        throw std::invalid_argument(std::to_string(kv_heads) + " KV heads do not divide over " + std::to_string(cards) +
                                    " cards");
    const uint32_t kv = kv_heads > cards ? kv_heads / cards : 1u;
    return {kv, q_heads / cards / kv};
}

// Why this kernel cannot run the launch; nothing when it can.
inline std::optional<std::string> attn_gather_refusal(AttnGatherForm form, const AttnGatherShape& s) {
    constexpr uint64_t kMaxRows = uint64_t(1) << 31;  // the kernel's row numbers are int32
    const uint32_t each = s.heads.each;
    if (form == AttnGatherForm::kOff) return "BANZ_ATTN_GATHER is off";
    if (s.paged_kv) return "paged KV";
    if (!s.int4_swizzled) return "KV rows are not swizzled INT4";
    if (s.head_dim != 256u) return "head size " + std::to_string(s.head_dim) + ", the kernel has 256";
    if (s.heads.kv == 0u) return "no KV heads on this card";
    const bool known = each == 8u || each == 4u || each == 2u || (each == 1u && form == AttnGatherForm::kExact);
    if (!known) return std::to_string(each) + " query heads per KV head";
    if (s.slots == 0u || s.slot_positions == 0u) return "no KV slots";
    if (s.slot_positions > (kMaxRows - 1u) / s.slots) return "more KV rows than an int32 row number holds";
    return std::nullopt;
}

inline AttnGatherForm attn_gather_form(std::string_view value) {
    if (value.empty() || value == "0" || value == "off") return AttnGatherForm::kOff;
    if (value == "exact") return AttnGatherForm::kExact;
    if (value == "block") return AttnGatherForm::kBlock;
    throw std::invalid_argument("BANZ_ATTN_GATHER must be off, exact or block, not '" + std::string(value) + "'");
}

inline AttnGatherForm attn_gather_form_from_env() {
    const char* raw = std::getenv("BANZ_ATTN_GATHER");
    return attn_gather_form(raw == nullptr ? "" : raw);
}

// ELF name without the .o; empty when off.
inline std::string_view attn_gather_elf(AttnGatherForm form) {
    switch (form) {
        case AttnGatherForm::kExact: return "banz_attn_gather_int4_bf16";
        case AttnGatherForm::kBlock: return "banz_attn_gather_block_int4_bf16";
        case AttnGatherForm::kOff: break;
    }
    return {};
}

}  // namespace banz
