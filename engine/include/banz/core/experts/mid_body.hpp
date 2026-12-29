// CompactMoE fused mid body flag (`BANZ_DSV41_CM_MID_AHEAD`, default off): which ELF runs the fused mid (mode 6 of
// banz_moe_mme_ops_bf16, SwiGLU plus Q32 plus FP8 act).
//   1 = banz_dsv41_cm_mid_ahead_bf16.o: each 256-column chunk's 12 loads are issued one loop trip ahead, so a row
//       waits on about 9 memory rounds instead of about 36 (tpc-clang listing, in-order stall model).
//   2 = banz_dsv41_cm_mid_inline_bf16.o: the card proof's control, the same half math and bundle count with the
//       loads in the same trip (about 27 rounds a row).
// Both keep the mode 6 launch ABI and output bytes (TPC simulator, 12 cases in exact, hash1 and hash2). Off, an
// unknown value, or a body ELF that does not load keeps the live kernel.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::core::experts {

enum class CmMidBody : uint8_t { kLive = 0, kAhead = 1, kInline = 2 };

inline CmMidBody parse_cm_mid_ahead(const char* v) noexcept {
    if (v == nullptr) return CmMidBody::kLive;
    if (std::strcmp(v, "1") == 0) return CmMidBody::kAhead;
    if (std::strcmp(v, "2") == 0) return CmMidBody::kInline;
    return CmMidBody::kLive;
}

inline CmMidBody cm_mid_body() noexcept {
    static const CmMidBody body = [] {
        const char* v = std::getenv("BANZ_DSV41_CM_MID_AHEAD");
        const CmMidBody b = parse_cm_mid_ahead(v);
        if (b == CmMidBody::kLive && v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) {
            std::fprintf(stderr, "[WARN] BANZ_DSV41_CM_MID_AHEAD=%s is not 0, 1 or 2; the live mid kernel runs\n", v);
        }
        return b;
    }();
    return body;
}

// ELF file of a body; nullptr for the live kernel (banz_moe_mme_ops_bf16, already loaded for the gather).
inline constexpr const char* cm_mid_kernel_file(CmMidBody body) noexcept {
    switch (body) {
        case CmMidBody::kAhead: return "banz_dsv41_cm_mid_ahead_bf16.o";
        case CmMidBody::kInline: return "banz_dsv41_cm_mid_inline_bf16.o";
        case CmMidBody::kLive: break;
    }
    return nullptr;
}

struct CmMidKernelRef {
    uint64_t va        = 0ULL;
    uint64_t hash      = 0ULL;
    bool     small_vlm = false;
};

// Kernel for the fused mid launches: the loaded body ELF, else the live gather ELF.
inline constexpr CmMidKernelRef pick_fused_mid_kernel(const CmMidKernelRef& live,
                                                      const CmMidKernelRef& body) noexcept {
    return body.va != 0ULL ? body : live;
}

}  // namespace banz::core::experts
