// Dynamic HBM QMAN stages fetched before their patch lands: the one count, its reason and the host check.
//
// A device kernel (the "pack") writes the command code of a run of stages in HBM, and one engine queue then runs the
// run in order. The queue fetches a stage's code ahead of the wait that releases it, so a stage whose release waits
// directly on the pack signal, with no earlier stage of the run in front of it, can run code fetched before the pack
// wrote it: the code the previous launch left. A later stage is fetched only after the stage this many places before
// it retired, and that stage already waited (through its release) on the pack.
// Measured on card digests (43dfb3a, run d9, 1 chat, 6 rows): the first matrix stage of a run ran the previous
// layer's code in 16 of 16 flips, the second in 68 of 70, the third to eighth in 0 of 1,437.
// Rule, for every model and every run of patched stages: each stage below this count is written with the same bytes
// at every launch (always active) and holds those bytes in the image loaded before the first launch, so fresh and
// stale code are the same; no stage at or above it waits directly on the pack signal (dyn_qman_check_early_fetch).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kDynQmanEarlyFetchStages = 2u;

// waits_on_pack[i]: stage i of the run (queue order) has the pack signal in its own wait or in the wait of the op
// that releases it. Refuses (false, err names the stage) a run where a stage at or above kDynQmanEarlyFetchStages
// does, or where no stage does (the run would not be ordered behind the pack at all).
inline bool dyn_qman_check_early_fetch(const std::vector<bool>& waits_on_pack, const char* what, std::string* err) {
    const std::string tag = (what != nullptr) ? what : "dyn_qman";
    auto fail = [&](const std::string& msg) {
        if (err != nullptr) *err = tag + ": " + msg;
        return false;
    };
    bool any = false;
    for (size_t i = 0; i < waits_on_pack.size(); ++i) {
        if (!waits_on_pack[i]) continue;
        any = true;
        if (i >= kDynQmanEarlyFetchStages) {
            return fail("stage " + std::to_string(i) + " waits directly on the pack signal; only stages below " +
                        std::to_string(kDynQmanEarlyFetchStages) +
                        " (kDynQmanEarlyFetchStages, always active) may, a later one can run code fetched before "
                        "the pack wrote it");
        }
    }
    if (!waits_on_pack.empty() && !any) return fail("no stage waits on the pack signal");
    return true;
}

// Gaudi 2 QMAN words the pack kernels write (scal_packets.hpp): NOP {0, 0x8A000000} (msg barrier), WREG_BULK of
// 4 QW at 0xB008 (Cout1, Cout0, A, B), WREG32 0xB004 = 0x3FF (MME commit), WREG32 0xBD98 = 1 (TPC execute), NOP eb.
inline constexpr uint32_t kDynQmanNopW1     = 0x8A000000u;
inline constexpr uint32_t kDynQmanBulkW0    = 4u;
inline constexpr uint32_t kDynQmanBulkW1    = 0x82B00800u;
inline constexpr uint32_t kDynQmanMmeExecW0 = 0x3FFu;
inline constexpr uint32_t kDynQmanMmeExecW1 = 0x81B00400u;
inline constexpr uint32_t kDynQmanTpcExecW0 = 1u;
inline constexpr uint32_t kDynQmanTpcExecW1 = 0x81BD9800u;
inline constexpr uint32_t kDynQmanNopEbW1   = 0xAA000000u;

// n u32 words of NOP packets (n even).
inline void dyn_qman_fill_nop(uint32_t* w, size_t n) {
    for (size_t i = 0; i + 1u < n; i += 2u) {
        w[i]      = 0u;
        w[i + 1u] = kDynQmanNopW1;
    }
}

// One 64 B active MME slot (16 u32): WREG_BULK(Cout1 = 0, Cout0 = rc, A = ra, B = rb) + NOP + MME commit + NOP.
inline void dyn_qman_put_mme_exec(uint32_t* slot16, uint64_t rc, uint64_t ra, uint64_t rb) {
    dyn_qman_fill_nop(slot16, 16u);
    const uint32_t words[10] = {kDynQmanBulkW0, kDynQmanBulkW1, 0u, 0u, uint32_t(rc), uint32_t(rc >> 32u),
                                uint32_t(ra),   uint32_t(ra >> 32u), uint32_t(rb), uint32_t(rb >> 32u)};
    for (size_t i = 0; i < 10u; ++i) slot16[i] = words[i];
    slot16[12] = kDynQmanMmeExecW0;
    slot16[13] = kDynQmanMmeExecW1;
}

// One 256 B active TPC trigger window (64 u32): TPC execute + NOP(eb) + 30 NOP.
inline void dyn_qman_put_tpc_exec(uint32_t* w64) {
    dyn_qman_fill_nop(w64, 64u);
    w64[0] = kDynQmanTpcExecW0;
    w64[1] = kDynQmanTpcExecW1;
    w64[2] = 0u;
    w64[3] = kDynQmanNopEbW1;
}

}  // namespace banz::core
