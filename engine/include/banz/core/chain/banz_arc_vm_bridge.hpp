// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __has_include("arc_fw/fw_isa/banz_arc_isa.h")
#include "arc_fw/fw_isa/banz_arc_isa.h"
#else
#include "banz_arc_isa.h"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace banz::core::chain {

namespace arc_vm_detail {
constexpr bool enabled(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}
}  // namespace arc_vm_detail

inline bool core_arc_vm_on() noexcept {
    return arc_vm_detail::enabled(std::getenv("BANZ_CORE_ARC_VM"));
}

// Fixed link contract in build_arc_vm.sh. The program lives outside this region.
inline constexpr std::uint32_t kArcVmCaveBase = 0x40006000u;
inline constexpr std::size_t kArcVmCaveMaxBytes = 4096u;
static_assert(kArcVmCaveBase == 0x40006000u && kArcVmCaveMaxBytes == 4096u);
#ifdef BANZ_ARC_CAVE_VA
static_assert(kArcVmCaveBase == BANZ_ARC_CAVE_VA);
#endif
// Release builds can also supply the two values extracted from the linker script generator.
#ifdef BANZ_ARC_VM_BUILD_CAVE_VA
static_assert(kArcVmCaveBase == BANZ_ARC_VM_BUILD_CAVE_VA);
#endif
#ifdef BANZ_ARC_VM_BUILD_CAVE_MAX
static_assert(kArcVmCaveMaxBytes == BANZ_ARC_VM_BUILD_CAVE_MAX);
#endif
static_assert(BANZ_ARC_ISA_MAGIC == 0x41524331u && BANZ_ARC_ISA_ABI == 1u);
static_assert(BANZ_ARC_OP_EXEC_BLOCK == 1 && BANZ_ARC_OP_SKIP_IF_ZERO == 2 &&
              BANZ_ARC_OP_WAVE_LOOP_2MME == 3 && BANZ_ARC_OP_PATCH_DEV_ADDR == 4 &&
              BANZ_ARC_OP_SOB_SYNC == 5 && BANZ_ARC_OP_ROCE_INCHAIN == 6);
static_assert(BANZ_ARC_OK == 0 && BANZ_ARC_ERR_BAD_HEADER == 1 &&
              BANZ_ARC_ERR_BAD_OPCODE == 2 && BANZ_ARC_ERR_BAD_TARGET == 3 &&
              BANZ_ARC_ERR_TIMEOUT == 4 && BANZ_ARC_ERR_INSN_BUDGET == 5 &&
              BANZ_ARC_ERR_NULL == 6);
static_assert(sizeof(BanzArcHeader) == 16 && offsetof(BanzArcHeader, magic) == 0 &&
              offsetof(BanzArcHeader, abi) == 4 && offsetof(BanzArcHeader, insn_count) == 8 &&
              offsetof(BanzArcHeader, max_steps) == 12);
static_assert(sizeof(BanzArcInsn) == 32 && offsetof(BanzArcInsn, op) == 0 &&
              offsetof(BanzArcInsn, flags) == 2 && offsetof(BanzArcInsn, count) == 4 &&
              offsetof(BanzArcInsn, addr) == 8 && offsetof(BanzArcInsn, aux) == 16 &&
              offsetof(BanzArcInsn, param0) == 24 && offsetof(BanzArcInsn, param1) == 28);
static_assert(sizeof(BanzArcStats) == 44 && offsetof(BanzArcStats, insns_executed) == 0 &&
              offsetof(BanzArcStats, qman_blocks_pushed) == 4 &&
              offsetof(BanzArcStats, empty_skipped) == 8 &&
              offsetof(BanzArcStats, mme_waves_dispatched) == 12 &&
              offsetof(BanzArcStats, dev_addrs_patched) == 16 &&
              offsetof(BanzArcStats, sob_waits) == 20 &&
              offsetof(BanzArcStats, sob_signals) == 24 &&
              offsetof(BanzArcStats, roce_collectives) == 28 &&
              offsetof(BanzArcStats, roce_doorbells) == 32 &&
              offsetof(BanzArcStats, host_chain_breaks) == 36 &&
              offsetof(BanzArcStats, est_dispatch_cycles) == 40);
// Native callbacks only. ARC32 uses 28 bytes, a 64-bit host uses 56.
static_assert((sizeof(void*) == 4 || sizeof(void*) == 8) &&
              sizeof(BanzArcOps) == 7 * sizeof(void*) && offsetof(BanzArcOps, ctx) == 0 &&
              offsetof(BanzArcOps, push_qman) == sizeof(void*) &&
              offsetof(BanzArcOps, read_u32) == 2 * sizeof(void*) &&
              offsetof(BanzArcOps, write_u32) == 3 * sizeof(void*) &&
              offsetof(BanzArcOps, sob_wait) == 4 * sizeof(void*) &&
              offsetof(BanzArcOps, sob_signal) == 5 * sizeof(void*) &&
              offsetof(BanzArcOps, roce_doorbell) == 6 * sizeof(void*));

// Host admission limits. ABI 1 defines neither a storage cap nor an inner-loop budget.
inline constexpr std::uint32_t kArcVmMaxInstructions = 4096;
inline constexpr std::uint32_t kArcVmMaxWaves = 65536;
inline constexpr std::size_t kArcVmMaxProgramBytes =
    sizeof(BanzArcHeader) + kArcVmMaxInstructions * sizeof(BanzArcInsn);

enum class ArcVmError {
    kOk, kDisabled, kInvalidState, kStaleTicket, kCounterExhausted,
    kNullBuffer, kTruncated, kTrailingBytes, kBadMagic, kBadVersion, kBadChecksum,
    kEmptyProgram, kTooManyInstructions, kBadBudget, kBadOpcode, kBadSkip,
    kBadRange, kBadLength, kTooManyWaves, kBadWays,
    kWrongEntry, kMisaligned, kEmptyImage, kOversizeImage, kReadbackMismatch,
    kBadDeadline, kClockRegressed, kTimeout, kDeviceError, kIoFailure, kRestoreFailed
};

struct ArcVmBytes {
    const std::uint8_t* data;
    std::size_t size;
};

struct ArcVmWindow {
    std::uint64_t begin = 0;
    std::uint64_t limit = UINT64_MAX;  // Exclusive.

    constexpr bool contains(std::uint64_t start, std::uint64_t len) const noexcept {
        return begin <= start && start <= limit && len <= limit - start;
    }
};

// CRC-32/ISO-HDLC. The caller supplies a readable span for nonzero lengths.
inline std::uint32_t arc_vm_crc32(ArcVmBytes bytes) noexcept {
    std::uint32_t crc = UINT32_MAX;
    for (std::size_t i = 0; i < bytes.size; ++i) {
        crc ^= bytes.data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    return ~crc;
}

namespace arc_vm_detail {
using Error = ArcVmError;

// Explicit little-endian accesses also work on unaligned input.
template<class T>
inline void put(std::uint8_t* p, T value) noexcept {
    for (std::size_t i = 0; i < sizeof(T); ++i)
        p[i] = static_cast<std::uint8_t>(value >> (8 * i));
}

template<class T>
inline T get(const std::uint8_t* p) noexcept {
    T value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i)
        value |= static_cast<T>(p[i]) << (8 * i);
    return value;
}

inline void encode(std::uint8_t* p, const BanzArcInsn& in) noexcept {
    put(p, in.op);
    put(p + 2, in.flags);
    put(p + 4, in.count);
    put(p + 8, in.addr);
    put(p + 16, in.aux);
    put(p + 24, in.param0);
    put(p + 28, in.param1);
}

inline BanzArcInsn decode(const std::uint8_t* p) noexcept {
    return {get<std::uint16_t>(p), get<std::uint16_t>(p + 2), get<std::uint32_t>(p + 4),
            get<std::uint64_t>(p + 8), get<std::uint64_t>(p + 16),
            get<std::uint32_t>(p + 24), get<std::uint32_t>(p + 28)};
}

inline Error check_insn(const BanzArcInsn& in, std::size_t remaining,
                        ArcVmWindow window, std::uint32_t& waves_left) noexcept {
    const auto word = [window](std::uint64_t address) {
        return (address & 3u) == 0 && window.contains(address, 4);
    };
    switch (in.op) {
    case BANZ_ARC_OP_EXEC_BLOCK:
        if (!in.count) return Error::kBadLength;
        return window.contains(in.addr, in.count) ? Error::kOk : Error::kBadRange;
    case BANZ_ARC_OP_SKIP_IF_ZERO:
        if (in.count > remaining) return Error::kBadSkip;
        return word(in.addr) ? Error::kOk : Error::kBadRange;
    case BANZ_ARC_OP_WAVE_LOOP_2MME:
        // The VM reads the optional active count even when the maximum is zero.
        if (in.aux && !word(in.aux)) return Error::kBadRange;
        if (!in.count) return Error::kOk;
        if (!in.param0) return Error::kBadLength;
        if (in.count > waves_left) return Error::kTooManyWaves;
        waves_left -= in.count;
        return window.contains(in.addr, std::uint64_t{in.count} * in.param0)
            ? Error::kOk : Error::kBadRange;
    case BANZ_ARC_OP_PATCH_DEV_ADDR: {
        const auto offset = std::uint64_t{in.param0} * 4;
        if (!word(in.addr) || !window.contains(in.aux, offset + 4)) return Error::kBadRange;
        return word(in.aux + offset) ? Error::kOk : Error::kBadRange;
    }
    case BANZ_ARC_OP_SOB_SYNC:
        return Error::kOk;  // flags & 1 selects signal. A zero wait count uses 1000 ticks.
    case BANZ_ARC_OP_ROCE_INCHAIN:
        if (in.count < 2 || in.count > 16) return Error::kBadWays;
        // aux is a byte count, addr optionally points at a 64-byte reduction block.
        return !in.addr || window.contains(in.addr, 64) ? Error::kOk : Error::kBadRange;
    default:
        return Error::kBadOpcode;
    }
}
}  // namespace arc_vm_detail

struct ArcVmProgram {
    std::vector<std::uint8_t> bytes;  // BanzArcHeader followed by BanzArcInsn[].
    std::uint32_t crc32 = 0;          // Host metadata, never inserted in ABI 1.
    ArcVmBytes view() const noexcept { return {bytes.data(), bytes.size()}; }
};

struct ArcVmDecoded {
    BanzArcHeader header{};
    std::vector<BanzArcInsn> instructions;
};

// Validate in place without allocating. Check the count before doing size arithmetic.
[[nodiscard]] inline ArcVmError validate_arc_vm_program(
    ArcVmBytes bytes, std::uint32_t expected_crc, ArcVmWindow window = {}) noexcept {
    using E = ArcVmError;
    using arc_vm_detail::get;
    if (bytes.size < sizeof(BanzArcHeader)) return E::kTruncated;
    if (!bytes.data) return E::kNullBuffer;
    if (get<std::uint32_t>(bytes.data) != BANZ_ARC_ISA_MAGIC) return E::kBadMagic;
    if (get<std::uint32_t>(bytes.data + 4) != BANZ_ARC_ISA_ABI) return E::kBadVersion;
    const auto count = get<std::uint32_t>(bytes.data + 8);
    const auto steps = get<std::uint32_t>(bytes.data + 12);
    if (!count) return E::kEmptyProgram;
    if (count > kArcVmMaxInstructions) return E::kTooManyInstructions;
    const auto size = sizeof(BanzArcHeader) + count * sizeof(BanzArcInsn);
    if (bytes.size != size) return bytes.size < size ? E::kTruncated : E::kTrailingBytes;
    if (steps && steps < count) return E::kBadBudget;  // Admit the full fall-through path.
    if (arc_vm_crc32(bytes) != expected_crc) return E::kBadChecksum;
    auto waves = kArcVmMaxWaves;
    const auto* pc = bytes.data + sizeof(BanzArcHeader);
    for (std::uint32_t i = 0; i < count; ++i, pc += sizeof(BanzArcInsn)) {
        const auto error = arc_vm_detail::check_insn(arc_vm_detail::decode(pc),
                                                     count - i - 1, window, waves);
        if (error != E::kOk) return error;
    }
    return E::kOk;
}

[[nodiscard]] inline ArcVmError decode_arc_vm_program(
    const ArcVmProgram& program, ArcVmDecoded& out, ArcVmWindow window = {}) {
    out = {};
    const auto error = validate_arc_vm_program(program.view(), program.crc32, window);
    if (error != ArcVmError::kOk) return error;
    using arc_vm_detail::get;
    const auto* p = program.bytes.data();
    out.header = {get<std::uint32_t>(p), get<std::uint32_t>(p + 4),
                  get<std::uint32_t>(p + 8), get<std::uint32_t>(p + 12)};
    out.instructions.reserve(out.header.insn_count);
    for (p += sizeof(BanzArcHeader); p != program.bytes.data() + program.bytes.size();
         p += sizeof(BanzArcInsn))
        out.instructions.push_back(arc_vm_detail::decode(p));
    return ArcVmError::kOk;
}

class ArcVmProgramBuilder {
    using E = ArcVmError;
    ArcVmWindow window_;
    std::vector<BanzArcInsn> code_;
    std::uint32_t waves_left_ = kArcVmMaxWaves;
    E error_ = E::kOk;

public:
    explicit ArcVmProgramBuilder(ArcVmWindow window = {}) noexcept : window_(window) {}

    // Sticky failure prevents a rejected append from silently producing a valid prefix.
    [[nodiscard]] E append(const BanzArcInsn& in) {
        if (error_ != E::kOk) return error_;
        if (code_.size() >= kArcVmMaxInstructions) return error_ = E::kTooManyInstructions;
        auto waves = waves_left_;
        error_ = arc_vm_detail::check_insn(in, kArcVmMaxInstructions - code_.size() - 1,
                                           window_, waves);
        if (error_ == E::kOk) {
            code_.push_back(in);
            waves_left_ = waves;
        }
        return error_;
    }

    [[nodiscard]] E serialize(ArcVmProgram& out, std::uint32_t max_steps = 0) const {
        out = {};
        if (error_ != E::kOk) return error_;
        if (code_.empty()) return E::kEmptyProgram;
        if (max_steps && max_steps < code_.size()) return E::kBadBudget;
        ArcVmProgram result;
        result.bytes.resize(sizeof(BanzArcHeader) + code_.size() * sizeof(BanzArcInsn));
        auto* p = result.bytes.data();
        using arc_vm_detail::put;
        put<std::uint32_t>(p, BANZ_ARC_ISA_MAGIC);
        put<std::uint32_t>(p + 4, BANZ_ARC_ISA_ABI);
        put(p + 8, static_cast<std::uint32_t>(code_.size()));
        put(p + 12, max_steps);
        p += sizeof(BanzArcHeader);
        for (std::size_t i = 0; i < code_.size(); ++i, p += sizeof(BanzArcInsn)) {
            const auto& in = code_[i];
            if (in.op == BANZ_ARC_OP_SKIP_IF_ZERO && in.count > code_.size() - i - 1)
                return E::kBadSkip;
            arc_vm_detail::encode(p, in);
        }
        result.crc32 = arc_vm_crc32(result.view());
        out = std::move(result);
        return E::kOk;
    }
};

struct ArcVmImageSpec {
    std::uint64_t entry;
    std::size_t expected_bytes;  // Independently supplied release length.
    std::optional<std::uint32_t> crc32{};
};

[[nodiscard]] inline ArcVmError validate_arc_vm_image(
    ArcVmBytes image, ArcVmImageSpec spec) noexcept {
    using E = ArcVmError;
    if (spec.entry & 3u) return E::kMisaligned;
    if (spec.entry != kArcVmCaveBase) return E::kWrongEntry;
    if (!image.size || !spec.expected_bytes) return E::kEmptyImage;
    if (image.size > kArcVmCaveMaxBytes || spec.expected_bytes > kArcVmCaveMaxBytes)
        return E::kOversizeImage;
    if (image.size != spec.expected_bytes)
        return image.size < spec.expected_bytes ? E::kTruncated : E::kTrailingBytes;
    if (image.size & 3u) return E::kMisaligned;  // Whole-word host transfers.
    if (!image.data) return E::kNullBuffer;
    if (spec.crc32 && arc_vm_crc32(image) != *spec.crc32) return E::kBadChecksum;
    return E::kOk;
}

struct ArcVmReadback {
    ArcVmError error;
    std::size_t offset;  // Equal prefix length, or full image length on success.
};

[[nodiscard]] inline ArcVmReadback compare_arc_vm_readback(
    ArcVmBytes staged, ArcVmBytes actual) noexcept {
    using E = ArcVmError;
    if (!staged.size) return {E::kEmptyImage, 0};
    if (staged.size > kArcVmCaveMaxBytes) return {E::kOversizeImage, 0};
    if (!staged.data || (actual.size && !actual.data)) return {E::kNullBuffer, 0};
    std::size_t i = 0;
    for (; i < staged.size && i < actual.size; ++i)
        if (staged.data[i] != actual.data[i]) return {E::kReadbackMismatch, i};
    if (i < staged.size) return {E::kTruncated, i};
    if (i < actual.size) return {E::kTrailingBytes, i};
    return {E::kOk, i};
}

enum class ArcVmState {
    kDisabled, kStaged, kVerified, kRunning, kTimedOut, kRolledBack, kFaulted
};

struct ArcVmTicket {
    std::uint64_t generation;
    std::uint64_t sequence;
};

enum class ArcVmRestore { kUnconfirmed, kIdleAndRestored };

// One owner per card. Serialize transitions and their associated I/O under the
// card lock. Capture tickets when issuing work, never in a completion handler.
class ArcVmBridge {
    using S = ArcVmState;
    using E = ArcVmError;
    ArcVmWindow window_;
    S state_ = S::kDisabled;
    E fault_ = E::kOk;
    ArcVmTicket ticket_{};
    std::uint64_t last_tick_ = 0;
    std::uint64_t deadline_ = 0;
    std::array<std::uint8_t, kArcVmCaveMaxBytes> image_{};
    std::size_t size_ = 0;
    int vm_status_ = BANZ_ARC_OK;

    bool current(ArcVmTicket t) const noexcept {
        return t.generation == ticket_.generation && t.sequence == ticket_.sequence;
    }

    E fail(E error) noexcept {
        state_ = error == E::kTimeout ? S::kTimedOut : S::kFaulted;
        fault_ = error;
        return error;
    }

public:
    explicit ArcVmBridge(ArcVmWindow window) noexcept : window_(window) {}
    ArcVmBridge(const ArcVmBridge&) = delete;
    ArcVmBridge& operator=(const ArcVmBridge&) = delete;

    S state() const noexcept { return state_; }
    E fault() const noexcept { return fault_; }
    int vm_status() const noexcept { return vm_status_; }
    ArcVmTicket ticket() const noexcept { return ticket_; }
    std::uint64_t deadline() const noexcept { return deadline_; }
    bool legacy_allowed() const noexcept {
        return state_ == S::kDisabled || state_ == S::kRolledBack;
    }

    [[nodiscard]] E stage(ArcVmBytes image, ArcVmImageSpec spec) noexcept {
        if (!legacy_allowed()) return E::kInvalidState;
        if (!core_arc_vm_on()) return E::kDisabled;
        if (ticket_.generation == UINT64_MAX) return E::kCounterExhausted;
        ticket_ = {ticket_.generation + 1, 0};
        fault_ = E::kOk;
        vm_status_ = BANZ_ARC_OK;
        const E error = validate_arc_vm_image(image, spec);
        if (error != E::kOk) return fail(error);
        std::memmove(image_.data(), image.data, image.size);
        size_ = image.size;
        state_ = S::kStaged;
        return E::kOk;
    }

    // Write exactly this owned snapshot. The view expires on the next transition.
    [[nodiscard]] ArcVmBytes staged_image() const noexcept {
        return state_ == S::kStaged ? ArcVmBytes{image_.data(), size_} : ArcVmBytes{};
    }

    [[nodiscard]] ArcVmReadback verify(ArcVmTicket t, ArcVmBytes actual) noexcept {
        if (!current(t)) return {E::kStaleTicket, 0};
        if (state_ != S::kStaged) return {E::kInvalidState, 0};
        const auto result = compare_arc_vm_readback(staged_image(), actual);
        if (result.error != E::kOk) fail(result.error);
        else state_ = S::kVerified;
        return result;
    }

    // Only kOk authorizes one submission. Bind the new ticket() to that submission.
    [[nodiscard]] E start(ArcVmTicket t, const ArcVmProgram& program,
                          std::uint64_t now, std::uint64_t timeout) noexcept {
        if (!current(t)) return E::kStaleTicket;
        if (state_ != S::kVerified) return E::kInvalidState;
        if (!core_arc_vm_on()) return fail(E::kDisabled);
        const E error = validate_arc_vm_program(program.view(), program.crc32, window_);
        if (error != E::kOk) return fail(error);
        if (!timeout || timeout > UINT64_MAX - now) return fail(E::kBadDeadline);
        if (ticket_.sequence == UINT64_MAX) return fail(E::kCounterExhausted);
        ++ticket_.sequence;
        last_tick_ = now;
        deadline_ = now + timeout;
        state_ = S::kRunning;
        return E::kOk;
    }

    [[nodiscard]] E poll(ArcVmTicket t, std::uint64_t now) noexcept {
        if (!current(t)) return E::kStaleTicket;
        if (state_ != S::kRunning) return E::kInvalidState;
        if (now < last_tick_) return fail(E::kClockRegressed);
        if (now >= deadline_) return fail(E::kTimeout);
        last_tick_ = now;
        return E::kOk;
    }

    [[nodiscard]] E complete(ArcVmTicket t, std::uint64_t now, int status) noexcept {
        const E error = poll(t, now);  // A late completion cannot beat the watchdog.
        if (error != E::kOk) return error;
        vm_status_ = status;
        if (status == BANZ_ARC_ERR_TIMEOUT) return fail(E::kTimeout);
        if (status != BANZ_ARC_OK) return fail(E::kDeviceError);
        deadline_ = 0;
        state_ = S::kVerified;
        return E::kOk;
    }

    [[nodiscard]] E io_failure(ArcVmTicket t) noexcept {
        if (!current(t)) return E::kStaleTicket;
        if (state_ != S::kStaged && state_ != S::kVerified && state_ != S::kRunning)
            return E::kInvalidState;
        return fail(E::kIoFailure);
    }

    // The card owner must fence or reset outstanding work and verify restoration
    // before acknowledging it. Preserve the first fault for post-rollback logs.
    [[nodiscard]] E rollback(ArcVmTicket t, ArcVmRestore proof) noexcept {
        if (!current(t)) return E::kStaleTicket;
        if (legacy_allowed() || state_ == S::kRunning) return E::kInvalidState;
        if (proof != ArcVmRestore::kIdleAndRestored) {
            if (fault_ == E::kOk) fault_ = E::kRestoreFailed;
            state_ = S::kFaulted;
            return E::kRestoreFailed;
        }
        size_ = 0;
        deadline_ = 0;
        state_ = S::kRolledBack;
        return E::kOk;
    }
};

}  // namespace banz::core::chain
