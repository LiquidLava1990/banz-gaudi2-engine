// SPDX-License-Identifier: Apache-2.0
#include "banz/core/chain/banz_arc_vm_bridge.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {
using namespace banz::core::chain;
using E = ArcVmError;
using S = ArcVmState;
constexpr auto restored = ArcVmRestore::kIdleAndRestored;
constexpr ArcVmWindow window{0x20, 0x8000};
unsigned checks = 0;
unsigned faults = 0;

void check(bool ok, const char* expression, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        std::exit(1);
    }
    ++checks;
}
#define CHECK(expr) check((expr), #expr, __LINE__)
#define REJECT(expr, expected) do { CHECK((expr) == (expected)); ++faults; } while (false)

void set_gate(const char* value) {
#ifdef _WIN32
    // The Windows CRT removes an environment variable on an empty assignment.
    const int rc = _putenv_s("BANZ_CORE_ARC_VM", value ? value : "");
#else
    const int rc = value ? setenv("BANZ_CORE_ARC_VM", value, 1) : unsetenv("BANZ_CORE_ARC_VM");
#endif
    if (rc) {
        std::perror("BANZ_CORE_ARC_VM");
        std::exit(1);
    }
}

void test_gate() {
    // Exercise a distinct empty string even on CRTs that collapse it to unset.
    static_assert(!arc_vm_detail::enabled("") && !arc_vm_detail::enabled(nullptr));
    set_gate(nullptr);
    CHECK(!core_arc_vm_on());
    for (const char* value : {"true", "0", "", "01", "11", "1 ", " 1", "1\n"}) {
        set_gate(value);
        CHECK(!core_arc_vm_on());
    }
    set_gate("1");
    CHECK(core_arc_vm_on());
}

constexpr BanzArcInsn block{BANZ_ARC_OP_EXEC_BLOCK, 1, 128, 0x1000, 0, 3, 0};
constexpr BanzArcInsn empty{BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 0, 0, 0, 0, 0};
constexpr BanzArcInsn sample[] = {
    {BANZ_ARC_OP_PATCH_DEV_ADDR, 0, 0, 48, 36, 1, 0},
    block,
    {BANZ_ARC_OP_SOB_SYNC, 1, 0, 0, 0, 1, 1},
    {BANZ_ARC_OP_SOB_SYNC, 0, 0, 0, 0, 1, 1},
    {BANZ_ARC_OP_ROCE_INCHAIN, 100, 4, 0x2000, 491520, 1, 1},
    {BANZ_ARC_OP_SKIP_IF_ZERO, 0, 1, 80, 0, 0, 0},
    block,
    {BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 16, 0x4000, 84, 64, 2},
    empty
};

ArcVmProgram build_sample() {
    ArcVmProgramBuilder builder(window);
    for (const auto& in : sample) CHECK(builder.append(in) == E::kOk);
    ArcVmProgram program;
    CHECK(builder.serialize(program) == E::kOk);
    return program;
}

void test_encoding(const ArcVmProgram& program) {
    constexpr std::uint8_t digits[] = {'1','2','3','4','5','6','7','8','9'};
    CHECK(arc_vm_crc32({digits, sizeof digits}) == 0xcbf43926u);
    CHECK(program.bytes.size() == 16 + 9 * 32);
    ArcVmDecoded decoded;
    CHECK(decode_arc_vm_program(program, decoded, window) == E::kOk);
    CHECK(decoded.header.magic == BANZ_ARC_ISA_MAGIC && decoded.header.abi == 1);
    CHECK(decoded.header.insn_count == 9 && decoded.header.max_steps == 0);
    CHECK(decoded.instructions.size() == 9);
    CHECK(std::memcmp(decoded.instructions.data(), sample, sizeof sample) == 0);
    ArcVmProgramBuilder rebuilt(window);
    for (const auto& in : decoded.instructions) CHECK(rebuilt.append(in) == E::kOk);
    ArcVmProgram copy;
    CHECK(rebuilt.serialize(copy) == E::kOk);
    CHECK(copy.bytes == program.bytes && copy.crc32 == program.crc32);
    CHECK(rebuilt.serialize(copy, 9) == E::kOk);
    CHECK(copy.bytes[12] == 9 && copy.crc32 != program.crc32);
    REJECT(rebuilt.serialize(copy, 8), E::kBadBudget);
    CHECK(copy.bytes.empty());

    // Independent golden bytes exercise both 64-bit fields and every field boundary.
    ArcVmProgramBuilder golden;
    CHECK(golden.append({BANZ_ARC_OP_ROCE_INCHAIN, 0x1234, 16, 0x0102030405060708ull,
                         0x1112131415161718ull, 0x21222324, 0x31323334}) == E::kOk);
    CHECK(golden.serialize(copy, 1) == E::kOk);
    constexpr std::uint8_t expected[] = {
        0x31,0x43,0x52,0x41, 1,0,0,0, 1,0,0,0, 1,0,0,0,
        6,0,0x34,0x12, 16,0,0,0, 8,7,6,5,4,3,2,1,
        0x18,0x17,0x16,0x15,0x14,0x13,0x12,0x11, 0x24,0x23,0x22,0x21, 0x34,0x33,0x32,0x31
    };
    CHECK(copy.bytes.size() == sizeof expected);
    CHECK(std::memcmp(copy.bytes.data(), expected, sizeof expected) == 0);
    copy.bytes.insert(copy.bytes.begin(), 0);
    CHECK(validate_arc_vm_program({copy.bytes.data() + 1, sizeof expected}, copy.crc32) == E::kOk);

    ArcVmProgramBuilder waves(window);
    REJECT(waves.serialize(copy), E::kEmptyProgram);
    CHECK(waves.append(empty) == E::kOk);
    CHECK(waves.serialize(copy) == E::kOk);
    CHECK(decode_arc_vm_program(copy, decoded, window) == E::kOk);
    CHECK(decoded.instructions.size() == 1 && decoded.instructions[0].count == 0);
}

void test_wire_faults(const ArcVmProgram& good) {
    ArcVmDecoded out;
    const auto mutate = [&](std::size_t index, std::uint8_t value, bool reseal = false) {
        auto bad = good;
        bad.bytes.at(index) = value;
        if (reseal) bad.crc32 = arc_vm_crc32(bad.view());
        return decode_arc_vm_program(bad, out, window);
    };
    REJECT(mutate(0, 0), E::kBadMagic);
    REJECT(mutate(4, 2), E::kBadVersion);
    REJECT(mutate(8, 0), E::kEmptyProgram);
    REJECT(mutate(11, 0xff), E::kTooManyInstructions);
    REJECT(mutate(12, 1), E::kBadBudget);
    REJECT(mutate(16, 99, true), E::kBadOpcode);
    REJECT(mutate(16 + 5 * 32 + 4, 4, true), E::kBadSkip);
    REJECT(mutate(16 + 8, 0, true), E::kBadRange);
    REJECT(mutate(16 + 2, 1), E::kBadChecksum);
    REJECT(validate_arc_vm_program(good.view(), good.crc32 ^ 1), E::kBadChecksum);
    REJECT(validate_arc_vm_program({nullptr, 16}, 0), E::kNullBuffer);
    REJECT(validate_arc_vm_program({good.bytes.data(), 15}, 0), E::kTruncated);
    auto bad = good;
    bad.bytes.pop_back();
    REJECT(decode_arc_vm_program(bad, out), E::kTruncated);
    bad = good;
    bad.bytes.push_back(0);
    REJECT(decode_arc_vm_program(bad, out), E::kTrailingBytes);
    CHECK(out.instructions.empty() && out.header.insn_count == 0);
}

void test_limits() {
    const auto admit = [](BanzArcInsn in, ArcVmWindow range = {}) {
        return ArcVmProgramBuilder(range).append(in);
    };
    CHECK(window.contains(window.limit, 0));
    CHECK(window.contains(window.begin, window.limit - window.begin));
    CHECK(!window.contains(window.limit + 1, 0));
    CHECK(!window.contains(window.begin - 1, 1));
    CHECK(!ArcVmWindow{}.contains(UINT64_MAX - 10, 11));
    CHECK(ArcVmWindow{}.contains(UINT64_MAX - 10, 10));
    REJECT(admit({99, 0, 0, 0, 0, 0, 0}), E::kBadOpcode);
    REJECT(admit({BANZ_ARC_OP_EXEC_BLOCK, 0, 11, UINT64_MAX - 10, 0, 0, 0}), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_EXEC_BLOCK, 0, 0, 0, 0, 0, 0}), E::kBadLength);
    REJECT(admit({BANZ_ARC_OP_SKIP_IF_ZERO, 0, UINT32_MAX, 80, 0, 0, 0}), E::kBadSkip);
    REJECT(admit({BANZ_ARC_OP_SKIP_IF_ZERO, 0, 0, 81, 0, 0, 0}), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_PATCH_DEV_ADDR, 0, 0, 48, UINT64_MAX - 7, 2, 0}), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_PATCH_DEV_ADDR, 0, 0, 48, 32, UINT32_MAX, 0}, window), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_PATCH_DEV_ADDR, 0, 0, 0x8000, 32, 0, 0}, window), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 2, UINT64_MAX - 10, 0, 6, 1}), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 2, 32, 0, 0x80000000, 1}, window), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 0, 0, 0x8000, 0, 0}, window), E::kBadRange);
    REJECT(admit({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 1, 0, 0, 0, 0}), E::kBadLength);
    REJECT(admit({BANZ_ARC_OP_ROCE_INCHAIN, 0, 1, 0, 0, 0, 0}), E::kBadWays);
    REJECT(admit({BANZ_ARC_OP_ROCE_INCHAIN, 0, 17, 0, 0, 0, 0}), E::kBadWays);
    REJECT(admit({BANZ_ARC_OP_ROCE_INCHAIN, 0, 2, 0x7fc1, 0, 0, 0}, window), E::kBadRange);
    CHECK(admit({BANZ_ARC_OP_ROCE_INCHAIN, 0, 2, 0x7fc0, UINT64_MAX, 0, 0}, window) == E::kOk);
    CHECK(admit({BANZ_ARC_OP_ROCE_INCHAIN, 0, 16, 0, 1, 0, 0}, window) == E::kOk);

    ArcVmProgram p;
    ArcVmProgramBuilder skip;
    CHECK(skip.append({BANZ_ARC_OP_SKIP_IF_ZERO, 0, 1, 80, 0, 0, 0}) == E::kOk);
    REJECT(skip.serialize(p), E::kBadSkip);
    CHECK(skip.append(block) == E::kOk && skip.serialize(p) == E::kOk);
    CHECK(validate_arc_vm_program(p.view(), p.crc32) == E::kOk);
    ArcVmProgramBuilder waves;
    CHECK(waves.append({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, kArcVmMaxWaves, 0, 0, 4, 1}) == E::kOk);
    REJECT(waves.append(sample[7]), E::kTooManyWaves);
    CHECK(waves.serialize(p) == E::kTooManyWaves && p.bytes.empty());
    ArcVmProgramBuilder full;
    for (std::uint32_t i = 0; i < kArcVmMaxInstructions; ++i)
        if (full.append(block) != E::kOk) CHECK(false);
    CHECK(full.serialize(p) == E::kOk && p.bytes.size() == kArcVmMaxProgramBytes);
    CHECK(validate_arc_vm_program(p.view(), p.crc32) == E::kOk);
    REJECT(full.append(block), E::kTooManyInstructions);
    CHECK(full.serialize(p) == E::kTooManyInstructions && p.bytes.empty());
}

constexpr std::array<std::uint8_t, 8> image{0x10, 0x90, 3, 4, 5, 6, 7, 8};
constexpr ArcVmBytes binary{image.data(), image.size()};
const ArcVmImageSpec spec{kArcVmCaveBase, image.size(), arc_vm_crc32(binary)};

void test_image() {
    CHECK(validate_arc_vm_image(binary, spec) == E::kOk);
    std::array<std::uint8_t, kArcVmCaveMaxBytes + 1> big{};
    CHECK(validate_arc_vm_image({big.data(), 4096}, {kArcVmCaveBase, 4096, {}}) == E::kOk);
    REJECT(validate_arc_vm_image({nullptr, 0}, spec), E::kEmptyImage);
    REJECT(validate_arc_vm_image({nullptr, 8}, spec), E::kNullBuffer);
    REJECT(validate_arc_vm_image({big.data(), big.size()}, spec), E::kOversizeImage);
    REJECT(validate_arc_vm_image({big.data(), SIZE_MAX}, spec), E::kOversizeImage);
    REJECT(validate_arc_vm_image(binary, {kArcVmCaveBase, SIZE_MAX, {}}), E::kOversizeImage);
    REJECT(validate_arc_vm_image(binary, {kArcVmCaveBase + 2, 8, {}}), E::kMisaligned);
    REJECT(validate_arc_vm_image(binary, {kArcVmCaveBase + 4, 8, {}}), E::kWrongEntry);
    REJECT(validate_arc_vm_image(binary, {UINT64_MAX - 3, 8, {}}), E::kWrongEntry);
    REJECT(validate_arc_vm_image({image.data(), 7}, {kArcVmCaveBase, 7, {}}), E::kMisaligned);
    REJECT(validate_arc_vm_image({image.data(), 4}, spec), E::kTruncated);
    REJECT(validate_arc_vm_image(binary, {kArcVmCaveBase, 4, {}}), E::kTrailingBytes);
    REJECT(validate_arc_vm_image(binary, {kArcVmCaveBase, 8, 0u}), E::kBadChecksum);
    auto actual = image;
    const auto compare = [&](std::size_t n) { return compare_arc_vm_readback(binary, {actual.data(), n}); };
    CHECK(compare(8).error == E::kOk && compare(8).offset == 8);
    REJECT(compare(5).error, E::kTruncated);
    CHECK(compare(5).offset == 5);
    REJECT(compare_arc_vm_readback({image.data(), 4}, binary).error, E::kTrailingBytes);
    CHECK(compare_arc_vm_readback({image.data(), 4}, binary).offset == 4);
    REJECT(compare_arc_vm_readback(binary, {nullptr, 8}).error, E::kNullBuffer);
    actual[7] ^= 1;
    REJECT(compare(8).error, E::kReadbackMismatch);
    CHECK(compare(8).offset == 7);
    actual[2] ^= 1;
    CHECK(compare(8).offset == 2 && compare(5).offset == 2);
    actual[0] ^= 1;
    CHECK(compare(8).offset == 0);
}

void ready(ArcVmBridge& bridge) {
    auto source = image;
    CHECK(bridge.stage({source.data(), source.size()}, spec) == E::kOk);
    source.fill(0);
    CHECK(bridge.state() == S::kStaged && !bridge.legacy_allowed());
    const auto owned = bridge.staged_image();
    CHECK(owned.size == image.size() && std::memcmp(owned.data, image.data(), owned.size) == 0);
    CHECK(bridge.verify(bridge.ticket(), binary).error == E::kOk);
    CHECK(bridge.state() == S::kVerified && bridge.staged_image().size == 0);
}

void test_lifecycle(const ArcVmProgram& program) {
    static_assert(!std::is_copy_constructible_v<ArcVmBridge>);
    static_assert(!std::is_move_constructible_v<ArcVmBridge>);
    ArcVmBridge bridge(window);
    CHECK(bridge.state() == S::kDisabled && bridge.legacy_allowed());
    const auto initial = bridge.ticket();
    REJECT(bridge.rollback(initial, restored), E::kInvalidState);
    set_gate("0");
    REJECT(bridge.stage(binary, spec), E::kDisabled);
    CHECK(bridge.legacy_allowed() && bridge.ticket().generation == 0);
    set_gate("1");
    ready(bridge);
    const auto verified = bridge.ticket();
    CHECK(verified.generation == 1 && verified.sequence == 0);
    REJECT(bridge.start(initial, program, 10, 5), E::kStaleTicket);
    CHECK(bridge.start(verified, program, 10, 5) == E::kOk);
    const auto first = bridge.ticket();
    CHECK(first.sequence == 1 && bridge.deadline() == 15);
    REJECT(bridge.start(first, program, 12, 500), E::kInvalidState);
    REJECT(bridge.stage(binary, spec), E::kInvalidState);
    REJECT(bridge.rollback(first, restored), E::kInvalidState);
    CHECK(bridge.state() == S::kRunning && bridge.deadline() == 15);
    CHECK(bridge.poll(first, 13) == E::kOk);
    CHECK(bridge.complete(first, 14, BANZ_ARC_OK) == E::kOk);
    CHECK(bridge.state() == S::kVerified && bridge.deadline() == 0);
    REJECT(bridge.complete(first, 14, BANZ_ARC_OK), E::kInvalidState);
    CHECK(bridge.start(bridge.ticket(), program, 15, 5) == E::kOk);
    const auto second = bridge.ticket();
    CHECK(second.sequence == 2 && second.generation == first.generation);
    REJECT(bridge.complete(first, 16, BANZ_ARC_OK), E::kStaleTicket);
    CHECK(bridge.poll(second, 19) == E::kOk);
    REJECT(bridge.poll(second, 20), E::kTimeout);
    CHECK(bridge.state() == S::kTimedOut && bridge.fault() == E::kTimeout);
    CHECK(!bridge.legacy_allowed());
    REJECT(bridge.complete(second, 21, BANZ_ARC_OK), E::kInvalidState);
    REJECT(bridge.rollback(second, ArcVmRestore::kUnconfirmed), E::kRestoreFailed);
    CHECK(bridge.state() == S::kFaulted && !bridge.legacy_allowed());
    CHECK(bridge.rollback(second, restored) == E::kOk);
    CHECK(bridge.state() == S::kRolledBack && bridge.legacy_allowed());
    CHECK(bridge.fault() == E::kTimeout && bridge.deadline() == 0);
    REJECT(bridge.start(second, program, 21, 1), E::kInvalidState);
    REJECT(bridge.verify(second, binary).error, E::kInvalidState);
    REJECT(bridge.rollback(second, restored), E::kInvalidState);
    ready(bridge);
    CHECK(bridge.ticket().generation == 2 && bridge.ticket().sequence == 0);
    CHECK(bridge.fault() == E::kOk);
    CHECK(bridge.start(bridge.ticket(), program, 100, 20) == E::kOk);
    REJECT(bridge.poll(first, 999), E::kStaleTicket);
    REJECT(bridge.io_failure(first), E::kStaleTicket);
    CHECK(bridge.complete(bridge.ticket(), 119, BANZ_ARC_OK) == E::kOk);
    CHECK(bridge.rollback(bridge.ticket(), restored) == E::kOk);
    CHECK(bridge.legacy_allowed());
}

void test_recovery(const ArcVmProgram& program) {
    ArcVmBridge bridge(window);
    const auto recover = [&](E cause) {
        CHECK(!bridge.legacy_allowed() && bridge.fault() == cause);
        CHECK(bridge.rollback(bridge.ticket(), restored) == E::kOk);
        CHECK(bridge.legacy_allowed() && bridge.fault() == cause);
    };
    REJECT(bridge.stage({nullptr, 0}, spec), E::kEmptyImage);
    recover(E::kEmptyImage);
    const auto stale = bridge.ticket();
    CHECK(bridge.stage(binary, spec) == E::kOk);
    REJECT(bridge.start(bridge.ticket(), program, 1, 1), E::kInvalidState);
    REJECT(bridge.verify(stale, binary).error, E::kStaleTicket);
    auto flipped = image;
    flipped[3] ^= 1;
    const auto bad = bridge.verify(bridge.ticket(), {flipped.data(), flipped.size()});
    REJECT(bad.error, E::kReadbackMismatch);
    CHECK(bad.offset == 3 && bridge.state() == S::kFaulted);
    recover(E::kReadbackMismatch);
    ready(bridge);
    auto invalid = program;
    invalid.bytes.back() ^= 1;
    REJECT(bridge.start(bridge.ticket(), invalid, 1, 10), E::kBadChecksum);
    CHECK(bridge.ticket().sequence == 0);
    recover(E::kBadChecksum);
    ready(bridge);
    set_gate("true");
    REJECT(bridge.start(bridge.ticket(), program, 1, 10), E::kDisabled);
    recover(E::kDisabled);
    set_gate("1");
    ready(bridge);
    REJECT(bridge.start(bridge.ticket(), program, UINT64_MAX - 10, 11), E::kBadDeadline);
    recover(E::kBadDeadline);
    ready(bridge);
    REJECT(bridge.start(bridge.ticket(), program, 1, 0), E::kBadDeadline);
    recover(E::kBadDeadline);
    ready(bridge);
    CHECK(bridge.start(bridge.ticket(), program, UINT64_MAX - 10, 10) == E::kOk);
    REJECT(bridge.complete(bridge.ticket(), UINT64_MAX, BANZ_ARC_OK), E::kTimeout);
    recover(E::kTimeout);
    ready(bridge);
    CHECK(bridge.start(bridge.ticket(), program, 10, 5) == E::kOk);
    CHECK(bridge.poll(bridge.ticket(), 12) == E::kOk);
    REJECT(bridge.poll(bridge.ticket(), 11), E::kClockRegressed);
    recover(E::kClockRegressed);
    ready(bridge);
    CHECK(bridge.start(bridge.ticket(), program, 1, 10) == E::kOk);
    REJECT(bridge.complete(bridge.ticket(), 2, BANZ_ARC_ERR_TIMEOUT), E::kTimeout);
    CHECK(bridge.vm_status() == BANZ_ARC_ERR_TIMEOUT);
    recover(E::kTimeout);
    ready(bridge);
    CHECK(bridge.start(bridge.ticket(), program, 1, 10) == E::kOk);
    REJECT(bridge.complete(bridge.ticket(), 2, BANZ_ARC_ERR_BAD_TARGET), E::kDeviceError);
    CHECK(bridge.vm_status() == BANZ_ARC_ERR_BAD_TARGET);
    recover(E::kDeviceError);
    ready(bridge);
    CHECK(bridge.start(bridge.ticket(), program, 1, 10) == E::kOk);
    REJECT(bridge.io_failure(bridge.ticket()), E::kIoFailure);
    recover(E::kIoFailure);
    ArcVmBridge restricted({0x1000, 0x8000});
    ready(restricted);
    REJECT(restricted.start(restricted.ticket(), program, 1, 10), E::kBadRange);
    CHECK(!restricted.legacy_allowed());
    CHECK(restricted.rollback(restricted.ticket(), restored) == E::kOk);
}

#ifdef BANZ_ARC_VM_LINK_SIM
// Optional cross-check with the unmodified C implementation on a little-endian host.
void test_c_vm(const ArcVmProgram& program) {
    BanzArcHeader header{};
    BanzArcInsn code[9]{};
    std::memcpy(&header, program.bytes.data(), sizeof header);
    std::memcpy(code, program.bytes.data() + sizeof header, sizeof code);
    CHECK(header.insn_count == 9);
    struct Sim {
        unsigned pushes = 0;
        unsigned peers = 0;
        unsigned signals = 0;
        unsigned active = 3;
        unsigned patched = 0;
    } sim;
    BanzArcOps ops{};
    ops.ctx = &sim;
    ops.push_qman = [](void* ctx, std::uint64_t addr, std::uint32_t len,
                       std::uint32_t mask, std::uint32_t bank) {
        const auto n = static_cast<Sim*>(ctx)->pushes++;
        if (n == 0) CHECK(addr == 0x1000 && len == 128 && mask == 3 && bank == 1);
        else if (n == 1) CHECK(addr == 0x2000 && len == 64 && mask == 1 && bank == 0);
        else CHECK(addr == 0x4000 + (n - 2) * 64 && len == 64 && mask == 2 && bank == (n & 1));
        return 0;
    };
    ops.read_u32 = [](void* ctx, std::uint64_t addr) -> std::uint32_t {
        if (addr == 40) return 0x12345678;
        if (addr == 84) return static_cast<Sim*>(ctx)->active;
        CHECK(addr == 80);
        return 0;
    };
    ops.write_u32 = [](void* ctx, std::uint64_t addr, std::uint32_t value) {
        CHECK(addr == 48);
        static_cast<Sim*>(ctx)->patched = value;
    };
    ops.sob_wait = [](void* ctx, std::uint32_t id, std::uint32_t target, std::uint32_t ticks) {
        const auto& state = *static_cast<Sim*>(ctx);
        CHECK(id == 1 && target == 1 && state.signals == 1);
        CHECK(ticks == (state.peers ? 100u : 1000u));
        return 0;
    };
    ops.sob_signal = [](void* ctx, std::uint32_t id, std::uint32_t inc) {
        CHECK(id == 1 && inc == 1);
        ++static_cast<Sim*>(ctx)->signals;
    };
    ops.roce_doorbell = [](void* ctx, std::uint32_t peer, std::uint64_t bytes) {
        CHECK(peer == ++static_cast<Sim*>(ctx)->peers && bytes == 491520);
        return 0;
    };
    BanzArcStats stats{};
    CHECK(banz_arc_vm_run(&header, code, &ops, &stats) == BANZ_ARC_OK);
    CHECK(stats.insns_executed == 8 && stats.empty_skipped == 2);
    CHECK(stats.qman_blocks_pushed == 5 && stats.mme_waves_dispatched == 3);
    CHECK(stats.roce_doorbells == 3 && stats.sob_waits == 2 && sim.patched == 0x12345678);
    sim = {};
    sim.active = 0;
    CHECK(banz_arc_vm_run(&header, code, &ops, &stats) == BANZ_ARC_OK);
    CHECK(stats.empty_skipped == 3 && stats.mme_waves_dispatched == 0 && sim.pushes == 2);
    sim = {};
    sim.active = 17;
    REJECT(banz_arc_vm_run(&header, code, &ops, &stats), BANZ_ARC_ERR_BAD_TARGET);
}
#endif
}  // namespace

int main() {
    test_gate();
    const auto program = build_sample();
    test_encoding(program);
    test_wire_faults(program);
    test_limits();
    test_image();
    test_lifecycle(program);
    test_recovery(program);
#ifdef BANZ_ARC_VM_LINK_SIM
    test_c_vm(program);
#endif
    CHECK(faults >= 15);
    std::printf("PASS: %u checks, %u rejected faults\n", checks, faults);
    return 0;
}
