// SPDX-License-Identifier: Apache-2.0
// BANZ_ALLOWED_MODULES=4 BANZ_CORE_ARC_VM=1 ./bench --cave-bin banz_arc_vm.bin [--crc32 HEX]
// Only synchronous copies to private HBM touch the card. All tickets and ticks are host-side.
#include "banz/hw_direct_scal.hpp"
#include "banz/core/chain/banz_arc_vm_bridge.hpp"
#include "banz_arc_isa.h"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace banz::core::chain;
using Error = ArcVmError;
using State = ArcVmState;
constexpr unsigned kCard = 4;
constexpr unsigned kCycles = 1000;
static_assert(kArcVmCaveBase == 0x40006000u && kArcVmCaveMaxBytes == 4096);

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void check(Error error, const char* operation) {
    if (error != Error::kOk)
        throw std::runtime_error(std::string(operation) + " bridge error " + std::to_string(int(error)));
}

struct Image {
    std::array<std::uint8_t, kArcVmCaveMaxBytes> bytes{};
    ArcVmImageSpec spec{};
    ArcVmBytes view() const { return {bytes.data(), spec.expected_bytes}; }
};

Image load_image(int argc, char** argv) {
    const char* path = "banz_arc_vm.bin";
    std::optional<std::uint32_t> expected;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        require(++i < argc, "missing option value");
        if (flag == "--cave-bin") {
            path = argv[i];
        } else if (flag == "--crc32") {
            std::string_view hex = argv[i];
            if (hex.starts_with("0x") || hex.starts_with("0X")) hex.remove_prefix(2);
            std::uint32_t crc = 0;
            const auto end = hex.data() + hex.size();
            const auto parsed = std::from_chars(hex.data(), end, crc, 16);
            require(parsed.ec == std::errc{} && parsed.ptr == end, "invalid CRC32");
            expected = crc;
        } else {
            throw std::runtime_error("usage: bench [--cave-bin FILE] [--crc32 HEX]");
        }
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.is_open(), "cannot open cave image");
    const std::streamoff length = file.tellg();
    Image image;
    require(length > 0 && length <= std::streamoff(image.bytes.size()), "expected 1 to 4096 bytes");
    file.seekg(0);
    file.read(reinterpret_cast<char*>(image.bytes.data()), length);
    require(file.good() && file.peek() == std::char_traits<char>::eof() && !file.bad(), "image read failed");
    require(length < 4 || std::memcmp(image.bytes.data(), "\177ELF", 4) != 0, "extract raw .text first");
    // Raw text has no link metadata. Pin the release CRC when supplied, otherwise measure transfer integrity.
    image.spec = {kArcVmCaveBase, std::size_t(length), expected};
    if (!expected) image.spec.crc32 = arc_vm_crc32(image.view());
    check(validate_arc_vm_image(image.view(), image.spec), "image length, entry or CRC32");
    return image;
}

struct Slot {
    ge::DirectScalCard& card;
    ge::HbmAlloc hbm;
    ~Slot() { if (hbm.valid()) card.free_hbm(hbm); }
};

void verify(ArcVmBridge& bridge, ArcVmBytes readback) {
    const auto result = bridge.verify(bridge.ticket(), readback);
    check(result.error, "readback");
    require(result.offset == readback.size && bridge.state() == State::kVerified, "short verification");
}

void rollback(ArcVmBridge& bridge, Error cause) {
    // PDMA has completed synchronously. No ARC submission or firmware write ever occurred.
    check(bridge.rollback(bridge.ticket(), ArcVmRestore::kIdleAndRestored), "rollback");
    require(bridge.state() == State::kRolledBack && bridge.legacy_allowed() &&
            bridge.fault() == cause && bridge.staged_image().size == 0, "rollback invariant");
}

void cycle(ArcVmBridge& bridge, ArcVmWindow window, const Image& image, ArcVmBytes readback, unsigned i) {
    ArcVmProgramBuilder builder(window);
    const std::uint32_t waves = 2 + i % 7;
    check(builder.append({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, waves, window.begin, 0, 64, 3}), "wave loop");
    check(builder.append({BANZ_ARC_OP_WAVE_LOOP_2MME, 0, 2, window.begin + 512, 0, 64, 3}), "second loop");
    ArcVmProgram program;
    check(builder.serialize(program, 2), "serialize");
    check(validate_arc_vm_program(program.view(), program.crc32, window), "program CRC32");

    check(bridge.stage(image.view(), image.spec), "stage");
    verify(bridge, readback);
    check(bridge.start(bridge.ticket(), program, 0, 10), "start");
    const auto run = bridge.ticket();
    check(bridge.poll(run, 1), "poll");
    check(bridge.complete(run, 2, BANZ_ARC_OK), "complete");
    require(bridge.state() == State::kVerified, "completion state");

    check(bridge.start(bridge.ticket(), program, 3, 10), "timeout start");
    const auto late = bridge.ticket();
    require(bridge.poll(late, 13) == Error::kTimeout && bridge.state() == State::kTimedOut &&
            !bridge.legacy_allowed(), "deadline did not fail closed");
    rollback(bridge, Error::kTimeout);
    check(bridge.stage(image.view(), image.spec), "re-stage");
    verify(bridge, readback);
    check(bridge.start(bridge.ticket(), program, 14, 10), "recovery start");
    const auto recovered = bridge.ticket();
    require(bridge.complete(late, 15, BANZ_ARC_OK) == Error::kStaleTicket, "accepted late completion");
    check(bridge.complete(recovered, 16, BANZ_ARC_OK), "recovery completion");
    rollback(bridge, Error::kOk);
}

void benchmark(const Image& image) {
    require(core_arc_vm_on(), "set BANZ_CORE_ARC_VM=1 for the bridge smoke test");
    ge::DirectScalCard card;
    std::string error;
    if (!card.open(kCard, &error)) throw std::runtime_error("open module 4: " + error);
    require(card.module_id() == kCard, "unexpected module");
    Slot slot{card, card.alloc_hbm(kArcVmCaveMaxBytes, &error)};
    if (!slot.hbm.valid()) throw std::runtime_error("alloc_hbm: " + error);
    const auto va = slot.hbm.dev_va;
    require(slot.hbm.bytes >= kArcVmCaveMaxBytes && va <= UINT64_MAX - kArcVmCaveMaxBytes &&
            (va >= kArcVmCaveBase + kArcVmCaveMaxBytes || va + kArcVmCaveMaxBytes <= kArcVmCaveBase),
            "unsafe staging range");
    const ArcVmWindow window{va, va + kArcVmCaveMaxBytes};
    ArcVmBridge bridge(window);
    check(bridge.stage(image.view(), image.spec), "initial stage");
    const auto staged = bridge.staged_image();
    auto* scratch = static_cast<std::uint8_t*>(card.scratch_host_ptr());
    const auto mapped = card.scratch_dev_va();
    require(scratch && mapped && card.scratch_bytes() >= staged.size, "missing mapped host scratch");
    std::memcpy(scratch, staged.data, staged.size);
    if (!card.memcpy_h2d(va, mapped, staged.size, nullptr, &error))
        throw std::runtime_error("memcpy_h2d: " + error);
    // Prevent a no-op download from passing by echoing the upload buffer.
    for (std::size_t i = 0; i < staged.size; ++i) scratch[i] ^= 0xff;
    if (!card.memcpy_d2h(mapped, va, staged.size, nullptr, &error))
        throw std::runtime_error("memcpy_d2h: " + error);
    std::array<std::uint8_t, kArcVmCaveMaxBytes> copy{};
    std::memcpy(copy.data(), scratch, staged.size);
    const ArcVmBytes readback{copy.data(), staged.size};
    verify(bridge, readback);  // Uses compare_arc_vm_readback against the owned snapshot.
    check(validate_arc_vm_image(readback, image.spec), "download CRC32");
    rollback(bridge, Error::kOk);

    check(bridge.stage(image.view(), image.spec), "negative stage");
    const auto flip = readback.size / 2;
    copy[flip] ^= 1;
    const auto bad = bridge.verify(bridge.ticket(), readback);
    require(bad.error == Error::kReadbackMismatch && bad.offset == flip &&
            bridge.state() == State::kFaulted && !bridge.legacy_allowed(), "missed byte flip");
    rollback(bridge, Error::kReadbackMismatch);
    copy[flip] ^= 1;

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (unsigned i = 0; i < kCycles; ++i) cycle(bridge, window, image, readback, i);
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    std::printf("module=%u hbm_bytes=%zu entry=0x%08x image_bytes=%zu crc32=0x%08x "
                "readback=exact flip_offset=%zu rollback=ok\n",
                kCard, kArcVmCaveMaxBytes, kArcVmCaveBase, readback.size, *image.spec.crc32, flip);
    std::printf("host_cycles=%u timeout_recoveries=%u total_us=%.3f mean_us=%.3f\n",
                kCycles, kCycles, us, us / kCycles);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        benchmark(load_image(argc, argv));
        std::puts("DESK1_ARC_VM_CARD_GATE2 PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DESK1_ARC_VM_CARD_GATE2 FAIL %s\n", e.what());
        return 1;
    }
}
