// SPDX-License-Identifier: Apache-2.0
#include "../include/banz/core/rot_layout_plan.hpp"

#include <cstdio>
#include <string>

namespace {
using namespace banz::core;
using U = std::uint64_t;
constexpr U max64 = std::numeric_limits<U>::max();
constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();
constexpr auto rot = RotVsEdmaChoice::Rot;
constexpr auto edma = RotVsEdmaChoice::DirectEdma;
constexpr RotPolicy policy{{0x100000, 0x80000}, {0x200000, 0x80000}, 2, 37, 9};
constexpr RotJob tile{RotKind::Transpose, 2, 2, {64, 64, 0, 0},
                      {RotMemory::Hbm, 0, 8192}, {RotMemory::Sram, 0, 8192}};
constexpr auto batch = [] {
    std::array<RotJob, 6> jobs{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i] = tile;
        jobs[i].src.offset = jobs[i].dst.offset = i * 8192;
    }
    return jobs;
}();
static_assert(kMaxRotEngines == 2 && make_rot_layout_plan(policy, batch).has_value());

int checks = 0, faults = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        std::exit(1);
    }
    ++checks;
}
void reject(bool rejected, const char* name) {
    check(rejected, name);
    ++faults;
}

void set_gate(const char* value) {
#ifdef _WIN32
    const int rc = _putenv_s("BANZ_CORE_ROT_LAYOUT", value ? value : "");
#else
    const int rc = value ? setenv("BANZ_CORE_ROT_LAYOUT", value, 1) : unsetenv("BANZ_CORE_ROT_LAYOUT");
#endif
    check(rc == 0, "set environment");
}
void gate_tests() {
    const char* old = std::getenv("BANZ_CORE_ROT_LAYOUT");
    const bool present = old != nullptr;
    const std::string saved = present ? old : "";
    set_gate(nullptr);
    check(!core_rot_layout_on(), "off by default");
    for (auto s : {"0", "", "01", "1 ", " 1", "1\n", "11", "true", "on", "+1"}) {
        set_gate(s);
        check(!core_rot_layout_on(), "exact opt in only");
    }
    set_gate("1");
    check(core_rot_layout_on(), "enabled");
    set_gate(present ? saved.c_str() : nullptr);
}

void scheduling() {
    auto plan = make_rot_layout_plan(policy, batch);
    check(plan && validate_rot_layout_plan(policy, batch, *plan), "canonical plan");
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const auto& a = plan->jobs[i];
        check(a.choice == rot && a.engine == i % 2, "alternating assignments");
        check(a.sob.id == 37 + i && a.sob.generation == 9, "leased completion");
        check(a.src_va == policy.hbm.base + i * 8192 &&
              a.dst_va == policy.sram.base + i * 8192 && a.bytes == 8192, "adjacent intervals");
    }
    check(plan->load[0] == 384 && plan->load[1] == 384, "balanced tick totals");
    auto p = policy;
    p.engines = 1;
    const auto serial = make_rot_layout_plan(p, batch);
    check(serial && serial->load[0] == 768 && !serial->load[1], "one engine");
    p = policy;
    ++p.generation;
    const auto next = make_rot_layout_plan(p, batch);
    check(next && next->jobs[0].sob.generation == 10, "generation advance");
    reject(!validate_rot_layout_plan(p, batch, *plan), "stale batch");
    auto changed = *plan;
    changed.jobs[2].sob.id = changed.jobs[1].sob.id;
    reject(!validate_rot_layout_plan(policy, batch, changed), "duplicate SOB");
    changed = *plan;
    changed.jobs[0].engine = 2;
    reject(!validate_rot_layout_plan(policy, batch, changed), "invalid assignment");
    changed = *plan;
    changed.jobs[2].dst_va = changed.jobs[1].dst_va;
    reject(!validate_rot_layout_plan(policy, batch, changed), "modified address");
    changed = *plan;
    ++changed.load[0];
    reject(!validate_rot_layout_plan(policy, batch, changed), "incorrect tick sum");

    auto mixed = batch;
    mixed[0].shape = {128, 128, 0, 0};
    mixed[0].src = {RotMemory::Hbm, 65536, 32768};
    mixed[0].dst = {RotMemory::Sram, 65536, 32768};
    mixed[3].kind = RotKind::Copy;
    auto split = make_rot_layout_plan(policy, mixed);
    check(split && split->jobs[0].engine == 0 && split->jobs[1].engine == 1 &&
          split->jobs[2].engine == 1 && split->jobs[4].engine == 1, "least loaded engine");
    check(split->jobs[3].choice == edma && !split->jobs[3].engine, "copy bypass");
    check(split->load[0] == 448 && split->load[1] == 384, "copy excluded from ROT load");
    auto job = tile;
    job.rank = 4;
    job.shape = {2, 2, 16, 64};
    auto layout = [&](RotKind kind, std::array<U, 4> expected) {
        job.kind = kind;
        auto out = make_rot_layout_plan(policy, std::array{job});
        check(out && out->jobs[0].choice == rot && out->jobs[0].output_shape == expected,
              "4D permutation");
    };
    layout(RotKind::Transpose, {2, 2, 64, 16});
    job.shape = {2, 32, 4, 16};
    layout(RotKind::NchwToNhwc, {2, 4, 16, 32});
    job.shape = {2, 4, 16, 32};
    layout(RotKind::NhwcToNchw, {2, 32, 4, 16});

    job = tile;
    job.accept_original_layout = true;
    job.shape = {32, 128, 0, 0};
    check(choose_rot_vs_edma(policy, job) == rot, "profitable transform");
    p = policy;
    p.rot_setup = 200;
    auto same = make_rot_layout_plan(p, std::array{job});
    check(same && same->jobs[0].choice == edma && same->jobs[0].output_shape == job.shape,
          "latency tie preserves original");
    p.rot_setup++;
    check(choose_rot_vs_edma(p, job) == edma, "slower transform");
    job.accept_original_layout = false;
    check(choose_rot_vs_edma(p, job) == rot, "mandatory transform");
    job.accept_original_layout = true;
    job.shape = {8, 512, 0, 0};
    check(choose_rot_vs_edma(policy, job) == edma, "shape fallback");
    job.shape = {16, 16, 0, 0};
    job.src.bytes = job.dst.bytes = 512;
    check(choose_rot_vs_edma(policy, job) == edma, "small fallback");
    job.shape = {1, 256, 0, 0};
    job.accept_original_layout = false;
    check(choose_rot_vs_edma(policy, job) == edma, "singleton permutation");
    job = tile;
    job.src.offset = job.dst.offset = policy.hbm.bytes - 8192;
    check(choose_rot_vs_edma(policy, job) == rot, "exact end fits");
}

void invalid_jobs() {
    auto bad_policy = [](auto mutate, const char* label) {
        auto p = policy;
        mutate(p);
        reject(!make_rot_layout_plan(p, batch), label);
    };
    bad_policy([](auto& p){ p.engines = 0; }, "zero engines");
    bad_policy([](auto& p){ p.engines = 3; }, "third engine");
    bad_policy([](auto& p){ p.first_sob = max32 - 4; }, "SOB wrap");
    bad_policy([](auto& p){ p.generation = 0; }, "missing generation");
    bad_policy([](auto& p){ p.hbm.base = max64 - 127; }, "HBM endpoint wrap");
    bad_policy([](auto& p){ p.sram.bytes = max64; }, "SRAM endpoint wrap");
    bad_policy([](auto& p){ p.sram.base = p.hbm.base + 128; }, "overlapping apertures");
    bad_policy([](auto& p){ p.hbm.bytes = 0; }, "empty aperture");
    bad_policy([](auto& p){ ++p.sram.base; }, "base alignment");
    bad_policy([](auto& p){ p.alignment = 0; }, "zero alignment");
    bad_policy([](auto& p){ p.alignment = 192; }, "nonbinary alignment");
    bad_policy([](auto& p){ p.tile_elements = 0; }, "zero tile");
    bad_policy([](auto& p){ p.rot_bytes_per_tick = 0; }, "zero ROT rate");
    bad_policy([](auto& p){ p.edma_bytes_per_tick = 0; }, "zero copy rate");
    bad_policy([](auto& p){ p.rot_setup = max64; }, "latency wrap");
    bad_policy([](auto& p){ p.rot_setup = max64 / 2; }, "load wrap");
    reject(!make_rot_layout_plan(policy, std::array<RotJob, 0>{}), "empty batch");
    auto bad_job = [](auto mutate, const char* label) {
        auto jobs = batch;
        mutate(jobs[1]);
        reject(!make_rot_layout_plan(policy, jobs), label);
    };
    bad_job([](auto& j){ j.rank = 3; }, "rank");
    bad_job([](auto& j){ j.shape[2] = 1; }, "unused extent");
    bad_job([](auto& j){ j.shape[0] = 0; }, "zero extent");
    bad_job([](auto& j){ j.shape[0] = max64 / 2 + 1; }, "element product wrap");
    bad_job([](auto& j){ j.rank = 4; j.shape = {2,16,32,max64}; }, "4D overflow");
    bad_job([](auto& j){ j.element_bytes = 3; }, "element width");
    bad_job([](auto& j){ j.kind = static_cast<RotKind>(42); }, "unknown transform");
    bad_job([](auto& j){ j.kind = RotKind::NchwToNhwc; }, "rank mismatch");
    bad_job([](auto& j){ j.shape = {8,512,0,0}; }, "required unaligned transform");
    bad_job([](auto& j){ j.src.bytes = 0; }, "zero bytes");
    bad_job([](auto& j){ --j.dst.bytes; }, "short output");
    bad_job([](auto& j){ j.src.memory = static_cast<RotMemory>(9); }, "memory kind");
    bad_job([](auto& j){ ++j.src.offset; }, "unaligned input");
    bad_job([](auto& j){ ++j.dst.offset; }, "unaligned output");
    bad_job([](auto& j){ j.src.offset = max64 - 127; }, "wrapped offset");
    bad_job([](auto& j){ j.dst.offset = policy.sram.bytes - 128; }, "past end");
    bad_job([](auto& j){ j.dst = j.src; }, "self copy");
    bad_job([](auto& j){ j.dst = j.src; j.dst.offset += 128; }, "partial alias");
    bad_job([](auto& j){ j.src.offset = 0; }, "shared input");
    bad_job([](auto& j){ j.dst.offset -= 128; }, "output collision");
    bad_job([](auto& j){ j.src = batch[0].dst; }, "read after write");
    bad_job([](auto& j){ j.dst = batch[0].src; }, "write after read");
}

void coloring() {
    for (unsigned colors : {3u, 8u, 16u}) {
        for (U stride : {1u, 256u, 3072u, 4097u}) {
            U last = 0;
            for (unsigned i = 0; i <= colors; ++i) {
                const auto offset = hbm_channel_color_offset(i, stride, 256, colors);
                check(offset && *offset % 256 == 0 && (*offset / 256) % colors == i % colors &&
                      (!i || *offset >= last + stride), "aligned color progression");
                last = *offset;
            }
        }
    }
    constexpr RotWindow hbm{4096 * 7, 4096 * 8};
    constexpr std::array<U, 4> sizes{8192, 4097, 1, 12288};
    const auto map = compute_colored_hbm_layout(hbm, sizes, 4096, 256, 8);
    check(map && *map == std::array<U, 4>{0, 8192, 16384, 20480}, "multi-slot layout");
    std::array<bool, 8> seen{};
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        check((*map)[i] % 256 == 0 && (*map)[i] + sizes[i] <= hbm.bytes, "aligned footprint");
        for (U k = 0; k < sizes[i]; k += 4096) {
            const auto color = ((hbm.base + (*map)[i] + k) / 4096) % 8;
            check(!seen[color], "all touched colors unique");
            seen[color] = true;
        }
    }
    reject(!hbm_channel_color_offset(0, 0, 128, 8), "zero stride");
    reject(!hbm_channel_color_offset(1, 256, 0, 8), "zero color alignment");
    reject(!hbm_channel_color_offset(1, 256, 96, 8), "bad color alignment");
    reject(!hbm_channel_color_offset(1, 256, 128, 0), "zero colors");
    reject(!hbm_channel_color_offset(1, 256, 128, 1), "single color");
    reject(!hbm_channel_color_offset(max64, 256, 128, 8), "slot wrap");
    reject(!hbm_channel_color_offset(1, max64, 128, 8), "pitch wrap");
    reject(!hbm_channel_color_offset(1, max64, 1, 8), "padding wrap");
    reject(!compute_colored_hbm_layout(hbm, sizes, 4096, 256, 7), "last stripe conflict");
    reject(!compute_colored_hbm_layout(hbm, sizes, 4096, 256, 3), "too many slots");
    reject(!compute_colored_hbm_layout(hbm, sizes, 0, 256, 8), "zero stripe");
    reject(!compute_colored_hbm_layout(hbm, sizes, 4095, 256, 8), "unaligned stripe");
    reject(!compute_colored_hbm_layout({128, hbm.bytes}, sizes, 4096, 256, 8), "unaligned HBM");
    reject(!compute_colored_hbm_layout({0, hbm.bytes - 1}, sizes, 4096, 256, 8), "short HBM");
    reject(!compute_colored_hbm_layout({4096, max64}, sizes, 4096, 256, 8), "HBM wrap");
    reject(!compute_colored_hbm_layout(hbm, std::array<U, 1>{0}, 4096, 256, 8), "empty slot");
    reject(!compute_colored_hbm_layout(hbm, std::array<U, 1>{max64}, 4096, 256, 8), "oversized slot");
}
} // namespace

int main() {
    gate_tests();
    scheduling();
    invalid_jobs();
    coloring();
    check(faults >= 20, "fault coverage");
    std::printf("PASS: %d checks, %d rejected faults\n", checks, faults);
    return 0;
}
