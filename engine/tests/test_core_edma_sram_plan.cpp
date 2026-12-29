// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror test_core_edma_sram_plan.cpp
#include "edma_sram_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
using namespace ge::edma_sram;

unsigned checks = 0;
unsigned faults = 0;

void check(bool passed, const char* expression, int line) {
    ++checks;
    if (!passed) {
        std::fprintf(stderr, "FAIL at line %d: %s\n", line, expression);
        std::exit(EXIT_FAILURE);
    }
}

// Keep checks active in release builds.
#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)
#define REJECT(expr) do { CHECK(!(expr)); ++faults; } while (false)

constexpr std::uint64_t MiB = 1u << 20;
constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();
constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();
// Synthetic bank geometry. The last bank is short by 2 KiB.
constexpr SramLayout layout{0x8000'0000, 50'329'600, MiB};
constexpr EdmaProgram program{{ProgramHome::kCardOnly, 0x1000, 256},
                              {ProgramHome::kCardOnly, 0x1100, 512}};
constexpr SobIds ids{7, 11, 23};
constexpr std::array<std::uint64_t, 5> sizes{MiB + 1, MiB, MiB / 4, MiB / 8, MiB / 2};
constexpr auto built = make_edma_plan(layout, program, ids, sizes);
static_assert(built && validate_edma_plan(*built) == Error::ok);
constexpr auto plan = *built;

// Changes affect only this standalone test process.
void set_flag(const char* name, const char* value) {
#if defined(_WIN32)
    CHECK(_putenv_s(name, value ? value : "") == 0);
#else
    CHECK((value ? setenv(name, value, 1) : unsetenv(name)) == 0);
#endif
}

void test_switches() {
    constexpr auto edma = "BANZ_CORE_EDMA_ASYNC_SRAM";
    constexpr auto mme = "BANZ_CORE_MME_DUAL_OUTPUT";
    set_flag(edma, nullptr);
    set_flag(mme, nullptr);
    CHECK(!edma_async_sram_from_env());
    CHECK(!mme_dual_output_from_env());
    set_flag(edma, "1");
    CHECK(edma_async_sram_from_env() && !mme_dual_output_from_env());
    set_flag(edma, "0");
    set_flag(mme, "true");
    CHECK(!edma_async_sram_from_env() && mme_dual_output_from_env());
    set_flag(edma, "1extra");
    set_flag(mme, "off");
    CHECK(!edma_async_sram_from_env() && !mme_dual_output_from_env());
    for (const char* rejected : {"", "true", "on", "yes", " 1", "1 "}) {
        set_flag(edma, rejected);
        CHECK(!edma_async_sram_from_env());
    }
    set_flag(edma, "1");
    CHECK(edma_async_sram_from_env());
    set_flag(edma, nullptr);
}

void test_live_windows_and_decode_refusal() {
    static_assert(kLiveWeightBytes == (16ull << 20));
    static_assert(kLiveTopGuard == (512ull << 10));
    constexpr std::uint64_t base = 0x1000'0000ull;
    constexpr std::uint64_t cap = kSramBudgetBytes;
    constexpr std::uint64_t bottom = 65536ull;
    constexpr std::uint64_t pair_bytes = 2ull * kLiveWeightBytes;
    constexpr std::uint64_t max_lease = (base + cap - kLiveTopGuard - pair_bytes) & ~std::uint64_t{255};
    constexpr auto ok_w = live_windows(base, cap, bottom, max_lease, pair_bytes);
    static_assert(ok_w.has_value());
    CHECK(ok_w && ok_w->at(0) == max_lease);
    CHECK(ok_w && ok_w->at(1) == max_lease + kLiveWeightBytes);
    CHECK(ok_w && ok_w->at(2) == max_lease);
    CHECK(ok_w->at(1) + kLiveWeightBytes <= base + cap - kLiveTopGuard);

    // Reject unaligned, wrong capacity, overflow, low bottom, wrong size, and top-guard breach.
    REJECT(live_windows(0, cap, bottom, max_lease, pair_bytes));
    REJECT(live_windows(base + 128, cap, bottom, max_lease, pair_bytes));
    REJECT(live_windows(base, cap - 256, bottom, max_lease, pair_bytes));
    REJECT(live_windows(max64 - 255, cap, bottom, max_lease, pair_bytes));
    REJECT(live_windows(base, cap, bottom - 1, max_lease, pair_bytes));
    REJECT(live_windows(base, cap, cap + 1, max_lease, pair_bytes));
    REJECT(live_windows(base, cap, bottom, base + bottom - 256, pair_bytes));
    REJECT(live_windows(base, cap, bottom, max_lease + 128, pair_bytes));
    REJECT(live_windows(base, cap, bottom, max_lease, kLiveWeightBytes));
    REJECT(live_windows(base, cap, bottom, base + cap - kLiveTopGuard - pair_bytes + 256, pair_bytes));
    REJECT(live_windows(base, cap, bottom, base + cap - kLiveTopGuard + 256, pair_bytes));

    // Prefill shapes admitted; decode and unsupported layouts refused.
    static_assert(live_shape(256, 4096, 4096, 64));
    static_assert(live_shape(256, 4096, 4096, 128));
    static_assert(live_shape(256, 4096, 4096, 256));
    REJECT(live_shape(256, 4096, 4096, 0));
    REJECT(live_shape(256, 4096, 4096, 1));
    REJECT(live_shape(256, 4096, 4096, 63));
    REJECT(live_shape(256, 4096, 4096, 257));
    REJECT(live_shape(1, 4096, 4096, 1));
    REJECT(live_shape(16, 4096, 4096, 16));
    REJECT(live_shape(128, 4096, 4096, 128));
    REJECT(live_shape(256, 2048, 4096, 128));
    REJECT(live_shape(256, 4096, 2048, 128));
}

void test_placement() {
    constexpr std::array expected{Role::WeightsHbmToSram, Role::KvHbmToSram,
                                  Role::ActSramToHbm, Role::CollectiveStaging,
                                  Role::PrefetchSpill};
    CHECK(plan.engines.size() == expected.size());
    CHECK(!plan.program.single_dynamic_chunk());
    auto small = program;
    small.dynamic_ecb.bytes = 256;
    CHECK(small.single_dynamic_chunk());
    CHECK(make_edma_plan(layout, small, ids, sizes));

    // Independently mark all touched banks, including multi-bank tails.
    std::array<bool, 48> occupied{};
    std::uint64_t high_water = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& engine = plan.engines[i];
        CHECK(engine.id == i && engine.role == expected[i]);
        for (const auto slot : engine.slots) {
            CHECK(slot.bytes == sizes[i]);
            CHECK(slot.offset >= high_water && slot.offset < layout.capacity);
            CHECK(slot.bytes <= layout.capacity - slot.offset);
            high_water = slot.offset + slot.bytes;
            for (auto bank = slot.offset / MiB; bank <= (high_water - 1) / MiB; ++bank) {
                CHECK(bank < occupied.size() && !occupied[bank]);
                occupied[bank] = true;
            }
        }
    }
    CHECK(high_water == 11 * MiB + MiB / 2);
    CHECK(high_water <= kSramBudgetBytes && kSramBudgetBytes <= 48 * MiB);
    auto boundary = plan;
    auto& last = boundary.engines.back().slots.back();
    last.offset = layout.capacity - last.bytes;
    CHECK(validate_edma_plan(boundary) == Error::ok);
    ++last.offset;
    CHECK(validate_edma_plan(boundary) == Error::out_of_bounds);
    REJECT(EdmaPipeline::create(boundary));

    auto huge = sizes;
    huge[1] = max64;
    REJECT(make_edma_plan(layout, program, ids, huge));
    // Payload alone fits. Bank rounding makes the tenth allocation impossible.
    auto tight = layout;
    tight.capacity = 9 * MiB;
    REJECT(make_edma_plan(tight, program, ids, {1, 1, 1, 1, 1}));
}

template<class Mutate>
void bad_plan(Error expected, Mutate mutate) {
    auto bad = plan;
    mutate(bad);
    CHECK(validate_edma_plan(bad) == expected);
    REJECT(EdmaPipeline::create(bad));
}

void test_invalid_plans() {
    bad_plan(Error::program_home, [](auto& p) { p.program.static_ecb.home = ProgramHome::kHost; });
    bad_plan(Error::program_home, [](auto& p) { p.program.dynamic_ecb.home = ProgramHome::kHost; });
    bad_plan(Error::invalid_ecb, [](auto& p) { p.program.dynamic_ecb.bytes = 0; });
    bad_plan(Error::invalid_ecb, [](auto& p) { ++p.program.dynamic_ecb.bytes; });
    bad_plan(Error::invalid_ecb, [](auto& p) { p.program.static_ecb.bytes = 65536u * 256; });
    bad_plan(Error::invalid_ecb, [](auto& p) { p.program.dynamic_ecb.core_addr = 0xffff'ff00; });
    bad_plan(Error::alias, [](auto& p) { p.program.dynamic_ecb.core_addr = 0x1000; });
    bad_plan(Error::engine_assignment, [](auto& p) { p.engines[2].id = 5; });
    bad_plan(Error::engine_assignment, [](auto& p) { p.engines[1].role = Role::PrefetchSpill; });
    bad_plan(Error::duplicate_sob, [](auto& p) { p.sob.compute_done = p.sob.tokens_ready; });
    bad_plan(Error::invalid_layout, [](auto& p) { p.sram.bank_bytes = 0; });
    bad_plan(Error::invalid_layout, [](auto& p) { ++p.sram.capacity; });
    bad_plan(Error::invalid_layout, [](auto& p) { p.sram.base_va = max64 - 10; });
    bad_plan(Error::out_of_bounds, [](auto& p) { p.engines[0].slots[0].offset = max64 - 8; });
    bad_plan(Error::out_of_bounds, [](auto& p) { p.engines[4].slots[1].bytes = 0; });
    bad_plan(Error::alias, [](auto& p) { p.engines[4].slots[1] = p.engines[1].slots[0]; });
    bad_plan(Error::bank_conflict, [](auto& p) {
        // Disjoint bytes in the final bank touched by the first weights slot.
        p.engines[0].slots[1].offset = MiB + 1;
    });
}

void test_dependencies() {
    auto pipeline = EdmaPipeline::create(plan);
    CHECK(pipeline);
    const auto first = pipeline->issue();
    const auto second = pipeline->issue();
    CHECK(first && second && first->slot == 0 && second->slot == 1);
    CHECK(first->tokens_ready.id == ids.tokens_ready && first->tokens_ready.generation == 1);
    CHECK(second->weights_ready.id == ids.weights_ready && second->weights_ready.generation == 2);
    CHECK(second->compute_done.id == ids.compute_done && second->compute_done.generation == 2);
    REJECT(pipeline->issue());
    REJECT(pipeline->signal({ids.weights_ready, 0}));
    REJECT(pipeline->signal({99, 1}));
    REJECT(pipeline->signal(second->weights_ready));
    CHECK(pipeline->signal(first->weights_ready));
    REJECT(pipeline->signal(first->compute_done));
    CHECK(pipeline->signal(second->weights_ready));
    REJECT(pipeline->signal(first->weights_ready));
    REJECT(pipeline->signal({ids.weights_ready, 3}));
    CHECK(pipeline->signal(first->tokens_ready));
    REJECT(pipeline->retire(1));
    CHECK(pipeline->signal(first->compute_done));
    REJECT(pipeline->signal(second->compute_done));
    REJECT(pipeline->issue());
    CHECK(pipeline->signal(second->tokens_ready));
    CHECK(pipeline->signal(second->compute_done));
    REJECT(pipeline->retire(2));
    CHECK(pipeline->retire(1));
    const auto third = pipeline->issue();
    CHECK(third && third->slot == first->slot && third->compute_done.generation == 3);
    REJECT(pipeline->signal(first->compute_done));
    REJECT(pipeline->retire(1));
    CHECK(pipeline->retire(2));
    CHECK(pipeline->signal(third->tokens_ready));
    CHECK(pipeline->signal(third->weights_ready));
    CHECK(pipeline->signal(third->compute_done) && pipeline->retire(3));

    auto tail = EdmaPipeline::create(plan, max64 - 1);
    CHECK(tail);
    const auto final = tail->issue();
    CHECK(final && final->compute_done.generation == max64);
    CHECK(tail->signal(final->weights_ready) && tail->signal(final->tokens_ready));
    CHECK(tail->signal(final->compute_done) && tail->retire(max64));
    REJECT(tail->issue());
}

constexpr MmeGemm cout0{64, 256, 128, 2, 4, 0x1000'0000, 0x2000'0000, {0, 32768}};
constexpr MmeGemm cout1{64, 256, 128, 2, 4, 0x1000'0000, 0x2000'0000, {MiB, 32768}};

void bad_mme(Error error, MmeGemm x, MmeGemm y) {
    const auto result = can_use_mme_dual_output(layout, x, y);
    REJECT(result);
    CHECK(result.error == error && result.eliminated_hbm_bytes() == 0);
}

void test_dual_output() {
    constexpr auto result = can_use_mme_dual_output(layout, cout0, cout1);
    static_assert(result && result.eliminated_hbm_bytes() == 98'304);
    CHECK(result.eliminated_weight_bytes == 65'536);
    CHECK(result.eliminated_activation_bytes == 32'768);
    auto edge = cout1;
    edge.cout.offset = layout.capacity - edge.cout.bytes;
    CHECK(can_use_mme_dual_output(layout, cout0, edge));
    ++edge.cout.offset;
    bad_mme(Error::out_of_bounds, cout0, edge);

    const auto mismatch = [](auto field) {
        auto y = cout1;
        ++(y.*field);
        bad_mme(Error::incompatible_gemm, cout0, y);
    };
    mismatch(&MmeGemm::m);
    mismatch(&MmeGemm::k);
    mismatch(&MmeGemm::n);
    mismatch(&MmeGemm::a);
    mismatch(&MmeGemm::b);
    mismatch(&MmeGemm::input_bytes);
    mismatch(&MmeGemm::output_bytes);
    bad_mme(Error::alias, cout0, cout0);
    auto y = cout1;
    y.cout.offset = cout0.cout.bytes - 1;
    bad_mme(Error::alias, cout0, y);
    ++y.cout.offset;
    bad_mme(Error::bank_conflict, cout0, y);
    y.cout.offset = max64 - 1;
    bad_mme(Error::out_of_bounds, cout0, y);
    y = cout1;
    --y.cout.bytes;
    bad_mme(Error::insufficient_output, cout0, y);

    const auto both = [](Error error, auto mutate) {
        auto x = cout0;
        auto y = cout1;
        mutate(x);
        mutate(y);
        bad_mme(error, x, y);
    };
    both(Error::alias, [](auto& g) { g.b = g.a + 1; });
    both(Error::alias, [](auto& g) { g.a = layout.base_va - 1; });
    both(Error::invalid_shape, [](auto& g) { g.m = 0; });
    both(Error::invalid_shape, [](auto& g) { g.input_bytes = 3; });
    both(Error::overflow, [](auto& g) { g.a = max64 - 10; });
    both(Error::overflow, [](auto& g) { g.m = g.k = max32; });
    both(Error::overflow, [](auto& g) {
        g.m = g.n = 1u << 31;
        g.k = max32;
        g.output_bytes = 1;
    });
}
} // namespace

int main() {
    test_switches();
    test_live_windows_and_decode_refusal();
    test_placement();
    test_invalid_plans();
    test_dependencies();
    test_dual_output();
    CHECK(faults >= 10);
    std::printf("PASS: %u checks, %u rejected faults\n", checks, faults);
}
